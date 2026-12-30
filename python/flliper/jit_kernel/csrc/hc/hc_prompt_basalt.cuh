// jit_kernel/csrc/hc/hc_prompt_basalt.cuh -- qwen-uebertrag-1223 (q4): the boundary between two halves of a Qwen4-Exp decoder layer for a PROMPT
// pass the way Basalt reads it. One boundary = the finished half written into the four residual streams, the streams normed, the low-rank mix read by the
// next half. Before: five kernels over the [rows, 10240] stream (combine, hc_norm, the down product, silu + up + gate + mean, and the normed copy kept
// for the next combine) = 30.6 ms per 1000 rows and pass, 24.3 of them the mix (FORMHP-PFDENSE, Qwen, 7.-16.12.2026, 69 passes, median 14016 rows).
//
//   hc_read     per token: x' = bf16(x + bo * 2 sigmoid(inj / hc)); the row scales rs = 1 / rms of each stream; the normed rows z = x' rs (1 + w) as BF16
//               for the down product; this half's injection dots inj'[j] = sum_k w_inject[j, k] z[k] in FP32
//   (the down product: the mixer's own linear layer)
//   hc_silu     silu(down / hc)
//   hc_up_mix   the up product, sigmoid, gate and mean over the four streams: 128 tokens x 32 columns a block, the gate rows stay in registers and the
//               normed values are formed again from x', rs and w -- no second copy of the stream is written or kept
//   hc_write    the first step of hc_read alone (where nothing reads the stream next: a capture, the PLE layer, the last layer)
//
// TAKEN OVER from Basalt v0.10.0, commit a4cfc94 ("Basalt 0.10.0: changelog wording"), MIT, Copyright (c) 2026 Jesus Gulfo:
//   * src/models/qwen4exp/prefill/kernels_body.inc:8-12, 18-24, 27, 31-35            warp_sum, bf, bfv, rv2, sigm          unchanged
//   * src/models/qwen4exp/prefill/kernels_body_hc.inc:72-221   gr_up_mix_block, gr_up_mix_kernel and their um_ helpers      ADAPTED, marked
//   * src/models/qwen4exp/prefill/kernels_body_hc.inc:389-547  hc_read_kernel                                               ADAPTED, marked
//   * src/models/qwen4exp/prefill/kernels_body_hc.inc:548-557  gr_silu_kernel                                               ADAPTED, marked
//   * src/models/qwen4exp/prefill/kernels_body_hc.inc:582-589  gr_write_kernel                                              ADAPTED, marked
// (hc_read's structure is NInfer's combine_norm_encode, Apache-2.0, src/ops/gated_residual/mix/fp8/rtx5090/fused_prefill.cuh, by Basalt's own note.)
// ADAPTED means: the stream may be written into a second buffer (the caller may still hold the first), the norm weights are the checkpoint's BF16 w and the
// kernel adds the one, the int8 / FP8 image and the folded expert sum (COMB) are dropped, the mixed rows leave as BF16 only.
// OURS (flliper, below the copy): the tvm-ffi launchers with Basalt's grids (kernels_body_entry.inc:67-78, 110-135).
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

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

#ifndef HCP_N          // the width of one stream and the rank of the mix, from the model's configuration (hc_prompt_basalt.py)
#define HCP_N 2560
#endif
#ifndef HCP_LR
#define HCP_LR 320
#endif

namespace hcprompt {
namespace {

constexpr int N = HCP_N, HC = 4, D = N * HC, LR = HCP_LR;

// ---- kernels_body.inc:8-12, 18-24, 27, 31-35, unchanged ----------------------------------------------------------------------------------------------
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ uint16_t bf(float f) {
    uint32_t u = __float_as_uint(f);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}
__device__ __forceinline__ float bfv(uint16_t h) { return __uint_as_float((uint32_t) h << 16); }
__device__ __forceinline__ float2 rv2(const uint16_t* p) {
    const uint32_t u = *reinterpret_cast<const uint32_t*>(p);
    return make_float2(bfv((uint16_t) (u & 0xffffu)), bfv((uint16_t) (u >> 16)));
}
__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + __expf(-x)); }

// ---- kernels_body_hc.inc:389-547, ADAPTED: R_out beside R, w BF16 with the one added here, no int8 / FP8 image, no COMB ----------------------------------
// A 256-thread group per stream, 8 adjacent values per access; one token a block.
constexpr int HR_V = N / 8, HR_P = (HR_V + 255) / 256;
static_assert(N % 8 == 0 && HC * 8 == 32, "hc_read groups");
// R_out may be R: a thread has read its chunks of the stream before it writes one (Basalt 0.10.0 reads them first too, kernels_body_hc.inc:425-430).
template <bool WRITE>
__global__ void __launch_bounds__(256 * HC) hc_read_kernel(const uint16_t* R, uint16_t* R_out, const uint16_t* __restrict__ bo,
                                                           const float* __restrict__ inj, float* __restrict__ inj_out, const uint16_t* __restrict__ w,
                                                           const uint16_t* __restrict__ wi, float eps, float* __restrict__ rs_out,
                                                           uint16_t* __restrict__ xn16) {
    __shared__ float sh_ss[32], sh_d[HC][32];
    const int64_t t = blockIdx.x;
    const int c = threadIdx.x >> 8, gt = threadIdx.x & 255, lane = threadIdx.x & 31, wg = threadIdx.x >> 5;
    const int64_t row = t * HC + c;
    const uint16_t* r = R + row * N;
    uint4 ur[HR_P], ub[HR_P];
#pragma unroll
    for (int p = 0; p < HR_P; ++p) {
        const int i = gt + p * 256;
        if (i >= HR_V) continue;
        ur[p] = *reinterpret_cast<const uint4*>(r + i * 8);
        if (WRITE) ub[p] = *reinterpret_cast<const uint4*>(bo + t * N + i * 8);
    }
    float sc = 0.0f;
    if (WRITE) sc = 2.0f * sigm(inj[t * HC + c] / (float) HC);
    float v[HR_P][8];
    float ss = 0.0f;
#pragma unroll
    for (int p = 0; p < HR_P; ++p) {
        const int i = gt + p * 256;
        if (i >= HR_V) continue;
        const uint4 u = ur[p];
        const uint32_t uw[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
        for (int e = 0; e < 8; ++e) v[p][e] = bfv((uint16_t) (uw[e >> 1] >> ((e & 1) * 16)));
        if (WRITE) {
            const uint4 bu = ub[p];
            const uint32_t bw[4] = {bu.x, bu.y, bu.z, bu.w};
            uint32_t o[4] = {0u, 0u, 0u, 0u};
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const uint16_t h = bf(fmaf(bfv((uint16_t) (bw[e >> 1] >> ((e & 1) * 16))), sc, v[p][e]));
                v[p][e] = bfv(h);
                o[e >> 1] |= (uint32_t) h << ((e & 1) * 16);
            }
            *reinterpret_cast<uint4*>(R_out + row * N + i * 8) = make_uint4(o[0], o[1], o[2], o[3]);
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) ss = fmaf(v[p][e], v[p][e], ss);
    }
    ss = warp_sum(ss);
    if (lane == 0) sh_ss[wg] = ss;
    __syncthreads();
    const float rs = rsqrtf(warp_sum(lane < 8 ? sh_ss[c * 8 + lane] : 0.0f) / (float) N + eps);
    if (gt == 0) rs_out[row] = rs;
    float dot[HC];
#pragma unroll
    for (int j = 0; j < HC; ++j) dot[j] = 0.0f;
#pragma unroll
    for (int p = 0; p < HR_P; ++p) {
        const int i = gt + p * 256;
        if (i >= HR_V) continue;
        const int64_t k = (int64_t) c * N + i * 8;
        const uint4 wu = *reinterpret_cast<const uint4*>(w + k);
        const uint32_t ww[4] = {wu.x, wu.y, wu.z, wu.w};
#pragma unroll
        for (int e = 0; e < 8; ++e) v[p][e] = v[p][e] * rs * (1.0f + bfv((uint16_t) (ww[e >> 1] >> ((e & 1) * 16))));
#pragma unroll
        for (int j = 0; j < HC; ++j) {
            const uint4 u = *reinterpret_cast<const uint4*>(wi + j * D + k);
            const uint32_t uw[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
            for (int e = 0; e < 8; ++e) dot[j] = fmaf(v[p][e], bfv((uint16_t) (uw[e >> 1] >> ((e & 1) * 16))), dot[j]);
        }
        uint32_t o[4] = {0u, 0u, 0u, 0u};
#pragma unroll
        for (int e = 0; e < 8; ++e) o[e >> 1] |= (uint32_t) bf(v[p][e]) << ((e & 1) * 16);
        *reinterpret_cast<uint4*>(xn16 + row * N + i * 8) = make_uint4(o[0], o[1], o[2], o[3]);
    }
#pragma unroll
    for (int j = 0; j < HC; ++j) {
        const float d = warp_sum(dot[j]);
        if (lane == 0) sh_d[j][wg] = d;
    }
    __syncthreads();
    if (wg < HC) {
        const float d = warp_sum(sh_d[wg][lane]);
        if (lane == 0) inj_out[t * HC + wg] = d;
    }
}

// ---- kernels_body_hc.inc:548-557, ADAPTED: BF16 in (the linear layer's output), no low half ---------------------------------------------------------------
__global__ void hc_silu_kernel(const uint16_t* lo, uint16_t* lo16, int64_t n) {   // lo16 may be lo
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float x = bfv(lo[i]) / (float) HC;
    lo16[i] = bf(x / (1.0f + __expf(-x)));
}

// ---- kernels_body_hc.inc:582-589, ADAPTED: R_out beside R -----------------------------------------------------------------------------------------------
__global__ void hc_write_kernel(const uint16_t* R, uint16_t* R_out, const uint16_t* __restrict__ bo, const float* __restrict__ inj,
                                int64_t T) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * D) return;
    const int64_t t = i / D, c = (i % D) / N, d = i % N;
    R_out[i] = bf(fmaf(bfv(bo[t * N + d]), 2.0f * sigm(inj[t * HC + c] / (float) HC), bfv(R[i])));
}

// ---- kernels_body_hc.inc:72-221, ADAPTED: R BF16 only, w BF16 with the one added here, the mixed rows BF16 only ------------------------------------------
// A block takes UM_BM tokens and UM_BD columns d of all HC streams (rows c * N + d of w_up). Every gate value is one m16n8k16 chain over k in order.
constexpr int UM_BM = 128, UM_BD = 32, UM_BN = HC * UM_BD, UM_BK = 32, UM_ST = 3, UM_KT = LR / UM_BK;
constexpr int UM_SMEM = UM_ST * (UM_BM + UM_BN) * UM_BK * 2;
static_assert(LR % UM_BK == 0 && N % UM_BD == 0 && UM_KT >= UM_ST - 1, "hc_up_mix tiles");

__device__ __forceinline__ void um_cp16(void* smem, const void* gmem, bool valid) {
    const unsigned sa = (unsigned) __cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(sa), "l"(gmem), "r"(valid ? 16 : 0));
}
__device__ __forceinline__ void um_commit() { asm volatile("cp.async.commit_group;\n" ::); }
__device__ __forceinline__ void um_ldsm4(uint32_t (&r)[4], const void* smem) {
    const unsigned sa = (unsigned) __cvta_generic_to_shared(smem);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(sa));
}
__device__ __forceinline__ void um_mma(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// a tile row (UM_BK bf16) is four 16-byte chunks, the chunk index XORed with the row's bits 1-2 so that the eight rows
// of an ldmatrix read sit in distinct banks
__device__ __forceinline__ int um_at(int row, int chunk) { return row * UM_BK + ((chunk ^ ((row >> 1) & 3)) << 3); }

__global__ void __launch_bounds__(256, 2) hc_up_mix_kernel(const uint16_t* __restrict__ lo16, const uint16_t* __restrict__ w_up,
                                                           const uint16_t* __restrict__ R, const float* __restrict__ rs, const uint16_t* __restrict__ w,
                                                           uint16_t* __restrict__ mixed, int64_t T) {
    extern __shared__ __align__(16) uint16_t um_smem[];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp & 3, wn = warp >> 2;          // a warp: 32 tokens x 16 columns d, all HC streams
    const int64_t t0 = (int64_t) blockIdx.y * UM_BM;
    const int d0 = (int) blockIdx.x * UM_BD;
    uint16_t* As = um_smem;                           // [UM_ST][UM_BM][UM_BK]: lo16 rows
    uint16_t* Bs = um_smem + UM_ST * UM_BM * UM_BK;   // [UM_ST][UM_BN][UM_BK]: row c * UM_BD + j = w_up row c * N + d0 + j
    auto load = [&](int st, int kt) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int id = tid + i * 256, row = id >> 2, ch = id & 3;
            const bool ok = t0 + row < T;
            um_cp16(As + st * UM_BM * UM_BK + um_at(row, ch), lo16 + (ok ? (t0 + row) * LR : 0) + kt * UM_BK + ch * 8, ok);
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int id = tid + i * 256, row = id >> 2, ch = id & 3;
            const int64_t wr = (int64_t) (row / UM_BD) * N + d0 + row % UM_BD;
            um_cp16(Bs + st * UM_BN * UM_BK + um_at(row, ch), w_up + wr * LR + kt * UM_BK + ch * 8, true);
        }
        um_commit();
    };
    // the residual rows the mix reads, into L2 while the product runs
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int id = tid + i * 256;
        const int64_t t = t0 + (id >> 2);
        if (t < T) asm volatile("prefetch.global.L2 [%0];\n" ::"l"(R + t * D + (id & 3) * N + d0));
    }
    float acc[2][HC][2][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int c = 0; c < HC; ++c)
#pragma unroll
            for (int db = 0; db < 2; ++db)
#pragma unroll
                for (int e = 0; e < 4; ++e) acc[mt][c][db][e] = 0.0f;
#pragma unroll
    for (int s = 0; s < UM_ST - 1; ++s) load(s, s);
#pragma unroll 1
    for (int kt = 0; kt < UM_KT; ++kt) {
        asm volatile("cp.async.wait_group %0;\n" ::"n"(UM_ST - 2));
        __syncthreads();
        if (kt + UM_ST - 1 < UM_KT) load((kt + UM_ST - 1) % UM_ST, kt + UM_ST - 1);
        else um_commit();
        const uint16_t* a_s = As + (kt % UM_ST) * UM_BM * UM_BK;
        const uint16_t* b_s = Bs + (kt % UM_ST) * UM_BN * UM_BK;
#pragma unroll
        for (int kk = 0; kk < UM_BK / 16; ++kk) {
            uint32_t a[2][4], b[HC][4];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) um_ldsm4(a[mt], a_s + um_at(wm * 32 + mt * 16 + (lane & 15), kk * 2 + (lane >> 4)));
#pragma unroll
            for (int c = 0; c < HC; ++c)
                um_ldsm4(b[c], b_s + um_at(c * UM_BD + wn * 16 + (lane & 7) + ((lane >> 4) << 3), kk * 2 + ((lane >> 3) & 1)));
#pragma unroll
            for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                for (int c = 0; c < HC; ++c)
#pragma unroll
                    for (int db = 0; db < 2; ++db) um_mma(acc[mt][c][db], a[mt], b[c][db * 2], b[c][db * 2 + 1]);
        }
    }
    // the mix: a thread holds tokens g and g + 8 of each 16-token tile and columns 2q, 2q + 1 of each 8-column tile,
    // for every stream
    const int g = lane >> 2, q = lane & 3;
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int rh = 0; rh < 2; ++rh) {
            const int64_t t = t0 + wm * 32 + mt * 16 + rh * 8 + g;
            if (t >= T) continue;
            const float4 r4 = *reinterpret_cast<const float4*>(rs + t * HC);
            const float rsc[HC] = {r4.x, r4.y, r4.z, r4.w};
#pragma unroll
            for (int db = 0; db < 2; ++db) {
                const int d = d0 + wn * 16 + db * 8 + 2 * q;
                float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
                for (int c = 0; c < HC; ++c) {
                    const float2 r = rv2(R + t * D + c * N + d), wv = rv2(w + c * N + d);
                    const float x0 = r.x * rsc[c] * (1.0f + wv.x), x1 = r.y * rsc[c] * (1.0f + wv.y);   // hc_read's z
                    s0 = fmaf(x0, sigm(acc[mt][c][db][rh * 2]), s0);
                    s1 = fmaf(x1, sigm(acc[mt][c][db][rh * 2 + 1]), s1);
                }
                *reinterpret_cast<uint32_t*>(mixed + t * N + d) = (uint32_t) bf(s0 / (float) HC) | ((uint32_t) bf(s1 / (float) HC) << 16);
            }
        }
}

}  // namespace
}  // namespace hcprompt

// ======================================== OURS (flliper): the tvm-ffi launchers ========================================
namespace {

namespace hp = hcprompt;

template <typename T>
T* hcp_at(tvm::ffi::TensorView t) {   // the view's first element (a DLPack view may carry its offset in byte_offset)
  return reinterpret_cast<T*>(static_cast<char*>(t.data_ptr()) + t.byte_offset());
}

/// A contiguous CUDA tensor [rows, cols] of BF16 (bf = true) or FP32, its rows aligned for the kernels' 16-byte accesses.
void hcp_check(tvm::ffi::TensorView t, const char* what, bool bf, int64_t rows, int64_t cols) {
  using namespace host;
  RuntimeCheck(t.device().device_type == kDLCUDA, what, " must be a CUDA tensor");
  RuntimeCheck(bf ? (t.dtype().code == kDLBfloat && t.dtype().bits == 16) : (t.dtype().code == kDLFloat && t.dtype().bits == 32), what, bf ? " must be bfloat16" : " must be float32");
  RuntimeCheck(t.is_contiguous(), what, " must be contiguous");
  if (rows > 0) RuntimeCheck(t.ndim() == 2 && t.size(0) == rows && t.size(1) == cols, what, " has the wrong shape");
  else RuntimeCheck(t.ndim() == 1 && t.size(0) == cols, what, " has the wrong shape");
  RuntimeCheck(reinterpret_cast<uintptr_t>(hcp_at<char>(t)) % 16 == 0, what, " must be 16-byte aligned");
}

unsigned hcp_blocks(int64_t n) { return (unsigned) ((n + 255) / 256); }

/// xn [T, D] BF16, rs / inj_out [T, 4] FP32 of the stream x [T, D] BF16; with a finished half (bo [T, N] BF16, inj [T, 4] FP32) it is written first, into x_out (x itself, or a buffer
/// that does not overlap it).
/// Without one x_out, bo and inj are not touched (pass x, x and rs).
void hc_prompt_read(tvm::ffi::TensorView x, tvm::ffi::TensorView x_out, tvm::ffi::TensorView bo, tvm::ffi::TensorView inj, bool write, tvm::ffi::TensorView w_norm,
                    tvm::ffi::TensorView w_inject, double eps, tvm::ffi::TensorView rs, tvm::ffi::TensorView xn, tvm::ffi::TensorView inj_out) {
  using namespace host;
  const int64_t T = x.size(0);
  if (T <= 0) return;
  hcp_check(x, "x", true, T, hp::D);
  hcp_check(w_norm, "w_norm", true, 0, hp::D);
  hcp_check(w_inject, "w_inject", true, hp::HC, hp::D);
  hcp_check(rs, "rs", false, T, hp::HC);
  hcp_check(xn, "xn", true, T, hp::D);
  hcp_check(inj_out, "inj_out", false, T, hp::HC);
  const cudaStream_t st = LaunchKernel::resolve_device(x.device());
  const dim3 grid((unsigned) T), blk(256 * hp::HC);
  if (write) {
    hcp_check(x_out, "x_out", true, T, hp::D);
    hcp_check(bo, "bo", true, T, hp::N);
    hcp_check(inj, "inj", false, T, hp::HC);
    RuntimeCheck(hcp_at<char>(inj) != hcp_at<char>(inj_out), "inj_out must be a buffer of its own");
    hp::hc_read_kernel<true><<<grid, blk, 0, st>>>(hcp_at<const uint16_t>(x), hcp_at<uint16_t>(x_out), hcp_at<const uint16_t>(bo), hcp_at<const float>(inj),
                                                   hcp_at<float>(inj_out), hcp_at<const uint16_t>(w_norm), hcp_at<const uint16_t>(w_inject), (float) eps,
                                                   hcp_at<float>(rs), hcp_at<uint16_t>(xn));
  } else {
    hp::hc_read_kernel<false><<<grid, blk, 0, st>>>(hcp_at<const uint16_t>(x), nullptr, nullptr, nullptr, hcp_at<float>(inj_out), hcp_at<const uint16_t>(w_norm),
                                                    hcp_at<const uint16_t>(w_inject), (float) eps, hcp_at<float>(rs), hcp_at<uint16_t>(xn));
  }
  RuntimeDeviceCheck(cudaGetLastError());
}

/// lo [T, LR] BF16 = silu(down / 4) of the down product [T, LR] BF16 (lo may be down).
void hc_prompt_silu(tvm::ffi::TensorView down, tvm::ffi::TensorView lo) {
  using namespace host;
  const int64_t T = down.size(0);
  if (T <= 0) return;
  hcp_check(down, "down", true, T, hp::LR);
  hcp_check(lo, "lo", true, T, hp::LR);
  const cudaStream_t st = LaunchKernel::resolve_device(down.device());
  hp::hc_silu_kernel<<<hcp_blocks(T * hp::LR), 256, 0, st>>>(hcp_at<const uint16_t>(down), hcp_at<uint16_t>(lo), T * hp::LR);
  RuntimeDeviceCheck(cudaGetLastError());
}

/// mixed [T, N] BF16 = mean over the streams of z * sigmoid(lo . w_up^T), z = x rs (1 + w_norm); w_up [D, LR] BF16 row-major.
void hc_prompt_up_mix(tvm::ffi::TensorView lo, tvm::ffi::TensorView w_up, tvm::ffi::TensorView x, tvm::ffi::TensorView rs, tvm::ffi::TensorView w_norm,
                      tvm::ffi::TensorView mixed) {
  using namespace host;
  const int64_t T = lo.size(0);
  if (T <= 0) return;
  hcp_check(lo, "lo", true, T, hp::LR);
  hcp_check(w_up, "w_up", true, hp::D, hp::LR);
  hcp_check(x, "x", true, T, hp::D);
  hcp_check(rs, "rs", false, T, hp::HC);
  hcp_check(w_norm, "w_norm", true, 0, hp::D);
  hcp_check(mixed, "mixed", true, T, hp::N);
  const cudaStream_t st = LaunchKernel::resolve_device(lo.device());
  const dim3 grid(hp::N / hp::UM_BD, (unsigned) ((T + hp::UM_BM - 1) / hp::UM_BM));
  hp::hc_up_mix_kernel<<<grid, 256, hp::UM_SMEM, st>>>(hcp_at<const uint16_t>(lo), hcp_at<const uint16_t>(w_up), hcp_at<const uint16_t>(x), hcp_at<const float>(rs),
                                                       hcp_at<const uint16_t>(w_norm), hcp_at<uint16_t>(mixed), T);
  RuntimeDeviceCheck(cudaGetLastError());
}

/// x_out [T, D] BF16 = x + bo * 2 sigmoid(inj / 4) per stream.
void hc_prompt_write(tvm::ffi::TensorView x, tvm::ffi::TensorView bo, tvm::ffi::TensorView inj, tvm::ffi::TensorView x_out) {
  using namespace host;
  const int64_t T = x.size(0);
  if (T <= 0) return;
  hcp_check(x, "x", true, T, hp::D);
  hcp_check(bo, "bo", true, T, hp::N);
  hcp_check(inj, "inj", false, T, hp::HC);
  hcp_check(x_out, "x_out", true, T, hp::D);
  const cudaStream_t st = LaunchKernel::resolve_device(x.device());
  hp::hc_write_kernel<<<hcp_blocks(T * hp::D), 256, 0, st>>>(hcp_at<const uint16_t>(x), hcp_at<uint16_t>(x_out), hcp_at<const uint16_t>(bo), hcp_at<const float>(inj), T);
  RuntimeDeviceCheck(cudaGetLastError());
}

}  // namespace
