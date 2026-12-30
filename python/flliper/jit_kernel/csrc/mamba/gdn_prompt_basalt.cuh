// jit_kernel/csrc/mamba/gdn_prompt_basalt.cuh -- qwen-uebertrag-1223 (FORMHP-GDN-PROMPT): the linear mixer (gated delta net) of a PROMPT slice the way Basalt computes it: per 16 tokens and key
// head the causal conv, the normed q / k, the solve (I + L)^-1 diag(beta) and the decays in ONE kernel (gdn_prepare_kernel); then the values' conv and the recurrence with the FP32 state carried
// across the chunks in the tensor cores' accumulators (gdn_chunk_kernel: a producer warp streams the chunks, no block barrier); then the closing norm times the output gate. Three launches a layer
// instead of a transposed copy, a conv, a copy of q / k / v, the gates, the chunk rule's kernels and the norm.
//
// TAKEN OVER from Basalt v0.10.0, commit a4cfc94 ("Basalt 0.10.0: changelog wording"), MIT, Copyright (c) 2026 Jesus Gulfo: src/kernels/cuda/gdn_prompt.cu:25-499 (gdn_prepare_kernel,
// gdn_chunk_kernel and what they need) and :500-595 (gdn_out_norm_token_kernel). Its own sources, both Apache-2.0: Infernix (Ian Ranson and contributors), the chunked gated delta rule; ninfer
// (Neroued and contributors), the recurrence's pipeline and stripes.
// ADAPTED, marked where it stands: the row stride of q | k | v and of z (flliper's in-projection leaves q | k | v | z in one row), the order of the value heads (the checkpoint's: value head h
// reads key head h / 3; Basalt's files hold them as h % 16), the state's layout [value head][value][key], the gates inside the prepare kernel, a slice cut where a state is kept for the cache, the
// norm's BF16 form alone.
// OURS (flliper, below the copy): the tvm-ffi launchers.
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

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace basalt::kernels::gdn_prompt {
namespace {

constexpr int S = 128, HK = 16;
// the value-head counts this file runs, and the qkv channels they give
template <int HV> __host__ __device__ constexpr int conv_channels() { return 2 * HK * S + HV * S; }
constexpr int CK = 16;     // tokens per chunk
constexpr int NTH = 256;   // threads of the prepare kernel
constexpr float kLog2E = 1.4426950408889634f;

// q/k of one key head and chunk; shared by the key head's value heads
struct alignas(256) QkChunk {
    __nv_bfloat16 q[CK * S];
    __nv_bfloat16 k[CK * S];
};
// With G_i = sum_{t<=i} g_t and L_ij = beta_i exp(G_i - G_j) k_i.k_j (j < i):
// solve = (I + L)^-1 diag(beta), mqk_ij = exp(G_i - G_j) q_i.k_j (j <= i).
struct alignas(256) Control {
    float solve[CK * CK];
    float mqk[CK * CK];
    float prefix[CK];   // exp(G_i)
    float suffix[CK];   // exp(G_last - G_i)
    uint32_t pad[32];
};
static_assert(sizeof(QkChunk) == 8192 && sizeof(Control) == 2304, "packet sizes");

__host__ __device__ constexpr int vector_index(int row, int col) { return row * S + (col ^ (row * 8)); }
__host__ __device__ constexpr int square_index(int row, int col) { return row * CK + (col ^ (((row >> 1) & 3) * 4)); }
// a 16 x 16 matrix in TF32 MMA A-fragment order: lane (row % 8, col % 8 / 2) holds, per 8 columns, (row, even col),
// (row + 8, even col), (row, odd col), (row + 8, odd col) as one 16-byte word (ninfer's control_fragment_index)
__host__ __device__ constexpr int fragment_index(int row, int col) {
    return (col / 8 * 32 + (row % 8) * 4 + (col % 8) / 2) * 4 + (col % 2) * 2 + row / 8;
}

__device__ __forceinline__ unsigned smem_addr(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }
__device__ __forceinline__ float ex2(float x) {
    float y;
    asm("ex2.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
    uint32_t out;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(out) : "r"(__float_as_uint(hi)), "r"(__float_as_uint(lo)));
    return out;
}
__device__ __forceinline__ void ldsm_x2(unsigned& r0, unsigned& r1, unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(a));
}
__device__ __forceinline__ void ldsm_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
__device__ __forceinline__ void ldsm_x4_t(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
__device__ __forceinline__ void mma_bf16(float (&c)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0,
                                         unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_tf32(float (&c)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0,
                                         unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void cp16(void* dst, const void* src, int bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(smem_addr(dst)), "l"(src), "r"(bytes));
}
// FP32 or BF16 activations (a dense prompt chunk passes BF16 rows, a caller on the FP32 path FP32)
__device__ __forceinline__ float ld1(const float* p) { return *p; }
__device__ __forceinline__ float ld1(const __nv_bfloat16* p) { return __bfloat162float(*p); }

// The 4-tap causal conv + SiLU of one channel at token t from its inputs t-3 .. t (the history before the call's first
// token), rounded as the activations are stored: the conv runs inside the kernels that read its output.
__device__ __forceinline__ float round_as(float v, const float*) { return v; }
__device__ __forceinline__ float round_as(float v, const __nv_bfloat16*) { return __bfloat162float(__float2bfloat16_rn(v)); }
template <class In>
__device__ __forceinline__ float conv_silu(float v0, float v1, float v2, float x, const float (&w)[4]) {
    const float s = __fmaf_rn(x, w[3], __fmaf_rn(v2, w[2], __fmaf_rn(v1, w[1], __fmul_rn(v0, w[0]))));
    return round_as(s / (1.0f + __expf(-s)), (const In*) nullptr);
}

template <int G> struct PrepareShared {
    QkChunk qk;
    Control control[G];
    float gram[2][CK * CK];   // K K^T and Q K^T before the decays
    float prefix[G][CK];
    float beta[G][CK];
    float lower[G][CK * CK];
    float inv[G][CK * CK];   // (I + L)^-1, square layout
    float sumsq[NTH / 32][CK];   // the q (warps 0 .. 3) and k (4 .. 7) rows' squares, per warp
};

// Block (chunk, key head): a thread per q/k channel of the head for the conv and norm.  The q/k conv, norm and Gram
// products once per key head, then the control of each of its value heads (qh, qh + 16, ...).
template <class In, int HV>
__global__ void __launch_bounds__(NTH, 2) gdn_prepare_kernel(const float* __restrict__ hist, const In* __restrict__ qkv, int64_t C,
                                                             const float* __restrict__ conv_w,
                                                             const In* __restrict__ a_in, const In* __restrict__ b_in, int64_t ldab,
                                                             const float* __restrict__ a_log, const float* __restrict__ dt, float eps, int T,
                                                             QkChunk* __restrict__ qk_out, Control* __restrict__ ctl_out) {
    constexpr int G = HV / HK;   // ADAPTED: C, the row stride of qkv, is the caller's (flliper's rows hold q | k | v | z)
    __shared__ PrepareShared<G> sm;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int qh = blockIdx.x % HK, chunk = blockIdx.x / HK;
    const int start = chunk * CK, length = min(CK, T - start);
    // the conv: thread = channel (q for warps 0 .. 3, k for 4 .. 7), sliding down the chunk's rows
    const int col = tid & (S - 1), ch = (tid < S ? 0 : HK * S) + qh * S + col;
    const float4 wv = *reinterpret_cast<const float4*>(conv_w + ch * 4);
    const float w[4] = {wv.x, wv.y, wv.z, wv.w};
    const auto input = [&](int t) { return t >= 0 ? ld1(qkv + (int64_t) t * C + ch) : hist[ch * 3 + t + 3]; };
    float x0 = input(start - 3), x1 = input(start - 2), x2 = input(start - 1), v[CK];
#pragma unroll
    for (int r = 0; r < CK; ++r) {
        const float x = r < length ? ld1(qkv + (int64_t) (start + r) * C + ch) : 0.0f;
        v[r] = r < length ? conv_silu<In>(x0, x1, x2, x, w) : 0.0f;
        x0 = x1; x1 = x2; x2 = x;
    }
    // each row's L2 norm over the head's 128 channels: warp sums, then the four warps of q (k)
#pragma unroll
    for (int r = 0; r < CK; ++r) {
        float sq = v[r] * v[r];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
        if (lane == 0) sm.sumsq[warp][r] = sq;
    }
    __syncthreads();
    {
        const int w0 = tid < S ? 0 : 4;
        __nv_bfloat16* dst = tid < S ? sm.qk.q : sm.qk.k;
#pragma unroll
        for (int r = 0; r < CK; ++r) {
            const float inv = rsqrtf(sm.sumsq[w0][r] + sm.sumsq[w0 + 1][r] + sm.sumsq[w0 + 2][r] + sm.sumsq[w0 + 3][r] + eps);
            dst[vector_index(r, col)] = __float2bfloat16_rn(v[r] * inv);
        }
    }
    if (tid < 32)
#pragma unroll
        for (int j = 0; j < G; ++j) sm.control[j].pad[tid] = 0;
    // the decays of value head qh + 16 j, lanes 16 j .. 16 j + 15
    if (tid < CK * G) {
        const int j = tid / CK, i = tid % CK, head = qh * G + j;   // ADAPTED: flliper keeps the checkpoint's order, value head h reads key head h / G
        const int live = min(32, CK * G - 32 * warp);
        const unsigned mask = live == 32 ? 0xffffffffu : (1u << live) - 1u;
        // ADAPTED: the gates here instead of a kernel of their own (gdn_gates_kernel's arithmetic, a_log for ssm_a = -exp(a_log))
        const int64_t off = (int64_t) (start + i) * ldab + head;
        float g = 0.0f, be = 0.0f;
        if (i < length) {
            const float x = ld1(a_in + off) + dt[head];
            g = -__expf(a_log[head]) * (x > 20.0f ? x : log1pf(__expf(x)));
            be = 1.0f / (1.0f + __expf(-ld1(b_in + off)));
        }
        sm.beta[j][i] = be;
#pragma unroll
        for (int o = 1; o < CK; o <<= 1) {
            const float prev = __shfl_up_sync(mask, g, o, CK);
            if (i >= o) g += prev;
        }
        sm.prefix[j][i] = g;
        sm.control[j].prefix[i] = ex2(g * kLog2E);
        const float last = __shfl_sync(mask, g, CK - 1, CK);
        sm.control[j].suffix[i] = ex2((last - g) * kLog2E);
    }
    __syncthreads();
    // K K^T (warp 0) and Q K^T (warp 1) from the BF16 q/k the recurrence reads
    if (tid < 64) {
        const __nv_bfloat16* a = tid < 32 ? sm.qk.k : sm.qk.q;
        float acc[2][4] = {};
#pragma unroll
        for (int off = 0; off < S; off += 16) {
            unsigned af[4];
            ldsm_x4(af[0], af[1], af[2], af[3],
                    smem_addr(a + vector_index((lane & 7) + ((lane >> 3) & 1) * 8, off + (lane >> 4) * 8)));
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                unsigned b[2];
                ldsm_x2(b[0], b[1], smem_addr(sm.qk.k + vector_index(n * 8 + (lane & 7), off + ((lane >> 3) & 1) * 8)));
                mma_bf16(acc[n], af[0], af[1], af[2], af[3], b[0], b[1]);
            }
        }
#pragma unroll
        for (int n = 0; n < 2; ++n)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int r = lane / 4 + (i / 2) * 8, c = n * 8 + (lane & 3) * 2 + (i & 1);
                sm.gram[warp][r * CK + c] = acc[n][i];
            }
    }
    __syncthreads();
    for (int e = tid; e < G * CK * CK; e += NTH) {
        const int j = e / (CK * CK), r = (e / CK) % CK, c = e % CK;
        // no exponential above the diagonal: the gate sums can be large negatives
        const float decay = r >= c ? ex2((sm.prefix[j][r] - sm.prefix[j][c]) * kLog2E) : 0.0f;
        const float kk = r >= c ? sm.gram[0][r * CK + c] * decay : 0.0f;
        sm.lower[j][r * CK + c] = r > c ? sm.beta[j][r] * kk : 0.0f;
        sm.control[j].mqk[fragment_index(r, c)] = r >= c ? sm.gram[1][r * CK + c] * decay : 0.0f;
    }
    __syncthreads();
    // forward substitution for (I + L)^-1, warp j for value head j, one column per lane
    if (warp < G) {
        const int c = lane & 15;
        const float* lower = sm.lower[warp];
        float* solve = sm.inv[warp];
#pragma unroll
        for (int r = 0; r < CK; ++r) {
            float v = r == c ? 1.0f : 0.0f;
#pragma unroll
            for (int j = 0; j < r; ++j) v = fmaf(-lower[r * CK + j], solve[square_index(j, c)], v);
            if (lane < 16) solve[square_index(r, c)] = v;
            __syncwarp();
        }
    }
    __syncthreads();
    for (int e = tid; e < G * CK * CK; e += NTH) {
        const int j = e / (CK * CK), r = (e / CK) % CK, c = e % CK;
        sm.control[j].solve[fragment_index(r, c)] = sm.inv[j][square_index(r, c)] * sm.beta[j][c];
    }
    __syncthreads();
    const int chunks = (T + CK - 1) / CK;
    constexpr int CW = (int) (sizeof(Control) / 16);
    for (int e = tid; e < G * CW; e += NTH) {
        const int j = e / CW;
        reinterpret_cast<uint4*>(ctl_out + (int64_t) (qh * G + j) * chunks + chunk)[e % CW] =
            reinterpret_cast<const uint4*>(&sm.control[j])[e % CW];
    }
    uint4* qd = reinterpret_cast<uint4*>(qk_out + (int64_t) qh * chunks + chunk);
    const uint4* qs4 = reinterpret_cast<const uint4*>(&sm.qk);
#pragma unroll
    for (int i = tid; i < (int) (sizeof(QkChunk) / 16); i += NTH) qd[i] = qs4[i];
}

// ---------------------------------------------------------------- the recurrence
// Block (value head, DV-column stripe): DV / 8 consumer warps, warp w owning value columns 8 w .. 8 w + 7 of the
// stripe and all 128 key rows of the state in its MMA accumulators, and one producer warp that streams the chunks
// through a ring of stages (the q/k and control packets by cp.async, the values through the conv).  A consumer never
// waits on another: the state goes from accumulator to MMA operand by movmatrix transposes and the 16 x 16 products
// gather their operand rows by shuffles, so a chunk has no block barrier.  The stripe width comes from a cost model
// of the 5090 (pick_stripe).  Pipeline, warp-local state and stripe cost model adapted from ninfer (Neroued and
// contributors), src/ops/linear_attention/gated_delta_net/recurrence/rtx5090/chunk_recurrence.cuh and
// recurrence/rtx5090/plan.cpp, Apache-2.0: see THIRD_PARTY_LICENSES.
constexpr int ST = 4;   // ring stages
struct alignas(16) QkTile {
    __nv_bfloat16 q[CK * S];
    __nv_bfloat16 k[CK * S];
};
struct alignas(16) ControlTile {   // Control without its padding
    float solve[CK * CK];
    float mqk[CK * CK];
    float prefix[CK];
    float suffix[CK];
};
static_assert(sizeof(QkTile) == sizeof(QkChunk) && sizeof(ControlTile) == 2176, "tile sizes");
template <class In, int DV> struct alignas(16) Stage {
    QkTile qk;
    ControlTile control;
    In value[CK * DV];   // the stripe's conv inputs, [token][column] swizzled by value_index
};
template <class In, int DV> struct ChunkShared {
    Stage<In, DV> stage[ST];
    uint64_t full[ST], empty[ST];
};
// a warp's float2 reads of 8 rows x its 8 columns spread over the banks
template <int DV> __device__ __forceinline__ int value_index(int row, int col) {
    if constexpr (DV >= 32) return row * DV + (col ^ ((row & 3) * 8));
    else if constexpr (DV == 16) return row * DV + (col ^ (((row >> 1) & 1) * 8));
    else return row * DV + col;
}

__device__ __forceinline__ void mbar_init(uint64_t* b, unsigned count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_addr(b)), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* b, unsigned parity) {
    asm volatile("{\n"
                 ".reg .pred done;\n"
                 "wait_%=:\n"
                 "mbarrier.try_wait.parity.shared::cta.b64 done, [%0], %1;\n"
                 "@!done bra wait_%=;\n"
                 "}" ::"r"(smem_addr(b)),
                 "r"(parity)
                 : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(smem_addr(b)) : "memory");
}
__device__ __forceinline__ void mbar_arrive_cp_async(uint64_t* b) {
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(smem_addr(b)) : "memory");
}
__device__ __forceinline__ unsigned movmatrix_t(unsigned pair) {
    unsigned v;
    asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(v) : "r"(pair));
    return v;
}
// The 8 x 8 transpose of an accumulator pair, FP32 kept: the two 16-bit halves move separately.  Lane (g, t) holding
// X[g][2t], X[g][2t+1] gets X[2t][g] (lo) and X[2t+1][g] (hi).
__device__ __forceinline__ void transpose_fp32(float x, float y, float& lo, float& hi) {
    const unsigned a = __float_as_uint(x), b = __float_as_uint(y);
    const unsigned low = movmatrix_t(__byte_perm(a, b, 0x5410)), high = movmatrix_t(__byte_perm(a, b, 0x7632));
    lo = __uint_as_float(__byte_perm(low, high, 0x5410));
    hi = __uint_as_float(__byte_perm(low, high, 0x7632));
}

__device__ __forceinline__ void load_bf16_a(const __nv_bfloat16* p, int k, int lane, unsigned (&a)[4]) {
    ldsm_x4(a[0], a[1], a[2], a[3], smem_addr(p + vector_index((lane & 7) + ((lane >> 3) & 1) * 8, k + (lane >> 4) * 8)));
}
__device__ __forceinline__ void load_bf16_at(const __nv_bfloat16* p, int key, int lane, unsigned (&a)[4]) {
    ldsm_x4_t(a[0], a[1], a[2], a[3], smem_addr(p + vector_index((lane & 7) + (lane >> 4) * 8, key + ((lane >> 3) & 1) * 8)));
}
// acc += M[16 x 16] x X[16 x 8], X in accumulator layout (lane (g, t): rows g and g + 8, columns 2t and 2t + 1),
// M in TF32 A-fragment order (fragment_index).  The B operand is X transposed with FP32 kept, the inner coordinate in
// the order 2t, 2t + 1 that M's fragments follow.
__device__ __forceinline__ void matrix_x(float (&acc)[4], const float* m, const float (&x)[4], int lane) {
    float lo0, hi0, lo1, hi1;
    transpose_fp32(x[0], x[1], lo0, hi0);
    transpose_fp32(x[2], x[3], lo1, hi1);
    const uint4 a0 = *reinterpret_cast<const uint4*>(m + lane * 4), a1 = *reinterpret_cast<const uint4*>(m + (32 + lane) * 4);
    mma_tf32(acc, a0.x, a0.y, a0.z, a0.w, __float_as_uint(lo0), __float_as_uint(hi0));
    mma_tf32(acc, a1.x, a1.y, a1.z, a1.w, __float_as_uint(lo1), __float_as_uint(hi1));
}

// The producer only copies: the q/k and control packets and the stripe's raw value rows (zero past T).
template <class In, int HV, int DV>
__device__ __forceinline__ void produce(ChunkShared<In, DV>& sm, const In* __restrict__ qkv, int64_t C, const QkChunk* __restrict__ qk,
                                        const Control* __restrict__ ctl, int head, int vstart, int first, int stride, int chunks, int T, int lane) {
    // ADAPTED: [first, first + chunks) of the ``stride`` chunks the prepare kernel laid down for the whole slice (a slice cut where a state is kept)
    constexpr int PER_ROW = DV * (int) sizeof(In) / 16, EL = 16 / (int) sizeof(In);   // 16-byte pieces a row, values a piece
    const QkChunk* qsrc = qk + (int64_t) (head / (HV / HK)) * stride + first;   // ADAPTED: value head h reads key head h / G
    const Control* csrc = ctl + (int64_t) head * stride + first;
    const In* vsrc = qkv + 2 * HK * S + head * S + vstart;
    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int slot = chunk % ST;
        if (chunk >= ST) mbar_wait(&sm.empty[slot], ((chunk / ST) - 1) & 1);
        Stage<In, DV>& st = sm.stage[slot];
        const uint4* qs = reinterpret_cast<const uint4*>(qsrc + chunk);
        uint4* qd = reinterpret_cast<uint4*>(&st.qk);
#pragma unroll
        for (int i = lane; i < (int) (sizeof(QkTile) / 16); i += 32) cp16(qd + i, qs + i, 16);
        const uint4* cs = reinterpret_cast<const uint4*>(csrc + chunk);
        uint4* cd = reinterpret_cast<uint4*>(&st.control);
#pragma unroll
        for (int i = lane; i < (int) (sizeof(ControlTile) / 16); i += 32) cp16(cd + i, cs + i, 16);
#pragma unroll
        for (int i = lane; i < CK * PER_ROW; i += 32) {
            const int row = i / PER_ROW, col = (i % PER_ROW) * EL, t = chunk * CK + row;
            cp16(st.value + value_index<DV>(row, col), vsrc + (int64_t) (t < T ? t : 0) * C + col, t < T ? 16 : 0);
        }
        mbar_arrive_cp_async(&sm.full[slot]);
    }
}

__device__ __forceinline__ float2 ld2(const float* p) { return *reinterpret_cast<const float2*>(p); }
__device__ __forceinline__ float2 ld2(const __nv_bfloat16* p) { return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(p)); }

// The consumers convolve their own values: lane (g, t) the rows g and g + 8 of its columns 2t, 2t + 1, from the rows
// g - 3 .. g and g + 5 .. g + 8; the rows before the chunk are the previous chunk's 13 .. 15 (lanes g = 5 .. 7 keep
// their row g + 8), or the history before the first.
template <class In, int HV, int DV>
__device__ __forceinline__ void consume(ChunkShared<In, DV>& sm, float* __restrict__ state, const float* __restrict__ hist,
                                        const float* __restrict__ conv_w, __nv_bfloat16* __restrict__ y, int head, int vstart,
                                        int chunks, int T, int warp, int lane) {
    constexpr int MT = S / 16;   // key tiles
    const int g = lane / 4, t = lane & 3;
    float* const sh = state + (size_t) head * S * S;   // ADAPTED: flliper's state[value head][value][key]
    const float scale = rsqrtf((float) S);
    const int col = warp * 8 + t * 2;
    float st[MT][4];   // S[key][value] tiles as MMA accumulators
#pragma unroll
    for (int m = 0; m < MT; ++m) {
        const int key = m * 16 + g, v = vstart + col;
        st[m][0] = sh[v * S + key]; st[m][1] = sh[(v + 1) * S + key];
        st[m][2] = sh[v * S + key + 8]; st[m][3] = sh[(v + 1) * S + key + 8];
    }
    const int ch = 2 * HK * S + head * S + vstart + col;
    float w0[4], w1[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) { w0[i] = conv_w[ch * 4 + i]; w1[i] = conv_w[(ch + 1) * 4 + i]; }
    float2 last = g >= 5 ? make_float2(hist[ch * 3 + g - 5], hist[(ch + 1) * 3 + g - 5]) : make_float2(0.0f, 0.0f);
    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int slot = chunk % ST;
        float2 prev[3];
#pragma unroll
        for (int i = 0; i < 3; ++i)
            prev[i] = make_float2(__shfl_sync(0xffffffffu, last.x, (5 + i) * 4 + t), __shfl_sync(0xffffffffu, last.y, (5 + i) * 4 + t));
        mbar_wait(&sm.full[slot], (chunk / ST) & 1);
        const Stage<In, DV>& sg = sm.stage[slot];
        const ControlTile& p = sg.control;
        float hist_acc[4] = {}, pred[4] = {};
        // pred = K S and hist = Q S (BF16 MMA, the state rounded to BF16 as their shared B operand)
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            unsigned ka[4], qa[4];
            load_bf16_a(sg.qk.k, m * 16, lane, ka);
            load_bf16_a(sg.qk.q, m * 16, lane, qa);
            const unsigned b0 = movmatrix_t(pack_bf16x2(st[m][0], st[m][1]));
            const unsigned b1 = movmatrix_t(pack_bf16x2(st[m][2], st[m][3]));
            mma_bf16(pred, ka[0], ka[1], ka[2], ka[3], b0, b1);
            mma_bf16(hist_acc, qa[0], qa[1], qa[2], qa[3], b0, b1);
        }
        // the values: the conv of rows g and g + 8
        float2 x[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int row = g - 3 + i;
            x[i] = row >= 0 ? ld2(sg.value + value_index<DV>(row, col)) : row == -3 ? prev[0] : row == -2 ? prev[1] : prev[2];
            x[4 + i] = ld2(sg.value + value_index<DV>(g + 5 + i, col));
        }
        last = x[7];
        const bool live0 = chunk * CK + g < T, live1 = chunk * CK + g + 8 < T;
        const float v00 = live0 ? conv_silu<In>(x[0].x, x[1].x, x[2].x, x[3].x, w0) : 0.0f;
        const float v01 = live0 ? conv_silu<In>(x[0].y, x[1].y, x[2].y, x[3].y, w1) : 0.0f;
        const float v10 = live1 ? conv_silu<In>(x[4].x, x[5].x, x[6].x, x[7].x, w0) : 0.0f;
        const float v11 = live1 ? conv_silu<In>(x[4].y, x[5].y, x[6].y, x[7].y, w1) : 0.0f;
        // residual R = V - diag(prefix) K S
        const float r[4] = {v00 - p.prefix[g] * pred[0], v01 - p.prefix[g] * pred[1],
                            v10 - p.prefix[g + 8] * pred[2], v11 - p.prefix[g + 8] * pred[3]};
        // Delta = solve R
        float d[4] = {};
        matrix_x(d, p.solve, r, lane);
        // out = diag(prefix) Q S + mqk Delta
        hist_acc[0] *= p.prefix[g]; hist_acc[1] *= p.prefix[g];
        hist_acc[2] *= p.prefix[g + 8]; hist_acc[3] *= p.prefix[g + 8];
        matrix_x(hist_acc, p.mqk, d, lane);
        {
            const int t0 = chunk * CK + g;
            __nv_bfloat16* o = y + ((int64_t) t0 * HV + head) * S + vstart + col;
            if (t0 < T) *reinterpret_cast<__nv_bfloat162*>(o) = __floats2bfloat162_rn(hist_acc[0] * scale, hist_acc[1] * scale);
            if (t0 + 8 < T)
                *reinterpret_cast<__nv_bfloat162*>(o + (int64_t) 8 * HV * S) = __floats2bfloat162_rn(hist_acc[2] * scale, hist_acc[3] * scale);
        }
        // S = decay S + K^T diag(suffix) Delta; the state stays FP32, Delta goes to BF16 for this product only
        const unsigned db0 = movmatrix_t(pack_bf16x2(d[0] * p.suffix[g], d[1] * p.suffix[g]));
        const unsigned db1 = movmatrix_t(pack_bf16x2(d[2] * p.suffix[g + 8], d[3] * p.suffix[g + 8]));
        const float decay = p.prefix[CK - 1];
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            st[m][0] *= decay; st[m][1] *= decay; st[m][2] *= decay; st[m][3] *= decay;
            unsigned af[4];
            load_bf16_at(sg.qk.k, m * 16, lane, af);
            mma_bf16(st[m], af[0], af[1], af[2], af[3], db0, db1);
        }
        __syncwarp();
        if (lane == 0) mbar_arrive(&sm.empty[slot]);
    }
#pragma unroll
    for (int m = 0; m < MT; ++m) {
        const int key = m * 16 + g, v = vstart + col;
        sh[v * S + key] = st[m][0]; sh[(v + 1) * S + key] = st[m][1];
        sh[v * S + key + 8] = st[m][2]; sh[(v + 1) * S + key + 8] = st[m][3];
    }
}

template <class In, int HV, int DV>
__global__ void __launch_bounds__((DV / 8 + 1) * 32) gdn_chunk_kernel(float* __restrict__ state, const float* __restrict__ hist,
                                                                     const In* __restrict__ qkv, int64_t C,
                                                                     const float* __restrict__ conv_w,
                                                                     const QkChunk* __restrict__ qk,
                                                                     const Control* __restrict__ ctl, int first, int stride,
                                                                     __nv_bfloat16* __restrict__ y, int T) {
    constexpr int NC = DV / 8;   // consumer warps
    extern __shared__ __align__(16) unsigned char backing[];
    auto& sm = *reinterpret_cast<ChunkShared<In, DV>*>(backing);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int head = blockIdx.x / (S / DV), vstart = (blockIdx.x % (S / DV)) * DV;
    const int chunks = (T + CK - 1) / CK;
    if (threadIdx.x == 0) {
#pragma unroll
        for (int i = 0; i < ST; ++i) {
            mbar_init(&sm.full[i], 32);   // the producer's cp.async arrivals
            mbar_init(&sm.empty[i], NC);
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    if (warp == NC) produce<In, HV, DV>(sm, qkv, C, qk, ctl, head, vstart, first, stride, chunks, T, lane);
    else consume<In, HV, DV>(sm, state, hist, conv_w, y, head, vstart, chunks, T, warp, lane);
}

__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + __expf(-x)); }

// The output norm rmsnorm(o) * gamma * act(z) over each head's 128 columns, a block per token over all its heads. A warp takes a head at a time, lane l holding columns l, l + 32, l + 64 and
// l + 96; the sum of squares adds the four 32-column warp sums in order. ADAPTED: the BF16 form alone (NormOut::Bf16) without the row's largest value; z's row stride is the caller's.
constexpr int kNormWarps = 16;
template <class In, bool Silu, int HV>
__global__ void __launch_bounds__(kNormWarps * 32) gdn_out_norm_token_kernel(const In* __restrict__ z, int64_t ldz,
                                                                            const float* __restrict__ gamma, float eps,
                                                                            const __nv_bfloat16* __restrict__ y,
                                                                            __nv_bfloat16* __restrict__ yn16) {
    constexpr int kNormHeads = (HV + kNormWarps - 1) / kNormWarps;
    const int64_t t = blockIdx.x;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
#pragma unroll
    for (int i = 0; i < kNormHeads; ++i) {
        const int head = warp + i * kNormWarps;
        if (head >= HV) break;
        const size_t base = (size_t) t * HV * S + (size_t) head * S;
        const In* zr = z + t * ldz + head * S;
        float oc[4], w[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            oc[k] = __bfloat162float(y[base + lane + 32 * k]);
            float sp = oc[k] * oc[k];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sp += __shfl_xor_sync(0xffffffffu, sp, o);
            w[k] = sp;
        }
        const float ss = w[0] + w[1] + w[2] + w[3];
        const float inv = rsqrtf(ss / (float) S + eps);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int col = lane + 32 * k;
            const float zv = ld1(zr + col);
            yn16[base + col] = __float2bfloat16_rn(oc[k] * inv * gamma[col] * (Silu ? zv * sigm(zv) : sigm(zv)));
        }
    }
}

}  // namespace
}  // namespace basalt::kernels::gdn_prompt

// ======================================== OURS (flliper): the tvm-ffi launchers ========================================
namespace {

namespace gp = basalt::kernels::gdn_prompt;
constexpr int GHV = 48, GDV = 32;   // the model's value heads; the stripe Basalt's cost model picks for 48 heads on the 5090's 170 SMs (579 ns a 16-token chunk, 884 at 64 columns, 1298 at 16)

template <typename T>
T* gat(tvm::ffi::TensorView t) {   // the view's first element (a DLPack view may carry its offset in byte_offset)
  return reinterpret_cast<T*>(static_cast<char*>(t.data_ptr()) + t.byte_offset());
}
void g_bf16_rows(tvm::ffi::TensorView t, int64_t rows, int64_t cols, const char* what) {
  using namespace host;
  RuntimeCheck(t.device().device_type == kDLCUDA && t.dtype().code == kDLBfloat && t.dtype().bits == 16, what, " must be a bf16 CUDA tensor");
  RuntimeCheck(t.ndim() == 2 && t.size(0) == rows && t.size(1) == cols && t.stride(1) == 1, what, " must be [rows, cols] with unit column stride");
}
void g_f32(tvm::ffi::TensorView t, int64_t n, const char* what) {
  using namespace host;
  int64_t have = 1;
  for (int i = 0; i < t.ndim(); ++i) have *= t.size(i);
  RuntimeCheck(t.device().device_type == kDLCUDA && t.dtype().code == kDLFloat && t.dtype().bits == 32 && t.is_contiguous() && have == n, what, " must be contiguous float32 of ", n, " values");
}

/// Bytes of the packets of ``rows`` tokens (16 key heads' q / k and 48 value heads' solves a 16-token chunk).
int64_t gdn_prompt_work_bytes(int64_t rows) {
  const int64_t chunks = (rows + gp::CK - 1) / gp::CK;
  return chunks * (int64_t) (gp::HK * sizeof(gp::QkChunk) + (size_t) GHV * sizeof(gp::Control));
}

/// Kernel 1 over a whole slice: ``qkv`` bf16 [rows, 10240] (q | k | v, any row stride) after ``hist`` fp32 [10240, 3] (oldest first), ``a`` / ``b`` bf16 [rows, 48] (the decay and step logits),
/// ``w`` the conv's taps fp32 [10240, 4], ``a_log`` / ``dt`` fp32 [48] -> the packets in ``work``.
void gdn_prompt_prepare(tvm::ffi::TensorView qkv, tvm::ffi::TensorView hist, tvm::ffi::TensorView a, tvm::ffi::TensorView b, tvm::ffi::TensorView w, tvm::ffi::TensorView a_log,
                        tvm::ffi::TensorView dt, double eps, tvm::ffi::TensorView work) {
  using namespace host;
  constexpr int64_t C = gp::conv_channels<GHV>();
  const int64_t rows = qkv.size(0);
  g_bf16_rows(qkv, rows, C, "qkv");
  g_bf16_rows(a, rows, GHV, "a");
  g_bf16_rows(b, rows, GHV, "b");
  RuntimeCheck(a.stride(0) == b.stride(0), "a and b must have one row stride");
  g_f32(hist, C * 3, "hist");
  g_f32(w, C * 4, "w");
  g_f32(a_log, GHV, "a_log");
  g_f32(dt, GHV, "dt");
  RuntimeCheck(work.is_contiguous() && work.size(0) * (work.dtype().bits / 8) >= gdn_prompt_work_bytes(rows), "work is too small");
  RuntimeCheck(reinterpret_cast<uintptr_t>(gat<char>(work)) % 256 == 0 && reinterpret_cast<uintptr_t>(gat<char>(w)) % 16 == 0, "work must be 256-byte aligned, w 16-byte");
  if (rows <= 0) return;
  const int64_t chunks = (rows + gp::CK - 1) / gp::CK;
  auto* qk = reinterpret_cast<gp::QkChunk*>(gat<char>(work));
  auto* ctl = reinterpret_cast<gp::Control*>(qk + (int64_t) gp::HK * chunks);
  const cudaStream_t st = LaunchKernel::resolve_device(qkv.device());
  gp::gdn_prepare_kernel<__nv_bfloat16, GHV><<<dim3((unsigned) (gp::HK * chunks)), dim3(gp::NTH), 0, st>>>(
      gat<const float>(hist), gat<const __nv_bfloat16>(qkv), (int64_t) qkv.stride(0), gat<const float>(w), gat<const __nv_bfloat16>(a), gat<const __nv_bfloat16>(b), (int64_t) a.stride(0),
      gat<const float>(a_log), gat<const float>(dt), (float) eps, (int) rows, qk, ctl);
  RuntimeDeviceCheck(cudaGetLastError());
}

/// Kernel 2 over rows [at, at + rows) of a slice of ``total`` rows (``at`` on the 16-token grid): ``qkv`` / ``hist`` are THIS part's rows and the three before them; ``state`` fp32 [48, 128, 128]
/// (value head, value, key) in place; ``y`` bf16 [rows, 6144] = state . q / sqrt(128) before the norm.
void gdn_prompt_recur(tvm::ffi::TensorView qkv, tvm::ffi::TensorView hist, tvm::ffi::TensorView w, tvm::ffi::TensorView work, int64_t at, int64_t total, tvm::ffi::TensorView state,
                      tvm::ffi::TensorView y) {
  using namespace host;
  constexpr int64_t C = gp::conv_channels<GHV>();
  const int64_t rows = qkv.size(0);
  g_bf16_rows(qkv, rows, C, "qkv");
  g_f32(hist, C * 3, "hist");
  g_f32(w, C * 4, "w");
  g_f32(state, (int64_t) GHV * gp::S * gp::S, "state");
  g_bf16_rows(y, rows, (int64_t) GHV * gp::S, "y");
  RuntimeCheck(y.is_contiguous(), "y must be contiguous");
  RuntimeCheck(at >= 0 && at % gp::CK == 0 && at + rows <= total && (at + rows == total || rows % gp::CK == 0), "a part must lie on the 16-token grid of its slice");
  RuntimeCheck((reinterpret_cast<uintptr_t>(gat<char>(qkv)) | (uintptr_t) (qkv.stride(0) * 2)) % 16 == 0 && reinterpret_cast<uintptr_t>(gat<char>(work)) % 256 == 0,
               "the rows must lie on 16 bytes, work on 256");
  if (rows <= 0) return;
  const int64_t stride = (total + gp::CK - 1) / gp::CK;
  const auto* qk = reinterpret_cast<const gp::QkChunk*>(gat<const char>(work));
  const auto* ctl = reinterpret_cast<const gp::Control*>(qk + (int64_t) gp::HK * stride);
  const cudaStream_t st = LaunchKernel::resolve_device(qkv.device());
  gp::gdn_chunk_kernel<__nv_bfloat16, GHV, GDV><<<dim3(GHV * (gp::S / GDV)), dim3((GDV / 8 + 1) * 32), sizeof(gp::ChunkShared<__nv_bfloat16, GDV>), st>>>(
      gat<float>(state), gat<const float>(hist), gat<const __nv_bfloat16>(qkv), (int64_t) qkv.stride(0), gat<const float>(w), qk, ctl, (int) (at / gp::CK), (int) stride, gat<__nv_bfloat16>(y),
      (int) rows);
  RuntimeDeviceCheck(cudaGetLastError());
}

/// Kernel 3: ``out`` bf16 [rows, 6144] = rmsnorm(y) (per head, eps) * gamma fp32 [128] * act(z), z bf16 [rows, 6144] (any row stride).
void gdn_prompt_norm(tvm::ffi::TensorView y, tvm::ffi::TensorView z, tvm::ffi::TensorView gamma, double eps, bool silu, tvm::ffi::TensorView out) {
  using namespace host;
  const int64_t rows = y.size(0), V = (int64_t) GHV * gp::S;
  g_bf16_rows(y, rows, V, "y");
  g_bf16_rows(z, rows, V, "z");
  g_bf16_rows(out, rows, V, "out");
  RuntimeCheck(y.is_contiguous() && out.is_contiguous(), "y and out must be contiguous");
  g_f32(gamma, gp::S, "gamma");
  if (rows <= 0) return;
  const cudaStream_t st = LaunchKernel::resolve_device(y.device());
  constexpr int64_t kMax = 65535;
  for (int64_t r = 0; r < rows; r += kMax) {
    const dim3 grid((unsigned) std::min<int64_t>(kMax, rows - r));
    const auto go = [&](auto kernel) {
      kernel<<<grid, dim3(gp::kNormWarps * 32), 0, st>>>(gat<const __nv_bfloat16>(z) + r * z.stride(0), (int64_t) z.stride(0), gat<const float>(gamma), (float) eps,
                                                        gat<const __nv_bfloat16>(y) + r * V, gat<__nv_bfloat16>(out) + r * V);
    };
    if (silu) go(gp::gdn_out_norm_token_kernel<__nv_bfloat16, true, GHV>);
    else go(gp::gdn_out_norm_token_kernel<__nv_bfloat16, false, GHV>);
  }
  RuntimeDeviceCheck(cudaGetLastError());
}

}  // namespace
