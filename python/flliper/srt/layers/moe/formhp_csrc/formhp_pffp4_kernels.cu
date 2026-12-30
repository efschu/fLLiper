// SPDX-License-Identifier: MIT AND Apache-2.0
//
// formhp_pffp4_kernels.cu - Form B prefill (formhp-pffp4-1026): the streamed cold experts of a prefill window computed
// STRAIGHT FROM THEIR NVFP4 BYTES (ggml block layout, the CPU tier's arena layout = the ring slot's bytes) on the FP4
// block-scaled tensor cores of the host card (sm_120a, RTX 5090) -- no ggml -> Marlin conversion per wave.
//
// Adopted from Basalt, https://github.com/jesdga95/basalt @ 31aacda2, src/prefill/fp4/moe_fp4.cu
// Copyright (c) 2026 Jesus Gulfo, MIT License:
//
//   Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
//   documentation files (the "Software"), to deal in the Software without restriction, including without limitation
//   the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and
//   to permit persons to whom the Software is furnished to do so, subject to the following conditions: The above
//   copyright notice and this permission notice shall be included in all copies or substantial portions of the
//   Software.  THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT
//   LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT
//   SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION
//   OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
//   DEALINGS IN THE SOFTWARE.
//
// Basalt's file in turn adapts the block-scaled MMA wrapper and the tile structure (64-token tiles x 128 weight rows,
// eight warps, activation fragments through ldmatrix, scale registers per 64-wide K step) from Infernix's grouped NVFP4
// GEMM (https://github.com/Wallawalla47/Infernix, src/ops/offloaded_sparse_moe/cuda/wide_expert.cuh,
// src/ops/common/mma.cuh), Ian Ranson and the Infernix contributors, Apache License 2.0
// (http://www.apache.org/licenses/LICENSE-2.0).
//
// UNCHANGED from Basalt (same instructions, same order, so the same bits per row): the activation quantiser
// (quantize_kernel: token scale g = amax / (6 x 448), UE4M3 scale per 16 values, E2M1 codes RN-even satfinite), the
// GEMM main loop (cp.async 4-stage pipeline, ldmatrix A fragments, `mma kind::mxf4nvf4 ... m16n8k64` with 4 UE4M3 scales
// per k64, fp32 accumulate), the gate/up SwiGLU epilogue (swiglu_tail: h = s_down * silu(s_gate g) * (s_up u)).
// The weight blocks are read in place: B row = (cols / 64) x 36 bytes, 4 UE4M3 scales then 32 code bytes -- exactly the
// ggml NVFP4 block the CPU tier's ExpertGGML holds (gu = [gate rows; up rows], down), so a ring slot needs no adapter.
//
// CHANGED against Basalt (the integration, not the arithmetic):
//   * experts are addressed by per-expert DEVICE pointer arrays (gate/up and down separately: a ring slot may hold them in
//     one blob or two tensors) and a device float4 tail array {s_gate, s_up, s_down, 0} -- Basalt: blob[16] kernel params
//     + an in-blob tail; there is no 16-expert launch limit here;
//   * the grouping (count / scan / place, Basalt moe_fused.cu count_kernel / scan_kernel / place_kernel, same file family,
//     same license) runs on the device from the window's routing (slot -1 = not this wave) and builds a FLAT list of
//     128-row block pairs, so no host read of the bounds is needed (Basalt reads bounds_host); grids are sized by the upper
//     bound rows <= tokens x min(k, n) and surplus blocks return at once;
//   * the token-plane quantiser also reads BF16 input (the window's h) directly;
//   * the down product does not store per-row results (Basalt: dm[row][N], combined later) but adds
//     weight x row into the window's fp32 output row of its token with float2 atomics (the combine). The per-row values are
//     Basalt's bits; only the order of the <= k adds per output element is not fixed (fp32 rounding of the sum).
//
// Built for sm_86 AND sm_120a; on sm_86 (and any device without the FP4 MMA) the kernels are empty and
// formhp_pffp4_device_supported() says no -- the Python side then keeps the convert + Marlin path, named.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#if defined(__CUDA_ARCH__) && defined(__CUDA_ARCH_FEAT_SM120_ALL)
#define FORMHP_PFFP4_DEVICE 1
#else
#define FORMHP_PFFP4_DEVICE 0
#endif

namespace {

constexpr int kTileTokens = 64;
constexpr int kRowsPerBlock = 128;
constexpr int kKTile = 128;                             // values per pipeline stage
constexpr int kStages = 4;
constexpr int kACodeBytes = kTileTokens * kKTile / 2;   // 4096
constexpr int kAScaleBytes = kTileTokens * kKTile / 16; // 512
constexpr int kAStage = kACodeBytes + kAScaleBytes;     // 4608
constexpr int kBRowBytes = kKTile / 64 * 36;            // 72
constexpr int kBStage = kRowsPerBlock * kBRowBytes;     // 9216
constexpr int kBlockTiles = 2;                          // 64-token tiles per GEMM block
constexpr int kBlockRows = kBlockTiles * kTileTokens;   // 128
constexpr int kSmem = kStages * (kBlockTiles * kAStage + kBStage);
constexpr int kThreads = 256;
constexpr int kMaxWave = 1024;                          // experts of one wave (one scan block)

// the geometry of this model (Basalt: N = 2560, 640): checked by the host entry points
constexpr int kHidden = 2560;
constexpr int kInter = 640;

// -------------------------------------------------------------------------------------------------- the device tables
// Inside the wave workspace (formhp_pffp4_ws_bytes): per expert cnt / off(+1) / fill / toff(+1) / poff(+1), the pair list,
// row -> token, row -> weight, H (fp32 [rows][640]), the tiled H planes and their token scales.
struct Tables {
    int32_t *cnt, *off, *fill, *toff, *poff;
    int2* pairs;        // {expert, 128-row block index inside the expert}, in expert order
    int32_t* ids;       // row -> token (absolute, into the token planes and the output)
    float* wts;         // row -> routing weight
};

__host__ __device__ inline size_t al256(size_t v) { return (v + 255) & ~(size_t) 255; }
__host__ __device__ inline int64_t pairs_ub(int64_t rows_ub, int n) { return (rows_ub + kBlockRows - 1) / kBlockRows + n; }
__host__ __device__ inline int64_t tiles_ub(int64_t rows_ub, int n) { return (rows_ub + kTileTokens - 1) / kTileTokens + n; }
__host__ __device__ inline size_t a4h_bytes(int64_t rows_ub, int n) {
    return (size_t) tiles_ub(rows_ub, n) * (size_t) (kInter / kKTile) * kAStage;
}

struct WsLayout {
    size_t cnt, off, fill, toff, poff, pairs, ids, wts, h, a4h, gsh, total;
};
__host__ inline WsLayout ws_layout(int64_t rows_ub, int n) {
    WsLayout L{};
    size_t o = 0;
    L.cnt = o;   o += al256((size_t) n * 4);
    L.off = o;   o += al256((size_t) (n + 1) * 4);
    L.fill = o;  o += al256((size_t) n * 4);
    L.toff = o;  o += al256((size_t) (n + 1) * 4);
    L.poff = o;  o += al256((size_t) (n + 1) * 4);
    L.pairs = o; o += al256((size_t) pairs_ub(rows_ub, n) * 8);
    L.ids = o;   o += al256((size_t) rows_ub * 4);
    L.wts = o;   o += al256((size_t) rows_ub * 4);
    L.h = o;     o += al256((size_t) rows_ub * kInter * 4);
    L.a4h = o;   o += al256(a4h_bytes(rows_ub, n));
    L.gsh = o;   o += al256((size_t) tiles_ub(rows_ub, n) * kTileTokens * 4);
    L.total = o;
    return L;
}

#if FORMHP_PFFP4_DEVICE
__device__ __forceinline__ uint32_t smem_addr(const void* p) { return (uint32_t) __cvta_generic_to_shared(p); }

__device__ __forceinline__ void ldmatrix_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

// c += A (16 tokens x 64 values, E2M1 with a UE4M3 scale per 16) * B (64 x 8 weight rows, same format)
__device__ __forceinline__ void mma_fp4(float* c, const unsigned* a, unsigned b0, unsigned b1, unsigned sfa,
                                        unsigned sfb) {
    constexpr unsigned short kId = 0;
    asm volatile("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa), "h"(kId), "h"(kId),
                   "r"(sfb), "h"(kId), "h"(kId));
}

__device__ __forceinline__ void cp_async8(void* dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(smem_addr(dst)), "l"(src));
}
__device__ __forceinline__ void cp_async16(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_addr(dst)), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

// the byte of a 64-byte tile row holding logical byte lb of row rr (Basalt swz)
__device__ __forceinline__ int swz(int rr, int lb) { return (((lb >> 4) ^ ((rr >> 1) & 3)) << 4) + (lb & 15); }

// exclusive prefix sum over the block (blockDim a multiple of 32); *total = the block's sum (Basalt moe_fused.cu)
__device__ int block_excl_sum(int v, int* total, int* sh) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    int x = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) sh[w] = x;
    __syncthreads();
    if (w == 0) {
        int s = lane < nw ? sh[lane] : 0;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, s, o);
            if (lane >= o) s += y;
        }
        sh[lane] = s;
    }
    __syncthreads();
    const int r = x - v + (w > 0 ? sh[w - 1] : 0);
    *total = sh[nw - 1];
    __syncthreads();
    return r;
}

template <typename T> __device__ __forceinline__ void load16(const T* p, float* v);
template <> __device__ __forceinline__ void load16<float>(const float* p, float* v) {
    const float4* q = (const float4*) p;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float4 t = q[i];
        v[4 * i] = t.x; v[4 * i + 1] = t.y; v[4 * i + 2] = t.z; v[4 * i + 3] = t.w;
    }
}
template <> __device__ __forceinline__ void load16<__nv_bfloat16>(const __nv_bfloat16* p, float* v) {
    const uint4* q = (const uint4*) p;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint4 t = q[i];
        const uint32_t w[4] = {t.x, t.y, t.z, t.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {   // bf16 -> fp32 is exact: the bits move up 16
            v[8 * i + 2 * j] = __uint_as_float(w[j] << 16);
            v[8 * i + 2 * j + 1] = __uint_as_float(w[j] & 0xffff0000u);
        }
    }
}
#endif  // FORMHP_PFFP4_DEVICE

// ------------------------------------------------------------------------------------------------- grouping (device)
__global__ void count_kernel(const int32_t* __restrict__ slots, int64_t n_lookups, int E, int32_t* __restrict__ cnt) {
#if FORMHP_PFFP4_DEVICE
    extern __shared__ int32_t hist[];
    for (int e = threadIdx.x; e < E; e += blockDim.x) hist[e] = 0;
    __syncthreads();
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n_lookups; i += (int64_t) gridDim.x * blockDim.x) {
        const int e = slots[i];
        if ((unsigned) e < (unsigned) E) atomicAdd(&hist[e], 1);
    }
    __syncthreads();
    for (int e = threadIdx.x; e < E; e += blockDim.x)
        if (hist[e]) atomicAdd(&cnt[e], hist[e]);
#endif
}

// one block, a thread per expert (E <= kMaxWave): row offsets, 64-row tile offsets, 128-row pair offsets + the pair list
__global__ void scan_kernel(Tables tb, int E) {
#if FORMHP_PFFP4_DEVICE
    __shared__ int sh[32];
    const int e = threadIdx.x;
    const int c = e < E ? tb.cnt[e] : 0;
    const int nt = (c + kTileTokens - 1) / kTileTokens, np = (c + kBlockRows - 1) / kBlockRows;
    int rows = 0, tiles = 0, pairs = 0;
    const int o = block_excl_sum(c, &rows, sh);
    const int to = block_excl_sum(nt, &tiles, sh);
    const int po = block_excl_sum(np, &pairs, sh);
    if (e < E) {
        tb.off[e] = o;
        tb.fill[e] = o;
        tb.toff[e] = to;
        tb.poff[e] = po;
        for (int i = 0; i < np; ++i) tb.pairs[po + i] = make_int2(e, i);
    }
    if (e == 0) {
        tb.off[E] = rows;
        tb.toff[E] = tiles;
        tb.poff[E] = pairs;
    }
#endif
}

// lookup i = (token t, choice) of the window's [tokens][k] routing -> its row; row -> absolute token, routing weight
__global__ void place_kernel(const int32_t* __restrict__ slots, const float* __restrict__ w, int64_t n_lookups, int k,
                             int E, int64_t tok0, Tables tb) {
#if FORMHP_PFFP4_DEVICE
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_lookups) return;
    const int e = slots[i];
    if ((unsigned) e >= (unsigned) E) return;
    const int p = atomicAdd(&tb.fill[e], 1);
    tb.ids[p] = (int32_t) (tok0 + i / k);
    tb.wts[p] = w[i];
#endif
}

// ------------------------------------------------------------------------------------------------------- quantizer
// Basalt quantize_kernel, unchanged arithmetic. TOKENS: row r -> the token planes (codes [rows][cols/2], then scales
// [rows][cols/16], gs[r]); else row r of the wave's rows (r < off[n], read on the device) -> its expert's 64-row tile.
template <int NBL, bool TOKENS, typename XT>
__global__ void quantize_kernel(const XT* __restrict__ x, const int32_t* __restrict__ bounds,
                                const int32_t* __restrict__ tile_off, int n, uint8_t* __restrict__ a4,
                                float* __restrict__ gs, int cols, int64_t ld, int64_t rows) {
#if FORMHP_PFFP4_DEVICE
    const int lane = threadIdx.x & 31;
    const int64_t r = (int64_t) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (r >= rows) return;
    int64_t pos = r, tile = 0;
    int rr = 0;
    if (!TOKENS) {
        if (r >= bounds[n]) return;   // the grid is sized by the upper bound
        int lo = 0, hi = n;           // the segment: last j with bounds[j] <= r
        while (hi - lo > 1) {
            const int mid = (lo + hi) >> 1;
            if (bounds[mid] <= r) lo = mid; else hi = mid;
        }
        // (invariant bounds[lo] <= r < bounds[hi]: an empty expert, whose bound equals the next one's, is never chosen)
        pos = (int64_t) tile_off[lo] * kTileTokens + (r - bounds[lo]);
        tile = pos / kTileTokens;
        rr = (int) (pos % kTileTokens);
    }
    const int nkt = cols / kKTile, nb = cols / 16;
    const XT* xr = x + r * ld;
    float bm[NBL];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < NBL; ++i) {
        const int b = lane + 32 * i;
        float m = 0.0f;
        if (b < nb) {
            float v[16];
            load16<XT>(xr + 16 * b, v);
#pragma unroll
            for (int q = 0; q < 16; ++q) m = fmaxf(m, fabsf(v[q]));
        }
        bm[i] = m;
        amax = fmaxf(amax, m);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float g = amax * (1.0f / (6.0f * 448.0f));
    if (lane == 0) gs[pos] = g;
    const float inv_g = amax > 0.0f ? 1.0f / g : 0.0f;
    uint8_t* tbase = a4 + tile * ((int64_t) nkt * kAStage);
#pragma unroll
    for (int i = 0; i < NBL; ++i) {
        const int b = lane + 32 * i;
        if (b >= nb) continue;
        const __nv_fp8_storage_t sb = __nv_cvt_float_to_fp8(bm[i] * inv_g * (1.0f / 6.0f), __NV_SATFINITE, __NV_E4M3);
        const float sd = __half2float(__half(__nv_cvt_fp8_to_halfraw(sb, __NV_E4M3)));
        const float inv = sd > 0.0f ? 1.0f / (sd * g) : 0.0f;
        float v[16];
        load16<XT>(xr + 16 * b, v);
#pragma unroll
        for (int q = 0; q < 16; ++q) v[q] *= inv;
        uint32_t w[2] = {0, 0};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            unsigned short c;
            asm("{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, %2, %1; cvt.u16.u8 %0, t; }"
                : "=h"(c) : "f"(v[j]), "f"(v[j + 8]));
            w[j >> 2] |= (uint32_t) (c & 0xff) << (8 * (j & 3));
        }
        if (TOKENS) {
            *(uint2*) (a4 + r * (cols / 2) + 8 * b) = make_uint2(w[0], w[1]);
            a4[rows * (cols / 2) + r * nb + b] = (uint8_t) sb;
            continue;
        }
        const int kt = b / 8, lb = (b % 8) * 8;
        uint8_t* ktp = tbase + (int64_t) kt * kAStage;
        *(uint2*) (ktp + rr * 64 + swz(rr, lb)) = make_uint2(w[0], w[1]);
        ktp[kACodeBytes + rr * 8 + (b % 8)] = (uint8_t) sb;
    }
#else
    (void) x; (void) bounds; (void) tile_off; (void) n; (void) a4; (void) gs; (void) cols; (void) ld; (void) rows;
#endif
}

// ------------------------------------------------------------------------------------------------------------ GEMM
struct GemmArgs {
    const uint8_t* const* wptr;   // per expert: its matrix [w_rows][w_cols / 64][36] (device array of device pointers)
    const float4* tails;          // per expert {s_gate, s_up, s_down, 0} (SWIGLU)
    int w_rows, w_cols, half;
    const uint8_t* a4;            // tiles (down), or (GATHER) the token codes
    const uint8_t* a4s;           // GATHER: the token sub-block scales
    const float* gs;              // GATHER: per token; else per tile row
    Tables tb;
    int n;                        // experts of the wave (tb.poff[n] = the pairs, tb.off[n] = the rows)
    float* dst;                  // SWIGLU: H [rows][640]; COMBINE: the window's fp32 output [tokens][2560]
    int64_t ld_dst;
};

// The weight row behind B tile row sr of block rb: 128 consecutive rows, or (SWIGLU) the block's 64 gate rows and the
// 64 up rows of the same outputs (Basalt b_row / b_tile_row)
template <bool SWIGLU> __device__ __forceinline__ int64_t b_row(int rb, int sr, int half) {
    if (!SWIGLU) return (int64_t) rb * kRowsPerBlock + sr;
    return sr < 64 ? (int64_t) rb * 64 + sr : (int64_t) half + rb * 64 + (sr - 64);
}
template <bool SWIGLU> __device__ __forceinline__ int b_tile_row(int warp_n, int r) {
    if (!SWIGLU) return warp_n * 32 + r * 8;
    return r < 2 ? warp_n * 16 + r * 8 : 64 + warp_n * 16 + (r - 2) * 8;
}

#if FORMHP_PFFP4_DEVICE
// Basalt swiglu_tail (mmq::swiglu's fast-math instructions), unchanged
__device__ __forceinline__ float swiglu_tail(float g, float u, float4 s) {
    float g1, u1, t, e, d, rc, q, p, h;
    asm("mul.rn.ftz.f32 %0, %1, %2;" : "=f"(g1) : "f"(g), "f"(s.x));
    asm("mul.rn.ftz.f32 %0, %1, %2;" : "=f"(u1) : "f"(u), "f"(s.y));
    asm("mul.rn.ftz.f32 %0, %1, 0fBFB8AA3B;" : "=f"(t) : "f"(g1));
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(t));
    asm("add.rn.ftz.f32 %0, %1, 0f3F800000;" : "=f"(d) : "f"(e));
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(rc) : "f"(d));
    asm("mul.rn.ftz.f32 %0, %1, %2;" : "=f"(q) : "f"(g1), "f"(rc));
    asm("mul.rn.ftz.f32 %0, %1, %2;" : "=f"(p) : "f"(u1), "f"(q));
    asm("mul.rn.ftz.f32 %0, %1, %2;" : "=f"(h) : "f"(s.z), "f"(p));
    return h;
}

template <bool GATHER, bool SWIGLU>
__device__ __forceinline__ void load_stage(int stage, int kt, uint8_t* smem, const uint8_t* a_src, size_t tile_stride,
                                           int ntiles, const uint8_t* const* a_code, const int* a_dst,
                                           const uint8_t* a_scale, int s_dst, const uint8_t* w_src, size_t row_bytes,
                                           int rb, int half) {
    uint8_t* as = smem + stage * kBlockTiles * kAStage;
    uint8_t* bs = smem + kStages * kBlockTiles * kAStage + stage * kBStage;
    if (GATHER) {
#pragma unroll
        for (int i = 0; i < kBlockTiles * kTileTokens * 4 / kThreads; ++i)
            if (i < ntiles) cp_async16(as + a_dst[i], a_code[i] + (size_t) kt * 64);
        if ((int) threadIdx.x < ntiles * kTileTokens) cp_async8(as + s_dst, a_scale + (size_t) kt * 8);
    } else {
        for (int i = threadIdx.x; i < ntiles * (kAStage / 16); i += kThreads) {
            const int t = i / (kAStage / 16), c = i % (kAStage / 16);
            cp_async16(as + t * kAStage + 16 * c, a_src + t * tile_stride + (size_t) kt * kAStage + 16 * c);
        }
    }
    for (int i = threadIdx.x; i < kRowsPerBlock * (kBRowBytes / 8); i += kThreads) {
        const int row = i / (kBRowBytes / 8), c = i % (kBRowBytes / 8);
        cp_async8(bs + row * kBRowBytes + 8 * c,
                  w_src + (size_t) b_row<SWIGLU>(rb, row, half) * row_bytes + (size_t) kt * kBRowBytes + 8 * c);
    }
}
#endif  // FORMHP_PFFP4_DEVICE


// One block: one 128-row pair (up to two 64-token tiles) of one expert x 128 weight rows (Basalt gemm_kernel; the block's
// (expert, pair) comes from the flat pair list instead of blockIdx.z / blockIdx.y). GATHER + SWIGLU = the gate/up product
// from the token planes into H; !GATHER + !SWIGLU = the down product from the tiled H planes, COMBINED into dst by token.
// Every output keeps Basalt's MMA chain over K, so a row's values are Basalt's bits.
template <bool GATHER, bool SWIGLU>
__global__ __launch_bounds__(kThreads, 1) void gemm_kernel(const GemmArgs a) {
#if FORMHP_PFFP4_DEVICE
    extern __shared__ __align__(1024) uint8_t smem[];
    __shared__ int32_t tok_s[kBlockTiles * kTileTokens];
    const int p = blockIdx.y, rb = blockIdx.x;
    if (p >= a.tb.poff[a.n]) return;   // the grid is sized by the upper bound
    const int2 pr = a.tb.pairs[p];
    const int j = pr.x, tp = pr.y;
    const int cnt = a.tb.cnt[j];
    const int first = tp * kBlockRows;   // the block's first row inside the expert
    if (first >= cnt) return;
    const int ntiles = first + kTileTokens < cnt ? 2 : 1;
    const int nkt = a.w_cols / kKTile;
    const size_t row_bytes = (size_t) (a.w_cols / 64) * 36;
    const size_t tile_stride = (size_t) nkt * kAStage;
    const uint8_t* w_src = a.wptr[j];
    const int64_t tile0 = GATHER ? 0 : (int64_t) a.tb.toff[j] + kBlockTiles * tp;
    const uint8_t* a_src = GATHER ? nullptr : a.a4 + tile0 * (int64_t) tile_stride;
    const int64_t brow0 = (int64_t) a.tb.off[j] + first;   // the block's first absolute row
    const uint8_t* a_code[kBlockTiles * kTileTokens * 4 / kThreads] = {};
    int a_dst[kBlockTiles * kTileTokens * 4 / kThreads] = {};
    const uint8_t* a_scale = nullptr;
    int s_dst = 0;
    if (GATHER) {
        // a padded row reads the block's first token: its outputs are never stored
        if (threadIdx.x < kBlockTiles * kTileTokens)
            tok_s[threadIdx.x] = a.tb.ids[brow0 + (first + (int) threadIdx.x < cnt ? (int) threadIdx.x : 0)];
        __syncthreads();
#pragma unroll
        for (int i = 0; i < kBlockTiles * kTileTokens * 4 / kThreads; ++i) {
            const int c = (int) threadIdx.x + i * kThreads, r = c >> 2, q = c & 3, rr = r % kTileTokens;
            a_code[i] = a.a4 + (size_t) tok_s[r] * (size_t) (a.w_cols / 2) + 16 * q;
            a_dst[i] = (r / kTileTokens) * kAStage + rr * 64 + ((q ^ ((rr >> 1) & 3)) << 4);
        }
        if (threadIdx.x < kBlockTiles * kTileTokens) {
            const int r = threadIdx.x;
            a_scale = a.a4s + (size_t) tok_s[r] * (size_t) (a.w_cols / 16);
            s_dst = (r / kTileTokens) * kAStage + kACodeBytes + (r % kTileTokens) * 8;
        }
    }

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int warp_m = warp >> 2, warp_n = warp & 3;   // tile x 4 row quarters
    const bool live = warp_m < ntiles;
    const int group = lane >> 2, tig = lane & 3;
    const int a_row = (lane & 7) + (((lane >> 3) & 1) << 3);
    const int a_col = (lane >> 4) * 16;
    const int sfa_row = ((lane & 1) << 3) | (lane >> 2);

    float acc[4][4][4] = {};
#pragma unroll
    for (int s = 0; s < kStages - 1; ++s) {
        if (s < nkt)
            load_stage<GATHER, SWIGLU>(s, s, smem, a_src, tile_stride, ntiles, a_code, a_dst, a_scale, s_dst, w_src,
                                       row_bytes, rb, a.half);
        cp_commit();
    }
    for (int kt = 0; kt < nkt; ++kt) {
        cp_wait<kStages - 2>();
        __syncthreads();
        if (kt + kStages - 1 < nkt)
            load_stage<GATHER, SWIGLU>((kt + kStages - 1) % kStages, kt + kStages - 1, smem, a_src, tile_stride, ntiles,
                                       a_code, a_dst, a_scale, s_dst, w_src, row_bytes, rb, a.half);
        cp_commit();
        if (!live) continue;
        const int stage = kt % kStages;
        const uint8_t* as = smem + stage * kBlockTiles * kAStage + warp_m * kAStage;
        const uint8_t* bs = smem + kStages * kBlockTiles * kAStage + stage * kBStage;
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            unsigned af[4][4], asc[4];
#pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                const int row = mt * 16 + a_row;
                ldmatrix_x4(af[mt][0], af[mt][1], af[mt][2], af[mt][3],
                            smem_addr(as + row * 64 + swz(row, s * 32 + a_col)));
                asc[mt] = *(const uint32_t*) (as + kACodeBytes + (mt * 16 + sfa_row) * 8 + 4 * s);
            }
            unsigned b0[4], b1[4], sb[4];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const uint8_t* q = bs + (b_tile_row<SWIGLU>(warp_n, r) + group) * kBRowBytes + s * 36;
                b0[r] = *(const uint32_t*) (q + 4 + 4 * tig);
                b1[r] = *(const uint32_t*) (q + 20 + 4 * tig);
                // scale bytes: bit 7 ignored, 0x7F (NaN in hardware) as 0
                unsigned v = *(const uint32_t*) q & 0x7f7f7f7fu;
                sb[r] = v & ~__vcmpeq4(v, 0x7f7f7f7fu);
            }
#pragma unroll
            for (int mt = 0; mt < 4; ++mt)
#pragma unroll
                for (int r = 0; r < 4; ++r) mma_fp4(acc[mt][r], af[mt], b0[r], b1[r], asc[mt], sb[r]);
        }
    }
    cp_wait<0>();
    if (!live) return;

    const int tl = kBlockTiles * tp + warp_m;   // this warp's tile inside the expert
    const int64_t tile = tile0 + warp_m;
    const int64_t row0 = (int64_t) a.tb.off[j] + (int64_t) tl * kTileTokens;
    float4 tail = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (SWIGLU) tail = a.tails[j];
#pragma unroll
    for (int mt = 0; mt < 4; ++mt)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int t = mt * 16 + group + 8 * h;
            if (tl * kTileTokens + t >= cnt) continue;
            const float g = GATHER ? a.gs[tok_s[warp_m * kTileTokens + t]] : a.gs[tile * kTileTokens + t];
            if (SWIGLU) {
                float* out = a.dst + (row0 + t) * a.ld_dst + rb * 64 + warp_n * 16 + 2 * tig;
#pragma unroll
                for (int r = 0; r < 2; ++r)
                    *(float2*) (out + 8 * r) =
                        make_float2(swiglu_tail(__fmul_rn(acc[mt][r][2 * h], g), __fmul_rn(acc[mt][r + 2][2 * h], g), tail),
                                    swiglu_tail(__fmul_rn(acc[mt][r][2 * h + 1], g), __fmul_rn(acc[mt][r + 2][2 * h + 1], g), tail));
            } else {
                // the combine: this row's down output (Basalt's acc * g) x its routing weight into its token's output row
                const int64_t arow = row0 + t;
                const float wv = a.tb.wts[arow];
                float* out = a.dst + (int64_t) a.tb.ids[arow] * a.ld_dst + rb * kRowsPerBlock + warp_n * 32 + 2 * tig;
#pragma unroll
                for (int r = 0; r < 4; ++r)
                    atomicAdd((float2*) (out + 8 * r),
                              make_float2(__fmul_rn(__fmul_rn(acc[mt][r][2 * h], g), wv),
                                          __fmul_rn(__fmul_rn(acc[mt][r][2 * h + 1], g), wv)));
            }
        }
#else
    (void) a;
#endif
}

// ------------------------------------------------------------------------------------------------------ host side
template <bool GATHER, bool SWIGLU> cudaError_t launch_gemm(const GemmArgs& a, dim3 grid, cudaStream_t s) {
    static bool configured[64] = {};
    int dev = 0;
    cudaError_t e = cudaGetDevice(&dev);
    if (e != cudaSuccess) return e;
    if (dev < 0 || dev >= 64) return cudaErrorInvalidDevice;
    if (!configured[dev]) {   // the shared-memory opt-in is per device and kernel; the host thread of one card calls this
        e = cudaFuncSetAttribute(gemm_kernel<GATHER, SWIGLU>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem);
        if (e != cudaSuccess) return e;
        configured[dev] = true;
    }
    gemm_kernel<GATHER, SWIGLU><<<grid, kThreads, kSmem, s>>>(a);
    return cudaGetLastError();
}

}  // namespace

// The wave call's arguments (mirrored by ctypes in formhp_pffp4.py, checked through formhp_pffp4_abi)
struct FormhpPffp4Wave {
    const void* gu_ptrs;     // device uint64 [n]: expert j's gate/up matrix [1280][40][36] (gate rows, then up rows)
    const void* down_ptrs;   // device uint64 [n]: expert j's down matrix [2560][10][36]
    const void* tails;       // device float4 [n]: {s_gate, s_up, s_down, 0}
    const void* slots;       // device int32 [tokens][k]: the wave-local expert of each lookup, or -1
    const void* weights;     // device fp32 [tokens][k]: routing weights
    const void* a4x;         // the token planes of all total_tokens tokens (formhp_pffp4_quantize_tokens)
    const void* gsx;         // their token scales (fp32 [total_tokens])
    void* out;               // fp32 [total_tokens][ld_out]: ADDED to (weight x expert output, per lookup)
    void* ws;                // workspace of formhp_pffp4_ws_bytes(rows_ub, n) bytes, 256-aligned
    int64_t tok0;            // token of slots row 0 (a sub-chunk of the window)
    int64_t tokens;          // rows of slots
    int64_t total_tokens;
    int64_t ld_out;
    int64_t rows_ub;         // rows bound the workspace was sized for (>= tokens x min(k, n))
    int64_t ws_bytes;
    int32_t k;
    int32_t n;
};

extern "C" {

// ABI words: hidden, inter, tile tokens, max wave, sizeof(FormhpPffp4Wave), offsetof(k), smem bytes, version
int formhp_pffp4_abi(uint64_t* out, int n) {
    const uint64_t v[8] = {(uint64_t) kHidden, (uint64_t) kInter, (uint64_t) kTileTokens, (uint64_t) kMaxWave,
                           (uint64_t) sizeof(FormhpPffp4Wave), (uint64_t) offsetof(FormhpPffp4Wave, k), (uint64_t) kSmem, 1};
    const int m = n < 8 ? n : 8;
    for (int i = 0; i < m; ++i) out[i] = v[i];
    return 8;
}

// 1 = this device runs the FP4 kernels (compute capability 12.0 and the library holds sm_120a code for it), 0 = no
// (sm_86 peers, other cards: the caller keeps convert + Marlin), < 0 = a CUDA error code negated
int formhp_pffp4_device_supported(int device) {
    cudaDeviceProp prop{};
    cudaError_t e = cudaGetDeviceProperties(&prop, device);
    if (e != cudaSuccess) return -(int) e;
    if (!(prop.major == 12 && prop.minor == 0)) return 0;
    int cur = 0;
    if ((e = cudaGetDevice(&cur)) != cudaSuccess) return -(int) e;
    if ((e = cudaSetDevice(device)) != cudaSuccess) return -(int) e;
    cudaFuncAttributes attr{};
    e = cudaFuncGetAttributes(&attr, gemm_kernel<true, true>);
    cudaSetDevice(cur);
    if (e != cudaSuccess) return 0;   // no binary for this device
    return attr.binaryVersion == 120 ? 1 : 0;
}

size_t formhp_pffp4_ws_bytes(int64_t rows_ub, int n) { return ws_layout(rows_ub, n).total; }

// byte offsets inside the workspace (selftest views): cnt, off, fill, toff, poff, pairs, ids, wts, h, a4h, gsh, total
int formhp_pffp4_ws_offsets(int64_t rows_ub, int n, uint64_t* out, int nout) {
    const WsLayout L = ws_layout(rows_ub, n);
    const uint64_t v[12] = {L.cnt, L.off, L.fill, L.toff, L.poff, L.pairs, L.ids, L.wts, L.h, L.a4h, L.gsh, L.total};
    const int m = nout < 12 ? nout : 12;
    for (int i = 0; i < m; ++i) out[i] = v[i];
    return 12;
}

// Bytes of the token planes of `tokens` rows of 2560 values: codes [tokens][1280], then UE4M3 scales [tokens][160]
size_t formhp_pffp4_token_bytes(int64_t tokens) { return (size_t) tokens * (size_t) (kHidden / 2 + kHidden / 16); }

// Rounds each of `tokens` rows of x (bf16 if is_bf16 else fp32, `ld` elements apart, 2560 values) to FP4 once:
// the token planes a4x and the token scales gsx[tokens] (Basalt quantize_tokens). Returns a cudaError_t (0 = ok).
int formhp_pffp4_quantize_tokens(const void* x, int is_bf16, int64_t tokens, int64_t ld, void* a4x, float* gsx,
                                 void* stream) {
    if (tokens <= 0) return 0;
    if (x == nullptr || a4x == nullptr || gsx == nullptr || ld < kHidden) return (int) cudaErrorInvalidValue;
    if (((uintptr_t) x & 15) || (ld & 7) || ((uintptr_t) a4x & 15)) return (int) cudaErrorMisalignedAddress;
    const unsigned grid = (unsigned) ((tokens + 7) / 8);
    const cudaStream_t s = (cudaStream_t) stream;
    if (is_bf16)
        quantize_kernel<5, true, __nv_bfloat16><<<grid, 256, 0, s>>>((const __nv_bfloat16*) x, nullptr, nullptr, 0,
                                                                     (uint8_t*) a4x, gsx, kHidden, ld, tokens);
    else
        quantize_kernel<5, true, float><<<grid, 256, 0, s>>>((const float*) x, nullptr, nullptr, 0, (uint8_t*) a4x, gsx,
                                                             kHidden, ld, tokens);
    return (int) cudaGetLastError();
}

// One wave: out[token] += sum over the token's lookups of this wave of weight x expert(token), the experts read in
// place from gu_ptrs / down_ptrs. No host synchronisation. Returns a cudaError_t (0 = ok) or a negative argument code:
// -1 n, -2 k / tokens, -3 rows_ub too small, -4 workspace too small, -5 null pointer, -6 grid bound, -7 alignment.
int formhp_pffp4_wave(const FormhpPffp4Wave* w, void* stream) {
    if (w == nullptr) return -5;
    const int n = w->n, k = w->k;
    if (n <= 0 || n > kMaxWave) return -1;
    if (k <= 0 || w->tokens < 0 || w->tok0 < 0 || w->tok0 + w->tokens > w->total_tokens) return -2;
    if (w->tokens == 0) return 0;
    const int64_t need = w->tokens * (int64_t) (k < n ? k : n);
    if (w->rows_ub < need) return -3;
    const WsLayout L = ws_layout(w->rows_ub, n);
    if (w->ws_bytes < (int64_t) L.total) return -4;
    if (!w->gu_ptrs || !w->down_ptrs || !w->tails || !w->slots || !w->weights || !w->a4x || !w->gsx || !w->out || !w->ws)
        return -5;
    const int64_t pu = pairs_ub(w->rows_ub, n);
    if (pu > 65535) return -6;
    if (((uintptr_t) w->ws & 255) || ((uintptr_t) w->a4x & 15) || ((uintptr_t) w->tails & 15) ||
        ((uintptr_t) w->out & 7) || (w->ld_out & 1) || w->ld_out < kHidden)
        return -7;
    const cudaStream_t s = (cudaStream_t) stream;
    uint8_t* ws = (uint8_t*) w->ws;
    Tables tb;
    tb.cnt = (int32_t*) (ws + L.cnt);
    tb.off = (int32_t*) (ws + L.off);
    tb.fill = (int32_t*) (ws + L.fill);
    tb.toff = (int32_t*) (ws + L.toff);
    tb.poff = (int32_t*) (ws + L.poff);
    tb.pairs = (int2*) (ws + L.pairs);
    tb.ids = (int32_t*) (ws + L.ids);
    tb.wts = (float*) (ws + L.wts);
    float* H = (float*) (ws + L.h);
    uint8_t* a4h = ws + L.a4h;
    float* gsh = (float*) (ws + L.gsh);
    const int64_t lookups = w->tokens * (int64_t) k;
    cudaError_t e = cudaMemsetAsync(tb.cnt, 0, (size_t) n * 4, s);
    if (e != cudaSuccess) return (int) e;
    {
        const int64_t blocks = (lookups + 255) / 256;
        count_kernel<<<(unsigned) (blocks < 512 ? blocks : 512), 256, (size_t) n * 4, s>>>((const int32_t*) w->slots,
                                                                                          lookups, n, tb.cnt);
        scan_kernel<<<1, (unsigned) ((n + 31) / 32 * 32), 0, s>>>(tb, n);
        place_kernel<<<(unsigned) blocks, 256, 0, s>>>((const int32_t*) w->slots, (const float*) w->weights, lookups, k,
                                                       n, w->tok0, tb);
        if ((e = cudaGetLastError()) != cudaSuccess) return (int) e;
    }
    GemmArgs gu{};
    gu.wptr = (const uint8_t* const*) w->gu_ptrs;
    gu.tails = (const float4*) w->tails;
    gu.w_rows = 2 * kInter; gu.w_cols = kHidden; gu.half = kInter;
    gu.a4 = (const uint8_t*) w->a4x;
    gu.a4s = (const uint8_t*) w->a4x + (size_t) w->total_tokens * (size_t) (kHidden / 2);
    gu.gs = (const float*) w->gsx;
    gu.tb = tb; gu.n = n;
    gu.dst = H; gu.ld_dst = kInter;
    if ((e = launch_gemm<true, true>(gu, dim3((unsigned) (gu.w_rows / kRowsPerBlock), (unsigned) pu, 1), s)) != cudaSuccess)
        return (int) e;
    quantize_kernel<2, false, float><<<(unsigned) ((w->rows_ub + 7) / 8), 256, 0, s>>>(H, tb.off, tb.toff, n, a4h, gsh,
                                                                                      kInter, kInter, w->rows_ub);
    if ((e = cudaGetLastError()) != cudaSuccess) return (int) e;
    GemmArgs dn{};
    dn.wptr = (const uint8_t* const*) w->down_ptrs;
    dn.tails = (const float4*) w->tails;
    dn.w_rows = kHidden; dn.w_cols = kInter; dn.half = kHidden / 2;
    dn.a4 = a4h; dn.a4s = nullptr; dn.gs = gsh;
    dn.tb = tb; dn.n = n;
    dn.dst = (float*) w->out; dn.ld_dst = w->ld_out;
    return (int) launch_gemm<false, false>(dn, dim3((unsigned) (dn.w_rows / kRowsPerBlock), (unsigned) pu, 1), s);
}

}  // extern "C"
