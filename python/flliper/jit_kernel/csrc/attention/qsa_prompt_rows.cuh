// jit_kernel/csrc/attention/qsa_prompt_rows.cuh -- qwen-v100-1223: the sparse attention of a PROMPT's rows over the packed int8 K/V cells, on the FP16 tensor cores: every row attends to its own
// list of cells (QSA: 2051 of them), 24 query heads over 2 K/V heads of 256.
//
// Before: the Triton rows kernel (layers/attention/qsa/sparse_attn._sparse_attn_rows_int8_fwd), one program a (row, K/V head) that loads 64 cells, widens every code to FP32, multiplies, rounds to
// BF16, attends, and syncs all its warps for each of these steps: 193 ms of card time in every pass of 14336 rows whatever the prefix (PREFILLCLOCK attn_launch, Qwen, 23.12.2026).
// Here every warp owns whole 16-cell tiles with an online softmax of its own; the next tile's K and V stream in while it works on this one; the codes go from shared memory straight into the
// tensor cores' operands (exact in FP16, K's scales applied in FP32 to the partial of their 64 values, V's folded into its operand); the four warps meet once, at the end.
//
// TAKEN OVER from Basalt v0.10.0, commit a4cfc94, MIT, Copyright (c) 2026 Jesus Gulfo: src/models/qwen4exp/kernels/qsa_prompt_attn_body.inc:18-43 (mma16816, pack_h2) and
// qsa_prompt_attn_body_warp.inc:6-758 (prompt_attn_warp_kernel, its INT8 form, and the helpers it uses), which Basalt adapted from Infernix (Apache-2.0, see the notice below).
// ADAPTED (each place marked): the query rows are BF16; K and V are flliper's packed cells (formhp_kvint8.Geometry: a row = the codes of all K/V heads, then an FP16 scale per 64 values) instead of
// four pools behind a page table; a row's list may name no cell (-1) anywhere, not only past its end; the output is BF16, and the row's log-sum-exp is written too. DROPPED: the FP16 and NVFP4 forms,
// the gate, the rotations.
// OURS: the tvm-ffi launcher at the end.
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
//
// The parts from Infernix: Licensed under the Apache License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0); changed by Basalt and here as said above.
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>
#include <sgl_kernel/utils.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

#ifndef QPR_G       // query heads a block, K/V heads, blocks a K/V head: from the model's configuration (jit_kernel/qsa_prompt_rows.py)
#define QPR_G 12
#endif
#ifndef QPR_KV
#define QPR_KV 2
#endif
#ifndef QPR_SPLIT
#define QPR_SPLIT 1
#endif

namespace qsaprompt {
namespace {

constexpr int HD = 256;                    // head_dim
constexpr int G = QPR_G, KVH = QPR_KV;
constexpr int SPLIT = QPR_SPLIT, BLOCKS = KVH * SPLIT;   // more than 16 query heads a K/V head: so many blocks share them out, each reads the head's cells for itself; blocks a row
constexpr int THREADS = 128;
constexpr int TILE = 16;                   // cells per warp tile
constexpr int NWARP = THREADS / 32;
constexpr int QROW = HD * 2;               // bytes of one FP16 q row
constexpr int KROW = HD;                   // bytes of one int8 K or V row
constexpr int HALF_BYTES = TILE * KROW + TILE * 8;   // int8 K (or V) codes, then their scales (4 halves a cell)
static_assert(G > 8 && G <= 16, "9 .. 16 query heads a block: one 16-row product");

// m16n8k16 with f16 inputs and FP32 accumulation.
__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, const uint32_t* b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
__device__ __forceinline__ uint32_t pack_h2(float lo_k, float hi_k) {   // element k in the low half
    __half2 h = __floats2half2_rn(lo_k, hi_k);
    return *reinterpret_cast<uint32_t*>(&h);
}

// A warp's stage is one K tile and one V tile, each refilled as soon as it is consumed: two blocks share an SM.
struct Smem {
    alignas(16) unsigned char q[16 * QROW];
    alignas(16) unsigned char stage[NWARP][2][HALF_BYTES];
    float qmax[NWARP];
    float mw[NWARP][16];
    float lw[NWARP][16];
    // the merge's rows overlay the stages, a slice of the dims at a time: halves up to 14 query heads a K/V head, quarters above
    static constexpr int PASSES = NWARP * G * (HD / 2 + 16) * 4 <= NWARP * 2 * HALF_BYTES ? 2 : 4;
    static constexpr int OSTRIDE = HD / PASSES + 16;   // merge row stride in floats
};
static_assert(NWARP * G * Smem::OSTRIDE * 4 <= NWARP * 2 * HALF_BYTES, "merge rows overlay the stages");
static_assert(sizeof(Smem) <= 48 * 1024, "no shared-memory opt-in");

// 16-byte chunk c of row r lives at c ^ (r & 7): the rows one ldmatrix reads hit distinct banks.
__device__ __forceinline__ int swz16(int row, int row_bytes, int chunk) { return row * row_bytes + ((chunk ^ (row & 7)) << 4); }
__device__ __forceinline__ unsigned smem_addr(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void ldsm_x4(uint32_t* r, unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a));
}
__device__ __forceinline__ void ldsm_x2(uint32_t* r, unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r[0]), "=r"(r[1]) : "r"(a));
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t* r, unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a));
}
template <int BYTES>
__device__ __forceinline__ void cp_async_zfill(void* smem, const void* gmem, bool valid) {
    const unsigned sa = smem_addr(smem);
    if constexpr (BYTES == 16) {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(sa), "l"(gmem), "r"(valid ? 16 : 0));
    } else {
        asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n" ::"r"(sa), "l"(gmem), "r"(valid ? 8 : 0));
    }
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
__device__ __forceinline__ void cp_async_wait1() { asm volatile("cp.async.wait_group 1;\n" ::); }
__device__ __forceinline__ void cp_async_wait0() { asm volatile("cp.async.wait_group 0;\n" ::); }
__device__ __forceinline__ float ex2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
}

// MMA k position {2t, 2t+1 | 2t+8, 2t+9} of a 16-wide step takes dims {4t..4t+3} of a code row (what one
// ldmatrix lane receives), so q is stored in that order and the dot product is unchanged.
__device__ __forceinline__ int q_position(int d) {
    const int local = d & 15;
    return (d & ~15) + (((local & 2) != 0 ? 8 : 0) + 2 * (local >> 2) + (local & 1));
}

// Four int8 codes (dims d..d+3 of a K row) as the two FP16 B registers of one k step, widened exactly.
__device__ __forceinline__ void widen_codes(uint32_t codes, uint32_t& lo, uint32_t& hi) {
    const uint32_t biased = codes ^ 0x80808080u;
    const uint32_t e = __byte_perm(biased, 0x64646464u, 0x5140);
    const uint32_t o = __byte_perm(biased, 0x64646464u, 0x7362);
    const __half2 off = __float2half2_rn(1152.0f);
    const __half2 l = __hsub2(*reinterpret_cast<const __half2*>(&e), off);
    const __half2 h = __hsub2(*reinterpret_cast<const __half2*>(&o), off);
    lo = *reinterpret_cast<const uint32_t*>(&l);
    hi = *reinterpret_cast<const uint32_t*>(&h);
}

// One transposed-ldmatrix lane of an int8 [cell][dim] tile holds {V[k][d], V[k][d+1], V[k+1][d], V[k+1][d+1]}: the
// FP16 B pairs {V[k][d], V[k+1][d]} (even) and {V[k][d+1], V[k+1][d+1]} (odd), each code widened exactly and
// multiplied once by its cell's scale (scales = {s_k, s_k+1}).
__device__ __forceinline__ void decode_v_pair(uint32_t codes, __half2 scales, uint32_t& even, uint32_t& odd) {
    const uint32_t biased = codes ^ 0x80808080u;
    const uint32_t e = __byte_perm(biased, 0x64646464u, 0x4240);
    const uint32_t o = __byte_perm(biased, 0x64646464u, 0x4341);
    const __half2 off = __float2half2_rn(1152.0f);
    const __half2 ve = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&e), off), scales);
    const __half2 vo = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&o), off), scales);
    even = *reinterpret_cast<const uint32_t*>(&ve);
    odd = *reinterpret_cast<const uint32_t*>(&vo);
}

// ADAPTED (ours): BF16 halves of a word
__device__ __forceinline__ float bf_lo(uint32_t w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float bf_hi(uint32_t w) { return __uint_as_float(w & 0xFFFF0000u); }
__device__ __forceinline__ uint32_t to_bf2(float lo, float hi) {
    const auto r = [](float f) {
        const uint32_t u = __float_as_uint(f);
        return (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;
    };
    return r(lo) | (r(hi) << 16);
}

// q [n_q, BLOCKS G, HD] BF16; k, v: packed cells of row_bytes; rows [n_q, cap] int32 (a cell's row in the pools, -1: none), counts [n_q] int32 (null: cap each); out as q, lse [n_q, BLOCKS G] FP32
__global__ void __launch_bounds__(THREADS, 2) prompt_rows_kernel(const uint16_t* __restrict__ q, const unsigned char* __restrict__ k_pool, const unsigned char* __restrict__ v_pool,
                                                                 int row_bytes, const int32_t* __restrict__ rows, const int32_t* __restrict__ counts, int cap, float scale_log2,
                                                                 uint16_t* __restrict__ out, float* __restrict__ lse) {
    __shared__ __align__(16) unsigned char smem_raw[sizeof(Smem)];
    Smem& S = *reinterpret_cast<Smem*>(smem_raw);
    const int qi = blockIdx.x, part = blockIdx.y, kvh = part / SPLIT;
    q += ((size_t) qi * BLOCKS + part) * G * HD;
    out += ((size_t) qi * BLOCKS + part) * G * HD;
    lse += ((size_t) qi * BLOCKS + part) * G;
    rows += (size_t) qi * cap;
    const int n = counts != nullptr ? min(__ldg(counts + qi), cap) : cap;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int gid = lane >> 2, lid = lane & 3;

    // q: power-of-two prescale over the heads (keeps the FP16 products in range), then FP16 rows in k-step order; rows G..15 are zero. ADAPTED: from BF16, which FP16 holds exactly after the
    // prescale down to 2^-24 of the largest value
    float qm = 0.0f;
#pragma unroll
    for (int i = t; i < G * HD / 8; i += THREADS) {
        const uint4 u = __ldg(reinterpret_cast<const uint4*>(q) + i);
        qm = fmaxf(qm, fmaxf(fmaxf(fmaxf(fabsf(bf_lo(u.x)), fabsf(bf_hi(u.x))), fmaxf(fabsf(bf_lo(u.y)), fabsf(bf_hi(u.y)))),
                             fmaxf(fmaxf(fabsf(bf_lo(u.z)), fabsf(bf_hi(u.z))), fmaxf(fabsf(bf_lo(u.w)), fabsf(bf_hi(u.w))))));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) qm = fmaxf(qm, __shfl_xor_sync(0xffffffffu, qm, o));
    if (lane == 0) S.qmax[warp] = qm;
    __syncthreads();
    qm = fmaxf(fmaxf(S.qmax[0], S.qmax[1]), fmaxf(S.qmax[2], S.qmax[3]));
    int qe = 0;
    if (qm > 0.0f) frexpf(qm, &qe);
    const float qup = ldexpf(1.0f, 14 - qe), qdown = ldexpf(scale_log2, qe - 14);
    for (int r = warp; r < 16; r += NWARP) {
#pragma unroll
        for (int k = 0; k < HD / 64; ++k) {   // ADAPTED: a lane takes the pair 2 lane, 2 lane + 1 of 64 dims
            const int d = 2 * lane + 64 * k, e = q_position(d);
            const uint32_t u = r < G ? __ldg(reinterpret_cast<const uint32_t*>(q + (size_t) r * HD + d)) : 0u;
            *reinterpret_cast<uint32_t*>(S.q + swz16(r, QROW, e >> 3) + 2 * (e & 7)) = pack_h2(bf_lo(u) * qup, bf_hi(u) * qup);
        }
    }
    __syncthreads();

    const int n_tiles = (n + TILE - 1) / TILE;
    unsigned char* stg = &S.stage[warp][0][0];
    // ADAPTED: a tile's cell is its row in the pools already; -1 past the list and where the list names none
    auto cell_of = [&](int tile) -> int {
        const int c = tile * TILE + (lane & 15);
        return c < n ? __ldg(rows + c) : -1;
    };
    // Gathers a tile's K (or V) codes and scales into dst; cells that are none are zero-filled. ADAPTED: the packed cell
    auto issue = [&](int r, const unsigned char* pool, unsigned char* dst) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int row = 2 * j + (lane >> 4), c = lane & 15;
            const int rr = __shfl_sync(0xffffffffu, r, row);
            const bool ok = rr >= 0;
            cp_async_zfill<16>(dst + swz16(row, KROW, c), pool + (ok ? (size_t) rr * row_bytes + kvh * HD + c * 16 : 0), ok);
        }
        if (lane < 16) {
            const bool ok = r >= 0;
            cp_async_zfill<8>(dst + TILE * KROW + lane * 8, pool + (ok ? (size_t) r * row_bytes + KVH * HD + kvh * 8 : 0), ok);
        }
    };

    float o[16][2][4];
#pragma unroll
    for (int b = 0; b < 16; ++b)
#pragma unroll
        for (int h = 0; h < 2; ++h) o[b][h][0] = o[b][h][1] = o[b][h][2] = o[b][h][3] = 0.0f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;

    const int my_tiles = warp < n_tiles ? (n_tiles - warp + NWARP - 1) / NWARP : 0;
    constexpr int VOFF = HALF_BYTES;   // the warp's V tile, after its K tile
    // While tile j runs, r_a holds tile j + 1's rows (issued after tile j's q.k), fetched an iteration ahead
    int r0 = my_tiles > 0 ? cell_of(warp) : -1;
    int r_a = my_tiles > 1 ? cell_of(warp + NWARP) : -1;
    if (my_tiles > 0) issue(r0, k_pool, stg);
    cp_async_commit();
    if (my_tiles > 0) issue(r0, v_pool, stg + VOFF);
    cp_async_commit();

    const int a_mat = lane >> 3, a_row = (lane & 7) + ((a_mat & 1) << 3);
    for (int j = 0; j < my_tiles; ++j) {
        const unsigned char* k_s = stg;
        const unsigned char* v_s = stg + VOFF;
        const __half* ksc = reinterpret_cast<const __half*>(k_s + TILE * KROW);
        const __half* vsc = reinterpret_cast<const __half*>(v_s + TILE * KROW);
        const unsigned there = __ballot_sync(0xffffffffu, r0 >= 0);   // ADAPTED: bit c: the tile's cell c is one
        cp_async_wait1();   // this tile's K is in (its V may still be coming)
        __syncwarp();

        // q.k: 16 k steps per cell pair; each 64-dim group's partial is scaled by that group's K scale
        float score[2][4];
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) score[nt][0] = score[nt][1] = score[nt][2] = score[nt][3] = 0.0f;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            float acc[2][4];
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                const int kb = g * 4 + kk;
                uint32_t a[4], rb[2];
                ldsm_x4(a, smem_addr(S.q + swz16(a_row, QROW, 2 * kb + (a_mat >> 1))));
                ldsm_x2(rb, smem_addr(k_s + swz16(lane & 15, KROW, kb)));
                uint32_t b[2];
                widen_codes(rb[0], b[0], b[1]);
                mma16816(acc[0], a, b);
                widen_codes(rb[1], b[0], b[1]);
                mma16816(acc[1], a, b);
            }
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int key = nt * 8 + 2 * lid;
                const float ks0 = __half2float(ksc[key * 4 + g]), ks1 = __half2float(ksc[(key + 1) * 4 + g]);
                score[nt][0] = fmaf(ks0, acc[nt][0], score[nt][0]);
                score[nt][1] = fmaf(ks1, acc[nt][1], score[nt][1]);
                score[nt][2] = fmaf(ks0, acc[nt][2], score[nt][2]);
                score[nt][3] = fmaf(ks1, acc[nt][3], score[nt][3]);
            }
        }
        // K is consumed: the next tile's K streams in while the softmax and p.v run
        __syncwarp();
        if (j + 1 < my_tiles) issue(r_a, k_pool, stg);
        cp_async_commit();

        // online softmax over the tile (log2 domain); ADAPTED: cells that are none are masked, wherever they stand
        float bm0 = -INFINITY, bm1 = -INFINITY;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int c = nt * 8 + 2 * lid;
            const bool c0 = (there >> c) & 1u, c1 = (there >> (c + 1)) & 1u;
            score[nt][0] = c0 ? score[nt][0] * qdown : -INFINITY;
            score[nt][1] = c1 ? score[nt][1] * qdown : -INFINITY;
            score[nt][2] = c0 ? score[nt][2] * qdown : -INFINITY;
            score[nt][3] = c1 ? score[nt][3] * qdown : -INFINITY;
            bm0 = fmaxf(bm0, fmaxf(score[nt][0], score[nt][1]));
            bm1 = fmaxf(bm1, fmaxf(score[nt][2], score[nt][3]));
        }
#pragma unroll
        for (int x = 1; x < 4; x <<= 1) {
            bm0 = fmaxf(bm0, __shfl_xor_sync(0xffffffffu, bm0, x));
            bm1 = fmaxf(bm1, __shfl_xor_sync(0xffffffffu, bm1, x));
        }
        const float nm0 = fmaxf(m0, bm0), nm1 = fmaxf(m1, bm1);
        const float al0 = m0 == -INFINITY ? 0.0f : ex2(m0 - nm0), al1 = m1 == -INFINITY ? 0.0f : ex2(m1 - nm1);
        m0 = nm0;
        m1 = nm1;
        const float z0 = nm0 == -INFINITY ? 0.0f : nm0, z1 = nm1 == -INFINITY ? 0.0f : nm1;   // ADAPTED: a tile, or all so far, may hold no cell
        float pr[2][4], bl0 = 0.0f, bl1 = 0.0f;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            pr[nt][0] = ex2(score[nt][0] - z0);
            pr[nt][1] = ex2(score[nt][1] - z0);
            pr[nt][2] = ex2(score[nt][2] - z1);
            pr[nt][3] = ex2(score[nt][3] - z1);
            bl0 += pr[nt][0] + pr[nt][1];
            bl1 += pr[nt][2] + pr[nt][3];
        }
        l0 = fmaf(l0, al0, bl0);
        l1 = fmaf(l1, al1, bl1);
        if (!__all_sync(0xffffffffu, al0 == 1.0f && al1 == 1.0f)) {
#pragma unroll
            for (int b = 0; b < 16; ++b)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    o[b][h][0] *= al0;
                    o[b][h][1] *= al0;
                    o[b][h][2] *= al1;
                    o[b][h][3] *= al1;
                }
        }

        // p.v: B = code * V scale in FP16. A tile whose largest scale exceeds 256 decodes with scales
        // divided by 2^shift and p multiplied by 2^shift (exact), keeping every product finite.
        {
            cp_async_wait1();   // this tile's V is in (the next K may still be coming)
            __syncwarp();
            uint32_t pa[4];
            float vmax = 0.0f;
            const __half2 pair = *reinterpret_cast<const __half2*>(vsc + 2 * lane);
            vmax = fmaxf(fabsf(__low2float(pair)), fabsf(__high2float(pair)));
#pragma unroll
            for (int x = 16; x > 0; x >>= 1) vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffffu, vmax, x));
            int shift = 0;
            while (shift < 14 && ldexpf(vmax, -shift) > 256.0f) ++shift;
            const float up = ldexpf(1.0f, shift);
            pa[0] = pack_h2(pr[0][0] * up, pr[0][1] * up);
            pa[1] = pack_h2(pr[0][2] * up, pr[0][3] * up);
            pa[2] = pack_h2(pr[1][0] * up, pr[1][1] * up);
            pa[3] = pack_h2(pr[1][2] * up, pr[1][3] * up);
            const __half2 down = __float2half2_rn(ldexpf(1.0f, -shift));
            const int key = 2 * lid;
#pragma unroll
            for (int db = 0; db < 16; db += 2) {
                uint32_t r[4];
                const int v_row = (lane & 7) + (((lane >> 3) & 1) << 3), v_mat2 = lane >> 4;
                ldsm_x4_t(r, smem_addr(v_s + swz16(v_row, KROW, db + v_mat2)));
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int g = (db + h) >> 2;   // the 16-dim block this chunk covers
                    const __half2 s01 = __hmul2(__halves2half2(vsc[key * 4 + g], vsc[(key + 1) * 4 + g]), down);
                    const __half2 s89 = __hmul2(__halves2half2(vsc[(key + 8) * 4 + g], vsc[(key + 9) * 4 + g]), down);
                    uint32_t e0, o0, e1, o1;
                    decode_v_pair(r[2 * h], s01, e0, o0);
                    decode_v_pair(r[2 * h + 1], s89, e1, o1);
                    const uint32_t be[2] = {e0, e1}, bo[2] = {o0, o1};
                    mma16816(o[db + h][0], pa, be);
                    mma16816(o[db + h][1], pa, bo);
                }
            }
        }
        __syncwarp();   // V is consumed: the next tile's V streams in while its q.k runs
        if (j + 1 < my_tiles) issue(r_a, v_pool, stg + VOFF);
        cp_async_commit();
        r0 = r_a;
        r_a = j + 2 < my_tiles ? cell_of(warp + (j + 2) * NWARP) : -1;
    }
    cp_async_wait0();

    // merge the four partial softmaxes: row max and sum through smem, then every warp's rows, rescaled
    if (lid == 0) {
        S.mw[warp][gid] = m0;
        S.mw[warp][gid + 8] = m1;
    }
#pragma unroll
    for (int x = 1; x < 4; x <<= 1) {
        l0 += __shfl_xor_sync(0xffffffffu, l0, x);
        l1 += __shfl_xor_sync(0xffffffffu, l1, x);
    }
    if (lid == 0) {
        S.lw[warp][gid] = l0;
        S.lw[warp][gid + 8] = l1;
    }
    __syncthreads();
    float M0 = -INFINITY, M1 = -INFINITY;
#pragma unroll
    for (int w = 0; w < NWARP; ++w) {
        M0 = fmaxf(M0, S.mw[w][gid]);
        M1 = fmaxf(M1, S.mw[w][gid + 8]);
    }
    const float f0 = m0 == -INFINITY ? 0.0f : ex2(m0 - M0), f1 = m1 == -INFINITY ? 0.0f : ex2(m1 - M1);
    float* mrg = reinterpret_cast<float*>(&S.stage[0][0][0]);
    constexpr int PASSES = Smem::PASSES, OSTRIDE = Smem::OSTRIDE, PD = HD / PASSES, PB = 16 / PASSES;
#pragma unroll
    for (int pass = 0; pass < PASSES; ++pass) {
        if (pass > 0) __syncthreads();   // the last slice is read
#pragma unroll
        for (int b = pass * PB; b < (pass + 1) * PB; ++b) {
            float* w0 = mrg + ((size_t) warp * G + gid) * OSTRIDE - pass * PD;
            float* w1 = mrg + ((size_t) warp * G + gid + 8) * OSTRIDE - pass * PD;
            // dims 16 b + 4 lid .. + 3: the K code order interleaves the two halves
            const int d = 16 * b + 4 * lid;
            *reinterpret_cast<float4*>(w0 + d) = make_float4(o[b][0][0] * f0, o[b][1][0] * f0, o[b][0][1] * f0, o[b][1][1] * f0);
            if (gid + 8 < G) *reinterpret_cast<float4*>(w1 + d) = make_float4(o[b][0][2] * f1, o[b][1][2] * f1, o[b][0][3] * f1, o[b][1][3] * f1);
        }
        __syncthreads();
        for (int i = t; i < G * PD / 4; i += THREADS) {
            const int r = i / (PD / 4), dl = (i % (PD / 4)) * 4;
            float L = 0.0f;
            float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
            float Mr = -INFINITY;
#pragma unroll
            for (int w = 0; w < NWARP; ++w) Mr = fmaxf(Mr, S.mw[w][r]);
#pragma unroll
            for (int w = 0; w < NWARP; ++w) {
                const float mw = S.mw[w][r];
                L += mw == -INFINITY ? 0.0f : S.lw[w][r] * ex2(mw - Mr);
                const float4 v = *reinterpret_cast<const float4*>(mrg + ((size_t) w * G + r) * OSTRIDE + dl);
                acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
            }
            const float inv = L > 0.0f ? 1.0f / L : 0.0f;
            *reinterpret_cast<uint2*>(out + (size_t) r * HD + pass * PD + dl) = make_uint2(to_bf2(acc.x * inv, acc.y * inv), to_bf2(acc.z * inv, acc.w * inv));   // ADAPTED: BF16
            if (pass == 0 && dl == 0) lse[r] = L > 0.0f ? (Mr + log2f(L)) * 0.6931471805599453f : -INFINITY;                                                          // ADAPTED (ours)
        }
    }
}

}  // namespace
}  // namespace qsaprompt

// ======================================== OURS (flliper): the tvm-ffi launcher ========================================
namespace {

template <typename T>
T* qpr_at(tvm::ffi::TensorView t) {
  return reinterpret_cast<T*>(static_cast<char*>(t.data_ptr()) + t.byte_offset());
}
void qpr_check(tvm::ffi::TensorView t, const char* what, int code, int bits, int64_t elements, int align) {
  using namespace host;
  RuntimeCheck(t.device().device_type == kDLCUDA && t.dtype().code == code && t.dtype().bits == bits, what, ": a CUDA tensor of the kernel's dtype");
  int64_t n = 1;
  for (int i = 0; i < t.ndim(); ++i) n *= t.size(i);
  RuntimeCheck(t.is_contiguous() && (elements < 0 || n == elements), what, ": contiguous, of the call's shape");
  RuntimeCheck(reinterpret_cast<uintptr_t>(qpr_at<char>(t)) % align == 0, what, ": off its grid");
}

/// q [n_q, BLOCKS G, 256] BF16; k_pool, v_pool: uint8 cells of ``row_bytes`` (codes of KVH heads x 256, then KVH x 4 FP16 scales); rows [n_q, cap] int32 into them (-1: none); counts [n_q] int32 when
/// ``counted``: only a row's first so many; scale: the attention's (1 / sqrt(256)); out as q, lse [n_q, BLOCKS G] FP32 (natural log).
void qsa_prompt_rows(tvm::ffi::TensorView q, tvm::ffi::TensorView k_pool, tvm::ffi::TensorView v_pool, int64_t row_bytes, tvm::ffi::TensorView rows, tvm::ffi::TensorView counts, bool counted,
                     double scale, tvm::ffi::TensorView out, tvm::ffi::TensorView lse) {
  using namespace host;
  namespace qp = qsaprompt;
  RuntimeCheck(q.ndim() == 3 && q.size(1) == qp::BLOCKS * qp::G && q.size(2) == qp::HD && rows.ndim() == 2 && rows.size(0) == q.size(0), "q [rows, heads, 256], rows [rows, cells]");
  const int64_t n = q.size(0), cap = rows.size(1);
  if (n <= 0) return;
  RuntimeCheck(n <= 65535 && cap >= 1, "at most 65535 rows a launch");
  RuntimeCheck(row_bytes % 16 == 0 && row_bytes >= qp::KVH * (qp::HD + 8), "packed cells on the 16-byte grid");
  qpr_check(q, "q", kDLBfloat, 16, n * qp::BLOCKS * qp::G * qp::HD, 16);
  qpr_check(k_pool, "k_pool", kDLUInt, 8, -1, 16);
  qpr_check(v_pool, "v_pool", kDLUInt, 8, -1, 16);
  qpr_check(rows, "rows", kDLInt, 32, n * cap, 4);
  if (counted) qpr_check(counts, "counts", kDLInt, 32, n, 4);
  qpr_check(out, "out", kDLBfloat, 16, n * qp::BLOCKS * qp::G * qp::HD, 16);
  qpr_check(lse, "lse", kDLFloat, 32, n * qp::BLOCKS * qp::G, 4);
  const cudaStream_t st = LaunchKernel::resolve_device(q.device());
  qp::prompt_rows_kernel<<<dim3((unsigned) n, qp::BLOCKS), qp::THREADS, 0, st>>>(
      qpr_at<const uint16_t>(q), qpr_at<const unsigned char>(k_pool), qpr_at<const unsigned char>(v_pool), (int) row_bytes, qpr_at<const int32_t>(rows),
      counted ? qpr_at<const int32_t>(counts) : nullptr, (int) cap, (float) (scale * 1.4426950408889634), qpr_at<uint16_t>(out), qpr_at<float>(lse));
  RuntimeDeviceCheck(cudaGetLastError());
}

}  // namespace
