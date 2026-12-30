// SPDX-License-Identifier: MIT
//
// The small launches of a DeepSeek-V4.1 decode round.
//
// 1. THE ATTENTION: a few tokens' 64 heads over their window in the ring of raw rows and over their picked compressed rows, in two launches.
// FROM BASALT v0.10.0, src/models/deepseek41/kernels/attn_mqa.cu (``mqa_tc_chunk``, ``mqa_tc_partial_kernel``, ``mqa_merge_kernel``) with mqa_chunk.cuh (``merge``): a block takes 16 heads of a token and 64 of its rows
// and leaves their sum, their largest score and the sum of their weights; the second launch, a block a head, puts these parts together with the head's sink. A prompt's launch (formhp_ds41_attn.cuh) walks through a
// token's 640 rows in one block: right where thousands of tokens fill the card, but for three tokens six blocks work and the rest of the card looks on. Here 120 do. Licence:
//
//   MIT License
//   Copyright (c) 2023-2026 The ggml authors
//
//   Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal
//   in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies
//   of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:
//
//   The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.
//
//   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
//   FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
//   IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
//
// OURS: the queries come in fp32 as the packed product writes them and are turned here by the angles the caller has; the ring holds fp32; a row's place follows from the token's position, which stands on the card; the
// products may add up in fp32 (kAcc = 32), as the launches do that this replaces; the second launch turns the sums back, rounds them to e4m3 (a power of two a 32 values) and stores fp16, output group by output group.
//
// 2. A TOKEN'S RAW ROW goes from the packed product straight to its place in the ring: normed, turned, rounded and stored by one launch (round_put).
// FROM BASALT v0.10.0, src/models/deepseek41/kernels/attn_index_window.cuh (``kv_window_row``, ``kv_window_kernel``), the same licence. OURS: the row comes as the product writes it, the angles are the caller's, the ring
// holds the e4m3 values in fp32, several conversations' rings may lie some bytes apart.
//
// 3. A SUBLAYER'S UPDATE GOES INTO THE FOUR STREAMS AND WHAT THE NEXT ONE READS OF THEM IS MADE ALONG WITH IT (round_turn): the mixed streams of a token are in the registers of its one block anyway.
// That such launches of a decode round are worth folding, and one block a row for the norm, is ExLlamaV3's (1.6.7, MIT, Copyright (c) 2025 Turboderp; exllamav3_ext/hc_fuse.cuh, hc_mix_fused), which folds the write into the
// next mix and does not do so for DeepSeek-V4.1's carried read weights (round_close: the update in the parts it comes in, OURS); the columns' arithmetic is Basalt's (src/kernels/cuda/mhc.cu ``hc_post_col``, ``hc_pre_col``). No code of either stands here as it was.
//
// Included behind formhp_ds41_attn.cuh, whose row formats and tensor-core calls it shares; compiles over formhp_host_sim.h too.
#pragma once

namespace formhp_ds41 {

constexpr int kRHeads = 16, kRTile = 16;             // heads of a block, rows of a tile
constexpr int kRRows = 64;                           // rows of a block, four tiles
constexpr int kRThreads = 256;                       // 8 warps
constexpr int kRPLd = kRTile + 8;
constexpr size_t kRSmem = (size_t) (kRHeads * kLd + kRTile * kLd + kRHeads * kRPLd) * 2 + (4 * (size_t) kRHeads * kRTile + kRHeads) * sizeof(float) + (kRTile + kRRows) * sizeof(int);

struct RoundArgs {
    const float* q;            // [T][64][512], not turned
    const float* c;            // [T][32] cos and
    const float* s;            // [T][32] sin of the token's angles
    const float* ring;         // [..][512] raw rows, a position's at its number modulo ring_rows
    const int64_t* at;         // [T] the tokens' positions
    const void* table;         // compressed rows, kRowBytes each
    const int64_t* pick;       // [T][own] rows of it, < 0 = none
    const int64_t* seen;       // [T] a row from here on = none
    const float* sink;         // [64]
    const int64_t* ring_from;  // [T] bytes behind ``ring`` where a token's own ring of ring_rows begins, and
    const int64_t* table_from; // [T] behind ``table`` where its own table does (several conversations side by side), multiples of 16; null = 0
    float* part;               // [T][64][blocks of rows][512], the first launch's sums
    float* ml;                 // [T][64][blocks of rows][2], their largest score and the sum of their weights
    void* out;                 // fp16 [64 / G][T][G][512]
    int32_t T, ring_rows, own, window, G;
    float scale;
    int32_t acc;               // 32 or 16: what the products add up in
    int32_t parts;             // blocks of rows a token: round_parts()
};

__host__ __device__ constexpr int round_parts(int window, int own) { return (window + kRRows - 1) / kRRows + (own + kRRows - 1) / kRRows; }

template <int kAcc>
__global__ void __launch_bounds__(kRThreads, 2) round_part(RoundArgs a) {
    FORMHP_DS41_SMEM(smraw, kRSmem);
    uint16_t* qh = reinterpret_cast<uint16_t*>(smraw);        // [16][520] the queries, times the scale
    uint16_t* ks = qh + kRHeads * kLd;                        // [16][520] the tile's rows, K and V
    uint16_t* ph = ks + kRTile * kLd;                         // [16][24]  their weights
    float* sp = reinterpret_cast<float*>(ph + kRHeads * kRPLd);   // [4][16][16] the scores by quarters of the width
    float* alpha_s = sp + 4 * kRHeads * kRTile;
    int* row_ok = reinterpret_cast<int*>(alpha_s + kRHeads);
    int* rowid = row_ok + kRTile;

    const int tid = (int) threadIdx.x, w = tid >> 5, lane = tid & 31;
    const int id = lane >> 3, r8 = lane & 7;
    const int cp = w & 1;                                     // 8 rows of the 16 (scores)
    const int kq = w >> 1;                                    // a quarter of the width (scores)
    const int row = tid >> 4, l16 = tid & 15;                 // loading: 16 threads a row, 32 values each
    const int slot = (int) blockIdx.x, h0 = (int) (blockIdx.y % (kHeads / kRHeads)) * kRHeads, t = (int) (blockIdx.y / (kHeads / kRHeads));
    const int raws = (a.window + kRRows - 1) / kRRows;
    const bool raw = slot < raws;
    const int64_t* from_t = raw ? a.ring_from : a.table_from;
    const size_t from = from_t ? (size_t) from_t[t] : 0;

    int r = -1;
    if (tid < kRRows) {
        const int j = (raw ? slot : slot - raws) * kRRows + tid;
        if (raw) {                                            // the window, oldest row first
            const int64_t p = a.at[t] - a.window + 1 + j;
            if (j < a.window && p >= 0) r = (int) (p % a.ring_rows);
        } else if (j < a.own) {
            const int64_t v = a.pick[(size_t) t * a.own + j];
            if (v >= 0 && v < a.seen[t]) r = (int) v;
        }
        rowid[tid] = r;
    }
    const bool any = __syncthreads_or(tid < kRRows && r >= 0 ? 1 : 0) != 0;
    const size_t head0 = (size_t) t * kHeads + h0;
    float* mlp = a.ml + (head0 * a.parts + slot) * 2;
    if (!any) {                                               // (the second launch leaves its sums where they are)
        if (tid < kRHeads) {
            mlp[(size_t) tid * a.parts * 2] = -INFINITY;
            mlp[(size_t) tid * a.parts * 2 + 1] = 0.0f;
        }
        return;
    }

    {   // the queries: four values a step, the last 64 of a head turned
        const uint4* src = reinterpret_cast<const uint4*>(a.q + head0 * kDim);
        const float *cs = a.c + (size_t) t * (kTurn / 2), *sn = a.s + (size_t) t * (kTurn / 2);
#pragma unroll
        for (int i = tid; i < kRHeads * (kDim / 4); i += kRThreads) {
            const uint4 v = src[i];
            const int h = i >> 7, e4 = i & 127, k = (e4 - (kDim - kTurn) / 4) * 2;
            float x0 = __uint_as_float(v.x), x1 = __uint_as_float(v.y), x2 = __uint_as_float(v.z), x3 = __uint_as_float(v.w);
            if (k >= 0) {
                const float c0 = cs[k], s0 = sn[k], c1 = cs[k + 1], s1 = sn[k + 1];
                const float y0 = x0 * c0 - x1 * s0, y2 = x2 * c1 - x3 * s1;
                x1 = x0 * s0 + x1 * c0;
                x3 = x2 * s1 + x3 * c1;
                x0 = y0;
                x2 = y2;
            }
            uint32_t* to = reinterpret_cast<uint32_t*>(qh + h * kLd + e4 * 4);
            to[0] = bits_of(__floats2half2_rn(x0 * a.scale, x1 * a.scale));
            to[1] = bits_of(__floats2half2_rn(x2 * a.scale, x3 * a.scale));
        }
    }

    const int hs = w * 2 + (lane >> 4), k16 = lane & 15;      // the softmax: a head a half warp, a row a lane
    float m = -INFINITY, l = 0.0f;
    float acc[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;
    uint4* dst = reinterpret_cast<uint4*>(ks + row * kLd + l16 * 32);

#pragma unroll 1
    for (int sub = 0; sub < kRRows / kRTile; ++sub) {
        const int at = rowid[sub * kRTile + row];
        const bool ok = at >= 0;
        if (!__syncthreads_or(ok ? 1 : 0)) continue;             // (nobody reads the tile before any more: this one goes there)
        if (l16 == 0) row_ok[row] = ok ? 1 : 0;
        if (!ok) {
#pragma unroll
            for (int i = 0; i < 4; ++i) dst[i] = make_uint4(0u, 0u, 0u, 0u);
        } else if (raw) {
            const uint4* src = reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(a.ring) + from + (size_t) at * kDim * sizeof(float)) + l16 * 8;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint4 u = src[2 * i], v = src[2 * i + 1];
                dst[i] = make_uint4(bits_of(__floats2half2_rn(__uint_as_float(u.x), __uint_as_float(u.y))), bits_of(__floats2half2_rn(__uint_as_float(u.z), __uint_as_float(u.w))),
                                    bits_of(__floats2half2_rn(__uint_as_float(v.x), __uint_as_float(v.y))), bits_of(__floats2half2_rn(__uint_as_float(v.z), __uint_as_float(v.w))));
            }
        } else {
            const uint8_t* row_at = static_cast<const uint8_t*>(a.table) + from + (size_t) at * kRowBytes;
            const uint4 v = reinterpret_cast<const uint4*>(row_at)[l16];
            const uint32_t s2 = reinterpret_cast<const uint16_t*>(row_at + kDim / 2)[l16];
            const __half2 s0 = scale_of(s2 & 0xffu), s1 = scale_of(s2 >> 8);
            dst[0] = codes8(v.x, s0);
            dst[1] = codes8(v.y, s0);
            dst[2] = codes8(v.z, s1);
            dst[3] = codes8(v.w, s1);
        }
        __syncthreads();
        {   // S = Q K^T, a quarter of the width a warp
            float cf[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                const int kb = kq * 128 + kk * 32;
                uint32_t b[4], a0[4], a1[4];
                ldsm4(b, ks + (cp * 8 + r8) * kLd + kb + id * 8);
                ldsm4(a0, qh + ((id & 1) * 8 + r8) * kLd + kb + (id >> 1) * 8);
                ldsm4(a1, qh + ((id & 1) * 8 + r8) * kLd + kb + 16 + (id >> 1) * 8);
                if constexpr (kAcc == 32) {
                    mma32(cf, a0, b[0], b[1]);
                    mma32(cf, a1, b[2], b[3]);
                } else {
                    uint32_t ch[2] = {0u, 0u};
                    mma16(ch, a0, b[0], b[1]);
                    mma16(ch, a1, b[2], b[3]);
                    const float2 f0 = __half22float2(half2_of(ch[0])), f1 = __half22float2(half2_of(ch[1]));
                    cf[0] += f0.x; cf[1] += f0.y; cf[2] += f1.x; cf[3] += f1.y;
                }
            }
            const int h = lane >> 2, col = cp * 8 + (lane & 3) * 2;
            sp[(kq * kRHeads + h) * kRTile + col] = cf[0];
            sp[(kq * kRHeads + h) * kRTile + col + 1] = cf[1];
            sp[(kq * kRHeads + h + 8) * kRTile + col] = cf[2];
            sp[(kq * kRHeads + h + 8) * kRTile + col + 1] = cf[3];
        }
        __syncthreads();
        {
            const bool there = row_ok[k16] != 0;
            const float sc = there ? (sp[hs * kRTile + k16] + sp[(kRHeads + hs) * kRTile + k16]) + (sp[(2 * kRHeads + hs) * kRTile + k16] + sp[(3 * kRHeads + hs) * kRTile + k16]) : -INFINITY;
            float mx = sc;
#pragma unroll
            for (int o = 8; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float nm = fmaxf(m, mx), keep = m == -INFINITY ? 0.0f : __expf(m - nm), p = there ? __expf(sc - nm) : 0.0f;
            float sum = p;
#pragma unroll
            for (int o = 8; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            l = l * keep + sum;
            m = nm;
            ph[hs * kRPLd + k16] = __half_as_ushort(__float2half_rn(p));
            if (k16 == 0) alpha_s[hs] = keep;
        }
        __syncthreads();
        {   // O = O alpha + P V, 64 of the width a warp
            const float k0 = alpha_s[lane >> 2], k1 = alpha_s[(lane >> 2) + 8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                acc[j][0] *= k0; acc[j][1] *= k0;
                acc[j][2] *= k1; acc[j][3] *= k1;
            }
            uint32_t p4[4];
            ldsm4(p4, ph + ((id & 1) * 8 + r8) * kRPLd + (id >> 1) * 8);
#pragma unroll
            for (int jj = 0; jj < 4; ++jj) {
                uint32_t b[4];
                ldsm4t(b, ks + ((id & 1) * 8 + r8) * kLd + w * 64 + jj * 16 + (id >> 1) * 8);
                if constexpr (kAcc == 32) {
                    mma32(acc[2 * jj], p4, b[0], b[1]);
                    mma32(acc[2 * jj + 1], p4, b[2], b[3]);
                } else {
#pragma unroll
                    for (int half = 0; half < 2; ++half) {
                        uint32_t d[2] = {0u, 0u};
                        mma16(d, p4, b[half * 2], b[half * 2 + 1]);
                        const float2 f0 = __half22float2(half2_of(d[0])), f1 = __half22float2(half2_of(d[1]));
                        acc[2 * jj + half][0] += f0.x; acc[2 * jj + half][1] += f0.y;
                        acc[2 * jj + half][2] += f1.x; acc[2 * jj + half][3] += f1.y;
                    }
                }
            }
        }
    }
    if (k16 == 0) {
        mlp[(size_t) hs * a.parts * 2] = m;
        mlp[(size_t) hs * a.parts * 2 + 1] = l;
    }
    float* o0 = a.part + ((head0 + (lane >> 2)) * a.parts + slot) * kDim + w * 64 + (lane & 3) * 2;
    float* o1 = o0 + (size_t) 8 * a.parts * kDim;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        o0[j * 8] = acc[j][0]; o0[j * 8 + 1] = acc[j][1];
        o1[j * 8] = acc[j][2]; o1[j * 8 + 1] = acc[j][3];
    }
}

// x0, x1 = two of 32 neighbouring values a power of two is shared by, sixteen lanes hold them: rounded to e4m3 (``deepseek_v41.quant_e4m3``)
__device__ __forceinline__ void round_e4m3(float& x0, float& x1) {
    float top = fmaxf(fabsf(x0), fabsf(x1));
#pragma unroll
    for (int o = 8; o; o >>= 1) top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, o));
    const int e = pow2_ceil_exp(fmaxf(top, 1e-4f) / 448.0f);
    const float up = pow2(e), down = pow2(254 - e);
    x0 = e4m3(fminf(fmaxf(x0 * down, -448.0f), 448.0f)) * up;
    x1 = e4m3(fminf(fmaxf(x1 * down, -448.0f), 448.0f)) * up;
}

// a head a block, two values a thread
__global__ void __launch_bounds__(kRThreads) round_join(RoundArgs a) {
    const int h = (int) blockIdx.x, t = (int) blockIdx.y, tid = (int) threadIdx.x;
    const size_t head = (size_t) t * kHeads + h;
    const float *ml = a.ml + head * a.parts * 2, *part = a.part + head * a.parts * kDim + 2 * tid;
    const float sink = a.sink[h];
    float most = sink;
    for (int i = 0; i < a.parts; ++i) most = fmaxf(most, ml[2 * i]);
    float over = __expf(sink - most), x0 = 0.0f, x1 = 0.0f;                     // (the head's sink: a weight with no row)
    for (int i = 0; i < a.parts; ++i) {
        const float m = ml[2 * i];
        if (m == -INFINITY) continue;
        const float e = __expf(m - most);
        over += ml[2 * i + 1] * e;
        x0 += part[(size_t) i * kDim] * e;
        x1 += part[(size_t) i * kDim + 1] * e;
    }
    over = 1.0f / over;
    x0 *= over;
    x1 *= over;
    const int k = tid - (kDim - kTurn) / 2;
    if (k >= 0) {
        const float co = a.c[(size_t) t * (kTurn / 2) + k], si = a.s[(size_t) t * (kTurn / 2) + k], y0 = x0 * co + x1 * si;
        x1 = x1 * co - x0 * si;
        x0 = y0;
    }
    round_e4m3(x0, x1);
    uint16_t* to = static_cast<uint16_t*>(a.out) + ((size_t) (h / a.G) * a.T + t) * ((size_t) a.G * kDim) + (size_t) (h % a.G) * kDim;
    reinterpret_cast<uint32_t*>(to)[tid] = bits_of(__floats2half2_rn(x0, x1));
}

// 0 = the kernels take them
__host__ inline int round_refuses(const RoundArgs* a) {
    if (!a || a->T < 1 || a->T > 4096 || a->own < 0 || a->window < 1 || a->window > 1024 || a->ring_rows < a->window || a->G < 1 || kHeads % a->G || (a->acc != 16 && a->acc != 32)) return 1;
    if (!a->q || !a->c || !a->s || !a->ring || !a->at || !a->sink || !a->part || !a->ml || !a->out || (a->own && (!a->table || !a->pick || !a->seen))) return 1;
    if ((((uintptr_t) a->q | (uintptr_t) a->ring | (a->own ? (uintptr_t) a->table : 0u)) & 15u) != 0u || (((uintptr_t) a->out) & 3u) != 0u) return 1;
    return a->parts != round_parts(a->window, a->own);
}

struct RowArgs {
    const void* raw;           // [T][512] the rows as the packed product writes them, fp16 (half) or fp32
    const float* w;            // [512] the norm's weight
    const float* c;            // [T][32] cos and
    const float* s;            // [T][32] sin of the tokens' angles
    float* ring;               // [..][512], a position's row at its number modulo ring_rows
    const int64_t* at;         // [T] the tokens' positions
    const int64_t* ring_from;  // [T] bytes behind ``ring`` where a token's own ring begins; null = 0
    int32_t T, ring_rows, half;
    float eps;
};

// a row a block, two values a thread
__global__ void __launch_bounds__(kRThreads) round_put(RowArgs a) {
    __shared__ float red[kRThreads / 32];
    const int t = (int) blockIdx.x, tid = (int) threadIdx.x, lane = tid & 31;
    float x0, x1;
    if (a.half) {
        const float2 v = __half22float2(half2_of(static_cast<const uint32_t*>(a.raw)[(size_t) t * (kDim / 2) + tid]));
        x0 = v.x;
        x1 = v.y;
    } else {
        const float* v = static_cast<const float*>(a.raw) + (size_t) t * kDim + 2 * tid;
        x0 = v[0];
        x1 = v[1];
    }
    float sum = x0 * x0 + x1 * x1;
#pragma unroll
    for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    if (lane == 0) red[tid >> 5] = sum;
    __syncthreads();
    sum = 0.0f;
#pragma unroll
    for (int i = 0; i < kRThreads / 32; ++i) sum += red[i];
    const float n = 1.0f / sqrtf(sum / kDim + a.eps);
    x0 *= n * a.w[2 * tid];
    x1 *= n * a.w[2 * tid + 1];
    const int k = tid - (kDim - kTurn) / 2;
    if (k >= 0) {
        const float co = a.c[(size_t) t * (kTurn / 2) + k], si = a.s[(size_t) t * (kTurn / 2) + k], y0 = x0 * co - x1 * si;
        x1 = x0 * si + x1 * co;
        x0 = y0;
    }
    round_e4m3(x0, x1);
    float* to = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(a.ring) + (a.ring_from ? a.ring_from[t] : 0)) + (size_t) (a.at[t] % a.ring_rows) * kDim + 2 * tid;
    to[0] = x0;
    to[1] = x1;
}

constexpr int kTThreads = 512, kTVec = 3;           // 16 warps, and how many groups of four values a thread has at the most

struct TurnArgs {
    const float* y;            // [T][D] the sublayer's update
    const float* h;            // [T][4][D] the streams
    const float* post;         // [T][4] how much of the update goes into each
    const float* comb;         // [T][4][4] stream i's part in stream j: comb[i][j]
    const float* pre;          // [T][4] what the next sublayer reads of each
    const float* w;            // [D] its norm's weight
    float* to;                 // [T][4][D] the streams behind the update
    float* x32;                // [T][D] what it reads, normed, in fp32 and
    void* x16;                 // [T][D] in fp16
    int32_t T, D;
    float eps;
};

// An update that is not put together yet: the routed experts' rows as the window hands them over, the shared expert's, and a direction that is taken out of their sum by the strength its request asks for (srt/projection).
struct CloseArgs {
    TurnArgs turn;             // ``y`` null where y16 is given
    const uint16_t* y16;       // [T][D] bf16
    const float* more;         // [T][D] added to it; null = nothing
    const float* direction;    // [D] of unit length; null = nothing is taken out
    const float* strength;     // [..] one for every ``per`` tokens
    uint16_t* xb;              // [T][D] what is read next, in bf16 too; null = nobody wants it
    float gain;
    int32_t per;
};

__device__ __forceinline__ float bf_value(uint32_t b) { return __uint_as_float(b << 16); }
__device__ __forceinline__ uint32_t bf_bits(float v) {          // to the nearest, a tie to the even one
    const uint32_t u = __float_as_uint(v);
    return v != v ? 0x7fc0u : (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
}
__device__ __forceinline__ float block_sum_t(float v, float* red, int tid) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if ((tid & 31) == 0) red[tid >> 5] = v;
    __syncthreads();
    v = 0.0f;
#pragma unroll
    for (int i = 0; i < kTThreads / 32; ++i) v += red[i];
    __syncthreads();                                            // (whoever adds up next writes there)
    return v;
}

// a token a block; ``more`` = the update's parts (kParts), null otherwise
template <bool kParts>
__device__ __forceinline__ void turned_token(const TurnArgs& a, const CloseArgs* more) {
    __shared__ float red[kTThreads / 32];
    const int t = (int) blockIdx.x, tid = (int) threadIdx.x, n4 = a.D / 4;
    const float4 *y = reinterpret_cast<const float4*>(a.y + (size_t) t * a.D), *h = reinterpret_cast<const float4*>(a.h + (size_t) t * 4 * a.D), *w = reinterpret_cast<const float4*>(a.w);
    float4 *to = reinterpret_cast<float4*>(a.to + (size_t) t * 4 * a.D), *x32 = reinterpret_cast<float4*>(a.x32 + (size_t) t * a.D);
    const float *post = a.post + (size_t) t * 4, *comb = a.comb + (size_t) t * 16, *pre = a.pre + (size_t) t * 4;
    float4 ys[kTVec], hs[kTVec][4], x[kTVec];
#pragma unroll
    for (int v = 0; v < kTVec; ++v) {                         // every load of the thread on its way before the first is needed
        const int i = tid + v * kTThreads;
        if (i < n4) {
            if (kParts && more->y16) {
                const uint2 u = reinterpret_cast<const uint2*>(more->y16 + (size_t) t * a.D)[i];
                ys[v] = make_float4(bf_value(u.x & 0xffffu), bf_value(u.x >> 16), bf_value(u.y & 0xffffu), bf_value(u.y >> 16));
            } else {
                ys[v] = y[i];
            }
#pragma unroll
            for (int s = 0; s < 4; ++s) hs[v][s] = h[(size_t) s * n4 + i];
        }
    }
    if (kParts) {
        if (more->more) {
            const float4* m = reinterpret_cast<const float4*>(more->more + (size_t) t * a.D);
#pragma unroll
            for (int v = 0; v < kTVec; ++v) {
                const int i = tid + v * kTThreads;
                if (i < n4) {
                    const float4 u = m[i];
                    ys[v] = make_float4(ys[v].x + u.x, ys[v].y + u.y, ys[v].z + u.z, ys[v].w + u.w);
                }
            }
        }
        const float by = more->direction ? more->gain * more->strength[t / more->per] : 0.0f;
        if (by != 0.0f) {                                       // (the whole block alike)
            const float4* d = reinterpret_cast<const float4*>(more->direction);
            float along = 0.0f;
#pragma unroll
            for (int v = 0; v < kTVec; ++v) {
                const int i = tid + v * kTThreads;
                if (i < n4) along = fmaf(ys[v].x, d[i].x, fmaf(ys[v].y, d[i].y, fmaf(ys[v].z, d[i].z, fmaf(ys[v].w, d[i].w, along))));
            }
            along = -by * block_sum_t(along, red, tid);
#pragma unroll
            for (int v = 0; v < kTVec; ++v) {
                const int i = tid + v * kTThreads;
                if (i < n4) ys[v] = make_float4(fmaf(along, d[i].x, ys[v].x), fmaf(along, d[i].y, ys[v].y), fmaf(along, d[i].z, ys[v].z), fmaf(along, d[i].w, ys[v].w));
            }
        }
    }
    float sum = 0.0f;
#pragma unroll
    for (int v = 0; v < kTVec; ++v) {
        const int i = tid + v * kTThreads;
        if (i >= n4) continue;
        float4 r = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float p = post[j], q = pre[j];
            float4 o = make_float4(p * ys[v].x, p * ys[v].y, p * ys[v].z, p * ys[v].w);
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const float c = comb[s * 4 + j];
                o.x = fmaf(c, hs[v][s].x, o.x); o.y = fmaf(c, hs[v][s].y, o.y);
                o.z = fmaf(c, hs[v][s].z, o.z); o.w = fmaf(c, hs[v][s].w, o.w);
            }
            to[(size_t) j * n4 + i] = o;
            r.x = fmaf(q, o.x, r.x); r.y = fmaf(q, o.y, r.y);
            r.z = fmaf(q, o.z, r.z); r.w = fmaf(q, o.w, r.w);
        }
        x[v] = r;
        sum = fmaf(r.x, r.x, fmaf(r.y, r.y, fmaf(r.z, r.z, fmaf(r.w, r.w, sum))));
    }
    sum = block_sum_t(sum, red, tid);
    const float n = 1.0f / sqrtf(sum / a.D + a.eps);
    uint32_t* x16 = reinterpret_cast<uint32_t*>(static_cast<uint16_t*>(a.x16) + (size_t) t * a.D);
#pragma unroll
    for (int v = 0; v < kTVec; ++v) {
        const int i = tid + v * kTThreads;
        if (i >= n4) continue;
        const float4 g = w[i], r = x[v];
        const float4 o = make_float4(r.x * n * g.x, r.y * n * g.y, r.z * n * g.z, r.w * n * g.w);
        x32[i] = o;
        x16[2 * i] = bits_of(__floats2half2_rn(o.x, o.y));
        x16[2 * i + 1] = bits_of(__floats2half2_rn(o.z, o.w));
        if (kParts && more->xb) reinterpret_cast<uint2*>(more->xb + (size_t) t * a.D)[i] = make_uint2(bf_bits(o.x) | (bf_bits(o.y) << 16), bf_bits(o.z) | (bf_bits(o.w) << 16));
    }
}
__global__ void __launch_bounds__(kTThreads, 1) round_turn(TurnArgs a) { turned_token<false>(a, nullptr); }
__global__ void __launch_bounds__(kTThreads, 1) round_close(CloseArgs a) { turned_token<true>(a.turn, &a); }

__host__ inline int turn_refuses(const TurnArgs* a, bool parts) {
    if (!a || a->T < 1 || a->T > 65535 || a->D < 4 || a->D % 4 || a->D > 4 * kTVec * kTThreads || (!a->y && !parts) || !a->h || !a->post || !a->comb || !a->pre || !a->w || !a->to || !a->x32 || !a->x16) return 1;
    return (((uintptr_t) a->y | (uintptr_t) a->h | (uintptr_t) a->w | (uintptr_t) a->to | (uintptr_t) a->x32) & 15u) != 0u || ((uintptr_t) a->x16 & 3u) != 0u || a->to == a->h;
}

__host__ inline int round_turn_refuses(const TurnArgs* a) { return turn_refuses(a, false); }
__host__ inline int round_close_refuses(const CloseArgs* a) {
    if (!a || turn_refuses(&a->turn, true) || !a->turn.y == !a->y16 || (a->direction && (!a->strength || a->per < 1))) return 1;
    return (((uintptr_t) a->y16 | (uintptr_t) a->xb) & 7u) != 0u || (((uintptr_t) a->more | (uintptr_t) a->direction) & 15u) != 0u;
}

__host__ inline int round_put_refuses(const RowArgs* a) {
    return !a || a->T < 1 || a->T > 65535 || a->ring_rows < 1 || !a->raw || !a->w || !a->c || !a->s || !a->ring || !a->at;
}

}  // namespace formhp_ds41
