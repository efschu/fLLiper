// SPDX-License-Identifier: MIT
//
// What DeepSeek-V4.1's search of its compressed rows scores a row by, on the FP4 tensor cores: sum over 32 heads of weight x relu(query . key), 128 values a head, for eight tokens x every
// row; 64 rows a tile.
//
// FROM BASALT v0.10.0, src/models/deepseek41/kernels/attn_index_score.cuh ``idx_score_tc_kernel`` and its helpers (load_q_mxfp4, pack_q_group32, mma16864_mxfp4, cp_async16_z), and
// the rows of 80 bytes of its attn_index.hpp: 16 heads a warp, the queries packed once a block into the product's registers, the rows read a tile ahead into shared memory. Its licence:
//
//   MIT License
//   Copyright (c) 2023-2026 The ggml authors
//
//   Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including
//   without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to
//   the following conditions:
//
//   The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.
//
//   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
//   IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
//   SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
//
// OURS: how far a token sees comes as a number of rows, a tile none of a block's tokens sees costs no product; the codes are worked out without the cards' own conversion, so that the body runs on the host too
// (formhp_ds41_search_sim.cpp); both warps of a token write 32 scores each, a line of memory at a time; how many blocks share the rows is the caller's to say (packing the queries is most of a block's work where
// it walks few tiles); the packing of the model's fp8 keys.
//
// NOTHING IS ROUNDED IN A CODE: queries and keys come as 4-bit values (e2m1: 0, 0.5, 1, 1.5, 2, 3, 4, 6) times a power of two a 32 values. The largest of 32 is 4 or 6 such steps, or 3, which are 6 of half the
// step, and the others stand on the finer steps as well.
#pragma once
#include <cstddef>
#include <cstdint>

namespace formhp_ds41s {

constexpr int kHeads = 32, kDim = 128;
constexpr int kTok = 8, kRows = 64;                       // tokens and rows of a tile
constexpr int kThreads = kTok * 64;                       // two warps a token
constexpr int kRowBytes = 80, kRowWords = kRowBytes / 4, kRowChunks = kRowBytes / 16;    // 64 bytes of codes (the even value in the low nibble), 4 scales (ue8m0), 12 of nothing
constexpr int kStages = 2;
constexpr size_t kSmem = (size_t) kStages * kRows * kRowBytes + (size_t) 2 * kTok * kRows * sizeof(float);

struct Args {
    const float* q;            // [T][32][128] e2m1 values times a power of two a 32
    const float* w;            // [T][32]
    const int64_t* seen;       // [T] how many rows a token sees
    const void* rows;          // [n][80]
    float* out;                // [T][n]; -inf from ``seen`` on
    int64_t n;
    int32_t T;
    int32_t across;            // blocks that share the rows of a tile of tokens; each walks on by so many tiles
};

struct PackArgs {
    const void* keys;          // fp8 e5m2 [n][128]
    void* rows;                // [n][80]
    int64_t first, n;          // rows first .. first + n - 1 of both
};

// the scale's exponent (ue8m0: 2^(byte - 127)) of 32 values whose largest is ``a``: a is four or six times it
__device__ __forceinline__ uint32_t scale_byte(float a) {
    return a > 0.0f ? ((__float_as_uint(a) >> 23) & 0xffu) - 2u : 127u;
}

// the code of a value that stands on the steps of ``inv`` = 1 / scale: 0 .5 1 1.5 | 2 3 | 4 6 -> 0 .. 7, the sign in front
__device__ __forceinline__ uint32_t code_of(float v, float inv) {
    const uint32_t a = (uint32_t) (fabsf(v) * inv * 2.0f + 0.25f);
    const uint32_t c = a < 4u ? a : a < 8u ? 2u + (a >> 1) : 4u + (a >> 2);
    return c | (v < 0.0f ? 8u : 0u);
}

__device__ __forceinline__ float inverse_of(uint32_t scale) { return __uint_as_float((254u - scale) << 23); }

// eight codes of this lane and the scale of the 32 values that four neighbouring lanes hold together
__device__ __forceinline__ uint32_t pack32(const float* v, int part, uint32_t& scale) {
    const float* mine = v + part * 8;
    float a = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) a = fmaxf(a, fabsf(mine[i]));
    a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 1));
    a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 2));
    scale = scale_byte(a);
    const float inv = inverse_of(scale);
    uint32_t r = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) r |= code_of(mine[i], inv) << (4 * i);
    return r;
}

// 16 heads of a token in a warp's registers, and what they give for 8 kCols rows
struct Heads {
    uint32_t a0[4], a1[4], s0, s1;
    float w0, w1;

    __device__ __forceinline__ void take(const float* q, const float* w, int half) {
        const int lane = (int) (threadIdx.x & 31u), group = lane >> 2, tig = lane & 3;
        const float* lo = q + (half * 16 + group) * kDim;
        const float* hi = lo + 8 * kDim;
        uint32_t sl[4], sh[4];
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            uint32_t* r = g < 2 ? a0 : a1;
            r[(g & 1) * 2] = pack32(lo + 32 * g, tig, sl[g]);
            r[(g & 1) * 2 + 1] = pack32(hi + 32 * g, tig, sh[g]);
        }
        const uint32_t* s = (lane & 1) ? sh : sl;         // (an even lane holds the scales of row ``group``, an odd one of row ``group`` + 8)
        s0 = s[0] | (s[1] << 8);
        s1 = s[2] | (s[3] << 8);
        w0 = w[half * 16 + group];
        w1 = w[half * 16 + group + 8];
    }

    template <int kCols>
    __device__ __forceinline__ void score(const uint32_t* tile, float* sums) const {
        const int lane = (int) (threadIdx.x & 31u), group = lane >> 2, tig = lane & 3;
        float acc[kCols][4];
#pragma unroll
        for (int c = 0; c < kCols; ++c) {
            acc[c][0] = acc[c][1] = acc[c][2] = acc[c][3] = 0.0f;
            const uint32_t* b = tile + (c * 8 + group) * kRowWords;
            const uint32_t sb = b[16];
            mma_fp4(acc[c], a0, b[tig], b[4 + tig], s0, sb & 0xffffu);
            mma_fp4(acc[c], a1, b[8 + tig], b[12 + tig], s1, sb >> 16);
        }
#pragma unroll
        for (int c = 0; c < kCols; ++c) {
            float x = fmaxf(acc[c][0], 0.0f) * w0 + fmaxf(acc[c][2], 0.0f) * w1, y = fmaxf(acc[c][1], 0.0f) * w0 + fmaxf(acc[c][3], 0.0f) * w1;
#pragma unroll
            for (int o = 16; o >= 4; o >>= 1) {
                x += __shfl_xor_sync(0xffffffffu, x, o);
                y += __shfl_xor_sync(0xffffffffu, y, o);
            }
            if (group == 0) {
                sums[c * 8 + tig * 2] = x;
                sums[c * 8 + tig * 2 + 1] = y;
            }
        }
    }
};

// a thread a group of 32 values, 64 rows a block
constexpr int kPackThreads = 256;
__global__ void __launch_bounds__(kPackThreads) pack(PackArgs a) {
    const int64_t i = (int64_t) blockIdx.x * kPackThreads + threadIdx.x;
    if (i >= a.n * 4) return;
    const int64_t row = a.first + (i >> 2);
    const int g = (int) (i & 3);
    const uint32_t* src = reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(a.keys) + row * kDim + g * 32);
    uint32_t b[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) b[j] = src[j];
    uint32_t most = 0;                                    // (an fp8's bits without the sign rise with its size)
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        const uint32_t m = (b[j >> 2] >> (8 * (j & 3))) & 0x7fu;
        most = m > most ? m : most;
    }
    const uint32_t scale = scale_byte(wide_of(most));
    const float inv = inverse_of(scale);
    uint32_t c[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        c[j] = 0;
#pragma unroll
        for (int k = 0; k < 8; ++k) c[j] |= code_of(wide_of((b[2 * j + (k >> 2)] >> (8 * (k & 3))) & 0xffu), inv) << (4 * k);
    }
    uint8_t* dst = static_cast<uint8_t*>(a.rows) + row * kRowBytes;
    *reinterpret_cast<uint4*>(dst + g * 16) = make_uint4(c[0], c[1], c[2], c[3]);
    dst[64 + g] = (uint8_t) scale;
}

__global__ void __launch_bounds__(kThreads, 2) every(Args a) {
    FORMHP_DS41S_SMEM(smraw, kSmem);
    uint32_t* tiles = reinterpret_cast<uint32_t*>(smraw);
    float* part = reinterpret_cast<float*>(tiles + (size_t) kStages * kRows * kRowWords);        // [2][8][64] the sums of 16 heads each

    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int tok = warp >> 1, half = warp & 1;
    const int64_t t0 = (int64_t) blockIdx.y * kTok, t = t0 + tok;
    const bool there = t < a.T;                           // (the last block's tokens may be fewer)

    int64_t most = 0;
#pragma unroll
    for (int i = 0; i < kTok; ++i) {
        const int64_t s = t0 + i < a.T ? a.seen[t0 + i] : 0;
        most = s > most ? s : most;
    }
    most = most < a.n ? most : a.n;
    const int64_t mine = there ? a.seen[t] : 0;

    Heads h;
    if (there) h.take(a.q + (size_t) t * kHeads * kDim, a.w + (size_t) t * kHeads, half);

    const uint8_t* rows = static_cast<const uint8_t*>(a.rows);
    const int64_t stride = (int64_t) a.across * kRows;
    const auto load = [&](int stage, int64_t base) {
        uint8_t* dst = reinterpret_cast<uint8_t*>(tiles + stage * (kRows * kRowWords));
        if (tid < kRows * kRowChunks) {
            const int r = tid / kRowChunks, c = tid - r * kRowChunks;
            const bool ok = base + r < most;
            ahead16(dst + r * kRowBytes + c * 16, rows + (ok ? base + r : 0) * kRowBytes + c * 16, ok ? 16 : 0);
        }
    };

    int64_t base = (int64_t) blockIdx.x * kRows;
    if (base < most) load(0, base);
    ahead_group();
    int stage = 0;
    for (; base < most; base += stride, stage ^= 1) {
        if (base + stride < most) load(stage ^ 1, base + stride);
        ahead_group();
        ahead_wait();                                     // (all but the group just sent)
        __syncthreads();
        if (there) {
            const uint32_t* tile = tiles + stage * (kRows * kRowWords);
            h.score<8>(tile, part + (half * kTok + tok) * kRows);
        }
        __syncthreads();
        const int64_t r = base + half * 32 + lane;
        if (there && r < a.n) a.out[t * a.n + r] = r < mine ? part[tok * kRows + half * 32 + lane] + part[(kTok + tok) * kRows + half * 32 + lane] : -INFINITY;
    }
    for (; there && base < a.n; base += stride) {         // (rows no token of the block sees)
        const int64_t r = base + half * 32 + lane;
        if (r < a.n) a.out[t * a.n + r] = -INFINITY;
    }
}

}  // namespace formhp_ds41s
