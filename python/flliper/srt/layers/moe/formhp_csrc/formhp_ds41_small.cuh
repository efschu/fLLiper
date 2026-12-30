// SPDX-License-Identifier: MIT
//
// formhp_ds41_small.cuh -- what a decode round of DeepSeek-V4.1 did in some seven hundred launches of torch, in a few (models/deepseek_v41_small.py).
//
//   dots       some tokens' rows times a matrix of up to a thousand rows, the matrix read once for all of them
//   squeeze    a token's compressed row: the open group's softmax over the products, RMS norm, its index key by a second product, both turned by the angle of the group's first position, rounded and packed
//              into the tables
//   ask        the search's queries: turned, rounded to e2m1 under a power of two a 32 values, fp16
//   pick       the router's choice: the best experts by sqrt(softplus(score)) + bias, and their weights without it
//   choose     .. and what the window of the experts makes of it (layers/moe/formhp_window_prep.py): who of them is where, in one launch
//   norm       RMS norm of a token's row -> fp16
//   six        some tokens' rows times a matrix in six bits (Q6_K, repacked), the matrix read once for all of them
//   six_wide   the same on the tensor cores, up to sixteen tokens: the matrix is unpacked once whatever their number
//   mix        an Engram block's update of the four streams: each one's gate out of its key, then the value through it
//   open_rows  rows of that matrix in fp16, for a prompt's product
//   fold       what a hyper-connection reads of the four streams: their products with its 24 rows and their squares, a stream a part, the rows read once for all tokens
//   settle     .. and makes of it: the weights the next step reads with, the weights an update is written with, and the balanced mixing matrix
//
// FROM Basalt (MIT License, Copyright (c) 2026 Jesus Gulfo): ``dots`` after router_logits_5120_kernel (src/kernels/cuda/router.cu at d8e391a93: a matrix row read once for every token, streamed), itself after llama.cpp;
// ``pick`` after router_select_warp_kernel (router.cu: a warp a token, the experts in its registers), and ``choose`` begins while the products end, as the kernels of a layer there do (include/basalt/kernels/pdl.hpp);
// ``squeeze`` after compress_kernel and index_key_kernel (src/models/deepseek41/kernels/attn_index_window.cuh). OURS: norm, key, turning and packing of a token in one block, into this tree's tables (deepseek_v41.pack_rows,
// keys in fp8 e5m2), the group's other token from the same round or from the ring of open groups, several conversations in one round.
// ``mix`` after engram_kernel (src/models/deepseek41/kernels/engram.cu), itself after llama.cpp; the block format of ``six`` and ``open_rows`` is llama.cpp's Q6_K (ggml-quants.c), the repacked rows, the kernels over them
// and the sums of eight in nine shuffles are OURS. Licence of the parts after llama.cpp:
//
//   MIT License
//   Copyright (c) 2023-2026 The ggml authors
//
//   Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without
//   limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following
//   conditions: The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.
//
//   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO
//   EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR
//   THE USE OR OTHER DEALINGS IN THE SOFTWARE.
//
// Compiled for the cards by formhp_ds41_small.cu and over formhp_host_sim.h for the tests.
#pragma once
#include <cstddef>
#include <cstdint>

namespace formhp_ds41_small {

constexpr int kDThreads = 256, kDVec = 8;                       // dots: groups of four values a thread has at the most (D <= 8192)
constexpr int kDTokens = 8;                                     // .. tokens of one launch
constexpr int kDWide[] = {12, 16};                              // .. and what ``dots`` alone takes besides
constexpr int kLat = 512, kKey = 128, kTurn = 64;               // a compressed row, its key, and how many of either's last values turn
constexpr int kRowBytes = kLat / 2 + kLat / 16;                 // e2m1 codes, the even value in the low nibble, then an e4m3 scale a 16 values
constexpr int kKeyOuts = kKey / (kLat / 32);                    // squeeze: rows of the key's matrix a warp

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
// 2^ceil(log2(x)) of a positive normal x: its exponent field
__device__ __forceinline__ int pow2_up(float x) {
    const uint32_t u = __float_as_uint(x);
    return (int) (u >> 23) + ((u & 0x7fffffu) ? 1 : 0);
}
__device__ __forceinline__ float pow2(int e) { return __uint_as_float((uint32_t) e << 23); }          // 2^(e - 127)
// the nearest e2m1 value of |v| <= 6 without its sign, ties to the even one of its grid (deepseek_v41._to_e2m1)
__device__ __forceinline__ float e2m1(float a) {
    const float step = a < 2.0f ? 0.5f : a < 4.0f ? 1.0f : 2.0f;
    return rintf(a / step) * step;
}
__device__ __forceinline__ uint32_t e2m1_code(float q) {        // 0 .5 1 1.5 2 3 4 6 -> 0 .. 7
    const int a = (int) (q * 2.0f);
    return (uint32_t) (a < 4 ? a : a < 8 ? 4 + (a - 4) / 2 : 6 + (a - 8) / 4);
}

struct Dots {
    const float* x;            // [T][D]
    const void* w;             // [R][D] fp32, or fp16 where ``half`` says so
    const void* w2;            // [R][D] a second matrix, its products behind the first one's; null = none
    float* out;                // [T][ld]
    int32_t T, R, D, ld;
    float scale;
    int32_t half;
};

template <bool H>
__device__ __forceinline__ float4 four_of(const void* w, size_t at) {
    if constexpr (H) {
        const uint2 u = static_cast<const uint2*>(w)[at];
        return make_float4(half_value((uint16_t) (u.x & 0xffffu)), half_value((uint16_t) (u.x >> 16)), half_value((uint16_t) (u.y & 0xffffu)), half_value((uint16_t) (u.y >> 16)));
    } else {
        return static_cast<const float4*>(w)[at];
    }
}

// Grid (rows of the matrix or of both) / G. Every thread has its columns; the matrix' next values are on their way before the tokens' sums need them.
template <int G, int NT, bool H>
__global__ void __launch_bounds__(kDThreads) dots(Dots a) {
    grid_go();                                                // (who comes behind it with ``choose``'s attribute may stand ready: it waits for the end of this one before it reads)
    constexpr int kW = kDThreads / 32;
    __shared__ float red[G][NT][kW];
    const int tid = (int) threadIdx.x, lane = tid & 31, warp = tid >> 5, r0 = (int) blockIdx.x * G, n4 = a.D / 4;
    float acc[G][NT];
#pragma unroll
    for (int g = 0; g < G; ++g)
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[g][t] = 0.0f;
#pragma unroll
    for (int c = 0; c < kDVec; ++c) {
        const int i = tid + c * kDThreads;
        if (i < n4) {
            float4 vx[NT];
#pragma unroll
            for (int t = 0; t < NT; ++t) vx[t] = reinterpret_cast<const float4*>(a.x + (size_t) t * a.D)[i];
#pragma unroll
            for (int g = 0; g < G; ++g) {
                const int r = r0 + g;
                const float4 m = four_of<H>(r < a.R ? a.w : a.w2, (size_t) (r < a.R ? r : r - a.R) * n4 + i);
#pragma unroll
                for (int t = 0; t < NT; ++t) acc[g][t] = fmaf(m.w, vx[t].w, fmaf(m.z, vx[t].z, fmaf(m.y, vx[t].y, fmaf(m.x, vx[t].x, acc[g][t]))));
            }
        }
    }
#pragma unroll
    for (int g = 0; g < G; ++g)
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float s = warp_sum(acc[g][t]);
            if (lane == 0) red[g][t][warp] = s;
        }
    __syncthreads();
    if (tid < G * NT) {
        const int g = tid / NT, t = tid % NT;
        float s = 0.0f;
#pragma unroll
        for (int i = 0; i < kW; ++i) s += red[g][t][i];
        a.out[(size_t) t * a.ld + r0 + g] = s * a.scale;
    }
}

struct Squeeze {
    const float* raw;          // [T][ratio][512] the tokens' products with the value matrix, and with the gate's where two tokens share a row
    const float* norm;         // [512]
    const float* wk;           // [128][512] the key's matrix
    const float* key_norm;     // [128]
    const float* freq;         // [32] turns a position
    const int64_t* pos;        // [T]
    const int64_t* talk;       // [T] the conversation a token is of, null = all of one
    float* open_v;             // [held][512] the first conversation's open groups: values and gates of its last tokens, a position's at its number modulo held; null where a row has one token
    float* open_g;
    uint8_t* rows;             // [n][288] its compressed rows and
    uint8_t* keys;             // [n][128] keys
    int64_t open_step, rows_step, keys_step;      // bytes from one conversation's part to the next one's
    int32_t T, ratio, held;
    float eps;
};

// A token a block, a value a thread. A token that closes no group leaves its products in the ring and writes no row.
__global__ void __launch_bounds__(kLat) squeeze(Squeeze a) {
    __shared__ float y[kLat];
    __shared__ float red[kLat / 32];
    const int t = (int) blockIdx.x, c = (int) threadIdx.x, lane = c & 31, warp = c >> 5;
    const int64_t p = a.pos[t], mine = a.talk ? a.talk[t] : 0;
    const float* raw = a.raw + (size_t) t * a.ratio * kLat;
    float v = raw[c];
    if (a.ratio == 2) {
        const float g = raw[kLat + c];
        float *ov = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(a.open_v) + mine * a.open_step), *og = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(a.open_g) + mine * a.open_step);
        const size_t at = (size_t) (p % a.held) * kLat + c;
        ov[at] = v;
        og[at] = g;
        if (!(p & 1)) return;                                 // (the whole block: a group begins)
        float v0, g0;
        if (t > 0 && a.pos[t - 1] == p - 1 && (!a.talk || a.talk[t - 1] == mine)) {              // the token before is of this round: its block may not have stored it yet
            v0 = raw[c - 2 * kLat];
            g0 = raw[c - kLat];
        } else {
            const size_t before = (size_t) ((p - 1) % a.held) * kLat + c;
            v0 = ov[before];
            g0 = og[before];
        }
        const float most = fmaxf(g0, g), e0 = expf(g0 - most), e1 = expf(g - most);
        v = (v0 * e0 + v * e1) / (e0 + e1);
    }
    float sum = warp_sum(v * v);
    if (lane == 0) red[warp] = sum;
    __syncthreads();
    sum = 0.0f;
#pragma unroll
    for (int i = 0; i < kLat / 32; ++i) sum += red[i];
    y[c] = v * (1.0f / sqrtf(sum / kLat + a.eps)) * a.norm[c];
    __syncthreads();

    // the key: its matrix times the row as it is before it turns, eight of its values a warp
    float k = 0.0f, ks = 0.0f;
#pragma unroll
    for (int i = 0; i < kKeyOuts; ++i) {
        const float* w = a.wk + (size_t) (warp * kKeyOuts + i) * kLat;
        float s = 0.0f;
#pragma unroll
        for (int j = 0; j < kLat / 32; ++j) s = fmaf(w[lane + 32 * j], y[lane + 32 * j], s);
        s = warp_sum(s);
        if (lane == i) k = s;                                 // (lanes 0 .. 7 of a warp hold its eight)
    }

    const float first = (float) (p + 1 - a.ratio);            // the group's first position turns both
    float o = y[c];
    if (c >= kLat - kTurn) {
        const int pair = (c - (kLat - kTurn)) >> 1;
        const float x0 = y[kLat - kTurn + 2 * pair], x1 = y[kLat - kTurn + 2 * pair + 1], w = first * a.freq[pair], co = cosf(w), si = sinf(w);
        o = (c & 1) ? x0 * si + x1 * co : x0 * co - x1 * si;
    }
    {   // the row: e2m1 under an e4m3 scale a 16 values
        float most = fabsf(o);
#pragma unroll
        for (int s = 8; s; s >>= 1) most = fmaxf(most, __shfl_xor_sync(0xffffffffu, most, s));
        const float want = fmaxf(most, 6.0f * 0.001953125f) / 6.0f;      // (2^-9, the smallest e4m3 value)
        const uint32_t u = __float_as_uint(want);
        const int e = (int) (u >> 23) - 127, grid = (e < -6 ? -6 : e) - 3;                       // three bits below the value's own, 2^-9 at the least
        const float m = rintf(want * pow2(127 - grid)), scale = m * pow2(127 + grid);             // m <= 16
        const int over = m >= 16.0f ? 1 : 0, ee = grid + 3 + 7 + over;                            // the biased exponent; a value below 2^-6 has none
        const uint32_t byte = m < 8.0f ? (uint32_t) m : ((uint32_t) ee << 3) | (over ? 0u : (uint32_t) m - 8u);
        const float q = e2m1(fminf(fabsf(o / scale), 6.0f));
        const uint32_t code = e2m1_code(q) | (o < 0.0f && q > 0.0f ? 8u : 0u), other = (uint32_t) __shfl_xor_sync(0xffffffffu, (float) code, 1);
        uint8_t* row = a.rows + mine * a.rows_step + (p / a.ratio) * kRowBytes;
        if (!(c & 1)) row[c >> 1] = (uint8_t) (code | (other << 4));
        if (!(c & 15)) row[kLat / 2 + (c >> 4)] = (uint8_t) byte;
    }

    __syncthreads();                                          // (nobody reads the row any more: the key takes its place)
    const bool has = lane < kKeyOuts;
    const int kc = warp * kKeyOuts + lane;
    ks = warp_sum(has ? k * k : 0.0f);
    if (lane == 0) red[warp] = ks;
    __syncthreads();
    ks = 0.0f;
#pragma unroll
    for (int i = 0; i < kLat / 32; ++i) ks += red[i];
    if (has) y[kc] = k * (1.0f / sqrtf(ks / kKey + a.eps)) * a.key_norm[kc];
    __syncthreads();
    if (c < kKey) {
        float x = y[c];
        if (c >= kKey - kTurn) {
            const int pair = (c - (kKey - kTurn)) >> 1;
            const float x0 = y[kKey - kTurn + 2 * pair], x1 = y[kKey - kTurn + 2 * pair + 1], w = first * a.freq[pair], co = cosf(w), si = sinf(w);
            x = (c & 1) ? x0 * si + x1 * co : x0 * co - x1 * si;
        }
        float most = fabsf(x);
#pragma unroll
        for (int s = 16; s; s >>= 1) most = fmaxf(most, __shfl_xor_sync(0xffffffffu, most, s));
        const int e = pow2_up(fmaxf(most, 6.0f * 1.17549435e-38f) / 6.0f);                        // (2^-126)
        const float q = e2m1(fminf(fabsf(x) * pow2(254 - e), 6.0f)) * pow2(e);
        // .. in fp8 e5m2: 2^(e - 127) times 0, .5, 1, 1.5, 2, 3, 4 or 6 stands in it as it is
        const uint32_t qb = __float_as_uint(q);
        const int ex = (int) (qb >> 23) - 127 + 15;
        uint32_t byte = 0u;
        if (q > 0.0f) byte = ex > 0 ? (ex > 30 ? 0x7bu : ((uint32_t) ex << 2) | ((qb >> 21) & 3u)) : (uint32_t) rintf(q * 65536.0f);      // (below 2^-14: steps of 2^-16)
        a.keys[mine * a.keys_step + (p / a.ratio) * kKey + c] = (uint8_t) (byte | (x < 0.0f ? 0x80u : 0u));
    }
}

struct Ask {
    const void* q;             // [T][heads][128] as the packed product writes them: fp32 or fp16 (half)
    const float* c;            // [T][32] cos and
    const float* s;            // [T][32] sin of the tokens' angles
    void* out;                 // fp16 [T][heads][128]
    int32_t T, heads, half;
};

// four heads a block, a value a thread
constexpr int kAskHeads = 4;
__global__ void __launch_bounds__(kKey * kAskHeads) ask(Ask a) {
    const int i = (int) threadIdx.x, c = i % kKey, h = (int) blockIdx.x * kAskHeads + i / kKey, t = h / a.heads;
    if (h >= a.T * a.heads) return;
    const size_t at = (size_t) h * kKey;
    auto value = [&](int j) { return a.half ? half_value(static_cast<const uint16_t*>(a.q)[at + j]) : static_cast<const float*>(a.q)[at + j]; };
    float x = value(c);
    if (c >= kKey - kTurn) {
        const int pair = (c - (kKey - kTurn)) >> 1;
        const float other = value(c ^ 1), co = a.c[(size_t) t * (kTurn / 2) + pair], si = a.s[(size_t) t * (kTurn / 2) + pair];
        x = (c & 1) ? other * si + x * co : x * co - other * si;
    }
    float most = fabsf(x);
#pragma unroll
    for (int s = 16; s; s >>= 1) most = fmaxf(most, __shfl_xor_sync(0xffffffffu, most, s));
    const int e = pow2_up(fmaxf(most, 6.0f * 1.17549435e-38f) / 6.0f);
    const float q = e2m1(fminf(fabsf(x) * pow2(254 - e), 6.0f)) * pow2(e);
    static_cast<uint16_t*>(a.out)[at + c] = half_bits(x < 0.0f ? -q : q);
}

constexpr int kPick = 16, kPickMost = 32;                       // experts a lane holds, chosen ones at the most
struct Pick {
    const float* s;            // [T][E] the scores
    const float* bias;         // [E]
    int64_t* ids;              // [T][K] the best first; of two equal ones the lower number
    float* w;                  // [T][K]
    int32_t T, E, K;
    float scale;
};

__device__ __forceinline__ float score_of(float x) { return sqrtf(fmaxf(x, 0.0f) + log1pf(expf(-fabsf(x)))); }

// four tokens a block, a warp each
__global__ void __launch_bounds__(128) pick(Pick a) {
    const int lane = (int) (threadIdx.x & 31), t = (int) (blockIdx.x * 4 + (threadIdx.x >> 5));
    if (t >= a.T) return;
    float p[kPick], key[kPick];
    uint32_t gone = 0u;
#pragma unroll
    for (int j = 0; j < kPick; ++j) {
        const int e = lane + 32 * j;
        p[j] = 0.0f;
        key[j] = -1.0e30f;
        if (e < a.E) {
            const float v = score_of(a.s[(size_t) t * a.E + e]), b = v + a.bias[e];
            if (b == b) {                                     // (no number is nobody's choice while there are others)
                p[j] = v;
                key[j] = b;
            }
        } else {
            gone |= 1u << j;
        }
    }
    float sum = 0.0f, my_p = 0.0f;
    int my_e = 0;
    for (int r = 0; r < a.K; ++r) {
        float best = -INFINITY, bp = 0.0f;
        int be = 1 << 20;
#pragma unroll
        for (int j = 0; j < kPick; ++j)
            if (!(gone >> j & 1u) && key[j] > best) {         // (a lane's experts come in order: the first of two equal ones stays)
                best = key[j];
                be = lane + 32 * j;
                bp = p[j];
            }
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            const float ob = __shfl_xor_sync(0xffffffffu, best, o), op = __shfl_xor_sync(0xffffffffu, bp, o);
            const int oe = (int) __shfl_xor_sync(0xffffffffu, (float) be, o);
            if (ob > best || (ob == best && oe < be)) {
                best = ob;
                be = oe;
                bp = op;
            }
        }
        sum += bp;
        if (lane == r) {
            my_e = be;
            my_p = bp;
        }
        if ((be & 31) == lane) gone |= 1u << (be >> 5);
    }
    if (lane < a.K) {
        a.ids[(size_t) t * a.K + lane] = my_e;
        a.w[(size_t) t * a.K + lane] = my_p / (sum + 1e-20f) * a.scale;
    }
}

// ``pick`` and the window's preparation. The scores are read all at once: one behind the other, each waited for, they were the greater part of ``pick``'s 9.3 us, which are the same for one token and for sixteen.
constexpr int kChooseMost = 24;                                 // tokens: a warp each of one block, which counts what only the whole round knows
struct Choose {
    const float* s;            // [T][E] the scores
    const float* bias;         // [E]
    const uint8_t* tier;       // [E] where this layer's experts are,
    const int16_t* slot;       // [E] in which place of a card
    const int32_t* row;        // [E] or of host RAM
    int64_t* ids;              // [T][K] as pick's
    float* w;                  // [T][K]
    int32_t* ids32;            // [T][K] the same for the window: -1 and 0 in a row that does not count
    float* w32;                // [T][K]
    int32_t* host;             // [T][K] the places on this card, -1 = not here
    float* host_w;             // [T][K] their weights, else 0
    int32_t* cpu;              // [T][K] the rows of host RAM, -1 = not there
    float* cpu_w;              // [T][K]
    int64_t* cold;             // [1] how many experts in host RAM the round asks for
    int32_t* heat;             // [E] += how often everybody is asked for; null = nobody counts
    const int8_t* counts;      // [T] 0 = this row does not count; null = every one does
    const int32_t* bound;      // [1] places of this card that have memory; null = all
    int64_t* beyond;           // [1] += lookups of one that has none
    int32_t T, E, K, on_host, on_cpu, early;                     // early: the launch may begin while the one ahead of it ends (sm_90 and up)
    float scale;
};

template <int N>                                                // experts a lane holds: E = 32 N
__global__ void __launch_bounds__(kChooseMost * 32) choose(Choose a) {
    const int tid = (int) threadIdx.x, lane = tid & 31, t = tid >> 5;
    __shared__ uint32_t cold[N];                                 // a bit an expert
    if (tid < N) cold[tid] = 0u;
    float key[N], p[N];
#pragma unroll
    for (int j = 0; j < N; ++j) key[j] = a.bias[lane + 32 * j];  // (nobody writes it: it is on its way before the scores are there)
    __syncthreads();                                             // (no warp may mark an expert before the first one has cleared the bits)
    grid_wait();
#pragma unroll
    for (int j = 0; j < N; ++j) p[j] = a.s[(size_t) t * a.E + lane + 32 * j];
    const bool counts = !a.counts || a.counts[t] != 0;
    const int room = a.bound ? *a.bound : 0x7fffffff;
#pragma unroll
    for (int j = 0; j < N; ++j) {
        const float v = score_of(p[j]), b = v + key[j];
        const bool number = b == b;                               // (no number is nobody's choice while there are others)
        p[j] = number ? v : 0.0f;
        key[j] = number ? b : -1.0e30f;
    }
    uint32_t gone = 0u;
    float sum = 0.0f, my_p = 0.0f;
    int my_e = 0;
    for (int r = 0; r < a.K; ++r) {
        float best = -INFINITY, bp = 0.0f;
        int be = 1 << 20;
#pragma unroll
        for (int j = 0; j < N; ++j)
            if (!(gone >> j & 1u) && key[j] > best) {             // (a lane's experts come in order: the first of two equal ones stays)
                best = key[j];
                be = lane + 32 * j;
                bp = p[j];
            }
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            const float ob = __shfl_xor_sync(0xffffffffu, best, o), op = __shfl_xor_sync(0xffffffffu, bp, o);
            const int oe = (int) __shfl_xor_sync(0xffffffffu, (float) be, o);
            if (ob > best || (ob == best && oe < be)) {
                best = ob;
                be = oe;
                bp = op;
            }
        }
        sum += bp;
        if (lane == r) {
            my_e = be;
            my_p = bp;
        }
        if ((be & 31) == lane) gone |= 1u << (be >> 5);
    }
    if (lane < a.K) {
        const size_t at = (size_t) t * a.K + lane;
        const float w = my_p / (sum + 1e-20f) * a.scale;
        const int tier = a.tier[my_e], slot = a.slot[my_e], row = a.row[my_e];
        const bool here = counts && tier == a.on_host, there = counts && tier == a.on_cpu, stands = slot < room;
        a.ids[at] = my_e;
        a.w[at] = w;
        a.ids32[at] = counts ? my_e : -1;
        a.w32[at] = counts ? w : 0.0f;
        a.host[at] = here && stands ? slot : -1;
        a.host_w[at] = here && stands ? w : 0.0f;
        a.cpu[at] = there ? row : -1;
        a.cpu_w[at] = there ? w : 0.0f;
        if (counts && a.heat) atomicAdd(a.heat + my_e, 1);
        if (here && !stands && a.beyond) atomicAdd(reinterpret_cast<unsigned long long*>(a.beyond), 1ull);
        if (there) atomicOr(cold + (my_e >> 5), 1u << (my_e & 31));
    }
    __syncthreads();
    if (tid == 0) {
        int n = 0;
#pragma unroll
        for (int i = 0; i < N; ++i) n += __popc(cold[i]);
        *a.cold = n;
    }
}

struct Norm {
    const void* x;             // [T][D] fp32 or fp16 (half)
    const float* w;            // [D]
    void* out;                 // fp16 [T][D]
    int32_t T, D, half;
    float eps;
};

// a token a block, up to 32 of its values a thread
__global__ void __launch_bounds__(kDThreads) norm(Norm a) {
    __shared__ float red[kDThreads / 32];
    const int tid = (int) threadIdx.x, n4 = a.D / 4;
    const size_t row = (size_t) blockIdx.x * a.D;
    float4 v[kDVec];
    float sum = 0.0f;
#pragma unroll
    for (int c = 0; c < kDVec; ++c) {
        const int i = tid + c * kDThreads;
        v[c] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (i < n4) {
            if (a.half) {
                const uint2 u = reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(a.x) + row)[i];
                v[c] = make_float4(half_value((uint16_t) u.x), half_value((uint16_t) (u.x >> 16)), half_value((uint16_t) u.y), half_value((uint16_t) (u.y >> 16)));
            } else {
                v[c] = reinterpret_cast<const float4*>(static_cast<const float*>(a.x) + row)[i];
            }
            sum = fmaf(v[c].x, v[c].x, fmaf(v[c].y, v[c].y, fmaf(v[c].z, v[c].z, fmaf(v[c].w, v[c].w, sum))));
        }
    }
    sum = warp_sum(sum);
    if ((tid & 31) == 0) red[tid >> 5] = sum;
    __syncthreads();
    sum = 0.0f;
#pragma unroll
    for (int i = 0; i < kDThreads / 32; ++i) sum += red[i];
    const float n = 1.0f / sqrtf(sum / a.D + a.eps);
#pragma unroll
    for (int c = 0; c < kDVec; ++c) {
        const int i = tid + c * kDThreads;
        if (i < n4) {
            const float4 g = reinterpret_cast<const float4*>(a.w)[i];
            reinterpret_cast<uint2*>(static_cast<uint16_t*>(a.out) + row)[i] = make_uint2((uint32_t) half_bits(v[c].x * n * g.x) | ((uint32_t) half_bits(v[c].y * n * g.y) << 16),
                                                                                         (uint32_t) half_bits(v[c].z * n * g.z) | ((uint32_t) half_bits(v[c].w * n * g.w) << 16));
        }
    }
}

// rows of the matrix a block of ``dots`` takes: three where that still fills the card
__host__ inline int dots_rows(const Dots* a) { const int r = a->R * (a->w2 ? 2 : 1); return r % 3 == 0 && r / 3 >= 96 ? 3 : 1; }

// 0 = the kernels take them
__host__ inline int dots_refuses(const Dots* a) {
    if (!a || !a->x || !a->w || !a->out || a->T < 1 || (a->T > kDTokens && a->T != kDWide[0] && a->T != kDWide[1]) || a->R < 1 || a->D < 4 || a->D % 4 || a->D > 4 * kDVec * kDThreads || a->ld < a->R * (a->w2 ? 2 : 1)) return 1;
    return (((uintptr_t) a->x | (uintptr_t) a->w | (uintptr_t) a->w2) & 15u) != 0u;
}
__host__ inline int squeeze_refuses(const Squeeze* a) {
    if (!a || !a->raw || !a->norm || !a->wk || !a->key_norm || !a->freq || !a->pos || !a->rows || !a->keys || a->T < 1 || a->T > 4096 || (a->ratio != 1 && a->ratio != 2)) return 1;
    if (a->ratio == 2 && (!a->open_v || !a->open_g || a->held < a->T + 1 || a->held < 2)) return 1;
    return 0;
}
__host__ inline int ask_refuses(const Ask* a) { return !a || !a->q || !a->c || !a->s || !a->out || a->T < 1 || a->T > 4096 || a->heads < 1 || a->heads > 4096; }
__host__ inline int pick_refuses(const Pick* a) { return !a || !a->s || !a->bias || !a->ids || !a->w || a->T < 1 || a->T > 65535 || a->K < 1 || a->K > kPickMost || a->E < a->K || a->E > 32 * kPick; }
__host__ inline int choose_refuses(const Choose* a) {
    if (!a || !a->s || !a->bias || !a->tier || !a->slot || !a->row || !a->ids || !a->w || !a->ids32 || !a->w32 || !a->host || !a->host_w || !a->cpu || !a->cpu_w || !a->cold) return 1;
    return a->T < 1 || a->T > kChooseMost || a->K < 1 || a->K > kPickMost || a->K > a->E || (a->E != 32 * 12 && a->E != 32 * 16) || (a->bound && !a->beyond);
}
__host__ inline int norm_refuses(const Norm* a) {
    if (!a || !a->x || !a->w || !a->out || a->T < 1 || a->T > 65535 || a->D < 4 || a->D % 4 || a->D > 4 * kDVec * kDThreads) return 1;
    return (((uintptr_t) a->x | (uintptr_t) a->w | (uintptr_t) a->out) & 7u) != 0u || (((uintptr_t) a->w | (a->half ? 0u : (uintptr_t) a->x)) & 15u) != 0u;
}

// ---- the Engram blocks' matrix: Q6_K of llama.cpp (256 values of six bits, a scale of eight bits a 16 of them, one fp16 a block), repacked by models/deepseek_v41_engram_pack.py so that what a thread needs stands together.
// A row of B blocks = [B][32] uint32, the low four bits of 8 values each; [B][32] uint16, their high two; [B][16] int8, the scales; [B] fp16: 210 B bytes, B a multiple of 8.
constexpr int kMThreads = 256, kMWarps = kMThreads / 32, kMRows = 64, kMCols = kMWarps * 256, kMBlock = 210;

struct Six {
    const uint8_t* w;          // [R][D / 256 * 210]
    const float* x;            // [T][D]
    float* part;               // [D / 2048][T][R] the sums over 2048 columns each: whoever reads a product adds them up
    int32_t R, D, T;
};

struct SixWord {
    uint32_t lo, hi;
    float s;
};
// the values 8 lane .. 8 lane + 7 of block b of the row at ``row``
__device__ __forceinline__ SixWord six_word(const uint8_t* row, int blocks, int b, int lane) {
    SixWord k;
    k.lo = reinterpret_cast<const uint32_t*>(row)[b * 32 + lane];
    k.hi = reinterpret_cast<const uint16_t*>(row + (size_t) blocks * 128)[b * 32 + lane];
    k.s = (float) reinterpret_cast<const int8_t*>(row + (size_t) blocks * 192)[b * 16 + (lane >> 1)] * half_value(reinterpret_cast<const uint16_t*>(row + (size_t) blocks * 208)[b]);
    return k;
}
// value i of the eight without its scale: q - 32 (q in the last bits of 2^23 is the float 2^23 + q)
__device__ __forceinline__ float six_value(const SixWord& k, int i) {
    return __uint_as_float(0x4B000000u | ((k.lo >> (4 * i)) & 15u) | (((k.hi >> (2 * i)) & 3u) << 4)) - 8388640.0f;
}
// a lane's return: the warp's sum of v[lane & 7]. Nine shuffles for eight sums: a lane keeps the half it is after and sends the other one.
__device__ __forceinline__ float eight_sums(const float (&v)[8], int lane) {
    float a[4], b[2];
#pragma unroll
    for (int i = 0; i < 4; ++i) a[i] = ((lane & 4) ? v[i + 4] : v[i]) + __shfl_xor_sync(0xffffffffu, (lane & 4) ? v[i] : v[i + 4], 4);
#pragma unroll
    for (int i = 0; i < 2; ++i) b[i] = ((lane & 2) ? a[i + 2] : a[i]) + __shfl_xor_sync(0xffffffffu, (lane & 2) ? a[i] : a[i + 2], 2);
    float s = ((lane & 1) ? b[1] : b[0]) + __shfl_xor_sync(0xffffffffu, (lane & 1) ? b[0] : b[1], 1);
    s += __shfl_xor_sync(0xffffffffu, s, 8);
    return s + __shfl_xor_sync(0xffffffffu, s, 16);
}

// Grid (R / 64) x (D / 2048), a warp a block of 256 columns. A thread has the tokens' values of its eight columns in registers for all 64 rows; the next rows' words are on their way before these ones' sums need the thread.
template <int NT>
__global__ void __launch_bounds__(kMThreads) six(Six a) {
    constexpr int kWide = NT == 1 ? 1 : NT == 2 ? 2 : NT <= 4 ? 4 : 8, kPer = 8 / kWide, kTurns = kMRows / kPer;          // (sums a row has room for; rows a warp adds up at once)
    __shared__ float red[kTurns][8][kMWarps];
    const int tid = (int) threadIdx.x, lane = tid & 31, warp = tid >> 5, parts = a.D / kMCols, blocks = a.D / 256;
    const int seg = (int) blockIdx.x % parts, r0 = (int) blockIdx.x / parts * kMRows, b = seg * kMWarps + warp;
    const size_t step = (size_t) blocks * kMBlock;
    const uint8_t* at = a.w + (size_t) r0 * step;
    float4 x[NT][2];
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        const float4* p = reinterpret_cast<const float4*>(a.x + (size_t) t * a.D + b * 256 + lane * 8);
        x[t][0] = p[0];
        x[t][1] = p[1];
    }
    SixWord next[kPer];
#pragma unroll
    for (int p = 0; p < kPer; ++p) next[p] = six_word(at + p * step, blocks, b, lane);
    for (int j = 0; j < kTurns; ++j) {
        SixWord now[kPer];
#pragma unroll
        for (int p = 0; p < kPer; ++p) now[p] = next[p];
        at += kPer * step;
        if (j + 1 < kTurns) {
#pragma unroll
            for (int p = 0; p < kPer; ++p) next[p] = six_word(at + p * step, blocks, b, lane);
        }
        float v[8];
#pragma unroll
        for (int p = 0; p < kPer; ++p) {
            float q[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) q[i] = six_value(now[p], i);
#pragma unroll
            for (int t = 0; t < kWide; ++t) {
                float s = 0.0f;
                if (t < NT) {
                    const float4 u = x[t < NT ? t : 0][0], w = x[t < NT ? t : 0][1];
                    s = fmaf(q[3], u.w, fmaf(q[2], u.z, fmaf(q[1], u.y, q[0] * u.x)));
                    s = fmaf(q[7], w.w, fmaf(q[6], w.z, fmaf(q[5], w.y, fmaf(q[4], w.x, s)))) * now[p].s;
                }
                v[p * kWide + t] = s;
            }
        }
        const float s = eight_sums(v, lane);
        if (lane < 8) red[j][lane][warp] = s;
    }
    __syncthreads();
    for (int n = tid; n < kMRows * kWide; n += kMThreads) {
        const int j = n >> 3, k = n & 7, t = k % kWide;
        if (t < NT) {
            float s = 0.0f;
#pragma unroll
            for (int i = 0; i < kMWarps; ++i) s += red[j][k][i];
            a.part[((size_t) seg * NT + t) * a.R + r0 + j * kPer + k / kWide] = s;
        }
    }
}

// The same sums on the fp16 tensor cores. ``six`` adds up 19 us a token and block (a 5090's trace of 29.12.: 100 us for four, 177 for eight), for every one of them goes through every value by itself; reading the matrix takes 72.
// A warp has sixteen rows, a lane two neighbours of them and eight neighbouring values at a time; which columns the four lanes of a row bring is the operation's business as little as it is the sum's, as long as both
// matrices have the same ones. Values in fp16: q - 32 is exact there, the scale is rounded once and the product once; both 256 times as large, so that the scales of rows below 1e-3 are no subnormals.
constexpr int kQTokens = 16, kQRows = 16, kQWarps = kMRows / kQRows, kQAhead = 2;                    // tokens; rows a warp; steps of eight values that are on their way
struct SixWide {
    const uint8_t* w;          // [R][D / 256 * 210]
    const uint16_t* x;         // [T][D] fp16
    float* part;               // as Six's
    int32_t R, D, T;
};

// values i and i + 1 of a word, as two fp16 times the two ``s``
__device__ __forceinline__ uint32_t six_two(const SixWord& k, int i, uint32_t s) {
    const uint32_t q = ((k.lo >> (4 * i)) & 15u) | (((k.hi >> (2 * i)) & 3u) << 4) | (((k.lo >> (4 * i + 4)) & 15u) << 16) | (((k.hi >> (2 * i + 2)) & 3u) << 20);
    return two_mul(two_sub(0x64006400u | q, 0x64206420u), s);    // (1024 + q) - 1056
}

// Grid (R / 64) x (D / 2048), as six's.
template <int SETS>
__global__ void __launch_bounds__(kQWarps * 32, 4) six_wide(SixWide a) {
    constexpr int kTurns = kMCols / 32 / kQAhead;
    const int tid = (int) threadIdx.x, g = (tid & 31) >> 2, c = tid & 3, parts = a.D / kMCols, blocks = a.D / 256;
    const int seg = (int) blockIdx.x % parts, r = (int) blockIdx.x / parts * kMRows + (tid >> 5) * kQRows + 2 * g;
    const uint8_t* const row = a.w + (size_t) r * blocks * kMBlock;
    const uint4* x[SETS];
#pragma unroll
    for (int s = 0; s < SETS; ++s) x[s] = g + 8 * s < a.T ? reinterpret_cast<const uint4*>(a.x + (size_t) (g + 8 * s) * a.D + seg * kMCols + 8 * c) : nullptr;
    SixWord next[kQAhead][2];
    uint4 nx[kQAhead][SETS];
    const auto bring = [&](int j) {
#pragma unroll
        for (int p = 0; p < kQAhead; ++p) {
            const int step = j * kQAhead + p, word = 4 * step + c;                                      // 32 columns a step, eight a lane
#pragma unroll
            for (int i = 0; i < 2; ++i) next[p][i] = six_word(row + (size_t) i * blocks * kMBlock, blocks, seg * (kMCols / 256) + (word >> 5), word & 31);
#pragma unroll
            for (int s = 0; s < SETS; ++s) nx[p][s] = x[s] ? x[s][4 * step] : make_uint4(0u, 0u, 0u, 0u);
        }
    };
    float d[SETS][4];
#pragma unroll
    for (int s = 0; s < SETS; ++s) d[s][0] = d[s][1] = d[s][2] = d[s][3] = 0.0f;
    bring(0);
#pragma unroll 1
    for (int j = 0; j < kTurns; ++j) {
        SixWord now[kQAhead][2];
        uint4 u[kQAhead][SETS];
#pragma unroll
        for (int p = 0; p < kQAhead; ++p) {
            now[p][0] = next[p][0];
            now[p][1] = next[p][1];
#pragma unroll
            for (int s = 0; s < SETS; ++s) u[p][s] = nx[p][s];
        }
        if (j + 1 < kTurns) bring(j + 1);
#pragma unroll
        for (int p = 0; p < kQAhead; ++p) {
            uint32_t f[2][4];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const uint32_t one = half_bits(now[p][i].s * 256.0f), two = one | one << 16;
#pragma unroll
                for (int v = 0; v < 4; ++v) f[i][v] = six_two(now[p][i], 2 * v, two);
            }
#pragma unroll
            for (int s = 0; s < SETS; ++s) {
                mma16816(d[s], f[0][0], f[1][0], f[0][1], f[1][1], u[p][s].x, u[p][s].y);
                mma16816(d[s], f[0][2], f[1][2], f[0][3], f[1][3], u[p][s].z, u[p][s].w);
            }
        }
    }
#pragma unroll
    for (int s = 0; s < SETS; ++s)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int t = 8 * s + 2 * c + (i & 1);
            if (t < a.T) a.part[((size_t) seg * a.T + t) * a.R + r + (i >> 1)] = d[s][i] * (1.0f / 256.0f);
        }
}

struct Mix {
    const float* h;            // [T][n][D] the streams
    const float* part;         // [parts][T][(n + 1) D] six's sums: a key a stream, then the value
    const float* gate;         // [n][D]
    float* out;                // [T][n][D]
    int32_t T, n, D, parts;
    float eps;
};

// A stream of a token a block: gate = sigmoid(sign(d) sqrt(max(|d|, 1e-6))) with d = sum(h gate key) / (rms(h) rms(key) sqrt(D)), then h + gate value. (After Basalt's engram_kernel.)
__global__ void __launch_bounds__(kDThreads) mix(Mix a) {
    __shared__ float red[3][kDThreads / 32];
    const int tid = (int) threadIdx.x, lane = tid & 31, warp = tid >> 5, t = (int) blockIdx.x / a.n, c = (int) blockIdx.x % a.n, n4 = a.D / 4;
    const size_t R = (size_t) (a.n + 1) * a.D;
    const float4* h = reinterpret_cast<const float4*>(a.h + ((size_t) t * a.n + c) * a.D);
    const float4* g = reinterpret_cast<const float4*>(a.gate + (size_t) c * a.D);
    float s[3] = {0.0f, 0.0f, 0.0f};
    for (int i = tid; i < n4; i += kDThreads) {
        const float4 x = h[i], w = g[i];
        float4 k = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int p = 0; p < a.parts; ++p) {
            const float4 v = reinterpret_cast<const float4*>(a.part + ((size_t) p * a.T + t) * R + (size_t) c * a.D)[i];
            k = make_float4(k.x + v.x, k.y + v.y, k.z + v.z, k.w + v.w);
        }
        s[0] = fmaf(x.w, x.w, fmaf(x.z, x.z, fmaf(x.y, x.y, fmaf(x.x, x.x, s[0]))));
        s[1] = fmaf(k.w, k.w, fmaf(k.z, k.z, fmaf(k.y, k.y, fmaf(k.x, k.x, s[1]))));
        s[2] = fmaf(x.w * w.w, k.w, fmaf(x.z * w.z, k.z, fmaf(x.y * w.y, k.y, fmaf(x.x * w.x, k.x, s[2]))));
    }
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        const float v = warp_sum(s[i]);
        if (lane == 0) red[i][warp] = v;
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        s[i] = 0.0f;
#pragma unroll
        for (int w = 0; w < kDThreads / 32; ++w) s[i] += red[i][w];
    }
    const float d = s[2] / (sqrtf(s[0] / (float) a.D + a.eps) * sqrtf(s[1] / (float) a.D + a.eps) * sqrtf((float) a.D));
    const float y = 1.0f / (1.0f + expf(-copysignf(sqrtf(fmaxf(fabsf(d), 1e-6f)), d)));
    float4* out = reinterpret_cast<float4*>(a.out + ((size_t) t * a.n + c) * a.D);
    for (int i = tid; i < n4; i += kDThreads) {
        float4 k = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int p = 0; p < a.parts; ++p) {
            const float4 v = reinterpret_cast<const float4*>(a.part + ((size_t) p * a.T + t) * R + (size_t) a.n * a.D)[i];
            k = make_float4(k.x + v.x, k.y + v.y, k.z + v.z, k.w + v.w);
        }
        const float4 x = h[i];
        out[i] = make_float4(fmaf(y, k.x, x.x), fmaf(y, k.y, x.y), fmaf(y, k.z, x.z), fmaf(y, k.w, x.w));
    }
}

struct Open {
    const uint8_t* w;          // [R][D / 256 * 210]
    uint16_t* out;             // [R][D] fp16
    int32_t R, D;
};

// Eight rows a block, one a warp.
__global__ void __launch_bounds__(kMThreads) open_rows(Open a) {
    const int lane = (int) threadIdx.x & 31, r = (int) blockIdx.x * kMWarps + ((int) threadIdx.x >> 5), blocks = a.D / 256;
    if (r >= a.R) return;
    const uint8_t* row = a.w + (size_t) r * blocks * kMBlock;
    for (int b = 0; b < blocks; ++b) {
        const SixWord k = six_word(row, blocks, b, lane);
        uint32_t two[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) two[i] = (uint32_t) half_bits(six_value(k, 2 * i) * k.s) | ((uint32_t) half_bits(six_value(k, 2 * i + 1) * k.s) << 16);
        reinterpret_cast<uint4*>(a.out + (size_t) r * a.D + b * 256)[lane] = make_uint4(two[0], two[1], two[2], two[3]);
    }
}

// ---- the hyper-connections' coefficients
constexpr int kFRows = 3, kFStreams = 4, kFOuts = kFStreams * (kFStreams + 2);          // rows of a block; streams; what is made of them: 4 to read with, 4 to write with, 4 x 4 to mix

struct Fold {
    const float* h;            // [T][4][D]
    const float* fn;           // [24][4 D]
    float* part;               // [4][T][25] a stream's share of the 24 products, then of the squares' sum
    int32_t T, D;
};

// Grid 4 x 8: a stream and three of the rows a block.
template <int NT>
__global__ void __launch_bounds__(kDThreads) fold(Fold a) {
    constexpr int kV = (kFRows + 1) * NT, kSets = (kV + 7) / 8, kGroups = kFOuts / kFRows;
    __shared__ float red[kSets][8][kDThreads / 32];
    const int tid = (int) threadIdx.x, lane = tid & 31, warp = tid >> 5, s = (int) blockIdx.x / kGroups, r0 = (int) blockIdx.x % kGroups * kFRows, n4 = a.D / 4;
    float acc[kSets * 8];
#pragma unroll
    for (int i = 0; i < kSets * 8; ++i) acc[i] = 0.0f;
    for (int i = tid; i < n4; i += kDThreads) {
        float4 x[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) x[t] = reinterpret_cast<const float4*>(a.h + ((size_t) t * kFStreams + s) * a.D)[i];
#pragma unroll
        for (int g = 0; g < kFRows; ++g) {
            const float4 m = reinterpret_cast<const float4*>(a.fn + ((size_t) (r0 + g) * kFStreams + s) * a.D)[i];
#pragma unroll
            for (int t = 0; t < NT; ++t) acc[t * (kFRows + 1) + g] = fmaf(m.w, x[t].w, fmaf(m.z, x[t].z, fmaf(m.y, x[t].y, fmaf(m.x, x[t].x, acc[t * (kFRows + 1) + g]))));
        }
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[t * (kFRows + 1) + kFRows] = fmaf(x[t].w, x[t].w, fmaf(x[t].z, x[t].z, fmaf(x[t].y, x[t].y, fmaf(x[t].x, x[t].x, acc[t * (kFRows + 1) + kFRows]))));
    }
#pragma unroll
    for (int k = 0; k < kSets; ++k) {
        float v[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = acc[k * 8 + i];
        const float y = eight_sums(v, lane);
        if (lane < 8) red[k][lane][warp] = y;
    }
    __syncthreads();
    if (tid < kV) {
        const int t = tid / (kFRows + 1), g = tid % (kFRows + 1);
        if (g < kFRows || r0 == 0) {
            float y = 0.0f;
#pragma unroll
            for (int i = 0; i < kDThreads / 32; ++i) y += red[tid >> 3][tid & 7][i];
            a.part[((size_t) s * NT + t) * (kFOuts + 1) + (g < kFRows ? r0 + g : kFOuts)] = y;
        }
    }
}

struct Settle {
    const float* part;         // fold's
    const float* scale;        // [3] of the values to read with, to write with, to mix with
    const float* base;         // [24]
    float* pre;                // [T][4]
    float* post;               // [T][4]
    float* comb;               // [T][4][4]
    int32_t T, D, rounds;
    float eps, floor;          // under the root of the streams' mean square; in the balancing
};

// A warp a token, a value a lane: 0 .. 15 the matrix by rows, 16 .. 19 the read weights, 20 .. 23 the write weights. (deepseek_v41_kernels._hc_mix, launch for launch the same arithmetic.)
__global__ void __launch_bounds__(kDTokens * 32) settle(Settle a) {
    const int t = (int) threadIdx.x >> 5, lane = (int) threadIdx.x & 31;
    if (t >= a.T) return;
    const int at = lane < 16 ? 2 * kFStreams + lane : (lane - 16) & 7;
    float v = 0.0f, sq = 0.0f;
#pragma unroll
    for (int s = 0; s < kFStreams; ++s) {
        const float* p = a.part + ((size_t) s * a.T + t) * (kFOuts + 1);
        v += p[at];
        sq += p[kFOuts];
    }
    v = v / sqrtf(sq / (float) (kFStreams * a.D) + a.eps) * a.scale[lane < 16 ? 2 : lane < 20 ? 0 : 1] + a.base[at];
    const float gate = 1.0f / (1.0f + expf(-v));
    // over a row: the lanes that differ in the last two bits; down a column: in the two before
    float top = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, 2));
    float m = expf(v - top);
    float y = m + __shfl_xor_sync(0xffffffffu, m, 1);
    y += __shfl_xor_sync(0xffffffffu, y, 2);
    m = m / y + a.floor;
    y = m + __shfl_xor_sync(0xffffffffu, m, 4);
    y += __shfl_xor_sync(0xffffffffu, y, 8);
    m = m / (y + a.floor);
    for (int i = 1; i < a.rounds; ++i) {
        y = m + __shfl_xor_sync(0xffffffffu, m, 1);
        y += __shfl_xor_sync(0xffffffffu, y, 2);
        m = m / (y + a.floor);
        y = m + __shfl_xor_sync(0xffffffffu, m, 4);
        y += __shfl_xor_sync(0xffffffffu, y, 8);
        m = m / (y + a.floor);
    }
    if (lane < 16) a.comb[t * 16 + lane] = m;
    else if (lane < 20) a.pre[t * 4 + lane - 16] = gate + a.floor;
    else if (lane < 24) a.post[t * 4 + lane - 20] = 2.0f * gate;
}

// what the launches take; anything else is refused before it is launched
__host__ inline bool fold_refuses(const Fold* a) {
    return !a || !a->h || !a->fn || !a->part || a->T < 1 || a->T > kDTokens || a->D < 4 || a->D % 4 || (((uintptr_t) a->h | (uintptr_t) a->fn) & 15) || ((uintptr_t) a->part & 3);
}
__host__ inline bool settle_refuses(const Settle* a) {
    return !a || !a->part || !a->scale || !a->base || !a->pre || !a->post || !a->comb || a->T < 1 || a->T > kDTokens || a->D < 1 || a->rounds < 1 || a->rounds > 64;
}
__host__ inline bool six_shape(int R, int D) { return R >= 1 && D >= kMCols && D % kMCols == 0; }
__host__ inline bool six_refuses(const Six* a) {
    return !a || !a->w || !a->x || !a->part || !six_shape(a->R, a->D) || a->R % kMRows || a->T < 1 || a->T > kDTokens || (((uintptr_t) a->w | (uintptr_t) a->x) & 15) || ((uintptr_t) a->part & 3);
}
__host__ inline bool mix_refuses(const Mix* a) {
    return !a || !a->h || !a->part || !a->gate || !a->out || a->T < 1 || a->T > kQTokens || a->n < 1 || a->D < 4 || a->D % 4 || a->parts < 1
           || (((uintptr_t) a->h | (uintptr_t) a->part | (uintptr_t) a->gate | (uintptr_t) a->out) & 15);
}
__host__ inline bool six_wide_refuses(const SixWide* a) {
    return !a || !a->w || !a->x || !a->part || !six_shape(a->R, a->D) || a->R % kMRows || a->T < 1 || a->T > kQTokens || (((uintptr_t) a->w | (uintptr_t) a->x) & 15) || ((uintptr_t) a->part & 3);
}
__host__ inline bool open_refuses(const Open* a) { return !a || !a->w || !a->out || !six_shape(a->R, a->D) || (((uintptr_t) a->w | (uintptr_t) a->out) & 15); }

}  // namespace formhp_ds41_small
