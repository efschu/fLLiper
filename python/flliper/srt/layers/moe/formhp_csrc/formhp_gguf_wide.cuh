// SPDX-License-Identifier: Apache-2.0
// The launches of formhp_gguf_routed.cuh once more, for a card whose memory is faster than they are when several rows ask for an expert (a 5090): the same plan, the same arithmetic, the same work area.
//
// WHY. On a 5090 a layer takes some 3.1 us for every expert and 2.3 us for every row that asks for one. In the machine code a row of an expert is 210,000 loads a warp, nearly all of them the row's own 8-bit activations in
// pieces of four bytes: ggml's block_q8_1 is 36 bytes with the codes behind the scale, so nothing larger is aligned, and a warp reads them again for every two rows of a matrix.
//
// WHAT IS DIFFERENT
//   the activations   the 32 codes of a block in 32 aligned bytes, one load where the card has one of that size (sm_100 and up), else two; the scale and the codes' sum of all blocks in a table behind them. As many bytes as before
//   the first matrix  a warp takes four rows, not two, and up to four activations, not two or three: the codes stay in its registers for the four rows, a row's weights are unpacked once for the four activations
//   the second one    a warp takes eight rows in two turns, likewise
// A sum has the terms of formhp_gguf_routed_steps.cuh in their order, so its bits are the same.
//
// Third-party code: as formhp_gguf_routed.cuh, on whose text this stands. The scales apart from the codes, so that these can be loaded aligned, is llama.cpp's idea (MIT, licenses/ggml-MIT.txt: block_q8_1_mmq of ggml-cuda/mmq.cuh,
// four scales ahead of 128 codes; there 16 bytes are aligned, here 32); its float8 for the 32-byte load as well. Basalt (MIT) keeps ggml's block and loads four bytes at a time.
#pragma once

#include "formhp_gguf_routed.cuh"

namespace formhp_gguf::wide {

constexpr int kGuRows = 32, kGuAtOnce = 4;                       // rows of the first matrix a block, a warp
constexpr int kDownRows = 64, kDownTurns = 2;                    // rows of the second one a block; turns of a warp, four rows each
constexpr int kMost = 4;                                         // activations of a pass, at the most

struct alignas(32) Codes {
    int8_t q[32];
};
static_assert(sizeof(Codes) + sizeof(uint32_t) == sizeof(Q8), "the work area is formhp_gguf_routed.cuh's");
struct Acts {
    Codes* codes;
    uint32_t* words;                                             // fp16 scale | 16-bit sum of the codes << 16
};
__device__ __forceinline__ Acts acts_at(uint8_t* at, int64_t blocks) { return {reinterpret_cast<Codes*>(at), reinterpret_cast<uint32_t*>(at + blocks * (int64_t) sizeof(Codes))}; }

struct Block {
    int v[8];
    float d, sum;
};
// eight_words(p, v) of the .cu and of the simulation: the 32 bytes at p, a multiple of 32
__device__ __forceinline__ void take(const Acts& x, int i, Block& b) {
    eight_words(x.codes + i, b.v);
    const uint32_t w = x.words[i];
    b.d = half_of((uint16_t) (w & 0xffffu));
    b.sum = (float) (int) (int16_t) (w >> 16);
}
__device__ __forceinline__ int dot(const Part& w, const Block& x) {
    int s = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) s = dp4a(w.g[j], x.v[j], s);
    return s;
}
// s + the call's part of the row's sum: Format<TY>::apply and its fused addition
template <int TY>
__device__ __forceinline__ float add(const Part& w, const Block& x, float s) {
    if constexpr (TY == 19) return __fmaf_rn(w.dw * x.d, __fmaf_rn(w.delta, x.sum, (float) dot(w, x)), s);
    else return __fmaf_rn(w.dw * x.d, (float) (dot(w, x) * w.ls / 8), s);
}

// quantize() of the other launches, laid out as above
__device__ __forceinline__ void quantize(float v, const Acts& y, int i) {
    const int lane = i & 31;
    float most = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) most = fmaxf(most, __shfl_xor_sync(0xffffffffu, most, o));
    const float d = finite_half(most / 127.0f);
    float q = most == 0.0f ? 0.0f : roundf(v / d);
    q = q > 127.0f ? 127.0f : q < -127.0f ? -127.0f : q;
    const int c = (int) q;
    int sum = c;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    y.codes[i >> 5].q[lane] = (int8_t) c;
    if (lane == 0) y.words[i >> 5] = (uint32_t) to_half(d) | (uint32_t) sum << 16;
}

// prep() of the other launches: block 0 the plan, the others 256 values of x each
__global__ void __launch_bounds__(kThreads) prep(Args a) {
    const int me = threadIdx.x;
    if (blockIdx.x > 0) {
        const int i = (int) (blockIdx.x - 1) * kThreads + me;
        if (i < a.T * a.H) quantize(value(a, i), acts_at(a.work + work_of(a.T, a.K, a.H, a.I).xq, (int64_t) a.T * (a.H / 32)), i);
        return;
    }
    __shared__ int id[kLanes], first[kLanes];
    Plan* p = reinterpret_cast<Plan*>(a.work);
    const int n = a.T * a.K;
    int e = me < n ? a.ids[me] : -1;
    if (e < 0 || e >= a.slots || a.w[me] == 0.0f) e = -1;
    id[me] = e;
    __syncthreads();
    int f = me;
    for (int j = me - 1; j >= 0; --j)
        if (id[j] == e) f = j;
    first[me] = e >= 0 ? f : kLanes;
    __syncthreads();
    if (me < n) {
        int before = 0, group = 0;
        for (int j = 0; j < n; ++j) {
            before += first[j] < f || (first[j] == f && j < me);
            group += first[j] == j && j < f;
        }
        p->entry[me] = e >= 0 ? before : -1;
        if (e >= 0) p->tok[before] = me / a.K;
        if (e >= 0 && f == me) {
            p->start[group] = before;
            p->slot[group] = e;
        }
    }
    if (me == 0) {
        int groups = 0, entries = 0;
        for (int j = 0; j < n; ++j) {
            groups += first[j] == j;
            entries += first[j] < kLanes;
        }
        p->start[groups] = entries;
        p->groups = groups;
        p->entries = entries;
    }
}

template <int TY, int NC, int KC>
__device__ __forceinline__ void four_rows(const uint8_t* row, int bytes, int r, int e, const Plan* p, const Acts& xq, float* dst, int width, const uint32_t* grid, int lane) {
    int x[NC];
    float s[NC][kGuAtOnce];
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        x[c] = p->tok[e + c] * KC;
#pragma unroll
        for (int j = 0; j < kGuAtOnce; ++j) s[c][j] = 0.0f;
    }
#pragma unroll
    for (int i = 0; i < KC / 32; ++i) {
        const int k = lane + 32 * i;
        Block b[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) take(xq, x[c] + k, b[c]);
#pragma unroll
        for (int j = 0; j < kGuAtOnce; ++j) {
            const Part w = Format<TY>::load(row + j * bytes, k, grid);
#pragma unroll
            for (int c = 0; c < NC; ++c) s[c][j] = add<TY>(w, b[c], s[c][j]);
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
#pragma unroll
        for (int j = 0; j < kGuAtOnce; ++j) {
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) s[c][j] += __shfl_xor_sync(0xffffffffu, s[c][j], o);
            if (lane == kGuAtOnce * c + j) dst[(e + c) * width + r + j] = s[c][j];
        }
    }
}

// MOST activations a pass at the most, BLOCKS blocks a multiprocessor at the least: more of the one leaves fewer registers for the other
template <int TY, int KC, int MOST, int BLOCKS>
__global__ void __launch_bounds__(kThreads, BLOCKS) gate_up(Args a) {
    static_assert(KC % 32 == 0 && MOST <= kMost, "a row of the first matrix is whole passes of a warp");
    __shared__ uint32_t grid[Format<TY>::kGrid];
    stage<TY>(grid);
    grid_wait();
    grid_go();
    const Plan* p = reinterpret_cast<const Plan*>(a.work);
    const Work at = work_of(a.T, a.K, a.H, a.I);
    const Acts xq = acts_at(a.work + at.xq, (int64_t) a.T * (a.H / 32));
    float* dst = reinterpret_cast<float*>(a.work + at.gu);
    const int groups = p->groups, lane = threadIdx.x & 31, r = blockIdx.x * kGuRows + kGuAtOnce * (threadIdx.x >> 5), bytes = KC / 8 * Format<TY>::kBlock, width = 2 * a.I;
    if (r >= width) return;                                      // (the rows are whole blocks: 2 I is a multiple of 32)
    for (int g = blockIdx.y; g < groups; g += gridDim.y) {
        const uint8_t* row = a.gu + p->slot[g] * a.gu_step + r * bytes;
        for (int e = p->start[g], end = p->start[g + 1]; e < end;) {
            const int n = min(end - e, MOST);
            if constexpr (MOST >= 4)
                if (n == 4) four_rows<TY, 4, KC>(row, bytes, r, e, p, xq, dst, width, grid, lane);
            if constexpr (MOST >= 3)
                if (n == 3) four_rows<TY, 3, KC>(row, bytes, r, e, p, xq, dst, width, grid, lane);
            if (n == 2) four_rows<TY, 2, KC>(row, bytes, r, e, p, xq, dst, width, grid, lane);
            if (n == 1) four_rows<TY, 1, KC>(row, bytes, r, e, p, xq, dst, width, grid, lane);
            e += n;
        }
    }
}

__global__ void __launch_bounds__(kThreads) act(Args a) {
    grid_go();
    grid_wait();
    const Work at = work_of(a.T, a.K, a.H, a.I);
    const float* gu = reinterpret_cast<const float*>(a.work + at.gu);
    const Acts hq = acts_at(a.work + at.hq, (int64_t) a.T * a.K * (a.I / 32));
    const int n = reinterpret_cast<const Plan*>(a.work)->entries * a.I;
    for (int i = blockIdx.x * kThreads + threadIdx.x; i < n; i += gridDim.x * kThreads) {
        const int e = i / a.I, c = i - e * a.I;
        float g = gu[2 * e * a.I + c], u = gu[(2 * e + 1) * a.I + c];
        if (a.limit > 0.0f) {                                    // comparisons: a NaN stays one
            g = g > a.limit ? a.limit : g;
            u = u > a.limit ? a.limit : u < -a.limit ? -a.limit : u;
        }
        quantize(g / (1.0f + expf(-g)) * u, hq, i);
    }
}

// lane t of eight does the calls t, t + 8, t + 16, ... of a row; the warp's four rows lie side by side, its second four half a block further on
template <int TY, int NC, int KC>
__device__ __forceinline__ void eight_rows(const uint8_t* row, int bytes, const Acts& hq, int r, int e, float* dst, int width, const uint32_t* grid, int t) {
    constexpr int kFar = kDownRows / kDownTurns;
    float s[NC][kDownTurns];
#pragma unroll
    for (int c = 0; c < NC; ++c)
#pragma unroll
        for (int j = 0; j < kDownTurns; ++j) s[c][j] = 0.0f;
#pragma unroll
    for (int i = 0; i < KC / 8; ++i) {
        const int k = t + 8 * i;
        Block b[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) take(hq, (e + c) * KC + k, b[c]);
#pragma unroll
        for (int j = 0; j < kDownTurns; ++j) {
            const Part w = Format<TY>::load(row + j * kFar * bytes, k, grid);
#pragma unroll
            for (int c = 0; c < NC; ++c) s[c][j] = add<TY>(w, b[c], s[c][j]);
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
#pragma unroll
        for (int j = 0; j < kDownTurns; ++j) {
#pragma unroll
            for (int o = 4; o > 0; o >>= 1) s[c][j] += __shfl_xor_sync(0xffffffffu, s[c][j], o);
            if (t == kDownTurns * c + j) dst[(e + c) * width + r + j * kFar] = s[c][j];
        }
    }
}

template <int TY, int KC>
__global__ void __launch_bounds__(kThreads, 2) down(Args a) {
    static_assert(KC % 8 == 0 && kDownTurns * kMost <= 8, "a row of the second matrix is whole blocks; a lane writes one sum");
    __shared__ uint32_t grid[Format<TY>::kGrid];
    const Plan* p = reinterpret_cast<const Plan*>(a.work);
    const Work at = work_of(a.T, a.K, a.H, a.I);
    const int groups = p->groups, bytes = KC / 8 * Format<TY>::kBlock, r0 = blockIdx.x * kDownRows, r = r0 + (threadIdx.x >> 3), t = threadIdx.x & 7;
    if ((int) blockIdx.y < groups) ahead(a.down + p->slot[blockIdx.y] * a.down_step + r0 * bytes, min(a.H - r0, kDownRows) * bytes);
    stage<TY>(grid);
    grid_wait();
    grid_go();
    if (r0 >= a.H) return;                                       // (the rows are whole blocks: H is a multiple of 64)
    const Acts hq = acts_at(a.work + at.hq, (int64_t) a.T * a.K * (a.I / 32));
    float* dst = reinterpret_cast<float*>(a.work + at.d);
    for (int g = blockIdx.y; g < groups; g += gridDim.y) {
        const uint8_t* row = a.down + p->slot[g] * a.down_step + r * bytes;
        for (int e = p->start[g], end = p->start[g + 1]; e < end;) {
            const int n = end - e >= 4 ? 4 : end - e >= 2 ? 2 : 1;
            if (n == 4) eight_rows<TY, 4, KC>(row, bytes, hq, r, e, dst, a.H, grid, t);
            else if (n == 2) eight_rows<TY, 2, KC>(row, bytes, hq, r, e, dst, a.H, grid, t);
            else eight_rows<TY, 1, KC>(row, bytes, hq, r, e, dst, a.H, grid, t);
            e += n;
        }
    }
}

}  // namespace formhp_gguf::wide
