// SPDX-License-Identifier: Apache-2.0
// The routed experts of one layer that this card holds, for a decode round of a few rows, straight from the ggml blocks of IQ1_S and IQ2_XXS: five launches a layer, whatever the number of experts.
//   prep      the round's rows as ggml's 8-bit activation blocks, and the plan: every expert of the round once, with the rows that ask for it (a lane without an expert here is in no group)
//   gate_up   two rows of the first matrix a warp, up to three activations at a time
//   act       silu(min(gate, c)) * clip(up, -c, c), again as 8-bit blocks (c = 0: no limit)
//   down      four rows of the second matrix a warp, eight lanes each
//   total     the sum over a row's lanes of weight * expert (+ what the caller adds)
//
// Third-party code: Basalt v0.10.0 (MIT, licenses/basalt-MIT.txt), src/kernels/cuda/gu2.cuh (two rows a warp, the word-aligned block loads, the sign masks by prmt), iq_kernels_down.cuh (the eight-lane rows),
// iq_kernels_quant.cuh (the quantiser, the limit) and the grouped launch of iq_kernels.cu; the block formats, the grids and the arithmetic of a block are llama.cpp's (MIT, licenses/ggml-MIT.txt), ggml-common.h as it
// lies in the tree. From ExTV/basalt-deepseek-5090-4070 (MIT), patch 0021: below sm_90 two blocks a multiprocessor in gate_up, or the kernel spills.
// Ours: the plan on the card (a recorded round has no host in it), experts addressed by their place in a field, a block's integer sum kept with the block (IQ1_S asks for it in every row: half its dot products), reads
// that end with the last row, the build for sm_70.
#pragma once

#include <cstdint>

namespace formhp_gguf {

constexpr int kLanes = 256;                                      // rows x experts a row, at the most
constexpr int kThreads = 256;
constexpr int kGuRows = 16;                                      // rows of the first matrix a block, two a warp
constexpr int kDownRows = 32;                                    // rows of the second one a block, four a warp

struct Args {
    const void* x;                                               // [T, H] bf16 / fp16 / fp32
    const int32_t* ids;                                          // [T, K] places in the fields; outside [0, slots) = not held here
    const float* w;                                              // [T, K]
    const uint8_t* gu;                                           // place 0: 2 I rows of H values, gate then up
    const uint8_t* down;                                         // place 0: H rows of I values
    const float* add;                                            // [T, H] or null
    float* out;                                                  // [T, H]
    uint8_t* work;                                               // work_of(...).end bytes, 256-byte aligned
    int64_t gu_step, down_step;                                  // bytes from one place to the next
    int32_t T, K, H, I, slots, t1, t2, kind;                     // t1 / t2: ggml types of the two fields; kind of x: 0 bf16, 1 fp16, 2 fp32
    float limit, scale;                                          // the activation's limit (0 = none); a factor on the experts' sum
    int32_t groups, early;                                       // experts side by side in the grid; launches may begin before the one ahead has ended (sm_90 and up)
};

// ggml's block_q8_1, with the sum of the 32 codes where ggml keeps the sum of the values (neither format reads that one)
struct Q8 {
    uint16_t d;
    int16_t sum;
    int8_t q[32];
};
static_assert(sizeof(Q8) == 36, "an activation block is 36 bytes");

struct Plan {
    int32_t groups, entries;
    int32_t start[kLanes + 1], slot[kLanes];                     // group -> its entries, its expert's place
    int32_t tok[kLanes], entry[kLanes];                          // entry -> row; lane -> entry, -1 = none
};

struct Work {
    int64_t xq, gu, hq, d, end;
};
__host__ __device__ inline int64_t round256(int64_t n) { return (n + 255) & ~(int64_t) 255; }
__host__ __device__ inline Work work_of(int T, int K, int H, int I) {
    const int64_t n = (int64_t) T * K;
    Work o;
    o.xq = round256((int64_t) sizeof(Plan));
    o.gu = o.xq + round256((int64_t) T * (H / 32) * (int64_t) sizeof(Q8));
    o.hq = o.gu + round256(n * 2 * I * 4);
    o.d = o.hq + round256(n * (I / 32) * (int64_t) sizeof(Q8));
    o.end = o.d + round256(n * H * 4);
    return o;
}

__device__ __forceinline__ uint32_t word(const uint8_t* p) { return __ldg(reinterpret_cast<const unsigned int*>(p)); }
// the 32 bits at p, a multiple of two
__device__ __forceinline__ uint32_t one_at(const uint8_t* p) {
    const uint32_t odd = (uint32_t) (uintptr_t) p & 2u;
    const uint8_t* a = p - odd;
    return __funnelshift_r(word(a), word(a + 2 * odd), odd << 3);
}
// ... and the 64 bits. An aligned p reads its second word twice and nothing behind it: the last block of the last row is the end of the field
__device__ __forceinline__ void two_at(const uint8_t* p, uint32_t& v0, uint32_t& v1) {
    const uint32_t odd = (uint32_t) (uintptr_t) p & 2u;
    const uint8_t* a = p - odd;
    const uint32_t w1 = word(a + 4);
    v0 = __funnelshift_r(word(a), w1, odd << 3);
    v1 = __funnelshift_r(w1, word(a + 4 + 2 * odd), odd << 3);
}
// seven signs and their parity as the eighth: a byte is all ones where its bit is set (m0: bits 0..3, m1: 4..7)
__device__ __forceinline__ void signs(uint32_t v7, uint32_t& m0, uint32_t& m1) {
    const uint32_t s = v7 | (uint32_t) (__popc(v7) & 1) << 7;
    m0 = sign_bytes((s & 0xfu) * 0x10204080u);
    m1 = sign_bytes((s >> 4) * 0x10204080u);
}
// the bytes of g negated where m is all ones (a grid's bytes are not zero: nothing is carried into the next one)
__device__ __forceinline__ int negate(uint32_t g, uint32_t m) { return (int) ((g ^ m) + (m & 0x01010101u)); }

// Call k of a row = its values 32 k .. 32 k + 31. load() unpacks them once, apply() multiplies them with one activation block: d * f is the call's part of the row's sum.
struct Part {
    int g[8];
    int ls;
    float dw, delta;
};
__device__ __forceinline__ int dot(const Part& w, const Q8* x) {
    const int* q = reinterpret_cast<const int*>(x->q);
    int s = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) s = dp4a(w.g[j], q[j], s);
    return s;
}
template <int TY>
struct Format;

template <>
struct Format<19> {                                              // IQ1_S: blocks of 50 bytes (d, qs[32], qh[8] of 16 bits)
    static constexpr int kGrid = 2048, kBlock = 50;
    __device__ static const uint32_t* table() { return iq1s_grid_gpu; }
    __device__ __forceinline__ static Part load(const uint8_t* row, int k, const uint32_t* grid) {
        const uint8_t* b = row + (k >> 3) * kBlock;
        const int j = k & 7;
        const uint32_t qs = one_at(b + 2 + 4 * j), qh = __ldg(reinterpret_cast<const unsigned short*>(b + 34 + 2 * j));
        Part r;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const uint32_t g = grid[((qs >> 8 * p) & 0xffu) | (((qh >> 3 * p) & 0x07u) << 8)];
            r.g[2 * p + 0] = (int) (g & 0x0F0F0F0Fu);
            r.g[2 * p + 1] = (int) ((g >> 4) & 0x0F0F0F0Fu);
        }
        r.ls = (int) ((qh >> 11) & 0x0Eu) + 1;
        r.delta = -1.0f + IQ1S_DELTA - (float) (int) (qh & 0x8000u) * (2.0f * IQ1S_DELTA / 0x8000);
        r.dw = half_at(b) * (float) r.ls;
        return r;
    }
    __device__ __forceinline__ static void apply(const Part& w, const Q8* x, float& d, float& f) {
        d = w.dw * half_of(x->d);
        f = __fmaf_rn(w.delta, (float) x->sum, (float) dot(w, x));
    }
};
template <>
struct Format<16> {                                              // IQ2_XXS: blocks of 66 bytes (d, 8 x [four grid bytes, four times seven signs, four bits of scale])
    static constexpr int kGrid = 512, kBlock = 66;
    __device__ static const uint32_t* table() { return reinterpret_cast<const uint32_t*>(iq2xxs_grid); }
    __device__ __forceinline__ static Part load(const uint8_t* row, int k, const uint32_t* grid) {
        const uint8_t* b = row + (k >> 3) * kBlock;
        uint32_t q, aux;
        two_at(b + 2 + 8 * (k & 7), q, aux);
        Part r;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const uint32_t at = 2u * ((q >> 8 * p) & 0xffu);
            uint32_t m0, m1;
            signs((aux >> 7 * p) & 0x7fu, m0, m1);
            r.g[2 * p + 0] = negate(grid[at], m0);
            r.g[2 * p + 1] = negate(grid[at + 1], m1);
        }
        r.ls = (int) (aux >> 27 | 1u);
        r.dw = half_at(b);
        r.delta = 0.0f;
        return r;
    }
    __device__ __forceinline__ static void apply(const Part& w, const Q8* x, float& d, float& f) {
        d = w.dw * half_of(x->d);
        f = (float) (dot(w, x) * w.ls / 8);
    }
};

}  // namespace formhp_gguf

#include "formhp_gguf_routed_steps.cuh"
