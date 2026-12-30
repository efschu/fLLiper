// SPDX-License-Identifier: Apache-2.0
// gguf-v100-1229: the GGUF experts of a prompt on a Tesla V100 (sm_70), unpacked and multiplied in one launch a projection. No matrix is written out: the way over whole matrices in fp16 (formhp_gguf_unpack.cuh and cuBLAS)
// moves 142 MB an expert through the card's memory, 320 us of them however few rows he has.
//   gate and up   a block takes 64 rows of one expert's input and 64 features: silu(min(gate, c)) * clip(up, -c, c) -> fp16 in the middle
//   down          a block takes 64 rows of the middle and 128 outputs, and adds them to the rows' sums, times the row's weight for this expert
// The arithmetic is every card's in a prompt: activations and weights in fp16, no 8 bits in between, sums in fp32 to the end.
//
// A block is eight warps, one a multiprocessor. A warp has 16 rows of the matrix for all 64 rows of the input, its quarters 32 of the 128 values of a step each. A lane unpacks its row's 32 values into registers -- three values an
// IQ1_S sub-block has, three magnitudes an IQ2_XXS one: fp16 pairs come out of the grid's table by a byte permutation -- and multiplies them with one eight rows of the input after the other, which stand in shared memory for all warps.
// The quarters' sums meet when the row is through. The load / store unit has as much to do as the tensor cores (the input is read once a warp, the grid's table 32 times a step), so the tile is as wide in rows as the registers let it be,
// and the unpacking of the next eight values stands between the products of those at hand (Lane, multiply): in front of a whole step of products it had both warps of a tensor core wait for it, half of the time.
//
// Third-party ideas: Basalt v0.10.0 (MIT) unpacks i-quants straight into the tensor cores' fragments in its prompts' experts (moe_fused_iq_v2.cuh: int8, sm_80 and up, not IQ1_S); mma.m8n8k4 as in formhp_ds41_attn_sm70.cuh; the block
// formats and the grids are llama.cpp's (MIT, licenses/ggml-MIT.txt).
#pragma once

#include <cstdint>

namespace formhp_gguf_fused {

constexpr int kThreads = 256;
constexpr int kStep = 128;                                       // values of an input row a step
constexpr int kLine = kStep / 8;                                 // ... in shared memory, 16 bytes each

struct Args {
    const uint16_t* x;                                           // fp16 [*, in], on 16 bytes: gate and up: the tokens' rows; down: the middle
    const int64_t* row;                                          // the lanes sorted by expert: the token of each
    const float* weight;                                         // ... and its weight
    const int32_t* tile;                                         // [tiles, 4]: the expert's number in first / second, the lane the tile begins with, how many it has, the place of its first row in the middle
    const uint8_t* const* first;                                 // the experts' first rows of gate, or of down
    const uint8_t* const* second;                                // ... of up; null = this is down
    void* out;                                                   // gate and up: fp16 [places, width], the middle; down: fp32 [*, width], added to with the lane's weight
    int32_t tiles, in, width, type;
    float limit;                                                 // of the activation, 0 = none
};

__device__ __forceinline__ uint32_t short_at(const uint8_t* p) { return __ldg(reinterpret_cast<const unsigned short*>(p)); }

// Where they stand there: 16 bytes p of quarter q's four, of row r. The 32 lanes of a load, eight rows and the quarters, fall on every bank four times (the largest static shared memory leaves no room to set the rows apart instead)
__device__ __forceinline__ int slot(int r, int q, int p) { return 4 * (q ^ (r >> 2 & 1)) + (p ^ (r & 3)); }

struct Raw {                                                     // 32 values of a row as the blocks have them
    uint32_t q, h, d;
};
struct Ready {                                                   // ... and once what all of them share is computed: three halves, and zero
    uint32_t q, h, lo, hi;
};

// The formats. fetch: the lane's 32 values of a step (piece k of a block of 256). pick: the grid's entry i as four selectors of 16 bits, a pair of values each: 0x10, 0x32 and 0x54 take the first, second and third half of what ready
// lays into two registers. eight: values 8 p to 8 p + 7 of the 32, in pairs
template <int TY>
struct Format;
__device__ __forceinline__ uint32_t selectors(uint32_t three) { return three * 0x22u + 0x10101010u; }           // four bytes of 0, 1 or 2

template <>
struct Format<19> {                                              // IQ1_S: 50 bytes (d, qs[32], qh[8] of 16 bits)
    static constexpr int kGrid = 2048, kBlock = 50;
    __device__ static uint2 pick(int i) {
        const uint32_t g = iq1s_grid_gpu[i];
        return make_uint2(selectors(g & 0x0F0F0F0Fu), selectors((g >> 4) & 0x0F0F0F0Fu));
    }
    __device__ __forceinline__ static Raw fetch(const uint8_t* b, int k) {
        const uint8_t* p = b + 2 + 4 * k;
        return Raw{short_at(p) | short_at(p + 2) << 16, short_at(b + 34 + 2 * k), short_at(b)};
    }
    __device__ __forceinline__ static Ready ready(const Raw& r) {
        const float s = half_of(r.d) * (float) (int) (((r.h >> 11) & 14u) + 1u), t = r.h & 0x8000u ? -IQ1S_DELTA : IQ1S_DELTA;
        return Ready{r.q, r.h, halves((t - 1.0f) * s, t * s), halves((t + 1.0f) * s, 0.0f)};
    }
    __device__ __forceinline__ static void eight(const Ready& r, const uint2* pick, int p, uint32_t (&f)[4]) {
        const uint2 v = pick[((r.q >> 8 * p) & 0xffu) | ((r.h >> 3 * p) & 7u) << 8];
        f[0] = permuted(r.lo, r.hi, v.x);
        f[1] = permuted(r.lo, r.hi, v.x >> 16);
        f[2] = permuted(r.lo, r.hi, v.y);
        f[3] = permuted(r.lo, r.hi, v.y >> 16);
    }
};
template <>
struct Format<16> {                                              // IQ2_XXS: 66 bytes (d, 8 x [four grid bytes, four times seven signs, four bits of scale])
    static constexpr int kGrid = 256, kBlock = 66;
    __device__ static uint2 pick(int i) {                        // (the magnitudes are 0x08, 0x19 and 0x2b)
        const uint64_t g = iq2xxs_grid[i];
        return make_uint2(selectors((uint32_t) (g >> 4) & 0x03030303u), selectors((uint32_t) (g >> 36) & 0x03030303u));
    }
    __device__ __forceinline__ static Raw fetch(const uint8_t* b, int k) {
        const uint8_t* p = b + 2 + 8 * k;
        return Raw{short_at(p) | short_at(p + 2) << 16, short_at(p + 4) | short_at(p + 6) << 16, short_at(b)};
    }
    __device__ __forceinline__ static Ready ready(const Raw& r) {
        const float s = half_of(r.d) * (0.5f + (float) (int) (r.h >> 28)) * 0.25f;
        return Ready{r.q, r.h, halves(8.0f * s, 25.0f * s), halves(43.0f * s, 0.0f)};
    }
    __device__ __forceinline__ static void eight(const Ready& r, const uint2* pick, int p, uint32_t (&f)[4]) {
        const uint2 v = pick[(r.q >> 8 * p) & 0xffu];
        const uint32_t seven = (r.h >> 7 * p) & 0x7fu, sign = seven | (uint32_t) (__popc(seven) & 1) << 7;
        // bits 2 j and 2 j + 1 of the signs to bits 15 and 31: one product (what else it has falls to the mask)
        f[0] = permuted(r.lo, r.hi, v.x) ^ (sign * 0x40008000u & 0x80008000u);
        f[1] = permuted(r.lo, r.hi, v.x >> 16) ^ (sign * 0x10002000u & 0x80008000u);
        f[2] = permuted(r.lo, r.hi, v.y) ^ (sign * 0x04000800u & 0x80008000u);
        f[3] = permuted(r.lo, r.hi, v.y >> 16) ^ (sign * 0x01000200u & 0x80008000u);
    }
};

// Four tables of 8 x 8 sums, a part of each in every quarter of the warp -> quarter q has all of table q. (Lane ^ 8 is two quarters on, lane ^ 4 the neighbour)
__device__ __forceinline__ void meet(float (*c)[8], int q, float (&one)[8]) {
    const bool hi = (q & 2) != 0, lo = (q & 1) != 0;
    float two[2][8];
#pragma unroll
    for (int x = 0; x < 2; ++x)
#pragma unroll
        for (int i = 0; i < 8; ++i) two[x][i] = (hi ? c[2 + x][i] : c[x][i]) + __shfl_xor_sync(0xffffffffu, hi ? c[x][i] : c[2 + x][i], 8);
#pragma unroll
    for (int i = 0; i < 8; ++i) one[i] = (lo ? two[1][i] : two[0][i]) + __shfl_xor_sync(0xffffffffu, lo ? two[0][i] : two[1][i], 4);
}

constexpr int kNB = 2, kRows = 64;                               // eights of matrix rows a warp (gate and up: half of them each); rows of the input a tile

// what a lane keeps from step to step
template <class F>
struct Lane {
    static constexpr int kMine = 4;                              // a row's 16 times 16 bytes of a step are brought by four threads
    const uint8_t* rows[kNB];                                    // its row in each of the warp's eights
    const uint4* from;                                           // the piece of the input it brings, a step 16 further on
    bool there;
    int q, r8;                                                   // its quarter; the row of every eight it has
    uint4 next[kMine];
    Raw raw[kNB];

    __device__ __forceinline__ void fetch(int s) {
        if (there)
#pragma unroll
            for (int p = 0; p < kMine; ++p) next[p] = from[(size_t) s * (kStep / 8) + p];
#pragma unroll
        for (int b = 0; b < kNB; ++b) raw[b] = F::fetch(rows[b] + (s >> 1) * F::kBlock, (s & 1) * 4 + q);
    }
};

// All steps for a tile of J eights of rows (even): no branch in them, so that the unpacking of the eight values to come fits between the products of those at hand: both wait for units of their own.
// The input of a step is laid into the other half of the shared memory while the one before is multiplied: one barrier a step
template <class F, int J>
__device__ __forceinline__ void multiply(Lane<F>& l, const uint2* pick, uint4 (*xs)[kRows][kLine], int mine, int part, int steps, float (&c)[kNB][kRows / 8][8]) {
    Ready now[kNB];
    uint32_t f[kNB][4];
#pragma unroll
    for (int b = 0; b < kNB; ++b) {
        now[b] = F::ready(l.raw[b]);
        F::eight(now[b], pick, 0, f[b]);
    }
    l.fetch(1);                                                  // (steps are two at least)
#pragma unroll 1
    for (int s = 0; s < steps; ++s) {
        if (l.there && s + 1 < steps)
#pragma unroll
            for (int p = 0; p < Lane<F>::kMine; ++p) xs[~s & 1][mine][slot(mine, part, p)] = l.next[p];
        Ready then[kNB];
#pragma unroll
        for (int b = 0; b < kNB; ++b) then[b] = F::ready(l.raw[b]);
        l.fetch(s + 2 < steps ? s + 2 : steps - 1);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const uint4* at = &xs[s & 1][l.r8][slot(l.r8, l.q, p)];
            uint32_t g[kNB][4];
#pragma unroll
            for (int b = 0; b < kNB; ++b) F::eight(p < 3 ? now[b] : then[b], pick, (p + 1) & 3, g[b]);
#pragma unroll
            for (int j = 0; j < J; j += 2) {                     // (sixteen rows in turns: a sum waits for its last product, and only two warps share the tensor cores with it)
                const uint4 v[2] = {at[8 * j * kLine], at[8 * (j + 1) * kLine]};
#pragma unroll
                for (int half = 0; half < 2; ++half)
#pragma unroll
                    for (int two = 0; two < 2; ++two)
#pragma unroll
                        for (int b = 0; b < kNB; ++b) mma884(c[b][j + two], f[b][2 * half], f[b][2 * half + 1], half ? v[two].z : v[two].x, half ? v[two].w : v[two].y);
            }
#pragma unroll
            for (int b = 0; b < kNB; ++b)
#pragma unroll
                for (int i = 0; i < 4; ++i) f[b][i] = g[b][i];
        }
#pragma unroll
        for (int b = 0; b < kNB; ++b) now[b] = then[b];
        __syncthreads();                                         // (every warp is through with this step, and the next one's input is there)
    }
}

template <int TY, bool DOWN>
__global__ void __launch_bounds__(kThreads, 1) fused(Args a) {
    using F = Format<TY>;
    constexpr int NB = kNB, kMine = Lane<F>::kMine, kEach = 16 / kMine;
    __shared__ uint4 xs[2][kRows][kLine];
    __shared__ uint2 pick[F::kGrid];
    const int tid = (int) threadIdx.x, w = tid >> 5, lane = tid & 31, q = (lane >> 2) & 3, up = lane >> 4;
#pragma unroll
    for (int k = 0; k < F::kGrid / kThreads; ++k) pick[tid + k * kThreads] = F::pick(tid + k * kThreads);  // (all of a thread's reads under way at once: one after the other they took a twentieth of a block)

    const int32_t* tile = a.tile + 4 * (size_t) blockIdx.y;
    const int e = tile[0], lane0 = tile[1], n = tile[2], place = tile[3], steps = a.in / kStep, bytes = a.in / 256 * F::kBlock;
    const int first = (int) blockIdx.x * (DOWN ? 64 : 32) * NB + w * (DOWN ? 8 : 4) * NB;                   // the warp's first output
    Lane<F> l;
#pragma unroll
    for (int b = 0; b < NB; ++b) l.rows[b] = (DOWN || !(b & 1) ? a.first : a.second)[e] + (size_t) (first + 8 * (DOWN ? b : b >> 1) + (lane & 3) + 4 * up) * bytes;
    const int mine = tid / kEach, part = tid % kEach;            // the row it brings, and which quarter's values of it
    l.q = q, l.r8 = (lane & 3) + 4 * up, l.there = mine < n;
    l.from = reinterpret_cast<const uint4*>(a.x + (l.there ? (DOWN ? (int64_t) (place + mine) : a.row[lane0 + mine]) : (int64_t) 0) * a.in) + kMine * part;
#pragma unroll
    for (int p = 0; p < kMine; ++p) l.next[p] = make_uint4(0u, 0u, 0u, 0u);
    l.fetch(0);
#pragma unroll
    for (int p = 0; p < kMine; ++p) {
        xs[0][mine][slot(mine, part, p)] = l.next[p];
        if (!l.there) xs[1][mine][slot(mine, part, p)] = l.next[p];                                    // (no row: zeros in both halves)
    }
    float c[NB][kRows / 8][8];
#pragma unroll
    for (int b = 0; b < NB; ++b)
#pragma unroll
        for (int j = 0; j < kRows / 8; ++j)
#pragma unroll
            for (int i = 0; i < 8; ++i) c[b][j][i] = 0.0f;
    __syncthreads();                                             // (the grid's table is there)
    if (n > 48) multiply<F, 8>(l, pick, xs, mine, part, steps, c);
    else if (n > 32) multiply<F, 6>(l, pick, xs, mine, part, steps, c);
    else if (n > 16) multiply<F, 4>(l, pick, xs, mine, part, steps, c);
    else multiply<F, 2>(l, pick, xs, mine, part, steps, c);

    // a lane's sums: matrix row (lane & 1) + (i & 2) + 4 up of an eight, input row (i & 1) + (lane & 2) + (i & 4) of the quarter's
    const int r = (lane & 1) + 4 * up;
#pragma unroll
    for (int g = 0; g < kRows / 32; ++g) {
        const int m0 = 32 * g + 8 * q + (lane & 2);
#pragma unroll
        for (int b = 0; b < NB; b += DOWN ? 1 : 2) {
            float y[8], z[8];
            meet(&c[b][4 * g], q, y);
            if constexpr (!DOWN) meet(&c[b + 1][4 * g], q, z);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int m = m0 + (i & 1) + (i & 4);
                if (m < n) {
                    if constexpr (DOWN) {
                        atomicAdd(static_cast<float*>(a.out) + (size_t) a.row[lane0 + m] * a.width + first + 8 * b + r + (i & 2), y[i] * a.weight[lane0 + m]);
                    } else {
                        float gate = y[i], u = z[i];
                        if (a.limit > 0.0f) {                    // comparisons: a NaN stays one
                            gate = gate > a.limit ? a.limit : gate;
                            u = u > a.limit ? a.limit : u < -a.limit ? -a.limit : u;
                        }
                        const float h = gate / (1.0f + expf(-gate)) * u;
                        static_cast<uint16_t*>(a.out)[(size_t) (place + m) * a.width + first + 4 * b + r + (i & 2)] = (uint16_t) halves(fabsf(h) > 65504.0f ? copysignf(65504.0f, h) : h, 0.0f);
                    }
                }
            }
        }
    }
}

// the blocks of a launch: outputs a block x tiles
__host__ inline unsigned across(const Args& a) { return (unsigned) (a.width / ((a.second ? 32 : 64) * kNB)); }

// 0 = what the kernels take
__host__ inline int refused(const Args& a) {
    if (!a.x || !a.row || !a.tile || !a.first || !a.out || (!a.second && !a.weight) || a.tiles < 1 || a.tiles > 65535 || a.in < 256 || a.in % 256) return -1;
    if (a.width < 1 || a.width % ((a.second ? 32 : 64) * kNB) || (a.type != 16 && a.type != 19) || ((uintptr_t) a.x & 15u) != 0u) return -1;
    return 0;
}

}  // namespace formhp_gguf_fused
