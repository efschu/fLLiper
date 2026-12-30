// SPDX-License-Identifier: Apache-2.0
// The routed experts of one layer that this card holds, for a piece of a prompt of any length, straight from the ggml blocks of IQ1_S and IQ2_XXS, on the fp16 tensor cores: no matrix is written out, no activation is rounded to 8 bits.
//   count     every lane (a row's k-th expert) takes a number among those of its expert; the rows in fp16; what the sums begin with
//   lay       where each expert's lanes begin, and the tiles: an expert and up to kTile of its lanes
//   place     the lanes in the order of their experts
//   gate_up   64 features of gate and of up x a tile: silu(min(gate, c)) * clip(up, -c, c), in fp16 (c = 0: no limit)
//   down      128 outputs x a tile, fp32, times the row's weight, added to the row's sums
// How many lanes have their expert here only the card knows: the host launches as many blocks as the card runs at once, and they take tiles from a counter until none is left.
//
// Every value of a weight is rounded to fp16 once, the sums are fp32 from the first product to the last, the row's weight comes at the very end: the V100's kernel for these formats (formhp_gguf_fused_sm70.cuh) computes the same.
// An expert's part of a row is the same bits whatever else is in the call; the order in which a row's few parts are added is the card's.
//
// Third-party code: Basalt v0.10.0 (MIT, licenses/basalt-MIT.txt), src/kernels/cuda/expert_tile.cuh -- the tile (a block's warps have 16 weight rows each, the weights unpacked in registers as the tensor cores' first operand, one lane of
// four a run of the row, the activations through a ring in shared memory by cp.async), there for NVFP4 and MXFP8. The block formats and the grids are llama.cpp's (MIT, licenses/ggml-MIT.txt); ggml-common.h lies in the tree.
// The unpacking into fp16 pairs by a byte permutation is that of this tree's kernel for the V100. Ours: the order of the lanes on the card, the counter, the formats in this tile.
#pragma once

#include <cstdint>

namespace formhp_gguf_tiles {

constexpr int kThreads = 256;
constexpr int kTile = 64;                                        // lanes of one expert a tile
constexpr int kStep = 128;                                       // values of a row a step: 32 for each lane of four
constexpr int kLine = kStep / 8 + 1;                             // ... in shared memory, 16 bytes each, and one more against bank conflicts
constexpr int kGuRows = 64, kDownRows = 128;                     // features / outputs a block
constexpr int kSlots = 4096;                                     // places of a field at the most

struct Args {
    const void* x;                                               // [T, H] bf16 / fp16 / fp32
    const int32_t* ids;                                          // [T, K] places in the fields; outside [0, slots) = not held here
    const float* w;                                              // [T, K]
    const uint8_t* gu;                                           // place 0: 2 I rows of H values, gate then up
    const uint8_t* down;                                         // place 0: H rows of I values
    const float* add;                                            // [T, H] what the sums begin with; null = 0; the address of ``out`` = what stands there
    float* out;                                                  // [T, H]
    uint8_t* work;                                               // work_of(...).end bytes, 256-byte aligned
    int64_t gu_step, down_step;                                  // bytes from one place to the next
    int32_t T, K, H, I, slots, t1, t2, kind;                     // t1 / t2: ggml types of the two fields; kind of x: 0 bf16, 1 fp16, 2 fp32
    float limit, scale;                                          // the activation's limit (0 = none); a factor on the experts' sum
    int32_t blocks, early;                                       // blocks the card runs at once; launches may begin before the one ahead has ended (sm_90 and up)
    int64_t most;                                                // lanes with an expert here, at the most: T K, or their number where the host knows it. With more of them than that the sums of every row that has one are no numbers
};

struct Head {
    int32_t tiles, lanes, next[2];                               // next: the counters of gate_up and of down
};
struct Tile {
    int32_t place, first, n, unused;                             // its expert's place, its first lane, how many it has
};

struct Work {
    int64_t count, base, tile, rank, tok, weight, x, h, end;
};
__host__ __device__ inline int64_t round256(int64_t n) { return (n + 255) & ~(int64_t) 255; }
__host__ __device__ inline int64_t tiles_of(int64_t n, int slots) { return n < n / kTile + slots ? n : n / kTile + slots; }
// ``all`` lanes, ``n`` of them with an expert here at the most; ``rows`` of x that have to be put into fp16 first
__host__ __device__ inline Work work_of(int64_t all, int64_t n, int64_t rows, int H, int I, int slots) {
    Work o;
    o.count = round256((int64_t) sizeof(Head));                  // (Head and count are zeros when the launches begin)
    o.base = o.count + round256((int64_t) slots * 4);
    o.tile = o.base + round256((int64_t) slots * 4);
    o.rank = o.tile + round256(tiles_of(n, slots) * (int64_t) sizeof(Tile));
    o.tok = o.rank + round256(all * 4);
    o.weight = o.tok + round256(n * 4);
    o.x = o.weight + round256(n * 4);
    o.h = o.x + round256(rows * H * 2);
    o.end = o.h + round256(n * I * 2);
    return o;
}
// rows that are in fp16 on 16 bytes are read where they lie
__host__ __device__ inline bool as_they_are(const Args& a) { return a.kind == 1 && ((uintptr_t) a.x & 15u) == 0u; }
__host__ __device__ inline Work work_of(const Args& a) { return work_of((int64_t) a.T * a.K, a.most, as_they_are(a) ? 0 : a.T, a.H, a.I, a.slots); }
template <typename V>
__host__ __device__ inline V* in_work(const Args& a, int64_t at) { return reinterpret_cast<V*>(a.work + at); }

__device__ __forceinline__ uint32_t short_at(const uint8_t* p) { return __ldg(reinterpret_cast<const unsigned short*>(p)); }

struct Raw {                                                     // 32 values of a weight row as the blocks have them
    uint32_t q, h, d;
};

// fetch: piece k (32 values) of a block of 256. unpack: the piece as 16 fp16 pairs, in the values' order. A piece has three values (IQ1_S) or three magnitudes (IQ2_XXS): they stand in two registers, and an entry of the grid says
// which two bytes a value takes: a nibble pair 0x10, 0x32 or 0x54 for its first, second or third
template <int TY>
struct Format;
__device__ __forceinline__ uint32_t selectors(uint32_t three) { return three * 0x22u + 0x10101010u; }           // four bytes of 0, 1 or 2

template <>
struct Format<19> {                                              // IQ1_S: 50 bytes (d, qs[32], qh[8] of 16 bits)
    static constexpr int kGrid = 2048, kBlock = 50;
    __device__ static uint32_t entry(int i) { return iq1s_grid_gpu[i]; }
    __device__ __forceinline__ static Raw fetch(const uint8_t* b, int k) {
        const uint8_t* p = b + 2 + 4 * k;
        return Raw{short_at(p) | short_at(p + 2) << 16, short_at(b + 34 + 2 * k), short_at(b)};
    }
    __device__ __forceinline__ static void unpack(const Raw& r, const uint32_t* grid, uint32_t (&f)[16]) {
        const float s = half_of((uint16_t) r.d) * (float) (((r.h >> 11) & 14u) + 1u), t = r.h & 0x8000u ? -IQ1S_DELTA : IQ1S_DELTA;
        const uint32_t lo = halves((t - 1.0f) * s, t * s), hi = halves((t + 1.0f) * s, 0.0f);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const uint32_t g = grid[((r.q >> 8 * p) & 0xffu) | ((r.h >> 3 * p) & 7u) << 8];
            const uint32_t x = selectors(g & 0x0F0F0F0Fu), y = selectors((g >> 4) & 0x0F0F0F0Fu);
            f[4 * p + 0] = __byte_perm(lo, hi, x);
            f[4 * p + 1] = __byte_perm(lo, hi, x >> 16);
            f[4 * p + 2] = __byte_perm(lo, hi, y);
            f[4 * p + 3] = __byte_perm(lo, hi, y >> 16);
        }
    }
};
template <>
struct Format<16> {                                              // IQ2_XXS: 66 bytes (d, 8 x [four grid bytes, four times seven signs, four bits of scale])
    static constexpr int kGrid = 512, kBlock = 66;
    __device__ static uint32_t entry(int i) {                    // (the magnitudes are 0x08, 0x19 and 0x2b)
        const uint64_t g = iq2xxs_grid[i >> 1];
        return selectors((uint32_t) (g >> (i & 1 ? 36 : 4)) & 0x03030303u);
    }
    __device__ __forceinline__ static Raw fetch(const uint8_t* b, int k) {
        const uint8_t* p = b + 2 + 8 * k;
        return Raw{short_at(p) | short_at(p + 2) << 16, short_at(p + 4) | short_at(p + 6) << 16, short_at(b)};
    }
    __device__ __forceinline__ static void unpack(const Raw& r, const uint32_t* grid, uint32_t (&f)[16]) {
        const float s = half_of((uint16_t) r.d) * (0.5f + (float) (r.h >> 28)) * 0.25f;
        const uint32_t lo = halves(8.0f * s, 25.0f * s), hi = halves(43.0f * s, 0.0f);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const uint32_t at = 2u * ((r.q >> 8 * p) & 0xffu), seven = (r.h >> 7 * p) & 0x7fu, sign = seven | (uint32_t) (__popc(seven) & 1) << 7;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t two = sign >> 2 * j;
                f[4 * p + j] = __byte_perm(lo, hi, grid[at + (j >> 1)] >> 16 * (j & 1)) ^ ((two << 15 & 0x8000u) | (two << 30 & 0x80000000u));
            }
        }
    }
};

__device__ __forceinline__ float value(const Args& a, int64_t i) {
    if (a.kind == 2) return static_cast<const float*>(a.x)[i];
    const uint16_t v = static_cast<const uint16_t*>(a.x)[i];
    return a.kind == 1 ? half_of(v) : float_of_bits((uint32_t) v << 16);
}
__host__ __device__ inline int64_t lane_blocks(const Args& a) { return ((int64_t) a.T * a.K + kThreads - 1) / kThreads; }

// the first blocks: the lanes; the others: 512 values of x each
__global__ void __launch_bounds__(kThreads) count(Args a) {
    const Work at = work_of(a);
    const int64_t lanes = lane_blocks(a), me = (int64_t) blockIdx.x * kThreads + threadIdx.x;
    if ((int64_t) blockIdx.x < lanes) {
        if (me >= (int64_t) a.T * a.K) return;
        const int e = a.ids[me];
        in_work<int32_t>(a, at.rank)[me] = e < 0 || e >= a.slots || a.w[me] == 0.0f ? -1 : atomicAdd(in_work<int32_t>(a, at.count) + e, 1);
        return;
    }
    const int64_t i = 2 * (me - lanes * kThreads);
    if (i >= (int64_t) a.T * a.H) return;
    if (!as_they_are(a)) in_work<uint32_t>(a, at.x)[i >> 1] = halves(finite_half(value(a, i)), finite_half(value(a, i + 1)));
    if (a.add != a.out) *reinterpret_cast<float2*>(a.out + i) = a.add ? make_float2(a.add[i], a.add[i + 1]) : make_float2(0.0f, 0.0f);
}

// one block
__global__ void __launch_bounds__(kThreads) lay(Args a) {
    grid_wait();
    grid_go();
    __shared__ int32_t lanes[kThreads + 1], tiles[kThreads + 1];
    const Work at = work_of(a);
    const int32_t* n = in_work<int32_t>(a, at.count);
    const int me = threadIdx.x, each = (a.slots + kThreads - 1) / kThreads, from = min(a.slots, me * each), to = min(a.slots, from + each);
    int l = 0, t = 0;
    for (int e = from; e < to; ++e) {
        l += n[e];
        t += (n[e] + kTile - 1) / kTile;
    }
    lanes[me] = l;
    tiles[me] = t;
    __syncthreads();
    l = t = 0;
    for (int i = 0; i < me; ++i) {
        l += lanes[i];
        t += tiles[i];
    }
    for (int e = from; e < to; ++e) {
        in_work<int32_t>(a, at.base)[e] = l;
        for (int left = n[e]; left > 0; left -= kTile) {
            const bool room = l + min(left, kTile) <= a.most;    // (else nothing is written behind the area, and place says so in the sums)
            in_work<Tile>(a, at.tile)[min((int64_t) t++, tiles_of(a.most, a.slots) - 1)] = Tile{e, room ? l : 0, room ? min(left, kTile) : 0, 0};
            l += min(left, kTile);
        }
    }
    if (me == kThreads - 1) {
        Head* h = in_work<Head>(a, 0);
        h->tiles = (int32_t) min((int64_t) t, tiles_of(a.most, a.slots));
        h->lanes = l;
    }
}

__global__ void __launch_bounds__(kThreads) place(Args a) {
    grid_wait();
    grid_go();
    const Work at = work_of(a);
    const int64_t i = (int64_t) blockIdx.x * kThreads + threadIdx.x;
    if (i >= (int64_t) a.T * a.K) return;
    const int r = in_work<int32_t>(a, at.rank)[i];
    if (r < 0) return;
    if (in_work<Head>(a, 0)->lanes > a.most) {                   // the caller counted too few: no row that lacks an expert passes for one that has them all
        for (int c = 0; c < a.H; ++c) a.out[i / a.K * a.H + c] = NAN;
        return;
    }
    const int to = in_work<int32_t>(a, at.base)[a.ids[i]] + r;
    in_work<int32_t>(a, at.tok)[to] = (int32_t) (i / a.K);
    in_work<float>(a, at.weight)[to] = a.w[i] * a.scale;
}

// The products of a tile. DOWN: outputs first .. first + 127, a warp 16, a lane two neighbours; else features first .. first + 63, a warp eight, a lane one of gate and the same of up.
// sums[b]: lanes 8 b + 2 c and the next of the tile (c = the lane of four) x (the lane's first row, its second)
template <int TY, bool DOWN>
__device__ __forceinline__ void products(const Args& a, const Work& at, const Tile& tile, int first, uint4 (*ring)[kTile][kLine], const uint32_t* grid, float (&sums)[kTile / 8][4]) {
    using F = Format<TY>;
    constexpr int kMine = kTile * (kLine - 1) / kThreads;        // 16-byte pieces of a step a thread brings
    static_assert(kTile * (kLine - 1) % kThreads == 0, "every thread brings as many");
    const int tid = (int) threadIdx.x, w = tid >> 5, g = (tid & 31) >> 2, c = tid & 3;
    const int wide = DOWN ? a.I : a.H, steps = wide / kStep, bytes = wide / 256 * F::kBlock;
    const uint8_t* const field = (DOWN ? a.down + tile.place * a.down_step : a.gu + tile.place * a.gu_step);
    const uint8_t* const row0 = field + (int64_t) (first + (DOWN ? 16 * w + 2 * g : 8 * w + g)) * bytes;
    const uint8_t* const row1 = row0 + (int64_t) (DOWN ? 1 : a.I) * bytes;
    const uint16_t* const x = as_they_are(a) ? static_cast<const uint16_t*>(a.x) : in_work<uint16_t>(a, at.x);
    const int piece = tid & 15, line = tid >> 4;
    const uint4* from[kMine];
#pragma unroll
    for (int k = 0; k < kMine; ++k) {
        const int t = line + 16 * k;
        const uint16_t* r = nullptr;
        if (t < tile.n) r = DOWN ? in_work<uint16_t>(a, at.h) + (int64_t) (tile.first + t) * a.I : x + (int64_t) in_work<int32_t>(a, at.tok)[tile.first + t] * a.H;
        from[k] = reinterpret_cast<const uint4*>(r) + (r ? piece : 0);
    }
    const auto bring = [&](int s) {
#pragma unroll
        for (int k = 0; k < kMine; ++k)
            if (line + 16 * k < tile.n) copy16(&ring[s & 1][line + 16 * k][piece], from[k] + (int64_t) s * (kLine - 1));
        copies_end();
    };
    Raw next0 = F::fetch(row0, c), next1 = F::fetch(row1, c);
    bring(0);
#pragma unroll
    for (int b = 0; b < kTile / 8; ++b) sums[b][0] = sums[b][1] = sums[b][2] = sums[b][3] = 0.0f;
#pragma unroll 1
    for (int s = 0; s < steps; ++s) {
        const Raw now0 = next0, now1 = next1;
        copies_wait();
        __syncthreads();                                         // this step's values are there, and nobody reads the last one's any more
        if (s + 1 < steps) {
            const int block = ((s + 1) >> 1) * F::kBlock, k = ((s + 1) & 1) * 4 + c;
            next0 = F::fetch(row0 + block, k);
            next1 = F::fetch(row1 + block, k);
            bring(s + 1);
        }
        uint32_t f0[16], f1[16];
        F::unpack(now0, grid, f0);
        F::unpack(now1, grid, f1);
#pragma unroll
        for (int b = 0; b < kTile / 8; ++b)
            if (8 * b < tile.n) {
                const uint4* v = &ring[s & 1][8 * b + g][4 * c];
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const uint4 u = v[p];
                    mma16816(sums[b], f0[4 * p + 0], f1[4 * p + 0], f0[4 * p + 1], f1[4 * p + 1], u.x, u.y);
                    mma16816(sums[b], f0[4 * p + 2], f1[4 * p + 2], f0[4 * p + 3], f1[4 * p + 3], u.z, u.w);
                }
            }
    }
}

template <int TY>
__device__ __forceinline__ void stage(uint32_t* grid) {
#pragma unroll 1
    for (int i = threadIdx.x; i < Format<TY>::kGrid; i += kThreads) grid[i] = Format<TY>::entry(i);
}

template <int TY>
__global__ void __launch_bounds__(kThreads, 2) gate_up(Args a) {
    __shared__ uint4 ring[2][kTile][kLine];
    __shared__ uint32_t grid[Format<TY>::kGrid];
    __shared__ int32_t item;
    stage<TY>(grid);
    grid_wait();
    grid_go();
    const Work at = work_of(a);
    Head* head = in_work<Head>(a, 0);
    const int parts = a.I / kGuRows, all = head->tiles * parts, tid = threadIdx.x;
#pragma unroll 1
    while (true) {
        __syncthreads();
        if (tid == 0) item = atomicAdd(&head->next[0], 1);
        __syncthreads();
        const int me = item;
        if (me >= all || head->lanes > a.most) break;
        const Tile tile = in_work<Tile>(a, at.tile)[me / parts];
        const int first = me % parts * kGuRows, c = tid & 3, to = first + 8 * (tid >> 5) + ((tid & 31) >> 2);
        float sums[kTile / 8][4];
        products<TY, false>(a, at, tile, first, ring, grid, sums);
#pragma unroll
        for (int b = 0; b < kTile / 8; ++b)
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int t = 8 * b + 2 * c + p;
                if (t >= tile.n) continue;
                float g = sums[b][p], u = sums[b][2 + p];
                if (a.limit > 0.0f) {                            // comparisons: a NaN stays one
                    g = g > a.limit ? a.limit : g;
                    u = u > a.limit ? a.limit : u < -a.limit ? -a.limit : u;
                }
                in_work<uint16_t>(a, at.h)[(int64_t) (tile.first + t) * a.I + to] = (uint16_t) halves(finite_half(g / (1.0f + expf(-g)) * u), 0.0f);
            }
    }
}

template <int TY>
__global__ void __launch_bounds__(kThreads, 2) down(Args a) {
    __shared__ uint4 ring[2][kTile][kLine];
    __shared__ uint32_t grid[Format<TY>::kGrid];
    __shared__ int32_t item;
    stage<TY>(grid);
    grid_wait();
    grid_go();
    const Work at = work_of(a);
    Head* head = in_work<Head>(a, 0);
    const int parts = a.H / kDownRows, all = head->tiles * parts, tid = threadIdx.x;
#pragma unroll 1
    while (true) {
        __syncthreads();
        if (tid == 0) item = atomicAdd(&head->next[1], 1);
        __syncthreads();
        const int me = item;
        if (me >= all || head->lanes > a.most) break;
        const Tile tile = in_work<Tile>(a, at.tile)[me / parts];
        const int first = me % parts * kDownRows, c = tid & 3, to = first + 16 * (tid >> 5) + 2 * ((tid & 31) >> 2);
        float sums[kTile / 8][4];
        products<TY, true>(a, at, tile, first, ring, grid, sums);
#pragma unroll
        for (int b = 0; b < kTile / 8; ++b)
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int t = 8 * b + 2 * c + p;
                if (t >= tile.n) continue;
                const float w = in_work<float>(a, at.weight)[tile.first + t];
                float* sum = a.out + (int64_t) in_work<int32_t>(a, at.tok)[tile.first + t] * a.H + to;
                atomicAdd(sum, w * sums[b][p]);
                atomicAdd(sum + 1, w * sums[b][2 + p]);
            }
    }
}

// what the launches take
__host__ inline bool takes(const Args* a) {
    if (!a || !a->x || !a->ids || !a->w || !a->gu || !a->down || !a->out || !a->work || a->T < 1 || a->K < 1 || a->slots < 1 || a->slots > kSlots || a->kind < 0 || a->kind > 2 || a->blocks < 1 || a->most < 1) return false;
    if (a->H < 256 || a->H % 256 || a->H % kDownRows || a->I < 256 || a->I % 256 || a->I % kGuRows || (int64_t) a->T * a->K > (1 << 28) || a->most > (int64_t) a->T * a->K) return false;
    return (a->t1 == 16 || a->t1 == 19) && (a->t2 == 16 || a->t2 == 19) && (((uintptr_t) a->gu | (uintptr_t) a->down | (uintptr_t) a->gu_step | (uintptr_t) a->down_step) & 1u) == 0u && ((uintptr_t) a->work & 255u) == 0u;
}

}  // namespace formhp_gguf_tiles
