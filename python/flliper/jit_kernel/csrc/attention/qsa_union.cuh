// jit_kernel/csrc/attention/qsa_union.cuh -- v100-1224: eight neighbouring rows of a decode round attend over the UNION of their selected cells, so a cell several of them picked is loaded once.
//
// WHY. A row of the Qwen's sparse attention reads 2051 cells of 1056 bytes. The eight rows of a session's decode round pick almost the same ones (the server's own counters, 24.12.2026: 425 groups of
// four cells a call, 405 a row), and the reader (srt/layers/attention/qsa/verify_direct) loads and widens them for every row anew.
//
// `union_attend_kernel`: a block a (tile of eight rows, K/V head, part of the union). Every block reads the eight rows' lists, keeps the groups of four positions that fall to its part and enters them
// into a hash table in its shared memory, with a byte a cell that says which rows want it; looks their pages up; then loads the cells stage by stage, once for all, and every warp takes 8 of the tile's
// query heads against all of them. A cell its row did not pick is masked. `union_merge_kernel` puts a row's parts together.
//
// MEASURED (5090, the union made by a kernel of its own and six warps a block with 16 query heads each): 64 rows of eight sessions 140 -> 55 us a layer, 12 of them that first kernel
// (one block a tile, nothing but waiting) and 6 the merge; one session's 8 rows 24 -> 33. Hence the union in the block that uses it. 14 clocks a product, the card's tensor cores take 8: hence twelve warps.
// A prompt's rows (qsa_prompt_rows serves them) were slower this way, 7.2 -> 9.4 ms a layer of 8192: they share too little, it loads a third and multiplies twice as much.
//
// TAKEN OVER, both adapted (each place marked):
//   * the scheme -- eight adjacent queries walk the union of their selected 4-cell blocks once, each block with a byte of membership per cell -- from Basalt v0.10.0, src/models/qwen4exp/kernels/
//     qsa_prompt_union.cu and qsa_prompt_union_tile.cuh, Copyright (c) 2026 Jesus Gulfo, MIT, which adapted it from NInfer, src/ops/softmax_attention/qsa/sparse_gqa/rtx5090/block_union.cu
//     (qsa_shared_kv) with tile.cuh, cache.cuh and compact.cuh, Apache License 2.0. Theirs is for eight query heads a K/V head and the prompt, a warp a query, the union a kernel of its own; here any
//     even number up to 16 (the Qwen: 12), eight of a tile's heads a warp whosever they are, so no product's column stays empty; the table is NInfer's hash again (nothing here has to give the same
//     bits twice), over groups of positions of a request instead of the pool's blocks; a tile's union is cut into parts by that hash.
//   * the arithmetic of a 16-cell tile (codes widened exactly, K's scales on the partial sums, the online softmax, V's scales in its operand) from this tree's qsa_prompt_rows.cuh, which has it from
//     Basalt v0.10.0's prompt_attn_warp_kernel (MIT), adapted there from Infernix (Apache License 2.0).
//
// MIT License
//
// Copyright (c) 2026 Jesús Gulfo
//
// Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction,
// including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to
// do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
// NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR
// IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
//
// The parts from NInfer and Infernix: Licensed under the Apache License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0); changed by Basalt and here as said above.
#pragma once

#ifndef FLLIPER_KERNEL_CPU_SIM
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>
#include <sgl_kernel/utils.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#endif

#include <cmath>
#include <cstddef>
#include <cstdint>

#ifndef QUN_G       // query heads a K/V head, K/V heads: from the model's configuration (jit_kernel/qsa_union.py)
#define QUN_G 12
#endif
#ifndef QUN_KV
#define QUN_KV 2
#endif
#ifndef QUN_STAGE
#define QUN_STAGE 32
#endif

namespace qsaunion {

constexpr int HD = 256;                    // head_dim
constexpr int G = QUN_G, KVH = QUN_KV;
constexpr int RT = 8;                      // rows a tile
constexpr int QR = RT * G;                 // a tile's query heads of one K/V head
constexpr int NWARP = QR / 8, THREADS = NWARP * 32;
constexpr int STAGE = QUN_STAGE;           // cells loaded together
constexpr int QROW = HD * 2;
static_assert(G <= 16 && G % 2 == 0 && STAGE % 16 == 0, "a warp takes 8 query heads against 16 cells a product, a lane two heads of one row");

constexpr int GROUPS = STAGE / 4;          // of four cells
constexpr int PER_ROW = THREADS / RT;      // threads that read a row's list
constexpr uint32_t NOBODY = 0xffffffffu;
constexpr int DOOR = 7;                    // oob_door.SRC_ID_UNION

struct Attend {
    const uint16_t* q;                     // [n_q, KVH G, HD] BF16
    const unsigned char* k;                // cells of row_bytes: the codes of all K/V heads, then an FP16 scale per 64 values (formhp_kvint8)
    const unsigned char* v;
    const int32_t* picks;                  // [n_q, cap]: positions of the row's request, whole groups of four mostly; below 0: none
    const void* len;                       // [n_q] a position counts below this one
    const void* req;                       // [n_q] the row's line of r2t
    const int32_t* r2t;                    // [lines, stride]: a request's position -> the pool's row. Four positions 4 g .. 4 g + 3 are four rows on end (the pool gives out whole pages)
    const int32_t* page_table;             // group of the pool -> page of the card's cells (below 0: not there), or null: the pool's own rows
    long long* door;                       // where a row outside the pool is counted (srt/layers/attention/qsa/oob_door: how many, then once which slot, whose, where, and who saw it), or null
    float* part;                           // [parts, n_q, KVH G, HD] FP32, each part's own mean
    float* lse;                            // [parts, n_q, KVH G]: its log2 of the sum
    int64_t stride;
    int32_t n_q, cap, row_bytes, limit, len8, req8, bits;      // limit: groups of the pool; bits: the table has 2^bits places
    float scale_log2;
};

#ifndef FLLIPER_KERNEL_CPU_SIM
__device__ __forceinline__ unsigned smem_addr(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }
// m16n8k16 with f16 inputs and FP32 accumulation.
__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, const uint32_t* b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
__device__ __forceinline__ void ldsm_x4(uint32_t* r, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(smem_addr(p)));
}
__device__ __forceinline__ void ldsm_x2(uint32_t* r, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r[0]), "=r"(r[1]) : "r"(smem_addr(p)));
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t* r, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(smem_addr(p)));
}
__device__ __forceinline__ void cp16(void* d, const void* s) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_addr(d)), "l"(s)); }
__device__ __forceinline__ void cp8(void* d, const void* s) { asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(smem_addr(d)), "l"(s)); }
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
__device__ __forceinline__ float ex2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
}
#endif

__device__ __forceinline__ uint32_t word_of(__half2 h) { return *reinterpret_cast<const uint32_t*>(&h); }
__device__ __forceinline__ __half2 half_of(uint32_t w) { return *reinterpret_cast<const __half2*>(&w); }
__device__ __forceinline__ uint32_t pack_h2(float lo, float hi) { return word_of(__floats2half2_rn(lo, hi)); }
__device__ __forceinline__ float bf_lo(uint32_t w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float bf_hi(uint32_t w) { return __uint_as_float(w & 0xFFFF0000u); }
__device__ __forceinline__ uint32_t bf_bits(float f) {
    const uint32_t u = __float_as_uint(f);
    return (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;
}
// 16-byte chunk c of row r lives at c ^ (r & 7): the rows one ldmatrix reads hit distinct banks.
__device__ __forceinline__ int swz16(int row, int row_bytes, int chunk) { return row * row_bytes + ((chunk ^ (row & 7)) << 4); }
// MMA k position {2t, 2t+1 | 2t+8, 2t+9} of a 16-wide step takes dims {4t .. 4t+3} of a code row (what one ldmatrix lane receives), so q is stored in that order and the product is unchanged.
__device__ __forceinline__ int q_position(int d) {
    const int local = d & 15;
    return (d & ~15) + (((local & 2) != 0 ? 8 : 0) + 2 * (local >> 2) + (local & 1));
}
// Four int8 codes (dims d .. d+3 of a K row) as the two FP16 B registers of one k step, widened exactly.
__device__ __forceinline__ void widen_codes(uint32_t codes, uint32_t& lo, uint32_t& hi) {
    const uint32_t biased = codes ^ 0x80808080u;
    const __half2 off = __floats2half2_rn(1152.0f, 1152.0f);
    lo = word_of(__hsub2(half_of(__byte_perm(biased, 0x64646464u, 0x5140)), off));
    hi = word_of(__hsub2(half_of(__byte_perm(biased, 0x64646464u, 0x7362)), off));
}
// One transposed-ldmatrix lane of an int8 [cell][dim] tile holds {V[k][d], V[k][d+1], V[k+1][d], V[k+1][d+1]}: the FP16 B pairs {V[k][d], V[k+1][d]} (even) and {V[k][d+1], V[k+1][d+1]} (odd),
// each code widened exactly and multiplied once by its cell's scale (scales = {s_k, s_k+1}).
__device__ __forceinline__ void decode_v_pair(uint32_t codes, __half2 scales, uint32_t& even, uint32_t& odd) {
    const uint32_t biased = codes ^ 0x80808080u;
    const __half2 off = __floats2half2_rn(1152.0f, 1152.0f);
    even = word_of(__hmul2(__hsub2(half_of(__byte_perm(biased, 0x64646464u, 0x4240)), off), scales));
    odd = word_of(__hmul2(__hsub2(half_of(__byte_perm(biased, 0x64646464u, 0x4341)), off), scales));
}
__device__ __forceinline__ long long word_at(const void* p, int i, int wide) {
    return wide ? reinterpret_cast<const long long*>(p)[i] : (long long) reinterpret_cast<const int32_t*>(p)[i];
}
// lanes that are refused, counted once a wanted cell; the first case names the slot, the request's line and the position
__device__ __forceinline__ void door_of(const Attend& a, int slot, long long whose, int position, uint32_t want) {
    if (a.door == nullptr) return;
    unsigned long long* const words = reinterpret_cast<unsigned long long*>(a.door);
    atomicAdd(words, (unsigned long long) __popc(want));
    if (atomicAdd(words + 2, 1ull) == 0ull) {
        a.door[3] = slot;
        a.door[4] = whose;
        a.door[5] = position;
        a.door[6] = DOOR;
    }
}

struct Stage {
    alignas(16) unsigned char k[STAGE * HD];
    alignas(16) unsigned char v[STAGE * HD];
    alignas(16) __half ks[STAGE * 4];
    alignas(16) __half vs[STAGE * 4];
};
struct Group {
    int32_t base;                          // the card's row of its first cell, -1: none; before it is looked up: the group's key
    uint32_t want;                         // bit 8 (cell & 3) + row of the tile
};
struct Room {                              // behind it: the table's keys and wants, 2^bits each, and as many groups and a stage's more
    alignas(16) unsigned char q[QR * QROW];
    Stage stage[2];
    alignas(16) long long line[RT];
    int n, lost;
};
// The table: 1024 places, a third more than a part's groups at the least if the eight rows shared nothing (their lists: whole groups of four and an open one at either end; the hash spreads them evenly over
// the parts), so long lists need a number of parts (LEAST_PARTS; 6 at 2051 picks). More places do not fit: with twelve query heads a K/V head they and the rest are 99,472 of the 101,376 bytes a block
// of a 5090 or a 3080 can have. The first card probe had asked for 8192 places and was refused.
constexpr int BITS = 10;
constexpr int64_t least_parts(int64_t cap) { return (RT * (cap / 4 + 4) + ((int64_t) 3 << (BITS - 2)) - 2) / (((int64_t) 3 << (BITS - 2)) - 1); }
constexpr size_t room_bytes(int bits) { return (sizeof(Room) + 15) / 16 * 16 + ((size_t) 8 << bits) + ((size_t) 8 << bits) + (size_t) 8 * GROUPS; }

__global__ void __launch_bounds__(THREADS, 1) union_attend_kernel(Attend a) {
#ifdef CUDA_SIM_SMEM
    CUDA_SIM_SMEM(smem);
#else
    extern __shared__ __align__(16) unsigned char smem[];
#endif
    Room& S = *reinterpret_cast<Room*>(smem);
    uint32_t* const key = reinterpret_cast<uint32_t*>(smem + (sizeof(Room) + 15) / 16 * 16);
    uint32_t* const wants = key + ((size_t) 1 << a.bits);
    Group* const list = reinterpret_cast<Group*>(wants + ((size_t) 1 << a.bits));
    const int part = blockIdx.x, kvh = blockIdx.y, tile = blockIdx.z, parts = gridDim.x;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, gid = lane >> 2, lid = lane & 3;
    const int places = 1 << a.bits;

    // ---- the union's part. PER_ROW threads read a row's list, all of it at once; a group belongs to the part and to the place its key's product says (consecutive groups spread evenly over both)
    const int r8 = t / PER_ROW, mine = t % PER_ROW, row_q = tile * RT + r8;
    const bool here = row_q < a.n_q;
    const int32_t* const picks = a.picks + (size_t) row_q * a.cap;
    const long long len = here ? word_at(a.len, row_q, a.len8) : 0;
    const long long line = here ? word_at(a.req, row_q, a.req8) : -1;
    int who = r8;                                                                               // the tile's first row of the same request: its groups are the same cells
#pragma unroll
    for (int e = RT - 1; e >= 0; --e)
        if (here && e < r8 && word_at(a.req, tile * RT + e, a.req8) == line) who = e;
    if (mine == 0) S.line[r8] = line;
    if (t == 0) S.n = S.lost = 0;
    constexpr int TOGETHER = (513 + PER_ROW - 1) / PER_ROW;                                     // fours a thread loads before it uses the first: 2051 picks are 513
    int cell[TOGETHER][4];
#pragma unroll
    for (int u = 0; u < TOGETHER; ++u)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int c = 4 * (mine + u * PER_ROW) + e;
            cell[u][e] = here && c < a.cap ? picks[c] : -1;
        }
    for (int i = t; i < places; i += THREADS) {
        key[i] = NOBODY;
        wants[i] = 0u;
    }
    __syncthreads();
    int lost = 0;
    for (int c0 = 0; c0 < a.cap; c0 += 4 * TOGETHER * PER_ROW) {
        if (c0 > 0) {
#pragma unroll
            for (int u = 0; u < TOGETHER; ++u)
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int c = c0 + 4 * (mine + u * PER_ROW) + e;
                    cell[u][e] = here && c < a.cap ? picks[c] : -1;
                }
        }
#pragma unroll
        for (int u = 0; u < TOGETHER; ++u) {
            int* const at = cell[u];
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                if (at[e] < 0 || at[e] >= len) continue;
                const int g = at[e] >> 2;
                uint32_t want = 0u;                                                             // the four's cells of this group at once
#pragma unroll
                for (int f = e; f < 4; ++f)
                    if (at[f] >= 0 && at[f] < len && (at[f] >> 2) == g) {
                        want |= 1u << (8 * (at[f] & 3) + r8);
                        at[f] = -1;
                    }
                const uint32_t name = (uint32_t) g | ((uint32_t) who << 28);
                const unsigned long long x = (unsigned long long) (name * 2654435769u) * (unsigned) parts;
                if ((int) (x >> 32) != part) continue;
                uint32_t h = (uint32_t) x >> (32 - a.bits);
                int tries = 0;
                for (; tries < places; ++tries) {
                    uint32_t there = key[h];
                    if (there == NOBODY) there = atomicCAS(&key[h], NOBODY, name);
                    if (there == NOBODY || there == name) break;
                    h = (h + 1) & (uint32_t) (places - 1);
                }
                if (tries < places) atomicOr(&wants[h], want);
                else ++lost;                                                                    // cannot be with lists of whole groups (the launcher's table is twice their most); counted if it is
            }
        }
    }
    if (lost > 0) atomicAdd(&S.lost, lost);
    __syncthreads();
    for (int i = t; i < places; i += THREADS)
        if (key[i] != NOBODY) list[atomicAdd(&S.n, 1)] = Group{(int32_t) key[i], wants[i]};
    __syncthreads();
    const int n = S.n, stages = (n + GROUPS - 1) / GROUPS;
    for (int i = t; i < stages * GROUPS; i += THREADS) {                                        // more than one round only where rows share little and the parts are few
        Group& g = list[i];
        if (i >= n) { g = Group{-1, 0u}; continue; }
        const uint32_t name = (uint32_t) g.base;
        const long long whose = S.line[name >> 28];
        const int first = a.r2t[whose * a.stride + 4 * (long long) (name & 0x0fffffffu)], b = first >> 2;
        const bool inside = first >= 0 && b < a.limit;
        if (!inside && kvh == 0) door_of(a, first, whose, 4 * (int) (name & 0x0fffffffu), g.want);
        const int page = !inside ? -1 : a.page_table != nullptr ? a.page_table[b] : b;
        g.base = page >= 0 ? page * 4 : -1;
    }
    if (t == 0 && S.lost > 0 && kvh == 0) door_of(a, -2, -1, -1, (1u << min(S.lost, 31)) - 1u);

    // ---- its cells
    const auto issue = [&](int s) {
        Stage& D = S.stage[s & 1];
        for (int i = t; i < STAGE * 16 * 2; i += THREADS) {
            const int c = i & 15, at = (i >> 4) % STAGE, half = (i >> 4) / STAGE;
            const Group& g = list[s * GROUPS + (at >> 2)];
            const bool ok = g.base >= 0 && ((g.want >> (8 * (at & 3))) & 0xffu) != 0u;
            unsigned char* d = (half ? D.v : D.k) + swz16(at, HD, c);
            if (ok) cp16(d, (half ? a.v : a.k) + (size_t) (g.base + (at & 3)) * a.row_bytes + kvh * HD + c * 16);
            else *reinterpret_cast<uint4*>(d) = make_uint4(0u, 0u, 0u, 0u);
        }
        for (int i = t; i < STAGE * 2; i += THREADS) {
            const int at = i % STAGE, half = i / STAGE;
            const Group& g = list[s * GROUPS + (at >> 2)];
            const bool ok = g.base >= 0 && ((g.want >> (8 * (at & 3))) & 0xffu) != 0u;
            __half* d = (half ? D.vs : D.ks) + at * 4;
            if (ok) cp8(d, (half ? a.v : a.k) + (size_t) (g.base + (at & 3)) * a.row_bytes + KVH * HD + kvh * 8);
            else *reinterpret_cast<uint2*>(d) = make_uint2(0u, 0u);
        }
        cp_commit();
    };
    __syncthreads();                                                                            // every group knows its page
    if (stages > 0) issue(0);

    // the warp's 8 query heads, of one or two rows: a power of two over them keeps the FP16 products in range; in the order of the k steps through shared memory into registers
    const int q0 = warp * 8;
    const auto q_at = [&](int r) { return a.q + ((size_t) (tile * RT + (q0 + r) / G) * KVH * G + kvh * G + (q0 + r) % G) * HD; };
    const auto there = [&](int r) { return tile * RT + (q0 + r) / G < a.n_q; };
    uint32_t qw[8][HD / 64];
    float qm = 0.0f;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const uint32_t* src = reinterpret_cast<const uint32_t*>(q_at(r));
#pragma unroll
        for (int k = 0; k < HD / 64; ++k) qw[r][k] = there(r) ? src[lane + 32 * k] : 0u;
    }
#pragma unroll
    for (int r = 0; r < 8; ++r)
#pragma unroll
        for (int k = 0; k < HD / 64; ++k) qm = fmaxf(qm, fmaxf(fabsf(bf_lo(qw[r][k])), fabsf(bf_hi(qw[r][k]))));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) qm = fmaxf(qm, __shfl_xor_sync(0xffffffffu, qm, o));
    int qe = 0;
    if (qm > 0.0f) frexpf(qm, &qe);
    const float qup = ldexpf(1.0f, 14 - qe), qdown = ldexpf(a.scale_log2, qe - 14);
    unsigned char* const qs = S.q + q0 * QROW;
#pragma unroll
    for (int r = 0; r < 8; ++r)
#pragma unroll
        for (int k = 0; k < HD / 64; ++k) {
            const int e = q_position(2 * lane + 64 * k);
            *reinterpret_cast<uint32_t*>(qs + swz16(r, QROW, e >> 3) + 2 * (e & 7)) = pack_h2(bf_lo(qw[r][k]) * qup, bf_hi(qw[r][k]) * qup);
        }
    __syncwarp();
    uint32_t qf[16][2];
#pragma unroll
    for (int kb = 0; kb < 16; ++kb) ldsm_x2(qf[kb], qs + swz16(lane & 7, QROW, 2 * kb + ((lane >> 3) & 1)));

    float o[8][2][4];                                                                           // [32 dims][even, odd]: the product's rows are dims, its columns query heads
#pragma unroll
    for (int b = 0; b < 8; ++b)
#pragma unroll
        for (int h = 0; h < 2; ++h) o[b][h][0] = o[b][h][1] = o[b][h][2] = o[b][h][3] = 0.0f;
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.0f, 0.0f};                                   // of the query heads 2 lid and 2 lid + 1
    const int row = (q0 + 2 * lid) / G;                                                         // whose they are: both one row's, G is even
    const uint32_t rows_here = (0x01010101u << (q0 / G)) | (0x01010101u << ((q0 + 7) / G));

    for (int s = 0; s < stages; ++s) {
        cp_wait<0>();
        __syncthreads();                                                                        // the stage's cells are in, for every warp
        if (s + 1 < stages) issue(s + 1);
        const Stage& D = S.stage[s & 1];
        const Group* const G4 = list + s * GROUPS;
#pragma unroll
        for (int n16 = 0; n16 < STAGE / 16; ++n16) {
            const Group* const g4 = G4 + n16 * 4;
            const auto want_of = [&](int c) { return g4[c >> 2].base >= 0 ? g4[c >> 2].want >> (8 * (c & 3)) : 0u; };
            if (((g4[0].want | g4[1].want | g4[2].want | g4[3].want) & rows_here) == 0u) continue;   // (the same for the whole warp)
            const unsigned char* k_s = D.k + n16 * 16 * HD;
            const unsigned char* v_s = D.v + n16 * 16 * HD;
            const __half* ksc = D.ks + n16 * 64;
            const __half* vsc = D.vs + n16 * 64;
            // k.q: 16 cells x 8 query heads, 16 k steps; each 64-dim group's partial is scaled by that group's K scale
            float score[4] = {0.0f, 0.0f, 0.0f, 0.0f};                                          // cell gid with the two heads, cell gid + 8 with them
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    const int kb = g * 4 + kk;
                    uint32_t rk[2], ka[4];
                    ldsm_x2(rk, k_s + swz16(lane & 15, HD, kb));
                    widen_codes(rk[0], ka[0], ka[2]);
                    widen_codes(rk[1], ka[1], ka[3]);
                    mma16816(acc, ka, qf[kb]);
                }
                const float s0 = __half2float(ksc[gid * 4 + g]), s1 = __half2float(ksc[(gid + 8) * 4 + g]);
                score[0] = fmaf(s0, acc[0], score[0]);
                score[1] = fmaf(s0, acc[1], score[1]);
                score[2] = fmaf(s1, acc[2], score[2]);
                score[3] = fmaf(s1, acc[3], score[3]);
            }
            // online softmax over the tile (log2 domain); a cell the head's row did not pick is masked
            const uint32_t w0 = want_of(gid), w1 = want_of(gid + 8);
            const bool c0 = (w0 >> row) & 1u, c1 = (w1 >> row) & 1u;
            score[0] = c0 ? score[0] * qdown : -INFINITY;
            score[1] = c0 ? score[1] * qdown : -INFINITY;
            score[2] = c1 ? score[2] * qdown : -INFINITY;
            score[3] = c1 ? score[3] * qdown : -INFINITY;
            float pr[4], al[2];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                float bm = fmaxf(score[h], score[h + 2]);
#pragma unroll
                for (int x = 4; x <= 16; x <<= 1) bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, x));
                const float nm = fmaxf(m[h], bm), z = nm == -INFINITY ? 0.0f : nm;
                al[h] = m[h] == -INFINITY ? 0.0f : ex2(m[h] - nm);
                m[h] = nm;
                pr[h] = ex2(score[h] - z);
                pr[h + 2] = ex2(score[h + 2] - z);
                l[h] = fmaf(l[h], al[h], pr[h] + pr[h + 2]);
            }
            if (!__all_sync(0xffffffffu, al[0] == 1.0f && al[1] == 1.0f)) {
#pragma unroll
                for (int b = 0; b < 8; ++b)
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        o[b][e][0] *= al[0];
                        o[b][e][1] *= al[1];
                        o[b][e][2] *= al[0];
                        o[b][e][3] *= al[1];
                    }
            }
            // v.p: A = code * V scale in FP16. A tile whose largest scale exceeds 256 decodes with scales divided by 2^shift and p multiplied by 2^shift (exact), keeping every product finite.
            const __half2 pair = *reinterpret_cast<const __half2*>(vsc + 2 * lane);
            float vmax = fmaxf(fabsf(__low2float(pair)), fabsf(__high2float(pair)));
#pragma unroll
            for (int x = 16; x > 0; x >>= 1) vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffffu, vmax, x));
            float up = 1.0f, dn = 1.0f;
            while (vmax * dn > 256.0f && up < 16384.0f) { up *= 2.0f; dn *= 0.5f; }
            // p from the product's layout (cells x heads) into the next one's (a lane: head gid, cells 2 lid, + 1 and + 8, + 9): a lane holds both heads of a cell pair's half
            uint32_t pf[2];
            const uint32_t pk[2] = {pack_h2(pr[0] * up, pr[1] * up), pack_h2(pr[2] * up, pr[3] * up)};
            const int from = lid * 8 + (gid >> 1);
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const uint32_t lo = __shfl_sync(0xffffffffu, pk[j], from), hi = __shfl_sync(0xffffffffu, pk[j], from + 4);
                pf[j] = __byte_perm(lo, hi, (gid & 1) ? 0x7632u : 0x5410u);
            }
            const __half2 down = __floats2half2_rn(dn, dn);
            const int key = 2 * lid, v_row = (lane & 7) + (((lane >> 3) & 1) << 3), v_mat2 = lane >> 4;
#pragma unroll
            for (int db = 0; db < 16; db += 2) {
                uint32_t r[4], even[4], odd[4];
                ldsm_x4_t(r, v_s + swz16(v_row, HD, db + v_mat2));                              // chunk db: cells 0 .. 7, 8 .. 15; chunk db + 1: the same
                const int g = db >> 2;                                                          // the 64 dims both chunks lie in
                const __half2 s01 = __hmul2(__halves2half2(vsc[key * 4 + g], vsc[(key + 1) * 4 + g]), down);
                const __half2 s89 = __hmul2(__halves2half2(vsc[(key + 8) * 4 + g], vsc[(key + 9) * 4 + g]), down);
                decode_v_pair(r[0], s01, even[0], odd[0]);
                decode_v_pair(r[2], s01, even[1], odd[1]);
                decode_v_pair(r[1], s89, even[2], odd[2]);
                decode_v_pair(r[3], s89, even[3], odd[3]);
                mma16816(o[db >> 1][0], even, pf);
                mma16816(o[db >> 1][1], odd, pf);
            }
        }
        __syncthreads();                                                                        // the stage's place is free for the one after the next
    }
    cp_wait<0>();

#pragma unroll
    for (int h = 0; h < 2; ++h) {
#pragma unroll
        for (int x = 4; x <= 16; x <<= 1) l[h] += __shfl_xor_sync(0xffffffffu, l[h], x);
        const int qr = q0 + 2 * lid + h, qi = tile * RT + qr / G;
        if (qi < a.n_q) {
            const size_t slab = ((size_t) part * a.n_q + qi) * KVH * G + kvh * G + qr % G;
            const float inv = l[h] > 0.0f ? 1.0f / l[h] : 0.0f;
            if (gid == 0) a.lse[slab] = l[h] > 0.0f ? (m[h] + log2f(l[h])) : -INFINITY;
            // a product's rows gid and gid + 8 are the dims 2 gid (even) and 2 gid + 1 (odd) of the chunks db and db + 1
#pragma unroll
            for (int b = 0; b < 8; ++b)
#pragma unroll
                for (int c = 0; c < 2; ++c)
                    *reinterpret_cast<float2*>(a.part + slab * HD + 16 * (2 * b + c) + 2 * gid) = make_float2(o[b][0][h + 2 * c] * inv, o[b][1][h + 2 * c] * inv);
        }
    }
}

// ------------------------------------------------------------------------------------------------------------------------------------------ a row's parts together
struct Merge {
    const float* part;                     // [parts, pairs, HD]; pairs: rows x query heads
    const float* lse;                      // [parts, pairs]
    uint16_t* out;                         // [pairs, HD] BF16
    int32_t pairs, parts;
};
constexpr int MERGE_WARPS = 8, AT_ONCE = 12;      // a warp a pair; parts it has in flight

// sum over the parts of 2^lse times the part's mean, over the sum of the 2^lse (as verify_direct._verify_merge); a pair nothing is attended for gives zero
__global__ void __launch_bounds__(MERGE_WARPS * 32) union_merge_kernel(Merge a) {
    const int lane = threadIdx.x & 31, pair = blockIdx.x * MERGE_WARPS + (threadIdx.x >> 5);
    if (pair >= a.pairs) return;
    float mine[4], top = -INFINITY;                                                             // the parts lane, lane + 32, ..
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        mine[e] = lane + 32 * e < a.parts ? a.lse[(size_t) (lane + 32 * e) * a.pairs + pair] : -INFINITY;
        top = fmaxf(top, mine[e]);
    }
#pragma unroll
    for (int x = 16; x > 0; x >>= 1) top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, x));
    float total = 0.0f;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        mine[e] = mine[e] == -INFINITY ? 0.0f : ex2(mine[e] - top);
        total += mine[e];
    }
#pragma unroll
    for (int x = 16; x > 0; x >>= 1) total += __shfl_xor_sync(0xffffffffu, total, x);
    float sum[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int p0 = 0; p0 < a.parts; p0 += AT_ONCE) {
        float4 x[AT_ONCE][2];
#pragma unroll
        for (int e = 0; e < AT_ONCE; ++e) {
            const float4* at = reinterpret_cast<const float4*>(a.part + ((size_t) (p0 + e) * a.pairs + pair) * HD + 8 * lane);
            const bool there = p0 + e < a.parts;
            x[e][0] = there ? at[0] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            x[e][1] = there ? at[1] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
#pragma unroll
        for (int e = 0; e < AT_ONCE; ++e) {
            const int p = p0 + e, k = p >> 5;
            const float have = k == 0 ? mine[0] : k == 1 ? mine[1] : k == 2 ? mine[2] : mine[3];
            const float w = __shfl_sync(0xffffffffu, have, p & 31);
            if (p < a.parts) {
                sum[0] = fmaf(w, x[e][0].x, sum[0]); sum[1] = fmaf(w, x[e][0].y, sum[1]); sum[2] = fmaf(w, x[e][0].z, sum[2]); sum[3] = fmaf(w, x[e][0].w, sum[3]);
                sum[4] = fmaf(w, x[e][1].x, sum[4]); sum[5] = fmaf(w, x[e][1].y, sum[5]); sum[6] = fmaf(w, x[e][1].z, sum[6]); sum[7] = fmaf(w, x[e][1].w, sum[7]);
            }
        }
    }
    const float inv = total > 0.0f ? 1.0f / total : 0.0f;
    uint32_t w[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) w[e] = bf_bits(sum[2 * e] * inv) | (bf_bits(sum[2 * e + 1] * inv) << 16);
    *reinterpret_cast<uint4*>(a.out + (size_t) pair * HD + 8 * lane) = make_uint4(w[0], w[1], w[2], w[3]);
}

}  // namespace qsaunion

#ifndef FLLIPER_KERNEL_CPU_SIM
// ======================================== OURS (flliper): the tvm-ffi launchers ========================================
namespace {

template <typename T>
T* qun_at(tvm::ffi::TensorView t) {
  return reinterpret_cast<T*>(static_cast<char*>(t.data_ptr()) + t.byte_offset());
}
void qun_check(tvm::ffi::TensorView t, const char* what, int code, int bits, int64_t elements, int align) {
  using namespace host;
  RuntimeCheck(t.device().device_type == kDLCUDA && t.dtype().code == code && t.dtype().bits == bits, what, ": a CUDA tensor of the kernel's dtype");
  int64_t n = 1;
  for (int i = 0; i < t.ndim(); ++i) n *= t.size(i);
  RuntimeCheck(t.is_contiguous() && (elements < 0 || n >= elements), what, ": contiguous, of the call's shape");
  RuntimeCheck(reinterpret_cast<uintptr_t>(qun_at<char>(t)) % align == 0, what, ": off its grid");
}
template <class Kernel>
void qun_smem(Kernel* k, size_t bytes) {   // the shared-memory opt-in, once a kernel and card
  static bool done[64] = {};
  int dev = 0, most = 0;
  cudaGetDevice(&dev);
  if (dev >= 0 && dev < 64 && done[dev]) return;
  host::RuntimeDeviceCheck(cudaDeviceGetAttribute(&most, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
  host::RuntimeCheck((int64_t) bytes <= most, "a block's shared memory: ", (int64_t) bytes, " bytes, this card gives ", most);
  host::RuntimeDeviceCheck(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) bytes));
  if (dev >= 0 && dev < 64) done[dev] = true;
}

/// q [n_q, KVH G, 256] BF16 over k_pool, v_pool (uint8 cells of ``row_bytes``): picks [n_q, cap] int32 positions of request req[q], counted below len[q], looked up in r2t [lines, positions]; page_table
/// int32 when ``paged``: group of the pool -> page of these pools; limit: groups of the pool; door int64 [8] when ``counting``: oob_door's words. part [parts, n_q, KVH G, 256] FP32 and
/// lse [parts, n_q, KVH G] are the call's scratch; out as q.
void qsa_union_attend(tvm::ffi::TensorView q, tvm::ffi::TensorView k_pool, tvm::ffi::TensorView v_pool, int64_t row_bytes, tvm::ffi::TensorView picks, tvm::ffi::TensorView len, tvm::ffi::TensorView req,
                      tvm::ffi::TensorView r2t, tvm::ffi::TensorView page_table, bool paged, int64_t limit, tvm::ffi::TensorView door, bool counting, double scale, int64_t parts,
                      tvm::ffi::TensorView part, tvm::ffi::TensorView lse, tvm::ffi::TensorView out) {
  using namespace host;
  namespace qu = qsaunion;
  RuntimeCheck(q.ndim() == 3 && q.size(1) == qu::KVH * qu::G && q.size(2) == qu::HD && picks.ndim() == 2 && r2t.ndim() == 2, "q [rows, heads, 256], picks [rows, positions], r2t [lines, positions]");
  const int64_t n = q.size(0), cap = picks.size(1), tiles = (n + qu::RT - 1) / qu::RT, pairs = n * qu::KVH * qu::G;
  if (n <= 0) return;
  RuntimeCheck(parts >= 1 && parts <= 128 && tiles <= 65535, "up to 128 parts");
  RuntimeCheck(row_bytes % 16 == 0 && row_bytes >= qu::KVH * (qu::HD + 8), "packed cells on the 16-byte grid");
  RuntimeCheck((len.dtype().bits == 32 || len.dtype().bits == 64) && (req.dtype().bits == 32 || req.dtype().bits == 64), "int lengths and lines");
  RuntimeCheck(r2t.size(1) < (int64_t) 1 << 30, "a group's name keeps the tile's row in its top four bits");
  qun_check(q, "q", kDLBfloat, 16, pairs * qu::HD, 16);
  qun_check(k_pool, "k_pool", kDLUInt, 8, -1, 16);
  qun_check(v_pool, "v_pool", kDLUInt, 8, -1, 16);
  qun_check(picks, "picks", kDLInt, 32, n * cap, 4);
  qun_check(len, "len", kDLInt, len.dtype().bits, n, 4);
  qun_check(req, "req", kDLInt, req.dtype().bits, n, 4);
  qun_check(r2t, "r2t", kDLInt, 32, -1, 4);
  if (paged) qun_check(page_table, "page_table", kDLInt, 32, limit, 4);
  if (counting) qun_check(door, "door", kDLInt, 64, 8, 8);
  qun_check(part, "part", kDLFloat, 32, parts * pairs * qu::HD, 16);
  qun_check(lse, "lse", kDLFloat, 32, parts * pairs, 4);
  qun_check(out, "out", kDLBfloat, 16, pairs * qu::HD, 16);
  RuntimeCheck(parts >= qu::least_parts(cap), "a part's groups fit the table whatever the rows pick: at least ", qu::least_parts(cap), " parts, not ", parts);
  qu::Attend a = {};
  a.q = qun_at<const uint16_t>(q);
  a.k = qun_at<const unsigned char>(k_pool);
  a.v = qun_at<const unsigned char>(v_pool);
  a.picks = qun_at<const int32_t>(picks);
  a.len = qun_at<const char>(len);
  a.req = qun_at<const char>(req);
  a.r2t = qun_at<const int32_t>(r2t);
  a.page_table = paged ? qun_at<const int32_t>(page_table) : nullptr;
  a.door = counting ? qun_at<long long>(door) : nullptr;
  a.part = qun_at<float>(part);
  a.lse = qun_at<float>(lse);
  a.stride = r2t.size(1);
  a.n_q = (int) n;
  a.cap = (int) cap;
  a.row_bytes = (int) row_bytes;
  a.limit = (int) limit;
  a.len8 = len.dtype().bits == 64;
  a.req8 = req.dtype().bits == 64;
  a.bits = qu::BITS;
  a.scale_log2 = (float) (scale * 1.4426950408889634);
  const cudaStream_t st = LaunchKernel::resolve_device(q.device());
  qun_smem(qu::union_attend_kernel, qu::room_bytes(qu::BITS));
  qu::union_attend_kernel<<<dim3((unsigned) parts, qu::KVH, (unsigned) tiles), qu::THREADS, qu::room_bytes(qu::BITS), st>>>(a);
  RuntimeDeviceCheck(cudaGetLastError());
  const qu::Merge m = {a.part, a.lse, qun_at<uint16_t>(out), (int) pairs, (int) parts};
  qu::union_merge_kernel<<<(unsigned) ((pairs + qu::MERGE_WARPS - 1) / qu::MERGE_WARPS), qu::MERGE_WARPS * 32, 0, st>>>(m);
  RuntimeDeviceCheck(cudaGetLastError());
}

}  // namespace
#endif  // FLLIPER_KERNEL_CPU_SIM
