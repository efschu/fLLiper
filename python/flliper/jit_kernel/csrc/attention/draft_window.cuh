// jit_kernel/csrc/attention/draft_window.cuh -- v100-1224 (FORMHP-DRAFT-WINDOW): the DFlash draft's attention, a session's eight draft rows over the last 2048 positions and over each other.
//
// WHY. The draft's K/V cells are int8 with an FP16 scale per 64 values, the cell the target has (srt/formhp_kvint8.py), and nothing in this tree could read them for the draft: FlashInfer's batch prefill,
// which served it so far, knows no scale; the target's int8 kernels are causal and read picked blocks, here eight rows see each other both ways and a dense window behind a page table.
// And it was slow: of the 180 to 207 us a layer of the Qwen's draft takes (FORMHP-DRAFTCLOCK, start 15d, one session) its attention was 53 to 56, five layers a round, 118 to 144 at eight sessions, for
// 4.3 MB a session, which the card reads in 3 us. The rest were two scatter launches that put the eight rows' own K and V into the pool, and a kernel planned for prompts.
//
// `draft_window_kernel`, one launch: a block a (session, pair of K/V heads, part of the window). All eight rows see the same cells, so a cell is loaded and widened to FP16 once, in shared memory, and
// every warp takes 8 of the 64 query heads against it. The eight rows' own K and V come as BF16 from the tensors the layer has just made: nobody reads them again, so they never go into the pool. A
// part leaves its mean and its sum; the LAST block of a (session, pair) to get there puts the parts together, so there is no second launch.
//
// TAKEN OVER, adapted:
//   * the scheme -- the draft's window over tiles of query rows, cells decoded to FP16 once for every tile, an online softmax, splits of the window with {max, sum, mean} put together afterwards -- from
//     Basalt v0.10.0, src/kernels/cuda/gqa_decode_mma.cuh and gqa_attn.cu (gqa_window_attn_segs, its DFlash 2 drafter's attention), Copyright (c) 2026 Jesus Gulfo, MIT. Theirs reads a ring of its own per
//     session and has a second kernel for the parts; here the cells lie in a paged pool behind a table, and the last block does it.
//   * the cell -- int8 codes and an FP16 scale per 64 values -- from the same project (kv_q8), as srt/formhp_kvint8.py has it.
//   * the arithmetic of a 16-cell tile from this tree's qsa_union.cuh / qsa_prompt_rows.cuh, which have it from Basalt's prompt_attn_warp_kernel (MIT) and Infernix (Apache License 2.0); the notices
//     stand in qsa_union.cuh.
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

#ifndef DWN_G       // query heads a K/V head, K/V heads: from the draft's configuration (jit_kernel/draft_window.py)
#define DWN_G 4
#endif
#ifndef DWN_KV
#define DWN_KV 8
#endif

namespace draftwin {

constexpr int HD = 128;                    // head_dim
constexpr int G = DWN_G, KVH = DWN_KV;
constexpr int RT = 8;                      // a session's draft rows
constexpr int QR = RT * G;                 // their query heads of one K/V head
constexpr int HB = 2;                      // K/V heads a block
constexpr int WH = QR / 8;                 // warps a K/V head
constexpr int NWARP = HB * WH, THREADS = NWARP * 32, QB = HB * QR;
constexpr int CODES = KVH * HD;            // a cell in the pool, K and V each: all heads' codes, then their FP16 scales, one per 64 codes (srt/formhp_kvint8.py, geometry)
constexpr size_t CELL = CODES + CODES / 64 * 2;
constexpr int STAGE = 64;                  // cells in shared memory at a time
constexpr int ROWB = HD * 2;               // a cell's values of one K/V head, FP16
constexpr int CH = HD / 16, ITEMS = STAGE * HB * 2 * CH, MINE = (ITEMS + THREADS - 1) / THREADS;      // loads of 16 codes
constexpr int OWN_ITEMS = 16 * HB * 2 * (HD / 8), OWN_MINE = (OWN_ITEMS + THREADS - 1) / THREADS;
constexpr int MOST_PARTS = 32;
static_assert(CELL % 16 == 0, "a row of the pool starts where 16 bytes can be loaded");
static_assert(G % 2 == 0 && QR % 8 == 0 && KVH % HB == 0 && THREADS <= 1024 && OWN_MINE <= MINE, "a warp takes 8 query heads, a lane two of one row");

struct Args {
    const uint16_t* q;                     // [sessions RT, KVH G, HD] BF16, turned to their positions
    const uint16_t* k_own;                 // [sessions RT, KVH, HD] BF16: the draft rows' own keys, turned; k_row / v_row values from one row to the next (V is a slice of the projections' output)
    const uint16_t* v_own;
    const unsigned char* k;                // the pool's cells [slots, CELL]
    const unsigned char* v;
    const int32_t* r2t;                    // [lines, stride]: a line's window -> the pool's slots
    const void* line;                      // [sessions]
    const void* len;                       // [sessions]: context cells, up to ``width``
    uint32_t* part;                        // [sessions, KVH / HB, parts, QB, HD / 2]: a word = the FP16 dims (16 b + g, 16 b + g + 8)
    float* lse;                            // [sessions, KVH / HB, parts, QB]: log2 of the part's sum
    int32_t* count;                        // [sessions, KVH / HB]: parts that are through; 0 between two launches
    uint16_t* out;                         // [sessions RT, KVH G, HD] BF16
    int64_t stride;
    int32_t width, slots, window_left, causal, line8, len8, k_row, v_row;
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
__device__ __forceinline__ void ldsm_x4_t(uint32_t* r, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(smem_addr(p)));
}
__device__ __forceinline__ float ex2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
}
// what another block of this launch has written: from the L2, never from this block's own cache
__device__ __forceinline__ uint2 far2(const uint32_t* p) {
    uint2 r;
    asm volatile("ld.global.cg.v2.b32 {%0,%1}, [%2];\n" : "=r"(r.x), "=r"(r.y) : "l"(p));
    return r;
}
__device__ __forceinline__ float4 far4(const float* p) {
    float4 r;
    asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];\n" : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w) : "l"(p));
    return r;
}
__device__ __forceinline__ int arrive(int32_t* p) { return atomicAdd(p, 1); }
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
__device__ __forceinline__ int swz16(int row, int chunk) { return row * ROWB + ((chunk ^ (row & 7)) << 4); }
__device__ __forceinline__ long long word_at(const void* p, int i, int wide) {
    return wide ? reinterpret_cast<const long long*>(p)[i] : (long long) reinterpret_cast<const int32_t*>(p)[i];
}
// Two int8 codes (bytes 0 and 2, the others zero) times their scale, FP16. 0x64 above a byte is 1024 + the byte, and a code with its sign bit turned is the byte code + 128: both exact.
__device__ __forceinline__ uint32_t widen_code(uint32_t two, __half2 scale) {
    return word_of(__hmul2(__hsub2(half_of((two ^ 0x00800080u) | 0x64006400u), half_of(0x64806480u)), scale));
}
__device__ __forceinline__ uint4 fp16_of_codes(uint32_t a, uint32_t b, __half2 scale) {
    return make_uint4(widen_code(__byte_perm(a, 0u, 0x4140), scale), widen_code(__byte_perm(a, 0u, 0x4342), scale), widen_code(__byte_perm(b, 0u, 0x4140), scale), widen_code(__byte_perm(b, 0u, 0x4342), scale));
}
__device__ __forceinline__ uint4 fp16_of_bf16(uint4 w) {
    return make_uint4(pack_h2(bf_lo(w.x), bf_hi(w.x)), pack_h2(bf_lo(w.y), bf_hi(w.y)), pack_h2(bf_lo(w.z), bf_hi(w.z)), pack_h2(bf_lo(w.w), bf_hi(w.w)));
}

struct Room {                              // behind it: the slots of the part's cells
    alignas(16) unsigned char kv[2][HB][STAGE * ROWB];
    int last, rest[3];
};
constexpr int most_tiles(int width, int parts) { return (width + 15) / 16 / parts + 2; }
constexpr size_t room_bytes(int width, int parts) { return sizeof(Room) + (size_t) 64 * most_tiles(width, parts); }

__global__ void __launch_bounds__(THREADS, 1) draft_window_kernel(Args a) {
#ifdef CUDA_SIM_SMEM
    CUDA_SIM_SMEM(smem);
#else
    extern __shared__ __align__(16) unsigned char smem[];
#endif
    Room& S = *reinterpret_cast<Room*>(smem);
    int32_t* const slot = reinterpret_cast<int32_t*>(smem + sizeof(Room));
    const int part = blockIdx.x, pair = blockIdx.y, sess = blockIdx.z, parts = gridDim.x;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, gid = lane >> 2, lid = lane & 3;
    const int hb = warp / WH, kvh = pair * HB + hb, q0 = (warp % WH) * 8;                       // the warp's K/V head and the first of its 8 query heads there

    // the window's cells in tiles of 16, the draft rows' own as the last tile; a part takes its share of the tiles
    const long long line = word_at(a.line, sess, a.line8), said = word_at(a.len, sess, a.len8);
    const int n = said < 0 ? 0 : said > a.width ? a.width : (int) said, ctx = (n + 15) >> 4;
    const int lo = part * (ctx + 1) / parts, hi = (part + 1) * (ctx + 1) / parts;
    const bool own = hi == ctx + 1 && hi > lo;
    const int cells = (hi - lo - (own ? 1 : 0)) * 16, stages = (cells + STAGE - 1) / STAGE, all = stages + (own ? 1 : 0);

    // the 8 query heads, straight into the product's layout; a power of two over them keeps the FP16 products in range
    uint32_t qf[HD / 16][2];
    {
        const uint16_t* const src = a.q + ((size_t) (sess * RT + (q0 + gid) / G) * KVH * G + kvh * G + (q0 + gid) % G) * HD + 2 * lid;
#pragma unroll
        for (int kb = 0; kb < HD / 16; ++kb) {
            qf[kb][0] = *reinterpret_cast<const uint32_t*>(src + 16 * kb);
            qf[kb][1] = *reinterpret_cast<const uint32_t*>(src + 16 * kb + 8);
        }
    }
    for (int i = t; i < cells; i += THREADS) {
        const int c = lo * 16 + i, at = c < n ? a.r2t[line * a.stride + c] : -1;
        slot[i] = at > 0 && at < a.slots ? at : -1;                                             // slot 0 is nobody's cell: a position the draft has no K/V for is not attended to
    }
    float qm = 0.0f;
#pragma unroll
    for (int kb = 0; kb < HD / 16; ++kb)
#pragma unroll
        for (int e = 0; e < 2; ++e) qm = fmaxf(qm, fmaxf(fabsf(bf_lo(qf[kb][e])), fabsf(bf_hi(qf[kb][e]))));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) qm = fmaxf(qm, __shfl_xor_sync(0xffffffffu, qm, o));
    int qe = 0;
    if (qm > 0.0f) frexpf(qm, &qe);
    const float qup = ldexpf(1.0f, 14 - qe), qdown = ldexpf(a.scale_log2, qe - 14);
#pragma unroll
    for (int kb = 0; kb < HD / 16; ++kb)
#pragma unroll
        for (int e = 0; e < 2; ++e) qf[kb][e] = pack_h2(bf_lo(qf[kb][e]) * qup, bf_hi(qf[kb][e]) * qup);
    __syncthreads();                                                                            // every slot is there

    // a stage: loaded into registers while the one before is worked on, widened into shared memory when that is done
    uint4 raw[MINE];
    uint32_t scale[MINE];                                                                       // twice in the word
    const auto fetch = [&](int s) {
        if (s < stages) {
#pragma unroll
            for (int u = 0; u < MINE; ++u) {
                const int i = t + u * THREADS, c = i % CH, at = s * STAGE + i / CH % STAGE, h = i / (CH * STAGE) % HB, half = i / (CH * STAGE * HB);
                const int from = at < cells ? slot[at] : -1, head = pair * HB + h;
                const unsigned char* const cell = (half ? a.v : a.k) + (size_t) (from < 0 ? 0 : from) * CELL;
                raw[u] = from < 0 ? make_uint4(0u, 0u, 0u, 0u) : __ldg(reinterpret_cast<const uint4*>(cell + head * HD + 16 * c));
                scale[u] = from < 0 ? 0u : __ldg(reinterpret_cast<const uint16_t*>(cell + CODES) + head * (HD / 64) + c / 4) * 0x10001u;
            }
        } else {                                                                                // the draft rows' own, and as many empty places: what is weighed with zero must be a number
#pragma unroll
            for (int u = 0; u < OWN_MINE; ++u) {
                const int i = t + u * THREADS, c = i % (HD / 8), at = i / (HD / 8) % 16, h = i / (HD * 2) % HB, half = i / (HD * 2 * HB);
                raw[u] = at >= RT ? make_uint4(0u, 0u, 0u, 0u)
                                  : __ldg(reinterpret_cast<const uint4*>((half ? a.v_own : a.k_own) + (size_t) (sess * RT + at) * (half ? a.v_row : a.k_row) + (pair * HB + h) * HD + 8 * c));
            }
        }
    };
    const auto put = [&](int s) {
        if (s < stages) {
#pragma unroll
            for (int u = 0; u < MINE; ++u) {
                const int i = t + u * THREADS, c = i % CH, at = i / CH % STAGE, h = i / (CH * STAGE) % HB, half = i / (CH * STAGE * HB);
                unsigned char* const d = S.kv[half][h];
                *reinterpret_cast<uint4*>(d + swz16(at, 2 * c)) = fp16_of_codes(raw[u].x, raw[u].y, half_of(scale[u]));
                *reinterpret_cast<uint4*>(d + swz16(at, 2 * c + 1)) = fp16_of_codes(raw[u].z, raw[u].w, half_of(scale[u]));
            }
        } else {
#pragma unroll
            for (int u = 0; u < OWN_MINE; ++u) {
                const int i = t + u * THREADS, c = i % (HD / 8), at = i / (HD / 8) % 16, h = i / (HD * 2) % HB, half = i / (HD * 2 * HB);
                *reinterpret_cast<uint4*>(S.kv[half][h] + swz16(at, c)) = fp16_of_bf16(raw[u]);
            }
        }
    };

    float o[HD / 16][4];                                                                        // the product's rows are dims, its columns query heads
#pragma unroll
    for (int b = 0; b < HD / 16; ++b) o[b][0] = o[b][1] = o[b][2] = o[b][3] = 0.0f;
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.0f, 0.0f};                                   // of the query heads 2 lid and 2 lid + 1
    const int row = (q0 + 2 * lid) / G, first = n + row - a.window_left;                        // whose they are (both one row's), and the first position in that row's reach
    if (all > 0) fetch(0);
    for (int s = 0; s < all; ++s) {
        if (s > 0) __syncthreads();                                                             // every warp is through with the stage before
        put(s);
        if (s + 1 < all) fetch(s + 1);
        __syncthreads();
        const int tiles = s < stages ? min(STAGE / 16, (cells - s * STAGE) / 16) : 1;
        for (int j = 0; j < tiles; ++j) {
            const unsigned char* const k_s = S.kv[0][hb] + j * 16 * ROWB;
            const unsigned char* const v_s = S.kv[1][hb] + j * 16 * ROWB;
            float score[4] = {0.0f, 0.0f, 0.0f, 0.0f};                                          // cell gid with the two heads, cell gid + 8 with them
#pragma unroll
            for (int kb = 0; kb < HD / 16; ++kb) {
                uint32_t ka[4];
                ldsm_x4(ka, k_s + swz16(lane & 15, 2 * kb + (lane >> 4)));
                mma16816(score, ka, qf[kb]);
            }
            // online softmax over the tile (log2 domain)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int c = gid + 8 * e, at = s * STAGE + j * 16 + c;
                const bool seen = s < stages ? slot[at] >= 0 && lo * 16 + at >= first : c < RT && (!a.causal || c <= row);
                score[2 * e] = seen ? score[2 * e] * qdown : -INFINITY;
                score[2 * e + 1] = seen ? score[2 * e + 1] * qdown : -INFINITY;
            }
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
                for (int b = 0; b < HD / 16; ++b) {
                    o[b][0] *= al[0];
                    o[b][1] *= al[1];
                    o[b][2] *= al[0];
                    o[b][3] *= al[1];
                }
            }
            // p from the product's layout (cells x heads) into the next one's (a lane: head gid, cells 2 lid, + 1 and + 8, + 9)
            uint32_t pf[2];
            const uint32_t pk[2] = {pack_h2(pr[0], pr[1]), pack_h2(pr[2], pr[3])};
            const int from = lid * 8 + (gid >> 1);
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const uint32_t x = __shfl_sync(0xffffffffu, pk[e], from), y = __shfl_sync(0xffffffffu, pk[e], from + 4);
                pf[e] = __byte_perm(x, y, (gid & 1) ? 0x7632u : 0x5410u);
            }
#pragma unroll
            for (int b = 0; b < HD / 16; ++b) {
                uint32_t va[4];
                ldsm_x4_t(va, v_s + swz16((lane & 7) + ((lane >> 4) << 3), 2 * b + ((lane >> 3) & 1)));
                mma16816(o[b], va, pf);
            }
        }
    }

    // the part's means and sums; then the last block here puts all of them together
    const size_t group = (size_t) sess * (KVH / HB) + pair, slab = (group * parts + part) * QB;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
#pragma unroll
        for (int x = 4; x <= 16; x <<= 1) l[h] += __shfl_xor_sync(0xffffffffu, l[h], x);
        const size_t mine = slab + warp * 8 + 2 * lid + h;
        const float inv = l[h] > 0.0f ? 1.0f / l[h] : 0.0f;
        if (gid == 0) a.lse[mine] = l[h] > 0.0f ? m[h] + log2f(l[h]) : -INFINITY;
#pragma unroll
        for (int b = 0; b < HD / 16; ++b) a.part[mine * (HD / 2) + 8 * b + gid] = pack_h2(o[b][h] * inv, o[b][h + 2] * inv);
    }
    __threadfence();
    __syncthreads();                                                                            // the whole block has written before it is counted
    if (t == 0) {
        const bool last = arrive(a.count + group) == parts - 1;
        if (last) a.count[group] = 0;
        S.last = last ? 1 : 0;
    }
    __syncthreads();
    if (S.last == 0) return;
    __threadfence();

    float top[8], sum[8], y[8][4];                                                              // of the warp's 8 query heads; a lane takes two words of each: four dims
#pragma unroll
    for (int r = 0; r < 8; ++r) top[r] = -INFINITY, sum[r] = y[r][0] = y[r][1] = y[r][2] = y[r][3] = 0.0f;
    const size_t base = group * parts * QB + warp * 8;
    for (int p = 0; p < parts; ++p) {
        const float4 x = far4(a.lse + base + p * QB), z = far4(a.lse + base + p * QB + 4);
        top[0] = fmaxf(top[0], x.x); top[1] = fmaxf(top[1], x.y); top[2] = fmaxf(top[2], x.z); top[3] = fmaxf(top[3], x.w);
        top[4] = fmaxf(top[4], z.x); top[5] = fmaxf(top[5], z.y); top[6] = fmaxf(top[6], z.z); top[7] = fmaxf(top[7], z.w);
    }
    constexpr int AT_ONCE = 4;
    for (int p0 = 0; p0 < parts; p0 += AT_ONCE) {
        float4 g[AT_ONCE][2];
        uint2 w[AT_ONCE][8];
#pragma unroll
        for (int e = 0; e < AT_ONCE; ++e) {
            const bool there = p0 + e < parts;
            const size_t at = base + (size_t) (p0 + e) * QB;
#pragma unroll
            for (int z = 0; z < 2; ++z) g[e][z] = there ? far4(a.lse + at + 4 * z) : make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
#pragma unroll
            for (int r = 0; r < 8; ++r) w[e][r] = there ? far2(a.part + (at + r) * (HD / 2) + 2 * lane) : make_uint2(0u, 0u);
        }
#pragma unroll
        for (int e = 0; e < AT_ONCE; ++e)
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const float4& four = g[e][r >> 2];
                const float ls = (r & 3) == 0 ? four.x : (r & 3) == 1 ? four.y : (r & 3) == 2 ? four.z : four.w;
                const float share = ls == -INFINITY ? 0.0f : ex2(ls - top[r]);
                const float2 u = __half22float2(half_of(w[e][r].x)), v = __half22float2(half_of(w[e][r].y));
                sum[r] += share;
                y[r][0] = fmaf(share, u.x, y[r][0]);
                y[r][1] = fmaf(share, u.y, y[r][1]);
                y[r][2] = fmaf(share, v.x, y[r][2]);
                y[r][3] = fmaf(share, v.y, y[r][3]);
            }
    }
    const int d = 16 * (lane >> 2) + 2 * (lane & 3);                                            // the lane's words: dims d and d + 8, then d + 1 and d + 9
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const float inv = sum[r] > 0.0f ? 1.0f / sum[r] : 0.0f;
        uint16_t* const to = a.out + ((size_t) (sess * RT + (q0 + r) / G) * KVH * G + kvh * G + (q0 + r) % G) * HD + d;
        *reinterpret_cast<uint32_t*>(to) = bf_bits(y[r][0] * inv) | (bf_bits(y[r][2] * inv) << 16);
        *reinterpret_cast<uint32_t*>(to + 8) = bf_bits(y[r][1] * inv) | (bf_bits(y[r][3] * inv) << 16);
    }
}

}  // namespace draftwin

#ifndef FLLIPER_KERNEL_CPU_SIM
// ======================================== OURS (flliper): the tvm-ffi launcher ========================================
namespace {

template <typename T>
T* dwn_at(tvm::ffi::TensorView t) {
  return reinterpret_cast<T*>(static_cast<char*>(t.data_ptr()) + t.byte_offset());
}
void dwn_check(tvm::ffi::TensorView t, const char* what, int code, int bits, int64_t elements, int align) {
  using namespace host;
  RuntimeCheck(t.device().device_type == kDLCUDA && (code < 0 || t.dtype().code == code) && t.dtype().bits == bits, what, ": a CUDA tensor of the kernel's dtype");
  int64_t n = 1;
  for (int i = 0; i < t.ndim(); ++i) n *= t.size(i);
  RuntimeCheck(t.is_contiguous() && (elements < 0 || n >= elements), what, ": contiguous, of the call's shape");
  RuntimeCheck(reinterpret_cast<uintptr_t>(dwn_at<char>(t)) % align == 0, what, ": off its grid");
}
void dwn_own(tvm::ffi::TensorView t, const char* what, int64_t rows) {   // a row's heads lie together, the rows as far apart as they like
  using namespace host;
  namespace dw = draftwin;
  RuntimeCheck(t.device().device_type == kDLCUDA && t.dtype().code == kDLBfloat && t.dtype().bits == 16 && t.ndim() == 3 && t.size(0) == rows && t.size(1) == dw::KVH && t.size(2) == dw::HD, what, ": BF16 [rows, K/V heads, 128]");
  RuntimeCheck(t.stride(2) == 1 && t.stride(1) == dw::HD && t.stride(0) % 8 == 0 && t.stride(0) >= dw::KVH * dw::HD && t.stride(0) < (1 << 30), what, ": a row in one piece, 16 bytes to a load");
  RuntimeCheck(reinterpret_cast<uintptr_t>(dwn_at<char>(t)) % 16 == 0, what, ": off its grid");
}
void dwn_smem(size_t bytes) {   // the shared-memory opt-in, once a card and only upwards
  static int have[64] = {};
  int dev = 0, most = 0;
  cudaGetDevice(&dev);
  if (dev >= 0 && dev < 64 && have[dev] >= (int) bytes) return;
  host::RuntimeDeviceCheck(cudaDeviceGetAttribute(&most, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
  host::RuntimeCheck((int64_t) bytes <= most, "a block's shared memory: ", (int64_t) bytes, " bytes, this card gives ", most);
  host::RuntimeDeviceCheck(cudaFuncSetAttribute(draftwin::draft_window_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) bytes));
  if (dev >= 0 && dev < 64) have[dev] = (int) bytes;
}

/// q [sessions 8, KVH G, 128], k_own / v_own [sessions 8, KVH, 128] BF16 over the pool's packed int8 cells k_pool / v_pool [slots, 1, CELL] named by r2t [lines, window]: session s has the first len[s]
/// entries of line[s]; positions further back than window_left are not seen, slot 0 never. part (int32 words), lse (FP32) and count (int32, 0) are the call's scratch; out as q.
void draft_window_attend(tvm::ffi::TensorView q, tvm::ffi::TensorView k_own, tvm::ffi::TensorView v_own, tvm::ffi::TensorView k_pool, tvm::ffi::TensorView v_pool, tvm::ffi::TensorView r2t,
                         tvm::ffi::TensorView line, tvm::ffi::TensorView len, int64_t width, int64_t window_left, bool causal, double scale, int64_t parts, tvm::ffi::TensorView part,
                         tvm::ffi::TensorView lse, tvm::ffi::TensorView count, tvm::ffi::TensorView out) {
  using namespace host;
  namespace dw = draftwin;
  RuntimeCheck(q.ndim() == 3 && q.size(0) % dw::RT == 0 && q.size(1) == dw::KVH * dw::G && q.size(2) == dw::HD && r2t.ndim() == 2 && k_pool.ndim() == 3, "q [sessions x 8, heads, 128], r2t [lines, window]");
  RuntimeCheck(k_pool.size(1) == 1 && k_pool.size(2) == (int64_t) dw::CELL && v_pool.ndim() == 3 && v_pool.size(0) == k_pool.size(0) && v_pool.size(2) == (int64_t) dw::CELL, "the pool's cells [slots, 1, codes and scales]");
  const int64_t rows = q.size(0), sessions = rows / dw::RT, groups = sessions * (dw::KVH / dw::HB), slabs = groups * parts * dw::QB;
  if (sessions <= 0) return;
  RuntimeCheck(parts >= 1 && parts <= dw::MOST_PARTS && sessions <= 65535 && width >= 0 && width <= r2t.size(1), "parts 1 .. 32, a window the table holds");
  RuntimeCheck((len.dtype().bits == 32 || len.dtype().bits == 64) && (line.dtype().bits == 32 || line.dtype().bits == 64), "int lengths and lines");
  dwn_check(q, "q", kDLBfloat, 16, rows * dw::KVH * dw::G * dw::HD, 4);
  dwn_own(k_own, "k_own", rows);
  dwn_own(v_own, "v_own", rows);
  dwn_check(k_pool, "k_pool", kDLUInt, 8, -1, 16);
  dwn_check(v_pool, "v_pool", kDLUInt, 8, -1, 16);
  dwn_check(r2t, "r2t", kDLInt, 32, -1, 4);
  dwn_check(line, "line", kDLInt, line.dtype().bits, sessions, 4);
  dwn_check(len, "len", kDLInt, len.dtype().bits, sessions, 4);
  dwn_check(part, "part", kDLInt, 32, slabs * (dw::HD / 2), 16);
  dwn_check(lse, "lse", kDLFloat, 32, slabs, 16);
  dwn_check(count, "count", kDLInt, 32, groups, 4);
  dwn_check(out, "out", kDLBfloat, 16, rows * dw::KVH * dw::G * dw::HD, 4);
  dw::Args a = {};
  a.q = dwn_at<const uint16_t>(q);
  a.k_own = dwn_at<const uint16_t>(k_own);
  a.v_own = dwn_at<const uint16_t>(v_own);
  a.k_row = (int) k_own.stride(0);
  a.v_row = (int) v_own.stride(0);
  a.k = dwn_at<const unsigned char>(k_pool);
  a.v = dwn_at<const unsigned char>(v_pool);
  a.r2t = dwn_at<const int32_t>(r2t);
  a.line = dwn_at<const char>(line);
  a.len = dwn_at<const char>(len);
  a.part = dwn_at<uint32_t>(part);
  a.lse = dwn_at<float>(lse);
  a.count = dwn_at<int32_t>(count);
  a.out = dwn_at<uint16_t>(out);
  a.stride = r2t.size(1);
  a.width = (int) width;
  a.slots = (int) k_pool.size(0);
  a.window_left = (int) window_left;
  a.causal = causal;
  a.line8 = line.dtype().bits == 64;
  a.len8 = len.dtype().bits == 64;
  a.scale_log2 = (float) (scale * 1.4426950408889634);
  const size_t room = dw::room_bytes((int) width, (int) parts);
  dwn_smem(room);
  const cudaStream_t st = LaunchKernel::resolve_device(q.device());
  dw::draft_window_kernel<<<dim3((unsigned) parts, dw::KVH / dw::HB, (unsigned) sessions), dw::THREADS, room, st>>>(a);
  RuntimeDeviceCheck(cudaGetLastError());
}

}  // namespace
#endif  // FLLIPER_KERNEL_CPU_SIM
