// v100-1223 (FORMHP-WINDOW-ONE): a card's expert pass of a decode window, sum_j weight_j W2 act(W1 x), W4A16, in ONE kernel start. For sm_80 on (3080, 5090), on the arena as MarlinExpertBlock holds
// it: NVFP4 (E2M1 codes, an E4M3 scale for 16 values, a factor a matrix) and MXFP4 (E8M0 for 32), gated SwiGLU or relu(c tanh(x / c))^2, any size the tiles divide.
//
// WHY. A 3080's window of one session took six starts, 55.7 us: align 5.1, first product 27, activation 2, second product 17.5, sum 3.1, tail 1. Its eight experts are 22 MB, 29 us of the card's memory;
// the rest is what a start costs, and each product runs empty before the next one fills the card again. On the 5090 the same chain took 61 us for 19 us of memory.
//
// HOW. One block a multiprocessor stays from the first look at the ids to the last output value.
//   * Every block makes the same plan in its shared memory: which lookups are here, by expert, up to eight rows of one expert a PACK. Nothing is handed from block to block.
//   * The work is a list of items: 128 columns of the first matrix for a pack, all of its first products first; then 128 columns of the second. A block takes the next item from ONE counter, so nobody
//     waits for a block that is not on the card, whatever else runs there: whoever holds a first product computes it without waiting for anything, and a second product waits only for those.
//   * A second product starts as soon as the first ones of ITS pack are stored (a counter a pack). Its codes are on their way before that, so the memory works through the change-over.
//   * The weights are the M side of an m16n8k16: Marlin's packing of 16 columns by 16 values of K for the N side is the same fragment. Eight rows a product instead of sixteen: a decode window asks for
//     an expert with one to eight rows, and a card adds FP32 sums of empty rows as slowly as those of full ones.
//   * The second product adds into the output with atomics; the first pack's items have set it to zero while their first codes were on the way.
// The counters never go back to zero: a call counts from where the last one ended (BASE), a pack's counter is lifted to that before it is counted. The block that takes the last ticket of a call moves BASE.
//
// NUMBERS. A weight is exact in FP16: E2M1 times the E4M3 scale (NVFP4, 2^-7 of the value without the matrix' factor), or E2M1 itself, the power of two multiplied into the FP32 sum of its 32 values. The
// rows come as BF16 and are used as FP16 (exact from 2^-14 up), the activations are stored as FP16, all sums are FP32. Order of the additions: whoever comes first (tolerance, not bit-equality).
//
// TEMPLATES: the V100's one-start pass (srt/layers/moe/formhp_csrc/formhp_v100_one_kernels.cuh, this line); Basalt v0.10.0 (a4cfc94, MIT, Copyright (c) 2026 Jesus Gulfo):
// src/kernels/cuda/expert_tile.cuh, after ingine-batch's batch/moe.cu (Apache-2.0): the weights as the M side, few entries an expert, codes staged and decoded once a tile; expert_tma.cuh: persistent blocks
// that run ahead into the next item. Marlin (IST-DASLab / Neural Magic, Apache-2.0): the packed codes and scales. The reading of the arena is experts_prompt_w4a16.cuh's (qwen line). No line of Basalt
// is copied: its tile reads another layout and converts with instructions the 3080 does not have.
#pragma once

#ifndef FLLIPER_KERNEL_CPU_SIM  // the CPU bench (test/registered/unit/formhp/cuda_block_sim) brings its own device functions and leaves the launcher out
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>
#include <sgl_kernel/utils.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/optional.h>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#endif

#ifndef WEX_K  // the experts: K values a row, I activations, gate | up or one first matrix, E8M0 for 32 values or E4M3 for 16 (experts_window_w4a16.py, from the arena)
#define WEX_K 2560
#define WEX_I 640
#define WEX_GATED 1
#define WEX_E8M0 0
#endif
#ifndef WEX_STAGES  // stages of 128 values of K under way in a block
#define WEX_STAGES 6
#endif
#ifndef WEX_MUTANT  // a planted fault for the tests
#define WEX_MUTANT 0
#endif

namespace wex {

constexpr int K = WEX_K, I = WEX_I;
constexpr bool GATED = WEX_GATED != 0, E8M0 = WEX_E8M0 != 0;
constexpr int KS = 128, COLS = 128, PACK = 8;            // values of K a stage, columns an item, rows a pack
constexpr int WARPS = COLS / 16, THREADS = 32 * WARPS;
constexpr int ROWS = 64, TOPK = 16, PLACES = ROWS * TOPK, SLOTS = 1024;  // the widest call: rows, experts a row, places of the arena
constexpr int N1 = GATED ? 2 * I : I;                    // columns of the first matrix
constexpr int S1 = K / KS, S2 = I / KS;                  // stages of a whole row, of a whole activation

/// Stages of an item of the second product: the fewest from 5 on that cut an activation evenly -- a long one is cut (4096: four parts of 8), its parts meet in the output.
constexpr int cut(int n) {
  int p = n < 5 ? n : 5;
  while (n % p) ++p;
  return p;
}
constexpr int P2 = cut(S2);
constexpr int least(int a, int b) { return a < b ? a : b; }
constexpr int STAGES = least(WEX_STAGES, least(S1, P2) + 1), AHEAD = STAGES - 1;  // the loader is AHEAD stages in front, never past the item after this one
constexpr int C1 = N1 / COLS, TILES = K / COLS, C2 = TILES * (S2 / P2);           // items a pack: first product, second product
constexpr int ZERO = 16;                                 // items of a call without a single expert here: its output is zero
static_assert(K % KS == 0 && K % COLS == 0 && I % KS == 0 && N1 % COLS == 0 && STAGES >= 2, "a shape the tiles do not divide");

constexpr int CODES = COLS * KS / 2, SCALES = COLS * (KS / (E8M0 ? 32 : 16)), X_ROW = 2 * KS + 16;  // 16 bytes more a row: no two rows of a fragment in one bank
constexpr int STAGE = CODES + SCALES + PACK * X_ROW;

struct Plan {
  unsigned long long mask[SLOTS];                        // expert -> the rows that ask for it, a bit each
  float weight[PLACES];                                  // of a lookup (row * topk + place)
  short at[PLACES];                                      // lookup -> expert, -1: not on this card
  short expert[PLACES];                                  // pack -> expert
  unsigned char turn[PLACES];                            // pack -> which eight of the expert's rows
  int sums[WARPS];
};
struct Head {                                            // the rows of a pack: row, its lookup (whose place in ``h`` they use), its weight; row < 0: none
  int row[PACK], look[PACK];
  float weight[PACK];
};
struct Room {
  unsigned char ring[STAGES][STAGE];
  float res[PACK][COLS];
  Head head[2];
  long long next, base;
  int all, none[3];
  Plan plan;
};
static_assert(sizeof(Room) <= 99 * 1024, "a block's shared memory on an sm_86");

struct Args {
  const uint16_t* x;                                     // [rows, K] BF16
  const int32_t* ids;                                    // [rows, topk]: the expert's place in the arena, < 0: another card's
  const float* weight;                                   // [rows, topk]
  const uint32_t *w1, *w2;                               // the arena's codes [experts, K / 16, 2 N1], [experts, I / 16, 2 K]
  const uint8_t *s1, *s2;                                // its scales [experts, K / G, N1], [experts, I / G, K], G = 16 (E4M3) or 32 (E8M0) values each
  const uint16_t *g1, *g2;                               // [experts] BF16, E4M3 only: the matrices' factors
  uint16_t* h;                                           // [rows * topk, I] FP16
  float* out;                                            // [rows, K]
  long long* words;                                      // NEXT, BASE, DONE and a word a pack, left as they are for the next call
  int rows, topk, experts;
  float clamp;
};
enum { NEXT = 0, BASE = 1, DONE = 2, READY = 3 };
constexpr int EPOCH = 20;                                // a word counts (BASE << EPOCH) + n
static_assert(static_cast<long long>(PLACES) * C1 < 1LL << EPOCH, "a call's first products fit under the epoch");

enum { FIRST = 0, SECOND = 1, NOTHING = 2 };
struct Item {
  const uint32_t* w;                                     // codes and scales of its first stage, column 0
  const uint8_t* s;
  int what, pack, j, stages, k0, left, right;            // k0: its first value of K; left, right: its two groups of 64 columns
  float f;                                               // what the sums are still to be multiplied with
  bool rows;                                             // may its rows of x or h be read already
};

#ifndef FLLIPER_KERNEL_CPU_SIM
__device__ __forceinline__ unsigned saddr(const void* p) { return static_cast<unsigned>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void cp16(void* s, const void* g) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" : : "r"(saddr(s)), "l"(g) : "memory"); }
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" : : : "memory"); }
template <int N>
__device__ __forceinline__ void cp_wait() {
  asm volatile("cp.async.wait_group %0;\n" : : "n"(N) : "memory");
}
/// c += a b, 16 x 8 x 16, FP16 operands, FP32 sums: lane (g, t) holds of a the rows g, g + 8 at K = 2 t, + 1, + 8, + 9, of b column g at the same K, of c the rows g, g + 8, columns 2 t, + 1.
__device__ __forceinline__ void mma(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t mul_f16x2(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("mul.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
  return r;
}
__device__ __forceinline__ uint32_t f16x2(float lo, float hi) {
  const __half2 h = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<const uint32_t*>(&h);
}
__device__ __forceinline__ long long look(const long long* p) { return *static_cast<const volatile long long*>(p); }
__device__ __forceinline__ long long count(long long* p) { return static_cast<long long>(atomicAdd(reinterpret_cast<unsigned long long*>(p), 1ULL)); }
__device__ __forceinline__ void lift(long long* p, long long v) { atomicMax(p, v); }
__device__ __forceinline__ int shfl_up(int v, int o) { return __shfl_up_sync(0xffffffffu, v, o); }
#endif

__device__ __forceinline__ float bf_lo(uint32_t w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float bf_hi(uint32_t w) { return __uint_as_float(w & 0xFFFF0000u); }
/// The codes in nibbles 3 and 7 as two FP16 values, E2M1 * 2^-14.
__device__ __forceinline__ uint32_t e2m1_pair(uint32_t q) { return (q & 0x80008000u) | ((q & 0x70007000u) >> 3); }

/// -> the packs of this call. Every block comes to the same ones: the ids are all that is read.
__device__ __forceinline__ int make_plan(const Args& a, Plan& p) {
  const int th = (int) threadIdx.x, lane = th & 31, warp = th >> 5, n = a.rows * a.topk;
  int e[PLACES / THREADS];
  float w[PLACES / THREADS];
#pragma unroll
  for (int q = 0; q < PLACES / THREADS; ++q) {           // all of a thread's lookups on their way before the first is used
    const int i = th + q * THREADS;
    e[q] = i < n ? a.ids[i] : -1;
    w[q] = i < n ? a.weight[i] : 0.0f;
  }
#pragma unroll
  for (int q = 0; q < SLOTS / THREADS; ++q) p.mask[th + q * THREADS] = 0ULL;
  __syncthreads();
#pragma unroll
  for (int q = 0; q < PLACES / THREADS; ++q) {
    const int i = th + q * THREADS;
    if (i >= n) continue;
    const bool here = e[q] >= 0 && e[q] < a.experts;
    p.at[i] = static_cast<short>(here ? e[q] : -1);
    p.weight[i] = w[q];
    if (here) atomicOr(&p.mask[e[q]], 1ULL << (i / a.topk));
  }
  __syncthreads();
  constexpr int EACH = SLOTS / THREADS;                  // experts a thread, one behind the other: the sums in front of them inside the warp, then of the warps before
  int c[EACH], mine = 0;
#pragma unroll
  for (int q = 0; q < EACH; ++q) mine += c[q] = (__popcll(p.mask[EACH * th + q]) + PACK - 1) / PACK;
  int in_front = mine;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int v = shfl_up(in_front, o);
    if (lane >= o) in_front += v;
  }
  if (lane == 31) p.sums[warp] = in_front;
  in_front -= mine;
  __syncthreads();
  int packs = 0;
#pragma unroll
  for (int v = 0; v < WARPS; ++v) {
    if (v == warp) in_front += packs;
    packs += p.sums[v];
  }
#pragma unroll
  for (int q = 0; q < EACH; ++q)
#pragma unroll 1
    for (int t = 0; t < c[q]; ++t, ++in_front) {
      p.expert[in_front] = static_cast<short>(EACH * th + q);
      p.turn[in_front] = static_cast<unsigned char>(t);
    }
  return packs;
}

/// Part ``j`` of ``of`` of the output, all rows, to zero.
__device__ __forceinline__ void zero(const Args& a, int j, int of) {
  const int from = j * (K / 4) / of, n = (j + 1) * (K / 4) / of - from;
#pragma unroll 1
  for (int i = (int) threadIdx.x; i < n * a.rows; i += THREADS) *reinterpret_cast<float4*>(a.out + static_cast<int64_t>(i / n) * K + 4 * (from + i % n)) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
}

/// Ticket ``t`` -> its item and, in shared memory behind a barrier, the rows of its pack.
__device__ __forceinline__ void open(const Args& a, const Plan& p, int packs, long long t, Item& it, Head& hd) {
  const int th = (int) threadIdx.x, lane = th & 31, n1 = packs * C1, n = packs * (C1 + C2);
  (void) lane;
  if (t < 0 || t >= n) {
    it.what = NOTHING;
    it.stages = 0;
    return;
  }
  const bool two = t >= n1;
  const int r = static_cast<int>(two ? t - n1 : t), each = two ? C2 : C1;
  it.what = two ? SECOND : FIRST;
  it.pack = r / each;
  it.j = r % each;
  const int e = p.expert[it.pack], skip = PACK * p.turn[it.pack];
  constexpr int G = E8M0 ? 32 : 16;
  if (two) {
    const int tile = it.j % TILES, part = it.j / TILES;
    it.stages = P2;
    it.k0 = part * P2 * KS;
    it.left = 2 * tile;
    it.right = 2 * tile + 1;
    it.w = a.w2 + static_cast<int64_t>(e) * (I / 16) * 2 * K + static_cast<int64_t>(it.k0 / 16) * 2 * K;
    it.s = a.s2 + static_cast<int64_t>(e) * (I / G) * K + static_cast<int64_t>(it.k0 / G) * K;
  } else {
    it.stages = S1;
    it.k0 = 0;
    it.left = GATED ? it.j : 2 * it.j;
    it.right = GATED ? I / 64 + it.j : 2 * it.j + 1;
    it.w = a.w1 + static_cast<int64_t>(e) * (K / 16) * 2 * N1;
    it.s = a.s1 + static_cast<int64_t>(e) * (K / G) * N1;
#if WEX_MUTANT != 3  // MUTANT 3: the output keeps what lay there
    if (it.pack == 0) zero(a, it.j, C1);
#endif
  }
  it.f = E8M0 ? 1.0f : __uint_as_float(static_cast<uint32_t>((two ? a.g2 : a.g1)[e]) << 16) * 0x1p-112f;  // stored * 2^119 (nvfp4_marlin_process_global_scale); the products are 2^-7 of scale * code
  const unsigned long long rows = p.mask[e];
  if (th < ROWS) {
    const int before = __popcll(rows & ((1ULL << th) - 1ULL));
#if WEX_MUTANT == 1
    const int q = before;                                // MUTANT 1: an expert's second pack computes the first one's rows again
#else
    const int q = before - skip;
#endif
    if ((rows >> th & 1ULL) && q >= 0 && q < PACK) {
      int j = -1;
      float w = 0.0f;                                    // an expert a row names twice (no top-k does) counts twice
#pragma unroll 1
      for (int i = a.topk - 1; i >= 0; --i)
        if (p.at[th * a.topk + i] == e) {
          j = i;
          w += p.weight[th * a.topk + i];
        }
      hd.row[q] = th;
      hd.look[q] = th * a.topk + j;
      hd.weight[q] = w;
    }
  } else if (th < ROWS + PACK) {
#if WEX_MUTANT == 1
    const int q = th - ROWS, live = __popcll(rows);
#else
    const int q = th - ROWS, live = __popcll(rows) - skip;
#endif
    if (q >= live) hd.row[q] = -1;
  }
  __syncthreads();
}

/// Stage ``k`` of an item on its way: ``codes`` = codes and scales, ``rows`` = the rows of x (first product) or of the activations.
__device__ __forceinline__ void issue(const Args& a, const Item& it, const Head& hd, unsigned char* st, int k, bool codes, bool rows) {
  const int th = (int) threadIdx.x, n = it.what == SECOND ? K : N1;
  if (codes) {
#pragma unroll
    for (int q = 0; q < CODES / 16 / THREADS; ++q) {     // [16 values of K][group of 64 columns][32 threads][4 times 16 columns]
      const int c = th + q * THREADS, piece = c >> 5;
      cp16(st + c * 16, it.w + (static_cast<int64_t>(8 * k + (piece >> 1)) * (n / 64) + (piece & 1 ? it.right : it.left)) * 128 + (c & 31) * 4);
    }
    if (th < SCALES / 16) {                              // [16 or 32 values of K][group of 64 columns][64 bytes]
      const int c = th >> 2;
      cp16(st + CODES + th * 16, it.s + static_cast<int64_t>(k * (SCALES / COLS) + (c >> 1)) * n + (c & 1 ? it.right : it.left) * 64 + (th & 3) * 16);
    }
  }
  if (rows && th >= THREADS / 2) {
    const int r = (th - THREADS / 2) >> 4, c = th & 15, row = hd.row[r];
    if (row >= 0) {
      const uint16_t* const from = it.what == SECOND ? a.h + static_cast<int64_t>(hd.look[r]) * I : a.x + static_cast<int64_t>(row) * K;
      cp16(st + CODES + SCALES + r * X_ROW + c * 16, from + it.k0 + k * KS + c * 8);
    }
  }
}

/// acc += the products of one stage: lane (g, t) of warp w holds the columns 16 w + g, + 8 for the pack's rows 2 t, + 1.
template <bool TWO>
__device__ __forceinline__ void stage(const unsigned char* st, float (&acc)[4]) {
  const int th = (int) threadIdx.x, lane = th & 31, warp = th >> 5, g = lane >> 2, t = lane & 3, group = warp >> 2, sub = warp & 3;
  const uint32_t* const xs = reinterpret_cast<const uint32_t*>(st + CODES + SCALES + g * X_ROW);
  float part[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
  for (int j = 0; j < KS / 16; ++j) {
    const uint32_t q = *reinterpret_cast<const uint32_t*>(st + (2 * j + group) * 512 + lane * 16 + sub * 4);
    const uint32_t s4 = *reinterpret_cast<const uint32_t*>(st + CODES + (2 * (E8M0 ? j >> 1 : j) + group) * 64 + g * 8 + (sub >> 1) * 4) >> (8 * (sub & 1));
    const uint32_t s0 = E8M0 ? 0x74007400u : (s4 & 0xFFu) * 0x00800080u, s1 = E8M0 ? 0x74007400u : ((s4 >> 16) & 0xFFu) * 0x00800080u;  // 0x7400: 2^14
    const uint32_t a[4] = {mul_f16x2(e2m1_pair(q << 12), s0), mul_f16x2(e2m1_pair(q << 4), s1), mul_f16x2(e2m1_pair(q << 8), s0), mul_f16x2(e2m1_pair(q), s1)};
    uint32_t b0 = xs[8 * j + t], b1 = xs[8 * j + 4 + t];
    if (!TWO) {
      b0 = f16x2(bf_lo(b0), bf_hi(b0));
      b1 = f16x2(bf_lo(b1), bf_hi(b1));
    }
    if (!E8M0) {
      mma(acc, a, b0, b1);
    } else {
      mma(part, a, b0, b1);
      if (j & 1) {
        const float f0 = __uint_as_float((s4 & 0xFFu) << 23), f1 = __uint_as_float(((s4 >> 16) & 0xFFu) << 23);
        acc[0] = fmaf(part[0], f0, acc[0]);
        acc[1] = fmaf(part[1], f0, acc[1]);
        acc[2] = fmaf(part[2], f1, acc[2]);
        acc[3] = fmaf(part[3], f1, acc[3]);
        part[0] = part[1] = part[2] = part[3] = 0.0f;
      }
    }
  }
}

__device__ __forceinline__ float silu_times(float g, float u) { return g / (1.0f + expf(-g)) * u; }
__device__ __forceinline__ float clamped_relu2(float v, float c) {
  const float r = fmaxf(c * tanhf(v / c), 0.0f);
  return r * r;
}

/// The first product's columns, activated, into ``h``.
__device__ __forceinline__ void store_first(const Args& a, Room& s, const Item& it, const Head& hd, const float (&acc)[4]) {
  const int th = (int) threadIdx.x, lane = th & 31, warp = th >> 5, g = lane >> 2, t = lane & 3, r = th >> 5;
#pragma unroll
  for (int i = 0; i < 4; ++i) s.res[2 * t + (i & 1)][16 * warp + g + 8 * (i >> 1)] = acc[i] * it.f;
  __syncthreads();
  if (hd.row[r] < 0) return;
  uint16_t* const to = a.h + static_cast<int64_t>(hd.look[r]) * I;
  if (GATED) {
    const float *const gate = s.res[r] + 2 * lane, *const up = gate + 64;
    *reinterpret_cast<uint32_t*>(to + it.j * 64 + 2 * lane) = f16x2(silu_times(gate[0], up[0]), silu_times(gate[1], up[1]));
  } else {
    const float* const v = s.res[r] + 4 * lane;
    *reinterpret_cast<uint2*>(to + it.j * COLS + 4 * lane) =
        make_uint2(f16x2(clamped_relu2(v[0], a.clamp), clamped_relu2(v[1], a.clamp)), f16x2(clamped_relu2(v[2], a.clamp), clamped_relu2(v[3], a.clamp)));
  }
}

__device__ __forceinline__ void add_second(const Args& a, const Item& it, const Head& hd, const float (&acc)[4]) {
  const int th = (int) threadIdx.x, lane = th & 31, warp = th >> 5, g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int row = hd.row[2 * t + i];
    if (row < 0) continue;
    const float f = it.f * hd.weight[2 * t + i];
    float* const to = a.out + static_cast<int64_t>(row) * K + it.left * 64 + 16 * warp + g;
    atomicAdd(to, acc[i] * f);
    atomicAdd(to + 8, acc[2 + i] * f);
  }
}

/// Thread 0, behind a fence of every thread that stored: a first product of ``pack`` is there.
__device__ __forceinline__ void say_first(const Args& a, int pack, long long epoch) {
  long long* const mine = a.words + READY + pack;
#if WEX_MUTANT != 4  // MUTANT 4: counted on top of what earlier calls left
  lift(mine, epoch);
  lift(a.words + DONE, epoch);
#endif
  count(mine);
  count(a.words + DONE);
}

/// Until every first product of ``pack`` is stored, and those of pack 0, which cleared the output. ``all``: the whole call's are, nobody has to ask again.
__device__ __forceinline__ void wait_first(const Args& a, Room& s, int pack, int packs, long long epoch, bool& all) {
#if WEX_MUTANT == 2  // MUTANT 2: nobody waits
  return;
#endif
  if (all) return;
  const int th = (int) threadIdx.x;
  if (th == 0) {
    while (look(a.words + READY + pack) < epoch + C1) {
    }
    s.all = look(a.words + DONE) >= epoch + static_cast<long long>(packs) * C1;
    __threadfence();
  }
  if (th == 32) {
    while (look(a.words + READY) < epoch + C1) {
    }
    __threadfence();
  }
  __syncthreads();
  all = s.all != 0;
}

/// One block: items until there are none.
__device__ __forceinline__ void one_block(const Args& a, Room& s) {
  const int th = (int) threadIdx.x;
  long long mine = 0, base = 0;                          // thread 0's: the ticket it asked for, where this call's tickets begin
  if (th == 0) {
    mine = count(a.words + NEXT);                        // both on their way beside the ids. A block so late that BASE has moved on finds its ticket in front of it: nothing left to do
    base = look(a.words + BASE);
  }
  const int packs = make_plan(a, s.plan);
  if (th == 0) {
    s.next = mine - base;
    s.base = base;
  }
  __syncthreads();
  const long long epoch = s.base << EPOCH;
  const int n = packs > 0 ? packs * (C1 + C2) : ZERO;
  auto last = [&](long long t) {                         // the last ticket of the call: every block has asked for the last time, so every block has read BASE
#if WEX_MUTANT != 5  // MUTANT 5: the next call takes this one's tickets for its own
    if (t == n + static_cast<long long>(gridDim.x) - 1 && th == 0) a.words[BASE] = base + n + gridDim.x;
#endif
  };
  if (packs == 0) {
    for (;;) {
      const long long t = s.next;
      __syncthreads();
      if (t < 0 || t >= n) {
        last(t);
        return;
      }
      zero(a, static_cast<int>(t), ZERO);
      if (th == 0) s.next = count(a.words + NEXT) - base;
      __syncthreads();
    }
  }

  bool all = false;                                      // every first product of the call is stored
  Item use, load;                                        // the item being computed, the one being loaded: the same one or the next
  int hu = 0, hl = 0, k_load = 0, n_load = 0, n_use = 0;
  open(a, s.plan, packs, s.next, load, s.head[0]);
  last(s.next);
  if (load.what == SECOND) wait_first(a, s, load.pack, packs, epoch, all);
  load.rows = true;
  use = load;

  auto step = [&]() {                                    // one stage more on its way; one group of copies, an empty one when there is nothing left
    if (load.what != NOTHING && k_load == load.stages) {
      if (th == 0) s.next = mine - base;
      __syncthreads();
      const long long t = s.next;
      hl ^= 1;
      open(a, s.plan, packs, t, load, s.head[hl]);
      last(t);
      k_load = 0;
      load.rows = load.what != SECOND;
      if (load.what == SECOND && use.what == SECOND) {   // no first product left in this block: it may stand here. Otherwise the codes alone go ahead
        wait_first(a, s, load.pack, packs, epoch, all);
        load.rows = true;
      }
    }
    if (load.what != NOTHING) {
      issue(a, load, s.head[hl], s.ring[n_load % STAGES], k_load, true, load.rows);
      ++k_load;
      if (th == 0 && k_load == (load.stages > 3 ? load.stages - 3 : 1)) mine = count(a.words + NEXT);  // the next ticket: three stages before it is needed
    }
    cp_commit();
    ++n_load;
  };
#pragma unroll 1
  for (int i = 0; i < AHEAD; ++i) step();

  int told = -1;                                         // the pack of a first product that is stored and not yet counted
  while (use.what != NOTHING) {
    const Head& hd = s.head[hu];
    if (!use.rows) {
      wait_first(a, s, use.pack, packs, epoch, all);
#pragma unroll 1
      for (int q = 0; q < k_load; ++q) issue(a, use, hd, s.ring[(n_use + q) % STAGES], q, false, true);
      cp_commit();
      cp_wait<0>();
      use.rows = load.rows = true;
    }
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 1
    for (int k = 0; k < use.stages; ++k, ++n_use) {
      cp_wait<AHEAD - 1>();
      if (told >= 0) __threadfence();                    // a stage after the stores: they are through, the fence costs nothing
      __syncthreads();                                   // the stage is there, and nobody reads the one before any more
      if (told >= 0) {
        if (th == 0) say_first(a, told, epoch);
        told = -1;
      }
      step();
      const unsigned char* const st = s.ring[n_use % STAGES];
      if (use.what == SECOND)
        stage<true>(st, acc);
      else
        stage<false>(st, acc);
    }
    if (use.what == SECOND) {
      add_second(a, use, hd, acc);
    } else {
      store_first(a, s, use, hd, acc);
      told = use.pack;
      if (load.what != FIRST) {                          // somebody may be waiting, this block soon will
        __threadfence();
        __syncthreads();
        if (th == 0) say_first(a, told, epoch);
        told = -1;
      }
    }
    use = load;                                          // AHEAD stages further on: the item behind this one
    hu = hl;
  }
}

__global__ void __launch_bounds__(THREADS, 1) window_kernel(const Args a) {
#ifdef FLLIPER_KERNEL_CPU_SIM
  CUDA_SIM_SMEM(raw);
#else
  extern __shared__ __align__(16) unsigned char raw[];
#endif
  one_block(a, *reinterpret_cast<Room*>(raw));
}

}  // namespace wex

#ifndef FLLIPER_KERNEL_CPU_SIM
namespace {

template <typename T>
T* wex_at(tvm::ffi::TensorView t) {
  return reinterpret_cast<T*>(static_cast<char*>(t.data_ptr()) + t.byte_offset());
}
void wex_is(tvm::ffi::TensorView t, int code, int bits, std::initializer_list<int64_t> shape, const char* what, int on) {
  using namespace host;
  RuntimeCheck(t.device().device_type == kDLCUDA && (code < 0 || t.dtype().code == code) && t.dtype().bits == bits, what, ": a CUDA tensor of another type");
  RuntimeCheck(t.ndim() == (int) shape.size() && t.is_contiguous(), what, ": other dimensions, or gaps");
  int i = 0;
  for (const int64_t n : shape) {
    RuntimeCheck(t.size(i) == n, what, ": size ", t.size(i), " instead of ", n, " in dimension ", i);
    ++i;
  }
  RuntimeCheck(reinterpret_cast<uintptr_t>(wex_at<char>(t)) % on == 0, what, ": not on ", on, " bytes");
}
unsigned wex_sms(int device) {
  static int sms[16] = {};
  if (device < 0 || device >= 16) return 68u;
  if (!sms[device] && cudaDeviceGetAttribute(&sms[device], cudaDevAttrMultiProcessorCount, device) != cudaSuccess) sms[device] = 68;
  return (unsigned) sms[device];
}

int64_t experts_window_words(int64_t rows, int64_t topk) { return wex::READY + rows * topk; }

/// out [rows, K] FP32 = for every row the sum over its places with ids >= 0 of weight * W2 act(W1 x): x BF16 [rows, K], ids int32 / weight FP32 [rows, topk], the experts as MarlinExpertBlock holds them.
/// ``h`` 16 bit [rows * topk, I] is scratch; ``words`` int64 [experts_window_words]: zero before the very first call, then the kernel's own: ONE call at a time uses them. ``blocks``: 0 = one a
/// multiprocessor. One launch on the current stream, nothing allocated, no host sync.
void experts_window_w4a16(tvm::ffi::TensorView x, tvm::ffi::TensorView ids, tvm::ffi::TensorView weight, tvm::ffi::TensorView w1, tvm::ffi::TensorView s1, tvm::ffi::Optional<tvm::ffi::TensorView> g1,
                          tvm::ffi::TensorView w2, tvm::ffi::TensorView s2, tvm::ffi::Optional<tvm::ffi::TensorView> g2, tvm::ffi::TensorView h, tvm::ffi::TensorView words, tvm::ffi::TensorView out,
                          double clamp, int64_t blocks) {
  using namespace host;
  using namespace wex;
  constexpr int G = E8M0 ? 32 : 16;
  const int64_t rows = x.size(0), topk = ids.size(1), experts = w1.size(0);
  RuntimeCheck(rows > 0 && rows <= ROWS && topk > 0 && topk <= TOPK && experts > 0 && experts <= SLOTS, "a call the kernel is not built for: ", rows, " rows, ", topk, " places, ", experts, " experts");
  wex_is(x, kDLBfloat, 16, {rows, K}, "x", 16);
  wex_is(ids, kDLInt, 32, {rows, topk}, "ids", 4);
  wex_is(weight, kDLFloat, 32, {rows, topk}, "weight", 4);
  wex_is(w1, -1, 32, {experts, K / 16, 2 * N1}, "w1", 16);
  wex_is(s1, -1, 8, {experts, K / G, N1}, "s1", 16);
  wex_is(w2, -1, 32, {experts, I / 16, 2 * K}, "w2", 16);
  wex_is(s2, -1, 8, {experts, I / G, K}, "s2", 16);
  RuntimeCheck(E8M0 || (g1.has_value() && g2.has_value()), "E4M3 scales need the matrices' factors");
  if (!E8M0) {
    wex_is(g1.value(), kDLBfloat, 16, {experts, 1}, "g1", 2);
    wex_is(g2.value(), kDLBfloat, 16, {experts, 1}, "g2", 2);
  }
  wex_is(h, -1, 16, {rows * topk, I}, "h", 16);
  wex_is(out, kDLFloat, 32, {rows, K}, "out", 16);
  RuntimeCheck(words.device().device_type == kDLCUDA && words.dtype().bits == 64 && words.is_contiguous() && words.size(0) >= experts_window_words(rows, topk), "words is too small");
  const Args a{wex_at<const uint16_t>(x), wex_at<const int32_t>(ids), wex_at<const float>(weight), wex_at<const uint32_t>(w1), wex_at<const uint32_t>(w2), wex_at<const uint8_t>(s1),
               wex_at<const uint8_t>(s2), E8M0 ? nullptr : wex_at<const uint16_t>(g1.value()), E8M0 ? nullptr : wex_at<const uint16_t>(g2.value()), wex_at<uint16_t>(h), wex_at<float>(out),
               wex_at<long long>(words), (int) rows, (int) topk, (int) experts, (float) clamp};
  const unsigned grid = blocks > 0 ? (unsigned) blocks : wex_sms((int) x.device().device_id);
  RuntimeDeviceCheck(cudaFuncSetAttribute(window_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sizeof(Room)));
  window_kernel<<<dim3(grid), dim3(THREADS), sizeof(Room), LaunchKernel::resolve_device(x.device())>>>(a);
  RuntimeDeviceCheck(cudaGetLastError());
}

}  // namespace
#endif
