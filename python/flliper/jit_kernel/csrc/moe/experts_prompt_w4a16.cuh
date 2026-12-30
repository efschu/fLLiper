// qwen-uebertrag-1223 (FORMHP-PFEXPERTS): the routed experts of a prompt pass, W2 (silu(G x) * (U x)), W4A16 on the tensor cores -- for the cards from sm_80 on, beside the tree's Marlin kernel
// (marlin_moe/), never instead of it: same operands, same meaning, the boot measures which of the two a call takes (srt/layers/moe/formhp_pfexperts.py).
//
// WHY (23.12.2026, run 9a82c284cd, a pass of 14 042 rows): the 5090 spent 230 ms on 1.98 million (row, expert) pairs of its own, 85 TFLOPS of the 252 its tensor cores add BF16 products in
// FP32 with; a 3080 629 ms on 1.48 million, 23 of 59. A sub-chunk of 2 048 rows has a tier's 4 400 - 6 000 pairs spread over 60 - 140 experts: a 3080's expert sees 32 rows and Marlin
// multiplies whole tiles of 64; both caches are as wide as ALL ten pairs of a row, the second one zeroed before and summed after, 100 MB each way.
//   * the pairs of this tier alone are sorted by expert (group_kernel), an expert's last tile multiplies only the groups of 16 rows that hold one, big tiles first;
//   * the tensor cores add in FP16, twice the FLOP a clock of FP32 sums on a GeForce, folded into FP32 every 64 values of K;
//   * gate and up of the same columns meet in one thread block: the activation leaves the first product, there is no cache of 2 I columns;
//   * nothing is zeroed: the sum reads the pairs that exist.
//
// TWO ARENAS IN ONE CALL (FORMHP-COLD-BESIDE). A pass streams the experts nobody holds from host RAM into a block of its own; computing that block apart -- a call more a sub-chunk, a tenth of the pairs --
// cost the 5090 62 - 130 ms a pass and its host thread 53 - 75 (start 12b, 23.12.2026). ``Beside``: the experts from ``first`` on are that block's. Only WHERE an expert's weights and scales lie differs;
// Basalt walks resident and streamed experts in one go as well (src/models/qwen4exp/prefill/expert_fp4.cpp: a table of blobs a batch). Without a second arena the kernels are the ones of before.
//
// WHAT KEEPS THE FP16 SUMS HONEST. A row's power of two leaves |x| < 2; exact for every value down to 2^-17 of the row's largest. A weight is E2M1 * 2^-14 (the code's bits at FP16's place) times its
// scale byte << 7 (= scale * 2^7, nvfp4_marlin_process_scales): 6 significant bits, exact, |w| <= 6 * 448 / 128 = 21. 64 products stay below 64 * 2 * 21 = 2 688 < 65 504 whatever the order.
// Only the rounding of at most 64 additions is new; the sums of the 64s are FP32.
//
// THE WEIGHTS, as gptq_marlin_repack.cuh writes 4 bits: [K / 16][N / 64][32 threads][4 sub-tiles of 16 columns] uint32; nibbles 0 .. 7 of thread (g = lane / 4, t = lane % 4), sub-tile s: column
// 16 s + g at K = 2 t, 2 t + 8; column + 8 at the same two; column at K = 2 t + 1, 2 t + 9; column + 8 at the same two. THE SCALES: [K / 16][N] bytes, of every 64 columns the four bytes at
// 8 g + 4 h are the columns g + 8 (4 h + {0, 2, 1, 3}).
//
// THE FRAME follows Marlin's (IST-DASLab / Neural Magic, Apache-2.0: cp.async stages, ldmatrix fragments, the packed weights) and Basalt v0.10.0's expert kernels (a4cfc94, MIT:
// src/kernels/cuda/expert_tma.cuh -- persistent blocks that walk the call's work items and run ahead into the next one; src/models/qwen4exp/prefill/moe_fused.cu -- the grouping on the card);
// folding FP16 sums into FP32 is src/models/deepseek41/kernels/prefill_attn.cu's. The FP8 frame of ml5_experts_halves.cuh (v100) does not serve NVFP4: its scales are no powers of two.
#pragma once

#ifndef PFX_ON_HOST
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>
#include <sgl_kernel/utils.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#endif

namespace pfx {

constexpr int BT = 64, BC = 256, KS = 64;                // a tile: rows, columns (first product: 128 of the gate, the same 128 of up), values of K a stage
constexpr int STAGES = 3, HEADS = 3, WARPS = BC / 32, THREADS = 32 * WARPS, GROUP_THREADS = 1024;
constexpr int A_ROW = 2 * KS + 16, A_STAGE = BT * A_ROW;  // 16 bytes more a row: no two rows of a fragment in one bank
constexpr int W_STAGE = (KS / 16) * (BC / 64) * 512, S_STAGE = (KS / 16) * BC, STAGE = A_STAGE + W_STAGE + S_STAGE;
constexpr int OUT_ROW = 2 * BC + 16, OUT = BT * OUT_ROW;

struct Head {                                            // what an item's rows are: their pair (row * topk + place), 2^-e, 2^e (times the pair's weight in the second product)
  int lane[BT];
  float down[BT], back[BT];
  int rows;
  float gs;
  int pad[2];
};
constexpr int SMEM = STAGES * STAGE + OUT + HEADS * (int) sizeof(Head);
static_assert(SMEM <= 99 * 1024 && sizeof(Head) % 16 == 0, "the stages, the results and the heads fit an SM's shared memory");

struct Tile {                                            // {expert, its first place in ``lanes``, rows}
  int expert, first, rows, none;
};
struct Beside {                                          // the second arena: the call's experts ``first``, first + 1, .. are its places 0, 1, ..
  const uint32_t* w;
  const uint8_t* sc;
  const uint16_t* gs;
  int first;
};

/// Bytes of the call's tables: the rows' and the pairs' largest magnitudes, the sorted pairs, the tiles, their number.
__host__ __device__ constexpr int64_t table_bytes(int64_t rows, int64_t topk, int64_t experts) {
  return 16 + 16 * (rows * topk / BT + experts + 1) + 4 * (2 * rows * topk + rows) + 16;
}

#ifndef PFX_ON_HOST
// ---------------------------------------------------------------------------------------------------------------------------------- device primitives
__device__ __forceinline__ unsigned saddr(const void* p) { return static_cast<unsigned>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void cp16(void* s, const void* g) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" : : "r"(saddr(s)), "l"(g) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" : : : "memory"); }
template <int N>
__device__ __forceinline__ void cp_wait() {
  asm volatile("cp.async.wait_group %0;\n" : : "n"(N) : "memory");
}
__device__ __forceinline__ void ldm_x4(uint32_t (&r)[4], unsigned a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
/// c += a b, 16 x 8 x 16, FP16 operands, FP16 sums: lane (g, t) holds of c the rows g and g + 8, columns 2 t, + 1.
__device__ __forceinline__ void mma_acc16(uint32_t (&c)[2], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
      : "+r"(c[0]), "+r"(c[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t mul_f16x2(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("mul.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
  return r;
}
__device__ __forceinline__ float f16_f32(uint32_t h) {
  float f;
  asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"((unsigned short) h));
  return f;
}
__device__ __forceinline__ uint32_t f32x2_f16x2(float lo, float hi) {
  const __half2 h = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<const uint32_t*>(&h);
}
__device__ __forceinline__ uint32_t f32x2_bf16x2(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ uint32_t shfl_xor(uint32_t mask, uint32_t v, int o) { return __shfl_xor_sync(mask, v, o); }
__device__ __forceinline__ int shfl_up(int v, int o) { return __shfl_up_sync(0xffffffffu, v, o); }
#endif

__device__ __forceinline__ float bf16_lo(uint32_t w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float bf16_hi(uint32_t w) { return __uint_as_float(w & 0xFFFF0000u); }
/// Two BF16 values times ``s`` as two FP16 ones.
__device__ __forceinline__ uint32_t narrow(uint32_t v, float s) { return f32x2_f16x2(bf16_lo(v) * s, bf16_hi(v) * s); }
/// The codes in nibbles 3 and 7 of ``q`` as two FP16 values, E2M1 * 2^-14.
__device__ __forceinline__ uint32_t e2m1_pair(uint32_t q) { return (q & 0x80008000u) | ((q & 0x70007000u) >> 3); }
/// The largest of the two BF16 magnitudes in ``w`` and ``m``.
__device__ __forceinline__ uint32_t top(uint32_t m, uint32_t w) { return max(m, max(w & 0x7FFFu, (w >> 16) & 0x7FFFu)); }
/// BF16's exponent field of a row's largest magnitude: 2^e with 2^e <= max < 2^(e + 1); a zero (or subnormal) and a non-finite row keep 2^0 -- NaN and infinity pass through.
__device__ __forceinline__ uint32_t field(uint32_t m) {
  const uint32_t e = m >> 7;
  return e == 0u || e == 255u ? 127u : min(e, 253u);
}

struct Tables {
  int32_t* ntiles;
  Tile* tiles;
  int32_t* lanes;
  uint32_t *xmax, *hmax;                                 // a row's / a pair's activation's largest BF16 magnitude
};
__host__ __device__ __forceinline__ Tables tables(void* p, int rows, int topk, int experts) {
  Tables t;
  t.ntiles = static_cast<int32_t*>(p);
  t.tiles = reinterpret_cast<Tile*>(t.ntiles + 4);
  t.lanes = reinterpret_cast<int32_t*>(t.tiles + rows * topk / BT + experts + 1);
  t.hmax = reinterpret_cast<uint32_t*>(t.lanes + rows * topk);
  t.xmax = t.hmax + rows * topk;
  return t;
}

// ------------------------------------------------------------------------------------------------------------------------------ the pairs of this tier by expert
/// Block 0: ``lanes`` = the pairs with an expert here (ids >= 0), expert by expert; ``tiles`` = each expert's pairs cut into 64s, the tiles of four groups of 16 rows first, then of three, two, one:
/// blocks that walk them in strides are done together. The other blocks: a warp a row, its largest magnitude (and its pairs' ``hmax`` to zero).
__global__ void __launch_bounds__(GROUP_THREADS)
group_kernel(const int32_t* __restrict__ ids, const uint32_t* __restrict__ x, int64_t ldx_words, Tables tb, int rows, int topk, int experts, int k) {
  const int th = (int) threadIdx.x, lane = th & 31, warp = th >> 5, n = rows * topk;
  if (blockIdx.x > 0) {
    const int r = ((int) blockIdx.x - 1) * (GROUP_THREADS / 32) + warp;
    if (r >= rows) return;
    const uint32_t* row = x + (int64_t) r * ldx_words;
    uint32_t m = 0;
#pragma unroll 1
    for (int i = lane; i < k / 8; i += 32) {
      const uint4 v = *reinterpret_cast<const uint4*>(row + 4 * i);
      m = top(top(top(top(m, v.x), v.y), v.z), v.w);
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) m = max(m, shfl_xor(0xffffffffu, m, o));
    if (lane == 0) tb.xmax[r] = m;
#pragma unroll 1
    for (int j = lane; j < topk; j += 32) tb.hmax[r * topk + j] = 0u;
    return;
  }
  extern __shared__ int32_t shared_ints[];
  int32_t *cnt = shared_ints, *fill = cnt + GROUP_THREADS, (*sum)[3] = reinterpret_cast<int32_t (*)[3]>(fill + GROUP_THREADS);
  cnt[th] = 0;
  __syncthreads();
  const auto places = [&](auto take) {                   // four ids on their way at a time: a thread that waits for one after the other stands still for twenty
#pragma unroll 1
    for (int i = th; i < n; i += 4 * GROUP_THREADS) {
      int e[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) e[j] = i + j * GROUP_THREADS < n ? ids[i + j * GROUP_THREADS] : -1;
#pragma unroll
      for (int j = 0; j < 4; ++j)
        if (e[j] >= 0) take(e[j], i + j * GROUP_THREADS);
    }
  };
  places([&](int e, int) { atomicAdd(cnt + e, 1); });
  __syncthreads();
  const int c = cnt[th], whole = c / BT, rest = c % BT, cls = (rest + 15) >> 4;  // an expert a thread; cls: the last tile's groups of 16 rows
  const int mine[3] = {c, whole + (cls == 4), (cls == 3) | (cls == 2) << 10 | (cls == 1) << 20};
  int pre[3];
#pragma unroll
  for (int i = 0; i < 3; ++i) {                          // the sums in front of this expert: inside the warp, then of the warps before
    int v = mine[i];
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int u = shfl_up(v, o);
      if (lane >= o) v += u;
    }
    if (lane == 31) sum[warp][i] = v;
    pre[i] = v - mine[i];
  }
  __syncthreads();
  int all[3] = {0, 0, 0};
#pragma unroll 1
  for (int w = 0; w < GROUP_THREADS / 32; ++w)
#pragma unroll
    for (int i = 0; i < 3; ++i) {
      if (w == warp) pre[i] += all[i];
      all[i] += sum[w][i];
    }
  const int n4 = all[1], n3 = all[2] & 1023, n2 = (all[2] >> 10) & 1023, n1 = (all[2] >> 20) & 1023;
  if (th == 0) *tb.ntiles = n4 + n3 + n2 + n1;
#pragma unroll 1
  for (int j = 0; j < whole; ++j) tb.tiles[pre[1] + j] = Tile{th, pre[0] + BT * j, BT, 0};
  if (rest) {
    const int at = cls == 4 ? pre[1] + whole : cls == 3 ? n4 + (pre[2] & 1023) : cls == 2 ? n4 + n3 + ((pre[2] >> 10) & 1023) : n4 + n3 + n2 + ((pre[2] >> 20) & 1023);
    tb.tiles[at] = Tile{th, pre[0] + BT * whole, rest, 0};
  }
  fill[th] = pre[0];
  __syncthreads();
  places([&](int e, int i) { tb.lanes[atomicAdd(fill + e, 1)] = i; });
}

// ------------------------------------------------------------------------------------------------------------------------------------------- the two products
/// An item is a tile times 256 columns. GU: x = the rows [T][K], columns = gate | up, y[pair][I] = silu(g) * u with ``ymax`` its largest magnitude. Else: x = those activations [pairs][K],
/// y[pair][N] = the product times the pair's weight. One block an SM walks the items blockIdx, + gridDim, ..; the stages of the next item load while this one's last are computed.
/// TWO: an expert from ``two.first`` on lies in the second arena.
template <bool GU, bool TWO>
__global__ void __launch_bounds__(THREADS, 1)
product_kernel(const uint16_t* __restrict__ x, int64_t ldx, const uint32_t* __restrict__ xmax, const uint32_t* __restrict__ w, const uint8_t* __restrict__ sc, const uint16_t* __restrict__ gs,
               Tables tb, const float* __restrict__ weight, uint16_t* __restrict__ y, uint32_t* __restrict__ ymax, int topk, int K, int N, Beside two) {
  extern __shared__ __align__(16) unsigned char smem[];
  unsigned char* out = smem + STAGES * STAGE;
  Head* heads = reinterpret_cast<Head*>(out + OUT);
  const int th = (int) threadIdx.x, lane = th & 31, warp = th >> 5, g = lane >> 2, t = lane & 3, seg = th & 7;
  const int KC = K / KS, NC = N / BC, grid = (int) gridDim.x, items = *tb.ntiles * NC;
  const int64_t w_words = (int64_t) (K / 16) * (N / 64) * 128, s_bytes = (int64_t) (K / 16) * N;
  auto columns = [&](int c, int q) { return !GU ? 4 * c + q : q < 2 ? 2 * c + q : N / 128 + 2 * c + q - 2; };  // the q-th group of 64 columns of part c

  // the loader: stage after stage of the items this block takes; a thread copies the eighth ``seg`` of the rows th / 8 and th / 8 + 32
  struct Item {
    Tile tile;
    int lane[2];
    uint32_t top[2];
    float weight[2], gs;
  };
  auto ask_tile = [&](Item& a, int i) { a.tile = i < items ? tb.tiles[i / NC] : Tile{0, 0, 0, 0}; };
  auto ask_lanes = [&](Item& a) {
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const int row = (th >> 3) + 32 * r;
      a.lane[r] = row < a.tile.rows ? tb.lanes[a.tile.first + row] : -1;
    }
    a.gs = th == 0 ? __uint_as_float((uint32_t) (TWO && a.tile.expert >= two.first ? two.gs[a.tile.expert - two.first] : gs[a.tile.expert]) << 16) : 0.0f;
  };
  auto ask_rows = [&](Item& a) {
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const bool own = seg == 0 && a.lane[r] >= 0;
      a.top[r] = own ? xmax[GU ? a.lane[r] / topk : a.lane[r]] : 0u;
      a.weight[r] = own && !GU ? weight[a.lane[r]] : 1.0f;
    }
  };
  Item now, next;
  int at = (int) blockIdx.x, k_load = 0, n_load = 0, i_load = 0;
  ask_tile(now, at);
  ask_lanes(now);
  ask_rows(now);
  auto load = [&]() {
    if (at < items) {
      if (k_load == 0) {
        Head& h = heads[i_load % HEADS];
#pragma unroll
        for (int r = 0; r < 2; ++r)
          if (seg == 0 && now.lane[r] >= 0) {
            const int row = (th >> 3) + 32 * r;
            const uint32_t e = field(now.top[r]);
            h.lane[row] = now.lane[r];
            h.down[row] = __uint_as_float((254u - e) << 23);
            h.back[row] = __uint_as_float(e << 23) * now.weight[r];
          }
        if (th == 0) {
          h.rows = now.tile.rows;
          h.gs = now.gs * 0x1p-112f;                     // stored * 2^119 (nvfp4_marlin_process_global_scale); the products here are 2^-7 of scale * code
        }
      }
      unsigned char* st = smem + (n_load % STAGES) * STAGE;
      const int c = at % NC;
      const bool other = TWO && now.tile.expert >= two.first;
      const int place = other ? now.tile.expert - two.first : now.tile.expert;
      const uint32_t* const we = (other ? two.w : w) + place * w_words;
      const uint8_t* const se = (other ? two.sc : sc) + place * s_bytes;
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        if (now.lane[r] >= 0)
          cp16(st + ((th >> 3) + 32 * r) * A_ROW + seg * 16, x + (int64_t) (GU ? now.lane[r] / topk : now.lane[r]) * ldx + k_load * KS + seg * 8);
        const int p = warp + 8 * r;                      // of 16 pieces [K / 16 of the stage][group of 64 columns]
        cp16(st + A_STAGE + p * 512 + lane * 16, we + ((int64_t) (k_load * 4 + (p >> 2)) * (N / 64) + columns(c, p & 3)) * 128 + lane * 4);
      }
      if (th < 64)
        cp16(st + A_STAGE + W_STAGE + th * 16, se + (int64_t) (k_load * 4 + (th >> 4)) * N + columns(c, (th >> 2) & 3) * 64 + (th & 3) * 16);
    }
    cp_commit();
    ++n_load;
    // the item after this one is asked for while this one loads: three loads that need each other, a stage apart, nobody waits for them
    if (k_load == 0) ask_tile(next, at + grid);
    if (k_load == (KC > 1 ? 1 : 0)) ask_lanes(next);
    if (k_load == (KC > 2 ? 2 : KC - 1)) ask_rows(next);
    if (++k_load == KC) {
      k_load = 0;
      at += grid;
      ++i_load;
      now = next;
    }
  };
#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) load();

  // a warp's two sub-tiles of 16 columns: {the stage's group of 64, the sub-tile in it}; GU: 16 of the gate and the same 16 of up
  const int part[2][2] = {{GU ? warp >> 2 : warp >> 1, GU ? warp & 3 : 2 * (warp & 1)}, {GU ? 2 + (warp >> 2) : warp >> 1, GU ? warp & 3 : 2 * (warp & 1) + 1}};
  const int in_row = (lane & 15) * A_ROW + (lane >> 4) * 16;  // of a group of 16 rows and a step of 16 K: the 8 x 8 matrices a fragment is made of
  int n = 0, i_now = 0;
#pragma unroll 1
  for (int item = (int) blockIdx.x; item < items; item += grid, ++i_now) {
    const Head& h = heads[i_now % HEADS];
    float acc[4][4][4], down[4][2];
    int groups = 0;
#pragma unroll
    for (int i = 0; i < 64; ++i) acc[i >> 4][(i >> 2) & 3][i & 3] = 0.0f;
#pragma unroll 1
    for (int kt = 0; kt < KC; ++kt, ++n) {
      cp_wait<STAGES - 2>();
      __syncthreads();                                   // stage n is there, and nobody reads stage n - 1 any more
      if (kt == 0) {
        groups = (h.rows + 15) >> 4;
#pragma unroll
        for (int i = 0; i < 8; ++i) down[i >> 1][i & 1] = h.down[16 * (i >> 1) + g + 8 * (i & 1)];
      }
      load();
      const unsigned char* st = smem + (n % STAGES) * STAGE;
      uint32_t p16[4][4][2];
#pragma unroll
      for (int i = 0; i < 32; ++i) p16[i >> 3][(i >> 1) & 3][i & 1] = 0u;
#pragma unroll
      for (int j = 0; j < KS / 16; ++j) {
        uint32_t b[4][2];
#pragma unroll
        for (int p = 0; p < 2; ++p) {
          const uint32_t q = *reinterpret_cast<const uint32_t*>(st + A_STAGE + (j * 4 + part[p][0]) * 512 + lane * 16 + part[p][1] * 4);
          const uint32_t s4 = *reinterpret_cast<const uint32_t*>(st + A_STAGE + W_STAGE + (j * 4 + part[p][0]) * 64 + g * 8 + (part[p][1] >> 1) * 4) >> (8 * (part[p][1] & 1));
          const uint32_t s0 = (s4 & 0xFFu) * 0x00800080u, s1 = ((s4 >> 16) & 0xFFu) * 0x00800080u;
          b[2 * p][0] = mul_f16x2(e2m1_pair(q << 12), s0);
          b[2 * p][1] = mul_f16x2(e2m1_pair(q << 8), s0);
          b[2 * p + 1][0] = mul_f16x2(e2m1_pair(q << 4), s1);
          b[2 * p + 1][1] = mul_f16x2(e2m1_pair(q), s1);
        }
#pragma unroll
        for (int m = 0; m < 4; ++m) {
          if (m >= groups) continue;
          uint32_t a[4];
          ldm_x4(a, saddr(st + 16 * m * A_ROW + in_row + j * 32));
#pragma unroll
          for (int i = 0; i < 4; ++i) a[i] = narrow(a[i], down[m][i & 1]);
#pragma unroll
          for (int c = 0; c < 4; ++c) mma_acc16(p16[m][c], a, b[c][0], b[c][1]);
        }
      }
#pragma unroll
      for (int m = 0; m < 4; ++m) {
        if (m >= groups) continue;
#pragma unroll
        for (int i = 0; i < 16; ++i) acc[m][i >> 2][i & 3] += f16_f32(p16[m][i >> 2][(i >> 1) & 1] >> (16 * (i & 1)));
      }
    }
    // the results through shared memory, then whole vectors of 16 bytes
    const int c0 = item % NC * (GU ? BC / 2 : BC);
#pragma unroll
    for (int m = 0; m < 4; ++m) {
      if (m >= groups) continue;
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        const int row = 16 * m + g + 8 * r;
        const float f = h.back[row] * h.gs;              // rows past the tile's last: whatever stands there, they are not stored
#pragma unroll
        for (int c = 0; c < (GU ? 2 : 4); ++c) {
          float v[2];
#pragma unroll
          for (int i = 0; i < 2; ++i) {
            v[i] = acc[m][c][2 * r + i] * f;
            if (GU) v[i] = v[i] / (1.0f + expf(-v[i])) * (acc[m][c + 2][2 * r + i] * f);
          }
          *reinterpret_cast<uint32_t*>(out + row * OUT_ROW + ((GU ? 16 : 32) * warp + 8 * c + 2 * t) * 2) = f32x2_bf16x2(v[0], v[1]);
        }
      }
    }
    __syncthreads();
#pragma unroll 1
    for (int row = GU ? 2 * warp + (lane >> 4) : warp; row < h.rows; row += GU ? 2 * WARPS : WARPS) {
      const int i = GU ? lane & 15 : lane, to = h.lane[row];
      const uint4 v = *reinterpret_cast<const uint4*>(out + row * OUT_ROW + 16 * i);
      *reinterpret_cast<uint4*>(y + (int64_t) to * (GU ? N / 2 : N) + c0 + 8 * i) = v;
      if (GU) {
        uint32_t m = top(top(top(top(0u, v.x), v.y), v.z), v.w);
#pragma unroll
        for (int o = 8; o; o >>= 1) m = max(m, shfl_xor(lane & 16 ? 0xffff0000u : 0x0000ffffu, m, o));
        if (i == 0) atomicMax(ymax + to, m);
      }
    }
  }
}

// ------------------------------------------------------------------------------------------------------------------------------------------------- the sum
/// out[r] = the sum of y[pair] over the row's pairs with an expert here, FP32 (WIDE) or BF16. A block a row, a thread 16 columns.
template <bool WIDE>
__global__ void sum_kernel(const int32_t* __restrict__ ids, const uint16_t* __restrict__ y, void* __restrict__ out, int64_t ldo, int topk, int N) {
  const int r = (int) blockIdx.x, c = 16 * (int) threadIdx.x;
  float s[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) s[i] = 0.0f;
#pragma unroll 1
  for (int j = 0; j < topk; ++j) {
    if (ids[r * topk + j] < 0) continue;
    const uint4* p = reinterpret_cast<const uint4*>(y + (int64_t) (r * topk + j) * N + c);
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      const uint4 v = p[q];
      const uint32_t u[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        s[8 * q + 2 * i] += bf16_lo(u[i]);
        s[8 * q + 2 * i + 1] += bf16_hi(u[i]);
      }
    }
  }
  if (WIDE) {
    float* o = static_cast<float*>(out) + (int64_t) r * ldo + c;
#pragma unroll
    for (int q = 0; q < 4; ++q) *reinterpret_cast<uint4*>(o + 4 * q) = make_uint4(__float_as_uint(s[4 * q]), __float_as_uint(s[4 * q + 1]), __float_as_uint(s[4 * q + 2]), __float_as_uint(s[4 * q + 3]));
  } else {
    uint16_t* o = static_cast<uint16_t*>(out) + (int64_t) r * ldo + c;
#pragma unroll
    for (int q = 0; q < 2; ++q)
      *reinterpret_cast<uint4*>(o + 8 * q) = make_uint4(f32x2_bf16x2(s[8 * q], s[8 * q + 1]), f32x2_bf16x2(s[8 * q + 2], s[8 * q + 3]), f32x2_bf16x2(s[8 * q + 4], s[8 * q + 5]), f32x2_bf16x2(s[8 * q + 6], s[8 * q + 7]));
  }
}

}  // namespace pfx

#ifndef PFX_ON_HOST
// ------------------------------------------------------------------------------------------------------------------------------------------- the launcher
namespace {

template <typename T>
T* pfx_at(tvm::ffi::TensorView t) {                      // the view's first element (a DLPack view may carry its offset in byte_offset)
  return reinterpret_cast<T*>(static_cast<char*>(t.data_ptr()) + t.byte_offset());
}
void pfx_is(tvm::ffi::TensorView t, int code, int bits, std::initializer_list<int64_t> shape, const char* what, int on = 16) {
  using namespace host;
  RuntimeCheck(t.device().device_type == kDLCUDA && (code < 0 || t.dtype().code == code) && t.dtype().bits == bits, what, ": a CUDA tensor of another type");
  RuntimeCheck(t.ndim() == (int) shape.size() && t.is_contiguous(), what, ": other dimensions, or gaps");
  int i = 0;
  for (const int64_t n : shape) {
    RuntimeCheck(t.size(i) == n, what, ": size ", t.size(i), " instead of ", n, " in dimension ", i);
    ++i;
  }
  RuntimeCheck(reinterpret_cast<uintptr_t>(pfx_at<char>(t)) % on == 0, what, ": not on ", on, " bytes");
}
unsigned pfx_sms(int device) {
  static int sms[16] = {};
  if (device < 0 || device >= 16) return 68u;
  if (!sms[device] && cudaDeviceGetAttribute(&sms[device], cudaDevAttrMultiProcessorCount, device) != cudaSuccess) sms[device] = 68;
  return (unsigned) sms[device];
}

int64_t experts_prompt_table_bytes(int64_t rows, int64_t topk, int64_t experts) { return pfx::table_bytes(rows, topk, experts); }

struct PfxArena {                                        // as MarlinExpertBlock holds its experts (NVFP4: w13 = gate | up)
  tvm::ffi::TensorView w13, s13, gs13, w2, s2, gs2;
  int64_t experts() const { return w13.size(0); }
  void check(int64_t K, int64_t I) const {
    const int64_t E = experts();
    pfx_is(w13, -1, 32, {E, K / 16, 4 * I}, "w13");
    pfx_is(s13, -1, 8, {E, K / 16, 2 * I}, "s13");
    pfx_is(gs13, kDLBfloat, 16, {E, 1}, "gs13", 2);
    pfx_is(w2, -1, 32, {E, I / 16, 2 * K}, "w2");
    pfx_is(s2, -1, 8, {E, I / 16, K}, "s2");
    pfx_is(gs2, kDLBfloat, 16, {E, 1}, "gs2", 2);
  }
};

template <bool TWO>
void pfx_run(tvm::ffi::TensorView x, tvm::ffi::TensorView ids, tvm::ffi::TensorView weight, const PfxArena& a, const PfxArena* b, tvm::ffi::TensorView table, tvm::ffi::TensorView h,
             tvm::ffi::TensorView y, tvm::ffi::TensorView out) {
  using namespace host;
  using namespace pfx;
  const int64_t rows = x.size(0), K = x.size(1), topk = ids.size(1), I = a.w2.size(1) * 16, E = a.experts() + (TWO ? b->experts() : 0);
  RuntimeCheck(x.device().device_type == kDLCUDA && x.dtype().code == kDLBfloat && x.dtype().bits == 16 && x.ndim() == 2 && x.stride(1) == 1 && x.stride(0) % 8 == 0, "x: bf16 rows on 16 bytes");
  RuntimeCheck(K % BC == 0 && 2 * I % BC == 0 && I % KS == 0 && a.experts() > 0 && E < 1024 && rows > 0 && rows * topk < (int64_t) 1 << 24, "a shape the kernels are not built for");
  pfx_is(ids, kDLInt, 32, {rows, topk}, "ids", 4);          // read value by value: a slice of a pass may begin anywhere
  pfx_is(weight, kDLFloat, 32, {rows, topk}, "weight", 4);
  a.check(K, I);
  if (TWO) b->check(K, I);
  pfx_is(h, kDLBfloat, 16, {rows * topk, I}, "h");
  pfx_is(y, kDLBfloat, 16, {rows * topk, K}, "y");
  const bool wide = out.dtype().code == kDLFloat && out.dtype().bits == 32;
  RuntimeCheck(out.device().device_type == kDLCUDA && (wide || (out.dtype().code == kDLBfloat && out.dtype().bits == 16)) && out.ndim() == 2 && out.size(0) == rows && out.size(1) == K &&
                   out.stride(1) == 1 && out.stride(0) % 8 == 0, "out: fp32 or bf16 [rows, K]");
  RuntimeCheck(table.is_contiguous() && table.size(0) * (table.dtype().bits / 8) >= table_bytes(rows, topk, E), "table is too small");
  RuntimeCheck(((reinterpret_cast<uintptr_t>(pfx_at<char>(x)) | reinterpret_cast<uintptr_t>(pfx_at<char>(out)) | reinterpret_cast<uintptr_t>(pfx_at<char>(table))) & 15) == 0, "x, out and table on 16 bytes");
  const cudaStream_t st = LaunchKernel::resolve_device(x.device());
  const Tables tb = tables(pfx_at<char>(table), (int) rows, (int) topk, (int) E);
  const auto *px = pfx_at<const uint16_t>(x);
  const auto *pi = pfx_at<const int32_t>(ids);
  const auto *pw = pfx_at<const float>(weight);
  auto *ph = pfx_at<uint16_t>(h), *py = pfx_at<uint16_t>(y);
  const Beside gu = TWO ? Beside{pfx_at<const uint32_t>(b->w13), pfx_at<const uint8_t>(b->s13), pfx_at<const uint16_t>(b->gs13), (int) a.experts()} : Beside{},
               down = TWO ? Beside{pfx_at<const uint32_t>(b->w2), pfx_at<const uint8_t>(b->s2), pfx_at<const uint16_t>(b->gs2), (int) a.experts()} : Beside{};
  const int64_t tiles = rows * topk / BT + E;
  const unsigned sms = pfx_sms((int) x.device().device_id);
  const auto grid = [&](int64_t parts) { return dim3((unsigned) std::min<int64_t>(sms, tiles * parts)); };
  group_kernel<<<dim3(1u + (unsigned) ((rows + GROUP_THREADS / 32 - 1) / (GROUP_THREADS / 32))), dim3(GROUP_THREADS), 4 * (2 * GROUP_THREADS + 3 * 32), st>>>(
      pi, reinterpret_cast<const uint32_t*>(px), x.stride(0) / 2, tb, (int) rows, (int) topk, (int) E, (int) K);
  RuntimeDeviceCheck(cudaGetLastError());
  RuntimeDeviceCheck(cudaFuncSetAttribute(product_kernel<true, TWO>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
  RuntimeDeviceCheck(cudaFuncSetAttribute(product_kernel<false, TWO>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
  product_kernel<true, TWO><<<grid(2 * I / BC), dim3(THREADS), SMEM, st>>>(px, (int64_t) x.stride(0), tb.xmax, pfx_at<const uint32_t>(a.w13), pfx_at<const uint8_t>(a.s13), pfx_at<const uint16_t>(a.gs13),
                                                                         tb, pw, ph, tb.hmax, (int) topk, (int) K, (int) (2 * I), gu);
  product_kernel<false, TWO><<<grid(K / BC), dim3(THREADS), SMEM, st>>>(ph, I, tb.hmax, pfx_at<const uint32_t>(a.w2), pfx_at<const uint8_t>(a.s2), pfx_at<const uint16_t>(a.gs2), tb, pw, py, nullptr,
                                                                       (int) topk, (int) I, (int) K, down);
  RuntimeDeviceCheck(cudaGetLastError());
  if (wide)
    sum_kernel<true><<<dim3((unsigned) rows), dim3((unsigned) (K / 16)), 0, st>>>(pi, py, pfx_at<float>(out), (int64_t) out.stride(0), (int) topk, (int) K);
  else
    sum_kernel<false><<<dim3((unsigned) rows), dim3((unsigned) (K / 16)), 0, st>>>(pi, py, pfx_at<uint16_t>(out), (int64_t) out.stride(0), (int) topk, (int) K);
  RuntimeDeviceCheck(cudaGetLastError());
}

/// out [rows, K] (fp32 or bf16) = for every row the sum over its places with ids >= 0 of weight * W2 (silu(G x) * (U x)): x bf16 [rows, K] (any row stride), ids int32 / weight fp32
/// [rows, topk] (a place with ids < 0 is another card's: neither its weight nor its rows in the caches are touched). ``table``: experts_prompt_table_bytes on 16 bytes; ``h`` bf16
/// [rows * topk, I], ``y`` bf16 [rows * topk, K]: the caches, left with whatever the live pairs wrote. Five launches, no host sync.
void experts_prompt_w4a16(tvm::ffi::TensorView x, tvm::ffi::TensorView ids, tvm::ffi::TensorView weight, tvm::ffi::TensorView w13, tvm::ffi::TensorView s13, tvm::ffi::TensorView gs13,
                          tvm::ffi::TensorView w2, tvm::ffi::TensorView s2, tvm::ffi::TensorView gs2, tvm::ffi::TensorView table, tvm::ffi::TensorView h, tvm::ffi::TensorView y,
                          tvm::ffi::TensorView out) {
  pfx_run<false>(x, ids, weight, PfxArena{w13, s13, gs13, w2, s2, gs2}, nullptr, table, h, y, out);
}

/// The same over TWO arenas: an id below the first one's number of experts is a place of it, from there on one of the second. ``table`` is asked for with the experts of both.
void experts_prompt_w4a16_beside(tvm::ffi::TensorView x, tvm::ffi::TensorView ids, tvm::ffi::TensorView weight, tvm::ffi::TensorView w13, tvm::ffi::TensorView s13, tvm::ffi::TensorView gs13,
                                 tvm::ffi::TensorView w2, tvm::ffi::TensorView s2, tvm::ffi::TensorView gs2, tvm::ffi::TensorView w13_b, tvm::ffi::TensorView s13_b, tvm::ffi::TensorView gs13_b,
                                 tvm::ffi::TensorView w2_b, tvm::ffi::TensorView s2_b, tvm::ffi::TensorView gs2_b, tvm::ffi::TensorView table, tvm::ffi::TensorView h, tvm::ffi::TensorView y,
                                 tvm::ffi::TensorView out) {
  const PfxArena second{w13_b, s13_b, gs13_b, w2_b, s2_b, gs2_b};
  pfx_run<true>(x, ids, weight, PfxArena{w13, s13, gs13, w2, s2, gs2}, &second, table, h, y, out);
}

}  // namespace
#endif
