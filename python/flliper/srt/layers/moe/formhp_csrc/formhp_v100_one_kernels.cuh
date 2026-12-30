// SPDX-License-Identifier: Apache-2.0
// qwen-v100-1223 (FORMHP-V100-ONE): a Tesla V100's expert pass of a decode window in ONE kernel start.
//
// Why. Below 32 rows the pass is four starts (pack, W13 + SwiGLU, W2, reduce), and a start of a recorded graph costs a V100 about 7 us: 27.6 of the 54 us a window of one session
// takes (start 11 of 23.12., PEERGRAPH rows=8), 30 us with not one expert hit. The work in between is small: 2.6 MiB a hit, 3 us of the card's memory.
//
// How. 80 blocks of 16 warps, one a multiprocessor, stay on the card from the first look at the ids to the last output value:
//   1. every block makes the SAME plan for itself, in its shared memory: which lookups this card holds, by expert, up to eight rows of one expert a pack. Nothing depends on the order of an atomic, so
//      nobody has to tell anybody;
//   2. W13 + SwiGLU: twenty pieces a pack (four quarters of the expert, five tiles of 32 columns), piece k by block k mod 80, all sixteen warps on it (two projections, K in eight parts). The rows a
//      pack reads are turned from BF16 into FP16 once, in shared memory;
//   3. one counter in device memory: a block that had a piece adds one when its pieces are stored, and all wait until every such block has. No block can wait for one that is not on the card: there are as
//      many blocks as the card has multiprocessors and each needs one (the caller refuses a card with fewer);
//   4. W2 and the sum over a row's experts: block t computes the 32 output columns t of every row -- 16, 8 or 4 packs at a time, one, two or four warps a pack -- and writes them.
// The last block to leave sets the counters back to zero for the next window.
//
// Arithmetic: that of the grouped kernels (formhp_v100_grouped_kernels.cuh): FP16 weights and rows, FP32 sums, the gate in FP32, the activated row in FP16; from there on FP32 to the end (the four starts
// round W2's result to FP16 once a quarter and once a row).
//
// Fremdprojekte: the weight layout and the mma of 1Cat-vLLM (Apache-2.0) and dnv2003/v100-skinny (MIT), by way of formhp_v100_grouped_kernels.cuh. The one start over persistent blocks is Basalt's way on its
// cards (v0.10.0, MIT, src/kernels/cuda: the expert kernels that stay on the card through their phases); none of its code is here, and nothing there runs on an sm_70.
//
// The source also compiles on the host (-DFORMHP_HOST_SIM, formhp_v100_one_sim.cpp): there the two halves run one after the other for all blocks, which is what the counter enforces on the card.
#ifndef FORMHP_V100_ONE_KERNELS_CUH
#define FORMHP_V100_ONE_KERNELS_CUH

#include "formhp_v100_grouped_kernels.cuh"

#ifndef FORMHP_V100O_MUT
#define FORMHP_V100O_MUT 0  // a planted fault for the host tests: 1 rows of an expert's second pack, 2 the last quarter, 3 packs of a later round, 4 nobody waits, 5 an expert named twice
#endif

namespace formhp_v100o {

using namespace formhp_v100g;

constexpr int kWarps = 16;
constexpr int kThreads = kWarps * 32;
constexpr int kRowsMax = 64;                             // a decode window
constexpr int kLookupsMax = kRowsMax * kRoutes;
constexpr int kSplitK = 8;

// H hidden, IQ intermediate columns of a quarter: 2560 and 160 on the card, 128 and 32 as well in the host simulation
template <int H, int IQ>
struct Shape {
  static constexpr int kBlocks = H / 32;                 // 80: a block an output tile, a block a multiprocessor
  static constexpr int kPieces = kShards * (IQ / 32);    // 20 W13 pieces a pack
  static constexpr int kGroupsW13 = H / 16 / kSplitK;    // 20 groups of 16 K values a warp
  static constexpr int kGroupsW2 = IQ / 16;              // 10 a quarter
  static_assert(H % (16 * kSplitK) == 0 && IQ % 32 == 0, "shape");
};

struct Plan {
  unsigned long long mask[kLocalMax];          // expert -> the rows that ask for it, a bit each
  int first[kLocalMax];                        // packs up to and with this expert
  short loc[kLookupsMax];                      // lookup -> local expert, -1 = not on this card
  short place[kLookupsMax];                    // lookup -> pack * 8 + row of the pack, -1
  short lookup[kLookupsMax * kPack];           // pack * 8 + row -> lookup
  short expert[kLookupsMax];                   // pack -> local expert
  short count[kLookupsMax];                    // pack -> rows
};

template <int H>
struct Work {
  union {
    struct {
      half x[kPack][H];                        // the pack's rows
      float part[2][kSplitK][kPack][32];
      half gate_up[2][kPack][32];
    } a;
    struct {
      float part[kWarps][kPack][32];
      float sum[kRowsMax][32];
    } b;
  };
};

constexpr int kPlanRoom = (sizeof(Plan) + 15) / 16 * 16;
template <int H>
constexpr int kRoom = kPlanRoom + static_cast<int>(sizeof(Work<H>));
static_assert(kRoom<2560> <= 96 * 1024, "one block's shared memory on an sm_70");

__device__ __forceinline__ half bf16_to_half(unsigned bits) { return __float2half_rn(__uint_as_float(bits << 16)); }

// One warp's half of the mma: K groups [begin, end) of sixteen of ONE slot, the pack's rows at a0 / a1 by row(group). Weights are read past the L1 (each value once).
#define FORMHP_V100O_GROUP(SLOT_WEIGHTS, SLOT_SCALES, TILE, TILES, K8, GROUP, ROW_LOAD)                                    \
  {                                                                                                                        \
    const size_t at = (static_cast<size_t>(TILE) * (K8) + (GROUP) * 2) * 32 + packed_col;                                  \
    const unsigned packed0 = __ldcs((SLOT_WEIGHTS) + at);                                                                  \
    const unsigned packed1 = __ldcs((SLOT_WEIGHTS) + at + 32);                                                             \
    const size_t scale_at = (static_cast<size_t>(GROUP) * (TILES) + (TILE)) * 32 + packed_col;                             \
    const half scalar = nvfp4_raw_scale_to_half(__ldcs((SLOT_SCALES) + scale_at), scale_hi, scale_lo);                     \
    const half2 scale = __halves2half2(scalar, scalar);                                                                    \
    half2 decoded[8];                                                                                                      \
    dequant_e2m1x8(packed0, scale, decoded);                                                                               \
    dequant_e2m1x8(packed1, scale, decoded + 4);                                                                           \
    const unsigned* w = reinterpret_cast<const unsigned*>(decoded);                                                        \
    uint4 a0 = make_uint4(0, 0, 0, 0), a1 = make_uint4(0, 0, 0, 0);                                                        \
    if (mma_row < count) { ROW_LOAD }                                                                                      \
    FORMHP_SM70_MMA_8N8K4(accum, a0.x, a0.y, w[0], w[1]);                                                                  \
    FORMHP_SM70_MMA_8N8K4(accum, a0.z, a0.w, w[2], w[3]);                                                                  \
    FORMHP_SM70_MMA_8N8K4(accum, a1.x, a1.y, w[4], w[5]);                                                                  \
    FORMHP_SM70_MMA_8N8K4(accum, a1.z, a1.w, w[6], w[7]);                                                                  \
  }

// where accum[i] of a lane lies in the 8 x 32 result of its warp
__device__ __forceinline__ int out_row(int i, int lane) { return (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1); }
__device__ __forceinline__ int out_col(int i, int lane) { return ((lane >> 2) & 3) * 8 + ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2)); }

// -> packs. Every block comes to the same plan: ids and the expert map are the only things read.
__device__ __forceinline__ int make_plan(Plan& p, const int32_t* __restrict__ ids, const int32_t* __restrict__ g2l, int tokens) {
  const int tid = threadIdx.x, n = tokens * kRoutes;
  if (tid < kLocalMax) p.mask[tid] = 0ULL;
  __syncthreads();
  for (int i = tid; i < n; i += kThreads) {
    const int e = ids[i];
    int loc = -1;
    if (e >= 0 && e < kExperts) {
      const int l = g2l[e];
      if (l >= 0 && l < kLocalMax) loc = l;
    }
    p.loc[i] = static_cast<short>(loc);
    if (loc >= 0) atomicOr(&p.mask[loc], 1ULL << (i / kRoutes));
  }
  __syncthreads();
  if (tid < kLocalMax) p.first[tid] = (__popcll(p.mask[tid]) + kPack - 1) / kPack;
  __syncthreads();
  for (int off = 1; off < kLocalMax; off <<= 1) {  // inclusive scan in place: read all, barrier, add
    const int v = (tid < kLocalMax && tid >= off) ? p.first[tid - off] : 0;
    __syncthreads();
    if (tid < kLocalMax) p.first[tid] += v;
    __syncthreads();
  }
  for (int i = tid; i < n; i += kThreads) {
    const int loc = p.loc[i];
    if (loc < 0) {
      p.place[i] = -1;
      continue;
    }
    const unsigned long long rows = p.mask[loc];
#if FORMHP_V100O_MUT == 1
    const int before = __popcll(rows & ((1ULL << (i / kRoutes)) - 1ULL)) % kPack;  // MUTANT: the ninth row of an expert lands on the first one's place
#else
    const int before = __popcll(rows & ((1ULL << (i / kRoutes)) - 1ULL));  // rows in front of this one that ask for the same expert
#endif
    const int pack = (loc > 0 ? p.first[loc - 1] : 0) + before / kPack, r = before % kPack;
    p.place[i] = static_cast<short>(pack * kPack + r);
    bool again = false;                                                    // a row that names an expert twice (no top-k does): both lookups share the place, the first one's scratch row holds it
    for (int j = i - i % kRoutes; j < i; ++j) again |= p.loc[j] == loc;
#if FORMHP_V100O_MUT == 5
    again = false;                                                         // MUTANT: whoever writes last, in every block another
#endif
    if (again) continue;
    p.lookup[pack * kPack + r] = static_cast<short>(i);
    if (r == 0) {
      const int left = __popcll(rows) - before;
      p.expert[pack] = static_cast<short>(loc);
      p.count[pack] = static_cast<short>(left < kPack ? left : kPack);
    }
  }
  __syncthreads();
  return p.first[kLocalMax - 1];
}

// The block's W13 pieces. -> did it have one
template <int H, int IQ, bool kInterleaved>
__device__ __forceinline__ bool first_half(const Plan& p, Work<H>& s, int packs, const uint16_t* __restrict__ h_bf16, const uint32_t* __restrict__ w13, const uint8_t* __restrict__ c13,
                                           const float* __restrict__ g13, half* __restrict__ inter) {
  using S = Shape<H, IQ>;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int projection = warp / kSplitK, split = warp % kSplitK;
  const int mma_row = (lane & 3) + ((lane & 16) ? 4 : 0), packed_col = ((lane >> 2) & 3) * 8 + mma_row;
  const int pieces = packs * S::kPieces;
  int rows_of = -1;
  for (int k = blockIdx.x; k < pieces; k += S::kBlocks) {
    const int pack = k / S::kPieces, piece = k % S::kPieces, shard = piece / (IQ / 32), q = piece % (IQ / 32);
    const int count = p.count[pack], slot = p.expert[pack] * kShards + shard;
    if (pack != rows_of) {
      rows_of = pack;
      const int eights = count * (H / 8);
#pragma unroll 5
      for (int i = tid; i < eights; i += kThreads) {
        const int r = i / (H / 8), c = i % (H / 8);
        const uint4 v = *reinterpret_cast<const uint4*>(h_bf16 + static_cast<size_t>(p.lookup[pack * kPack + r] / kRoutes) * H + c * 8);
        half2 f[4];
        const unsigned u[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) f[j] = __halves2half2(bf16_to_half(u[j] & 0xffffU), bf16_to_half(u[j] >> 16));
        *reinterpret_cast<uint4*>(&s.a.x[r][c * 8]) = *reinterpret_cast<const uint4*>(f);
      }
      __syncthreads();
    }
    const int tile = kInterleaved ? q * 2 + projection : q + projection * (IQ / 32);
    const uint32_t* weights = w13 + static_cast<size_t>(slot) * (static_cast<size_t>(H) * 2 * IQ / 8);
    const uint8_t* scales = c13 + static_cast<size_t>(slot) * (static_cast<size_t>(H / 16) * 2 * IQ);
    const float global_scale = __ldg(g13 + static_cast<size_t>(slot) * 2 + projection) * 16384.0f;
    const half scale_hi = __float2half_rn(global_scale), scale_lo = __float2half_rn(global_scale - __half2float(scale_hi));
    float accum[8] = {};
    const int begin = split * S::kGroupsW13;
#pragma unroll 5
    for (int g = 0; g < S::kGroupsW13; ++g) {
      FORMHP_V100O_GROUP(weights, scales, tile, 2 * IQ / 32, H / 8, begin + g, {
        a0 = *reinterpret_cast<const uint4*>(&s.a.x[mma_row][(begin + g) * 16]);
        a1 = *reinterpret_cast<const uint4*>(&s.a.x[mma_row][(begin + g) * 16 + 8]);
      })
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) s.a.part[projection][split][out_row(i, lane)][out_col(i, lane)] = accum[i];
    __syncthreads();
    {  // 2 projections x 8 rows x 32 columns = one a thread
      const int pr = tid / (kPack * 32), r = tid / 32 % kPack;
      float v = 0.0f;
#pragma unroll
      for (int u = 0; u < kSplitK; ++u) v += s.a.part[pr][u][r][lane];
      s.a.gate_up[pr][r][lane] = __float2half_rn(v);
    }
    __syncthreads();
    if (tid < count * 32) {
      const int r = tid / 32;
      const half gate = kInterleaved ? s.a.gate_up[lane / 16][r][lane % 16 * 2] : s.a.gate_up[0][r][lane];
      const half up = kInterleaved ? s.a.gate_up[lane / 16][r][lane % 16 * 2 + 1] : s.a.gate_up[1][r][lane];
      const float g = __half2float(gate);
      inter[static_cast<size_t>(p.lookup[pack * kPack + r]) * (kShards * IQ) + shard * IQ + q * 32 + lane] = __hmul(__float2half_rn(g / (1.0f + expf(-g))), up);
    }
    __syncthreads();
  }
  return static_cast<int>(blockIdx.x) < pieces;
}

// The block's 32 output columns of every row.
template <int H, int IQ>
__device__ __forceinline__ void second_half(const Plan& p, Work<H>& s, int packs, int tokens, const half* __restrict__ inter, const uint32_t* __restrict__ w2, const uint8_t* __restrict__ c2,
                                            const float* __restrict__ g2, const float* __restrict__ topk_w, float* __restrict__ out) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, tile = blockIdx.x;
  const int mma_row = (lane & 3) + ((lane & 16) ? 4 : 0), packed_col = ((lane >> 2) & 3) * 8 + mma_row;
  const int cells = tokens * 32;
  for (int i = tid; i < cells; i += kThreads) s.b.sum[i / 32][i % 32] = 0.0f;
  const int each = packs <= kWarps / 4 ? 4 : (packs <= kWarps / 2 ? 2 : 1);  // warps a pack: its four quarters among them
  const int at_once = kWarps / each, quarters = kShards / each;
  __syncthreads();
  for (int base = 0; base < packs; base += at_once) {
    const int pack = base + warp / each;
    float accum[8] = {};
    if (pack < packs) {
      const int count = p.count[pack], loc = p.expert[pack];
      const int lookup = mma_row < count ? p.lookup[pack * kPack + mma_row] : 0;
#if FORMHP_V100O_MUT == 2
      for (int shard = warp % each * quarters, end = shard + (quarters > 1 ? quarters - 1 : 1); shard < end; ++shard) {  // MUTANT: a warp of several quarters leaves its last one out
#else
      for (int shard = warp % each * quarters, end = shard + quarters; shard < end; ++shard) {
#endif
        const int slot = loc * kShards + shard;
        const uint32_t* weights = w2 + static_cast<size_t>(slot) * (static_cast<size_t>(IQ) * H / 8);
        const uint8_t* scales = c2 + static_cast<size_t>(slot) * (static_cast<size_t>(IQ / 16) * H);
        const half* row = inter + static_cast<size_t>(lookup) * (kShards * IQ) + shard * IQ;
        const float global_scale = __ldg(g2 + slot) * 16384.0f;
        const half scale_hi = __float2half_rn(global_scale), scale_lo = __float2half_rn(global_scale - __half2float(scale_hi));
#pragma unroll
        for (int g = 0; g < Shape<H, IQ>::kGroupsW2; ++g) {
          FORMHP_V100O_GROUP(weights, scales, tile, H / 32, IQ / 8, g, {
            a0 = __ldcg(reinterpret_cast<const uint4*>(row + g * 16));
            a1 = __ldcg(reinterpret_cast<const uint4*>(row + g * 16 + 8));
          })
        }
      }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) s.b.part[warp][out_row(i, lane)][out_col(i, lane)] = accum[i];
    __syncthreads();
    for (int i = tid; i < cells; i += kThreads) {
      const int t = i / 32, c = i % 32;
      float v = s.b.sum[t][c];
      for (int j = 0; j < kRoutes; ++j) {
        const int place = p.place[t * kRoutes + j], in_round = (place >> 3) - base;
#if FORMHP_V100O_MUT == 3
        if (place < 0 || in_round < 0) continue;  // MUTANT: a pack of a later round is added from this round's results
#else
        if (place < 0 || in_round < 0 || in_round >= at_once) continue;
#endif
        float y = 0.0f;
        for (int u = 0; u < each; ++u) y += s.b.part[in_round * each + u][place & 7][c];
        v = fmaf(y, __ldg(topk_w + t * kRoutes + j), v);
      }
      s.b.sum[t][c] = v;
    }
    __syncthreads();
  }
  for (int i = tid; i < cells; i += kThreads) out[static_cast<size_t>(i / 32) * H + tile * 32 + i % 32] = s.b.sum[i / 32][i % 32];
}

// One block from the ids to its output columns. words: [0] the blocks whose pieces are stored, [1] those that are through; both zero before and after a window.
template <int H, int IQ, bool kInterleaved>
__device__ __forceinline__ void one_block(Plan& plan, Work<H>& work, const int32_t* __restrict__ ids, const float* __restrict__ topk_w, const int32_t* __restrict__ g2l,
                                          const uint16_t* __restrict__ h_bf16, const uint32_t* __restrict__ w13, const uint8_t* __restrict__ c13, const float* __restrict__ g13,
                                          const uint32_t* __restrict__ w2, const uint8_t* __restrict__ c2, const float* __restrict__ g2, half* __restrict__ inter, int* words, float* __restrict__ out,
                                          int tokens) {
  using S = Shape<H, IQ>;
  const int packs = make_plan(plan, ids, g2l, tokens);
  if (first_half<H, IQ, kInterleaved>(plan, work, packs, h_bf16, w13, c13, g13, inter)) {
    __threadfence();                                                       // every thread's own stores, then one of them says so
    __syncthreads();
    if (threadIdx.x == 0) atomicAdd(&words[0], 1);
  }
#if FORMHP_V100O_MUT != 4  // MUTANT 4: nobody waits
  const int pieces = packs * S::kPieces, expected = pieces < S::kBlocks ? pieces : S::kBlocks;
  if (threadIdx.x == 0) {
    while (*const_cast<volatile int*>(&words[0]) < expected) {
    }
    __threadfence();
  }
#endif
  __syncthreads();
  second_half<H, IQ>(plan, work, packs, tokens, inter, w2, c2, g2, topk_w, out);
  __syncthreads();
  if (threadIdx.x == 0 && atomicAdd(&words[1], 1) == S::kBlocks - 1) {     // everybody is past the wait
    words[0] = 0;
    words[1] = 0;
  }
}

#ifndef FORMHP_HOST_SIM
template <int H, int IQ, bool kInterleaved>
__global__ void one_kernel(const int32_t* __restrict__ ids, const float* __restrict__ topk_w, const int32_t* __restrict__ g2l, const uint16_t* __restrict__ h_bf16, const uint32_t* __restrict__ w13,
                           const uint8_t* __restrict__ c13, const float* __restrict__ g13, const uint32_t* __restrict__ w2, const uint8_t* __restrict__ c2, const float* __restrict__ g2,
                           half* __restrict__ inter, int* words, float* __restrict__ out, int tokens) {
  extern __shared__ __align__(16) unsigned char room[];                    // kRoom<H> bytes: more than a V100 gives a block without being asked (48 KiB)
  one_block<H, IQ, kInterleaved>(*reinterpret_cast<Plan*>(room), *reinterpret_cast<Work<H>*>(room + kPlanRoom), ids, topk_w, g2l, h_bf16, w13, c13, g13, w2, c2, g2, inter, words, out, tokens);
}
#endif

}  // namespace formhp_v100o
#endif
