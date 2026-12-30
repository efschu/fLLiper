// SPDX-License-Identifier: Apache-2.0
// formhp-v100grouped-1110 (K1a): GROUPED NVFP4 decode kernels for a Tesla V100 (sm_70): the weights of an expert are read ONCE per pack of up to 8 lookups
// instead of once per lookup.
//
// Why. The decode kernel of formhp_v100_moe_launch.cu streams the whole expert quarter for EVERY lookup (one block = one route, the mma m8n8k4 has one
// real A row of eight, `mma_row == 0`). Measured on the V100 (7xc3c, n=336 windows): compute = 1.34 ms + 3.45 us per V100 lookup, i.e. ~800 GB/s per
// lookup = the HBM floor of ONE read of the expert per lookup; the cost grows linearly with the lookups (T=256: ~95 ms). The same expert is hit by many rows
// of a big bucket, so reading it once per pack of 8 rows (A = 8 real rows) cuts the traffic by the reuse factor.
//
// Fremdprojekt: the kernel bodies derive from 1Cat-vLLM (https://github.com/1CatAI/1Cat-vLLM, Apache-2.0)
// csrc/sm70_turbomind/ops/nvfp4_grouped_decode_sm70.cu (plan_kernel / w13_kernel / w2_kernel: packs of kPack rows per expert, one mma m8n8k4 with 8 real
// A rows; weight layout from dnv2003/v100-skinny, MIT) and from our formhp_v100_moe_launch.cu (the raw-scale path nvfp4_raw_scale_to_half, copied from
// 1Cat's mxfp4_qpn_m1_sm70.cu). What changed against 1Cat's grouped op:
//   * ROW SCALES: raw e4m3 codes + the fp32 global of the slot (1Cat's grouped op takes fp16 scales);
//   * the plan works on EXPERT level for up to kMaxLookups = 2560 lookups (T <= 256 rows x top-10), no 513 x 20 shared group table: the ordinal of a
//     lookup inside its expert (integer atomics) and an inclusive scan over the experts' pack counts give the pack index;
//   * the plan kernel also converts the bf16 activation rows to fp16 (other CTAs, one start) and counts valid lookups / packs (optional stats);
//   * the four quarters of an expert (the TP4 split: slot = local expert * 4 + shard) are grid.x of W13 (inter row = [4 x 160] = 640 intermediate columns of
//     one lookup); W2 loops the four quarters of a pack and sums over K = 640 in ONE fp32 register (the TP all-reduce without an intermediate rounding);
//   * grid-stride over the packs (the grid is a fixed width), the loop bound is the device-side pack count *total, clamped to the buffer capacity;
//   * reduce: out[t] = sum over the token's VALID lookups in the fixed order j = 0..9, fp32 (deterministic order).
// The unmodified source also compiles on the host (-DFORMHP_HOST_SIM, formhp_v100_grouped_sim.cpp): CPU tests run the REAL plan / W13 / W2 / reduce logic.
//
// Mutants for the CPU tests (-DFORMHP_V100G_MUT=n, test builds only): 1 kPack 9, 2 plan without g2l, 3 plan without the id < 0 guard, 4 reduce ignores
// lk_valid, 5 W2 sums three quarters.
#ifndef FORMHP_V100_GROUPED_KERNELS_CUH
#define FORMHP_V100_GROUPED_KERNELS_CUH

#ifndef FORMHP_HOST_SIM
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#endif

#ifndef FORMHP_V100G_MUT
#define FORMHP_V100G_MUT 0
#endif

namespace formhp_v100g {

constexpr int kRoutes = 10;       // Qwen3.8 top-10
constexpr int kExperts = 512;     // global experts
constexpr int kShards = 4;        // TP4 quarters of an expert (slot = local * 4 + shard)
constexpr int kLocalMax = 128;    // local experts per layer view (512 slots / 4 shards)
constexpr int kMaxLookups = 2560; // 256 rows x top-10 = formhp_rows.DOOR_ADAPTER_MAX_ROWS x 10
#if FORMHP_V100G_MUT == 1
constexpr int kPack = 9;          // MUTANT: the A operand of an m8n8k4 has 8 rows
#else
constexpr int kPack = 8;          // lookups per pack = A rows of one m8n8k4
#endif

__device__ __forceinline__ void dequant_e2m1x8(unsigned packed, half2 scale, half2 out[4]) {
  constexpr unsigned kSign = 0x80008000u;
  constexpr unsigned kExponentMantissa = 0x0e000e00u;
  unsigned values[4];
  values[0] = ((packed << 12) & kSign) | ((packed << 9) & kExponentMantissa);
  values[1] = ((packed << 8) & kSign) | ((packed << 5) & kExponentMantissa);
  values[2] = ((packed << 4) & kSign) | ((packed << 1) & kExponentMantissa);
  values[3] = (packed & kSign) | ((packed >> 3) & kExponentMantissa);
#pragma unroll
  for (int index = 0; index < 4; ++index) {
    out[index] = __hmul2(*reinterpret_cast<const half2*>(&values[index]), scale);
  }
}

#ifndef FORMHP_HOST_SIM
#define FORMHP_SM70_MMA_8N8K4(C, A0, A1, B0, B1)                                       \
  asm volatile(                                                                        \
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "                               \
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "                                \
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"                                                   \
      : "+f"(C[0]), "+f"(C[1]), "+f"(C[2]), "+f"(C[3]), "+f"(C[4]), "+f"(C[5]),        \
        "+f"(C[6]), "+f"(C[7])                                                         \
      : "r"(A0), "r"(A1), "r"(B0), "r"(B1))
#endif

__device__ __forceinline__ half nvfp4_raw_scale_to_half(uint8_t scale_code, half scale_hi, half scale_lo) {
  const unsigned half_bits = (static_cast<unsigned>(scale_code) << 7U) + 0x2000U;
  const half raw_scale = *reinterpret_cast<const half*>(&half_bits);
  const half correction = __hmul(raw_scale, scale_lo);
  return __hfma(raw_scale, scale_hi, correction);
}

// ------------------------------------------------------------------------------------------------------------------------------ plan
// Block 0: the plan of ONE layer call. Lookup i = t * 10 + j (ids[i] = global expert id of row t, route j). A lookup is VALID iff 0 <= id < 512 and the
// layer's g2l row maps it to a local expert 0 <= loc < kLocalMax (foreign ids / -1 masked verify lanes are never packed and never read g2l out of range).
// Per local expert the valid lookups get ordinals (integer atomics: the order inside a pack is immaterial, every row of a pack is computed independently);
// pack index = (first pack of the expert) + ordinal / kPack, the first pack of an expert from the inclusive scan of the experts' pack counts.
//   rows[pack * kPack + r] = lookup index of row r; experts[pack] = local expert; sizes[pack] = rows in the pack (1..kPack); *total = packs;
//   lk_valid[i] = 1 for a packed lookup (the reduce reads only those); stats (optional): [0] += packs, [1] += valid lookups, [2] += 1 (calls).
// Blocks 1..: bf16 -> fp16 of the tokens x hidden activation rows (grid-stride). blockDim.x must be >= kLocalMax.
__global__ void plan_kernel(const int32_t* __restrict__ ids, const int32_t* __restrict__ g2l, const uint16_t* __restrict__ h_bf16, half* __restrict__ x16,
                            int32_t* __restrict__ rows, int32_t* __restrict__ experts, int32_t* __restrict__ sizes, int32_t* __restrict__ total,
                            int32_t* __restrict__ lk_valid, unsigned long long* __restrict__ stats, int tokens, int hidden) {
  if (blockIdx.x != 0) {
    const long n = static_cast<long>(tokens) * hidden;
    const long stride = static_cast<long>(gridDim.x - 1) * blockDim.x;
    for (long i = static_cast<long>(blockIdx.x - 1) * blockDim.x + threadIdx.x; i < n; i += stride) {
      const uint32_t bits = static_cast<uint32_t>(h_bf16[i]) << 16;
      x16[i] = __float2half_rn(__uint_as_float(bits));
    }
    return;
  }
  __shared__ int counts[kLocalMax];
  __shared__ int scan[kLocalMax];
  __shared__ int s_loc[kMaxLookups];
  __shared__ int s_ord[kMaxLookups];
  const int tid = threadIdx.x, bd = blockDim.x;
  const int n = tokens * kRoutes;
  for (int e = tid; e < kLocalMax; e += bd) counts[e] = 0;
  __syncthreads();
  for (int i = tid; i < n; i += bd) {
    const int e = ids[i];
    int loc = -1;
#if FORMHP_V100G_MUT == 3
    if (e < kExperts) {  // MUTANT: no id < 0 guard (reads g2l[-1])
#else
    if (e >= 0 && e < kExperts) {
#endif
#if FORMHP_V100G_MUT == 2
      const int l = e + 0 * g2l[0];  // MUTANT: the global id as the local expert (no g2l; g2l[0] only keeps the parameter used)
#else
      const int l = g2l[e];
#endif
      if (l >= 0 && l < kLocalMax) loc = l;
    }
    s_loc[i] = loc;
    lk_valid[i] = loc >= 0 ? 1 : 0;
    s_ord[i] = loc >= 0 ? atomicAdd(&counts[loc], 1) : 0;
  }
  __syncthreads();
  for (int e = tid; e < kLocalMax; e += bd) scan[e] = (counts[e] + kPack - 1) / kPack;
  __syncthreads();
  for (int off = 1; off < kLocalMax; off <<= 1) {  // inclusive scan, in place: read all, barrier, write all
    int v = 0;
    if (tid < kLocalMax && tid >= off) v = scan[tid - off];
    __syncthreads();
    if (tid < kLocalMax) scan[tid] += v;
    __syncthreads();
  }
  for (int i = tid; i < n; i += bd) {
    const int loc = s_loc[i];
    if (loc < 0) continue;
    const int ord = s_ord[i], cnt = counts[loc];
    const int pack = scan[loc] - (cnt + kPack - 1) / kPack + ord / kPack;
    const int r = ord % kPack;
    rows[pack * kPack + r] = i;
    if (r == 0) {
      experts[pack] = loc;
      sizes[pack] = (cnt - ord) < kPack ? (cnt - ord) : kPack;
    }
  }
  if (tid == 0) {
    *total = scan[kLocalMax - 1];
    if (stats != nullptr) {
      unsigned long long valid = 0;
      for (int e = 0; e < kLocalMax; ++e) valid += static_cast<unsigned long long>(counts[e]);
      atomicAdd(stats + 0, static_cast<unsigned long long>(scan[kLocalMax - 1]));
      atomicAdd(stats + 1, valid);
      atomicAdd(stats + 2, 1ULL);
    }
  }
}

// ------------------------------------------------------------------------------------------------------------------------------ W13 + SwiGLU
// grid (kShards * kIQ / 32, packs in flight), block 256 = 8 warps = 2 projections x 4 split-K warps. Block x = (shard, tile of that shard's kIQ intermediate
// columns); loop = grid-stride over the packs (*total, clamped to packs_max). Per pack: the weights of slot (loc * 4 + shard) are streamed once, A = the
// pack's rows (mma_row < count), the 4 split-K partials per (projection, row, col) meet in shared memory, SwiGLU in fp32 with the fp16 roundings of 1Cat
// (gate / up rounded, activated rounded, product rounded), written to inter[lookup][shard * kIQ + tile * 32 + col] (a row of kShards * kIQ columns).
template <int kH, int kIQ, bool kInterleaved>
__global__ void grouped_w13_kernel(const half* __restrict__ x16, const uint32_t* __restrict__ weights, const uint8_t* __restrict__ scale_codes,
                                   const float* __restrict__ global_scales, const int32_t* __restrict__ rows, const int32_t* __restrict__ experts,
                                   const int32_t* __restrict__ sizes, const int32_t* __restrict__ total, half* __restrict__ inter, int packs_max) {
  constexpr int kSplitK = 4;
  constexpr int kOutput = 2 * kIQ;
  constexpr int kTilesN32 = kOutput / 32;
  constexpr int kTilesQ = kIQ / 32;
  constexpr int kGroupsK16 = kH / 16;
  constexpr int kGroupsPerWarp = kGroupsK16 / kSplitK;
  static_assert(kIQ % 32 == 0 && kH % (16 * kSplitK) == 0, "shape");
  __shared__ float partials[2][kSplitK][kPack][32];
  __shared__ half projected[2][kPack][32];

  const int shard = blockIdx.x / kTilesQ;
  const int qtile = blockIdx.x % kTilesQ;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int projection = warp / kSplitK;
  const int split = warp % kSplitK;
  const int tile = kInterleaved ? qtile * 2 + projection : qtile + projection * kTilesQ;
  const int quad = (lane >> 2) & 3;
  const int mma_row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int packed_col = quad * 8 + mma_row;
  const int group_begin = split * kGroupsPerWarp;
  int n_packs = __ldg(total);
  n_packs = n_packs < 0 ? 0 : (n_packs > packs_max ? packs_max : n_packs);

  for (int pack = blockIdx.y; pack < n_packs; pack += gridDim.y) {
    const int count = __ldg(sizes + pack);
    const int slot = __ldg(experts + pack) * kShards + shard;
    const int route = mma_row < count ? __ldg(rows + pack * kPack + mma_row) : 0;
    float accum[8] = {};
    {
      const size_t words_per_slot = static_cast<size_t>(kH) * kOutput / 8;
      const uint32_t* slot_weights = weights + static_cast<size_t>(slot) * words_per_slot;
      const size_t scales_per_slot = static_cast<size_t>(kH / 16) * kOutput;
      const uint8_t* slot_scale_codes = scale_codes + static_cast<size_t>(slot) * scales_per_slot;
      const half* input_row = x16 + static_cast<size_t>(route / kRoutes) * kH;
      const float global_scale = __ldg(global_scales + static_cast<size_t>(slot) * 2 + projection) * 16384.0f;
      const half scale_hi = __float2half_rn(global_scale);
      const half scale_lo = __float2half_rn(global_scale - __half2float(scale_hi));

#pragma unroll 4
      for (int group = group_begin; group < group_begin + kGroupsPerWarp; ++group) {
        const size_t tile_group_base = (static_cast<size_t>(tile) * (kH / 8) + group * 2) * 32 + packed_col;
        const unsigned packed0 = __ldcs(slot_weights + tile_group_base);
        const unsigned packed1 = __ldcs(slot_weights + tile_group_base + 32);
        const size_t scale_index = (static_cast<size_t>(group) * kTilesN32 + tile) * 32 + packed_col;
        const half scalar = nvfp4_raw_scale_to_half(__ldg(slot_scale_codes + scale_index), scale_hi, scale_lo);
        const half2 scale = __halves2half2(scalar, scalar);
        half2 decoded[8];
        dequant_e2m1x8(packed0, scale, decoded);
        dequant_e2m1x8(packed1, scale, decoded + 4);
        const unsigned* b = reinterpret_cast<const unsigned*>(decoded);

        uint4 input01 = make_uint4(0, 0, 0, 0);
        uint4 input23 = make_uint4(0, 0, 0, 0);
        if (mma_row < count) {
          input01 = *reinterpret_cast<const uint4*>(input_row + group * 16);
          input23 = *reinterpret_cast<const uint4*>(input_row + group * 16 + 8);
        }
        FORMHP_SM70_MMA_8N8K4(accum, input01.x, input01.y, b[0], b[1]);
        FORMHP_SM70_MMA_8N8K4(accum, input01.z, input01.w, b[2], b[3]);
        FORMHP_SM70_MMA_8N8K4(accum, input23.x, input23.y, b[4], b[5]);
        FORMHP_SM70_MMA_8N8K4(accum, input23.z, input23.w, b[6], b[7]);
      }
    }

#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int r = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
      const int c = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
      partials[projection][split][r][quad * 8 + c] = accum[i];
    }
    __syncthreads();
    for (int idx = threadIdx.x; idx < 2 * kPack * 32; idx += blockDim.x) {
      const int p = idx / (kPack * 32), r = idx / 32 % kPack, c = idx % 32;
      float value = 0.0f;
#pragma unroll
      for (int k_warp = 0; k_warp < kSplitK; ++k_warp) value += partials[p][k_warp][r][c];
      projected[p][r][c] = __float2half_rn(value);
    }
    __syncthreads();
    for (int idx = threadIdx.x; idx < count * 32; idx += blockDim.x) {
      const int r = idx / 32, c = idx % 32;
      const int p = kInterleaved ? c / 16 : 0;
      const int pc = kInterleaved ? c % 16 * 2 : c;
      const half gate = projected[p][r][pc];
      const half up = kInterleaved ? projected[p][r][pc + 1] : projected[1][r][c];
      const float gate_f = __half2float(gate);
      const half activated = __float2half_rn(gate_f / (1.0f + expf(-gate_f)));
      const int lookup = __ldg(rows + pack * kPack + r);
      inter[static_cast<size_t>(lookup) * (kShards * kIQ) + shard * kIQ + qtile * 32 + c] = __hmul(activated, up);
    }
    __syncthreads();  // the next pack of this block rewrites `partials` / `projected`
  }
}

// ------------------------------------------------------------------------------------------------------------------------------ W2
// grid (kH / 32 output tiles, packs in flight / kWarps), block 128 = 4 warps, ONE PACK PER WARP (grid-stride over packs). Per pack: the four quarters of the
// expert (slot loc * 4 + s) are streamed once each and their K = kIQ products are summed into ONE fp32 register (K = 4 * kIQ = the full intermediate), then ONE fp16
// rounding per lookup and column -> routed[lookup][tile * 32 + col]. No block barrier (the warps are independent).
template <int kH, int kIQ>
__global__ void grouped_w2_kernel(const half* __restrict__ inter, const uint32_t* __restrict__ weights, const uint8_t* __restrict__ scale_codes,
                                  const float* __restrict__ global_scales, const int32_t* __restrict__ rows, const int32_t* __restrict__ experts,
                                  const int32_t* __restrict__ sizes, const int32_t* __restrict__ total, half* __restrict__ routed, int packs_max) {
  constexpr int kWarps = 4;
  constexpr int kTilesN32 = kH / 32;
  constexpr int kGroupsK16 = kIQ / 16;
  static_assert(kIQ % 16 == 0 && kH % 32 == 0, "shape");
#if FORMHP_V100G_MUT == 5
  constexpr int kQuarters = 3;  // MUTANT: the fourth quarter is never summed
#else
  constexpr int kQuarters = kShards;
#endif
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int tile = blockIdx.x;
  const int quad = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int packed_col = quad * 8 + r;
  int n_packs = __ldg(total);
  n_packs = n_packs < 0 ? 0 : (n_packs > packs_max ? packs_max : n_packs);

  for (int pack = blockIdx.y * kWarps + warp; pack < n_packs; pack += gridDim.y * kWarps) {
    const int count = __ldg(sizes + pack);
    const int loc = __ldg(experts + pack);
    const int route = r < count ? __ldg(rows + pack * kPack + r) : 0;
    float accum[8] = {};
    for (int shard = 0; shard < kQuarters; ++shard) {
      const int slot = loc * kShards + shard;
      const size_t words_per_slot = static_cast<size_t>(kIQ) * kH / 8;
      const uint32_t* slot_weights = weights + static_cast<size_t>(slot) * words_per_slot;
      const size_t scales_per_slot = static_cast<size_t>(kIQ / 16) * kH;
      const uint8_t* slot_scale_codes = scale_codes + static_cast<size_t>(slot) * scales_per_slot;
      const half* input_row = inter + static_cast<size_t>(route) * (kShards * kIQ) + shard * kIQ;
      const float global_scale = __ldg(global_scales + slot) * 16384.0f;
      const half scale_hi = __float2half_rn(global_scale);
      const half scale_lo = __float2half_rn(global_scale - __half2float(scale_hi));

#pragma unroll
      for (int group = 0; group < kGroupsK16; ++group) {
        const size_t tile_group_base = (static_cast<size_t>(tile) * (kIQ / 8) + group * 2) * 32 + packed_col;
        const unsigned packed0 = __ldcs(slot_weights + tile_group_base);
        const unsigned packed1 = __ldcs(slot_weights + tile_group_base + 32);
        const size_t scale_index = (static_cast<size_t>(group) * kTilesN32 + tile) * 32 + packed_col;
        const half scalar = nvfp4_raw_scale_to_half(__ldg(slot_scale_codes + scale_index), scale_hi, scale_lo);
        const half2 scale = __halves2half2(scalar, scalar);
        half2 decoded[8];
        dequant_e2m1x8(packed0, scale, decoded);
        dequant_e2m1x8(packed1, scale, decoded + 4);
        const unsigned* b = reinterpret_cast<const unsigned*>(decoded);

        uint4 input01 = make_uint4(0, 0, 0, 0);
        uint4 input23 = make_uint4(0, 0, 0, 0);
        if (r < count) {
          input01 = *reinterpret_cast<const uint4*>(input_row + group * 16);
          input23 = *reinterpret_cast<const uint4*>(input_row + group * 16 + 8);
        }
        FORMHP_SM70_MMA_8N8K4(accum, input01.x, input01.y, b[0], b[1]);
        FORMHP_SM70_MMA_8N8K4(accum, input01.z, input01.w, b[2], b[3]);
        FORMHP_SM70_MMA_8N8K4(accum, input23.x, input23.y, b[4], b[5]);
        FORMHP_SM70_MMA_8N8K4(accum, input23.z, input23.w, b[6], b[7]);
      }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int row = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
      const int c = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
      if (row < count) {
        const int lookup = __ldg(rows + pack * kPack + row);
        routed[static_cast<size_t>(lookup) * kH + tile * 32 + quad * 8 + c] = __float2half_rn(accum[i]);
      }
    }
  }
}

// ------------------------------------------------------------------------------------------------------------------------------ reduce
// grid (ceil(kH / 256), tokens), block 256: out[t][col] = sum over the token's VALID lookups j = 0..9 (fixed order) of routed[t * 10 + j][col] * w[t * 10 + j], fp32.
template <int kH>
__global__ void grouped_reduce_kernel(const half* __restrict__ routed, const float* __restrict__ topk_w, const int32_t* __restrict__ lk_valid,
                                      float* __restrict__ out) {
  const int token = blockIdx.y;
  const int col = blockIdx.x * 256 + threadIdx.x;
  if (col >= kH) return;
  float acc = 0.0f;
#pragma unroll
  for (int j = 0; j < kRoutes; ++j) {
    const int lookup = token * kRoutes + j;
#if FORMHP_V100G_MUT == 4
    if (lk_valid != nullptr || true) {  // MUTANT: a foreign lookup contributes whatever its routed row holds
#else
    if (__ldg(lk_valid + lookup) != 0) {
#endif
      acc = fmaf(__half2float(routed[static_cast<size_t>(lookup) * kH + col]), __ldg(topk_w + lookup), acc);
    }
  }
  out[static_cast<size_t>(token) * kH + col] = acc;
}

}  // namespace formhp_v100g

#endif  // FORMHP_V100_GROUPED_KERNELS_CUH
