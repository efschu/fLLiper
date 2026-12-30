// SPDX-License-Identifier: Apache-2.0
// formhp-v100-launches-1107: ONE kernel start per decode stage over ALL virtual tokens of a Tesla V100 (sm_70) expert pass.
//
// Why. The V100 round time hangs on the FIXED number of kernel starts in the captured CUDA graph (~7.4 us each, measured by another
// seat), not on rows or hits: 1Cat-vLLM's raw NVFP4 ops (nvfp4_moe_qpn_raw_w13_swiglu_batch_sm70_out / nvfp4_moe_qpn_raw_w2_reduce_sm70_out)
// only accept M in {4, 8, 16} (W13) and 1..16 (W2) virtual tokens per call, so a bucket of T tokens (4 * T virtual tokens) needs
// 2 + 2 * ceil(4 * T / 8) starts per layer. The kernels themselves are per-route / per-virtual-token independent (a block owns ONE
// route / ONE group of ten routes); only the host wrappers cap the count. This file launches the same arithmetic over all groups at once.
//
// Fremdprojekt: the kernel BODIES below are copied from 1Cat-vLLM v1.5.x (https://github.com/1CatAI/1Cat-vLLM, Apache-2.0)
// csrc/sm70_turbomind/ops/mxfp4_qpn_m1_sm70.cu (nvfp4_qpn_w13_swiglu_batch_sm70_kernel<kSplitK, kInterleaved, kRawScale=true> and
// nvfp4_qpn_w2_reduce_sm70_kernel<kRawScale=true>, dequant_e2m1x8, nvfp4_raw_scale_to_half; its layout derives from dnv2003/v100-skinny,
// MIT). Per route / per group the arithmetic is that of 1Cat's M=8 instance (split-K 4, fp32 accumulation, the same fp16 roundings), i.e. identical
// to the chunk-8 path for every full chunk. NOT identical: 1Cat's M=4 tail chunk of the chunk-8 loop runs split-K 5 and its M=16 instance (mode chunk16)
// split-K 1 -- other fp32 summation orders over the same K, equal only within tolerance. What changed:
//   * the route / group index is a loop variable (grid-stride over blockIdx.y), not blockIdx.y itself, so a FIXED small grid covers any
//     number of groups;
//   * the loop bound is the number of OCCUPIED groups, read on the device from the pack kernel's gmeta (start + count of the last token) and clamped
//     to [0, groups_total] (the bucket's G): the groups beyond it hold only -1 ids (the pack kernel puts the occupied ones in front) and are never
//     visited, a corrupt gmeta can never walk past the bucket's buffers;
//   * no tokens in {4, 8, 16} restriction. Everything else (shapes, dtypes) is checked by the Python caller.
// Gap proven against the existing projects: 1Cat's own wrappers refuse M outside 4/8/16 (TORCH_CHECK "expected exact M4/M8/M16"); no
// grouped / persistent NVFP4 raw-scale op for sm_70 exists in 1Cat, TurboMind (needs the E512/K2560 prepared scale tensor, no raw codes),
// Marlin (sm_80+), vLLM fused_moe / moe_wna16 (no NVFP4) or ggml-MMQ (no NVFP4 e4m3 block scales).
//
// C ABI (ctypes), launched on the stream the caller passes (torch's current stream: capturable, no side stream, no sync).
//   int formhp_v100_launch_abi(void)                                                         -> 1
//   int formhp_v100_w13_all(x, w13, c13, g13, ids, inter, gmeta_last, interleaved, grid_groups, groups_total, stream)
//   int formhp_v100_w2_all (inter, w2, c2, g2, ids, wv, vout, gmeta_last, grid_groups, groups_total, stream)
// gmeta_last = device pointer to the LAST token's (start, count) int32 pair of the pack kernel's gmeta. grid_groups = groups in flight
// (grid.y = grid_groups * 10 routes for W13, grid_groups for W2); any value >= 1 is correct, it only sets the parallel width.
// groups_total = G of the bucket (4 * T): the upper bound of the loop whatever gmeta says.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace {

constexpr int kRoutesPerGroup = 10;  // Qwen3.8 top-10: one virtual token = 10 routes sharing one input row
constexpr int kExperts = 512;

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

#define FORMHP_SM70_MMA_8N8K4(C, A0, A1, B0, B1)                                       \
  asm volatile(                                                                        \
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "                               \
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "                                \
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"                                                   \
      : "+f"(C[0]), "+f"(C[1]), "+f"(C[2]), "+f"(C[3]), "+f"(C[4]), "+f"(C[5]),        \
        "+f"(C[6]), "+f"(C[7])                                                         \
      : "r"(A0), "r"(A1), "r"(B0), "r"(B1))

__device__ __forceinline__ half nvfp4_raw_scale_to_half(uint8_t scale_code, half scale_hi, half scale_lo) {
  const unsigned half_bits = (static_cast<unsigned>(scale_code) << 7U) + 0x2000U;
  const half raw_scale = *reinterpret_cast<const half*>(&half_bits);
  const half correction = __hmul(raw_scale, scale_lo);
  return __hfma(raw_scale, scale_hi, correction);
}

// groups the pack kernel occupied: gmeta[T-1] = (start, count) of the last token; groups are back to back, occupied ones first.
__device__ __forceinline__ int occupied_groups(const int32_t* __restrict__ gmeta_last, int groups_total) {
  const int n = __ldg(gmeta_last) + __ldg(gmeta_last + 1);
  return n < 0 ? 0 : (n > groups_total ? groups_total : n);
}

// ------------------------------------------------------------------------------------------------------------ W13 + SwiGLU
// One route per loop step; block (tile 0..4, split-K warps x 2 projections). Same body as 1Cat's nvfp4_qpn_w13_swiglu_batch_sm70_kernel<kSplitK,
// kInterleaved, true>; `route` comes from the grid-stride loop and the loop ends at the occupied groups.
template <int kSplitK, bool kInterleaved>
__global__ void v100_w13_swiglu_all_kernel(const half* __restrict__ input, const uint32_t* __restrict__ weights,
                                           const uint8_t* __restrict__ scale_codes,
                                           const float* __restrict__ global_scales,
                                           const int32_t* __restrict__ expert_ids, half* __restrict__ output,
                                           const int32_t* __restrict__ gmeta_last, int groups_total) {
  constexpr int kInput = 2560;
  constexpr int kOutput = 320;
  constexpr int kIntermediate = 160;
  constexpr int kTilesN32 = kOutput / 32;
  constexpr int kGroupsK16 = kInput / 16;
  __shared__ float partials[2][kSplitK][32];
  __shared__ half projected[2][32];

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int projection = warp / kSplitK;
  const int split = warp % kSplitK;
  const int tile = kInterleaved ? blockIdx.x * 2 + projection : blockIdx.x + projection * (kIntermediate / 32);
  const int quadpair = (lane >> 2) & 3;
  const int mma_row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int packed_col = ((lane >> 2) & 3) * 8 + (lane & 3) + ((lane & 16) ? 4 : 0);
  constexpr int kGroupsPerWarp = kGroupsK16 / kSplitK;
  const int group_begin = split * kGroupsPerWarp;
  const int routes = occupied_groups(gmeta_last, groups_total) * kRoutesPerGroup;

  for (int route = blockIdx.y; route < routes; route += gridDim.y) {
    const int expert = __ldg(expert_ids + route);
    float accum[8] = {};
    if (expert >= 0 && expert < kExperts) {
      const size_t words_per_expert = static_cast<size_t>(kInput) * kOutput / 8;
      const uint32_t* expert_weights = weights + static_cast<size_t>(expert) * words_per_expert;
      const size_t scales_per_expert = static_cast<size_t>(kInput / 16) * kOutput;
      const uint8_t* expert_scale_codes = scale_codes + static_cast<size_t>(expert) * scales_per_expert;
      const half* input_row = input + static_cast<size_t>(route / kRoutesPerGroup) * kInput;
      const float global_scale = __ldg(global_scales + static_cast<size_t>(expert) * 2 + projection) * 16384.0f;
      const half scale_hi = __float2half_rn(global_scale);
      const half scale_lo = __float2half_rn(global_scale - __half2float(scale_hi));

#pragma unroll 4
      for (int group = group_begin; group < group_begin + kGroupsPerWarp; ++group) {
        const size_t tile_group_base = (static_cast<size_t>(tile) * (kInput / 8) + group * 2) * 32 + packed_col;
        const unsigned packed0 = __ldcs(expert_weights + tile_group_base);
        const unsigned packed1 = __ldcs(expert_weights + tile_group_base + 32);
        const size_t scale_index = (static_cast<size_t>(group) * kTilesN32 + tile) * 32 + packed_col;
        const half scalar = nvfp4_raw_scale_to_half(__ldg(expert_scale_codes + scale_index), scale_hi, scale_lo);
        const half2 scale = __halves2half2(scalar, scalar);
        half2 decoded[8];
        dequant_e2m1x8(packed0, scale, decoded);
        dequant_e2m1x8(packed1, scale, decoded + 4);
        const unsigned* b = reinterpret_cast<const unsigned*>(decoded);

        uint4 input01 = make_uint4(0, 0, 0, 0);
        uint4 input23 = make_uint4(0, 0, 0, 0);
        if (mma_row == 0) {
          input01 = *reinterpret_cast<const uint4*>(input_row + group * 16);
          input23 = *reinterpret_cast<const uint4*>(input_row + group * 16 + 8);
        }
        const unsigned* a0 = reinterpret_cast<const unsigned*>(&input01);
        const unsigned* a1 = reinterpret_cast<const unsigned*>(&input23);
        FORMHP_SM70_MMA_8N8K4(accum, a0[0], a0[1], b[0], b[1]);
        FORMHP_SM70_MMA_8N8K4(accum, a0[2], a0[3], b[2], b[3]);
        FORMHP_SM70_MMA_8N8K4(accum, a1[0], a1[1], b[4], b[5]);
        FORMHP_SM70_MMA_8N8K4(accum, a1[2], a1[3], b[6], b[7]);
      }
    }

    if ((lane & 17) == 0) {
#pragma unroll
      for (int pair = 0; pair < 2; ++pair) {
#pragma unroll
        for (int offset = 0; offset < 2; ++offset) {
          const int index = pair * 4 + offset;
          const int output_col = offset | (((lane >> 1) & 1) << 1) | (pair << 2);
          if constexpr (kSplitK == 1) {
            projected[projection][quadpair * 8 + output_col] = __float2half(accum[index]);
          } else {
            partials[projection][split][quadpair * 8 + output_col] = accum[index];
          }
        }
      }
    }
    __syncthreads();

    if constexpr (kSplitK > 1) {
      if (warp < 2) {
        float value = 0.0f;
#pragma unroll
        for (int k_warp = 0; k_warp < kSplitK; ++k_warp) {
          value += partials[warp][k_warp][lane];
        }
        projected[warp][lane] = __float2half(value);
      }
      __syncthreads();
    }

    if (warp == 0) {
      const int projection_index = kInterleaved ? lane / 16 : 0;
      const int projection_col = kInterleaved ? (lane % 16) * 2 : lane;
      const half gate = projected[projection_index][projection_col];
      const half up = kInterleaved ? projected[projection_index][projection_col + 1] : projected[1][lane];
      const float gate_f = __half2float(gate);
      const half activated = __float2half(gate_f / (1.0f + expf(-gate_f)));
      output[static_cast<size_t>(route) * kIntermediate + blockIdx.x * 32 + lane] = __hmul(activated, up);
    }
    __syncthreads();  // the next route of this block rewrites `partials` / `projected`
  }
}

// ------------------------------------------------------------------------------------------------------------ W2 + weighted reduce
// One group (virtual token = ten routes, one warp per route slot) per loop step; block = output tile 0..79. Same body as 1Cat's
// nvfp4_qpn_w2_reduce_sm70_kernel<true>.
__global__ void v100_w2_reduce_all_kernel(const half* __restrict__ input, const uint32_t* __restrict__ weights,
                                          const uint8_t* __restrict__ scale_codes,
                                          const float* __restrict__ global_scales,
                                          const int32_t* __restrict__ expert_ids,
                                          const float* __restrict__ topk_weights, half* __restrict__ output,
                                          const int32_t* __restrict__ gmeta_last, int groups_total) {
  constexpr int kTopK = kRoutesPerGroup;
  constexpr int kInput = 160;
  constexpr int kOutput = 2560;
  constexpr int kTilesN32 = kOutput / 32;
  constexpr int kGroupsK16 = kInput / 16;
  __shared__ half routed_output[kTopK][32];

  const int lane = threadIdx.x & 31;
  const int slot = threadIdx.x >> 5;
  const int tile = blockIdx.x;
  const int quadpair = (lane >> 2) & 3;
  const int mma_row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int packed_col = ((lane >> 2) & 3) * 8 + (lane & 3) + ((lane & 16) ? 4 : 0);
  const int tokens = occupied_groups(gmeta_last, groups_total);

  for (int token = blockIdx.y; token < tokens; token += gridDim.y) {
    const int route = token * kTopK + slot;
    const int expert = __ldg(expert_ids + route);
    float accum[8] = {};
    if (expert >= 0 && expert < kExperts) {
      const size_t words_per_expert = static_cast<size_t>(kInput) * kOutput / 8;
      const uint32_t* expert_weights = weights + static_cast<size_t>(expert) * words_per_expert;
      const size_t scales_per_expert = static_cast<size_t>(kInput / 16) * kOutput;
      const uint8_t* expert_scale_codes = scale_codes + static_cast<size_t>(expert) * scales_per_expert;
      const half* input_row = input + static_cast<size_t>(route) * kInput;
      const float global_scale = __ldg(global_scales + expert) * 16384.0f;
      const half scale_hi = __float2half_rn(global_scale);
      const half scale_lo = __float2half_rn(global_scale - __half2float(scale_hi));

#pragma unroll
      for (int group = 0; group < kGroupsK16; ++group) {
        const size_t tile_group_base = (static_cast<size_t>(tile) * (kInput / 8) + group * 2) * 32 + packed_col;
        const unsigned packed0 = __ldcs(expert_weights + tile_group_base);
        const unsigned packed1 = __ldcs(expert_weights + tile_group_base + 32);
        const size_t scale_index = (static_cast<size_t>(group) * kTilesN32 + tile) * 32 + packed_col;
        const half scalar = nvfp4_raw_scale_to_half(__ldg(expert_scale_codes + scale_index), scale_hi, scale_lo);
        const half2 scale = __halves2half2(scalar, scalar);
        half2 decoded[8];
        dequant_e2m1x8(packed0, scale, decoded);
        dequant_e2m1x8(packed1, scale, decoded + 4);
        const unsigned* b = reinterpret_cast<const unsigned*>(decoded);

        uint4 input01 = make_uint4(0, 0, 0, 0);
        uint4 input23 = make_uint4(0, 0, 0, 0);
        if (mma_row == 0) {
          input01 = *reinterpret_cast<const uint4*>(input_row + group * 16);
          input23 = *reinterpret_cast<const uint4*>(input_row + group * 16 + 8);
        }
        const unsigned* a0 = reinterpret_cast<const unsigned*>(&input01);
        const unsigned* a1 = reinterpret_cast<const unsigned*>(&input23);
        FORMHP_SM70_MMA_8N8K4(accum, a0[0], a0[1], b[0], b[1]);
        FORMHP_SM70_MMA_8N8K4(accum, a0[2], a0[3], b[2], b[3]);
        FORMHP_SM70_MMA_8N8K4(accum, a1[0], a1[1], b[4], b[5]);
        FORMHP_SM70_MMA_8N8K4(accum, a1[2], a1[3], b[6], b[7]);
      }
    }

    if ((lane & 17) == 0) {
#pragma unroll
      for (int pair = 0; pair < 2; ++pair) {
#pragma unroll
        for (int offset = 0; offset < 2; ++offset) {
          const int index = pair * 4 + offset;
          const int output_col = offset | (((lane >> 1) & 1) << 1) | (pair << 2);
          routed_output[slot][quadpair * 8 + output_col] = __float2half(accum[index]);
        }
      }
    }
    __syncthreads();

    if (slot == 0) {
      float weighted = 0.0f;
#pragma unroll
      for (int routed_slot = 0; routed_slot < kTopK; ++routed_slot) {
        weighted = fmaf(__half2float(routed_output[routed_slot][lane]), __ldg(topk_weights + token * kTopK + routed_slot), weighted);
      }
      output[static_cast<size_t>(token) * kOutput + tile * 32 + lane] = __float2half(weighted);
    }
    __syncthreads();  // the next group of this block rewrites `routed_output`
  }
}

}  // namespace

extern "C" {

int formhp_v100_launch_abi(void) { return 1; }

int formhp_v100_w13_all(const void* x, const void* w13, const void* c13, const void* g13, const void* ids, void* inter,
                        const void* gmeta_last, int interleaved, int grid_groups, int groups_total, void* stream) {
  if (grid_groups < 1 || grid_groups > 6000 || groups_total < 1) return static_cast<int>(cudaErrorInvalidValue);
  const dim3 grid(5, static_cast<unsigned>(grid_groups) * kRoutesPerGroup);
  cudaStream_t s = static_cast<cudaStream_t>(stream);
  if (interleaved) {
    v100_w13_swiglu_all_kernel<4, true><<<grid, 64 * 4, 0, s>>>(
        static_cast<const half*>(x), static_cast<const uint32_t*>(w13), static_cast<const uint8_t*>(c13),
        static_cast<const float*>(g13), static_cast<const int32_t*>(ids), static_cast<half*>(inter),
        static_cast<const int32_t*>(gmeta_last), groups_total);
  } else {
    v100_w13_swiglu_all_kernel<4, false><<<grid, 64 * 4, 0, s>>>(
        static_cast<const half*>(x), static_cast<const uint32_t*>(w13), static_cast<const uint8_t*>(c13),
        static_cast<const float*>(g13), static_cast<const int32_t*>(ids), static_cast<half*>(inter),
        static_cast<const int32_t*>(gmeta_last), groups_total);
  }
  return static_cast<int>(cudaGetLastError());
}

int formhp_v100_w2_all(const void* inter, const void* w2, const void* c2, const void* g2, const void* ids, const void* wv,
                       void* vout, const void* gmeta_last, int grid_groups, int groups_total, void* stream) {
  if (grid_groups < 1 || grid_groups > 65535 || groups_total < 1) return static_cast<int>(cudaErrorInvalidValue);
  const dim3 grid(80, static_cast<unsigned>(grid_groups));
  v100_w2_reduce_all_kernel<<<grid, 32 * kRoutesPerGroup, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const half*>(inter), static_cast<const uint32_t*>(w2), static_cast<const uint8_t*>(c2),
      static_cast<const float*>(g2), static_cast<const int32_t*>(ids), static_cast<const float*>(wv),
      static_cast<half*>(vout), static_cast<const int32_t*>(gmeta_last), groups_total);
  return static_cast<int>(cudaGetLastError());
}

}  // extern "C"
