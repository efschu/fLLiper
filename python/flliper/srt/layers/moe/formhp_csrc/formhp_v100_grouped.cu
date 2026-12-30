// SPDX-License-Identifier: Apache-2.0
// formhp-v100grouped-1110 (K1a): the C ABI (ctypes) of the GROUPED NVFP4 decode kernels (formhp_v100_grouped_kernels.cuh), sm_70. FOUR starts per layer:
//   plan (+ bf16 -> fp16) , W13 + SwiGLU , W2 over the four quarters , reduce.
// All pointers are device pointers of CONTIGUOUS tensors the caller shaped; the stream is torch's current stream (capturable, no side stream, no sync, no
// allocation). tokens = T (1..256: kMaxLookups = 2560 lookups); packs_max = tokens * 10 (the pack buffers' capacity).
//   int formhp_v100_grouped_abi(void)                                                                                   -> 1
//   int formhp_v100_grouped_plan  (ids, g2l, h_bf16, x16, rows, experts, sizes, total, lk_valid, stats, tokens, stream)
//   int formhp_v100_grouped_w13   (x16, w13, c13, g13, rows, experts, sizes, total, inter, interleaved, packs_in_flight, tokens, stream)
//   int formhp_v100_grouped_w2    (inter, w2, c2, g2, rows, experts, sizes, total, routed, packs_in_flight, tokens, stream)
//   int formhp_v100_grouped_reduce(routed, topk_w, lk_valid, out, tokens, stream)
// Build (the same nvcc command as formhp_v100_moe_launch.cu): formhp_v100_launch.build_grouped().
#include "formhp_v100_grouped_kernels.cuh"

namespace {
using namespace formhp_v100g;
constexpr int kHidden = 2560;
constexpr int kQuarterInter = 160;
constexpr int kPlanThreads = 1024;
constexpr int kConvBlocksMax = 64;
constexpr int kW2Warps = 4;

inline bool bad_tokens(int tokens) { return tokens < 1 || tokens * kRoutes > kMaxLookups; }
}  // namespace

extern "C" {

int formhp_v100_grouped_abi(void) { return 1; }

int formhp_v100_grouped_plan(const void* ids, const void* g2l, const void* h_bf16, void* x16, void* rows, void* experts, void* sizes, void* total,
                             void* lk_valid, void* stats, int tokens, void* stream) {
  if (bad_tokens(tokens)) return static_cast<int>(cudaErrorInvalidValue);
  long conv = (static_cast<long>(tokens) * kHidden + kPlanThreads * 8 - 1) / (kPlanThreads * 8);
  conv = conv < 1 ? 1 : (conv > kConvBlocksMax ? kConvBlocksMax : conv);
  plan_kernel<<<static_cast<unsigned>(1 + conv), kPlanThreads, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const int32_t*>(ids), static_cast<const int32_t*>(g2l), static_cast<const uint16_t*>(h_bf16), static_cast<half*>(x16),
      static_cast<int32_t*>(rows), static_cast<int32_t*>(experts), static_cast<int32_t*>(sizes), static_cast<int32_t*>(total),
      static_cast<int32_t*>(lk_valid), static_cast<unsigned long long*>(stats), tokens, kHidden);
  return static_cast<int>(cudaGetLastError());
}

int formhp_v100_grouped_w13(const void* x16, const void* w13, const void* c13, const void* g13, const void* rows, const void* experts, const void* sizes,
                            const void* total, void* inter, int interleaved, int packs_in_flight, int tokens, void* stream) {
  if (bad_tokens(tokens) || packs_in_flight < 1 || packs_in_flight > 65535) return static_cast<int>(cudaErrorInvalidValue);
  const int packs_max = tokens * kRoutes;
  const unsigned gy = static_cast<unsigned>(packs_in_flight < packs_max ? packs_in_flight : packs_max);
  const dim3 grid(kShards * (kQuarterInter / 32), gy);
  cudaStream_t s = static_cast<cudaStream_t>(stream);
  if (interleaved) {
    grouped_w13_kernel<kHidden, kQuarterInter, true><<<grid, 256, 0, s>>>(
        static_cast<const half*>(x16), static_cast<const uint32_t*>(w13), static_cast<const uint8_t*>(c13), static_cast<const float*>(g13),
        static_cast<const int32_t*>(rows), static_cast<const int32_t*>(experts), static_cast<const int32_t*>(sizes), static_cast<const int32_t*>(total),
        static_cast<half*>(inter), packs_max);
  } else {
    grouped_w13_kernel<kHidden, kQuarterInter, false><<<grid, 256, 0, s>>>(
        static_cast<const half*>(x16), static_cast<const uint32_t*>(w13), static_cast<const uint8_t*>(c13), static_cast<const float*>(g13),
        static_cast<const int32_t*>(rows), static_cast<const int32_t*>(experts), static_cast<const int32_t*>(sizes), static_cast<const int32_t*>(total),
        static_cast<half*>(inter), packs_max);
  }
  return static_cast<int>(cudaGetLastError());
}

int formhp_v100_grouped_w2(const void* inter, const void* w2, const void* c2, const void* g2, const void* rows, const void* experts, const void* sizes,
                           const void* total, void* routed, int packs_in_flight, int tokens, void* stream) {
  if (bad_tokens(tokens) || packs_in_flight < 1 || packs_in_flight > 65535) return static_cast<int>(cudaErrorInvalidValue);
  const int packs_max = tokens * kRoutes;
  const int pif = packs_in_flight < packs_max ? packs_in_flight : packs_max;
  const dim3 grid(kHidden / 32, static_cast<unsigned>((pif + kW2Warps - 1) / kW2Warps));
  grouped_w2_kernel<kHidden, kQuarterInter><<<grid, 32 * kW2Warps, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const half*>(inter), static_cast<const uint32_t*>(w2), static_cast<const uint8_t*>(c2), static_cast<const float*>(g2),
      static_cast<const int32_t*>(rows), static_cast<const int32_t*>(experts), static_cast<const int32_t*>(sizes), static_cast<const int32_t*>(total),
      static_cast<half*>(routed), packs_max);
  return static_cast<int>(cudaGetLastError());
}

int formhp_v100_grouped_reduce(const void* routed, const void* topk_w, const void* lk_valid, void* out, int tokens, void* stream) {
  if (bad_tokens(tokens)) return static_cast<int>(cudaErrorInvalidValue);
  const dim3 grid((kHidden + 255) / 256, static_cast<unsigned>(tokens));
  grouped_reduce_kernel<kHidden><<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const half*>(routed), static_cast<const float*>(topk_w), static_cast<const int32_t*>(lk_valid), static_cast<float*>(out));
  return static_cast<int>(cudaGetLastError());
}

}  // extern "C"
