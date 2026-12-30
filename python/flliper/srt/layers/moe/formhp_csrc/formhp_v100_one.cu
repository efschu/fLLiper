// SPDX-License-Identifier: Apache-2.0
// qwen-v100-1223 (FORMHP-V100-ONE): the C ABI (ctypes) of the one-start expert pass (formhp_v100_one_kernels.cuh), sm_70.
// All pointers are device pointers of CONTIGUOUS tensors the caller shaped; the stream is torch's current stream (capturable, no side stream, no sync, no allocation).
//   int formhp_v100_one_abi(void)                                                                                                             -> 1
//   int formhp_v100_one(ids, topk_w, g2l, h_bf16, w13, c13, g13, w2, c2, g2, inter, words, out, interleaved, tokens, stream)
// ids int32 [tokens, 10], topk_w fp32 [tokens, 10], g2l int32 [512] (expert -> local expert, -1 = not on this card), h_bf16 [tokens, 2560]; the slots' fields as the grouped kernels take them; inter fp16
// [tokens * 10, 640] and words int32 [2] (zero before the first start; the kernel leaves them zero) are the pass's own; out fp32 [tokens, 2560].
// ONE start of this kernel at a time on a card: its 80 blocks wait for each other and each takes a multiprocessor. Any other kernel beside it only makes it later.
// Build (the same nvcc command as formhp_v100_moe_launch.cu): formhp_v100_launch.build_one().
#include "formhp_v100_one_kernels.cuh"

extern "C" {

int formhp_v100_one_abi(void) { return 1; }

int formhp_v100_one_blocks(void) { return formhp_v100o::Shape<2560, 160>::kBlocks; }

int formhp_v100_one(const void* ids, const void* topk_w, const void* g2l, const void* h_bf16, const void* w13, const void* c13, const void* g13, const void* w2, const void* c2, const void* g2,
                    void* inter, void* words, void* out, int interleaved, int tokens, void* stream) {
  using namespace formhp_v100o;
  constexpr int kBlocks = Shape<2560, 160>::kBlocks, kBytes = kRoom<2560>;
  if (tokens < 1 || tokens > kRowsMax) return static_cast<int>(cudaErrorInvalidValue);
  cudaStream_t s = static_cast<cudaStream_t>(stream);
  const cudaError_t e = cudaFuncSetAttribute(interleaved ? one_kernel<2560, 160, true> : one_kernel<2560, 160, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, kBytes);
  if (e != cudaSuccess) return static_cast<int>(e);
#define FORMHP_V100O_ARGS                                                                                                                                                       \
  static_cast<const int32_t*>(ids), static_cast<const float*>(topk_w), static_cast<const int32_t*>(g2l), static_cast<const uint16_t*>(h_bf16), static_cast<const uint32_t*>(w13), \
      static_cast<const uint8_t*>(c13), static_cast<const float*>(g13), static_cast<const uint32_t*>(w2), static_cast<const uint8_t*>(c2), static_cast<const float*>(g2),       \
      static_cast<half*>(inter), static_cast<int*>(words), static_cast<float*>(out), tokens
  if (interleaved) {
    one_kernel<2560, 160, true><<<kBlocks, kThreads, kBytes, s>>>(FORMHP_V100O_ARGS);
  } else {
    one_kernel<2560, 160, false><<<kBlocks, kThreads, kBytes, s>>>(FORMHP_V100O_ARGS);
  }
#undef FORMHP_V100O_ARGS
  return static_cast<int>(cudaGetLastError());
}

}  // extern "C"
