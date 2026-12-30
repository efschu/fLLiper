// SPDX-License-Identifier: Apache-2.0
// formhp_gguf_fused_sm70.cuh for the card, and the C ABI expfmt/kernel_impl/gguf_fused_sm70.py calls. Built by the V100's own compiler (formhp_v100_launch), a library of its own.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>

#pragma nv_diag_suppress 177
#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "../../../../jit_kernel/csrc/gguf_llama_mmq/ggml/src/ggml-common.h"

namespace formhp_gguf_fused {
__device__ __forceinline__ float half_of(uint32_t v) { return __half2float(__ushort_as_half((unsigned short) v)); }
__device__ __forceinline__ uint32_t halves(float lo, float hi) {
    return (uint32_t) __half_as_ushort(__float2half_rn(lo)) | (uint32_t) __half_as_ushort(__float2half_rn(hi)) << 16;
}
// the bytes of lo and hi (0 to 3, 4 to 7) the low 16 bits of ``by`` name (__byte_perm masks them first; nobody sets the fourth bits here)
__device__ __forceinline__ uint32_t permuted(uint32_t lo, uint32_t hi, uint32_t by) {
    uint32_t r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(lo), "r"(hi), "r"(by));
    return r;
}
__device__ __forceinline__ void mma884(float (&c)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7]) : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}
}  // namespace formhp_gguf_fused

#include "formhp_gguf_fused_sm70.cuh"

namespace {
using namespace formhp_gguf_fused;

template <int TY>
cudaError_t go(const Args& a, cudaStream_t s) {
    const dim3 grid(across(a), (unsigned) a.tiles);
    if (a.second) fused<TY, false><<<grid, kThreads, 0, s>>>(a);
    else fused<TY, true><<<grid, kThreads, 0, s>>>(a);
    return cudaGetLastError();
}
}  // namespace

extern "C" int formhp_gguf_fused_abi(void) { return (int) sizeof(Args); }
extern "C" int formhp_gguf_fused_rows(void) { return kRows; }

// 0, or a cudaError_t; -1 = arguments the kernels do not take. Nothing is launched then.
extern "C" int formhp_gguf_fused_run(const Args* p, void* stream) {
    if (!p || refused(*p)) return -1;
    const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    return (int) (p->type == 16 ? go<16>(*p, s) : go<19>(*p, s));
}
