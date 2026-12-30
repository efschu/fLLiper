// SPDX-License-Identifier: Apache-2.0
// What the kernels of the GGUF experts take from a card with programmatic dependent launches (sm_90 and up): the instructions, and the launch. The same as at the head of formhp_gguf_routed.cu, whose text gives its library
// the name it is found by; a test holds the two together.
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace formhp_gguf {
__device__ __forceinline__ int dp4a(int a, int b, int c) {
    int r;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}
// each byte's top bit over the whole byte
__device__ __forceinline__ uint32_t sign_bytes(uint32_t x) {
    uint32_t r;
    asm("prmt.b32 %0, %1, 0, 0xba98;" : "=r"(r) : "r"(x));
    return r;
}
__device__ __forceinline__ float half_of(uint16_t v) {
    return __half2float(__ushort_as_half(v));
}
__device__ __forceinline__ float half_at(const uint8_t* p) { return half_of(__ldg(reinterpret_cast<const unsigned short*>(p))); }
__device__ __forceinline__ uint16_t to_half(float v) { return __half_as_ushort(__float2half(v)); }
__device__ __forceinline__ float finite_half(float v) { return fabsf(v) > 65504.0f ? copysignf(65504.0f, v) : v; }
__device__ __forceinline__ float float_of_bits(uint32_t v) { return __uint_as_float(v); }
#if !FORMHP_GGUF_OLD_CARD && defined(__CUDA_ARCH__)
__device__ __forceinline__ void grid_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void grid_go() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
__device__ __forceinline__ void ahead(const uint8_t* p, int bytes) {
    for (int o = threadIdx.x * 128; o < bytes; o += 256 * 128) asm volatile("prefetch.global.L2 [%0];" ::"l"(p + o));
}
#else
__device__ __forceinline__ void grid_wait() {}
__device__ __forceinline__ void grid_go() {}
__device__ __forceinline__ void ahead(const uint8_t*, int) {}
#endif
}  // namespace formhp_gguf

#include "formhp_gguf_routed.cuh"

namespace {
using formhp_gguf::Args;

cudaError_t go(void (*kernel)(Args), dim3 grid, const Args& a, cudaStream_t s, bool early) {
#if CUDART_VERSION >= 12030
    if (early) {
        cudaLaunchAttribute at[1];
        at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        at[0].val.programmaticStreamSerializationAllowed = 1;
        cudaLaunchConfig_t c{};
        c.gridDim = grid;
        c.blockDim = dim3(formhp_gguf::kThreads);
        c.stream = s;
        c.attrs = at;
        c.numAttrs = 1;
        return cudaLaunchKernelEx(&c, kernel, a);
    }
#endif
    (void) early;
    kernel<<<grid, formhp_gguf::kThreads, 0, s>>>(a);
    return cudaGetLastError();
}
}  // namespace
