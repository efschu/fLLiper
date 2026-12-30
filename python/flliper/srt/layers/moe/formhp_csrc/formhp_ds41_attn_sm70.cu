// SPDX-License-Identifier: MIT
//
// formhp_ds41_attn_sm70.cu -- the launch of formhp_ds41_attn_sm70.cuh (a DeepSeek-V4.1 prompt's attention on a Tesla V100) and the tensor cores' instruction it uses. C ABI, the arguments of
// formhp_ds41_attn.cu; built by formhp_v100_launch (nvcc 12, sm_70), loaded by models/deepseek_v41_prompt_attn.py. ``acc`` is not looked at: the sums are fp32.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>

#include <cstdint>

#define FORMHP_DS41_SMEM(name, bytes) extern __shared__ __align__(128) unsigned char name[]

namespace formhp_ds41 {
#define FORMHP_DS41_MMA884(name, bl)                                                                                                                                       \
    __device__ __forceinline__ void name(float (&c)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {                                                               \
        asm volatile("mma.sync.aligned.m8n8k4.row." bl ".f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};"                         \
                     : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7]) : "r"(a0), "r"(a1), "r"(b0), "r"(b1));                  \
    }
FORMHP_DS41_MMA884(mma884_rc, "col")
FORMHP_DS41_MMA884(mma884_rr, "row")
#undef FORMHP_DS41_MMA884
}  // namespace formhp_ds41

#include "formhp_ds41_attn_sm70.cuh"

#define FORMHP_DS41_ALONE(...) __VA_ARGS__
#define FORMHP_DS41_GO(kernel, grid, threads, stream, args) FORMHP_DS41_ALONE kernel<<<grid, threads, 0, reinterpret_cast<cudaStream_t>(stream)>>> args
#include "formhp_ds41_streams.cuh"

using formhp_ds41::Args;

extern "C" int formhp_ds41_attn_abi(void) { return (int) sizeof(Args); }

// 0, or a cudaError_t; -1 = arguments the kernel does not take. Nothing is launched then.
extern "C" int formhp_ds41_attn_run(const Args* a, void* stream) {
    using namespace formhp_ds41;
    if (!a || a->T < 1 || a->T > 65535 || a->own < 0 || a->window < 1 || a->window > 1024 || a->first < 0 || a->G < 1 || kHeads % a->G) return -1;
    if (!a->q || !a->c || !a->s || !a->near || !a->sink || !a->out || (a->own && (!a->table || !a->pick || !a->seen))) return -1;
    if ((((uintptr_t) a->q | (uintptr_t) a->near | (uintptr_t) a->out | (a->own ? (uintptr_t) a->table : 0u)) & 15u) != 0u) return -1;
    cudaError_t e = cudaFuncSetAttribute(attend_sm70, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) kSmemV);
    if (e != cudaSuccess) return (int) e;
    attend_sm70<<<dim3(kHeads / kM, a->T), kThreads, kSmemV, reinterpret_cast<cudaStream_t>(stream)>>>(*a);
    return (int) cudaGetLastError();
}
