// SPDX-License-Identifier: MIT
//
// formhp_ds41_search.cu -- the launches of formhp_ds41_search.cuh (from Basalt v0.10.0, MIT: its header has the licence) and the card's instructions it uses. C ABI, loaded by models/deepseek_v41_index_fp4.py.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>

#include <cstdint>

#define FORMHP_DS41S_SMEM(name, bytes) extern __shared__ __align__(128) unsigned char name[]

namespace formhp_ds41s {
__device__ __forceinline__ void ahead16(void* dst, const void* src, int bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"((uint32_t) __cvta_generic_to_shared(dst)), "l"(src), "r"(bytes) : "memory");
}
__device__ __forceinline__ void ahead_group() { asm volatile("cp.async.commit_group;" ::: "memory"); }
__device__ __forceinline__ void ahead_wait() { asm volatile("cp.async.wait_group 1;" ::: "memory"); }
// c += A (16 x 64) B (64 x 8), both e2m1 with a power of two a 32 values
__device__ __forceinline__ void mma_fp4(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1, uint32_t sa, uint32_t sb) {
    constexpr uint16_t kFirst = 0;
    asm volatile("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sa), "h"(kFirst), "h"(kFirst), "r"(sb), "h"(kFirst), "h"(kFirst));
}
// an fp8 e5m2 value: its bits are fp16's upper eight
__device__ __forceinline__ float wide_of(uint32_t b) { return __half2float(__ushort_as_half((unsigned short) (b << 8))); }
}  // namespace formhp_ds41s

#include "formhp_ds41_search.cuh"

extern "C" int formhp_ds41_search_abi(void) { return (int) (sizeof(formhp_ds41s::Args) * 1000 + sizeof(formhp_ds41s::PackArgs)); }

// 0, or a cudaError_t; -1 = arguments the kernel does not take. Nothing is launched then.
extern "C" int formhp_ds41_search_every(const formhp_ds41s::Args* a, void* stream) {
    using namespace formhp_ds41s;
    if (!a || a->T < 1 || (a->T + kTok - 1) / kTok > 65535 || a->n < 1 || a->across < 1 || !a->q || !a->w || !a->seen || !a->rows || !a->out || ((uintptr_t) a->rows & 15u)) return -1;
    every<<<dim3((unsigned) a->across, (unsigned) ((a->T + kTok - 1) / kTok)), kThreads, kSmem, reinterpret_cast<cudaStream_t>(stream)>>>(*a);
    return (int) cudaGetLastError();
}

extern "C" int formhp_ds41_search_pack(const formhp_ds41s::PackArgs* a, void* stream) {
    using namespace formhp_ds41s;
    if (!a || a->first < 0 || a->n < 1 || !a->keys || !a->rows || (((uintptr_t) a->rows | (uintptr_t) a->keys) & 15u)) return -1;
    pack<<<(unsigned) ((a->n * 4 + kPackThreads - 1) / kPackThreads), kPackThreads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(*a);
    return (int) cudaGetLastError();
}
