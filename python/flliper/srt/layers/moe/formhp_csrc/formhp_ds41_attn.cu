// SPDX-License-Identifier: MIT
//
// formhp_ds41_attn.cu -- the launch of formhp_ds41_attn.cuh (a DeepSeek-V4.1 prompt's attention, from Basalt v0.10.0, MIT: its header has the licence) and the
// tensor cores' instructions it uses (Basalt mqa_tc_helpers.cuh); with it the prompt's streams (formhp_ds41_streams.cuh). C ABI, loaded by models/deepseek_v41_prompt_attn.py.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>

#include <cstdint>

#define FORMHP_DS41_SMEM(name, bytes) extern __shared__ __align__(128) unsigned char name[]

namespace formhp_ds41 {
__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"((uint32_t) __cvta_generic_to_shared(p)));
}
__device__ __forceinline__ void ldsm4t(uint32_t (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"((uint32_t) __cvta_generic_to_shared(p)));
}
__device__ __forceinline__ void mma16(uint32_t (&c)[2], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
                 : "+r"(c[0]), "+r"(c[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma32(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
}  // namespace formhp_ds41

#include "formhp_ds41_attn.cuh"
#include "formhp_ds41_round.cuh"

#define FORMHP_DS41_ALONE(...) __VA_ARGS__
#define FORMHP_DS41_GO(kernel, grid, threads, stream, args) FORMHP_DS41_ALONE kernel<<<grid, threads, 0, reinterpret_cast<cudaStream_t>(stream)>>> args
#include "formhp_ds41_streams.cuh"

using formhp_ds41::Args;

extern "C" int formhp_ds41_attn_abi(void) { return (int) sizeof(Args); }

// 0, or a cudaError_t; -1 = arguments the kernel does not take. Nothing is launched then.
extern "C" int formhp_ds41_attn_run(const Args* a, void* stream) {
    using namespace formhp_ds41;
    if (!a || a->T < 1 || a->T > 65535 || a->own < 0 || a->window < 1 || a->window > 1024 || a->first < 0 || a->G < 1 || kHeads % a->G || (a->acc != 16 && a->acc != 32)) return -1;
    if (!a->q || !a->c || !a->s || !a->near || !a->sink || !a->out || (a->own && (!a->table || !a->pick || !a->seen))) return -1;
    if ((((uintptr_t) a->q | (uintptr_t) a->near | (uintptr_t) a->out | (a->own ? (uintptr_t) a->table : 0u)) & 15u) != 0u) return -1;
    void (*const kernel)(Args) = a->acc == 16 ? &attend<16> : &attend<32>;
    cudaError_t e = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) kSmem);      // (the card's own: a call an attribute, no launch)
    if (e != cudaSuccess) return (int) e;
    kernel<<<dim3(kHeads / kM, a->T), kThreads, kSmem, reinterpret_cast<cudaStream_t>(stream)>>>(*a);
    return (int) cudaGetLastError();
}

extern "C" int formhp_ds41_round_abi(void) { return (int) sizeof(formhp_ds41::RoundArgs); }

// a decode round's attention (formhp_ds41_round.cuh): 0, or a cudaError_t; -1 = arguments the kernels do not take. Nothing is launched then.
extern "C" int formhp_ds41_round_run(const formhp_ds41::RoundArgs* a, void* stream) {
    using namespace formhp_ds41;
    if (round_refuses(a)) return -1;
    void (*const part)(RoundArgs) = a->acc == 16 ? &round_part<16> : &round_part<32>;
    cudaError_t e = cudaFuncSetAttribute(part, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) kRSmem);
    if (e != cudaSuccess) return (int) e;
    const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    part<<<dim3(a->parts, a->T * (kHeads / kRHeads)), kRThreads, kRSmem, s>>>(*a);
    round_join<<<dim3(kHeads, a->T), kRThreads, 0, s>>>(*a);
    return (int) cudaGetLastError();
}

extern "C" int formhp_ds41_put_abi(void) { return (int) sizeof(formhp_ds41::RowArgs); }

// the tokens' raw rows into the ring
extern "C" int formhp_ds41_put_run(const formhp_ds41::RowArgs* a, void* stream) {
    using namespace formhp_ds41;
    if (round_put_refuses(a)) return -1;
    round_put<<<a->T, kRThreads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(*a);
    return (int) cudaGetLastError();
}

extern "C" int formhp_ds41_close_abi(void) { return (int) sizeof(formhp_ds41::CloseArgs); }

// what formhp_ds41_turn_run does for an update in its parts
extern "C" int formhp_ds41_close_run(const formhp_ds41::CloseArgs* a, void* stream) {
    using namespace formhp_ds41;
    if (round_close_refuses(a)) return -1;
    round_close<<<a->turn.T, kTThreads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(*a);
    return (int) cudaGetLastError();
}

extern "C" int formhp_ds41_turn_abi(void) { return (int) sizeof(formhp_ds41::TurnArgs); }

// a sublayer's update into the streams, and what the next one reads of them
extern "C" int formhp_ds41_turn_run(const formhp_ds41::TurnArgs* a, void* stream) {
    using namespace formhp_ds41;
    if (round_turn_refuses(a)) return -1;
    round_turn<<<a->T, kTThreads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(*a);
    return (int) cudaGetLastError();
}
