// SPDX-License-Identifier: Apache-2.0
// formhp_gguf_routed.cuh for the cards: sm_86 and sm_120 (formhp_gguf_routed.mk) and sm_70 (the V100's own compiler, formhp_v100_launch). expfmt/kernel_impl/gguf_routed.py calls it.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#pragma nv_diag_suppress 177
#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "../../../../jit_kernel/csrc/gguf_llama_mmq/ggml/src/ggml-common.h"

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
#define FORMHP_GGUF_OLD_CARD 1
#else
#define FORMHP_GGUF_OLD_CARD 0
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
#define FORMHP_GGUF_SM70 1
#else
#define FORMHP_GGUF_SM70 0
#endif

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

#include "formhp_gguf_unpack.cuh"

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

extern "C" int formhp_gguf_routed_abi(void) { return (int) sizeof(Args); }
extern "C" long long formhp_gguf_routed_work(int T, int K, int H, int I) { return (long long) formhp_gguf::work_of(T, K, H, I).end; }

// 0, or a cudaError_t; -1 = arguments the kernels do not take. Nothing is launched then.
extern "C" int formhp_gguf_routed_run(const Args* p, void* stream) {
    using namespace formhp_gguf;
    if (!p || !p->x || !p->ids || !p->w || !p->gu || !p->down || !p->out || !p->work) return -1;
    const Args a = *p;
    if (a.T < 1 || a.K < 1 || a.T * a.K > kLanes || a.H != 5120 || a.I != 2304 || a.slots < 1 || a.kind < 0 || a.kind > 2 || (a.t1 != 16 && a.t1 != 19) || (a.t2 != 16 && a.t2 != 19)) return -1;
    if ((((uintptr_t) a.gu | (uintptr_t) a.down | (uintptr_t) a.gu_step | (uintptr_t) a.down_step) & 3u) != 0u || ((uintptr_t) a.work & 255u) != 0u) return -1;
    const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    const unsigned n = (unsigned) (a.T * a.K), groups = a.groups > 0 && (unsigned) a.groups < n ? (unsigned) a.groups : n;
    const bool early = a.early != 0;
    const auto blocks = [](int64_t values, int64_t each) { return (unsigned) ((values + each - 1) / each); };
    cudaError_t e = go(prep, dim3(1 + blocks((int64_t) a.T * a.H, kThreads)), a, s, false);
    if (e == cudaSuccess) e = go(a.t1 == 16 ? gate_up<16, 160> : gate_up<19, 160>, dim3(blocks(2 * a.I, kGuRows), groups), a, s, early);
    if (e == cudaSuccess) e = go(act, dim3(blocks((int64_t) n * a.I, kThreads)), a, s, early);
    if (e == cudaSuccess) e = go(a.t2 == 16 ? down<16, 72> : down<19, 72>, dim3(blocks(a.H, kDownRows), groups), a, s, early);
    if (e == cudaSuccess) e = go(total, dim3(blocks((int64_t) a.T * a.H, kThreads)), a, s, early);
    return (int) e;
}

extern "C" int formhp_gguf_unpack_abi(void) { return (int) sizeof(formhp_gguf::Unpack); }
extern "C" int formhp_gguf_unpack_run(const formhp_gguf::Unpack* p, void* stream) {
    using namespace formhp_gguf;
    if (!p || !p->out || !p->first || p->matrices < 1 || p->matrices > 65535 || p->rows < 32 || p->rows % 32 || p->in < 256 || p->in % 256 || (p->type != 16 && p->type != 19) || ((uintptr_t) p->out & 63u) != 0u) return -1;
    void (*const kernel)(Unpack) = p->type == 16 ? unpack<16> : unpack<19>;
    kernel<<<dim3((unsigned) (p->rows / 32), (unsigned) (p->in / 256), (unsigned) p->matrices), kThreads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(*p);
    return (int) cudaGetLastError();
}
