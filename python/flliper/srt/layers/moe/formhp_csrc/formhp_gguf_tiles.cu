// SPDX-License-Identifier: Apache-2.0
// formhp_gguf_tiles.cuh for the cards: sm_86 and sm_120 (formhp_gguf_tiles.mk). expfmt/kernel_impl/gguf_tiles.py calls it.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#pragma nv_diag_suppress 177
#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "../../../../jit_kernel/csrc/gguf_llama_mmq/ggml/src/ggml-common.h"

namespace formhp_gguf_tiles {
__device__ __forceinline__ float half_of(uint16_t v) { return __half2float(__ushort_as_half(v)); }
__device__ __forceinline__ uint32_t halves(float a, float b) {
    const __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h);
}
__device__ __forceinline__ float finite_half(float v) { return fabsf(v) > 65504.0f ? copysignf(65504.0f, v) : v; }
__device__ __forceinline__ float float_of_bits(uint32_t v) { return __uint_as_float(v); }
__device__ __forceinline__ void copy16(void* to, const void* from) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"((unsigned) __cvta_generic_to_shared(to)), "l"(from) : "memory");
}
__device__ __forceinline__ void copies_end() { asm volatile("cp.async.commit_group;" ::: "memory"); }
__device__ __forceinline__ void copies_wait() { asm volatile("cp.async.wait_group 0;" ::: "memory"); }
// d += A (16 x 16) * B (16 x 8), fp16 in, fp32 out. a0 / a1: the lane's two rows, its first pair; a2 / a3: its second
__device__ __forceinline__ void mma16816(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// Always in this order: a launch lets the next one begin only when the one ahead of itself is through. So whoever has waited sees what all the launches before have written, not the last one's alone
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
__device__ __forceinline__ void grid_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void grid_go() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
#else
__device__ __forceinline__ void grid_wait() {}
__device__ __forceinline__ void grid_go() {}
#endif
}  // namespace formhp_gguf_tiles

#include "formhp_gguf_tiles.cuh"

namespace {
using formhp_gguf_tiles::Args;

cudaError_t go(void (*kernel)(Args), int64_t blocks, const Args& a, cudaStream_t s, bool early) {
#if CUDART_VERSION >= 12030
    if (early) {
        cudaLaunchAttribute at[1];
        at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        at[0].val.programmaticStreamSerializationAllowed = 1;
        cudaLaunchConfig_t c{};
        c.gridDim = dim3((unsigned) blocks);
        c.blockDim = dim3(formhp_gguf_tiles::kThreads);
        c.stream = s;
        c.attrs = at;
        c.numAttrs = 1;
        return cudaLaunchKernelEx(&c, kernel, a);
    }
#endif
    (void) early;
    kernel<<<dim3((unsigned) blocks), formhp_gguf_tiles::kThreads, 0, s>>>(a);
    return cudaGetLastError();
}
}  // namespace

extern "C" int formhp_gguf_tiles_abi(void) { return (int) sizeof(Args); }
extern "C" long long formhp_gguf_tiles_work(const Args* p) { return (long long) formhp_gguf_tiles::work_of(*p).end; }

// 0, or a cudaError_t; -1 = arguments the kernels do not take. Nothing is launched then.
extern "C" int formhp_gguf_tiles_run(const Args* p, void* stream) {
    using namespace formhp_gguf_tiles;
    if (!takes(p)) return -1;
    const Args a = *p;
    const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    const bool early = a.early != 0;
    const int64_t values = as_they_are(a) && a.add == a.out ? 0 : (int64_t) a.T * a.H, tiles = tiles_of(a.most, a.slots);
    const auto blocks = [](int64_t v, int64_t each) { return (v + each - 1) / each; };
    const auto most = [&](int64_t items) { return items < a.blocks ? items : (int64_t) a.blocks; };
    cudaError_t e = cudaMemsetAsync(a.work, 0, (size_t) work_of(a).base, s);
    // count alone waits for everything ahead of it: calls one behind the other may have the same work area
    if (e == cudaSuccess) e = go(count, lane_blocks(a) + blocks(values, 2 * kThreads), a, s, false);
    if (e == cudaSuccess) e = go(lay, 1, a, s, early);
    if (e == cudaSuccess) e = go(place, lane_blocks(a), a, s, early);
    if (e == cudaSuccess) e = go(a.t1 == 16 ? gate_up<16> : gate_up<19>, most(tiles * (a.I / kGuRows)), a, s, early);
    if (e == cudaSuccess) e = go(a.t2 == 16 ? down<16> : down<19>, most(tiles * (a.H / kDownRows)), a, s, early);
    return (int) e;
}
