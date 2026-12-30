// SPDX-License-Identifier: Apache-2.0
// formhp_gguf_wide.cuh for sm_120 (formhp_gguf_wide.mk). expfmt/kernel_impl/gguf_wide.py calls it.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#pragma nv_diag_suppress 177
#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "../../../../jit_kernel/csrc/gguf_llama_mmq/ggml/src/ggml-common.h"

#define FORMHP_GGUF_OLD_CARD 0
#define FORMHP_GGUF_SM70 0

#include "formhp_gguf_card.cuh"

namespace formhp_gguf {
__device__ __forceinline__ void eight_words(const void* p, int (&v)[8]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    asm volatile("ld.global.v8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];" : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]), "=r"(v[4]), "=r"(v[5]), "=r"(v[6]), "=r"(v[7]) : "l"(p));
#else
    const int4 a = static_cast<const int4*>(p)[0], b = static_cast<const int4*>(p)[1];
    v[0] = a.x, v[1] = a.y, v[2] = a.z, v[3] = a.w, v[4] = b.x, v[5] = b.y, v[6] = b.z, v[7] = b.w;
#endif
}
}  // namespace formhp_gguf

#include "formhp_gguf_wide.cuh"

extern "C" int formhp_gguf_wide_abi(void) { return (int) sizeof(formhp_gguf::Args); }
extern "C" long long formhp_gguf_wide_work(int T, int K, int H, int I) { return (long long) formhp_gguf::work_of(T, K, H, I).end; }

// way 1: up to four activations a pass of the first matrix, two blocks a multiprocessor; way 2: up to two, three blocks. 0, or a cudaError_t; -1 = arguments the kernels do not take. Nothing is launched then.
extern "C" int formhp_gguf_wide_run(const formhp_gguf::Args* p, int way, void* stream) {
    using namespace formhp_gguf;
    if (!p || !p->x || !p->ids || !p->w || !p->gu || !p->down || !p->out || !p->work || way < 1 || way > 2) return -1;
    const Args a = *p;
    if (a.T < 1 || a.K < 1 || a.T * a.K > kLanes || a.H != 5120 || a.I != 2304 || a.slots < 1 || a.kind < 0 || a.kind > 2 || (a.t1 != 16 && a.t1 != 19) || (a.t2 != 16 && a.t2 != 19)) return -1;
    if ((((uintptr_t) a.gu | (uintptr_t) a.down | (uintptr_t) a.gu_step | (uintptr_t) a.down_step) & 3u) != 0u || ((uintptr_t) a.work & 255u) != 0u) return -1;
    const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    const unsigned n = (unsigned) (a.T * a.K), groups = a.groups > 0 && (unsigned) a.groups < n ? (unsigned) a.groups : n;
    const bool early = a.early != 0;
    const auto blocks = [](int64_t values, int64_t each) { return (unsigned) ((values + each - 1) / each); };
    void (*const first)(Args) = way == 1 ? (a.t1 == 16 ? wide::gate_up<16, 160, 4, 2> : wide::gate_up<19, 160, 4, 2>) : (a.t1 == 16 ? wide::gate_up<16, 160, 2, 3> : wide::gate_up<19, 160, 2, 3>);
    cudaError_t e = go(wide::prep, dim3(1 + blocks((int64_t) a.T * a.H, kThreads)), a, s, false);
    if (e == cudaSuccess) e = go(first, dim3(blocks(2 * a.I, wide::kGuRows), groups), a, s, early);
    if (e == cudaSuccess) e = go(wide::act, dim3(blocks((int64_t) n * a.I, kThreads)), a, s, early);
    if (e == cudaSuccess) e = go(a.t2 == 16 ? wide::down<16, 72> : wide::down<19, 72>, dim3(blocks(a.H, wide::kDownRows), groups), a, s, early);
    if (e == cudaSuccess) e = go(total, dim3(blocks((int64_t) a.T * a.H, kThreads)), a, s, early);
    return (int) e;
}
