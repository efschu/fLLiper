// SPDX-License-Identifier: Apache-2.0
//
// formhp_ds41_markov.cu -- the launch of formhp_ds41_markov.cuh. C ABI, loaded by models/deepseek_v41_markov.py.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>

#include <cstdint>

typedef unsigned long long formhp_u64;

namespace formhp_ds41_markov {
__device__ __forceinline__ float half_value(uint16_t b) { return __half2float(__ushort_as_half(b)); }
}  // namespace formhp_ds41_markov

#include "formhp_ds41_markov.cuh"

using namespace formhp_ds41_markov;

template <int N, bool D>
static void* kernel_of(const Step& a) {
    return a.front_bf16 ? (a.table_bf16 ? (void*) steps<N, true, true, D> : (void*) steps<N, true, false, D>) : (a.table_bf16 ? (void*) steps<N, false, true, D> : (void*) steps<N, false, false, D>);
}

template <bool D>
static void* of(const Step& a) { return a.n == 1 ? kernel_of<1, D>(a) : a.n == 2 ? kernel_of<2, D>(a) : a.n == 3 ? kernel_of<3, D>(a) : kernel_of<4, D>(a); }

extern "C" int formhp_ds41_markov_abi() { return (int) sizeof(Step); }

// 0, or a cudaError_t; -1 = arguments the kernel does not take, nothing is launched
extern "C" int formhp_ds41_markov_step(const Step* a, void* stream) {
    if (refuses(a)) return -1;
    void* f = a->want ? of<true>(*a) : of<false>(*a);
    Step by = *a;
    void* args[] = {&by};
    const cudaError_t e = cudaLaunchKernel(f, dim3((unsigned) (a->V / kRows)), dim3(kThreads), args, 0, reinterpret_cast<cudaStream_t>(stream));
    return (int) (e != cudaSuccess ? e : cudaGetLastError());
}
