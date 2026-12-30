// SPDX-License-Identifier: MIT
//
// formhp_ds41_small.cu -- the launches of formhp_ds41_small.cuh (its header has the licence). C ABI, loaded by models/deepseek_v41_small.py.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>

#include <cstdint>

namespace formhp_ds41_small {
__device__ __forceinline__ float half_value(uint16_t b) { return __half2float(__ushort_as_half(b)); }
__device__ __forceinline__ uint16_t half_bits(float v) { return __half_as_ushort(__float2half_rn(v)); }
__device__ __forceinline__ uint32_t two_sub(uint32_t a, uint32_t b) {
    const __half2 r = __hsub2(*reinterpret_cast<const __half2*>(&a), *reinterpret_cast<const __half2*>(&b));
    return *reinterpret_cast<const uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t two_mul(uint32_t a, uint32_t b) {
    const __half2 r = __hmul2(*reinterpret_cast<const __half2*>(&a), *reinterpret_cast<const __half2*>(&b));
    return *reinterpret_cast<const uint32_t*>(&r);
}
// d += A (16 x 16) * B (16 x 8), fp16 in, fp32 out. a0 / a1: the lane's two rows, its first pair; a2 / a3: its second (as formhp_gguf_tiles.cu)
__device__ __forceinline__ void mma16816(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// a launch with the attribute begins while the one ahead of it on the stream ends, and waits for that end before it reads what it wrote
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
__device__ __forceinline__ void grid_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void grid_go() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
#else
__device__ __forceinline__ void grid_wait() {}
__device__ __forceinline__ void grid_go() {}
#endif
}  // namespace formhp_ds41_small

#include "formhp_ds41_small.cuh"

using namespace formhp_ds41_small;

template <int G, bool H>
static void go_dots(const Dots& a, cudaStream_t s) {
    const unsigned blocks = (unsigned) (a.R * (a.w2 ? 2 : 1) / G);
    switch (a.T) {
        case 1: dots<G, 1, H><<<blocks, kDThreads, 0, s>>>(a); break;
        case 2: dots<G, 2, H><<<blocks, kDThreads, 0, s>>>(a); break;
        case 3: dots<G, 3, H><<<blocks, kDThreads, 0, s>>>(a); break;
        case 4: dots<G, 4, H><<<blocks, kDThreads, 0, s>>>(a); break;
        case 5: dots<G, 5, H><<<blocks, kDThreads, 0, s>>>(a); break;
        case 6: dots<G, 6, H><<<blocks, kDThreads, 0, s>>>(a); break;
        case 7: dots<G, 7, H><<<blocks, kDThreads, 0, s>>>(a); break;
        case 12: dots<G, 12, H><<<blocks, kDThreads, 0, s>>>(a); break;
        case 16: dots<G, 16, H><<<blocks, kDThreads, 0, s>>>(a); break;
        default: dots<G, 8, H><<<blocks, kDThreads, 0, s>>>(a); break;
    }
}

extern "C" int formhp_ds41_small_abi(int which) {
    constexpr size_t size[] = {sizeof(Dots), sizeof(Squeeze), sizeof(Ask), sizeof(Pick), sizeof(Norm), sizeof(Six), sizeof(Mix), sizeof(Open), sizeof(Fold), sizeof(Settle), sizeof(Choose), sizeof(SixWide)};
    return which < 0 || which >= (int) (sizeof(size) / sizeof(size[0])) ? -1 : (int) size[which];
}

// each: 0, or a cudaError_t; -1 = arguments the kernel does not take. Nothing is launched then.
extern "C" int formhp_ds41_small_dots(const Dots* a, void* stream) {
    if (dots_refuses(a)) return -1;
    const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    if (dots_rows(a) == 3) a->half ? go_dots<3, true>(*a, s) : go_dots<3, false>(*a, s);
    else a->half ? go_dots<1, true>(*a, s) : go_dots<1, false>(*a, s);
    return (int) cudaGetLastError();
}
extern "C" int formhp_ds41_small_squeeze(const Squeeze* a, void* stream) {
    if (squeeze_refuses(a)) return -1;
    squeeze<<<a->T, kLat, 0, reinterpret_cast<cudaStream_t>(stream)>>>(*a);
    return (int) cudaGetLastError();
}
extern "C" int formhp_ds41_small_ask(const Ask* a, void* stream) {
    if (ask_refuses(a)) return -1;
    ask<<<(a->T * a->heads + kAskHeads - 1) / kAskHeads, kKey * kAskHeads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(*a);
    return (int) cudaGetLastError();
}
extern "C" int formhp_ds41_small_pick(const Pick* a, void* stream) {
    if (pick_refuses(a)) return -1;
    pick<<<(a->T + 3) / 4, 128, 0, reinterpret_cast<cudaStream_t>(stream)>>>(*a);
    return (int) cudaGetLastError();
}
extern "C" int formhp_ds41_small_choose(const Choose* a, void* stream) {
    if (choose_refuses(a)) return -1;
    const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    void (*const kernel)(Choose) = a->E == 32 * 12 ? choose<12> : choose<16>;
#if CUDART_VERSION >= 12030
    if (a->early) {
        cudaLaunchAttribute at[1];
        at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        at[0].val.programmaticStreamSerializationAllowed = 1;
        cudaLaunchConfig_t c{};
        c.gridDim = dim3(1);
        c.blockDim = dim3((unsigned) a->T * 32u);
        c.stream = s;
        c.attrs = at;
        c.numAttrs = 1;
        return (int) cudaLaunchKernelEx(&c, kernel, *a);
    }
#endif
    kernel<<<1, a->T * 32, 0, s>>>(*a);
    return (int) cudaGetLastError();
}
extern "C" int formhp_ds41_small_norm(const Norm* a, void* stream) {
    if (norm_refuses(a)) return -1;
    norm<<<a->T, kDThreads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(*a);
    return (int) cudaGetLastError();
}
extern "C" int formhp_ds41_small_six(const Six* a, void* stream) {
    if (six_refuses(a)) return -1;
    const unsigned blocks = (unsigned) (a->R / kMRows * (a->D / kMCols));
    const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    switch (a->T) {
        case 1: six<1><<<blocks, kMThreads, 0, s>>>(*a); break;
        case 2: six<2><<<blocks, kMThreads, 0, s>>>(*a); break;
        case 3: six<3><<<blocks, kMThreads, 0, s>>>(*a); break;
        case 4: six<4><<<blocks, kMThreads, 0, s>>>(*a); break;
        case 5: six<5><<<blocks, kMThreads, 0, s>>>(*a); break;
        case 6: six<6><<<blocks, kMThreads, 0, s>>>(*a); break;
        case 7: six<7><<<blocks, kMThreads, 0, s>>>(*a); break;
        default: six<8><<<blocks, kMThreads, 0, s>>>(*a); break;
    }
    return (int) cudaGetLastError();
}
extern "C" int formhp_ds41_small_six_wide(const SixWide* a, void* stream) {
    if (six_wide_refuses(a)) return -1;
    const unsigned blocks = (unsigned) (a->R / kMRows * (a->D / kMCols));
    const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    if (a->T > 8) six_wide<2><<<blocks, kQWarps * 32, 0, s>>>(*a);
    else six_wide<1><<<blocks, kQWarps * 32, 0, s>>>(*a);
    return (int) cudaGetLastError();
}
extern "C" int formhp_ds41_small_mix(const Mix* a, void* stream) {
    if (mix_refuses(a)) return -1;
    mix<<<a->T * a->n, kDThreads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(*a);
    return (int) cudaGetLastError();
}
extern "C" int formhp_ds41_small_open_rows(const Open* a, void* stream) {
    if (open_refuses(a)) return -1;
    open_rows<<<(a->R + kMWarps - 1) / kMWarps, kMThreads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(*a);
    return (int) cudaGetLastError();
}
extern "C" int formhp_ds41_small_fold(const Fold* a, void* stream) {
    if (fold_refuses(a)) return -1;
    constexpr unsigned blocks = kFStreams * kFOuts / kFRows;
    const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    switch (a->T) {
        case 1: fold<1><<<blocks, kDThreads, 0, s>>>(*a); break;
        case 2: fold<2><<<blocks, kDThreads, 0, s>>>(*a); break;
        case 3: fold<3><<<blocks, kDThreads, 0, s>>>(*a); break;
        case 4: fold<4><<<blocks, kDThreads, 0, s>>>(*a); break;
        case 5: fold<5><<<blocks, kDThreads, 0, s>>>(*a); break;
        case 6: fold<6><<<blocks, kDThreads, 0, s>>>(*a); break;
        case 7: fold<7><<<blocks, kDThreads, 0, s>>>(*a); break;
        default: fold<8><<<blocks, kDThreads, 0, s>>>(*a); break;
    }
    return (int) cudaGetLastError();
}
extern "C" int formhp_ds41_small_settle(const Settle* a, void* stream) {
    if (settle_refuses(a)) return -1;
    settle<<<1, kDTokens * 32, 0, reinterpret_cast<cudaStream_t>(stream)>>>(*a);
    return (int) cudaGetLastError();
}
