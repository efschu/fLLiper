// SPDX-License-Identifier: MIT AND Apache-2.0
//
// formhp_exl3_sm70_sim.cpp -- formhp_exl3_sm70.cu on the host, kernels and launches as they stand: over formhp_host_sim.h (a block = so many std::threads and a barrier), the warp's shuffles, and the arithmetic of
// CUDA's intrinsics in the types they have. The same C ABI on pointers of the host (the stream is not looked at). It proves which value goes where, and nothing about the card's memory order or its speed.
#define FORMHP_HOST_SIM 1
#include <math.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "formhp_host_sim.h"

#define __restrict__
using std::min;
struct int2 { int x, y; };
struct int4 { int x, y, z, w; };
struct float2 { float x, y; };
struct __half { _Float16 v; };
struct __half2 { _Float16 x, y; };
inline float4 make_float4(float a, float b, float c, float d) { return float4{a, b, c, d}; }
inline __half __low2half(__half2 h) { return __half{h.x}; }
inline __half __high2half(__half2 h) { return __half{h.y}; }
inline float __low2float(__half2 h) { return (float) h.x; }
inline float __high2float(__half2 h) { return (float) h.y; }
inline __half2 __halves2half2(__half a, __half b) { return __half2{a.v, b.v}; }
inline __half2 __lows2half2(__half2 a, __half2 b) { return __half2{a.x, b.x}; }
inline __half2 __highs2half2(__half2 a, __half2 b) { return __half2{a.y, b.y}; }
inline __half2 __half2half2(__half a) { return __half2{a.v, a.v}; }
inline __half2 __floats2half2_rn(float a, float b) { return __half2{(_Float16) a, (_Float16) b}; }
inline __half2 __float2half2_rn(float a) { return __floats2half2_rn(a, a); }
inline float2 __half22float2(__half2 h) { return float2{(float) h.x, (float) h.y}; }
inline __half2 __hadd2(__half2 a, __half2 b) { return __half2{(_Float16) ((double) a.x + (double) b.x), (_Float16) ((double) a.y + (double) b.y)}; }
inline __half2 __hsub2(__half2 a, __half2 b) { return __half2{(_Float16) ((double) a.x - (double) b.x), (_Float16) ((double) a.y - (double) b.y)}; }
inline __half2 __hmul2(__half2 a, __half2 b) { return __half2{(_Float16) ((double) a.x * (double) b.x), (_Float16) ((double) a.y * (double) b.y)}; }
inline __half2 __hfma2(__half2 a, __half2 b, __half2 c) { return __half2{(_Float16) ((double) a.x * (double) b.x + (double) c.x), (_Float16) ((double) a.y * (double) b.y + (double) c.y)}; }
inline float __expf(float x) { return std::exp(x); }
inline float __logf(float x) { return std::log(x); }
inline float rsqrtf(float x) { return 1.0f / std::sqrt(x); }
inline float __fdividef(float a, float b) { return a / b; }
inline float __fmaf_rn(float a, float b, float c) { return std::fma(a, b, c); }
inline float __fmul_rn(float a, float b) { return a * b; }
inline float __fadd_rn(float a, float b) { return a + b; }
inline float __ldg(const float* p) { return *p; }
inline uint32_t __funnelshift_r(uint32_t lo, uint32_t hi, uint32_t n) { return (uint32_t) ((((uint64_t) hi << 32) | lo) >> (n & 31u)); }
inline uint32_t __dp4a(uint32_t a, uint32_t b, uint32_t c) {
    for (int i = 0; i < 4; ++i) c += ((a >> (8 * i)) & 0xffu) * ((b >> (8 * i)) & 0xffu);
    return c;
}
inline uint32_t __byte_perm(uint32_t x, uint32_t y, uint32_t s) {
    const uint64_t v = ((uint64_t) y << 32) | x;
    uint32_t r = 0;
    for (int i = 0; i < 4; ++i) r |= (uint32_t) ((v >> (8 * ((s >> (4 * i)) & 7u))) & 0xffu) << (8 * i);
    return r;
}

// ---- the warp's shuffles: the lanes of the mask lay down their value, meet, take what they are due, meet again
static uint32_t g_lane[32][32];
static SimBarrier g_all[32], g_half[32];
inline void meet(unsigned mask) {
    if (mask != 0xffffffffu && mask != 0xffffu) std::abort();
    (mask == 0xffffffffu ? g_all : g_half)[threadIdx.x >> 5].wait();
}
template <typename T>
inline T shuffled(unsigned mask, T v, int from) {
    static_assert(sizeof(T) == 4, "a register");
    uint32_t* w = g_lane[threadIdx.x >> 5];
    std::memcpy(&w[threadIdx.x & 31u], &v, 4);
    meet(mask);
    T r = v;
    if (from < 32) std::memcpy(&r, &w[from], 4);
    meet(mask);
    return r;
}
template <typename T>
inline T __shfl_xor_sync(unsigned mask, T v, int o) { return shuffled(mask, v, (int) (threadIdx.x & 31u) ^ o); }
template <typename T>
inline T __shfl_down_sync(unsigned mask, T v, int o, int = 32) { return shuffled(mask, v, (int) (threadIdx.x & 31u) + o); }

// ---- a launch: the blocks of the grid one after the other (their shared memory is a static)
typedef int cudaError_t;
constexpr int cudaSuccess = 0;
inline int cudaGetLastError() { return 0; }
struct Grid {
    unsigned x, y, z;
    Grid(unsigned a, unsigned b = 1, unsigned c = 1) : x(a), y(b), z(c) {}
};
#define dim3 Grid
template <typename F>
void launch(Grid g, unsigned threads, F&& block) {
    static std::mutex one;
    std::lock_guard<std::mutex> lk(one);
    gridDim.x = g.x, gridDim.y = g.y, gridDim.z = g.z;
    for (auto& b : g_all) b.reset(32);
    for (auto& b : g_half) b.reset(16);
    for (blockIdx.z = 0; blockIdx.z < g.z; ++blockIdx.z)
        for (blockIdx.y = 0; blockIdx.y < g.y; ++blockIdx.y)
            for (blockIdx.x = 0; blockIdx.x < g.x; ++blockIdx.x) formhp_sim_run_block(threads, block);
}
#define FORMHP_ALONE(...) __VA_ARGS__
#define FORMHP_GO(kernel, grid, threads, stream, args) ((void) (stream), launch(Grid grid, threads, [&] { FORMHP_ALONE kernel args; }))

#include "formhp_exl3_sm70.cu"
