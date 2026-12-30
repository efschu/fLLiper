// SPDX-License-Identifier: Apache-2.0
//
// formhp_gguf_tiles_sim.cpp -- the launches of formhp_gguf_tiles.cuh on the host, as they stand, plus the instructions the .cu writes in assembler. A block's 256 threads are 256 contexts that take turns (formhp_gguf_routed_sim.cpp
// has the same). It proves which value goes where, and nothing about the card's memory order or its speed.
#undef _FORTIFY_SOURCE                                           // (its longjmp takes a change of stacks for an error)
#include <math.h>
#include <setjmp.h>
#include <ucontext.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#define __global__
#define __device__
#define __host__
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __shared__ static

struct dim3 {
    unsigned x = 0, y = 0, z = 0;
};
static dim3 threadIdx, blockIdx, gridDim;

// a context is entered once by ucontext and changed by _setjmp / _longjmp from there on (no system call a change)
static ucontext_t g_start[256];
static jmp_buf g_turns, g_mine[256];
static bool g_begun[256], g_done[256];
__attribute__((noinline)) static void next() {
    if (!_setjmp(g_mine[threadIdx.x])) _longjmp(g_turns, 1);
}
__attribute__((noinline)) static void turn_of(unsigned i) {
    if (_setjmp(g_turns)) return;
    if (g_begun[i]) _longjmp(g_mine[i], 1);
    g_begun[i] = true;
    setcontext(&g_start[i]);
}
struct Meeting {
    unsigned n = 1, here = 0, times = 0;
    void wait() {
        const unsigned t = times;
        if (++here == n) {
            here = 0;
            ++times;
        } else {
            while (t == times) next();
        }
    }
};
static Meeting g_block, g_warp[8];
inline void __syncthreads() { g_block.wait(); }

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CUDA
#include "../../../../jit_kernel/csrc/gguf_llama_mmq/ggml/src/ggml-common.h"

using std::min;

// what a run may not read: the bytes behind the fields
static const uint8_t *g_end[2], *g_begin[2];
static int g_outside = 0;
template <typename V>
inline V __ldg(const V* p) {
    const uint8_t* b = reinterpret_cast<const uint8_t*>(p);
    for (int f = 0; f < 2; ++f)
        if (b >= g_begin[f] && b + sizeof(V) <= g_end[f]) {
            V v;
            std::memcpy(&v, p, sizeof(V));
            return v;
        }
    ++g_outside;
    return V(0);
}
inline int __popc(uint32_t v) { return __builtin_popcount(v); }

struct uint4 {
    uint32_t x, y, z, w;
};
struct float2 {
    float x, y;
};
inline float2 make_float2(float x, float y) { return {x, y}; }
template <typename V>
inline V atomicAdd(V* p, V v) {
    const V was = *p;
    *p += v;
    return was;
}
inline uint32_t __byte_perm(uint32_t a, uint32_t b, uint32_t s) {
    const uint64_t v = (uint64_t) b << 32 | a;
    uint32_t r = 0;
    for (int i = 0; i < 4; ++i) r |= (uint32_t) (v >> 8 * (s >> 4 * i & 7u) & 0xffu) << 8 * i;
    return r;
}

namespace formhp_gguf_tiles {
inline float half_of(uint16_t v) {
    _Float16 h;
    std::memcpy(&h, &v, 2);
    return (float) h;
}
inline uint32_t halves(float a, float b) {
    const _Float16 h[2] = {(_Float16) a, (_Float16) b};
    uint32_t v;
    std::memcpy(&v, h, 4);
    return v;
}
inline float finite_half(float v) { return std::fabs(v) > 65504.0f ? std::copysign(65504.0f, v) : v; }
inline float float_of_bits(uint32_t v) {
    float f;
    std::memcpy(&f, &v, 4);
    return f;
}
inline void copy16(void* to, const void* from) { std::memcpy(to, from, 16); }
inline void copies_end() {}
inline void copies_wait() {}
inline void grid_wait() {}
inline void grid_go() {}
// the warp's operation: every lane lays down its parts of the two matrices, meets the others, takes its four sums, meets them again
static float g_a[8][16][16], g_b[8][16][8];
inline void mma16816(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    const int w = (int) (threadIdx.x >> 5), g = (int) (threadIdx.x & 31u) >> 2, c = (int) (threadIdx.x & 3u);
    const auto lay = [&](float* to, uint32_t v, int stride) {
        to[0] = half_of((uint16_t) v);
        to[stride] = half_of((uint16_t) (v >> 16));
    };
    lay(&g_a[w][g][2 * c], a0, 1);
    lay(&g_a[w][g + 8][2 * c], a1, 1);
    lay(&g_a[w][g][2 * c + 8], a2, 1);
    lay(&g_a[w][g + 8][2 * c + 8], a3, 1);
    lay(&g_b[w][2 * c][g], b0, 8);
    lay(&g_b[w][2 * c + 8][g], b1, 8);
    g_warp[w].wait();
    for (int k = 0; k < 16; ++k) {
        d[0] += g_a[w][g][k] * g_b[w][k][2 * c];
        d[1] += g_a[w][g][k] * g_b[w][k][2 * c + 1];
        d[2] += g_a[w][g + 8][k] * g_b[w][k][2 * c];
        d[3] += g_a[w][g + 8][k] * g_b[w][k][2 * c + 1];
    }
    g_warp[w].wait();
}
}  // namespace formhp_gguf_tiles

#include "formhp_gguf_tiles.cuh"

using namespace formhp_gguf_tiles;

extern "C" int formhp_gguf_tiles_abi(void) { return (int) sizeof(Args); }
extern "C" long long formhp_gguf_tiles_work(const Args* p) { return (long long) work_of(*p).end; }

static void (*g_kernel)(Args);
static const Args* g_args;
static void thread_body() {
    g_kernel(*g_args);
    g_done[threadIdx.x] = true;
    _longjmp(g_turns, 1);
}
static void grid_of(int64_t blocks, void (*kernel)(Args), const Args& a) {
    static std::vector<char> stacks(256 * 65536);
    gridDim = dim3{(unsigned) blocks, 1, 1};
    g_kernel = kernel;
    g_args = &a;
    for (unsigned b = 0; b < blocks; ++b) {
        blockIdx = dim3{b, 0, 0};
        g_block = Meeting{256};
        for (auto& w : g_warp) w = Meeting{32};
        for (unsigned i = 0; i < 256; ++i) {
            getcontext(&g_start[i]);
            g_start[i].uc_stack.ss_sp = &stacks[i * 65536];
            g_start[i].uc_stack.ss_size = 65536;
            g_start[i].uc_link = nullptr;
            makecontext(&g_start[i], thread_body, 0);
            g_begun[i] = g_done[i] = false;
        }
        for (unsigned left = 256; left;)
            for (unsigned i = 0; i < 256; ++i)
                if (!g_done[i]) {
                    threadIdx = dim3{i, 0, 0};
                    turn_of(i);
                    left -= g_done[i];
                }
    }
}

// the .cu's launches; the number of reads outside the fields, or -1
extern "C" int formhp_gguf_tiles_run(const Args* p, void*) {
    if (!takes(p)) return -1;
    const Args a = *p;
    g_begin[0] = a.gu;
    g_end[0] = a.gu + (a.slots - 1) * a.gu_step + 2 * a.I * (a.H / 256 * (a.t1 == 16 ? 66 : 50));
    g_begin[1] = a.down;
    g_end[1] = a.down + (a.slots - 1) * a.down_step + a.H * (a.I / 256 * (a.t2 == 16 ? 66 : 50));
    g_outside = 0;
    const int64_t values = as_they_are(a) && a.add == a.out ? 0 : (int64_t) a.T * a.H, tiles = tiles_of(a.most, a.slots);
    const auto blocks = [](int64_t v, int64_t each) { return (v + each - 1) / each; };
    const auto most = [&](int64_t items) { return items < a.blocks ? items : (int64_t) a.blocks; };
    std::memset(a.work, 0, (size_t) work_of(a).base);
    grid_of(lane_blocks(a) + blocks(values, 2 * kThreads), count, a);
    grid_of(1, lay, a);
    grid_of(lane_blocks(a), place, a);
    grid_of(most(tiles * (a.I / kGuRows)), a.t1 == 16 ? gate_up<16> : gate_up<19>, a);
    grid_of(most(tiles * (a.H / kDownRows)), a.t2 == 16 ? down<16> : down<19>, a);
    return g_outside;
}
