// SPDX-License-Identifier: Apache-2.0
//
// formhp_gguf_routed_sim.cpp -- the launches of formhp_gguf_routed.cuh on the host, as they stand, plus the instructions the .cu writes in assembler. A block's 256 threads are 256 contexts that take turns and change over where the
// kernel waits (a block of std::threads, formhp_host_sim.h, takes half a second a block on a busy machine: these grids have hundreds). Rows of 1024 values, 256 columns in the second matrix. It proves which value goes where, and
// nothing about the card's memory order or its speed.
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

#define FORMHP_GGUF_OLD_CARD 1                                   // (three activations at once are among the cases)
#define FORMHP_GGUF_SM70 0
static int g_staged = 0;
#define FORMHP_GGUF_STAGED() ((void) (threadIdx.x == 0 ? ++g_staged : 0))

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
inline uint32_t __funnelshift_r(uint32_t lo, uint32_t hi, uint32_t n) { return (uint32_t) ((((uint64_t) hi << 32) | lo) >> (n & 31u)); }
inline int __popc(uint32_t v) { return __builtin_popcount(v); }
inline float __fmaf_rn(float a, float b, float c) { return std::fma(a, b, c); }

// what a warp does together: every lane lays down its part, meets the others, takes what it is due, meets them again
static uint32_t g_lane[8][32];
template <typename V>
inline V __shfl_xor_sync(unsigned, V v, int o) {
    uint32_t* at = g_lane[threadIdx.x >> 5];
    const int lane = (int) (threadIdx.x & 31u);
    std::memcpy(&at[lane], &v, 4);
    g_warp[threadIdx.x >> 5].wait();
    V r;
    std::memcpy(&r, &at[lane ^ o], 4);
    g_warp[threadIdx.x >> 5].wait();
    return r;
}

namespace formhp_gguf {
inline int dp4a(int a, int b, int c) {
    for (int i = 0; i < 4; ++i) c += (int) (int8_t) (a >> 8 * i) * (int) (int8_t) (b >> 8 * i);
    return c;
}
inline uint32_t sign_bytes(uint32_t x) {
    uint32_t r = 0;
    for (int i = 0; i < 4; ++i) r |= (x >> (8 * i + 7) & 1u) * (0xffu << 8 * i);
    return r;
}
inline float half_of(uint16_t v) {
    _Float16 h;
    std::memcpy(&h, &v, 2);
    return (float) h;
}
inline float half_at(const uint8_t* p) { return half_of(__ldg(reinterpret_cast<const uint16_t*>(p))); }
inline uint16_t to_half(float v) {
    const _Float16 h = (_Float16) v;
    uint16_t b;
    std::memcpy(&b, &h, 2);
    return b;
}
inline float finite_half(float v) { return std::fabs(v) > 65504.0f ? std::copysign(65504.0f, v) : v; }
inline float float_of_bits(uint32_t v) {
    float f;
    std::memcpy(&f, &v, 4);
    return f;
}
inline void grid_wait() {}
inline void grid_go() {}
inline void ahead(const uint8_t*, int) {}
}  // namespace formhp_gguf

#include "formhp_gguf_unpack.cuh"

using namespace formhp_gguf;

// blocks that have unpacked a grid since the last question
extern "C" int formhp_gguf_routed_sim_staged(void) { const int n = g_staged; g_staged = 0; return n; }
extern "C" int formhp_gguf_routed_abi(void) { return (int) sizeof(Args); }
extern "C" long long formhp_gguf_routed_work(int T, int K, int H, int I) { return (long long) work_of(T, K, H, I).end; }

static void (*g_kernel)(const void*);
static const void* g_args;
static void thread_body() {
    g_kernel(g_args);
    g_done[threadIdx.x] = true;
    _longjmp(g_turns, 1);
}
static void grid_of(unsigned x, unsigned y, unsigned z, void (*kernel)(const void*), const void* a) {
    static std::vector<char> stacks(256 * 65536);
    gridDim = dim3{x, y, z};
    g_kernel = kernel;
    g_args = a;
    for (unsigned b = 0; b < x * y * z; ++b) {
        blockIdx = dim3{b % x, b / x % y, b / x / y};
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

template <void (*K)(Args)>
static void of_round(const void* a) { K(*static_cast<const Args*>(a)); }
template <int TY>
static void of_unpack(const void* a) { unpack<TY>(*static_cast<const Unpack*>(a)); }

// the .cu's launches at 1024 x 256; the number of reads outside the fields, or -1
extern "C" int formhp_gguf_routed_run(const Args* p, void*) {
    const Args a = *p;
    if (a.T < 1 || a.T * a.K > kLanes || a.H != 1024 || a.I != 256 || (a.t1 != 16 && a.t1 != 19) || (a.t2 != 16 && a.t2 != 19)) return -1;
    const unsigned n = (unsigned) (a.T * a.K), groups = a.groups > 0 && (unsigned) a.groups < n ? (unsigned) a.groups : n;
    g_begin[0] = a.gu;
    g_end[0] = a.gu + (a.slots - 1) * a.gu_step + 2 * a.I * (a.H / 256 * (a.t1 == 16 ? 66 : 50));
    g_begin[1] = a.down;
    g_end[1] = a.down + (a.slots - 1) * a.down_step + a.H * (a.I / 256 * (a.t2 == 16 ? 66 : 50));
    g_outside = 0;
    const auto blocks = [](int values, int each) { return (unsigned) ((values + each - 1) / each); };
    grid_of(1 + blocks(a.T * a.H, kThreads), 1, 1, of_round<prep>, &a);
    grid_of(blocks(2 * a.I, kGuRows), groups, 1, a.t1 == 16 ? of_round<gate_up<16, 32>> : of_round<gate_up<19, 32>>, &a);
    grid_of(blocks((int) n * a.I, kThreads), 1, 1, of_round<act>, &a);
    grid_of(blocks(a.H, kDownRows), groups, 1, a.t2 == 16 ? of_round<down<16, 8>> : of_round<down<19, 8>>, &a);
    grid_of(blocks(a.T * a.H, kThreads), 1, 1, of_round<total>, &a);
    return g_outside;
}

extern "C" int formhp_gguf_unpack_abi(void) { return (int) sizeof(Unpack); }
extern "C" int formhp_gguf_unpack_run(const Unpack* p, void*) {
    if (p->matrices < 1 || p->rows < 32 || p->rows % 32 || p->in < 256 || p->in % 256 || (p->type != 16 && p->type != 19)) return -1;
    g_begin[0] = nullptr;
    g_end[0] = reinterpret_cast<const uint8_t*>(UINTPTR_MAX);    // (every read is let through: the matrices lie anywhere)
    grid_of((unsigned) p->rows / 32, (unsigned) p->in / 256, (unsigned) p->matrices, p->type == 16 ? of_unpack<16> : of_unpack<19>, p);
    return 0;
}
