// SPDX-License-Identifier: MIT AND Apache-2.0
//
// formhp_ds41_small_sim.cpp -- the kernels of formhp_ds41_small.cuh on the host, as they stand: over formhp_host_sim.h (a block = std::threads and a barrier) and the warp's shuffle.
// It proves which value goes where, and nothing about the card's memory order or its speed.
#define FORMHP_HOST_SIM 1
#include <math.h>
#include <cmath>
#include <cstdint>
#include <cstring>

#include "formhp_host_sim.h"

#define __restrict__
inline float4 make_float4(float a, float b, float c, float d) { return float4{a, b, c, d}; }

static float g_lane[32][32];
static SimBarrier g_warp[32];
inline float __shfl_xor_sync(unsigned, float v, int o) {
    const int w = (int) (threadIdx.x >> 5), l = (int) (threadIdx.x & 31u);
    g_lane[w][l] = v;
    g_warp[w].wait();
    const float r = g_lane[w][l ^ o];
    g_warp[w].wait();
    return r;
}

inline uint32_t atomicOr(uint32_t* p, uint32_t v) { return __atomic_fetch_or(p, v, __ATOMIC_RELAXED); }
inline int atomicAdd(int* p, int v) { return __atomic_fetch_add(p, v, __ATOMIC_RELAXED); }
inline unsigned long long atomicAdd(unsigned long long* p, unsigned long long v) { return __atomic_fetch_add(p, v, __ATOMIC_RELAXED); }
inline int __popc(uint32_t v) { return __builtin_popcount(v); }

namespace formhp_ds41_small {
inline float half_value(uint16_t b) { _Float16 h; std::memcpy(&h, &b, 2); return (float) h; }
inline uint16_t half_bits(float v) { const _Float16 h = (_Float16) v; uint16_t b; std::memcpy(&b, &h, 2); return b; }
inline uint32_t two_of(uint32_t a, uint32_t b, bool sub) {
    uint32_t r = 0u;
    for (int i = 0; i < 32; i += 16) {
        const _Float16 x = (_Float16) half_value((uint16_t) (a >> i)), y = (_Float16) half_value((uint16_t) (b >> i));
        r |= (uint32_t) half_bits(sub ? (float) (_Float16) (x - y) : (float) (_Float16) (x * y)) << i;
    }
    return r;
}
inline uint32_t two_sub(uint32_t a, uint32_t b) { return two_of(a, b, true); }
inline uint32_t two_mul(uint32_t a, uint32_t b) { return two_of(a, b, false); }
// the warp's operation: every lane lays down its parts of the two matrices, meets the others, takes its four sums, meets them again
static float g_a[32][16][16], g_b[32][16][8];
inline void mma16816(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    const int w = (int) (threadIdx.x >> 5), g = (int) (threadIdx.x & 31u) >> 2, c = (int) (threadIdx.x & 3u);
    const auto lay = [&](float* to, uint32_t v, int stride) {
        to[0] = half_value((uint16_t) v);
        to[stride] = half_value((uint16_t) (v >> 16));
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
inline void grid_wait() {}
inline void grid_go() {}
}  // namespace formhp_ds41_small

#include "formhp_ds41_small.cuh"

using namespace formhp_ds41_small;

// the blocks of the grid one after the other (their shared memory is a static), in either order: no block may count on another one's having run
static std::mutex g_one;
static int g_backwards = 0;
template <typename F>
static int launch(int blocks, int threads, F&& block) {
    std::lock_guard<std::mutex> lk(g_one);
    for (auto& b : g_warp) b.reset(32);
    for (int k = 0; k < blocks; ++k) {
        blockIdx.x = (unsigned) (g_backwards ? blocks - 1 - k : k);
        formhp_sim_run_block((unsigned) threads, block);
    }
    return 0;
}

template <int G, bool H>
static int go_dots(const Dots& a) {
    const int blocks = a.R * (a.w2 ? 2 : 1) / G;
    switch (a.T) {
        case 1: return launch(blocks, kDThreads, [&] { dots<G, 1, H>(a); });
        case 2: return launch(blocks, kDThreads, [&] { dots<G, 2, H>(a); });
        case 3: return launch(blocks, kDThreads, [&] { dots<G, 3, H>(a); });
        case 4: return launch(blocks, kDThreads, [&] { dots<G, 4, H>(a); });
        case 5: return launch(blocks, kDThreads, [&] { dots<G, 5, H>(a); });
        case 6: return launch(blocks, kDThreads, [&] { dots<G, 6, H>(a); });
        case 7: return launch(blocks, kDThreads, [&] { dots<G, 7, H>(a); });
        case 12: return launch(blocks, kDThreads, [&] { dots<G, 12, H>(a); });
        case 16: return launch(blocks, kDThreads, [&] { dots<G, 16, H>(a); });
        default: return launch(blocks, kDThreads, [&] { dots<G, 8, H>(a); });
    }
}

extern "C" void formhp_ds41_small_sim_backwards(int on) { g_backwards = on; }
extern "C" int formhp_ds41_small_sim_abi(int which) {
    constexpr size_t size[] = {sizeof(Dots), sizeof(Squeeze), sizeof(Ask), sizeof(Pick), sizeof(Norm), sizeof(Six), sizeof(Mix), sizeof(Open), sizeof(Fold), sizeof(Settle), sizeof(Choose), sizeof(SixWide)};
    return which < 0 || which >= (int) (sizeof(size) / sizeof(size[0])) ? -1 : (int) size[which];
}
extern "C" int formhp_ds41_small_sim_dots(const Dots* a, void*) {
    if (dots_refuses(a)) return -1;
    if (dots_rows(a) == 3) return a->half ? go_dots<3, true>(*a) : go_dots<3, false>(*a);
    return a->half ? go_dots<1, true>(*a) : go_dots<1, false>(*a);
}
extern "C" int formhp_ds41_small_sim_squeeze(const Squeeze* a, void*) { return squeeze_refuses(a) ? -1 : launch(a->T, kLat, [&] { squeeze(*a); }); }
extern "C" int formhp_ds41_small_sim_ask(const Ask* a, void*) {
    return ask_refuses(a) ? -1 : launch((a->T * a->heads + kAskHeads - 1) / kAskHeads, kKey * kAskHeads, [&] { ask(*a); });
}
extern "C" int formhp_ds41_small_sim_pick(const Pick* a, void*) { return pick_refuses(a) ? -1 : launch((a->T + 3) / 4, 128, [&] { pick(*a); }); }
extern "C" int formhp_ds41_small_sim_choose(const Choose* a, void*) {
    if (choose_refuses(a)) return -1;
    return launch(1, a->T * 32, [&] { a->E == 32 * 12 ? choose<12>(*a) : choose<16>(*a); });
}
extern "C" int formhp_ds41_small_sim_norm(const Norm* a, void*) { return norm_refuses(a) ? -1 : launch(a->T, kDThreads, [&] { norm(*a); }); }
template <int NT>
static int go_six(const Six& a) { return launch(a.R / kMRows * (a.D / kMCols), kMThreads, [&] { six<NT>(a); }); }
extern "C" int formhp_ds41_small_sim_six(const Six* a, void*) {
    if (six_refuses(a)) return -1;
    switch (a->T) {
        case 1: return go_six<1>(*a);
        case 2: return go_six<2>(*a);
        case 3: return go_six<3>(*a);
        case 4: return go_six<4>(*a);
        case 5: return go_six<5>(*a);
        case 6: return go_six<6>(*a);
        case 7: return go_six<7>(*a);
        default: return go_six<8>(*a);
    }
}
extern "C" int formhp_ds41_small_sim_six_wide(const SixWide* a, void*) {
    if (six_wide_refuses(a)) return -1;
    return launch(a->R / kMRows * (a->D / kMCols), kQWarps * 32, [&] { a->T > 8 ? six_wide<2>(*a) : six_wide<1>(*a); });
}
extern "C" int formhp_ds41_small_sim_mix(const Mix* a, void*) { return mix_refuses(a) ? -1 : launch(a->T * a->n, kDThreads, [&] { mix(*a); }); }
extern "C" int formhp_ds41_small_sim_open_rows(const Open* a, void*) { return open_refuses(a) ? -1 : launch((a->R + kMWarps - 1) / kMWarps, kMThreads, [&] { open_rows(*a); }); }
template <int NT>
static int go_fold(const Fold& a) { return launch(kFStreams * kFOuts / kFRows, kDThreads, [&] { fold<NT>(a); }); }
extern "C" int formhp_ds41_small_sim_fold(const Fold* a, void*) {
    if (fold_refuses(a)) return -1;
    switch (a->T) {
        case 1: return go_fold<1>(*a);
        case 2: return go_fold<2>(*a);
        case 3: return go_fold<3>(*a);
        case 4: return go_fold<4>(*a);
        case 5: return go_fold<5>(*a);
        case 6: return go_fold<6>(*a);
        case 7: return go_fold<7>(*a);
        default: return go_fold<8>(*a);
    }
}
extern "C" int formhp_ds41_small_sim_settle(const Settle* a, void*) { return settle_refuses(a) ? -1 : launch(1, kDTokens * 32, [&] { settle(*a); }); }
