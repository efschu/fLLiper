// SPDX-License-Identifier: MIT AND Apache-2.0
//
// formhp_ds41_search_sim.cpp -- the kernels of formhp_ds41_search.cuh on the host, as they stand: over formhp_host_sim.h (a block = so many std::threads and a barrier), the warp's shuffle, copies into shared
// memory that arrive when they are waited for and no sooner, and the FP4 product with its registers laid out as Basalt's kernel has them: A (16 x 64) lies in four registers a lane, rows L / 4 and L / 4 + 8,
// values 8 (L % 4) .. + 7 of the first 32 and of the second; B (64 x 8) in two, column L / 4; C in four, rows L / 4 and L / 4 + 8, columns 2 (L % 4) and the next; A's scales of row L / 4 in an even lane,
// those of row L / 4 + 8 in an odd one, a byte for each 32 values.
// It proves which value goes where, and nothing about the card's own arithmetic or its speed.
#define FORMHP_HOST_SIM 1
#include <math.h>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "formhp_host_sim.h"

struct Lane { uint32_t a[4], b[2], sa, sb; float f; };
static Lane g_lane[16][32];
static SimBarrier g_warp[16];
inline Lane* mine() { return g_lane[threadIdx.x >> 5]; }
inline int lane_of() { return (int) (threadIdx.x & 31u); }
inline void meet() { g_warp[threadIdx.x >> 5].wait(); }

inline float __shfl_xor_sync(unsigned, float v, int o) {
    mine()[lane_of()].f = v;
    meet();
    const float r = mine()[lane_of() ^ o].f;
    meet();
    return r;
}

namespace formhp_ds41s {
struct Copy { void* dst; const void* src; int bytes; };
static thread_local std::vector<std::vector<Copy>> t_ahead;          // (the last one is still being filled)
inline void ahead16(void* dst, const void* src, int bytes) {
    if (((uintptr_t) dst | (uintptr_t) src) & 15u) std::abort();
    if (t_ahead.empty()) t_ahead.emplace_back();
    t_ahead.back().push_back({dst, src, bytes});
}
inline void ahead_group() {
    if (t_ahead.empty()) t_ahead.emplace_back();
    t_ahead.emplace_back();
}
inline void ahead_wait() {
    while (t_ahead.size() > 2) {                                     // (one group sent and the open one stay)
        for (const Copy& c : t_ahead.front()) {
            std::memset(c.dst, 0, 16);
            std::memcpy(c.dst, c.src, (size_t) c.bytes);
        }
        t_ahead.erase(t_ahead.begin());
    }
}
inline double value(uint32_t code) {
    static const double v[8] = {0, 0.5, 1, 1.5, 2, 3, 4, 6};
    return (code & 8u) ? -v[code & 7u] : v[code & 7u];
}
inline void mma_fp4(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1, uint32_t sa, uint32_t sb) {
    const int L = lane_of(), i = L >> 2, n = (L & 3) * 2;
    Lane& me = mine()[L];
    for (int k = 0; k < 4; ++k) me.a[k] = a[k];
    me.b[0] = b0;
    me.b[1] = b1;
    me.sa = sa;
    me.sb = sb;
    meet();
    for (int half = 0; half < 2; ++half)
        for (int col = 0; col < 2; ++col) {
            double s = 0.0;
            for (int k = 0; k < 64; ++k) {
                const int part = k >> 5, at = (k & 31) >> 3, bit = 4 * (k & 7);
                const uint32_t x = mine()[i * 4 + at].a[part * 2 + half] >> bit, y = mine()[(n + col) * 4 + at].b[part] >> bit;
                const uint32_t ex = (mine()[i * 4 + half].sa >> (8 * part)) & 0xffu, ey = (mine()[(n + col) * 4].sb >> (8 * part)) & 0xffu;
                s += value(x) * value(y) * std::ldexp(1.0, (int) ex + (int) ey - 254);
            }
            c[half * 2 + col] += (float) s;
        }
    meet();
}
inline float wide_of(uint32_t b) {
    _Float16 h;
    const uint16_t v = (uint16_t) (b << 8);
    std::memcpy(&h, &v, 2);
    return (float) h;
}
}  // namespace formhp_ds41s

#define FORMHP_DS41S_SMEM(name, bytes) alignas(128) static unsigned char name[bytes]
#include "formhp_ds41_search.cuh"

static std::mutex g_one;                                             // (the block's shared memory is a static)

extern "C" int formhp_ds41_search_abi(void) { return (int) (sizeof(formhp_ds41s::Args) * 1000 + sizeof(formhp_ds41s::PackArgs)); }

template <typename F>
static void grid(int across, int down, int threads, F&& body) {
    std::lock_guard<std::mutex> lk(g_one);
    for (auto& b : g_warp) b.reset(32);
    for (int y = 0; y < down; ++y)
        for (int x = 0; x < across; ++x) {
            blockIdx.x = (unsigned) x;
            blockIdx.y = (unsigned) y;
            formhp_sim_run_block((unsigned) threads, [&] {
                formhp_ds41s::t_ahead.clear();
                body();
            });
        }
}

extern "C" int formhp_ds41_search_every(const formhp_ds41s::Args* a, void*) {
    using namespace formhp_ds41s;
    grid(a->across, (a->T + kTok - 1) / kTok, kThreads, [&] { every(*a); });
    return 0;
}

extern "C" int formhp_ds41_search_pack(const formhp_ds41s::PackArgs* a, void*) {
    using namespace formhp_ds41s;
    std::lock_guard<std::mutex> lk(g_one);
    blockIdx.y = 0;
    for (int64_t b = 0; b < (a->n * 4 + kPackThreads - 1) / kPackThreads; ++b) {
        blockIdx.x = (unsigned) b;
        for (unsigned i = 0; i < (unsigned) kPackThreads; ++i) {     // (no thread waits for another)
            threadIdx.x = i;
            pack(*a);
        }
    }
    return 0;
}
