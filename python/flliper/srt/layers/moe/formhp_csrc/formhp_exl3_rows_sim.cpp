// SPDX-License-Identifier: MIT AND Apache-2.0
//
// formhp_exl3_rows_sim.cpp -- the kernel of formhp_exl3_rows.cuh on the host, as it stands: over formhp_host_sim.h (a block = std::threads and a barrier). A copy that goes ahead on a card is over at once here, so the
// ring's order is proven and the card's waiting for it is not.
#define FORMHP_HOST_SIM 1
#include <math.h>
#include <cmath>
#include <cstdint>
#include <cstring>

#include "formhp_host_sim.h"

struct float2 {
    float x, y;
};
inline float4 make_float4(float a, float b, float c, float d) { return float4{a, b, c, d}; }

static float g_lane[8][32];
static SimBarrier g_warp[8];
inline void __syncwarp() { g_warp[threadIdx.x >> 5].wait(); }
inline float __shfl_xor_sync(unsigned, float v, int o) {
    const int w = (int) (threadIdx.x >> 5), l = (int) (threadIdx.x & 31u);
    g_lane[w][l] = v;
    __syncwarp();
    const float r = g_lane[w][l ^ o];
    __syncwarp();
    return r;
}
inline uint32_t __funnelshift_r(uint32_t lo, uint32_t hi, unsigned by) { return (uint32_t) ((((uint64_t) hi << 32) | lo) >> (by & 31u)); }
inline float __ldcg(const float* p) { return *p; }
inline int atomicAdd(int32_t* p, int v) { return __atomic_fetch_add(p, v, __ATOMIC_ACQ_REL); }

namespace formhp_exl3_rows {
inline float half_value(uint16_t b) { _Float16 h; std::memcpy(&h, &b, 2); return (float) h; }
inline uint16_t half_bits(float v) { const _Float16 h = (_Float16) v; uint16_t b; std::memcpy(&b, &h, 2); return b; }
inline uint32_t byte_sum(uint32_t v, uint32_t start) { return start + (v & 255u) + ((v >> 8) & 255u) + ((v >> 16) & 255u) + (v >> 24); }
inline void copy_ahead(void* to, const void* from) { std::memcpy(to, from, 16); }
inline void copies_end() {}
template <int left>
inline void copies_wait() {}
alignas(16) static uint32_t g_smem[16384];
}  // namespace formhp_exl3_rows
#define FRX_SHF(dst, lo, hi, by) (dst) = __funnelshift_r((lo), (hi), (by))
#define FRX_BFE16(dst, src, by) (dst) = ((src) >> (by)) & 0xffffu
#define FRX_SMEM g_smem

#include "formhp_exl3_rows.cuh"

using namespace formhp_exl3_rows;

// the blocks of the grid one after the other, in either order: whoever comes last adds the slices up
static std::mutex g_one;
static int g_backwards = 0;
template <typename F>
static int launch(int blocks, F&& block) {
    std::lock_guard<std::mutex> lk(g_one);
    for (auto& b : g_warp) b.reset(32);
    for (int k = 0; k < blocks; ++k) {
        for (auto& w : g_smem) w = 0x7fc00000u;                 // (no number: nobody counts on what stood there)
        blockIdx.x = (unsigned) (g_backwards ? blocks - 1 - k : k);
        formhp_sim_run_block((unsigned) kThreads, block);
    }
    return 0;
}
template <int bits, int M>
static int go(const Rows& a) {
    const int blocks = a.mats * (a.widest / 128) * a.split;
    return a.fp32 ? launch(blocks, [&] { rows<bits, M, true>(a); }) : launch(blocks, [&] { rows<bits, M, false>(a); });
}

extern "C" void formhp_exl3_rows_sim_backwards(int on) { g_backwards = on; }
extern "C" int formhp_exl3_rows_sim_abi() { return (int) sizeof(Rows); }
extern "C" int formhp_exl3_rows_sim_choice(const Rows* a, int sms, int bytes) {          // on a card with ``bytes`` of shared memory an SM and nothing else in the way
    return choose(a, sms, [&](int most) { const int s = (int) ((size_t) bytes / shared_bytes(most, a->bits, a->M)); return s < 1 ? 1 : s; });
}
extern "C" int formhp_exl3_rows_sim_launch(Rows* a, void*) {
    if (refuses(a) || (a->M != 6 && a->M != 8 && a->M != 12)) return -1;
    int least, most;
    bounds(a, least, most);
    if (a->split == 0) a->split = least;
    if (a->split < least || a->split > most || shared_bytes(up(a->k / 128, a->split), a->bits, a->M) > sizeof(g_smem)) return -2;
    if (a->bits == 5) return a->M == 6 ? go<5, 6>(*a) : a->M == 8 ? go<5, 8>(*a) : go<5, 12>(*a);
    return a->M == 6 ? go<6, 6>(*a) : a->M == 8 ? go<6, 8>(*a) : go<6, 12>(*a);
}
