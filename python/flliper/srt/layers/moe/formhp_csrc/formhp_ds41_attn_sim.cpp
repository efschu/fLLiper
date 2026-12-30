// SPDX-License-Identifier: MIT AND Apache-2.0
//
// formhp_ds41_attn_sim.cpp -- the kernels of formhp_ds41_attn.cuh and formhp_ds41_attn_sm70.cuh on the host, as they stand: over formhp_host_sim.h (a block = 512 std::threads and a barrier), the
// warp's shuffle, and the two instructions of the tensor cores with the registers laid out as the PTX manual has them (ldmatrix .x4: thread 8 i + r of the warp names
// row r of the 8 x 8 matrix i, thread L gets of every matrix row L / 4, values 2 (L % 4) and the next; mma .m16n8k16: A in four of those, B in two, C in one a half).
// It proves which value goes where, and nothing about the card's memory order or its speed.
#define FORMHP_HOST_SIM 1
#include <math.h>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "formhp_host_sim.h"

struct float2 { float x, y; };
struct __half { _Float16 v; };
struct __half2 { _Float16 x, y; };
inline __half __float2half_rn(float v) { return __half{(_Float16) v}; }
inline uint16_t __half_as_ushort(__half h) { uint16_t b; std::memcpy(&b, &h, 2); return b; }
inline __half2 __floats2half2_rn(float a, float b) { return __half2{(_Float16) a, (_Float16) b}; }
inline __half2 __float2half2_rn(float a) { return __floats2half2_rn(a, a); }
inline float2 __half22float2(__half2 h) { return float2{(float) h.x, (float) h.y}; }
inline __half2 __hmul2(__half2 a, __half2 b) { return __half2{(_Float16) ((float) a.x * (float) b.x), (_Float16) ((float) a.y * (float) b.y)}; }
inline float __expf(float x) { return std::exp(x); }
inline uint32_t __byte_perm(uint32_t x, uint32_t y, uint32_t s) {
    const uint64_t v = ((uint64_t) y << 32) | x;
    uint32_t r = 0;
    for (int i = 0; i < 4; ++i) r |= (uint32_t) ((v >> (8 * ((s >> (4 * i)) & 7u))) & 0xffu) << (8 * i);
    return r;
}

// ---- what a warp does together: every lane lays down its part, meets the others, takes what it is due, meets them again
struct Lane { const void* p; uint32_t a[4], b[2]; float f; };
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

namespace formhp_ds41 {
inline uint32_t two(uint16_t lo, uint16_t hi) { return (uint32_t) lo | ((uint32_t) hi << 16); }
inline void ldm(uint32_t (&r)[4], const void* p, bool turned) {
    const int L = lane_of(), i = L >> 2, j = (L & 3) * 2;
    if ((uintptr_t) p & 15u) std::abort();                    // (.aligned)
    mine()[L].p = p;
    meet();
    for (int k = 0; k < 4; ++k) {
        auto at = [&](int row, int col) { return static_cast<const uint16_t*>(mine()[8 * k + row].p)[col]; };
        r[k] = turned ? two(at(j, i), at(j + 1, i)) : two(at(i, j), at(i, j + 1));
    }
    meet();
}
inline void ldsm4(uint32_t (&r)[4], const void* p) { ldm(r, p, false); }
inline void ldsm4t(uint32_t (&r)[4], const void* p) { ldm(r, p, true); }

inline float half_at(const uint32_t* w, int hi) { _Float16 h; const uint16_t b = (uint16_t) (*w >> (16 * hi)); std::memcpy(&h, &b, 2); return (float) h; }
// this lane's four values of A B: rows L / 4 and L / 4 + 8, columns 2 (L % 4) and the next
inline void product(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    const int L = lane_of(), i = L >> 2, n = (L & 3) * 2;
    Lane& me = mine()[L];
    for (int k = 0; k < 4; ++k) me.a[k] = a[k];
    me.b[0] = b0;
    me.b[1] = b1;
    meet();
    for (int half = 0; half < 2; ++half)
        for (int col = 0; col < 2; ++col) {
            float s = 0.0f;
            for (int k = 0; k < 16; ++k) {
                const int part = k >> 3, at = (k & 7) >> 1, hi = k & 1;
                s += half_at(&mine()[i * 4 + at].a[part * 2 + half], hi) * half_at(&mine()[(n + col) * 4 + at].b[part], hi);
            }
            c[half * 2 + col] = s;
        }
    meet();
}
inline void mma32(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    float s[4];
    product(s, a, b0, b1);
    for (int i = 0; i < 4; ++i) c[i] += s[i];
}
inline void mma16(uint32_t (&c)[2], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    float s[4];
    product(s, a, b0, b1);
    for (int i = 0; i < 2; ++i) {
        const __half2 h = __floats2half2_rn(half_at(&c[i], 0) + s[2 * i], half_at(&c[i], 1) + s[2 * i + 1]);
        std::memcpy(&c[i], &h, 4);
    }
}
// mma.m8n8k4 (PTX ISA, "Matrix Fragments for mma.m8n8k4"): four products of 8 x 8 x 4 at once, quarter q = lanes 4 q .. 4 q + 3 and those + 16. A row by row; B column by column or (``rows``) row by row
inline void product884(float (&c)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1, bool rows) {
    const int L = lane_of(), q4 = L & 12, up = L >> 4;
    Lane& me = mine()[L];
    me.a[0] = a0; me.a[1] = a1;
    me.b[0] = b0; me.b[1] = b1;
    meet();
    auto by = [&](int r) -> const Lane& { return mine()[q4 + (r & 3) + (r >> 2) * 16]; };
    float s[8];
    for (int i = 0; i < 8; ++i) {
        const int row = (L & 1) + (i & 2) + up * 4, col = (i & 1) + (L & 2) + (i & 4);
        s[i] = 0.0f;
        for (int k = 0; k < 4; ++k)
            s[i] += half_at(&by(row).a[k >> 1], k & 1) * (rows ? half_at(&by(k + (col >> 2) * 4).b[(col & 3) >> 1], col & 1) : half_at(&by(col).b[k >> 1], k & 1));
    }
    meet();
    for (int i = 0; i < 8; ++i) c[i] += s[i];
}
inline void mma884_rc(float (&c)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) { product884(c, a0, a1, b0, b1, false); }
inline void mma884_rr(float (&c)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) { product884(c, a0, a1, b0, b1, true); }
}  // namespace formhp_ds41


#define FORMHP_DS41_SMEM(name, bytes) alignas(128) static unsigned char name[bytes]
#include "formhp_ds41_attn.cuh"
#include "formhp_ds41_attn_sm70.cuh"

// ---- launches: the blocks of the grid one after the other (their shared memory is a static)
#define __restrict__
#define __align__(n) __attribute__((aligned(n)))
typedef int cudaError_t;
inline int cudaGetLastError() { return 0; }
inline float rsqrtf(float x) { return 1.0f / std::sqrt(x); }
inline float4 make_float4(float a, float b, float c, float d) { return float4{a, b, c, d}; }
#include "formhp_ds41_round.cuh"
struct Grid {
    unsigned x, y;
    Grid(unsigned a, unsigned b = 1) : x(a), y(b) {}
};
static std::mutex g_one;
template <typename F>
void launch(Grid g, unsigned threads, F&& block) {
    std::lock_guard<std::mutex> lk(g_one);
    for (auto& b : g_warp) b.reset(32);
    for (blockIdx.y = 0; blockIdx.y < g.y; ++blockIdx.y)
        for (blockIdx.x = 0; blockIdx.x < g.x; ++blockIdx.x) formhp_sim_run_block(threads, block);
}
#define dim3 Grid
#define FORMHP_DS41_ALONE(...) __VA_ARGS__
#define FORMHP_DS41_GO(kernel, grid, threads, stream, args) ((void) (stream), launch(Grid grid, threads, [&] { FORMHP_DS41_ALONE kernel args; }))
#include "formhp_ds41_streams.cuh"

extern "C" int formhp_ds41_attn_sim_abi(void) { return (int) sizeof(formhp_ds41::Args); }

static int run(const formhp_ds41::Args* a, bool volta) {
    using namespace formhp_ds41;
    std::lock_guard<std::mutex> lk(g_one);                    // (the block's shared memory is a static)
    for (auto& b : g_warp) b.reset(32);
    for (int t = 0; t < a->T; ++t)
        for (int x = 0; x < kHeads / kM; ++x) {
            blockIdx.x = (unsigned) x;
            blockIdx.y = (unsigned) t;
            formhp_sim_run_block(kThreads, [&] { volta ? attend_sm70(*a) : a->acc == 16 ? attend<16>(*a) : attend<32>(*a); });
        }
    return 0;
}

extern "C" int formhp_ds41_attn_sim_run(const formhp_ds41::Args* a, void*) { return run(a, false); }
extern "C" int formhp_ds41_attn_sim_sm70_run(const formhp_ds41::Args* a, void*) { return run(a, true); }

extern "C" int formhp_ds41_round_abi_sim(void) { return (int) sizeof(formhp_ds41::RoundArgs); }

// a decode round's attention (formhp_ds41_round.cuh): 0, or a cudaError_t; -1 = arguments the kernels do not take. Nothing is launched then.
extern "C" int formhp_ds41_round_run_sim(const formhp_ds41::RoundArgs* a, void*) {
    using namespace formhp_ds41;
    if (round_refuses(a)) return -1;
    launch(Grid(a->parts, a->T * (kHeads / kRHeads)), kRThreads, [&] { a->acc == 16 ? round_part<16>(*a) : round_part<32>(*a); });
    launch(Grid(kHeads, a->T), kRThreads, [&] { round_join(*a); });
    return 0;
}

extern "C" int formhp_ds41_put_abi_sim(void) { return (int) sizeof(formhp_ds41::RowArgs); }

extern "C" int formhp_ds41_put_run_sim(const formhp_ds41::RowArgs* a, void*) {
    using namespace formhp_ds41;
    if (round_put_refuses(a)) return -1;
    launch(Grid(a->T), kRThreads, [&] { round_put(*a); });
    return 0;
}

extern "C" int formhp_ds41_close_abi_sim(void) { return (int) sizeof(formhp_ds41::CloseArgs); }

extern "C" int formhp_ds41_close_run_sim(const formhp_ds41::CloseArgs* a, void*) {
    using namespace formhp_ds41;
    if (round_close_refuses(a)) return -1;
    launch(Grid(a->turn.T), kTThreads, [&] { round_close(*a); });
    return 0;
}

extern "C" int formhp_ds41_turn_abi_sim(void) { return (int) sizeof(formhp_ds41::TurnArgs); }

extern "C" int formhp_ds41_turn_run_sim(const formhp_ds41::TurnArgs* a, void*) {
    using namespace formhp_ds41;
    if (round_turn_refuses(a)) return -1;
    launch(Grid(a->T), kTThreads, [&] { round_turn(*a); });
    return 0;
}
