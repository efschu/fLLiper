// SPDX-License-Identifier: Apache-2.0
//
// formhp_v100_grouped_sim.cpp - the grouped V100 decode kernels on the host (formhp-v100grouped-1110, K1a): the UNMODIFIED device source
// (formhp_v100_grouped_kernels.cuh) compiled with g++ over the host simulation of the CUDA primitives (formhp_host_sim.h: blocks of N std::threads, a block
// barrier) plus what these kernels add: the fp16 type with correctly rounded conversions / products, the integer atomics, the cache-hinted loads (plain loads
// on the host) and the Volta mma.sync m8n8k4 as a warp-level exchange (each thread posts its A / B registers, the warp barrier, each thread reads the
// providers of its output elements -- the lane -> (row, column) maps are the ones the kernels use, from 1Cat's grouped op that runs on the card). CPU tests
// drive the REAL plan / W13 / W2 / reduce logic against numpy references. It proves the algorithm and the data layout, not PTX scheduling or HBM speed
// (the V100 test stage `scaling` of tools/v100/v100_formats_gpu_test.py does that, in a boot gap).
#define FORMHP_HOST_SIM 1
#include <math.h>

#include <cstring>
#include <memory>

#include "formhp_host_sim.h"

// ---- fp16 ------------------------------------------------------------------------------------------------------------------------------
struct half {
    uint16_t x;
};
struct half2 {
    half x, y;
};
inline float __half2float(half h)
{
    const uint32_t s = (uint32_t) (h.x & 0x8000u) << 16;
    uint32_t e = (h.x >> 10) & 0x1f, m = h.x & 0x3ff;
    uint32_t bits;
    if (e == 0) {
        if (m == 0) {
            bits = s;
        } else {  // subnormal: normalise
            e = 127 - 15 + 1;
            while (!(m & 0x400)) {
                m <<= 1;
                --e;
            }
            m &= 0x3ff;
            bits = s | (e << 23) | (m << 13);
        }
    } else if (e == 31) {
        bits = s | 0x7f800000u | (m << 13);
    } else {
        bits = s | ((e + 127 - 15) << 23) | (m << 13);
    }
    return __uint_as_float(bits);
}
inline half __float2half_rn(float f)
{
    const uint32_t x = __float_as_uint(f);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const int32_t e = (int32_t) ((x >> 23) & 0xff);
    uint32_t m = x & 0x7fffffu;
    if (e == 0xff) return half{(uint16_t) (sign | 0x7c00u | (m ? 0x200u : 0u))};
    int32_t he = e - 127 + 15;
    if (he >= 31) return half{(uint16_t) (sign | 0x7c00u)};
    if (he <= 0) {
        if (he < -10) return half{(uint16_t) sign};
        m |= 0x800000u;
        const int shift = 14 - he;
        uint32_t hm = m >> shift;
        const uint32_t rem = m & ((1u << shift) - 1u), halfway = 1u << (shift - 1);
        if (rem > halfway || (rem == halfway && (hm & 1u))) ++hm;
        return half{(uint16_t) (sign | hm)};
    }
    uint32_t hm = m >> 13;
    const uint32_t rem = m & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (hm & 1u))) {
        ++hm;
        if (hm == 0x400u) {
            hm = 0;
            ++he;
            if (he >= 31) return half{(uint16_t) (sign | 0x7c00u)};
        }
    }
    return half{(uint16_t) (sign | ((uint32_t) he << 10) | hm)};
}
inline half __hmul(half a, half b) { return __float2half_rn(__half2float(a) * __half2float(b)); }  // the fp32 product of two halves is exact: one rounding
inline half __hfma(half a, half b, half c) { return __float2half_rn(fmaf(__half2float(a), __half2float(b), __half2float(c))); }
inline half2 __hmul2(half2 a, half2 b) { return half2{__hmul(a.x, b.x), __hmul(a.y, b.y)}; }
inline half2 __halves2half2(half a, half b) { return half2{a, b}; }

// ---- loads / atomics -------------------------------------------------------------------------------------------------------------------
template <typename T>
inline T __ldg(const T* p)
{
    return *p;
}
template <typename T>
inline T __ldcs(const T* p)
{
    return *p;
}
inline int atomicAdd(int* p, int v) { return __atomic_fetch_add(p, v, __ATOMIC_ACQ_REL); }
inline unsigned long long atomicAdd(unsigned long long* p, unsigned long long v) { return __atomic_fetch_add(p, v, __ATOMIC_ACQ_REL); }

// ---- mma.sync.m8n8k4 (f32 accumulate) as a warp exchange ---------------------------------------------------------------------------------
inline thread_local SimBarrier* t_warp_barrier = nullptr;
struct MmaSlot {
    uint32_t a0, a1, b0, b1;
};
inline thread_local MmaSlot* t_mma = nullptr;  // the block's own (qwen-v100-1223: several blocks may run at once)
inline float sim_half_of(uint32_t word, int which) { return __half2float(half{(uint16_t) (which ? (word >> 16) : (word & 0xffffu))}); }
inline void sim_mma(float* C, uint32_t A0, uint32_t A1, uint32_t B0, uint32_t B1)
{
    const unsigned tid = threadIdx.x, lane = tid & 31, base = tid - lane, quad = (lane >> 2) & 3;
    t_mma[tid] = MmaSlot{A0, A1, B0, B1};
    t_warp_barrier->wait();
    float add[8];
    for (int i = 0; i < 8; ++i) {
        const int r = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);                       // output row of C[i] in this lane
        const int c = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);               // output column
        const MmaSlot& pa = t_mma[base + quad * 4 + (r & 3) + ((r >> 2) ? 16 : 0)];       // the lane that supplies A row r of this quad pair
        const MmaSlot& pb = t_mma[base + quad * 4 + (c & 3) + ((c >> 2) ? 16 : 0)];       // the lane that supplies B column c
        float s = 0.0f;
        s += sim_half_of(pa.a0, 0) * sim_half_of(pb.b0, 0);
        s += sim_half_of(pa.a0, 1) * sim_half_of(pb.b0, 1);
        s += sim_half_of(pa.a1, 0) * sim_half_of(pb.b1, 0);
        s += sim_half_of(pa.a1, 1) * sim_half_of(pb.b1, 1);
        add[i] = s;
    }
    t_warp_barrier->wait();
    for (int i = 0; i < 8; ++i) C[i] += add[i];
}
#define FORMHP_SM70_MMA_8N8K4(C, A0, A1, B0, B1) sim_mma(C, A0, A1, B0, B1)

#include "formhp_v100_grouped_kernels.cuh"

using namespace formhp_v100g;

// ---- one block of n threads, with a barrier per warp (mma) and one for the block (__syncthreads) ---------------------------------------------
template <typename F>
static void run_block(unsigned n, F&& body)
{
    SimBarrier bar;
    bar.reset(n);
    const unsigned nw = (n + 31) / 32;
    std::unique_ptr<SimBarrier[]> wb(new SimBarrier[nw]);
    for (unsigned w = 0; w < nw; ++w) wb[w].reset(n - 32 * w < 32 ? n - 32 * w : 32);
    std::vector<MmaSlot> slots(n);
    std::vector<std::thread> ts;
    ts.reserve(n);
    for (unsigned i = 0; i < n; ++i)
        ts.emplace_back([&, i] {
            threadIdx.x = i;
            blockDim.x = n;
            t_sim_barrier = &bar;
            t_warp_barrier = &wb[i / 32];
            t_mma = slots.data();
            body();
        });
    for (auto& t : ts) t.join();
}

template <typename K>
static void run_grid(dim3 grid, unsigned threads, K&& kernel)
{
    gridDim = grid;
    for (unsigned by = 0; by < grid.y; ++by)
        for (unsigned bx = 0; bx < grid.x; ++bx) {
            blockIdx = dim3{bx, by, 0};
            run_block(threads, kernel);
        }
}

extern "C" {

int formhp_v100g_sim_abi(int* out, int n)
{
    if (n < 6) return -1;
    out[0] = kPack;
    out[1] = kShards;
    out[2] = kLocalMax;
    out[3] = kMaxLookups;
    out[4] = kRoutes;
    out[5] = kExperts;
    return 0;
}

// plan + bf16 -> fp16 convert: gridDim.x = 1 + conv_blocks (block 0 = the plan on `threads` threads, >= kLocalMax)
int formhp_v100g_sim_plan(const int32_t* ids, const int32_t* g2l, const uint16_t* h_bf16, uint16_t* x16, int32_t* rows, int32_t* experts, int32_t* sizes,
                          int32_t* total, int32_t* lk_valid, unsigned long long* stats, int tokens, int hidden, int threads, int conv_blocks)
{
    if (threads < kLocalMax || tokens < 1 || tokens * kRoutes > kMaxLookups) return 1;
    run_grid(dim3{(unsigned) (1 + conv_blocks), 1, 1}, (unsigned) threads, [&] {
        plan_kernel(ids, g2l, h_bf16, reinterpret_cast<half*>(x16), rows, experts, sizes, total, lk_valid, stats, tokens, hidden);
    });
    return 0;
}

// geom 0 = the small test shape (H 64, quarter inter 32), geom 1 = the production shape (H 2560, quarter inter 160)
int formhp_v100g_sim_w13(int geom, int interleaved, const uint16_t* x16, const uint32_t* w13, const uint8_t* c13, const float* g13, const int32_t* rows,
                         const int32_t* experts, const int32_t* sizes, const int32_t* total, uint16_t* inter, int packs_in_flight, int packs_max)
{
    if (packs_in_flight < 1 || (geom != 0 && geom != 1)) return 1;
    const half* x = reinterpret_cast<const half*>(x16);
    half* o = reinterpret_cast<half*>(inter);
    const unsigned gy = (unsigned) (packs_in_flight < packs_max ? packs_in_flight : packs_max);
#define RUN13(H_, IQ_, I_) \
    run_grid(dim3{(unsigned) (kShards * (IQ_ / 32)), gy, 1}, 256, [&] { grouped_w13_kernel<H_, IQ_, I_>(x, w13, c13, g13, rows, experts, sizes, total, o, packs_max); })
    if (geom == 0) {
        if (interleaved) RUN13(64, 32, true); else RUN13(64, 32, false);
    } else {
        if (interleaved) RUN13(2560, 160, true); else RUN13(2560, 160, false);
    }
#undef RUN13
    return 0;
}

int formhp_v100g_sim_w2(int geom, const uint16_t* inter, const uint32_t* w2, const uint8_t* c2, const float* g2, const int32_t* rows, const int32_t* experts,
                        const int32_t* sizes, const int32_t* total, uint16_t* routed, int packs_in_flight, int packs_max)
{
    if (packs_in_flight < 1 || (geom != 0 && geom != 1)) return 1;
    const half* x = reinterpret_cast<const half*>(inter);
    half* o = reinterpret_cast<half*>(routed);
    const int pif = packs_in_flight < packs_max ? packs_in_flight : packs_max;
    const unsigned gy = (unsigned) ((pif + 3) / 4);
    if (geom == 0)
        run_grid(dim3{64 / 32, gy, 1}, 128, [&] { grouped_w2_kernel<64, 32>(x, w2, c2, g2, rows, experts, sizes, total, o, packs_max); });
    else
        run_grid(dim3{2560 / 32, gy, 1}, 128, [&] { grouped_w2_kernel<2560, 160>(x, w2, c2, g2, rows, experts, sizes, total, o, packs_max); });
    return 0;
}

int formhp_v100g_sim_reduce(int geom, const uint16_t* routed, const float* topk_w, const int32_t* lk_valid, float* out, int tokens)
{
    if (tokens < 1 || (geom != 0 && geom != 1)) return 1;
    const half* r = reinterpret_cast<const half*>(routed);
    if (geom == 0)
        run_grid(dim3{1, (unsigned) tokens, 1}, 256, [&] { grouped_reduce_kernel<64>(r, topk_w, lk_valid, out); });
    else
        run_grid(dim3{10, (unsigned) tokens, 1}, 256, [&] { grouped_reduce_kernel<2560>(r, topk_w, lk_valid, out); });
    return 0;
}

}  // extern "C"
