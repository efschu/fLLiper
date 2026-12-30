// SPDX-License-Identifier: Apache-2.0
//
// formhp_ds41_markov_sim.cpp -- the kernel of formhp_ds41_markov.cuh on the host, as it stands: over formhp_host_sim.h (a block = std::threads and a barrier), one block behind the other, in either order.
#define FORMHP_HOST_SIM 1
#include <math.h>

#include <cmath>
#include <cstdint>
#include <cstring>

#include "formhp_host_sim.h"

static float g_lane[8][32];
static SimBarrier g_warp[8];
inline float __shfl_xor_sync(unsigned, float v, int o) {
    const int w = (int) (threadIdx.x >> 5), l = (int) (threadIdx.x & 31u);
    g_lane[w][l] = v;
    g_warp[w].wait();
    const float r = g_lane[w][l ^ o];
    g_warp[w].wait();
    return r;
}
static uint32_t g_word[8][32];
inline uint32_t __shfl_xor_sync(unsigned, uint32_t v, int o) {
    const int w = (int) (threadIdx.x >> 5), l = (int) (threadIdx.x & 31u);
    g_word[w][l] = v;
    g_warp[w].wait();
    const uint32_t r = g_word[w][l ^ o];
    g_warp[w].wait();
    return r;
}
inline int atomicAdd(int32_t* p, int v) { return __atomic_fetch_add(p, v, __ATOMIC_ACQ_REL); }
inline int atomicExch(int32_t* p, int v) { return __atomic_exchange_n(p, v, __ATOMIC_ACQ_REL); }
inline formhp_u64 atomicExch(formhp_u64* p, formhp_u64 v) { return __atomic_exchange_n(p, v, __ATOMIC_ACQ_REL); }
inline void atomicMax(formhp_u64* p, formhp_u64 v) {
    formhp_u64 was = __atomic_load_n(p, __ATOMIC_ACQUIRE);
    while (was < v && !__atomic_compare_exchange_n(p, &was, v, false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
    }
}

namespace formhp_ds41_markov {
inline float half_value(uint16_t b) { _Float16 h; std::memcpy(&h, &b, 2); return (float) h; }
}  // namespace formhp_ds41_markov

#include "formhp_ds41_markov.cuh"

using namespace formhp_ds41_markov;

static std::mutex g_one;
static int g_backwards = 0;
template <int N, bool FB, bool TB>
static int go(const Step& a) {
    std::lock_guard<std::mutex> lk(g_one);
    for (auto& b : g_warp) b.reset(32);
    const int blocks = a.V / kRows;
    for (int k = 0; k < blocks; ++k) {
        blockIdx.x = (unsigned) (g_backwards ? blocks - 1 - k : k);
        formhp_sim_run_block((unsigned) kThreads, [&] {
            if (a.want) steps<N, FB, TB, true>(a);
            else steps<N, FB, TB, false>(a);
        });
    }
    return 0;
}
template <int N>
static int of(const Step& a) {
    return a.front_bf16 ? (a.table_bf16 ? go<N, true, true>(a) : go<N, true, false>(a)) : (a.table_bf16 ? go<N, false, true>(a) : go<N, false, false>(a));
}

extern "C" void formhp_ds41_markov_sim_backwards(int on) { g_backwards = on; }
extern "C" int formhp_ds41_markov_sim_abi() { return (int) sizeof(Step); }
extern "C" int formhp_ds41_markov_sim_step(const Step* a, void*) {
    if (refuses(a)) return -1;
    return a->n == 1 ? of<1>(*a) : a->n == 2 ? of<2>(*a) : a->n == 3 ? of<3>(*a) : of<4>(*a);
}
