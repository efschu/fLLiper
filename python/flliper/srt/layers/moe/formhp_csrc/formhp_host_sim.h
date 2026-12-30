// SPDX-License-Identifier: Apache-2.0
// Host simulation of the CUDA primitives the exchange kernels (formhp_xchg_kernels.cu) use -- formhp-v-1025.
//
// WHY: the exchange kernels are the new, GPU-untested part of the captured window and no GPU was available when they were written. The
// kernel BODIES are plain C++ over a handful of primitives (thread index, block barrier, system fence, acquire / release / relaxed flag
// access, write-through / uncached vector access, a clock); this header gives those primitives a std::thread + std::atomic meaning so the
// UNMODIFIED kernel source compiles with g++ (-DFORMHP_HOST_SIM, -x c++) and runs as ONE block of N host threads. The CPU tests then drive the
// real kernel logic (wire format offsets, seq / use arithmetic, spin, header check, deadline abort, seat-order sum, consumed flags) against
// the real Python peers. It proves the PROTOCOL logic, not PTX memory ordering or PCIe behaviour (that is the GPU window's job).
//
// Only compiled into the test-time library (formhp_xchg_sim.cpp); never part of the CUDA build.
#ifndef FORMHP_HOST_SIM_H
#define FORMHP_HOST_SIM_H

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

#include "formhp_door_common.h"  // the ONE include point of the generated protocol header

typedef unsigned long long formhp_u64;

#define __global__
#define __device__
#define __constant__
#define __host__
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __noinline__
#define __shared__ static

struct dim3 {
    unsigned x = 0, y = 0, z = 0;
};
inline thread_local dim3 threadIdx;
inline dim3 blockIdx;
inline thread_local dim3 blockDim;  // formhp-peerdev-1026: per launching thread (several blocks may run at once: host + peers)

struct uint4 {
    uint32_t x, y, z, w;
};
struct float4 {
    float x, y, z, w;
};
inline uint4 make_uint4(uint32_t a, uint32_t b, uint32_t c, uint32_t d) { return uint4{a, b, c, d}; }
struct uint2 {  // formhp-fenster-1027: 4 packed bf16 of the door's fused output row
    uint32_t x, y;
};
inline uint2 make_uint2(uint32_t a, uint32_t b) { return uint2{a, b}; }
inline float __uint_as_float(uint32_t u)
{
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
inline uint32_t __float_as_uint(float f)
{
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}

// ---- the block barrier and the system fence ------------------------------------------------------------------------------------------
struct SimBarrier {
    std::mutex m;
    std::condition_variable cv;
    unsigned n = 1, waiting = 0, gen = 0;
    bool any = false, said = false;  // __syncthreads_or: what this generation has gathered, what the last one came to
    void reset(unsigned k)
    {
        n = k;
        waiting = 0;
    }
    void wait()
    {
        std::unique_lock<std::mutex> lk(m);
        const unsigned g = gen;
        if (++waiting == n) {
            waiting = 0;
            said = any;
            any = false;
            ++gen;
            cv.notify_all();
        } else {
            cv.wait(lk, [&] { return g != gen; });
        }
    }
    bool wait_or(bool p)
    {
        if (p) {
            std::lock_guard<std::mutex> lk(m);
            any = true;
        }
        wait();
        return said;  // stands until every thread has come to the next barrier
    }
};
// formhp-peerdev-1026: one barrier PER LAUNCH (was one global barrier, reset by every launch): a peer's wait kernel may spin while the
// host's put kernel or the other peer's put kernel runs in another test thread. __shared__ variables stay function statics, so two
// launches of the SAME kernel must still not overlap (the test harness serialises per kernel function).
inline thread_local SimBarrier* t_sim_barrier = nullptr;
inline void __syncthreads() { t_sim_barrier->wait(); }
inline int __syncthreads_or(int p) { return t_sim_barrier->wait_or(p != 0) ? 1 : 0; }
inline void __threadfence_system() { std::atomic_thread_fence(std::memory_order_seq_cst); }
// formhp-v100pfkern-1109: the prefill wait's header re-read back-off
inline void __nanosleep(unsigned ns) { std::this_thread::sleep_for(std::chrono::nanoseconds(ns)); }

// ---- the memory primitives (names as in formhp_door_device.cuh / formhp_xchg_kernels.cu) ----------------------------------------------------
inline formhp_u64 formhp_now_ns()
{
    return (formhp_u64) std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
inline void formhp_st_wt_v4(void* p, uint4 v)
{
    std::memcpy(p, &v, 16);
    std::atomic_thread_fence(std::memory_order_release);
}
inline void formhp_st_wt_u32(void* p, uint32_t v) { __atomic_store_n((uint32_t*) p, v, __ATOMIC_RELAXED); }
// v100-1226: which block looks into a stretch of memory [lo, hi) (a test's stand-in for memory that is far away): loads that begin there, by block
inline uint64_t g_formhp_sim_watch_lo = 0, g_formhp_sim_watch_hi = 0;
inline std::atomic<uint64_t> g_formhp_sim_watch_n[128];
inline void formhp_sim_look(const void* p)
{
    const uint64_t a = (uint64_t) (uintptr_t) p;
    if (a >= g_formhp_sim_watch_lo && a < g_formhp_sim_watch_hi) g_formhp_sim_watch_n[blockIdx.x & 127u].fetch_add(1, std::memory_order_relaxed);
}
inline uint4 formhp_ld_cv_v4(const void* p)
{
    formhp_sim_look(p);
    std::atomic_thread_fence(std::memory_order_acquire);
    uint4 v;
    std::memcpy(&v, p, 16);
    return v;
}
inline uint32_t formhp_ld_acquire_sys_u32(const uint32_t* p)
{
    formhp_sim_look(p);
    return __atomic_load_n(p, __ATOMIC_ACQUIRE);
}
// formhp-d2d-1029 (Q1 SOLL 4): every relaxed sys-scope u32 load is LOGGED (count + the first addresses): in a put kernel that load is the
// non-posted read-back and nothing else, so a CPU test pins which put / which seat reads back for which `readback` word.
#define FORMHP_SIM_RELAXED_LOG 64
inline std::atomic<uint64_t> g_formhp_sim_relaxed_n{0};
inline uint64_t g_formhp_sim_relaxed_addr[FORMHP_SIM_RELAXED_LOG];
inline uint32_t formhp_ld_relaxed_sys_u32(const uint32_t* p)
{
    formhp_sim_look(p);
    const uint64_t k = g_formhp_sim_relaxed_n.fetch_add(1, std::memory_order_relaxed);
    if (k < FORMHP_SIM_RELAXED_LOG) g_formhp_sim_relaxed_addr[k] = (uint64_t) (uintptr_t) p;
    return __atomic_load_n(p, __ATOMIC_RELAXED);
}
inline void formhp_st_release_sys_u32(uint32_t* p, uint32_t v) { __atomic_store_n(p, v, __ATOMIC_RELEASE); }
inline void formhp_st_release_sys_u64(formhp_u64* p, formhp_u64 v) { __atomic_store_n(p, v, __ATOMIC_RELEASE); }  // formhp-peerpipe-1026
// formhp-peerdev-1026: the peer kernels' abort-mirror probe (u64) and their uncached 4 B copy loads
inline formhp_u64 formhp_ld_relaxed_sys(const formhp_u64* p) { return __atomic_load_n(p, __ATOMIC_RELAXED); }
inline uint32_t formhp_ld_cv_u32(const void* p)
{
    std::atomic_thread_fence(std::memory_order_acquire);
    uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}

// ---- formhp-barput-1029: the grid kernels (FORMHP-PUTGRID / FORMHP-TAIL). The sim runs the blocks of a grid ONE AFTER ANOTHER (the
// __shared__ statics are per kernel function), so the block that runs first takes ticket 0 and leads; gpu-scope atomics are std atomics.
inline dim3 gridDim{1, 1, 1};
inline void __threadfence() { std::atomic_thread_fence(std::memory_order_seq_cst); }
inline formhp_u64 formhp_atom_add_gpu_u64(formhp_u64* p, formhp_u64 v) { return __atomic_fetch_add(p, v, __ATOMIC_ACQ_REL); }
inline formhp_u64 formhp_ld_acquire_gpu_u64(const formhp_u64* p) { return __atomic_load_n(p, __ATOMIC_ACQUIRE); }
inline void formhp_st_release_gpu_u64(formhp_u64* p, formhp_u64 v) { __atomic_store_n(p, v, __ATOMIC_RELEASE); }
inline void formhp_grid_pause() { std::this_thread::yield(); }
// formhp-peerchain-1029 (FORMHP-PEERCLS): the folded classify's i32 atomics (counts, sticky err)
inline void formhp_atom_add_i32(int32_t* p, int32_t v) { __atomic_fetch_add(p, v, __ATOMIC_RELAXED); }
inline void formhp_atom_max_i32(int32_t* p, int32_t v)
{
    int32_t cur = __atomic_load_n(p, __ATOMIC_RELAXED);
    while (cur < v && !__atomic_compare_exchange_n(p, &cur, v, true, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
    }
}

// ---- run one block of `n` threads ---------------------------------------------------------------------------------------------------------
template <typename F>
void formhp_sim_run_block(unsigned n, F&& body)
{
    SimBarrier bar;
    bar.reset(n);
    std::vector<std::thread> ts;
    ts.reserve(n);
    for (unsigned i = 0; i < n; ++i)
        ts.emplace_back([&, i] {
            threadIdx.x = i;
            blockDim.x = n;
            t_sim_barrier = &bar;
            body();
        });
    for (auto& t : ts) t.join();
}

#endif  // FORMHP_HOST_SIM_H
