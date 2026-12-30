// SPDX-License-Identifier: MIT AND Apache-2.0
//
// formhp_kvstream_sim.cpp - the KV streaming kernels on the host (formhp-kvstream-1102): the UNMODIFIED device source
// (formhp_kvstream_kernels.cuh) compiled with g++ over the host simulation of the CUDA primitives (formhp_host_sim.h: one block of N std::threads,
// a block barrier) plus the three primitives this kernel adds: atomicCAS / atomicAdd and the warp shuffle. CPU tests drive the REAL resolve /
// copy / append logic: claim-once, the clock sweep, the translation, the overflow flag, the counters. It proves the algorithm, not PTX memory
// ordering or PCIe behaviour (the GPU parity script in a gpuq window does that).
#define FORMHP_HOST_SIM 1
#include <atomic>
#include <cmath>
#include <cstring>
#include <mutex>

#include "formhp_host_sim.h"

// ---- the primitives of this kernel -------------------------------------------------------------------------------------------------------
inline int atomicCAS(int* p, int cmp, int val) {
    __atomic_compare_exchange_n(p, &cmp, val, false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE);
    return cmp;
}
inline uint4 __ldcv(const uint4* p) { return *p; }  // ld.global.cv: the host has no cache to bypass
inline int atomicAdd(int* p, int v) { return __atomic_fetch_add(p, v, __ATOMIC_ACQ_REL); }
inline unsigned long long atomicAdd(unsigned long long* p, unsigned long long v) { return __atomic_fetch_add(p, v, __ATOMIC_ACQ_REL); }
inline int atomicExch(int* p, int v) { return __atomic_exchange_n(p, v, __ATOMIC_ACQ_REL); }
// formhp-d2b1-1104 (review G3): the kernels' clock is formhp_now_ns() -- %globaltimer on the device, steady_clock ns here (formhp_host_sim.h).
// Both sides count ns; counters_line divides by 1e3 for the ~us fields. No clock64, no SM-clock conversion, no nvidia-smi in the server.

// The warp shuffle: lane i receives lane i - delta's value (its own if i < delta). Every thread of a warp calls it with the same trip counts
// (the kernel's scans are uniform); the exchange runs through a per-block slot array and TWO block barriers.
inline thread_local int t_lane_val = 0;
inline int g_shfl_slots[1024];
inline int __shfl_up_sync(unsigned, int v, int delta) {
    g_shfl_slots[threadIdx.x] = v;
    __syncthreads();
    const int lane = (int) (threadIdx.x & 31);
    const int out = lane >= delta ? g_shfl_slots[threadIdx.x - delta] : v;
    __syncthreads();
    return out;
}

#include "formhp_kvstream_kernels.cuh"

// v100-1224: what the kernels of formhp_kvstream_many.cuh add
struct __half { uint16_t b; };
inline float __half2float(__half h) { _Float16 f; std::memcpy(&f, &h, 2); return (float) f; }
inline __half __float2half_rn(float v) { const _Float16 f = (_Float16) v; __half h; std::memcpy(&h, &f, 2); return h; }
inline int __float2int_rn(float v) { return (int) std::nearbyintf(v); }
template <class T> T __ldcg(const T* p) { return __atomic_load_n(p, __ATOMIC_ACQUIRE); }
inline float g_shfl_floats[1024];
inline SimBarrier g_warp_bar[32];   // a warp's own meeting: another warp may have nothing to compare (a cell of four groups keeps two of a half's four busy)
inline float __shfl_xor_sync(unsigned, float v, int o) {
    g_shfl_floats[threadIdx.x] = v;
    g_warp_bar[threadIdx.x >> 5].wait();
    const float out = g_shfl_floats[threadIdx.x ^ (unsigned) o];
    g_warp_bar[threadIdx.x >> 5].wait();
    return out;
}
#include "formhp_kvstream_many.cuh"

using namespace formhp_kvs;

extern "C" {

int formhp_kvs_sim_abi(uint64_t* out, int n) {
    if (n < 4) return -1;
    out[0] = sizeof(Map);
    out[1] = sizeof(Runs);
    out[2] = RT;
    out[3] = kCtlInts;
    return 0;
}

int formhp_kvs_sim_request_drop(const Map* m) {
    gridDim = dim3{1, 1, 1};
    blockIdx = dim3{0, 0, 0};
    Map mm = *m;
    formhp_sim_run_block(1, [&] { request_drop_kernel(mm); });
    return 0;
}

int formhp_kvs_sim_reset(const Map* m) {
    // one block of 256 threads, grid-stride: the kernel's loops are independent of the grid
    gridDim = dim3{1, 1, 1};
    blockIdx = dim3{0, 0, 0};
    Map mm = *m;
    formhp_sim_run_block(256, [&] { reset_kernel(mm); });
    return 0;
}

int formhp_kvs_sim_set_live(const Map* m, int n_live) {
    if (n_live != 0 && n_live < RT) return 1;
    gridDim = dim3{1, 1, 1};
    blockIdx = dim3{0, 0, 0};
    Map mm = *m;
    formhp_sim_run_block(256, [&] { set_live_kernel(mm, n_live); });
    return 0;
}

int formhp_kvs_sim_resolve(const Map* m, const int32_t* rows, int32_t* rows_out, int n_q, int cap, const Runs* r, int copy_threads) {
    if (n_q <= 0) return 0;
    if (m->n_slots < RT) return 1;
    gridDim = dim3{1, 1, 1};
    blockIdx = dim3{0, 0, 0};
    Map mm = *m;
    Runs r0 = *r;
    formhp_sim_run_block((unsigned) RT, [&] { resolve_kernel(mm, r0, rows, rows_out, n_q, cap); });
    // the copy kernel is a grid-stride loop: one block of `copy_threads` threads covers every miss
    Runs rr = *r;
    formhp_sim_run_block((unsigned) copy_threads, [&] { copy_kernel(mm, rr); });
    return 0;
}

int formhp_kvs_sim_many_abi(uint64_t* out, int n) {
    if (n < 3) return -1;
    out[0] = sizeof(Pick);
    out[1] = sizeof(Own);
    out[2] = sizeof(Cells);
    return 0;
}

// v100-1224: a grid of up to three blocks, ONE AFTER THE OTHER (they are grid-stride loops; the blocks beside each other are cuda_block_sim/kv_cells_sim.cpp's part)
int formhp_kvs_sim_resolve_many(const Map* m, const Runs* r, const Pick* p, const Own* own, int32_t* rows_out, int copy_threads) {
    if (p->n_q <= 0) return 0;
    if (m->n_slots < RT) return 1;
    const long long total = (long long) p->n_q * p->cap, want = (total + RT - 1) / RT;
    const unsigned blocks = (unsigned) (want < 3 ? want : 3);
    Map mm = *m;
    Runs rr = *r;
    Pick pp = *p;
    Own oo = *own;
    gridDim = dim3{blocks, 1, 1};
    for (unsigned b = 0; b < blocks; ++b) {
        blockIdx = dim3{b, 0, 0};
        formhp_sim_run_block((unsigned) RT, [&] { resolve_many_kernel(mm, rr, pp, oo); });
    }
    gridDim = dim3{1, 1, 1};
    blockIdx = dim3{0, 0, 0};
    if (rows_out != nullptr) formhp_sim_run_block(256, [&] { translate_kernel(mm, pp.lanes, rows_out, total); });
    formhp_sim_run_block((unsigned) copy_threads, [&] { copy_kernel(mm, rr); });
    return 0;
}

int formhp_kvs_sim_store(const Map* m, const Cells* c) {
    if (c->n <= 0) return 0;
    Map mm = *m;
    Cells cc = *c;
    gridDim = dim3{1, 1, 1};
    blockIdx = dim3{0, 0, 0};
    for (auto& b : g_warp_bar) b.reset(32);
    formhp_sim_run_block((unsigned) kStoreThreads, [&] { store_kernel(mm, cc); });
    return 0;
}

int formhp_kvs_sim_append(const Map* m, const int32_t* loc, const uint8_t* k_src, const uint8_t* v_src, int n, int row_bytes, uint8_t* host_k,
                          uint8_t* host_v) {
    if (n <= 0) return 0;
    gridDim = dim3{1, 1, 1};
    blockIdx = dim3{0, 0, 0};
    Map mm = *m;
    formhp_sim_run_block(64, [&] { append_kernel(mm, loc, k_src, v_src, n, row_bytes, host_k, host_v); });
    return 0;
}

int formhp_kvs_sim_invalidate(const Map* m, const int32_t* rows, int n) {
    if (n <= 0) return 0;
    gridDim = dim3{1, 1, 1};
    blockIdx = dim3{0, 0, 0};
    Map mm = *m;
    formhp_sim_run_block(64, [&] { invalidate_kernel(mm, rows, n); });
    return 0;
}

int formhp_kvs_sim_gather(const uint8_t* src, const int32_t* idx, uint8_t* dst, int n, int row_bytes) {
    if (n <= 0) return 0;
    gridDim = dim3{1, 1, 1};
    blockIdx = dim3{0, 0, 0};
    formhp_sim_run_block(64, [&] { gather_kernel(src, idx, dst, n, row_bytes); });
    return 0;
}

int formhp_kvs_sim_gather_beside(const uint8_t* src, const int32_t* idx, uint8_t* dst, int n, int row_bytes, int blocks) {
    if (n <= 0) return 0;
    const int span = row_bytes <= 512 * 16 ? 512 * 16 / row_bytes : 1;
    const unsigned nb = blocks < 1 ? 1u : (unsigned) blocks;
    gridDim = dim3{nb, 1, 1};
    for (unsigned b = 0; b < nb; ++b) {
        blockIdx = dim3{b, 0, 0};
        formhp_sim_run_block(512, [&] { gather_beside_kernel(src, idx, dst, n, row_bytes, span); });
    }
    return 0;
}

int formhp_kvs_sim_counters(const Map* m, uint64_t* out) {
    const int32_t* c = m->ctl;
    const unsigned long long* u = reinterpret_cast<const unsigned long long*>(c + 4);
    const unsigned long long* h = reinterpret_cast<const unsigned long long*>(c + 24);
    out[0] = u[0];
    out[1] = u[1];
    out[2] = u[2];
    out[3] = (uint64_t) c[3];
    out[4] = (uint64_t) c[12];
    out[5] = (uint64_t) c[13];
    out[6] = (uint64_t) c[20];
    out[7] = (uint64_t) c[21];
    out[8] = (uint64_t) c[22];
    out[9] = (uint64_t) c[23];  // formhp-ringset-1102
    out[10] = h[0];             // misses_new (formhp-d2b1-1104)
    out[11] = h[1];             // misses_evicted
    out[12] = h[2];             // resolve_ns (steady clock, formhp-d2b1-1104 G3)
    out[13] = h[3];             // copy_ns (block-0 window, ns)
    out[14] = h[4];             // working-set sum over calls
    out[15] = (uint64_t) c[35];  // append_oob (formhp-kvs-oob-1111: rows past the pool limit, counted in append_kernel)
    out[16] = (uint64_t) c[36];  // oob_t: token position of the FIRST case
    out[17] = (uint64_t) c[37];  // oob_row: the row of the FIRST case
    out[18] = (uint64_t) c[38];  // oob_first: >=1 when [16..17] hold the first case
    return 0;
}

}  // extern "C"
