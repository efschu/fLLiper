// SPDX-License-Identifier: Apache-2.0
// formhp-pkgb-1027: the decode round tail's CUDA build (contract + arithmetic: formhp_round_tail_common.h).
// Every launcher is stream-ordered on the caller's stream (the torch current stream), never synchronizes, and returns
// RT_OK or a negative code BEFORE anything was written (the caller then runs the eager chain) -- with ONE exception: the
// translate grid path returns RT_E_PARTIAL when it fails after its Phase C launch was enqueued (the mapper may be partly
// written; the caller must fail loudly, never run the eager chain on top of it).
#include <cuda_runtime.h>

#include <cub/device/device_scan.cuh>

#include <stddef.h>

#include "formhp_round_tail_common.h"

// formhp-pkgh-1028 Fremdprojekt: CUB (NVIDIA CCCL, Apache-2.0 WITH LLVM-exception, shipped with the CUDA toolkit 12.9 at
// /usr/local/cuda/include/cub) -- cub::DeviceScan::ExclusiveSum is the grid path's Phase B (the chain's cumsum). Deterministic:
// an integer prefix sum has one result whatever the decomposition.

namespace {

// One block: the chain's cumsum over the need flags is an exclusive block scan in entry order (thread t owns the
// contiguous entries [t * per, t * per + per)), so the j-th needing entry pops the same stack cell as in the chain.
__global__ void __launch_bounds__(RT_TR_THREADS) rt_translate_kernel(RtTranslateArgs a, int64_t per) {
    __shared__ int64_t scan[RT_TR_THREADS];
    __shared__ int any_free_entry;
    __shared__ int64_t count0;
    const int t = threadIdx.x;
    const int64_t i0 = (int64_t) t * per;
    bool valid[RT_TR_PER_THREAD];
    bool need[RT_TR_PER_THREAD];
    int64_t mine = 0;
    int nonneed = 0;
    if (t == 0) {
        any_free_entry = 0;
        count0 = a.counters[0];
    }
    // Phase A
#pragma unroll
    for (int k = 0; k < RT_TR_PER_THREAD; ++k) {
        const int64_t i = i0 + k;
        valid[k] = false;
        need[k] = false;
        if (k < per && i < a.n) {
            need[k] = rt_tr_need(a, i, &valid[k]);
            mine += need[k] ? 1 : 0;
            nonneed |= need[k] ? 0 : 1;
        }
    }
    scan[t] = mine;
    __syncthreads();
    if (nonneed) any_free_entry = 1;  // benign race: every writer stores 1
    // Phase B: inclusive Hillis-Steele scan
    for (int off = 1; off < RT_TR_THREADS; off <<= 1) {
        const int64_t v = t >= off ? scan[t - off] : 0;
        __syncthreads();
        scan[t] += v;
        __syncthreads();
    }
    const int64_t n_need = scan[RT_TR_THREADS - 1];
    int64_t rank = scan[t] - mine;
    const int64_t count = count0;
    // Phase C
#pragma unroll
    for (int k = 0; k < RT_TR_PER_THREAD; ++k) {
        if (need[k]) {
            rt_tr_alloc(a, i0 + k, rank, n_need, count);
            ++rank;
        }
    }
    __syncthreads();
    if (t == 0 && any_free_entry) rt_tr_hole_consts(a);
    __syncthreads();
    // Phase D
#pragma unroll
    for (int k = 0; k < RT_TR_PER_THREAD; ++k) {
        const int64_t i = i0 + k;
        if (k < per && i < a.n) rt_tr_finish(a, i, valid[k]);
    }
    if (t == 0) a.counters[0] = count - n_need;
}

// ---- formhp-pkgh-1028: the grid path (n > RT_TR_MAX_N), four stream-ordered steps -----------------------------------
#define RT_TR_GRID_THREADS 256
#define RT_TR_GRID_MAX_BLOCKS 4096

struct RtTrScratch {
    int32_t* flags;
    int32_t* ranks;
    uint8_t* valid;
};

// Phase A: every read of map happens here, before any write of Phase C (the next launch)
__global__ void __launch_bounds__(RT_TR_GRID_THREADS) rt_tr_grid_need(RtTranslateArgs a, RtTrScratch s) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < a.n; i += (int64_t) gridDim.x * blockDim.x) {
        bool v = false;
        s.flags[i] = rt_tr_need(a, i, &v) ? 1 : 0;
        s.valid[i] = v ? 1 : 0;
    }
}

// Phase C: the needing entry of exclusive rank r pops _free[count - n_need + r] (the chain's pos), entry order
__global__ void __launch_bounds__(RT_TR_GRID_THREADS) rt_tr_grid_alloc(RtTranslateArgs a, RtTrScratch s) {
    const int64_t n_need = (int64_t) s.ranks[a.n - 1] + (int64_t) s.flags[a.n - 1];
    const int64_t count = a.counters[0];
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < a.n; i += (int64_t) gridDim.x * blockDim.x)
        if (s.flags[i]) rt_tr_alloc(a, i, (int64_t) s.ranks[i], n_need, count);
}

// Phase D: the hole consts (one thread), the re-read of map after Phase C, the epoch; the free count (the only reader of
// counters[0] in this step is the thread that writes it -- Phase C read it in the previous launch)
__global__ void __launch_bounds__(RT_TR_GRID_THREADS) rt_tr_grid_finish_k(RtTranslateArgs a, RtTrScratch s) {
    const int64_t n_need = (int64_t) s.ranks[a.n - 1] + (int64_t) s.flags[a.n - 1];
    const bool any_free_entry = n_need < a.n;  // = at least one entry did not need a slot
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        if (any_free_entry) rt_tr_hole_consts(a);
        a.counters[0] = a.counters[0] - n_need;
    }
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < a.n; i += (int64_t) gridDim.x * blockDim.x)
        rt_tr_grid_finish(a, i, s.valid[i] != 0, any_free_entry);
}

size_t rt_tr_cub_temp_bytes(int64_t n) {
    size_t tb = 0;
    if (cub::DeviceScan::ExclusiveSum(nullptr, tb, (const int32_t*) nullptr, (int32_t*) nullptr, (int) n) != cudaSuccess)
        return 0;
    return tb;
}

__global__ void rt_tail_kernel(RtTailArgs a) {
    const int64_t r = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (r < a.bs) rt_tail_row(a, r);
}

__global__ void rt_compact_kernel(RtCompactArgs a) {
    const int64_t r = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (r < a.bs) rt_compact_row(a, r);
}

// ---- formhp-accepttail-1028: accept -----------------------------------------------------------------------------------
#define RT_AM_THREADS 512

// one block per logits row: torch.argmax over [0, vocab) with its comparator (rt_am_better, a strict total order: the
// strided scan + the shuffle/shared-memory reduction pick the first maximal column whatever the order)
__global__ void __launch_bounds__(RT_AM_THREADS) rt_argmax_kernel(RtAcceptArgs a) {
    __shared__ float sv[RT_AM_THREADS / 32];
    __shared__ long long si[RT_AM_THREADS / 32];
    const int64_t row = blockIdx.x;
    const int64_t base = row * a.ld;
    float bv = 0.f;
    long long bi = -1;  // -1 = nothing seen yet
    for (int64_t j = threadIdx.x; j < a.vocab; j += RT_AM_THREADS) {
        const float v = rt_logit(a.logits, a.log_kind, base + j);
        if (bi < 0 || rt_am_better(v, j, bv, bi)) {
            bv = v;
            bi = j;
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, bv, off);
        const long long oi = __shfl_down_sync(0xffffffffu, bi, off);
        if (oi >= 0 && (bi < 0 || rt_am_better(ov, oi, bv, bi))) {
            bv = ov;
            bi = oi;
        }
    }
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) {
        sv[warp] = bv;
        si[warp] = bi;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int w = 1; w < RT_AM_THREADS / 32; ++w)
            if (si[w] >= 0 && (bi < 0 || rt_am_better(sv[w], si[w], bv, bi))) {
                bv = sv[w];
                bi = si[w];
            }
        a.target_out[row] = (int64_t) bi;  // vocab >= 1: some column was seen
    }
}

__global__ void rt_accept_kernel(RtAcceptArgs a) {
    const int64_t r = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= a.bs) return;
    if (a.mode & RT_ACC_ARGMAX)
        rt_accept_row(a, a.target_out, RT_I64, r);
    else
        rt_accept_row(a, a.target_in, a.tgt_kind, r);
}

// ---- formhp-tailgather-1028: the window pool's draft prep (clear + gather), one grid ---------------------------------------
#define RT_TG_THREADS 256

// grid (ceil(max(clear width, max_len) / RT_TG_THREADS), bs): thread (x, b) owns column c of request b in both halves. The
// halves write disjoint buffers and read nothing either writes (rt_tailgather_check + the Python side's alias check), so
// no barrier orders them; the hole count is one block count (__syncthreads_count, every thread reaches it) + ONE atomic.
__global__ void __launch_bounds__(RT_TG_THREADS) rt_tailgather_kernel(RtTailGatherArgs a) {
    const int64_t b = blockIdx.y;
    const int64_t c = (int64_t) blockIdx.x * RT_TG_THREADS + threadIdx.x;
    if ((a.flags & RT_TG_CLEAR) && c < rt_tg_clear_width(a)) rt_tg_clear_entry(a, b, c);
    int hole = 0;
    if ((a.flags & RT_TG_GATHER) && c < a.max_len) hole = rt_tg_gather_entry(a, b, c) ? 1 : 0;
    const int n = __syncthreads_count(hole);
    if (threadIdx.x == 0 && n > 0) atomicAdd((unsigned long long*) (a.counters + 1), (unsigned long long) n);
}

int rt_launch_status() { return cudaGetLastError() == cudaSuccess ? RT_OK : RT_E_LAUNCH; }

}  // namespace

extern "C" {

int formhp_rt_abi(void) { return FORMHP_RT_ABI; }

// struct sizes + the offset of the last field of each struct: the Python ctypes mirror is checked against these at load
int formhp_rt_layout(int64_t* out, int n) {
    if (out == nullptr || n < 10) return -1;
    out[0] = (int64_t) sizeof(RtTranslateArgs);
    out[1] = (int64_t) offsetof(RtTranslateArgs, scratch_bytes);
    out[2] = (int64_t) sizeof(RtTailArgs);
    out[3] = (int64_t) offsetof(RtTailArgs, flags);
    out[4] = (int64_t) sizeof(RtCompactArgs);
    out[5] = (int64_t) offsetof(RtCompactArgs, sl_kind);
    out[6] = (int64_t) sizeof(RtAcceptArgs);
    out[7] = (int64_t) offsetof(RtAcceptArgs, mode);
    out[8] = (int64_t) sizeof(RtTailGatherArgs);
    out[9] = (int64_t) offsetof(RtTailGatherArgs, flags);
    return 10;
}

int formhp_rt_build_is_cuda(void) { return 1; }

// formhp-pkgh-1028: the device scratch the grid path needs for n entries (0 = the one-block path needs none, < 0 = n not taken)
int64_t formhp_rt_translate_scratch(int64_t n) {
    if (n < 0 || n > RT_TR_GRID_MAX_N) return RT_E_TOO_MANY;
    if (n <= RT_TR_MAX_N) return 0;
    const size_t tb = rt_tr_cub_temp_bytes(n);
    if (tb == 0) return RT_E_LAUNCH;
    int64_t of, orr, ov, ot;
    rt_tr_scratch_layout(n, &of, &orr, &ov, &ot);
    return ot + (int64_t) tb;
}

int formhp_rt_translate(const RtTranslateArgs* a, void* stream) {
    if (a == nullptr || a->n < 0 || a->map_len < 1) return RT_E_ARGS;
    if (a->n == 0) return RT_OK;
    if (a->n > RT_TR_GRID_MAX_N) return RT_E_TOO_MANY;
    if (a->commit_lens != nullptr && a->width < 1) return RT_E_ARGS;
    const cudaStream_t st = (cudaStream_t) stream;
    if (a->n <= RT_TR_MAX_N) {
        (void) cudaGetLastError();  // a stale error of someone else's launch must not be read as ours
        const int64_t per = (a->n + RT_TR_THREADS - 1) / RT_TR_THREADS;
        rt_translate_kernel<<<1, RT_TR_THREADS, 0, st>>>(*a, per);
        return rt_launch_status();
    }
    // the grid path: Phases A and B write the scratch only; a failure before Phase C leaves the mapper untouched (RT_E_LAUNCH /
    // RT_E_ARGS), a failure from Phase C on is RT_E_PARTIAL
    const int64_t need = formhp_rt_translate_scratch(a->n);
    if (need <= 0 || a->scratch == nullptr || a->scratch_bytes < need) return RT_E_ARGS;
    int64_t of, orr, ov, ot;
    rt_tr_scratch_layout(a->n, &of, &orr, &ov, &ot);
    char* base = (char*) a->scratch;
    RtTrScratch s{(int32_t*) (base + of), (int32_t*) (base + orr), (uint8_t*) (base + ov)};
    size_t tb = (size_t) (a->scratch_bytes - ot);
    int64_t blocks = (a->n + RT_TR_GRID_THREADS - 1) / RT_TR_GRID_THREADS;
    if (blocks > RT_TR_GRID_MAX_BLOCKS) blocks = RT_TR_GRID_MAX_BLOCKS;
    (void) cudaGetLastError();
    rt_tr_grid_need<<<(unsigned) blocks, RT_TR_GRID_THREADS, 0, st>>>(*a, s);
    if (cudaGetLastError() != cudaSuccess) return RT_E_LAUNCH;
    if (cub::DeviceScan::ExclusiveSum(base + ot, tb, s.flags, s.ranks, (int) a->n, st) != cudaSuccess) return RT_E_LAUNCH;
    if (cudaGetLastError() != cudaSuccess) return RT_E_LAUNCH;
    // from here the mapper is written; the two launches have the configuration Phase A just launched with
    rt_tr_grid_alloc<<<(unsigned) blocks, RT_TR_GRID_THREADS, 0, st>>>(*a, s);
    // formhp-rtpartial-1028: Phase C's launch status on its own. A launch REJECTION is not sticky (the launch was never
    // enqueued: nothing written, the eager chain may run); an error that is still there after cudaGetLastError reset it is
    // a sticky (asynchronous) one -- it may come from Phase C itself, so the mapper may be partly written.
    if (cudaGetLastError() != cudaSuccess) return cudaGetLastError() == cudaSuccess ? RT_E_LAUNCH : RT_E_PARTIAL;
    rt_tr_grid_finish_k<<<(unsigned) blocks, RT_TR_GRID_THREADS, 0, st>>>(*a, s);
    // Phase C is enqueued (it pops the free stack and writes map/slot_*), Phase D (counters[0] -= n_need) maybe not: any
    // failure now leaves the mapper partly written
    return cudaGetLastError() == cudaSuccess ? RT_OK : RT_E_PARTIAL;
}

int formhp_rt_tail(const RtTailArgs* a, void* stream) {
    if (a == nullptr || a->bs < 0 || a->block < 1) return RT_E_ARGS;
    if ((a->flags & RT_TAIL_TRACK) && a->interval < 1) return RT_E_ARGS;
    if (a->bs == 0) return RT_OK;
    (void) cudaGetLastError();
    const int threads = 128;
    const unsigned blocks = (unsigned) ((a->bs + threads - 1) / threads);
    rt_tail_kernel<<<blocks, threads, 0, (cudaStream_t) stream>>>(*a);
    return rt_launch_status();
}

int formhp_rt_compact(const RtCompactArgs* a, void* stream) {
    if (a == nullptr || a->bs < 0 || a->window < 0) return RT_E_ARGS;
    if (a->bs == 0) return RT_OK;
    (void) cudaGetLastError();
    const int threads = 128;
    const unsigned blocks = (unsigned) ((a->bs + threads - 1) / threads);
    rt_compact_kernel<<<blocks, threads, 0, (cudaStream_t) stream>>>(*a);
    return rt_launch_status();
}

// formhp-accepttail-1028: argmax rows (ARGMAX) then accept rows, stream-ordered on the caller's stream, no sync. Every error
// code is returned before an OUTPUT of the round is written: the argmax launch writes only the target_out scratch, the accept
// launch (the only writer of the outputs) is the last step and a rejected launch writes nothing. No RT_E_PARTIAL here: even a
// sticky error surfacing after the accept launch was enqueued is harmless for the caller's eager chain -- every output is a
// pure function of (candidates, target ids, prefix_lens, seq_pre) and the chain overwrites all of it (idempotent, unlike the
// translate's pops).
int formhp_rt_accept(const RtAcceptArgs* a, void* stream) {
    const int chk = rt_accept_check(a);
    if (chk != RT_OK) return chk;
    if (a->bs == 0) return RT_OK;
    const cudaStream_t st = (cudaStream_t) stream;
    (void) cudaGetLastError();
    if (a->mode & RT_ACC_ARGMAX) {
        const int64_t rows = a->bs * a->block;
        rt_argmax_kernel<<<(unsigned) rows, RT_AM_THREADS, 0, st>>>(*a);
        if (cudaGetLastError() != cudaSuccess) return RT_E_LAUNCH;
    }
    const int threads = 128;
    const unsigned blocks = (unsigned) ((a->bs + threads - 1) / threads);
    rt_accept_kernel<<<blocks, threads, 0, st>>>(*a);
    return rt_launch_status();
}

// formhp-tailgather-1028: ONE launch, stream-ordered, no sync. The argument check runs before anything is written; a rejected
// launch writes nothing. No RT_E_PARTIAL needed: should an error code come back although the kernel was enqueued (a sticky
// error of earlier work read by the status check), the caller's eager chain on top rewrites every output idempotently
// (slot_tail <- False, slot_epoch <- epoch, the draft row <- the same slots, holes_out the same block) -- only the hole
// counter (observability) could count those rows twice. Unlike the translate, nothing is popped.
int formhp_rt_tailgather(const RtTailGatherArgs* a, void* stream) {
    const int chk = rt_tailgather_check(a);
    if (chk != RT_OK) return chk;
    const int64_t w = rt_tg_clear_width(*a) > a->max_len ? rt_tg_clear_width(*a) : a->max_len;
    if (a->bs == 0 || a->max_len == 0 || w == 0 || (a->flags & (RT_TG_CLEAR | RT_TG_GATHER)) == 0) return RT_OK;
    (void) cudaGetLastError();
    const dim3 grid((unsigned) ((w + RT_TG_THREADS - 1) / RT_TG_THREADS), (unsigned) a->bs);
    rt_tailgather_kernel<<<grid, RT_TG_THREADS, 0, (cudaStream_t) stream>>>(*a);
    return rt_launch_status();
}

}  // extern "C"
