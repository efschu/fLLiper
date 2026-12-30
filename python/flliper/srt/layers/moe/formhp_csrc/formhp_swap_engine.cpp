// SPDX-License-Identifier: Apache-2.0
// formhp-cppswap-1027: the Form B swap engine -- the copies of an expert swap on C++ lane threads with their own CUDA streams and
// events (contract and op kinds: formhp_swap_engine.h; Python side: layers/moe/formhp_swap_engine.py).
//
// Measured (27.10.): the Form B round is host-bound. Best boot bs6 48.2 ms/round with 4 ms scheduler GIL wait and 12 ms swap-thread
// CPU per round; the regression boots 57-97 ms with 11-42 ms GIL wait and 26-92 ms swap-thread CPU -- the swap threads ran Python per
// staged pair (per expert and field a tensor view, an index, a copy_) and held the GIL against the scheduler thread. Here a job's
// plan (dst / src addresses, bytes, kind) is handed over ONCE; the lane thread issues every copy, the NaN rule of the exact scales
// and the pad zeroing without the interpreter.
//
// Built twice from this one source:
//   CUDA build  nvcc -x cu (Makefile SWAP_SO): cudaMemcpyAsync / cudaMemcpy2DAsync / cudaMemset2DAsync / a merge kernel on the lane
//               stream, a blocking-sync done event per job.
//   CPU build   g++ -DFORMHP_SWAP_CPU (Makefile SWAP_CPU_SO): the same lanes and jobs, host memcpy / memset / the same bit rule.
//
// Pattern taken from Basalt (reference Basalt @31aacda2, MIT -- notice below):
//   src/core/peer_experts.cpp:40-50          the device guard `On` and the error helper `ck` (verbatim shape, messages ours)
//   src/core/peer_experts.cpp:152-156        the refill stream (cudaStreamNonBlocking) + events created cudaEventDisableTiming
//   src/core/peer_experts.cpp:368-380        the swaps' copies queued on the refill stream, ONE event record after the batch
//   src/core/peer_experts.cpp:453-466 and    apply_pending: completion is cudaEventQuery at the round boundary, cudaEventSynchronize
//   src/program/generate.cpp:5736-5745,5795  only when the caller asks to wait (adapt_stream / adapt_ev / pending)
//   src/core/expert_cache.cpp:446-466        fill_slot: one cudaMemcpyAsync per contiguous blob, the failing call named
// Ours (no Basalt counterpart): the plan form (2-D rows, the slot-shaped mailbox rows of the Marlin codec), the exact-scale merge
// (finite replaces, NaN keeps -- block_write's rule), the lanes keyed by the caller's stream, the caller-stream event at submit.
//
// ---- MIT notice for the parts taken from Basalt -----------------------------------------------------------------------------------
// MIT License
//
// Copyright (c) 2026 Jesús Gulfo
//
// Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files
// (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge,
// publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so,
// subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
// MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR
// ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH
// THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
// -------------------------------------------------------------------------------------------------------------------------------------
#include "formhp_swap_engine.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <algorithm>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#ifndef FORMHP_SWAP_CPU
#include <cuda_runtime.h>
#endif

namespace {

constexpr int kMaxLanes = 8;
constexpr int kCopySmBatch = 480;           // formhp-coldstart-1029: descriptors per kernel launch (20 B each + the block ends: < 12 KiB of parameters)
constexpr uint32_t kCopySmBlockBytes = 65536;  // bytes one block moves
constexpr int64_t kCopySmMinBytes = 4096;   // smaller ops stay a copy-engine call
// formhp-coldstart-1029 stage 2b: the small-op launch (SMALL / MERGE_F32 / STORE_U32): 24 B per descriptor -> 12 KiB of kernel parameters
// (the 32 KiB limit of CUDA >= 12.1 on sm_70+, as the COPY_SM table); one block of kSmallThreads per op
constexpr int kSmallBatch = 512;
constexpr int kSmallThreads = 128;
constexpr uint32_t kSmallCopy = 0, kSmallMerge = 1, kSmallStore = 2;
constexpr int kInfoN = 13;  // formhp_swap_job_info

inline void cpu_relax()  // formhp-hybwait-1028: the spin's pause (as formhp_peer_loop.cpp; never sched_yield)
{
#if defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#elif defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#endif
}

int64_t now_ns()
{
    return (int64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

void put_err(char* buf, int len, const std::string& s)
{
    if (buf == nullptr || len <= 0) return;
    const size_t n = s.size() < (size_t) (len - 1) ? s.size() : (size_t) (len - 1);
    std::memcpy(buf, s.data(), n);
    buf[n] = 0;
}

#ifndef FORMHP_SWAP_CPU
using Stream = cudaStream_t;
using Event = cudaEvent_t;

/// Switches the calling thread to `dev` and back (Basalt peer_experts.cpp:40-44).
struct On {
    int prev = 0;
    explicit On(int dev)
    {
        cudaGetDevice(&prev);
        if (prev != dev) cudaSetDevice(dev);
    }
    ~On()
    {
        int cur = 0;
        cudaGetDevice(&cur);
        if (cur != prev) cudaSetDevice(prev);
    }
};

thread_local cudaError_t t_ck_code = cudaSuccess;  // formhp-pkgh-1028: the code of this thread's last failed ck

bool ck(cudaError_t e, const char* what, std::string& err)  // Basalt peer_experts.cpp:46-50
{
    if (e == cudaSuccess) return true;
    t_ck_code = e;
    err = std::string("formhp swap engine: ") + what + ": " + cudaGetErrorString(e);
    return false;
}

/// formhp-pkgh-1028: a STICKY error poisons the CUDA context -- every later call of the process fails with it, so the engine
/// is broken for good. Every other error (cudaErrorInvalidValue of a bad pointer / pitch, an allocation failure of an event)
/// belongs to the one call.
bool sticky(cudaError_t e)
{
    switch (e) {
    case cudaErrorIllegalAddress:
    case cudaErrorLaunchFailure:
    case cudaErrorIllegalInstruction:
    case cudaErrorMisalignedAddress:
    case cudaErrorInvalidAddressSpace:
    case cudaErrorInvalidPc:
    case cudaErrorHardwareStackError:
    case cudaErrorAssert:
    case cudaErrorLaunchTimeout:
    case cudaErrorECCUncorrectable:
    case cudaErrorContextIsDestroyed:
    case cudaErrorCudartUnloading:
    case cudaErrorDevicesUnavailable:
    case cudaErrorNoDevice:
    case cudaErrorInitializationError:
    case cudaErrorUnknown:
        return true;
    default:
        return false;
    }
}

struct SmallBatch {
    uint64_t dst[kSmallBatch];
    uint64_t src[kSmallBatch];  // kSmallStore: the value (low 32 bits)
    uint32_t bytes[kSmallBatch];
    uint32_t mode[kSmallBatch];
    int n;
};

struct CopySmBatch {
    uint64_t dst[kCopySmBatch];
    uint64_t src[kCopySmBatch];
    uint32_t bytes[kCopySmBatch];
    uint32_t blk_end[kCopySmBatch];  // cumulative blocks through op i
    int n;
};

/// formhp-coldstart-1029: the descriptor-table copy. Block b serves op i = the first op with blk_end[i] > b, bytes [off, off + 64 KiB) of it; every
/// op's dst, src and bytes are multiples of 16 (the host checks), the loads stream (``__ldcs``), the stores write through (``__stwt``: posted
/// writes into a BAR1 mapping leave the SM without a cache line round trip, the exchange kernels' form).
__global__ void formhp_swap_copy_sm_kernel(CopySmBatch b)
{
    int lo = 0, hi = b.n - 1;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (b.blk_end[mid] > blockIdx.x) hi = mid; else lo = mid + 1;
    }
    const uint32_t first = lo > 0 ? b.blk_end[lo - 1] : 0u;
    const uint64_t off = (uint64_t) (blockIdx.x - first) * (uint64_t) kCopySmBlockBytes;
    const uint64_t len = b.bytes[lo] - off < (uint64_t) kCopySmBlockBytes ? (uint64_t) b.bytes[lo] - off : (uint64_t) kCopySmBlockBytes;
    const uint4* s = reinterpret_cast<const uint4*>(b.src[lo] + off);
    uint4* d = reinterpret_cast<uint4*>(b.dst[lo] + off);
    for (uint64_t i = threadIdx.x; i < len / 16; i += blockDim.x) {
        const uint4 v = __ldcs(s + i);
        __stwt(d + i, v);
    }
}

/// formhp-coldstart-1029 stage 2b: the small-op launch -- block i serves descriptor i:
///   kSmallCopy  `bytes` bytes src -> dst, 16-B vectors when dst / src / bytes allow, else 4-B words, else bytes (gs13 / gs2 are 2 B per expert);
///   kSmallMerge the exact-scale rule of block_write / scatter_rows_multi: a finite fp32 value replaces the word, a NaN / inf keeps it. Bits, not
///               float arithmetic (the word lands exactly as torch.where(isfinite(new), new, old) leaves it); dst is never read, so a 5090 -> 3080
///               sidecar is one conditional posted store into BAR1 (no copy-merge-copy round trip over a temp);
///   kSmallStore the landed word: st.release.sys of the low 32 bits of src (a launch of its own, after every op before it on the stream).
/// Either side may be the engine card's memory or a peer's BAR1 mapping (the exchange kernels' form: SM loads / stores over BAR1).
__global__ void formhp_swap_small_kernel(SmallBatch b)
{
    const int i = (int) blockIdx.x;
    if (i >= b.n) return;
    const uint32_t mode = b.mode[i];
    const uint64_t dst = b.dst[i], src = b.src[i];
    if (mode == kSmallMerge) {
        if (threadIdx.x == 0) {
            const uint32_t v = *reinterpret_cast<const volatile uint32_t*>(src);
            if ((v & 0x7f800000u) != 0x7f800000u) *reinterpret_cast<volatile uint32_t*>(dst) = v;
        }
        return;
    }
    if (mode == kSmallStore) {
        if (threadIdx.x == 0) {
            __threadfence_system();
            const uint32_t v = (uint32_t) src;
            asm volatile("st.release.sys.u32 [%0], %1;" ::"l"(dst), "r"(v) : "memory");
        }
        return;
    }
    const uint32_t n = b.bytes[i];
    if (((dst | src | (uint64_t) n) & 15u) == 0) {
        const uint4* s = reinterpret_cast<const uint4*>(src);
        uint4* d = reinterpret_cast<uint4*>(dst);
        for (uint32_t k = threadIdx.x; k < n / 16u; k += blockDim.x) d[k] = s[k];
    } else if (((dst | src | (uint64_t) n) & 3u) == 0) {
        const uint32_t* s = reinterpret_cast<const uint32_t*>(src);
        uint32_t* d = reinterpret_cast<uint32_t*>(dst);
        for (uint32_t k = threadIdx.x; k < n / 4u; k += blockDim.x) d[k] = s[k];
    } else {
        const uint8_t* s = reinterpret_cast<const uint8_t*>(src);
        uint8_t* d = reinterpret_cast<uint8_t*>(dst);
        for (uint32_t k = threadIdx.x; k < n; k += blockDim.x) d[k] = s[k];
    }
}

/// formhp-coldstart-1029 stage 2b: the consumer of a landed word (formhp_swap_landed_wait_launch). One thread spins with an acquire load at
/// system scope until the word reaches `want` (wrap-safe), a %globaltimer deadline bounds it (status = 1 on a timeout, never a hang).
__global__ void formhp_swap_landed_wait_kernel(const uint32_t* word, uint32_t want, uint64_t timeout_ns, uint32_t* status)
{
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    uint64_t t0;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    for (;;) {
        uint32_t v;
        asm volatile("ld.acquire.sys.u32 %0, [%1];" : "=r"(v) : "l"(word) : "memory");
        if ((int32_t) (v - want) >= 0) return;
        uint64_t t;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
        if (t - t0 > timeout_ns) {
            if (status != nullptr) {
                *reinterpret_cast<volatile uint32_t*>(status) = 1u;
                __threadfence_system();
            }
            return;
        }
        __nanosleep(64);
    }
}
#else
using Stream = void*;
using Event = void*;
#endif

struct Engine;

struct Job {
    std::vector<FormhpSwapOp> ops;
    Event in_ev = nullptr;
    Event done_ev = nullptr;
    bool has_in = false;
    std::atomic<int> state{0};  // 0 queued, 1 issued, 2 failed, 3 never begun (a tied job)
    bool done_rec = false;      // formhp-pkgh-1028: a failed job's done event was recorded after its partial copies
    std::mutex err_m;
    std::string err;
    Engine* eng = nullptr;
    int64_t bytes = 0;
    // formhp-coldstart-1029 stage 2b: a moves job -- timed (two timing events around the copies), its link, its numbers (formhp_swap_job_info;
    // written by the issuing thread before `state` is released, read after it is acquired)
    bool timed = false;
    bool staged = false;  // deepseek-v41-1227: FORMHP_SWAP_F_STAGED
    bool gated = false;   // ... and FORMHP_SWAP_F_GATE
    int link = 0;
    Event t0_ev = nullptr;
    Event t1_ev = nullptr;
    int64_t n_ce = 0, n_sm_large = 0, n_small = 0, n_small_launch = 0, runs = 0, merged = 0, build_ns = 0, issue_ns = 0;
    int fence = 0, n_flags = 0;
    ~Job();
};

/// deepseek-v41-1227: what a gated plan needs beside its own stream, made at the first one
struct Second {
    Stream stream = nullptr;
    Event ev = nullptr;  // recorded at every seam: a wait takes it as it stands at the call
};

struct Lane {
    std::thread th;
    Stream stream = nullptr;
    Second second;
    std::mutex m;
    std::condition_variable cv;
    std::deque<std::shared_ptr<Job>> q;
    bool stop = false;
    bool keyed = false;
    uint64_t key = 0;
};

/// deepseek-v41-1227: the staged plans' ring. One job fills it at a time (`m`, held for the job's issue); a piece is written again once the copy that read it is through.
struct Ring {
    std::atomic<bool> ready{false};  // asked by a submit without the lock: a job that is being issued holds it for as long as its copies take
    std::mutex m;
    uint8_t* base = nullptr;
    int64_t slot = 0;
    int n = 0, next = 0;
    std::vector<Event> ev;   // behind the copy that last read piece i
    std::vector<char> used;  // ... if there was one
};

/// v100-direkt-qwen-1228: a job tied to lines of the lane board, and the thread that looks at them (formhp_swap_submit_moves_tied)
struct Tied {
    std::shared_ptr<Job> j;
    uint64_t key = 0;                    // its lane's
    std::vector<FormhpSwapLine> after;   // the lines that have not answered yet
    FormhpSwapLine tell{0, 0};
    int64_t since = 0, until = 0;
};
/// How often that thread looks: every 50 us at a job of the last 5 ms, every 200 us at one of the last 50 (a copy behind some rounds of a decode), every 1 ms where all of them are older (behind a whole pass of a prompt):
/// an event that is asked costs the threads that launch the rounds
constexpr int64_t kTieFreshNs = 5'000'000, kTieRoundNs = 50'000'000, kTieFreshUs = 50, kTieRoundUs = 200, kTieOldUs = 1000;
struct Ties {
    std::thread th;
    std::mutex m;
    std::condition_variable cv;
    std::vector<Tied> q;
    bool stop = false;
};

struct Engine {
    int device = 0;
    Ring ring;
    Ties ties;
    std::vector<std::unique_ptr<Lane>> lanes;
    std::mutex mu;  // jobs, lane keys, broken_why; issued_cv's mutex
    std::condition_variable issued_cv;
    std::unordered_map<int64_t, std::shared_ptr<Job>> jobs;
    int64_t next_ticket = 1;
    std::mutex pool_mu;
    std::vector<Event> pool;
    std::atomic<int64_t> n_jobs{0}, n_ops{0}, n_bytes{0}, issue_ns{0}, failures{0}, n_inline{0};
    std::atomic<int64_t> job_failures{0};               // formhp-pkgh-1028: failures that did NOT break the engine
    std::atomic<int> inject_left{0}, inject_perm{0};    // formhp_swap_inject_fail (tests)
    Stream inline_stream = nullptr;  // FORMHP_SWAP_F_INLINE jobs, issued by the submitting thread under inline_mu
    std::atomic<int64_t> gate_piece{0}, n_gated{0}, n_seams{0};  // FORMHP_SWAP_F_GATE
    std::mutex inline_mu;
    std::atomic<bool> broken{false};
    std::string broken_why;
    std::string refused_why;  // formhp-coldstart-1029: the last EARG of submit_moves (formhp_swap_error with ticket 0 when not broken)
    // formhp-coldstart-1029 stage 2b: the link order -- per link the event of its last issued job (recorded on that job's stream after it),
    // the next job of the link waits for it on the GPU; the mutex spans wait + issue + record (lane threads issue concurrently)
    std::mutex link_mu[FORMHP_SWAP_MAX_LINKS];
    Event link_ev[FORMHP_SWAP_MAX_LINKS] = {};
    bool link_has[FORMHP_SWAP_MAX_LINKS] = {};
    std::mutex tpool_mu;
    std::vector<Event> tpool;  // timing events (the done events are DisableTiming)

    bool get_tevent(Event& ev, std::string& err)
    {
        {
            std::lock_guard<std::mutex> g(tpool_mu);
            if (!tpool.empty()) {
                ev = tpool.back();
                tpool.pop_back();
                return true;
            }
        }
#ifndef FORMHP_SWAP_CPU
        return ck(cudaEventCreateWithFlags(&ev, cudaEventDefault), "timing event", err);
#else
        (void) err;
        ev = nullptr;
        return true;
#endif
    }
    void put_tevent(Event ev)
    {
        if (ev == nullptr) return;
        std::lock_guard<std::mutex> g(tpool_mu);
        tpool.push_back(ev);
    }

    bool get_event(Event& ev, std::string& err)
    {
        {
            std::lock_guard<std::mutex> g(pool_mu);
            if (!pool.empty()) {
                ev = pool.back();
                pool.pop_back();
                return true;
            }
        }
#ifndef FORMHP_SWAP_CPU
        // blocking sync: formhp_swap_wait sleeps in cudaEventSynchronize instead of spinning (peer_experts.cpp:155 + BlockingSync)
        return ck(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming | cudaEventBlockingSync), "event", err);
#else
        (void) err;
        ev = nullptr;
        return true;
#endif
    }

    void put_event(Event ev)
    {
        if (ev == nullptr) return;
        std::lock_guard<std::mutex> g(pool_mu);
        pool.push_back(ev);
    }

    /// formhp-pkgh-1028: `permanent` = a sticky CUDA error / a setup error -> broken for good (EBROKEN on every submit);
    /// otherwise the failure is the one job's (counted, the engine stays open). Before: every failure broke the engine.
    void fail(const std::string& why, bool permanent)
    {
        failures.fetch_add(1);
        if (!permanent) {
            job_failures.fetch_add(1);
            return;
        }
        std::lock_guard<std::mutex> g(mu);
        if (!broken.exchange(true)) broken_why = why;
    }

    size_t lane_of(uint64_t key)
    {
        std::lock_guard<std::mutex> g(mu);
        if (key == FORMHP_SWAP_BESIDE) return lanes.size() - 1;
        const size_t n = lanes.size() > 1 ? lanes.size() - 1 : 1;
        for (size_t i = 0; i < n; ++i)
            if (lanes[i]->keyed && lanes[i]->key == key) return i;
        for (size_t i = 0; i < n; ++i)
            if (!lanes[i]->keyed) {
                lanes[i]->keyed = true;
                lanes[i]->key = key;
                return i;
            }
        return (size_t) ((key >> 4) % n);
    }
    Lane* lane_for(uint64_t key) { return lanes[lane_of(key)].get(); }

    std::shared_ptr<Job> find(int64_t ticket)
    {
        std::lock_guard<std::mutex> g(mu);
        auto it = jobs.find(ticket);
        return it == jobs.end() ? nullptr : it->second;
    }

    /// until the lane has issued the job (or failed); false = timeout
    bool wait_issued(Job& j, int64_t timeout_ns)
    {
        std::unique_lock<std::mutex> lk(mu);
        auto done = [&] { return j.state.load(std::memory_order_acquire) != 0; };
        if (timeout_ns <= 0) {
            issued_cv.wait(lk, done);
            return true;
        }
        return issued_cv.wait_for(lk, std::chrono::nanoseconds(timeout_ns), done);
    }
};

Job::~Job()
{
    if (eng != nullptr) {
        eng->put_event(in_ev);
        eng->put_event(done_ev);
        eng->put_tevent(t0_ev);
        eng->put_tevent(t1_ev);
    }
}

void set_job_err(Job& j, const std::string& s)
{
    std::lock_guard<std::mutex> g(j.err_m);
    j.err = s;
}

/// deepseek-v41-1227: the stream a staged job's copies go over -- its own, or for a gated plan its own and a second one in turn, each turn behind the event of the one before. Once `join` ran, whoever waits for
/// the job's own stream waits for all of them.
struct Turns {
    Stream home, cur;
    Second* second = nullptr;
    int64_t piece = 0, have = 0, seams = 0;

    explicit Turns(Stream s) : home(s), cur(s) {}

    bool hop(Stream to, std::string& err)
    {
#ifndef FORMHP_SWAP_CPU
        if (!ck(cudaEventRecord(second->ev, cur), "event at a seam", err) || !ck(cudaStreamWaitEvent(to, second->ev, 0), "wait at a seam", err)) return false;
#else
        (void) err;
#endif
        cur = to;
        return true;
    }
    /// `n` bytes are about to go over `cur`: do they begin a piece?
    bool next(int64_t n, std::string& err)
    {
        if (piece > 0 && have > 0 && have + n > piece + piece / 4) {
            have = 0;
            ++seams;
            if (!hop(cur == home ? second->stream : home, err)) return false;
        }
        have += n;
        return true;
    }
    bool join(std::string& err) { return cur == home || hop(home, err); }
};

/// The second stream and its event are there. False = the driver gave none: the plan goes in one go
bool open_second(Engine* e, Second& s)
{
#ifndef FORMHP_SWAP_CPU
    std::string why;
    if (s.stream == nullptr && !ck(cudaStreamCreateWithFlags(&s.stream, cudaStreamNonBlocking), "second stream", why)) s.stream = nullptr;
    if (s.stream != nullptr && s.ev == nullptr && !e->get_event(s.ev, why)) s.ev = nullptr;
    if (s.stream != nullptr && s.ev != nullptr) return true;
    (void) cudaGetLastError();
    return false;
#else
    (void) e;
    (void) s;
    return true;
#endif
}

/// One flat copy out of host memory this process did not register, through the ring (the caller holds it). -> pieces, < 0 = failed (`err`).
int staged_copy(Engine* e, Turns& t, const FormhpSwapOp& op, std::string& err)
{
    Ring& r = e->ring;
    int pieces = 0;
    for (int64_t at = 0; at < op.width; ++pieces) {
        const int i = r.next;
        uint8_t* piece = r.base + (int64_t) i * r.slot;
        const int64_t n = std::min(r.slot, op.width - at);
#ifndef FORMHP_SWAP_CPU
        if (r.used[(size_t) i] && !ck(cudaEventSynchronize(r.ev[(size_t) i]), "wait for a piece of the ring", err)) return -1;
#endif
        std::memcpy(piece, (const void*) (op.src + (uint64_t) at), (size_t) n);
        if (!t.next(n, err)) return -1;
        r.next = (i + 1) % r.n;
        r.used[(size_t) i] = 1;
#ifndef FORMHP_SWAP_CPU
        if (!ck(cudaMemcpyAsync((void*) (op.dst + (uint64_t) at), piece, (size_t) n, cudaMemcpyHostToDevice, t.cur), "staged copy", err) ||
            !ck(cudaEventRecord(r.ev[(size_t) i], t.cur), "staged copy event", err))      // (on the stream that reads the piece: it is written again behind this event)
            return -1;
#else
        std::memcpy((void*) (op.dst + (uint64_t) at), piece, (size_t) n);
#endif
        at += n;
    }
    return pieces;
}

/// Issue one job on `stream` (a lane's, or the inline stream) (CUDA) / run it (CPU). The ops are in plan order; a MERGE run is
/// batched into one launch.
void issue(Engine* e, Stream stream, Second& second, Job& j)
{
    const int64_t t0 = now_ns();
    std::string err;
    bool ok = true;
    bool perm = false;  // formhp-pkgh-1028: the failure breaks the engine for good (a sticky CUDA error)
    std::unique_lock<std::mutex> ring_lk;
    if (j.staged) ring_lk = std::unique_lock<std::mutex>(e->ring.m);
    Turns turns(stream);
    if (j.gated && e->gate_piece.load() > 0 && open_second(e, second)) {
        turns.second = &second;
        turns.piece = e->gate_piece.load();
        e->n_gated.fetch_add(1);
    }
#ifndef FORMHP_SWAP_CPU
    // formhp-coldstart-1029 stage 2b: the link order -- this job waits on the GPU for the previous job of its link (no host wait); the lock
    // spans wait, issue and the link record so two lanes never interleave their jobs of one link
    std::unique_lock<std::mutex> link_lk;
    const int link = (j.link > 0 && j.link < FORMHP_SWAP_MAX_LINKS) ? j.link : 0;
    if (link > 0) link_lk = std::unique_lock<std::mutex>(e->link_mu[link]);
    if (j.has_in) ok = ck(cudaStreamWaitEvent(stream, j.in_ev, 0), "wait for the caller stream", err);
    if (ok && link > 0 && e->link_has[link] && e->link_ev[link] != nullptr)
        ok = ck(cudaStreamWaitEvent(stream, e->link_ev[link], 0), "wait for the link's previous job", err);
    if (ok && j.timed && j.t0_ev != nullptr) ok = ck(cudaEventRecord(j.t0_ev, stream), "timing event (start)", err);
    // formhp-coldstart-1029 stage 2b: consecutive SMALL / MERGE_F32 ops = ONE small-op launch; consecutive STORE_U32 = one launch of their own
    SmallBatch sb;
    sb.n = 0;
    bool sb_store = false;
    auto flush_small = [&]() {
        if (ok && sb.n > 0) {
            formhp_swap_small_kernel<<<sb.n, kSmallThreads, 0, stream>>>(sb);
            ok = ck(cudaGetLastError(), "small-op kernel launch", err);
            ++j.n_small_launch;
        }
        sb.n = 0;
        sb_store = false;
    };
    auto add_small = [&](const FormhpSwapOp& op, uint32_t mode) {
        const bool st = mode == kSmallStore;
        if (sb.n > 0 && st != sb_store) flush_small();  // a landed word never shares a launch with the payload it announces
        if (!ok) return;
        sb.dst[sb.n] = op.dst;
        sb.src[sb.n] = op.src;
        sb.bytes[sb.n] = (uint32_t) op.width;
        sb.mode[sb.n] = mode;
        sb_store = st;
        ++j.n_small;
        if (++sb.n == kSmallBatch) flush_small();
    };
    CopySmBatch cb;
    cb.n = 0;
    auto flush_sm = [&]() {  // formhp-coldstart-1029: one launch for the consecutive COPY_SM ops
        if (ok && cb.n > 0) {
            formhp_swap_copy_sm_kernel<<<cb.blk_end[cb.n - 1], 256, 0, stream>>>(cb);
            ok = ck(cudaGetLastError(), "copy_sm kernel launch", err);
        }
        cb.n = 0;
    };
    for (const FormhpSwapOp& op : j.ops) {
        if (!ok) break;
        const bool small = op.kind == FORMHP_SWAP_SMALL || op.kind == FORMHP_SWAP_MERGE_F32 || op.kind == FORMHP_SWAP_STORE_U32;
        if (op.kind != FORMHP_SWAP_COPY_SM) flush_sm();
        if (!small) flush_small();
        if (!ok) break;
        switch (op.kind) {
        case FORMHP_SWAP_COPY_SM:
            if (op.height == 1 && op.width >= kCopySmMinBytes && op.width < (int64_t) 0xFFFF0000ll && (op.dst | op.src | (uint64_t) op.width) % 16 == 0) {
                const uint32_t blocks = (uint32_t) (((uint64_t) op.width + kCopySmBlockBytes - 1) / kCopySmBlockBytes);
                cb.dst[cb.n] = op.dst;
                cb.src[cb.n] = op.src;
                cb.bytes[cb.n] = (uint32_t) op.width;
                cb.blk_end[cb.n] = (cb.n > 0 ? cb.blk_end[cb.n - 1] : 0u) + blocks;
                ++j.n_sm_large;
                if (++cb.n == kCopySmBatch) flush_sm();
                break;
            }
            // not 16-byte aligned / too small: a copy-engine call, in plan order (the batch above is flushed already)
            flush_sm();
            if (!ok) break;
            ok = ck(cudaMemcpyAsync((void*) op.dst, (const void*) op.src, (size_t) op.width, cudaMemcpyDefault, stream), "copy", err);
            ++j.n_ce;
            break;
        case FORMHP_SWAP_COPY:
            if (j.staged) {
                const int k = staged_copy(e, turns, op, err);
                ok = k >= 0;
                j.runs += k > 0 ? k : 0;
            } else if (op.height == 1)  // expert_cache.cpp:458 fill_slot: one async copy per contiguous blob
                ok = ck(cudaMemcpyAsync((void*) op.dst, (const void*) op.src, (size_t) op.width, cudaMemcpyDefault, stream), "copy",
                        err);
            else
                ok = ck(cudaMemcpy2DAsync((void*) op.dst, (size_t) op.dpitch, (const void*) op.src, (size_t) op.spitch, (size_t) op.width,
                                          (size_t) op.height, cudaMemcpyDefault, stream),
                        "2-D copy", err);
            ++j.n_ce;
            break;
        case FORMHP_SWAP_MERGE_F32:
            add_small(op, kSmallMerge);
            break;
        case FORMHP_SWAP_SMALL:
            add_small(op, kSmallCopy);
            break;
        case FORMHP_SWAP_STORE_U32:
            add_small(op, kSmallStore);
            break;
        case FORMHP_SWAP_ZERO_HOST:
            for (int64_t r = 0; r < op.height; ++r) std::memset((void*) (op.dst + (uint64_t) (r * op.dpitch)), 0, (size_t) op.width);
            break;
        case FORMHP_SWAP_ZERO_DEV:
            if (op.height == 1)
                ok = ck(cudaMemsetAsync((void*) op.dst, 0, (size_t) op.width, stream), "zero", err);
            else
                ok = ck(cudaMemset2DAsync((void*) op.dst, (size_t) op.dpitch, 0, (size_t) op.width, (size_t) op.height, stream),
                        "2-D zero", err);
            break;
        default:
            ok = false;
            err = "formhp swap engine: unknown op kind";
        }
    }
    flush_sm();
    flush_small();
    if (ok && e->inject_left.load() > 0 && e->inject_left.fetch_sub(1) > 0) {  // formhp_swap_inject_fail (tests)
        ok = false;
        err = "formhp swap engine: injected job failure";
        t_ck_code = e->inject_perm.load() ? cudaErrorIllegalAddress : cudaErrorInvalidValue;
    }
    {  // (a failed job's copies, too, lie in front of what is recorded on its stream from here on)
        std::string why;
        if (!turns.join(why)) {
            (void) cudaStreamSynchronize(second.stream);
            if (ok) {
                ok = false;
                err = why;
            }
        }
    }
    if (ok && j.timed && j.t1_ev != nullptr) ok = ck(cudaEventRecord(j.t1_ev, stream), "timing event (end)", err);
    if (ok) {
        ok = ck(cudaEventRecord(j.done_ev, stream), "done event", err);  // peer_experts.cpp:380 -- one record per batch
    }
    if (!ok) {
        perm = sticky(t_ck_code);
        // formhp-pkgh-1028: order the failed job's partial copies for its waiters (they re-run the call on the Python
        // path): the done event after them, or -- when even that record fails -- drain this lane's stream now
        if (!perm && cudaEventRecord(j.done_ev, stream) == cudaSuccess)
            j.done_rec = true;
        else
            (void) cudaStreamSynchronize(stream);
        (void) cudaGetLastError();  // a non-sticky error must not be read by the next call of this thread
    }
    if (link > 0) {  // the link's next job waits for this one (also after a failure: its partial copies stay ordered)
        if (e->link_ev[link] != nullptr && cudaEventRecord(e->link_ev[link], stream) == cudaSuccess)
            e->link_has[link] = true;
        else
            (void) cudaGetLastError();
    }
#else
    (void) stream;
    for (const FormhpSwapOp& op : j.ops) {
        switch (op.kind) {
        case FORMHP_SWAP_COPY_SM:  // formhp-coldstart-1029: the kernel's job is a memcpy here
        case FORMHP_SWAP_COPY:
            if (j.staged) {
                j.runs += staged_copy(e, turns, op, err);
                ++j.n_ce;
                break;
            }
            for (int64_t r = 0; r < op.height; ++r)
                std::memcpy((void*) (op.dst + (uint64_t) (r * op.dpitch)), (const void*) (op.src + (uint64_t) (r * op.spitch)),
                            (size_t) op.width);
            if (op.kind == FORMHP_SWAP_COPY_SM) ++j.n_sm_large; else ++j.n_ce;
            break;
        case FORMHP_SWAP_SMALL:  // formhp-coldstart-1029 stage 2b
            std::memcpy((void*) op.dst, (const void*) op.src, (size_t) op.width);
            ++j.n_small;
            break;
        case FORMHP_SWAP_STORE_U32:
            __atomic_store_n(reinterpret_cast<uint32_t*>(op.dst), (uint32_t) op.src, __ATOMIC_RELEASE);
            ++j.n_small;
            break;
        case FORMHP_SWAP_MERGE_F32: {
            uint32_t v;
            std::memcpy(&v, (const void*) op.src, 4);
            if ((v & 0x7f800000u) != 0x7f800000u) std::memcpy((void*) op.dst, &v, 4);
            ++j.n_small;
            break;
        }
        case FORMHP_SWAP_ZERO_HOST:
            for (int64_t r = 0; r < op.height; ++r) std::memset((void*) (op.dst + (uint64_t) (r * op.dpitch)), 0, (size_t) op.width);
            break;
        default:
            ok = false;
            err = "formhp swap engine (CPU build): op kind not available";
        }
        if (!ok) break;
    }
    if (ok && e->inject_left.load() > 0 && e->inject_left.fetch_sub(1) > 0) {  // formhp_swap_inject_fail (tests)
        ok = false;
        err = "formhp swap engine (CPU build): injected job failure";
        perm = e->inject_perm.load() != 0;
    }
#endif
    e->n_seams.fetch_add(turns.seams);
    const int64_t dt = now_ns() - t0;
    j.issue_ns = dt;
    e->n_jobs.fetch_add(1);
    e->n_ops.fetch_add((int64_t) j.ops.size());
    e->n_bytes.fetch_add(j.bytes);
    e->issue_ns.fetch_add(dt);
    if (!ok) {
        set_job_err(j, err);
        e->fail(err, perm);
        j.state.store(2, std::memory_order_release);
    } else {
        j.state.store(1, std::memory_order_release);
    }
    { std::lock_guard<std::mutex> g(e->mu); }  // a waiter checked the state under mu: no lost wake-up
    e->issued_cv.notify_all();
}

void lane_main(Engine* e, Lane* L)
{
#ifndef FORMHP_SWAP_CPU
    cudaSetDevice(e->device);
#endif
    for (;;) {
        std::shared_ptr<Job> j;
        {
            std::unique_lock<std::mutex> lk(L->m);
            L->cv.wait(lk, [&] { return L->stop || !L->q.empty(); });
            if (L->q.empty()) return;  // stop, and every queued job issued
            j = std::move(L->q.front());
            L->q.pop_front();
        }
        issue(e, L->stream, L->second, *j);
    }
}

void to_lane(Engine* e, uint64_t key, std::shared_ptr<Job> j)
{
    Lane* L = e->lane_for(key);
    {
        std::lock_guard<std::mutex> g(L->m);
        L->q.push_back(std::move(j));
    }
    L->cv.notify_one();
}

void say(const FormhpSwapLine& l, int64_t what)
{
    if (l.at == 0) return;
    int64_t* w = reinterpret_cast<int64_t*>(l.at);
    w[1] = what;
    w[2] = now_ns();
    w[3] = 0;
    __atomic_store_n(w, l.seq, __ATOMIC_RELEASE);  // the number last: who sees it sees the rest
}

void never(Engine* e, Tied& t, const char* why)
{
    set_job_err(*t.j, why);
    t.j->state.store(3, std::memory_order_release);
    { std::lock_guard<std::mutex> g(e->mu); }
    e->issued_cv.notify_all();
    say(t.tell, 2);
}

/// One look at a tied job (ties.m held) -> there is nothing left to look for.
bool look(Engine* e, Tied& t, int64_t now, bool stop)
{
    if (!t.after.empty()) {
        // (a line is used again only behind its answer: a higher number says that this one was answered)
        t.after.erase(std::remove_if(t.after.begin(), t.after.end(),
                                     [](const FormhpSwapLine& l) { return __atomic_load_n(reinterpret_cast<const int64_t*>(l.at), __ATOMIC_ACQUIRE) >= l.seq; }),
                      t.after.end());
        if (!t.after.empty()) {
            if (now < t.until && !stop) return false;
            never(e, t, "formhp swap engine: what this job waits for did not come");
            return true;
        }
        to_lane(e, t.key, t.j);
    }
    if (t.tell.at == 0) return true;
    const int s = t.j->state.load(std::memory_order_acquire);
    if (s == 0) return false;
    int64_t what = 2;
#ifndef FORMHP_SWAP_CPU
    if (s == 1) {
        const cudaError_t r = cudaEventQuery(t.j->done_ev);
        if (r == cudaErrorNotReady) return false;
        what = r == cudaSuccess ? 1 : 2;  // (formhp_swap_query names it to the caller)
        if (r != cudaSuccess) (void) cudaGetLastError();
    } else if (s == 2 && t.j->done_rec && cudaEventQuery(t.j->done_ev) == cudaErrorNotReady) {
        return false;  // (what a failed job has issued is over before anybody hears of it)
    }
#else
    what = s == 1 ? 1 : 2;
#endif
    say(t.tell, what);
    return true;
}

void ties_main(Engine* e)
{
#ifndef FORMHP_SWAP_CPU
    cudaSetDevice(e->device);
#endif
    Ties& T = e->ties;
    std::unique_lock<std::mutex> lk(T.m);
    for (;;) {
        T.cv.wait(lk, [&] { return T.stop || !T.q.empty(); });
        const int64_t now = now_ns();
        int64_t wait_us = T.stop ? kTieFreshUs : kTieOldUs;
        for (size_t i = 0; i < T.q.size();) {
            if (look(e, T.q[i], now, T.stop)) {
                T.q.erase(T.q.begin() + (std::ptrdiff_t) i);
                continue;
            }
            const int64_t age = now - T.q[i].since;
            wait_us = std::min(wait_us, age < kTieFreshNs ? kTieFreshUs : age < kTieRoundNs ? kTieRoundUs : kTieOldUs);
            ++i;
        }
        if (T.q.empty()) {
            if (T.stop) return;
            continue;
        }
        // (a new job wakes it)
        T.cv.wait_for(lk, std::chrono::microseconds(wait_us));
    }
}

int validate(const FormhpSwapOp* ops, int64_t n, int64_t& bytes)
{
    bytes = 0;
    if (n < 0 || (n > 0 && ops == nullptr)) return FORMHP_SWAP_EARG;
    for (int64_t i = 0; i < n; ++i) {
        const FormhpSwapOp& op = ops[i];
        if (op.dst == 0 || op.width <= 0 || op.height < 1) return FORMHP_SWAP_EARG;
        if (op.height > 1 && op.dpitch < op.width) return FORMHP_SWAP_EARG;
        switch (op.kind) {
        case FORMHP_SWAP_COPY_SM:  // formhp-coldstart-1029: one flat copy
            if (op.src == 0 || op.height != 1) return FORMHP_SWAP_EARG;
            bytes += op.width;
            break;
        case FORMHP_SWAP_COPY:
            if (op.src == 0 || (op.height > 1 && op.spitch < op.width)) return FORMHP_SWAP_EARG;
            bytes += op.width * op.height;
            break;
        case FORMHP_SWAP_MERGE_F32:
            if (op.src == 0 || op.width != 4 || op.height != 1) return FORMHP_SWAP_EARG;
            break;
        case FORMHP_SWAP_SMALL:  // formhp-coldstart-1029 stage 2b: one flat copy of at most SMALL_MAX bytes, any alignment
            if (op.src == 0 || op.height != 1 || op.width > FORMHP_SWAP_SMALL_MAX) return FORMHP_SWAP_EARG;
            bytes += op.width;
            break;
        case FORMHP_SWAP_STORE_U32:  // the value rides in src (an immediate)
            if (op.width != 4 || op.height != 1 || (op.dst & 3u) != 0) return FORMHP_SWAP_EARG;
            break;
        case FORMHP_SWAP_ZERO_HOST:
            break;
        case FORMHP_SWAP_ZERO_DEV:
#ifdef FORMHP_SWAP_CPU
            return FORMHP_SWAP_ENOCUDA;
#else
            break;
#endif
        default:
            return FORMHP_SWAP_EARG;
        }
    }
    return 1;
}

void close_engine(Engine* e)
{
    {   // (first: what it still has to hand to a lane or to say)
        std::lock_guard<std::mutex> g(e->ties.m);
        e->ties.stop = true;
    }
    e->ties.cv.notify_all();
    if (e->ties.th.joinable()) e->ties.th.join();
    for (auto& L : e->lanes) {
        {
            std::lock_guard<std::mutex> g(L->m);
            L->stop = true;
        }
        L->cv.notify_all();
    }
    for (auto& L : e->lanes)
        if (L->th.joinable()) L->th.join();
    {
        std::lock_guard<std::mutex> g(e->mu);
        e->jobs.clear();  // the jobs' events go back to the pool
    }
    for (Event ev : e->ring.ev) e->put_event(ev);
    e->ring.ev.clear();
    for (auto& L : e->lanes) e->put_event(L->second.ev);
#ifndef FORMHP_SWAP_CPU
    On on(e->device);
    {
        std::lock_guard<std::mutex> g(e->pool_mu);
        for (Event ev : e->pool) cudaEventDestroy(ev);
        e->pool.clear();
    }
    {
        std::lock_guard<std::mutex> g(e->tpool_mu);  // formhp-coldstart-1029: the timing events of the moves jobs
        for (Event ev : e->tpool) cudaEventDestroy(ev);
        e->tpool.clear();
    }
    for (Event& ev : e->link_ev)
        if (ev != nullptr) {
            cudaEventDestroy(ev);
            ev = nullptr;
        }
    for (auto& L : e->lanes) {
        if (L->stream != nullptr) cudaStreamDestroy(L->stream);
        if (L->second.stream != nullptr) cudaStreamDestroy(L->second.stream);
    }
    if (e->inline_stream != nullptr) cudaStreamDestroy(e->inline_stream);
#endif
    delete e;
}

}  // namespace

extern "C" {

int formhp_swap_abi(uint64_t* out, int n)
{
#ifdef FORMHP_SWAP_CPU
    const uint64_t cuda = 0;
#else
    const uint64_t cuda = 1;
#endif
    const uint64_t v[5] = {FORMHP_SWAP_ABI_VERSION, sizeof(FormhpSwapOp), offsetof(FormhpSwapOp, kind), cuda, (uint64_t) kMaxLanes};
    if (out == nullptr || n < 5) return -1;
    for (int i = 0; i < 5; ++i) out[i] = v[i];
    return 5;
}

void* formhp_swap_open(int device, int lanes, char* err, int errlen)
{
    if (lanes < 1) lanes = 1;
    if (lanes > kMaxLanes) lanes = kMaxLanes;
    Engine* e = new Engine();
    e->device = device;
    std::string why;
    try {
#ifndef FORMHP_SWAP_CPU
        On on(device);
#endif
        for (int i = 0; i < lanes; ++i) {
            auto L = std::make_unique<Lane>();
#ifndef FORMHP_SWAP_CPU
            if (!ck(cudaStreamCreateWithFlags(&L->stream, cudaStreamNonBlocking), "lane stream", why)) {  // peer_experts.cpp:154
                e->lanes.push_back(std::move(L));
                close_engine(e);
                put_err(err, errlen, why);
                return nullptr;
            }
#endif
            e->lanes.push_back(std::move(L));
        }
#ifndef FORMHP_SWAP_CPU
        if (!ck(cudaStreamCreateWithFlags(&e->inline_stream, cudaStreamNonBlocking), "inline stream", why)) {
            close_engine(e);
            put_err(err, errlen, why);
            return nullptr;
        }
        for (int i = 1; i < FORMHP_SWAP_MAX_LINKS; ++i)  // formhp-coldstart-1029: the link order's events
            if (!ck(cudaEventCreateWithFlags(&e->link_ev[i], cudaEventDisableTiming), "link event", why)) {
                close_engine(e);
                put_err(err, errlen, why);
                return nullptr;
            }
#endif
        for (auto& L : e->lanes) L->th = std::thread(lane_main, e, L.get());
        e->ties.th = std::thread(ties_main, e);
    } catch (const std::exception& ex) {
        put_err(err, errlen, std::string("formhp swap engine: lane start failed: ") + ex.what());
        close_engine(e);
        return nullptr;
    }
    return e;
}

int formhp_swap_ring(void* eng, uint64_t base, int64_t slot_bytes, int slots, char* err, int errlen)
{
    Engine* e = (Engine*) eng;
    if (e == nullptr || base == 0 || slot_bytes < 4096 || slots < 2) return FORMHP_SWAP_EARG;
    Ring& r = e->ring;
    if (r.ready.load(std::memory_order_acquire)) return 1;
    std::lock_guard<std::mutex> g(r.m);
    if (r.base != nullptr) return 1;
    std::vector<Event> ev((size_t) slots, nullptr);
    std::string why;
#ifndef FORMHP_SWAP_CPU
    On on(e->device);
#endif
    for (Event& v : ev)
        if (!e->get_event(v, why)) {
            put_err(err, errlen, why);
#ifndef FORMHP_SWAP_CPU
            (void) cudaGetLastError();
#endif
            for (Event u : ev) e->put_event(u);
            return FORMHP_SWAP_ECUDA;
        }
    r.ev = std::move(ev);
    r.used.assign((size_t) slots, 0);
    r.slot = slot_bytes;
    r.n = slots;
    r.next = 0;
    r.base = (uint8_t*) base;
    r.ready.store(true, std::memory_order_release);
    return 1;
}

int formhp_swap_gate(void* eng, int64_t piece_bytes)
{
    Engine* e = (Engine*) eng;
    if (e == nullptr || piece_bytes < 0 || (piece_bytes > 0 && piece_bytes < 4096)) return FORMHP_SWAP_EARG;
    e->gate_piece.store(piece_bytes);
    return 1;
}

static int submit_one(void* eng, const FormhpSwapOp* ops, int64_t n, uint64_t caller_stream, int flags, int64_t* ticket);

int formhp_swap_stream_after(void* eng, int64_t ticket, uint64_t stream);
int formhp_swap_release(void* eng, int64_t ticket);

int formhp_swap_submit(void* eng, const FormhpSwapOp* ops, int64_t n, uint64_t caller_stream, int flags, int64_t* ticket)
{
    // formhp-engstage2-1028: F_AFTER folds the caller's stream_after + release into this one call (the GIL is released once)
    const bool after = (flags & FORMHP_SWAP_F_AFTER) != 0 && (flags & FORMHP_SWAP_F_STREAM) != 0;
    int64_t t = 0;
    const int rc = submit_one(eng, ops, n, caller_stream, flags & ~FORMHP_SWAP_F_AFTER, &t);
    if (rc != 1 || !after) {
        if (rc == 1) *ticket = t;
        return rc;
    }
    *ticket = t;
    const int r = formhp_swap_stream_after(eng, t, caller_stream);
    if (r != 1) return r;  // the ticket stays: the caller reads its error and releases it
    (void) formhp_swap_release(eng, t);
    return 1;
}

/// Events + queue for a built job (shared by the op form and the moves form).
static int submit_job(Engine* e, std::shared_ptr<Job> j, uint64_t caller_stream, int flags, int64_t* ticket, Tied* tie = nullptr)
{
    const bool has_stream = (flags & FORMHP_SWAP_F_STREAM) != 0;
    const bool inl = (flags & FORMHP_SWAP_F_INLINE) != 0;
#ifndef FORMHP_SWAP_CPU
    {
        On on(e->device);
        std::string err;
        if (!e->get_event(j->done_ev, err)) {
            e->fail(err, sticky(t_ck_code));
            return FORMHP_SWAP_ECUDA;
        }
        if (j->timed && (!e->get_tevent(j->t0_ev, err) || !e->get_tevent(j->t1_ev, err))) {
            e->fail(err, sticky(t_ck_code));
            (void) cudaGetLastError();
            return FORMHP_SWAP_ECUDA;
        }
        if (has_stream) {
            if (!e->get_event(j->in_ev, err) || !ck(cudaEventRecord(j->in_ev, (cudaStream_t) caller_stream), "caller stream event", err)) {
                e->fail(err, sticky(t_ck_code));
                (void) cudaGetLastError();
                return FORMHP_SWAP_ECUDA;
            }
            j->has_in = true;
        }
    }
#else
    (void) has_stream;
#endif
    int64_t t;
    {
        std::lock_guard<std::mutex> g(e->mu);
        t = e->next_ticket++;
        e->jobs[t] = j;
    }
    if (inl) {
        e->n_inline.fetch_add(1);
        std::lock_guard<std::mutex> g(e->inline_mu);
#ifndef FORMHP_SWAP_CPU
        On on(e->device);
#endif
        Second none;  // (a staged plan is a lane's)
        issue(e, e->inline_stream, none, *j);
        *ticket = t;
        return 1;
    }
    *ticket = t;
    if (tie != nullptr) {
        tie->j = j;
        tie->key = caller_stream;
        if (tie->after.empty()) to_lane(e, caller_stream, std::move(j));
        {
            std::lock_guard<std::mutex> g(e->ties.m);
            e->ties.q.push_back(std::move(*tie));
        }
        e->ties.cv.notify_one();
        return 1;
    }
    to_lane(e, caller_stream, std::move(j));
    return 1;
}

static int submit_one(void* eng, const FormhpSwapOp* ops, int64_t n, uint64_t caller_stream, int flags, int64_t* ticket)
{
    Engine* e = (Engine*) eng;
    if (e == nullptr || ticket == nullptr) return FORMHP_SWAP_EARG;
    if (e->broken.load()) return FORMHP_SWAP_EBROKEN;
    int64_t bytes = 0;
    const int v = validate(ops, n, bytes);
    if (v != 1) return v;
    auto j = std::make_shared<Job>();
    if ((flags & FORMHP_SWAP_F_STAGED) != 0) {
        std::string why;
        for (int64_t i = 0; i < n && why.empty(); ++i)
            if (ops[i].kind != FORMHP_SWAP_COPY || ops[i].height != 1) why = "a staged plan holds flat copies only";
        if ((flags & FORMHP_SWAP_F_INLINE) != 0) why = "a staged plan is a lane's";
        if (!e->ring.ready.load(std::memory_order_acquire)) why = "no ring for a staged plan";
        if (!why.empty()) {
            std::lock_guard<std::mutex> g(e->mu);
            e->refused_why = "formhp swap engine: " + why;
            return FORMHP_SWAP_EARG;
        }
        j->staged = j->timed = true;
    }
    j->gated = j->staged && (flags & FORMHP_SWAP_F_GATE) != 0;
    j->eng = e;
    j->ops.assign(ops, ops + n);
    j->bytes = bytes;
    return submit_job(e, std::move(j), caller_stream, flags, ticket);
}

// ---- formhp-coldstart-1029 stage 2b: the moves form -------------------------------------------------------------------------------
struct MovePiece {
    uint64_t dst;
    uint64_t src;
    int64_t bytes;
    int32_t field;
    int32_t f32;  // 1 = an F32_FINITE word
};

/// The plan of a move set (header: steps 1-5). EARG + `why` on a malformed set, a move out of range, a destination named twice.
static int build_moves(const FormhpSwapMoveSet& s, Job& j, std::string& why)
{
    const int64_t tb = now_ns();
    if (s.n_fields < 0 || s.n_moves < 0 || s.n_flags < 0 || (s.n_fields > 0 && s.fields == nullptr) ||
        (s.n_moves > 0 && s.moves == nullptr) || (s.n_flags > 0 && s.flags == nullptr)) {
        why = "formhp swap moves: a null table or a negative count";
        return FORMHP_SWAP_EARG;
    }
    if (s.link < 0 || s.link >= FORMHP_SWAP_MAX_LINKS) {
        why = "formhp swap moves: link " + std::to_string(s.link) + " outside 0.." + std::to_string(FORMHP_SWAP_MAX_LINKS - 1);
        return FORMHP_SWAP_EARG;
    }
    if ((s.fence_dst == 0) != (s.fence_src == 0)) {
        why = "formhp swap moves: a fence needs both words";
        return FORMHP_SWAP_EARG;
    }
    // fields by group
    int32_t gmax = -1;
    for (int64_t i = 0; i < s.n_fields; ++i) {
        const FormhpSwapField& f = s.fields[i];
        if (f.group < 0 || f.group > (1 << 20) || f.src_base == 0 || f.dst_base == 0 || f.per <= 0 || f.src_stride < f.per ||
            f.dst_stride < f.per || f.src_slots < 0 || f.dst_slots < 0 ||
            (f.mode != FORMHP_SWAP_FIELD_COPY && f.mode != FORMHP_SWAP_FIELD_F32_FINITE) ||
            (f.mode == FORMHP_SWAP_FIELD_F32_FINITE &&
             (f.per != 4 || ((f.src_base | f.dst_base | (uint64_t) f.src_stride | (uint64_t) f.dst_stride) & 3u) != 0))) {
            // Q1 SOLL-1a: an unaligned F32 word would be cudaErrorMisalignedAddress in the kernel -- sticky, the process is poisoned
            why = "formhp swap moves: field " + std::to_string(i) + " is malformed (group, bases, per, strides, slots or mode)";
            return FORMHP_SWAP_EARG;
        }
        if (f.group > gmax) gmax = f.group;
    }
    std::vector<std::vector<int32_t>> by_group((size_t) (gmax + 1));
    for (int64_t i = 0; i < s.n_fields; ++i) by_group[(size_t) s.fields[i].group].push_back((int32_t) i);
    std::vector<MovePiece> cp, fin;
    cp.reserve((size_t) (s.n_moves * 6));
    for (int64_t m = 0; m < s.n_moves; ++m) {
        const FormhpSwapMove& mv = s.moves[m];
        if (mv.group < 0 || mv.group > gmax || by_group[(size_t) mv.group].empty()) {
            why = "formhp swap moves: move " + std::to_string(m) + " names group " + std::to_string(mv.group) + " without fields";
            return FORMHP_SWAP_EARG;
        }
        for (int32_t fi : by_group[(size_t) mv.group]) {
            const FormhpSwapField& f = s.fields[fi];
            if (mv.src_slot < 0 || mv.src_slot >= f.src_slots || mv.dst_slot < 0 || mv.dst_slot >= f.dst_slots) {
                why = "formhp swap moves: move " + std::to_string(m) + " (group " + std::to_string(mv.group) + ", src slot " +
                      std::to_string(mv.src_slot) + " of " + std::to_string(f.src_slots) + ", dst slot " + std::to_string(mv.dst_slot) +
                      " of " + std::to_string(f.dst_slots) + ") is out of range";
                return FORMHP_SWAP_EARG;
            }
            MovePiece p{f.dst_base + (uint64_t) mv.dst_slot * (uint64_t) f.dst_stride, f.src_base + (uint64_t) mv.src_slot * (uint64_t) f.src_stride,
                        f.per, fi, f.mode == FORMHP_SWAP_FIELD_F32_FINITE ? 1 : 0};
            (p.f32 ? fin : cp).push_back(p);
        }
    }
    // a destination named twice: the pieces of one launch run concurrently, and the caller's Python path keeps its sequential rule
    {
        std::vector<std::pair<uint64_t, uint64_t>> iv;
        iv.reserve(cp.size() + fin.size());
        for (const MovePiece& p : cp) iv.emplace_back(p.dst, p.dst + (uint64_t) p.bytes);
        for (const MovePiece& p : fin) iv.emplace_back(p.dst, p.dst + 4u);
        std::sort(iv.begin(), iv.end());
        for (size_t i = 1; i < iv.size(); ++i)
            if (iv[i].first < iv[i - 1].second) {
                why = "formhp swap moves: a destination named twice (bytes at " + std::to_string(iv[i].first) + ")";
                return FORMHP_SWAP_EARG;
            }
    }
    // Q1 SOLL-1b: no piece reads bytes another piece writes (the small-op launch runs its ops concurrently and starts before the copy-engine
    // runs, not in the caller's order) -- every source interval against the sorted destination intervals
    {
        std::vector<std::pair<uint64_t, uint64_t>> dv;
        dv.reserve(cp.size() + fin.size());
        for (const MovePiece& p : cp) dv.emplace_back(p.dst, p.dst + (uint64_t) p.bytes);
        for (const MovePiece& p : fin) dv.emplace_back(p.dst, p.dst + 4u);
        std::sort(dv.begin(), dv.end());
        auto hits = [&](uint64_t a, uint64_t b) {
            auto it = std::upper_bound(dv.begin(), dv.end(), std::make_pair(a, ~(uint64_t) 0));
            if (it != dv.end() && it->first < b) return true;  // a destination starts inside [a, b)
            return it != dv.begin() && std::prev(it)->second > a;  // the destination before a reaches into it
        };
        for (const std::vector<MovePiece>* v : {&cp, &fin})
            for (const MovePiece& p : *v)
                if (hits(p.src, p.src + (uint64_t) (p.f32 ? 4 : p.bytes))) {
                    why = "formhp swap moves: a source overlaps a destination of the same set (bytes at " + std::to_string(p.src) + ")";
                    return FORMHP_SWAP_EARG;
                }
    }
    // step 2a: per field, consecutive slots on both sides -> one run (= the Python path's field runs)
    std::sort(cp.begin(), cp.end(), [](const MovePiece& a, const MovePiece& b) { return a.field != b.field ? a.field < b.field : a.dst < b.dst; });
    std::vector<MovePiece> runs;
    runs.reserve(cp.size());
    for (const MovePiece& p : cp) {
        if (!runs.empty()) {
            MovePiece& q = runs.back();
            if (q.field == p.field && q.dst + (uint64_t) q.bytes == p.dst && q.src + (uint64_t) q.bytes == p.src) {
                q.bytes += p.bytes;
                continue;
            }
        }
        runs.push_back(p);
    }
    j.runs = (int64_t) runs.size();
    // step 2b: across fields, by destination -- a run that continues another on both sides joins it
    std::sort(runs.begin(), runs.end(), [](const MovePiece& a, const MovePiece& b) { return a.dst < b.dst; });
    std::vector<MovePiece> big;
    big.reserve(runs.size());
    for (const MovePiece& p : runs) {
        if (!big.empty()) {
            MovePiece& q = big.back();
            if (q.dst + (uint64_t) q.bytes == p.dst && q.src + (uint64_t) q.bytes == p.src) {
                q.bytes += p.bytes;
                continue;
            }
        }
        big.push_back(p);
    }
    j.merged = (int64_t) cp.size() - (int64_t) big.size();
    // steps 3-5: small runs + the F32 words (ONE launch), the large runs (one copy-engine call each / COPY_SM), the fence, the landed words
    std::sort(fin.begin(), fin.end(), [](const MovePiece& a, const MovePiece& b) { return a.dst < b.dst; });
    j.ops.clear();
    j.ops.reserve(big.size() + fin.size() + (size_t) s.n_flags + 1);
    int64_t bytes = 0;
    auto is_large = [&](const MovePiece& p) { return s.ce_min <= 0 || p.bytes >= s.ce_min || p.bytes > FORMHP_SWAP_SMALL_MAX; };
    for (const MovePiece& p : big)
        if (!is_large(p)) j.ops.push_back(FormhpSwapOp{p.dst, p.src, p.bytes, 1, 0, 0, FORMHP_SWAP_SMALL, 0});
    for (const MovePiece& p : fin) j.ops.push_back(FormhpSwapOp{p.dst, p.src, 4, 1, 0, 0, FORMHP_SWAP_MERGE_F32, 0});
    for (const MovePiece& p : big)
        if (is_large(p)) j.ops.push_back(FormhpSwapOp{p.dst, p.src, p.bytes, 1, 0, 0, s.large_sm ? FORMHP_SWAP_COPY_SM : FORMHP_SWAP_COPY, 0});
    for (const MovePiece& p : big) bytes += p.bytes;
    bytes += 4 * (int64_t) fin.size();
    if (s.fence_dst != 0) {
        j.ops.push_back(FormhpSwapOp{s.fence_dst, s.fence_src, 4, 1, 0, 0, FORMHP_SWAP_COPY, 0});
        j.fence = 1;
    }
    for (int64_t i = 0; i < s.n_flags; ++i) {
        const FormhpSwapFlag& fl = s.flags[i];
        if (fl.dst == 0 || (fl.dst & 3u) != 0) {
            why = "formhp swap moves: landed word " + std::to_string(i) + " is null or not 4-byte aligned";
            return FORMHP_SWAP_EARG;
        }
        j.ops.push_back(FormhpSwapOp{fl.dst, (uint64_t) fl.value, 4, 1, 0, 0, FORMHP_SWAP_STORE_U32, 0});
    }
    j.n_flags = (int) s.n_flags;
    j.bytes = bytes;
    j.timed = true;
    j.link = s.link;
    j.build_ns = now_ns() - tb;
    return 1;
}

static int submit_moves(void* eng, const FormhpSwapMoveSet* set, uint64_t caller_stream, int flags, int64_t* ticket, Tied* tie)
{
    Engine* e = (Engine*) eng;
    if (e == nullptr || ticket == nullptr || set == nullptr) return FORMHP_SWAP_EARG;
    if (e->broken.load()) return FORMHP_SWAP_EBROKEN;
    auto j = std::make_shared<Job>();
    j->eng = e;
    std::string why;
    int rc = build_moves(*set, *j, why);
    int64_t vb = 0;
    if (rc == 1) {
        rc = validate(j->ops.data(), (int64_t) j->ops.size(), vb);  // the engine's own plan passes the op form's checks too
        if (rc != 1) why = "formhp swap moves: the built plan fails the op checks";
    }
    if (rc != 1) {
        std::lock_guard<std::mutex> g(e->mu);
        e->refused_why = why;
        return rc;
    }
    const bool after = (flags & FORMHP_SWAP_F_AFTER) != 0 && (flags & FORMHP_SWAP_F_STREAM) != 0;
    int64_t t = 0;
    rc = submit_job(e, std::move(j), caller_stream, flags & ~FORMHP_SWAP_F_AFTER, &t, tie);
    if (rc != 1 || !after) {
        if (rc == 1) *ticket = t;
        return rc;
    }
    *ticket = t;
    const int r = formhp_swap_stream_after(eng, t, caller_stream);
    if (r != 1) return r;
    (void) formhp_swap_release(eng, t);
    return 1;
}

int formhp_swap_submit_moves(void* eng, const FormhpSwapMoveSet* set, uint64_t caller_stream, int flags, int64_t* ticket)
{
    return submit_moves(eng, set, caller_stream, flags, ticket, nullptr);
}

int formhp_swap_submit_moves_tied(void* eng, const FormhpSwapMoveSet* set, const FormhpSwapLine* after, int64_t n_after, const FormhpSwapLine* tell, int64_t timeout_ns, uint64_t caller_stream, int flags,
                                  int64_t* ticket)
{
    const auto good = [](const FormhpSwapLine& l) { return l.at != 0 && (l.at & 7u) == 0 && l.seq > 0; };
    if (n_after < 0 || (n_after > 0 && after == nullptr) || (flags & (FORMHP_SWAP_F_INLINE | FORMHP_SWAP_F_AFTER)) != 0) return FORMHP_SWAP_EARG;
    Tied t;
    for (int64_t i = 0; i < n_after; ++i) {
        if (!good(after[i])) return FORMHP_SWAP_EARG;
        t.after.push_back(after[i]);
    }
    if (tell != nullptr) {
        if (!good(*tell)) return FORMHP_SWAP_EARG;
        t.tell = *tell;
    }
    t.since = now_ns();
    t.until = t.since + timeout_ns;
    return submit_moves(eng, set, caller_stream, flags, ticket, &t);
}

int formhp_swap_lane(void* eng, uint64_t caller_stream)
{
    return eng == nullptr ? FORMHP_SWAP_EARG : (int) ((Engine*) eng)->lane_of(caller_stream);
}

int formhp_swap_call_back(void* eng, int64_t ticket)
{
    Engine* e = (Engine*) eng;
    if (e == nullptr) return FORMHP_SWAP_EARG;
    auto j = e->find(ticket);
    if (!j) return FORMHP_SWAP_ETICKET;
    std::lock_guard<std::mutex> g(e->ties.m);
    for (size_t i = 0; i < e->ties.q.size(); ++i) {
        Tied& t = e->ties.q[i];
        if (t.j != j || t.after.empty()) continue;
        never(e, t, "formhp swap engine: called back");
        e->ties.q.erase(e->ties.q.begin() + (std::ptrdiff_t) i);
        return 1;
    }
    return 0;
}

int formhp_swap_job_info(void* eng, int64_t ticket, int64_t* out, int n)
{
    Engine* e = (Engine*) eng;
    if (e == nullptr || out == nullptr || n <= 0) return FORMHP_SWAP_EARG;
    auto j = e->find(ticket);
    if (!j) return FORMHP_SWAP_ETICKET;
    const int st = j->state.load(std::memory_order_acquire);
    int64_t dev_ns = -1;
    if (st == 1) {
#ifndef FORMHP_SWAP_CPU
        if (j->timed && j->t0_ev != nullptr && j->t1_ev != nullptr) {
            On on(e->device);
            if (cudaEventQuery(j->done_ev) == cudaSuccess) {
                float ms = 0.0f;
                if (cudaEventElapsedTime(&ms, j->t0_ev, j->t1_ev) == cudaSuccess)
                    dev_ns = (int64_t) ((double) ms * 1.0e6);
                else
                    (void) cudaGetLastError();
            } else {
                (void) cudaGetLastError();
            }
        }
#else
        dev_ns = j->issue_ns;  // the CPU build's copies ran inside the issue
#endif
    }
    const int64_t v[kInfoN] = {st, j->bytes, (int64_t) j->ops.size(), j->n_ce, j->n_sm_large, j->n_small, j->n_small_launch, j->runs,
                               j->merged, dev_ns, j->build_ns, j->fence, j->n_flags};
    const int k = n < kInfoN ? n : kInfoN;
    for (int i = 0; i < k; ++i) out[i] = v[i];
    return k;
}

int formhp_swap_landed_wait_launch(uint64_t stream, uint64_t word, uint32_t want, int64_t timeout_ns, uint64_t status)
{
#ifndef FORMHP_SWAP_CPU
    if (word == 0 || (word & 3u) != 0 || (status & 3u) != 0) return FORMHP_SWAP_EARG;
    const uint64_t to = timeout_ns > 0 ? (uint64_t) timeout_ns : 1000000000ull;
    formhp_swap_landed_wait_kernel<<<1, 32, 0, (cudaStream_t) stream>>>(reinterpret_cast<const uint32_t*>(word), want, to,
                                                                        reinterpret_cast<uint32_t*>(status));
    const cudaError_t r = cudaGetLastError();
    return r == cudaSuccess ? 1 : FORMHP_SWAP_ECUDA;
#else
    (void) stream;
    (void) word;
    (void) want;
    (void) timeout_ns;
    (void) status;
    return FORMHP_SWAP_ENOCUDA;
#endif
}

int formhp_swap_query(void* eng, int64_t ticket)
{
    Engine* e = (Engine*) eng;
    if (e == nullptr) return FORMHP_SWAP_EARG;
    auto j = e->find(ticket);
    if (!j) return FORMHP_SWAP_ETICKET;
    const int s = j->state.load(std::memory_order_acquire);
    if (s == 0) return 0;
    if (s == 2) return FORMHP_SWAP_ECUDA;
    if (s == 3) return FORMHP_SWAP_ENOTBEGUN;
#ifndef FORMHP_SWAP_CPU
    On on(e->device);
    const cudaError_t r = cudaEventQuery(j->done_ev);  // peer_experts.cpp:459 -- asked, never waited
    if (r == cudaSuccess) return 1;
    if (r == cudaErrorNotReady) return 0;
    const std::string why = std::string("formhp swap engine: job completion: ") + cudaGetErrorString(r);
    set_job_err(*j, why);
    e->fail(why, sticky(r));
    return FORMHP_SWAP_ECUDA;
#else
    return 1;
#endif
}

int formhp_swap_wait(void* eng, int64_t ticket, int64_t timeout_ns)
{
    return formhp_swap_wait_spin(eng, ticket, timeout_ns, 0, nullptr);
}

int formhp_swap_wait_spin(void* eng, int64_t ticket, int64_t timeout_ns, int64_t spin_ns, int64_t* out)
{
    const int64_t t_call = now_ns();
    if (out != nullptr) {
        out[0] = 0;
        out[1] = 0;
    }
    Engine* e = (Engine*) eng;
    if (e == nullptr) return FORMHP_SWAP_EARG;
    auto j = e->find(ticket);
    if (!j) return FORMHP_SWAP_ETICKET;
    if (!e->wait_issued(*j, timeout_ns)) return 0;
    if (j->state.load(std::memory_order_acquire) == 3) return FORMHP_SWAP_ENOTBEGUN;
    if (j->state.load(std::memory_order_acquire) == 2) {
#ifndef FORMHP_SWAP_CPU
        if (j->done_rec) {  // formhp-pkgh-1028: the failed job's partial copies are done before the caller re-runs the call
            On on(e->device);
            // formhp-rtpartial-1028 (review r_qh4b R1, same class as stream_after): a failed event wait drains the
            // whole device instead, so the re-run still starts after the partial copies
            if (cudaEventSynchronize(j->done_ev) != cudaSuccess) {
                (void) cudaGetLastError();
                (void) cudaDeviceSynchronize();
                (void) cudaGetLastError();
            }
        }
#endif
        return FORMHP_SWAP_ECUDA;
    }
#ifndef FORMHP_SWAP_CPU
    On on(e->device);
    // formhp-hybwait-1028: spin-then-block. A parked thread wakes 10-50 us after the event (review K7; formb139 A/B
    // blocksync on/off: +10-28 % per decode round at bs2-5). Most swap jobs end within tens of us of the wait, so the
    // caller's adaptive budget (formhp_blocking_sync, per site: EWMA of the measured waits, capped, shrunk under CPU load)
    // is spent polling first; whatever is still running after it parks exactly as before.
    if (spin_ns > 0) {
        const int64_t t_spin = now_ns();
        for (;;) {
            const cudaError_t q = cudaEventQuery(j->done_ev);
            if (q == cudaSuccess) {
                if (out != nullptr) {
                    out[0] = 1;
                    out[1] = now_ns() - t_call;
                }
                return 1;
            }
            if (q != cudaErrorNotReady) break;  // the synchronize below returns (and records) the same error
            if (now_ns() - t_spin >= spin_ns) break;
            for (int k = 0; k < 8; ++k) cpu_relax();
        }
    }
    const cudaError_t r = cudaEventSynchronize(j->done_ev);  // blocking-sync event: the thread sleeps (peer_experts.cpp:458)
    if (out != nullptr) out[1] = now_ns() - t_call;
    if (r == cudaSuccess) return 1;
    const std::string why = std::string("formhp swap engine: job completion: ") + cudaGetErrorString(r);
    set_job_err(*j, why);
    e->fail(why, sticky(r));
    return FORMHP_SWAP_ECUDA;
#else
    (void) spin_ns;  // the CPU build's copies are done when issued: nothing to spin on
    if (out != nullptr) out[1] = now_ns() - t_call;
    return 1;
#endif
}

int formhp_swap_spin(void* eng, int64_t ticket, int64_t spin_ns, int64_t* out)
{
    const int64_t t0 = now_ns();
    int64_t n = 0;
    int rc = 0;
    Engine* e = (Engine*) eng;
    if (e == nullptr) return FORMHP_SWAP_EARG;
    auto j = e->find(ticket);
    if (!j) return FORMHP_SWAP_ETICKET;
#ifndef FORMHP_SWAP_CPU
    On on(e->device);
#endif
    for (;;) {
        ++n;
        const int st = j->state.load(std::memory_order_acquire);
        if (st >= 2) break;  // failed: formhp_swap_wait handles it (drain, error)
        if (st == 1) {
#ifndef FORMHP_SWAP_CPU
            const cudaError_t q = cudaEventQuery(j->done_ev);
            if (q == cudaSuccess) {
                rc = 1;
                break;
            }
            if (q != cudaErrorNotReady) break;  // formhp_swap_wait's synchronize returns and records the same error
#else
            rc = 1;  // the CPU build's copies are done when issued
            break;
#endif
        }
        if (now_ns() - t0 >= spin_ns) break;
        for (int k = 0; k < 8; ++k) cpu_relax();
    }
    if (out != nullptr) {
        out[0] = n;
        out[1] = now_ns() - t0;
    }
    return rc;
}

int formhp_swap_stream_after(void* eng, int64_t ticket, uint64_t stream)
{
    Engine* e = (Engine*) eng;
    if (e == nullptr) return FORMHP_SWAP_EARG;
    auto j = e->find(ticket);
    if (!j) return FORMHP_SWAP_ETICKET;
    e->wait_issued(*j, 0);
    if (j->state.load(std::memory_order_acquire) == 3) return FORMHP_SWAP_ENOTBEGUN;
    if (j->state.load(std::memory_order_acquire) == 2) {
#ifndef FORMHP_SWAP_CPU
        if (j->done_rec) {  // formhp-pkgh-1028: the caller's re-run (its stream) is ordered after the failed job's copies
            On on(e->device);
            // formhp-rtpartial-1028 (review r_qh4b R1): a failed wait must not leave the re-run unordered -- the
            // host then waits for the partial copies itself, so the caller's stream starts after them either way
            if (cudaStreamWaitEvent((cudaStream_t) stream, j->done_ev, 0) != cudaSuccess) {
                (void) cudaGetLastError();
                if (cudaEventSynchronize(j->done_ev) != cudaSuccess) (void) cudaDeviceSynchronize();
                (void) cudaGetLastError();
            }
        }
#else
        (void) stream;
#endif
        return FORMHP_SWAP_ECUDA;
    }
#ifndef FORMHP_SWAP_CPU
    On on(e->device);
    std::string why;
    if (!ck(cudaStreamWaitEvent((cudaStream_t) stream, j->done_ev, 0), "consumer stream wait", why)) {
        set_job_err(*j, why);
        e->fail(why, sticky(t_ck_code));
        return FORMHP_SWAP_ECUDA;
    }
#else
    (void) stream;
#endif
    return 1;
}

int formhp_swap_release(void* eng, int64_t ticket)
{
    Engine* e = (Engine*) eng;
    if (e == nullptr) return FORMHP_SWAP_EARG;
    std::shared_ptr<Job> j;  // destroyed outside mu (its destructor takes pool_mu)
    {
        std::lock_guard<std::mutex> g(e->mu);
        auto it = e->jobs.find(ticket);
        if (it == e->jobs.end()) return FORMHP_SWAP_ETICKET;
        j = std::move(it->second);
        e->jobs.erase(it);
    }
    return 1;
}

int formhp_swap_error(void* eng, int64_t ticket, char* buf, int len)
{
    Engine* e = (Engine*) eng;
    if (e == nullptr) return FORMHP_SWAP_EARG;
    std::string s;
    if (ticket <= 0) {
        std::lock_guard<std::mutex> g(e->mu);
        s = e->broken_why.empty() ? e->refused_why : e->broken_why;  // formhp-coldstart-1029: a refused move set names itself
    } else {
        auto j = e->find(ticket);
        if (!j) return FORMHP_SWAP_ETICKET;
        std::lock_guard<std::mutex> g(j->err_m);
        s = j->err;
    }
    put_err(buf, len, s);
    return (int) s.size();
}

int formhp_swap_stats(void* eng, int64_t* out, int n)
{
    Engine* e = (Engine*) eng;
    if (e == nullptr || out == nullptr || n < 8) return -1;
    out[0] = e->n_jobs.load();
    out[1] = e->n_ops.load();
    out[2] = e->n_bytes.load();
    out[3] = e->issue_ns.load();
    out[4] = e->failures.load();
    out[5] = (int64_t) e->lanes.size();
    out[6] = e->broken.load() ? 1 : 0;
    out[7] = e->n_inline.load();
    if (n >= 9) out[8] = e->job_failures.load();
    if (n >= 11) {
        out[9] = e->n_gated.load();
        out[10] = e->n_seams.load();
        return 11;
    }
    return n >= 9 ? 9 : 8;
}

int formhp_swap_inject_fail(void* eng, int n, int permanent)
{
    Engine* e = (Engine*) eng;
    if (e == nullptr || n < 0) return FORMHP_SWAP_EARG;
    e->inject_perm.store(permanent ? 1 : 0);
    e->inject_left.store(n);
    return 1;
}

void formhp_swap_close(void* eng)
{
    if (eng != nullptr) close_engine((Engine*) eng);
}

/// formhp-coldstart-1029 stage 2b: the moves form through the job path -- per-field runs (consecutive slots on both sides), a misaligned field
/// (SMALL), the F32_FINITE rule, ce_min splitting large / small, the fence, a landed word, the link order, the job's numbers. h / d as in the
/// selftest: d[0, B) holds the pattern (i * 7 + 3), d[3B, 3B + 16) the merge sources, d[9B, 9B + 16) the merge targets {1, 2, 3, 4}.
static int selftest_moves(Engine* e, uint8_t* h, uint8_t* d, int64_t B, std::string& why)
{
    const uint64_t H = (uint64_t) h, D = (uint64_t) d;
    const FormhpSwapField fields[] = {
        {D, D + 6 * B, 256, 256, 256, 16, 16, 0, FORMHP_SWAP_FIELD_COPY, },
        {D + 1, D + 8 * B, 6, 6, 6, 16, 16, 0, FORMHP_SWAP_FIELD_COPY, },
        {D + 3 * B, D + 9 * B, 4, 4, 4, 4, 4, 1, FORMHP_SWAP_FIELD_F32_FINITE, },
    };
    const FormhpSwapMove moves[] = {{0, 2, 5, 0}, {0, 7, 0, 0}, {0, 3, 6, 0}, {1, 0, 0, 0}, {1, 1, 1, 0}, {1, 2, 2, 0}, {1, 3, 3, 0}};
    const FormhpSwapFlag flags[] = {{D + 10 * B + 64, 0x5EED0001u, 0}};
    FormhpSwapMoveSet set;
    std::memset(&set, 0, sizeof set);
    set.fields = fields;
    set.n_fields = 3;
    set.moves = moves;
    set.n_moves = 7;
    set.flags = flags;
    set.n_flags = 1;
    set.fence_dst = D + 10 * B;
    set.fence_src = D;
    set.ce_min = 300;
    set.link = 1;
    int64_t t = 0;
    int r = formhp_swap_submit_moves(e, &set, 0, 0, &t);
    if (r != 1) {
        why = "formhp swap engine selftest: the moves job was refused (" + std::to_string(r) + "): " + e->refused_why;
        return 0;
    }
    int64_t info[kInfoN];
    r = formhp_swap_wait(e, t, 0);
    const int ni = r == 1 ? formhp_swap_job_info(e, t, info, kInfoN) : 0;
    formhp_swap_release(e, t);
    const FormhpSwapOp back[] = {{H + 6 * B, D + 6 * B, 5 * B, 1, 0, 0, FORMHP_SWAP_COPY, 0}};
    if (r == 1) r = formhp_swap_submit(e, back, 1, 0, 0, &t);
    if (r == 1) {
        r = formhp_swap_wait(e, t, 0);
        formhp_swap_release(e, t);
    }
    if (r != 1 || ni != kInfoN) {
        why = "formhp swap engine selftest: the moves job failed (" + std::to_string(r) + ")";
        return 0;
    }
    auto pat = [](int64_t i) { return (uint8_t) (i * 7 + 3); };
    for (int64_t c = 0; c < 512; ++c)
        if (h[6 * B + 5 * 256 + c] != pat(2 * 256 + c)) {
            why = "formhp swap engine selftest: moves field A slots 5..6 differ at byte " + std::to_string(c);
            return 0;
        }
    for (int64_t c = 0; c < 256; ++c)
        if (h[6 * B + c] != pat(7 * 256 + c)) {
            why = "formhp swap engine selftest: moves field A slot 0 differs at byte " + std::to_string(c);
            return 0;
        }
    for (int64_t c = 0; c < 12; ++c)
        if (h[8 * B + 30 + c] != pat(1 + 12 + c) || (c < 6 && h[8 * B + c] != pat(1 + 42 + c))) {
            why = "formhp swap engine selftest: moves field B (misaligned, SMALL) differs at byte " + std::to_string(c);
            return 0;
        }
    float got[4];
    std::memcpy(got, h + 9 * B, 16);
    const float want[4] = {10.5f, 2.0f, 3.0f, -0.25f};
    uint32_t fence = 0, flag = 0;
    std::memcpy(&fence, h + 10 * B, 4);
    std::memcpy(&flag, h + 10 * B + 64, 4);
    uint32_t pat0;
    std::memcpy(&pat0, h, 4);  // the pattern's first word (h[0, B) is the source pattern on the host too)
    if (std::memcmp(got, want, 16) != 0 || fence != pat0 || flag != 0x5EED0001u) {
        why = "formhp swap engine selftest: moves F32_FINITE words / fence / landed word wrong";
        return 0;
    }
    // [state, bytes, ops, ce, sm_large, small, small_launches, runs, merged, device_ns, build_ns, fence, flags]
    const int64_t bytes_want = 768 + 18 + 16;
    if (info[0] != 1 || info[1] != bytes_want || info[7] != 4 || info[8] != 2 || info[3] != 2 || info[4] != 0 || info[5] != 8 ||
        info[9] < 0 || info[11] != 1 || info[12] != 1) {
        why = "formhp swap engine selftest: the moves job's numbers are wrong (state " + std::to_string(info[0]) + " bytes " +
              std::to_string(info[1]) + " ce " + std::to_string(info[3]) + " small " + std::to_string(info[5]) + " runs " +
              std::to_string(info[7]) + " merged " + std::to_string(info[8]) + " device_ns " + std::to_string(info[9]) + ")";
        return 0;
    }
    // a destination named twice is refused and named
    const FormhpSwapMove twice[] = {{0, 2, 5, 0}, {0, 3, 5, 0}};
    set.moves = twice;
    set.n_moves = 2;
    set.n_flags = 0;
    if (formhp_swap_submit_moves(e, &set, 0, 0, &t) != FORMHP_SWAP_EARG || e->refused_why.find("named twice") == std::string::npos) {
        why = "formhp swap engine selftest: a destination named twice was not refused";
        return 0;
    }
    return 1;
}

int formhp_swap_selftest(void* eng, char* err, int errlen)
{
    Engine* e = (Engine*) eng;
    if (e == nullptr) {
        put_err(err, errlen, "formhp swap engine selftest: no engine");
        return 0;
    }
    constexpr int64_t B = 4096;
    uint8_t* h = nullptr;  // [0,B) source pattern, [B,2B) readback rows, [2B,2B+16) readback merge words, [3B..) merge inputs
    uint8_t* d = nullptr;  // [0,B) H2D landing, [B,2B) 2-D copy target, [2B,2B+16) merge targets, [3B,3B+16) merge sources
    std::string why;
#ifndef FORMHP_SWAP_CPU
    On on(e->device);
    if (!ck(cudaHostAlloc((void**) &h, (size_t) (12 * B), cudaHostAllocPortable), "selftest host buffer", why) ||
        !ck(cudaMalloc((void**) &d, (size_t) (12 * B)), "selftest device buffer", why)) {
        if (h != nullptr) cudaFreeHost(h);
        put_err(err, errlen, why);
        return 0;
    }
    const int32_t zero_kind = FORMHP_SWAP_ZERO_DEV;
#else
    h = (uint8_t*) std::malloc((size_t) (12 * B));
    d = (uint8_t*) std::malloc((size_t) (12 * B));
    if (h == nullptr || d == nullptr) {
        std::free(h);
        std::free(d);
        put_err(err, errlen, "formhp swap engine selftest: malloc failed");
        return 0;
    }
    const int32_t zero_kind = FORMHP_SWAP_ZERO_HOST;
#endif
    std::memset(h, 0xA5, (size_t) (12 * B));
    for (int64_t i = 0; i < B; ++i) h[i] = (uint8_t) (i * 7 + 3);
    // merge: targets start as {1, 2, 3, 4}; sources {10.5, NaN, inf, -0.25} -> {10.5, 2, 3, -0.25}
    const float init[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    const uint32_t nan_bits = 0x7fc00001u, inf_bits = 0x7f800000u;
    float srcv[4] = {10.5f, 0.0f, 0.0f, -0.25f};
    std::memcpy(&srcv[1], &nan_bits, 4);
    std::memcpy(&srcv[2], &inf_bits, 4);
    std::memcpy(h + 3 * B, init, 16);
    std::memcpy(h + 3 * B + 16, srcv, 16);
    const uint64_t H = (uint64_t) h, D = (uint64_t) d;
    // rows: 8 rows of 256 B at pitch 512 out of the landing -> the 2-D target, then its bytes [256, 512) of every row zeroed
    const FormhpSwapOp plan[] = {
        {D, H, B, 1, 0, 0, FORMHP_SWAP_COPY, 0},
        {D + 2 * B, H + 3 * B, 16, 1, 0, 0, FORMHP_SWAP_COPY, 0},
        {D + 3 * B, H + 3 * B + 16, 16, 1, 0, 0, FORMHP_SWAP_COPY, 0},
        {D + B, D, 512, 8, 512, 512, FORMHP_SWAP_COPY, 0},
        {D + B + 256, 0, 256, 8, 512, 0, zero_kind, 0},
        {D + 2 * B + 0, D + 3 * B + 0, 4, 1, 0, 0, FORMHP_SWAP_MERGE_F32, 0},
        {D + 2 * B + 4, D + 3 * B + 4, 4, 1, 0, 0, FORMHP_SWAP_MERGE_F32, 0},
        {D + 2 * B + 8, D + 3 * B + 8, 4, 1, 0, 0, FORMHP_SWAP_MERGE_F32, 0},
        {D + 2 * B + 12, D + 3 * B + 12, 4, 1, 0, 0, FORMHP_SWAP_MERGE_F32, 0},
        {H + B, D + B, 8 * 512, 1, 0, 0, FORMHP_SWAP_COPY, 0},
        {H + 2 * B, D + 2 * B, 16, 1, 0, 0, FORMHP_SWAP_COPY, 0},
        // formhp-coldstart-1029: the SM copy kernel (device -> device, aligned) and a misaligned COPY_SM that the engine issues as a copy-engine call
        {D + 4 * B, D, B, 1, 0, 0, FORMHP_SWAP_COPY_SM, 0},
        {D + 5 * B + 1, D, B - 1, 1, 0, 0, FORMHP_SWAP_COPY_SM, 0},
        {H + 4 * B, D + 4 * B, B, 1, 0, 0, FORMHP_SWAP_COPY, 0},
        {H + 5 * B + 1, D + 5 * B + 1, B - 1, 1, 0, 0, FORMHP_SWAP_COPY, 0},
        // formhp-coldstart-1029 stage 2b: a misaligned SMALL copy, a STORE_U32 landed word, the F32 targets of the moves test below
        {D + 11 * B + 3, D + 1, 1000, 1, 0, 0, FORMHP_SWAP_SMALL, 0},
        {D + 11 * B + 2048, 0xC0FFEE01u, 4, 1, 0, 0, FORMHP_SWAP_STORE_U32, 0},
        {H + 11 * B, D + 11 * B, B, 1, 0, 0, FORMHP_SWAP_COPY, 0},
        {D + 9 * B, H + 3 * B, 16, 1, 0, 0, FORMHP_SWAP_COPY, 0},
    };
    int64_t t = 0;
    int r = formhp_swap_submit(e, plan, (int64_t) (sizeof(plan) / sizeof(plan[0])), 0, 0, &t);
    if (r == 1) {
        r = formhp_swap_wait(e, t, 0);
        if (r != 1) {
            char buf[512];
            formhp_swap_error(e, t, buf, (int) sizeof buf);
            why = std::string("formhp swap engine selftest: the job failed: ") + buf;
        }
        formhp_swap_release(e, t);
    } else {
        why = "formhp swap engine selftest: submit refused (" + std::to_string(r) + ")";
    }
    int ok = r == 1 ? 1 : 0;
    if (ok) {
        for (int64_t row = 0; row < 8 && ok; ++row)
            for (int64_t c = 0; c < 512 && ok; ++c) {
                const uint8_t want = c < 256 ? (uint8_t) ((row * 512 + c) * 7 + 3) : 0;
                if (h[B + row * 512 + c] != want) {
                    ok = 0;
                    why = "formhp swap engine selftest: copy / 2-D copy / zero bytes differ at row " + std::to_string(row) + " col " +
                          std::to_string(c);
                }
            }
        for (int64_t c = 0; c < B && ok; ++c) {
            const uint8_t want = (uint8_t) (c * 7 + 3);
            if (h[4 * B + c] != want || (c < B - 1 && h[5 * B + 1 + c] != want)) {
                ok = 0;
                why = "formhp swap engine selftest: the SM copy kernel (COPY_SM) or its misaligned fallback differs at byte " + std::to_string(c);
            }
        }
        float got[4];
        std::memcpy(got, h + 2 * B, 16);
        const float want[4] = {10.5f, 2.0f, 3.0f, -0.25f};
        if (ok && std::memcmp(got, want, 16) != 0) {
            ok = 0;
            why = "formhp swap engine selftest: the exact-scale merge (finite replaces, NaN/inf keeps) is wrong";
        }
        for (int64_t c = 0; c < 1000 && ok; ++c)
            if (h[11 * B + 3 + c] != (uint8_t) ((c + 1) * 7 + 3)) {
                ok = 0;
                why = "formhp swap engine selftest: the misaligned SMALL copy differs at byte " + std::to_string(c);
            }
        uint32_t word = 0;
        std::memcpy(&word, h + 11 * B + 2048, 4);
        if (ok && word != 0xC0FFEE01u) {
            ok = 0;
            why = "formhp swap engine selftest: the STORE_U32 landed word is wrong";
        }
    }
    if (ok) ok = selftest_moves(e, h, d, B, why);
#ifndef FORMHP_SWAP_CPU
    cudaFree(d);
    cudaFreeHost(h);
#else
    std::free(d);
    std::free(h);
#endif
    if (!ok) put_err(err, errlen, why);
    return ok;
}

int formhp_swap_landed_selftest(void* eng, char* err, int errlen)
{
    // formhp-coldstart-1029 stage 2b: producer (a moves job: a large copy-engine run, a misaligned small run, then the landed word) ->
    // consumer (the landed-wait kernel on its own stream, then a copy of the payload on that stream). The copy must see the payload.
    Engine* e = (Engine*) eng;
    if (e == nullptr) {
        put_err(err, errlen, "formhp swap landed selftest: no engine");
        return 0;
    }
    constexpr int64_t N = 65536, T = 6, B = N + 64;  // [0, N) large run, [N + 16, N + 22) the small run's target
    std::string why;
    uint8_t* h = nullptr;
    uint8_t *src = nullptr, *dst = nullptr, *chk = nullptr;
    uint32_t* words = nullptr;  // [0] the landed word, [1] the consumer's timeout status
#ifndef FORMHP_SWAP_CPU
    On on(e->device);
    cudaStream_t cs = nullptr;
    bool okc = ck(cudaHostAlloc((void**) &h, (size_t) (2 * B), cudaHostAllocPortable), "landed selftest host buffer", why) &&
               ck(cudaMalloc((void**) &src, (size_t) B), "landed selftest src", why) && ck(cudaMalloc((void**) &dst, (size_t) B), "landed selftest dst", why) &&
               ck(cudaMalloc((void**) &chk, (size_t) B), "landed selftest check", why) && ck(cudaMalloc((void**) &words, 8), "landed selftest words", why) &&
               ck(cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking), "landed selftest stream", why);
    if (okc) {
        for (int64_t i = 0; i < B; ++i) h[i] = (uint8_t) (i * 13 + 5);
        okc = ck(cudaMemcpy(src, h, (size_t) B, cudaMemcpyHostToDevice), "landed selftest fill", why) &&
              ck(cudaMemset(dst, 0, (size_t) B), "landed selftest zero", why) && ck(cudaMemset(chk, 0, (size_t) B), "landed selftest zero", why) &&
              ck(cudaMemset(words, 0, 8), "landed selftest zero", why) &&
              ck(cudaStreamSynchronize(0), "landed selftest sync", why);  // Q1 SOLL-3: the legacy stream of the setup, not the device
    }
    if (okc && formhp_swap_landed_wait_launch((uint64_t) cs, (uint64_t) words, 7u, 2000000000ll, (uint64_t) (words + 1)) != 1) {
        okc = false;
        why = "formhp swap landed selftest: the wait kernel did not launch";
    }
    if (okc) okc = ck(cudaMemcpyAsync(chk, dst, (size_t) B, cudaMemcpyDeviceToDevice, cs), "landed selftest consumer copy", why);
#else
    h = (uint8_t*) std::malloc((size_t) (2 * B));
    src = (uint8_t*) std::calloc((size_t) B, 1);
    dst = (uint8_t*) std::calloc((size_t) B, 1);
    words = (uint32_t*) std::calloc(2, 4);
    bool okc = h != nullptr && src != nullptr && dst != nullptr && words != nullptr;
    if (!okc) why = "formhp swap landed selftest: malloc failed";
    if (okc)
        for (int64_t i = 0; i < B; ++i) src[i] = h[i] = (uint8_t) (i * 13 + 5);
#endif
    if (okc) {
        const FormhpSwapField fields[] = {
            {(uint64_t) src, (uint64_t) dst, N, N, N, 1, 1, 0, FORMHP_SWAP_FIELD_COPY, },
            {(uint64_t) (src + N), (uint64_t) (dst + N + 16), T, T, T, 1, 1, 0, FORMHP_SWAP_FIELD_COPY, },
        };
        const FormhpSwapMove moves[] = {{0, 0, 0, 0}};
        const FormhpSwapFlag flags[] = {{(uint64_t) words, 7u, 0}};
        FormhpSwapMoveSet set;
        std::memset(&set, 0, sizeof set);
        set.fields = fields;
        set.n_fields = 2;
        set.moves = moves;
        set.n_moves = 1;
        set.flags = flags;
        set.n_flags = 1;
        set.ce_min = 16384;
        int64_t t = 0;
        int r = formhp_swap_submit_moves(e, &set, 0, 0, &t);
        if (r == 1) {
            r = formhp_swap_wait(e, t, 0);
            formhp_swap_release(e, t);
        }
        if (r != 1) {
            okc = false;
            why = "formhp swap landed selftest: the producer job failed (" + std::to_string(r) + ")";
        }
    }
    int ok = 0;
#ifndef FORMHP_SWAP_CPU
    if (okc) okc = ck(cudaStreamSynchronize(cs), "landed selftest consumer", why);
    if (okc) okc = ck(cudaMemcpy(h + B, chk, (size_t) B, cudaMemcpyDeviceToHost), "landed selftest read back", why);
    uint32_t w[2] = {0, 0};
    if (okc) okc = ck(cudaMemcpy(w, words, 8, cudaMemcpyDeviceToHost), "landed selftest words", why);
    const uint8_t* got = h + B;
#else
    uint32_t w[2] = {okc ? __atomic_load_n(words, __ATOMIC_ACQUIRE) : 0u, 0u};
    const uint8_t* got = dst;
#endif
    if (okc) {
        ok = 1;
        if (w[1] != 0u || w[0] != 7u) {
            ok = 0;
            why = "formhp swap landed selftest: the consumer timed out / the landed word is " + std::to_string(w[0]);
        }
        for (int64_t i = 0; i < N && ok; ++i)
            if (got[i] != h[i]) {
                ok = 0;
                why = "formhp swap landed selftest: the consumer saw a stale payload at byte " + std::to_string(i);
            }
        for (int64_t i = 0; i < T && ok; ++i)
            if (got[N + 16 + i] != h[N + i]) {
                ok = 0;
                why = "formhp swap landed selftest: the small run is stale at byte " + std::to_string(i);
            }
    }
#ifndef FORMHP_SWAP_CPU
    if (cs != nullptr) cudaStreamDestroy(cs);
    cudaFree(src);
    cudaFree(dst);
    cudaFree(chk);
    cudaFree(words);
    if (h != nullptr) cudaFreeHost(h);
    (void) cudaGetLastError();
#else
    std::free(h);
    std::free(src);
    std::free(dst);
    std::free(words);
    (void) chk;
#endif
    if (!ok) put_err(err, errlen, why);
    return ok;
}

}  // extern "C"
