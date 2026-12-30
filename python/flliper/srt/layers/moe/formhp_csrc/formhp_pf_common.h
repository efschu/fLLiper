// SPDX-License-Identifier: Apache-2.0
// formhp-pfcpp-1026: the prefill MoE window's per-layer control in C++ (Basalt's prefill is eager C++: reference
// Basalt @31aacda2, src/prefill/prefill.cpp, MIT -- its window builds the grouping tables of a layer in ONE pass and
// never reads a flag through the compute stream). Shared by the CUDA build (formhp_pf.cu) and the CPU build (formhp_pf_sim.cpp).
//
// The C ABI (ctypes, layers/moe/formhp_pfcpp.py mirrors the structs and checks them through formhp_pf_abi):
//   formhp_pf_classify  ONE call per MoE layer (host) / per request chunk (peer): the router ids of a window -> the wire ids/weights,
//                       the two tiers' slot/weight inputs and, on the host, the layer's range verdict, unique cold count and routed
//                       counts -- exactly the tensor op chain of FormhpHostRuntime._classify_device + tier_inputs (+ the bincount),
//                       without its device->host read (the CUDA bincount read max() per layer: one sync per MoE window).
//   formhp_pf_wait_u32  spin on one flag word until it is not older than ``want`` (serial arithmetic) or a time budget ends; a word in
//                       HOST memory is an acquire load, a word in DEVICE memory (a peer's BAR1 landing window) is a 4-byte copy on a
//                       private non-blocking stream -- the Python spin's ``.item()`` ran on the COMPUTE stream and waited for every
//                       kernel queued there on each poll.
//   formhp_pf_wait_any_u32  formhp-pfcollect-1107: wait for the FIRST of up to 8 host-memory flag words (the prefill collect in ready order).
//   formhp_pf_read      a small read of the landing window (the request header) the same way.
//   formhp_pf_read_try  formhp-pdconcfix-1030: formhp_pf_read with a time budget -- FORMHP_PF_EBUSY when the copy did not land in it
//                       (the copy stays in flight on the calling thread's read stream; the next read of that thread lands it first).
//                       Device reads run on ONE stream + pinned buffer PER CALLING THREAD (no process-wide lock across a device wait).
//   formhp_pf_warm      formhp-pfwarm-1030: every kernel of the library loaded (cudaFuncGetAttributes) and launched once, synchronized,
//                       plus the put ring of the device -- called at load, BEFORE any armed spin exists. A first launch inside a window
//                       is a lazy module load (CUDA_MODULE_LOADING=LAZY, the default since CUDA 12.2) that may wait for the context to
//                       drain; behind a peer's idle armed spin that is a deadlock (formb211 1030_225003, TP1/TP2 py-spy: lane P in
//                       cuLaunchKernel of fhpf_classify_kernel, lane D's main thread in pthread_rwlock_rdlock of cuMemcpyDtoHAsync).
//                       out[0] kernels in the table, [1] loaded, [2] launched + synchronized, [3] put ring ready, [4] cuda error,
//                       [5] elapsed ns. The CPU build has no kernels (all zero, FORMHP_PF_OK).
#ifndef FORMHP_PF_COMMON_H
#define FORMHP_PF_COMMON_H

#include <stddef.h>
#include <stdint.h>

#if defined(__CUDACC__)
#define FHPF_HD __host__ __device__ __forceinline__
#else
#define FHPF_HD inline
#endif

#define FORMHP_PF_ABI_VERSION 7u  // 7: FormhpPfClassify.bound / .over (the read guard in the same kernel); 6: formhp_pf_warm (formhp-pfwarm-1030); 5: formhp_pf_read_try + FORMHP_PF_EBUSY
#define FORMHP_PF_WARM_WORDS 6

// tier codes (formhp_placement / formhp_tier_map)
#define FORMHP_PF_TIER_HOST 0
#define FORMHP_PF_TIER_CPU 3

// ids_kind / w_kind
#define FORMHP_PF_IDS_I32 0
#define FORMHP_PF_IDS_I64 1
#define FORMHP_PF_W_F32 0
#define FORMHP_PF_W_BF16 1

// classify flags
#define FORMHP_PF_ZERO_STATS 1   // zero the stats block first
#define FORMHP_PF_COUNTS 2       // routed counts (bincount of the clamped ids) into stats[2 .. 2+E)
#define FORMHP_PF_COLD_UNIQUE 4  // unique cold count into stats[1] (hits flags in stats[2+E .. 2+2E))

// return codes
#define FORMHP_PF_OK 0
#define FORMHP_PF_EARG 1001      // a null pointer / bad kind / n < 0 / E <= 0
#define FORMHP_PF_ENOCUDA 1002   // a device-memory request in the CPU build
#define FORMHP_PF_ECUDA 1003     // a CUDA call failed (the CUDA error code is in the out struct / the high word)
#define FORMHP_PF_EBUSY 1004     // formhp_pf_read_try: the device read did not land within its budget (retry; nothing is wrong)

typedef struct FormhpPfClassify {
    const void* ids;         // [n] router ids, int32 or int64 (ids_kind)
    const void* w;           // [n] router weights, fp32 or bf16 (w_kind)
    const uint8_t* tier_of;  // [E] the layer's row of ExpertTierMap.tier_of
    const int16_t* slot_of;  // [E] the layer's row of slot_of
    const int32_t* cpu_row;  // [E] the layer's row of cpu_row
    int32_t* ids32;          // [n] wire ids (ids.to(int32)) or null
    float* w32;              // [n] wire weights (weights.to(float32)) or null
    int32_t* slots_a;        // [n] tier A: local slot (int16 -> int32) where the lookup is tier A, else -1
    float* w_a;              // [n] tier A weight, else +0.0
    int32_t* slots_b;        // [n] tier B (the CPU tier: its cpu row) or null
    float* w_b;              // [n]
    int64_t* stats;          // [0] out-of-range ids, [1] unique cold experts, [2..2+E) counts, [2+E..2+2E) hit flags; or null
    int64_t n;
    int32_t E;
    int32_t ids_kind;
    int32_t w_kind;
    int32_t tier_a;
    int32_t tier_b;
    int32_t flags;
    const int32_t* bound;    // FORMHP-MAP-READGUARD: [1] the rows of tier A's arena with memory behind them; a lookup at a slot from there on is a miss (slot -1, weight 0). null = no guard
    int64_t* over;           // [1] such lookups are ADDED here (never null with bound)
} FormhpPfClassify;

typedef struct FormhpPfWait {
    const void* addr;        // the flag word: host pointer (device == 0) or device pointer (device == 1)
    int64_t want;            // the expected use counter AS PYTHON HAS IT (may be -1: ``use - 1`` of use 0, compared unreduced)
    int64_t budget_ns;       // return after this long when not ready (the caller checks deadline + liveness between calls)
    int32_t device;          // 0 host memory, 1 device memory (CUDA build only)
    int32_t cuda_device;     // the CUDA device of a device word (-1: the calling thread's current device)
    const void* hdr_addr;    // formhp-pfglue-1028: non-null = once the flag is in, read hdr_words u32 from here (same memory kind)
    int32_t hdr_words;       // 1..4 (the slot header); the read comes after the flag (the writer put payload -> fence -> flag)
    int32_t pad_;
} FormhpPfWait;

typedef struct FormhpPfWaitOut {
    uint32_t value;          // the last word read
    int32_t ready;           // 1 = not older than want
    int64_t polls;
    int64_t stale;           // polls that saw an OLDER word (Python: stats["stale"])
    int64_t cuda_error;
    uint32_t hdr[4];         // formhp-pfglue-1028: the header words read after the flag (when hdr_addr and ready)
    int64_t end_ns;          // formhp-pfgil-1028: CLOCK_MONOTONIC (steady_clock) when the wait ended -- Python's monotonic_ns after the
                             // return minus this is the time the thread waited for the GIL back (FORMHP-PFPY gil_ms)
} FormhpPfWaitOut;

typedef struct FormhpPfRead {
    const void* src;         // host or device pointer
    void* dst;               // host memory
    int64_t nbytes;
    int32_t device;          // 0 host memory, 1 device memory
    int32_t cuda_device;
} FormhpPfRead;

// ----- formhp-pfcpp-1026 etappe 4: the exchange's put / flag sequences in one call -------------------------------------------------------
// formhp_pf_put:  the request put of the host over BAR1 (or any put whose destination is a device-visible address), in the order the
//                 Python path issues it on ONE stream: [header -> local device ring word -> dst] [part i -> dst + 16 + sum(previous)]
//                 [fence: 4-byte read of fence_src into fence_dst] [flag value -> local device ring word -> flag_dst]. The header and the
//                 flag travel through LOCAL device memory exactly like the Python path (a pinned host source straight into a host-mapped
//                 destination would be a host->host copy: fully synchronous with respect to the host, CUDA "API synchronization behavior").
// formhp_pf_stream_flag: a 32-bit flag in (mapped, registered) HOST memory written IN STREAM ORDER without blocking the thread: the
//                 driver's stream write (cuStreamWriteValue32, default flags = a memory fence scoped to the stream before the write), else a
//                 host function enqueued on the stream (runs after everything before it completed). The Python path's cudaMemcpyAsync of a
//                 pinned word into the host window is host->host: it blocked the issuing thread until the stream (the partial's D2H, which
//                 waits for the compute stream) had drained -- formb51: send_flag 80-230 ms per prefill round on each peer.
#define FORMHP_PF_MAX_PARTS 4
#define FORMHP_PF_FLAG_AUTO 0
#define FORMHP_PF_FLAG_MEMOP 1
#define FORMHP_PF_FLAG_HOSTFUNC 2

typedef struct FormhpPfPut {
    void* stream;
    void* dst;                                 // the slot (header first); null = no payload
    const void* src[FORMHP_PF_MAX_PARTS];      // local device sources, copied back to back after the header
    int64_t nbytes[FORMHP_PF_MAX_PARTS];
    const void* fence_src;                     // non-null: the read-back fence (fence_src -> fence_dst, 4 bytes) after the payload
    void* fence_dst;
    void* flag_dst;                            // non-null: the flag word (after the fence)
    uint32_t header[4];
    uint32_t flag_value;
    int32_t n_parts;
    int32_t has_header;
    int32_t cuda_device;
    int32_t pad_;
} FormhpPfPut;

typedef struct FormhpPfFlag {
    void* stream;
    void* host_ptr;                            // the flag word in registered (mapped) host memory
    uint32_t value;
    int32_t mode;                              // FORMHP_PF_FLAG_*
    int32_t cuda_device;
    int32_t used;                              // out: the mode that ran
    int64_t cuda_error;                        // out
} FormhpPfFlag;

// ----- serial arithmetic, exactly formhp_exchange.seq_not_older / seq_is_stale with Python's unreduced ``b`` -----
#define FORMHP_PF_SEQ_MOD 4294967296LL
#define FORMHP_PF_SEQ_HALF 2147483648LL

FHPF_HD int64_t fhpf_pymod(int64_t x)
{
    int64_t r = x % FORMHP_PF_SEQ_MOD;
    return r < 0 ? r + FORMHP_PF_SEQ_MOD : r;
}

// seq_not_older(a, b): (a - b) % M < HALF
FHPF_HD int fhpf_not_older(uint32_t a, int64_t b) { return fhpf_pymod((int64_t) a - b) < FORMHP_PF_SEQ_HALF; }

// seq_is_stale(a, b): a != b and (b - a) % M <= HALF
FHPF_HD int fhpf_is_stale(uint32_t a, int64_t b) { return ((int64_t) a != b) && fhpf_pymod(b - (int64_t) a) <= FORMHP_PF_SEQ_HALF; }

// ----- one lookup of the classify: the wire id, the range verdict, the clamped id and its tier ------------------------------------------
typedef struct FhpfLookup {
    int32_t id32;   // ids.to(int32)
    int32_t safe;   // clamp(id32, 0, E - 1)
    int32_t bad;    // id32 outside 0..E-1
    int32_t tier;
    float wf;       // weights.to(float32)
} FhpfLookup;

FHPF_HD float fhpf_bf16_to_f32(uint16_t b)
{
    uint32_t u = ((uint32_t) b) << 16;
    float f;
#if defined(__CUDA_ARCH__)
    f = __uint_as_float(u);
#else
    __builtin_memcpy(&f, &u, 4);
#endif
    return f;
}

FHPF_HD FhpfLookup fhpf_lookup(const FormhpPfClassify& a, int64_t i)
{
    FhpfLookup o;
    if (a.ids_kind == FORMHP_PF_IDS_I64) {
        // torch .to(int32) of an int64: the low 32 bits (two's complement)
        o.id32 = (int32_t) (uint32_t) (uint64_t) ((const int64_t*) a.ids)[i];
    } else {
        o.id32 = ((const int32_t*) a.ids)[i];
    }
    o.bad = (o.id32 < 0 || o.id32 >= a.E) ? 1 : 0;
    o.safe = o.id32 < 0 ? 0 : (o.id32 > a.E - 1 ? a.E - 1 : o.id32);
    o.tier = (int32_t) a.tier_of[o.safe];
    o.wf = a.w_kind == FORMHP_PF_W_BF16 ? fhpf_bf16_to_f32(((const uint16_t*) a.w)[i]) : ((const float*) a.w)[i];
    return o;
}

// the per-lookup stores (no atomics): wire + the two tiers' inputs, as torch.where(mask, src, -1 / 0.0) writes them. Returns 1 for a lookup the read guard turned away (the caller counts it).
FHPF_HD int fhpf_store(const FormhpPfClassify& a, int64_t i, const FhpfLookup& o)
{
    if (a.ids32) a.ids32[i] = o.id32;
    if (a.w32) a.w32[i] = o.wf;
    // tier A: GPU tiers address their arena by local_slot (int16 in the table, .to(int16) then .to(int32)); the CPU tier by cpu_row
    const int a_cpu = a.tier_a == FORMHP_PF_TIER_CPU;
    const int32_t at = a_cpu ? a.cpu_row[o.safe] : (int32_t) a.slot_of[o.safe];
    const int over = o.tier == a.tier_a && a.bound && at >= *a.bound;
    if (o.tier == a.tier_a && !over) {
        a.slots_a[i] = at;
        a.w_a[i] = o.wf;
    } else {
        a.slots_a[i] = -1;
        a.w_a[i] = 0.0f;
    }
    if (a.slots_b) {
        const int b_cpu = a.tier_b == FORMHP_PF_TIER_CPU;
        if (o.tier == a.tier_b) {
            a.slots_b[i] = b_cpu ? a.cpu_row[o.safe] : (int32_t) a.slot_of[o.safe];
            a.w_b[i] = o.wf;
        } else {
            a.slots_b[i] = -1;
            a.w_b[i] = 0.0f;
        }
    }
    return over;
}

FHPF_HD int fhpf_args_ok(const FormhpPfClassify& a)
{
    if (!a.ids || !a.w || !a.tier_of || !a.slot_of || !a.cpu_row || !a.slots_a || !a.w_a) return 0;
    if ((a.slots_b && !a.w_b) || (a.bound && !a.over)) return 0;
    if (a.n < 0 || a.E <= 0) return 0;
    if (a.ids_kind != FORMHP_PF_IDS_I32 && a.ids_kind != FORMHP_PF_IDS_I64) return 0;
    if (a.w_kind != FORMHP_PF_W_F32 && a.w_kind != FORMHP_PF_W_BF16) return 0;
    if ((a.flags & (FORMHP_PF_COUNTS | FORMHP_PF_COLD_UNIQUE | FORMHP_PF_ZERO_STATS)) && !a.stats) return 0;
    return 1;
}

FHPF_HD int64_t fhpf_stats_words(const FormhpPfClassify& a) { return 2 + 2 * (int64_t) a.E; }

// ----- formhp-pfcollect-1107: wait for the FIRST of several flag words (the prefill collect in ready order) -------------------------------
// formhp_pf_wait_any_u32: the host's prefill collect waits for ONE chunk's partial of every open seat. Waiting seat by seat (seat order)
// spun on seat 0 while seats 1..3 were long in (230v7e: coll_spin 612 / 64 / 286 / 285 ms of a pass, the sum of the seats' spins, and the
// 3080s' slots stayed unconsumed until the serial loop reached them). This call polls every OPEN seat's flag word (open_mask bit i = word
// i) in HOST memory (the host-staged landing window) until at least one is not older than its want (serial arithmetic) or the budget
// ends, then returns ALL the words ready at that moment as ready_mask, with each ready word's header (hdr_addr[i] != null: hdr_words u32
// read after the flag, as formhp_pf_wait_u32 does -- the writer put payload -> fence -> flag). One call, GIL released by ctypes. A device
// word is read in DEVICE mode (``block_addr``; the CUDA build): ONE 4*block_words-byte device->host copy per scan covers every seat's flag (the
// arrive flags of one slot lie in one block: 4*depth + 4*(seat*depth + slot)), then the headers of the ready words by one small copy each, on the
// calling thread's private read stream (``dev_read``, off the compute stream), the same cudaErrorNotReady handling as formhp_pf_wait_u32 (a flag in
// whose header read did not land returns ready_mask 0 with FORMHP_PF_OK: the next call reads both). The CPU build refuses device mode
// (FORMHP_PF_ENOCUDA). Contract: ready_mask == 0 with FORMHP_PF_OK = the budget ended (or a header copy that did not land yet).
#define FORMHP_PF_MAX_ANY 8
typedef struct FormhpPfWaitAny {
    const void* addr[FORMHP_PF_MAX_ANY];      // HOST mode: the flag words (host pointers)
    const void* hdr_addr[FORMHP_PF_MAX_ANY];  // non-null = read hdr_words u32 from here once word i is ready (host or device pointer, as the mode)
    int64_t want[FORMHP_PF_MAX_ANY];          // as FormhpPfWait.want
    int64_t budget_ns;
    const void* block_addr;                   // DEVICE mode (non-null; CUDA build only): the first byte of ONE contiguous block of flag words in device memory
    int32_t n;                                // words in use, 1..FORMHP_PF_MAX_ANY
    int32_t open_mask;                        // bit i: word i is still to be waited for
    int32_t hdr_words;                        // 1..4 (shared by all words)
    int32_t cuda_device;                      // DEVICE mode: the CUDA device of the block (-1: the calling thread's current device)
    int32_t word_idx[FORMHP_PF_MAX_ANY];      // DEVICE mode: word i is u32 number word_idx[i] of the block
    int32_t block_words;                      // DEVICE mode: the block's length in u32 (<= FORMHP_PF_ANY_BLOCK_WORDS): ONE copy per scan reads all of it
    int32_t pad_;
} FormhpPfWaitAny;
#define FORMHP_PF_ANY_BLOCK_WORDS 1024

typedef struct FormhpPfWaitAnyOut {
    int64_t polls;                            // scans of the open words
    int64_t stale;                            // word-polls that saw an OLDER word (Python: stats["stale"])
    int64_t end_ns;                           // as FormhpPfWaitOut.end_ns
    int64_t cuda_error;                       // DEVICE mode: the CUDA error of a failed copy (FORMHP_PF_ECUDA)
    int32_t ready_mask;                       // bit i: word i not older than want at the last scan
    int32_t pad_;
    uint32_t hdr[FORMHP_PF_MAX_ANY][4];       // header words of every ready word with a hdr_addr
} FormhpPfWaitAnyOut;

#ifdef __cplusplus
#include <chrono>
#include <cstring>
// One body for the CUDA build and the CPU build (both extern "C" wrappers call it): host memory only, no CUDA call.
inline int fhpf_wait_any_host(const FormhpPfWaitAny* w, FormhpPfWaitAnyOut* o)
{
    if (!w || !o || w->n < 1 || w->n > FORMHP_PF_MAX_ANY || w->open_mask == 0 || (w->open_mask >> w->n) != 0) return FORMHP_PF_EARG;
    if (w->block_addr) return FORMHP_PF_ENOCUDA;   // device mode: the CUDA build's wrapper takes it
    for (int i = 0; i < w->n; ++i)
        if (((w->open_mask >> i) & 1) && !w->addr[i]) return FORMHP_PF_EARG;
    std::memset(o, 0, sizeof(*o));
    const auto now = []() -> int64_t {
        return (int64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
    };
    const int64_t t0 = now();
    for (;;) {
        int32_t mask = 0;
        o->polls += 1;
        for (int i = 0; i < w->n; ++i) {
            if (!((w->open_mask >> i) & 1)) continue;
            const uint32_t v = __atomic_load_n((const uint32_t*) w->addr[i], __ATOMIC_ACQUIRE);
            if (fhpf_not_older(v, w->want[i])) mask |= (1 << i);
            else if (fhpf_is_stale(v, w->want[i])) o->stale += 1;
        }
        if (mask) {
            if (w->hdr_words > 0 && w->hdr_words <= 4) {
                __atomic_thread_fence(__ATOMIC_ACQUIRE);
                for (int i = 0; i < w->n; ++i)
                    if (((mask >> i) & 1) && w->hdr_addr[i]) std::memcpy(o->hdr[i], w->hdr_addr[i], (size_t) w->hdr_words * 4u);
            }
            o->ready_mask = mask;
            o->end_ns = now();
            return FORMHP_PF_OK;
        }
        const int64_t t = now();
        if (t - t0 >= w->budget_ns) {
            o->end_ns = t;
            return FORMHP_PF_OK;
        }
    }
}
#endif  // __cplusplus

// ----- formhp-se5-1108 (S-E5 stage 2; the shared device-ordered hand-over, also for PF2b's stages) ---------------------------------------
// formhp_pf_stream_wait_u32: the STREAM waits for a flag word, not the thread. Everything queued on ``stream`` after the call runs only
//                 once the word is not older than ``want`` (seq_not_older: (int32_t)(*addr - want) >= 0 -- exactly the driver's
//                 CU_STREAM_WAIT_VALUE_GEQ). The issuing thread returns at once and can queue the next layer behind it (Basalt prefill.cpp
//                 2837 cudaStreamWaitEvent, MIT: the primary's compute stream waits for the peer's event; across processes and two
//                 drivers we only have the flag word). MEMOP = cuStreamWaitValue32 (+ CU_STREAM_WAIT_VALUE_FLUSH where the device can
//                 flush remote writes: a BAR1 landing window written by a peer); KERNEL = a one-thread spin kernel (ld.acquire.sys,
//                 __nanosleep) with a time budget: on timeout it writes 1 to ``status`` and returns -- the stream goes on, the host checks
//                 ``status`` (and the peers' liveness) before it trusts the round. A memop wait has no timeout: the host releases a dead
//                 peer's wait by writing the word itself (formhp_pfcpp.release_u32) and raises.
// formhp_pf_stream_write_u32: the counterpart for ANY device-visible word (host-mapped or device, e.g. a credit into a peer's BAR1
//                 window): cuStreamWriteValue32 (default flags = a fence before the write), else a one-thread store kernel behind
//                 __threadfence_system, else (host memory) a host function. formhp_pf_stream_flag stays for host words (ABI 6).
// The CPU build runs both on the calling thread (no stream on a CPU rank): the wait spins with the budget, the write is a release store.
#define FORMHP_PF_SE5_ABI_VERSION 1u
#define FORMHP_PF_SWAIT_AUTO 0
#define FORMHP_PF_SWAIT_MEMOP 1
#define FORMHP_PF_SWAIT_KERNEL 2
#define FORMHP_PF_SWAIT_HOST 3      // out only: the CPU build waited / wrote on the calling thread
#define FORMHP_PF_SWAIT_HOSTFUNC 4  // out only (write): a host function on the stream
#define FORMHP_PF_SWAIT_DEFAULT_TIMEOUT_NS 10000000000LL

typedef struct FormhpPfStreamOp {
    void* stream;
    const void* addr;        // the word: host pointer of registered (mapped) host memory (device == 0) or device pointer (device == 1)
    uint32_t value;          // wait: want (mod 2^32); write: the value
    int32_t device;          // 0 host memory, 1 device memory
    int32_t mode;            // FORMHP_PF_SWAIT_AUTO / MEMOP / KERNEL
    int32_t flush;           // wait: 1 = flush remote writes after the wait where supported (a peer's BAR1 landing window)
    int32_t cuda_device;     // -1 = the calling thread's current device
    int32_t used;            // out: the FORMHP_PF_SWAIT_* that ran
    int64_t cuda_error;      // out
    int64_t timeout_ns;      // KERNEL / CPU wait: give up after this long (<= 0: FORMHP_PF_SWAIT_DEFAULT_TIMEOUT_NS)
    uint32_t* status;        // KERNEL / CPU wait: device-visible word set to 1 on timeout (may be null); never touched on success
    int32_t flushed;         // out: 1 = the wait carried CU_STREAM_WAIT_VALUE_FLUSH
    int32_t pad_;
} FormhpPfStreamOp;

#ifdef __cplusplus
// The CPU build's wait (and the reference the tests compare the CUDA kernel's contract with): spin on the calling thread.
inline int fhpf_stream_wait_host(FormhpPfStreamOp* w)
{
    if (!w || !w->addr) return FORMHP_PF_EARG;
    if (w->device) return FORMHP_PF_ENOCUDA;
    w->used = FORMHP_PF_SWAIT_HOST;
    w->cuda_error = 0;
    w->flushed = 0;
    const int64_t budget = w->timeout_ns > 0 ? w->timeout_ns : FORMHP_PF_SWAIT_DEFAULT_TIMEOUT_NS;
    const auto now = []() -> int64_t {
        return (int64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
    };
    const int64_t t0 = now();
    for (;;) {
        const uint32_t v = __atomic_load_n((const uint32_t*) w->addr, __ATOMIC_ACQUIRE);
        if (fhpf_not_older(v, (int64_t) w->value)) return FORMHP_PF_OK;
        if (now() - t0 >= budget) {
            if (w->status) __atomic_store_n(w->status, 1u, __ATOMIC_RELEASE);
            return FORMHP_PF_OK;  // as the kernel: the "stream" goes on, the caller reads status
        }
    }
}
#endif  // __cplusplus

#endif  // FORMHP_PF_COMMON_H
