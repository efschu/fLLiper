// SPDX-License-Identifier: Apache-2.0
// Form B spin-door: the CPU poller (WP15 part A). C++17, no CUDA, no dependency beyond libc/pthread.
//
// One FormhpDoorPoller is ONE pinned thread serving ONE door (the host card's captured graph is the producer).
// A FormhpPollerPool is one poller per CCD pool / door. The thread
//   1. waits on REQ >= next in the host-visible mailbox   (twin of formhp_door.spin_wait: ">=" predicate, RELEASE_WORD
//      passes and means ABORTED, abort mirror probed every probe_mask+1 failed reads, deadline with ONE fresh re-read;
//      between rounds the wait has no deadline, inside a round it has deadline_req_ns),
//   2. acquire-reads the request trailer (n_rows, stamp); stamp/seq/rows wrong -> abort PROTOCOL/OVERFLOW,
//   3. calls the CPU-tier batch entry point (FormhpCpuTierFn; a stub here, kt-kernel/own AVX2 kernel later) which
//      writes the f32 partial rows into the response slot,
//   4. checks its abort mirror ONCE MORE before publishing (the model's PRECHECK: a late poller never publishes a DONE
//      after P gave up), writes the response trailer, release-stores DONE = seq.
// It never spins without end (WDSPIN-1023): FORMHP_DOOR_POLLER_SPIN_NS after the last request, then
// FORMHP_DOOR_POLLER_SLEEP_NS sleeps. Abort procedure = the order of DoorModel.ops_for(): claim, other mirrors, own
// mirror, release DONE (the word the poller normally writes), fence, diag fields, fence, published, fence. The external
// watchdog entry point writes ONLY mirrors + diag, never a wait word (mutant ext_writes_release).
//
// Constants: only from ../formhp_door_protocol.h (generated from formhp_door.py).
#ifndef FORMHP_DOOR_POLLER_HPP
#define FORMHP_DOOR_POLLER_HPP

#include <stddef.h>
#include <stdint.h>

#include "formhp_door_common.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct FormhpTierCall {
    uint64_t seq;
    uint32_t layer;
    uint32_t n_rows;
    const uint16_t* x;    // bf16 [n_rows, hidden]
    const int32_t* ids;   // [n_rows, topk], CPU-masked ids (-1 = not mine)
    const float* w;       // [n_rows, topk]
    float* out;           // f32 partial rows [n_rows, hidden]; the entry point writes ALL n_rows rows
    FormhpDoorGeom geom;
} FormhpTierCall;

// CPU-tier batch entry point. Returns 0 on success; nonzero -> the poller aborts with FORMHP_ABORT_CPU_TIER.
typedef int (*FormhpCpuTierFn)(void* user, const FormhpTierCall* call);

// STUB: out[r][h] = float(x[r][h]) (bf16 widened). Proves the data path both ways; replaced by the kt-kernel NVFP4 batch call.
int formhp_cpu_tier_stub(void* user, const FormhpTierCall* call);

// Test hook: called for every protocol store (and successful claim/mirror CAS) of the poller in program order, from the
// storing thread. Null by default (one relaxed load + branch per store). Lets a test pin the STORE ORDER (payload/trailer
// before DONE, diag fields before the published word, the model's abort op order) deterministically.
typedef void (*FormhpStoreTraceFn)(const void* addr, uint64_t value);
void formhp_set_store_trace(FormhpStoreTraceFn fn);

#define FORMHP_POLLER_MAX_CPUS 64

typedef struct FormhpPollerCfg {
    uint8_t* door;                                          // host pointer of the mapped pinned mailbox, 128 B aligned
    FormhpDoorGeom geom;
    formhp_word_t* mirrors[FORMHP_ABORT_MAX_PARTICIPANTS];  // abort mirror per participant (host pointers; null = absent)
    int32_t n_mirrors;
    int32_t self;                                           // this poller's participant index (FORMHP_PARTICIPANT_CPU)
    uint64_t layers_per_round;
    uint64_t first_seq;                                     // first seq to serve (1 after a zeroed mailbox)
    uint64_t deadline_req_ns;                               // in-round wait deadline
    uint64_t spin_ns;                                       // spin window after the last request
    uint64_t sleep_ns;                                      // idle back-off sleep
    uint64_t probe_mask;                                    // abort mirror probed every probe_mask+1 failed reads
    int32_t n_cpus;                                         // 0 = no pinning
    int32_t cpus[FORMHP_POLLER_MAX_CPUS];
    int32_t nice;                                           // 0 = leave; the poller thread is meant to be niced against the scheduler
    FormhpCpuTierFn tier;                                   // null = formhp_cpu_tier_stub
    void* tier_user;
} FormhpPollerCfg;

// Fill every field with the protocol defaults (FORMHP_DOOR_* constants of the generated header).
void formhp_poller_cfg_defaults(FormhpPollerCfg* cfg);

enum FormhpPollerOutcome {
    FORMHP_POLLER_RUNNING = 0,
    FORMHP_POLLER_EXIT_RELEASED = 1,       // the wait ended ABORTED: RELEASE_WORD seen or the mirror was set by somebody else
    FORMHP_POLLER_EXIT_ABORTED_SELF = 2,   // this poller raised the abort (deadline / protocol / overflow / cpu tier)
    FORMHP_POLLER_EXIT_PRECHECK = 3,       // mirror found set after compute: DONE NOT published
    FORMHP_POLLER_EXIT_STOPPED = 4,        // orderly local stop
    FORMHP_POLLER_EXIT_ERROR = 5           // thread setup failed (affinity)
};

typedef struct FormhpPollerStatus {
    int32_t outcome;            // FormhpPollerOutcome
    int32_t tid;                // kernel thread id (0 until started)
    int32_t setup_errno;        // errno of the failed setup step (affinity -> ERROR; nice -> recorded, not fatal), 0 = ok
    int32_t nice_errno;
    uint64_t abort_reason;      // FORMHP_ABORT_* the poller raised itself, or the reason in the mirror that released it
    uint64_t abort_word_seen;   // the mirror word (or RELEASE_WORD) that ended the loop, 0 if none
    uint64_t next_seq;          // next seq the poller waits for
    uint64_t last_done_seq;     // last DONE it published
    uint64_t served;
    uint64_t spin_reads;        // failed reads in the spin window
    uint64_t sleeps;
} FormhpPollerStatus;

typedef struct FormhpPoller FormhpPoller;
FormhpPoller* formhp_poller_create(const FormhpPollerCfg* cfg);  // null on a bad cfg
int formhp_poller_start(FormhpPoller* p);                         // 0 ok
void formhp_poller_request_stop(FormhpPoller* p);                 // orderly: HOST_RELEASE abort (mirrors + diag) + local flag
int formhp_poller_join(FormhpPoller* p);
void formhp_poller_status(const FormhpPoller* p, FormhpPollerStatus* out);
void formhp_poller_destroy(FormhpPoller* p);                      // stops and joins if still running

// ---------------------------------------------------------------------------------------------------------------
// Latency options + instruments (formhp-o-1025). ADDITIVE API: FormhpPollerCfg / FormhpPollerStatus above are unchanged (the
// ctypes mirrors of their sizes stay valid); a poller starts with formhp_poller_opts_defaults() already applied, so every new
// behaviour is ON without a caller doing anything. Set the options BEFORE formhp_poller_start (-1 afterwards).
//   inround_spin     1 (default): inside a round (next seq is not the first of a round) the poller never naps, it spins until the
//                    in-round deadline. Before, the spin window was spin_ns (200 us) after the last DONE; the GPU needs ~0.5 ms
//                    between two MoE layers (decode 24.5 ms / 48 layers), so the poller napped (sleep_ns = 50 us) before EVERY
//                    request and paid up to 50 us + timer + C-state wake per layer. Only when the thread is pinned (n_cpus > 0):
//                    an unpinned poller keeps the bounded WDSPIN-1023 window.
//   sched_fifo_prio  1 (default): SCHED_FIFO at this priority (0 = off) when pinned, so a CFS/EEVDF hog on the poller core
//                    cannot starve it past the in-round deadline; EPERM/EINVAL is recorded in stats.rt_errno and the thread keeps
//                    cfg.nice. A pinned FIFO thread cannot hog a core forever: outside a round it spins spin_ns, then sleeps.
//   resp_flush       0 (default, formhp-s: measured net loss, 5090 28.4 vs 21.1 us, 3080 30.8 vs 27.7 us with the 80 KiB stub
//                    tier): 1 = after the tier call, write the response rows back out of the poller core's cache (clwb) so the
//                    GPU's PCIe reads are served from memory, not by a snoop of a dirty line in this core.
//   trace_cap        >0: ring of the last trace_cap (rounded up to a power of 2) per-request records (CLOCK_MONOTONIC ns). Off by default.
typedef struct FormhpPollerOpts {
    int32_t inround_spin;
    int32_t sched_fifo_prio;
    int32_t resp_flush;
    uint32_t trace_cap;
} FormhpPollerOpts;

typedef struct FormhpPollerStatsEx {
    int32_t sched_policy;          // sched_getscheduler of the poller thread (0 OTHER, 1 FIFO) as seen by the thread after setup
    int32_t rt_errno;              // errno of a failed SCHED_FIFO request (0 = ok or not requested)
    int32_t inround_spin_active;   // 1 if the in-round no-nap policy is in force (opt on AND pinned)
    int32_t resp_flush_active;     // 1 if clwb is in use (opt on AND cpu has clwb)
    uint64_t max_gap_ns;           // longest time between two consecutive loop iterations INSIDE a wait (a descheduling shows up here)
    uint64_t max_gap_seq;          // the seq being waited for when that happened
    uint64_t gaps_gt_1ms;
    uint64_t gaps_gt_10ms;
    uint64_t max_req_seen;         // highest REQ value (not RELEASE_WORD) this thread ever read: want-1 at an abort = the request was never seen
    uint64_t reqs_after_nap;       // requests whose wait contained at least one nanosleep (the poller was napping when the request came: wake latency paid)
    uint64_t tier_ns_sum;          // time inside the tier call, summed over served requests
    uint64_t tier_ns_max;
    uint64_t flush_ns_sum;         // time spent in the response write-back
} FormhpPollerStatsEx;

typedef struct FormhpPollerTraceRec {
    uint64_t seq;
    uint64_t t_seen_ns;    // REQ >= seq observed
    uint64_t t_tier0_ns;   // tier call entered (after the trailer checks)
    uint64_t t_tier1_ns;   // tier call returned
    uint64_t t_done_ns;    // DONE stored
} FormhpPollerTraceRec;

void formhp_poller_opts_defaults(FormhpPollerOpts* o);
int formhp_poller_set_opts(FormhpPoller* p, const FormhpPollerOpts* o);       // 0 ok, -1 already started / bad args
void formhp_poller_stats_ex(const FormhpPoller* p, FormhpPollerStatsEx* out);
int formhp_poller_trace_read(const FormhpPoller* p, FormhpPollerTraceRec* out, int max);  // newest-last, returns the count
int formhp_poller_opts_abi(uint64_t* out, int n);  // out[0]=sizeof Opts out[1]=sizeof StatsEx out[2]=sizeof TraceRec

// Pool: one poller per CCD pool / door.
typedef struct FormhpPollerPool FormhpPollerPool;
FormhpPollerPool* formhp_pool_create(void);
int formhp_pool_add(FormhpPollerPool* pool, const FormhpPollerCfg* cfg);  // index >= 0, or -1
int formhp_pool_start_all(FormhpPollerPool* pool);
void formhp_pool_request_stop_all(FormhpPollerPool* pool);
void formhp_pool_join_all(FormhpPollerPool* pool);
int formhp_pool_status(const FormhpPollerPool* pool, int index, FormhpPollerStatus* out);
void formhp_pool_destroy(FormhpPollerPool* pool);
FormhpPoller* formhp_pool_poller(FormhpPollerPool* pool, int index);  // borrowed, null if out of range (to set opts / read stats_ex)

// Abort raised by the OUT-OF-BAND watchdog (PEER_GONE / HOST_RELEASE): claim, ALL mirrors, diag. It writes no wait word.
void formhp_abort_external(uint8_t* door, formhp_word_t* const* mirrors, int32_t n_mirrors, uint64_t reason, uint64_t seq);

// Twin of formhp_door.spin_wait over scripted loads, for the differential test against the Python reference. Word loads
// return word_seq[min(i, n-1)], abort loads abort_seq[min(i, n-1)] (n == 0 -> 0); the clock advances by clock_step_ns per
// call starting at 0. deadline_ns < 0 = no deadline. Returns the FORMHP_WAIT_* code.
int formhp_spin_wait_scripted(const uint64_t* word_seq, size_t n_word, const uint64_t* abort_seq, size_t n_abort, uint64_t want,
                              int64_t deadline_ns, uint64_t clock_step_ns, uint64_t probe_mask, uint64_t max_iters,
                              uint64_t* value_out, uint64_t* word_reads_out, uint64_t* abort_reads_out);

#ifdef __cplusplus
}  // extern "C"

// ---------------------------------------------------------------------------------------------------------------
// C++ core, header-only so the unit test and the poller instantiate the SAME code.
// ---------------------------------------------------------------------------------------------------------------
struct FormhpWaitResult {
    int code;
    uint64_t value;
    uint64_t word_reads;
    uint64_t abort_reads;
};

// Same control flow as formhp_door.spin_wait (read, satisfied?, count failed read, probe, deadline + ONE fresh re-read).
template <class LoadWord, class LoadAbort, class Clock, class Relax>
inline FormhpWaitResult formhp_spin_wait(LoadWord&& load_word, uint64_t want, LoadAbort&& load_abort, bool has_deadline,
                                         uint64_t deadline_ns, Clock&& clock_ns, uint64_t probe_mask, Relax&& relax)
{
    FormhpWaitResult r{FORMHP_WAIT_OK, 0, 0, 0};
    const uint64_t t0 = clock_ns();
    uint64_t fails = 0;
    for (;;) {
        uint64_t v = load_word();
        ++r.word_reads;
        if (formhp_wait_satisfied(v, want)) {
            r.code = (v == FORMHP_DOOR_RELEASE_WORD) ? FORMHP_WAIT_ABORTED : FORMHP_WAIT_OK;
            r.value = v;
            return r;
        }
        ++fails;
        if ((fails & probe_mask) == 0 && (++r.abort_reads, load_abort() != 0)) {
            r.code = FORMHP_WAIT_ABORTED;
            r.value = v;
            return r;
        }
        if (has_deadline && clock_ns() - t0 > deadline_ns) {
            v = load_word();  // the fresh read
            ++r.word_reads;
            r.value = v;
            if (formhp_wait_satisfied(v, want)) {
                r.code = (v == FORMHP_DOOR_RELEASE_WORD) ? FORMHP_WAIT_ABORTED : FORMHP_WAIT_OK;
            } else if ((++r.abort_reads, load_abort() != 0)) {
                r.code = FORMHP_WAIT_ABORTED;
            } else {
                r.code = FORMHP_WAIT_TIMEOUT;
            }
            return r;
        }
        relax();
    }
}
#endif  // __cplusplus

#endif  // FORMHP_DOOR_POLLER_HPP
