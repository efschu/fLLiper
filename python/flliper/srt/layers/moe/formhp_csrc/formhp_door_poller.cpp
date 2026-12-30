// SPDX-License-Identifier: Apache-2.0
// Form B spin-door: CPU poller implementation (WP15 part A). See formhp_door_poller.hpp for the contract.
#include "formhp_door_poller.hpp"

#include <errno.h>
#include <pthread.h>
#include <sched.h>
#include <string.h>
#include <sys/prctl.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

#if defined(__x86_64__)
#include <cpuid.h>
#include <immintrin.h>
#endif

#include <atomic>
#include <memory>
#include <thread>
#include <vector>

namespace {

inline uint64_t now_ns()
{
    timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t) ts.tv_sec * 1000000000ull + (uint64_t) ts.tv_nsec;
}

inline void cpu_relax()
{
#if defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#elif defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#endif
}

inline void sleep_ns(uint64_t ns)
{
    timespec ts;
    ts.tv_sec = (time_t) (ns / 1000000000ull);
    ts.tv_nsec = (long) (ns % 1000000000ull);
    nanosleep(&ts, nullptr);
}

FormhpStoreTraceFn g_store_trace = nullptr;  // test hook: every protocol store/CAS-success of the poller, in program order

inline void trace_store(const formhp_word_t* p, formhp_word_t v)
{
    FormhpStoreTraceFn f = __atomic_load_n(&g_store_trace, __ATOMIC_RELAXED);
    if (f != nullptr) f((const void*) p, v);
}
inline formhp_word_t ld_acq(const formhp_word_t* p) { return __atomic_load_n(p, __ATOMIC_ACQUIRE); }
inline formhp_word_t ld_rlx(const formhp_word_t* p) { return __atomic_load_n(p, __ATOMIC_RELAXED); }
inline void st_rlx(formhp_word_t* p, formhp_word_t v)
{
    trace_store(p, v);
    __atomic_store_n(p, v, __ATOMIC_RELAXED);
}
inline void st_rel(formhp_word_t* p, formhp_word_t v)
{
    trace_store(p, v);
    __atomic_store_n(p, v, __ATOMIC_RELEASE);
}
inline void fence_sc() { __atomic_thread_fence(__ATOMIC_SEQ_CST); }
inline bool cas0(formhp_word_t* p, formhp_word_t v)
{
    formhp_word_t expect = 0;
    const bool ok = __atomic_compare_exchange_n(p, &expect, v, false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE);
    if (ok) trace_store(p, v);
    return ok;
}

// Write [p, p+n) back out of this core's cache (clwb, one per 64 B line) + sfence. The GPU reads the response over PCIe; a dirty line
// in the poller core is served by a probe of that core, a written-back one by the memory controller. Pure performance: no effect on
// what the GPU reads. Not x86 or no clwb -> not available (flush_available() false).
#if defined(__x86_64__)
bool flush_available()
{
    unsigned a, b, c, d;
    if (!__get_cpuid_count(7, 0, &a, &b, &c, &d)) return false;
    return (b >> 24) & 1u;  // CPUID.(EAX=7,ECX=0):EBX.CLWB[bit 24]
}
__attribute__((target("clwb"))) void flush_range(const void* p, size_t n)
{
    uintptr_t a = (uintptr_t) p & ~(uintptr_t) 63;
    const uintptr_t end = (uintptr_t) p + n;
    for (; a < end; a += 64) _mm_clwb((void*) a);
    _mm_sfence();
}
#else
bool flush_available() { return false; }
void flush_range(const void*, size_t) {}
#endif

// The abort procedure, op for op the model's (DoorModel.ops_for / ops_ext). `self` < 0: an external party (every mirror is
// "other", no release word). `release_word`: the word this party normally writes (DONE for the poller), null for the watchdog.
void abort_procedure(uint8_t* door, formhp_word_t* const* mirrors, int32_t n_mirrors, int32_t self, uint64_t reason, uint64_t who,
                     uint64_t seq, formhp_word_t* release_word, uint64_t want, uint64_t last_value, uint64_t elapsed_ns)
{
    formhp_word_t* diag = formhp_door_diag(door);
    const formhp_word_t aw = formhp_abort_word(reason, who, seq);
    const bool won = cas0(diag + FORMHP_DIAG_CLAIM, aw);                      // claim
    for (int pass = 0; pass < 2; ++pass) {                                       // mirror_other, then mirror_self
        for (int32_t i = 0; i < n_mirrors && i < FORMHP_ABORT_MAX_PARTICIPANTS; ++i) {
            if ((pass == 0) == (i == self)) continue;
            if (mirrors[i] != nullptr) cas0(mirrors[i], aw);                      // set-if-zero: sticky, first reason stays
        }
    }
    if (release_word != nullptr) st_rlx(release_word, FORMHP_DOOR_RELEASE_WORD);  // release
    fence_sc();
    if (won) {                                                                   // dfields, then dready
        st_rlx(diag + FORMHP_DIAG_BEAT, ld_rlx(formhp_door_beat_word(door)));
        st_rlx(diag + FORMHP_DIAG_REQ_SEEN, ld_rlx(formhp_door_req_word(door)));
        st_rlx(diag + FORMHP_DIAG_DONE_SEEN, ld_rlx(formhp_door_done_word(door)));
        st_rlx(diag + FORMHP_DIAG_WANT, want);
        st_rlx(diag + FORMHP_DIAG_ELAPSED_NS, elapsed_ns);
        st_rlx(diag + FORMHP_DIAG_LAST_VALUE, last_value);
        fence_sc();
        st_rel(diag + FORMHP_DIAG_PUBLISHED, aw);  // the record is complete once this is nonzero
    }
    fence_sc();
}

}  // namespace

// ---------------------------------------------------------------------------------------------------------------
extern "C" {

void formhp_set_store_trace(FormhpStoreTraceFn fn) { __atomic_store_n(&g_store_trace, fn, __ATOMIC_RELAXED); }

// ABI check for the ctypes loader (formhp_door_runtime.py): sizeof of the structs it mirrors, then the protocol version.
// out[0]=FormhpPollerCfg out[1]=FormhpPollerStatus out[2]=FormhpTierCall out[3]=FormhpDoorGeom out[4]=FORMHP_DOOR_PROTOCOL_VERSION
int formhp_poller_abi(uint64_t* out, int n)
{
    const uint64_t v[5] = {sizeof(FormhpPollerCfg), sizeof(FormhpPollerStatus), sizeof(FormhpTierCall), sizeof(FormhpDoorGeom),
                           FORMHP_DOOR_PROTOCOL_VERSION};
    for (int i = 0; i < n && i < 5; ++i) out[i] = v[i];
    return 5;
}

int formhp_cpu_tier_stub(void*, const FormhpTierCall* c)
{
    for (uint32_t r = 0; r < c->n_rows; ++r) {
        const uint16_t* xr = c->x + (size_t) r * c->geom.hidden;
        float* orow = c->out + (size_t) r * c->geom.hidden;
        for (uint32_t h = 0; h < c->geom.hidden; ++h) {
            const uint32_t bits = (uint32_t) xr[h] << 16;  // bf16 -> f32 is a shift
            memcpy(orow + h, &bits, sizeof(float));
        }
    }
    return 0;
}

void formhp_poller_cfg_defaults(FormhpPollerCfg* cfg)
{
    memset(cfg, 0, sizeof(*cfg));
    cfg->geom = formhp_geom_default();
    cfg->self = FORMHP_PARTICIPANT_CPU;
    cfg->layers_per_round = FORMHP_DOOR_LAYERS_PER_ROUND;
    cfg->first_seq = 1;
    cfg->deadline_req_ns = FORMHP_DOOR_DEADLINE_REQ_NS;
    cfg->spin_ns = FORMHP_DOOR_POLLER_SPIN_NS;
    cfg->sleep_ns = FORMHP_DOOR_POLLER_SLEEP_NS;
    cfg->probe_mask = FORMHP_DOOR_POLLER_PROBE_MASK;
}

void formhp_poller_opts_defaults(FormhpPollerOpts* o)
{
    o->inround_spin = 1;
    o->sched_fifo_prio = 1;
    o->resp_flush = 0;  // formhp-s: clwb before DONE is a net loss on the door window (see formhp_door_poller.hpp)
    o->trace_cap = 0;
}

int formhp_poller_opts_abi(uint64_t* out, int n)
{
    const uint64_t v[3] = {sizeof(FormhpPollerOpts), sizeof(FormhpPollerStatsEx), sizeof(FormhpPollerTraceRec)};
    for (int i = 0; i < n && i < 3; ++i) out[i] = v[i];
    return 3;
}

void formhp_abort_external(uint8_t* door, formhp_word_t* const* mirrors, int32_t n_mirrors, uint64_t reason, uint64_t seq)
{
    // ONLY mirrors + diag. A release written here would be a second writer of REQ/DONE.
    abort_procedure(door, mirrors, n_mirrors, /*self=*/-1, reason, FORMHP_WHO_WATCHDOG, seq, nullptr, 0, 0, 0);
}

int formhp_spin_wait_scripted(const uint64_t* word_seq, size_t n_word, const uint64_t* abort_seq, size_t n_abort, uint64_t want,
                              int64_t deadline_ns, uint64_t clock_step_ns, uint64_t probe_mask, uint64_t max_iters,
                              uint64_t* value_out, uint64_t* word_reads_out, uint64_t* abort_reads_out)
{
    size_t wi = 0, ai = 0;
    uint64_t t = 0, iters = 0;
    auto load_word = [&]() -> uint64_t {
        const uint64_t v = n_word ? word_seq[wi < n_word ? wi : n_word - 1] : 0;
        ++wi;
        return v;
    };
    auto load_abort = [&]() -> uint64_t {
        const uint64_t v = n_abort ? abort_seq[ai < n_abort ? ai : n_abort - 1] : 0;
        ++ai;
        return v;
    };
    auto clock = [&]() -> uint64_t {
        t += clock_step_ns;
        return t;
    };
    auto relax = [&]() {
        if (++iters > max_iters) throw 0;  // a script that never ends (idle wait with no abort) would hang the test
    };
    FormhpWaitResult r;
    try {
        r = formhp_spin_wait(load_word, want, load_abort, deadline_ns >= 0, (uint64_t) (deadline_ns < 0 ? 0 : deadline_ns), clock,
                             probe_mask, relax);
    } catch (int) {
        *value_out = 0;
        *word_reads_out = wi;
        *abort_reads_out = ai;
        return -1;
    }
    *value_out = r.value;
    *word_reads_out = r.word_reads;
    *abort_reads_out = r.abort_reads;
    return r.code;
}

}  // extern "C"

// ---------------------------------------------------------------------------------------------------------------
// Poller
// ---------------------------------------------------------------------------------------------------------------
struct FormhpPoller {
    FormhpPollerCfg cfg;
    std::thread th;
    std::atomic<bool> started{false};
    std::atomic<bool> stop_requested{false};  // classification only: set FIRST by request_stop/destroy
    std::atomic<bool> local_stop{false};      // wakes the wait: set LAST, after the mirrors of an orderly stop are written
    std::atomic<int32_t> outcome{FORMHP_POLLER_RUNNING};
    std::atomic<int32_t> tid{0};
    std::atomic<int32_t> setup_errno{0};
    std::atomic<int32_t> nice_errno{0};
    std::atomic<uint64_t> abort_reason{0};
    std::atomic<uint64_t> abort_word_seen{0};
    std::atomic<uint64_t> next_seq{0};
    std::atomic<uint64_t> last_done_seq{0};
    std::atomic<uint64_t> served{0};
    std::atomic<uint64_t> spin_reads{0};
    std::atomic<uint64_t> sleeps{0};
    // formhp-o-1025: options + instruments (see formhp_door_poller.hpp)
    FormhpPollerOpts opts;
    std::vector<FormhpPollerTraceRec> trace;
    std::atomic<uint64_t> trace_n{0};
    std::atomic<int32_t> sched_policy{0};
    std::atomic<int32_t> rt_errno{0};
    std::atomic<int32_t> inround_spin_active{0};
    std::atomic<int32_t> resp_flush_active{0};
    std::atomic<uint64_t> max_gap_ns{0}, max_gap_seq{0}, gaps_gt_1ms{0}, gaps_gt_10ms{0}, max_req_seen{0}, reqs_after_nap{0};
    std::atomic<uint64_t> tier_ns_sum{0}, tier_ns_max{0}, flush_ns_sum{0};

    FormhpPoller() { formhp_poller_opts_defaults(&opts); }

    formhp_word_t* my_mirror() const
    {
        return (cfg.self >= 0 && cfg.self < cfg.n_mirrors) ? cfg.mirrors[cfg.self] : nullptr;
    }

    bool setup_thread()
    {
        tid.store((int32_t) syscall(SYS_gettid));
        prctl(PR_SET_TIMERSLACK, 1000UL, 0, 0, 0);  // 1 us instead of the 50 us default: the idle sleep must not add 50 us
        if (cfg.n_cpus > 0) {
            cpu_set_t set;
            CPU_ZERO(&set);
            for (int i = 0; i < cfg.n_cpus && i < FORMHP_POLLER_MAX_CPUS; ++i) CPU_SET(cfg.cpus[i], &set);
            if (pthread_setaffinity_np(pthread_self(), sizeof(set), &set) != 0) {
                setup_errno.store(errno ? errno : EINVAL);
                return false;
            }
        }
        if (cfg.nice != 0 && setpriority(PRIO_PROCESS, (id_t) tid.load(), cfg.nice) != 0) nice_errno.store(errno);
        // SCHED_FIFO only for a PINNED thread: an unpinned RT thread would preempt arbitrary work on whatever core it lands on.
        if (opts.sched_fifo_prio > 0 && cfg.n_cpus > 0) {
            sched_param sp;
            memset(&sp, 0, sizeof(sp));
            sp.sched_priority = opts.sched_fifo_prio;
            const int rc = pthread_setschedparam(pthread_self(), SCHED_FIFO, &sp);
            if (rc != 0) rt_errno.store(rc);  // EPERM (no CAP_SYS_NICE / no RT budget in the cgroup): keep nice
        }
        sched_policy.store(sched_getscheduler(0));
        inround_spin_active.store(opts.inround_spin != 0 && cfg.n_cpus > 0 ? 1 : 0);
        resp_flush_active.store(opts.resp_flush != 0 && flush_available() ? 1 : 0);
        return true;
    }

    void raise_abort(uint64_t reason, uint64_t seq, uint64_t want, uint64_t last, uint64_t elapsed)
    {
        abort_reason.store(reason);
        abort_procedure(cfg.door, cfg.mirrors, cfg.n_mirrors, cfg.self, reason, (uint64_t) cfg.self, seq,
                        formhp_door_done_word(cfg.door), want, last, elapsed);
        outcome.store(FORMHP_POLLER_EXIT_ABORTED_SELF);
    }

    void run()
    {
        if (!setup_thread()) {
            outcome.store(FORMHP_POLLER_EXIT_ERROR);
            return;
        }
        uint8_t* door = cfg.door;
        const FormhpDoorGeom& g = cfg.geom;
        formhp_word_t* req = formhp_door_req_word(door);
        formhp_word_t* done = formhp_door_done_word(door);
        formhp_word_t* beat = formhp_door_beat_word(door);
        formhp_word_t* mir = my_mirror();
        uint64_t next = cfg.first_seq ? cfg.first_seq : 1;
        uint64_t last_activity = now_ns();
        uint64_t beat_n = 0, relax_n = 0, local_spin = 0, local_sleeps = 0;
        const bool no_nap_in_round = inround_spin_active.load() != 0;
        const bool do_flush = resp_flush_active.load() != 0;
        const uint64_t trace_mask = trace.empty() ? 0 : (uint64_t) trace.size() - 1;
        uint64_t last_req = 0, prev_iter_ns = 0;
        bool napped = false, napped_when_seen = false;
        // formhp-cpucold2: the CPU tier adapter ticks this word too while a request computes (on THIS thread: one writer
        // thread), so the tick continues from the word, not from a private counter (the word stays monotonic)
        auto beat_tick = [&]() { beat_n = ld_rlx(beat) + 1; st_rlx(beat, beat_n); };

        auto mirror_or_stop = [&]() -> uint64_t {
            if (local_stop.load(std::memory_order_acquire)) return FORMHP_DOOR_RELEASE_WORD;
            return mir != nullptr ? ld_acq(mir) : 0;
        };
        // The loop ends because somebody else released us (mirror / RELEASE_WORD) or because of the local orderly stop.
        auto finish_released = [&](uint64_t word_seen, FormhpPollerOutcome released_as) {
            abort_word_seen.store(word_seen);
            if (word_seen != FORMHP_DOOR_RELEASE_WORD) abort_reason.store(formhp_abort_reason(word_seen));
            outcome.store(stop_requested.load(std::memory_order_acquire) ? FORMHP_POLLER_EXIT_STOPPED : released_as);
        };

        for (;;) {
            next_seq.store(next);
            const bool in_round = !formhp_first_of_round(next, cfg.layers_per_round);
            auto load_word = [&]() -> uint64_t {
                const uint64_t v = ld_acq(req);
                if (v != last_req && v != FORMHP_DOOR_RELEASE_WORD) {  // change-only: the hot path stays one load + one compare
                    last_req = v;
                    max_req_seen.store(v, std::memory_order_relaxed);
                }
                return v;
            };
            // in a round the next request is due within one layer of GPU compute: never nap (bounded by the in-round deadline)
            const bool hot_round = in_round && no_nap_in_round;
            // formhp-doorspin-1027: the clock is read ONCE PER 64 spin iterations (and right after every nap), not in every
            // iteration -- before, each in-round iteration read it twice (the deadline check + relax), i.e. the poll loop on the
            // worker core's SMT sibling was mostly clock reads. `clk_t` is the last read; the in-round deadline check, the spin
            // window and the hiccup meter all use it. Deadline semantics are unchanged: t0 is a fresh read, the value
            // (deadline_req_ns), the ONE fresh re-read of REQ and the abort are the same; a stale clock reads EARLIER than the
            // truth, so the timeout can come at most 64 iterations (a few us) later, never earlier. The meter's gap now spans the
            // iterations between two reads (a few us) -- far below its 1 ms / 10 ms classes. The beat cadence is unchanged.
            uint64_t clk_t = now_ns();
            uint32_t clk_n = 0;
            auto wait_clock = [&]() -> uint64_t { return clk_t; };
            auto relax = [&]() {
                const bool sample = (clk_n++ & 63u) == 0;
                if (sample) {
                    const uint64_t t = now_ns();
                    clk_t = t;
                    if (prev_iter_ns != 0 && t > prev_iter_ns) {  // the hiccup meter: a gap between two reads of THIS loop is the thread not running
                        const uint64_t gap = t - prev_iter_ns;
                        if (gap > max_gap_ns.load(std::memory_order_relaxed)) {
                            max_gap_ns.store(gap, std::memory_order_relaxed);
                            max_gap_seq.store(next, std::memory_order_relaxed);
                        }
                        if (gap > 1000000ull) gaps_gt_1ms.fetch_add(1, std::memory_order_relaxed);
                        if (gap > 10000000ull) gaps_gt_10ms.fetch_add(1, std::memory_order_relaxed);
                    }
                }
                const uint64_t t = clk_t;
                if ((++relax_n & 63u) == 0) {
                    beat_tick();
                    spin_reads.store(local_spin, std::memory_order_relaxed);
                }
                if (hot_round || t - last_activity < cfg.spin_ns) {
                    ++local_spin;
                    cpu_relax();
                    if (sample) prev_iter_ns = t;
                } else {
                    sleeps.store(++local_sleeps, std::memory_order_relaxed);
                    beat_tick();  // alive while idle: "descheduled" = the beat stops, "slow/idle" = it advances
                    napped = true;
                    sleep_ns(cfg.sleep_ns);
                    prev_iter_ns = t + cfg.sleep_ns;  // a nap is not a hiccup: the gap measured next is the OVERSLEEP only
                    clk_n = 0;                        // ... and it is measured at once: the next relax reads the clock
                }
            };
            const uint64_t t_wait = clk_t;
            prev_iter_ns = 0;
            napped = false;
            const FormhpWaitResult res = formhp_spin_wait(load_word, next, mirror_or_stop, in_round, cfg.deadline_req_ns, wait_clock,
                                                          cfg.probe_mask, relax);
            const uint64_t t_seen = now_ns();
            napped_when_seen = napped;
            if (napped_when_seen && res.code == FORMHP_WAIT_OK) reqs_after_nap.fetch_add(1, std::memory_order_relaxed);
            spin_reads.store(local_spin);
            sleeps.store(local_sleeps);
            beat_tick();
            if (res.code == FORMHP_WAIT_ABORTED) {
                const uint64_t w = mir != nullptr ? ld_acq(mir) : 0;
                finish_released(w != 0 ? w : FORMHP_DOOR_RELEASE_WORD, FORMHP_POLLER_EXIT_RELEASED);
                return;
            }
            if (res.code == FORMHP_WAIT_TIMEOUT) {
                raise_abort(FORMHP_ABORT_DEADLINE_REQ, next, next, res.value, now_ns() - t_wait);
                return;
            }
            // OK: the flag reads exactly `next`; payload valid only if the trailer carries the stamp of this seq
            const uint64_t v = res.value;
            const uint8_t* slot = door + formhp_geom_req_slot_off(&g, next);
            const formhp_word_t* trailer = (const formhp_word_t*) (slot + formhp_geom_req_trailer_off(&g));
            const uint64_t n_rows = ld_rlx(trailer + FORMHP_TRAILER_NROWS_WORD);
            const uint64_t stamp = ld_rlx(trailer + FORMHP_TRAILER_STAMP_WORD);
            const uint64_t waited = now_ns() - t_wait;
            if (v != next || stamp != next) {  // skipped / lost request, or the flag overtook its payload (stale slot)
                raise_abort(FORMHP_ABORT_PROTOCOL, next, next, v, waited);
                return;
            }
            if (n_rows > g.max_rows) {
                raise_abort(FORMHP_ABORT_OVERFLOW, next, next, n_rows, waited);
                return;
            }
            uint8_t* rslot = door + formhp_geom_resp_slot_off(&g, next);
            FormhpTierCall call;
            call.seq = next;
            call.layer = (uint32_t) ((next - 1) % cfg.layers_per_round);
            call.n_rows = (uint32_t) n_rows;
            call.x = (const uint16_t*) slot;
            call.ids = (const int32_t*) (slot + formhp_geom_req_ids_off(&g));
            call.w = (const float*) (slot + formhp_geom_req_w_off(&g));
            call.out = (float*) rslot;
            call.geom = g;
            const uint64_t t_tier0 = now_ns();
            const int rc = (cfg.tier != nullptr ? cfg.tier : formhp_cpu_tier_stub)(cfg.tier_user, &call);
            const uint64_t t_tier1 = now_ns();
            {
                const uint64_t d = t_tier1 - t_tier0;
                tier_ns_sum.fetch_add(d, std::memory_order_relaxed);
                if (d > tier_ns_max.load(std::memory_order_relaxed)) tier_ns_max.store(d, std::memory_order_relaxed);
            }
            if (rc != 0) {
                raise_abort(FORMHP_ABORT_CPU_TIER, next, next, (uint64_t) (int64_t) rc, now_ns() - t_wait);
                return;
            }
            // PRECHECK: if P gave up while we computed, publish nothing
            const uint64_t w = mirror_or_stop();
            if (w == 0 && do_flush && n_rows != 0) {  // the GPU is about to read these rows over PCIe
                const uint64_t f0 = now_ns();
                flush_range(rslot, (size_t) n_rows * g.hidden * sizeof(float));
                flush_ns_sum.fetch_add(now_ns() - f0, std::memory_order_relaxed);
            }
            if (w != 0) {
                finish_released(w, FORMHP_POLLER_EXIT_PRECHECK);
                return;
            }
            formhp_word_t* rtrailer = (formhp_word_t*) (rslot + formhp_geom_resp_trailer_off(&g));
            st_rlx(rtrailer + FORMHP_TRAILER_NROWS_WORD, n_rows);
            st_rlx(rtrailer + FORMHP_TRAILER_STAMP_WORD, next);
            st_rel(done, next);  // payload, trailer, release, flag
            if (trace_mask != 0) {
                const uint64_t k = trace_n.load(std::memory_order_relaxed);
                trace[k & trace_mask] = FormhpPollerTraceRec{next, t_seen, t_tier0, t_tier1, now_ns()};
                trace_n.store(k + 1, std::memory_order_release);
            }
            last_done_seq.store(next);
            served.fetch_add(1);
            ++next;
            last_activity = now_ns();
            beat_tick();
        }
    }
};

extern "C" {

FormhpPoller* formhp_poller_create(const FormhpPollerCfg* cfg)
{
    if (cfg == nullptr || cfg->door == nullptr || ((uintptr_t) cfg->door & (FORMHP_DOOR_LINE_BYTES - 1u)) != 0) return nullptr;
    if (cfg->geom.max_rows == 0 || cfg->geom.nslot == 0 || cfg->layers_per_round == 0) return nullptr;
    if (cfg->n_mirrors < 0 || cfg->n_mirrors > FORMHP_ABORT_MAX_PARTICIPANTS || cfg->n_cpus < 0 ||
        cfg->n_cpus > FORMHP_POLLER_MAX_CPUS)
        return nullptr;
    if ((cfg->probe_mask & (cfg->probe_mask + 1u)) != 0) return nullptr;  // 2^k - 1
    FormhpPoller* p = new FormhpPoller();
    p->cfg = *cfg;
    p->next_seq.store(cfg->first_seq ? cfg->first_seq : 1);
    return p;
}

int formhp_poller_start(FormhpPoller* p)
{
    if (p == nullptr || p->started.exchange(true)) return -1;
    p->th = std::thread([p]() { p->run(); });
    return 0;
}

void formhp_poller_request_stop(FormhpPoller* p)
{
    if (p == nullptr) return;
    p->stop_requested.store(true, std::memory_order_release);
    // orderly stop = the host's release (reason HOST_RELEASE): mirrors + diag only, so the other participants leave too
    abort_procedure(p->cfg.door, p->cfg.mirrors, p->cfg.n_mirrors, /*self=*/-1, FORMHP_ABORT_HOST_RELEASE, FORMHP_WHO_WATCHDOG,
                    p->next_seq.load(), nullptr, 0, 0, 0);
    p->local_stop.store(true, std::memory_order_release);  // after the mirrors: a poller woken by the flag finds them set
}

int formhp_poller_join(FormhpPoller* p)
{
    if (p == nullptr || !p->th.joinable()) return -1;
    p->th.join();
    return 0;
}

void formhp_poller_status(const FormhpPoller* p, FormhpPollerStatus* out)
{
    memset(out, 0, sizeof(*out));
    out->outcome = p->outcome.load();
    out->tid = p->tid.load();
    out->setup_errno = p->setup_errno.load();
    out->nice_errno = p->nice_errno.load();
    out->abort_reason = p->abort_reason.load();
    out->abort_word_seen = p->abort_word_seen.load();
    out->next_seq = p->next_seq.load();
    out->last_done_seq = p->last_done_seq.load();
    out->served = p->served.load();
    out->spin_reads = p->spin_reads.load();
    out->sleeps = p->sleeps.load();
}

int formhp_poller_set_opts(FormhpPoller* p, const FormhpPollerOpts* o)
{
    if (p == nullptr || o == nullptr || p->started.load() || o->sched_fifo_prio < 0 || o->sched_fifo_prio > 99) return -1;
    p->opts = *o;
    p->trace.clear();
    if (o->trace_cap > 0) {
        size_t n = 2;  // power of two >= 2 (trace_mask == 0 means "off")
        while (n < o->trace_cap && n < (1u << 24)) n <<= 1;
        p->trace.assign(n, FormhpPollerTraceRec{0, 0, 0, 0, 0});
    }
    return 0;
}

void formhp_poller_stats_ex(const FormhpPoller* p, FormhpPollerStatsEx* out)
{
    memset(out, 0, sizeof(*out));
    out->sched_policy = p->sched_policy.load();
    out->rt_errno = p->rt_errno.load();
    out->inround_spin_active = p->inround_spin_active.load();
    out->resp_flush_active = p->resp_flush_active.load();
    out->max_gap_ns = p->max_gap_ns.load();
    out->max_gap_seq = p->max_gap_seq.load();
    out->gaps_gt_1ms = p->gaps_gt_1ms.load();
    out->gaps_gt_10ms = p->gaps_gt_10ms.load();
    out->max_req_seen = p->max_req_seen.load();
    out->reqs_after_nap = p->reqs_after_nap.load();
    out->tier_ns_sum = p->tier_ns_sum.load();
    out->tier_ns_max = p->tier_ns_max.load();
    out->flush_ns_sum = p->flush_ns_sum.load();
}

int formhp_poller_trace_read(const FormhpPoller* p, FormhpPollerTraceRec* out, int max)
{
    if (p == nullptr || out == nullptr || p->trace.empty() || max <= 0) return 0;
    const uint64_t n = p->trace_n.load(std::memory_order_acquire);
    const uint64_t cap = p->trace.size();
    const uint64_t have = n < cap ? n : cap;
    const uint64_t take = have < (uint64_t) max ? have : (uint64_t) max;
    for (uint64_t i = 0; i < take; ++i) out[i] = p->trace[(n - take + i) & (cap - 1)];
    return (int) take;
}

void formhp_poller_destroy(FormhpPoller* p)
{
    if (p == nullptr) return;
    if (p->th.joinable()) {
        p->stop_requested.store(true, std::memory_order_release);
        p->local_stop.store(true, std::memory_order_release);  // local only: destroying the object must not abort the peers
        p->th.join();
    }
    delete p;
}

struct FormhpPollerPool {
    std::vector<std::unique_ptr<FormhpPoller>> pollers;
};

FormhpPoller* formhp_pool_poller(FormhpPollerPool* pool, int index)
{
    if (pool == nullptr || index < 0 || (size_t) index >= pool->pollers.size()) return nullptr;
    return pool->pollers[(size_t) index].get();
}

FormhpPollerPool* formhp_pool_create(void) { return new FormhpPollerPool(); }

int formhp_pool_add(FormhpPollerPool* pool, const FormhpPollerCfg* cfg)
{
    FormhpPoller* p = formhp_poller_create(cfg);
    if (p == nullptr) return -1;
    pool->pollers.emplace_back(p);
    return (int) pool->pollers.size() - 1;
}

int formhp_pool_start_all(FormhpPollerPool* pool)
{
    int rc = 0;
    for (auto& p : pool->pollers) rc |= formhp_poller_start(p.get());
    return rc;
}

void formhp_pool_request_stop_all(FormhpPollerPool* pool)
{
    for (auto& p : pool->pollers) formhp_poller_request_stop(p.get());
}

void formhp_pool_join_all(FormhpPollerPool* pool)
{
    for (auto& p : pool->pollers) formhp_poller_join(p.get());
}

int formhp_pool_status(const FormhpPollerPool* pool, int index, FormhpPollerStatus* out)
{
    if (index < 0 || (size_t) index >= pool->pollers.size()) return -1;
    formhp_poller_status(pool->pollers[(size_t) index].get(), out);
    return 0;
}

void formhp_pool_destroy(FormhpPollerPool* pool)
{
    if (pool == nullptr) return;
    for (auto& p : pool->pollers)
        if (p->th.joinable()) {
            p->stop_requested.store(true, std::memory_order_release);
            p->local_stop.store(true, std::memory_order_release);
        }
    for (auto& p : pool->pollers)
        if (p->th.joinable()) p->th.join();
    delete pool;
}

}  // extern "C"
