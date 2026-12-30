// SPDX-License-Identifier: Apache-2.0
// formhp-cxxloop-1029: the Form B host's decode round engine (contract, Fremdprojekte: formhp_round_loop.h).
// Build: g++ -std=c++17 -O2 -Wall -Wextra -Werror -pthread -fPIC -shared formhp_round_loop.cpp (formhp_round_loop.py does it once per
// source hash into the door library cache dir). No CUDA header: the driver entry points come in as a table.
#include "formhp_round_loop.h"
#include "formhp_statuspage.h"

#include <errno.h>
#include <pthread.h>
#include <sched.h>
#include <stdio.h>
#include <string.h>
#include <stddef.h>
#include <sys/prctl.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <new>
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

inline uint64_t ld_acq(uint64_t addr) { return __atomic_load_n((const uint64_t*) (uintptr_t) addr, __ATOMIC_ACQUIRE); }

// formhp-runwake-1109: an eventfd write that is complete or, when the counter is saturated, already a pending wake (EAGAIN is the reader's backlog)
inline bool wake_write(int fd, uint64_t v)
{
    for (;;) {
        const ssize_t w = write(fd, &v, sizeof(v));
        if (w == (ssize_t) sizeof(v)) return true;
        if (w < 0 && errno == EINTR) continue;
        return false;
    }
}

// formhp-runwake-1109 review B1: the engine rings the TP peers' doorbells (one non-blocking datagram each; a full / absent peer is counted, never an error)
inline void door_ring(FormhpRlDoor* d)
{
    if (d == nullptr) return;
    const int n = __atomic_load_n(&d->n, __ATOMIC_ACQUIRE);
    const int fd = d->fd;
    if (n <= 0 || fd < 0) return;
    for (int i = 0; i < n && i < FORMHP_RL_DOOR_PEERS; ++i) {
        sockaddr_un sa;
        memset(&sa, 0, sizeof(sa));
        sa.sun_family = AF_UNIX;
        int len = d->len[i];
        if (len <= 0 || len > FORMHP_RL_DOOR_ADDR || len > (int) sizeof(sa.sun_path)) continue;
        memcpy(sa.sun_path, d->addr[i], (size_t) len);
        const unsigned char one = 1;
        const ssize_t r = sendto(fd, &one, 1, MSG_DONTWAIT | MSG_NOSIGNAL, (const sockaddr*) &sa, (socklen_t) (offsetof(sockaddr_un, sun_path) + (size_t) len));
        if (r == 1) {
            d->sent += 1;
        } else {
            d->failed += 1;
            if (d->first_errno == 0) d->first_errno = errno;
        }
    }
}

enum Counter {
    C_COMMANDS,
    C_RUNS,
    C_ROUNDS,
    C_DECLINES,
    C_ERRORS,
    C_SPINS,
    C_NAPS,
    C_TID,
    C_PINNED,
    C_SETUP_ERRNO,
    C_STREAM_OPS,
    C_GRAPHS,
    C_NATIVE,
    C_HOST,
    C_MAX_SPIN_NS,
    C_STOPPED,
    C_SWITCHES,
    C_WAKES,       // formhp-runwake-1109: wake-fd writes of the engine thread
    C_WAKE_FAIL,   // ... that failed (EAGAIN: the counter is saturated = a wake is pending anyway)
    C_N
};

struct Program {
    std::vector<FormhpRlOp> ops;
};

struct Cmd {
    int32_t program = -1;
    uint64_t round = 0;
    int32_t run = 0;
    uint64_t t_submit = 0;
};

// the outcome of one op: 0 ok, FORMHP_RL_DECLINE (gate), else an error code
struct SpinStat {
    uint64_t spins = 0, naps = 0;
};

struct Engine {
    FormhpRlCfg cfg;
    FormhpRlOps ops;
    Program progs[FORMHP_RL_MAX_PROGRAMS];
    std::mutex mu;
    std::condition_variable cv_cmd, cv_done, cv_ready;
    bool has_cmd = false, has_result = false, busy = false, stop = false, ready = false;
    int setup_rc = 0;
    char setup_err[160] = {0};
    Cmd cmd;
    FormhpRlResult result;
    std::thread th;
    std::atomic<uint64_t> ctr[C_N];
    std::atomic<uint64_t> stop_round{0};
    std::atomic<uint64_t> next_round{0};
    std::atomic<int> halt{0};
    std::atomic<int> wake_fd{-1};  // formhp-runwake-1109: the eventfd the scheduler's poller holds (-1 = off)
    std::atomic<uint64_t> door{0}; // formhp-runwake-1109 review B1: the process's FormhpRlDoor (the TP peers' doorbells), 0 = none
    // S-E1 B2/B4: the pending program switch (pid + 1, 0 = none; round / flags published before it), the running program, the last switch's round + 1
    std::atomic<uint64_t> sw_pid1{0};
    std::atomic<uint64_t> sw_round{0};
    std::atomic<uint64_t> sw_flags{0};
    std::atomic<int32_t> cur_prog{-1};
    std::atomic<uint64_t> sw_done{0};
    std::mutex trace_mu;
    FormhpRlTrace trace[FORMHP_RL_TRACE];
    uint64_t trace_n = 0;  // records written so far (the ring holds the last FORMHP_RL_TRACE)
    // formhp-statusseite-1109: the live status page (formhp_statuspage.h). sp = the mapped page (null = off); everything below sp_n is the
    // ENGINE THREAD's own (attach / detach only while the engine is idle -- the command hand-over under `mu` orders them)
    std::atomic<uint8_t*> sp{nullptr};
    uint64_t sp_n = 0;       // the next record index (= the page's head at attach)
    uint64_t sp_eseq = 0;    // the engine block's last even sequence value
    uint64_t sp_runs = 0;
    struct SpHist {
        uint64_t round;
        uint32_t bs;
        uint8_t ok;      // the round completed (its slot is published by its own seq write)
        uint8_t issued;  // the round queued stream work (OK or ERROR; a declined round issued nothing)
        uint8_t used;    // written since attach
        uint8_t pad;
    };
    static constexpr uint32_t SP_HIST = 8;  // > the largest lag the gate allows (lag < ring <= 8 in practice; a larger lag reads no accept)
    SpHist sp_hist[SP_HIST];
    uint32_t sp_phase = 0;   // the phase of the command / run in flight
    const FormhpRlSteadyGate* sp_gate = nullptr;  // the steady gate of the last recorded round (the run end's why)
    // the result ring the accept counts come from (formhp_cxx_tail.ResultRing: slot r % n, u64 seq = r + 1 at byte 0, int32 commit[] at off_commit)
    std::atomic<uint64_t> sp_ring_host{0}, sp_slot_bytes{0}, sp_ring_n{0}, sp_off_commit{0};
    // per program: its rows (bs) and kind (FORMHP_RL_PK_*), set by Python when it installs the program
    std::atomic<int32_t> meta_rows[FORMHP_RL_MAX_PROGRAMS];
    std::atomic<int32_t> meta_kind[FORMHP_RL_MAX_PROGRAMS];

    Engine(const FormhpRlCfg& c, const FormhpRlOps& o) : cfg(c), ops(o)
    {
        for (auto& x : ctr) x.store(0);
        for (auto& x : meta_rows) x.store(0);
        for (auto& x : meta_kind) x.store(0);
        memset(&result, 0, sizeof(result));
        memset(trace, 0, sizeof(trace));
        memset(sp_hist, 0, sizeof(sp_hist));
    }

    void bump(Counter c, uint64_t by = 1) { ctr[c].fetch_add(by, std::memory_order_relaxed); }

    // formhp-runwake-1109: one eventfd write (8 bytes, the kind's bit); the scheduler thread sleeps in a poller instead of polling on a tick
    void wake(uint64_t kind_bits)
    {
        const int fd = wake_fd.load(std::memory_order_relaxed);
        if (fd < 0) return;
        if (wake_write(fd, kind_bits)) bump(C_WAKES);
        else bump(C_WAKE_FAIL);
    }

    void bump_max(Counter c, uint64_t v)
    {
        uint64_t prev = ctr[c].load(std::memory_order_relaxed);
        while (v > prev && !ctr[c].compare_exchange_weak(prev, v)) {
        }
    }

    bool setup_thread()
    {
        ctr[C_TID].store((uint64_t) syscall(SYS_gettid));
        prctl(PR_SET_TIMERSLACK, 1000UL, 0, 0, 0);  // 1 us: a nap must not add the 50 us default to a hand-over
        if (cfg.n_cpus > 0) {
            cpu_set_t set;
            CPU_ZERO(&set);
            for (int i = 0; i < cfg.n_cpus && i < FORMHP_RL_MAX_CPUS; ++i) CPU_SET(cfg.cpus[i], &set);
            if (pthread_setaffinity_np(pthread_self(), sizeof(set), &set) != 0) {
                ctr[C_SETUP_ERRNO].store((uint64_t) (errno ? errno : EINVAL));
                snprintf(setup_err, sizeof(setup_err), "pthread_setaffinity_np failed (errno %d)", errno ? errno : EINVAL);
                return false;
            }
            ctr[C_PINNED].store(1);
        }
        if (ops.ctx_set_current != nullptr) {
            const int rc = ops.ctx_set_current(cfg.ctx);
            if (rc != 0) {
                setup_rc = rc;
                snprintf(setup_err, sizeof(setup_err), "cuCtxSetCurrent returned %d", rc);
                return false;
            }
        }
        return true;
    }

    uint64_t slot_off(const FormhpRlOp& op, uint64_t round) const
    {
        const bool own = op.user != 0 && op.kind != FORMHP_RL_OP_NATIVE && op.kind != FORMHP_RL_OP_HOST && op.kind != FORMHP_RL_OP_GATE;
        const uint64_t ring = own ? op.user : cfg.ring;
        const uint64_t r = (uint64_t) ((int64_t) round + (int64_t) op.shift);  // wraps like the device's own u64 round words
        return (r % ring) * op.ring_stride;
    }

    // the host waits for a mapped u64 written by the card (the round's published sequence word, a layer flag, ...). Spin (pause)
    // spin_ns, then nap; the liveness event (n, may be 0) is queried every 64 spins and after every nap: an event that completed
    // while the value never came is an error (the program waited for a word nothing will write -- never a hang).
    int spin64(uint64_t addr, uint64_t want, void* live, SpinStat& st)
    {
        if (ld_acq(addr) >= want) return 0;
        const uint64_t t0 = now_ns();
        uint64_t clk = t0;
        uint32_t k = 0;
        bool check = false;
        for (;;) {
            if (ld_acq(addr) >= want) break;
            if (check || (++k & 63u) == 0u) {
                check = false;
                clk = now_ns();
                if (live != nullptr) {
                    const int q = ops.event_query(live);
                    if (q == 0) {
                        if (ld_acq(addr) >= want) break;
                        return -1001;  // the card finished everything recorded before the event and the word is not there
                    }
                    if (q != ops.not_ready) return q;
                }
                if (cfg.spin_timeout_ns != 0 && clk - t0 > cfg.spin_timeout_ns) return -1002;
            }
            const uint64_t idle = clk - t0;
            if (idle < cfg.spin_ns) {
                ++st.spins;
                cpu_relax();
            } else {
                ++st.naps;
                sleep_ns(idle >= cfg.nap_grow_ns ? cfg.nap_max_ns : cfg.nap_ns);
                check = true;
            }
        }
        bump_max(C_MAX_SPIN_NS, now_ns() - t0);
        return 0;
    }

    // one op; `first` = the first round of this command / run. formhp-runwake-1109: an op flagged FORMHP_RL_F_WAKE that ran and succeeded wakes the scheduler
    int exec_op(const FormhpRlOp& op, uint64_t round, bool first, SpinStat& st, FormhpRlTrace& tr)
    {
        if ((op.flags & FORMHP_RL_F_FIRST_ONLY) && !first) return 0;
        if ((op.flags & FORMHP_RL_F_SKIP_FIRST) && first) return 0;
        const int rc = exec_op_run(op, round, st, tr);
        if (rc == 0 && (op.flags & FORMHP_RL_F_WAKE)) wake(FORMHP_RL_WAKE_PUB);
        return rc;
    }

    int exec_op_run(const FormhpRlOp& op, uint64_t round, SpinStat& st, FormhpRlTrace& tr)
    {
        const uint64_t a = op.a + ((op.flags & FORMHP_RL_F_RING_A) ? slot_off(op, round) : 0ull);
        const uint64_t b = op.b + ((op.flags & FORMHP_RL_F_RING_B) ? slot_off(op, round) : 0ull);
        const uint64_t val = (op.flags & FORMHP_RL_F_ROUND_VALUE) ? round + op.b : op.b;
        void* s = cfg.stream;
        switch (op.kind) {
            case FORMHP_RL_OP_NOP:
            case FORMHP_RL_OP_STAMP: return 0;
            case FORMHP_RL_OP_H2D: bump(C_STREAM_OPS); return ops.htod(a, b, (size_t) op.n, s);
            case FORMHP_RL_OP_D2H: bump(C_STREAM_OPS); return ops.dtoh(a, b, (size_t) op.n, s);
            case FORMHP_RL_OP_D2D: bump(C_STREAM_OPS); return ops.dtod(a, b, (size_t) op.n, s);
            case FORMHP_RL_OP_MEMSET32: bump(C_STREAM_OPS); return ops.memset32(a, (unsigned int) op.b, (size_t) op.n, s);
            case FORMHP_RL_OP_GRAPH: bump(C_GRAPHS); return ops.graph_launch((void*) (uintptr_t) a, s);
            case FORMHP_RL_OP_NATIVE: {
                bump(C_NATIVE);
                formhp_rl_native_fn fn = (formhp_rl_native_fn) (uintptr_t) op.a;
                return fn((void*) (uintptr_t) b, op.user, round, s);
            }
            case FORMHP_RL_OP_HOST:
            case FORMHP_RL_OP_GATE: {
                bump(C_HOST);
                formhp_rl_host_fn fn = (formhp_rl_host_fn) (uintptr_t) op.a;
                const uint64_t t0 = now_ns();
                const int rc = fn((void*) (uintptr_t) b, op.user, round);
                tr.host_ns += now_ns() - t0;
                if (rc == FORMHP_RL_DECLINE && op.kind == FORMHP_RL_OP_HOST) return -1003;  // only a GATE may decline
                return rc;
            }
            case FORMHP_RL_OP_RECORD: bump(C_STREAM_OPS); return ops.event_record((void*) (uintptr_t) a, s);
            case FORMHP_RL_OP_WAIT_EVENT: bump(C_STREAM_OPS); return ops.stream_wait_event(s, (void*) (uintptr_t) a, 0u);
            case FORMHP_RL_OP_WRITE64: bump(C_STREAM_OPS); return ops.write64(s, a, val, 0u);
            case FORMHP_RL_OP_SPIN64: {
                const uint64_t t0 = now_ns();
                const int rc = spin64(a, val, (void*) (uintptr_t) op.n, st);
                tr.spin_ns += now_ns() - t0;
                return rc;
            }
            case FORMHP_RL_OP_SYNC: {
                const uint64_t t0 = now_ns();
                const int rc = ops.event_synchronize((void*) (uintptr_t) a);
                tr.spin_ns += now_ns() - t0;
                return rc;
            }
            case FORMHP_RL_OP_STAGE64:
                __atomic_store_n((uint64_t*) (uintptr_t) a, val, __ATOMIC_RELEASE);
                return 0;
            default: return -1004;
        }
    }

    void put_trace(const FormhpRlTrace& tr, uint32_t status = FHPSP_ST_OK, const FormhpRlSteadyGate* g = nullptr)
    {
        {
            std::lock_guard<std::mutex> lk(trace_mu);
            trace[trace_n % FORMHP_RL_TRACE] = tr;
            ++trace_n;
        }
        uint8_t* page = sp.load(std::memory_order_acquire);
        if (page != nullptr) put_status(page, tr, status, g);
    }

    // formhp-statusseite-1109: the round's record on the status page -- plain loads of what the round already computed (the trace, the
    // program's rows, the steady gate's rows / masks / why, the result ring slot the gate itself read this round) and 18 aligned stores.
    // No lock, no syscall, no clock read, no allocation, no Python (tests/.../test_formhp_statusseite_1109.py pins the token list).
    void put_status(uint8_t* page, const FormhpRlTrace& tr, uint32_t status, const FormhpRlSteadyGate* g)
    {
        const int32_t pid = tr.program;
        const bool pid_ok = pid >= 0 && pid < FORMHP_RL_MAX_PROGRAMS;
        uint32_t bs = pid_ok ? (uint32_t) meta_rows[pid].load(std::memory_order_relaxed) : 0u;
        uint32_t live = 0, retired = 0, why = 0, lag = 1;
        sp_gate = g;
        if (g != nullptr) {
            const int32_t rows = g->rows < 0 ? 0 : (g->rows > FORMHP_RL_GATE_MAX_ROWS ? FORMHP_RL_GATE_MAX_ROWS : g->rows);
            bs = (uint32_t) rows;
            live = (uint32_t) (g->live_mask ? g->live_mask : ((1ull << rows) - 1ull));
            retired = (uint32_t) __atomic_load_n(&g->retired, __ATOMIC_RELAXED);
            lag = g->lag >= 1 ? (uint32_t) g->lag : 1u;
            if (status == FHPSP_ST_DECLINED) why = (uint32_t) g->why;
        }
        // the accept of the round `lag` records back (its slot is published: seq == round + 1; the gate of THIS round read the same slot)
        uint64_t acc_round = ~0ull, acc = 0;
        uint32_t acc_sum = 0, acc_rows = 0;
        const uint64_t rh = sp_ring_host.load(std::memory_order_acquire);
        const uint64_t rn = sp_ring_n.load(std::memory_order_relaxed);
        if (rh != 0 && rn != 0 && lag < SP_HIST && sp_n >= lag) {
            const SpHist& h = sp_hist[(sp_n - lag) % SP_HIST];
            // review-statusseite-1109: the ring's writer (the card) has no odd mark, so "seq == round + 1 before and after" does not exclude a
            // half-written slot in two cases: (a) a round issued AFTER h (the records between h and this one, and this round itself) on the
            // same slot overwrites the counts before its own seq; (b) an issue of the SAME round BEFORE h (a failed self-test rolls the mapper
            // epoch back and the next command takes the same round) left seq == h.round + 1 behind while h itself may still be writing.
            // Either within the window (SP_HIST - 1 records; declined rounds issued nothing) -> no accept for this record. In a RUN (rounds
            // contiguous, lag < ring) neither happens: it is always the slot the gate of this round has read.
            const uint64_t hs = h.round % rn;
            bool alias = status != FHPSP_ST_DECLINED && (tr.round % rn) == hs;
            for (uint32_t k = 1; k < SP_HIST && k <= sp_n && !alias; ++k) {
                if (k == lag) continue;
                const SpHist& o = sp_hist[(sp_n - k) % SP_HIST];
                if (!o.used || !o.issued) continue;
                alias = k < lag ? (o.round % rn) == hs : o.round == h.round;
            }
            if (h.ok && !alias) {
                const uint64_t base = rh + (h.round % rn) * sp_slot_bytes.load(std::memory_order_relaxed);
                const uint64_t* seqw = (const uint64_t*) (uintptr_t) base;
                if (__atomic_load_n(seqw, __ATOMIC_ACQUIRE) == h.round + 1) {
                    const int32_t* commit = (const int32_t*) (uintptr_t) (base + sp_off_commit.load(std::memory_order_relaxed));
                    const uint32_t rows = h.bs < 8u ? h.bs : 8u;
                    for (uint32_t r = 0; r < rows; ++r) {
                        const int32_t c = __atomic_load_n(&commit[r], __ATOMIC_RELAXED);
                        const uint32_t cc = c < 0 ? 0u : (c > 255 ? 255u : (uint32_t) c);
                        acc |= (uint64_t) cc << (8 * r);
                        acc_sum += cc;
                    }
                    // a later round on the same slot (COMMAND rounds may jump) would have moved the word: then no accept. The acquire fence
                    // keeps the commit loads ahead of the second seq load (Boehm's reader; a compiler barrier on x86)
                    __atomic_thread_fence(__ATOMIC_ACQUIRE);
                    if (__atomic_load_n(seqw, __ATOMIC_ACQUIRE) == h.round + 1) {
                        acc_round = h.round;
                        acc_rows = rows;
                    } else {
                        acc = 0;
                        acc_sum = 0;
                    }
                }
            }
        }
        SpHist& mine = sp_hist[sp_n % SP_HIST];
        mine.round = tr.round;
        mine.bs = bs;
        mine.ok = status == FHPSP_ST_OK ? 1u : 0u;
        mine.issued = status != FHPSP_ST_DECLINED ? 1u : 0u;
        mine.used = 1u;
        const uint64_t v[FHPSP_R_WORDS - 1] = {
            tr.round,
            tr.t_begin_ns,
            tr.wall_ns,
            tr.spin_ns,
            tr.host_ns,
            (uint64_t) (uint32_t) tr.program | ((uint64_t) (uint32_t) tr.ops << 32),
            (uint64_t) (sp_phase & 0xFFFFu) | ((uint64_t) (status & 0xFFFFu) << 16) | ((uint64_t) bs << 32),
            acc_round,
            acc,
            (uint64_t) acc_sum | ((uint64_t) acc_rows << 32),
            (uint64_t) live | ((uint64_t) retired << 32),
            tr.slow_ns,
            (uint64_t) (uint32_t) tr.slow_op | ((uint64_t) (uint32_t) tr.slow_kind << 32),
            (uint64_t) why << 32,
            // tuisignal-1109 S2: the composition generation of the gate (the low 32 bits) next to lag -- ONE plain load, no other work; a COMMAND round
            // (no gate) writes 0. The reader pairs it with the seat block Python wrote at the composition event
            (uint64_t) lag | ((uint64_t) (g != nullptr ? (uint32_t) __atomic_load_n(&g->gen, __ATOMIC_RELAXED) : 0u) << 32),
        };
        fhpsp_put(page, sp_n, v, 0, 0u);
        ++sp_n;
    }

    // the engine block at a command's / run's begin (state RUN / COMMAND) and end (IDLE + how it ended); once per command / run, not per round
    void put_engine(uint32_t state, int32_t program, uint64_t first_round, const FormhpRlResult* end, const FormhpRlSteadyGate* g, uint64_t t_ns)
    {
        uint8_t* page = sp.load(std::memory_order_acquire);
        if (page == nullptr) return;
        if (state == FHPSP_STATE_RUN || state == FHPSP_STATE_COMMAND) ++sp_runs;
        const uint64_t* old = fhpsp_word(page, FHPSP_OFF_ENGINE);
        uint64_t v[FHPSP_E_WORDS - 1];
        for (int i = 1; i < FHPSP_E_WORDS; ++i) v[i - 1] = old[i];  // the last end stays while a new run goes on
        v[FHPSP_E_STATE - 1] = (uint64_t) state | ((uint64_t) (uint32_t) program << 32);
        v[FHPSP_E_SINCE - 1] = t_ns;
        v[FHPSP_E_FIRST - 1] = first_round;
        v[FHPSP_E_RUNS - 1] = sp_runs;
        if (end != nullptr) {
            const uint32_t why = (end->status == FORMHP_RL_DECLINED && g != nullptr) ? (uint32_t) g->why : 0u;
            v[FHPSP_E_END - 1] = (uint64_t) (uint32_t) end->status | ((uint64_t) why << 32);
            v[FHPSP_E_END_ROUND - 1] = end->round;
            v[FHPSP_E_END_ROUNDS - 1] = end->rounds;
            v[FHPSP_E_END_T - 1] = t_ns;
            v[FHPSP_E_WHY_ROW - 1] = (end->status == FORMHP_RL_DECLINED && g != nullptr) ? (uint64_t) g->why_row : 0ull;
            v[FHPSP_E_WHY_VALUE - 1] = (end->status == FORMHP_RL_DECLINED && g != nullptr) ? (uint64_t) g->why_value : 0ull;
            v[FHPSP_E_ERROR - 1] = (uint64_t) (uint32_t) end->error_code | ((uint64_t) (uint32_t) end->error_op << 32);
        }
        fhpsp_put_engine(page, sp_eseq, v);
        sp_eseq += 2;
    }

    // one round of program p. Returns FORMHP_RL_OK, FORMHP_RL_DECLINE (a gate before the first stream op) or an error (r filled).
    int round_once(const Program& p, int32_t pid, uint64_t round, bool first, FormhpRlResult& r)
    {
        FormhpRlTrace tr;
        memset(&tr, 0, sizeof(tr));
        tr.round = round;
        tr.program = pid;
        tr.t_begin_ns = now_ns();
        tr.slow_op = -1;
        SpinStat st;
        bool issued = false;  // a stream op of this round is queued: a later gate may no longer decline it away
        const FormhpRlSteadyGate* gate = nullptr;  // formhp-statusseite-1109: the round's built-in steady gate (rows, masks, why for the page)
        const int n = (int) p.ops.size();
        for (int i = 0; i < n; ++i) {
            const FormhpRlOp& op = p.ops[(size_t) i];
            if (op.kind == FORMHP_RL_OP_GATE && op.a == (uint64_t) (uintptr_t) &formhp_rl_gate_steady)
                gate = (const FormhpRlSteadyGate*) (uintptr_t) op.b;
            const bool timed = op.kind != FORMHP_RL_OP_SPIN64 && op.kind != FORMHP_RL_OP_SYNC;  // review s27 L1: no clock for a wait op
            const uint64_t t_op = timed ? now_ns() : 0;
            const int rc = exec_op(op, round, first, st, tr);
            if (timed) {  // §27: the slowest issue op of the round
                const uint64_t d_op = now_ns() - t_op;
                if (op.kind >= 0 && op.kind < 16) {  // §31: issue time per op kind
                    const uint64_t k = (uint64_t) tr.kind_us[op.kind] + d_op / 1000ull;
                    tr.kind_us[op.kind] = k > 0xFFFFFFFFull ? 0xFFFFFFFFu : (uint32_t) k;
                }
                if (d_op > tr.slow_ns) {
                    tr.slow_ns = d_op;
                    tr.slow_op = i;
                    tr.slow_kind = op.kind;
                }
            }
            if (op.tag > 0 && op.tag < FORMHP_RL_MAX_TAGS) {
                const uint64_t d = now_ns() - tr.t_begin_ns;
                tr.tag_ns[op.tag] = d > 0xFFFFFFFFull ? 0xFFFFFFFFu : (uint32_t) d;
            }
            if (rc == FORMHP_RL_REDO && op.kind == FORMHP_RL_OP_HOST) {
                // S-E1 step 3: the COMMIT op asked for a program switch at THIS round; nothing of the round may be queued yet (the op is ahead of every stream op)
                if (!issued) return FORMHP_RL_REDO;
                r.status = FORMHP_RL_ERROR;
                r.round = round;
                r.error_op = i;
                r.error_kind = op.kind;
                r.error_code = FORMHP_RL_E_COMMIT_REDO;
                return FORMHP_RL_E_COMMIT_REDO;
            }
            if (rc == FORMHP_RL_DECLINE && op.kind == FORMHP_RL_OP_GATE) {
                if (issued) {  // a gate behind a stream op cannot take its round back: a program error, named
                    r.status = FORMHP_RL_ERROR;
                    r.round = round;
                    r.error_op = i;
                    r.error_kind = op.kind;
                    r.error_code = -1005;
                    return -1005;
                }
                r.gate_op = i;
                r.round = round;
                r.spins += st.spins;
                r.naps += st.naps;
                tr.ops = i + 1;  // review s27 M1: a declined round is traced too (its slow op names a gate that stalled)
                tr.wall_ns = now_ns() - tr.t_begin_ns;
                put_trace(tr, FHPSP_ST_DECLINED, gate);
                return FORMHP_RL_DECLINE;
            }
            if (rc != 0) {
                r.status = FORMHP_RL_ERROR;
                r.round = round;
                r.error_op = i;
                r.error_kind = op.kind;
                r.error_code = rc;
                r.spins += st.spins;
                r.naps += st.naps;
                bump(C_SPINS, st.spins);
                bump(C_NAPS, st.naps);
                tr.ops = i + 1;  // review s27 M1: a failed round is traced too
                tr.wall_ns = now_ns() - tr.t_begin_ns;
                put_trace(tr, FHPSP_ST_ERROR, gate);
                return rc;
            }
            if (op.kind != FORMHP_RL_OP_HOST && op.kind != FORMHP_RL_OP_GATE && op.kind != FORMHP_RL_OP_SPIN64 &&
                op.kind != FORMHP_RL_OP_SYNC && op.kind != FORMHP_RL_OP_STAMP && op.kind != FORMHP_RL_OP_NOP &&
                op.kind != FORMHP_RL_OP_STAGE64)
                issued = true;
        }
        tr.ops = n;
        tr.wall_ns = now_ns() - tr.t_begin_ns;
        r.spins += st.spins;
        r.naps += st.naps;
        bump(C_SPINS, st.spins);
        bump(C_NAPS, st.naps);
        bump(C_ROUNDS);
        put_trace(tr, FHPSP_ST_OK, gate);
        return FORMHP_RL_OK;
    }

    FormhpRlResult execute(const Cmd& c)
    {
        FormhpRlResult r;
        memset(&r, 0, sizeof(r));
        r.program = c.program;
        r.first_round = c.round;
        r.t_submit_ns = c.t_submit;
        r.t_begin_ns = now_ns();
        r.gate_op = -1;
        r.error_op = -1;
        if (setup_rc != 0) {
            r.status = FORMHP_RL_ERROR;
            r.error_code = setup_rc;
            r.t_end_ns = now_ns();
            return r;
        }
        if (cfg.order_event != nullptr) {
            const int rc = ops.stream_wait_event(cfg.stream, cfg.order_event, 0u);
            if (rc != 0) {
                r.status = FORMHP_RL_ERROR;
                r.error_code = rc;
                r.error_kind = FORMHP_RL_OP_WAIT_EVENT;
                r.t_end_ns = now_ns();
                return r;
            }
        }
        const Program* pp = &progs[c.program];
        int32_t pid = c.program;
        cur_prog.store(pid, std::memory_order_release);
        // formhp-statusseite-1109: the phase of this command / run's records + the engine block (once per command / run)
        sp_phase = c.run ? FHPSP_PHASE_DECODE_RUN
                         : (meta_kind[c.program].load(std::memory_order_relaxed) == FORMHP_RL_PK_DECODE ? FHPSP_PHASE_DECODE_CMD : FHPSP_PHASE_OTHER_CMD);
        sp_gate = nullptr;
        put_engine(c.run ? FHPSP_STATE_RUN : FHPSP_STATE_COMMAND, c.program, c.round, nullptr, nullptr, r.t_begin_ns);
        // (230v7j review, residual risk: the switch word is cleared by formhp_rl_submit -- on the SUBMITTING thread, before the command is visible -- not here: a switch asked by Python
        // right after the submit, before this thread took the command, used to be wiped here and stayed open for the whole RUN (switch_unseen))
        uint64_t round = c.round;
        bool first = true;
        int redo = 0;
        for (;;) {
            if (c.run) {
                const uint64_t sp = sw_pid1.load(std::memory_order_acquire);
                if (sp != 0 && round >= sw_round.load(std::memory_order_relaxed)) {
                    // S-E1: the composition changes HERE, at the head of a round, without a RUN end (the program was installed before the word was set)
                    const int32_t np = (int32_t) (sp - 1);
                    if (np < 0 || np >= FORMHP_RL_MAX_PROGRAMS || progs[np].ops.empty()) {
                        r.status = FORMHP_RL_ERROR;
                        r.round = round;
                        r.error_code = -1007;
                        break;
                    }
                    if ((sw_flags.load(std::memory_order_relaxed) & 1u) != 0 && cfg.order_event != nullptr) {
                        const int rc = ops.stream_wait_event(cfg.stream, cfg.order_event, 0u);
                        if (rc != 0) {
                            r.status = FORMHP_RL_ERROR;
                            r.round = round;
                            r.error_code = rc;
                            r.error_kind = FORMHP_RL_OP_WAIT_EVENT;
                            break;
                        }
                    }
                    pp = &progs[np];
                    pid = np;
                    first = true;
                    cur_prog.store(np, std::memory_order_release);
                    sw_done.store(round + 1, std::memory_order_release);
                    sw_pid1.store(0, std::memory_order_release);
                    bump(C_SWITCHES);
                }
            }
            const Program& p = *pp;
            if (c.run) {
                if (halt.load(std::memory_order_acquire) != 0) {
                    r.status = FORMHP_RL_STOPPED;
                    bump(C_STOPPED);
                    break;
                }
                if (round >= stop_round.load(std::memory_order_acquire)) {
                    r.status = FORMHP_RL_DONE;
                    break;
                }
            }
            const int rc = round_once(p, pid, round, first, r);
            if (rc == FORMHP_RL_REDO) {
                // the switch word is set (formhp_rl_switch from the commit op): go back to the head of the loop, which installs the successor for this round.
                // Without a pending switch a redo would spin: two in a row is a program error, named
                if (++redo > 2 || sw_pid1.load(std::memory_order_acquire) == 0) {
                    r.status = FORMHP_RL_ERROR;
                    r.round = round;
                    r.error_code = FORMHP_RL_E_COMMIT_REDO;
                    r.error_kind = FORMHP_RL_OP_HOST;
                    break;
                }
                continue;
            }
            redo = 0;
            if (rc == FORMHP_RL_DECLINE) {
                r.status = FORMHP_RL_DECLINED;
                bump(C_DECLINES);
                break;
            }
            if (rc != FORMHP_RL_OK) break;  // r.status = ERROR
            ++r.rounds;
            ++round;
            next_round.store(round, std::memory_order_release);
            first = false;
            if (!c.run) {
                r.status = FORMHP_RL_DONE;
                break;
            }
        }
        if (r.status == FORMHP_RL_ERROR) bump(C_ERRORS);
        r.t_end_ns = now_ns();
        put_engine(FHPSP_STATE_IDLE, pid, c.round, &r, sp_gate, r.t_end_ns);
        return r;
    }

    void run()
    {
        const bool ok = setup_thread();
        {
            std::lock_guard<std::mutex> lk(mu);
            ready = true;
            if (!ok && setup_rc == 0) setup_rc = -1;
        }
        cv_ready.notify_all();
        for (;;) {
            Cmd c;
            {
                std::unique_lock<std::mutex> lk(mu);
                cv_cmd.wait(lk, [&] { return has_cmd || stop; });
                if (!has_cmd) return;
                c = cmd;
                has_cmd = false;
            }
            const FormhpRlResult r = execute(c);
            {
                std::lock_guard<std::mutex> lk(mu);
                result = r;
                has_result = true;
            }
            cv_done.notify_all();
            if (c.run) {   // formhp-runwake-1109: a RUN's end, after the result is readable (``wait(0)`` finds it); a COMMAND's caller waits itself
                wake(FORMHP_RL_WAKE_END);
                door_ring((FormhpRlDoor*) (uintptr_t) door.load(std::memory_order_relaxed));   // review B1: the peers' ranks meet this end in their broadcast
            }
        }
    }
};

bool op_ok(const FormhpRlOp& op, const FormhpRlCfg& cfg)
{
    if (op.kind < 0 || op.kind >= FORMHP_RL_OP_KINDS) return false;
    if ((op.flags & (FORMHP_RL_F_RING_A | FORMHP_RL_F_RING_B)) && op.ring_stride == 0) return false;
    if ((op.flags & FORMHP_RL_F_FIRST_ONLY) && (op.flags & FORMHP_RL_F_SKIP_FIRST)) return false;
    if (op.tag < 0 || op.tag >= FORMHP_RL_MAX_TAGS) return false;
    (void) cfg;
    switch (op.kind) {
        case FORMHP_RL_OP_H2D:
        case FORMHP_RL_OP_D2H:
        case FORMHP_RL_OP_D2D: return op.a != 0 && op.b != 0 && op.n != 0;
        case FORMHP_RL_OP_MEMSET32: return op.a != 0 && (op.a & 3u) == 0 && op.n != 0;
        case FORMHP_RL_OP_GRAPH:
        case FORMHP_RL_OP_NATIVE:
        case FORMHP_RL_OP_HOST:
        case FORMHP_RL_OP_GATE:
        case FORMHP_RL_OP_RECORD:
        case FORMHP_RL_OP_WAIT_EVENT:
        case FORMHP_RL_OP_SYNC: return op.a != 0;
        case FORMHP_RL_OP_WRITE64:
        case FORMHP_RL_OP_SPIN64:
        case FORMHP_RL_OP_STAGE64: return op.a != 0 && (op.a & 7u) == 0;
        default: return true;
    }
}

// formhp-statusseite-1109: the page says CLOSED and the engine writes no more (the engine thread idle or joined)
void status_detach(Engine* e)
{
    uint8_t* cur = e->sp.load(std::memory_order_acquire);
    if (cur == nullptr) return;
    e->put_engine(FHPSP_STATE_CLOSED, -1, 0, nullptr, nullptr, now_ns());
    uint64_t* flags = fhpsp_word(cur, FHPSP_OFF_FLAGS);
    __atomic_store_n(flags, (__atomic_load_n(flags, __ATOMIC_RELAXED) & ~FHPSP_FLAG_ATTACHED) | FHPSP_FLAG_CLOSED, __ATOMIC_RELEASE);
    e->sp.store(nullptr, std::memory_order_release);
}

}  // namespace

extern "C" {

void* formhp_rl_create(const FormhpRlCfg* cfg, const FormhpRlOps* ops, char* err, int errlen)
{
    auto say = [&](const char* m) {
        if (err != nullptr && errlen > 0) snprintf(err, (size_t) errlen, "%s", m);
    };
    if (cfg == nullptr || ops == nullptr) {
        say("null cfg / ops");
        return nullptr;
    }
    if (ops->graph_launch == nullptr || ops->event_record == nullptr || ops->event_query == nullptr || ops->event_synchronize == nullptr ||
        ops->stream_wait_event == nullptr || ops->htod == nullptr || ops->dtoh == nullptr || ops->dtod == nullptr ||
        ops->memset32 == nullptr || ops->write64 == nullptr) {
        say("a driver entry point is null");
        return nullptr;
    }
    if (cfg->ring < 2 || cfg->n_cpus < 0 || cfg->n_cpus > FORMHP_RL_MAX_CPUS || cfg->nap_ns == 0 || cfg->nap_max_ns < cfg->nap_ns) {
        say("ring < 2 / cpu count / nap out of range");
        return nullptr;
    }
    Engine* e = new (std::nothrow) Engine(*cfg, *ops);
    if (e == nullptr) {
        say("out of memory");
        return nullptr;
    }
    try {
        e->th = std::thread([e] { e->run(); });
    } catch (...) {
        delete e;
        say("std::thread failed");
        return nullptr;
    }
    std::unique_lock<std::mutex> lk(e->mu);
    e->cv_ready.wait(lk, [&] { return e->ready; });
    if (e->setup_rc != 0) {
        say(e->setup_err[0] ? e->setup_err : "engine thread setup failed");
        e->stop = true;
        lk.unlock();
        e->cv_cmd.notify_all();
        e->th.join();
        delete e;
        return nullptr;
    }
    return e;
}

int formhp_rl_set_program(void* h, int32_t id, const FormhpRlOp* ops, int32_t n_ops)
{
    Engine* e = (Engine*) h;
    if (e == nullptr) return FORMHP_RL_E_CLOSED;
    if (id < 0 || id >= FORMHP_RL_MAX_PROGRAMS || n_ops < 0 || n_ops > FORMHP_RL_MAX_OPS || (n_ops > 0 && ops == nullptr))
        return FORMHP_RL_E_ARGS;
    for (int i = 0; i < n_ops; ++i)
        if (!op_ok(ops[i], e->cfg)) return FORMHP_RL_E_ARGS;
    std::lock_guard<std::mutex> lk(e->mu);
    if (e->busy) return FORMHP_RL_E_BUSY;
    e->progs[id].ops.assign(ops, ops + n_ops);
    return 0;
}

int formhp_rl_set_program_live(void* h, int32_t id, const FormhpRlOp* ops, int32_t n_ops)
{
    Engine* e = (Engine*) h;
    if (e == nullptr) return FORMHP_RL_E_CLOSED;
    if (id < 0 || id >= FORMHP_RL_MAX_PROGRAMS || n_ops < 0 || n_ops > FORMHP_RL_MAX_OPS || (n_ops > 0 && ops == nullptr))
        return FORMHP_RL_E_ARGS;
    for (int i = 0; i < n_ops; ++i)
        if (!op_ok(ops[i], e->cfg)) return FORMHP_RL_E_ARGS;
    std::lock_guard<std::mutex> lk(e->mu);
    // the engine thread reads progs[cur] and progs[pending target] without the mutex: never replace those two
    if (e->busy) {
        // review H2 (review 07.11.): the engine's switch writes cur_prog, THEN clears sw_pid1 -- read them in the OPPOSITE order (pending word first): a switch landing
        // between the two reads shows up as the pending target or already as the running program, never as neither
        const int64_t pend = (int64_t) e->sw_pid1.load(std::memory_order_acquire);
        const int32_t cur = e->cur_prog.load(std::memory_order_acquire);
        if (id == cur || (int64_t) id + 1 == pend) return FORMHP_RL_E_BUSY;
    }
    e->progs[id].ops.assign(ops, ops + n_ops);
    return 0;
}

int formhp_rl_switch(void* h, int32_t id, uint64_t at_round, int32_t flags)
{
    Engine* e = (Engine*) h;
    if (e == nullptr) return FORMHP_RL_E_CLOSED;
    if (id < 0 || id >= FORMHP_RL_MAX_PROGRAMS) return FORMHP_RL_E_PROGRAM;
    // ONE critical section (review H2 rest + L1): the program check, the busy check and the three stores under the mutex set_program_live takes
    std::lock_guard<std::mutex> lk(e->mu);
    if (e->progs[id].ops.empty()) return FORMHP_RL_E_PROGRAM;
    if (e->sw_pid1.load(std::memory_order_acquire) != 0) return FORMHP_RL_E_BUSY;  // one switch at a time
    e->sw_done.store(0, std::memory_order_release);     // 230v7j: the previous switch's report ("round + 1") must not be read as THIS switch's (the engine sets it again when it takes it)
    e->sw_round.store(at_round, std::memory_order_relaxed);
    e->sw_flags.store((uint64_t) (uint32_t) flags, std::memory_order_relaxed);
    e->sw_pid1.store((uint64_t) id + 1ull, std::memory_order_release);  // last: the engine reads round / flags after it
    return 0;
}

uint64_t formhp_rl_switch_done(void* h)
{
    Engine* e = (Engine*) h;
    return e == nullptr ? 0ull : e->sw_done.load(std::memory_order_acquire);
}

int32_t formhp_rl_cur_program(void* h)
{
    Engine* e = (Engine*) h;
    return e == nullptr ? -1 : e->cur_prog.load(std::memory_order_acquire);
}

int formhp_rl_submit(void* h, int32_t id, uint64_t round, int32_t run)
{
    Engine* e = (Engine*) h;
    if (e == nullptr) return FORMHP_RL_E_CLOSED;
    if (id < 0 || id >= FORMHP_RL_MAX_PROGRAMS) return FORMHP_RL_E_PROGRAM;
    {
        std::lock_guard<std::mutex> lk(e->mu);
        if (e->stop) return FORMHP_RL_E_CLOSED;
        if (e->busy) return FORMHP_RL_E_BUSY;
        if (e->progs[id].ops.empty()) return FORMHP_RL_E_PROGRAM;
        e->cmd.program = id;
        e->cmd.round = round;
        e->cmd.run = run ? 1 : 0;
        e->cmd.t_submit = now_ns();
        if (run) {       // a RUN starts with no switch pending and none reported (the previous RUN's words); a switch asked after this call is kept
            e->sw_done.store(0, std::memory_order_release);
            e->sw_pid1.store(0, std::memory_order_release);
        }
        e->halt.store(0, std::memory_order_release);
        e->next_round.store(round, std::memory_order_release);
        e->has_cmd = true;
        e->busy = true;
    }
    e->bump(run ? C_RUNS : C_COMMANDS);
    e->cv_cmd.notify_one();
    return 0;
}

void formhp_rl_set_stop(void* h, uint64_t stop_round)
{
    Engine* e = (Engine*) h;
    if (e == nullptr) return;
    uint64_t prev = e->stop_round.load(std::memory_order_relaxed);
    while (stop_round > prev && !e->stop_round.compare_exchange_weak(prev, stop_round, std::memory_order_acq_rel)) {
    }
}

void formhp_rl_halt(void* h)
{
    Engine* e = (Engine*) h;
    if (e != nullptr) e->halt.store(1, std::memory_order_release);
}

uint64_t formhp_rl_next_round(void* h)
{
    Engine* e = (Engine*) h;
    return e == nullptr ? 0ull : e->next_round.load(std::memory_order_acquire);
}

int formhp_rl_wait(void* h, uint64_t timeout_ns, FormhpRlResult* out)
{
    Engine* e = (Engine*) h;
    if (e == nullptr) return 0;
    std::unique_lock<std::mutex> lk(e->mu);
    if (!e->cv_done.wait_for(lk, std::chrono::nanoseconds(timeout_ns), [&] { return e->has_result; })) return 0;
    if (out != nullptr) *out = e->result;
    e->has_result = false;
    e->busy = false;
    return 1;
}

int formhp_rl_trace(void* h, uint64_t from_round, FormhpRlTrace* out, int n)
{
    Engine* e = (Engine*) h;
    if (e == nullptr || out == nullptr || n <= 0) return 0;
    std::lock_guard<std::mutex> lk(e->trace_mu);
    const uint64_t have = e->trace_n < FORMHP_RL_TRACE ? e->trace_n : (uint64_t) FORMHP_RL_TRACE;
    int k = 0;
    for (uint64_t i = e->trace_n - have; i < e->trace_n && k < n; ++i) {
        const FormhpRlTrace& t = e->trace[i % FORMHP_RL_TRACE];
        if (t.round >= from_round) out[k++] = t;
    }
    return k;
}

int formhp_rl_stats(void* h, uint64_t* out, int n)
{
    Engine* e = (Engine*) h;
    if (e == nullptr || out == nullptr) return 0;
    const int m = n < (int) C_N ? n : (int) C_N;
    for (int i = 0; i < m; ++i) out[i] = e->ctr[i].load(std::memory_order_relaxed);
    return m;
}

void formhp_rl_destroy(void* h)
{
    Engine* e = (Engine*) h;
    if (e == nullptr) return;
    e->halt.store(1, std::memory_order_release);
    {
        std::lock_guard<std::mutex> lk(e->mu);
        e->stop = true;
    }
    e->cv_cmd.notify_all();
    if (e->th.joinable()) e->th.join();
    // formhp-statusseite-1109: the engine thread is gone -- the page says CLOSED (a TUI stops reading it) and keeps its records
    status_detach(e);
    delete e;
}

// ---- formhp-statusseite-1109: the live status page (formhp_statuspage.h) ------------------------------------------------------------------
int formhp_rl_status_attach(void* h, void* base, uint64_t bytes)
{
    Engine* e = (Engine*) h;
    if (e == nullptr) return FORMHP_RL_E_CLOSED;
    std::lock_guard<std::mutex> lk(e->mu);
    // the engine thread owns sp_n / sp_eseq / sp_hist: only while it is idle (destroy: after its join -- `ready` then stays, busy is false)
    if (e->busy) return FORMHP_RL_E_BUSY;
    uint8_t* cur = e->sp.load(std::memory_order_acquire);
    if (base == nullptr) {
        status_detach(e);
        return 0;
    }
    if (cur != nullptr) return FORMHP_RL_E_BUSY;
    uint8_t* p = (uint8_t*) base;
    const int rc = fhpsp_check(p, bytes);
    if (rc != 0) return FORMHP_RL_STATUS_E_PAGE + rc;
    // a page written before (an earlier engine of this process): continue its numbering; an odd engine word (a writer that died inside it) -> the next even
    e->sp_n = __atomic_load_n(fhpsp_word(p, FHPSP_OFF_HEAD), __ATOMIC_ACQUIRE);
    const uint64_t es = __atomic_load_n(fhpsp_word(p, FHPSP_OFF_ENGINE), __ATOMIC_ACQUIRE);
    e->sp_eseq = (es + 1ull) & ~1ull;
    e->sp_runs = __atomic_load_n(fhpsp_word(p, FHPSP_OFF_ENGINE) + FHPSP_E_RUNS, __ATOMIC_RELAXED);
    memset(e->sp_hist, 0, sizeof(e->sp_hist));
    e->sp_gate = nullptr;
    __atomic_store_n(fhpsp_word(p, FHPSP_OFF_TID), e->ctr[C_TID].load(std::memory_order_relaxed), __ATOMIC_RELAXED);
    __atomic_store_n(fhpsp_word(p, FHPSP_OFF_ATTACH_NS), now_ns(), __ATOMIC_RELAXED);
    __atomic_store_n(fhpsp_word(p, FHPSP_OFF_FLAGS), FHPSP_FLAG_ATTACHED, __ATOMIC_RELEASE);
    e->sp.store(p, std::memory_order_release);
    return 0;
}

void formhp_rl_status_ring(void* h, uint64_t ring_host, uint64_t slot_bytes, uint64_t ring_n, uint64_t off_commit)
{
    Engine* e = (Engine*) h;
    if (e == nullptr) return;
    e->sp_ring_host.store(0, std::memory_order_release);  // the engine reads host first: never a new host with old geometry
    e->sp_slot_bytes.store(slot_bytes, std::memory_order_relaxed);
    e->sp_ring_n.store(ring_n, std::memory_order_relaxed);
    e->sp_off_commit.store(off_commit, std::memory_order_relaxed);
    e->sp_ring_host.store(ring_host, std::memory_order_release);
}

int formhp_rl_set_program_meta(void* h, int32_t id, int32_t rows, int32_t kind)
{
    Engine* e = (Engine*) h;
    if (e == nullptr) return FORMHP_RL_E_CLOSED;
    if (id < 0 || id >= FORMHP_RL_MAX_PROGRAMS || rows < 0) return FORMHP_RL_E_ARGS;
    e->meta_rows[id].store(rows, std::memory_order_relaxed);
    e->meta_kind[id].store(kind, std::memory_order_relaxed);
    return 0;
}

int formhp_rl_status_abi(uint64_t* out, int n)
{
    const uint64_t w[] = {FHPSP_VERSION, FHPSP_HDR, FHPSP_REC, FHPSP_RING, FHPSP_MAGIC, FHPSP_OFF_HEAD, FHPSP_OFF_ENGINE, FHPSP_OFF_PREFILL, FHPSP_TOTAL};
    const int m = n < (int) (sizeof(w) / sizeof(w[0])) ? n : (int) (sizeof(w) / sizeof(w[0]));
    for (int i = 0; i < m; ++i) out[i] = w[i];
    return m;
}

int formhp_rl_status_test_write(void* base, uint64_t first_n, uint64_t count, int32_t mutant, uint32_t pause)
{
    uint8_t* p = (uint8_t*) base;
    if (fhpsp_check(p, FHPSP_TOTAL) != 0) return -1;
    for (uint64_t k = 0; k < count; ++k) {
        const uint64_t n = first_n + k;
        const uint64_t round = 3ull * n + 7ull;
        uint64_t v[FHPSP_R_WORDS - 1];
        v[0] = round;
        for (int i = 1; i < FHPSP_R_WORDS - 1; ++i) v[i] = round * (uint64_t) (2 * i + 1) + (uint64_t) i;
        fhpsp_put(p, n, v, (int) mutant, pause);
    }
    return (int) count;
}

int formhp_rl_wait_u64(uint64_t addr, uint64_t want, uint64_t spin_ns, uint64_t nap_ns, uint64_t timeout_ns, uint64_t* end_ns)
{
    if (addr == 0 || (addr & 7u) != 0) return 0;
    const uint64_t t0 = now_ns();
    uint64_t clk = t0;
    uint32_t k = 0;
    for (;;) {
        if (ld_acq(addr) >= want) {
            if (end_ns != nullptr) *end_ns = now_ns();
            return 1;
        }
        if ((++k & 63u) == 0u) clk = now_ns();
        const uint64_t idle = clk - t0;
        if (timeout_ns != 0 && idle > timeout_ns) return 0;
        if (idle < spin_ns) {
            cpu_relax();
        } else {
            sleep_ns(nap_ns ? nap_ns : 20000ull);
            clk = now_ns();
        }
    }
}

int formhp_rl_gate_steady(void* args, uint64_t user, uint64_t round)
{
    (void) user;
    FormhpRlSteadyGate* g = (FormhpRlSteadyGate*) args;
    auto no = [&](int64_t why, int64_t row, int64_t value) {
        g->why = why;
        g->why_row = row;
        g->why_value = value;
        return FORMHP_RL_DECLINE;
    };
    const uint64_t b = __atomic_load_n(&g->boundary, __ATOMIC_ACQUIRE);
    if (b != 0) return no(FORMHP_RL_WHY_BOUNDARY, -1, (int64_t) b);
    if (round >= g->stop_round) return no(FORMHP_RL_WHY_GRANT, -1, (int64_t) g->stop_round);
    const uint64_t done = round >= g->first_round ? round - g->first_round : 0;
    if (g->mapper_per_round > 0 && g->mapper_lb - (int64_t) (done + 1) * g->mapper_per_round < 0)
        return no(FORMHP_RL_WHY_MAPPER, -1, g->mapper_lb - (int64_t) done * g->mapper_per_round);
    const int32_t rows = g->rows < FORMHP_RL_GATE_MAX_ROWS ? g->rows : FORMHP_RL_GATE_MAX_ROWS;
    if (g->lag >= 1 && round >= g->first_round + (uint64_t) g->lag && g->ring_host != 0 && g->ring_n != 0) {
        const uint64_t src = round - (uint64_t) g->lag;
        const uint64_t base = g->ring_host + (src % g->ring_n) * g->slot_bytes;
        const uint64_t seq = __atomic_load_n((const uint64_t*) (uintptr_t) base, __ATOMIC_ACQUIRE);
        if (seq != src + 1) return no(FORMHP_RL_WHY_RING, -1, (int64_t) seq);  // the lagged round is not published: a program error
        const int64_t* tok = (const int64_t*) (uintptr_t) (base + g->off_tokens);
        const int32_t* commit = (const int32_t*) (uintptr_t) (base + g->off_commit);
        const int64_t* nsl = (const int64_t*) (uintptr_t) (base + g->off_nsl);
        for (int32_t r = 0; r < rows; ++r) {
            const int32_t c = commit[r];
            const uint64_t bit = 1ull << r;
            if (!(__atomic_load_n(&g->retired, __ATOMIC_ACQUIRE) & bit)) {
                // S-E1 B2: the row's own stop ids when it has them (one request's EOS + stop_token_ids), else the union of the batch
                const int32_t ns = g->n_row_stop[r];
                const int64_t* stops = ns > 0 ? g->row_stop[r] : g->stop_ids;
                const int32_t n = ns > 0 ? (ns < FORMHP_RL_GATE_ROW_STOP ? ns : FORMHP_RL_GATE_ROW_STOP) : (g->n_stop < FORMHP_RL_GATE_MAX_STOP ? g->n_stop : FORMHP_RL_GATE_MAX_STOP);
                bool hit = false;
                int64_t ht = 0;
                for (int32_t j = 0; j < c && j < g->block && !hit; ++j) {
                    const int64_t t = tok[(int64_t) r * g->block + j];
                    for (int32_t k = 0; k < n; ++k)
                        if (t == stops[k]) {
                            hit = true;
                            ht = t;
                            break;
                        }
                }
                if (hit) {
                    if (!g->leave_mode) return no(FORMHP_RL_WHY_STOP_ID, r, ht);
                    __atomic_fetch_or(&g->retired, bit, __ATOMIC_ACQ_REL);
                    __atomic_fetch_or(&g->retire_new, bit, __ATOMIC_ACQ_REL);
                    g->retire_round[r] = (int64_t) src;
                }
            }
            if (g->leave_mode && g->max_phys[r] != 0) {
                // the logical end of a row is a LEAVE (like a stop id), the physical bound is the only decline; a retired row (stop id, Python, logical end) checks the physical bound only
                // (max_len == max_phys: no room between the logical and the physical end -- nothing to continue into; the decline below is the old behaviour and is NOT a leave, not counted)
                if (!(__atomic_load_n(&g->retired, __ATOMIC_ACQUIRE) & bit) && g->max_len[r] < g->max_phys[r] && nsl[r] + g->reserve > g->max_len[r]) {
                    __atomic_fetch_or(&g->retired, bit, __ATOMIC_ACQ_REL);
                    __atomic_fetch_or(&g->retire_new, bit, __ATOMIC_ACQ_REL);
                    g->retire_round[r] = (int64_t) src;
                    __atomic_fetch_add(&g->len_retired, 1ull, __ATOMIC_RELAXED);
                }
                if (nsl[r] + g->reserve > g->max_phys[r]) return no(FORMHP_RL_WHY_LENGTH, r, nsl[r]);
            } else if (nsl[r] + g->reserve > g->max_len[r]) {
                return no(FORMHP_RL_WHY_LENGTH, r, nsl[r]);
            }
        }
    }
    if (g->leave_mode) {
        const uint64_t live = g->live_mask ? g->live_mask : ((rows >= 64) ? ~0ull : ((1ull << rows) - 1ull));
        const uint64_t ret = __atomic_load_n(&g->retired, __ATOMIC_ACQUIRE);
        if (live != 0 && (ret & live) == live) return no(FORMHP_RL_WHY_ALL_RETIRED, -1, (int64_t) ret);
    }
    if (g->slot_stamp != 0 && g->ring_host != 0 && g->ring_n != 0) {
        // the round is issued from here on (every decline is behind us): E and the composition's generation go into its slot (the seq word, the last
        // thing the card writes, publishes them)
        const uint64_t base = g->ring_host + (round % g->ring_n) * g->slot_bytes;
        __atomic_store_n((uint64_t*) (uintptr_t) (base + g->off_epoch), __atomic_load_n(&g->epoch, __ATOMIC_RELAXED), __ATOMIC_RELAXED);
        __atomic_store_n((uint64_t*) (uintptr_t) (base + g->off_gen), __atomic_load_n(&g->gen, __ATOMIC_RELAXED), __ATOMIC_RELEASE);
    }
    return FORMHP_RL_OK;
}

uint64_t formhp_rl_boundary_request(FormhpRlSteadyGate* g, uint64_t bit)
{
    return g == nullptr ? 0ull : __atomic_fetch_or(&g->boundary, bit ? bit : 1ull, __ATOMIC_ACQ_REL);
}

uint64_t formhp_rl_boundary_clear(FormhpRlSteadyGate* g)
{
    return g == nullptr ? 0ull : __atomic_exchange_n(&g->boundary, 0ull, __ATOMIC_ACQ_REL);
}

uint64_t formhp_rl_gate_retire(FormhpRlSteadyGate* g, uint64_t bit)
{
    return g == nullptr ? 0ull : __atomic_fetch_or(&g->retired, bit, __ATOMIC_ACQ_REL);
}

uint64_t formhp_rl_gate_take_retired(FormhpRlSteadyGate* g)
{
    return g == nullptr ? 0ull : __atomic_exchange_n(&g->retire_new, 0ull, __ATOMIC_ACQ_REL);
}

int formhp_rl_gate_load(void* args, uint64_t user, uint64_t round)
{
    (void) user;
    FormhpRlGateLoad* l = (FormhpRlGateLoad*) args;
    if (l == nullptr || l->dst == nullptr || l->src == nullptr) return -1008;
    FormhpRlSteadyGate* d = l->dst;
    const FormhpRlSteadyGate* s = l->src;
    d->rows = s->rows;
    d->block = s->block;
    d->lag = s->lag;
    d->n_stop = s->n_stop;
    for (int i = 0; i < FORMHP_RL_GATE_MAX_STOP; ++i) d->stop_ids[i] = s->stop_ids[i];
    for (int i = 0; i < FORMHP_RL_GATE_MAX_ROWS; ++i) {
        d->max_len[i] = s->max_len[i];
        d->max_phys[i] = s->max_phys[i];
        d->n_row_stop[i] = s->n_row_stop[i];
        d->retire_round[i] = 0;
        for (int k = 0; k < FORMHP_RL_GATE_ROW_STOP; ++k) d->row_stop[i][k] = s->row_stop[i][k];
    }
    d->reserve = s->reserve;
    d->mapper_lb = s->mapper_lb;
    d->mapper_per_round = s->mapper_per_round;
    d->live_mask = s->live_mask;
    d->leave_mode = s->leave_mode;
    d->first_round = round;
    d->gen = s->gen;                                                        // step 1: the successor composition's generation, E counts the switch
    __atomic_fetch_add(&d->epoch, 1ull, __ATOMIC_ACQ_REL);
    __atomic_store_n(&d->retire_new, 0ull, __ATOMIC_RELEASE);
    __atomic_store_n(&d->retired, 0ull, __ATOMIC_RELEASE);
    l->loads += 1;
    return FORMHP_RL_OK;
}

// ---- stage 1 RING: the length wait (formhp-h5-1105; contract and phases in the header) ---------------------------------------
}  // extern "C"

namespace {

constexpr uint64_t kLwP = FORMHP_RL_LW_PERIODS;

// RAII: the calling thread's timer slack at 1 us for the wait's naps (default 50 us would add 50 us to every nap), restored after
struct LwSlack {
    int prev;
    LwSlack() : prev(prctl(PR_GET_TIMERSLACK, 0, 0, 0, 0))
    {
        if (prev > 1000) prctl(PR_SET_TIMERSLACK, 1000UL, 0, 0, 0);
    }
    ~LwSlack()
    {
        if (prev > 1000) prctl(PR_SET_TIMERSLACK, (unsigned long) prev, 0, 0, 0);
    }
};

uint64_t lw_period(const FormhpRlLenWait* st)
{
    const uint64_t n = st->n_periods < kLwP ? st->n_periods : kLwP;
    uint64_t v[kLwP];
    for (uint64_t i = 0; i < n; ++i) v[i] = st->periods[i];
    const int32_t pct = st->pct < 0 ? 0 : (st->pct > 100 ? 100 : st->pct);
    const uint64_t k = (n - 1) * (uint64_t) pct / 100u;
    std::nth_element(v, v + k, v + n);
    return v[k];
}

void lw_push(FormhpRlLenWait* st, uint64_t end)
{
    if (st->last_ns != 0 && end > st->last_ns) {
        st->periods[st->n_periods % kLwP] = end - st->last_ns;
        st->n_periods += 1;
    }
    st->last_ns = end;
}

int lw_arrived(FormhpRlLenWait* st, int32_t phase, uint64_t t)
{
    static const int ctr[6] = {-1, FORMHP_RL_LW_C_INSTANT, FORMHP_RL_LW_C_FAR, FORMHP_RL_LW_C_SPIN, FORMHP_RL_LW_C_HOLD, FORMHP_RL_LW_C_NAP};
    st->end_ns = t;
    st->phase = phase;
    if (phase > 0 && phase < 6) st->c[ctr[phase]] += 1;
    lw_push(st, t);
    return FORMHP_RL_LW_ARRIVED;
}

// spin until the word or `until` (CLOCK_MONOTONIC); 1 = seen (stamp in *seen), 0 = not
int lw_spin(uint64_t addr, uint64_t want, uint64_t until, uint64_t* seen)
{
    uint32_t k = 0;
    for (;;) {
        if (ld_acq(addr) >= want) {
            *seen = now_ns();
            return 1;
        }
        if ((++k & 15u) == 0u) {
            const uint64_t t = now_ns();
            if (t >= until) {
                *seen = t;
                return 0;
            }
        }
        cpu_relax();
    }
}

// phase C: naps until the word or `nap_window_ns` from now
int lw_naps(FormhpRlLenWait* st, uint64_t addr, uint64_t want)
{
    LwSlack slack;
    const uint64_t t0 = now_ns();
    const uint64_t nap = st->nap_ns ? st->nap_ns : 20000ull;
    for (;;) {
        if (ld_acq(addr) >= want) return lw_arrived(st, FORMHP_RL_LW_AT_NAP, now_ns());
        if (now_ns() - t0 >= st->nap_window_ns) break;
        sleep_ns(nap);
        st->c[FORMHP_RL_LW_C_NAPS] += 1;
    }
    if (ld_acq(addr) >= want) return lw_arrived(st, FORMHP_RL_LW_AT_NAP, now_ns());
    st->c[FORMHP_RL_LW_C_LATE] += 1;
    return FORMHP_RL_LW_LATE;
}

}  // namespace

extern "C" {

int formhp_rl_lenwait(FormhpRlLenWait* st, uint64_t addr, uint64_t want, uint64_t key, int32_t mode)
{
    if (st == nullptr || addr == 0 || (addr & 7u) != 0) return FORMHP_RL_LW_BAD;
    const uint64_t hold_ns = st->hold_ns < FORMHP_RL_LW_HOLD_MAX_NS ? st->hold_ns : FORMHP_RL_LW_HOLD_MAX_NS;
    if (mode == FORMHP_RL_LW_HOLD) {
        // the caller holds the GIL: spin, never sleep, never longer than the clamp
        if (st->pred_ns == 0) return FORMHP_RL_LW_BAD;
        const uint64_t th = now_ns();
        uint64_t end = st->win_ns + hold_ns;
        const uint64_t grace = th + st->margin_ns;  // the GIL came back after the window: a short look still
        if (end < grace) end = grace;
        if (end > th + hold_ns) end = th + hold_ns;
        if (end > th + FORMHP_RL_LW_HOLD_MAX_NS) end = th + FORMHP_RL_LW_HOLD_MAX_NS;
        uint64_t seen = th;
        const int ok = lw_spin(addr, want, end, &seen);
        st->c[FORMHP_RL_LW_C_SPIN_NS] += seen - th;
        st->c[FORMHP_RL_LW_C_HOLD_NS] += seen - th;
        if (ok) {
            st->hold_miss_run = 0;
            return lw_arrived(st, FORMHP_RL_LW_AT_HOLD, seen);
        }
        st->c[FORMHP_RL_LW_C_HOLD_MISS] += 1;
        if (++st->hold_miss_run >= (st->hold_miss_max > 0 ? st->hold_miss_max : 1)) {
            st->hold_paused_until = st->c[FORMHP_RL_LW_C_WAITS] + (uint64_t) (st->hold_pause > 0 ? st->hold_pause : 0);
            st->hold_miss_run = 0;
        }
        return FORMHP_RL_LW_HOLD_MISS;
    }
    if (mode == FORMHP_RL_LW_CONT) return lw_naps(st, addr, want);
    if (mode != FORMHP_RL_LW_BEGIN) return FORMHP_RL_LW_BAD;

    st->c[FORMHP_RL_LW_C_WAITS] += 1;
    const uint64_t t0 = now_ns();
    st->t0_ns = t0;
    st->pred_ns = 0;
    st->win_ns = 0;
    st->end_ns = 0;
    st->phase = FORMHP_RL_LW_AT_NONE;
    if (key != st->key) {  // another batch size: another period; the last arrival stays the anchor
        st->key = key;
        st->n_periods = 0;
        st->c[FORMHP_RL_LW_C_KEYS] += 1;
    }
    if (ld_acq(addr) >= want) return lw_arrived(st, FORMHP_RL_LW_AT_INSTANT, now_ns());
    const uint64_t n = st->n_periods < kLwP ? st->n_periods : kLwP;
    const uint64_t need = (uint64_t) (st->min_periods > 1 ? st->min_periods : 1);
    if (n < need || st->last_ns == 0) {
        st->c[FORMHP_RL_LW_C_NOPRED] += 1;
        return FORMHP_RL_LW_NOPRED;
    }
    bool hold_on = hold_ns > 0;
    if (hold_on && st->c[FORMHP_RL_LW_C_WAITS] <= st->hold_paused_until) {
        hold_on = false;
        st->c[FORMHP_RL_LW_C_HOLD_PAUSED] += 1;
    }
    const uint64_t pred = st->last_ns + lw_period(st);
    const uint64_t win = pred > st->margin_ns ? pred - st->margin_ns : 0;
    const uint64_t win_end = win + (hold_on ? hold_ns : st->spin_ns);
    if (t0 > win_end + st->nap_window_ns) {  // stale anchor (a prefill pass, a pause): the event wait, not a nap series
        st->c[FORMHP_RL_LW_C_NOPRED] += 1;
        return FORMHP_RL_LW_NOPRED;
    }
    st->pred_ns = pred;
    st->win_ns = win;
    // A: naps of half the remaining time (<= nap_far_ns) up to the window
    if (t0 < win) {
        LwSlack slack;
        for (;;) {
            if (ld_acq(addr) >= want) return lw_arrived(st, FORMHP_RL_LW_AT_FAR, now_ns());
            const uint64_t t = now_ns();
            if (t >= win) break;
            if (t - t0 > st->far_max_ns) {
                st->c[FORMHP_RL_LW_C_LATE] += 1;
                return FORMHP_RL_LW_LATE;
            }
            uint64_t nap = (win - t) / 2u;
            if (nap > st->nap_far_ns) nap = st->nap_far_ns;
            if (nap < 2000u) break;  // the last 4 us: spin
            sleep_ns(nap);
            st->c[FORMHP_RL_LW_C_NAPS] += 1;
        }
    }
    if (hold_on) return FORMHP_RL_LW_NEAR;  // the caller takes the GIL back now and calls HOLD
    // B: the GIL-free spin over the window
    const uint64_t tb = now_ns();
    if (tb < win_end) {
        uint64_t seen = tb;
        const int ok = lw_spin(addr, want, win_end, &seen);
        st->c[FORMHP_RL_LW_C_SPIN_NS] += seen - tb;
        if (ok) return lw_arrived(st, FORMHP_RL_LW_AT_SPIN, seen);
    }
    return lw_naps(st, addr, want);
}

void formhp_rl_lenwait_note(FormhpRlLenWait* st, uint64_t key, uint64_t end_ns)
{
    if (st == nullptr) return;
    st->c[FORMHP_RL_LW_C_NOTES] += 1;
    if (key != st->key) {
        st->key = key;
        st->n_periods = 0;
        st->c[FORMHP_RL_LW_C_KEYS] += 1;
    }
    lw_push(st, end_ns);
}

int formhp_rl_lenwait_abi(uint64_t* out, int n)
{
    const uint64_t v[8] = {sizeof(FormhpRlLenWait), offsetof(FormhpRlLenWait, key), offsetof(FormhpRlLenWait, periods),
                           offsetof(FormhpRlLenWait, end_ns), offsetof(FormhpRlLenWait, c), FORMHP_RL_LW_PERIODS, FORMHP_RL_LW_C_N,
                           FORMHP_RL_LW_HOLD_MAX_NS};
    if (out == nullptr || n < 8) return -1;
    for (int i = 0; i < 8; ++i) out[i] = v[i];
    return 8;
}

int formhp_rl_host_store_affine(void* args, uint64_t user, uint64_t round)
{
    (void) user;
    FormhpRlAffineStore* a = (FormhpRlAffineStore*) args;
    const uint64_t r = round + a->round_add;
    const uint64_t mod = a->mod ? a->mod : 1ull;
    __atomic_store_n((uint64_t*) (uintptr_t) (a->addr + (r % mod) * a->stride), r * a->mul + a->add, __ATOMIC_RELEASE);
    a->stores += 1;
    return FORMHP_RL_OK;
}

int formhp_rl_host_pause(void* args, uint64_t user, uint64_t round)
{
    (void) user;
    FormhpRlPause* p = (FormhpRlPause*) args;
    const uint64_t req = __atomic_load_n(&p->req, __ATOMIC_ACQUIRE);
    if (req == 0 || round < req) return FORMHP_RL_OK;
    const uint64_t t0 = now_ns();
    const uint64_t tmo = p->timeout_ns ? p->timeout_ns : 30000000000ull;
    __atomic_store_n(&p->req, 0ull, __ATOMIC_RELEASE);
    __atomic_store_n(&p->at, round + 1, __ATOMIC_RELEASE);
    // formhp-runwake-1109: the scheduler thread sleeps in a poller -- the pause is an EVENT for it (``at`` set), and so is every round before the pause that
    // gets published while the engine waits here (the rounds in flight: their results are what the boundary waits for). ``sig`` = the next round whose
    // publish is not yet signalled.
    const int wfd = p->wake_fd1 - 1;
    if (wfd >= 0 && wake_write(wfd, FORMHP_RL_WAKE_PAUSE)) p->wakes += 1;
    FormhpRlDoor* const door = (FormhpRlDoor*) (uintptr_t) p->door;
    door_ring(door);   // review B1: this rank's Python thread may be blocked in the TP broadcast -- the engine tells the other ranks itself
    const bool watch = wfd >= 0 && p->ring_host != 0 && p->ring_n != 0 && p->consumed != 0;
    uint64_t sig = 0;
    uint32_t k = 0;
    while (__atomic_load_n(&p->resume, __ATOMIC_ACQUIRE) < round + 1) {
        if (watch) {
            const uint64_t c = ld_acq(p->consumed);
            uint64_t q = c > sig ? c : sig;
            bool adv = false;
            while (q < round && ld_acq(p->ring_host + (q % p->ring_n) * p->slot_bytes) >= q + 1) {
                ++q;
                adv = true;
            }
            if (adv) {
                sig = q;
                if (wake_write(wfd, FORMHP_RL_WAKE_PUB)) p->wakes += 1;
                door_ring(door);   // review B1: every round that publishes while this engine waits at its pause is an iteration all ranks must meet
            }
        }
        if (++k < 2000u) {
            cpu_relax();
            continue;
        }
        if (now_ns() - t0 > tmo) {
            __atomic_store_n(&p->at, 0ull, __ATOMIC_RELEASE);
            return -1006;
        }
        sleep_ns(20000ull);
    }
    p->waits += 1;
    p->wait_ns += now_ns() - t0;
    return FORMHP_RL_OK;
}

void formhp_rl_set_door(void* h, FormhpRlDoor* d)
{
    Engine* e = (Engine*) h;
    if (e == nullptr) return;
    e->door.store((uint64_t) (uintptr_t) d, std::memory_order_relaxed);
}

void formhp_rl_set_wake_fd(void* h, int fd)
{
    Engine* e = (Engine*) h;
    if (e == nullptr) return;
    e->wake_fd.store(fd, std::memory_order_relaxed);
}

int formhp_rl_wake_abi(uint64_t* out, int n)
{
    const uint64_t v[13] = {sizeof(FormhpRlPause),         offsetof(FormhpRlPause, wake_fd1), offsetof(FormhpRlPause, ring_host),
                            offsetof(FormhpRlPause, consumed), offsetof(FormhpRlPause, wakes), FORMHP_RL_F_WAKE,
                            FORMHP_RL_WAKE_PUB,              FORMHP_RL_WAKE_PAUSE,              FORMHP_RL_WAKE_END,
                            sizeof(FormhpRlDoor),            offsetof(FormhpRlDoor, addr),      offsetof(FormhpRlDoor, sent),
                            offsetof(FormhpRlPause, door)};
    if (out == nullptr || n < 13) return -1;
    for (int i = 0; i < 13; ++i) out[i] = v[i];
    return 13;
}

namespace {
void rl_note_write(const FormhpRlNote* n, const uint8_t* msg)
{
    for (int i = 0; i < n->nfds && i < FORMHP_RL_NOTE_FDS; ++i) {
        const uint8_t* b = msg;
        int left = n->len;
        while (left > 0) {
            const ssize_t w = write(n->fds[i], b, (size_t) left);
            if (w < 0) {
                if (errno == EINTR) continue;
                break;  // a worker that is gone: its owner notices at the next request (closed pipe)
            }
            b += w;
            left -= (int) w;
        }
    }
}

void rl_note_fn(void* p)
{
    const FormhpRlNoteSlot* slot = (const FormhpRlNoteSlot*) p;
    rl_note_write((const FormhpRlNote*) (uintptr_t) slot->note, slot->msg);
}
}  // namespace

int formhp_rl_native_note(void* args, uint64_t user, uint64_t round, void* stream)
{
    (void) user;
    FormhpRlNote* n = (FormhpRlNote*) args;
    if (n == nullptr || n->len <= 0 || n->len > FORMHP_RL_NOTE_BYTES || n->seq_off + 8 > (uint64_t) n->len) return EINVAL;
    FormhpRlNoteSlot* slot = &n->ring[n->pos % FORMHP_RL_NOTE_RING];
    n->pos += 1;
    slot->note = (uint64_t) (uintptr_t) n;
    memcpy(slot->msg, n->msg, (size_t) n->len);
    const uint64_t seq = round + n->seq_add;
    memcpy(slot->msg + n->seq_off, &seq, 8);  // little-endian host == the workers' struct "<IQIIQ"
    if (n->launch_host == 0) {
        rl_note_write(n, slot->msg);
        n->posts += 1;
        return 0;
    }
    typedef int (*LaunchHostFn)(void*, void (*)(void*), void*);
    typedef int (*EventRecordFn)(void*, void*);
    typedef int (*StreamWaitFn)(void*, void*, unsigned int);
    void* target = stream;
    if (n->event_record != 0 && n->stream_wait != 0 && n->side_stream != 0 && n->event != 0) {
        int rc = ((EventRecordFn) (uintptr_t) n->event_record)((void*) (uintptr_t) n->event, stream);
        if (rc == 0) rc = ((StreamWaitFn) (uintptr_t) n->stream_wait)((void*) (uintptr_t) n->side_stream, (void*) (uintptr_t) n->event, 0u);
        if (rc != 0) {
            n->refused += 1;
            return rc;
        }
        target = (void*) (uintptr_t) n->side_stream;
    }
    const int rc = ((LaunchHostFn) (uintptr_t) n->launch_host)(target, rl_note_fn, slot);
    if (rc != 0) {
        n->refused += 1;
        return rc;
    }
    n->posts += 1;
    return 0;
}

int formhp_rl_native_aside(void* args, uint64_t user, uint64_t round, void* stream)
{
    (void) user;
    (void) round;
    typedef int (*LaunchFn)(void*, void*);
    typedef int (*WaitFn)(void*, void*, unsigned int);
    FormhpRlAside* a = (FormhpRlAside*) args;
    if (a == nullptr || a->graph_launch == 0 || a->event_record == 0 || a->stream_wait == 0 || a->go == 0 || a->done == 0 || a->beside == 0 || a->whole == 0) return EINVAL;
    const LaunchFn launch = (LaunchFn) (uintptr_t) a->graph_launch, record = (LaunchFn) (uintptr_t) a->event_record;
    const WaitFn wait = (WaitFn) (uintptr_t) a->stream_wait;
    void* const own = (void*) (uintptr_t) __atomic_load_n(&a->stream, __ATOMIC_ACQUIRE);
    int rc = 0;
    if (own == nullptr || own == stream) {
        rc = launch((void*) (uintptr_t) a->whole, stream);
        if (rc == 0) rc = record((void*) (uintptr_t) a->done, stream);
    } else {
        rc = record((void*) (uintptr_t) a->go, stream);
        if (rc == 0) rc = wait(own, (void*) (uintptr_t) a->go, 0u);
        if (rc == 0) rc = launch((void*) (uintptr_t) a->beside, own);
        if (rc == 0) rc = record((void*) (uintptr_t) a->done, own);
        if (rc == 0 && a->here != 0) rc = launch((void*) (uintptr_t) a->here, stream);
    }
    __atomic_fetch_add(rc != 0 ? &a->refused : own == nullptr || own == stream ? &a->rounds_whole : &a->rounds_beside, 1ull, __ATOMIC_RELAXED);
    return rc;
}

int formhp_rl_aside_abi(uint64_t* out, int n)
{
    const uint64_t v[4] = {sizeof(FormhpRlAside), offsetof(FormhpRlAside, stream), offsetof(FormhpRlAside, whole), offsetof(FormhpRlAside, refused)};
    if (out == nullptr || n < 4) return -1;
    for (int i = 0; i < 4; ++i) out[i] = v[i];
    return 4;
}

int formhp_rl_gate_abi(uint64_t* out, int n)
{
    const uint64_t v[8] = {sizeof(FormhpRlSteadyGate), offsetof(FormhpRlSteadyGate, boundary), offsetof(FormhpRlSteadyGate, why),
                           offsetof(FormhpRlSteadyGate, stop_ids), offsetof(FormhpRlSteadyGate, max_len), offsetof(FormhpRlSteadyGate, retired),
                           offsetof(FormhpRlSteadyGate, row_stop), offsetof(FormhpRlSteadyGate, retire_round)};
    if (out == nullptr || n < 8) return -1;
    for (int i = 0; i < 8; ++i) out[i] = v[i];
    return 8;
}

int formhp_rl_abi(uint64_t* out, int n)
{
    const uint64_t v[11] = {FORMHP_RL_ABI,
                            sizeof(FormhpRlCfg),
                            sizeof(FormhpRlOps),
                            sizeof(FormhpRlOp),
                            sizeof(FormhpRlResult),
                            sizeof(FormhpRlTrace),
                            offsetof(FormhpRlCfg, cpus),
                            offsetof(FormhpRlOp, tag),
                            FORMHP_RL_MAX_OPS,
                            FORMHP_RL_MAX_PROGRAMS,
                            FORMHP_RL_MAX_TAGS};
    if (out == nullptr || n < 11) return -1;
    for (int i = 0; i < 11; ++i) out[i] = v[i];
    return 11;
}

}  // extern "C"

// ---- S-E1 step 3: the COMMIT op (contract in the header) -----------------------------------------------------------------------------------------------
namespace {

static_assert(sizeof(FormhpRlLendEntry) == 8, "s-e3 C.2: LendEntry is 8 bytes");
static_assert(sizeof(FormhpRlRetEntry) == 12, "s-e3 C.4: RetEntry is 12 bytes");

enum CmCounter {
    K_COMMITS, K_SWITCH, K_LEND, K_RETURN, K_MAP_REFUSED, K_LEND_ENTRIES, K_DISCARDED, K_WAITS, K_SPIN_NS, K_RET_APPLIED, K_RET_SKIPPED, K_RET_PENDING, K_SNAPS, K_ERRORS,
    K_NS_MAX, K_NS_SUM, K_EV_DROPPED, K_OPEN_RET, K_SLOT_MISMATCH, K_REDO, K_EPOCH, K_CALLS, K_NOROW, K_PENDING, K_SPIN_SLOW, K_LENT_CELLS, K_LEASE, K_N
};

struct Commit {
    FormhpRlCommitCfg cfg;
    // command ring (SPSC: Python produces, the engine thread consumes)
    FormhpRlCmd cmd[FORMHP_RL_CM_CMD_RING];
    std::atomic<uint64_t> cmd_head{0}, cmd_tail{0};
    uint64_t seq = 0;
    // event ring (the engine thread produces, Python consumes)
    FormhpRlEvent ev[FORMHP_RL_CM_EV_RING];
    std::atomic<uint64_t> ev_head{0}, ev_tail{0};
    std::atomic<uint64_t> ctr[K_N];
    // the open return list (engine thread only): entry state 0 pending / 1 applied / 2 obsolete
    const FormhpRlRetList* ret = nullptr;
    std::vector<uint8_t> ret_state;
    uint32_t ret_cursor = 0, ret_applied = 0, ret_skipped = 0;
    std::atomic<uint32_t> ret_complete{0};
    std::atomic<uint32_t> ext_dirty{0};   // a writer of the mirrors outside this op (the cascade's pause commit) says: snapshot + count an epoch at the next commit
    // slot -> return entry of the open list (key layer << 16 | slot), built when the list opens
    std::vector<std::pair<uint32_t, uint32_t>> ret_index;   // sorted by key
    bool ret_index_ok = false;
    bool reported_pending = false;
    // the lease (s-e3, R's reading): CMD_LEND opens it (the prefill pass holds the loan), CMD_RETURN accepting the list closes it. No return list can exist before PREFILL_DONE.
    bool lease_open = false;
    uint64_t lend_round = 0;
    // work behind the gate (engine thread: written by the host op, read by the native op of the same round)
    int32_t snap_slot = -1;
    uint64_t waits[FORMHP_RL_CM_MAX_WAITS];
    int32_t n_waits = 0;

    explicit Commit(const FormhpRlCommitCfg& c) : cfg(c)
    {
        for (auto& x : ctr) x.store(0);
        memset(cmd, 0, sizeof(cmd));
        memset(ev, 0, sizeof(ev));
        memset(waits, 0, sizeof(waits));
    }

    void bump(CmCounter k, uint64_t by = 1) { ctr[k].fetch_add(by, std::memory_order_relaxed); }

    void emit(uint64_t seq_, uint32_t type, uint64_t round, uint64_t a, uint64_t b, uint64_t c, uint64_t d)
    {
        const uint64_t t = ev_tail.load(std::memory_order_relaxed);
        if (t - ev_head.load(std::memory_order_acquire) >= FORMHP_RL_CM_EV_RING) {
            bump(K_EV_DROPPED);
            return;
        }
        FormhpRlEvent& e = ev[t % FORMHP_RL_CM_EV_RING];
        e.seq = seq_;
        e.type = type;
        e.pad = 0;
        e.round = round;
        e.a = a;
        e.b = b;
        e.c = c;
        e.d = d;
        ev_tail.store(t + 1, std::memory_order_release);
    }

    uint8_t* tier() const { return (uint8_t*) (uintptr_t) cfg.tier_of; }
    int16_t* slot() const { return (int16_t*) (uintptr_t) cfg.slot_of; }
    uint32_t* lendg() const { return (uint32_t*) (uintptr_t) cfg.lend_gen_of; }
    int32_t* crow() const { return (int32_t*) (uintptr_t) cfg.cpu_row; }
    const int32_t* rowof() const { return (const int32_t*) (uintptr_t) cfg.row_of; }
    bool rows() const { return cfg.cpu_row != 0 && cfg.row_of != 0; }
    size_t snap_off(int sec) const
    {
        const size_t n = (size_t) cfg.layers * (size_t) cfg.experts;
        const size_t w[4] = {n, n * 2, n * 4, n * 4};
        size_t o = 0;
        for (int i = 0; i < sec; ++i) o += (w[i] + 63) / 64 * 64;
        return o;
    }
    uint32_t* landg() const { return (uint32_t*) (uintptr_t) cfg.land_gen; }
    uint32_t* cstate() const { return (uint32_t*) (uintptr_t) cfg.chunk_state; }
    uint64_t* cevent() const { return (uint64_t*) (uintptr_t) cfg.chunk_event; }
    size_t idx(uint32_t l, uint32_t e) const { return (size_t) l * (size_t) cfg.experts + e; }
    bool tables() const { return cfg.tier_of != 0 && cfg.slot_of != 0 && cfg.lend_gen_of != 0 && cfg.layers > 0 && cfg.experts > 0; }

    void set_open_gen(uint32_t g)
    {
        if (cfg.ret_gen_open != 0) __atomic_store_n((uint32_t*) (uintptr_t) cfg.ret_gen_open, g, __ATOMIC_RELEASE);
    }

    void add_wait(uint64_t ev_handle)
    {
        for (int i = 0; i < n_waits; ++i)
            if (waits[i] == ev_handle) return;
        if (n_waits < FORMHP_RL_CM_MAX_WAITS) waits[n_waits++] = ev_handle;
    }

    void open_ret(const FormhpRlRetList* r)
    {
        ret = r;
        ret_cursor = ret_applied = ret_skipped = 0;
        ret_state.assign(r->n_entries, 0);
        ret_index.clear();
        ret_index_ok = false;           // built lazily at the first LEND that meets the list (a RETURN-only flow never pays the sort in the round head)
        // ret_complete is NOT reset: the copier may report its list complete BEFORE this commit accepted the list; the word is compared with the list's own ret_gen (an older
        // generation's value never equals it)
        ctr[K_OPEN_RET].store(r->ret_gen, std::memory_order_relaxed);
        set_open_gen(r->ret_gen);        // the kernel's landing spin guards the lent lookups from here on
        reported_pending = false;
    }

    // GL-1 for one chunk of the open return list. 0 ok, else an error code.
    static uint32_t cw(uint32_t gen, uint32_t st) { return ((gen & 0x3FFFFFu) << 2) | (st & 3u); }

    // GL-1 for one chunk of list G (C.16: the whole word carries G's generation). 0 ok, else an error code.
    int guard_chunk(uint32_t c, uint32_t G, uint64_t round, uint64_t& discarded, uint64_t& waited, uint64_t& spin_ns)
    {
        if (cfg.chunk_state == 0) return 0;
        if (c >= cfg.n_chunks) return FORMHP_RL_E_COMMIT_CMD;   // a chunk index past the table: a named error (the list and the table disagree), never a silent skip
        const bool nogen = (cfg.mutant & 1u) != 0;
        auto aba = [&](uint32_t word) {
            emit(0, FORMHP_RL_EV_ERROR, round, (uint64_t) (int64_t) FORMHP_RL_E_COMMIT_ABA, c, word, G);
            return FORMHP_RL_E_COMMIT_ABA;
        };
        uint32_t expect = nogen ? (__atomic_load_n(&cstate()[c], __ATOMIC_SEQ_CST) & ~3u) : cw(G, 0);
        const uint32_t want2 = nogen ? (expect | 2u) : cw(G, 2);
        if (__atomic_compare_exchange_n(&cstate()[c], &expect, want2, false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST)) {
            ++discarded;                 // never issued: the card stays untouched
            return 0;
        }
        uint32_t v = expect;
        if (!nogen && (v >> 2) != (G & 0x3FFFFFu)) return aba(v);   // another list's word: the slot was reused before retire
        if ((v & 3u) == 1u) {            // the copier is issuing this very chunk (us to ms): spin until its event is valid
            const uint64_t t0 = now_ns();
            const uint64_t lim = cfg.spin_limit_ns ? cfg.spin_limit_ns : 50000000ull;
            bool warned = false;
            while (((v = __atomic_load_n(&cstate()[c], __ATOMIC_ACQUIRE)) & 3u) == 1u) {
                if (!nogen && (v >> 2) != (G & 0x3FFFFFu)) return aba(v);
                const uint64_t el = now_ns() - t0;
                if (!warned && el > 200000ull) {   // the copier's claim window is microseconds (CAS 0->1 right before the submit, 1->3 right after): past 200 us it is named
                    warned = true;
                    bump(K_SPIN_SLOW);
                    emit(0, FORMHP_RL_EV_WARN, round, 1, c, el, 0);
                }
                if (el > lim) {
                    spin_ns += now_ns() - t0;
                    return FORMHP_RL_E_COMMIT_SPIN;
                }
                cpu_relax();
            }
            spin_ns += now_ns() - t0;
            if (!nogen && (v >> 2) != (G & 0x3FFFFFu)) return aba(v);
        }
        if ((v & 3u) == 3u) {
            const uint64_t evh = __atomic_load_n(&cevent()[c], __ATOMIC_ACQUIRE);
            if (evh != 0) {
                add_wait(evh);
                ++waited;
            }
        }                                // state 2: discarded before (by an earlier commit / the copier gave up): nothing to do
        return 0;
    }

    // the chunks of list `r` (sorted index `idx`) this delta takes slots from (each once), then GL-1 on each
    int guard_list(const FormhpRlLendDelta* d, const FormhpRlRetList* r, std::vector<std::pair<uint32_t, uint32_t>>& idx, uint64_t round, uint64_t& discarded,
                   uint64_t& waited, uint64_t& spin_ns)
    {
        std::vector<uint32_t> chunks;
        for (uint32_t i = 0; i < d->n_entries; ++i) {
            const FormhpRlLendEntry& le = d->entries[i];
            const uint32_t key = ((uint32_t) le.layer << 16) | (uint32_t) (uint16_t) le.slot;
            auto it = std::lower_bound(idx.begin(), idx.end(), std::make_pair(key, 0u));
            for (; it != idx.end() && it->first == key; ++it) {
                const uint32_t ch = r->entries[it->second].chunk;
                if (std::find(chunks.begin(), chunks.end(), ch) == chunks.end()) chunks.push_back(ch);
            }
        }
        for (uint32_t ch : chunks) {
            const int rc = guard_chunk(ch, r->ret_gen, round, discarded, waited, spin_ns);
            if (rc != 0) return rc;
        }
        return 0;
    }

    static void build_idx(const FormhpRlRetList* r, std::vector<std::pair<uint32_t, uint32_t>>& idx)
    {
        idx.clear();
        idx.reserve(r->n_entries);
        for (uint32_t i = 0; i < r->n_entries; ++i) idx.emplace_back(((uint32_t) r->entries[i].layer << 16) | (uint32_t) (uint16_t) r->entries[i].slot, i);
        std::sort(idx.begin(), idx.end());
    }

    // C.16: a SUPERSEDED list stays protected (its chunks may still be in flight) until the copier reports it complete
    struct Prot {
        const FormhpRlRetList* r;
        std::vector<std::pair<uint32_t, uint32_t>> idx;
        uint32_t applied, skipped;
    };
    std::vector<Prot> prot;

    void drop_protected(uint64_t round)
    {
        const uint32_t rc = ret_complete.load(std::memory_order_acquire);
        if (rc == 0) return;
        for (size_t i = 0; i < prot.size();) {
            if ((int32_t) (rc - prot[i].r->ret_gen) >= 0) {   // generations only grow: complete(G2) implies every older list done
                emit(0, FORMHP_RL_EV_RETURNED, round, prot[i].r->ret_gen, prot[i].applied, 0xFFFFFFFFull, prot[i].skipped);   // superseded, now retire-able
                prot.erase(prot.begin() + (long) i);
            } else {
                ++i;
            }
        }
    }

    int apply_lend(const FormhpRlLendDelta* d, uint64_t seq_, uint64_t round, bool& dirty)
    {
        if (d == nullptr || d->magic != 0x444E454Cu /* 'LEND' */ || d->lend_gen == 0 || (d->n_entries > 0 && d->entries == nullptr) || !tables()) return FORMHP_RL_E_COMMIT_CMD;
        uint64_t discarded = 0, waited = 0, spin_ns = 0, lent = 0;
        if (ret != nullptr && !ret_index_ok) {
            build_idx(ret, ret_index);
            ret_index_ok = true;
        }
        int grc = 0;
        if (ret != nullptr) grc = guard_list(d, ret, ret_index, round, discarded, waited, spin_ns);
        for (size_t k = 0; grc == 0 && k < prot.size(); ++k) grc = guard_list(d, prot[k].r, prot[k].idx, round, discarded, waited, spin_ns);
        if (grc != 0) {
            bump(K_SPIN_NS, spin_ns);
            return grc;
        }
        for (uint32_t i = 0; i < d->n_entries; ++i) {
            const FormhpRlLendEntry& le = d->entries[i];
            if (le.layer >= cfg.layers || le.expert >= cfg.experts) return FORMHP_RL_E_COMMIT_CMD;
            const size_t k = idx(le.layer, le.expert);
            if (slot()[k] != le.slot) {   // the delta is stale (the slot of this expert moved): named, the entry is not lent
                bump(K_SLOT_MISMATCH);
                continue;
            }
            if (rows() && rowof()[k] < 0) {   // no pinned row to read it from: not lent (the expert stays resident), named
                bump(K_NOROW);
                continue;
            }
            if (tier()[k] != (uint8_t) cfg.lent_code) ctr[K_LENT_CELLS].fetch_add(1, std::memory_order_relaxed);
            tier()[k] = (uint8_t) cfg.lent_code;
            lendg()[k] = d->lend_gen;
            if (rows()) crow()[k] = rowof()[k];
            ++lent;
        }
        dirty = dirty || lent > 0;
        bump(K_LEND);
        if (lent > 0 && (cfg.mutant & 4u) == 0) {
            lease_open = true;
            lend_round = round;
        }
        bump(K_LEND_ENTRIES, lent);
        bump(K_DISCARDED, discarded);
        bump(K_WAITS, waited);
        bump(K_SPIN_NS, spin_ns);
        emit(seq_, FORMHP_RL_EV_LENT, round, d->lend_gen, lent, discarded | (waited << 32), spin_ns);
        return 0;
    }

    // check up to `budget` pending entries of the open list; the whole list when the copier said it is complete
    void scan_return(uint64_t round, bool& dirty)
    {
        if (ret == nullptr || !tables()) return;
        const uint32_t n = ret->n_entries;
        if (n == 0) {
            emit(0, FORMHP_RL_EV_RETURNED, round, ret->ret_gen, 0, 0, 0);
            set_open_gen(0);
            ret = nullptr;
            ret_state.clear();
            ret_index.clear();
            ctr[K_OPEN_RET].store(0, std::memory_order_relaxed);
            return;
        }
        const bool complete = ret_complete.load(std::memory_order_acquire) == ret->ret_gen;
        uint32_t budget = complete ? n : (cfg.scan_budget ? cfg.scan_budget : 256u);
        uint32_t pending = 0, applied_now = 0, walked = 0;
        const uint32_t G = ret->ret_gen, LG = ret->lend_gen;
        for (; walked < n && budget > 0; ++walked) {
            const uint32_t i = (ret_cursor + walked) % n;
            if (ret_state[i] != 0) continue;
            --budget;
            const FormhpRlRetEntry& e = ret->entries[i];
            if (e.layer >= cfg.layers || e.expert >= cfg.experts) {
                ret_state[i] = 2;
                ++ret_skipped;
                continue;
            }
            const size_t k = idx(e.layer, e.expert);
            if (tier()[k] != (uint8_t) cfg.lent_code || slot()[k] != e.slot || lendg()[k] > LG) {
                ret_state[i] = 2;       // returned / taken by a younger lend / moved: nothing this list can return
                ++ret_skipped;
            } else if (__atomic_load_n(&landg()[k], __ATOMIC_ACQUIRE) == G) {
                tier()[k] = (uint8_t) FORMHP_RL_TIER_HOST;
                ctr[K_LENT_CELLS].fetch_sub(1, std::memory_order_relaxed);
                if (rows()) crow()[k] = -1;
                ret_state[i] = 1;
                ++ret_applied;
                ++applied_now;
            }
        }
        ret_cursor = (ret_cursor + walked) % n;
        for (uint32_t i = 0; i < n; ++i) pending += ret_state[i] == 0;
        ctr[K_RET_PENDING].store(pending, std::memory_order_relaxed);
        if (applied_now > 0) {
            dirty = true;
            bump(K_RET_APPLIED, applied_now);
        }
        if (pending == 0) {
            // every entry applied / obsolete: the list is done, the kernel's spin guard goes down (0 = no list open)
            bump(K_RET_SKIPPED, ret_skipped);
            emit(0, FORMHP_RL_EV_RETURNED, round, G, ret_applied, 0, ret_skipped);
            set_open_gen(0);
            ret = nullptr;
            ret_state.clear();
            ret_index.clear();
            ctr[K_OPEN_RET].store(0, std::memory_order_relaxed);
        } else if (complete && !reported_pending) {
            // the copier is complete and one full pass left entries LENT (no landing will come for them): reported ONCE; the list STAYS open (ret_gen_open stays G) -- cells on loan
            // without an open list would drop their lookups silently (strict_lent), a spin that gives up is named by the kernel
            reported_pending = true;
            bump(K_RET_SKIPPED, ret_skipped);
            emit(0, FORMHP_RL_EV_RETURNED, round, G, ret_applied, pending, ret_skipped);
        }
    }

    void snapshot(uint64_t round)
    {
        if (cfg.snap_base == 0 || cfg.dev_tier == 0) return;
        const size_t n = (size_t) cfg.layers * (size_t) cfg.experts;
        const uint32_t sl = (uint32_t) (round % FORMHP_RL_CM_SNAPS);
        uint8_t* b = (uint8_t*) (uintptr_t) (cfg.snap_base + (uint64_t) sl * cfg.snap_stride);
        memcpy(b + snap_off(0), tier(), n);
        memcpy(b + snap_off(1), slot(), n * 2);
        memcpy(b + snap_off(2), lendg(), n * 4);
        if (rows() && cfg.dev_cpu_row != 0) memcpy(b + snap_off(3), crow(), n * 4);
        snap_slot = (int32_t) sl;
        bump(K_SNAPS);
    }

    int run(uint64_t round)
    {
        const uint64_t t0 = now_ns();
        bump(K_CALLS);
        // snap_slot / n_waits are NOT reset here: the native op behind the gate issues them and clears them -- a round the gate declined (a stop, a boundary) never reached it,
        // and the decision (the mirror edit, the epoch, the discarded chunk) is already made: the NEXT round's native op carries it out
        const uint64_t tail = cmd_tail.load(std::memory_order_acquire);
        uint64_t head = cmd_head.load(std::memory_order_relaxed);
        bool dirty = false, any = false;
        int rc = 0;
        while (head < tail) {
            const FormhpRlCmd c = cmd[head % FORMHP_RL_CM_CMD_RING];
            if (c.c > round) break;                          // not yet (in order: nothing behind it goes before it)
            ++head;
            cmd_head.store(head, std::memory_order_release);
            any = true;
            if (c.type == FORMHP_RL_CMD_SWITCH) {
                bump(K_SWITCH);
                const int s = formhp_rl_switch(cfg.engine, (int32_t) c.a, round, (int32_t) c.b);
                if (s != 0) {
                    emit(c.seq, FORMHP_RL_EV_ERROR, round, (uint64_t) (int64_t) s, c.type, 0, 0);
                    rc = FORMHP_RL_E_COMMIT_CMD;
                    break;
                }
                emit(c.seq, FORMHP_RL_EV_APPLIED, round, __atomic_load_n(&cfg.gate->epoch, __ATOMIC_RELAXED) + 1, c.type, 0, 0);
                bump(K_REDO);
                rc = FORMHP_RL_REDO;                         // the successor program takes THIS round; its own commit op sees the rest of the ring
                break;
            } else if (c.type == FORMHP_RL_CMD_LEND) {
                const int e = apply_lend((const FormhpRlLendDelta*) (uintptr_t) c.a, c.seq, round, dirty);
                if (e != 0) {
                    emit(c.seq, FORMHP_RL_EV_ERROR, round, (uint64_t) (int64_t) e, c.type, 0, 0);
                    rc = e;
                    break;
                }
                emit(c.seq, FORMHP_RL_EV_APPLIED, round, __atomic_load_n(&cfg.gate->epoch, __ATOMIC_RELAXED) + (dirty ? 1 : 0), c.type, 0, 0);
            } else if (c.type == FORMHP_RL_CMD_RETURN) {
                const FormhpRlRetList* r = (const FormhpRlRetList*) (uintptr_t) c.a;
                if (r == nullptr || r->magic != 0x4C544552u /* 'RETL' */ || r->ret_gen == 0 || (r->n_entries > 0 && r->entries == nullptr)) {
                    emit(c.seq, FORMHP_RL_EV_ERROR, round, (uint64_t) (int64_t) FORMHP_RL_E_COMMIT_CMD, c.type, 0, 0);
                    rc = FORMHP_RL_E_COMMIT_CMD;
                    break;
                }
                if (ret != nullptr) {        // a newer list replaces the open one: it carries every still-lent expert (C.4 "Rest nach Verwerfen")
                    if (ret_complete.load(std::memory_order_acquire) == ret->ret_gen || (cfg.mutant & 2u) != 0) {
                        // the copier is done with it (nothing in flight): superseded for good -- RETURNED (retire) now
                        emit(0, FORMHP_RL_EV_RETURNED, round, ret->ret_gen, ret_applied, 0xFFFFFFFFull, ret_skipped);
                    } else {
                        // C.16: chunks of the old list may still be in flight -- it stays PROTECTED (a LEND of one of its slots still discards / waits); RETURNED comes when the
                        // copier reports it complete (drop_protected), so Copier.retire never frees events a flight still needs
                        Prot pr;
                        pr.r = ret;
                        build_idx(ret, pr.idx);
                        pr.applied = ret_applied;
                        pr.skipped = ret_skipped;
                        prot.push_back(std::move(pr));
                    }
                }
                open_ret(r);
                lease_open = false;      // the list is accepted: the lease is over, ret_gen_open carries the guard from here
                bump(K_RETURN);
                emit(c.seq, FORMHP_RL_EV_APPLIED, round, __atomic_load_n(&cfg.gate->epoch, __ATOMIC_RELAXED), c.type, 0, 0);
            } else {
                bump(K_MAP_REFUSED);
                emit(c.seq, FORMHP_RL_EV_ERROR, round, (uint64_t) (int64_t) FORMHP_RL_E_COMMIT_CMD, c.type, 0, 0);
                rc = FORMHP_RL_E_COMMIT_CMD;
                break;
            }
        }
        drop_protected(round);
        if (rc == 0 || rc == FORMHP_RL_REDO) {
            if (rc == 0) scan_return(round, dirty);
            if (ext_dirty.exchange(0, std::memory_order_acq_rel) != 0) dirty = true;
            if (dirty) {
                __atomic_fetch_add(&cfg.gate->epoch, 1ull, __ATOMIC_ACQ_REL);   // one commit = one epoch, whatever the number of deltas in it
                snapshot(round);
            }
        }
        if (rc == 0 && cfg.strict_lent != 0 && ret == nullptr) {
            const uint64_t lentc = ctr[K_LENT_CELLS].load(std::memory_order_relaxed);
            if (lease_open && round != lend_round) {
                // the head of a LATER round than the one that applied the LEND, the lease still open and no return list: a decode round would start while the pass holds the loan
                // (prefill-first: no decode during a lease; the window's landing wait has nothing to wait for). Named, RUN ends -- never silent.
                emit(0, FORMHP_RL_EV_ERROR, round, (uint64_t) (int64_t) FORMHP_RL_E_COMMIT_LEASE, 0, lentc, lend_round);
                rc = FORMHP_RL_E_COMMIT_LEASE;
            } else if (lentc > 0 && !lease_open) {
                // cells on loan, no lease and no open list: nothing will ever land (the landing spin only guards while ret_gen_open != 0)
                emit(0, FORMHP_RL_EV_ERROR, round, (uint64_t) (int64_t) FORMHP_RL_E_COMMIT_LENT_NOLIST, 0, lentc, 0);
                rc = FORMHP_RL_E_COMMIT_LENT_NOLIST;
            }
        }
        if (any) bump(K_COMMITS);
        if (rc != 0 && rc != FORMHP_RL_REDO) bump(K_ERRORS);
        const uint64_t dt = now_ns() - t0;
        bump(K_NS_SUM, dt);
        uint64_t prev = ctr[K_NS_MAX].load(std::memory_order_relaxed);
        while (dt > prev && !ctr[K_NS_MAX].compare_exchange_weak(prev, dt)) {
        }
        return rc;
    }
};

}  // namespace

extern "C" {

void* formhp_rl_commit_create(const FormhpRlCommitCfg* cfg, char* err, int errlen)
{
    auto say = [&](const char* m) {
        if (err != nullptr && errlen > 0) snprintf(err, (size_t) errlen, "%s", m);
    };
    if (cfg == nullptr || cfg->gate == nullptr || cfg->engine == nullptr) {
        say("commit: engine / gate missing");
        return nullptr;
    }
    if (cfg->dev_tier != 0 && (cfg->snap_base == 0 || cfg->snap_stride == 0 || cfg->tier_of == 0)) {
        say("commit: a device copy of the map needs the pinned snapshots");
        return nullptr;
    }
    if (cfg->dev_tier != 0 && (cfg->dev_slot == 0 || cfg->dev_lend == 0 || cfg->ops == nullptr || cfg->ops->htod == nullptr)) {
        say("commit: device tables incomplete / no copy entry point");
        return nullptr;
    }
    if (cfg->lent_code == 0 || cfg->lent_code == 3 || cfg->lent_code >= 255) {
        say("commit: lent_code must be formhp_placement.lent_tier(n_peers) (not the host 0, the CPU tier 3, the masked lane 255)");
        return nullptr;
    }
    return new (std::nothrow) Commit(*cfg);
}

void formhp_rl_commit_destroy(void* c) { delete (Commit*) c; }

int64_t formhp_rl_commit_push(void* h, uint32_t type, uint64_t a, uint64_t b, uint64_t cc, uint64_t d)
{
    Commit* c = (Commit*) h;
    if (c == nullptr) return -2;
    const uint64_t t = c->cmd_tail.load(std::memory_order_relaxed);
    if (t - c->cmd_head.load(std::memory_order_acquire) >= FORMHP_RL_CM_CMD_RING) return -1;
    FormhpRlCmd& s = c->cmd[t % FORMHP_RL_CM_CMD_RING];
    s.seq = ++c->seq;
    s.type = type;
    s.pad = 0;
    s.a = a;
    s.b = b;
    s.c = cc;
    s.d = d;
    c->cmd_tail.store(t + 1, std::memory_order_release);
    return (int64_t) s.seq;
}

int formhp_rl_commit_events(void* h, FormhpRlEvent* out, int n)
{
    Commit* c = (Commit*) h;
    if (c == nullptr || out == nullptr) return 0;
    int k = 0;
    uint64_t head = c->ev_head.load(std::memory_order_relaxed);
    const uint64_t tail = c->ev_tail.load(std::memory_order_acquire);
    while (head < tail && k < n) out[k++] = c->ev[(head++) % FORMHP_RL_CM_EV_RING];
    c->ev_head.store(head, std::memory_order_release);
    return k;
}

uint32_t formhp_rl_chunk_word(uint32_t gen, uint32_t state) { return ((gen & 0x3FFFFFu) << 2) | (state & 3u); }

uint32_t formhp_rl_u32_cas(uint64_t addr, uint32_t expected, uint32_t desired)
{
    uint32_t e = expected;
    __atomic_compare_exchange_n((uint32_t*) (uintptr_t) addr, &e, desired, false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);
    return e;
}

uint32_t formhp_rl_u32_load(uint64_t addr) { return __atomic_load_n((const uint32_t*) (uintptr_t) addr, __ATOMIC_SEQ_CST); }

void formhp_rl_u32_store(uint64_t addr, uint32_t v) { __atomic_store_n((uint32_t*) (uintptr_t) addr, v, __ATOMIC_SEQ_CST); }

void formhp_rl_commit_mark_dirty(void* h)
{
    Commit* c = (Commit*) h;
    if (c != nullptr) c->ext_dirty.store(1, std::memory_order_release);
}

void formhp_rl_commit_ret_complete(void* h, uint32_t ret_gen)
{
    Commit* c = (Commit*) h;
    if (c != nullptr) c->ret_complete.store(ret_gen, std::memory_order_release);
}

int formhp_rl_commit_stats(void* h, uint64_t* out, int n)
{
    Commit* c = (Commit*) h;
    if (c == nullptr || out == nullptr) return -1;
    int k = 0;
    for (; k < n && k < (int) K_N; ++k) out[k] = c->ctr[k].load(std::memory_order_relaxed);
    if (n > (int) K_EPOCH) out[K_EPOCH] = __atomic_load_n(&c->cfg.gate->epoch, __ATOMIC_RELAXED);
    if (n > (int) K_LEASE) out[K_LEASE] = c->lease_open ? 1 : 0;
    if (n > (int) K_PENDING) out[K_PENDING] = (c->snap_slot >= 0 || c->n_waits > 0) ? 1 : 0;   // read with the engine idle (a RUN's end)
    return k;
}

int formhp_rl_host_commit(void* args, uint64_t user, uint64_t round)
{
    (void) user;
    Commit* c = (Commit*) args;
    return c == nullptr ? -1008 : c->run(round);
}

// ---- formhp-handbacknopause-1108: the ROUND-HEAD POST (contract in the header) ----------------------------------------------------------------------------
// 0 = nothing pending / issued (``*issued``), else the error (-1017 or the driver's code)
static int rl_post_issue(FormhpRlPost* p, void* stream, uint64_t round_plus1, bool* issued)
{
    *issued = false;
    const uint64_t s = __atomic_load_n(&p->seq, __ATOMIC_ACQUIRE);
    if (s == __atomic_load_n(&p->done, __ATOMIC_ACQUIRE)) return 0;
    const FormhpRlOps* o = (const FormhpRlOps*) (uintptr_t) p->ops;
    if (o == nullptr || p->n > FORMHP_RL_POST_ITEMS) {
        p->errors += 1;
        p->last_rc = -1017;
        return -1017;
    }
    // formhp-round-stamp-1111 step 2 + review B1 (mirrors post_issue_rule in formhp_round_run.py one by one): the stamp word is
    // R | (strict << 63). Earlier heads always leave the post pending (deferred). AT the head it is given out. PAST the head: a STRICT post
    // stays pending for the Python fallback (late counted) -- only for posts that are coupled to a peer record (step 3); an UNSTRICT post is
    // given out at the later head too (late counted as statistics only): a missed head must never strand a plain hand-back post. Unstamped
    // (low word 0) and Python's own apply (round_plus1 == 0, the pause / RUN-end path) keep today's behavior: issue now.
    // formhp-nohalt-1120: VOID drops the post at any look; HELD waits AT the head for Python's release (see the header). The round is the low 61 bits.
    uint64_t w = __atomic_load_n(&p->at_round, __ATOMIC_ACQUIRE);
    if ((w & FORMHP_RL_POST_VOID) != 0) {
        p->voided += 1;
        __atomic_store_n(&p->done, s, __ATOMIC_RELEASE);
        return 0;
    }
    const uint64_t at = w & FORMHP_RL_POST_ROUND_MASK;
    if (round_plus1 != 0 && at != 0 && round_plus1 != at) {
        if (round_plus1 < at) {
            p->deferred += 1;
            return 0;                              // no error: the round goes on, the post stays pending
        }
        p->late += 1;                              // past the head: counted either way
        if (w >> 63) return 0;                     // strict: held for the Python fallback (post_late reads the word)
    }
    if ((w & FORMHP_RL_POST_HELD) != 0) {
        if (round_plus1 == 0) return 0;            // Python's own apply never issues a post it has not released (its peer record is not out)
        const uint64_t limit = p->hold_limit_ns != 0 ? p->hold_limit_ns : FORMHP_RL_POST_HOLD_NS;
        const uint64_t t_w = now_ns();
        for (;;) {
            w = __atomic_load_n(&p->at_round, __ATOMIC_ACQUIRE);
            if ((w & (FORMHP_RL_POST_HELD | FORMHP_RL_POST_VOID)) != FORMHP_RL_POST_HELD) break;
            if (now_ns() - t_w > limit) {
                p->errors += 1;
                p->last_rc = -1019;
                return -1019;                      // the release never came: a named ERROR end of the RUN, never a flip without the peers' record
            }
            cpu_relax();
        }
        const uint64_t d_w = now_ns() - t_w;
        p->holds += 1;
        p->hold_ns += d_w;
        if (d_w > p->hold_ns_max) p->hold_ns_max = d_w;
        if ((w & FORMHP_RL_POST_VOID) != 0) {
            p->voided += 1;
            __atomic_store_n(&p->done, s, __ATOMIC_RELEASE);
            return 0;
        }
    }
    const uint64_t t0 = now_ns();
    int rc = 0;
    for (uint64_t i = 0; i < p->n && rc == 0; ++i) {
        const FormhpRlPostItem& it = p->item[i];
        if (it.dst != 0 && it.bytes != 0) rc = o->htod(it.dst, it.src, (size_t) it.bytes, stream);
        if (rc == 0 && it.graph != 0) rc = o->graph_launch((void*) (uintptr_t) it.graph, stream);
    }
    if (rc == 0 && p->event != 0) rc = o->event_record((void*) (uintptr_t) p->event, stream);
    if (rc != 0) {
        p->errors += 1;
        p->last_rc = rc;
        return rc;
    }
    const uint64_t d = now_ns() - t0;
    p->ns_sum += d;
    if (d > p->ns_max) p->ns_max = d;
    p->posts += 1;
    if (round_plus1 == 0) p->by_python += 1;
    __atomic_store_n(&p->round, round_plus1, __ATOMIC_RELEASE);
    __atomic_store_n(&p->done, s, __ATOMIC_RELEASE);
    *issued = true;
    return 0;
}

int formhp_rl_native_post(void* args, uint64_t user, uint64_t round, void* stream)
{
    (void) user;
    FormhpRlPost* p = (FormhpRlPost*) args;
    if (p == nullptr) return -1017;
    // formhp-nohalt-1120: the head this look stands at, seq-cst BEFORE the seq load of rl_post_issue (the publish reads it behind its seq store)
    __atomic_store_n(&p->head, round + 1, __ATOMIC_SEQ_CST);
    bool issued = false;
    return rl_post_issue(p, stream, round + 1, &issued);
}

uint64_t formhp_rl_post_publish(void* args, uint64_t seq)
{
    FormhpRlPost* p = (FormhpRlPost*) args;
    if (p == nullptr) return ~(uint64_t) 0;
    __atomic_store_n(&p->seq, seq, __ATOMIC_SEQ_CST);
    return __atomic_load_n(&p->head, __ATOMIC_SEQ_CST);
}

int formhp_rl_post_apply(void* args)
{
    FormhpRlPost* p = (FormhpRlPost*) args;
    if (p == nullptr) return -1017;
    bool issued = false;
    const int rc = rl_post_issue(p, (void*) (uintptr_t) p->stream, 0, &issued);
    if (rc != 0) return rc < 0 ? rc : -rc;   // a driver code as a negative: 1 stays 'issued'
    return issued ? 1 : 0;
}

int formhp_rl_post_abi(uint64_t* out, int n)
{
    // review handbacknopause-1108 A8: the scalar fields' order too (a swap of two equally sized fields keeps every sizeof)
    // formhp-round-stamp-1111 step 2: + offsetof(at_round) + offsetof(late) -- 11 words (old library vs new Python: drift, named by the caller)
    if (out == nullptr || n < 11) return -1;
    out[0] = sizeof(FormhpRlPost);
    out[1] = sizeof(FormhpRlPostItem);
    out[2] = FORMHP_RL_POST_ITEMS;
    out[3] = offsetof(FormhpRlPost, item);
    out[4] = offsetof(FormhpRlPost, done);
    out[5] = offsetof(FormhpRlPost, ops);
    out[6] = offsetof(FormhpRlPost, event);
    out[7] = offsetof(FormhpRlPost, n);
    out[8] = offsetof(FormhpRlPostItem, graph);
    out[9] = offsetof(FormhpRlPost, at_round);
    out[10] = offsetof(FormhpRlPost, late);
    return 11;
}

int formhp_rl_native_commit_apply(void* args, uint64_t user, uint64_t round, void* stream)
{
    (void) user;
    (void) round;
    Commit* c = (Commit*) args;
    if (c == nullptr) return -1008;
    int rc = 0;
    const FormhpRlOps* o = c->cfg.ops;
    if (c->snap_slot >= 0 && c->cfg.dev_tier != 0) {
        const size_t n = (size_t) c->cfg.layers * (size_t) c->cfg.experts;
        const uint64_t b = c->cfg.snap_base + (uint64_t) c->snap_slot * c->cfg.snap_stride;
        if ((rc = o->htod(c->cfg.dev_tier, b + c->snap_off(0), n, stream)) != 0) return rc;
        if ((rc = o->htod(c->cfg.dev_slot, b + c->snap_off(1), n * 2, stream)) != 0) return rc;
        if ((rc = o->htod(c->cfg.dev_lend, b + c->snap_off(2), n * 4, stream)) != 0) return rc;
        if (c->rows() && c->cfg.dev_cpu_row != 0 && (rc = o->htod(c->cfg.dev_cpu_row, b + c->snap_off(3), n * 4, stream)) != 0) return rc;
        c->snap_slot = -1;
    }
    for (int i = 0; i < c->n_waits; ++i) {
        if (o == nullptr || o->stream_wait_event == nullptr) return -1008;
        if ((rc = o->stream_wait_event(stream, (void*) (uintptr_t) c->waits[i], 0u)) != 0) return rc;
    }
    c->n_waits = 0;
    return 0;
}

}  // extern "C"
