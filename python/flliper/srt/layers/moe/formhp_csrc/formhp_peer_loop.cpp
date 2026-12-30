// SPDX-License-Identifier: Apache-2.0
// formhp-pkge-1027: the Form B peer's round driver in C++ (see formhp_peer_loop.h for the contract and the Fremdprojekte line).
// Build: g++ -std=c++17 -O2 -Wall -Wextra -Werror -pthread -fPIC -shared formhp_peer_loop.cpp (formhp_peer_graph.py does it once per
// source hash into the door library cache dir). No CUDA header: the driver entry points come in as a table.
#include "formhp_peer_loop.h"

#include <errno.h>
#include <pthread.h>
#include <sched.h>
#include <stdio.h>
#include <string.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <new>
#include <thread>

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

inline uint64_t ld_acq(uint64_t addr) { return __atomic_load_n((const uint64_t*) (uintptr_t) addr, __ATOMIC_ACQUIRE); }
inline uint64_t ld_vol(uint64_t addr, int idx) { return (uint64_t) ((const volatile int64_t*) (uintptr_t) addr)[idx]; }

struct Cmd {
    uint64_t round = 0;
    int32_t rows = 0;
    int64_t arm[3] = {-1, 0, -1};
    uint64_t t_submit = 0;
};

enum Counter {
    C_COMMANDS,
    C_SERVED,
    C_ARM_ENDED,
    C_ERRORS,
    C_FAST,
    C_LATE,
    C_FIXES,
    C_SPINS,
    C_BLOCKS,
    C_SETUP_ERRNO,
    C_TID,
    C_PINNED,
    C_HANDOFF_SUM,
    C_HANDOFF_MAX,
    C_PLAIN,
    C_N
};

struct Engine {
    FormhpPeerLoopCfg cfg;
    FormhpPeerLoopOps ops;
    std::atomic<void*> arm_exec[FORMHP_PEER_LOOP_MAX_ROWS + 1];
    std::atomic<void*> body_exec[FORMHP_PEER_LOOP_MAX_ROWS + 1];
    std::atomic<void*> plain_exec[FORMHP_PEER_LOOP_MAX_ROWS + 1];
    const int64_t* ring = nullptr;  // the board (set_board): written by the host's process
    int32_t n_ring = 0;
    const int8_t* tables = nullptr;
    size_t n_table = 0;
    int me = 0;
    std::mutex mu;
    std::condition_variable cv_cmd, cv_done, cv_ready;
    bool has_cmd = false, has_result = false, busy = false, stop = false, ready = false;
    int setup_rc = 0;  // nonzero: every command answers ERROR / OP_SETUP with it
    char setup_err[160] = {0};
    Cmd cmd;
    FormhpPeerLoopResult result;
    std::thread th;
    std::atomic<uint64_t> ctr[C_N];

    Engine(const FormhpPeerLoopCfg& c, const FormhpPeerLoopOps& o) : cfg(c), ops(o)
    {
        for (auto& a : arm_exec) a.store(nullptr);
        for (auto& b : body_exec) b.store(nullptr);
        for (auto& p : plain_exec) p.store(nullptr);
        for (auto& x : ctr) x.store(0);
        memset(&result, 0, sizeof(result));
    }

    void bump(Counter c, uint64_t by = 1) { ctr[c].fetch_add(by, std::memory_order_relaxed); }

    // The host announced this round and the table it named gives this card nothing. The kernels of the full body would find the same: neither the entry nor the table in force changes under a round.
    bool nothing_in_ram(uint64_t round) const
    {
        if (ring == nullptr) return false;
        const int64_t e = __atomic_load_n(ring + round % (uint64_t) n_ring, __ATOMIC_ACQUIRE);
        return (e >> 1) == (int64_t) (round + 1ull) && memchr(tables + (size_t) (e & 1) * n_table, (unsigned char) me, n_table) == nullptr;
    }

    bool setup_thread()
    {
        ctr[C_TID].store((uint64_t) syscall(SYS_gettid));
        if (cfg.n_cpus > 0) {
            cpu_set_t set;
            CPU_ZERO(&set);
            for (int i = 0; i < cfg.n_cpus && i < FORMHP_PEER_LOOP_MAX_CPUS; ++i) CPU_SET(cfg.cpus[i], &set);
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

    void fail(FormhpPeerLoopResult& r, int op, int code)
    {
        r.status = FORMHP_PEER_LOOP_ERROR;
        r.error_op = op;
        r.error_code = code;
        r.t_done_ns = now_ns();
    }

    FormhpPeerLoopResult execute(const Cmd& c)
    {
        FormhpPeerLoopResult r;
        memset(&r, 0, sizeof(r));
        r.round = c.round;
        r.rows = c.rows;
        r.t_submit_ns = c.t_submit;
        if (setup_rc != 0) {
            fail(r, FORMHP_PEER_LOOP_OP_SETUP, setup_rc);
            return r;
        }
        int64_t* pre = (int64_t*) (uintptr_t) cfg.pre_host;
        int64_t* arm = (int64_t*) (uintptr_t) cfg.arm_host;
        pre[0] = (int64_t) c.round;
        pre[1] = 0;  // the abort word: a soft decline / the capture's DRY word never survives into the next arm
        arm[0] = c.arm[0];
        arm[1] = c.arm[1];
        arm[2] = c.arm[2];
        __atomic_thread_fence(__ATOMIC_SEQ_CST);  // the pinned words are written before the copies that read them are queued
        void* s = cfg.stream;
        int rc;
        if (cfg.order_event != nullptr && (rc = ops.stream_wait_event(s, cfg.order_event, 0u)) != 0) {
            fail(r, FORMHP_PEER_LOOP_OP_WAIT_ORDER, rc);
            return r;
        }
        const uint64_t want = c.round + 1ull;
        int32_t rows = c.rows;
        for (int attempt = 0;; ++attempt) {
            void* ax = arm_exec[rows].load();
            void* bx = body_exec[rows].load();
            if ((rc = ops.memcpy_htod_async((unsigned long long) cfg.pre_dev, pre, 2 * sizeof(int64_t), s)) != 0 ||
                (rc = ops.memcpy_htod_async((unsigned long long) cfg.arm_dev, arm, 3 * sizeof(int64_t), s)) != 0) {
                fail(r, FORMHP_PEER_LOOP_OP_COPY, rc);
                return r;
            }
            if ((rc = ops.graph_launch(ax, s)) != 0) {
                fail(r, FORMHP_PEER_LOOP_OP_ARM_LAUNCH, rc);
                return r;
            }
            if ((rc = ops.event_record(cfg.arm_event, s)) != 0) {
                fail(r, FORMHP_PEER_LOOP_OP_ARM_RECORD, rc);
                return r;
            }
            const uint64_t t_arm = now_ns();
            if (attempt == 0) r.t_armed_ns = t_arm;
            // the arm phase. Hot hand-off: a bounded spin on the started word (Basalt finish: a blocking sync would wake the hand-off late) -- cfg.spin_ns after the
            // arm launch, and never longer. Then NO nap loop (a nap loop is a clock: it wakes the engine thread every 20-200 us for as long as the peer idles): the thread
            // blocks ONCE in cuEventSynchronize on the arm event (a blocking-sync event: the thread sleeps in the driver) and the arm graph's end -- the request arrived and
            // the kernel stored the started word, or a soft decline / release ended it -- wakes it. The body graph is queued behind the arm graph on the same stream either
            // way, so the late hand-off costs the driver's wake, not a poll interval.
            int handoff = 0;
            uint64_t spins = 0, blocks = 0;
            uint32_t n = 0;
            bool ended = false;
            for (;;) {
                if (ld_acq(cfg.started_addr) == want) {
                    handoff = 1;
                    break;
                }
                if ((++n & 63u) == 0u) {
                    const int q = ops.event_query(cfg.arm_event);
                    if (q == 0) {  // the arm graph has ended: its started store (if any) is visible now
                        ended = true;
                        break;
                    }
                    if (q != ops.not_ready) {
                        r.spins += spins;
                        fail(r, FORMHP_PEER_LOOP_OP_ARM_QUERY, q);
                        return r;
                    }
                    if (now_ns() - t_arm >= cfg.spin_ns) break;  // the spin budget is spent: sleep in the driver
                }
                ++spins;
                cpu_relax();
            }
            if (handoff == 0) {
                if (!ended) {
                    ++blocks;
                    if ((rc = ops.event_synchronize(cfg.arm_event)) != 0) {
                        r.spins += spins;
                        r.blocks += blocks;
                        fail(r, FORMHP_PEER_LOOP_OP_ARM_SYNC, rc);
                        return r;
                    }
                }
                if (ld_acq(cfg.started_addr) == want) handoff = 2;
            }
            r.spins += spins;
            r.blocks += blocks;
            bump(C_SPINS, spins);
            bump(C_BLOCKS, blocks);
            if (handoff != 0) {
                const uint64_t t_seen = now_ns();
                r.t_started_ns = t_seen;
                void* px = plain_exec[rows].load();
                const bool plain = px != nullptr && nothing_in_ram(c.round);
                if ((rc = ops.graph_launch(plain ? px : bx, s)) != 0) {
                    fail(r, FORMHP_PEER_LOOP_OP_BODY_LAUNCH, rc);
                    return r;
                }
                if ((rc = ops.event_record(cfg.body_event, s)) != 0) {
                    fail(r, FORMHP_PEER_LOOP_OP_BODY_RECORD, rc);
                    return r;
                }
                r.t_body_ns = now_ns();
                const uint64_t ho = r.t_body_ns - t_seen;
                bump(handoff == 1 ? C_FAST : C_LATE);
                if (plain) bump(C_PLAIN);
                bump(C_HANDOFF_SUM, ho);
                uint64_t prev = ctr[C_HANDOFF_MAX].load(std::memory_order_relaxed);
                while (ho > prev && !ctr[C_HANDOFF_MAX].compare_exchange_weak(prev, ho)) {
                }
                r.handoff = handoff;
                // the body: ~30 ms of device work, the next request is milliseconds behind its end -> asleep in the driver
                if ((rc = ops.event_synchronize(cfg.body_event)) != 0) {
                    fail(r, FORMHP_PEER_LOOP_OP_BODY_SYNC, rc);
                    return r;
                }
                r.status = FORMHP_PEER_LOOP_SERVED;
                r.rows = rows;
                r.t_done_ns = now_ns();
                return r;
            }
            // the arm graph ended without a pass. A soft ROWS decline names the header's row count: re-arm that program here (the request
            // is still unconsumed; the next copy resets the abort word) -- Python never sees the wrong guess.
            const uint64_t a = ld_vol(cfg.snap_addr, cfg.snap_abort_idx);
            if ((a >> 56) == FORMHP_PEER_LOOP_SOFT_REASON && ((a >> 48) & 0xFFull) == FORMHP_PEER_LOOP_SOFT_ROWS &&
                attempt < FORMHP_PEER_LOOP_MAX_FIXES) {
                const int64_t hr = (int64_t) (ld_vol(cfg.snap_addr, cfg.snap_value_idx) & 0xFFFFFFFFull);
                if (hr >= 1 && hr <= FORMHP_PEER_LOOP_MAX_ROWS && hr != rows && arm_exec[hr].load() != nullptr &&
                    body_exec[hr].load() != nullptr) {
                    rows = (int32_t) hr;
                    ++r.row_fixes;
                    bump(C_FIXES);
                    continue;
                }
            }
            r.status = FORMHP_PEER_LOOP_ARM_ENDED;
            r.rows = rows;
            r.t_done_ns = now_ns();
            return r;
        }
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
                if (!has_cmd) return;  // stop with nothing queued
                c = cmd;
                has_cmd = false;
            }
            const FormhpPeerLoopResult r = execute(c);
            switch (r.status) {
                case FORMHP_PEER_LOOP_SERVED: bump(C_SERVED); break;
                case FORMHP_PEER_LOOP_ARM_ENDED: bump(C_ARM_ENDED); break;
                default: bump(C_ERRORS); break;
            }
            {
                std::lock_guard<std::mutex> lk(mu);
                result = r;
                has_result = true;
            }
            cv_done.notify_all();
        }
    }
};

}  // namespace

extern "C" {

void* formhp_peer_loop_create(const FormhpPeerLoopCfg* cfg, const FormhpPeerLoopOps* ops, char* err, int errlen)
{
    auto say = [&](const char* m) {
        if (err != nullptr && errlen > 0) snprintf(err, (size_t) errlen, "%s", m);
    };
    if (cfg == nullptr || ops == nullptr) {
        say("null cfg / ops");
        return nullptr;
    }
    if (ops->graph_launch == nullptr || ops->event_record == nullptr || ops->event_query == nullptr || ops->event_synchronize == nullptr ||
        ops->stream_wait_event == nullptr || ops->memcpy_htod_async == nullptr) {
        say("a driver entry point is null (graph_launch / event_record / event_query / event_synchronize / stream_wait_event / memcpy)");
        return nullptr;
    }
    if (cfg->arm_event == nullptr || cfg->body_event == nullptr || cfg->started_addr == 0 || cfg->snap_addr == 0 || cfg->pre_host == 0 ||
        cfg->pre_dev == 0 || cfg->arm_host == 0 || cfg->arm_dev == 0) {
        say("a null event or address (arm_event / body_event / started / snapshot / pre / arm)");
        return nullptr;
    }
    if ((cfg->started_addr & 7u) || (cfg->snap_addr & 7u) || (cfg->pre_host & 7u) || (cfg->pre_dev & 7u) || (cfg->arm_host & 7u) ||
        (cfg->arm_dev & 7u)) {
        say("an address is not 8 B aligned");
        return nullptr;
    }
    if (cfg->snap_abort_idx < 0 || cfg->snap_abort_idx >= 64 || cfg->snap_value_idx < 0 || cfg->snap_value_idx >= 64 || cfg->n_cpus < 0 ||
        cfg->n_cpus > FORMHP_PEER_LOOP_MAX_CPUS) {
        say("snapshot index / cpu count out of range");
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

int formhp_peer_loop_set_graph(void* h, int32_t rows, void* arm_exec, void* body_exec)
{
    Engine* e = (Engine*) h;
    if (e == nullptr || rows < 1 || rows > FORMHP_PEER_LOOP_MAX_ROWS || arm_exec == nullptr || body_exec == nullptr) return FORMHP_PEER_LOOP_E_ROWS;
    e->arm_exec[rows].store(arm_exec);
    e->body_exec[rows].store(body_exec);
    return 0;
}

int formhp_peer_loop_set_plain(void* h, int32_t rows, void* body_exec)
{
    Engine* e = (Engine*) h;
    if (e == nullptr || rows < 1 || rows > FORMHP_PEER_LOOP_MAX_ROWS) return FORMHP_PEER_LOOP_E_ROWS;
    e->plain_exec[rows].store(body_exec);
    return 0;
}

int formhp_peer_loop_set_board(void* h, const int64_t* ring, int32_t n_ring, const int8_t* tables, uint64_t n, int32_t me)
{
    Engine* e = (Engine*) h;
    if (e == nullptr) return FORMHP_PEER_LOOP_E_CLOSED;
    std::lock_guard<std::mutex> lk(e->mu);
    if (e->busy) return FORMHP_PEER_LOOP_E_BUSY;
    const bool on = ring != nullptr && n_ring > 0 && tables != nullptr && n > 0;
    e->ring = on ? ring : nullptr;
    e->n_ring = n_ring;
    e->tables = tables;
    e->n_table = (size_t) n;
    e->me = me;
    return 0;
}

int formhp_peer_loop_submit(void* h, uint64_t round, int32_t rows, int64_t arm0, int64_t arm1, int64_t arm2)
{
    Engine* e = (Engine*) h;
    if (e == nullptr) return FORMHP_PEER_LOOP_E_CLOSED;
    if (rows < 1 || rows > FORMHP_PEER_LOOP_MAX_ROWS || e->arm_exec[rows].load() == nullptr || e->body_exec[rows].load() == nullptr)
        return FORMHP_PEER_LOOP_E_ROWS;
    {
        std::lock_guard<std::mutex> lk(e->mu);
        if (e->stop) return FORMHP_PEER_LOOP_E_CLOSED;
        if (e->busy) return FORMHP_PEER_LOOP_E_BUSY;
        e->cmd.round = round;
        e->cmd.rows = rows;
        e->cmd.arm[0] = arm0;
        e->cmd.arm[1] = arm1;
        e->cmd.arm[2] = arm2;
        e->cmd.t_submit = now_ns();
        e->has_cmd = true;
        e->busy = true;
    }
    e->bump(C_COMMANDS);
    e->cv_cmd.notify_one();
    return 0;
}

int formhp_peer_loop_wait(void* h, uint64_t timeout_ns, FormhpPeerLoopResult* out)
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

int formhp_peer_loop_stats(void* h, uint64_t* out, int n)
{
    Engine* e = (Engine*) h;
    if (e == nullptr || out == nullptr) return 0;
    const int m = n < (int) C_N ? n : (int) C_N;
    for (int i = 0; i < m; ++i) out[i] = e->ctr[i].load(std::memory_order_relaxed);
    return m;
}

void formhp_peer_loop_destroy(void* h)
{
    Engine* e = (Engine*) h;
    if (e == nullptr) return;
    {
        std::lock_guard<std::mutex> lk(e->mu);
        e->stop = true;
    }
    e->cv_cmd.notify_all();
    if (e->th.joinable()) e->th.join();
    delete e;
}

int formhp_peer_loop_abi(uint64_t* out, int n)
{
    const uint64_t v[8] = {FORMHP_PEER_LOOP_ABI,
                           sizeof(FormhpPeerLoopCfg),
                           sizeof(FormhpPeerLoopOps),
                           sizeof(FormhpPeerLoopResult),
                           offsetof(FormhpPeerLoopCfg, spin_ns),
                           offsetof(FormhpPeerLoopCfg, cpus),
                           offsetof(FormhpPeerLoopResult, t_submit_ns),
                           FORMHP_PEER_LOOP_MAX_ROWS};
    if (out == nullptr || n < 8) return -1;
    for (int i = 0; i < 8; ++i) out[i] = v[i];
    return 8;
}

}  // extern "C"
