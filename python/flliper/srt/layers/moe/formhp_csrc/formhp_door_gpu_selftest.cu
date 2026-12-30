// SPDX-License-Identifier: Apache-2.0
// Form B spin-door: GPU parity / protocol self-test (WP15 part A). COMPILED ONLY in part A; run it inside a gpuq window
// (see formhp-h-1025.md for the exact command lines). One process, host card = --device, CPU tier = the real poller thread
// of formhp_door_poller.cpp with a CHECKING tier (verifies the GPU's payload bit for bit, then widens bf16 -> f32).
//
//   formhp_door_gpu_selftest --device N [--case all|roundtrip|graph|deadline|extabort|cpuabort|loadmodes|claim|peer|bench|ab]
//        [--rounds R] [--layers L] [--claim atomic|loadstore] [--load acquire|relaxed|mmio] [--peer-device M]
//        [--poller-cpu C] [--poller-nice N] [--allow-abort]   (oversubscription: pin the poller, compete for its core, a clean abort passes)
//   formhp-o-1025 latency options (all default to the FIXED behaviour; each flag turns one piece back to the old behaviour for A/B):
//        [--copy fused|mlp|serial] [--copy-threads T] [--copy-unroll U]   response copy: fused wait+copy (default) | separate MLP copy | WP15 serial copy
//        [--tier check|stub|empty] [--rows N] [--fill every|once] [--gap-us G]   what the CPU tier does / payload rows / refill per layer / GPU idle between store and wait
//        [--poller-rt P] [--resp-flush 0|1] [--inround-spin 0|1] [--no-trace]   poller SCHED_FIFO prio (0 = off), response write-back, no nap inside a round
//        --case bench   = graph run with tier=empty, fill=once, no verification: the door's own cost (prints BREAKDOWN + POLLER lines)
//        --case ab      = the whole A/B matrix in one process (needs --poller-cpu); one FORMHP-DOOR-AB summary line per variant
//
// Output: one line per case, "FORMHP-DOOR-SELFTEST <case> PASS|FAIL ..."; exit code 0 iff every selected case passed.
// `all` = roundtrip graph deadline extabort cpuabort loadmodes. `claim` (atom.cas.sys on host memory needs PCIe atomics) and
// `peer` (needs a second card) are opt-in.
#include <stdarg.h>
#include <pthread.h>
#include <sched.h>
#include <sys/resource.h>
#include <unistd.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <string>
#include <thread>
#include <vector>

#include "formhp_door_device.cuh"
#include "formhp_door_poller.hpp"

extern "C" {
void formhp_door_endpoint_defaults(FormhpDoorEndpoint* ep);
cudaError_t formhp_door_launch_store(FormhpDoorEndpoint, const void*, const int32_t*, const float*, int32_t, int32_t, cudaStream_t);
cudaError_t formhp_door_launch_wait(FormhpDoorEndpoint, int32_t, int32_t, int32_t, cudaStream_t);
cudaError_t formhp_door_launch_copy_resp(FormhpDoorEndpoint, int32_t, float*, int32_t, cudaStream_t);
cudaError_t formhp_door_launch_copy_resp_ex(FormhpDoorEndpoint, int32_t, float*, int32_t, int32_t, int32_t, cudaStream_t);
cudaError_t formhp_door_launch_copy_resp_serial(FormhpDoorEndpoint, int32_t, float*, int32_t, cudaStream_t);
cudaError_t formhp_door_launch_wait_copy(FormhpDoorEndpoint, int32_t, int32_t, float*, int32_t, int32_t, int32_t, cudaStream_t);
cudaError_t formhp_door_launch_respond(FormhpDoorEndpoint, const float*, int32_t, int32_t, cudaStream_t);
cudaError_t formhp_door_launch_round_advance(unsigned long long*, cudaStream_t);
}

#define CK(x)                                                                                                    \
    do {                                                                                                         \
        cudaError_t e_ = (x);                                                                                    \
        if (e_ != cudaSuccess) {                                                                                 \
            fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #x, __FILE__, __LINE__, cudaGetErrorString(e_));    \
            exit(2);                                                                                             \
        }                                                                                                        \
    } while (0)

static int g_fail = 0;
static void report(const char* name, bool ok, const char* fmt = "", ...) __attribute__((format(printf, 3, 4)));
static void report(const char* name, bool ok, const char* fmt, ...)
{
    char buf[1000];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    printf("FORMHP-DOOR-SELFTEST %s %s %s\n", name, ok ? "PASS" : "FAIL", buf);
    fflush(stdout);
    if (!ok) ++g_fail;
}

// ---- deterministic payload pattern (host + device agree) ---------------------------------------------------------------
__host__ __device__ static inline uint16_t pat_x(uint64_t round, uint32_t layer, uint32_t i)
{
    return (uint16_t) (0x3f80u + ((round * 131u + layer * 17u + i * 3u) & 0x3fu));
}
__host__ __device__ static inline int32_t pat_id(uint64_t round, uint32_t layer, uint32_t i) { return (int32_t) ((round * 7u + layer * 5u + i) % 512u); }
__host__ __device__ static inline float pat_w(uint64_t round, uint32_t layer, uint32_t i) { return 0.01f * (float) ((round + layer + i) % 100u); }

__global__ void fill_payload_kernel(uint16_t* x, int32_t* ids, float* w, const formhp_u64* d_state, uint32_t layer, uint32_t n_x,
                                    uint32_t n_id)
{
    const uint64_t round = d_state[FORMHP_DSTATE_ROUND];
    for (uint32_t i = threadIdx.x; i < n_x; i += blockDim.x) x[i] = pat_x(round, layer, i);
    for (uint32_t i = threadIdx.x; i < n_id; i += blockDim.x) {
        ids[i] = pat_id(round, layer, i);
        w[i] = pat_w(round, layer, i);
    }
}

// a peer-card compute stand-in: widen the request's bf16 rows (read from the mapped mailbox) into f32 rows
__global__ void peer_widen_kernel(FormhpDoorEndpoint ep, int32_t layer, float* out, int32_t n_rows)
{
    volatile formhp_u64* st = ep.d_state;
    const formhp_u64 seq = formhp_door_seq(st[FORMHP_DSTATE_ROUND], (formhp_u64) layer, ep.layers_per_round);
    const uint32_t* src = (const uint32_t*) (ep.door + formhp_geom_req_slot_off(&ep.geom, seq));
    const uint32_t n = (uint32_t) n_rows * ep.geom.hidden / 2u;
    for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
        uint32_t u;
        asm volatile("ld.global.cv.u32 %0, [%1];" : "=r"(u) : "l"(src + i) : "memory");
        out[2 * i] = __uint_as_float(u << 16);
        out[2 * i + 1] = __uint_as_float(u & 0xffff0000u);
    }
}

// stand-in for the GPU's own work between the request store and the wait (attention + dense + GPU experts): one thread idles `ns`
__global__ void delay_kernel(uint64_t ns)
{
    if (threadIdx.x != 0) return;
    const formhp_u64 t0 = formhp_now_ns();
    while (formhp_now_ns() - t0 < ns) {
    }
}

// ---- rig --------------------------------------------------------------------------------------------------------------
struct Args {
    int device = 0, peer_device = -1;
    uint32_t rounds = 64, layers = FORMHP_DOOR_LAYERS_PER_ROUND;
    std::string which = "all";
    uint32_t claim = FORMHP_CLAIM_LOADSTORE, load = FORMHP_LD_ACQUIRE;
    int poller_cpu = -1, poller_nice = 0;
    uint32_t deadline_ms = 0;  // 0 = protocol default (FORMHP_DOOR_DEADLINE_DONE_NS); soak diagnosis: raise it to separate a poller stall from a protocol bug
    bool allow_abort = false;  // oversubscription run: a CLEAN abort (all invariants) counts as pass, a hang or a torn record does not
    // formhp-o-1025 (defaults = the fixed behaviour)
    uint32_t copy_mode = FORMHP_COPY_FUSED;
    int copy_threads = FORMHP_DOOR_COPY_THREADS, copy_unroll = FORMHP_DOOR_COPY_UNROLL;
    std::string tier = "check";  // check = verify every bit + widen (WP15), stub = widen only, empty = nothing (the door's own cost)
    uint32_t rows = 0;           // 0 = geometry max_rows
    bool fill_every = true;      // a fill kernel per layer (changing pattern: needed to verify); false = filled once, static payload
    uint32_t gap_us = 0;         // GPU idle between store and wait
    int poller_rt = 1, resp_flush = 1, inround_spin = 1;
    bool trace = true;
    bool verify() const { return fill_every && tier != "empty"; }
};

struct CheckTier {  // user data of the checking tier
    FormhpDoorGeom geom;
    uint32_t layers;
    std::atomic<uint64_t> calls{0}, bad{0};
};

static int checking_tier(void* user, const FormhpTierCall* c)
{
    CheckTier* t = (CheckTier*) user;
    const uint64_t round = (c->seq - 1) / t->layers;
    const uint32_t layer = (uint32_t) ((c->seq - 1) % t->layers);
    uint64_t bad = 0;
    for (uint32_t i = 0; i < c->n_rows * c->geom.hidden; ++i) bad += c->x[i] != pat_x(round, layer, i);
    for (uint32_t i = 0; i < c->n_rows * c->geom.topk; ++i) {
        bad += c->ids[i] != pat_id(round, layer, i);
        bad += c->w[i] != pat_w(round, layer, i);
    }
    t->calls.fetch_add(1);
    t->bad.fetch_add(bad);
    return formhp_cpu_tier_stub(nullptr, c);
}

static int empty_tier(void*, const FormhpTierCall*) { return 0; }  // the door's own cost: no read, no widen, no write

struct Rig {
    Args a;
    FormhpDoorGeom geom;
    uint32_t rows;
    uint8_t* h_door = nullptr;
    formhp_word_t* h_mir = nullptr;
    FormhpDoorEndpoint ep;
    formhp_u64* d_state = nullptr;
    uint16_t* d_x = nullptr;
    int32_t* d_ids = nullptr;
    float* d_w = nullptr;
    float* d_resp = nullptr;  // [layers][rows*hidden]
    formhp_u64* d_trace = nullptr;  // [layers][FORMHP_TRACE_STRIDE] %globaltimer stamps of the last round
    cudaStream_t s;
    CheckTier tier;
    FormhpPoller* poller = nullptr;
    FormhpPollerCfg pcfg;

    formhp_word_t* mirror(int i) { return (formhp_word_t*) ((uint8_t*) h_mir + (size_t) i * FORMHP_ABORT_MIRROR_BYTES); }
    formhp_word_t* host_word(uint64_t off) { return (formhp_word_t*) (h_door + off); }

    explicit Rig(const Args& args, uint64_t deadline_ns = FORMHP_DOOR_DEADLINE_DONE_NS) : a(args)
    {
        if (args.deadline_ms) deadline_ns = (uint64_t) args.deadline_ms * 1000000ull;
        CK(cudaSetDevice(a.device));
        geom = formhp_geom_default();
        rows = (a.rows != 0 && a.rows <= geom.max_rows) ? a.rows : geom.max_rows;
        const size_t door_bytes = formhp_geom_total_bytes(&geom);
        CK(cudaHostAlloc((void**) &h_door, door_bytes, cudaHostAllocMapped | cudaHostAllocPortable));
        CK(cudaHostAlloc((void**) &h_mir, (size_t) FORMHP_ABORT_MAX_PARTICIPANTS * FORMHP_ABORT_MIRROR_BYTES,
                         cudaHostAllocMapped | cudaHostAllocPortable));
        memset(h_door, 0, door_bytes);
        memset(h_mir, 0, (size_t) FORMHP_ABORT_MAX_PARTICIPANTS * FORMHP_ABORT_MIRROR_BYTES);
        void *d_door, *d_mir;
        CK(cudaHostGetDevicePointer(&d_door, h_door, 0));
        CK(cudaHostGetDevicePointer(&d_mir, h_mir, 0));
        CK(cudaMalloc((void**) &d_state, FORMHP_DSTATE_WORDS * sizeof(formhp_u64)));
        CK(cudaMemset(d_state, 0, FORMHP_DSTATE_WORDS * sizeof(formhp_u64)));
        CK(cudaMalloc((void**) &d_x, (size_t) rows * geom.hidden * sizeof(uint16_t)));
        CK(cudaMalloc((void**) &d_ids, (size_t) rows * geom.topk * sizeof(int32_t)));
        CK(cudaMalloc((void**) &d_w, (size_t) rows * geom.topk * sizeof(float)));
        CK(cudaMalloc((void**) &d_resp, (size_t) a.layers * rows * geom.hidden * sizeof(float)));
        CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
        if (a.trace) {
            CK(cudaMalloc((void**) &d_trace, (size_t) a.layers * FORMHP_TRACE_STRIDE * sizeof(formhp_u64)));
            CK(cudaMemset(d_trace, 0, (size_t) a.layers * FORMHP_TRACE_STRIDE * sizeof(formhp_u64)));
        }
        formhp_door_endpoint_defaults(&ep);
        ep.trace = d_trace;
        ep.door = (uint8_t*) d_door;
        for (int i = 0; i < 2; ++i) ep.mirrors[i] = (formhp_u64*) ((uint8_t*) d_mir + (size_t) i * FORMHP_ABORT_MIRROR_BYTES);
        ep.n_mirrors = 2;
        ep.self = FORMHP_PARTICIPANT_HOST;
        ep.d_state = d_state;
        ep.deadline_ns = deadline_ns;
        ep.layers_per_round = a.layers;
        ep.claim_mode = a.claim;
        ep.load_mode = a.load;
        tier.geom = geom;
        tier.layers = a.layers;
        formhp_poller_cfg_defaults(&pcfg);
        pcfg.door = h_door;
        pcfg.geom = geom;
        pcfg.mirrors[0] = mirror(0);
        pcfg.mirrors[1] = mirror(1);
        pcfg.n_mirrors = 2;
        pcfg.layers_per_round = a.layers;
        pcfg.tier = a.tier == "check" ? checking_tier : a.tier == "stub" ? nullptr : empty_tier;  // nullptr = formhp_cpu_tier_stub
        pcfg.tier_user = &tier;
        if (a.poller_cpu >= 0) {
            pcfg.n_cpus = 1;
            pcfg.cpus[0] = a.poller_cpu;
        }
        pcfg.nice = a.poller_nice;
    }
    void start_poller()
    {
        poller = formhp_poller_create(&pcfg);
        if (poller) {
            FormhpPollerOpts o;
            formhp_poller_opts_defaults(&o);
            o.sched_fifo_prio = a.poller_rt;
            o.resp_flush = a.resp_flush;
            o.inround_spin = a.inround_spin;
            o.trace_cap = a.trace ? 8192u : 0u;
            if (formhp_poller_set_opts(poller, &o) != 0) {
                fprintf(stderr, "poller opts refused\n");
                exit(2);
            }
        }
        if (!poller || formhp_poller_start(poller) != 0) {
            fprintf(stderr, "poller start failed\n");
            exit(2);
        }
    }
    void stop_poller()
    {
        if (poller) {
            formhp_poller_destroy(poller);
            poller = nullptr;
        }
    }
    ~Rig() { stop_poller(); }

    void enqueue_layer(uint32_t layer)
    {
        float* dst = d_resp + (size_t) layer * rows * geom.hidden;
        if (a.fill_every) fill_payload_kernel<<<1, 256, 0, s>>>(d_x, d_ids, d_w, d_state, layer, rows * geom.hidden, rows * geom.topk);
        CK(formhp_door_launch_store(ep, d_x, d_ids, d_w, (int32_t) rows, (int32_t) layer, s));
        if (a.gap_us) delay_kernel<<<1, 1, 0, s>>>((uint64_t) a.gap_us * 1000ull);
        if (a.copy_mode == FORMHP_COPY_FUSED) {
            CK(formhp_door_launch_wait_copy(ep, (int32_t) layer, (int32_t) rows, dst, (int32_t) rows, a.copy_threads, a.copy_unroll, s));
        } else {
            CK(formhp_door_launch_wait(ep, FORMHP_ROLE_PRODUCER, (int32_t) layer, (int32_t) rows, s));
            if (a.copy_mode == FORMHP_COPY_MLP) CK(formhp_door_launch_copy_resp_ex(ep, (int32_t) layer, dst, (int32_t) rows, a.copy_threads, a.copy_unroll, s));
            else CK(formhp_door_launch_copy_resp_serial(ep, (int32_t) layer, dst, (int32_t) rows, s));
        }
    }
    void enqueue_round()
    {
        for (uint32_t l = 0; l < a.layers; ++l) enqueue_layer(l);
        CK(formhp_door_launch_round_advance(d_state, s));
    }
    std::vector<formhp_u64> state()
    {
        std::vector<formhp_u64> v(FORMHP_DSTATE_WORDS);
        CK(cudaMemcpy(v.data(), d_state, v.size() * sizeof(formhp_u64), cudaMemcpyDeviceToHost));
        return v;
    }
    // compare the copied responses of ROUND `round` with float(pattern)
    uint64_t verify_round(uint64_t round)
    {
        std::vector<float> r((size_t) a.layers * rows * geom.hidden);
        CK(cudaMemcpy(r.data(), d_resp, r.size() * sizeof(float), cudaMemcpyDeviceToHost));
        uint64_t bad = 0;
        for (uint32_t l = 0; l < a.layers; ++l)
            for (uint32_t i = 0; i < rows * geom.hidden; ++i) {
                const uint32_t want = (uint32_t) pat_x(round, l, i) << 16;
                uint32_t got;
                memcpy(&got, &r[(size_t) l * rows * geom.hidden + i], 4);
                bad += got != want;
            }
        return bad;
    }
};

static double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// ---- cases --------------------------------------------------------------------------------------------------------------
static double median_of(std::vector<double> v)
{
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

// the poller thread's own view: scheduling class, hiccups (the stall-vs-lost-wakeup evidence), nap census, tier/flush cost
static void print_poller_ex(const char* name, FormhpPoller* p)
{
    FormhpPollerStatsEx x;
    FormhpPollerStatus ps;
    formhp_poller_stats_ex(p, &x);
    formhp_poller_status(p, &ps);
    printf("FORMHP-DOOR-POLLER %s sched_policy=%d(0=OTHER,1=FIFO) rt_errno=%d inround_spin=%d resp_flush=%d max_gap_us=%.1f max_gap_seq=%llu gaps_gt_1ms=%llu "
           "gaps_gt_10ms=%llu max_req_seen=%llu next_seq=%llu served=%llu reqs_after_nap=%llu sleeps=%llu tier_us_avg=%.2f tier_us_max=%.2f flush_us_avg=%.2f\n",
           name, x.sched_policy, x.rt_errno, x.inround_spin_active, x.resp_flush_active, (double) x.max_gap_ns / 1e3, (unsigned long long) x.max_gap_seq,
           (unsigned long long) x.gaps_gt_1ms, (unsigned long long) x.gaps_gt_10ms, (unsigned long long) x.max_req_seen, (unsigned long long) ps.next_seq,
           (unsigned long long) ps.served, (unsigned long long) x.reqs_after_nap, (unsigned long long) ps.sleeps,
           ps.served ? (double) x.tier_ns_sum / 1e3 / (double) ps.served : 0.0, (double) x.tier_ns_max / 1e3,
           ps.served ? (double) x.flush_ns_sum / 1e3 / (double) ps.served : 0.0);
    fflush(stdout);
}

// where one layer's microseconds go (medians over every round x layer after the first round; GPU stamps = %globaltimer, CPU stamps = CLOCK_MONOTONIC,
// the two clocks are never subtracted from each other)
//   store_us    GPU: store kernel entry -> REQ stored (payload stores + fence + flag)
//   to_wait_us  GPU: REQ stored -> wait entered (kernel boundary, plus --gap-us)
//   wait_us     GPU: wait entered -> DONE seen
//   copy_us     GPU: DONE seen -> response copy finished
//   cpu_turn_us CPU: REQ seen -> DONE stored (tier call + checks + flush)       cpu_tier_us: the tier call alone
//   wire_us     = wait_us - cpu_turn_us (+ gap): both PCIe crossings + the poller's detection latency + GPU poll latency (an estimate: store->wait gap included when gap_us > 0)
//   other_us    = round/layers - (store + to_wait + wait + copy): launches of the remaining kernels (fill), graph edges
static void print_breakdown(const char* name, Rig& r, const std::vector<std::vector<formhp_u64>>& traces, double per_layer_us)
{
    std::vector<double> st, tw, wa, cp;
    for (size_t k = 1; k < traces.size(); ++k)  // skip round 0 (cold)
        for (uint32_t l = 0; l < r.a.layers; ++l) {
            const formhp_u64* t = &traces[k][(size_t) l * FORMHP_TRACE_STRIDE];
            if (!t[FORMHP_TRACE_STORE_ENTER] || !t[FORMHP_TRACE_REQ_STORED] || !t[FORMHP_TRACE_WAIT_ENTER] || !t[FORMHP_TRACE_WAIT_OK] || !t[FORMHP_TRACE_COPY_END])
                continue;
            st.push_back((double) (t[FORMHP_TRACE_REQ_STORED] - t[FORMHP_TRACE_STORE_ENTER]) / 1e3);
            tw.push_back((double) (t[FORMHP_TRACE_WAIT_ENTER] - t[FORMHP_TRACE_REQ_STORED]) / 1e3);
            wa.push_back((double) (t[FORMHP_TRACE_WAIT_OK] - t[FORMHP_TRACE_WAIT_ENTER]) / 1e3);
            cp.push_back((double) (t[FORMHP_TRACE_COPY_END] - t[FORMHP_TRACE_WAIT_OK]) / 1e3);
        }
    std::vector<FormhpPollerTraceRec> pt(8192);
    const int n = formhp_poller_trace_read(r.poller, pt.data(), (int) pt.size());
    std::vector<double> turn, tier;
    for (int i = 0; i < n; ++i) {
        turn.push_back((double) (pt[i].t_done_ns - pt[i].t_seen_ns) / 1e3);
        tier.push_back((double) (pt[i].t_tier1_ns - pt[i].t_tier0_ns) / 1e3);
    }
    const double s_ = median_of(st), t_ = median_of(tw), w_ = median_of(wa), c_ = median_of(cp), turn_ = median_of(turn);
    printf("FORMHP-DOOR-BREAKDOWN %s per_layer_us=%.2f store_us=%.2f to_wait_us=%.2f wait_us=%.2f copy_us=%.2f cpu_turn_us=%.2f cpu_tier_us=%.2f "
           "wire_us=%.2f other_us=%.2f (n_gpu=%zu n_cpu=%d)\n",
           name, per_layer_us, s_, t_, w_, c_, turn_, median_of(tier), w_ - turn_, per_layer_us - (s_ + t_ + w_ + c_), st.size(), n);
    fflush(stdout);
}

static bool run_rounds(Rig& r, bool use_graph, const char* name)
{
    r.start_poller();
    if (!r.a.fill_every) {  // static payload: fill once (round 0, layer 0 pattern), the per-layer fill kernel is left out of the loop
        fill_payload_kernel<<<1, 256, 0, r.s>>>(r.d_x, r.d_ids, r.d_w, r.d_state, 0, r.rows * r.geom.hidden, r.rows * r.geom.topk);
        CK(cudaStreamSynchronize(r.s));
    }
    cudaGraph_t g = nullptr;
    cudaGraphExec_t ge = nullptr;
    if (use_graph) {
        CK(cudaStreamBeginCapture(r.s, cudaStreamCaptureModeGlobal));
        r.enqueue_round();
        CK(cudaStreamEndCapture(r.s, &g));
        CK(cudaGraphInstantiate(&ge, g, 0));
    }
    std::vector<double> t_round;
    std::vector<std::vector<formhp_u64>> traces;
    uint64_t bad = 0;
    for (uint32_t k = 0; k < r.a.rounds; ++k) {
        const double t0 = now_s();
        if (use_graph) CK(cudaGraphLaunch(ge, r.s));
        else r.enqueue_round();
        CK(cudaStreamSynchronize(r.s));
        t_round.push_back(now_s() - t0);
        if (r.d_trace && (k < 3 || k % 8 == 0)) {  // a sample of rounds is enough for medians; the copy is outside the timed region
            std::vector<formhp_u64> tr((size_t) r.a.layers * FORMHP_TRACE_STRIDE);
            CK(cudaMemcpy(tr.data(), r.d_trace, tr.size() * sizeof(formhp_u64), cudaMemcpyDeviceToHost));
            traces.push_back(std::move(tr));
        }
        if (r.a.allow_abort && r.state()[FORMHP_DSTATE_ABORT] != 0) break;  // drained graph: its rows are zeros by design
        if (!r.a.allow_abort && r.state()[FORMHP_DSTATE_ABORT] != 0) {  // soak diagnosis: keep the first-abort record, stop at once
            const auto sa = r.state();
            FormhpPollerStatus pa;
            formhp_poller_status(r.poller, &pa);
            const formhp_u64* dg = r.host_word(FORMHP_DOOR_OFF_DIAG);
            printf("FORMHP-DOOR-DIAG %s abort_round=%u abort_word=0x%llx reason=%llu who=%llu seq=%llu (round %llu layer %llu)\n", name, k,
                   (unsigned long long) sa[FORMHP_DSTATE_ABORT], (unsigned long long) formhp_abort_reason(sa[FORMHP_DSTATE_ABORT]),
                   (unsigned long long) formhp_abort_who(sa[FORMHP_DSTATE_ABORT]), (unsigned long long) formhp_abort_seq(sa[FORMHP_DSTATE_ABORT]),
                   (unsigned long long) ((formhp_abort_seq(sa[FORMHP_DSTATE_ABORT]) - 1) / r.a.layers),
                   (unsigned long long) ((formhp_abort_seq(sa[FORMHP_DSTATE_ABORT]) - 1) % r.a.layers));
            printf("FORMHP-DOOR-DIAG record claim=0x%llx pub=0x%llx beat_at_abort=%llu req_seen=0x%llx done_seen=0x%llx want=%llu elapsed_ns=%llu last_value=0x%llx\n",
                   (unsigned long long) dg[FORMHP_DIAG_CLAIM], (unsigned long long) dg[FORMHP_DIAG_PUBLISHED], (unsigned long long) dg[FORMHP_DIAG_BEAT],
                   (unsigned long long) dg[FORMHP_DIAG_REQ_SEEN], (unsigned long long) dg[FORMHP_DIAG_DONE_SEEN], (unsigned long long) dg[FORMHP_DIAG_WANT],
                   (unsigned long long) dg[FORMHP_DIAG_ELAPSED_NS], (unsigned long long) dg[FORMHP_DIAG_LAST_VALUE]);
            printf("FORMHP-DOOR-DIAG poller outcome=%d abort_reason=%llu abort_word_seen=0x%llx next_seq=%llu last_done=%llu served=%llu spin_reads=%llu sleeps=%llu beat_now=%llu "
                   "req_now=0x%llx done_now=0x%llx\n",
                   pa.outcome, (unsigned long long) pa.abort_reason, (unsigned long long) pa.abort_word_seen, (unsigned long long) pa.next_seq,
                   (unsigned long long) pa.last_done_seq, (unsigned long long) pa.served, (unsigned long long) pa.spin_reads, (unsigned long long) pa.sleeps,
                   (unsigned long long) *r.host_word(FORMHP_DOOR_OFF_BEAT), (unsigned long long) *r.host_word(FORMHP_DOOR_OFF_REQ),
                   (unsigned long long) *r.host_word(FORMHP_DOOR_OFF_DONE));
            // stall vs lost wakeup, decided by the poller's own instruments: max_gap_us ~ the 50 ms deadline = the poller thread was not running;
            // max_gap_us small and max_req_seen == want-1 = it ran and never saw the request
            print_poller_ex(name, r.poller);
            printf("FORMHP-DOOR-DIAG verdict want=%llu poller_max_req_seen_is_want_minus_1=%d\n", (unsigned long long) dg[FORMHP_DIAG_WANT],
                   (int) (dg[FORMHP_DIAG_WANT] != 0 && [&] { FormhpPollerStatsEx x; formhp_poller_stats_ex(r.poller, &x); return x.max_req_seen == dg[FORMHP_DIAG_WANT] - 1; }()));
            fflush(stdout);
            break;
        }
        if (r.a.verify()) bad += r.verify_round(k);
    }
    auto st = r.state();
    if (r.a.allow_abort && st[FORMHP_DSTATE_ABORT] != 0) {  // oversubscribed: demand a clean abort, nothing else
        const formhp_u64 claim = r.host_word(FORMHP_DOOR_OFF_DIAG)[FORMHP_DIAG_CLAIM];
        const formhp_u64 pub = r.host_word(FORMHP_DOOR_OFF_DIAG)[FORMHP_DIAG_PUBLISHED];
        const bool clean = claim != 0 && pub == claim && *r.mirror(0) != 0 && *r.mirror(1) != 0 && *r.host_word(FORMHP_DOOR_OFF_REQ) != 0;
        FormhpPollerStatus ps0;
        formhp_poller_status(r.poller, &ps0);
        report(name, clean, "ABORTED_CLEANLY reason=%llu who=%llu seq=%llu rounds_done=%zu poller_outcome=%d beat=%llu (descheduled: the beat stops)",
               (unsigned long long) formhp_abort_reason(claim), (unsigned long long) formhp_abort_who(claim),
               (unsigned long long) formhp_abort_seq(claim), t_round.size(), ps0.outcome,
               (unsigned long long) *r.host_word(FORMHP_DOOR_OFF_BEAT));
        print_poller_ex(name, r.poller);
        if (ge) CK(cudaGraphExecDestroy(ge));
        if (g) CK(cudaGraphDestroy(g));
        r.stop_poller();
        return clean;
    }
    FormhpPollerStatus ps;
    formhp_poller_status(r.poller, &ps);
    const uint64_t n_seq = (uint64_t) r.a.rounds * r.a.layers;
    std::sort(t_round.begin(), t_round.end());
    const bool check_tier = r.a.tier == "check";
    const bool ok = bad == 0 && st[FORMHP_DSTATE_ABORT] == 0 && st[FORMHP_DSTATE_ROUND] == r.a.rounds &&
                    (!check_tier || (r.tier.bad.load() == 0 && r.tier.calls.load() == n_seq)) && ps.served == n_seq && ps.last_done_seq == n_seq &&
                    *r.host_word(FORMHP_DOOR_OFF_REQ) == n_seq && *r.host_word(FORMHP_DOOR_OFF_DONE) == n_seq;
    const double per_layer = t_round[t_round.size() / 2] * 1e6 / r.a.layers;
    report(name, ok,
           "rounds=%u layers=%u rows=%u tier=%s verified=%d gpu_bad_words=%llu cpu_bad_words=%llu served=%llu abort=0x%llx round_ctr=%llu req=%llu done=%llu "
           "median_round_us=%.1f p90_round_us=%.1f per_layer_us=%.2f",
           r.a.rounds, r.a.layers, r.rows, r.a.tier.c_str(), (int) r.a.verify(), (unsigned long long) bad, (unsigned long long) r.tier.bad.load(),
           (unsigned long long) ps.served, (unsigned long long) st[FORMHP_DSTATE_ABORT], (unsigned long long) st[FORMHP_DSTATE_ROUND],
           (unsigned long long) *r.host_word(FORMHP_DOOR_OFF_REQ), (unsigned long long) *r.host_word(FORMHP_DOOR_OFF_DONE),
           t_round[t_round.size() / 2] * 1e6, t_round[t_round.size() * 9 / 10] * 1e6, per_layer);
    if (r.a.trace) {
        print_breakdown(name, r, traces, per_layer);
        print_poller_ex(name, r.poller);
    }
    if (ge) CK(cudaGraphExecDestroy(ge));
    if (g) CK(cudaGraphDestroy(g));
    r.stop_poller();
    return ok;
}

// no consumer: the wait must time out by its deadline, abort everyone, and the rest of the graph must drain
static bool case_deadline(const Args& a)
{
    Rig r(a, 20'000'000);
    const double t0 = now_s();
    r.enqueue_layer(0);
    CK(formhp_door_launch_round_advance(r.d_state, r.s));
    CK(cudaStreamSynchronize(r.s));
    const double dt = now_s() - t0;
    auto st = r.state();
    const formhp_u64 aw = st[FORMHP_DSTATE_ABORT];
    const formhp_u64 claim = r.host_word(FORMHP_DOOR_OFF_DIAG)[FORMHP_DIAG_CLAIM];
    const formhp_u64 pub = r.host_word(FORMHP_DOOR_OFF_DIAG)[FORMHP_DIAG_PUBLISHED];
    const bool ok = st[FORMHP_DSTATE_LAST_CODE] == FORMHP_WAIT_TIMEOUT && formhp_abort_reason(aw) == FORMHP_ABORT_DEADLINE_DONE &&
                    formhp_abort_who(aw) == FORMHP_PARTICIPANT_HOST && formhp_abort_seq(aw) == 1 &&
                    *r.host_word(FORMHP_DOOR_OFF_REQ) == FORMHP_DOOR_RELEASE_WORD && *r.mirror(0) == aw && *r.mirror(1) == aw &&
                    claim == aw && pub == aw && st[FORMHP_DSTATE_ROUND] == 0 && dt >= 0.020 && dt < 1.0;
    // a late CPU poller must leave without a DONE
    r.start_poller();
    const double t1 = now_s();
    FormhpPollerStatus ps;
    do {
        formhp_poller_status(r.poller, &ps);
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    } while (ps.outcome == FORMHP_POLLER_RUNNING && now_s() - t1 < 2.0);
    const bool late_ok = ps.outcome == FORMHP_POLLER_EXIT_RELEASED && *r.host_word(FORMHP_DOOR_OFF_DONE) == 0;
    // the drained graph neither publishes nor waits: store/wait/copy of the next layer return at once with zero rows
    r.enqueue_layer(1);
    CK(cudaStreamSynchronize(r.s));
    const bool drain_ok = *r.host_word(FORMHP_DOOR_OFF_REQ) == FORMHP_DOOR_RELEASE_WORD;
    report("deadline", ok && late_ok && drain_ok,
           "wall_ms=%.1f code=%llu abort=0x%llx claim=0x%llx pub=0x%llx req=0x%llx mirrors=0x%llx/0x%llx late_poller_outcome=%d drain=%d",
           dt * 1e3, (unsigned long long) st[FORMHP_DSTATE_LAST_CODE], (unsigned long long) aw, (unsigned long long) claim,
           (unsigned long long) pub, (unsigned long long) *r.host_word(FORMHP_DOOR_OFF_REQ), (unsigned long long) *r.mirror(0),
           (unsigned long long) *r.mirror(1), ps.outcome, (int) drain_ok);
    return ok && late_ok && drain_ok;
}

// an out-of-band watchdog sets the mirrors while the GPU spins: the wait must end ABORTED, nothing else is written
static bool case_extabort(const Args& a)
{
    Rig r(a, 2'000'000'000);
    CK(formhp_door_launch_store(r.ep, r.d_x, r.d_ids, r.d_w, (int32_t) r.rows, 0, r.s));
    CK(formhp_door_launch_wait(r.ep, FORMHP_ROLE_PRODUCER, 0, (int32_t) r.rows, r.s));
    CK(formhp_door_launch_round_advance(r.d_state, r.s));
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    const double t0 = now_s();
    formhp_word_t* mirrors[2] = {r.mirror(0), r.mirror(1)};
    formhp_abort_external(r.h_door, mirrors, 2, FORMHP_ABORT_PEER_GONE, 1);
    CK(cudaStreamSynchronize(r.s));
    const double dt = now_s() - t0;
    auto st = r.state();
    const bool ok = st[FORMHP_DSTATE_LAST_CODE] == FORMHP_WAIT_ABORTED && st[FORMHP_DSTATE_ABORT] != 0 &&
                    formhp_abort_reason(st[FORMHP_DSTATE_ABORT]) == FORMHP_ABORT_PEER_GONE && *r.host_word(FORMHP_DOOR_OFF_DONE) == 0 &&
                    *r.host_word(FORMHP_DOOR_OFF_REQ) == 1 && dt < 0.5;  // the watchdog never writes REQ/DONE; REQ is P's own seq
    report("extabort", ok, "react_ms=%.2f code=%llu abort=0x%llx req=%llu done=%llu", dt * 1e3,
           (unsigned long long) st[FORMHP_DSTATE_LAST_CODE], (unsigned long long) st[FORMHP_DSTATE_ABORT],
           (unsigned long long) *r.host_word(FORMHP_DOOR_OFF_REQ), (unsigned long long) *r.host_word(FORMHP_DOOR_OFF_DONE));
    return ok;
}

// the CPU tier fails: the poller aborts CPU_TIER and releases DONE, the GPU wait must pass as ABORTED well before its deadline
static int failing_tier(void*, const FormhpTierCall*) { return 7; }
static bool case_cpuabort(const Args& a)
{
    Rig r(a, 2'000'000'000);
    r.pcfg.tier = failing_tier;
    r.start_poller();
    const double t0 = now_s();
    r.enqueue_layer(0);
    CK(cudaStreamSynchronize(r.s));
    const double dt = now_s() - t0;
    auto st = r.state();
    const bool ok = st[FORMHP_DSTATE_LAST_CODE] == FORMHP_WAIT_ABORTED &&
                    formhp_abort_reason(st[FORMHP_DSTATE_ABORT]) == FORMHP_ABORT_CPU_TIER &&
                    formhp_abort_who(st[FORMHP_DSTATE_ABORT]) == FORMHP_PARTICIPANT_CPU && *r.host_word(FORMHP_DOOR_OFF_DONE) == FORMHP_DOOR_RELEASE_WORD &&
                    *r.mirror(0) != 0 && *r.mirror(1) != 0 && dt < 0.5;
    report("cpuabort", ok, "react_ms=%.2f code=%llu abort=0x%llx done=0x%llx", dt * 1e3, (unsigned long long) st[FORMHP_DSTATE_LAST_CODE],
           (unsigned long long) st[FORMHP_DSTATE_ABORT], (unsigned long long) *r.host_word(FORMHP_DOOR_OFF_DONE));
    return ok;
}

static bool case_claim(const Args& a)
{
    Rig r(a);
    // two aborters race for the claim word: exactly one wins (atom.cas.sys on pinned host memory)
    r.ep.claim_mode = FORMHP_CLAIM_ATOMIC;
    r.ep.deadline_ns = 1'000'000;
    CK(formhp_door_launch_wait(r.ep, FORMHP_ROLE_PRODUCER, 0, (int32_t) r.rows, r.s));
    CK(cudaStreamSynchronize(r.s));
    const formhp_u64 aw = r.host_word(FORMHP_DOOR_OFF_DIAG)[FORMHP_DIAG_CLAIM];
    const bool ok = aw != 0 && r.host_word(FORMHP_DOOR_OFF_DIAG)[FORMHP_DIAG_PUBLISHED] == aw;
    report("claim", ok, "claim=0x%llx (atom.cas.sys on mapped host memory)", (unsigned long long) aw);
    return ok;
}

// a second card runs the CONSUMER role (replaces the CPU poller): respond kernel, own round counter, own d_state
static bool case_peer(const Args& a)
{
    if (a.peer_device < 0) {
        report("peer", false, "needs --peer-device");
        return false;
    }
    Rig r(a);
    CK(cudaSetDevice(a.peer_device));
    void *p_door, *p_mir;
    CK(cudaHostGetDevicePointer(&p_door, r.h_door, 0));
    CK(cudaHostGetDevicePointer(&p_mir, r.h_mir, 0));
    formhp_u64* p_state;
    float* p_rows;
    CK(cudaMalloc((void**) &p_state, FORMHP_DSTATE_WORDS * sizeof(formhp_u64)));
    CK(cudaMemset(p_state, 0, FORMHP_DSTATE_WORDS * sizeof(formhp_u64)));
    CK(cudaMalloc((void**) &p_rows, (size_t) r.rows * r.geom.hidden * sizeof(float)));
    cudaStream_t ps;
    CK(cudaStreamCreateWithFlags(&ps, cudaStreamNonBlocking));
    FormhpDoorEndpoint pe = r.ep;
    pe.door = (uint8_t*) p_door;
    for (int i = 0; i < 2; ++i) pe.mirrors[i] = (formhp_u64*) ((uint8_t*) p_mir + (size_t) i * FORMHP_ABORT_MIRROR_BYTES);
    pe.self = FORMHP_PARTICIPANT_CPU;  // the peer takes the consumer's slot of this door
    pe.d_state = p_state;
    pe.deadline_ns = 0;  // idle wait; in-round deadline is taken from the producer's side
    std::thread consumer([&]() {
        CK(cudaSetDevice(a.peer_device));
        for (uint32_t k = 0; k < a.rounds; ++k) {
            for (uint32_t l = 0; l < a.layers; ++l) {
                pe.deadline_ns = (l == 0) ? 0 : FORMHP_DOOR_DEADLINE_REQ_NS * 20ull;
                CK(formhp_door_launch_wait(pe, FORMHP_ROLE_CONSUMER, (int32_t) l, -1, ps));
                peer_widen_kernel<<<1, 256, 0, ps>>>(pe, (int32_t) l, p_rows, (int32_t) r.rows);
                CK(formhp_door_launch_respond(pe, p_rows, (int32_t) r.rows, (int32_t) l, ps));
            }
            CK(formhp_door_launch_round_advance(p_state, ps));
        }
        CK(cudaStreamSynchronize(ps));
    });
    CK(cudaSetDevice(a.device));
    uint64_t bad = 0;
    for (uint32_t k = 0; k < a.rounds; ++k) {
        r.enqueue_round();
        CK(cudaStreamSynchronize(r.s));
        bad += r.verify_round(k);
    }
    consumer.join();
    auto st = r.state();
    const uint64_t n_seq = (uint64_t) a.rounds * a.layers;
    const bool ok = bad == 0 && st[FORMHP_DSTATE_ABORT] == 0 && *r.host_word(FORMHP_DOOR_OFF_DONE) == n_seq;
    report("peer", ok, "rounds=%u bad_words=%llu done=%llu abort=0x%llx", a.rounds, (unsigned long long) bad,
           (unsigned long long) *r.host_word(FORMHP_DOOR_OFF_DONE), (unsigned long long) st[FORMHP_DSTATE_ABORT]);
    return ok;
}

// Is the poller's core quiet? Reads /proc/stat twice (200 ms apart, no load generated) for the poller cpu and its SMT sibling: the A/B numbers are
// only comparable when busy_pct is near 0 on both. Also prints the 1-minute load average.
static bool read_cpu_times(int cpu, uint64_t* busy, uint64_t* total)
{
    FILE* f = fopen("/proc/stat", "r");
    if (!f) return false;
    char line[512];
    char tag[32];
    snprintf(tag, sizeof(tag), "cpu%d ", cpu);
    bool ok = false;
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, tag, strlen(tag)) != 0) continue;
        unsigned long long v[10] = {0};
        sscanf(line + strlen(tag), "%llu %llu %llu %llu %llu %llu %llu %llu %llu %llu", &v[0], &v[1], &v[2], &v[3], &v[4], &v[5], &v[6], &v[7], &v[8], &v[9]);
        uint64_t t = 0;
        for (int i = 0; i < 8; ++i) t += v[i];
        *total = t;
        *busy = t - v[3] - v[4];  // minus idle, iowait
        ok = true;
        break;
    }
    fclose(f);
    return ok;
}
static int sibling_of(int cpu)
{
    char path[128], buf[128];
    snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list", cpu);
    FILE* f = fopen(path, "r");
    if (!f) return -1;
    int sib = -1;
    if (fgets(buf, sizeof(buf), f)) {
        int a = -1, b = -1;
        if (sscanf(buf, "%d,%d", &a, &b) == 2 || sscanf(buf, "%d-%d", &a, &b) == 2) sib = (a == cpu) ? b : a;
    }
    fclose(f);
    return sib;
}
// can this process give a thread SCHED_FIFO at all? (CAP_SYS_NICE in the container AND an RT budget in the cgroup; the probe thread
// asks for FIFO prio 1 and exits at once: it never runs a loop)
static void rt_probe()
{
    int rc = -1;
    std::thread t([&]() {
        sched_param sp;
        memset(&sp, 0, sizeof(sp));
        sp.sched_priority = 1;
        rc = pthread_setschedparam(pthread_self(), SCHED_FIFO, &sp);
    });
    t.join();
    unsigned long long cap = 0;
    if (FILE* f = fopen("/proc/self/status", "r")) {
        char line[256];
        while (fgets(line, sizeof(line), f))
            if (strncmp(line, "CapEff:", 7) == 0) sscanf(line + 7, "%llx", &cap);
        fclose(f);
    }
    struct rlimit rl;
    getrlimit(RLIMIT_RTPRIO, &rl);
    printf("FORMHP-DOOR-RTPROBE sched_fifo_rc=%d(%s) cap_sys_nice=%d rlimit_rtprio=%llu (rc != 0: add --cap-add SYS_NICE, and in a cgroup-v1 container an RT runtime budget; the poller then keeps nice)\n",
           rc, rc == 0 ? "ok" : strerror(rc), (int) ((cap >> 23) & 1ull), (unsigned long long) rl.rlim_cur);
    fflush(stdout);
}
static void hostcheck(int cpu)
{
    rt_probe();
    if (cpu < 0) return;
    const int sib = sibling_of(cpu);
    uint64_t b0[2] = {0, 0}, t0[2] = {0, 0}, b1[2] = {0, 0}, t1[2] = {0, 0};
    const int cpus[2] = {cpu, sib};
    for (int i = 0; i < 2; ++i) if (cpus[i] >= 0) read_cpu_times(cpus[i], &b0[i], &t0[i]);
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    for (int i = 0; i < 2; ++i) if (cpus[i] >= 0) read_cpu_times(cpus[i], &b1[i], &t1[i]);
    double load = 0;
    if (FILE* f = fopen("/proc/loadavg", "r")) {
        if (fscanf(f, "%lf", &load) != 1) load = 0;
        fclose(f);
    }
    auto pct = [&](int i) { return t1[i] > t0[i] ? 100.0 * (double) (b1[i] - b0[i]) / (double) (t1[i] - t0[i]) : -1.0; };
    printf("FORMHP-DOOR-HOSTCHECK poller_cpu=%d busy_pct=%.1f sibling_cpu=%d sibling_busy_pct=%.1f loadavg1=%.2f (a poller core / sibling above a few %% busy makes every number below noisy)\n",
           cpu, pct(0), sib, sib >= 0 ? pct(1) : -1.0, load);
    fflush(stdout);
}

// the A/B matrix: one variant = one Rig + one graph run. Pure policy switches, every variant verifies its protocol invariants.
struct Variant {
    const char* name;
    void (*apply)(Args&);
};
static void v_legacy(Args& b) { b.copy_mode = FORMHP_COPY_SERIAL; b.tier = "check"; b.fill_every = true; b.poller_rt = 0; b.resp_flush = 0; b.inround_spin = 0; b.copy_threads = 256; }
static void v_bench(Args& b) { b.tier = "empty"; b.fill_every = false; }
static void v_serial(Args& b) { v_bench(b); b.copy_mode = FORMHP_COPY_SERIAL; }
static void v_mlp(Args& b) { v_bench(b); b.copy_mode = FORMHP_COPY_MLP; }
static void v_fused(Args& b) { v_bench(b); }
static void v_fused_t256(Args& b) { v_bench(b); b.copy_threads = 256; }
static void v_fused_t1(Args& b) { v_bench(b); b.copy_threads = 256; b.copy_unroll = 4; }
static void v_rows4(Args& b) { v_bench(b); b.rows = 4; }
static void v_rows1(Args& b) { v_bench(b); b.rows = 1; }
static void v_rt0(Args& b) { v_bench(b); b.poller_rt = 0; }
static void v_stub_flush1(Args& b) { v_bench(b); b.tier = "stub"; b.resp_flush = 1; }
static void v_stub_flush0(Args& b) { v_bench(b); b.tier = "stub"; b.resp_flush = 0; }
static void v_gap_nap(Args& b) { v_bench(b); b.gap_us = 300; b.inround_spin = 0; }
static void v_gap_nonap(Args& b) { v_bench(b); b.gap_us = 300; b.inround_spin = 1; }
static void v_defaults_check(Args&) {}  // all defaults, tier=check, fill every layer: the correctness run of the new defaults

static const Variant kVariants[] = {
    {"ab01_legacy_wp15", v_legacy},            // must reproduce ~52 us/layer: serial copy, check tier, fill kernel, CFS poller
    {"ab02_serial_emptytier", v_serial},       // legacy copy, but no CPU work and no fill: the copy-bound floor
    {"ab03_mlp_emptytier", v_mlp},             // separate wait + MLP copy
    {"ab04_fused_emptytier", v_fused},         // the new default: fused wait+copy
    {"ab05_fused_t256", v_fused_t256},         // 256 copy threads x 10
    {"ab06_fused_t256_u4", v_fused_t1},        // 256 threads x 4 (request-queue depth probe)
    {"ab07_fused_rows4", v_rows4},             // decode with 4 rows (MTP depth 3)
    {"ab08_fused_rows1", v_rows1},             // decode with 1 row
    {"ab09_fused_rt0", v_rt0},                 // no SCHED_FIFO (nice only)
    {"ab10_fused_stub_flush1", v_stub_flush1}, // stub tier writes 80 KiB: with response write-back
    {"ab11_fused_stub_flush0", v_stub_flush0}, // ... without
    {"ab12_gap300_nap", v_gap_nap},            // 300 us of GPU work between layers, the OLD poller policy (naps)
    {"ab13_gap300_nonap", v_gap_nonap},        // ... the new in-round spin
    {"ab14_defaults_check", v_defaults_check}, // all new defaults, full verification
};

int main(int argc, char** argv)
{
    Args a;
    for (int i = 1; i < argc; ++i) {
        auto is = [&](const char* k) { return strcmp(argv[i], k) == 0 && i + 1 < argc; };
        if (is("--device")) a.device = atoi(argv[++i]);
        else if (is("--peer-device")) a.peer_device = atoi(argv[++i]);
        else if (is("--rounds")) a.rounds = (uint32_t) atoi(argv[++i]);
        else if (is("--layers")) a.layers = (uint32_t) atoi(argv[++i]);
        else if (is("--case")) a.which = argv[++i];
        else if (is("--poller-cpu")) a.poller_cpu = atoi(argv[++i]);
        else if (is("--poller-nice")) a.poller_nice = atoi(argv[++i]);
        else if (is("--deadline-ms")) a.deadline_ms = (uint32_t) atoi(argv[++i]);
        else if (is("--copy")) {
            const char* m = argv[++i];
            a.copy_mode = strcmp(m, "serial") == 0 ? FORMHP_COPY_SERIAL : strcmp(m, "mlp") == 0 ? FORMHP_COPY_MLP : FORMHP_COPY_FUSED;
        }
        else if (is("--copy-threads")) a.copy_threads = atoi(argv[++i]);
        else if (is("--copy-unroll")) a.copy_unroll = atoi(argv[++i]);
        else if (is("--tier")) a.tier = argv[++i];
        else if (is("--rows")) a.rows = (uint32_t) atoi(argv[++i]);
        else if (is("--fill")) a.fill_every = strcmp(argv[++i], "once") != 0;
        else if (is("--gap-us")) a.gap_us = (uint32_t) atoi(argv[++i]);
        else if (is("--poller-rt")) a.poller_rt = atoi(argv[++i]);
        else if (is("--resp-flush")) a.resp_flush = atoi(argv[++i]);
        else if (is("--inround-spin")) a.inround_spin = atoi(argv[++i]);
        else if (strcmp(argv[i], "--no-trace") == 0) a.trace = false;
        else if (strcmp(argv[i], "--allow-abort") == 0) a.allow_abort = true;
        else if (is("--claim")) a.claim = strcmp(argv[++i], "atomic") == 0 ? FORMHP_CLAIM_ATOMIC : FORMHP_CLAIM_LOADSTORE;
        else if (is("--load")) {
            const char* m = argv[++i];
            a.load = strcmp(m, "relaxed") == 0 ? FORMHP_LD_RELAXED_FENCE : strcmp(m, "mmio") == 0 ? FORMHP_LD_MMIO : FORMHP_LD_ACQUIRE;
        } else {
            fprintf(stderr, "unknown argument %s\n", argv[i]);
            return 2;
        }
    }
    if (a.tier != "check" && a.tier != "stub" && a.tier != "empty") {
        fprintf(stderr, "--tier check|stub|empty\n");
        return 2;
    }
    if (a.copy_threads < 32 || a.copy_threads > FORMHP_DOOR_COPY_THREADS_MAX || a.copy_threads % 32 != 0 || a.copy_unroll < 1 || a.copy_unroll > FORMHP_DOOR_COPY_UNROLL_MAX) {
        fprintf(stderr, "--copy-threads must be a multiple of 32 in [32,%d], --copy-unroll in [1,%d]\n", FORMHP_DOOR_COPY_THREADS_MAX, FORMHP_DOOR_COPY_UNROLL_MAX);
        return 2;
    }
    hostcheck(a.poller_cpu);
    printf("FORMHP-DOOR-CONFIG copy=%s copy_threads=%d copy_unroll=%d tier=%s rows=%u fill=%s gap_us=%u poller_cpu=%d poller_nice=%d poller_rt=%d resp_flush=%d inround_spin=%d\n",
           a.copy_mode == FORMHP_COPY_FUSED ? "fused" : a.copy_mode == FORMHP_COPY_MLP ? "mlp" : "serial", a.copy_threads, a.copy_unroll, a.tier.c_str(), a.rows,
           a.fill_every ? "every" : "once", a.gap_us, a.poller_cpu, a.poller_nice, a.poller_rt, a.resp_flush, a.inround_spin);
    fflush(stdout);
    const bool all = a.which == "all";
    auto sel = [&](const char* n) { return all || a.which == n; };
    if (sel("roundtrip")) { Rig r(a); run_rounds(r, false, "roundtrip"); }
    if (sel("graph")) { Rig r(a); run_rounds(r, true, "graph"); }
    if (sel("deadline")) case_deadline(a);
    if (sel("extabort")) case_extabort(a);
    if (sel("cpuabort")) case_cpuabort(a);
    if (sel("loadmodes")) {
        const char* names[3] = {"loadmodes_acquire", "loadmodes_relaxed", "loadmodes_mmio"};
        for (uint32_t m = 0; m < 3; ++m) {
            Args b = a;
            b.load = m;
            Rig r(b);
            run_rounds(r, true, names[m]);
        }
    }
    if (a.which == "bench") {
        Args b = a;
        v_bench(b);
        Rig r(b);
        run_rounds(r, true, "bench");
    }
    if (a.which == "ab") {
        if (a.poller_cpu < 0) printf("FORMHP-DOOR-AB WARNING no --poller-cpu: the poller is unpinned, so inround_spin and SCHED_FIFO stay inactive (ab12/ab13/ab09 are then identical)\n");
        for (const Variant& v : kVariants) {
            Args b = a;
            v.apply(b);
            b.rows = (b.rows != 0) ? b.rows : a.rows;
            Rig r(b);
            run_rounds(r, true, v.name);
        }
    }
    if (a.which == "claim") case_claim(a);
    if (a.which == "peer") case_peer(a);
    printf("FORMHP-DOOR-SELFTEST summary failed_cases=%d\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
