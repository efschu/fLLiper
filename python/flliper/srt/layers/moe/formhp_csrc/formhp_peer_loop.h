// SPDX-License-Identifier: Apache-2.0
// formhp-pkge-1027 (package E): the round driver of a
// Form B expert PEER (the 3080 processes) in C++. Contract of libformhp_peer_loop.so, loaded by formhp_peer_graph.py with ctypes.
//
// What it replaces. formhp_peer_graph.FormhpPeerGraphRuntime drove every round from Python: a header read of the request (rows), the
// per-round device words (fill_ / copy_ on the stream), ctypes stores into the mirror, a graph replay, a blocking event handed to a
// waiter thread, a threading.Event back to the driver. Measured (FORMHP-PEERGRAPH, boot 7f9d5b71b7 1027_224750): arm_us 239-367 us median,
// up to 1.4 ms, on the host's layer-0 peer wait of every classic round; the pre-armed round (D2b) was skipped in 1579 of 1680 rounds
// because a declined armed graph drains 47 layers (~3 ms) before the classic relaunch.
//
// What it is. ONE engine thread per peer (pinned when cpus are given; timer slack 1 us), the shape of formhp_door_poller.cpp: a command
// from Python ("serve round R with rows N, these arm words") and then no Python in the path:
//   1. the per-round device words (d_state ROUND / ABORT, the three arm words) by two async H2D copies from pinned host words
//      (Basalt PeerExperts::launch: the plan's cudaMemcpyAsync from a pinned host block before the kernel, src/core/peer_experts.cpp:258);
//   2. the ARM graph of rows N: layer 0's pre-armable wait kernel (idle spin on the request flag, soft declines rows / chunks / ctrl,
//      started word = R + 1 on a pass) + the d_state snapshot -- ONE kernel, no other layer behind it;
//   3. a BOUNDED spin (pause) on the mapped started word (cfg.spin_ns after the arm launch), then ONE blocking cuEventSynchronize on the arm
//      event -- no nap loop, no clock: an idle peer's engine thread sleeps in the driver until the arm graph ends. The moment the started
//      word reads R + 1 the BODY graph of rows N (the unchanged 48-layer round program, layer 0 with the plain wait kernel that re-reads the
//      same request) is launched behind the arm graph on the same stream: the hand-off costs one cuGraphLaunch, no Python, and a decline
//      costs nothing (the body was never queued);
//   4. the arm graph ended without a pass: a SOFT ROWS decline is re-armed here with the header's row count (if that program exists);
//      anything else (chunks / ctrl / stop / idle / a hard abort) ends the command -- Python names it from the snapshot;
//   5. the body's end on a blocking-sync event (the thread sleeps: the next request is milliseconds away), DONE published to Python.
// Python sets up (graph-exec handles, addresses, events, the driver entry points), writes the mirror / started words before a command,
// and watches liveness every few milliseconds while it sleeps in formhp_peer_loop_wait (ctypes releases the GIL).
//
// Driver entry points are a table of function pointers (FormhpPeerLoopOps): in production libcuda's cuGraphLaunch / cuEventRecord /
// cuEventQuery / cuEventSynchronize / cuStreamWaitEvent / cuMemcpyHtoDAsync_v2 / cuCtxSetCurrent (resolved by Python with ctypes), in the
// CPU tests a host simulation of one stream. The library itself needs no CUDA header and builds with g++ alone.
//
// Fremdprojekte: Basalt (jesdga95/basalt, MIT) src/core/peer_experts.cpp PeerExperts::launch (:219, the pinned plan block copied ahead of
// the kernel on the peer's own stream) and PeerExperts::finish (:289, the finish spins on the stream instead of a blocking sync "which
// would sleep the pool thread and wake it late" -- adopted for the bounded hot window of the arm phase, where the hand-off is latency critical; after it, and at the
// body's end, the thread sleeps). Thread setup (affinity) adopted from this repo's formhp_door_poller.cpp; the spin is bounded and the idle wait is the driver's blocking sync, not the door poller's nap loop. No code copied.
#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define FORMHP_PEER_LOOP_ABI 1
#define FORMHP_PEER_LOOP_MAX_ROWS 256
#define FORMHP_PEER_LOOP_MAX_CPUS 16
#define FORMHP_PEER_LOOP_MAX_FIXES 2

// result status
#define FORMHP_PEER_LOOP_SERVED 1     // the body graph ran to its end (Python reads the verdict from the snapshot)
#define FORMHP_PEER_LOOP_ARM_ENDED 2  // the arm graph ended without a pass: soft decline or hard abort (snapshot)
#define FORMHP_PEER_LOOP_ERROR 3      // a driver call failed (op + code)

// failing op (FORMHP_PEER_LOOP_ERROR)
#define FORMHP_PEER_LOOP_OP_SETUP 1
#define FORMHP_PEER_LOOP_OP_WAIT_ORDER 2
#define FORMHP_PEER_LOOP_OP_COPY 3
#define FORMHP_PEER_LOOP_OP_ARM_LAUNCH 4
#define FORMHP_PEER_LOOP_OP_ARM_RECORD 5
#define FORMHP_PEER_LOOP_OP_ARM_QUERY 6
#define FORMHP_PEER_LOOP_OP_BODY_LAUNCH 7
#define FORMHP_PEER_LOOP_OP_BODY_RECORD 8
#define FORMHP_PEER_LOOP_OP_BODY_SYNC 9
#define FORMHP_PEER_LOOP_OP_ARM_SYNC 10

// submit return codes
#define FORMHP_PEER_LOOP_E_BUSY (-1)
#define FORMHP_PEER_LOOP_E_ROWS (-2)
#define FORMHP_PEER_LOOP_E_CLOSED (-3)

// soft-decline word of the pre-armed wait (formhp_xchg_kernels.cu FORMHP_PEER_SOFT_*; Python checks the table at load)
#define FORMHP_PEER_LOOP_SOFT_REASON 0x7Dull
#define FORMHP_PEER_LOOP_SOFT_ROWS 1ull

typedef int (*formhp_pl_ctx_fn)(void* ctx);
typedef int (*formhp_pl_launch_fn)(void* exec, void* stream);
typedef int (*formhp_pl_record_fn)(void* event, void* stream);
typedef int (*formhp_pl_event_fn)(void* event);
typedef int (*formhp_pl_wait_event_fn)(void* stream, void* event, unsigned int flags);
typedef int (*formhp_pl_htod_fn)(unsigned long long dst, const void* src, size_t bytes, void* stream);

typedef struct FormhpPeerLoopOps {
    formhp_pl_ctx_fn ctx_set_current;      // cuCtxSetCurrent
    formhp_pl_launch_fn graph_launch;      // cuGraphLaunch
    formhp_pl_record_fn event_record;      // cuEventRecord
    formhp_pl_event_fn event_query;        // cuEventQuery: 0 = done, not_ready = pending, else an error
    formhp_pl_event_fn event_synchronize;  // cuEventSynchronize (a blocking-sync event: the thread sleeps)
    formhp_pl_wait_event_fn stream_wait_event;  // cuStreamWaitEvent
    formhp_pl_htod_fn memcpy_htod_async;   // cuMemcpyHtoDAsync_v2
    int32_t not_ready;                     // CUDA_ERROR_NOT_READY (600)
    int32_t pad_;
} FormhpPeerLoopOps;

typedef struct FormhpPeerLoopCfg {
    void* ctx;            // the primary context of the peer's card (made current on the engine thread)
    void* stream;         // the loop's stream: every copy / launch / record of the engine
    void* order_event;    // recorded by Python on its own stream before every submit (tier-map edits, trace zeroing); null = none
    void* arm_event;      // recorded behind every arm graph (queried; a BLOCKING-SYNC event: the engine sleeps in cuEventSynchronize on it after the spin)
    void* body_event;     // recorded behind every body graph (blocking sync)
    uint64_t started_addr;  // host address of the mapped started word (the arm kernel stores round + 1 on a pass)
    uint64_t snap_addr;     // host address of the pinned int64 d_state snapshot every graph ends with
    uint64_t pre_host;      // pinned int64[2] (round, abort = 0), copied to pre_dev before every arm launch
    uint64_t pre_dev;       // device address of d_state[ROUND] (ABORT follows it)
    uint64_t arm_host;      // pinned int64[3]: the arm words of the pre-armable wait
    uint64_t arm_dev;       // device address of the arm words
    uint64_t spin_ns;       // after an arm launch: spin (pause) this long on the started word, then block on the arm event (no nap loop)
    int32_t snap_abort_idx;  // d_state word of the abort word (ST_ABORT)
    int32_t snap_value_idx;  // d_state word LAST_VALUE (a soft ROWS decline: header seq << 32 | header rows)
    int32_t n_cpus;          // 0 = unpinned
    int32_t cpus[FORMHP_PEER_LOOP_MAX_CPUS];
} FormhpPeerLoopCfg;

typedef struct FormhpPeerLoopResult {
    int32_t status;      // FORMHP_PEER_LOOP_SERVED / ARM_ENDED / ERROR
    int32_t rows;        // the program of the last arm (= the body's rows when SERVED)
    uint64_t round;
    int32_t error_op;    // FORMHP_PEER_LOOP_OP_* (ERROR)
    int32_t error_code;  // the driver's code (ERROR)
    int32_t row_fixes;   // soft ROWS declines re-armed inside this command
    int32_t handoff;     // 1 = the body was launched on the started word, 2 = after the arm event (late), 0 = none
    uint64_t t_submit_ns, t_armed_ns, t_started_ns, t_body_ns, t_done_ns;  // CLOCK_MONOTONIC
    uint64_t spins, blocks;  // blocks: the engine slept in cuEventSynchronize on the arm event (0 or 1 per arm launch)
} FormhpPeerLoopResult;

// The engine thread starts here (affinity, timer slack, context); null + err on a refused config. Never blocks on the device.
void* formhp_peer_loop_create(const FormhpPeerLoopCfg* cfg, const FormhpPeerLoopOps* ops, char* err, int errlen);
// Register the two graph execs of one row count (1..FORMHP_PEER_LOOP_MAX_ROWS); before the first submit of that row count.
int formhp_peer_loop_set_graph(void* h, int32_t rows, void* arm_exec, void* body_exec);
// v100-1226 (FORMHP-PLAIN-ROUND): a second body of a row count, recorded without the steps for experts in host RAM (null = none). It is launched when the board below says that this round has none for
// this card; those steps are five kernel starts a layer and take 8 us of a 3080 when there is nothing for them.
int formhp_peer_loop_set_plain(void* h, int32_t rows, void* body_exec);
// What the kernels of those steps read, read here before a round's body is launched: ring[round % n_ring] = ((round + 1) << 1) | table, written by the host before the round's first request, and the two
// owner tables, n bytes each, one a place in host RAM = whose it is; ``me`` = this card's code. A round that is not announced takes the full body. Null = no board: always the full one. Not beside a command.
int formhp_peer_loop_set_board(void* h, const int64_t* ring, int32_t n_ring, const int8_t* tables, uint64_t n, int32_t me);
// One command: 0 = taken; FORMHP_PEER_LOOP_E_* otherwise. The engine owns pre_host / arm_host until the result is taken.
int formhp_peer_loop_submit(void* h, uint64_t round, int32_t rows, int64_t arm0, int64_t arm1, int64_t arm2);
// Wait up to timeout_ns for the command's result: 1 = done (out filled, the engine is idle again), 0 = still running.
int formhp_peer_loop_wait(void* h, uint64_t timeout_ns, FormhpPeerLoopResult* out);
// Engine counters: [0] commands [1] served [2] arm_ended [3] errors [4] fast hand-offs [5] late hand-offs [6] row fixes
// [7] spins [8] blocks [9] setup errno [10] engine tid [11] pinned (1/0) [12] sum hand-off ns [13] max hand-off ns [14] rounds without the
// steps for experts in host RAM
int formhp_peer_loop_stats(void* h, uint64_t* out, int n);
// Stop the engine (waits for a running command to end) and free it.
void formhp_peer_loop_destroy(void* h);
// [0] ABI [1] sizeof cfg [2] sizeof ops [3] sizeof result [4] offsetof cfg.spin_ns [5] offsetof cfg.cpus [6] offsetof result.t_submit_ns
// [7] MAX_ROWS
int formhp_peer_loop_abi(uint64_t* out, int n);

#ifdef __cplusplus
}
#endif
