// SPDX-License-Identifier: Apache-2.0
// formhp-cxxloop-1029 (U4):
// the Form B host's DECODE ROUND as a C++ engine -- the contract of libformhp_round_loop.so (loaded by
// speculative/formhp_round_loop.py with ctypes, built with g++ alone: no CUDA header, the driver entry points come in as a table, the
// same shape as formhp_peer_loop.h, the in-house PEERLOOP).
//
// What it is. A round is a PROGRAM: a fixed list of ops (stream copies out of / into fixed arenas, graph launches by raw
// cudaGraphExec_t, stream-ordered native launches of the in-tree CUDA libraries, host steps in C++, event records / waits, stream
// writes of mapped words, host spins on mapped words). Python composes the program ONCE per row count (bs 1..6) from the handles,
// addresses and entry points it resolved at setup; afterwards one engine thread (pinned, timer slack 1 us) executes the round
// without Python, without the GIL and without the PyTorch caching allocator: every buffer an op touches is an offset into an arena
// that was allocated once (device: one torch allocation at setup; host: pinned + device-mapped), never per round.
//
// Two ways to drive it:
//   * COMMAND: Python submits "program P, round R" and later takes the result (GIL released while the engine runs); used by the
//     stages that still have Python work around the native stretch, and by the boot self-test.
//   * RUN: the engine runs rounds R, R+1, ... of program P on its own until (a) the round counter reaches the stop word Python moves
//     (formhp_rl_set_stop: the scheduler grants rounds ahead while nothing changes in the batch), (b) a GATE op declines (a host step
//     in C++ says "this round needs Python": a new request, an EOS, a KV boundary, a swap flip, ...), or (c) an error. The device
//     publishes every round's results into a mapped RESULT RING (stream copies + a fenced stream write of the slot's sequence word,
//     cuStreamWriteValue64); the scheduler reads the ring when it gets the GIL -- the card no longer waits for it.
//
// Round-relative addressing. An op with FORMHP_RL_F_RING_A / _B adds (round % ring) * ring_stride to its a / b address: a per-round
// staging slot (Basalt's stage_batch ring) or result slot. `ring` is the engine's cfg.ring, or the op's own `user` word when that is
// nonzero on a stream / staging op (NATIVE / HOST / GATE keep `user` for their callee). A SPIN64 / WRITE64 / STAGE64 op's value is
// round + b (FORMHP_RL_F_ROUND_VALUE).
//
// Host steps (FORMHP_RL_OP_HOST / _GATE) are plain C function pointers: the C-API of the neighbouring subsystems lives there --
// formhp_rl_host_fn for the swap cascade / placement (T3: "a flip lands only at a round boundary", see formhp_rl_boundary_*) and for
// the peer / door kicks (T4); native stream launches (FORMHP_RL_OP_NATIVE) take formhp_rl_native_fn (the round tail's accept /
// translate / compact / tail-gather entries, the window's round words).
//
// Fremdprojekte: Basalt (jesdga95/basalt, MIT, Basalt @b9f9b125) src/program/generate.cpp:9994 (the decode window loop
// in C++), src/core/verify.cpp:3790-3862 run_begin (staged inputs in mapped host memory, ONE graph launch), :3898 run_serve (host spins
// on mapped words, a cudaStreamQuery only every 1024 spins), :4027 run_end (results read from mapped h_out_), :4618 stage_batch (the
// pinned staging ring). The structure, adapted to captured torch graphs and the in-tree native libraries; no code copied.
// In-house: formhp_peer_loop.{h,cpp} (engine thread, driver table, host simulation), formhp_door_poller.cpp (spin then nap).
#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define FORMHP_RL_ABI 1
#define FORMHP_RL_MAX_OPS 192
#define FORMHP_RL_MAX_PROGRAMS 202  // bs32-1110 (a) (mirrors formhp_round_loop.py MAX_PROGRAMS, ranges there): tail 0..79, prep 80..119, RUN 120..199, 200 = the commit flush command (S-E1 step 3), 201 spare
#define FORMHP_RL_MAX_TAGS 16
#define FORMHP_RL_MAX_CPUS 16
#define FORMHP_RL_TRACE 256  // per-round timing records kept by the engine (ring)

// op kinds
#define FORMHP_RL_OP_NOP 0
#define FORMHP_RL_OP_H2D 1          // a = device dst, b = host src, n = bytes
#define FORMHP_RL_OP_D2H 2          // a = host dst, b = device src, n = bytes
#define FORMHP_RL_OP_D2D 3          // a = device dst, b = device src, n = bytes
#define FORMHP_RL_OP_MEMSET32 4     // a = device dst, b = value (u32), n = count of u32
#define FORMHP_RL_OP_GRAPH 5        // a = cudaGraphExec_t
#define FORMHP_RL_OP_NATIVE 6       // a = formhp_rl_native_fn, b = its args, user = its data word
#define FORMHP_RL_OP_HOST 7         // a = formhp_rl_host_fn, b = its args, user = its data word: host work, 0 or an error
#define FORMHP_RL_OP_GATE 8         // like HOST, but a return of FORMHP_RL_DECLINE ends a RUN before this round issued any stream op
#define FORMHP_RL_OP_RECORD 9       // a = event
#define FORMHP_RL_OP_WAIT_EVENT 10  // a = event (the stream waits)
#define FORMHP_RL_OP_WRITE64 11     // a = device-visible address of a mapped u64, value = b (+ round with ROUND_VALUE), fenced
#define FORMHP_RL_OP_SPIN64 12      // the HOST waits until the u64 at host address a >= b (+ round), liveness by querying event n
#define FORMHP_RL_OP_SYNC 13        // a = event: the host sleeps until it completed (a blocking-sync event)
#define FORMHP_RL_OP_STAMP 14       // timing only: stamp tag
#define FORMHP_RL_OP_STAGE64 15     // host: write value b (+ round) into the pinned u64 at host address a (before a later H2D reads it)
#define FORMHP_RL_OP_KINDS 16

// op flags
#define FORMHP_RL_F_RING_A 1u       // a += (round % ring) * ring_stride
#define FORMHP_RL_F_RING_B 2u       // b += (round % ring) * ring_stride
#define FORMHP_RL_F_ROUND_VALUE 4u  // the value of WRITE64 / SPIN64 / STAGE64 is round + b
#define FORMHP_RL_F_FIRST_ONLY 8u   // only in the first round of a RUN / a COMMAND (the hand-over from Python's stream)
#define FORMHP_RL_F_SKIP_FIRST 16u  // not in the first round of a RUN / a COMMAND (the previous round's wait: Python waited itself)
#define FORMHP_RL_F_WAKE 32u        // formhp-runwake-1109: when the op succeeded (SPIN64: the awaited word was seen) the engine writes FORMHP_RL_WAKE_PUB into its wake fd

// host step returns
#define FORMHP_RL_OK 0
#define FORMHP_RL_DECLINE 1  // GATE only: this round needs Python
#define FORMHP_RL_REDO 2     // HOST only (the COMMIT op): a program switch was asked for THIS round -- the engine re-reads its switch word and restarts the round

// result status
#define FORMHP_RL_DONE 1      // COMMAND: the program ran; RUN: the stop word was reached
#define FORMHP_RL_DECLINED 2  // RUN: a gate declined round `round` (no stream op of it was issued)
#define FORMHP_RL_ERROR 3     // an op failed (op index, kind, code)
#define FORMHP_RL_STOPPED 4   // RUN: formhp_rl_halt asked for it (between rounds)

// submit return codes
#define FORMHP_RL_E_BUSY (-1)
#define FORMHP_RL_E_PROGRAM (-2)
#define FORMHP_RL_E_CLOSED (-3)
#define FORMHP_RL_E_ARGS (-4)

typedef int (*formhp_rl_ctx_fn)(void* ctx);
typedef int (*formhp_rl_launch_fn)(void* exec, void* stream);
typedef int (*formhp_rl_record_fn)(void* event, void* stream);
typedef int (*formhp_rl_event_fn)(void* event);
typedef int (*formhp_rl_wait_event_fn)(void* stream, void* event, unsigned int flags);
typedef int (*formhp_rl_copy_fn)(unsigned long long dst, unsigned long long src, size_t bytes, void* stream);
typedef int (*formhp_rl_memset32_fn)(unsigned long long dst, unsigned int value, size_t count, void* stream);
typedef int (*formhp_rl_write64_fn)(void* stream, unsigned long long addr, unsigned long long value, unsigned int flags);

// the C-API of a neighbouring subsystem's step: native = stream-ordered launches on `stream`; host = host work (no stream op)
typedef int (*formhp_rl_native_fn)(void* args, uint64_t user, uint64_t round, void* stream);
typedef int (*formhp_rl_host_fn)(void* args, uint64_t user, uint64_t round);

typedef struct FormhpRlOps {
    formhp_rl_ctx_fn ctx_set_current;       // cuCtxSetCurrent
    formhp_rl_launch_fn graph_launch;       // cuGraphLaunch
    formhp_rl_record_fn event_record;       // cuEventRecord
    formhp_rl_event_fn event_query;         // cuEventQuery: 0 = done, not_ready = pending, else an error
    formhp_rl_event_fn event_synchronize;   // cuEventSynchronize
    formhp_rl_wait_event_fn stream_wait_event;  // cuStreamWaitEvent
    formhp_rl_copy_fn htod;                 // cuMemcpyHtoDAsync_v2 (dst device, src host)
    formhp_rl_copy_fn dtoh;                 // cuMemcpyDtoHAsync_v2 (dst host, src device)
    formhp_rl_copy_fn dtod;                 // cuMemcpyDtoDAsync_v2
    formhp_rl_memset32_fn memset32;         // cuMemsetD32Async
    formhp_rl_write64_fn write64;           // cuStreamWriteValue64 (default flags: a memory fence before the write)
    int32_t not_ready;                      // CUDA_ERROR_NOT_READY (600)
    int32_t pad_;
} FormhpRlOps;

typedef struct FormhpRlOp {
    int32_t kind;
    uint32_t flags;
    uint64_t a;
    uint64_t b;
    uint64_t n;
    uint64_t ring_stride;
    uint64_t user;
    int32_t tag;   // 0 = none; 1..FORMHP_RL_MAX_TAGS-1: the engine stamps the op's end (host clock) into the round's record
    int32_t shift; // ring addressing uses the slot of round + shift (signed: -2 = the slot two rounds back); 0 = this round's
} FormhpRlOp;

typedef struct FormhpRlCfg {
    void* ctx;          // the primary context of the card (made current on the engine thread)
    void* stream;       // the engine's stream: every stream op of every program
    void* order_event;  // recorded by Python on its stream before a submit / run (its queued work comes first); null = none
    uint64_t ring;      // the slot count of the round-relative staging / result rings (>= 2)
    uint64_t spin_ns;   // SPIN64: spin (pause) this long, then nap
    uint64_t nap_ns;
    uint64_t nap_max_ns;
    uint64_t nap_grow_ns;
    uint64_t spin_timeout_ns;  // SPIN64: an error after this long without the value and with the liveness event pending (0 = never)
    int32_t n_cpus;            // 0 = unpinned
    int32_t cpus[FORMHP_RL_MAX_CPUS];
    int32_t pad_;
} FormhpRlCfg;

typedef struct FormhpRlResult {
    int32_t status;      // FORMHP_RL_DONE / DECLINED / ERROR / STOPPED
    int32_t program;
    uint64_t first_round;
    uint64_t rounds;     // rounds fully issued by this command / run
    uint64_t round;      // ERROR / DECLINED: the round it happened in
    int32_t error_op;    // ERROR: op index
    int32_t error_kind;  // ERROR: op kind
    int32_t error_code;  // ERROR: the driver's / host step's code
    int32_t gate_op;     // DECLINED: the gate's op index
    uint64_t t_submit_ns, t_begin_ns, t_end_ns;  // CLOCK_MONOTONIC
    uint64_t spins, naps;
} FormhpRlResult;

// one round's host timeline (the engine's own instrument, FORMHP-CXXLOOP): stamps relative to the round's begin
typedef struct FormhpRlTrace {
    uint64_t round;
    int32_t program;
    int32_t ops;
    uint64_t t_begin_ns;
    uint64_t wall_ns;                          // begin -> the end of its last op
    uint64_t spin_ns;                          // host time in SPIN64 / SYNC ops of the round (waiting for the card)
    uint64_t host_ns;                          // host time in HOST / GATE ops
    uint32_t tag_ns[FORMHP_RL_MAX_TAGS];       // tag t's op end - round begin (ns, saturating), 0 = not reached
    // §27 (230dk bs6: 12 rounds with 93-162 ms of engine host time, 3-4 rounds after a RUN pause): the round's slowest op outside the
    // card waits (SPIN64 / SYNC excluded) -- which issue call stalled (a blocked driver call, a host op), named by the Python side
    uint64_t slow_ns;
    int32_t slow_op;                           // op index in the program, -1 = none
    int32_t slow_kind;
    // §31 (round-gap: 230dk/dl ROUNDGAP tag=run p50 0.77 / p90 1.33 ms, engine host p50 0.4-1.2 ms, while the bench's 18-op body issues in
    // 0.035 ms and an op costs 0.7-3 us): the round's issue time per op kind (us, saturating; the waits SPIN64 / SYNC are in spin_ns)
    uint32_t kind_us[16];
} FormhpRlTrace;

// The engine thread starts here (affinity, timer slack, context); null + err on a refused config.
void* formhp_rl_create(const FormhpRlCfg* cfg, const FormhpRlOps* ops, char* err, int errlen);
// Install / replace program `id` (0..MAX_PROGRAMS-1) while the engine is idle: copies the ops; 0 or FORMHP_RL_E_*.
int formhp_rl_set_program(void* h, int32_t id, const FormhpRlOp* ops, int32_t n_ops);
// COMMAND: run program `id` once as round `round`. RUN (run = 1): rounds round, round + 1, ... while round < the stop word.
int formhp_rl_submit(void* h, int32_t id, uint64_t round, int32_t run);
// RUN: the engine issues rounds below `stop_round` (monotone: a lower value than the current one is ignored).
void formhp_rl_set_stop(void* h, uint64_t stop_round);
// S-E1 B2/B4 (program switch inside a RUN, Zielbild §3 "Commit-Punkt"): install program `id` while a RUN goes on (refused for the program the engine runs
// and for a pending switch target; E_BUSY then), and tell the engine to continue with it from round `at_round` on (the first round >= at_round that
// it has not begun). The switched round is a FIRST round (FIRST_ONLY ops run: the lead prologue, the gate load) behind everything already queued on the
// stream; flags bit 0 = wait the order event again (Python recorded work of its own stream that the first round needs). The stop word, ring and round
// counter go on unchanged. formhp_rl_switch_done: round + 1 of the last switch (0 = none yet), the round Python maps the new composition from.
int formhp_rl_set_program_live(void* h, int32_t id, const FormhpRlOp* ops, int32_t n_ops);
int formhp_rl_switch(void* h, int32_t id, uint64_t at_round, int32_t flags);
uint64_t formhp_rl_switch_done(void* h);
int32_t formhp_rl_cur_program(void* h);

// RUN: end after the round in flight (STOPPED); the stop word is left alone.
void formhp_rl_halt(void* h);
// The next round the engine will issue (RUN), or the last COMMAND's round + 1.
uint64_t formhp_rl_next_round(void* h);
// Wait up to timeout_ns for the command's / run's result: 1 = done (out filled, the engine is idle again), 0 = still running.
int formhp_rl_wait(void* h, uint64_t timeout_ns, FormhpRlResult* out);
// Copy the timing records of rounds >= from_round still in the trace ring (oldest first); returns the count.
int formhp_rl_trace(void* h, uint64_t from_round, FormhpRlTrace* out, int n);
// Counters: [0] commands [1] runs [2] rounds [3] declines [4] errors [5] spins [6] naps [7] tid [8] pinned [9] setup errno
// [10] stream ops [11] graph launches [12] native ops [13] host ops [14] max spin ns [15] stopped [16] switches [17] wakes written [18] wake writes failed
int formhp_rl_stats(void* h, uint64_t* out, int n);
void formhp_rl_destroy(void* h);

// ---- formhp-statusseite-1109: the LIVE STATUS PAGE (layout + writer: formhp_statuspage.h; reader: formhp_statuspage_reader.py) ----------
// The engine thread writes one record per round (the trace's numbers + phase, rows, the accept of the round `lag` back) and the engine block
// per command / run into a page Python mapped once at setup; plain stores, a seqlock per record, no lock / syscall / Python.
#define FORMHP_RL_PK_OTHER 0   // program kinds (formhp_rl_set_program_meta): a self-test / flush / unknown command
#define FORMHP_RL_PK_DECODE 1  // a decode round (the tail of a Python round as a COMMAND, or a RUN program)
#define FORMHP_RL_STATUS_E_PAGE (-100)  // attach: -100 + the page check's code (-1 null .. -8 total size)
// base = the mapped page (>= its total size) -> 0, FORMHP_RL_E_BUSY (the engine runs / a page is attached) or FORMHP_RL_STATUS_E_PAGE + n;
// base = null: detach (state CLOSED). Only while the engine is idle; formhp_rl_destroy detaches by itself.
int formhp_rl_status_attach(void* h, void* base, uint64_t bytes);
// the result ring the accept counts come from (formhp_cxx_tail.ResultRing); ring_host 0 = none
void formhp_rl_status_ring(void* h, uint64_t ring_host, uint64_t slot_bytes, uint64_t ring_n, uint64_t off_commit);
// program `id`'s rows (bs) and kind (FORMHP_RL_PK_*): its records carry them (a RUN round takes the rows from its steady gate)
int formhp_rl_set_program_meta(void* h, int32_t id, int32_t rows, int32_t kind);
// [0] version [1] header bytes [2] record bytes [3] ring [4] magic [5] offset head [6] offset engine block [7] offset prefill block [8] total
int formhp_rl_status_abi(uint64_t* out, int n);
// TESTS ONLY: `count` synthetic records from index first_n (round = 3n + 7, word i = round * (2i + 1) + i) through the production writer,
// with the writer mutant bits (FHPSP_MUT_*) and `pause` spin-waits between two data stores
int formhp_rl_status_test_write(void* base, uint64_t first_n, uint64_t count, int32_t mutant, uint32_t pause);

// A GIL-free wait of the CALLER's thread (ctypes.CDLL releases the GIL): spin, then nap, until the u64 at host address `addr` >= want.
// 1 = reached, 0 = timeout. `end_ns` (may be null) gets the CLOCK_MONOTONIC time the value was seen (FORMHP-GILCLOCK's native field).
int formhp_rl_wait_u64(uint64_t addr, uint64_t want, uint64_t spin_ns, uint64_t nap_ns, uint64_t timeout_ns, uint64_t* end_ns);

// ---- the C-API towards the neighbouring subsystems ---------------------------------------------------------------------------
// The STEADY GATE: a built-in formhp_rl_host_fn for the first op (a GATE) of a RUN program. A round runs while nothing in the batch
// needs Python; it declines (the engine stops BEFORE any stream op of the round, Python takes the round) when
//   * T3 (swap cascade / placement, formhp_swap_cascade) or the scheduler asked for a round BOUNDARY: formhp_rl_boundary_request,
//     lock-free from any thread (a tier-map flip, a new request, an abort, a KV reservation step land only between rounds);
//   * a committed token of round (round - lag) is a stop id (EOS / stop_token_ids) -- read from the mapped result ring, so with
//     lag >= 2 the host never waits for the card (the overlap scheduler's own one-round lag, one more for the queue);
//   * a row's published length + reserve would pass its KV reservation / max length bound (max_len[row]);
//   * the draft-window mapper's free-count lower bound would not cover the round (mapper_lb - rounds_done * mapper_per_round);
//   * round >= stop_round of the gate (the scheduler's grant; the engine's own stop word bounds the RUN as well).
// T4 (peer / door paths) needs no host step here: the round's door / peer words are stream ops of the program (H2D of staged words,
// or NATIVE ops of the window launcher), the peers run their own PEERLOOP (formhp_peer_loop.h).
// formhp-seats-1109 (stage 4): 8 -> 32 rows (bs32 seats: one gate row per seat; live_mask / retired are u64 words, the live word below is cast to u32 = 32 rows exactly)
#define FORMHP_RL_GATE_MAX_ROWS 32
#define FORMHP_RL_GATE_MAX_STOP 32
#define FORMHP_RL_WHY_BOUNDARY 1
#define FORMHP_RL_WHY_STOP_ID 2
#define FORMHP_RL_WHY_LENGTH 3
#define FORMHP_RL_WHY_MAPPER 4
#define FORMHP_RL_WHY_GRANT 5
#define FORMHP_RL_WHY_RING 6
#define FORMHP_RL_WHY_ALL_RETIRED 7  // S-E1 B2: leave mode, every row of the program has left (stop id / Python retire)
#define FORMHP_RL_GATE_ROW_STOP 8    // per-row stop ids (EOS + stop_token_ids of ONE request)

typedef struct FormhpRlSteadyGate {
    // the result ring (formhp_cxx_tail.ResultRing layout): host base, slot bytes, slots, byte offsets of the fields
    uint64_t ring_host;
    uint64_t slot_bytes;
    uint64_t ring_n;
    uint64_t off_tokens;   // int64 [rows * block]
    uint64_t off_commit;   // int32 [rows]
    uint64_t off_nsl;      // int64 [rows]
    int32_t rows;
    int32_t block;
    int32_t lag;           // the gate of round R reads slot R - lag (>= 1); rounds < first_round + lag read nothing
    int32_t n_stop;
    uint64_t first_round;
    uint64_t stop_round;   // the grant: rounds >= stop_round decline (WHY_GRANT)
    int64_t stop_ids[FORMHP_RL_GATE_MAX_STOP];
    int64_t max_len[FORMHP_RL_GATE_MAX_ROWS];  // decline when nsl[row] + reserve > max_len[row]
    int64_t reserve;       // tokens a round may still add behind the published length (lag + 1 rounds of block)
    int64_t mapper_lb;     // the mapper's host free-count lower bound at the RUN's start
    int64_t mapper_per_round;  // slots one round may take (2 * rows * block)
    uint64_t boundary;     // != 0: a boundary was requested (bit mask of the requesters); written by formhp_rl_boundary_request
    // outputs (written by the gate when it declines)
    int64_t why;
    int64_t why_row;
    int64_t why_value;
    // ---- S-E1 B2 (Zielbild entkopplung-zielbild-1107.md): a row that finishes LEAVES, the run goes on
    // leave_mode != 0: a stop id in a row's committed tokens (round R - lag) marks THAT row retired (bit in `retired`, also in `retire_new` until Python
    // takes it, round in `retire_round`) instead of declining the batch; Python retires rows it finishes itself (stop string, abort, max_new) with
    // formhp_rl_gate_retire. A retired row's stop ids are no longer read; its LENGTH bound stays (it is still computed until the successor program
    // takes over: physical reservation, never a write past it). All rows of live_mask retired -> WHY_ALL_RETIRED.
    // n_row_stop[r] > 0: row r's own stop ids (row_stop[r]) instead of the union stop_ids.
    uint64_t retired;
    uint64_t retire_new;
    uint64_t live_mask;     // bit r = row r exists in this program (0 = all `rows`)
    int32_t leave_mode;
    int32_t pad2_;
    int32_t n_row_stop[FORMHP_RL_GATE_MAX_ROWS];
    int64_t row_stop[FORMHP_RL_GATE_MAX_ROWS][FORMHP_RL_GATE_ROW_STOP];
    int64_t retire_round[FORMHP_RL_GATE_MAX_ROWS];
    // ---- S-E1 step 1 (Zielbild 2 "ResultRing-Slot traegt E und Generation"): the slot of every ISSUED round gets the commit epoch E and the generation of the row
    // table the round was composed from, written by the gate itself (slot R % ring_n, bytes off_epoch / off_gen; the back-pressure spin before the gate
    // guarantees the slot is free). The consumer maps the rows of a consumed round by the slot's generation, not by when it saw a switch.
    // epoch: count of transactions the engine applied (a program switch = one; COMMIT-Op, step 3: one per commit), only the engine writes it.
    // gen: the generation of the composition (the template of a switch carries the next one; formhp_rl_gate_load copies it).
    uint64_t epoch;
    uint64_t gen;
    uint64_t off_epoch;
    uint64_t off_gen;
    int32_t slot_stamp;   // != 0: the gate stamps the slot
    int32_t pad3_;
    // S-E1 "finished without a RUN end" (230v7k: 60 % of all RUN ends were `length`): max_len is the LOGICAL end of a row (origin + max_new_tokens + reserve - 1). In leave mode a row that
    // reaches it is RETIRED like a stop id (retired / retire_new / retire_round, counted in len_retired) and the RUN goes on until the successor takes over; only max_phys -- the PHYSICAL
    // bound min(kv_allocated_len, row width, track boundary) -- still declines the batch (WHY_LENGTH), exactly as max_len did before: no round is ever issued whose lagged length + reserve
    // exceeds it. A retired row checks max_phys only. max_phys[r] == 0: no physical bound known -> the logical one declines as before.
    int64_t max_phys[FORMHP_RL_GATE_MAX_ROWS];
    uint64_t len_retired;
} FormhpRlSteadyGate;

// any thread: row `bit` (1 << row) left (Python finished it: stop string, abort, max_new); returns the previous mask
uint64_t formhp_rl_gate_retire(FormhpRlSteadyGate* g, uint64_t bit);
// Python: the rows the GATE retired since the last take (and clears them)
uint64_t formhp_rl_gate_take_retired(FormhpRlSteadyGate* g);

// A successor program's first host op (FIRST_ONLY): the composition's gate parameters (rows, block, lag, stop sets, max_len, reserve, mapper bound, leave
// mode, live mask) are copied from the template Python prepared over the live gate, first_round = this round (rounds < first_round + lag read no ring
// slot: the lagged slots belong to the old composition), retired / retire_new cleared. stop_round, boundary, ring fields stay.
typedef struct FormhpRlGateLoad {
    FormhpRlSteadyGate* dst;
    const FormhpRlSteadyGate* src;
    uint64_t loads;
} FormhpRlGateLoad;
int formhp_rl_gate_load(void* args, uint64_t user, uint64_t round);

// formhp_rl_host_fn: args = FormhpRlSteadyGate*; FORMHP_RL_OK or FORMHP_RL_DECLINE (why / why_row / why_value filled)
int formhp_rl_gate_steady(void* args, uint64_t user, uint64_t round);
// any thread: ask the RUN to stop at the next round start (requester bit); returns the previous mask
uint64_t formhp_rl_boundary_request(FormhpRlSteadyGate* g, uint64_t bit);
// Python, between RUNs: clear the boundary mask (returns the cleared bits)
uint64_t formhp_rl_boundary_clear(FormhpRlSteadyGate* g);
// [0] sizeof FormhpRlSteadyGate [1] offsetof boundary [2] offsetof why [3] offsetof stop_ids [4] offsetof max_len [5] retired [6] row_stop [7] retire_round
// (the slot stamp fields epoch / gen / off_epoch / off_gen / slot_stamp follow retire_round: covered by [0])
int formhp_rl_gate_abi(uint64_t* out, int n);

// ---- stage 1 RING: the round's LENGTH WAIT (formhp-h5-1105, FORMHP-DSTEP d_wait) ------------------------------------------
// The scheduler's wait for round N's published lengths (FutureMap: publish -> D2H of new_seq_lens into the pinned mirror) ends on a
// mapped u64 the D2H stream writes right BEHIND that copy (cuStreamWriteValue64, default flags = a memory fence before the write:
// the copy's bytes are visible before the word) instead of a blocking event sync. The word only grows (one writer stream, the
// value is the wait's sequence number): "word >= want" = this wait's copy (or a later one) landed.
//
// When. The host meets the publish 10-37 ms early (d_wait). A spin over the whole wait would burn the core the CPU expert stage's
// SMT sibling uses (P0F: 26.8 ms/round), a sleep wakes late (driver interrupt + futex + run queue + the GIL). So the wait PREDICTS
// the arrival from the arrival-to-arrival periods of the same key (the batch size; p<pct> of the last FORMHP_RL_LW_PERIODS) and
//   A  sleeps until `margin_ns` before it (naps of half the remaining time, at most `nap_far_ns`: an early word is seen at most
//      min(its earliness, nap_far_ns) late),
//   B  spins from there for `spin_ns` with the GIL released, or -- `hold_ns` > 0 -- returns NEAR: the caller takes the GIL back NOW,
//      while the word is not there yet, and spins HOLDING it (mode HOLD, a PyDLL call) for at most `hold_ns` (clamped to
//      FORMHP_RL_LW_HOLD_MAX_NS): the word then finds the thread running Python -- no wake-up, no GIL hand-back on the round's
//      critical edge. The other Python threads wait at most that long; a HOLD that saw no word counts a miss, `hold_miss_max`
//      misses in a row pause the hold for `hold_pause` waits (the GIL-free spin then);
//   C  naps `nap_ns` for at most `nap_window_ns` (a round slower than predicted), then returns LATE.
// Every call is BOUNDED (A <= far_max_ns, B/HOLD <= the window, C <= nap_window_ns): LATE / NOPRED (no prediction yet: fewer than
// `min_periods` periods of the key, or a stale last arrival) hand the wait back to the caller's blocking event (the old wait, which
// also reports a CUDA error) -- nothing here can hang, and a GIL-held spin never outlives its clamp.
#define FORMHP_RL_LW_PERIODS 32
#define FORMHP_RL_LW_HOLD_MAX_NS 2000000ull  // a GIL-held spin never exceeds 2 ms, whatever hold_ns says

// modes
#define FORMHP_RL_LW_BEGIN 0  // a new wait (GIL released by the caller: ctypes.CDLL)
#define FORMHP_RL_LW_HOLD 1   // after NEAR: spin with the GIL HELD (ctypes.PyDLL), at most the hold window
#define FORMHP_RL_LW_CONT 2   // after a HOLD miss: phase C (GIL released)
// returns
#define FORMHP_RL_LW_BAD 0
#define FORMHP_RL_LW_ARRIVED 1
#define FORMHP_RL_LW_NEAR 2
#define FORMHP_RL_LW_LATE 3
#define FORMHP_RL_LW_NOPRED 4
#define FORMHP_RL_LW_HOLD_MISS 5
// FormhpRlLenWait.phase: where the word was seen
#define FORMHP_RL_LW_AT_NONE 0
#define FORMHP_RL_LW_AT_INSTANT 1  // already there at the begin (the host came late: the card waited)
#define FORMHP_RL_LW_AT_FAR 2      // in A (earlier than the window: a nap's end)
#define FORMHP_RL_LW_AT_SPIN 3     // in the GIL-free spin B
#define FORMHP_RL_LW_AT_HOLD 4     // in the GIL-held spin
#define FORMHP_RL_LW_AT_NAP 5      // in C
// counters (FormhpRlLenWait.c[])
#define FORMHP_RL_LW_C_WAITS 0
#define FORMHP_RL_LW_C_INSTANT 1
#define FORMHP_RL_LW_C_FAR 2
#define FORMHP_RL_LW_C_SPIN 3
#define FORMHP_RL_LW_C_HOLD 4
#define FORMHP_RL_LW_C_NAP 5
#define FORMHP_RL_LW_C_LATE 6
#define FORMHP_RL_LW_C_NOPRED 7
#define FORMHP_RL_LW_C_HOLD_MISS 8
#define FORMHP_RL_LW_C_HOLD_PAUSED 9   // waits that would have held but the hold paused
#define FORMHP_RL_LW_C_NAPS 10         // nanosleep calls
#define FORMHP_RL_LW_C_SPIN_NS 11      // host ns spent spinning (B + HOLD), the CPU price
#define FORMHP_RL_LW_C_HOLD_NS 12      // of which with the GIL held
#define FORMHP_RL_LW_C_NOTES 13        // arrivals noted by the caller after its event wait
#define FORMHP_RL_LW_C_KEYS 14         // key changes (prediction restarted)
#define FORMHP_RL_LW_C_N 16

typedef struct FormhpRlLenWait {
    // configuration (the caller, once)
    uint64_t margin_ns;      // B / HOLD start this long before the predicted arrival
    uint64_t spin_ns;        // B: the GIL-free spin window
    uint64_t hold_ns;        // HOLD: the GIL-held spin window instead of B (0 = never NEAR); clamped to FORMHP_RL_LW_HOLD_MAX_NS
    uint64_t nap_ns;         // C: the nap
    uint64_t nap_window_ns;  // C: naps this long at most, then LATE
    uint64_t nap_far_ns;     // A: the longest nap
    uint64_t far_max_ns;     // A: the longest stretch (then LATE)
    int32_t pct;             // the prediction's percentile of the period window (0..100)
    int32_t min_periods;     // periods of a key before it predicts
    int32_t hold_miss_max;   // HOLD misses in a row that pause the hold
    int32_t hold_pause;      // waits the hold pauses then
    // state (the library)
    uint64_t key;
    uint64_t last_ns;        // CLOCK_MONOTONIC of the previous arrival (0 = none)
    uint64_t periods[FORMHP_RL_LW_PERIODS];
    uint64_t n_periods;      // periods pushed for the key (the window holds the last FORMHP_RL_LW_PERIODS)
    uint64_t pred_ns;        // this wait's predicted arrival (0 = none)
    uint64_t t0_ns;          // this wait's begin
    uint64_t win_ns;         // this wait's window begin (pred - margin)
    uint64_t end_ns;         // ARRIVED: the time the word was seen (FORMHP-GILCLOCK native field)
    int32_t phase;           // ARRIVED: FORMHP_RL_LW_AT_*
    int32_t hold_miss_run;
    uint64_t hold_paused_until;  // c[WAITS] below which the hold pauses
    uint64_t c[FORMHP_RL_LW_C_N];
} FormhpRlLenWait;

// One step of a length wait on the mapped u64 at host address `addr` (>= want = arrived) for batch key `key`; mode / returns above.
int formhp_rl_lenwait(FormhpRlLenWait* st, uint64_t addr, uint64_t want, uint64_t key, int32_t mode);
// The caller's event wait ended at `end_ns` (after LATE / NOPRED / a refused wait): the arrival estimate for the next prediction.
void formhp_rl_lenwait_note(FormhpRlLenWait* st, uint64_t key, uint64_t end_ns);
// [0] sizeof FormhpRlLenWait [1] offsetof key [2] offsetof periods [3] offsetof end_ns [4] offsetof c [5] FORMHP_RL_LW_PERIODS
// [6] FORMHP_RL_LW_C_N [7] FORMHP_RL_LW_HOLD_MAX_NS
int formhp_rl_lenwait_abi(uint64_t* out, int n);

// ---- cxx-dauerschleife-1105 S2a: the built-in AFFINE STORE (a host step of a RUN round, C++ only, no sync) ----------------------
// One u64 store per round: r = round + round_add; *(u64*)(addr + (r % mod) * stride) = r * mul + add (release store). The Form B
// window's zc announce (formhp_zc.ZcAssist.announce: ring[r % ZC_RING] = ((r + 1) << 1) | table) is such a store: mul 2,
// add 2 + table. The 3080s read that board -- the announce must precede the round's first door request, so it is an op of the round
// (the engine issues it at the round's start, before the round's stream ops), not lagged Python.
typedef struct FormhpRlAffineStore {
    uint64_t addr;
    uint64_t stride;
    uint64_t mod;        // >= 1
    uint64_t mul;
    uint64_t add;
    uint64_t round_add;  // engine round -> the subsystem's round (e.g. the window cursor's base)
    uint64_t stores;     // count (written by the store)
} FormhpRlAffineStore;

// formhp_rl_host_fn: args = FormhpRlAffineStore*; always FORMHP_RL_OK (a mod of 0 is refused by the Python builder)
int formhp_rl_host_store_affine(void* args, uint64_t user, uint64_t round);

// ---- cxx-dauerschleife-1105 §14 (the swap commit IN the RUN): the built-in ROUND-BOUNDARY PAUSE -------------------------------------
// The first op of every RUN round. Python asks for a boundary (``req`` = the engine's next round): the first round >= req stops here
// BEFORE any of its ops -- the engine publishes ``at`` = round + 1 and waits until ``resume`` >= round + 1. Between, the scheduler thread
// owns the boundary exactly as at a Python round boundary (the swap cascade's COMMIT: landings + tier-map edit on the engine's stream,
// the CPU rows, the record to the peers) and the RUN goes on with the same program -- no RUN end, no new offer. ``req`` is cleared by the
// pause; a wait longer than ``timeout_ns`` is an error by name (-1006), never a hang. ``waits`` / ``wait_ns`` count.
// formhp-runwake-1109: the scheduler thread no longer polls a RUN on a 2 ms
// tick, it sleeps in a poller (zmq.Poller) that holds the engine's WAKE FD (an eventfd). The engine writes it
//   * FORMHP_RL_WAKE_PUB   after every op flagged FORMHP_RL_F_WAKE (the RUN's lag spin: round R - lag is published = a round to consume),
//   * FORMHP_RL_WAKE_PAUSE when a round reaches its pause (``at`` set), and -- while it waits there -- once for every round BEFORE the pause that
//                          is published (the rounds in flight at the pause: the geometry fields below; 0 = no watch),
//   * FORMHP_RL_WAKE_END   when a command / RUN result is posted (the RUN's end: decline / stop / error / halt).
// The three kinds are separate bit fields of one u64 (a sum of writes never carries into the next field), the reader decodes what it drained.
// formhp_rl_set_wake_fd: -1 = off. A write that fails (EAGAIN: the counter is saturated = a wake is pending anyway) is counted, never an error.
#define FORMHP_RL_WAKE_PUB (1ull << 0)
#define FORMHP_RL_WAKE_PAUSE (1ull << 24)
#define FORMHP_RL_WAKE_END (1ull << 48)
// formhp-runwake-1109 review B1 (TP coupling): ``recv_requests`` is a TP collective every iteration, so a rank whose Python thread blocks in the broadcast cannot ring the
// other ranks' doorbells -- while its OWN engine waits at a pause (or has ended its RUN) and the other ranks, stalled behind it in NCCL, have no event left. The ENGINE
// therefore rings the peers itself: one non-blocking sendto(2) per peer from ``formhp_rl_host_pause`` (after the ``at`` store and at every publish-watch step) and at a RUN's
// end -- never per round. The datagram socket and the peers' abstract-namespace addresses live in this struct (Python owns it, one per process; ``n`` is stored LAST).
#define FORMHP_RL_DOOR_PEERS 7
#define FORMHP_RL_DOOR_ADDR 108
typedef struct FormhpRlDoor {
    int32_t fd;                     // the non-blocking AF_UNIX datagram socket the engine sends from (-1 = none)
    int32_t n;                      // peers (0 = none)
    int32_t len[FORMHP_RL_DOOR_PEERS];  // used bytes of addr[i] (the sun_path incl. its leading NUL)
    int32_t pad_;
    uint8_t addr[FORMHP_RL_DOOR_PEERS][FORMHP_RL_DOOR_ADDR];
    uint64_t sent;                  // datagrams sent / failed (counted by the engine)
    uint64_t failed;
    int32_t first_errno;            // errno of the first failed send (0 = none)
    int32_t pad2_;
} FormhpRlDoor;

typedef struct FormhpRlPause {
    uint64_t req;         // 0 = none; else pause at the first round >= req (Python: release store)
    uint64_t at;          // 0 = not paused; round + 1 of the round waiting here (the engine: release store)
    uint64_t resume;      // the engine goes on once resume >= round + 1 (Python: release store)
    uint64_t timeout_ns;  // 0 = 30 s
    uint64_t waits;
    uint64_t wait_ns;
    int32_t wake_fd1;     // formhp-runwake-1109: the eventfd the pause writes, PLUS ONE (0 = none: a zeroed struct never writes into fd 0)
    int32_t pad_;
    uint64_t ring_host;   // the result ring's host address, slot_bytes, slots: the publish watch while waiting at the pause (0 = no watch)
    uint64_t slot_bytes;
    uint64_t ring_n;
    uint64_t consumed;    // host address of Python's ``consumed`` word (the next round it consumes)
    uint64_t wakes;       // eventfd writes of the pause (``at`` + publish watch), counted
    uint64_t door;        // host address of the process's FormhpRlDoor (0 = none): the pause rings the peer ranks too (review B1)
} FormhpRlPause;

// formhp_rl_host_fn: args = FormhpRlPause*; FORMHP_RL_OK or -1006 (no resume within timeout_ns)
int formhp_rl_host_pause(void* args, uint64_t user, uint64_t round);

// formhp-runwake-1109: the engine's wake fd (an eventfd Python owns; -1 = off), set while the engine is idle or running (an atomic). Counted by the stats
// words [17] wakes written [18] writes that failed.
void formhp_rl_set_wake_fd(void* h, int fd);
// the engine rings the TP peers' doorbells at a RUN's end (the pause does it through FormhpRlPause.door); NULL = none
void formhp_rl_set_door(void* h, FormhpRlDoor* d);
// [0] sizeof FormhpRlPause [1] offsetof wake_fd1 [2] offsetof ring_host [3] offsetof consumed [4] offsetof wakes [5] FORMHP_RL_F_WAKE [6] WAKE_PUB [7] WAKE_PAUSE [8] WAKE_END
// [9] sizeof FormhpRlDoor [10] offsetof addr [11] offsetof sent [12] offsetof FormhpRlPause.door
int formhp_rl_wake_abi(uint64_t* out, int n);

// ---- cxx-dauerschleife-1105 S2b (PLE in the RUN): the built-in ROUND NOTE (a NATIVE op of a RUN round, C++ only, no sync) -----------
// The PLE stage's autonomous pread workers (fnFL2 H73 / formhp-plewake-1027) sleep on their pipes until a ROUND message names the
// round whose windows the device just posted into their mailbox. A RUN round posts those windows itself (stream copies); this op
// sends the message: msg = the template with the u64 at seq_off set to round + seq_add, written into every fd by a host function
// that runs once everything queued on the round's stream before it has completed (cuLaunchHostFunc on side_stream behind event,
// the PLE-CPU side-stream pattern) -- never earlier than the mailbox copies, never with a stale round number. launch_host == 0
// (CPU tests): the message is written at issue time. The engine thread does no pipe write and takes no lock but the ring slot.
#define FORMHP_RL_NOTE_FDS 64
#define FORMHP_RL_NOTE_BYTES 64
#define FORMHP_RL_NOTE_RING 256
typedef struct FormhpRlNoteSlot {
    uint64_t note;                       // the owning FormhpRlNote*
    uint8_t msg[FORMHP_RL_NOTE_BYTES];
} FormhpRlNoteSlot;
typedef struct FormhpRlNote {
    int32_t fds[FORMHP_RL_NOTE_FDS];
    int32_t nfds;
    int32_t len;                         // <= FORMHP_RL_NOTE_BYTES
    uint8_t msg[FORMHP_RL_NOTE_BYTES];   // the template
    uint64_t seq_off;                    // byte offset of the little-endian u64 round number in msg
    uint64_t seq_add;                    // round number = engine round + seq_add
    uint64_t launch_host;                // cuLaunchHostFunc (0 = write at issue)
    uint64_t event_record;               // cuEventRecord (0 = none: the host function rides the round's stream itself)
    uint64_t stream_wait;                // cuStreamWaitEvent
    uint64_t side_stream;
    uint64_t event;
    uint64_t posts;                      // counts (written by the op)
    uint64_t refused;
    uint64_t pos;
    FormhpRlNoteSlot ring[FORMHP_RL_NOTE_RING];
} FormhpRlNote;

// formhp_rl_native_fn: args = FormhpRlNote*; 0 or a CUDA error code of the launch
int formhp_rl_native_note(void* args, uint64_t user, uint64_t round, void* stream);

// ---- qwen-v100-1223 (FORMHP-GDN-ASIDE): a graph of the round on a stream of its own, BESIDE what follows it on the round's stream ----------------------
// Issues, in this order: record ``go`` on the round's stream, wait for it on ``stream``, launch ``beside`` there, record ``done`` there, launch ``here`` on the round's
// stream. A later WAIT_EVENT of ``done`` in the same program joins the two. ``stream`` is a HOST word read once an op: 0 = ``whole`` (both parts in one graph) on the round's
// stream as before, ``done`` recorded there -- so a switch between two rounds never leaves half an order behind, and the join holds either way.
// Basalt v0.10.0 (MIT) src/models/qwen4exp/decode/verify/commit.cpp:274-300 does the same around its commit graph; the order, no code.
typedef struct FormhpRlAside {
    uint64_t graph_launch;   // cuGraphLaunch
    uint64_t event_record;   // cuEventRecord
    uint64_t stream_wait;    // cuStreamWaitEvent
    uint64_t stream;         // LIVE: the stream of its own (CUstream), 0 = none
    uint64_t go;             // CUevent
    uint64_t done;           // CUevent
    uint64_t beside;         // CUgraphExec on ``stream``
    uint64_t here;           // CUgraphExec on the round's stream (0 = nothing left)
    uint64_t whole;          // CUgraphExec: both
    uint64_t rounds_beside;  // counts (written by the op)
    uint64_t rounds_whole;
    uint64_t refused;
} FormhpRlAside;

// formhp_rl_native_fn: args = FormhpRlAside*; 0 or the CUDA error code of the first call that failed
int formhp_rl_native_aside(void* args, uint64_t user, uint64_t round, void* stream);
int formhp_rl_aside_abi(uint64_t* out, int n);


// ---- S-E1 step 3 (Zielbild §3 "Commit-Punkt", s-e3-schnittstelle C.0-C.10): the COMMIT op ------------------------------------------------------------
// The first op of every RUN round (before the steady gate). It takes the commands Python prepared COMPLETELY (a command ring, SPSC) and applies them at the head
// of the round -- no pause, no Python answer, no RUN end:
//   CMD_SWITCH  a = program id (live-installed before), b = flags (bit 0: wait the order event), c = first round it may apply at -- the composition changes
//               (JOIN / LEAVE); the op returns FORMHP_RL_REDO and the engine restarts THIS round with the successor program (E is counted by its gate load)
//   CMD_LEND    a = FormhpRlLendDelta* (s-e3 C.2): GL-1 against the open return list with chunk_state CAS (0 -> 2 discards a chunk the copier has not issued,
//               1 = the copier is issuing: spin until 3, counted as discard_spin_ns, 3 = issued: the round's stream waits on chunk_event[c] on the card),
//               then tier_of = LENT, lend_gen_of = lend_gen (the live map's only writer is this op)
//   CMD_RETURN  a = FormhpRlRetList* (C.4): the open list; every commit checks up to scan_budget of its entries: land_gen == ret_gen && tier == LENT &&
//               slot_of == slot && lend_gen_of <= lend_gen -> tier = HOST (one epoch for all of them); an entry nothing can return any more is dropped
//   CMD_MAP     reserved (S-E3 MAP, partner-acked delta): refused by name
// A commit that changed the map counts ONE epoch (gate->epoch) and snapshots the three table mirrors into a pinned slot (round % FORMHP_RL_CM_SNAPS); the NATIVE op
// behind the gate (formhp_rl_native_commit_apply) issues the H2D of the snapshot onto the device tables and the stream waits of GL-1 -- stream-ordered at the
// round's head, the host never waits for the card. Events (APPLIED / LENT / RETURNED / ERROR) go to an event ring Python drains.
// A failure of a command: EV_ERROR with the code, the op returns -1009 (a named ERROR round end), never a silent drop.
#define FORMHP_RL_CM_CMD_RING 64
#define FORMHP_RL_CM_EV_RING 256
#define FORMHP_RL_CM_SNAPS 8
#define FORMHP_RL_CM_MAX_WAITS 64
#define FORMHP_RL_CMD_SWITCH 1
#define FORMHP_RL_CMD_LEND 2
#define FORMHP_RL_CMD_RETURN 3
#define FORMHP_RL_CMD_MAP 4
#define FORMHP_RL_EV_APPLIED 1   // seq = command seq, round, a = E after (SWITCH: the E the successor's rounds will carry), b = type
#define FORMHP_RL_EV_LENT 2      // a = lend_gen, b = entries lent, c = chunks discarded | waited << 32; d = discard_spin_ns
#define FORMHP_RL_EV_RETURNED 3  // a = ret_gen, b = applied (this list, total), c = pending left, d = skipped (obsolete)
#define FORMHP_RL_EV_ERROR 4     // a = code, b = command type
#define FORMHP_RL_EV_WARN 5      // a = 1: a chunk stayed 'claimed' past 200 us (the copier's claim window is us long, sitz C), b = chunk, c = ns spun so far; the commit goes on spinning (50 ms = the last brake)
#define FORMHP_RL_TIER_HOST 0
// The LENT code is NOT a constant: formhp_placement.lent_tier(n_peers) (the first code behind the last partner: 4 with the 3080 pair, 6 in the five-card form; the first
// interface draft's fixed 4 collided with the V100 seats) -- ONE definition, handed in as FormhpRlCommitCfg.lent_code.
#define FORMHP_RL_E_COMMIT_CMD (-1009)
#define FORMHP_RL_E_COMMIT_SPIN (-1010)
#define FORMHP_RL_E_COMMIT_REDO (-1011)
#define FORMHP_RL_E_COMMIT_LEASE (-1016)        // lease_open (a LEND without its RETURN yet: the prefill pass holds the loan) and no open return list at the head of a LATER round: a decode round must not start
#define FORMHP_RL_E_COMMIT_ABA (-1015)         // C.16: a chunk word carries ANOTHER list's generation (the slot was reused before retire): named, never a hit
#define FORMHP_RL_E_COMMIT_LENT_NOLIST (-1014)  // strict_lent: cells on loan and no open return list at the end of a commit

typedef struct FormhpRlLendEntry { uint8_t layer; uint8_t kind; uint16_t expert; int16_t slot; uint16_t reserved; } FormhpRlLendEntry;       // 8 bytes (C.2)
typedef struct FormhpRlLendDelta {
    uint32_t magic;       // 'LEND'
    uint32_t epoch;
    uint32_t lend_gen;    // > 0
    uint32_t n_entries;
    uint64_t ws_ptr;
    uint64_t ws_bytes;
    const FormhpRlLendEntry* entries;   // n_entries
} FormhpRlLendDelta;
typedef struct FormhpRlRetEntry { uint8_t layer; uint8_t pad; uint16_t expert; int16_t slot; uint16_t chunk; uint32_t nbytes; } FormhpRlRetEntry;   // 12 bytes (C.4)
typedef struct FormhpRlRetList {
    uint32_t magic;       // 'RETL'
    uint32_t ret_gen;     // > 0
    uint32_t lend_gen;
    uint32_t n_entries;
    uint32_t n_chunks;
    uint32_t pad;
    const FormhpRlRetEntry* entries;
} FormhpRlRetList;
typedef struct FormhpRlCmd { uint64_t seq; uint32_t type; uint32_t pad; uint64_t a, b, c, d; } FormhpRlCmd;
typedef struct FormhpRlEvent { uint64_t seq; uint32_t type; uint32_t pad; uint64_t round; uint64_t a, b, c, d; } FormhpRlEvent;
typedef struct FormhpRlCommitCfg {
    void* engine;                   // the engine handle (CMD_SWITCH calls formhp_rl_switch on it)
    const FormhpRlOps* ops;         // the driver table (htod, stream_wait_event); must outlive the commit
    FormhpRlSteadyGate* gate;       // its `epoch` is the commit epoch E
    int32_t layers, experts;
    uint64_t tier_of;               // host mirrors of the LIVE map: u8 [layers * experts], i16 [..], u32 [..] -- this op is their only writer
    uint64_t slot_of;
    uint64_t lend_gen_of;
    uint64_t dev_tier, dev_slot, dev_lend;   // the device tables the kernels read (0 = no device copy: host-only)
    uint64_t snap_base, snap_stride;         // FORMHP_RL_CM_SNAPS pinned snapshots (tier | slot | lend, 64-aligned), required with a device copy
    uint64_t land_gen;              // u32 [layers * experts], the copier writes ret_gen behind a landed expert
    uint64_t chunk_state;           // u32 [n_chunks] 0 pending / 1 claimed / 2 discarded / 3 issued (s-e3 C.3)
    uint64_t chunk_event;           // u64 [n_chunks] cudaEvent_t, valid once the state is 3
    uint32_t n_chunks;
    uint32_t scan_budget;           // return entries checked per commit (0 = 256)
    uint64_t spin_limit_ns;         // the issuing-copier spin bound (0 = 50 ms)
    // the cold row of a loaned expert (the pinned copy's row, the kernel-visible cold source): LEND sets cpu_row[k] = row_of[k] (an entry whose row_of is < 0 is NOT lent:
    // counted as lend_norow, a copy_miss), RETURN sets it back to -1. All three 0 = the map has no row table (tier / slot / lend_gen only).
    uint64_t cpu_row;               // i32 [layers * experts] host mirror (the live map's cpu_row)
    uint64_t dev_cpu_row;           // its device table (0 = none)
    uint64_t row_of;                // i32 [layers * experts], the pinned copy's row of (layer, expert), -1 = not covered (K's PinTable.row_of)
    uint32_t lent_code;             // the tier code of a loaned expert = formhp_placement.lent_tier(n_peers); 0 / 3 / 255 are refused (host / CPU tier / masked lane)
    uint32_t pad2_;
    // s-e3 C.15 (decode path for LENT, variant B): the u32 the put_skip kernel's landing spin reads (acquire). Writer: ONLY this op (release): = G when it accepts return list G,
    // back to 0 at RETURNED(G) with nothing pending. 0 = no list open. The block lives with land_gen / chunk_state (Sitz R: its own cacheline).
    uint64_t ret_gen_open;
    // != 0 (the default of the Python side): the invariant "no decode round while a loan has no open return list" -- a commit that ends with cells on loan and no open list is the
    // named error -1014 (a decode round issued then would drop the lent lookups silently: the kernel's spin only guards while ret_gen_open != 0). R pushes LEND and RETURN
    // for the same pass together (the list names the delta's experts).
    uint32_t strict_lent;
    uint32_t mutant;                // TESTS ONLY (0 in production): bit 0 = the chunk word's generation is ignored (the ABA mutant), bit 1 = a superseded return list is not protected,
                                    // bit 2 = lease_open is never set
} FormhpRlCommitCfg;
void* formhp_rl_commit_create(const FormhpRlCommitCfg* cfg, char* err, int errlen);
void formhp_rl_commit_destroy(void* c);
// Python (one producer): the command's seq (> 0), or -1 = ring full
int64_t formhp_rl_commit_push(void* c, uint32_t type, uint64_t a, uint64_t b, uint64_t cc, uint64_t d);
// Python: take up to n events (oldest first)
int formhp_rl_commit_events(void* c, FormhpRlEvent* out, int n);
// the copier (any thread): every chunk of list `ret_gen` is issued or discarded and landed -- the commit then scans the list to its end at once
void formhp_rl_commit_ret_complete(void* c, uint32_t ret_gen);
// s-e3 C.16: the u32 chunk-state word = (ret_gen & 0x3FFFFF) << 2 | state (0 pending / 1 claimed / 2 discarded / 3 issued). EVERY CAS compares the WHOLE word with the generation of the
// list it means: copier (G,0)->(G,1), (G,1)->(G,3); this op (G,0)->(G,2). A word of another generation is a named error (FORMHP_RL_E_COMMIT_ABA), never a hit. The helpers below are the
// copier's / the tests' atomics on that word (seq_cst, same as the op's own).
uint32_t formhp_rl_chunk_word(uint32_t gen, uint32_t state);
// returns the word observed (== expected: the swap happened)
uint32_t formhp_rl_u32_cas(uint64_t addr, uint32_t expected, uint32_t desired);
uint32_t formhp_rl_u32_load(uint64_t addr);
void formhp_rl_u32_store(uint64_t addr, uint32_t v);
// any thread: the mirrors were edited from outside (the cascade's pause commit writes the same arrays while the engine waits in its pause): the next commit snapshots them
// and counts one epoch
void formhp_rl_commit_mark_dirty(void* c);
// [0] commits with commands [1] switch [2] lend [3] return [4] map refused [5] lend entries [6] chunks discarded (CAS 0->2) [7] chunk waits (state 3)
// [8] discard spin ns [9] ret applied [10] ret skipped [11] ret pending now [12] snapshots / H2D rounds [13] errors [14] commit ns max [15] commit ns sum
// [16] events dropped [17] open ret_gen [18] lend slot mismatches [19] redo [20] epoch [21] commit calls
int formhp_rl_commit_stats(void* c, uint64_t* out, int n);
// formhp_rl_host_fn (HOST op, the first op of a RUN round): args = the commit handle
int formhp_rl_host_commit(void* args, uint64_t user, uint64_t round);
// formhp_rl_native_fn (NATIVE op behind the gate): the snapshot H2D onto the device tables + the GL-1 stream waits
int formhp_rl_native_commit_apply(void* args, uint64_t user, uint64_t round, void* stream);

// ---- formhp-handbacknopause-1108: the ROUND-HEAD POST (the hand-back's commit + land without a round-boundary pause) ---------------------------------------
// A NATIVE op behind the steady gate of every RUN round. Python (the scheduler thread, beside the running decode) prepares a post COMPLETELY -- up to
// FORMHP_RL_POST_ITEMS items, each an H2D of a pinned host block onto a device block and/or a cudaGraphExec_t launched behind it (the captured tier-map
// scatter of apply_cells, the readers' bound) -- then stores ``seq`` (release). The first round head the engine passes afterwards issues the items on the
// engine's stream (stream-ordered between the previous round's ops and this round's: the same place a pause gives the boundary work), records ``event``
// behind them and stores ``done = seq`` (release). Nothing waits on the host; a round without a post pays two loads. Python learns of it at its next
// iteration (``done``) and of the card's completion by ``event`` -- only then the host mirrors follow and the hand-back's books close.
// Where no engine op of the RUN can run (a pause: the engine waits at its pause op, which comes first; after the RUN's end) Python issues a pending post
// itself (formhp_rl_post_apply, the same code): every later map edit of the scheduler thread is then behind it on the stream.
#define FORMHP_RL_POST_ITEMS 8
typedef struct FormhpRlPostItem {
    uint64_t dst;    // device address of the H2D (0 = no copy)
    uint64_t src;    // pinned host address
    uint64_t bytes;
    uint64_t graph;  // cudaGraphExec_t launched behind the copy (0 = none)
} FormhpRlPostItem;
typedef struct FormhpRlPost {
    uint64_t seq;       // Python: release store once the items / n / event are complete; monotone
    uint64_t done;      // = seq once issued (the engine: release; Python only while no engine op of the RUN can run)
    uint64_t round;     // the engine round at whose head the last post was issued + 1 (0 = issued by Python)
    uint64_t ops;       // const FormhpRlOps* (the driver table)
    uint64_t stream;    // the engine's stream (formhp_rl_post_apply)
    uint64_t event;     // recorded behind the items (0 = none)
    uint64_t n;         // items <= FORMHP_RL_POST_ITEMS
    uint64_t posts;     // counts (written by the issuer)
    uint64_t by_python;
    uint64_t errors;
    int64_t last_rc;
    uint64_t ns_max;
    uint64_t ns_sum;
    // formhp-round-stamp-1111 step 2 + review B1: the round-head stamp. Format of this word: at_round = R | (strict << 63) -- the low 63 bits
    // are the round in ENGINE units, bit 63 asks for the STRICT rule. 0 = no stamp (issue at the next head -- today's way). Earlier heads
    // always leave the post pending (deferred += 1). At the head R it is given out. Past the head: late += 1 either way; a STRICT post stays
    // pending for the Python fallback (post_late / formhp_rl_post_apply at a pause or the RUN end), an UNSTRICT one is given out anyway -- a
    // missed head must never strand a plain post. Step 3 couples posts to peer records and passes strict = true; everything today is unstRICT.
    uint64_t at_round;
    uint64_t late;
    uint64_t deferred;
    FormhpRlPostItem item[FORMHP_RL_POST_ITEMS];
    // formhp-nohalt-1120: the HELD post -- a table flip that is coupled to
    // a stamped peer record goes out at the head of round R WITHOUT a pause of the RUN. Two more bits of at_round (the round is its low 61 bits):
    //   bit 62 HELD: Python published the post but its peer record is not out yet. Heads before R defer as ever; AT the head R the engine WAITS (spin,
    //                bounded by hold_limit_ns, then -1019: a named ERROR end of the RUN) until Python clears the bit (release) -- the record is then
    //                at every peer before round R's first request is issued, so host and peers flip on the same round whatever the scheduler thread did
    //                in between. Released long before the head (the normal case: two rounds of margin) the engine never waits.
    //   bit 61 VOID: Python withdrew the post (the record could not go out / the head was too close): the engine drops it at its next look (done = seq,
    //                nothing issued, voided += 1), also when it waits at the head.
    // head = the last round head the engine looked at (round + 1), stored seq-cst BEFORE its seq load; formhp_rl_post_publish stores seq seq-cst and
    // reads head behind it: either Python sees the head it is too late for (and voids), or the engine sees the post at that head (and waits).
    // These words sit BEHIND item[]: every older offset of the ABI list stands, sizeof (word 0) names an old library.
    uint64_t head;
    uint64_t holds;          // heads the engine waited at (hold_ns > 0 counted)
    uint64_t hold_ns;        // summed wait
    uint64_t hold_ns_max;
    uint64_t hold_limit_ns;  // 0 = FORMHP_RL_POST_HOLD_NS
    uint64_t voided;
} FormhpRlPost;
#define FORMHP_RL_POST_STRICT ((uint64_t) 1 << 63)
#define FORMHP_RL_POST_HELD ((uint64_t) 1 << 62)
#define FORMHP_RL_POST_VOID ((uint64_t) 1 << 61)
#define FORMHP_RL_POST_ROUND_MASK (((uint64_t) 1 << 61) - 1)
#define FORMHP_RL_POST_HOLD_NS ((uint64_t) 5000000000ull)
// Python (the scheduler thread, beside the RUN): publish the post whose items / n / at_round are complete -- seq stored seq-cst, then the engine's head
// word read. Returns the head (round + 1) the engine last looked at; a value >= the post's round means the engine may be past it: void the post.
uint64_t formhp_rl_post_publish(void* args, uint64_t seq);
// formhp_rl_native_fn: args = FormhpRlPost*; 0 or the driver error of an item (a named ERROR end of the RUN, never a silent drop)
int formhp_rl_native_post(void* args, uint64_t user, uint64_t round, void* stream);
// Python, no engine op of a RUN can run: issue a pending post on post->stream. 1 = issued, 0 = nothing pending, < 0 / driver code = error
int formhp_rl_post_apply(void* args);
// [0] sizeof post [1] sizeof item [2] FORMHP_RL_POST_ITEMS [3] offsetof item [4] offsetof done [5] offsetof ops [6] offsetof event [7] offsetof n
// [8] offsetof item.graph [9] offsetof at_round [10] offsetof late   (formhp-round-stamp-1111 step 2: 11 words; the deferred word rides the sizeof)
int formhp_rl_post_abi(uint64_t* out, int n);

// [0] ABI [1] sizeof cfg [2] sizeof ops [3] sizeof op [4] sizeof result [5] sizeof trace [6] offsetof cfg.cpus [7] offsetof op.tag
// [8] MAX_OPS [9] MAX_PROGRAMS [10] MAX_TAGS
int formhp_rl_abi(uint64_t* out, int n);

#ifdef __cplusplus
}
#endif
