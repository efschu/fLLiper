// SPDX-License-Identifier: Apache-2.0
// formhp-cppswap-1027: the Form B swap engine's C ABI -- the copies of an expert swap (staging gathers, slot -> mailbox row DMAs,
// row -> slot landings, the exact-scale NaN rule, the pad zeroing) executed by C++ threads on their own CUDA streams, so no
// Python runs per copy and no GIL is held while a swap moves bytes beside the decode.
//
// Shared by the CUDA build (formhp_swap_engine.cpp compiled by nvcc -x cu) and the CPU build (the same source, g++
// -DFORMHP_SWAP_CPU: host memcpy on the same threads -- CPU ranks and the CPU tests). The Python side (layers/moe/
// formhp_swap_engine.py) mirrors FormhpSwapOp with ctypes and checks it through formhp_swap_abi.
//
// One JOB = one plan (an array of ops) handed over ONCE (formhp_swap_submit). The engine records an event on the caller's stream at
// submit (the plan's sources were produced there), a lane thread waits for it on its own non-blocking stream, issues every op and
// records the job's done event. Completion is ASKED, never spun on: formhp_swap_query (cudaEventQuery, the round boundary),
// formhp_swap_wait (cudaEventSynchronize on a blocking-sync event: the thread sleeps), formhp_swap_stream_after (a consumer stream
// waits for the job on the GPU, no host wait beyond the issue).
#ifndef FORMHP_SWAP_ENGINE_H
#define FORMHP_SWAP_ENGINE_H

#include <stddef.h>
#include <stdint.h>

#define FORMHP_SWAP_ABI_VERSION 5u  // formhp-coldstart-1029 stage 2b: the MOVES form (formhp_swap_submit_moves), SMALL / STORE_U32, timed jobs,
                                    // link order; 4: FORMHP_SWAP_COPY_SM; 3: FORMHP_SWAP_F_AFTER

// op kinds
#define FORMHP_SWAP_COPY 0       // `height` rows of `width` bytes: src + r*spitch -> dst + r*dpitch (height 1 = one flat copy)
#define FORMHP_SWAP_MERGE_F32 1  // one fp32 word: dst = src when src is finite, else dst keeps its value (the exact-scale NaN rule); never
                                 // reads dst. CUDA build: a kernel loads src and stores dst -- device memory of the engine's card OR a
                                 // peer's BAR1 mapping on either side (stage 2b: the sidecar of a 5090 -> 3080 move is ONE conditional
                                 // posted store, no read of the 3080's word; 3080 -> 5090 is one load over BAR1). Consecutive MERGE_F32 /
                                 // SMALL ops are ONE launch (see SMALL)
#define FORMHP_SWAP_ZERO_HOST 2  // `height` rows of `width` zero bytes at dst + r*dpitch, host memory (memset on the lane thread)
#define FORMHP_SWAP_ZERO_DEV 3   // the same in device memory (cudaMemset2DAsync on the lane stream)
// formhp-coldstart-1029: ONE flat copy (height 1) like COPY, executed by an SM kernel instead of a copy-engine call: every consecutive COPY_SM
// op of a plan goes into ONE launch (descriptor table in the kernel parameters, 64 KiB per block, 16-byte write-through stores). Why: a 5090 ->
// 3080 expert move was ~270 cudaMemcpyAsync calls per job (one per field run) at 3.7 GB/s median per seat against ~28.8 GB/s for the link
// (T4's D2D inventory, formb187b); the exchange kernels already write BAR1 with SM stores. An op whose dst / src / width is not a multiple
// of 16 B (or is under 4 KiB) is issued as COPY by the engine itself -- the caller need not filter. CUDA build only for the kernel; the CPU
// build copies on the lane thread.
#define FORMHP_SWAP_COPY_SM 4
// formhp-coldstart-1029 stage 2b: ONE flat copy of at most FORMHP_SWAP_SMALL_MAX bytes by the small-op kernel, any alignment (16-B / 4-B /
// byte path chosen per op). Every consecutive run of SMALL and MERGE_F32 ops is ONE launch, one block per op, the ops of a launch run
// CONCURRENTLY: the caller guarantees they are independent (no op writes bytes another op of the run reads or writes). Why: a copy-engine
// call costs 4.7-10 us even for 64 B (D2D bench 29.10. 13:32, ce_write_posted 64 B), an expert move carries ~4 such words (gs13, gs2, two
// exact sidecars) -- one launch for all of them instead of a serial copy-engine queue.
#define FORMHP_SWAP_SMALL 5
#define FORMHP_SWAP_SMALL_MAX 65536
// formhp-coldstart-1029 stage 2b: store the low 32 bits of `src` (an immediate, not an address) at dst (4-byte aligned, width 4, height 1)
// with RELEASE semantics at system scope (st.release.sys), AFTER every op before it in the plan (it starts its own launch; consecutive
// STORE_U32 ops share one). The in-place swap's landed words (contract below). CPU build: an atomic release store.
#define FORMHP_SWAP_STORE_U32 6

// ---- contract for the C++ round loop (U4) and the in-place swap's landed flags (formhp-coldstart-1029) -------------------------------
// A swap that lands IN PLACE (Basalt generate.cpp:6169 xq_advance, verify.cpp:955 landed words) is a plan of this ABI, nothing more:
//   ops = [ COPY / COPY_SM  eviction copy-outs ..., COPY / COPY_SM  incoming expert -> its slot ..., then per layer ONE 4-byte COPY
//          word_src -> landed_word[layer] ]
//   stage 2b (ABI 5): the producer is formhp_swap_submit_moves with `flags` = (landed_word[layer], round) pairs -- the engine appends them
//   as STORE_U32 ops after the payload (and after the fence for a BAR1 destination); no pinned word needed. The 4-byte COPY form stays valid.
//   * every op of a job runs on the lane's ONE stream in plan order; a COPY_SM kernel launch completes before the next copy-engine op starts,
//     so the 4-byte flag copy can never be observed before the payload it announces (stream order; for a BAR1 destination the job ends with the
//     4-byte read-back fence op, as DirectLanes.write_runs does, so the posted payload writes are also at the far end);
//   * word_src is a pinned host word the caller wrote BEFORE formhp_swap_submit (the round number); landed_word[layer] is a uint32 in device
//     memory the verify graph's expert kernels spin on (acquire load) until it reaches the round they need -- the consumer side is the caller's
//     (stage 2b: formhp_swap_landed_wait_launch below is that consumer as one kernel launch, capturable into a graph, with a deadline);
//   * the submit's F_STREAM + F_AFTER fold orders the caller's stream behind the job (no host wait), formhp_swap_query / _spin / _wait are the
//     completion questions, formhp_swap_stats counts jobs / ops / bytes / issue_ns (ns of C++ issue time, no Python).
// Nothing in this header knows about experts, layers or tiers: addresses, widths, order -- the caller's arithmetic. A C++ round loop links this
// header and calls formhp_swap_submit from its own thread (FORMHP_SWAP_F_INLINE issues on the calling thread), no ctypes.

// return codes (negative; query/wait/stream_after return 1 = done / issued, 0 = pending / timeout)
#define FORMHP_SWAP_EARG (-1001)      // null pointer, unknown kind, width <= 0, height < 1, pitch < width, n < 0
#define FORMHP_SWAP_ETICKET (-1002)   // unknown (or released) ticket
#define FORMHP_SWAP_ECUDA (-1003)     // a CUDA call failed (formhp_swap_error names it)
#define FORMHP_SWAP_EBROKEN (-1004)   // the engine is broken for good: a STICKY CUDA error (the context is poisoned: illegal
                                      // address, launch failure, ...) or a setup error -- the caller runs its Python path.
                                      // formhp-pkgh-1028: a single job's non-sticky failure (a bad pointer / pitch, a failed
                                      // event from the pool) fails THAT job only (ECUDA) and is counted (stats[8]); the engine
                                      // stays open and the Python side retries it after a bounded pause.
#define FORMHP_SWAP_ENOCUDA (-1005)   // ZERO_DEV / a stream / the landed-wait kernel in the CPU build
#define FORMHP_SWAP_ENOTBEGUN (-1006) // v100-direkt-qwen-1228: a tied job (below) that has issued nothing and never will: called back, or what it waited for
                                      // did not come. No fault of the engine's: it is not counted as one

typedef struct FormhpSwapOp {
    uint64_t dst;
    uint64_t src;     // unused by the ZERO kinds
    int64_t width;    // bytes per row (MERGE_F32: 4)
    int64_t height;   // rows (>= 1)
    int64_t dpitch;   // dst row pitch in bytes (>= width when height > 1)
    int64_t spitch;   // src row pitch in bytes (>= width when height > 1)
    int32_t kind;
    int32_t pad_;
} FormhpSwapOp;

#ifdef __cplusplus
extern "C" {
#endif

// [version, sizeof(FormhpSwapOp), offsetof(kind), 1 = CUDA build / 0 = CPU build, max lanes] -> returns 5
int formhp_swap_abi(uint64_t* out, int n);
// an engine on CUDA device `device` (CPU build: any value) with `lanes` threads + non-blocking streams, created NOW on the calling
// thread (they inherit its affinity and nice); null + err on failure
void* formhp_swap_open(int device, int lanes, char* err, int errlen);
// the engine's own check: H2D, D2D (2-D), MERGE_F32 (finite + NaN), ZERO, D2H through the job path, compared byte for byte. 1 = ok
int formhp_swap_selftest(void* eng, char* err, int errlen);
// hand over one plan -> ticket. flags: FORMHP_SWAP_F_STREAM = record the caller stream `caller_stream` (cudaStream_t, 0 = legacy
// default) first; FORMHP_SWAP_F_INLINE = issue the plan on the CALLING thread (the engine's inline stream; the GIL is released by the
// ctypes call) -- for a caller on the critical path (the host's scheduler thread at its commit) that needs the job issued at once
// and must not wait for a lane thread to be scheduled
#define FORMHP_SWAP_F_STREAM 1
#define FORMHP_SWAP_F_INLINE 2
// formhp-engstage2-1028: FORMHP_SWAP_F_AFTER (with F_STREAM) = once the job is issued, the caller stream waits for its completion
// (= formhp_swap_stream_after) and on success the ticket is released (= formhp_swap_release): ONE call per non-blocking job instead
// of three. On a failure after the hand-over *ticket names the job (error text via formhp_swap_error, then formhp_swap_release by the
// caller) and the stream_after code is returned; before the hand-over *ticket is left as passed (0)
#define FORMHP_SWAP_F_AFTER 4
// deepseek-v41-1227: FORMHP_SWAP_F_STAGED = the sources of this plan (flat COPY ops only, never F_INLINE) are host memory this process did not register. The driver takes such a copy through a buffer of its
// own WHILE THE CALL LASTS: the calling thread stood 25 to 35 ms a window for a V100's eight experts, and nothing of another stream got in between them. The lane copies the bytes into the engine's
// page-locked ring instead (formhp_swap_ring), a piece at a time, while the card fetches the pieces before; where the card is behind, the lane sleeps. "Issued" then means: every source byte has been read.
// The job is timed (formhp_swap_job_info: device_ns; runs = pieces)
#define FORMHP_SWAP_F_STAGED 8
// the ring of the staged plans: `slots` (>= 2) pieces of `slot_bytes` at `base`, page-locked memory the caller keeps for the engine's life. 1 = the engine has one now (a second call changes nothing), < 0 error
int formhp_swap_ring(void* eng, uint64_t base, int64_t slot_bytes, int slots, char* err, int errlen);
// deepseek-v41-1227: FORMHP_SWAP_F_GATE (with F_STAGED) = this plan goes out in pieces of about formhp_swap_gate's bytes over two streams in turn, every turn behind the event of the one before: the way
// ``event`` of formhp_copy_gate, for the copies a lane issues. A card's copy engine takes what stands in its queue in order, and a partner card's answer needs it three times one after the other (header, flag,
// fence): each stood behind the up to 16 MiB of the ring that were queued, and the lane had filled them up again by the next -- 20 to 23 ms for the first answer of a layer on a V100, 0.3 where nothing was
// loading (DeepSeek-V4.1, start 42). At a seam the job's next piece is not in the queue yet: a copy of another stream goes first, behind one piece at most. The bytes, their places, the ring's rule (a piece of
// it is written again behind the copy that read it) and what waits for the job are the ones of the ungated plan
#define FORMHP_SWAP_F_GATE 16
// the bytes of a piece (>= 4096; 0 = every plan in one go), asked as a plan is issued: any time, from any thread. 1 = taken, < 0 error
int formhp_swap_gate(void* eng, int64_t piece_bytes);
int formhp_swap_submit(void* eng, const FormhpSwapOp* ops, int64_t n, uint64_t caller_stream, int flags, int64_t* ticket);
// 1 done, 0 pending, < 0 error -- never blocks
int formhp_swap_query(void* eng, int64_t ticket);
// block (no spin: condition variable, then cudaEventSynchronize on a blocking-sync event) until the job is done. 1 done, 0 = the
// job was not even issued within `timeout_ns` (<= 0: no limit), < 0 error
int formhp_swap_wait(void* eng, int64_t ticket, int64_t timeout_ns);
// formhp-hybwait-1028: = formhp_swap_wait with a SPIN phase first -- once the job is issued, cudaEventQuery + pause (never
// sched_yield) for at most `spin_ns`, then cudaEventSynchronize on the blocking-sync event (the thread parks) exactly as before.
// spin_ns <= 0 = formhp_swap_wait. out (may be null): out[0] = 1 the job was seen done inside the spin (0 = parked or CPU build),
// out[1] = ns from the call to done. Same return codes.
int formhp_swap_wait_spin(void* eng, int64_t ticket, int64_t timeout_ns, int64_t spin_ns, int64_t* out);
// formhp-hybwait-1028 review #1: the SPIN half alone -- never blocks (no condition variable, no synchronize): polls the job
// (issued? done event via cudaEventQuery + pause) for at most `spin_ns`. 1 = done inside the spin; 0 = not done / not issued /
// failed / a CUDA error (the caller then calls formhp_swap_wait, which parks and handles every failure as before); < 0 = EARG /
// ETICKET. out (may be null): out[0] = polls, out[1] = ns spent. CPU build: 1 as soon as the job is issued.
int formhp_swap_spin(void* eng, int64_t ticket, int64_t spin_ns, int64_t* out);
// block until the job is ISSUED (microseconds), then make `stream` wait for it on the GPU (cudaStreamWaitEvent). 1 ok, < 0 error.
// CPU build: = formhp_swap_wait (the host copies are done when issued)
// formhp-pkgh-1028: a FAILED job (ECUDA) is still ordered: wait / stream_after first wait for (make `stream` wait for) the
// failed job's done event, recorded after its partial copies -- or the lane drained its stream when that record failed -- so
// the caller may re-run the whole call on its Python path without a copy of the failed job landing after it.
int formhp_swap_stream_after(void* eng, int64_t ticket, uint64_t stream);
// forget the ticket (its events go back to the pool once the lane is done with the job)
int formhp_swap_release(void* eng, int64_t ticket);
// the job's error text (empty when none); returns its length
int formhp_swap_error(void* eng, int64_t ticket, char* buf, int len);
// [jobs, ops, bytes, issue_ns, failures, lanes, broken, inline jobs(, job failures that did not break the engine(, gated jobs, their seams))] -> 8, 9 or 11
int formhp_swap_stats(void* eng, int64_t* out, int n);
// ---- stage 2b (formhp-coldstart-1029): a swap handed over as MOVES -- the engine builds the copies ------------------------------------
// Measured (D2D bench 29.10. 13:32, BAR1, Gen4 x16, physics 28.8 GB/s): one expert (2.64 MiB) 5090 -> 3080 by the copy engine, posted, 99 us
// (27.9 GB/s); by SM stores 118 us (23.5 GB/s); 3080 -> 5090 read by the 5090 104 us (26.7 GB/s). The production swap moved 3.7 GB/s per seat
// (formb187b): ~270 single ops per job built in Python, the sidecars copy-merge-copy over a temp with a non-posted read. Here the caller
// hands over a FIELD TABLE (per group = layer and field: both bases, bytes per slot, slot strides, slot counts) and the MOVES (group, src slot,
// dst slot); the engine:
//   1. one piece per (move, field); range check (EARG names the first bad move); a destination named twice -> EARG (the caller's Python
//      path keeps its sequential rule);
//   2. sorts the COPY pieces by destination and merges every piece whose src AND dst continue the previous one (consecutive slots, and
//      adjacent fields) -- the fewest, largest runs;
//   3. runs >= ce_min bytes: ONE copy-engine call each (cudaMemcpyAsync, posted writes into a BAR1 destination) or, large_sm = 1, the COPY_SM
//      descriptor kernel (A/B; the bench says it loses at expert size); smaller runs and the F32_FINITE words: SMALL / MERGE_F32 = ONE launch;
//   4. the read-back fence (fence_src -> fence_dst, 4 B, a non-posted read on the BAR1 path: the posted writes have landed) ONCE per job;
//   5. the landed words (`flags`) as STORE_U32 after everything. CONTRACT (Q1 SOLL-2): the engine cannot see whether a destination is a
//      peer's BAR1 mapping -- a set whose payload goes to BAR1 MUST carry the fence when it carries landed words (posted writes are only
//      ordered before the word by the non-posted read-back); a local / read-only payload needs none. CONTRACT (Q1 MUSS-2c): a job that
//      fails AFTER its store launch (a late event record) counts as ANNOUNCED -- the caller's fallback may only rewrite the same bytes;
//   refused with EARG besides: an F32 field whose bases / strides are not 4-byte aligned, a source overlapping a destination of the set;
//   6. the job is TIMED (two timing events around the copies, after the caller-stream and link waits): formhp_swap_job_info = device time;
//   7. `link` (1..7): the jobs of one link run one after the other ON THE GPU (each waits for the previous job of that link) -- two seats'
//      jobs never split the 5090's one x16 link between them, each runs at the link's rate, no host wait.
#define FORMHP_SWAP_FIELD_COPY 0        // `per` bytes per slot
#define FORMHP_SWAP_FIELD_F32_FINITE 1  // per == 4: dst <- src where src is a finite fp32 (MERGE_F32 rule), never a read of dst
#define FORMHP_SWAP_MAX_LINKS 8
typedef struct FormhpSwapField {
    uint64_t src_base;   // slot 0 of this field on the source side
    uint64_t dst_base;   // slot 0 on the destination side
    int64_t per;         // bytes per slot moved
    int64_t src_stride;  // bytes from slot k to k+1 on the source side (>= per)
    int64_t dst_stride;  // ... on the destination side (>= per)
    int32_t src_slots;   // slots on the source side (moves are range-checked)
    int32_t dst_slots;
    int32_t group;       // the moves of this group (a layer) carry this field
    int32_t mode;        // FORMHP_SWAP_FIELD_*
} FormhpSwapField;       // 56 bytes
typedef struct FormhpSwapMove {
    int32_t group;
    int32_t src_slot;
    int32_t dst_slot;
    int32_t pad_;
} FormhpSwapMove;  // 16 bytes
typedef struct FormhpSwapFlag {
    uint64_t dst;    // a uint32 word (4-byte aligned)
    uint32_t value;  // stored with release semantics after the payload
    uint32_t pad_;
} FormhpSwapFlag;  // 16 bytes
typedef struct FormhpSwapMoveSet {
    const FormhpSwapField* fields;
    int64_t n_fields;
    const FormhpSwapMove* moves;
    int64_t n_moves;
    const FormhpSwapFlag* flags;
    int64_t n_flags;
    uint64_t fence_dst;  // 0 = no fence
    uint64_t fence_src;
    int64_t ce_min;      // runs >= ce_min bytes go to the copy engine (or COPY_SM); smaller -> SMALL (one launch); <= 0 = everything CE
    int32_t large_sm;    // 1 = the large runs by the COPY_SM kernel instead of the copy engine
    int32_t link;        // 0 = no link order; 1..FORMHP_SWAP_MAX_LINKS-1 = one after the other on the GPU with that link's jobs
} FormhpSwapMoveSet;     // 80 bytes
// -> ticket (the plain job path afterwards: query / wait / spin / stream_after / release). EARG: a malformed set / a move out of range /
// a destination named twice (formhp_swap_error(eng, 0, ...) names it); flags as formhp_swap_submit (F_AFTER releases the ticket: no info)
int formhp_swap_submit_moves(void* eng, const FormhpSwapMoveSet* set, uint64_t caller_stream, int flags, int64_t* ticket);
// ---- v100-direkt-qwen-1228: a moves job TIED to what another card does ----------------------------------------------------------------
// An expert between the 5090 and a V100 takes two parts, the 5090's copies and the V100's command (formhp_card_station). The host's thread had to see
// the first one's end before it ordered the second, and it looks once a round: two rounds an expert (Qwen, 28.12.2026: 1.35 rounds an exchange with a
// V100 where the way over the RAM takes 0.8). Here both are ordered at once. A LINE is one of the lane board's answers (formhp_bufswap_lanes, DONE_WORDS), four int64 in memory
// the processes share: [the number of the command it answers, 1 done / 2 failed, when, a word]; the number is written last.
//   `after`: the job goes to its lane once every one of these lines answers its command, whatever it says (a card that failed has written nothing: what the job then copies is nobody's, and the caller
//            reads the same line). Not within `timeout_ns`: the job fails with ENOTBEGUN.
//   `tell`:  (null = nobody) once the job is through this line says 1, once it has failed 2; whoever waits for it begins. The caller keeps the job's copies ordered in front of it (a BAR1
//            destination: `fence`).
// The caller's stream is recorded NOW, as with every job: what a round reads that is launched before this call is not overwritten. A thread of the engine's looks at the lines and at the done events, every 50 us
// at a new job, every 200 us at one older than 5 ms, every 1 ms at one older than 50, and sleeps where there is none; it hands jobs to lanes and writes lines, nothing else. Neither the caller nor a lane waits. F_INLINE and F_AFTER are refused (EARG)
typedef struct FormhpSwapLine {
    uint64_t at;  // address of the line (8-byte aligned)
    int64_t seq;  // the command's number (> 0)
} FormhpSwapLine;  // 16 bytes
int formhp_swap_submit_moves_tied(void* eng, const FormhpSwapMoveSet* set, const FormhpSwapLine* after, int64_t n_after, const FormhpSwapLine* tell, int64_t timeout_ns, uint64_t caller_stream, int flags,
                                  int64_t* ticket);
// what stands for the caller's stream of a job that is ordered behind none (no F_STREAM). The last of the engine's lanes takes these jobs and no other ones: on a lane with others it would stand behind a job that stands
// behind a stream. (An engine with one lane has none to spare.)
#define FORMHP_SWAP_BESIDE 1u
// the lane, from 0, that takes the jobs of a caller stream (the first question gives it one)
int formhp_swap_lane(void* eng, uint64_t caller_stream);
// 1 = the job still waited and does not begin any more (ENOTBEGUN; its own line says 2), 0 = it has begun or is over: formhp_swap_wait tells when. Never blocks
int formhp_swap_call_back(void* eng, int64_t ticket);
// a moves job's numbers: [state (0 queued, 1 issued, 2 failed, 3 never begun), bytes, ops, ce_ops, sm_large_ops, small_ops, small_launches, runs (COPY
// pieces after the per-field slot merge = the Python path's field runs), merged (pieces folded into a neighbour), device_ns (-1: not done
// yet / not timed / CPU build: the issue time), build_ns, fence (0/1), flags] -> the count written (<= 13)
int formhp_swap_job_info(void* eng, int64_t ticket, int64_t* out, int n);
// the consumer of the landed words: ONE launch of a one-thread kernel on `stream` that spins (ld.acquire.sys, %globaltimer) until the uint32
// at `word` reaches `want` (wrap-safe: (int32_t)(v - want) >= 0) or `timeout_ns` passes; on a timeout it stores 1 at `status` (a uint32,
// may be 0 = none) and returns -- the caller's selftest / graph decides. Capturable into a CUDA graph (a plain kernel launch). 1 ok,
// ENOCUDA in the CPU build, ECUDA on a launch error.
int formhp_swap_landed_wait_launch(uint64_t stream, uint64_t word, uint32_t want, int64_t timeout_ns, uint64_t status);
// the producer -> consumer selftest on this engine's card: a consumer kernel on its own stream waits for a landed word, a moves job writes a
// payload and then the word; after the wait the consumer stream copies the payload out -- it must be the payload (never stale), status 0.
// 1 ok, 0 + err; CPU build: the producer half only (memcpy + release store), 1 when it matches.
int formhp_swap_landed_selftest(void* eng, char* err, int errlen);
// TESTS: the next `n` issued jobs fail as a CUDA call would (permanent != 0: as a sticky error, the engine breaks)
int formhp_swap_inject_fail(void* eng, int n, int permanent);
// stop the lanes (pending jobs are issued first), free streams and events
void formhp_swap_close(void* eng);

#ifdef __cplusplus
}
#endif

#endif  // FORMHP_SWAP_ENGINE_H
