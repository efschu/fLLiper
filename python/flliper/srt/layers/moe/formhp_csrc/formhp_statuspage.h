// SPDX-License-Identifier: Apache-2.0
// formhp-statusseite-1109: the LIVE STATUS PAGE of the Form B round engine -- one mmap'd file in the board dir (FLLIPER_FORMHP_SHM_DIR,
// default /dev/shm) that the engine thread fills per round with plain stores, read by the server TUI on the host through
// /proc/<container pid>/root/dev/shm at ~10 Hz. The TUI is live, prefill and decode alternate in < 5 s at high batch, and it
// must not slow anything down. Layout (the single C-side definition; the Python reader formhp_statuspage_reader.py mirrors it and the
// library's formhp_rl_status_abi words are checked against it at load).
//
// Concurrency. ONE writer (the engine thread), any number of readers in other processes. Every round record carries its own sequence
// word (a seqlock per record): 2n+1 while record n is written, 2n+2 once it is complete; the header's `head` (records published) is stored
// after the closing sequence word. Writer: seq odd (relaxed) -> release fence -> data (relaxed atomic stores) -> seq even (release) ->
// head (release). Reader: seq (acquire) == 2n+2 -> data -> (acquire fence) -> seq again == 2n+2. No lock, no syscall, no allocation, no
// Python on the writer's side; a reader never blocks the writer (the writer never looks at the reader).
//
// Fremdprojekte: the seqlock as in H.-J. Boehm, "Can Seqlocks Get Along with Programming Language Memory Models?" (MSPC 2012, fig. 6:
// relaxed data atomics between a release fence and a release store) and Erik Rigtorp's Seqlock (github.com/rigtorp/Seqlock, MIT) -- the
// pattern, no code copied; the Linux kernel's seqcount (include/linux/seqlock.h, GPL-2.0) has the same odd/even protocol. In-house:
// formhp_detach.DetachBoard (a fixed-slot page of aligned u64 words, magic first), formhp_rtsplit (tag word last), HostSwapStore.row_seq
// (a per-row seqlock).
// C++ only (formhp_round_loop.cpp includes it; the layout itself is plain bytes).
#pragma once

#include <stddef.h>
#include <stdint.h>

#define FHPSP_MAGIC 0x5054415453504846ull  // "FHPSTATP" little-endian
#define FHPSP_VERSION 2u  // tuisignal-1109 S2: v2 = record word 15 carries the composition generation in its upper 32 bits + the seat blocks @320/@640 (v1 pages: both 0)
#define FHPSP_HDR 4096u
#define FHPSP_REC 128u
#define FHPSP_RING 256u
#define FHPSP_TOTAL (FHPSP_HDR + FHPSP_REC * FHPSP_RING)

// header byte offsets
#define FHPSP_OFF_MAGIC 0u
#define FHPSP_OFF_VERSION 8u      // u32
#define FHPSP_OFF_HDR_BYTES 12u   // u32
#define FHPSP_OFF_TOTAL 16u       // u64
#define FHPSP_OFF_REC_BYTES 24u   // u32
#define FHPSP_OFF_RING_N 28u      // u32
#define FHPSP_OFF_PID 32u         // u32
#define FHPSP_OFF_RANK 36u        // i32
#define FHPSP_OFF_CREATED 40u     // u64 CLOCK_MONOTONIC
#define FHPSP_OFF_CREATED_RT 48u  // u64 CLOCK_REALTIME
#define FHPSP_OFF_FLAGS 56u       // u64: bit0 writer attached, bit1 closed
#define FHPSP_OFF_HEAD 64u        // u64: records published
#define FHPSP_OFF_TID 72u         // u64
#define FHPSP_OFF_ATTACH_NS 80u   // u64
#define FHPSP_OFF_ENGINE 128u     // the engine block (own seqlock), 128 bytes
#define FHPSP_OFF_PREFILL 256u    // the prefill block (reserved; pseq @256 .. t_end_ns @288, ends below 296)
// tuisignal-1109 S2 (Sitzblock, Zeile -> Anfrage): TWO slots of FHPSP_SEAT_BYTES in the header's reserved area, written ONLY by Python at a
// composition event (RUN start / join / leave switch; never per round), each with its own seqlock word. Python alternates the slots, so the
// composition a switch has composed AHEAD of the engine (rounds of the old generation go on until the switch round) stays readable.
//   slot k at FHPSP_OFF_SEATS + k * FHPSP_SEAT_STRIDE:  @0 cseq u64 (odd = being written) . @8 gen u64 . @16 t_ns u64 (CLOCK_MONOTONIC) .
//   @24 rows u32 (true row count) . @28 reserved u32 . @32 + 32 r, r = 0..7: rid64 u64 (int(rid[:16], 16); 0 = no hex rid) . prompt u32 . out0 u32 .
//   limit u32 (max_new_tokens, 0 = default) . cached u32 . reserved u64
// The C++ engine never reads or writes these blocks (the layout is documented here as the single definition; the reader mirrors it).
#define FHPSP_OFF_SEATS 320u
#define FHPSP_SEAT_STRIDE 320u
#define FHPSP_SEAT_SLOTS 2u
#define FHPSP_SEAT_ROWS 8u
#define FHPSP_SEAT_ENTRY 32u
#define FHPSP_SEAT_HDR 32u
#define FHPSP_SEAT_BYTES (FHPSP_SEAT_HDR + FHPSP_SEAT_ROWS * FHPSP_SEAT_ENTRY)

// engine block words (u64 index from FHPSP_OFF_ENGINE)
#define FHPSP_E_SEQ 0       // seqlock
#define FHPSP_E_STATE 1     // u32 state | i32 program << 32
#define FHPSP_E_SINCE 2
#define FHPSP_E_FIRST 3
#define FHPSP_E_RUNS 4
#define FHPSP_E_END 5       // u32 end_status | u32 end_why << 32
#define FHPSP_E_END_ROUND 6
#define FHPSP_E_END_ROUNDS 7
#define FHPSP_E_END_T 8
#define FHPSP_E_WHY_ROW 9
#define FHPSP_E_WHY_VALUE 10
#define FHPSP_E_ERROR 11    // i32 error_code | i32 error_op << 32
#define FHPSP_E_WORDS 12

#define FHPSP_STATE_IDLE 0u
#define FHPSP_STATE_RUN 1u
#define FHPSP_STATE_COMMAND 2u
#define FHPSP_STATE_CLOSED 3u

#define FHPSP_FLAG_ATTACHED 1ull
#define FHPSP_FLAG_CLOSED 2ull

// record words (u64 index; word 0 = seq)
#define FHPSP_R_SEQ 0
#define FHPSP_R_ROUND 1
#define FHPSP_R_T_BEGIN 2
#define FHPSP_R_WALL 3
#define FHPSP_R_SPIN 4
#define FHPSP_R_HOST 5
#define FHPSP_R_PROG_OPS 6     // i32 program | i32 ops << 32
#define FHPSP_R_PHASE_BS 7     // u16 phase | u16 status << 16 | u32 bs << 32
#define FHPSP_R_ACC_ROUND 8
#define FHPSP_R_ACC 9          // u8[8]
#define FHPSP_R_ACC_SUM 10     // u32 acc_sum | u32 acc_rows << 32
#define FHPSP_R_ROWS 11        // u32 live_mask | u32 retired << 32
#define FHPSP_R_SLOW_NS 12
#define FHPSP_R_SLOW_OP 13     // i32 slow_op | i32 slow_kind << 32
#define FHPSP_R_PF_WHY 14      // u32 prefill_tokens | u32 why << 32
#define FHPSP_R_LAG 15         // u32 lag | u32 gen << 32 (tuisignal-1109 S2: the low 32 bits of the steady gate's composition generation; 0 = COMMAND round)
#define FHPSP_R_WORDS 16

#define FHPSP_PHASE_DECODE_RUN 1u
#define FHPSP_PHASE_DECODE_CMD 2u
#define FHPSP_PHASE_OTHER_CMD 3u
#define FHPSP_PHASE_PREFILL 4u

#define FHPSP_ST_OK 0u
#define FHPSP_ST_DECLINED 1u
#define FHPSP_ST_ERROR 2u

// TESTS ONLY (0 in production; the engine passes the literal 0, folded away after inlining): bit 0 = PUBLISH FIRST (the closing sequence word
// and head before the data -- a reader at head sees a half record), bit 1 = NO ODD MARK (the sequence word keeps the old record's even value
// while the data is overwritten -- a reader of an old record sees half of the new one). `pause` spins between two data stores (the race
// window of the test writer).
#define FHPSP_MUT_PUBLISH_FIRST 1
#define FHPSP_MUT_NO_ODD 2

static_assert(FHPSP_R_WORDS * 8 == FHPSP_REC, "a record is 16 u64 words");
static_assert(FHPSP_OFF_ENGINE + FHPSP_E_WORDS * 8 <= FHPSP_OFF_PREFILL, "the engine block fits below the prefill block");
static_assert(FHPSP_OFF_PREFILL + 64 <= FHPSP_OFF_SEATS, "the prefill block (reserved, <= 64 B) ends below the seat blocks");
static_assert(FHPSP_SEAT_BYTES <= FHPSP_SEAT_STRIDE, "a seat block fits its slot");
static_assert(FHPSP_OFF_SEATS + FHPSP_SEAT_SLOTS * FHPSP_SEAT_STRIDE <= FHPSP_HDR, "the seat blocks fit the header");

static inline uint64_t* fhpsp_word(uint8_t* base, uint32_t off) { return (uint64_t*) (void*) (base + off); }

static inline void fhpsp_pause(uint32_t spins)
{
    for (uint32_t i = 0; i < spins; ++i) {
#if defined(__x86_64__) || defined(__i386__)
        __builtin_ia32_pause();
#else
        __atomic_signal_fence(__ATOMIC_SEQ_CST);
#endif
    }
}

// Record n (the n-th since the page was created) into slot n % RING, then head = n + 1. v[0..14] = words 1..15.
static inline void fhpsp_put(uint8_t* base, uint64_t n, const uint64_t* v, int mutant, uint32_t pause)
{
    uint64_t* rec = fhpsp_word(base, (uint32_t) (FHPSP_HDR + (n % FHPSP_RING) * FHPSP_REC));
    uint64_t* head = fhpsp_word(base, FHPSP_OFF_HEAD);
    const uint64_t s_odd = 2 * n + 1, s_even = 2 * n + 2;
    if (mutant & FHPSP_MUT_PUBLISH_FIRST) {
        __atomic_store_n(&rec[FHPSP_R_SEQ], s_even, __ATOMIC_RELEASE);
        __atomic_store_n(head, n + 1, __ATOMIC_RELEASE);
    } else if (!(mutant & FHPSP_MUT_NO_ODD)) {
        __atomic_store_n(&rec[FHPSP_R_SEQ], s_odd, __ATOMIC_RELAXED);
        __atomic_thread_fence(__ATOMIC_RELEASE);
    }
    for (int i = 1; i < FHPSP_R_WORDS; ++i) {
        __atomic_store_n(&rec[i], v[i - 1], __ATOMIC_RELAXED);
        if (pause) fhpsp_pause(pause);
    }
    if (!(mutant & FHPSP_MUT_PUBLISH_FIRST)) {
        __atomic_store_n(&rec[FHPSP_R_SEQ], s_even, __ATOMIC_RELEASE);
        __atomic_store_n(head, n + 1, __ATOMIC_RELEASE);
    }
}

// The engine block (k-th write since attach, k >= 0; its seq word continues from `seq0`, the even value found at attach).
static inline void fhpsp_put_engine(uint8_t* base, uint64_t seq_even_before, const uint64_t* v)
{
    uint64_t* e = fhpsp_word(base, FHPSP_OFF_ENGINE);
    __atomic_store_n(&e[FHPSP_E_SEQ], seq_even_before + 1, __ATOMIC_RELAXED);
    __atomic_thread_fence(__ATOMIC_RELEASE);
    for (int i = 1; i < FHPSP_E_WORDS; ++i) __atomic_store_n(&e[i], v[i - 1], __ATOMIC_RELAXED);
    __atomic_store_n(&e[FHPSP_E_SEQ], seq_even_before + 2, __ATOMIC_RELEASE);
}

// 0 = a page this build can write (magic, version, sizes), else a negative code naming the first mismatch
static inline int fhpsp_check(const uint8_t* base, uint64_t bytes)
{
    if (base == nullptr) return -1;
    if (bytes < FHPSP_TOTAL) return -2;
    if (__atomic_load_n((const uint64_t*) (const void*) (base + FHPSP_OFF_MAGIC), __ATOMIC_ACQUIRE) != FHPSP_MAGIC) return -3;
    if (*(const uint32_t*) (const void*) (base + FHPSP_OFF_VERSION) != FHPSP_VERSION) return -4;
    if (*(const uint32_t*) (const void*) (base + FHPSP_OFF_HDR_BYTES) != FHPSP_HDR) return -5;
    if (*(const uint32_t*) (const void*) (base + FHPSP_OFF_REC_BYTES) != FHPSP_REC) return -6;
    if (*(const uint32_t*) (const void*) (base + FHPSP_OFF_RING_N) != FHPSP_RING) return -7;
    if (*(const uint64_t*) (const void*) (base + FHPSP_OFF_TOTAL) != FHPSP_TOTAL) return -8;
    return 0;
}
