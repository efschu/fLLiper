// SPDX-License-Identifier: Apache-2.0
// Form B captured exchange (formhp-v-1025, WP15 "capture of the host window"): the two one-block kernels that replace the
// Python put / flag / spin loop of FormhpExchangeV2 on the HOST card's decode graph, plus their C launchers.
//
//   formhp_xchg_put_kernel       pack [header | h | ids | w] into BOTH peers' request slot, fence, flag = use counter
//   formhp_xchg_wait_add_kernel  spin on both peers' partial-arrival flags (seat order), check the header, total += p0; total += p1
//                                (fixed seat order = the eager collect_chunk's order), then raise the consumed flags
//
// The wire format is exactly formhp_exchange.py's (the eager peers are unchanged): request slot = u32[4] header (seq, chunk,
// n_chunks, rows) | h bf16 [rows, hidden] | ids i32 [rows, topk] | w f32 [rows, topk], contiguous from the slot base (the peers
// unpack with the ACTUAL row count, not the slot stride); partial slot = header | f32 [rows, hidden]. Flags are u32 PER-SLOT USE
// COUNTERS compared in serial arithmetic (half space of 2**32). Decode windows are chunk 0 / slot 0 only (rows <= max_decode_rows).
//
// What the graph cannot bake is the round: seq = (round * layers_per_round + layer) mod 2**32 and use = (counter_base +
// window * max_uses_per_window + 1) mod 2**32 are computed ON THE DEVICE from d_state[FORMHP_DSTATE_ROUND], the door kernels' own
// state word (one round counter for the whole captured window; formhp_round_advance_kernel ends the round). d_state[ABORT] is the
// shared sticky word: a set ABORT makes every kernel of this family (and the door's) drain without touching a window. That is also
// the DRY mode the warm-up forwards use (ABORT preset: the Python code path is identical, no communication happens).
//
// Aborts reuse the door's reason codes (no new protocol number): a peer partial that does not arrive within deadline_ns =
// DEADLINE_DONE with who = PEER0 + seat; a header that contradicts the expected (seq, chunk 0, n_chunks 1, rows) = PROTOCOL with
// who = PEER0 + seat. The rows are then NOT added (a deterministic partial result; the host raises at the round boundary).
//
// Graph capture: <<<1, N>>> launches, no dynamic shared memory, no cooperative launch, no device allocation; the endpoint is a by-value
// kernel parameter (static_assert below), baked at capture; only VRAM words (d_state) vary per replay. One spinning thread, one block,
// own deadline: it cannot demand co-residency (WDSPIN-1023 lesson), and it ends by its own deadline, never by a neighbour.
//
// Templates (adopted, not copied): the door kernels of this directory (formhp_door_kernels.cuh: store / wait+copy / abort shape, MLP loads),
// Basalt doorbell_publish_value / doorbell_wait (MIT), barlink's read-back fence (barlink_user_region.DirectedRegion.fence).
#ifdef FORMHP_HOST_SIM
#include "formhp_host_sim.h"  // CPU tests: the unmodified kernel bodies over std::thread / std::atomic (formhp_host_sim.h)
#else
#include "formhp_door_device.cuh"
#include <dlfcn.h>  // formhp-spinwait-1110: the driver's stream memop, resolved like formhp_pf.cu does
#endif

// formhp-bootwindow-1220: the boot window's floor of the host's deadlines (formhp_door_device.cuh has the same body under the same guard; the
// host-sim build reaches that header only after the first use below)
#ifndef FORMHP_BOOT_FLOOR_DEFINED
#define FORMHP_BOOT_FLOOR_DEFINED
__device__ __forceinline__ formhp_u64 formhp_boot_floor(formhp_u64 deadline_ns, const formhp_u64* d_state)
{
    if (deadline_ns == 0ull || d_state == nullptr) return deadline_ns;
    const formhp_u64 floor_ns = formhp_ld_relaxed_sys(d_state + FORMHP_DSTATE_DEADLINE_NS);
    return floor_ns > deadline_ns ? floor_ns : deadline_ns;
}
#endif

#include <stddef.h>
#ifndef FORMHP_HOST_SIM
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <memory>
#include <mutex>
#endif

#define FORMHP_XCHG_PUT_THREADS 256
#define FORMHP_XCHG_WAIT_THREADS 512
#define FORMHP_XCHG_UNROLL_MAX 5  // formhp-peerrtt-1026 D: 5 x 512 threads x 16 B = one pass over the 4-row partial (2560 float4) per seat
#define FORMHP_XCHG_HEADER_BYTES 16u

typedef struct FormhpXchgEndpoint {
    uint8_t* peer_win[2];             // device-visible base of each peer's window, seat order (BAR1 mapping or pinned host slice)
    uint8_t* host_win;                // device-visible base of THIS rank's window (the peers' partials land here)
    formhp_u64* d_state;              // the door's FORMHP_DSTATE_WORDS u64 in VRAM (ROUND, ABORT)
    formhp_u64* trace;                // null = off; else VRAM, FORMHP_TRACE_STRIDE u64 per layer (STORE_ENTER/REQ_STORED/WAIT_ENTER/WAIT_OK/COPY_END)
    uint64_t deadline_ns;             // partial-arrival deadline (0 = none)
    uint64_t layers_per_round;
    uint64_t max_uses_per_window;
    uint64_t peer_req_flag_off;       // inside a peer window: request-arrival flag, slot 0
    uint64_t peer_req_slot_off;       // request slot 0
    uint64_t peer_consumed_flag_off;  // partial-consumed flag, slot 0
    uint64_t host_part_flag_off[2];   // inside the host window: partial-arrival flag, seat 0 / 1, slot 0
    uint64_t host_part_slot_off[2];   // partial slot, seat 0 / 1, slot 0
    uint32_t counter_base;            // FormhpExchangeV2._counter_base
    uint32_t hidden;
    uint32_t topk;
    uint32_t readback;                // bits: 1 = read-back on every put (FLLIPER_FORMHP_BAR1_FENCE), 2 = FENCE_ONCE, 4 / 8 = read-back seat 0 / 1 only
    uint32_t probe_mask;              // unused by the wait (reserved): keeps the abi table stable if an abort mirror is added
    uint32_t part_bytes;              // formhp-peerrtt-1026 (G): bytes per element of a peer's DECODE partial on the wire: 4 = fp32, 2 = bf16 (was pad_)
} FormhpXchgEndpoint;

static_assert(sizeof(FormhpXchgEndpoint) <= 4096, "kernel parameter limit (graph-capturable by value)");

// ---------------------------------------------------------------------------------------------------------------
// formhp-v100-1106 (S5, C++ side): the exchange for N expert partners (a 2-peer literal is a defect; 2x V100 join the
// two 3080s as seats 2 / 3, codes 4 / 5).
// ---------------------------------------------------------------------------------------------------------------
// Every host kernel below is ONE device body templated on the seat count NP and the endpoint type. Two endpoint types, one body:
//   * FormhpXchgEndpoint (above, unchanged): the two-partner world. Its kernels (formhp_xchg_put_kernel, ..., formhp_tail_kernel) are the
//     NP = 2 instances with the SAME by-value parameter struct and the SAME launch arguments as before -- the C++ round engine replays
//     captured graphs of exactly these launches (CXXRUN / CXXLOOP, tail keys from CXXWARM), so N = 2 keeps its argument bytes, its graph
//     ops and its window offsets (test_formhp_npeer_v100_1106.py: golden of aba092c47).
//   * FormhpXchgEndpointN (below): 1..FORMHP_XCHG_MAX_PEERS partners, fixed arrays + n_peers, its own kernels (formhp_xchgn_*, templated
//     on NP, dispatched by the launcher on n_peers) and launchers. Used only when the world has a partner count other than 2.
// What N means, seat by seat (seat s = the s-th partner in ascending rank order, formhp_exchange.FormhpExchangeGeometry.seat_of):
//   tier code of seat s   1, 2, 4, 5, ... (formhp_placement.peer_tier: 3 is the CPU tier) -- formhp_xchg_tier_of_seat
//   seat_ctl              [0, NP) lookups of the layer per seat, [NP, 2 NP) the deferred partial per seat (N = 2: words 0 1 | 2 3, as before)
//   abort `who`           FORMHP_PARTICIPANT_PEER0 + seat (static_assert below: fits FORMHP_ABORT_MAX_PARTICIPANTS)
//   readback bits         FORMHP_READBACK_SEAT0 << seat
//   sum order             total += p0; total += p1; ...; total += p(NP-1) -- seat order, a skipped seat adds nothing (the eager collect_chunk)
//   concurrent waits      thread 32 * s spins on seat s (its own warp) when the block has > 32 (NP - 1) threads, else thread 0 in seat order
//   GRAPHCLOCK stamps     SEAT0_SEEN = seat 0, SEAT1_SEEN = the LAST seen of seats 1..NP-1 (the trace stride has two seat words; N = 2: seat 1)
// Template for the N-peer form (adopted, not copied): NCCL's fixed-capacity peer arrays in by-value kernel arguments (ncclDevComm /
// the proxy's per-peer connection table: MAXCHANNELS-sized arrays + a count, the loop bound from the count).
#define FORMHP_XCHG_MAX_PEERS 6  // PEER0 + 5 = participant 7 (abort `who`); putgrid / tail status bits fit their 8-bit GO field
#ifdef FORMHP_HOST_SIM
#define FORMHP_XCHGN_NP_MIN 1  // the CPU tests also run NP = 1 and NP = 2 through the N kernels (N = 2 against the legacy kernels)
#else
#define FORMHP_XCHGN_NP_MIN 3  // the card build: 2 partners take the legacy kernels; instances 3..FORMHP_XCHG_MAX_PEERS
#endif
#define FORMHP_XCHGN_SEAT_CTL_WORDS (2 * FORMHP_XCHG_MAX_PEERS)

typedef struct FormhpXchgEndpointN {
    uint8_t* peer_win[FORMHP_XCHG_MAX_PEERS];            // seat order; entries >= n_peers unused (null)
    uint8_t* host_win;
    formhp_u64* d_state;
    formhp_u64* trace;
    uint64_t deadline_ns;
    uint64_t layers_per_round;
    uint64_t max_uses_per_window;
    uint64_t peer_req_flag_off;                          // every partner window has the same layout (formhp_exchange: peer_window_map)
    uint64_t peer_req_slot_off;
    uint64_t peer_consumed_flag_off;
    uint64_t host_part_flag_off[FORMHP_XCHG_MAX_PEERS];  // host window: partial-arrival flag of seat s, slot 0
    uint64_t host_part_slot_off[FORMHP_XCHG_MAX_PEERS];  // partial slot of seat s, slot 0
    uint32_t counter_base;
    uint32_t hidden;
    uint32_t topk;
    uint32_t readback;                                   // FORMHP_READBACK_ON | FORMHP_FENCE_ONCE | FORMHP_READBACK_SEAT0 << seat
    uint32_t probe_mask;
    uint32_t part_bytes;
    uint32_t n_peers;                                    // 1..FORMHP_XCHG_MAX_PEERS (the card build: FORMHP_XCHGN_NP_MIN..)
    uint32_t hdr_flags;                                  // OR-ed into request header word 1 (chunk): 0 in production; FORMHP_XCHG_HDR_PROBE
                                                         // on the order probe's endpoint copy (formhp-v100-1106 follow-up, was pad_)
    formhp_u64* seat_trace;                              // formhp-roundclock-1107: null = off; else VRAM, FORMHP_XCHG_SEAT_TRACE_STRIDE u64
                                                         // per layer: word s = %globaltimer when seat s's partial was seen (0 = not waited on)
} FormhpXchgEndpointN;

static_assert(sizeof(FormhpXchgEndpointN) <= 4096, "kernel parameter limit (graph-capturable by value)");

// formhp-roundclock-1107 (FORMHP-PEERSKEW per seat): the exchange trace has two seat words (SEAT0_SEEN, SEAT1_SEEN = the LAST of seats
// 1..NP-1), so with N > 2 partners no line could say WHICH later seat answered last (230v5k: "seat1" 19.8 ms per round = the slowest of
// the 3080 B and both V100s). The N-partner endpoint carries a second, optional table with ONE word per seat and layer, written by the
// same thread at the same moment as the two seat words (thread 0 of the tier-skip wait / the tail's leader, after the verdicts). The
// legacy two-partner endpoint has no such field: its overload returns null and the store is compiled out -- the N = 2 kernels write
// exactly the bytes they wrote before. Stride FORMHP_XCHG_MAX_PEERS (not NP): one table layout for every instance.
#define FORMHP_XCHG_SEAT_TRACE_STRIDE FORMHP_XCHG_MAX_PEERS
__host__ __device__ __forceinline__ formhp_u64* formhp_xchg_seat_trace(const FormhpXchgEndpoint&) { return nullptr; }
__host__ __device__ __forceinline__ formhp_u64* formhp_xchg_seat_trace(const FormhpXchgEndpointN& ep) { return ep.seat_trace; }

// v100-1225 (FORMHP-SEEN-THERE): the lowest bit of a seat's stamp says what the stamp is: 1 = the answer lay there at the first look, so the stamp is the moment this card looked and the answer came some time
// before; 0 = it came while this card waited, the stamp is its arrival. Readers told the two apart by the time from the start of the wait to the stamp (2 us), and that broke without a word when a read came in
// front of the first look (the boot window's floor): an answer that lay there was stamped 3 to 5 us behind the start, every layer counted as waited for, and the partners were priced by this card's own time.
// A nanosecond more or less changes no reader that takes differences. formhp_xchg_seen_there() tells the host the library stamps like this.
__host__ __device__ __forceinline__ formhp_u64 formhp_xchg_seen(formhp_u64 at, bool there) { return (at & ~1ull) | (there ? 1ull : 0ull); }
extern "C" int formhp_xchg_seen_there(void) { return 1; }

// formhp-v100-1106 (order probe with external partners): request header word 1 (chunk) carries flags in its top bits -- a real chunk index
// never reaches them. PROBE = this request is a FORMHP-PEER-ORDER probe round (an external partner answers it with the probe's pattern and
// computes nothing); PROBE | PROBE_END = the probe is over (the partner restores its window flags and acks). Only the N-partner endpoint
// can set them (hdr_flags); the two-partner kernels write word 1 = 0 as before (formhp_xchg_hdr1 of the legacy endpoint is a constant).
#define FORMHP_XCHG_HDR_PROBE 0x80000000u
#define FORMHP_XCHG_HDR_PROBE_END 0x40000000u
__host__ __device__ __forceinline__ uint32_t formhp_xchg_hdr1(const FormhpXchgEndpoint&) { return 0u; }
__host__ __device__ __forceinline__ uint32_t formhp_xchg_hdr1(const FormhpXchgEndpointN& ep) { return ep.hdr_flags; }
static_assert(FORMHP_PARTICIPANT_PEER0 + FORMHP_XCHG_MAX_PEERS <= FORMHP_ABORT_MAX_PARTICIPANTS, "abort who = PEER0 + seat must name a participant");

// ---------------------------------------------------------------------------------------------------------------
// u32 primitives (the exchange flags are u32; the door's are u64). The host simulation defines its own in formhp_host_sim.h.
// ---------------------------------------------------------------------------------------------------------------
#ifndef FORMHP_HOST_SIM
__device__ __forceinline__ uint32_t formhp_ld_acquire_sys_u32(const uint32_t* p)
{
    uint32_t v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ uint32_t formhp_ld_relaxed_sys_u32(const uint32_t* p)
{
    uint32_t v;
    asm volatile("ld.relaxed.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ void formhp_st_release_sys_u32(uint32_t* p, uint32_t v)
{
    asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ void formhp_st_release_sys_u64(formhp_u64* p, formhp_u64 v)
{
    asm volatile("st.release.sys.global.u64 [%0], %1;" ::"l"(p), "l"(v) : "memory");
}
// formhp-peerdev-1026: uncached 4 B read (the peer's copy of ids / weights out of its request slot, after the flag acquire)
__device__ __forceinline__ uint32_t formhp_ld_cv_u32(const void* p)
{
    uint32_t v;
    asm volatile("ld.global.cv.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

#endif  // FORMHP_HOST_SIM

__device__ __forceinline__ void formhp_trace_x(formhp_u64* trace, int32_t layer, int slot)
{
    if (trace != nullptr) trace[(size_t) layer * FORMHP_TRACE_STRIDE + (size_t) slot] = formhp_now_ns();  // one VRAM store, never a PCIe access
}

// NCCL-style serial arithmetic of formhp_exchange.seq_not_older: a >= b in the half space of 2**32.
__host__ __device__ __forceinline__ bool formhp_serial_not_older(uint32_t a, uint32_t b) { return (uint32_t)(a - b) < 0x80000000u; }

// formhp-peerrtt-1026 (E): the poll of an arrival flag. The loop body used ld.acquire.sys on every trip; SASS: LDG.E.STRONG.SYS + CCTL.IVALL
// (an L1 invalidate) per trip, which lengthens the poll period -- the average detection delay is half of it. The poll is now a plain strong
// sys-scope load (ld.relaxed.sys) and the ONE acquire is taken after the hit (a re-read of the same word, which is monotone: it can only be
// at or past `use`), so the acquire semantics every later load of the window relies on are unchanged.
__device__ __forceinline__ bool formhp_flag_reached(const uint32_t* flag, uint32_t use, uint32_t* v)
{
    *v = formhp_ld_relaxed_sys_u32(flag);
    if (!formhp_serial_not_older(*v, use)) return false;
    *v = formhp_ld_acquire_sys_u32(flag);
    return formhp_serial_not_older(*v, use);
}

// formhp-peerrtt-1026 (G): bf16 <-> fp32 on the wire. bf16 -> fp32 is exact (the bits are the high half of the fp32); fp32 -> bf16 is round to
// nearest even (what torch's .to(torch.bfloat16) does), which is the identity on a value that came from a bf16 (the Marlin output widened).
__device__ __forceinline__ float formhp_bf16_lo(uint32_t w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float formhp_bf16_hi(uint32_t w) { return __uint_as_float(w & 0xffff0000u); }
__device__ __forceinline__ uint32_t formhp_xchg_f32_to_bf16_bits(float f)
{
    const uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (u >> 16) | 0x40u;  // NaN stays a NaN
    return (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
}

// (round, layer) -> the protocol seq and the chunk-0 use counter of formhp_exchange (seq_of / _use / slot_use with chunk_k = 0).
__host__ __device__ __forceinline__ void formhp_xchg_ids_raw(uint32_t counter_base, formhp_u64 layers_per_round, formhp_u64 max_uses_per_window,
                                                             formhp_u64 round, int32_t layer, uint32_t* seq32, uint32_t* use32)
{
    const formhp_u64 window = round * layers_per_round + (formhp_u64) layer;
    *seq32 = (uint32_t) window;
    *use32 = (uint32_t) ((formhp_u64) counter_base + window * max_uses_per_window + 1ull);
}
template <class EP>
__host__ __device__ __forceinline__ void formhp_xchg_ids(const EP& ep, formhp_u64 round, int32_t layer, uint32_t* seq32, uint32_t* use32)
{
    formhp_xchg_ids_raw(ep.counter_base, ep.layers_per_round, ep.max_uses_per_window, round, layer, seq32, use32);
}

// formhp-spinwait-1110 (E2'): the PARITY of the request flag the peer's memop node of `layer` waits for. M = max_uses_per_window = 2^j * odd flips bit j of
// the flag per window; with layers_per_round L even the round term vanishes, so the target bit depends on the LAYER only (use0 = the layer's use in round
// 0). Returns false when the arithmetic does not apply (M = 0, L odd or 0, layer outside 0..L-1, j > 31): no node is queued then, no drain is made.
// *j = the bit, *want = its value in the layer's use. ONE function for the host launcher (the node), the C test and the device drain below.
__host__ __device__ __forceinline__ bool formhp_pw_want(uint32_t counter_base, formhp_u64 layers_per_round, formhp_u64 max_uses_per_window, int32_t layer,
                                                        uint32_t* j, uint32_t* want)
{
    if (max_uses_per_window == 0ull || layers_per_round == 0ull || (layers_per_round & 1ull) != 0ull) return false;
    if (layer < 0 || (formhp_u64) layer >= layers_per_round) return false;
    uint32_t b = 0;
    while (((max_uses_per_window >> b) & 1ull) == 0ull) ++b;  // lowest set bit of M
#ifdef FORMHP_PEERWAIT_BIT_MUTANT
    ++b;  // MUTANT (CPU tests only): the neighbouring bit -- it does NOT flip per window when M = 2^j * odd
#endif
    if (b > 31u) return false;
    uint32_t use0 = 0, seq0 = 0;
    formhp_xchg_ids_raw(counter_base, layers_per_round, max_uses_per_window, 0ull, layer, &seq0, &use0);
    *j = b;
    *want = (use0 >> b) & 1u;
    return true;
}

// Is the peer's memop wait switched on in this process (set by formhp_xchg_peerwait_memop_enable; 0 = the old behaviour: no write of the kernels into the flag)
#ifdef FORMHP_HOST_SIM
static uint32_t g_formhp_peerwait_on = 0;
#else
__device__ uint32_t g_formhp_peerwait_on = 0;
#endif

// Sticky abort of the whole captured window (the door's formhp_door_abort needs a door; the exchange has none). The word names
// reason / who / seq exactly like a door abort; the diagnostics of the wait go into the state words the door kernels also use.
template <class EP>
static __device__ __forceinline__ void formhp_xchg_abort(const EP& ep, formhp_u64 reason, int who, formhp_u64 seq, formhp_u64 value, formhp_u64 elapsed_ns)
{
    volatile formhp_u64* st = ep.d_state;
    st[FORMHP_DSTATE_SEQ] = seq;
    st[FORMHP_DSTATE_LAST_VALUE] = value;
    st[FORMHP_DSTATE_WAIT_NS] = elapsed_ns;
    if (st[FORMHP_DSTATE_ABORT] == 0ull) st[FORMHP_DSTATE_ABORT] = formhp_abort_word(reason, (formhp_u64) who, seq);
    __threadfence_system();
}

// formhp-d2d-1029 (FENCE_ONCE): the endpoints' `readback` word carries two bits -- FORMHP_READBACK_ON (bit 0: the non-posted 4-B read-back
// between payload and flag) and FORMHP_FENCE_ONCE (bit 1). With FENCE_ONCE a put's payload is ordered before its flag / done count by the
// block barrier + ONE fence.sc.sys of thread 0 (the NCCL / cooperative-groups pattern: every thread's stores -> bar.sync -> thread 0's
// system fence -> its release / atomic, cumulative over what the barrier made it observe), instead of one membar.sys per THREAD.
// formb192 / 1029_142758 (peer grid put, 30 blocks x 256 threads at 48 rows): PEERGRAPH payload_us 29-43 against 12-15 with the one-block
// put (16 warps fencing) -- 240 warps each waiting out their posted BAR1 writes at the PCIe interface; peer_wait bs6 7.4-10.3 vs 2.2-3.0 ms.
#define FORMHP_READBACK_ON 1u
#define FORMHP_FENCE_ONCE 2u
// formhp-d2d-1029 (FORMHP-PEER-ORDER): the read-back for ONE request edge of the host's put (seat 0 / seat 1) -- set when exactly that edge
// failed the boot order probe (formhp_peer_order.py); the other seat keeps its put without the read-back. The peers' own endpoints carry
// FORMHP_READBACK_ON for their single (partial) edge. formhp-v100-1106: seat s = FORMHP_READBACK_SEAT0 << s (N partners).
#define FORMHP_READBACK_SEAT0 4u
#define FORMHP_READBACK_SEAT1 8u
__host__ __device__ __forceinline__ bool formhp_readback_seat(uint32_t mode, int p)
{
    return (mode & FORMHP_READBACK_ON) != 0u || (mode & (FORMHP_READBACK_SEAT0 << p)) != 0u;
}
// Every thread of the block calls it (block-uniform `mode`); thread 0's fence is the one the flag / done count is ordered behind.
__device__ __forceinline__ void formhp_payload_fence(uint32_t mode)
{
    if (mode & FORMHP_FENCE_ONCE) {
        __syncthreads();
        if (threadIdx.x == 0) __threadfence_system();
    } else {
        __threadfence_system();
    }
}

// A seat that has nothing to compute in a layer gets header, ids and weights, but no h (FORMHP-TIERSKIP). So that its card does not wait for one (FORMHP-ARRIVED), the h's first 16 bytes say it: eight finite
// numbers far below anything a layer's input holds (denormal bf16). Whoever does not look for them has eight more numbers that no lookup reads.
#define FORMHP_NO_H 0x80010001u
__host__ __device__ __forceinline__ uint4 formhp_no_h() { return make_uint4(FORMHP_NO_H, FORMHP_NO_H, FORMHP_NO_H, FORMHP_NO_H); }
__host__ __device__ __forceinline__ bool formhp_is_no_h(const uint4& v) { return v.x == FORMHP_NO_H && v.y == FORMHP_NO_H && v.z == FORMHP_NO_H && v.w == FORMHP_NO_H; }

// FORMHP-SEATS-GONE: the seats (bit s = seat s) whose card has been taken out of the rounds while the server runs. The put stores nothing for such a seat, no header and no flag either; no kernel waits for its
// answer, adds it or gives it a credit: its window is not touched, neither here nor over there. 0 = every seat is there, and every kernel does what it did before there was the word.
// A round has a seat from its first layer to its last or not at all: the word changes in the rounds' stream, between two of them (formhp_xchg_gone). It is read once a layer, by the put, beside its other first
// words; the tail goes by what the put has left for it (FORMHP_XCHG_SEAT_GONE in the place of the seat's count) and reads no word more than before. Only the kernels that know no counts read it on both sides.
// A lookup that the tier map still gives to such a seat would be in nobody's sum. It ends the round by name: PEER_GONE, who = the seat, LAST_VALUE = how many. An expert in host RAM that the owner table still
// gives to one is NOT seen here (the put does not know who owns what): who takes a card out takes those back first.
__device__ uint32_t g_formhp_gone;

// ---------------------------------------------------------------------------------------------------------------
// put: request -> every peer
// ---------------------------------------------------------------------------------------------------------------
// One block, FORMHP_XCHG_PUT_THREADS threads. h is bf16 [n_rows, hidden] (16 B aligned, n_rows * hidden % 8 == 0), ids i32 and w f32 [n_rows, topk].
// Payload stores are write-through (formhp_st_wt_*, as barlink / the door), the flag is ONE release store after a block-wide system fence
// and (readback == 1) a non-posted read of the destination slot, which cannot pass the posted writes ahead of it on the same path.
template <int NP, class EP>
static __device__ __forceinline__ void formhp_xchg_put_body(const EP& ep, const uint4* __restrict__ h, const int32_t* __restrict__ ids,
                                                     const float* __restrict__ w, int32_t n_rows, int32_t layer)
{
    __shared__ uint32_t s_seq, s_use;
    __shared__ int s_skip;
    __shared__ uint32_t s_gone;
    if (threadIdx.x == (blockDim.x > 1u ? 1u : 0u)) s_gone = *(volatile uint32_t*) &g_formhp_gone;
    if (threadIdx.x == 0) {
        formhp_trace_x(ep.trace, layer, FORMHP_TRACE_STORE_ENTER);
        volatile formhp_u64* st = ep.d_state;
        uint32_t seq = 0, use = 0;
        formhp_xchg_ids(ep, st[FORMHP_DSTATE_ROUND], layer, &seq, &use);
        s_seq = seq;
        s_use = use;
        s_skip = (st[FORMHP_DSTATE_ABORT] != 0ull) || n_rows <= 0;
    }
    __syncthreads();
    if (s_skip) return;
    const uint32_t hv = (uint32_t) n_rows * ep.hidden / 8u;  // uint4 = 8 bf16
    const uint32_t n_ids = (uint32_t) n_rows * ep.topk;
    const size_t h_bytes = (size_t) n_rows * ep.hidden * 2u;
    const uint32_t gone = s_gone;
#pragma unroll
    for (int p = 0; p < NP; ++p) {
        if (((gone >> p) & 1u) != 0u) continue;
        uint8_t* slot = ep.peer_win[p] + ep.peer_req_slot_off;
        if (threadIdx.x == 0) formhp_st_wt_v4(slot, make_uint4(s_seq, formhp_xchg_hdr1(ep), 1u, (uint32_t) n_rows));  // [seq, chunk, n_chunks, rows]
        uint8_t* hdst = slot + FORMHP_XCHG_HEADER_BYTES;
        for (uint32_t i = threadIdx.x; i < hv; i += blockDim.x) formhp_st_wt_v4(hdst + 16u * i, h[i]);
        uint8_t* ids_dst = hdst + h_bytes;
        uint8_t* w_dst = ids_dst + (size_t) n_ids * 4u;
        for (uint32_t i = threadIdx.x; i < n_ids; i += blockDim.x) {
            formhp_st_wt_u32(ids_dst + 4u * i, (uint32_t) ids[i]);
            formhp_st_wt_u32(w_dst + 4u * i, __float_as_uint(w[i]));
        }
    }
    formhp_payload_fence(ep.readback);  // formhp-d2d-1029: per thread (legacy) or once per block (FENCE_ONCE)
    __syncthreads();
    for (int p = (int) threadIdx.x; p < NP; p += (int) blockDim.x) {  // one thread per peer when the block has >= NP threads (always, on the GPU)
        if (((gone >> p) & 1u) != 0u) continue;
        if (formhp_readback_seat(ep.readback, p)) {
            // asm volatile: the compiler may not drop the load although nothing uses its value (that is the point of a read-back fence)
            (void) formhp_ld_relaxed_sys_u32((const uint32_t*) (ep.peer_win[p] + ep.peer_req_slot_off));
        }
        formhp_st_release_sys_u32((uint32_t*) (ep.peer_win[p] + ep.peer_req_flag_off), s_use);
    }
    __syncthreads();
    if (threadIdx.x == 0) formhp_trace_x(ep.trace, layer, FORMHP_TRACE_REQ_STORED);
}

__global__ void __launch_bounds__(FORMHP_XCHG_PUT_THREADS)
formhp_xchg_put_kernel(FormhpXchgEndpoint ep, const uint4* __restrict__ h, const int32_t* __restrict__ ids, const float* __restrict__ w,
                       int32_t n_rows, int32_t layer)
{
    formhp_xchg_put_body<2>(ep, h, ids, w, n_rows, layer);
}

// ---------------------------------------------------------------------------------------------------------------
// collect: every peer's partial -> total
// ---------------------------------------------------------------------------------------------------------------
// formhp-v100-1106: true when one of the n LOWER seats' shared verdict words is nonzero (n = 0: never -- seat 0 never abandons).
__device__ __forceinline__ bool formhp_xchg_lower_failed(const volatile int* res, int n)
{
    for (int k = 0; k < n; ++k)
        if (res[k] != 0) return true;
    return false;
}

// formhp-peerrtt-1026 (C): one seat's arrival check. Spin on the seat's partial-arrival flag (own deadline, one fresh re-read at the end),
// then validate the header with ONE uncached 16 B load (the peer wrote it with one 16 B store). Returns 0 ok, 1 deadline, 2 header
// contradiction, 3 abandoned because a LOWER seat already failed (`lower` = the shared verdict words of the seats below, `n_lower` of them --
// 0 for seat 0: seat 0 never abandons, so the lowest failing seat is always the one that is named, however the spins race). value / elapsed
// describe the failure. v100-1225: ``there`` = the flag was up at the first look, which comes ahead of the boot window's floor: an answer that lies there does not pay for a read it has no use for.
template <class EP>
static __device__ __forceinline__ int formhp_xchg_collect_seat(const EP& ep, int seat, uint32_t use, uint32_t seq, int32_t n_rows,
                                                        const volatile int* lower, int n_lower, formhp_u64* value, formhp_u64* elapsed, bool* there)
{
    const uint32_t* flag = (const uint32_t*) (ep.host_win + ep.host_part_flag_off[seat]);
    const formhp_u64 t0 = formhp_now_ns();
    uint32_t v = 0;
    bool ok = formhp_flag_reached(flag, use, &v);
    *there = ok;
    if (!ok) {
        const formhp_u64 dl = formhp_boot_floor(ep.deadline_ns, ep.d_state);  // formhp-bootwindow-1220: the boot window's floor
        for (;;) {
            if (formhp_xchg_lower_failed(lower, n_lower)) return 3;  // a LOWER seat already failed: the round is dead and that seat is the one named
            if (dl != 0ull && formhp_now_ns() - t0 > dl) {
                v = formhp_ld_acquire_sys_u32(flag);  // the verdict is never made on a stale value
                ok = formhp_serial_not_older(v, use);
                break;
            }
            if (formhp_flag_reached(flag, use, &v)) {
                ok = true;
                break;
            }
        }
    }
    if (!ok) {
        *value = v;
        *elapsed = formhp_now_ns() - t0;
        return 1;
    }
    const uint4 hdr = formhp_ld_cv_v4(ep.host_win + ep.host_part_slot_off[seat]);
    if (hdr.x != seq || hdr.y != 0u || hdr.z != 1u || hdr.w != (uint32_t) n_rows) {
        *value = ((formhp_u64) hdr.x << 32) | hdr.w;
        *elapsed = formhp_now_ns() - t0;
        return 2;
    }
    return 0;
}

// Collect: every awaited seat is spun on CONCURRENTLY (formhp-peerrtt-1026 C): thread 32 * s (its own warp: its spin does not share issue
// slots with the others) owns seat s; a block of <= 32 (NP - 1) threads (the CPU tests' 1 / 3 / 7) keeps thread 0 doing them in seat order.
// Two seats: thread 0 = seat 0, thread 32 = seat 1, exactly the two-seat kernel of formhp-peerrtt-1026. Before, seat 1's flag poll + header
// read started only after seat 0's header was in: with both peers answering together that is one PCIe poll round trip + one header round
// trip (~5 us) pure serialisation per layer. The verdict is still made in SEAT ORDER by thread 0 after the barrier (formhp_xchg_verdicts:
// the lowest failing seat names the abort). `want` = shared per-seat flags (null = every seat), `seen` = shared stamps (null = none).
template <int NP, class EP>
static __device__ __forceinline__ void formhp_xchg_collect_seats(const EP& ep, uint32_t use, uint32_t seq, int32_t n_rows, const int* want, int* res,
                                                         formhp_u64* val, formhp_u64* el, formhp_u64* seen)
{
    const bool par = blockDim.x > 32u * (uint32_t) (NP - 1);
    if (par) {
        if ((threadIdx.x & 31u) == 0u && threadIdx.x / 32u < (uint32_t) NP) {
            const int s = (int) (threadIdx.x / 32u);
            if (want == nullptr || want[s] != 0) {
                bool there = false;
                res[s] = formhp_xchg_collect_seat(ep, s, use, seq, n_rows, res, s, &val[s], &el[s], &there);
                if (seen != nullptr) seen[s] = formhp_xchg_seen(formhp_now_ns(), there);
            }
        }
    } else if (threadIdx.x == 0) {
        for (int s = 0; s < NP; ++s) {
            if (want != nullptr && want[s] == 0) continue;
            bool there = false;
            res[s] = formhp_xchg_lower_failed(res, s) ? 3 : formhp_xchg_collect_seat(ep, s, use, seq, n_rows, res, s, &val[s], &el[s], &there);
            if (seen != nullptr) seen[s] = formhp_xchg_seen(formhp_now_ns(), there);
        }
    }
}

// Thread 0, after the collect barrier: the verdicts in SEAT ORDER -- the lowest seat that missed its deadline / sent a contradicting header
// names the abort (who = PEER0 + seat). True = a seat failed (the add pass and the credits are skipped; the host raises at the round boundary).
template <int NP, class EP>
static __device__ __forceinline__ bool formhp_xchg_verdicts(const EP& ep, uint32_t seq, const int* res, const formhp_u64* val, const formhp_u64* el)
{
    for (int seat = 0; seat < NP; ++seat) {
        if (res[seat] == 1) {
            formhp_xchg_abort(ep, FORMHP_ABORT_DEADLINE_DONE, FORMHP_PARTICIPANT_PEER0 + seat, seq, val[seat], el[seat]);
            return true;
        }
        if (res[seat] == 2) {
            formhp_xchg_abort(ep, FORMHP_ABORT_PROTOCOL, FORMHP_PARTICIPANT_PEER0 + seat, seq, val[seat], el[seat]);
            return true;
        }
    }
    return false;
}

// FORMHP-GRAPHCLOCK's second seat word: the last seen stamp of seats 1..NP-1 (two seats: seat 1's stamp; 0 = none waited on).
template <int NP>
static __device__ __forceinline__ formhp_u64 formhp_xchg_seen_rest(const formhp_u64* seen)
{
    formhp_u64 m = 0ull;
    for (int s = 1; s < NP; ++s) m = seen[s] > m ? seen[s] : m;
    return m;
}

// formhp-roundclock-1107: every seat's seen stamp of this layer into the per-seat table (null table = nothing; the legacy endpoint: always
// null, compiled out). Same values as the two GRAPHCLOCK seat words: 0 when the window was skipped / drained, else s_seen[s] (0 = the seat
// had no entries and was not waited on). Thread 0 only, NP VRAM stores -- no PCIe access, no fence.
template <int NP, class EP>
static __device__ __forceinline__ void formhp_xchg_seat_stamps(const EP& ep, int32_t layer, bool skip, const formhp_u64* seen)
{
    formhp_u64* st = formhp_xchg_seat_trace(ep);
    if (st == nullptr) return;
    formhp_u64* row = st + (size_t) layer * FORMHP_XCHG_SEAT_TRACE_STRIDE;
    for (int s = 0; s < NP; ++s) row[s] = skip ? 0ull : seen[s];
}

// t += 8 bf16 (exact widening) / t += 4 fp32, element order kept (the add of one seat's partial to 8 / 4 consecutive floats of total)
__device__ __forceinline__ void formhp_tail_add8(float4& t0, float4& t1, uint4 p)
{
    t0.x = t0.x + formhp_bf16_lo(p.x); t0.y = t0.y + formhp_bf16_hi(p.x);
    t0.z = t0.z + formhp_bf16_lo(p.y); t0.w = t0.w + formhp_bf16_hi(p.y);
    t1.x = t1.x + formhp_bf16_lo(p.z); t1.y = t1.y + formhp_bf16_hi(p.z);
    t1.z = t1.z + formhp_bf16_lo(p.w); t1.w = t1.w + formhp_bf16_hi(p.w);
}
__device__ __forceinline__ void formhp_tail_add4(float4& t, uint4 p)
{
    t.x = t.x + __uint_as_float(p.x);
    t.y = t.y + __uint_as_float(p.y);
    t.z = t.z + __uint_as_float(p.z);
    t.w = t.w + __uint_as_float(p.w);
}

// ===============================================================================================================
// qwen-v100-1223 (FORMHP-SEATROWS): a partner that takes the rule (the V100s) gets, and answers, only the ROWS with a lookup in its tier.
//
// THE METAL (Qwen, 23.12.2026, a V100 on PCIe Gen3 x2): FORMHP-CARDLOAD card=peer4 xfer_layer_us=325.6 at 48 rows (the x16 V100 beside it: 60.4) -- every layer carries all rows
// there and all partials back, 5 KiB a row and direction; the host waited 309 us a layer for that seat, ~130 us for every other one, and it was the last card in 84 % of the layers. A row
// has a lookup in that card's tier in a quarter to half of the cases; the others travel for nothing, and their partials are exactly zero.
// Template: FORMHP-DOOR-ROWS (this package's CPU door): the grid put stores h to the door only for the rows with a CPU-tier id (s_drow), and the tail reads only the CPU rows it flagged.
//
// The put decides, per request, and says so IN the request; nobody has to agree on anything beforehand:
//   put    (host, formhp_putgrid_body) a seat in g_formhp_seatrows: the h of a row without a lookup in the seat's tier is not stored; ids and weights are, the row's FIRST weight as
//          FORMHP_SEATROWS_NOT_SENT -- a NaN no router writes. Such a lane belongs to another tier: every reader of the request masks its weight away (classify), so a partner that knows
//          nothing of the mark computes what it always did. The row bits, stamped with the request's seq, stay in this card's memory for the tail.
//   wait   (partner, formhp_peer_copy_request) copies the ids and weights, then the h of the rows that were sent, and notes where the weights lie (g_formhp_peerrows_req). Where a V100's request
//          lies in the host's memory, copying it IS the way there (with FORMHP-V100-WINDOWS it lies in the card's own). Until the evening of 23.12. every row was copied, marked or not: copy_us=222 a layer at 64 rows with the rule and without.
//   put    (partner, formhp_xchg_peer_put_kernel) does not store the marked rows: header, the other rows, flag. A request without marks is answered whole.
//   add    (host, every adder) a request whose stamp is in the bits: only the rows that travelled are read and added -- the slot of another row holds an older request's bytes. No stamp
//          (an eager round, another put) = every row, as before.
// So a round may mix every combination of a new and an old put, a graph and an eager partner. More rows than FORMHP_SEATROWS_MAX: every row travels.
// The configuration words are read when a kernel RUNS: no endpoint field, no kernel argument, a captured graph sees a later change.
// ===============================================================================================================
#ifndef FORMHP_DOOR_ROWS_MAX  // the builds pass it; without: the number of formhp_door_kernels.cuh, which comes further down
#define FORMHP_DOOR_ROWS_MAX 256
#endif
#define FORMHP_SEATROWS_MAX FORMHP_DOOR_ROWS_MAX
#define FORMHP_SEATROWS_NOT_SENT 0x7FC5EA75u  // the bits of a row's first weight: "this row was not sent, its partial is not read"
#define FORMHP_SEATROWS_VALID (1ull << 32)
#define FORMHP_SEATROWS_STATS 4               // requests with rows left out, their rows (summed over the seats), the rows that travelled, unused

// What the BOOT decides is constant memory (nothing for a card without the rule). What the switch file turns while rounds run is a word in the card's memory that ONE thread of a block reads and
// hands on: a constant must not be written while a grid that reads it runs (CUDA C++ Programming Guide, __constant__: undefined), and threads of a block that read two values would go two ways
// with different barriers.
__constant__ uint32_t g_formhp_seatrows_armed;              // host, boot: != 0 = the puts of this process may leave rows out (they read the word below; the adders look for a stamp)
__device__ uint32_t g_formhp_seatrows;                      // host, switch: bit s = seat s gets only its rows
__constant__ uint32_t g_formhp_peerrows;                    // partner, boot: PUT = this card's put looks for marks, FETCH = its wait fetches only the rows that were sent
__device__ uint32_t g_formhp_peerrows_every;                // partner, switch: != 0 = the wait fetches every row all the same
#define FORMHP_PEERROWS_PUT 1u
#define FORMHP_PEERROWS_FETCH 2u
__device__ formhp_u64 g_formhp_seatrows_stamp[2];           // host: [0] VALID | seq of the request the bits belong to, [1] its seats
__device__ uint32_t g_formhp_seatrows_bits[FORMHP_SEATROWS_MAX];
__device__ formhp_u64 g_formhp_seatrows_stats[FORMHP_SEATROWS_STATS];
__device__ formhp_u64 g_formhp_peerrows_req[2];             // partner: [0] VALID | use of the request copied last, [1] its weights (float*, this card's memory)

// v100-1224 (FORMHP-WAYS): what the switch file turns off while recorded rounds run; 0 = every part as the boot armed it. A word in the card's memory that a kernel reads together with its other first words,
// so a round can be measured against itself, on / off / on, without a second recording.
#define FORMHP_WAYS_DOOR_LATE 1u    // the put does not use what it asked the door for at its first step (FORMHP-DOOR-EARLY)
#define FORMHP_WAYS_TAIL_OLD 2u     // the tail goes formhp_tail_body's way (FORMHP-TAIL-QUICK)
__device__ uint32_t g_formhp_ways;

// FORMHP-RAM-SEATS: the seats that may own experts in host RAM (the zero-copy plan gave them one: formhp_zc.ZcHost._push_tables sets the word ahead of the table that does, on the rounds' stream; a bit
// stays once it is set). Such an expert is a lookup of the processor's tier, and the split has taken it out of the processor's request: its card has to get the rows and be waited for, whether it has an
// expert of its own in the layer or not. So a lookup of that tier counts for each of these seats, wherever a put asks who is needed. Who owns which row the put does not know; a seat asked for nothing answers
// zeros in time that a layer with an expert in host RAM has. One thread of a kernel reads the word and hands it on.
__device__ uint32_t g_formhp_ram_seats;

#ifdef FORMHP_HOST_SIM
inline void formhp_atom_or_u32(uint32_t* p, uint32_t v) { __atomic_fetch_or(p, v, __ATOMIC_RELAXED); }
inline uint32_t formhp_popc32(uint32_t v) { return (uint32_t) __builtin_popcount(v); }
#else
__device__ __forceinline__ void formhp_atom_or_u32(uint32_t* p, uint32_t v) { atomicOr(p, v); }
__device__ __forceinline__ uint32_t formhp_popc32(uint32_t v) { return (uint32_t) __popc(v); }
#endif
__host__ __device__ __forceinline__ uint32_t formhp_xchg_tier_of_seat(int s);

// s_bits[r] bit s = row r has a lookup for seat s: in its tier, or in host RAM where it may own the expert (`ram`, g_formhp_ram_seats) -- the rule of formhp_xchg_seat_counts, per row. Every thread of the
// block calls it (it holds barriers).
template <int NP>
static __device__ __forceinline__ void formhp_seatrows_of(const int32_t* __restrict__ ids, uint32_t n_rows, uint32_t topk, const uint8_t* __restrict__ tier_row, uint32_t n_experts,
                                                          uint32_t* s_bits, uint32_t ram)
{
    for (uint32_t r = threadIdx.x; r < n_rows; r += blockDim.x) s_bits[r] = 0u;
    __syncthreads();
    const uint32_t n_ids = n_rows * topk;
    for (uint32_t i = threadIdx.x; i < n_ids; i += blockDim.x) {
        const int32_t e = ids[i];
        if (e < 0 || (uint32_t) e >= n_experts) continue;
        const uint32_t t = tier_row[e];
        if (t == 3u && ram != 0u) formhp_atom_or_u32(s_bits + i / topk, ram);  // 3 = FORMHP_XCHG_TIER_CPU, named further down
#pragma unroll
        for (int s = 0; s < NP; ++s)
            if (t == formhp_xchg_tier_of_seat(s)) formhp_atom_or_u32(s_bits + i / topk, 1u << s);
    }
    __syncthreads();
}

// What the put of request (round, layer) left out: *s_seats = the seats with missing rows (0 = every row of every seat is there), s_bits = the rows that travelled. The put ran earlier in this
// stream, so every block of a grid reads the same words. Every thread of the block calls it; it ends with a barrier.
template <class EP>
static __device__ __forceinline__ void formhp_seatrows_take(const EP& ep, int32_t n_rows, int32_t layer, uint32_t* s_seats, uint32_t* s_bits)
{
    if (threadIdx.x == 0) *s_seats = 0u;
    if (g_formhp_seatrows_armed != 0u && n_rows > 0 && n_rows <= FORMHP_SEATROWS_MAX) {
        for (int32_t r = (int32_t) threadIdx.x; r < n_rows; r += (int32_t) blockDim.x) s_bits[r] = g_formhp_seatrows_bits[r];
        if (threadIdx.x == 0) {
            uint32_t seq = 0, use = 0;
            formhp_xchg_ids(ep, ((volatile formhp_u64*) ep.d_state)[FORMHP_DSTATE_ROUND], layer, &seq, &use);
            volatile formhp_u64* stamp = g_formhp_seatrows_stamp;
            if (stamp[0] == (FORMHP_SEATROWS_VALID | (formhp_u64) seq)) *s_seats = (uint32_t) stamp[1];
        }
    }
    __syncthreads();
}

// The seats of `wmask` whose partial has row r.
__device__ __forceinline__ uint32_t formhp_seatrows_wmask(uint32_t wmask, uint32_t seats, const uint32_t* s_bits, uint32_t r)
{
    return seats == 0u ? wmask : wmask & (s_bits[r] | ~seats);
}

// The one-block add pass of the wait kernels: total += p(s) for every seat s in `wmask`, in seat order, with `unroll` independent uncached
// 16 B loads of each wanted partial in flight per thread (PCIe reads cost ~1-2 us whatever their size: the door's MLP lesson). total is f32
// [n_rows, hidden], 16 B aligned. formhp-peerrtt-1026 (G): bf16 partials (the experts' own precision): 8 elements per
// 16 B load, widened exactly (the bits are the high half of the fp32) and added in the SAME order -- bit-identical to adding the fp32 widening
// of the same values, at half the PCIe bytes: the 4-row partial of a seat is 20 KiB, not 40 KiB. A skipped seat adds nothing (its partial is
// exactly zero); no wanted seat = total untouched.
template <int NP, class EP>
static __device__ __forceinline__ void formhp_xchg_add_pass(const EP& ep, float4* __restrict__ total, int32_t n_rows, int32_t unroll, uint32_t wmask,
                                                            uint32_t rseats, const uint32_t* s_rbits)
{
    if (wmask == 0u) return;
    const uint32_t nt = blockDim.x;
    const uint32_t u = (unroll < 1) ? 1u : (unroll > FORMHP_XCHG_UNROLL_MAX ? (uint32_t) FORMHP_XCHG_UNROLL_MAX : (uint32_t) unroll);
    const uint4* q[NP];
#pragma unroll
    for (int s = 0; s < NP; ++s) q[s] = (const uint4*) (ep.host_win + ep.host_part_slot_off[s] + FORMHP_XCHG_HEADER_BYTES);
    const bool bf16 = ep.part_bytes == 2u;
    const uint32_t nv = (uint32_t) n_rows * ep.hidden / (bf16 ? 8u : 4u);  // 16 B vectors per partial
    const uint32_t per_row = ep.hidden / (bf16 ? 8u : 4u);
    for (uint32_t base = 0; base < nv; base += nt * u) {
        uint4 a[FORMHP_XCHG_UNROLL_MAX][NP];
        uint32_t wr[FORMHP_XCHG_UNROLL_MAX];  // the seats that have this element's row
#pragma unroll
        for (int j = 0; j < FORMHP_XCHG_UNROLL_MAX; ++j) {
            const uint32_t idx = base + (uint32_t) j * nt + threadIdx.x;
            const bool live = (uint32_t) j < u && idx < nv;
            wr[j] = live ? formhp_seatrows_wmask(wmask, rseats, s_rbits, idx / per_row) : 0u;
#pragma unroll
            for (int s = 0; s < NP; ++s) {
                a[j][s] = make_uint4(0u, 0u, 0u, 0u);
                if (((wr[j] >> s) & 1u) != 0u) a[j][s] = formhp_ld_cv_v4(q[s] + idx);
            }
        }
#pragma unroll
        for (int j = 0; j < FORMHP_XCHG_UNROLL_MAX; ++j) {
            const uint32_t idx = base + (uint32_t) j * nt + threadIdx.x;
            if ((uint32_t) j < u && idx < nv) {
                if (bf16) {
                    float4 t0 = total[2u * idx], t1 = total[2u * idx + 1u];
#pragma unroll
                    for (int s = 0; s < NP; ++s)  // seat 0, then seat 1, ...: the eager collect_chunk order
                        if (((wr[j] >> s) & 1u) != 0u) formhp_tail_add8(t0, t1, a[j][s]);
                    total[2u * idx] = t0;
                    total[2u * idx + 1u] = t1;
                } else {
                    float4 t = total[idx];
#pragma unroll
                    for (int s = 0; s < NP; ++s)
                        if (((wr[j] >> s) & 1u) != 0u) formhp_tail_add4(t, a[j][s]);
                    total[idx] = t;
                }
            }
        }
    }
}

// Collect (the always-wait form): every seat awaited (formhp_xchg_collect_seats), the verdicts in seat order, then every thread does
// total += p0; total += p1; ... (formhp_xchg_add_pass), and finally threads 0..NP-1 raise the consumed flags (the peers' credit: they may
// overwrite the slot only after it).
template <int NP, class EP>
static __device__ __forceinline__ void formhp_xchg_wait_add_body(const EP& ep, float4* __restrict__ total, int32_t n_rows, int32_t layer, int32_t unroll)
{
    __shared__ uint32_t s_use, s_seq;
    __shared__ int s_skip;
    __shared__ int s_res[NP], s_want[NP];
    __shared__ formhp_u64 s_val[NP], s_el[NP];
    __shared__ uint32_t s_rseats, s_rbits[FORMHP_SEATROWS_MAX], s_gone;
    if (threadIdx.x == (blockDim.x > 1u ? 1u : 0u)) s_gone = *(volatile uint32_t*) &g_formhp_gone;
    formhp_seatrows_take(ep, n_rows, layer, &s_rseats, s_rbits);  // (its barrier hands the word on)
    const uint32_t gone = s_gone;
    if (threadIdx.x == 0) {
        formhp_trace_x(ep.trace, layer, FORMHP_TRACE_WAIT_ENTER);
        volatile formhp_u64* st = ep.d_state;
        uint32_t seq = 0, use = 0;
        formhp_xchg_ids(ep, st[FORMHP_DSTATE_ROUND], layer, &seq, &use);
        s_use = use;
        s_seq = seq;
        for (int s = 0; s < NP; ++s) {
            s_res[s] = 0;
            s_want[s] = ((gone >> s) & 1u) == 0u ? 1 : 0;
            s_val[s] = s_el[s] = 0ull;
        }
        s_skip = (st[FORMHP_DSTATE_ABORT] != 0ull) || n_rows <= 0;
    }
    __syncthreads();
    if (!s_skip) formhp_xchg_collect_seats<NP>(ep, s_use, s_seq, n_rows, s_want, s_res, s_val, s_el, nullptr);
    __syncthreads();
    if (threadIdx.x == 0) {
        volatile formhp_u64* st = ep.d_state;
        bool skip = s_skip != 0;
        if (!skip) skip = formhp_xchg_verdicts<NP>(ep, s_seq, s_res, s_val, s_el);
        s_skip = skip || st[FORMHP_DSTATE_ABORT] != 0ull;
        formhp_trace_x(ep.trace, layer, FORMHP_TRACE_WAIT_OK);
    }
    __syncthreads();  // thread 0's acquires (and the abort word) are ordered before every thread's loads below
    if (!s_skip) formhp_xchg_add_pass<NP>(ep, total, n_rows, unroll, ((1u << NP) - 1u) & ~gone, s_rseats, s_rbits);
    __threadfence_system();
    __syncthreads();
    if (!s_skip) {
        for (int p = (int) threadIdx.x; p < NP; p += (int) blockDim.x)
            if (((gone >> p) & 1u) == 0u) formhp_st_release_sys_u32((uint32_t*) (ep.peer_win[p] + ep.peer_consumed_flag_off), s_use);
    }
    __syncthreads();
    if (threadIdx.x == 0) formhp_trace_x(ep.trace, layer, FORMHP_TRACE_COPY_END);
}

__global__ void __launch_bounds__(FORMHP_XCHG_WAIT_THREADS)
formhp_xchg_wait_add_kernel(FormhpXchgEndpoint ep, float4* __restrict__ total, int32_t n_rows, int32_t layer, int32_t unroll)
{
    formhp_xchg_wait_add_body<2>(ep, total, n_rows, layer, unroll);
}

// ===============================================================================================================
// formhp-peerpipe-1026 (D2a): wait on a PEER only when the layer has lookups in its tier (Basalt dec_moe.hpp: "waits only where the layer
// has entries"; layer time = dense + max over the tiers that HAVE work). The wire protocol is unchanged: every peer still gets a request
// every layer (its device window waits per layer), computes its masked pass (zero lookups = a zero partial) and puts it. What changes is
// the HOST side:
//   put_skip   counts this layer's lookups per seat from the host's tier-map row (tier 1 = seat 0, tier 2 = seat 1, tier 4 = seat 2, ...:
//              formhp_xchg_tier_of_seat; the peers classify with an identical copy, WP11b lockstep), writes the counts to seat_ctl[0..NP); a
//              seat that will not be waited on gets no h payload (ids / w only: the peer classifies them to zero lookups). Before
//              overwriting a seat's request slot it settles the seat's deferred partial (seat_ctl[NP+s] = 1 << 32 | use of the skipped layer):
//              spin on that partial flag (normally long set), then raise the seat's consumed flag -- the credit the skipped wait would have given.
//   wait_add_skip  a seat with count 0 (not the last layer) is not spun on and not added; its pending use goes to seat_ctl[NP+s]. The
//              seen time of every awaited seat is stamped (trace SEAT0_SEEN / SEAT1_SEEN, 0 = skipped) for FORMHP-GRAPHCLOCK's last tier.
// The last layer of a round always waits on every seat (the round ends settled: an eager round in between finds the classic state).
// seat_ctl: VRAM u64[FORMHP_XCHG_SEAT_CTL_WORDS] (two seats) / [FORMHP_XCHGN_SEAT_CTL_WORDS] (N) of the backend, only written by these
// kernels (stream order).
// ===============================================================================================================
#define FORMHP_XCHG_SEAT_CTL_WORDS 4
#define FORMHP_XCHG_TIER_PEER1 1  // formhp_placement.TIER_PEER1 (seat 0)
#define FORMHP_XCHG_TIER_PEER2 2  // formhp_placement.TIER_PEER2 (seat 1)
#define FORMHP_XCHG_TIER_CPU 3    // formhp_placement.TIER_CPU: never a seat's code
#define FORMHP_XCHG_PENDING_BIT (1ull << 32)
#define FORMHP_XCHG_SEAT_GONE (1ull << 63)  // seat_ctl[s] of a seat that is out of the round (g_formhp_gone); a count has 32 bits

// formhp-v100-1106: the tier code of seat s = formhp_placement.peer_tier(s): 1, 2, then 4, 5, ... (3 is the CPU tier).
__host__ __device__ __forceinline__ uint32_t formhp_xchg_tier_of_seat(int s)
{
    return s < 2 ? (uint32_t) FORMHP_XCHG_TIER_PEER1 + (uint32_t) s : (uint32_t) FORMHP_XCHG_TIER_CPU + (uint32_t) (s - 1);
}

// Block-wide lookup counts per seat. red = shared scratch of NP * blockDim u32. Out-of-range ids count nowhere (the prep counts them as
// errors; a clamped lookup is classified by the prep, never by this). Power-of-two blocks reduce as a tree, other sizes (CPU tests) in
// thread 0. Every thread calls it (it holds barriers); the result is in out[0..NP) for all threads after the return. `ram` (block-uniform): the seats for which a lookup in host RAM counts, too
// (g_formhp_ram_seats).
template <int NP>
static __device__ __forceinline__ void formhp_xchg_seat_counts(const int32_t* __restrict__ ids, uint32_t n_ids, const uint8_t* __restrict__ tier_row,
                                                        uint32_t n_experts, uint32_t* red, uint32_t* out, uint32_t ram)
{
    uint32_t c[NP];
#pragma unroll
    for (int s = 0; s < NP; ++s) c[s] = 0u;
    for (uint32_t i = threadIdx.x; i < n_ids; i += blockDim.x) {
        const int32_t e = ids[i];
        if (e >= 0 && (uint32_t) e < n_experts) {
            const uint32_t t = tier_row[e], shared = t == (uint32_t) FORMHP_XCHG_TIER_CPU ? ram : 0u;
#pragma unroll
            for (int s = 0; s < NP; ++s) c[s] += t == formhp_xchg_tier_of_seat(s) ? 1u : (shared >> s) & 1u;
        }
    }
    const uint32_t nt = blockDim.x;
#pragma unroll
    for (int s = 0; s < NP; ++s) red[(uint32_t) s * nt + threadIdx.x] = c[s];
    __syncthreads();
    if ((nt & (nt - 1u)) == 0u) {
        for (uint32_t half = nt / 2u; half > 0u; half /= 2u) {
            if (threadIdx.x < half) {
#pragma unroll
                for (int s = 0; s < NP; ++s) red[(uint32_t) s * nt + threadIdx.x] += red[(uint32_t) s * nt + threadIdx.x + half];
            }
            __syncthreads();
        }
        if (threadIdx.x == 0) {
            for (int s = 0; s < NP; ++s) out[s] = red[(uint32_t) s * nt];
        }
    } else if (threadIdx.x == 0) {
        for (int s = 0; s < NP; ++s) {
            uint32_t a = 0;
            for (uint32_t i = 0; i < nt; ++i) a += red[(uint32_t) s * nt + i];
            out[s] = a;
        }
    }
    __syncthreads();
}

// ---------------------------------------------------------------------------------------------------------------------------------
// S-E1 step 3 / s-e3 C.15 (the decision 8.2b): LENT lookups in the decode window, variant B.
// An expert on LOAN (tier code `lent_code`, formhp_placement.lent_tier) has its slot in the prefill pass's workspace until the return copy lands. The put kernel
// already reads every id and its tier of the layer (formhp_xchg_seat_counts); the same threads now also WAIT for the landing of each LENT id -- a bounded spin on
// land_gen[layer * experts + e] == ret_gen_open (acquire, system scope: both words are host-mapped, written by the copier's job / the commit op) -- and the layer's
// compute then reads the slot like a HOST row (the classify counts a LENT lookup as a host lookup with its slot_of). No new launch; ONE load per layer when the feature
// is off. The configuration is a __device__ global set once at the boot by formhp_xchg_lent_config (cudaMemcpyToSymbol): no endpoint struct, no kernel signature, no
// captured-graph argument byte changes.
// Never silent: ret_gen_open == 0 with a LENT lookup (no return list is open: the commit's strict_lent invariant should have ended the RUN) and a spin past
// spin_max_ns are counted as GIVE-UPS in stats[3]; the host reads them lagged and raises the named DEFECT with a RUN end.
// stats (device-visible u64 [5], atomics): [0] LENT lookups seen  [1] lookups that had to spin  [2] spin ns (sum)  [3] give-ups  [4] longest single spin ns
// ---------------------------------------------------------------------------------------------------------------------------------
typedef struct FormhpLentCfg {
    uint64_t land_gen;      // device-visible u32 [layers * experts]
    uint64_t ret_gen_open;  // device-visible u32: G while return list G is open, 0 = none (written only by the commit op)
    uint64_t stats;         // device-visible u64 [5]
    uint64_t spin_max_ns;   // bound of ONE lookup's wait (0 = 50 ms)
    uint32_t lent_code;     // 0 = the feature is off
    uint32_t experts;
    uint32_t pad_[2];
} FormhpLentCfg;

__device__ FormhpLentCfg g_formhp_lent;
// review N-3 (08.11.): the on/off switch lives in CONSTANT memory (set by formhp_xchg_lent_config next to the struct, read at kernel EXECUTION, so a captured graph sees a
// later change too): the off path of every put start is one constant-cache load (LDC) instead of a system-scope load from device L2 that the thread-0 critical path
// waited for after the counting barrier. The words the active path needs stay in g_formhp_lent and are only read when the switch is on.
__constant__ uint32_t g_formhp_lent_code;

#ifdef FORMHP_HOST_SIM
inline void formhp_lent_atom_add(formhp_u64* p, formhp_u64 v) { __atomic_fetch_add(p, v, __ATOMIC_RELAXED); }
inline void formhp_lent_atom_max(formhp_u64* p, formhp_u64 v)
{
    formhp_u64 cur = __atomic_load_n(p, __ATOMIC_RELAXED);
    while (v > cur && !__atomic_compare_exchange_n(p, &cur, v, true, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
    }
}
#else
__device__ __forceinline__ void formhp_lent_atom_add(formhp_u64* p, formhp_u64 v) { atomicAdd((unsigned long long*) p, (unsigned long long) v); }
__device__ __forceinline__ void formhp_lent_atom_max(formhp_u64* p, formhp_u64 v) { atomicMax((unsigned long long*) p, (unsigned long long) v); }
#endif

// Every thread of the block calls it (it holds a barrier); the block returns when every LENT id of the layer has landed (or was given up on, counted).
static __device__ __forceinline__ void formhp_lent_wait(const int32_t* __restrict__ ids, uint32_t n_ids, const uint8_t* __restrict__ tier_row, uint32_t n_experts,
                                                        int32_t layer)
{
    const uint32_t code = g_formhp_lent_code;
    if (code == 0u) return;
    volatile FormhpLentCfg* vc = &g_formhp_lent;
    FormhpLentCfg c;
    c.land_gen = vc->land_gen;
    c.ret_gen_open = vc->ret_gen_open;
    c.stats = vc->stats;
    c.spin_max_ns = vc->spin_max_ns;
    c.lent_code = code;
    c.experts = vc->experts;
    formhp_u64* stats = (formhp_u64*) (uintptr_t) c.stats;
    const uint32_t want = formhp_ld_acquire_sys_u32((const uint32_t*) (uintptr_t) c.ret_gen_open);
    const formhp_u64 limit = c.spin_max_ns != 0ull ? c.spin_max_ns : 50000000ull;
    for (uint32_t i = threadIdx.x; i < n_ids; i += blockDim.x) {
        const int32_t e = ids[i];
        if (e < 0 || (uint32_t) e >= n_experts || (uint32_t) tier_row[e] != code) continue;
        formhp_lent_atom_add(stats + 0, 1ull);
        if (want == 0u) {                         // a lent lookup with no open return list: nothing will ever land -- counted, never a silent drop
            formhp_lent_atom_add(stats + 3, 1ull);
            continue;
        }
        const uint32_t* lg = (const uint32_t*) (uintptr_t) c.land_gen + (size_t) (uint32_t) layer * c.experts + (uint32_t) e;
        if (formhp_ld_acquire_sys_u32(lg) == want) continue;
        const formhp_u64 t0 = formhp_now_ns();
        bool gave_up = false;
        while (formhp_ld_acquire_sys_u32(lg) != want) {
            if (formhp_now_ns() - t0 > limit) {
                gave_up = true;
                break;
            }
        }
        const formhp_u64 el = formhp_now_ns() - t0;
        formhp_lent_atom_add(stats + 1, 1ull);
        formhp_lent_atom_add(stats + 2, el);
        formhp_lent_atom_max(stats + 4, el);
        if (gave_up) formhp_lent_atom_add(stats + 3, 1ull);
    }
    __syncthreads();
}

// Spin on a seat's partial-arrival flag until it is not older than `use` (own deadline). 0 ok, 1 deadline. Thread-local.
template <class EP>
static __device__ __forceinline__ int formhp_xchg_spin_part(const EP& ep, int seat, uint32_t use, formhp_u64* value, formhp_u64* elapsed)
{
    const uint32_t* flag = (const uint32_t*) (ep.host_win + ep.host_part_flag_off[seat]);
    const formhp_u64 t0 = formhp_now_ns();
    uint32_t v = 0;
    if (formhp_flag_reached(flag, use, &v)) return 0;  // v100-1225: ahead of the floor, as in formhp_xchg_collect_seat
    const formhp_u64 dl = formhp_boot_floor(ep.deadline_ns, ep.d_state);  // formhp-bootwindow-1220: the boot window's floor
    for (;;) {
        if (dl != 0ull && formhp_now_ns() - t0 > dl) {
            v = formhp_ld_acquire_sys_u32(flag);
            if (formhp_serial_not_older(v, use)) return 0;
            *value = v;
            *elapsed = formhp_now_ns() - t0;
            return 1;
        }
        if (formhp_flag_reached(flag, use, &v)) return 0;
    }
}

// Thread 0 of a put: settle every seat's deferred partial (seat order) before its request slot is overwritten, then publish this layer's
// counts. An abort in a settle stops the settles (the round is dead; the abort names that seat).
template <int NP, class EP>
static __device__ __forceinline__ void formhp_xchg_settle_and_count(const EP& ep, formhp_u64* seat_ctl, uint32_t seq, const uint32_t* cnt, uint32_t gone)
{
    volatile formhp_u64* ctl = seat_ctl;
    for (int p = 0; p < NP; ++p) {  // settle a deferred partial before its seat's request slot is overwritten
        if (((gone >> p) & 1u) != 0u) {
            ctl[NP + p] = 0ull;  // (a round ends settled, so there is none; and nobody is there to settle one)
            continue;
        }
        const formhp_u64 pend = ctl[NP + p];
        if ((pend & FORMHP_XCHG_PENDING_BIT) == 0ull) continue;
        formhp_u64 v = 0, el = 0;
        if (formhp_xchg_spin_part(ep, p, (uint32_t) pend, &v, &el) != 0) {
            formhp_xchg_abort(ep, FORMHP_ABORT_DEADLINE_DONE, FORMHP_PARTICIPANT_PEER0 + p, (formhp_u64) seq, v, el);
            break;
        }
        formhp_st_release_sys_u32((uint32_t*) (ep.peer_win[p] + ep.peer_consumed_flag_off), (uint32_t) pend);
        ctl[NP + p] = 0ull;
    }
    for (int p = 0; p < NP; ++p) ctl[p] = ((gone >> p) & 1u) != 0u ? FORMHP_XCHG_SEAT_GONE : (formhp_u64) cnt[p];
    if (gone == 0u) return;
    for (int p = 0; p < NP; ++p)
        if (((gone >> p) & 1u) != 0u && cnt[p] != 0u && ep.d_state[FORMHP_DSTATE_ABORT] == 0ull)
            formhp_xchg_abort(ep, FORMHP_ABORT_PEER_GONE, FORMHP_PARTICIPANT_PEER0 + p, (formhp_u64) seq, (formhp_u64) cnt[p], 0ull);
}

// formhp-devdraft-c-1028: the body is a device function so the fused put+door kernel below runs the identical put.
template <int NP, class EP>
static __device__ __forceinline__ void formhp_xchg_put_skip_body(const EP& ep, const uint4* __restrict__ h, const int32_t* __restrict__ ids,
                                                          const float* __restrict__ w, int32_t n_rows, int32_t layer,
                                                          const uint8_t* __restrict__ tier_row, uint32_t n_experts, formhp_u64* seat_ctl)
{
    __shared__ uint32_t s_seq, s_use;
    __shared__ int s_skip;
    __shared__ uint32_t s_red[NP * FORMHP_XCHG_PUT_THREADS];
    __shared__ uint32_t s_cnt[NP], s_ram, s_gone;
    if (threadIdx.x == (blockDim.x > 1u ? 1u : 0u)) s_gone = *(volatile uint32_t*) &g_formhp_gone;
    if (threadIdx.x == 0) {
        formhp_trace_x(ep.trace, layer, FORMHP_TRACE_STORE_ENTER);
        volatile formhp_u64* st = ep.d_state;
        s_ram = *(volatile uint32_t*) &g_formhp_ram_seats;
        uint32_t seq = 0, use = 0;
        formhp_xchg_ids(ep, st[FORMHP_DSTATE_ROUND], layer, &seq, &use);
        s_seq = seq;
        s_use = use;
        s_skip = (st[FORMHP_DSTATE_ABORT] != 0ull) || n_rows <= 0;
    }
    __syncthreads();
    if (s_skip) return;
    const uint32_t n_ids = (uint32_t) n_rows * ep.topk, gone = s_gone;
    formhp_xchg_seat_counts<NP>(ids, n_ids, tier_row, n_experts, s_red, s_cnt, s_ram & ~gone);
    formhp_lent_wait(ids, n_ids, tier_row, n_experts, layer);   // s-e3 C.15: the layer's LENT lookups wait for their landing (off: one load)
    if (threadIdx.x == 0) {
        formhp_xchg_settle_and_count<NP>(ep, seat_ctl, s_seq, s_cnt, gone);
        s_skip = ep.d_state[FORMHP_DSTATE_ABORT] != 0ull;
    }
    __syncthreads();
    if (s_skip) return;
    const bool last = (formhp_u64) layer + 1ull >= ep.layers_per_round;
    const uint32_t hv = (uint32_t) n_rows * ep.hidden / 8u;  // uint4 = 8 bf16
    const size_t h_bytes = (size_t) n_rows * ep.hidden * 2u;
#pragma unroll
    for (int p = 0; p < NP; ++p) {
        if (((gone >> p) & 1u) != 0u) continue;
        uint8_t* slot = ep.peer_win[p] + ep.peer_req_slot_off;
        if (threadIdx.x == 0) formhp_st_wt_v4(slot, make_uint4(s_seq, formhp_xchg_hdr1(ep), 1u, (uint32_t) n_rows));  // [seq, chunk, n_chunks, rows]
        uint8_t* hdst = slot + FORMHP_XCHG_HEADER_BYTES;
        if (s_cnt[p] != 0u || last) {  // a seat that is not waited on computes nothing: its h is never read for a lookup
            for (uint32_t i = threadIdx.x; i < hv; i += blockDim.x) formhp_st_wt_v4(hdst + 16u * i, h[i]);
        } else if (threadIdx.x == 0 && hv != 0u) {
            formhp_st_wt_v4(hdst, formhp_no_h());
        }
        uint8_t* ids_dst = hdst + h_bytes;
        uint8_t* w_dst = ids_dst + (size_t) n_ids * 4u;
        for (uint32_t i = threadIdx.x; i < n_ids; i += blockDim.x) {
            formhp_st_wt_u32(ids_dst + 4u * i, (uint32_t) ids[i]);
            formhp_st_wt_u32(w_dst + 4u * i, __float_as_uint(w[i]));
        }
    }
    formhp_payload_fence(ep.readback);  // formhp-d2d-1029
    __syncthreads();
    for (int p = (int) threadIdx.x; p < NP; p += (int) blockDim.x) {
        if (((gone >> p) & 1u) != 0u) continue;
        if (formhp_readback_seat(ep.readback, p)) (void) formhp_ld_relaxed_sys_u32((const uint32_t*) (ep.peer_win[p] + ep.peer_req_slot_off));
        formhp_st_release_sys_u32((uint32_t*) (ep.peer_win[p] + ep.peer_req_flag_off), s_use);
    }
    __syncthreads();
    if (threadIdx.x == 0) formhp_trace_x(ep.trace, layer, FORMHP_TRACE_REQ_STORED);
}

__global__ void __launch_bounds__(FORMHP_XCHG_PUT_THREADS)
formhp_xchg_put_skip_kernel(FormhpXchgEndpoint ep, const uint4* __restrict__ h, const int32_t* __restrict__ ids, const float* __restrict__ w,
                            int32_t n_rows, int32_t layer, const uint8_t* __restrict__ tier_row, uint32_t n_experts, formhp_u64* seat_ctl)
{
    formhp_xchg_put_skip_body<2>(ep, h, ids, w, n_rows, layer, tier_row, n_experts, seat_ctl);
}

// ---------------------------------------------------------------------------------------------------------------
// formhp-devdraft-c-1028 (FORMHP-PUTDOOR): put (both peers) + door store (CPU tier) of one MoE layer as ONE launch, two blocks.
// ---------------------------------------------------------------------------------------------------------------
// Block 0 = formhp_xchg_put_skip_body, block 1 = the door store with its credit step (formhp_door_store_credit_kernel's body): the same
// device code, the same inputs, disjoint destinations (the peers' request slots / the host door slot; seat_ctl / door_ctl), so every byte
// written equals the two-launch order. What changes: one graph node per layer instead of two, and the two deferred settles (the previous
// layer's peer partial in put, the previous layer's CPU DONE in the door credit) spin side by side instead of one after the other. The
// blocks never wait for each other (each spins on its own external flag with its own deadline: no co-residency demand, WDSPIN-1023).
// Abort path difference (named): a settle that aborts in one block no longer stops the other block's store when that store already
// passed its own ABORT check -- the round is aborted either way (sticky word, the host raises at the round boundary).
#ifndef FORMHP_HOST_SIM
#define FORMHP_DOOR_BODIES_ONLY 1  // the door .cu TU owns the door kernels; this TU takes the device bodies
#endif
#include "formhp_door_kernels.cuh"

#define FORMHP_PUTDOOR_THREADS 256
static_assert(FORMHP_PUTDOOR_THREADS == FORMHP_XCHG_PUT_THREADS, "the put body's seat count reduction is sized for its block");
static_assert(FORMHP_PUTDOOR_THREADS == FORMHP_DOOR_STORE_THREADS, "the door store runs with its own block size");

template <int NP, class EP>
static __device__ __forceinline__ void formhp_putdoor_skip_body(const EP& xep, const FormhpDoorEndpoint& dep, const uint4* __restrict__ h,
                                                         const int32_t* __restrict__ ids, const float* __restrict__ w, int32_t n_rows, int32_t layer,
                                                         const uint8_t* __restrict__ tier_row, uint32_t n_experts, formhp_u64* seat_ctl,
                                                         const int32_t* __restrict__ door_ids, const float* __restrict__ door_w, formhp_u64* door_ctl)
{
    if (blockIdx.x == 0) {
        formhp_xchg_put_skip_body<NP>(xep, h, ids, w, n_rows, layer, tier_row, n_experts, seat_ctl);
        return;
    }
    if (threadIdx.x == 0) formhp_door_settle(dep, door_ctl);
    __syncthreads();  // a settle that aborted is seen by the body's own ABORT check
    formhp_door_store_body(dep, h, door_ids, door_w, n_rows, layer);
}

__global__ void __launch_bounds__(FORMHP_PUTDOOR_THREADS)
formhp_putdoor_skip_kernel(FormhpXchgEndpoint xep, FormhpDoorEndpoint dep, const uint4* __restrict__ h, const int32_t* __restrict__ ids,
                           const float* __restrict__ w, int32_t n_rows, int32_t layer, const uint8_t* __restrict__ tier_row, uint32_t n_experts,
                           formhp_u64* seat_ctl, const int32_t* __restrict__ door_ids, const float* __restrict__ door_w, formhp_u64* door_ctl)
{
    formhp_putdoor_skip_body<2>(xep, dep, h, ids, w, n_rows, layer, tier_row, n_experts, seat_ctl, door_ids, door_w, door_ctl);
}

// ===============================================================================================================
// formhp-barput-1029: the put and the add of the MoE window as GRID launches (FORMHP-PUTGRID / FORMHP-TAIL).
// ===============================================================================================================
// Measured (formb178d, FORMHP-GRAPHCLOCK, 48 layers a round): put 1.55 ms (bs6) / 0.37 (bs1), add 1.77 / 0.39 -- per layer ~32 / ~37 us at
// bs6 (48 rows x 2560: 240 KiB bf16 per destination). Where it goes (the kernels above, read off the source):
//   put  ONE block of 256 threads (formhp_putdoor_skip_kernel block 0) walks h ONCE PER SEAT: `st.wt.v4` carries a "memory" clobber, so the
//        load of h[i + 256] cannot be issued before the store of h[i] -- every 4 KiB step of the block is one dependent L2 round trip:
//        60 steps a seat x 2 seats = 120 serial steps at bs6 (20 at bs1); block 1 walks h a THIRD time for the door (60 steps). Plus
//        the fixed tail (fence, read-back, flags) ~2-3 us.
//   add  TWO one-block kernels: the peer wait+add (512 threads, 6 serial trips of 5 x 16 B per thread at bs6: p0, p1, total read, total
//        written back) and the door wait+add+cast (512 threads, 6 serial trips: the flagged CPU rows over PCIe, total read AGAIN, written
//        AGAIN, bf16 out). Two graph nodes, two fence+flag tails, and `total` crosses VRAM four times.
// Change (Basalt dec_moe_combine for the structure: a grid over the window's elements that reads the mapped rows in place, ONE combine;
// no int8 arithmetic taken over):
//   FORMHP-PUTGRID  formhp_putgrid_kernel: the fused put+door as a grid. Each thread loads `unroll` vectors of h first, then stores each to
//        every destination of the layer (seat 0, seat 1, the door): h is read once, the L2 round trips are batched, the bytes go out from
//        many SMs. Every byte written equals put_skip + store_credit (same values, same destinations, same flags, same control words).
//   FORMHP-TAIL     formhp_tail_kernel: peer wait + door wait + ONE add pass + bf16 cast as a grid: per element
//        t = total; t += p0 (seat 0 waited); t += p1 (seat 1 waited); t += cpu row or +0.0f; total = t; out = bf16(t)
//        -- the exact sequence of fp32 adds (and roundings) of wait_add_skip followed by wait_add_rows; total crosses VRAM once each way.
// Grid protocol (no co-residency demand): every block takes a TICKET (atomicAdd); ticket 0 is the leader -- it is running when any other
// block holds a ticket, so a follower may wait for it (CUB decoupled look-back's dynamic block ids). The leader alone does what the
// one-block kernels did on thread 0 (seq/use, settles, seat counts, the spins on the external flags with their deadlines, verdicts,
// aborts, d_state, control words, trace stamps) and publishes a GO word (launch number << 8 | status) with a gpu-scope release; the
// followers spin on it in L2. The LAST block to finish (done counter) resets the counters, bumps the launch number and does the tail
// that must follow every block's payload: the request flags (put) / the consumed flags (tail) and the end stamps. Capture: fixed grid per
// bucket (n_rows is baked), static shared memory, the control words live in VRAM (grid_ctl of the backend, zeroed once).
#define FORMHP_GRID_CTL_WORDS 16  // [0, 8) the put grid, [8, 16) the tail
#define FORMHP_GRID_TICKET 0
#define FORMHP_GRID_DONE 1
#define FORMHP_GRID_LAUNCH 2
#define FORMHP_GRID_GO 3
#define FORMHP_PUTGRID_THREADS 256
#define FORMHP_PUTGRID_UNROLL_MAX 8
#define FORMHP_PUTGRID_BLOCKS_MAX 64
#define FORMHP_TAIL_THREADS 256
#define FORMHP_TAIL_UNROLL_MAX 4
#define FORMHP_TAIL_BLOCKS_MAX 256

#ifndef FORMHP_HOST_SIM
__device__ __forceinline__ formhp_u64 formhp_atom_add_gpu_u64(formhp_u64* p, formhp_u64 v)
{
    return (formhp_u64) atomicAdd((unsigned long long*) p, (unsigned long long) v);
}
__device__ __forceinline__ formhp_u64 formhp_ld_acquire_gpu_u64(const formhp_u64* p)
{
    formhp_u64 v;
    asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ void formhp_st_release_gpu_u64(formhp_u64* p, formhp_u64 v)
{
    asm volatile("st.release.gpu.global.u64 [%0], %1;" ::"l"(p), "l"(v) : "memory");
}
__device__ __forceinline__ void formhp_grid_pause() { __nanosleep(64); }
#endif

// Every thread calls it: ticket + launch number of this block, in shared memory.
__device__ __forceinline__ void formhp_grid_enter(formhp_u64* ctl, formhp_u64* s_ticket, formhp_u64* s_launch)
{
    if (threadIdx.x == 0) {
        *s_ticket = formhp_atom_add_gpu_u64(ctl + FORMHP_GRID_TICKET, 1ull);
        *s_launch = ((volatile formhp_u64*) ctl)[FORMHP_GRID_LAUNCH];  // only the last block of THIS launch bumps it, after every block read it
    }
    __syncthreads();
}

// Leader thread: publish the verdicts of this launch. Followers: thread 0 spins until the leader published, returns the status.
// qwen-v100-1223: `rseats` (the put's row seats, FORMHP-SEATROWS) rides in the word's top byte -- one decision for every block of the grid; 0 = the word of before.
// The word: 16 bits the leader hands on (`above`) | the launch's number, 40 bits (ten years of rounds without a pause) | the status byte. The followers get status | above << 8.
#define FORMHP_GRID_LAUNCH_MASK 0xffffffffffull
__device__ __forceinline__ void formhp_grid_publish(formhp_u64* ctl, formhp_u64 launch, uint32_t status, uint32_t above = 0u)
{
    formhp_st_release_gpu_u64(ctl + FORMHP_GRID_GO, ((formhp_u64) (above & 0xffffu) << 48) | (((launch + 1ull) & FORMHP_GRID_LAUNCH_MASK) << 8) | (formhp_u64) (status & 0xffu));
}
__device__ __forceinline__ uint32_t formhp_grid_await(const formhp_u64* ctl, formhp_u64 launch)
{
    for (;;) {
        const formhp_u64 v = formhp_ld_acquire_gpu_u64(ctl + FORMHP_GRID_GO);
        if (((v >> 8) & FORMHP_GRID_LAUNCH_MASK) == ((launch + 1ull) & FORMHP_GRID_LAUNCH_MASK)) return (uint32_t) (v & 0xffu) | ((uint32_t) (v >> 48) << 8);
        formhp_grid_pause();
    }
}

// Every thread calls it after its block's work (and its fence): true in exactly one block, the last one to finish, which has reset the
// counters for the next launch. Block-uniform result.
__device__ __forceinline__ bool formhp_grid_finish(formhp_u64* ctl, int* s_last)
{
    __syncthreads();
    if (threadIdx.x == 0) {
        const formhp_u64 n = formhp_atom_add_gpu_u64(ctl + FORMHP_GRID_DONE, 1ull);
        const bool last = n + 1ull == (formhp_u64) gridDim.x;
        if (last) {
            volatile formhp_u64* c = ctl;
            c[FORMHP_GRID_TICKET] = 0ull;
            c[FORMHP_GRID_DONE] = 0ull;
            c[FORMHP_GRID_LAUNCH] = c[FORMHP_GRID_LAUNCH] + 1ull;
            __threadfence();
        }
        *s_last = last ? 1 : 0;
    }
    __syncthreads();
    return *s_last != 0;
}

// ---------------------------------------------------------------------------------------------------------------
// FORMHP-PUTGRID
// ---------------------------------------------------------------------------------------------------------------
#define FORMHP_PUTGRID_XSTORE 1u  // the peers' request is stored (the put was not drained)
#define FORMHP_PUTGRID_HCOPY0 2u  // seat 0 gets h (it has lookups, or the last layer)
#define FORMHP_PUTGRID_HCOPY1 4u
#define FORMHP_PUTGRID_DSTORE 8u  // the door request is stored
#define FORMHP_PUTGRID_SEATS 0xffu     // the GO word above its status byte: the seats that get only their rows (FORMHP-SEATROWS) ...
#define FORMHP_PUTGRID_RAM_SHIFT 8     // ... and above them those of them that may own experts in host RAM (FORMHP-RAM-SEATS). The bit up here of a seat that does NOT get only its rows: it is gone (FORMHP-SEATS-GONE)
// formhp-v100-1106: seat s's HCOPY bit -- seats 0 / 1 keep 2 / 4, seats 2..5 take 16..128 (DSTORE keeps 8; the GO word carries 8 bits)
__host__ __device__ __forceinline__ uint32_t formhp_putgrid_hcopy_bit(int s) { return s < 2 ? (FORMHP_PUTGRID_HCOPY0 << s) : (16u << (s - 2)); }

template <int NP, class EP>
static __device__ __forceinline__ void formhp_putgrid_body(const EP& xep, const FormhpDoorEndpoint& dep, const uint4* __restrict__ h,
                                                    const int32_t* __restrict__ ids, const float* __restrict__ w, int32_t n_rows, int32_t layer,
                                                    const uint8_t* __restrict__ tier_row, uint32_t n_experts, formhp_u64* seat_ctl,
                                                    const int32_t* __restrict__ door_ids, const float* __restrict__ door_w, formhp_u64* door_ctl,
                                                    formhp_u64* gctl, int32_t unroll, int32_t door_keep)
{
    __shared__ formhp_u64 s_ticket, s_launch;
    __shared__ uint32_t s_go, s_seq;
    __shared__ int s_xskip, s_last;
    __shared__ uint32_t s_red[NP * FORMHP_PUTGRID_THREADS];
    __shared__ uint32_t s_cnt[NP], s_ram;       // s_ram: the leader's reading of g_formhp_ram_seats, for its counts
    __shared__ uint32_t s_ram_here;             // this block's, for its row table: a guess where the leader's differs
    __shared__ int s_drow[FORMHP_DOOR_ROWS_MAX];
    __shared__ uint32_t s_rbits[FORMHP_SEATROWS_MAX], s_rcfg;
    __shared__ uint32_t s_gone;                 // the leader's reading of g_formhp_gone is the grid's (the GO word)
    if (threadIdx.x == (blockDim.x > 2u ? 2u : 0u)) s_gone = *(volatile uint32_t*) &g_formhp_gone;  // beside the ticket, whose barrier hands it on
    __shared__ FormhpDoorEarly s_early;  // v100-1224: what the door's settle will want to know, asked for ahead
    // qwen-v100-1223 (FORMHP-SEATROWS): the switch's word, once a block, beside thread 0's ticket; the barrier in there hands both on
    const bool rarm = g_formhp_seatrows_armed != 0u && n_rows > 0 && n_rows <= FORMHP_SEATROWS_MAX;
    if (rarm && threadIdx.x == (blockDim.x > 1u ? 1u : 0u)) {
        s_rcfg = *(volatile uint32_t*) &g_formhp_seatrows;
        s_ram_here = *(volatile uint32_t*) &g_formhp_ram_seats;
    }
    formhp_grid_enter(gctl, &s_ticket, &s_launch);
    const int door_t = blockDim.x > 32 ? 32 : 0;  // the door settle's thread; 0 = after the peers' settle in the same thread (the serial order)
    uint32_t ways = 0u;                  // of the door's thread
    if (s_ticket == 0ull && (int) threadIdx.x == door_t) {
        ways = *(volatile uint32_t*) &g_formhp_ways;
        formhp_door_settle_ask(dep, door_ctl, &s_early);
    }
    // the door rows whose h the CPU reads (FORMHP-PUTGRID door_keep): rows < door_keep always (the CPU's warm predictor, where one is installed, reads the first
    // kWarmMaxTok rows of every request, formhp_nvfp4_avx2.cpp), every other row only with a CPU-tier id (tier_run reads x[r] only for
    // rows with an id >= 0). door_keep < 0 = every row (the byte-identical door slot). A row that is not stored says so where it would begin (formhp_no_h, below):
    // tier_run looks there before it computes with a row, and ends the round by name where it finds that.
    for (int32_t r = (int32_t) threadIdx.x; r < n_rows && r < FORMHP_DOOR_ROWS_MAX; r += (int32_t) blockDim.x) {
        int need = (door_keep < 0 || r < door_keep) ? 1 : 0;
        for (uint32_t j = 0; j < dep.geom.topk && !need; ++j) need = door_ids[(size_t) r * dep.geom.topk + j] >= 0 ? 1 : 0;
        s_drow[r] = need;
    }
    // qwen-v100-1223 (FORMHP-SEATROWS): the seats that get only their rows. The LEADER's reading is the grid's (the GO word); a follower makes its row table while it waits for that word
    const uint32_t rcfg = rarm ? s_rcfg & ((1u << NP) - 1u) : 0u;
    if (s_ticket == 0ull) {
        // ---- leader: formhp_xchg_put_skip_body's head, then formhp_door_store_credit_kernel's settle + the store body's checks ----
        if (threadIdx.x == 0) {
            formhp_trace_x(xep.trace, layer, FORMHP_TRACE_STORE_ENTER);
            volatile formhp_u64* st = xep.d_state;
            uint32_t seq = 0, use = 0;
            s_ram = *(volatile uint32_t*) &g_formhp_ram_seats;
            formhp_xchg_ids(xep, st[FORMHP_DSTATE_ROUND], layer, &seq, &use);
            s_seq = seq;
            s_xskip = (st[FORMHP_DSTATE_ABORT] != 0ull) || n_rows <= 0;
        }
        __syncthreads();
        const bool x_entry = s_xskip == 0;  // block-uniform
        if (x_entry) formhp_xchg_seat_counts<NP>(ids, (uint32_t) n_rows * xep.topk, tier_row, n_experts, s_red, s_cnt, s_ram & ~s_gone);
        if (x_entry) formhp_lent_wait(ids, (uint32_t) n_rows * xep.topk, tier_row, n_experts, layer);   // s-e3 C.15 (block-uniform branch)
        if (x_entry && rcfg != 0u) {  // the ids and their tiers are in this block's L1 (the count above read them)
            formhp_seatrows_of<NP>(ids, (uint32_t) n_rows, xep.topk, tier_row, n_experts, s_rbits, s_ram_here & rcfg);
            for (int32_t r = (int32_t) threadIdx.x; r < n_rows; r += (int32_t) blockDim.x) g_formhp_seatrows_bits[r] = s_rbits[r];
        }
        if (threadIdx.x == 0 && x_entry) {
            formhp_xchg_settle_and_count<NP>(xep, seat_ctl, s_seq, s_cnt, s_gone);
            s_xskip = xep.d_state[FORMHP_DSTATE_ABORT] != 0ull;
        }
        if ((int) threadIdx.x == door_t) {
            const bool late = (ways & FORMHP_WAYS_DOOR_LATE) != 0u;
            formhp_door_settle(dep, door_ctl, late ? nullptr : &s_early);
#if FORMHP_CAN_ASK
            if (late && ((const volatile FormhpDoorEarly*) &s_early)->seq != 0ull) formhp_asked_wait();  // what was asked for has long arrived; nobody uses it
#endif
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            formhp_trace(dep, layer, FORMHP_TRACE_STORE_ENTER, formhp_now_ns());
            volatile formhp_u64* st = dep.d_state;
            const formhp_u64 dseq = formhp_door_seq(st[FORMHP_DSTATE_ROUND], (formhp_u64) layer, dep.layers_per_round);
            int dskip = st[FORMHP_DSTATE_ABORT] != 0ull;
            if (!dskip && (n_rows < 0 || (uint32_t) n_rows > dep.geom.max_rows)) {
                formhp_door_abort(dep, FORMHP_ABORT_OVERFLOW, dseq, (formhp_u64*) formhp_door_req_word(dep.door), dseq, (formhp_u64) n_rows, 0ull);
                dskip = 1;
            }
            const bool last = (formhp_u64) layer + 1ull >= xep.layers_per_round;
            uint32_t status = 0u;
            if (s_xskip == 0) {
                status |= FORMHP_PUTGRID_XSTORE;
                for (int s = 0; s < NP; ++s)
                    if ((s_cnt[s] != 0u || last) && ((s_gone >> s) & 1u) == 0u) status |= formhp_putgrid_hcopy_bit(s);
            }
            if (!dskip) status |= FORMHP_PUTGRID_DSTORE;
            const uint32_t rs = s_xskip == 0 ? rcfg & ~s_gone : 0u;
            if (rs != 0u) {  // for the adders: whose request the row bits belong to (written before the tail of this layer can run: stream order)
                volatile formhp_u64* rst = g_formhp_seatrows_stamp;
                rst[1] = (formhp_u64) rs;
                rst[0] = FORMHP_SEATROWS_VALID | (formhp_u64) s_seq;
            }
            // the seats that get only their rows, and which of them may own experts in host RAM: one table in every block; and the seats that are gone
            const uint32_t rows_word = rs | (((s_ram_here & rs) | (s_gone & ((1u << NP) - 1u))) << FORMHP_PUTGRID_RAM_SHIFT);
            s_go = status | (rows_word << 8);
            formhp_grid_publish(gctl, s_launch, status, rows_word);
            formhp_trace(dep, layer, FORMHP_TRACE_PUT_GO, formhp_now_ns());  // formhp-d2d-1029: lead part of the put ends
        }
        __syncthreads();
    } else {
        const uint32_t ram_here = rcfg != 0u ? s_ram_here & rcfg : 0u;
        if (rcfg != 0u) formhp_seatrows_of<NP>(ids, (uint32_t) n_rows, xep.topk, tier_row, n_experts, s_rbits, ram_here);
        if (threadIdx.x == 0) s_go = formhp_grid_await(gctl, s_launch);
        __syncthreads();
        const uint32_t rows_go = (s_go >> 8) & FORMHP_PUTGRID_SEATS, above = s_go >> (8 + FORMHP_PUTGRID_RAM_SHIFT);
        const uint32_t ram_go = above & rows_go;
        if (rows_go != 0u && (rcfg == 0u || ram_go != (ram_here & ~(above & ~rows_go))))
            formhp_seatrows_of<NP>(ids, (uint32_t) n_rows, xep.topk, tier_row, n_experts, s_rbits, ram_go);  // the words came between the leader's reading and ours
    }
    const uint32_t go = s_go;
    const uint32_t rseats = (go >> 8) & FORMHP_PUTGRID_SEATS;  // FORMHP-SEATROWS: these seats get only the rows of s_rbits
    const uint32_t gone = (go >> (8 + FORMHP_PUTGRID_RAM_SHIFT)) & ~rseats;  // FORMHP-SEATS-GONE: these get nothing
    const bool xs = (go & FORMHP_PUTGRID_XSTORE) != 0u;
    uint32_t cmask = 0u;  // the seats that get h
#pragma unroll
    for (int s = 0; s < NP; ++s)
        if (xs && (go & formhp_putgrid_hcopy_bit(s)) != 0u) cmask |= 1u << s;
    const bool ds = (go & FORMHP_PUTGRID_DSTORE) != 0u;
    volatile formhp_u64* st = xep.d_state;
    uint32_t seq = 0, use = 0;
    formhp_xchg_ids(xep, st[FORMHP_DSTATE_ROUND], layer, &seq, &use);
    const formhp_u64 dseq = formhp_door_seq(((volatile formhp_u64*) dep.d_state)[FORMHP_DSTATE_ROUND], (formhp_u64) layer, dep.layers_per_round);
    uint8_t* dslot = dep.door + formhp_geom_req_slot_off(&dep.geom, dseq);
    const uint32_t nrow = n_rows > 0 ? (uint32_t) n_rows : 0u;
    const uint32_t hv = nrow * xep.hidden / 8u;  // uint4 = 8 bf16
    const size_t h_bytes = (size_t) nrow * xep.hidden * 2u;
    const uint32_t x_words = nrow * dep.geom.hidden / 2u;  // the door's bf16 pairs
    const uint32_t x_vec = x_words / 4u;
    uint8_t* hdst[NP];
#pragma unroll
    for (int s = 0; s < NP; ++s) hdst[s] = xep.peer_win[s] + xep.peer_req_slot_off + FORMHP_XCHG_HEADER_BYTES;
    if (s_ticket == 0ull && threadIdx.x == 0) {
        if (xs)
            for (int p = 0; p < NP; ++p) {
                if (((gone >> p) & 1u) != 0u) continue;
                formhp_st_wt_v4(xep.peer_win[p] + xep.peer_req_slot_off, make_uint4(seq, formhp_xchg_hdr1(xep), 1u, nrow));  // [seq, chunk, n_chunks, rows]
                if ((((cmask | rseats) >> p) & 1u) == 0u && hv != 0u) formhp_st_wt_v4(hdst[p], formhp_no_h());  // (a seat that gets only its rows has a mark on every other one)
            }
        if (ds) {
            formhp_u64* trailer = (formhp_u64*) (dslot + formhp_geom_req_trailer_off(&dep.geom));
            formhp_st_relaxed_sys(trailer + FORMHP_TRAILER_NROWS_WORD, (formhp_u64) nrow);
            formhp_st_relaxed_sys(trailer + FORMHP_TRAILER_STAMP_WORD, dseq);
        }
    }
    if (s_ticket == 0ull && ds)  // the rows the CPU was not sent
        for (uint32_t r = threadIdx.x; r < nrow; r += blockDim.x)
            if (!s_drow[r]) formhp_st_wt_v4(dslot + (size_t) r * dep.geom.hidden * 2u, formhp_no_h());
    if (s_ticket == 0ull && xs && rseats != 0u) {  // FORMHP-SEATROWS' line reads the sums; one writer, the leader, beside its payload (no store waits for them)
        for (uint32_t r = threadIdx.x; r < nrow; r += blockDim.x) {
            uint32_t sent = 0u;
#pragma unroll
            for (int s = 0; s < NP; ++s) sent += ((s_rbits[r] & rseats) >> s) & 1u;
            if (sent != 0u) (void) formhp_atom_add_gpu_u64(g_formhp_seatrows_stats + 2, (formhp_u64) sent);
        }
        if (threadIdx.x == 0) {
            uint32_t k = 0u;
#pragma unroll
            for (int s = 0; s < NP; ++s) k += (rseats >> s) & 1u;
            (void) formhp_atom_add_gpu_u64(g_formhp_seatrows_stats + 0, 1ull);
            (void) formhp_atom_add_gpu_u64(g_formhp_seatrows_stats + 1, (formhp_u64) nrow * k);
        }
    }
    // ---- payload: h once from VRAM, `u` loads in flight per thread, then every destination of the layer ---------------------------------
    const uint32_t gt = blockIdx.x * blockDim.x + threadIdx.x, gs = gridDim.x * blockDim.x;
    const uint32_t u = (unroll < 1) ? 1u : (unroll > FORMHP_PUTGRID_UNROLL_MAX ? (uint32_t) FORMHP_PUTGRID_UNROLL_MAX : (uint32_t) unroll);
    const uint32_t nx = cmask != 0u ? hv : 0u, nd = ds ? x_vec : 0u;
    const uint32_t nv = nx > nd ? nx : nd;
    const uint32_t per_row = xep.hidden / 8u;
    for (uint32_t i0 = gt; i0 < nv; i0 += gs * u) {
        uint4 v[FORMHP_PUTGRID_UNROLL_MAX];
#pragma unroll
        for (int j = 0; j < FORMHP_PUTGRID_UNROLL_MAX; ++j) {
            const uint32_t idx = i0 + (uint32_t) j * gs;
            v[j] = make_uint4(0u, 0u, 0u, 0u);
            if ((uint32_t) j < u && idx < nv) v[j] = h[idx];
        }
#pragma unroll
        for (int j = 0; j < FORMHP_PUTGRID_UNROLL_MAX; ++j) {
            const uint32_t idx = i0 + (uint32_t) j * gs;
            if ((uint32_t) j < u && idx < nv) {
                const uint32_t cm = idx < hv ? (rseats == 0u ? cmask : cmask & (s_rbits[idx / per_row] | ~rseats)) : 0u;
#pragma unroll
                for (int s = 0; s < NP; ++s)  // seat 0, seat 1, ..., then the door (the store order of the two-seat kernel)
                    if (((cm >> s) & 1u) != 0u) formhp_st_wt_v4(hdst[s] + 16u * idx, v[j]);
                if (ds && idx < x_vec && s_drow[(8u * idx) / dep.geom.hidden]) formhp_st_wt_v4(dslot + 16u * idx, v[j]);
            }
        }
    }
    if (ds)
        for (uint32_t i = 4u * x_vec + gt; i < x_words; i += gs)
            if (s_drow[(2u * i) / dep.geom.hidden]) formhp_st_wt_u32(dslot + 4u * i, ((const uint32_t*) h)[i]);
    if (xs) {
        const uint32_t n_ids = nrow * xep.topk;
        for (int p = 0; p < NP; ++p) {
            if (((gone >> p) & 1u) != 0u) continue;
            uint8_t* ids_dst = hdst[p] + h_bytes;
            uint8_t* w_dst = ids_dst + (size_t) n_ids * 4u;
            const bool marks = ((rseats >> p) & 1u) != 0u;
            for (uint32_t i = gt; i < n_ids; i += gs) {
                uint32_t wb = __float_as_uint(w[i]);
                if (marks && i % xep.topk == 0u && ((s_rbits[i / xep.topk] >> p) & 1u) == 0u) wb = FORMHP_SEATROWS_NOT_SENT;
                formhp_st_wt_u32(ids_dst + 4u * i, (uint32_t) ids[i]);
                formhp_st_wt_u32(w_dst + 4u * i, wb);
            }
        }
    }
    if (ds) {
        uint8_t* ids_dst = dslot + formhp_geom_req_ids_off(&dep.geom);
        uint8_t* w_dst = dslot + formhp_geom_req_w_off(&dep.geom);
        const uint32_t n_ids = nrow * dep.geom.topk;
        for (uint32_t i = gt; i < n_ids; i += gs) {
            formhp_st_wt_u32(ids_dst + 4u * i, (uint32_t) door_ids[i]);
#ifdef FORMHP_PUTGRID_MUTANT
            formhp_st_wt_u32(w_dst + 4u * i, __float_as_uint(w[i]) + 0u * __float_as_uint(door_w[i]));  // MUTANT (CPU tests only): the peers' weights
#else
            formhp_st_wt_u32(w_dst + 4u * i, __float_as_uint(door_w[i]));
#endif
        }
    }
    formhp_payload_fence(xep.readback);  // every payload ordered before the done count (formhp-d2d-1029: once per block with FENCE_ONCE)
    if (formhp_grid_finish(gctl, &s_last)) {
        // the last block: every block's payload is fenced and counted -> read-back fence + flag per seat, REQ of the door
        if (threadIdx.x == 0) formhp_trace(dep, layer, FORMHP_TRACE_PUT_PAYLOAD, formhp_now_ns());  // formhp-d2d-1029: payload part ends
        if (xs)
            for (int p = (int) threadIdx.x; p < NP; p += (int) blockDim.x) {
                if (((gone >> p) & 1u) != 0u) continue;
                if (formhp_readback_seat(xep.readback, p)) (void) formhp_ld_relaxed_sys_u32((const uint32_t*) (xep.peer_win[p] + xep.peer_req_slot_off));
                formhp_st_release_sys_u32((uint32_t*) (xep.peer_win[p] + xep.peer_req_flag_off), use);
            }
        if (ds && (int) threadIdx.x == (blockDim.x > 64 ? 64 : 0)) formhp_st_release_sys(formhp_door_req_word(dep.door), dseq);  // payload -> release -> flag
        __syncthreads();
        if (threadIdx.x == 0) {
            if (xs) formhp_trace_x(xep.trace, layer, FORMHP_TRACE_REQ_STORED);
            if (ds) formhp_trace(dep, layer, FORMHP_TRACE_REQ_STORED, formhp_now_ns());
        }
    }
}

__global__ void __launch_bounds__(FORMHP_PUTGRID_THREADS)
formhp_putgrid_kernel(FormhpXchgEndpoint xep, FormhpDoorEndpoint dep, const uint4* __restrict__ h, const int32_t* __restrict__ ids,
                      const float* __restrict__ w, int32_t n_rows, int32_t layer, const uint8_t* __restrict__ tier_row, uint32_t n_experts,
                      formhp_u64* seat_ctl, const int32_t* __restrict__ door_ids, const float* __restrict__ door_w, formhp_u64* door_ctl,
                      formhp_u64* gctl, int32_t unroll, int32_t door_keep)
{
    formhp_putgrid_body<2>(xep, dep, h, ids, w, n_rows, layer, tier_row, n_experts, seat_ctl, door_ids, door_w, door_ctl, gctl, unroll, door_keep);
}

// ---------------------------------------------------------------------------------------------------------------
// FORMHP-TAIL
// ---------------------------------------------------------------------------------------------------------------
#define FORMHP_TAIL_XADD 1u   // the peers' verdict passed: add the wanted seats
#define FORMHP_TAIL_DREAD 2u  // the door answered (not deferred, not aborted): read the flagged CPU rows
#define FORMHP_TAIL_WANT0 4u  // seat s is wanted: FORMHP_TAIL_WANT0 << s (seats 0 / 1: 4 / 8, up to seat 5: 128)
#define FORMHP_TAIL_WANT1 8u

// One element group = 8 consecutive floats of one row (hidden % 8 == 0): 2 float4 of total, 1 (bf16 wire) or 2 (fp32 wire) uint4 per
// seat, 2 uint4 of the CPU response, 2 uint2 of the bf16 output. wmask = the wanted seats (bit s = seat s).
// v100-1224 (FORMHP-TAIL-SHARED): more = the shared expert's update, BF16 [n_rows, hidden], or null: added first, where the host's own kernel added it before (the same order of the sum).
template <bool BF16, int NP, int UMAX, class EP>
static __device__ __forceinline__ void formhp_tail_add_pass(const EP& xep, const uint4* __restrict__ resp, const int* s_row, float4* __restrict__ total,
                                                     uint2* __restrict__ out, uint32_t n_rows, uint32_t u, uint32_t wmask, bool dread, uint32_t rseats, const uint32_t* s_rbits,
                                                     const uint4* __restrict__ more)
{
    const uint32_t per_row = xep.hidden / 8u;
    const uint32_t n8 = n_rows * per_row;
    const uint4* q[NP];
#pragma unroll
    for (int s = 0; s < NP; ++s) q[s] = (const uint4*) (xep.host_win + xep.host_part_slot_off[s] + FORMHP_XCHG_HEADER_BYTES);
    constexpr int NW = BF16 ? 1 : 2;  // uint4 per seat per group
    const uint32_t nt = blockDim.x, step = nt * u;
    for (uint32_t base = blockIdx.x * step; base < n8; base += gridDim.x * step) {
        uint4 a[UMAX][NP][NW], c[UMAX][2], m[UMAX];
        uint32_t wr[UMAX];  // the seats that have this group's row (FORMHP-SEATROWS)
#pragma unroll
        for (int j = 0; j < UMAX; ++j) {
            const uint32_t g = base + (uint32_t) j * nt + threadIdx.x;
            const bool live = (uint32_t) j < u && g < n8;
            wr[j] = live ? formhp_seatrows_wmask(wmask, rseats, s_rbits, g / per_row) : 0u;
#pragma unroll
            for (int k = 0; k < NW; ++k) {
#pragma unroll
                for (int s = 0; s < NP; ++s) {
                    a[j][s][k] = make_uint4(0u, 0u, 0u, 0u);
                    if (((wr[j] >> s) & 1u) != 0u) a[j][s][k] = formhp_ld_cv_v4(q[s] + (size_t) NW * g + k);
                }
            }
            m[j] = make_uint4(0u, 0u, 0u, 0u);
            if (live && more != nullptr) m[j] = more[g];
            c[j][0] = make_uint4(0u, 0u, 0u, 0u);  // +0.0f: the CPU tier's value of a row without a CPU-tier lookup
            c[j][1] = make_uint4(0u, 0u, 0u, 0u);
            if (live && dread && s_row[g / per_row] != 0) {
                c[j][0] = formhp_ld_cv_v4(resp + 2u * g);
                c[j][1] = formhp_ld_cv_v4(resp + 2u * g + 1u);
            }
        }
#pragma unroll
        for (int j = 0; j < UMAX; ++j) {
            const uint32_t g = base + (uint32_t) j * nt + threadIdx.x;
            if ((uint32_t) j < u && g < n8) {
                float4 t0 = total[2u * g], t1 = total[2u * g + 1u];
                if (more != nullptr) formhp_tail_add8(t0, t1, m[j]);
#pragma unroll
                for (int s = 0; s < NP; ++s) {  // seat 0, then seat 1, ...: the eager collect_chunk order
                    if (((wr[j] >> s) & 1u) == 0u) continue;
                    if constexpr (BF16) {
                        formhp_tail_add8(t0, t1, a[j][s][0]);
                    } else {
                        formhp_tail_add4(t0, a[j][s][0]);
                        formhp_tail_add4(t1, a[j][s][NW - 1]);
                    }
                }
                formhp_tail_add4(t0, c[j][0]);  // then the CPU tier (wait_add_rows: total + response row or + 0.0f)
                formhp_tail_add4(t1, c[j][1]);
#ifdef FORMHP_TAIL_MUTANT
                formhp_tail_add4(t0, c[j][0]);  // MUTANT (CPU tests only): the CPU term counted TWICE -- a real error, far outside the tolerance (a sum ORDER no longer is one)
                formhp_tail_add4(t1, c[j][1]);
#endif
                total[2u * g] = t0;
                total[2u * g + 1u] = t1;
                if (out != nullptr) {
                    out[2u * g] = make_uint2((uint32_t) formhp_f32_to_bf16_bits(t0.x) | ((uint32_t) formhp_f32_to_bf16_bits(t0.y) << 16),
                                             (uint32_t) formhp_f32_to_bf16_bits(t0.z) | ((uint32_t) formhp_f32_to_bf16_bits(t0.w) << 16));
                    out[2u * g + 1u] = make_uint2((uint32_t) formhp_f32_to_bf16_bits(t1.x) | ((uint32_t) formhp_f32_to_bf16_bits(t1.y) << 16),
                                                  (uint32_t) formhp_f32_to_bf16_bits(t1.z) | ((uint32_t) formhp_f32_to_bf16_bits(t1.w) << 16));
                }
            }
        }
    }
}

template <int NP, int UMAX = FORMHP_TAIL_UNROLL_MAX, class EP>  // UMAX: groups a thread can have under way in the add pass (its registers); took: {ticket, launch} of a block formhp_tail_quick has entered
static __device__ __forceinline__ void formhp_tail_body(const EP& xep, const FormhpDoorEndpoint& dep, float4* __restrict__ total, uint2* __restrict__ out,
                                                 const int32_t* __restrict__ cpu_slots, int32_t topk, int32_t n_rows, int32_t layer, int32_t unroll,
                                                 formhp_u64* seat_ctl, const long long* n_cold, formhp_u64* door_ctl, formhp_u64* tctl, const uint4* __restrict__ more,
                                                 const formhp_u64* took = nullptr)
{
    __shared__ formhp_u64 s_ticket, s_launch;
    __shared__ uint32_t s_use, s_seq, s_go;
    __shared__ int s_skip, s_last;
    __shared__ int s_res[NP], s_want[NP];
    __shared__ formhp_u64 s_val[NP], s_el[NP], s_seen[NP];
    __shared__ int s_row[FORMHP_DOOR_ROWS_MAX];
    __shared__ uint32_t s_rseats, s_rbits[FORMHP_SEATROWS_MAX];
    if (took == nullptr) {
        formhp_grid_enter(tctl, &s_ticket, &s_launch);
    } else {
        if (threadIdx.x == 0) {
            s_ticket = took[0];
            s_launch = took[1];
        }
        __syncthreads();
    }
    formhp_door_row_mask(s_row, cpu_slots, topk, n_rows, true);  // which rows CAN be non-zero; whether the door is read is the leader's verdict
    formhp_seatrows_take(xep, n_rows, layer, &s_rseats, s_rbits);
    if (s_ticket == 0ull) {
        uint32_t gone = 0u;  // thread 0's: the seats the put has left out (FORMHP-SEATS-GONE)
        // ---- leader: formhp_xchg_wait_add_skip_kernel's waits and verdicts, then formhp_door_wait_add_rows_kernel's -------------------
        if (threadIdx.x == 0) {
            formhp_trace_x(xep.trace, layer, FORMHP_TRACE_WAIT_ENTER);
            volatile formhp_u64* st = xep.d_state;
            volatile formhp_u64* ctl = seat_ctl;
            uint32_t seq = 0, use = 0;
            formhp_xchg_ids(xep, st[FORMHP_DSTATE_ROUND], layer, &seq, &use);
            s_use = use;
            s_seq = seq;
            for (int s = 0; s < NP; ++s) {
                s_res[s] = 0;
                s_val[s] = s_el[s] = s_seen[s] = 0ull;
            }
            s_skip = (st[FORMHP_DSTATE_ABORT] != 0ull) || n_rows <= 0;
            const bool last = (formhp_u64) layer + 1ull >= xep.layers_per_round;
            for (int s = 0; s < NP; ++s) {
                const formhp_u64 c = ctl[s];
                if (c == FORMHP_XCHG_SEAT_GONE) gone |= 1u << s;
                s_want[s] = c != FORMHP_XCHG_SEAT_GONE && (last || c != 0ull) ? 1 : 0;
            }
        }
        __syncthreads();
        if (!s_skip) formhp_xchg_collect_seats<NP>(xep, s_use, s_seq, n_rows, s_want, s_res, s_val, s_el, s_seen);
        __syncthreads();
        if (threadIdx.x == 0) {
            volatile formhp_u64* st = xep.d_state;
            bool skip = s_skip != 0;
            if (!skip) skip = formhp_xchg_verdicts<NP>(xep, s_seq, s_res, s_val, s_el);
            if (!skip) {  // the skipped seats' partials are settled by the next put (credit), never later than the round's last layer
                volatile formhp_u64* ctl = seat_ctl;
                for (int seat = 0; seat < NP; ++seat)
                    if (!s_want[seat] && ((gone >> seat) & 1u) == 0u) ctl[NP + seat] = FORMHP_XCHG_PENDING_BIT | (formhp_u64) s_use;
            }
            const bool xskip = skip || st[FORMHP_DSTATE_ABORT] != 0ull;
            formhp_trace_x(xep.trace, layer, FORMHP_TRACE_WAIT_OK);
            if (xep.trace != nullptr) {  // 0 = not waited on (no entries) / drained
                xep.trace[(size_t) layer * FORMHP_TRACE_STRIDE + FORMHP_TRACE_SEAT0_SEEN] = xskip ? 0ull : s_seen[0];
                xep.trace[(size_t) layer * FORMHP_TRACE_STRIDE + FORMHP_TRACE_SEAT1_SEEN] = xskip ? 0ull : formhp_xchg_seen_rest<NP>(s_seen);
                xep.trace[(size_t) layer * FORMHP_TRACE_STRIDE + FORMHP_TRACE_SEATS_STAMPED] = 1ull;
            }
            formhp_xchg_seat_stamps<NP>(xep, layer, xskip, s_seen);  // formhp-roundclock-1107: N > 2 only (legacy: compiled out)
            // the peer half has no copy of its own any more: its COPY_END and the door's WAIT_ENTER are the same moment (GRAPHCLOCK `add`
            // = the one add pass, D.COPY_END - D.WAIT_OK)
            const formhp_u64 t_x = formhp_now_ns();
            if (xep.trace != nullptr) xep.trace[(size_t) layer * FORMHP_TRACE_STRIDE + FORMHP_TRACE_COPY_END] = t_x;
            formhp_trace(dep, layer, FORMHP_TRACE_WAIT_ENTER, t_x);
            volatile formhp_u64* dst = dep.d_state;
            const bool defer = n_cold != nullptr && *(const volatile long long*) n_cold == 0ll && (formhp_u64) layer + 1ull < dep.layers_per_round &&
                               dst[FORMHP_DSTATE_ABORT] == 0ull;
            if (defer) {
                volatile formhp_u64* dctl = door_ctl;
                dctl[1] = (formhp_u64) n_rows;
                dctl[0] = (formhp_u64) layer + 1ull;
            } else {
                formhp_door_wait_body(dep, FORMHP_ROLE_PRODUCER, layer, n_rows);
            }
            formhp_trace(dep, layer, FORMHP_TRACE_WAIT_OK, formhp_now_ns());
            formhp_trace(dep, layer, FORMHP_TRACE_DOOR_SKIPPED, defer ? 1ull : 0ull);
            const bool dread = !defer && dst[FORMHP_DSTATE_ABORT] == 0ull;
            uint32_t status = 0u;
            if (!xskip) status |= FORMHP_TAIL_XADD;
            if (dread) status |= FORMHP_TAIL_DREAD;
            for (int s = 0; s < NP; ++s)
                if (s_want[s]) status |= FORMHP_TAIL_WANT0 << s;
            s_go = status;
            formhp_grid_publish(tctl, s_launch, status);
        }
        __syncthreads();
    } else {
        if (threadIdx.x == 0) s_go = formhp_grid_await(tctl, s_launch);
        __syncthreads();
    }
    const uint32_t go = s_go;
    const bool xadd = (go & FORMHP_TAIL_XADD) != 0u, dread = (go & FORMHP_TAIL_DREAD) != 0u;
    const uint32_t wmask = xadd ? (go / FORMHP_TAIL_WANT0) & ((1u << NP) - 1u) : 0u;
    const formhp_u64 dseq = formhp_door_seq(((volatile formhp_u64*) dep.d_state)[FORMHP_DSTATE_ROUND], (formhp_u64) layer, dep.layers_per_round);
    const uint4* resp = (const uint4*) (dep.door + formhp_geom_resp_slot_off(&dep.geom, dseq));
    const uint32_t nrow = n_rows > 0 ? (uint32_t) n_rows : 0u;
    const uint32_t u = (unroll < 1) ? 1u : (unroll > UMAX ? (uint32_t) UMAX : (uint32_t) unroll);
    if (xep.part_bytes == 2u)
        formhp_tail_add_pass<true, NP, UMAX>(xep, resp, s_row, total, out, nrow, u, wmask, dread, s_rseats, s_rbits, more);
    else
        formhp_tail_add_pass<false, NP, UMAX>(xep, resp, s_row, total, out, nrow, u, wmask, dread, s_rseats, s_rbits, more);
    __threadfence_system();  // every thread: its partial reads are done (their values are summed) before the done count
    if (formhp_grid_finish(tctl, &s_last)) {
        // the last block: no block reads a partial any more -> the peers' credit (consumed flags, seat order as before), the end stamp
        if (xadd) {
            uint32_t seq = 0, use = 0;
            formhp_xchg_ids(xep, ((volatile formhp_u64*) xep.d_state)[FORMHP_DSTATE_ROUND], layer, &seq, &use);
            for (int p = (int) threadIdx.x; p < NP; p += (int) blockDim.x)
                if ((go & (FORMHP_TAIL_WANT0 << p)) != 0u)
                    formhp_st_release_sys_u32((uint32_t*) (xep.peer_win[p] + xep.peer_consumed_flag_off), use);
        }
        __syncthreads();
        if (threadIdx.x == 0) formhp_trace(dep, layer, FORMHP_TRACE_COPY_END, formhp_now_ns());
    }
}

__global__ void __launch_bounds__(FORMHP_TAIL_THREADS)
formhp_tail_kernel(FormhpXchgEndpoint xep, FormhpDoorEndpoint dep, float4* __restrict__ total, uint2* __restrict__ out,
                   const int32_t* __restrict__ cpu_slots, int32_t topk, int32_t n_rows, int32_t layer, int32_t unroll, formhp_u64* seat_ctl,
                   const long long* n_cold, formhp_u64* door_ctl, formhp_u64* tctl, const uint4* __restrict__ more)
{
    formhp_tail_body<2>(xep, dep, total, out, cpu_slots, topk, n_rows, layer, unroll, seat_ctl, n_cold, door_ctl, tctl, more);
}

// ---------------------------------------------------------------------------------------------------------------
// v100-1224 (FORMHP-TAIL-QUICK): the tail that asks for everything it needs at once
// ---------------------------------------------------------------------------------------------------------------
// THE METAL (the Qwen on a 5090, one session, GRAPHCLOCK): behind the 5090's own experts a layer's tail takes 12 us, and mostly nothing is missing any more: the wait 5.2 us in the median layer (3.4 to 4.4
// in the best lines), the door's word 1.0, the add 6.25 -- for 200 KB in this card's memory. That is no data, it is one read behind the other, each a trip to the L2 or behind it: the ticket, the round, the
// abort word and the counts, the boot's floor, the flag, the flag again, the header, the abort word again, GO, the round again, the partials, total for each of a thread's groups in turn, the system fence,
// the done count, the launch number, the round again, the partners' credit.
// Here a block asks for every word at once, a thread a word; then the partials, total and the headers together. A block that finds every answer it needs in this card's memory waits for nobody: it reads the
// words itself and comes to the same result as the others. The end is counted: the partners' credit goes out when every block has read.
// v100-1226 ONE BLOCK LOOKS FOR WHAT IS NOT HERE. The answers of a V100 lie in the host's memory (`far`, a bit a seat: formhp_xchg_far_seats), flag, header and partial. Every block looked at their flags and
// headers itself; reads of one address in the host's memory go one behind the other, 1.2 us a block and layer: on 5ef74690f2 the add took 11.7 / 48.8 / 94.9 us a layer at 8 / 32 / 64 rows (10 / 40 / 80
// blocks), on 39cf3cfaa7, ahead of this kernel, 6.5 / 7.3 / 7.9. Now the first look goes to this card's memory only; the block with the first ticket fetches the flags and headers of the far seats that are
// asked in this layer, waits for every flag that is not up yet, looks at every header and gives the others its word (GO, as in formhp_tail_body). Whoever needs none of it goes on without it.
// The word is the one of formhp_tail_body, bit for bit (FORMHP_TAIL_XADD, FORMHP_TAIL_WANT0 << seat), and both ways give a block the same groups (one a thread and turn): the switch's word may reach the card
// on another stream than the round's, so some blocks of a grid can go one way and some the other, and the first ticket is one of either.
// FLAG FIRST, NUMBERS AT ONCE. This kernel reads the numbers half a microsecond behind the flag, formhp_tail_body several. That a flag seen here has its numbers ahead of it rests on
//   * the writer: every store of the numbers, one system fence, then the flag as a release at system scope (formhp_xchg_peer_put_kernel);
//   * the bus: a posted write does not pass another one unless its own Relaxed Ordering bit is set (PCI Express Base Specification, "Ordering Rules Summary", A2a / A2b): the LATER write's bit counts, the
//     flag's, not the numbers';
//   * this card: CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WRITES_ORDERING, "GPUDirect RDMA writes to the device do not need to be flushed for consumers within the scope indicated by the returned attribute";
//     OWNER (100, a 5090): "Natively, the device can consistently consume remote writes" (cuda.h). A card that says NONE (0, a 3080) promises nothing: there this kernel is not armed
//     (CudaGraphBackend.bind_tail_quick asks). NVIDIA's guide to GPUDirect RDMA (3.7) promises less, to devices of others: a running kernel may see their writes out of order.
// NOT taken: the round's last layer, a layer with an expert of the CPU's (the door's wait belongs to them), FP32 partials, an abort that is already there, and FORMHP_WAYS_TAIL_OLD. Those go the way of
// formhp_tail_body, with the ticket the block has already. Both ways count their blocks in the same words, so even a grid whose blocks saw the abort word in two states ends as it should: its first ticket
// gives the word in either way (the round is dead then).
// The words of the protocol are the same: flags, headers, credits, the seats' and the door's control words, the trace (WAIT_OK is now stamped at the flags, not behind the headers).

enum { FORMHP_QUICK_NO = 0, FORMHP_QUICK_ENTERED = 1, FORMHP_QUICK_DONE = 2 };  // it touched nothing | took[] holds this block's ticket and the launch, go the other way | done

// An answer's header [seq, chunk, n_chunks, rows] is the one to the request (seq, n_rows).
__host__ __device__ __forceinline__ bool formhp_header_fits(const uint4& hdr, uint32_t seq, int32_t n_rows) { return hdr.x == seq && hdr.y == 0u && hdr.z == 1u && hdr.w == (uint32_t) n_rows; }

template <int NP, class EP>
static __device__ __forceinline__ int formhp_tail_quick(const EP& xep, const FormhpDoorEndpoint& dep, float4* __restrict__ total, uint2* __restrict__ out, int32_t n_rows, int32_t layer,
                                                        formhp_u64* seat_ctl, const long long* n_cold, formhp_u64* door_ctl, formhp_u64* tctl, const uint4* __restrict__ more, uint32_t far,
                                                        formhp_u64* took)
{
    constexpr int ROUND = 0, ABORT = 1, COLD = 2, STAMP = 3, SEATS = 4, WAYS = 5, TICKET = 6, LAUNCH = 7, COUNT = 8, FLAG = COUNT + NP, WORDS = FLAG + NP, BITS = WORDS + NP;
    __shared__ formhp_u64 sq_w[WORDS], sq_val[NP], sq_el[NP], sq_seen[NP];
    __shared__ uint32_t sq_bits[FORMHP_SEATROWS_MAX], sq_go;
    __shared__ uint4 sq_head[NP];
    __shared__ formhp_u64 sq_in;
    __shared__ int sq_res[NP], sq_last;
    if (n_cold == nullptr || n_rows <= 0 || n_rows > FORMHP_SEATROWS_MAX || (formhp_u64) layer + 1ull >= dep.layers_per_round || xep.part_bytes != 2u || xep.d_state != dep.d_state) return FORMHP_QUICK_NO;
    if (threadIdx.x == 0u) sq_in = formhp_now_ns();
    // ---- every word of this card's at once, nothing of the host's. The flags with an acquire: what a partner wrote ahead of its flag is there for every read behind the barrier
    const bool armed = g_formhp_seatrows_armed != 0u;
    for (int i = (int) threadIdx.x; i < BITS + (armed ? n_rows : 0); i += (int) blockDim.x) {
        formhp_u64 v = 0ull;
        if (i >= BITS) {
            sq_bits[i - BITS] = g_formhp_seatrows_bits[i - BITS];
            continue;
        }
        if (i >= WORDS) {  // a header, read ahead of its flag or behind it: one that fits this request is this request's
            sq_head[i - WORDS] = ((far >> (i - WORDS)) & 1u) == 0u ? formhp_ld_cv_v4(xep.host_win + xep.host_part_slot_off[i - WORDS]) : make_uint4(0u, 0u, 0u, 0u);
            continue;
        }
        if (i >= FLAG) {
            if (((far >> (i - FLAG)) & 1u) == 0u) v = (formhp_u64) formhp_ld_acquire_sys_u32((const uint32_t*) (xep.host_win + xep.host_part_flag_off[i - FLAG]));
        } else if (i >= COUNT) v = ((volatile formhp_u64*) seat_ctl)[i - COUNT];
        else if (i == ROUND) v = ((volatile formhp_u64*) xep.d_state)[FORMHP_DSTATE_ROUND];
        else if (i == ABORT) v = ((volatile formhp_u64*) xep.d_state)[FORMHP_DSTATE_ABORT];
        else if (i == COLD) v = (formhp_u64) *(const volatile long long*) n_cold;
        else if (i == WAYS) v = (formhp_u64) *(volatile uint32_t*) &g_formhp_ways;
        else if (i == TICKET) took[0] = v = formhp_atom_add_gpu_u64(tctl + FORMHP_GRID_TICKET, 1ull);
        else if (i == LAUNCH) took[1] = v = ((volatile formhp_u64*) tctl)[FORMHP_GRID_LAUNCH];  // (only the last block of THIS launch bumps it, after every block is through)
        else if (armed) v = ((volatile formhp_u64*) g_formhp_seatrows_stamp)[i - STAMP];
        sq_w[i] = v;
    }
    __syncthreads();
    if (sq_w[ABORT] != 0ull || sq_w[COLD] != 0ull || (sq_w[WAYS] & FORMHP_WAYS_TAIL_OLD) != 0ull) return FORMHP_QUICK_ENTERED;
    const bool leader = sq_w[TICKET] == 0ull;
    uint32_t seq = 0, use = 0;
    formhp_xchg_ids(xep, sq_w[ROUND], layer, &seq, &use);
    const uint32_t rseats = armed && sq_w[STAMP] == (FORMHP_SEATROWS_VALID | (formhp_u64) seq) ? (uint32_t) sq_w[SEATS] : 0u;
    uint32_t want = 0u, gone = 0u;  // gone: the seats the put has left out (FORMHP-SEATS-GONE)
    bool here = true;  // every answer this layer needs was in this card's memory at the first look, flag and header
#pragma unroll
    for (int s = 0; s < NP; ++s)
        if (sq_w[COUNT + s] == FORMHP_XCHG_SEAT_GONE) {
            gone |= 1u << s;
        } else if (sq_w[COUNT + s] != 0ull) {
            want |= 1u << s;
            here = here && ((far >> s) & 1u) == 0u && formhp_serial_not_older((uint32_t) sq_w[FLAG + s], use) && formhp_header_fits(sq_head[s], seq, n_rows);
        }
    const uint32_t away = want & far;
    // ---- the block with the first ticket: a seat has a thread of its own (as in formhp_xchg_collect_seats) that looks until the flag is up. A far seat's header is asked for ahead of its flag, so that both
    // are one way over the bus; a header that does not fit is read again behind the flag. Its word is out when both are right for every seat asked: a block that goes formhp_tail_body's way takes it at that
    const bool par = blockDim.x > 32u * (uint32_t) (NP - 1);
    for (int s = 0; s < NP; ++s) {
        if (threadIdx.x != (par ? 32u * (uint32_t) s : 0u)) continue;
        int res = 0;
        formhp_u64 seen = 0ull;
        if (leader && ((want >> s) & 1u) != 0u) {
            const bool over = ((away >> s) & 1u) != 0u;
            uint4 hdr = sq_head[s];
            if (over) hdr = formhp_ld_cv_v4(xep.host_win + xep.host_part_slot_off[s]);
            const bool there = formhp_serial_not_older(over ? formhp_ld_acquire_sys_u32((const uint32_t*) (xep.host_win + xep.host_part_flag_off[s])) : (uint32_t) sq_w[FLAG + s], use);
            if (!there) res = formhp_xchg_spin_part(xep, s, use, &sq_val[s], &sq_el[s]);
            seen = formhp_xchg_seen(formhp_now_ns(), there);
            if (res == 0 && !formhp_header_fits(hdr, seq, n_rows)) {
                hdr = formhp_ld_cv_v4(xep.host_win + xep.host_part_slot_off[s]);
                if (!formhp_header_fits(hdr, seq, n_rows)) {
                    sq_val[s] = ((formhp_u64) hdr.x << 32) | hdr.w;
                    sq_el[s] = 0ull;
                    res = 2;
                }
            }
        }
        sq_res[s] = res;
        sq_seen[s] = seen;
    }
    if (leader) {
        __syncthreads();
        if (threadIdx.x == 0u) {
            bool fine = true;
#pragma unroll
            for (int s = 0; s < NP; ++s) fine = fine && sq_res[s] == 0;
            formhp_grid_publish(tctl, sq_w[LAUNCH], fine ? FORMHP_TAIL_XADD | want * FORMHP_TAIL_WANT0 : 0u);  // always: another block may have looked before the last flag came
        }
    } else if (!here) {
        if (threadIdx.x == 0u) sq_go = formhp_grid_await(tctl, sq_w[LAUNCH]);
        __syncthreads();
    }
    const bool lost = !leader && !here && (sq_go & FORMHP_TAIL_XADD) == 0u;  // the first block has ended the round
    // ---- partials, total and the shared expert's update together; a group = 8 values of a row, a thread has one under way
    const uint4* q[NP];
#pragma unroll
    for (int s = 0; s < NP; ++s) q[s] = (const uint4*) (xep.host_win + xep.host_part_slot_off[s] + FORMHP_XCHG_HEADER_BYTES);
    const uint32_t per_row = xep.hidden / 8u, n8 = (uint32_t) n_rows * per_row;
    bool good = !lost, looked = false;  // block-uniform
    uint32_t g = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t step = gridDim.x * blockDim.x, turns = (n8 + step - 1u) / step;
    for (uint32_t turn = 0; turn < (turns > 0u ? turns : 1u); ++turn, g += step) {
        const bool live = g < n8;
        const uint32_t wr = live ? formhp_seatrows_wmask(want, rseats, sq_bits, g / per_row) : 0u;
        uint4 a[NP], m = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
        for (int s = 0; s < NP; ++s) {
            a[s] = make_uint4(0u, 0u, 0u, 0u);
            if (((wr >> s) & 1u) != 0u) a[s] = formhp_ld_cv_v4(q[s] + g);
        }
        float4 t0, t1;
        if (live) {
            if (more != nullptr) m = more[g];
            t0 = total[2u * g];
            t1 = total[2u * g + 1u];
        }
        if (!looked) {
            looked = true;
            if (leader) {  // (its barrier behind the seats' threads has been)
#pragma unroll
                for (int s = 0; s < NP; ++s) good = good && sq_res[s] == 0;
                if (!good && threadIdx.x == 0u) (void) formhp_xchg_verdicts<NP>(xep, seq, sq_res, sq_val, sq_el);  // the round ends here
            }
            if (leader && threadIdx.x == 0u) {
                if (good) {
                    volatile formhp_u64 *ctl = seat_ctl, *dctl = door_ctl;
#pragma unroll
                    for (int s = 0; s < NP; ++s)
                        if ((((want | gone) >> s) & 1u) == 0u) ctl[NP + s] = FORMHP_XCHG_PENDING_BIT | (formhp_u64) use;  // settled by the next put, as formhp_tail_body has it
                    dctl[1] = (formhp_u64) n_rows;  // the door's wait is put off to the next put: nothing here is the CPU's
                    dctl[0] = (formhp_u64) layer + 1ull;
                }
                formhp_u64 at = 0ull;
#pragma unroll
                for (int s = 0; s < NP; ++s) at = sq_seen[s] > at ? sq_seen[s] : at;
                if (at == 0ull) at = formhp_now_ns();
                if (xep.trace != nullptr) {
                    formhp_u64* row = xep.trace + (size_t) layer * FORMHP_TRACE_STRIDE;
                    row[FORMHP_TRACE_WAIT_ENTER] = sq_in;
                    row[FORMHP_TRACE_WAIT_OK] = at;
                    row[FORMHP_TRACE_SEAT0_SEEN] = good ? sq_seen[0] : 0ull;
                    row[FORMHP_TRACE_SEAT1_SEEN] = good ? formhp_xchg_seen_rest<NP>(sq_seen) : 0ull;
                    row[FORMHP_TRACE_SEATS_STAMPED] = 1ull;
                    row[FORMHP_TRACE_COPY_END] = at;
                }
                formhp_xchg_seat_stamps<NP>(xep, layer, !good, sq_seen);
                formhp_trace(dep, layer, FORMHP_TRACE_WAIT_ENTER, at);
                formhp_trace(dep, layer, FORMHP_TRACE_WAIT_OK, at);
                formhp_trace(dep, layer, FORMHP_TRACE_DOOR_SKIPPED, 1ull);
            }
        }
        if (live) {
            if (more != nullptr) formhp_tail_add8(t0, t1, m);
#pragma unroll
            for (int s = 0; s < NP; ++s)  // seat 0, then seat 1, ...: the order of formhp_tail_add_pass
                if (good && ((wr >> s) & 1u) != 0u) formhp_tail_add8(t0, t1, a[s]);
            total[2u * g] = t0;
            total[2u * g + 1u] = t1;
            if (out != nullptr) {
                out[2u * g] = make_uint2((uint32_t) formhp_f32_to_bf16_bits(t0.x) | ((uint32_t) formhp_f32_to_bf16_bits(t0.y) << 16),
                                         (uint32_t) formhp_f32_to_bf16_bits(t0.z) | ((uint32_t) formhp_f32_to_bf16_bits(t0.w) << 16));
                out[2u * g + 1u] = make_uint2((uint32_t) formhp_f32_to_bf16_bits(t1.x) | ((uint32_t) formhp_f32_to_bf16_bits(t1.y) << 16),
                                              (uint32_t) formhp_f32_to_bf16_bits(t1.z) | ((uint32_t) formhp_f32_to_bf16_bits(t1.w) << 16));
            }
        }
    }
    // ---- the last block to have read gives the partners their slots back. One fence a block behind its barrier orders every thread's reads ahead of the count (the pattern of FENCE_ONCE); the credit's own
    // release has the system's scope
    __syncthreads();
    if (threadIdx.x == 0u) {
        bool last = true;
        if (gridDim.x > 1u) {
            __threadfence();
            last = formhp_atom_add_gpu_u64(tctl + FORMHP_GRID_DONE, 1ull) + 1ull == (formhp_u64) gridDim.x;
        }
        sq_last = last ? 1 : 0;
    }
    __syncthreads();
    if (sq_last != 0) {
        if (threadIdx.x == 0u) {
            volatile formhp_u64* c = tctl;
            c[FORMHP_GRID_TICKET] = 0ull;
            c[FORMHP_GRID_DONE] = 0ull;
            c[FORMHP_GRID_LAUNCH] = c[FORMHP_GRID_LAUNCH] + 1ull;
        }
        if (good)
            for (int p = (int) threadIdx.x; p < NP; p += (int) blockDim.x)
                if (((want >> p) & 1u) != 0u) formhp_st_release_sys_u32((uint32_t*) (xep.peer_win[p] + xep.peer_consumed_flag_off), use);
        __syncthreads();
        if (threadIdx.x == 0u) formhp_trace(dep, layer, FORMHP_TRACE_COPY_END, formhp_now_ns());
    }
    return FORMHP_QUICK_DONE;
}

__global__ void __launch_bounds__(FORMHP_TAIL_THREADS)
formhp_tailq_kernel(FormhpXchgEndpoint xep, FormhpDoorEndpoint dep, float4* __restrict__ total, uint2* __restrict__ out,
                    const int32_t* __restrict__ cpu_slots, int32_t topk, int32_t n_rows, int32_t layer, int32_t unroll, formhp_u64* seat_ctl,
                    const long long* n_cold, formhp_u64* door_ctl, formhp_u64* tctl, const uint4* __restrict__ more, uint32_t far)
{
    __shared__ formhp_u64 took[2];
    const int way = formhp_tail_quick<2>(xep, dep, total, out, n_rows, layer, seat_ctl, n_cold, door_ctl, tctl, more, far, took);
    if (way == FORMHP_QUICK_DONE) return;
    (void) unroll;
    formhp_tail_body<2, 1>(xep, dep, total, out, cpu_slots, topk, n_rows, layer, 1, seat_ctl, n_cold, door_ctl, tctl, more, way == FORMHP_QUICK_ENTERED ? took : nullptr);
}

template <int NP, class EP>
static __device__ __forceinline__ void formhp_xchg_wait_add_skip_body(const EP& ep, float4* __restrict__ total, int32_t n_rows, int32_t layer,
                                                               int32_t unroll, formhp_u64* seat_ctl)
{
    __shared__ uint32_t s_use, s_seq;
    __shared__ int s_skip;
    __shared__ int s_res[NP];
    __shared__ int s_want[NP];
    __shared__ formhp_u64 s_val[NP], s_el[NP], s_seen[NP];
    __shared__ uint32_t s_rseats, s_rbits[FORMHP_SEATROWS_MAX];
    formhp_seatrows_take(ep, n_rows, layer, &s_rseats, s_rbits);
    uint32_t gone = 0u;  // thread 0's: the seats the put has left out (FORMHP-SEATS-GONE)
    if (threadIdx.x == 0) {
        formhp_trace_x(ep.trace, layer, FORMHP_TRACE_WAIT_ENTER);
        volatile formhp_u64* st = ep.d_state;
        volatile formhp_u64* ctl = seat_ctl;
        uint32_t seq = 0, use = 0;
        formhp_xchg_ids(ep, st[FORMHP_DSTATE_ROUND], layer, &seq, &use);
        s_use = use;
        s_seq = seq;
        for (int s = 0; s < NP; ++s) {
            s_res[s] = 0;
            s_val[s] = s_el[s] = s_seen[s] = 0ull;
        }
        s_skip = (st[FORMHP_DSTATE_ABORT] != 0ull) || n_rows <= 0;
        const bool last = (formhp_u64) layer + 1ull >= ep.layers_per_round;
        for (int s = 0; s < NP; ++s) {
            const formhp_u64 c = ctl[s];
            if (c == FORMHP_XCHG_SEAT_GONE) gone |= 1u << s;
            s_want[s] = c != FORMHP_XCHG_SEAT_GONE && (last || c != 0ull) ? 1 : 0;
        }
    }
    __syncthreads();
    if (!s_skip) formhp_xchg_collect_seats<NP>(ep, s_use, s_seq, n_rows, s_want, s_res, s_val, s_el, s_seen);
    __syncthreads();
    if (threadIdx.x == 0) {
        volatile formhp_u64* st = ep.d_state;
        bool skip = s_skip != 0;
        if (!skip) skip = formhp_xchg_verdicts<NP>(ep, s_seq, s_res, s_val, s_el);
        if (!skip) {  // the skipped seats' partials are settled by the next put (credit), never later than the round's last layer
            volatile formhp_u64* ctl = seat_ctl;
            for (int seat = 0; seat < NP; ++seat)
                if (!s_want[seat] && ((gone >> seat) & 1u) == 0u) ctl[NP + seat] = FORMHP_XCHG_PENDING_BIT | (formhp_u64) s_use;
        }
        s_skip = skip || st[FORMHP_DSTATE_ABORT] != 0ull;
        formhp_trace_x(ep.trace, layer, FORMHP_TRACE_WAIT_OK);
        if (ep.trace != nullptr) {  // 0 = not waited on (no entries) / drained
            ep.trace[(size_t) layer * FORMHP_TRACE_STRIDE + FORMHP_TRACE_SEAT0_SEEN] = s_skip ? 0ull : s_seen[0];
            ep.trace[(size_t) layer * FORMHP_TRACE_STRIDE + FORMHP_TRACE_SEAT1_SEEN] = s_skip ? 0ull : formhp_xchg_seen_rest<NP>(s_seen);
            ep.trace[(size_t) layer * FORMHP_TRACE_STRIDE + FORMHP_TRACE_SEATS_STAMPED] = 1ull;
        }
        formhp_xchg_seat_stamps<NP>(ep, layer, s_skip != 0, s_seen);  // formhp-roundclock-1107: N > 2 only (legacy: compiled out)
    }
    __syncthreads();
    // formhp-peerrtt-1026 (G) in the tier-skip wait (formhp-fenster2-1027): t = (t + p0) + p1 ..., a skipped seat adds nothing (its partial
    // is exactly zero); bf16 partials widened exactly -- bit-identical to the fp32 wire of the same values at half the PCIe bytes
    if (!s_skip) {
        uint32_t wmask = 0u;
        for (int s = 0; s < NP; ++s)
            if (s_want[s] != 0) wmask |= 1u << s;
        formhp_xchg_add_pass<NP>(ep, total, n_rows, unroll, wmask, s_rseats, s_rbits);
    }
    __threadfence_system();
    __syncthreads();
    if (!s_skip) {
        for (int p = (int) threadIdx.x; p < NP; p += (int) blockDim.x)
            if (s_want[p]) formhp_st_release_sys_u32((uint32_t*) (ep.peer_win[p] + ep.peer_consumed_flag_off), s_use);
    }
    __syncthreads();
    if (threadIdx.x == 0) formhp_trace_x(ep.trace, layer, FORMHP_TRACE_COPY_END);
}

__global__ void __launch_bounds__(FORMHP_XCHG_WAIT_THREADS)
formhp_xchg_wait_add_skip_kernel(FormhpXchgEndpoint ep, float4* __restrict__ total, int32_t n_rows, int32_t layer, int32_t unroll, formhp_u64* seat_ctl)
{
    formhp_xchg_wait_add_skip_body<2>(ep, total, n_rows, layer, unroll, seat_ctl);
}

// Boot self-test kernel of the seat count (the one piece of new arithmetic the skip decision rests on): out[0..NP) = counts.
template <int NP>
static __device__ __forceinline__ void formhp_xchg_count_selftest_body(const int32_t* __restrict__ ids, uint32_t n_ids, const uint8_t* __restrict__ tier_row,
                                                                uint32_t n_experts, uint32_t* out)
{
    __shared__ uint32_t s_red[NP * FORMHP_XCHG_PUT_THREADS];
    __shared__ uint32_t s_cnt[NP], s_ram;
    if (threadIdx.x == 0) s_ram = *(volatile uint32_t*) &g_formhp_ram_seats;
    __syncthreads();
    formhp_xchg_seat_counts<NP>(ids, n_ids, tier_row, n_experts, s_red, s_cnt, s_ram);
    if (threadIdx.x == 0) {
        for (int s = 0; s < NP; ++s) out[s] = s_cnt[s];
    }
}

__global__ void __launch_bounds__(FORMHP_XCHG_PUT_THREADS)
formhp_xchg_count_selftest_kernel(const int32_t* __restrict__ ids, uint32_t n_ids, const uint8_t* __restrict__ tier_row, uint32_t n_experts,
                                  uint32_t* out)
{
    formhp_xchg_count_selftest_body<2>(ids, n_ids, tier_row, n_experts, out);
}

// ---------------------------------------------------------------------------------------------------------------
// formhp-v100-1106: the N-partner kernels -- the same bodies on FormhpXchgEndpointN, one instance per seat count (the launchers below
// dispatch on ep.n_peers). Never used for two partners in production (the legacy kernels above keep their captured arguments).
// ---------------------------------------------------------------------------------------------------------------
template <int NP>
__global__ void __launch_bounds__(FORMHP_XCHG_PUT_THREADS)
formhp_xchgn_put_kernel(FormhpXchgEndpointN ep, const uint4* __restrict__ h, const int32_t* __restrict__ ids, const float* __restrict__ w,
                        int32_t n_rows, int32_t layer)
{
    formhp_xchg_put_body<NP>(ep, h, ids, w, n_rows, layer);
}

template <int NP>
__global__ void __launch_bounds__(FORMHP_XCHG_WAIT_THREADS)
formhp_xchgn_wait_add_kernel(FormhpXchgEndpointN ep, float4* __restrict__ total, int32_t n_rows, int32_t layer, int32_t unroll)
{
    formhp_xchg_wait_add_body<NP>(ep, total, n_rows, layer, unroll);
}

template <int NP>
__global__ void __launch_bounds__(FORMHP_XCHG_PUT_THREADS)
formhp_xchgn_put_skip_kernel(FormhpXchgEndpointN ep, const uint4* __restrict__ h, const int32_t* __restrict__ ids, const float* __restrict__ w,
                             int32_t n_rows, int32_t layer, const uint8_t* __restrict__ tier_row, uint32_t n_experts, formhp_u64* seat_ctl)
{
    formhp_xchg_put_skip_body<NP>(ep, h, ids, w, n_rows, layer, tier_row, n_experts, seat_ctl);
}

template <int NP>
__global__ void __launch_bounds__(FORMHP_PUTDOOR_THREADS)
formhp_putdoorn_skip_kernel(FormhpXchgEndpointN xep, FormhpDoorEndpoint dep, const uint4* __restrict__ h, const int32_t* __restrict__ ids,
                            const float* __restrict__ w, int32_t n_rows, int32_t layer, const uint8_t* __restrict__ tier_row, uint32_t n_experts,
                            formhp_u64* seat_ctl, const int32_t* __restrict__ door_ids, const float* __restrict__ door_w, formhp_u64* door_ctl)
{
    formhp_putdoor_skip_body<NP>(xep, dep, h, ids, w, n_rows, layer, tier_row, n_experts, seat_ctl, door_ids, door_w, door_ctl);
}

template <int NP>
__global__ void __launch_bounds__(FORMHP_PUTGRID_THREADS)
formhp_putgridn_kernel(FormhpXchgEndpointN xep, FormhpDoorEndpoint dep, const uint4* __restrict__ h, const int32_t* __restrict__ ids,
                       const float* __restrict__ w, int32_t n_rows, int32_t layer, const uint8_t* __restrict__ tier_row, uint32_t n_experts,
                       formhp_u64* seat_ctl, const int32_t* __restrict__ door_ids, const float* __restrict__ door_w, formhp_u64* door_ctl,
                       formhp_u64* gctl, int32_t unroll, int32_t door_keep)
{
    formhp_putgrid_body<NP>(xep, dep, h, ids, w, n_rows, layer, tier_row, n_experts, seat_ctl, door_ids, door_w, door_ctl, gctl, unroll, door_keep);
}

template <int NP>
__global__ void __launch_bounds__(FORMHP_TAIL_THREADS)
formhp_tailn_kernel(FormhpXchgEndpointN xep, FormhpDoorEndpoint dep, float4* __restrict__ total, uint2* __restrict__ out,
                    const int32_t* __restrict__ cpu_slots, int32_t topk, int32_t n_rows, int32_t layer, int32_t unroll, formhp_u64* seat_ctl,
                    const long long* n_cold, formhp_u64* door_ctl, formhp_u64* tctl, const uint4* __restrict__ more)
{
    formhp_tail_body<NP>(xep, dep, total, out, cpu_slots, topk, n_rows, layer, unroll, seat_ctl, n_cold, door_ctl, tctl, more);
}

template <int NP>
__global__ void __launch_bounds__(FORMHP_TAIL_THREADS)
formhp_tailqn_kernel(FormhpXchgEndpointN xep, FormhpDoorEndpoint dep, float4* __restrict__ total, uint2* __restrict__ out,
                     const int32_t* __restrict__ cpu_slots, int32_t topk, int32_t n_rows, int32_t layer, int32_t unroll, formhp_u64* seat_ctl,
                     const long long* n_cold, formhp_u64* door_ctl, formhp_u64* tctl, const uint4* __restrict__ more, uint32_t far)
{
    __shared__ formhp_u64 took[2];
    const int way = formhp_tail_quick<NP>(xep, dep, total, out, n_rows, layer, seat_ctl, n_cold, door_ctl, tctl, more, far, took);
    if (way == FORMHP_QUICK_DONE) return;
    (void) unroll;
    formhp_tail_body<NP, 1>(xep, dep, total, out, cpu_slots, topk, n_rows, layer, 1, seat_ctl, n_cold, door_ctl, tctl, more, way == FORMHP_QUICK_ENTERED ? took : nullptr);
}

template <int NP>
__global__ void __launch_bounds__(FORMHP_XCHG_WAIT_THREADS)
formhp_xchgn_wait_add_skip_kernel(FormhpXchgEndpointN ep, float4* __restrict__ total, int32_t n_rows, int32_t layer, int32_t unroll,
                                  formhp_u64* seat_ctl)
{
    formhp_xchg_wait_add_skip_body<NP>(ep, total, n_rows, layer, unroll, seat_ctl);
}

template <int NP>
__global__ void __launch_bounds__(FORMHP_XCHG_PUT_THREADS)
formhp_xchgn_count_selftest_kernel(const int32_t* __restrict__ ids, uint32_t n_ids, const uint8_t* __restrict__ tier_row, uint32_t n_experts,
                                   uint32_t* out)
{
    formhp_xchg_count_selftest_body<NP>(ids, n_ids, tier_row, n_experts, out);
}

// ===============================================================================================================
// PEER side (formhp-peerdev-1026): the device window of an expert peer (a 3080) -- the mirror images of the two host kernels above.
// ===============================================================================================================
// Until now a peer served each of the 48 MoE windows of a round from a Python flag loop (FormhpPeerRuntime._serve: .item() spin on
// the request flag, header read, clones, classify, Marlin launch, header + payload put, flag): ~3.2 ms per layer, ~150 of the
// ~178 ms of a Form B decode window (formhp-window-1026.md). These two one-block kernels let the WHOLE round of a peer be ONE
// captured graph (formhp_peer_graph.py), Python only arms and replays it once per round:
//
//   per layer:  formhp_xchg_peer_wait_kernel   spin on the request flag in THIS card's window (the BAR1 landing zone the host's
//                                              formhp_xchg_put_kernel writes into), deadline + abort mirror, header check, copy
//                                              h / ids / w into static device buffers (the request-consumed flag is raised by the put, below)
//               ... classify (Triton) + masked Marlin on the same stream (graph nodes) ...
//               formhp_xchg_peer_put_kernel    write [header | fp32 partial rows] straight into the host's partial slot (pinned host
//                                              window, zero-copy like Basalt's PeerExperts "direct" scatter), system fence,
//                                              optional read-back, release-store of the partial-arrival flag, then the request-consumed flag
//
// The wire format is formhp_exchange.py's, unchanged (the host -- captured or eager -- cannot tell an eager peer from this one):
// request slot = u32[4] header (seq, chunk, n_chunks, rows) | h bf16 [rows, hidden] | ids i32 [rows, topk] | w f32 [rows, topk];
// partial slot = header | f32 [rows, hidden]; flags are u32 per-slot USE counters in serial arithmetic. Decode windows only: chunk 0 /
// slot 0, one chunk (the eager loop keeps serving prefill rounds). seq / use come from d_state[ROUND] (this card's own state words,
// set by Python before each replay), exactly like the host kernels.
//
// Aborts (sticky d_state[ABORT], every later kernel of the round drains and touches no window):
//   * deadline on the request flag      -> DEADLINE_REQ, who = HOST (the silent party is the host)
//   * the abort mirror became nonzero   -> the mirror's word (the Python driver writes PEER_GONE/HOST_RELEASE there when the detach
//                                          board says the host is gone or a stop was requested: the device spin cannot ask the board)
//   * header contradicts (seq, chunk 0, n_chunks 1, rows) -> PROTOCOL, who = HOST; LAST_VALUE = seq << 32 | rows, word
//     FORMHP_PEER_DSTATE_HDR = chunk << 32 | n_chunks (Python names the mismatch from them)
// A drained wait zero-fills its outputs, so the rest of the round computes on zeros (deterministic, never NaN) and puts nothing.
//
// Graph capture: same rules as above -- <<<1, N>>>, no dynamic smem, by-value endpoint (< 4 KiB), only VRAM words vary per replay.
// Templates (adopted, not copied): formhp_xchg_wait_add_kernel / formhp_xchg_put_kernel (this file), the door's formhp_wait_ge (mirror
// probe once per probe_mask+1 failed reads, one fresh re-read at the deadline), Basalt doorbell_wait / PeerExperts::launch (MIT).
#define FORMHP_PEER_WAIT_THREADS 256
#define FORMHP_PEER_PUT_THREADS 512
#define FORMHP_PEER_COPY_UNROLL 5  // formhp-peerrtt-1026: h loads in flight per thread in the peer's request copy (5 x 256 x 16 B = 20 KiB = 4 rows in one pass)
#define FORMHP_PEER_DSTATE_HDR 6  // d_state word 6 (unused by the door protocol): chunk << 32 | n_chunks of a refused request header
// formhp-peerpipe-1026 (D2b): soft words of the pre-armed layer-0 wait (see formhp_xchg_peer_arm_wait_kernel). A SOFT word in the abort
// mirror (Python: stop / idle release) only ever releases that idle spin: the in-round waits ignore it, so a release racing with the
// request's arrival can never cut a round that already consumed layer 0 (a host-gone / guard word is not soft and still ends any wait).
#define FORMHP_PEER_SOFT_REASON 0x7Dull
#define FORMHP_PEER_SOFT_ROWS 1ull
#define FORMHP_PEER_SOFT_CHUNKS 2ull
#define FORMHP_PEER_SOFT_CTRL 3ull
#define FORMHP_PEER_SOFT_STOP 4ull
#define FORMHP_PEER_ARM_WORDS 3
// formhp-bs6r3-1027: the control record kind a pre-armed layer-0 wait lets pass (formhp_control.KIND_PREPARE): a cascade PREPARE changes
// no map (the peer copies its outgoing experts out on its swap thread), so it is applied at the next round start instead of declining
#define FORMHP_CTRL_KIND_PREPARE 1u
// formhp-ackevent-1107: EVENT-DRIVEN control release of the idle layer-0 spin. Bit FORMHP_PEER_ARM_EVENT_SHIFT of arm[1] (the wanted record; the
// request path casts it to u32, so the bit never reaches it) switches it on: while the spin waits for the request it also looks at the control
// inbox flag (every probe_mask+1 failed reads, the abort mirror's rhythm: the request path pays one branch) and, when a record that is not a
// PREPARE (kind_holds_rounds) is pending, leaves SOFTLY with the very word Python's release writes into the mirror (SOFT CTRL), request
// unconsumed, and marks the exit with FORMHP_PEER_IDLE_CTRL_MAGIC in the HDR slot of d_state (a request decline never writes it). Python then
// applies + acks the record at the boundary at once: the ack follows the record's ARRIVAL, not a 2 ms host tick (230v5m 07.11.: a V100 that
// had no tick release acked 3 minutes late and killed the host).
#define FORMHP_PEER_ARM_EVENT_SHIFT 32
// formhp-v100ack-1111: a SECOND opt-in bit of arm[1] (the wanted record; the request path casts arm[1] to u32, so neither bit reaches it):
// with BOTH bits armed, a pending PREPARE is due in the IDLE spin too -- a V100 at rest applies the record on its ARRIVAL (the swap job starts,
// its ack goes at the job's end as before) instead of at the next request, which may be seconds away (boot 4: record 490, Job 84, applied after
// ~4.5 s while the same jobs before took 83-92 ms). Only the idle spin reads this bit; the request path keeps its rule (a PREPARE is not a
// reason to decline a running round, see the prepare check at the header of the consumed request). The 3080s never set it: byte-equivalent.
#define FORMHP_PEER_ARM_PREPARE_SHIFT 33
#define FORMHP_PEER_IDLE_CTRL_MAGIC 0xC7A1E7E7C7A1E7E7ull
// nemochonk-1222: the record at the header is for a LATER round than the one this arm serves (formhp-round-stamp-1111: header bytes 24-31, u64 LE, the
// cursor's rounds; 0 = due at once). The host now sends a table record while the round before it still runs, so the record can land between a peer's arm
// and that arm's request: it changes nothing for this round, the boundary before ITS round applies it (PeerControl.apply_pending) -- no reason to leave
// the idle spin and none to decline the request. Before, the kernel saw flag and kind only and gave the round up (Python re-armed blind: ~1 ms in layer 0).
__device__ __forceinline__ bool formhp_peer_ctrl_held(const uint8_t* own_win, long long hdr_off, formhp_u64 round)
{
#ifdef FORMHP_PEER_CTRL_HELD_MUTANT
    return false;  // MUTANT (CPU tests only): a record for a later round is due at once, as before
#endif
    if (hdr_off < 0ll) return false;
    const uint32_t lo = formhp_ld_acquire_sys_u32((const uint32_t*) (own_win + (uint64_t) hdr_off + 24ull));
    const uint32_t hi = formhp_ld_acquire_sys_u32((const uint32_t*) (own_win + (uint64_t) hdr_off + 28ull));
    return (((formhp_u64) hi << 32) | lo) > round;
}

// A record that holds back a round is pending in the own window's control inbox: flag at/after `want`, kind (header word 2) not PREPARE, not for a later round.
// `prep_cf` remembers a PREPARE already looked at (the next probe skips its kind read until another record arrives). With `incl_prepare`
// (bit FORMHP_PEER_ARM_PREPARE_SHIFT, the idle spin of a V100) ANY pending record is due -- no kind read, no memo.
__device__ __forceinline__ bool formhp_peer_ctrl_due(const uint8_t* own_win, long long flag_off, uint32_t want, long long hdr_off,
                                                      uint32_t* prep_cf, bool* prep_valid, bool incl_prepare, formhp_u64 round)
{
    const uint32_t* flag = (const uint32_t*) (own_win + (uint64_t) flag_off);
    uint32_t cf = formhp_ld_relaxed_sys_u32(flag);
    if (!formhp_serial_not_older(cf, want)) return false;
    cf = formhp_ld_acquire_sys_u32(flag);  // the verdict is made on an acquired value; the header below is ordered behind it
    if (!formhp_serial_not_older(cf, want)) return false;
#ifdef FORMHP_PEER_ARM_PREPARE_MUTANT
    incl_prepare = false;  // MUTANT (CPU tests only): the idle spin ignores the second bit -- a pending PREPARE holds the round again
#endif
    if (formhp_peer_ctrl_held(own_win, hdr_off, round)) return false;
    if (incl_prepare) return true;  // the V100 idle spin: the record itself is the reason, its kind does not matter
    if (*prep_valid && *prep_cf == cf) return false;
    if (hdr_off >= 0ll) {
        const uint32_t kind = formhp_ld_acquire_sys_u32((const uint32_t*) (own_win + (uint64_t) hdr_off + 8ull));
        if (kind == FORMHP_CTRL_KIND_PREPARE) {
            *prep_cf = cf;
            *prep_valid = true;
            return false;
        }
    }
    return true;
}
__host__ __device__ __forceinline__ bool formhp_peer_mirror_hard(unsigned long long w) { return w != 0ull && (w >> 56) != FORMHP_PEER_SOFT_REASON; }

typedef struct FormhpPeerEndpoint {
    uint8_t* own_win;                 // device-visible base of THIS peer's window (BAR1 region in its VRAM, or the pinned host slice)
    uint8_t* host_win;                // device-visible base of the HOST's window (pinned host slice: partials + consumed flags land here)
    formhp_u64* d_state;              // this peer's FORMHP_DSTATE_WORDS u64 in VRAM (ROUND, ABORT, LAST_CODE, LAST_VALUE, WAIT_NS, SEQ, HDR)
    formhp_u64* abort_mirror;         // mapped pinned host word: nonzero = leave the spin with that word (null = none)
    formhp_u64* trace;                // null = off; else VRAM, FORMHP_TRACE_STRIDE u64 per layer (WAIT_ENTER/WAIT_OK/COPY_END/STORE_ENTER/REQ_STORED)
    uint64_t deadline_ns;             // in-round request wait deadline (0 = none)
    uint64_t layers_per_round;
    uint64_t max_uses_per_window;
    uint64_t req_flag_off;            // own window: request-arrival flag, slot 0
    uint64_t req_slot_off;            // own window: request slot 0
    uint64_t host_consumed_flag_off;  // host window: request-consumed flag, slot 0
    uint64_t host_part_flag_off;      // host window: partial-arrival flag of THIS peer's seat, slot 0
    uint64_t host_part_slot_off;      // host window: partial slot of THIS peer's seat, slot 0
    uint32_t counter_base;            // FormhpExchangeV2._counter_base
    uint32_t hidden;
    uint32_t topk;
    uint32_t readback;                // bits: 1 = non-posted read-back of the partial slot between the payload and its flag, 2 = FENCE_ONCE
    uint32_t probe_mask;              // abort mirror probed once per probe_mask+1 failed flag reads (power of two minus one)
    uint32_t seat;                    // 0 / 1 (informational: the offsets above are already this seat's)
    uint32_t part_bytes;              // formhp-peerrtt-1026 (G): bytes per element of the partial on the wire: 4 = fp32, 2 = bf16 (the experts' own precision)
    uint32_t src_bf16;                // 1 = the put kernel's partial input is bf16 [rows, hidden] (the Marlin output as is), 0 = fp32
} FormhpPeerEndpoint;

static_assert(sizeof(FormhpPeerEndpoint) <= 4096, "kernel parameter limit (graph-capturable by value)");

__host__ __device__ __forceinline__ void formhp_peer_ids(const FormhpPeerEndpoint& ep, formhp_u64 round, int32_t layer, uint32_t* seq32, uint32_t* use32)
{
    formhp_xchg_ids_raw(ep.counter_base, ep.layers_per_round, ep.max_uses_per_window, round, layer, seq32, use32);
}

__device__ __forceinline__ void formhp_peer_abort(const FormhpPeerEndpoint& ep, formhp_u64 word, formhp_u64 seq, formhp_u64 value, formhp_u64 elapsed_ns,
                                                  formhp_u64 code, formhp_u64 hdr)
{
    volatile formhp_u64* st = ep.d_state;
    st[FORMHP_DSTATE_SEQ] = seq;
    st[FORMHP_DSTATE_LAST_VALUE] = value;
    st[FORMHP_DSTATE_WAIT_NS] = elapsed_ns;
    st[FORMHP_DSTATE_LAST_CODE] = code;
    st[FORMHP_PEER_DSTATE_HDR] = hdr;
    if (st[FORMHP_DSTATE_ABORT] == 0ull) st[FORMHP_DSTATE_ABORT] = word;
    __threadfence_system();
}

// formhp-spinwait-1110 (review 7xc5c4): THE DEVICE DRAINS. A wait kernel that leaves WITHOUT consuming its request (the abort mirror, a deadline, a control exit, a
// sticky ABORT that makes it skip, a soft decline) must let the memop node of the NEXT layer go, or that node parks the stream for ever (it waits for a request that
// never comes). It does what the host's single flip does, from the device: one compare-and-swap U -> U - M on the request flag when the flag's parity is not the one the
// next layer's node waits for. U - M is OLDER than every use still to come. Every skipping kernel of the round does the same for ITS next layer: the chain runs down to
// the last layer. No host thread, no poll. Only with the memop on.
//
// RULES (re-review of 6806418da7 + review of 55e90bbbf2, A1): (1) NEVER touch a flag word that is a REQUEST without remembering it: `v` with formhp_serial_not_older(v, use) -- `use` = the use THIS wait expects -- is a
// request of this or a later window (U_k and every request of the next round have exactly the parity the drain would "fix"), so a drain that only compared parities
// lowered real requests: after a SOFT decline the eager loop waits for use >= U_0 and met U_0 - M (the peer deadline), a request that landed after an abort exit was
// lowered, ... (2) EVERY non-consuming exit takes ONE path (A1), not only the arm kernel's soft decline: remember the word ONCE in d_state[FORMHP_PEERWAIT_DRAIN]
// ((1 << 32) | v, FIRST record wins, cleared at every arm), lower it so the NEXT layer's node passes, and the LAST layer's kernel puts the recorded word back by CAS (only a word that is
// still the record minus a multiple of M, at most L of them, is put back); where no body follows in the graph (the C++ loop runs the arm as its own graph) the Python verdict does
// the same from the snapshot (formhp_peer_graph._restore_declined_flag). (3) Never after the last layer (its successor is the next graph launch) -- there it restores.
#define FORMHP_PEERWAIT_DRAIN 7  // d_state word 7 (unused by the door / peer protocol): (1 << 32) | the request flag value a soft decline lowered, 0 = none
__device__ __forceinline__ bool formhp_peerwait_on_now()
{
#ifdef FORMHP_HOST_SIM
    return g_formhp_peerwait_on != 0u;
#else
    return *(volatile uint32_t*) &g_formhp_peerwait_on != 0u;
#endif
}

__device__ __forceinline__ uint32_t formhp_peerwait_cas32(uint32_t* p, uint32_t expect, uint32_t desired)
{
#ifdef FORMHP_HOST_SIM
    uint32_t e = expect;
    __atomic_compare_exchange_n(p, &e, desired, false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE);
    return e;
#else
    return atomicCAS_system(p, expect, desired);
#endif
}

// `use` = the flag value THIS wait expects (round, layer). Review A1: EVERY non-consuming exit takes the same path -- remember the standing request once
// (first record wins), lower it so the next layer's node goes, restore it at the last layer -- so the flag no longer needs a second, arm-only exception.
//
// nemochonk-1219 (m1x), `solo`: the arm wait of the C++ round loop is a graph of its OWN (formhp_peer_graph.PeerArmProgram: the arm kernel + the snapshot, no later layer
// behind it). The node that follows such an arm is NOT layer 1's: it is the layer-0 node of the NEXT GRAPH LAUNCH -- the engine's re-arm with the header's row count
// (formhp_peer_loop.cpp, soft ROWS), the classic arm over the visible request, the body graph's plain layer-0 wait. That node waits for the very parity the standing
// request carries, so a solo arm that lowered the request (rule A1, made for a graph whose layers follow) PARKED its own successor: the engine re-armed at once, nothing
// put U_0 back before that launch (the Python restore runs only after the engine answers), the host waited its 1 s for DONE and aborted the window -- both BAR1 boots of
// 19.12. died in the first decode round whose row count was not the guessed one ('deadline_done raised by participant 2 at seq 28 / 56', engine fixes = 1). A solo arm
// therefore NEVER touches a standing request; a word that is no request is still stepped down once when it carries layer 0's parity (the host's release flip, the control
// wake), so the next arm's node parks again instead of spinning.
__device__ __forceinline__ void formhp_peerwait_drain_next(const FormhpPeerEndpoint& ep, int32_t layer, uint32_t use, bool solo = false)
{
    if (!formhp_peerwait_on_now()) return;
    volatile formhp_u64* st = ep.d_state;
    uint32_t* p = (uint32_t*) (ep.own_win + ep.req_flag_off);
    const uint32_t M = (uint32_t) ep.max_uses_per_window;
    uint32_t j = 0, want = 0;
    if (!formhp_pw_want(ep.counter_base, ep.layers_per_round, ep.max_uses_per_window, layer + 1, &j, &want)) {
        // the LAST layer (or an arithmetic that does not apply): put back the request a soft decline lowered, if the word is still ours
        const formhp_u64 rec = st[FORMHP_PEERWAIT_DRAIN];
        if ((rec >> 32) != 1ull) return;
        #ifndef FORMHP_PEERWAIT_NORESTORE_MUTANT   // MUTANT (CPU tests only): the last layer does not put the declined request back
        const uint32_t orig = (uint32_t) rec;               // only the restore path reads it: declared inside the guard, so the mutant build has no unused variable
        const uint32_t v = formhp_ld_relaxed_sys_u32(p);
        const uint32_t d = orig - v;                      // how far below the original the chain left it
        if (v != orig && M != 0u && d % M == 0u && d / M <= (uint32_t) ep.layers_per_round && !formhp_serial_not_older(v, orig)) (void) formhp_peerwait_cas32(p, v, orig);
#endif
        st[FORMHP_PEERWAIT_DRAIN] = 0ull;
        return;
    }
    for (int tries = 0; tries < 2; ++tries) {
        const uint32_t v = formhp_ld_relaxed_sys_u32(p);
        if (((v >> j) & 1u) == want) return;              // the next node already passes
        const bool is_request = formhp_serial_not_older(v, use);   // a REQUEST (this or a later window) stands in the flag: remember it once, lower it one step so the NEXT node goes, restore at the last layer (A1)
#ifdef FORMHP_PEERWAIT_EARLY_MUTANT
        if (is_request) return;                           // MUTANT (CPU tests only): the old early return -- the next layer's node parks behind the standing request
#endif
#ifndef FORMHP_PEERWAIT_SOLO_MUTANT                       // MUTANT (CPU tests only): a solo arm lowers the standing request like an arm inside the round graph -- the re-arm parks
        if (is_request && solo) return;                   // nemochonk-1219 (m1x): the successor is the next launch's LAYER-0 node -- the request stands, with its parity
#else
        (void) solo;
#endif
        if (is_request && (st[FORMHP_PEERWAIT_DRAIN] >> 32) != 1ull) st[FORMHP_PEERWAIT_DRAIN] = (1ull << 32) | (formhp_u64) v;   // FIRST record wins: the restore at the last layer puts THIS original back, however many skips lower it further
        if (formhp_peerwait_cas32(p, v, v - M) == v) return;
    }
}

// formhp-peerpipe-1026: the request copy of the peer's wait (shared by the plain wait and the pre-armed layer-0 wait).
// formhp-peerrtt-1026 (B): it no longer raises the request-consumed flag -- that sat between the copy and the compute of every layer as an
// st.release.sys (a system fence + a PCIe write on the peer's critical path) and the host reads it only for chunk >= buffer_depth (never at
// decode). formhp_xchg_peer_put_kernel raises it after the partial-arrival flag. (s_use stays in the signature for the callers.)
// FORMHP-SEATROWS, a partner that was told of the rule: the ids and weights of the request, then the h of the rows that were SENT, one behind the other so a pass is full of them; the other rows
// are zeros (nobody computes with them: their weights are masked away). Every thread of the block calls it (it holds barriers).
// `fetch` false: every row is copied, as with the switch. `looks` (FORMHP-ARRIVED): what still carries the mark is counted, in `h_missing` / `other_missing`: the ids and weights of every row, and the h
// of a row that was sent. The h of a row that was not sent never comes and is not asked for; a row whose first weight has not arrived does not say yet which of the two it is, and is left to
// formhp_arrived_rest.
#define FORMHP_ARRIVED_MARK 0x7FA57FA5u  // (what it is: the FORMHP-ARRIVED block below)
__device__ __forceinline__ uint32_t formhp_arrived_missing(const uint4& v)
{
    return v.x == FORMHP_ARRIVED_MARK || v.y == FORMHP_ARRIVED_MARK || v.z == FORMHP_ARRIVED_MARK || v.w == FORMHP_ARRIVED_MARK ? 1u : 0u;
}
static __device__ __forceinline__ void formhp_peer_copy_sent_rows(const uint8_t* src, const uint8_t* ids_src, const uint8_t* w_src, uint4* __restrict__ h_out, int32_t* __restrict__ ids_out,
                                                                  float* __restrict__ w_out, uint32_t n_rows, uint32_t topk, uint32_t row_v4, bool fetch, bool looks, uint32_t& h_missing,
                                                                  uint32_t& other_missing)
{
    constexpr uint32_t WORDS = (FORMHP_SEATROWS_MAX + 31u) / 32u;
    __shared__ uint32_t s_sent[WORDS];               // bit r = row r was sent; with the switch, or without `fetch`: every row
    __shared__ uint32_t s_due[WORDS];                // bit r = row r was sent
    __shared__ uint32_t s_row[FORMHP_SEATROWS_MAX];  // the rows that were sent, in order
    const uint32_t nt = blockDim.x, t = threadIdx.x, n_ids = n_rows * topk;
    const uint32_t every = t == 0u ? *(volatile uint32_t*) &g_formhp_peerrows_every : 0u;  // the switch: one reader, on its way while the weights are
    for (uint32_t i = t; i < WORDS; i += nt) s_sent[i] = s_due[i] = 0u;
    __syncthreads();
    for (uint32_t base = 0; base < n_ids; base += nt * FORMHP_PEER_COPY_UNROLL) {
        uint32_t ia[FORMHP_PEER_COPY_UNROLL], wa[FORMHP_PEER_COPY_UNROLL];
#pragma unroll
        for (int j = 0; j < FORMHP_PEER_COPY_UNROLL; ++j) {
            const uint32_t i = base + (uint32_t) j * nt + t;
            ia[j] = wa[j] = 0u;
            if (i < n_ids) {
                ia[j] = formhp_ld_cv_u32(ids_src + 4u * i);
                wa[j] = formhp_ld_cv_u32(w_src + 4u * i);
            }
        }
#pragma unroll
        for (int j = 0; j < FORMHP_PEER_COPY_UNROLL; ++j) {
            const uint32_t i = base + (uint32_t) j * nt + t;
            if (i < n_ids) {
                ids_out[i] = (int32_t) ia[j];
                w_out[i] = __uint_as_float(wa[j]);
                const bool there = !looks || wa[j] != FORMHP_ARRIVED_MARK;
                if (i % topk == 0u && wa[j] != FORMHP_SEATROWS_NOT_SENT && there) {
                    formhp_atom_or_u32(s_sent + i / topk / 32u, 1u << (i / topk % 32u));
                    if (looks) formhp_atom_or_u32(s_due + i / topk / 32u, 1u << (i / topk % 32u));
                }
                if (looks) other_missing += (ia[j] == FORMHP_ARRIVED_MARK ? 1u : 0u) + (there ? 0u : 1u);
            }
        }
    }
    if (every != 0u || (t == 0u && !fetch))
        for (uint32_t w = 0; w < WORDS && 32u * w < n_rows; ++w) formhp_atom_or_u32(s_sent + w, n_rows - 32u * w >= 32u ? ~0u : (1u << (n_rows - 32u * w)) - 1u);
    __syncthreads();
    uint32_t n_sent = 0;
#pragma unroll
    for (uint32_t w = 0; w < WORDS; ++w) n_sent += formhp_popc32(s_sent[w]);
    for (uint32_t r = t; r < n_rows; r += nt) {
        const uint32_t w = r / 32u, bit = 1u << (r % 32u), m = s_sent[w];
        if ((m & bit) == 0u) continue;
        uint32_t before = formhp_popc32(m & (bit - 1u));
        for (uint32_t k = 0; k < w; ++k) before += formhp_popc32(s_sent[k]);
        s_row[before] = r;
    }
    __syncthreads();
    const uint32_t hv = n_sent * row_v4;
    for (uint32_t base = 0; base < hv; base += nt * FORMHP_PEER_COPY_UNROLL) {
        uint4 v[FORMHP_PEER_COPY_UNROLL];
        uint32_t at[FORMHP_PEER_COPY_UNROLL];
#pragma unroll
        for (int j = 0; j < FORMHP_PEER_COPY_UNROLL; ++j) {
            const uint32_t i = base + (uint32_t) j * nt + t;
            v[j] = make_uint4(0u, 0u, 0u, 0u);
            at[j] = 0u;
            if (i < hv) {
                at[j] = s_row[i / row_v4] * row_v4 + i % row_v4;
                v[j] = formhp_ld_cv_v4(src + 16u * at[j]);
            }
        }
#pragma unroll
        for (int j = 0; j < FORMHP_PEER_COPY_UNROLL; ++j)
            if (base + (uint32_t) j * nt + t < hv) {
                if (looks) {
                    const uint32_t r = at[j] / row_v4;
                    if ((s_due[r / 32u] >> (r % 32u) & 1u) != 0u) h_missing += formhp_arrived_missing(v[j]);
                    else v[j] = make_uint4(0u, 0u, 0u, 0u);  // copied because all of them are: what lies there is the mark
                }
                h_out[at[j]] = v[j];
            }
    }
    for (uint32_t i = t; i < n_rows * row_v4; i += nt)
        if ((s_sent[i / row_v4 / 32u] >> (i / row_v4 % 32u) & 1u) == 0u) h_out[i] = make_uint4(0u, 0u, 0u, 0u);
}

// ===============================================================================================================
// FORMHP-ARRIVED: is every byte of a request there once its flag is? A card that promises nothing about the order of other cards' writes finds out for itself.
//
// The host card's put writes a request into this card's memory over the bus: header, h, ids, weights, a system fence, the flag. What each part of that way promises:
//   the writer    fence.sc.sys orders its stores for the threads "in the current program" (PTX ISA, scope .sys). The reader is another process's kernel on another card, and a posted write has no receipt.
//   the bus       posted writes of one sender do not pass each other, unless the LATER one carries Relaxed Ordering (PCIe Base Specification, transaction ordering, A2a / A2b).
//   the reader    CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WRITES_ORDERING. An RTX 5090 says OWNER (100): "Natively, the device can consistently consume remote writes" (cuda.h). An RTX 3080 says NONE (0):
//                 "The device does not natively support ordering of remote writes. cuFlushGPUDirectRDMAWrites() can be leveraged if supported" -- a call of the processor, and none is in this way.
// So a 3080's kernel may see the flag and still find, in some places, the bytes of the request before: numbers like any others, and nobody would notice. It has not been seen: 835 584 requests of
// FORMHP-PEER-ORDER at 58 starts were whole at the first look. That allows one in 279 000 (95 %), and a decode sends each card 3 000 a second.
//
//   put    (partner) FORMHP_ARRIVED_MARK over every byte of the request it answers, ahead of the answer's flag: the host writes there again only when it has that answer.
//   wait   (partner) what still carries the mark behind the flag has not arrived: it is counted and read again until it is there.
//   A request to a seat with nothing to compute has no h, and says so where it would begin (FORMHP_NO_H): header, ids and weights are looked at, the h buffer is zeroed.
//
// The sender knows nothing of it and nobody has to agree on anything. The mark is no value of a request: as two bf16 and as one fp32 it is a signalling NaN of a pattern of its own (a card's own NaN is
// 0x7FFF / 0x7FFFFFFF), as an id it lies above every expert, as a row or chunk count above every slot. (The header's first word is a serial number and takes every value; the wait knows which one it is.)
//
// Which bytes carry the mark: g_formhp_arrived_laid. Requests are numbered through (round * layers + layer), so a request S finds the marks whole where the answer to S - 1 laid them; if anything else
// came in between (an eager round, a prefill, a round that ended early) it cannot be looked at, is counted as such, and its answer lays the marks over everything they ever covered.
//
// Rows that were not sent (FORMHP-SEATROWS, a V100): the request says which, in the first weight of each. Their h never comes, so nobody waits for it; everything else of the request is looked at as on
// a card that gets every row. Where the host did not write the mark lies still, so the answer lays it over the rest alone: the header, the rows that were sent, every id and weight, and the first piece of
// h, where a request without one says so. Over everything it does where the request had not found the marks whole; and an answer that is left out (the round has ended) leaves word that they are not.
//
// A window in the host's memory needs none of this: there no card consumes another's writes. What the writer's fence has made visible in the system's memory every user of it reads there.
// A partner whose put runs as a grid lays no marks (its blocks would have to agree on a word the switch can turn between them); its start says so.
// ===============================================================================================================
#define FORMHP_ARRIVED_VALID (1ull << 32)
#define FORMHP_ARRIVED_STATS 8
#define FORMHP_ARRIVED_PATIENCE_NS 1000000000ull  // how long a late piece is waited for where the endpoint names no deadline
enum {
    FORMHP_AR_LOOKED = 0,   // requests whose every byte was looked at
    FORMHP_AR_BLIND = 1,    // requests that could not be looked at (the marks were not laid)
    FORMHP_AR_LATE = 2,     // requests with something missing behind their flag
    FORMHP_AR_PIECES = 3,   // what was missing at the first look, summed: 16-byte groups of h, ids, weights, headers
    FORMHP_AR_MAX_NS = 4,   // the longest wait for it
    FORMHP_AR_GAVE_UP = 5,  // requests that never became whole (the round ends with a named PROTOCOL abort)
    FORMHP_AR_LAST = 6,     // VALID | number of the last late request
    FORMHP_AR_EMPTY = 7,    // requests without an h, among those looked at
};
__device__ uint32_t g_formhp_arrived;            // != 0: this card lays marks and looks for them. A word of the card's memory: the switch turns it while rounds run, one thread of a kernel reads it
__device__ formhp_u64 g_formhp_arrived_laid[3];  // [0] VALID | number of the request whose answer laid the marks, [1] bytes of the slot that carry them, [2] the slot
__device__ formhp_u64 g_formhp_arrived_stats[FORMHP_ARRIVED_STATS];

struct FormhpArrivedLaid {
    uint32_t on;
    formhp_u64 seq, bytes, slot;
};
// One thread, with its kernel's first loads: four more in flight, none waited for on its own.
__device__ __forceinline__ FormhpArrivedLaid formhp_arrived_ask()
{
    volatile formhp_u64* laid = g_formhp_arrived_laid;
    FormhpArrivedLaid a;
    a.on = *(volatile uint32_t*) &g_formhp_arrived;
    a.seq = laid[0];
    a.bytes = laid[1];
    a.slot = laid[2];
    return a;
}
__device__ __forceinline__ formhp_u64 formhp_arrived_bytes(const FormhpPeerEndpoint& ep, int32_t n_rows)
{
    return (FORMHP_XCHG_HEADER_BYTES + (formhp_u64) (uint32_t) n_rows * (ep.hidden * 2ull + ep.topk * 8ull) + 15ull) / 16ull * 16ull;
}
// Request `seq` of `bytes` bytes found every place it writes to under the mark.
__device__ __forceinline__ bool formhp_arrived_laid_for(const FormhpArrivedLaid& a, const uint8_t* slot, uint32_t seq, formhp_u64 bytes)
{
    return a.on != 0u && a.seq == (FORMHP_ARRIVED_VALID | (formhp_u64) (uint32_t) (seq - 1u)) && a.slot == (formhp_u64) (uintptr_t) slot && bytes <= a.bytes;
}
__device__ __forceinline__ void formhp_arrived_longest(formhp_u64 ns)
{
    volatile formhp_u64* st = g_formhp_arrived_stats;
    if (ns > st[FORMHP_AR_MAX_NS]) st[FORMHP_AR_MAX_NS] = ns;
}
__device__ __forceinline__ formhp_u64 formhp_arrived_patience(const FormhpPeerEndpoint& ep) { return ep.deadline_ns != 0ull ? ep.deadline_ns : FORMHP_ARRIVED_PATIENCE_NS; }

// Is the header of request `seq` there, all four words of it?
__device__ __forceinline__ bool formhp_arrived_header_there(const uint4& hdr, uint32_t seq)
{
    return hdr.y != FORMHP_ARRIVED_MARK && hdr.z != FORMHP_ARRIVED_MARK && hdr.w != FORMHP_ARRIVED_MARK && (hdr.x != FORMHP_ARRIVED_MARK || seq == FORMHP_ARRIVED_MARK);
}

// Thread 0, right behind the flag: may this request be looked at, and is its header there?
enum { FORMHP_LOOK_OFF = 0, FORMHP_LOOK_BLIND = 1, FORMHP_LOOK_ON = 2, FORMHP_LOOK_LATE = 3 };  // off | the marks were not laid | look | look, and the header was late (the request counts as late already)
__device__ __forceinline__ int formhp_arrived_header(const FormhpPeerEndpoint& ep, const FormhpArrivedLaid& a, uint32_t seq, int32_t n_rows, uint4* hdr)
{
    volatile formhp_u64* st = g_formhp_arrived_stats;
    if (a.on == 0u) return FORMHP_LOOK_OFF;
    if (!formhp_arrived_laid_for(a, ep.own_win + ep.req_slot_off, seq, formhp_arrived_bytes(ep, n_rows))) return FORMHP_LOOK_BLIND;
    if (formhp_arrived_header_there(*hdr, seq)) return FORMHP_LOOK_ON;
    const formhp_u64 t0 = formhp_now_ns(), patience = formhp_arrived_patience(ep);
    while (!formhp_arrived_header_there(*hdr, seq) && formhp_now_ns() - t0 <= patience) *hdr = formhp_ld_cv_v4(ep.own_win + ep.req_slot_off);
    st[FORMHP_AR_LATE] = st[FORMHP_AR_LATE] + 1ull;
    st[FORMHP_AR_PIECES] = st[FORMHP_AR_PIECES] + 1ull;
    st[FORMHP_AR_LAST] = FORMHP_ARRIVED_VALID | (formhp_u64) seq;
    if (!formhp_arrived_header_there(*hdr, seq)) st[FORMHP_AR_GAVE_UP] = st[FORMHP_AR_GAVE_UP] + 1ull;  // (the caller ends the round: this is no header of a request)
    formhp_arrived_longest(formhp_now_ns() - t0);
    return FORMHP_LOOK_LATE;
}

// Something was missing: every thread reads what it is responsible for again until all of it is there. Rare, so it is a call and not a part of the copy. If it never comes the round ends by name.
// `h_missing` / `other_missing`: this thread's pieces of h, and of ids and weights, that carried the mark at the first look. `solo`: as in formhp_peerwait_drain_next.
// Which rows were sent at all it reads off the request itself on every pass, whatever this card was told of the rule: a row that was not sent is zeros, and never waited for.
static __device__ __noinline__ void formhp_arrived_rest(const FormhpPeerEndpoint& ep, uint4* __restrict__ h_out, int32_t* __restrict__ ids_out, float* __restrict__ w_out, int32_t n_rows, int32_t layer,
                                                        uint32_t use, int look, uint32_t h_missing, uint32_t other_missing, int solo)
{
    constexpr uint32_t WORDS = (FORMHP_SEATROWS_MAX + 31u) / 32u;
    __shared__ formhp_u64 s_ext;
    __shared__ uint32_t s_came[WORDS], s_gone[WORDS];  // bit r = the first weight of row r is there and says that the row was sent, or that it was not
    const uint32_t hv = (uint32_t) n_rows * ep.hidden / 8u, n_ids = (uint32_t) n_rows * ep.topk, nt = blockDim.x, row_v4 = ep.hidden / 8u;
    const bool by_rows = n_rows <= FORMHP_SEATROWS_MAX && ep.hidden % 8u == 0u;  // (more rows than that: every one travels)
    const uint8_t* src = ep.own_win + ep.req_slot_off + FORMHP_XCHG_HEADER_BYTES;
    const uint8_t* ids_src = src + (size_t) n_rows * ep.hidden * 2u;
    const uint8_t* w_src = ids_src + (size_t) n_ids * 4u;
    const formhp_u64 t0 = formhp_now_ns(), patience = formhp_arrived_patience(ep);
    if (threadIdx.x == 0) s_ext = 0ull;
    bool whole = false, empty = false;  // empty: this request has no h
    for (;;) {
        bool left = false;
        if (!empty) empty = __syncthreads_or(threadIdx.x == 0 && hv != 0u && formhp_is_no_h(formhp_ld_cv_v4(src)) ? 1 : 0) != 0;
        for (uint32_t i = threadIdx.x; i < WORDS; i += nt) {
            s_came[i] = by_rows ? 0u : ~0u;
            s_gone[i] = 0u;
        }
        __syncthreads();
        for (uint32_t i = threadIdx.x; i < n_ids; i += nt) {
            const uint32_t a = formhp_ld_cv_u32(ids_src + 4u * i), b = formhp_ld_cv_u32(w_src + 4u * i);
            ids_out[i] = (int32_t) a;
            w_out[i] = __uint_as_float(b);
            left = left || a == FORMHP_ARRIVED_MARK || b == FORMHP_ARRIVED_MARK;
            if (by_rows && i % ep.topk == 0u && b != FORMHP_ARRIVED_MARK) formhp_atom_or_u32((b != FORMHP_SEATROWS_NOT_SENT ? s_came : s_gone) + i / ep.topk / 32u, 1u << (i / ep.topk % 32u));
        }
        __syncthreads();
        if (!empty)
            for (uint32_t i = threadIdx.x; i < hv; i += nt) {
                const uint32_t r = by_rows ? i / row_v4 : 0u, bit = 1u << (r % 32u);
                if (((s_came[r / 32u] | s_gone[r / 32u]) & bit) == 0u) continue;  // its word is still on its way (`left` says so): what was copied and counted stays until it is clear
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                if ((s_came[r / 32u] & bit) != 0u) v = formhp_ld_cv_v4(src + 16u * i);
                else if ((s_gone[r / 32u] & bit) != 0u) h_missing -= formhp_arrived_missing(h_out[i]);  // copied with all the others, counted by this thread, and never on its way
                h_out[i] = v;
                left = left || formhp_arrived_missing(v) != 0u;
            }
        if (__syncthreads_or(left ? 1 : 0) == 0) {
            whole = true;
            break;
        }
        bool over = false;  // one thread's look and clock, one decision
        if (threadIdx.x == 0) {
            const formhp_u64 ext = ep.abort_mirror != nullptr ? formhp_ld_relaxed_sys(ep.abort_mirror) : 0ull;
            if (formhp_peer_mirror_hard(ext)) s_ext = ext;  // the round was ended elsewhere: that is its reason, not this wait
            over = s_ext != 0ull || formhp_now_ns() - t0 > patience;
        }
        if (__syncthreads_or(over ? 1 : 0) != 0) break;
    }
    const uint32_t mine = (empty ? 0u : h_missing) + other_missing;
    if (mine != 0u) (void) formhp_atom_add_gpu_u64(g_formhp_arrived_stats + FORMHP_AR_PIECES, (formhp_u64) mine);
    const bool late = __syncthreads_or(mine != 0u ? 1 : 0) != 0;
    if (threadIdx.x == 0 && whole && !late) {
        if (empty) (void) formhp_atom_add_gpu_u64(g_formhp_arrived_stats + FORMHP_AR_EMPTY, 1ull);  // nothing was late: there is no h
    } else if (threadIdx.x == 0) {
        if (empty) (void) formhp_atom_add_gpu_u64(g_formhp_arrived_stats + FORMHP_AR_EMPTY, 1ull);
        volatile formhp_u64* st = g_formhp_arrived_stats;
        uint32_t seq = 0, u = 0;
        formhp_peer_ids(ep, ((volatile formhp_u64*) ep.d_state)[FORMHP_DSTATE_ROUND], layer, &seq, &u);
        const formhp_u64 waited = formhp_now_ns() - t0;
        if (look != FORMHP_LOOK_LATE) st[FORMHP_AR_LATE] = st[FORMHP_AR_LATE] + 1ull;
        st[FORMHP_AR_LAST] = FORMHP_ARRIVED_VALID | (formhp_u64) seq;
        formhp_arrived_longest(waited);
        if (!whole) {
            if (s_ext != 0ull) {
                formhp_peer_abort(ep, s_ext, seq, FORMHP_ARRIVED_MARK, waited, FORMHP_WAIT_ABORTED, 0ull);
            } else {
                st[FORMHP_AR_GAVE_UP] = st[FORMHP_AR_GAVE_UP] + 1ull;
                formhp_peer_abort(ep, formhp_abort_word(FORMHP_ABORT_PROTOCOL, FORMHP_PARTICIPANT_HOST, seq), seq, FORMHP_ARRIVED_MARK, waited, FORMHP_WAIT_TIMEOUT, 0ull);
            }
            formhp_peerwait_drain_next(ep, layer, use, solo != 0);
        }
    }
    if (!whole || empty)
        for (uint32_t i = threadIdx.x; i < hv; i += nt) h_out[i] = make_uint4(0u, 0u, 0u, 0u);
    if (!whole) {  // the rest of the round runs over zeros and answers nothing, like every round that ends early
        for (uint32_t i = threadIdx.x; i < n_ids; i += nt) {
            ids_out[i] = 0;
            w_out[i] = 0.0f;
        }
    }
    __syncthreads();
}

// The put's part. Thread 0 decides with its first loads what is to be laid (0 = nothing) and whether the request had found the marks whole, every thread of the block lays its share, and thread 0 notes it.
__device__ __forceinline__ void formhp_arrived_plan(const FormhpPeerEndpoint& ep, const FormhpArrivedLaid& a, uint32_t seq, int32_t n_rows, formhp_u64* lay, formhp_u64* cover, uint32_t* whole)
{
    const uint8_t* slot = ep.own_win + ep.req_slot_off;
    const formhp_u64 bytes = formhp_arrived_bytes(ep, n_rows);
    const formhp_u64 before = a.slot == (formhp_u64) (uintptr_t) slot && (a.seq & FORMHP_ARRIVED_VALID) != 0ull ? a.bytes : 0ull;
    *whole = formhp_arrived_laid_for(a, slot, seq, bytes) ? 1u : 0u;
    *cover = before > bytes ? before : bytes;
    *lay = a.on == 0u ? 0ull : *whole != 0u ? bytes : *cover;
}
// `s_sent`: one word a row, 0 = the h of this row was not sent, so the marks are whole there; null = over all of it.
__device__ __forceinline__ void formhp_arrived_lay(const FormhpPeerEndpoint& ep, formhp_u64 lay, int32_t n_rows, const uint32_t* s_sent)
{
    uint8_t* slot = ep.own_win + ep.req_slot_off;
    const uint4 m = make_uint4(FORMHP_ARRIVED_MARK, FORMHP_ARRIVED_MARK, FORMHP_ARRIVED_MARK, FORMHP_ARRIVED_MARK);
    const uint32_t n = (uint32_t) (lay / 16ull), t = threadIdx.x, nt = blockDim.x;
    if (s_sent == nullptr || n == 0u) {
        for (uint32_t i = t; i < n; i += nt) formhp_st_wt_v4(slot + 16ull * i, m);
        return;
    }
    const uint32_t h = FORMHP_XCHG_HEADER_BYTES / 16u, per_row = ep.hidden / 8u, hv = (uint32_t) n_rows * per_row;  // 16-byte pieces: of the header, of a row, of all rows
    for (uint32_t i = t; i <= h; i += nt) formhp_st_wt_v4(slot + 16ull * i, m);
    for (uint32_t i = t; i < hv; i += nt)
        if (s_sent[i / per_row] != 0u) formhp_st_wt_v4(slot + 16ull * (h + i), m);
    for (uint32_t i = h + hv + t; i < n; i += nt) formhp_st_wt_v4(slot + 16ull * i, m);
}
__device__ __forceinline__ void formhp_arrived_note(const FormhpPeerEndpoint& ep, formhp_u64 lay, formhp_u64 cover, uint32_t seq)
{
    if (lay == 0ull) return;
    volatile formhp_u64* laid = g_formhp_arrived_laid;
    laid[1] = cover;
    laid[2] = (formhp_u64) (uintptr_t) (ep.own_win + ep.req_slot_off);
    laid[0] = FORMHP_ARRIVED_VALID | (formhp_u64) seq;
}

// Every thread calls it after the block barrier that orders thread 0's acquire (and the abort word) before the loads. `look`: formhp_arrived_header's word (block-uniform).
__device__ __forceinline__ void formhp_peer_copy_request(const FormhpPeerEndpoint& ep, uint4* __restrict__ h_out, int32_t* __restrict__ ids_out,
                                                         float* __restrict__ w_out, int32_t n_rows, int32_t layer, int s_skip, uint32_t s_use, int look = FORMHP_LOOK_OFF, int solo = 0)
{
    uint32_t h_missing = 0u, other_missing = 0u;  // this thread's pieces that still carry the mark: of h, of ids and weights
    if (n_rows > 0) {
        const uint32_t hv = (uint32_t) n_rows * ep.hidden / 8u;  // uint4 = 8 bf16
        const uint32_t n_ids = (uint32_t) n_rows * ep.topk;
        const uint8_t* src = ep.own_win + ep.req_slot_off + FORMHP_XCHG_HEADER_BYTES;
        const uint8_t* ids_src = src + (size_t) n_rows * ep.hidden * 2u;
        const uint8_t* w_src = ids_src + (size_t) n_ids * 4u;
        const uint32_t nt = blockDim.x;
        const bool looks = look >= FORMHP_LOOK_ON, fetch = (g_formhp_peerrows & FORMHP_PEERROWS_FETCH) != 0u;  // (a constant load for every other card)
        if (!s_skip && (fetch || (looks && g_formhp_peerrows != 0u)) && n_rows <= FORMHP_SEATROWS_MAX && ep.hidden % 8u == 0u) {
            formhp_peer_copy_sent_rows(src, ids_src, w_src, h_out, ids_out, w_out, (uint32_t) n_rows, ep.topk, ep.hidden / 8u, fetch, looks, h_missing, other_missing);
        } else if (!s_skip) {
            // formhp-peerrtt-1026 (A): the request copy with the loads of a whole pass IN FLIGHT. The old loop did `h_out[i] = ld.cv(...)`
            // one trip at a time (5 serial VRAM latencies for 4 rows) and then ids / w (2 more); the volatile asm and the store behind
            // each load kept the next load from issuing. Now every thread issues its FORMHP_PEER_COPY_UNROLL h loads and its first
            // ids / w pair BEFORE the first store: ~one VRAM latency per pass, and a decode request (<= 8 rows) is 1-2 passes.
            for (uint32_t base = 0; base < hv || base < n_ids; base += nt * FORMHP_PEER_COPY_UNROLL) {
                uint4 r[FORMHP_PEER_COPY_UNROLL];
                uint32_t ia[FORMHP_PEER_COPY_UNROLL], wa[FORMHP_PEER_COPY_UNROLL];
#pragma unroll
                for (int j = 0; j < FORMHP_PEER_COPY_UNROLL; ++j) {
                    const uint32_t i = base + (uint32_t) j * nt + threadIdx.x;
                    r[j] = make_uint4(0u, 0u, 0u, 0u);
                    ia[j] = wa[j] = 0u;
                    if (i < hv) r[j] = formhp_ld_cv_v4(src + 16u * i);
                    if (i < n_ids) {
                        ia[j] = formhp_ld_cv_u32(ids_src + 4u * i);
                        wa[j] = formhp_ld_cv_u32(w_src + 4u * i);
                    }
                }
#pragma unroll
                for (int j = 0; j < FORMHP_PEER_COPY_UNROLL; ++j) {
                    const uint32_t i = base + (uint32_t) j * nt + threadIdx.x;
                    if (i < hv) h_out[i] = r[j];
                    if (i < n_ids) {
                        ids_out[i] = (int32_t) ia[j];
                        w_out[i] = __uint_as_float(wa[j]);
                    }
                    if (look >= FORMHP_LOOK_ON) {
                        h_missing += formhp_arrived_missing(r[j]);
                        other_missing += (ia[j] == FORMHP_ARRIVED_MARK ? 1u : 0u) + (wa[j] == FORMHP_ARRIVED_MARK ? 1u : 0u);
                    }
                }
            }
        } else {  // drained: the round goes on over zeros (no NaN, no foreign bytes) and puts nothing
            for (uint32_t i = threadIdx.x; i < hv; i += nt) h_out[i] = make_uint4(0u, 0u, 0u, 0u);
            for (uint32_t i = threadIdx.x; i < n_ids; i += nt) {
                ids_out[i] = 0;
                w_out[i] = 0.0f;
            }
        }
    }
    // every load of the slot has returned before the host may overwrite it (either barrier)
    if (look >= FORMHP_LOOK_ON && !s_skip) {
        if (__syncthreads_or((h_missing | other_missing) != 0u ? 1 : 0) != 0) formhp_arrived_rest(ep, h_out, ids_out, w_out, n_rows, layer, s_use, look, h_missing, other_missing, solo);
    } else {
        __syncthreads();
    }
    if (threadIdx.x == 0 && look != FORMHP_LOOK_OFF && !s_skip) (void) formhp_atom_add_gpu_u64(g_formhp_arrived_stats + (look == FORMHP_LOOK_BLIND ? FORMHP_AR_BLIND : FORMHP_AR_LOOKED), 1ull);
    if (threadIdx.x == 0 && g_formhp_peerrows != 0u) {  // FORMHP-SEATROWS: the put of this request reads the rows' marks there
        volatile formhp_u64* rq = g_formhp_peerrows_req;
        rq[1] = (formhp_u64) (uintptr_t) w_out;
        rq[0] = s_skip ? 0ull : FORMHP_SEATROWS_VALID | (formhp_u64) s_use;
    }
    if (threadIdx.x == 0 && !s_skip) formhp_trace_x(ep.trace, layer, FORMHP_TRACE_COPY_END);
}

// One block, FORMHP_PEER_WAIT_THREADS threads. Thread 0 spins; then the block copies the request (16 B uncached loads for h, 4 B for
// ids / w: their base is only 8 B aligned for odd row counts) into the static buffers h_out bf16 [n_rows, hidden] (16 B aligned),
// ids_out i32 / w_out f32 [n_rows, topk]; then thread 0 raises the request-consumed flag in the host window (the eager peer does the same
// right after its unpack; the host's credit wait reads it only for chunk >= buffer_depth, i.e. never at decode).
// formhp-peerchain-1029: the body of the plain wait as a device function (the shared words are the calling kernel's), so the classify-folded
// wait below runs the very same spin / header check / copy; formhp_xchg_peer_wait_kernel is this body and nothing else (unchanged code).
__device__ __forceinline__ void formhp_peer_wait_core(const FormhpPeerEndpoint& ep, uint4* __restrict__ h_out, int32_t* __restrict__ ids_out,
                                                      float* __restrict__ w_out, int32_t n_rows, int32_t layer, uint32_t& s_use, int& s_skip, int& s_look)
{
    if (threadIdx.x == 0) {
        formhp_trace_x(ep.trace, layer, FORMHP_TRACE_WAIT_ENTER);
        volatile formhp_u64* st = ep.d_state;
        uint32_t seq = 0, use = 0;
        const formhp_u64 round = st[FORMHP_DSTATE_ROUND], ended = st[FORMHP_DSTATE_ABORT];
        const FormhpArrivedLaid laid = formhp_arrived_ask();  // FORMHP-ARRIVED
        s_look = FORMHP_LOOK_OFF;
        formhp_peer_ids(ep, round, layer, &seq, &use);
        s_use = use;
        bool skip = ended != 0ull || n_rows <= 0;
        if (!skip) {
            const uint32_t* flag = (const uint32_t*) (ep.own_win + ep.req_flag_off);
            const formhp_u64 t0 = formhp_now_ns();
            uint32_t v = 0, fails = 0;
            formhp_u64 ext = 0ull;
            int rc = 0;  // 0 ok, 1 released through the mirror, 2 deadline
            for (;;) {
                if (formhp_flag_reached(flag, use, &v)) break;
                ++fails;
                if (ep.abort_mirror != nullptr && (fails & ep.probe_mask) == 0u && formhp_peer_mirror_hard(ext = formhp_ld_relaxed_sys(ep.abort_mirror))) {
                    rc = 1;
                    break;
                }
                if (ep.deadline_ns != 0ull && formhp_now_ns() - t0 > ep.deadline_ns) {
                    v = formhp_ld_acquire_sys_u32(flag);  // the verdict is never made on a stale value
                    if (formhp_serial_not_older(v, use)) break;
                    rc = (ep.abort_mirror != nullptr && formhp_peer_mirror_hard(ext = formhp_ld_relaxed_sys(ep.abort_mirror))) ? 1 : 2;
                    break;
                }
            }
            const formhp_u64 waited = formhp_now_ns() - t0;
            if (rc == 1) {
                formhp_peer_abort(ep, ext, seq, v, waited, FORMHP_WAIT_ABORTED, 0ull);
                skip = true;
            } else if (rc == 2) {
                formhp_peer_abort(ep, formhp_abort_word(FORMHP_ABORT_DEADLINE_REQ, FORMHP_PARTICIPANT_HOST, seq), seq, v, waited, FORMHP_WAIT_TIMEOUT, 0ull);
                skip = true;
            } else {
                // formhp-peerrtt-1026 (A): the 16 B header in ONE uncached vector load (written by one 16 B store: one transaction), not four
                formhp_trace_x(ep.trace, layer, FORMHP_TRACE_FLAG_SEEN);  // formhp-peerrtt-1026 (F): the request flag is in (WAIT_OK - FLAG_SEEN = header check)
                uint4 hdr = formhp_ld_cv_v4(ep.own_win + ep.req_slot_off);
                s_look = formhp_arrived_header(ep, laid, seq, n_rows, &hdr);
                const uint32_t h_seq = hdr.x, h_chunk = hdr.y, h_n = hdr.z, h_rows = hdr.w;
                if (h_seq != seq || h_chunk != 0u || h_n != 1u || h_rows != (uint32_t) n_rows) {
                    formhp_peer_abort(ep, formhp_abort_word(FORMHP_ABORT_PROTOCOL, FORMHP_PARTICIPANT_HOST, seq), seq,
                                      ((formhp_u64) h_seq << 32) | h_rows, waited, FORMHP_WAIT_OK, ((formhp_u64) h_chunk << 32) | h_n);
                    skip = true;
                }
            }
        }
        s_skip = skip || st[FORMHP_DSTATE_ABORT] != 0ull;
        if (s_skip) formhp_peerwait_drain_next(ep, layer, use);  // formhp-spinwait-1110: a skipped / aborted wait lets the NEXT layer's memop node go (A1: same remember/lower path as the arm kernel)
        formhp_trace_x(ep.trace, layer, FORMHP_TRACE_WAIT_OK);
    }
    __syncthreads();  // thread 0's acquire (and the abort word) are ordered before every thread's loads below
    formhp_peer_copy_request(ep, h_out, ids_out, w_out, n_rows, layer, s_skip, s_use, s_look);
}

__global__ void __launch_bounds__(FORMHP_PEER_WAIT_THREADS)
formhp_xchg_peer_wait_kernel(FormhpPeerEndpoint ep, uint4* __restrict__ h_out, int32_t* __restrict__ ids_out, float* __restrict__ w_out, int32_t n_rows,
                             int32_t layer)
{
    __shared__ uint32_t s_use;
    __shared__ int s_skip, s_look;
    formhp_peer_wait_core(ep, h_out, ids_out, w_out, n_rows, layer, s_use, s_skip, s_look);
}

// ---------------------------------------------------------------------------------------------------------------
// formhp-peerchain-1029 (P2.6 step 2a, FORMHP-PEERCLS): the peer's classify + weight mask FOLDED INTO its wait kernel.
// formb187b FORMHP-PEERGRAPH bs1: compute_layer_us 63.5 per layer on the 3080 against 34.7 us fixed on the 5090; every graph node of the peer
// layer costs its launch gap on top of its work (~3.7 us each, FORMHP-GRAPHCLOCK host split). The round graph's layer was: wait (+copy),
// Triton classify_lookups, torch.where(slots >= 0, w, 0), the Marlin chain, put. The block that just copied ids / w into the static buffers
// now classifies them in place (the request is already in this block's L1/L2): per lane EXACTLY formhp_classify_kernel._classify_lookups_kernel
// (tier / slot / CPU row of (layer, id) from the tier map, out-of-range ids in no tier + the sticky err, -1 = a masked lane, the per-expert
// counts) and the masked weight of THIS card's tier (w where by_tier[my_tier] >= 0, +0.0 elsewhere -- torch.where's +0.0). Same integers,
// same float bits (a select, no arithmetic): the Marlin call gets the same inputs, so the partial is bit-identical. Two graph nodes fewer per
// layer. formhp_xchg_peer_classify_kernel runs the same lane function alone: the boot self-test compares it with the Triton kernel + where.
// A drained wait zero-fills ids / w: the folded classify then classifies zeros, exactly like the separate kernel did on the drained buffers.
// ---------------------------------------------------------------------------------------------------------------
typedef struct FormhpPeerClassify {
    const uint8_t* tier_of;  // u8  [layers, E] (ExpertTierMap.tier_of, VRAM)
    const int16_t* slot_of;  // i16 [layers, E]
    const int32_t* cpu_row;  // i32 [layers, E]
    uint8_t* tier_out;       // u8  [n]  (ClassifyWorkspace.tier)
    int16_t* slot_out;       // i16 [n]  (ClassifyWorkspace.slot)
    int32_t* row_out;        // i32 [n]  (ClassifyWorkspace.row)
    int32_t* by_tier;        // i32 [n_tiers, n] (ClassifyWorkspace.by_tier; n = n_rows * topk of THIS launch, the stride of the lanes)
    int32_t* counts;         // i32 [E]  (accumulated; zeroed once per round by reset_lookup_stats)
    int32_t* err;            // i32 [1]  sticky: an id outside -1..E-1
    float* wts_out;          // f32 [n]  w where by_tier[my_tier] >= 0, +0.0 elsewhere
    uint32_t num_experts;
    uint32_t num_layers;
    uint32_t my_tier;        // 0 .. n_tiers - 1 (a peer: 1 / 2 for the 3080 seats, 4 / 5 for the seats 2 / 3 of a four-partner world)
    uint32_t n_tiers;        // formhp-einecode LA12g A3 (was ``pad``): the lanes written (the workspace's rows); 0 = the four lanes of the two-partner world, as before
} FormhpPeerClassify;
#define FORMHP_PEER_CLS_MAX_TIERS 8u

#ifndef FORMHP_HOST_SIM
__device__ __forceinline__ void formhp_atom_add_i32(int32_t* p, int32_t v) { atomicAdd(p, v); }
__device__ __forceinline__ void formhp_atom_max_i32(int32_t* p, int32_t v) { atomicMax(p, v); }
#endif

// Every thread classifies the lanes i == threadIdx.x (mod blockDim.x); callers order the ids / w stores before it (block barrier).
__device__ __forceinline__ void formhp_peer_classify_lanes(const FormhpPeerClassify& c, const int32_t* __restrict__ ids, const float* __restrict__ w,
                                                           uint32_t n, int32_t layer)
{
    for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
        const int32_t id = ids[i];
        const bool valid = id >= 0 && (uint32_t) id < c.num_experts;
        const uint32_t safe = valid ? (uint32_t) id : 0u;
        const size_t at = (size_t) (uint32_t) layer * c.num_experts + safe;
        const uint32_t tier = valid ? (uint32_t) c.tier_of[at] : 255u;
        const int32_t slot = valid ? (int32_t) c.slot_of[at] : -1;
        const int32_t row = valid ? c.cpu_row[at] : -1;
        c.tier_out[i] = (uint8_t) tier;
        c.slot_out[i] = (int16_t) slot;
        c.row_out[i] = row;
        int32_t mine = -1;
        const uint32_t nt = c.n_tiers ? c.n_tiers : 4u;   // LA12g A3: 0 = the four lanes, as before (the loop is the unrolled one for a plain 3080 launch)
        for (uint32_t t = 0; t < nt; ++t) {
            const int32_t v = (valid && tier == t) ? (t == 3u ? row : slot) : -1;
            c.by_tier[(size_t) t * n + i] = v;
            if (t == c.my_tier) mine = v;
        }
        c.wts_out[i] = mine >= 0 ? w[i] : 0.0f;
        if (valid) formhp_atom_add_i32(c.counts + safe, 1);
        if (!valid && id != -1) formhp_atom_max_i32(c.err, 1);  // formhp-adaptk-1028: -1 is a masked verify row's lane, not an error
    }
}

__global__ void __launch_bounds__(FORMHP_PEER_WAIT_THREADS)
formhp_xchg_peer_wait_cls_kernel(FormhpPeerEndpoint ep, FormhpPeerClassify c, uint4* __restrict__ h_out, int32_t* __restrict__ ids_out,
                                 float* __restrict__ w_out, int32_t n_rows, int32_t layer)
{
    __shared__ uint32_t s_use;
    __shared__ int s_skip, s_look;
    formhp_peer_wait_core(ep, h_out, ids_out, w_out, n_rows, layer, s_use, s_skip, s_look);
    __syncthreads();  // every lane's id / w store (any thread of the copy) before any thread classifies it
    if (n_rows > 0) formhp_peer_classify_lanes(c, ids_out, w_out, (uint32_t) n_rows * ep.topk, layer);
}

// The lane function alone (the boot self-test's device side, and nothing else): one block over ids / w [n].
__global__ void __launch_bounds__(FORMHP_PEER_WAIT_THREADS)
formhp_xchg_peer_classify_kernel(FormhpPeerClassify c, const int32_t* __restrict__ ids, const float* __restrict__ w, uint32_t n, int32_t layer)
{
    formhp_peer_classify_lanes(c, ids, w, n, layer);
}

// ---------------------------------------------------------------------------------------------------------------
// formhp-peerpipe-1026 (D2b, Basalt verify.cpp:3665-3705 "dm_begin": the peer kernel is launched BEFORE the host's graph and waits per
// layer on the doorbell). Our peers are separate processes, so the equivalent is: the peer launches its round graph as soon as it is
// at a round boundary -- before the host's request exists -- and layer 0's wait is THIS kernel: an idle spin on the request flag with no
// deadline (the host may not decode for minutes; the abort mirror releases it: stop / host gone), then the checks a pre-armed graph
// needs before it may consume the request. Every case where the armed graph is the wrong program DECLINES softly: the request is not
// consumed, the round drains (sticky soft word in d_state[ABORT]), Python serves the same request through the classic path:
//   rows   the header's row count is not this graph's        -> FORMHP_PEER_SOFT_ROWS  (Python replays the right graph)
//   chunks a prefill request (chunk != 0 or n_chunks != 1)    -> FORMHP_PEER_SOFT_CHUNKS (the eager loop serves it)
//   ctrl   a tier-table record is pending (WP11b: the host writes it BEFORE the request on the same link, so it is visible once the
//          request is): arm[0] = the control inbox flag offset in the own window (-1 = no control), arm[1] = the next record wanted
//                                                             -> FORMHP_PEER_SOFT_CTRL (Python applies it, then replays)
// A passed check stores *started = round + 1 (mapped host word: Python's in-round guard starts there). A foreign seq is a PROTOCOL abort.
// Soft word = FORMHP_PEER_SOFT_REASON << 56 | code << 48 | seq (formhp_peer_graph.SOFT_*); Python writes the same encoding with code
// STOP into the mirror to release an idle spin.
// ---------------------------------------------------------------------------------------------------------------

__global__ void __launch_bounds__(FORMHP_PEER_WAIT_THREADS)
formhp_xchg_peer_arm_wait_kernel(FormhpPeerEndpoint ep, uint4* __restrict__ h_out, int32_t* __restrict__ ids_out, float* __restrict__ w_out, int32_t n_rows,
                                 int32_t layer, const long long* arm, formhp_u64* started, int32_t solo)
{
    __shared__ uint32_t s_use;
    __shared__ int s_skip, s_look;
    if (threadIdx.x == 0) {
        formhp_trace_x(ep.trace, layer, FORMHP_TRACE_WAIT_ENTER);
        volatile formhp_u64* st = ep.d_state;
        const formhp_u64 round = st[FORMHP_DSTATE_ROUND];
        s_look = FORMHP_LOOK_OFF;
        uint32_t seq = 0, use = 0;
        formhp_peer_ids(ep, round, layer, &seq, &use);
        s_use = use;
        st[FORMHP_PEERWAIT_DRAIN] = 0ull;  // a new arm (layer 0 of a round) starts with no remembered request
        bool skip = (st[FORMHP_DSTATE_ABORT] != 0ull) || n_rows <= 0;
        if (!skip) {
            const uint32_t* flag = (const uint32_t*) (ep.own_win + ep.req_flag_off);
            const formhp_u64 t0 = formhp_now_ns();
            uint32_t v = 0, fails = 0;
            formhp_u64 ext = 0ull;
            // formhp-ackevent-1107: the control inbox is watched by the spin itself when Python armed the event bit (see FORMHP_PEER_ARM_EVENT_SHIFT)
            const long long ctl_off = arm != nullptr ? arm[0] : -1ll;
            const bool ctl_ev = ctl_off >= 0ll && ((arm[1] >> FORMHP_PEER_ARM_EVENT_SHIFT) & 1ll) != 0ll;
            // formhp-v100ack-1111: the second bit rides INSIDE the event watch (no second rhythm): the idle spin of a V100 takes a pending
            // PREPARE as its own occasion too; without the bit the old rule holds (only COMMIT / LAND leave the spin)
            const bool ctl_prep = ctl_ev && ((arm[1] >> FORMHP_PEER_ARM_PREPARE_SHIFT) & 1ll) != 0ll;
            const uint32_t ctl_want = arm != nullptr ? (uint32_t) arm[1] : 0u;
            const long long ctl_hdr = arm != nullptr ? arm[2] : -1ll;
            uint32_t prep_cf = 0u;
            bool prep_valid = false, ctl_exit = false;
            for (;;) {  // idle: no deadline; the mirror (Python: stop / host gone / guard) and a pending control record are the ways out
                if (formhp_flag_reached(flag, use, &v)) break;
                ++fails;
                if ((fails & ep.probe_mask) == 0u) {
                    if (ep.abort_mirror != nullptr && (ext = formhp_ld_relaxed_sys(ep.abort_mirror)) != 0ull) break;
                    if (ctl_ev && formhp_peer_ctrl_due(ep.own_win, ctl_off, ctl_want, ctl_hdr, &prep_cf, &prep_valid, ctl_prep, round)) {
                        ctl_exit = true;
                        break;
                    }
                }
            }
            const formhp_u64 waited = formhp_now_ns() - t0;
            if (ext != 0ull) {
                formhp_peer_abort(ep, ext, seq, v, waited, FORMHP_WAIT_ABORTED, 0ull);
                skip = true;
            } else if (ctl_exit) {
                // the record is pending, the request is not (yet) consumed: leave with SOFT CTRL -- what Python's tick release writes -- and the
                // magic that names this exit as the kernel's own (Python counts it; the request path's decline never writes the magic)
                formhp_peer_abort(ep, (FORMHP_PEER_SOFT_REASON << 56) | (FORMHP_PEER_SOFT_CTRL << 48) | (formhp_u64) seq, seq, v, waited,
                                  FORMHP_WAIT_ABORTED, FORMHP_PEER_IDLE_CTRL_MAGIC);
                skip = true;
            } else {
                formhp_trace_x(ep.trace, layer, FORMHP_TRACE_FLAG_SEEN);  // formhp-peerrtt-1026 (F): the request flag is in (WAIT_OK - FLAG_SEEN = header check)
                uint4 hdr = formhp_ld_cv_v4(ep.own_win + ep.req_slot_off);
                s_look = formhp_arrived_header(ep, formhp_arrived_ask(), seq, n_rows, &hdr);  // FORMHP-ARRIVED (the words are asked for here: this wait may have begun long before the request)
                formhp_u64 soft = 0ull;
                if (hdr.x != seq) {
                    formhp_peer_abort(ep, formhp_abort_word(FORMHP_ABORT_PROTOCOL, FORMHP_PARTICIPANT_HOST, seq), seq,
                                      ((formhp_u64) hdr.x << 32) | hdr.w, waited, FORMHP_WAIT_OK, ((formhp_u64) hdr.y << 32) | hdr.z);
                    skip = true;
                } else if (hdr.y != 0u || hdr.z != 1u) {
                    soft = FORMHP_PEER_SOFT_CHUNKS;
                } else if (hdr.w != (uint32_t) n_rows) {
                    soft = FORMHP_PEER_SOFT_ROWS;
                } else if (arm != nullptr && arm[0] >= 0ll) {
                    const uint32_t cf = formhp_ld_acquire_sys_u32((const uint32_t*) (ep.own_win + (uint64_t) arm[0]));
                    if (formhp_serial_not_older(cf, (uint32_t) arm[1])) {
                        // formhp-bs6r3-1027 (formb84 FORMHP-PEERGRAPH ctrl_rate=0.39-0.46, arm_skipped=4713/4744, host pw_l0 4.2-4.6 ms):
                        // arm[2] = the inbox header offset (-1 = unknown); header word 2 = the record kind. The host keeps ONE record
                        // outstanding, so the pending one is the record at the header; a PREPARE is not a reason to decline.
                        bool prepare = false;
                        if (arm[2] >= 0ll) {
                            const uint32_t kind = formhp_ld_acquire_sys_u32((const uint32_t*) (ep.own_win + (uint64_t) arm[2] + 8ull));
                            prepare = (kind == FORMHP_CTRL_KIND_PREPARE) || formhp_peer_ctrl_held(ep.own_win, arm[2], round);  // nemochonk-1222: or its round is a later one
                        }
                        if (!prepare) soft = FORMHP_PEER_SOFT_CTRL;
                    }
                }
                if (soft != 0ull) {
                    st[FORMHP_DSTATE_SEQ] = seq;
                    st[FORMHP_DSTATE_LAST_VALUE] = ((formhp_u64) hdr.x << 32) | hdr.w;
                    st[FORMHP_DSTATE_WAIT_NS] = waited;
                    st[FORMHP_PEER_DSTATE_HDR] = ((formhp_u64) hdr.y << 32) | hdr.z;
                    if (st[FORMHP_DSTATE_ABORT] == 0ull) st[FORMHP_DSTATE_ABORT] = (FORMHP_PEER_SOFT_REASON << 56) | (soft << 48) | (formhp_u64) seq;
                    __threadfence_system();
                    skip = true;
                } else if (!skip && started != nullptr) {
                    formhp_st_release_sys_u64(started, round + 1ull);
                }
            }
        }
        s_skip = skip || st[FORMHP_DSTATE_ABORT] != 0ull;
        // formhp-spinwait-1110: the arm declined / released: the next node must not park. nemochonk-1219 (m1x): `solo` (fixed at capture) = this arm is its graph's only
        // wait, the next node is the next launch's layer 0 -- a standing request is left alone (see formhp_peerwait_drain_next)
        if (s_skip) formhp_peerwait_drain_next(ep, layer, use, solo != 0);
        formhp_trace_x(ep.trace, layer, FORMHP_TRACE_WAIT_OK);
    }
    __syncthreads();
    formhp_peer_copy_request(ep, h_out, ids_out, w_out, n_rows, layer, s_skip, s_use, s_look, solo);
}

// formhp-d2d-1029: the payload stores of the peer's partial put, by thread `t0` of `nt` (the one-block kernel: threadIdx / blockDim; the grid
// kernel: the global thread id / the grid's thread count). Same stores, same values, same addresses in both forms -- only which thread
// issues which 16-B store differs.
// qwen-v100-1223 (FORMHP-SEATROWS): `s_sent` = one word a row, 0 = the request marked the row as not sent: its partial is not stored (nobody reads it); null = every row.
__device__ __forceinline__ void formhp_peer_put_payload(const FormhpPeerEndpoint& ep, const uint4* __restrict__ partial, int32_t n_rows, uint8_t* dst,
                                                        uint32_t t0, uint32_t nt, const uint32_t* s_sent = nullptr)
{
    if (s_sent != nullptr) {
        const bool f32 = ep.part_bytes != 2u;
        const uint32_t per_row = ep.hidden / 8u, n8 = (uint32_t) n_rows * per_row;  // groups of 8 elements
        for (uint32_t i = t0; i < n8; i += nt) {
            if (s_sent[i / per_row] == 0u) continue;
            uint4 a, b;  // the group in fp32 bits, or (bf16 in, bf16 out) the packed eight in a
            if (ep.src_bf16) {
                const uint4 p = partial[i];
                a = f32 ? make_uint4(p.x << 16, p.x & 0xffff0000u, p.y << 16, p.y & 0xffff0000u) : p;
                b = make_uint4(p.z << 16, p.z & 0xffff0000u, p.w << 16, p.w & 0xffff0000u);
            } else {
                a = partial[2u * i];
                b = partial[2u * i + 1u];
                if (!f32) {
                    const uint32_t e0 = formhp_xchg_f32_to_bf16_bits(__uint_as_float(a.x)), e1 = formhp_xchg_f32_to_bf16_bits(__uint_as_float(a.y));
                    const uint32_t e2 = formhp_xchg_f32_to_bf16_bits(__uint_as_float(a.z)), e3 = formhp_xchg_f32_to_bf16_bits(__uint_as_float(a.w));
                    const uint32_t e4 = formhp_xchg_f32_to_bf16_bits(__uint_as_float(b.x)), e5 = formhp_xchg_f32_to_bf16_bits(__uint_as_float(b.y));
                    const uint32_t e6 = formhp_xchg_f32_to_bf16_bits(__uint_as_float(b.z)), e7 = formhp_xchg_f32_to_bf16_bits(__uint_as_float(b.w));
                    a = make_uint4(e0 | (e1 << 16), e2 | (e3 << 16), e4 | (e5 << 16), e6 | (e7 << 16));
                }
            }
            if (f32) {
                formhp_st_wt_v4(dst + 32u * i, a);
                formhp_st_wt_v4(dst + 32u * i + 16u, b);
            } else {
                formhp_st_wt_v4(dst + 16u * i, a);
            }
        }
        return;
    }
    if (ep.part_bytes == 2u) {
        // formhp-peerrtt-1026 (G): the partial travels in bf16, the experts' own precision: 8 elements per 16 B store.
        // A bf16 input (the Marlin output as is) is copied; an fp32 input (a tier that widened it, e.g. the reference path) is rounded to
        // nearest even, which is the identity on a widened bf16 -- so the host's fp32 sum is bit-identical to the fp32 wire's.
        const uint32_t n8 = (uint32_t) n_rows * ep.hidden / 8u;
        if (ep.src_bf16) {
            for (uint32_t i = t0; i < n8; i += nt) formhp_st_wt_v4(dst + 16u * i, partial[i]);
        } else {
            for (uint32_t i = t0; i < n8; i += nt) {
                const uint4 a = partial[2u * i], b = partial[2u * i + 1u];
                const uint32_t e0 = formhp_xchg_f32_to_bf16_bits(__uint_as_float(a.x)), e1 = formhp_xchg_f32_to_bf16_bits(__uint_as_float(a.y));
                const uint32_t e2 = formhp_xchg_f32_to_bf16_bits(__uint_as_float(a.z)), e3 = formhp_xchg_f32_to_bf16_bits(__uint_as_float(a.w));
                const uint32_t e4 = formhp_xchg_f32_to_bf16_bits(__uint_as_float(b.x)), e5 = formhp_xchg_f32_to_bf16_bits(__uint_as_float(b.y));
                const uint32_t e6 = formhp_xchg_f32_to_bf16_bits(__uint_as_float(b.z)), e7 = formhp_xchg_f32_to_bf16_bits(__uint_as_float(b.w));
                formhp_st_wt_v4(dst + 16u * i, make_uint4(e0 | (e1 << 16), e2 | (e3 << 16), e4 | (e5 << 16), e6 | (e7 << 16)));
            }
        }
    } else if (ep.src_bf16) {  // fp32 wire from a bf16 input: widen (exact)
        const uint32_t n8 = (uint32_t) n_rows * ep.hidden / 8u;
        for (uint32_t i = t0; i < n8; i += nt) {
            const uint4 a = partial[i];
            formhp_st_wt_v4(dst + 32u * i, make_uint4(a.x << 16, a.x & 0xffff0000u, a.y << 16, a.y & 0xffff0000u));
            formhp_st_wt_v4(dst + 32u * i + 16u, make_uint4(a.z << 16, a.z & 0xffff0000u, a.w << 16, a.w & 0xffff0000u));
        }
    } else {
        const uint32_t n4 = (uint32_t) n_rows * ep.hidden / 4u;  // float4 = uint4
        for (uint32_t i = t0; i < n4; i += nt) formhp_st_wt_v4(dst + 16u * i, partial[i]);
    }
}

// One block, FORMHP_PEER_PUT_THREADS threads. partial f32 [n_rows, hidden] (16 B aligned) -> the host's partial slot of this seat: header
// [seq, 0, 1, rows], rows (write-through 16 B stores), system fence, block barrier, optional read-back, release-store flag = use.
__global__ void __launch_bounds__(FORMHP_PEER_PUT_THREADS)
formhp_xchg_peer_put_kernel(FormhpPeerEndpoint ep, const uint4* __restrict__ partial, int32_t n_rows, int32_t layer)
{
    __shared__ uint32_t s_seq, s_use;
    __shared__ int s_skip;
    __shared__ uint32_t s_sent[FORMHP_SEATROWS_MAX];
    __shared__ formhp_u64 s_rq[2], s_lay, s_cover;
    __shared__ uint32_t s_whole;
    // FORMHP-SEATROWS: only a card that was told so looks for marks (constant memory: nothing for the others)
    const bool rows = (g_formhp_peerrows & FORMHP_PEERROWS_PUT) != 0u && n_rows > 0 && n_rows <= FORMHP_SEATROWS_MAX;
    if (rows && threadIdx.x == (blockDim.x > 1u ? 1u : 0u)) {  // beside thread 0's state words
        volatile formhp_u64* rq = g_formhp_peerrows_req;
        s_rq[0] = rq[0];
        s_rq[1] = rq[1];
    }
    if (threadIdx.x == 0) {
        formhp_trace_x(ep.trace, layer, FORMHP_TRACE_STORE_ENTER);
        volatile formhp_u64* st = ep.d_state;
        uint32_t seq = 0, use = 0;
        const formhp_u64 round = st[FORMHP_DSTATE_ROUND], ended = st[FORMHP_DSTATE_ABORT];
        const FormhpArrivedLaid laid = formhp_arrived_ask();  // FORMHP-ARRIVED
        formhp_peer_ids(ep, round, layer, &seq, &use);
        s_seq = seq;
        s_use = use;
        s_skip = ended != 0ull || n_rows <= 0;
        formhp_u64 lay = 0ull, cover = 0ull;
        uint32_t whole = 0u;
        formhp_arrived_plan(ep, laid, seq, n_rows, &lay, &cover, &whole);
        s_lay = lay;
        s_cover = cover;
        s_whole = whole;
        if (s_skip && laid.on != 0u && laid.seq != 0ull) {  // this request may lie there, and nobody lays the marks over it: a number that no request comes behind, over what they have covered
            volatile formhp_u64* w = g_formhp_arrived_laid;
            w[0] = FORMHP_ARRIVED_VALID | (formhp_u64) (seq ^ 0x80000000u);
        }
    }
    __syncthreads();
    if (s_skip) return;
    uint8_t* slot = ep.host_win + ep.host_part_slot_off;
    if (threadIdx.x == 0) formhp_st_wt_v4(slot, make_uint4(s_seq, 0u, 1u, (uint32_t) n_rows));  // [seq, chunk, n_chunks, rows]
    const uint32_t* sent = nullptr;
    if (rows && s_rq[0] == (FORMHP_SEATROWS_VALID | (formhp_u64) s_use)) {  // the request this partial answers is the one copied last
        const uint32_t* wb = (const uint32_t*) (uintptr_t) s_rq[1];
        for (int32_t r = (int32_t) threadIdx.x; r < n_rows; r += (int32_t) blockDim.x) s_sent[r] = wb[(size_t) r * ep.topk] != FORMHP_SEATROWS_NOT_SENT ? 1u : 0u;
        __syncthreads();
        sent = s_sent;
    }
    formhp_peer_put_payload(ep, partial, n_rows, slot + FORMHP_XCHG_HEADER_BYTES, threadIdx.x, blockDim.x, sent);
    formhp_arrived_lay(ep, s_lay, n_rows, s_whole != 0u ? sent : nullptr);  // under the same fence as the answer: they lie before its flag is up
    formhp_payload_fence(ep.readback);  // formhp-d2d-1029
    __syncthreads();
    if (threadIdx.x == 0) {
        formhp_arrived_note(ep, s_lay, s_cover, s_seq);
        formhp_trace_x(ep.trace, layer, FORMHP_TRACE_FENCED);  // formhp-peerrtt-1026 (F): payload + fence done; REQ_STORED - FENCED = read-back + flag
        if (ep.readback & FORMHP_READBACK_ON) (void) formhp_ld_relaxed_sys_u32((const uint32_t*) slot);  // non-posted read behind the posted payload
        formhp_st_release_sys_u32((uint32_t*) (ep.host_win + ep.host_part_flag_off), s_use);
        formhp_trace_x(ep.trace, layer, FORMHP_TRACE_REQ_STORED);
        // formhp-peerrtt-1026 (B): the request slot is free once the partial computed from it is out (the host cannot place the next
        // request before it has this partial: the next layer's input is its sum). Off the critical path: the host waits for the flag above.
        formhp_st_release_sys_u32((uint32_t*) (ep.host_win + ep.host_consumed_flag_off), s_use);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// formhp-d2d-1029 (FORMHP-PEERPUTGRID): the peer's partial put as a GRID. formb187b: the one-block put stores 40 KiB (bs1) / 240 KiB (bs6)
// of bf16 partial into the 5090's BAR1 from ONE SM -- payload_us 4.1 at 8 rows (~10 GB/s), CARDLOAD xfer_layer_us 20.5 at 48 rows
// (~12 GB/s) against a Gen4 x16 posted-write ceiling of ~28.8 GB/s. The same 16-B stores of
// the same values to the same addresses are issued from `gridDim.x` blocks (formhp_peer_put_payload with the global thread id), every
// block fences (fence.sc.sys) and counts itself done (formhp_grid_finish, the FORMHP-PUTGRID counters); the LAST block fences again (the
// acquire half of the fence / atomic / fence pattern) and does what thread 0 of the one-block kernel did after its barrier: the FENCED
// stamp, the optional non-posted read-back, the release.sys partial flag, the REQ_STORED stamp, the consumed flag. Ticket 0 writes the
// header and the STORE_ENTER stamp. Abort / n_rows <= 0: no block stores, the counters are still reset by the last block. The bytes in the
// host's window are those of the one-block kernel (boot self-test FORMHP-PEERPUTGRID compares them on the card).
// gctl: FORMHP_PEER_PUTGRID_CTL_WORDS u64 in VRAM, zeroed once (ticket, done, launch); one put in flight per card (stream order).
// ---------------------------------------------------------------------------------------------------------------
#define FORMHP_PEER_PUTGRID_THREADS 256
#define FORMHP_PEER_PUTGRID_BLOCKS_MAX 32
#define FORMHP_PEER_PUTGRID_CTL_WORDS 8

__global__ void __launch_bounds__(FORMHP_PEER_PUTGRID_THREADS)
formhp_xchg_peer_putgrid_kernel(FormhpPeerEndpoint ep, const uint4* __restrict__ partial, int32_t n_rows, int32_t layer, formhp_u64* gctl)
{
    __shared__ formhp_u64 s_ticket, s_launch;
    __shared__ uint32_t s_seq, s_use;
    __shared__ int s_skip, s_last;
    formhp_grid_enter(gctl, &s_ticket, &s_launch);
    if (threadIdx.x == 0) {
        if (s_ticket == 0ull) formhp_trace_x(ep.trace, layer, FORMHP_TRACE_STORE_ENTER);
        volatile formhp_u64* st = ep.d_state;
        uint32_t seq = 0, use = 0;
        formhp_peer_ids(ep, st[FORMHP_DSTATE_ROUND], layer, &seq, &use);
        s_seq = seq;
        s_use = use;
        s_skip = (st[FORMHP_DSTATE_ABORT] != 0ull) || n_rows <= 0;  // the same word in every block: only this card's earlier kernels write it
    }
    __syncthreads();
    uint8_t* slot = ep.host_win + ep.host_part_slot_off;
    if (!s_skip) {
        if (s_ticket == 0ull && threadIdx.x == 0) formhp_st_wt_v4(slot, make_uint4(s_seq, 0u, 1u, (uint32_t) n_rows));
        formhp_peer_put_payload(ep, partial, n_rows, slot + FORMHP_XCHG_HEADER_BYTES, blockIdx.x * blockDim.x + threadIdx.x,
                                gridDim.x * blockDim.x);
        formhp_payload_fence(ep.readback);  // formhp-d2d-1029: block-uniform (s_skip is)
    }
    if (formhp_grid_finish(gctl, &s_last) && !s_skip && threadIdx.x == 0) {
        __threadfence_system();  // every other block's payload (fenced before its done count) is ordered before the flag below
        formhp_trace_x(ep.trace, layer, FORMHP_TRACE_FENCED);
        if (ep.readback & FORMHP_READBACK_ON) (void) formhp_ld_relaxed_sys_u32((const uint32_t*) slot);
        formhp_st_release_sys_u32((uint32_t*) (ep.host_win + ep.host_part_flag_off), s_use);
        formhp_trace_x(ep.trace, layer, FORMHP_TRACE_REQ_STORED);
        formhp_st_release_sys_u32((uint32_t*) (ep.host_win + ep.host_consumed_flag_off), s_use);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// formhp-v100pfkern-1109 (V100 PREFILL GRAPH, kernel part, ABI):
// the two device windows of ONE prefill "piece" (layer L, bucket B) of the V100 peer, so that every (layer, chunk) of a prefill window can be
// ENQUEUED up front and the order is made by device spins, not by a Python loop with a stream sync per chunk (the eager `_eager_round`):
//
//   piece (L, B):   formhp_xchg_peer_wait_pf_kernel   spin on the request flag of the CURRENT chunk's slot, header check, copy n rows into the
//                                                      static buffers, n_dev = n, request-consumed flag
//                   ... the V100 expert pass over B rows (the rows [n_dev, B) are masked by n_dev) ...
//                   formhp_xchg_peer_put_pf_kernel    credit wait on the slot's previous partial, header + n rows, fence, read-back, flag,
//                                                      chunk index advance
//
// The CHUNK INDEX lives on the device (pf_state[PF_K]): wait reads it, put advances it (k+1, or 0 after the last chunk of the window), so the
// SAME captured piece serves chunk 0..n-1 and nothing but VRAM words varies per replay. slot = k % D, use = use0(round, L) + k / D, the
// Geometry.use arithmetic of the peer. The wire format is the eager peer's, unchanged (compact header word included): the host cannot tell.
//
// Graph capture rules are the decode peer's: <<<1, N>>>, no dynamic shared memory, by-value endpoint (< 4 KiB), no host call. A deadline /
// abort mirror / protocol error sets the sticky d_state[ABORT]; every later piece drains (no spin, no read, no byte into a foreign window).
//
// VISIBILITY (G6, open): the wait has three phases. FULL = spin + header + copy in ONE kernel (what the decode wait does; the visibility
// guarantee is the per-boot FORMHP-PEER-ORDER probe). SPIN / COPY = the same wait split in two kernels so that a stream memop
// (cuStreamWaitValue32 on pf_state[PF_RDY] with CU_STREAM_WAIT_VALUE_FLUSH, a graph node of its own) sits BETWEEN the flag and the first read of
// the payload: SPIN raises PF_RDY in EVERY exit (an abort must not hang the memop), COPY clears it again. Which one is used is a per-stage
// parameter (`phase`) of the launch, decided after the device measurement G6. The receiver-side header re-read (hdr_rereads) is a second,
// cheap net in both variants. A trailer word behind the payload is NOT built: the slot has no room at n = max_rows and the sender would have to
// change (see the ABI note).
// Templates (adopted, not copied): formhp_peer_wait_core / formhp_xchg_peer_put_kernel of this file (spin, mirror, deadline, copy, payload,
// fence, read-back, flag), NVSHMEM signal_wait_until / NCCL proxy spin / DeepEP low-latency spin as the SHAPE of a device flag wait (not taken as code).
// ---------------------------------------------------------------------------------------------------------------
// TEST MUTANTS (never in a production build; test_formhp_v100_pfkern_1109 builds the sim with -DFORMHP_PF_MUTANT=n and expects the suite to FAIL):
// 1 chunk index never advances, 2 use = use0 + k (not k / D), 3 no payload fence / read-back, 4 a set ABORT is ignored, 5 no credit wait,
// 6 the header's chunk tag is not checked, 7 SPIN leaves PF_RDY at 0 on an abort (the memop behind it would hang), 8 no comparison with PF_NCHUNKS
#ifndef FORMHP_PF_MUTANT
#define FORMHP_PF_MUTANT 0
#endif
#define FORMHP_PF_STATE_WORDS 48  // pf_state: u64 words (VRAM, zero at boot)
#define FORMHP_PF_K 0             // the chunk the next piece serves
#define FORMHP_PF_N 1             // n_chunks of the window (written by chunk 0)
#define FORMHP_PF_HWORD 2         // header word of the current chunk (low 32) | dense rows << 32
#define FORMHP_PF_RDY 3           // SPIN raised it, COPY clears it (the stream memop waits for 1)
#define FORMHP_PF_ERR 4           // first FORMHP_PF_ERR_* code
#define FORMHP_PF_REREADS 5       // counter: header re-reads
#define FORMHP_PF_REREAD_OK 6     // counter: re-reads that found the header
#define FORMHP_PF_PIECES 7        // counter: finished pieces
#define FORMHP_PF_WINDOWS 8       // counter: finished windows
#define FORMHP_PF_NCHUNKS 9       // C the host enqueued for the window (Python writes it before the window; 0 = no check): chunk 0 of EVERY layer must announce it
#define FORMHP_PF_PREV_USE0 10    // PF_PREV_USE[slot] = word 10 + slot: bit 32 valid | use
#define FORMHP_PF_DEPTH_MAX 16
// formhp-pfstueckzeit-1122 FORMHP-PEER-PFTIME: where a piece's time goes, summed on the DEVICE over the pieces of a window (ns of formhp_now_ns, thread 0, VRAM
// words only -- never a PCIe access; Python zeroes the words before a window and reads them behind it). P2B119 (d697f12ddc): with 0 rows and no
// expert pass the host still waits ~1.75 / ~2.08 ms a chunk for a V100's answer (decode: 0.15-0.27 ms a layer) and nothing on the card says where.
//   wait kernel:  [GAP] entry [REQ0 | REQ] flag seen [RECV] end      put kernel:  [MID] entry [CREDIT] credit in [SEND] fenced [FLAG] end
#define FORMHP_PF_T0 32           // first time word
#define FORMHP_PF_T_MARK 32       // ns stamp: the end of the last piece kernel (a wait's or a put's)
#define FORMHP_PF_T_REQ0 33       // sum: spin for the request of chunk 0 (the host's dense layers lie in it: not a latency of the exchange)
#define FORMHP_PF_T_REQ 34        // sum: spin for the request of a chunk k > 0
#define FORMHP_PF_T_GAP 35        // sum: a put's end -> the next wait's entry (the stream between two pieces)
#define FORMHP_PF_T_RECV 36       // sum: flag seen -> the wait's end (header check, row copy, request-consumed flag; SPIN/COPY: the memop between too)
#define FORMHP_PF_T_MID 37        // sum: the wait's end -> the put's entry (the expert pass)
#define FORMHP_PF_T_CREDIT 38     // sum: spin for the credit of the slot's previous partial
#define FORMHP_PF_T_SEND 39       // sum: credit in -> payload fenced (header + rows into the host's slot)
#define FORMHP_PF_T_FLAG 40       // sum: fenced -> the put's end (read-back, arrival flag, consumed flag)
#define FORMHP_PF_N_REQ_LATE 41   // pieces k > 0 whose request was not there at the wait's entry (spin above FORMHP_PF_LATE_NS)
#define FORMHP_PF_N_CREDIT_LATE 42  // pieces whose credit was not there at the put's entry
#define FORMHP_PF_T_REQ_MAX 43    // max: one spin for the request of a chunk k > 0
#define FORMHP_PF_T_CREDIT_MAX 44 // max: one credit spin
#define FORMHP_PF_T_WORDS 13      // words FORMHP_PF_T0 .. T0 + 12
#define FORMHP_PF_LATE_NS 20000ull  // a spin above this was a WAIT (the flag was not there); below it is the poll itself
#define FORMHP_PF_COPY_DONE 45    // formhp-pfgridcopy-1122: blocks of the grid copy that are through (the HEAD wait zeroes it; the block that completes it ends the receive)
#define FORMHP_PF_PHASE_FULL 0
#define FORMHP_PF_PHASE_SPIN 1
#define FORMHP_PF_PHASE_COPY 2
// formhp-pfgridcopy-1122: HEAD = spin + header check and NOTHING else -- the request copy follows as its own GRID kernel (formhp_xchg_peer_copy_pf_kernel).
// P2B123 (f8a37b249b, 22.11., FORMHP-PEER-PFTIME, the x16 V100 as a full seat, 336 pieces of 2048 rows a pass): recv 509 ms = 1.5 ms a piece -- the
// FULL wait copies the 10.5 MiB request with ONE block of 256 threads (512 trips of 20 KiB; the copy was shaped for a decode request of <= 8 rows). That card's
// own time (recv 509 + expert pass 589 + send 275 = 1376 ms) IS the pass's MoE time (moe_card 1511 ms): it never waits for the host (req 0.9 ms).
#define FORMHP_PF_PHASE_HEAD 3
#define FORMHP_PF_COPY_THREADS 256
#define FORMHP_PF_COPY_BLOCKS_MAX 128
#define FORMHP_PF_COPY_UNROLL 4
#define FORMHP_PF_ERR_HDR_TAG 1          // (seq, chunk) of the header is not (seq, k) after hdr_rereads re-reads
#define FORMHP_PF_ERR_NCHUNKS_DRIFT 2    // chunk k > 0 announces another n_chunks than chunk 0, or chunk 0 another than pf_state[PF_NCHUNKS] (the enqueued C)
#define FORMHP_PF_ERR_NCHUNKS_RANGE 3    // n_chunks == 0, or the window needs more uses than max_uses_per_window
#define FORMHP_PF_ERR_DENSE_RANGE 4      // dense rows == 0, or above B / max_rows
#define FORMHP_PF_ERR_N_GT_DENSE 5       // compact header: hit rows above the dense rows
#define FORMHP_PF_ERR_NONFINAL_ROWS 6    // a non-final chunk whose dense rows are not sub_chunk_rows
#define FORMHP_PF_ERR_COMPACT_UNAGREED 7 // compact header (bit 31) but the handshake agreed full rows
#define FORMHP_PF_ERR_STATE 8            // COPY without a SPIN before it
#define FORMHP_PF_ERR_CREDIT 9           // the host did not consume the slot's previous partial in time
#define FORMHP_PF_ERR_NDEV 10            // n_dev at put differs from the header's row count of this chunk
#define FORMHP_PF_ERR_K_RANGE 11         // k / D >= max_uses_per_window

typedef struct FormhpPeerPfEndpoint {
    FormhpPeerEndpoint base;          // the decode endpoint, unchanged: offsets are SLOT 0 of this seat; part_bytes = the PREFILL partial bytes
    uint64_t req_slot_stride;         // bytes between request slots (HEADER + stride_rows * (hidden * 2 + topk * 8))
    uint64_t host_part_slot_stride;   // bytes between this seat's partial slots in the host window
    uint64_t part_credit_flag_off;    // own window: partial-consumed flag of slot 0 (slot s at +4 s)
    formhp_u64* pf_state;             // VRAM, FORMHP_PF_STATE_WORDS u64
    uint32_t buffer_depth;            // D
    uint32_t sub_chunk_rows;          // dense rows of every non-final chunk
    uint32_t max_rows;                // stride_rows: bound of a chunk's dense rows
    uint32_t compact;                 // 1 = a compact header word (bit 31) is agreed
    uint32_t hdr_rereads;             // re-reads of a header whose (seq, chunk) is not the expected one (0 = off)
    uint32_t consume_in_put;          // 0 = request-consumed flag at the end of the wait (chunk pipeline), 1 = in the put (as the decode)
} FormhpPeerPfEndpoint;

static_assert(sizeof(FormhpPeerPfEndpoint) <= 4096, "kernel parameter limit (graph-capturable by value)");

// launch contract (plain ints, both builds: the sim exports it): 0 = ok; the launcher calls check_pep(ep.base) first
enum {
    FORMHP_PFC_NULL = 1040,    // pf_state is null
    FORMHP_PFC_DEPTH = 1041,   // buffer_depth is 0 or above FORMHP_PF_DEPTH_MAX
    FORMHP_PFC_ROWS = 1042,    // sub_chunk_rows == 0, max_rows < sub_chunk_rows, or max_rows above the 15-bit dense field
    FORMHP_PFC_STRIDE = 1043,  // a slot stride is not 16 B aligned or smaller than a full slot of max_rows rows
    FORMHP_PFC_ALIGN = 1044,   // pf_state not 8 B aligned, part_credit_flag_off not 4 B aligned, or a buffer pointer misaligned
    FORMHP_PFC_ARG = 1045,     // layer outside [0, layers_per_round), B outside [1, max_rows], phase outside 0..3, a buffer pointer null, copy blocks outside 1..FORMHP_PF_COPY_BLOCKS_MAX
    FORMHP_PFC_MISC = 1046,    // compact / consume_in_put above 1, or hdr_rereads above 1000
};

static inline int formhp_pf_contract(const FormhpPeerPfEndpoint& ep, int32_t layer, int32_t B, int32_t phase)
{
    if (ep.pf_state == nullptr) return FORMHP_PFC_NULL;
    if (ep.buffer_depth == 0u || ep.buffer_depth > FORMHP_PF_DEPTH_MAX) return FORMHP_PFC_DEPTH;
    if (ep.sub_chunk_rows == 0u || ep.max_rows < ep.sub_chunk_rows || ep.max_rows > 0x7FFFu) return FORMHP_PFC_ROWS;
    if (ep.compact > 1u || ep.consume_in_put > 1u || ep.hdr_rereads > 1000u) return FORMHP_PFC_MISC;
    const uint64_t req_min = (uint64_t) FORMHP_XCHG_HEADER_BYTES + (uint64_t) ep.max_rows * ((uint64_t) ep.base.hidden * 2u + (uint64_t) ep.base.topk * 8u);
    const uint64_t part_min = (uint64_t) FORMHP_XCHG_HEADER_BYTES + (uint64_t) ep.max_rows * (uint64_t) ep.base.hidden * (uint64_t) ep.base.part_bytes;
    if ((ep.req_slot_stride & 15u) != 0 || ep.req_slot_stride < req_min) return FORMHP_PFC_STRIDE;
    if ((ep.host_part_slot_stride & 15u) != 0 || ep.host_part_slot_stride < part_min) return FORMHP_PFC_STRIDE;
    if (((uintptr_t) ep.pf_state & 7u) != 0 || (ep.part_credit_flag_off & 3u) != 0) return FORMHP_PFC_ALIGN;
    if (layer < 0 || (uint64_t) layer >= ep.base.layers_per_round) return FORMHP_PFC_ARG;
    if (B < 1 || (uint32_t) B > ep.max_rows || phase < FORMHP_PF_PHASE_FULL || phase > FORMHP_PF_PHASE_HEAD) return FORMHP_PFC_ARG;
    return 0;
}

// (round in d_state, layer, chunk k) -> seq, use, slot of formhp_exchange. k / D < max_uses_per_window is the caller's check.
__device__ __forceinline__ void formhp_pf_ids(const FormhpPeerPfEndpoint& ep, formhp_u64 k, int32_t layer, uint32_t* seq, uint32_t* use, uint32_t* slot)
{
    volatile formhp_u64* st = ep.base.d_state;
    uint32_t u0 = 0;
    formhp_peer_ids(ep.base, st[FORMHP_DSTATE_ROUND], layer, seq, &u0);
#if FORMHP_PF_MUTANT == 2
    *use = u0 + (uint32_t) k;
#else
    *use = u0 + (uint32_t) (k / ep.buffer_depth);
#endif
    *slot = (uint32_t) (k % ep.buffer_depth);
}

// the spin of an arrival / credit flag with the peer's deadline and abort mirror (formhp_peer_wait_core's loop). rc: 0 ok, 1 released through the
// mirror (*ext = its word), 2 deadline (after one fresh acquire re-read: the verdict is never made on a stale value).
__device__ __forceinline__ int formhp_pf_spin(const FormhpPeerEndpoint& ep, const uint32_t* flag, uint32_t use, uint32_t* v_out, formhp_u64* ext_out,
                                              formhp_u64* waited_out)
{
    const formhp_u64 t0 = formhp_now_ns();
    uint32_t v = 0, fails = 0;
    formhp_u64 ext = 0ull;
    int rc = 0;
    for (;;) {
        if (formhp_flag_reached(flag, use, &v)) break;
        ++fails;
        if (ep.abort_mirror != nullptr && (fails & ep.probe_mask) == 0u && formhp_peer_mirror_hard(ext = formhp_ld_relaxed_sys(ep.abort_mirror))) {
            rc = 1;
            break;
        }
        if (ep.deadline_ns != 0ull && formhp_now_ns() - t0 > ep.deadline_ns) {
            v = formhp_ld_acquire_sys_u32(flag);
            if (formhp_serial_not_older(v, use)) break;
            rc = (ep.abort_mirror != nullptr && formhp_peer_mirror_hard(ext = formhp_ld_relaxed_sys(ep.abort_mirror))) ? 1 : 2;
            break;
        }
    }
    *v_out = v;
    *ext_out = ext;
    *waited_out = formhp_now_ns() - t0;
    return rc;
}

// a PROTOCOL abort with a named PF_ERR code. host = 1: the header of the host's request is at fault (who HOST); 0: this peer's own state (who PEER0 + seat).
__device__ __forceinline__ void formhp_pf_fail(const FormhpPeerPfEndpoint& ep, int host, formhp_u64 err, uint32_t seq, uint32_t hx, uint32_t hw, uint32_t hy,
                                               uint32_t hz)
{
    volatile formhp_u64* pf = ep.pf_state;
    if (pf[FORMHP_PF_ERR] == 0ull) pf[FORMHP_PF_ERR] = err;
    const formhp_u64 who = host ? (formhp_u64) FORMHP_PARTICIPANT_HOST : (formhp_u64) FORMHP_PARTICIPANT_PEER0 + ep.base.seat;
    formhp_peer_abort(ep.base, formhp_abort_word(FORMHP_ABORT_PROTOCOL, who, seq), seq, ((formhp_u64) hx << 32) | hw, 0ull, FORMHP_WAIT_OK,
                      ((formhp_u64) hy << 32) | hz);
}

// One block, FORMHP_PEER_WAIT_THREADS threads. Thread 0 spins / checks, the block copies. See the section comment for the three phases.
__global__ void __launch_bounds__(FORMHP_PEER_WAIT_THREADS)
formhp_xchg_peer_wait_pf_kernel(FormhpPeerPfEndpoint ep, int32_t layer, uint4* __restrict__ h_out, int32_t* __restrict__ ids_out, float* __restrict__ w_out,
                                int32_t* n_dev, int32_t B, int32_t phase)
{
    __shared__ uint32_t s_use, s_slot;
    __shared__ int s_skip;
    __shared__ int32_t s_n;
    __shared__ formhp_u64 s_t_seen;  // formhp-pfstueckzeit-1122: the instant the request was seen (COPY: the SPIN kernel's end)
    if (threadIdx.x == 0) {
        volatile formhp_u64* st = ep.base.d_state;
        volatile formhp_u64* pf = ep.pf_state;
        const formhp_u64 k = pf[FORMHP_PF_K];
        uint32_t seq = 0, use = 0, slot = 0;
#if FORMHP_PF_MUTANT == 4
        bool skip = false;
#else
        bool skip = st[FORMHP_DSTATE_ABORT] != 0ull;
#endif
        int32_t n_out = 0;
        const formhp_u64 t_in = formhp_now_ns();
        if (phase != FORMHP_PF_PHASE_COPY) {
            const formhp_u64 mark = pf[FORMHP_PF_T_MARK];
            if (mark != 0ull && t_in > mark) pf[FORMHP_PF_T_GAP] = pf[FORMHP_PF_T_GAP] + (t_in - mark);
        }
        s_t_seen = (phase == FORMHP_PF_PHASE_COPY) ? (formhp_u64) pf[FORMHP_PF_T_MARK] : t_in;
        if (phase != FORMHP_PF_PHASE_COPY) formhp_trace_x(ep.base.trace, layer, FORMHP_TRACE_WAIT_ENTER);
        if (!skip) {
            if (k / ep.buffer_depth >= ep.base.max_uses_per_window) {
                formhp_pf_fail(ep, 0, FORMHP_PF_ERR_K_RANGE, (uint32_t) k, 0u, 0u, (uint32_t) k, 0u);
                skip = true;
            } else {
                formhp_pf_ids(ep, k, layer, &seq, &use, &slot);
            }
        }
        if (!skip && phase == FORMHP_PF_PHASE_COPY && pf[FORMHP_PF_RDY] != 1ull) {
            formhp_pf_fail(ep, 0, FORMHP_PF_ERR_STATE, seq, 0u, 0u, (uint32_t) k, 0u);
            skip = true;
        }
        if (!skip && phase != FORMHP_PF_PHASE_COPY) {  // the spin on the arrival flag of slot (k % D)
            uint32_t v = 0;
            formhp_u64 ext = 0ull, waited = 0ull;
            const int rc = formhp_pf_spin(ep.base, (const uint32_t*) (ep.base.own_win + ep.base.req_flag_off + 4ull * slot), use, &v, &ext, &waited);
            if (k == 0ull) {
                pf[FORMHP_PF_T_REQ0] = pf[FORMHP_PF_T_REQ0] + waited;
            } else {
                pf[FORMHP_PF_T_REQ] = pf[FORMHP_PF_T_REQ] + waited;
                if (waited > FORMHP_PF_LATE_NS) pf[FORMHP_PF_N_REQ_LATE] = pf[FORMHP_PF_N_REQ_LATE] + 1ull;
                if (waited > pf[FORMHP_PF_T_REQ_MAX]) pf[FORMHP_PF_T_REQ_MAX] = waited;
            }
            s_t_seen = t_in + waited;
            if (rc == 1) {
                formhp_peer_abort(ep.base, ext, seq, v, waited, FORMHP_WAIT_ABORTED, 0ull);
                skip = true;
            } else if (rc == 2) {
                formhp_peer_abort(ep.base, formhp_abort_word(FORMHP_ABORT_DEADLINE_REQ, FORMHP_PARTICIPANT_HOST, seq), seq, v, waited,
                                  FORMHP_WAIT_TIMEOUT, 0ull);
                skip = true;
            } else {
                formhp_trace_x(ep.base.trace, layer, FORMHP_TRACE_FLAG_SEEN);
            }
        }
        if (phase != FORMHP_PF_PHASE_SPIN && !skip) {  // header check (FULL, or COPY behind the flush)
            const uint8_t* rq = ep.base.own_win + ep.base.req_slot_off + (uint64_t) slot * ep.req_slot_stride;
            uint4 hdr = formhp_ld_cv_v4(rq);
            uint32_t tries = 0;
            while ((hdr.x != seq || hdr.y != (uint32_t) k) && tries < ep.hdr_rereads) {  // a late header: look again (second net behind the flag)
                ++tries;
                __nanosleep(1000u);
                __threadfence_system();
                hdr = formhp_ld_cv_v4(rq);
            }
            if (tries != 0u) {
                pf[FORMHP_PF_REREADS] = pf[FORMHP_PF_REREADS] + tries;
                if (hdr.x == seq && hdr.y == (uint32_t) k) pf[FORMHP_PF_REREAD_OK] = pf[FORMHP_PF_REREAD_OK] + 1ull;
            }
            const uint32_t word = hdr.w, nch = hdr.z;
            const bool cb = (word >> 31) != 0u;
            const uint32_t dense = cb ? ((word >> 16) & 0x7FFFu) : word;
            const uint32_t nrow = cb ? (word & 0xFFFFu) : word;
            formhp_u64 err = 0ull;
#if FORMHP_PF_MUTANT == 6
            if (hdr.x != seq) err = FORMHP_PF_ERR_HDR_TAG;
#else
            if (hdr.x != seq || hdr.y != (uint32_t) k) err = FORMHP_PF_ERR_HDR_TAG;
#endif
            else if (cb && !ep.compact) err = FORMHP_PF_ERR_COMPACT_UNAGREED;
            else if (k == 0ull && (nch == 0u || (formhp_u64) ((nch - 1u) / ep.buffer_depth) >= ep.base.max_uses_per_window)) err = FORMHP_PF_ERR_NCHUNKS_RANGE;
#if FORMHP_PF_MUTANT != 8
            else if (k == 0ull && pf[FORMHP_PF_NCHUNKS] != 0ull && (formhp_u64) nch != pf[FORMHP_PF_NCHUNKS]) err = FORMHP_PF_ERR_NCHUNKS_DRIFT;
#endif
            else if (k != 0ull && (formhp_u64) nch != pf[FORMHP_PF_N]) err = FORMHP_PF_ERR_NCHUNKS_DRIFT;
            else if (dense == 0u || dense > (uint32_t) B || dense > ep.max_rows) err = FORMHP_PF_ERR_DENSE_RANGE;
            else if (nrow > dense) err = FORMHP_PF_ERR_N_GT_DENSE;
            else if (k + 1ull < (formhp_u64) nch && dense != ep.sub_chunk_rows) err = FORMHP_PF_ERR_NONFINAL_ROWS;
            if (err != 0ull) {
                formhp_pf_fail(ep, 1, err, seq, hdr.x, hdr.w, hdr.y, hdr.z);
                skip = true;
            } else {
                if (k == 0ull) pf[FORMHP_PF_N] = (formhp_u64) nch;
                pf[FORMHP_PF_HWORD] = (formhp_u64) word | ((formhp_u64) dense << 32);
                n_out = (int32_t) nrow;
            }
        }
        if (phase != FORMHP_PF_PHASE_SPIN) {
            *(volatile int32_t*) n_dev = skip ? 0 : n_out;
            s_n = skip ? 0 : n_out;
        } else {
            pf[FORMHP_PF_T_MARK] = s_t_seen;  // formhp-pfstueckzeit-1122: the COPY kernel's RECV starts here (the memop between counts as RECV); BEFORE the RDY word
#if FORMHP_PF_MUTANT == 7
            if (!skip)
#endif
            formhp_st_release_sys_u64((formhp_u64*) (ep.pf_state + FORMHP_PF_RDY), 1ull);  // EVERY exit: the memop behind it must never hang
        }
        s_use = use;
        s_slot = slot;
        s_skip = skip || st[FORMHP_DSTATE_ABORT] != 0ull;
        if (phase != FORMHP_PF_PHASE_COPY) formhp_trace_x(ep.base.trace, layer, FORMHP_TRACE_WAIT_OK);
    }
    if (phase == FORMHP_PF_PHASE_SPIN) return;  // block-uniform: no barrier before this point
    if (phase == FORMHP_PF_PHASE_HEAD) {  // formhp-pfgridcopy-1122: the grid copy kernel behind this one copies, raises the consumed flag and ends the receive
        if (threadIdx.x == 0) {
            ep.pf_state[FORMHP_PF_COPY_DONE] = 0ull;
            ep.pf_state[FORMHP_PF_T_MARK] = s_t_seen;
        }
        return;
    }
    __syncthreads();  // thread 0's acquire (and the abort word, s_n) are ordered before every thread's loads below
    {
        FormhpPeerEndpoint e2 = ep.base;
        e2.req_slot_off += (uint64_t) s_slot * ep.req_slot_stride;
        formhp_peer_copy_request(e2, h_out, ids_out, w_out, s_n, layer, s_skip, s_use);  // ends with a block barrier
    }
    if (threadIdx.x == 0) {
        if (!s_skip && !ep.consume_in_put) formhp_st_release_sys_u32((uint32_t*) (ep.base.host_win + ep.base.host_consumed_flag_off + 4ull * s_slot), s_use);
        if (phase == FORMHP_PF_PHASE_COPY) formhp_st_release_sys_u64((formhp_u64*) (ep.pf_state + FORMHP_PF_RDY), 0ull);  // every path
        volatile formhp_u64* pf = ep.pf_state;
        const formhp_u64 t_end = formhp_now_ns();
        if (t_end > s_t_seen) pf[FORMHP_PF_T_RECV] = pf[FORMHP_PF_T_RECV] + (t_end - s_t_seen);
        pf[FORMHP_PF_T_MARK] = t_end;
    }
}

// formhp-pfgridcopy-1122: the request copy of a HEAD wait. A GRID of blocks of FORMHP_PF_COPY_THREADS threads; every thread copies its stride of the n_dev rows
// of the CURRENT chunk's slot (PF_K is advanced by the put only) with the wait's uncached loads -- the HEAD kernel's flag acquire lies before this kernel on the
// stream. No spin, no branch on anything but VRAM words. The block that completes PF_COPY_DONE has seen every block's barrier: every load of the slot has
// returned, so IT raises the request-consumed flag (the host may overwrite the slot from then on) and closes the receive span of FORMHP-PEER-PFTIME.
// A set abort word: nothing is copied (the HEAD wait left n_dev at 0), no flag.
__global__ void __launch_bounds__(FORMHP_PF_COPY_THREADS)
formhp_xchg_peer_copy_pf_kernel(FormhpPeerPfEndpoint ep, int32_t layer, uint4* __restrict__ h_out, int32_t* __restrict__ ids_out, float* __restrict__ w_out,
                                const int32_t* n_dev)
{
    volatile formhp_u64* st = ep.base.d_state;
    volatile formhp_u64* pf = ep.pf_state;
    const bool skip = st[FORMHP_DSTATE_ABORT] != 0ull;
    const formhp_u64 k = pf[FORMHP_PF_K];
    const uint32_t slot = (uint32_t) (k % ep.buffer_depth);
    const int32_t n_rows = *(volatile const int32_t*) n_dev;
    if (n_rows > 0 && !skip) {
        const uint32_t hv = (uint32_t) n_rows * ep.base.hidden / 8u;  // uint4 = 8 bf16
        const uint32_t n_ids = (uint32_t) n_rows * ep.base.topk;
        const uint8_t* src = ep.base.own_win + ep.base.req_slot_off + (uint64_t) slot * ep.req_slot_stride + FORMHP_XCHG_HEADER_BYTES;
        const uint8_t* ids_src = src + (size_t) n_rows * ep.base.hidden * 2u;
        const uint8_t* w_src = ids_src + (size_t) n_ids * 4u;
        const uint32_t nt = gridDim.x * blockDim.x;
        const uint32_t me = blockIdx.x * blockDim.x + threadIdx.x;
        for (uint32_t base = 0; base < hv || base < n_ids; base += nt * FORMHP_PF_COPY_UNROLL) {
            uint4 r[FORMHP_PF_COPY_UNROLL];
            uint32_t ia[FORMHP_PF_COPY_UNROLL], wa[FORMHP_PF_COPY_UNROLL];
#pragma unroll
            for (int j = 0; j < FORMHP_PF_COPY_UNROLL; ++j) {
                const uint32_t i = base + (uint32_t) j * nt + me;
                r[j] = make_uint4(0u, 0u, 0u, 0u);
                ia[j] = wa[j] = 0u;
                if (i < hv) r[j] = formhp_ld_cv_v4(src + 16u * i);
                if (i < n_ids) {
                    ia[j] = formhp_ld_cv_u32(ids_src + 4u * i);
                    wa[j] = formhp_ld_cv_u32(w_src + 4u * i);
                }
            }
#pragma unroll
            for (int j = 0; j < FORMHP_PF_COPY_UNROLL; ++j) {
                const uint32_t i = base + (uint32_t) j * nt + me;
                if (i < hv) h_out[i] = r[j];
                if (i < n_ids) {
                    ids_out[i] = (int32_t) ia[j];
                    w_out[i] = __uint_as_float(wa[j]);
                }
            }
        }
    }
    __syncthreads();  // this block's loads of the slot have returned
    if (threadIdx.x == 0) {
        const formhp_u64 done = formhp_atom_add_gpu_u64((formhp_u64*) (ep.pf_state + FORMHP_PF_COPY_DONE), 1ull) + 1ull;
        if (done == (formhp_u64) gridDim.x) {  // the LAST block through: every block's loads have returned
            if (!skip && !ep.consume_in_put && k / ep.buffer_depth < ep.base.max_uses_per_window) {
                uint32_t seq = 0, use = 0, sl = 0;
                formhp_pf_ids(ep, k, layer, &seq, &use, &sl);
                formhp_st_release_sys_u32((uint32_t*) (ep.base.host_win + ep.base.host_consumed_flag_off + 4ull * sl), use);
            }
            const formhp_u64 t_end = formhp_now_ns();
            const formhp_u64 mark = pf[FORMHP_PF_T_MARK];
            if (mark != 0ull && t_end > mark) pf[FORMHP_PF_T_RECV] = pf[FORMHP_PF_T_RECV] + (t_end - mark);
            pf[FORMHP_PF_T_MARK] = t_end;
        }
    }
}

// One block, FORMHP_PEER_PUT_THREADS threads. partial = [n_dev rows, hidden] (fp32, or bf16 with base.src_bf16) -> the host's partial slot of this seat.
__global__ void __launch_bounds__(FORMHP_PEER_PUT_THREADS)
formhp_xchg_peer_put_pf_kernel(FormhpPeerPfEndpoint ep, int32_t layer, const uint4* __restrict__ partial, const int32_t* n_dev)
{
    __shared__ uint32_t s_seq, s_use, s_slot, s_word, s_nch, s_k;
    __shared__ int s_skip;
    __shared__ int32_t s_n;
    __shared__ formhp_u64 s_t_credit;  // formhp-pfstueckzeit-1122: the instant the credit was in
    if (threadIdx.x == 0) {
        formhp_trace_x(ep.base.trace, layer, FORMHP_TRACE_STORE_ENTER);
        volatile formhp_u64* st = ep.base.d_state;
        volatile formhp_u64* pf = ep.pf_state;
        const formhp_u64 k = pf[FORMHP_PF_K];
        const formhp_u64 t_in = formhp_now_ns();
        {
            const formhp_u64 mark = pf[FORMHP_PF_T_MARK];
            if (mark != 0ull && t_in > mark) pf[FORMHP_PF_T_MID] = pf[FORMHP_PF_T_MID] + (t_in - mark);
        }
        s_t_credit = t_in;
        uint32_t seq = 0, use = 0, slot = 0, word = 0, nch = 0;
        int32_t n = 0;
#if FORMHP_PF_MUTANT == 4
        bool skip = false;
#else
        bool skip = st[FORMHP_DSTATE_ABORT] != 0ull;
#endif
        if (!skip) {
            if (k / ep.buffer_depth >= ep.base.max_uses_per_window) {
                formhp_pf_fail(ep, 0, FORMHP_PF_ERR_K_RANGE, (uint32_t) k, 0u, 0u, (uint32_t) k, 0u);
                skip = true;
            } else {
                formhp_pf_ids(ep, k, layer, &seq, &use, &slot);
            }
        }
        if (!skip) {  // the row count of the wait and the header word must still be the same chunk's
            n = *(volatile const int32_t*) n_dev;
            word = (uint32_t) pf[FORMHP_PF_HWORD];
            nch = (uint32_t) pf[FORMHP_PF_N];
            const uint32_t hn = (word >> 31) ? (word & 0xFFFFu) : word;
            if (n < 0 || (uint32_t) n != hn) {
                formhp_pf_fail(ep, 0, FORMHP_PF_ERR_NDEV, seq, (uint32_t) k, word, (uint32_t) n, nch);
                skip = true;
            }
        }
        if (!skip) {  // credit: the host must have consumed the previous partial of this slot
            const formhp_u64 prev = pf[FORMHP_PF_PREV_USE0 + slot];
#if FORMHP_PF_MUTANT == 5
            if (false) {
#else
            if ((prev >> 32) & 1ull) {
#endif
                uint32_t v = 0;
                formhp_u64 ext = 0ull, waited = 0ull;
                const int rc = formhp_pf_spin(ep.base, (const uint32_t*) (ep.base.own_win + ep.part_credit_flag_off + 4ull * slot), (uint32_t) prev, &v, &ext,
                                              &waited);
                pf[FORMHP_PF_T_CREDIT] = pf[FORMHP_PF_T_CREDIT] + waited;
                if (waited > FORMHP_PF_LATE_NS) pf[FORMHP_PF_N_CREDIT_LATE] = pf[FORMHP_PF_N_CREDIT_LATE] + 1ull;
                if (waited > pf[FORMHP_PF_T_CREDIT_MAX]) pf[FORMHP_PF_T_CREDIT_MAX] = waited;
                s_t_credit = t_in + waited;
                if (rc == 1) {
                    formhp_peer_abort(ep.base, ext, seq, v, waited, FORMHP_WAIT_ABORTED, 0ull);
                    skip = true;
                } else if (rc == 2) {
                    if (pf[FORMHP_PF_ERR] == 0ull) pf[FORMHP_PF_ERR] = FORMHP_PF_ERR_CREDIT;
                    formhp_peer_abort(ep.base, formhp_abort_word(FORMHP_ABORT_DEADLINE_DONE, FORMHP_PARTICIPANT_HOST, seq), seq, v, waited,
                                      FORMHP_WAIT_TIMEOUT, 0ull);
                    skip = true;
                }
            }
        }
        s_seq = seq;
        s_use = use;
        s_slot = slot;
        s_word = word;
        s_nch = nch;
        s_k = (uint32_t) k;
        s_n = n;
        s_skip = skip || st[FORMHP_DSTATE_ABORT] != 0ull;
    }
    __syncthreads();
    if (s_skip) return;
    uint8_t* slotp = ep.base.host_win + ep.base.host_part_slot_off + (uint64_t) s_slot * ep.host_part_slot_stride;
    if (threadIdx.x == 0) formhp_st_wt_v4(slotp, make_uint4(s_seq, s_k, s_nch, s_word));  // [seq, chunk, n_chunks, word] (the compact word comes back as it came)
    formhp_peer_put_payload(ep.base, partial, s_n, slotp + FORMHP_XCHG_HEADER_BYTES, threadIdx.x, blockDim.x);
#if FORMHP_PF_MUTANT != 3
    formhp_payload_fence(ep.base.readback);
#endif
    __syncthreads();
    if (threadIdx.x == 0) {
        volatile formhp_u64* pf = ep.pf_state;
        formhp_trace_x(ep.base.trace, layer, FORMHP_TRACE_FENCED);
        const formhp_u64 t_fenced = formhp_now_ns();
        if (t_fenced > s_t_credit) pf[FORMHP_PF_T_SEND] = pf[FORMHP_PF_T_SEND] + (t_fenced - s_t_credit);
#if FORMHP_PF_MUTANT != 3
        if (ep.base.readback & FORMHP_READBACK_ON) (void) formhp_ld_relaxed_sys_u32((const uint32_t*) slotp);
#endif
        formhp_st_release_sys_u32((uint32_t*) (ep.base.host_win + ep.base.host_part_flag_off + 4ull * s_slot), s_use);
        formhp_trace_x(ep.base.trace, layer, FORMHP_TRACE_REQ_STORED);
        if (ep.consume_in_put) formhp_st_release_sys_u32((uint32_t*) (ep.base.host_win + ep.base.host_consumed_flag_off + 4ull * s_slot), s_use);
        pf[FORMHP_PF_PREV_USE0 + s_slot] = (1ull << 32) | (formhp_u64) s_use;
        pf[FORMHP_PF_PIECES] = pf[FORMHP_PF_PIECES] + 1ull;
        if ((formhp_u64) s_k + 1ull >= (formhp_u64) s_nch) {  // the last chunk of the window: the next piece serves chunk 0 of the next layer
            pf[FORMHP_PF_K] = 0ull;
            pf[FORMHP_PF_WINDOWS] = pf[FORMHP_PF_WINDOWS] + 1ull;
        } else {
#if FORMHP_PF_MUTANT == 1
            pf[FORMHP_PF_K] = (formhp_u64) s_k;
#else
            pf[FORMHP_PF_K] = (formhp_u64) s_k + 1ull;
#endif
        }
        const formhp_u64 t_end = formhp_now_ns();
        if (t_end > t_fenced) pf[FORMHP_PF_T_FLAG] = pf[FORMHP_PF_T_FLAG] + (t_end - t_fenced);
        pf[FORMHP_PF_T_MARK] = t_end;
    }
}

// ---------------------------------------------------------------------------------------------------------------
// formhp-d2d-1029 (FORMHP-PEER-ORDER): the boot probe of payload -> flag ordering on the four production edges (5090 -> 3080A, 5090 -> 3080B,
// 3080A -> 5090, 3080B -> 5090), run with the REAL put kernels (the host's request put / grid put, the peer's partial put / grid put) in the
// endpoints' production form (FENCE_ONCE per the switch, NO read-back), in the production windows (slot 0, restored afterwards by the
// Python side), at production sizes (8 rows = bs1 ~41 KB, max decode rows = bs6 ~250 KB), every edge in flight at once (the down and the up
// direction on two streams of every card). Round r: the sender's prep kernel waits for the receiver's CREDIT of round r-1 (a u32 the
// receiver raises in the sender's window after it checked round r-1), sets the probe state's ROUND word to r and fills the put's SOURCE so
// that every u32 of the wire payload is a round-dependent pattern (formhp_order_word: a hash of (salt, index) xor r * odd constant, so a word
// left over from round r-1 can never equal its round-r value); then the real put; on the receiving card the verify kernel waits for the
// flag (the production poll: formhp_flag_reached), checks the header and EVERY u32 of the payload with uncached 16-B loads, counts and
// re-scans after FORMHP_ORDER_RESCAN_NS what was wrong (late = arrived after the flag, persistent = never), then raises the credit. Each
// wait has its own deadline; a timeout sets the probe state's ABORT word: every later probe kernel and put of that card drains.
// Templates (adopted, not copied): nccl-tests' data check (round-dependent pattern per element, every element compared, errors counted,
// not fatal), cuda-samples p2pBandwidthLatencyTest (flag spin + payload over a peer mapping), the door's flag/abort shape of this file.
// ---------------------------------------------------------------------------------------------------------------
#define FORMHP_ORDER_THREADS 256
#define FORMHP_ORDER_STATS_WORDS 16
#define FORMHP_ORDER_RESCAN_NS 20000ull
#define FORMHP_ORDER_ABORT_WORD 0x4f52444552ull  // "ORDER": any nonzero ABORT drains the put kernels too
#define FORMHP_ORDER_MASK 0xff7fff7fu            // bit 7 of every 16-bit half cleared: no bf16 / fp32 NaN or inf (exact conversions)
#define FORMHP_ORDER_KIND_REQUEST 0u             // [header | h bf16 | ids i32 | w f32] (the host's request slot)
#define FORMHP_ORDER_KIND_PARTIAL 1u             // [header | partial] (a peer's partial slot)
#define FORMHP_ORDER_SRC_BF16 1u                 // mode bit: the put's source is bf16 (else fp32)
#define FORMHP_ORDER_WIRE_F32 2u                 // mode bit: the wire carries fp32 (else bf16)
enum {
    FORMHP_OS_OK = 0,             // rounds whose header and every payload word were right at the first scan
    FORMHP_OS_BAD = 1,            // rounds with a wrong header or at least one wrong word
    FORMHP_OS_WORDS_BAD = 2,      // wrong 16-B words at the first scan, summed
    FORMHP_OS_FIRST_ROUND = 3,    // first bad round (0 = none)
    FORMHP_OS_FIRST_WORD = 4,     // its first wrong 16-B word (payload-relative; 0xffffffff = the header)
    FORMHP_OS_TIMEOUT = 5,        // flag (rx) / credit (tx) not reached within the deadline
    FORMHP_OS_LATE = 6,           // wrong at the first scan, right at the re-scan (the payload came after the flag)
    FORMHP_OS_PERSIST = 7,        // still wrong at the re-scan
    FORMHP_OS_HDR_BAD = 8,        // rounds with a wrong header
    FORMHP_OS_WAIT_MAX_NS = 9,    // longest flag / credit wait
    FORMHP_OS_SKIPPED = 10,       // launches drained because ABORT was set
    FORMHP_OS_LAST_ROUND = 11,    // last round handled
    FORMHP_OS_WAIT_SUM_NS = 12,   // sum of the waits (mean = / handled rounds)
};

// formhp-v100-1106: the lane arrays are sized by LN -- FormhpOrderTx / FormhpOrderRx (LN = 2, the two-partner probe, layout unchanged) and
// FormhpOrderTxN / FormhpOrderRxN (LN = FORMHP_XCHG_MAX_PEERS: the host of an N-partner probe; a partner always uses the LN = 2 form).
template <int LN>
struct FormhpOrderTxT {
    uint32_t* src;                // the put's source: h (request, bf16 words) or the partial (bf16 / fp32 words)
    uint32_t* ids;                // request only: ids i32 [rows, topk] (null for a partial)
    uint32_t* w;                  // request only: w f32 [rows, topk]
    const uint32_t* credit[LN];   // LOCAL words the receivers raise to the round they checked (n_credit of them)
    formhp_u64* state;            // the probe's d_state (the put endpoints' d_state): ROUND written here, ABORT read / set
    formhp_u64* stats;            // FORMHP_ORDER_STATS_WORDS u64
    uint64_t deadline_ns;
    uint32_t n_credit;
    uint32_t kind;
    uint32_t mode;
    uint32_t salt;
    uint32_t rows;
    uint32_t hidden;
    uint32_t topk;
    uint32_t n_experts;           // request ids are drawn from [0, n_experts) (the put's seat count reads tier_row[id])
};
typedef FormhpOrderTxT<2> FormhpOrderTx;
typedef FormhpOrderTxT<FORMHP_XCHG_MAX_PEERS> FormhpOrderTxN;

template <int LN>
struct FormhpOrderRxT {
    const uint8_t* slot[LN];      // LOCAL slot base per lane (header at +0, payload at +16)
    const uint32_t* flag[LN];     // LOCAL arrival flag per lane
    uint32_t* credit[LN];         // the SENDER's credit word per lane (its window, through this card's mapping)
    formhp_u64* state;            // this card's probe d_state (ABORT)
    formhp_u64* stats;            // FORMHP_ORDER_STATS_WORDS u64 PER LANE
    uint64_t deadline_ns;
    uint64_t layers_per_round;
    uint64_t max_uses_per_window;
    uint32_t counter_base;
    uint32_t layer;
    uint32_t kind;
    uint32_t mode;
    uint32_t salt[LN];
    uint32_t rows;
    uint32_t hidden;
    uint32_t topk;
    uint32_t n_experts;
    uint32_t lanes;               // 1 (a peer: its request) or the partner count (the host: every partial); the verify grid has `lanes` blocks
    uint32_t hdr1;                // header word 1 the request lane must carry: 0 (two-partner probe, as before; was pad_) or
                                  // FORMHP_XCHG_HDR_PROBE (formhp-v100-1106: an N-partner probe flags its requests for the external partners)
};
typedef FormhpOrderRxT<2> FormhpOrderRx;
typedef FormhpOrderRxT<FORMHP_XCHG_MAX_PEERS> FormhpOrderRxN;

static_assert(sizeof(FormhpOrderRx) <= 4096 && sizeof(FormhpOrderTx) <= 4096, "kernel parameter limit");
static_assert(sizeof(FormhpOrderRxN) <= 4096 && sizeof(FormhpOrderTxN) <= 4096, "kernel parameter limit");

__host__ __device__ __forceinline__ uint32_t formhp_order_hash(uint32_t salt, uint32_t i)
{
    uint32_t x = salt * 0x9e3779b1u + i * 0x85ebca77u + 0x165667b1u;
    x ^= x >> 15;
    x *= 0x2c1b3c6du;
    x ^= x >> 12;
    x *= 0x297a2d39u;
    x ^= x >> 15;
    return x;
}
// The wire / source word i of round r: r * (odd) changes bit 0 between any two consecutive rounds, and bit 0 survives the mask -- a stale
// word of round r-1 is always different from round r's.
__host__ __device__ __forceinline__ uint32_t formhp_order_word(uint32_t salt, uint32_t r, uint32_t i)
{
    return (formhp_order_hash(salt, i) ^ (r * 0x9e3779b1u)) & FORMHP_ORDER_MASK;
}
__host__ __device__ __forceinline__ uint32_t formhp_order_id(uint32_t salt, uint32_t r, uint32_t i, uint32_t n_experts)
{
    const uint32_t e = n_experts < 2u ? 2u : n_experts;  // (h + r) mod e differs between consecutive rounds for e >= 2
    return (formhp_order_hash(salt ^ 0x1d5u, i) % e + r) % e;
}
__host__ __device__ __forceinline__ uint32_t formhp_order_n_src(uint32_t kind, uint32_t mode, uint32_t rows, uint32_t hidden)
{
    if (kind == FORMHP_ORDER_KIND_REQUEST || (mode & FORMHP_ORDER_SRC_BF16)) return rows * hidden / 2u;
    return rows * hidden;  // fp32 source
}
// u32 words of the wire payload after the 16-B header
__host__ __device__ __forceinline__ uint32_t formhp_order_n_wire(uint32_t kind, uint32_t mode, uint32_t rows, uint32_t hidden, uint32_t topk)
{
    if (kind == FORMHP_ORDER_KIND_REQUEST) return rows * hidden / 2u + 2u * rows * topk;
    return (mode & FORMHP_ORDER_WIRE_F32) ? rows * hidden : rows * hidden / 2u;
}
// What the receiver must read at wire word j of round r.
__host__ __device__ __forceinline__ uint32_t formhp_order_expect(uint32_t kind, uint32_t mode, uint32_t salt, uint32_t r, uint32_t j, uint32_t rows,
                                                                 uint32_t hidden, uint32_t topk, uint32_t n_experts)
{
    if (kind == FORMHP_ORDER_KIND_REQUEST) {
        const uint32_t nh = rows * hidden / 2u, nid = rows * topk;
        if (j < nh) return formhp_order_word(salt, r, j);
        j -= nh;
        if (j < nid) return formhp_order_id(salt, r, j, n_experts);
        return formhp_order_word(salt ^ 0x5a5au, r, j - nid);
    }
    if ((mode & FORMHP_ORDER_SRC_BF16) && (mode & FORMHP_ORDER_WIRE_F32)) {  // bf16 source widened on the wire (exact)
        const uint32_t s = formhp_order_word(salt, r, j >> 1);
        return (j & 1u) ? (s & 0xffff0000u) : (s << 16);
    }
    return formhp_order_word(salt, r, j);  // copied as is, or fp32 -> bf16 of a value that IS a bf16 (exact, see the prep)
}
// The put's source word i of round r (the inverse of the put's conversion, so that the wire carries formhp_order_expect).
__host__ __device__ __forceinline__ uint32_t formhp_order_src(uint32_t kind, uint32_t mode, uint32_t salt, uint32_t r, uint32_t i)
{
    if (kind == FORMHP_ORDER_KIND_PARTIAL && !(mode & FORMHP_ORDER_SRC_BF16) && !(mode & FORMHP_ORDER_WIRE_F32)) {
        const uint32_t s = formhp_order_word(salt, r, i >> 1);  // fp32 element i = bf16 half (i & 1) of wire word i / 2, widened
        return (i & 1u) ? (s & 0xffff0000u) : (s << 16);
    }
    return formhp_order_word(salt, r, i);
}

__device__ __forceinline__ void formhp_order_abort(formhp_u64* state)
{
    volatile formhp_u64* gs = state;
    if (gs[FORMHP_DSTATE_ABORT] == 0ull) gs[FORMHP_DSTATE_ABORT] = FORMHP_ORDER_ABORT_WORD;
    __threadfence_system();
}

// Sender, one block, before every put: credits of round r-1 -> ROUND = r -> the round-r source.
template <class TX>
static __device__ __forceinline__ void formhp_order_prep_body(const TX& c, uint32_t r)
{
    __shared__ int s_go;
    if (threadIdx.x == 0) {
        volatile formhp_u64* gs = c.state;
        volatile formhp_u64* st = c.stats;
        s_go = 0;
        if (gs[FORMHP_DSTATE_ABORT] != 0ull) {
            st[FORMHP_OS_SKIPPED] = st[FORMHP_OS_SKIPPED] + 1ull;
        } else {
            const formhp_u64 t0 = formhp_now_ns();
            bool ok = true;
            for (uint32_t k = 0; k < c.n_credit && ok; ++k) {
                for (;;) {
                    if (formhp_serial_not_older(formhp_ld_relaxed_sys_u32(c.credit[k]), r - 1u)) break;
                    if (gs[FORMHP_DSTATE_ABORT] != 0ull) {
                        ok = false;
                        break;
                    }
                    if (formhp_now_ns() - t0 > c.deadline_ns) {
                        ok = formhp_serial_not_older(formhp_ld_acquire_sys_u32(c.credit[k]), r - 1u);
                        break;
                    }
                }
            }
            const formhp_u64 waited = formhp_now_ns() - t0;
            if (waited > st[FORMHP_OS_WAIT_MAX_NS]) st[FORMHP_OS_WAIT_MAX_NS] = waited;
            st[FORMHP_OS_WAIT_SUM_NS] = st[FORMHP_OS_WAIT_SUM_NS] + waited;
            if (!ok) {
                st[FORMHP_OS_TIMEOUT] = st[FORMHP_OS_TIMEOUT] + 1ull;
                formhp_order_abort(c.state);
            } else {
                gs[FORMHP_DSTATE_ROUND] = (formhp_u64) r;
                st[FORMHP_OS_LAST_ROUND] = (formhp_u64) r;
                s_go = 1;
            }
        }
    }
    __syncthreads();
    if (!s_go) return;
    const uint32_t n = formhp_order_n_src(c.kind, c.mode, c.rows, c.hidden);
    for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) c.src[i] = formhp_order_src(c.kind, c.mode, c.salt, r, i);
    if (c.kind == FORMHP_ORDER_KIND_REQUEST) {
        const uint32_t nid = c.rows * c.topk;
        for (uint32_t i = threadIdx.x; i < nid; i += blockDim.x) {
            c.ids[i] = formhp_order_id(c.salt, r, i, c.n_experts);
            c.w[i] = formhp_order_word(c.salt ^ 0x5a5au, r, i);
        }
    }
}

__global__ void __launch_bounds__(FORMHP_ORDER_THREADS) formhp_order_prep_kernel(FormhpOrderTx c, uint32_t r) { formhp_order_prep_body(c, r); }
__global__ void __launch_bounds__(FORMHP_ORDER_THREADS) formhp_order_prep_n_kernel(FormhpOrderTxN c, uint32_t r) { formhp_order_prep_body(c, r); }

// One scan of a lane's payload: wrong 16-B words (count + the lowest index), every thread, block reduction through shared memory.
template <class RX>
static __device__ __forceinline__ void formhp_order_scan(const RX& c, uint32_t lane, uint32_t r, uint32_t* s_cnt, uint32_t* s_min, uint32_t* bad,
                                                  uint32_t* first)
{
    const uint32_t n = formhp_order_n_wire(c.kind, c.mode, c.rows, c.hidden, c.topk);
    const uint8_t* p = c.slot[lane] + FORMHP_XCHG_HEADER_BYTES;
    const uint32_t salt = c.salt[lane];
    uint32_t nb = 0u, f = 0xffffffffu;
    for (uint32_t q = threadIdx.x; q < (n + 3u) / 4u; q += blockDim.x) {
        uint32_t v[4];
        if (4u * q + 3u < n) {
            const uint4 x = formhp_ld_cv_v4(p + 16u * q);
            v[0] = x.x, v[1] = x.y, v[2] = x.z, v[3] = x.w;
        } else {
            for (uint32_t k = 0; k < 4u; ++k) v[k] = 4u * q + k < n ? formhp_ld_cv_u32(p + 16u * q + 4u * k) : 0u;
        }
        bool wrong = false;
        for (uint32_t k = 0; k < 4u && 4u * q + k < n; ++k)
            wrong = wrong || v[k] != formhp_order_expect(c.kind, c.mode, salt, r, 4u * q + k, c.rows, c.hidden, c.topk, c.n_experts);
        if (wrong) {
            ++nb;
            if (q < f) f = q;
        }
    }
    s_cnt[threadIdx.x] = nb;
    s_min[threadIdx.x] = f;
    __syncthreads();
    if (threadIdx.x == 0) {
        uint32_t t = 0u, m = 0xffffffffu;
        for (uint32_t k = 0; k < blockDim.x; ++k) {
            t += s_cnt[k];
            if (s_min[k] < m) m = s_min[k];
        }
        *bad = t;
        *first = m;
    }
    __syncthreads();
}

// Receiver: lane = blockIdx.x (`lane_of` < 0, the device launch) or `lane_of` (the host simulation runs the lanes one after another without
// touching its process-wide blockIdx). Flag of round r -> header -> every payload word -> (re-scan when wrong) -> credit r in the sender's
// window.
template <class RX>
static __device__ __forceinline__ void formhp_order_verify_body(const RX& c, uint32_t r, int32_t lane_of)
{
    __shared__ int s_go, s_hdr_bad;
    __shared__ uint32_t s_bad, s_first, s_bad2, s_first2;
    __shared__ uint32_t s_cnt[FORMHP_ORDER_THREADS], s_min[FORMHP_ORDER_THREADS];
    const uint32_t lane = lane_of < 0 ? (uint32_t) blockIdx.x : (uint32_t) lane_of;
    volatile formhp_u64* st = c.stats + (size_t) lane * FORMHP_ORDER_STATS_WORDS;
    if (threadIdx.x == 0) {
        volatile formhp_u64* gs = c.state;
        s_go = 0;
        s_hdr_bad = 0;
        if (gs[FORMHP_DSTATE_ABORT] != 0ull) {
            st[FORMHP_OS_SKIPPED] = st[FORMHP_OS_SKIPPED] + 1ull;
        } else {
            uint32_t seq = 0, use = 0, v = 0;
            formhp_xchg_ids_raw(c.counter_base, c.layers_per_round, c.max_uses_per_window, (formhp_u64) r, (int32_t) c.layer, &seq, &use);
            const formhp_u64 t0 = formhp_now_ns();
            bool ok = false;
            for (;;) {
                if (formhp_flag_reached(c.flag[lane], use, &v)) {
                    ok = true;
                    break;
                }
                if (gs[FORMHP_DSTATE_ABORT] != 0ull) break;
                if (formhp_now_ns() - t0 > c.deadline_ns) {
                    v = formhp_ld_acquire_sys_u32(c.flag[lane]);
                    ok = formhp_serial_not_older(v, use);
                    break;
                }
            }
            const formhp_u64 waited = formhp_now_ns() - t0;
            if (waited > st[FORMHP_OS_WAIT_MAX_NS]) st[FORMHP_OS_WAIT_MAX_NS] = waited;
            st[FORMHP_OS_WAIT_SUM_NS] = st[FORMHP_OS_WAIT_SUM_NS] + waited;
            if (!ok) {
                if (gs[FORMHP_DSTATE_ABORT] != 0ull) {
                    st[FORMHP_OS_SKIPPED] = st[FORMHP_OS_SKIPPED] + 1ull;
                } else {
                    st[FORMHP_OS_TIMEOUT] = st[FORMHP_OS_TIMEOUT] + 1ull;
                    formhp_order_abort(c.state);
                }
            } else {
                const uint4 hdr = formhp_ld_cv_v4(c.slot[lane]);
                s_hdr_bad = (hdr.x != seq || hdr.y != c.hdr1 || hdr.z != 1u || hdr.w != c.rows) ? 1 : 0;
                s_go = 1;
            }
        }
    }
    __syncthreads();
    if (!s_go) return;
    formhp_order_scan(c, lane, r, s_cnt, s_min, &s_bad, &s_first);
    if (s_bad != 0u) {  // block-uniform: wait FORMHP_ORDER_RESCAN_NS, then look again (late = the payload came after the flag)
        if (threadIdx.x == 0) {
            const formhp_u64 t0 = formhp_now_ns();
            while (formhp_now_ns() - t0 < FORMHP_ORDER_RESCAN_NS) {
            }
        }
        __syncthreads();
        formhp_order_scan(c, lane, r, s_cnt, s_min, &s_bad2, &s_first2);
    }
    if (threadIdx.x == 0) {
        if (s_bad == 0u && !s_hdr_bad) {
            st[FORMHP_OS_OK] = st[FORMHP_OS_OK] + 1ull;
        } else {
            st[FORMHP_OS_BAD] = st[FORMHP_OS_BAD] + 1ull;
            if (s_hdr_bad) st[FORMHP_OS_HDR_BAD] = st[FORMHP_OS_HDR_BAD] + 1ull;
            if (s_bad != 0u) {
                st[FORMHP_OS_WORDS_BAD] = st[FORMHP_OS_WORDS_BAD] + s_bad;
                st[FORMHP_OS_PERSIST] = st[FORMHP_OS_PERSIST] + s_bad2;
                st[FORMHP_OS_LATE] = st[FORMHP_OS_LATE] + (s_bad - (s_bad2 < s_bad ? s_bad2 : s_bad));
            }
            if (st[FORMHP_OS_FIRST_ROUND] == 0ull) {
                st[FORMHP_OS_FIRST_ROUND] = (formhp_u64) r;
                st[FORMHP_OS_FIRST_WORD] = s_bad != 0u ? (formhp_u64) s_first : 0xffffffffull;
            }
        }
        st[FORMHP_OS_LAST_ROUND] = (formhp_u64) r;
        formhp_st_release_sys_u32(c.credit[lane], r);  // the sender may overwrite the slot now
    }
}

__global__ void __launch_bounds__(FORMHP_ORDER_THREADS) formhp_order_verify_kernel(FormhpOrderRx c, uint32_t r, int32_t lane_of)
{
    formhp_order_verify_body(c, r, lane_of);
}
__global__ void __launch_bounds__(FORMHP_ORDER_THREADS) formhp_order_verify_n_kernel(FormhpOrderRxN c, uint32_t r, int32_t lane_of)
{
    formhp_order_verify_body(c, r, lane_of);
}

// ---------------------------------------------------------------------------------------------------------------
// formhp-v100-1106 (order probe with external partners, read-back cost): three small one-block kernels
//   poke           the probe's END to an external partner: header [seq, PROBE | END, 1, 0] into its request slot, system fence, its
//                  request flag = use (the partner restores its window flags and acks)
//   peek           read u64 words through a device-visible mapping (an external partner's probe counters in ITS window)
//   readback_time  thread s times `reads` non-posted 4-B reads of seat s's request slot -- exactly the put kernels' read-back fence --
//                  concurrently per seat (the put tail does them side by side): ns of all reads per seat; reads only, never a store
// ---------------------------------------------------------------------------------------------------------------
__global__ void __launch_bounds__(32) formhp_xchg_poke_kernel(uint8_t* slot, uint4 hdr, uint32_t* flag, uint32_t value)
{
    if (threadIdx.x != 0) return;
    formhp_st_wt_v4(slot, hdr);
    __threadfence_system();
    formhp_st_release_sys_u32(flag, value);
}

__global__ void __launch_bounds__(32) formhp_xchg_peek_u64_kernel(const formhp_u64* src, formhp_u64* dst, uint32_t n)
{
    for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) dst[i] = formhp_ld_relaxed_sys(src + i);
}

__global__ void __launch_bounds__(32) formhp_xchgn_readback_time_kernel(FormhpXchgEndpointN ep, uint32_t reads, formhp_u64* out_ns)
{
    const uint32_t s = threadIdx.x;
    if (s >= ep.n_peers || s >= (uint32_t) FORMHP_XCHG_MAX_PEERS) return;
    const uint32_t* p = (const uint32_t*) (ep.peer_win[s] + ep.peer_req_slot_off);
    uint32_t sink = 0u;
    const formhp_u64 t0 = formhp_now_ns();
    for (uint32_t k = 0; k < reads; ++k) sink ^= formhp_ld_relaxed_sys_u32(p);
    out_ns[s] = formhp_now_ns() - t0 + (formhp_u64) (sink & 0u);
}

// ---------------------------------------------------------------------------------------------------------------
// launchers (plain stream launches: legal inside cudaStreamBeginCapture)
// ---------------------------------------------------------------------------------------------------------------
extern "C" {

// S-E1 step 3 / s-e3 C.15: the boot hands the LENT decode path its words (once, before any window is captured or replayed). lent_code = 0 switches it off.
int formhp_xchg_lent_config(const FormhpLentCfg* cfg)   // 0 = ok, else the CUDA error code (1 = invalid value)
{
    if (cfg == nullptr) return 1;
    if (cfg->lent_code != 0u && (cfg->land_gen == 0ull || cfg->ret_gen_open == 0ull || cfg->stats == 0ull || cfg->experts == 0u)) return 1;
#ifdef FORMHP_HOST_SIM
    g_formhp_lent = *cfg;
    g_formhp_lent_code = cfg->lent_code;
    return 0;
#else
    // the words first, the switch last: a kernel that sees the switch on also sees the words
    const cudaError_t e1 = cudaMemcpyToSymbol(g_formhp_lent, cfg, sizeof(FormhpLentCfg));
    if (e1 != cudaSuccess) return (int) e1;
    return (int) cudaMemcpyToSymbol(g_formhp_lent_code, &cfg->lent_code, sizeof(uint32_t));
#endif
}


// qwen-v100-1223 (FORMHP-SEATROWS). 0 = ok, else the CUDA error code (1 = invalid value). The copies run in `stream` (never the null stream, which would wait for every other one).
//   _arm / _peerrows_config: constant memory, the BOOT's word: no round may be under way, and the caller waits for the stream behind it. Host: the puts read the switch's word and the adders look
//     for a stamp. Partner: PUT | FETCH.
//   _config / _peerrows_every: the SWITCH's words, any moment while rounds run (one decision a put, one a wait). Host: the seats that get only their rows (bit s = seat s; 0 = none; a request
//     that is under way stays as it was sent: the adders go by its stamp). Partner: != 0 = fetch every row all the same.
#ifdef FORMHP_HOST_SIM
#define FORMHP_SEATROWS_SET(sym, src, n) (std::memcpy((void*) &(sym), (src), (n)), 0)
#else
#define FORMHP_SEATROWS_SET(sym, src, n) ((int) cudaMemcpyToSymbolAsync(sym, (src), (n), 0, cudaMemcpyHostToDevice, (cudaStream_t) stream))
#endif
int formhp_xchg_seatrows_config(uint32_t seats, void* stream)
{
    (void) stream;
    if ((seats >> FORMHP_XCHG_MAX_PEERS) != 0u) return 1;
    return FORMHP_SEATROWS_SET(g_formhp_seatrows, &seats, sizeof seats);
}

// FORMHP-RAM-SEATS: bit s = seat s may own experts in host RAM, from the work behind this on the stream on
int formhp_xchg_ram_seats(uint32_t seats, void* stream)
{
    (void) stream;
    if ((seats >> FORMHP_XCHG_MAX_PEERS) != 0u) return 1;
    return FORMHP_SEATROWS_SET(g_formhp_ram_seats, &seats, sizeof seats);
}

// v100-1224 (FORMHP-WAYS): FORMHP_WAYS_* of the rounds from here on (in the stream's order; a kernel under way keeps what it has read)
int formhp_xchg_ways(uint32_t off, void* stream)
{
    (void) stream;
    if ((off & ~(FORMHP_WAYS_DOOR_LATE | FORMHP_WAYS_TAIL_OLD)) != 0u) return 1;
    return FORMHP_SEATROWS_SET(g_formhp_ways, &off, sizeof off);
}

// FORMHP-SEATS-GONE: bit s = seat s is out of the rounds from here on, in the stream's order: the stream has to be the rounds', and the call between two of them. 0 = every seat is there
int formhp_xchg_gone(uint32_t seats, void* stream)
{
    (void) stream;
    if ((seats >> FORMHP_XCHG_MAX_PEERS) != 0u) return 1;
    return FORMHP_SEATROWS_SET(g_formhp_gone, &seats, sizeof seats);
}

}  // extern "C" (a template has no C name)
// v100-1226 (FORMHP-TAIL-QUICK): the seats (bit s = seat s) whose answers do NOT lie in this card's memory. The boot asks once; whatever the driver does not call memory of this card counts as far.
#ifdef FORMHP_HOST_SIM
uint32_t g_formhp_sim_far = 0u;  // (the simulation has one memory: a test says which seats are far)
#endif
template <class EP>
static uint32_t formhp_far_seats(const EP& ep, int seats)
{
    uint32_t far = 0u;
#ifdef FORMHP_HOST_SIM
    (void) ep;
    far = g_formhp_sim_far & ((1u << seats) - 1u);
#else
    int card = -1;
    if (cudaGetDevice(&card) != cudaSuccess) (void) cudaGetLastError();
    for (int s = 0; s < seats; ++s) {
        cudaPointerAttributes a;
        const cudaError_t e = cudaPointerGetAttributes(&a, ep.host_win + ep.host_part_flag_off[s]);
        if (e != cudaSuccess) (void) cudaGetLastError();  // (not left for the next launch to report)
        if (e != cudaSuccess || a.type != cudaMemoryTypeDevice || a.device != card) far |= 1u << s;
    }
#endif
    return far;
}
extern "C" {
uint32_t formhp_xchg_far_seats(FormhpXchgEndpoint ep) { return formhp_far_seats(ep, 2); }
uint32_t formhp_xchgn_far_seats(FormhpXchgEndpointN ep) { return formhp_far_seats(ep, ep.n_peers <= FORMHP_XCHG_MAX_PEERS ? (int) ep.n_peers : FORMHP_XCHG_MAX_PEERS); }

int formhp_xchg_seatrows_arm(uint32_t on, void* stream)
{
    (void) stream;
    const uint32_t v = on != 0u ? 1u : 0u;
    return FORMHP_SEATROWS_SET(g_formhp_seatrows_armed, &v, sizeof v);
}

int formhp_xchg_peerrows_every(uint32_t on, void* stream)
{
    (void) stream;
    const uint32_t v = on != 0u ? 1u : 0u;
    return FORMHP_SEATROWS_SET(g_formhp_peerrows_every, &v, sizeof v);
}

int formhp_xchg_peerrows_config(uint32_t on, void* stream)
{
    (void) stream;
    const uint32_t v = on & (FORMHP_PEERROWS_PUT | FORMHP_PEERROWS_FETCH);
    return FORMHP_SEATROWS_SET(g_formhp_peerrows, &v, sizeof v);
}

// For the boot self-tests: forget the stamp, the noted request and the sums a scratch run left behind (its round numbers come again). Never while a round is under way.
int formhp_xchg_seatrows_reset(void* stream)
{
    (void) stream;
    const formhp_u64 z[FORMHP_SEATROWS_STATS] = {};
    int e = FORMHP_SEATROWS_SET(g_formhp_seatrows_stamp, z, sizeof g_formhp_seatrows_stamp);
    if (e == 0) e = FORMHP_SEATROWS_SET(g_formhp_peerrows_req, z, sizeof g_formhp_peerrows_req);
    if (e == 0) e = FORMHP_SEATROWS_SET(g_formhp_seatrows_stats, z, sizeof g_formhp_seatrows_stats);
    return e;
}

// *ptr = the sums in this card's memory, u64[FORMHP_SEATROWS_STATS]: requests with rows left out, their rows summed over the seats, the rows that travelled, 0. The caller copies them in a
// stream of its own (they only grow).
int formhp_xchg_seatrows_stats_ptr(uint64_t* ptr)
{
    if (ptr == nullptr) return 1;
#ifdef FORMHP_HOST_SIM
    *ptr = (uint64_t) (uintptr_t) g_formhp_seatrows_stats;
    return 0;
#else
    void* p = nullptr;
    const cudaError_t e = cudaGetSymbolAddress(&p, g_formhp_seatrows_stats);
    *ptr = (uint64_t) (uintptr_t) p;
    return (int) e;
#endif
}

// FORMHP-ARRIVED. _config: the word a card's kernels go by, any moment while rounds run (a request whose marks were laid under the other word is simply not looked at). _reset: forget what was laid and the
// counters (the start's self-test ran in windows of its own). _stats_ptr: the counters in this card's memory, u64[FORMHP_ARRIVED_STATS]; the caller copies them in a stream of its own (they only grow).
int formhp_xchg_arrived_config(uint32_t on, void* stream)
{
    (void) stream;
    const uint32_t v = on != 0u ? 1u : 0u;
    return FORMHP_SEATROWS_SET(g_formhp_arrived, &v, sizeof v);
}

int formhp_xchg_arrived_reset(void* stream)
{
    (void) stream;
    const formhp_u64 z[FORMHP_ARRIVED_STATS] = {};
    int e = FORMHP_SEATROWS_SET(g_formhp_arrived_laid, z, sizeof g_formhp_arrived_laid);
    if (e == 0) e = FORMHP_SEATROWS_SET(g_formhp_arrived_stats, z, sizeof g_formhp_arrived_stats);
    return e;
}

int formhp_xchg_arrived_stats_ptr(uint64_t* ptr)
{
    if (ptr == nullptr) return 1;
#ifdef FORMHP_HOST_SIM
    *ptr = (uint64_t) (uintptr_t) g_formhp_arrived_stats;
    return 0;
#else
    void* p = nullptr;
    const cudaError_t e = cudaGetSymbolAddress(&p, g_formhp_arrived_stats);
    *ptr = (uint64_t) (uintptr_t) p;
    return (int) e;
#endif
}

int formhp_xchg_arrived_abi(uint64_t* out, int n)
{
    const uint64_t v[] = {FORMHP_ARRIVED_MARK, FORMHP_ARRIVED_STATS};
    const int k = (int) (sizeof v / sizeof v[0]);
    for (int i = 0; i < k && i < n; ++i) out[i] = v[i];
    return k;
}

int formhp_xchg_seatrows_abi(uint64_t* out, int n)
{
    const uint64_t v[] = {FORMHP_SEATROWS_MAX, FORMHP_SEATROWS_NOT_SENT, FORMHP_SEATROWS_STATS, FORMHP_XCHG_MAX_PEERS};
    const int k = (int) (sizeof v / sizeof v[0]);
    for (int i = 0; i < k && i < n; ++i) out[i] = v[i];
    return k;
}

void formhp_xchg_endpoint_defaults(FormhpXchgEndpoint* ep)
{
    ep->peer_win[0] = ep->peer_win[1] = nullptr;
    ep->host_win = nullptr;
    ep->d_state = nullptr;
    ep->trace = nullptr;
    ep->deadline_ns = FORMHP_DOOR_DEADLINE_DONE_NS;
    ep->layers_per_round = FORMHP_DOOR_LAYERS_PER_ROUND;
    ep->max_uses_per_window = 64;
    ep->peer_req_flag_off = ep->peer_req_slot_off = ep->peer_consumed_flag_off = 0;
    ep->host_part_flag_off[0] = ep->host_part_flag_off[1] = 0;
    ep->host_part_slot_off[0] = ep->host_part_slot_off[1] = 0;
    ep->counter_base = 0;
    ep->hidden = FORMHP_DOOR_HIDDEN;
    ep->topk = FORMHP_DOOR_TOPK;
    ep->readback = 1;
    ep->probe_mask = 0;
    ep->part_bytes = 4;
}

// formhp-spinwait-1110 (E2'): the peer's in-round wait for a request is a STREAM
// MEMOP node in front of the wait kernel instead of a kernel that spins the whole time the host computes its attention (3080 at 195-220 W,
// 99-100 % utilisation at 18 % of the expert calls). The graph cannot bake the wait VALUE (use = counter_base + (round * L + layer) * M + 1,
// the round lives in VRAM), but it CAN bake one BIT of it: M = max_uses_per_window = 2^j * odd, so each window adds M and flips bit j of the
// flag (the bits below j never change, no carry reaches bit j) -- bit j of use(window) = bit j of use(window 0 of this layer) XOR (round * L & 1),
// and with L even the round term is 0: the target bit depends on the LAYER only. The node waits for that bit in the request flag the host's put
// kernel writes anyway (cuStreamWaitValue32 AND = wait for bit set, NOR with ~bit = wait for bit clear). NO sender, layout or ABI change.
// It is only a HINT: the wait kernel behind it keeps its loop (fresh read, deadline, mirror, header check), so a node that lets go too early
// (stale parity, e.g. a skipped window) costs a short spin and nothing else. The one danger is a node that never lets go (no request will come:
// a dry replay, an abort): the Python side (formhp_peer_graph.PeerWaitRelease) lets it go from the host for those cases by alternating the flag
// word between U and U - M (bit j flips, both values older than the next use, so no wait loop mistakes them for the request).
// Returns 0 and (*value, *mode: 2 = CU_STREAM_WAIT_VALUE_AND, 3 = NOR) or a reason code: 1 = M is 0, 2 = L is odd (the round would matter),
// 3 = L is 0, 4 = layer out of range. The twin of formhp_exchange's slot_use for a decode window (chunk 0).
int formhp_peerwait_memop_bit(uint32_t counter_base, uint64_t layers_per_round, uint64_t max_uses_per_window, int32_t layer, uint32_t* value,
                              uint32_t* mode)
{
    if (max_uses_per_window == 0ull) return 1;
    if (layers_per_round == 0ull) return 3;
    if ((layers_per_round & 1ull) != 0ull) return 2;
    if (layer < 0 || (uint64_t) layer >= layers_per_round) return 4;
    uint32_t j = 0, want = 0;
    if (!formhp_pw_want(counter_base, layers_per_round, max_uses_per_window, layer, &j, &want)) return 1;
    const uint32_t bit = 1u << j;
    if (want != 0u) {
        *value = bit;  // AND: wait until the bit is set
        *mode = 2u;
    } else {
        *value = ~bit;  // NOR: ~(flag | ~bit) != 0 <=> the bit is clear
        *mode = 3u;
    }
    return 0;
}

#ifndef FORMHP_HOST_SIM
// Contract violations return DISTINCT codes (not a bare cudaErrorInvalidValue) so the Python launcher names the failing check
// (formhp_graph_ops.XCHG_CONTRACT_NAMES mirrors this table; a test pins both ways). 0 = ok. Values are far above the cudaError_t range.
enum {
    FORMHP_XC_NULL_PTR = 1001,          // peer_win[0|1], host_win or d_state is null
    FORMHP_XC_ZERO_COUNTER = 1002,      // layers_per_round or max_uses_per_window is 0
    FORMHP_XC_GEOMETRY = 1003,          // hidden % 8 != 0 or topk == 0
    FORMHP_XC_SLOT_OFF_ALIGN = 1004,    // a slot offset (peer request slot, host partial slot seat 0 / 1) is not 16 B aligned
    FORMHP_XC_WINDOW_ALIGN = 1005,      // a window base pointer (peer_win[0|1], host_win) is not 16 B aligned
    FORMHP_XC_FLAG_OFF_ALIGN = 1006,    // a flag offset is not 4 B aligned
    FORMHP_XC_N_ROWS = 1010,            // n_rows <= 0
    FORMHP_XC_ARG_NULL = 1011,          // h / ids / w / total pointer argument is null
    FORMHP_XC_H_ALIGN = 1012,           // h is not 16 B aligned
    FORMHP_XC_TOTAL_ALIGN = 1013,       // total is not 16 B aligned
    FORMHP_XC_UNROLL = 1014,            // unroll outside 1..FORMHP_XCHG_UNROLL_MAX
    FORMHP_XC_CTL_ALIGN = 1015,         // seat_ctl is not 8 B aligned (formhp-peerpipe-1026)
    FORMHP_XC_PART_BYTES = 1007,        // formhp-peerrtt-1026 (G): part_bytes is not 2 or 4
    FORMHP_XC_N_PEERS = 1008,           // formhp-v100-1106: n_peers outside the kernel instances (FORMHP_XCHGN_NP_MIN..FORMHP_XCHG_MAX_PEERS)
};

static cudaError_t check_xep(const FormhpXchgEndpoint& ep)
{
    if (ep.peer_win[0] == nullptr || ep.peer_win[1] == nullptr || ep.host_win == nullptr || ep.d_state == nullptr) return (cudaError_t) FORMHP_XC_NULL_PTR;
    if (ep.layers_per_round == 0 || ep.max_uses_per_window == 0) return (cudaError_t) FORMHP_XC_ZERO_COUNTER;
    if (ep.hidden % 8u != 0 || ep.topk == 0) return (cudaError_t) FORMHP_XC_GEOMETRY;
    // slot bases must be 16 B aligned: the payload uses 16 B stores / loads (the partial rows start 16 B after the slot base)
    if ((ep.peer_req_slot_off & 15u) != 0 || (ep.host_part_slot_off[0] & 15u) != 0 || (ep.host_part_slot_off[1] & 15u) != 0)
        return (cudaError_t) FORMHP_XC_SLOT_OFF_ALIGN;
    if (((uintptr_t) ep.peer_win[0] & 15u) != 0 || ((uintptr_t) ep.peer_win[1] & 15u) != 0 || ((uintptr_t) ep.host_win & 15u) != 0)
        return (cudaError_t) FORMHP_XC_WINDOW_ALIGN;
    if ((ep.peer_req_flag_off & 3u) != 0 || (ep.peer_consumed_flag_off & 3u) != 0 || (ep.host_part_flag_off[0] & 3u) != 0 || (ep.host_part_flag_off[1] & 3u) != 0)
        return (cudaError_t) FORMHP_XC_FLAG_OFF_ALIGN;
    if (ep.part_bytes != 2u && ep.part_bytes != 4u) return (cudaError_t) FORMHP_XC_PART_BYTES;
    return cudaSuccess;
}

cudaError_t formhp_xchg_launch_put(FormhpXchgEndpoint ep, const void* h, const int32_t* ids, const float* w, int32_t n_rows, int32_t layer,
                                   cudaStream_t stream)
{
    cudaError_t e = check_xep(ep);
    if (e != cudaSuccess) return e;
    if (n_rows <= 0) return (cudaError_t) FORMHP_XC_N_ROWS;
    if (h == nullptr || ids == nullptr || w == nullptr) return (cudaError_t) FORMHP_XC_ARG_NULL;
    if (((uintptr_t) h & 15u) != 0) return (cudaError_t) FORMHP_XC_H_ALIGN;
    formhp_xchg_put_kernel<<<1, FORMHP_XCHG_PUT_THREADS, 0, stream>>>(ep, (const uint4*) h, ids, w, n_rows, layer);
    return cudaGetLastError();
}

cudaError_t formhp_xchg_launch_wait_add(FormhpXchgEndpoint ep, float* total, int32_t n_rows, int32_t layer, int32_t unroll, cudaStream_t stream)
{
    cudaError_t e = check_xep(ep);
    if (e != cudaSuccess) return e;
    if (n_rows <= 0) return (cudaError_t) FORMHP_XC_N_ROWS;
    if (total == nullptr) return (cudaError_t) FORMHP_XC_ARG_NULL;
    if (((uintptr_t) total & 15u) != 0) return (cudaError_t) FORMHP_XC_TOTAL_ALIGN;
    if (unroll < 1 || unroll > FORMHP_XCHG_UNROLL_MAX) return (cudaError_t) FORMHP_XC_UNROLL;
    formhp_xchg_wait_add_kernel<<<1, FORMHP_XCHG_WAIT_THREADS, 0, stream>>>(ep, (float4*) total, n_rows, layer, unroll);
    return cudaGetLastError();
}

// formhp-peerpipe-1026 (D2a): the skip variants. tier_row = the host tier map's uint8 row of this layer (n_experts entries), seat_ctl =
// VRAM u64[FORMHP_XCHG_SEAT_CTL_WORDS] (8 B aligned), zero-initialised by the backend.
cudaError_t formhp_xchg_launch_put_skip(FormhpXchgEndpoint ep, const void* h, const int32_t* ids, const float* w, int32_t n_rows, int32_t layer,
                                        const uint8_t* tier_row, uint32_t n_experts, unsigned long long* seat_ctl, cudaStream_t stream)
{
    cudaError_t e = check_xep(ep);
    if (e != cudaSuccess) return e;
    if (n_rows <= 0) return (cudaError_t) FORMHP_XC_N_ROWS;
    if (h == nullptr || ids == nullptr || w == nullptr || tier_row == nullptr || seat_ctl == nullptr || n_experts == 0u)
        return (cudaError_t) FORMHP_XC_ARG_NULL;
    if (((uintptr_t) h & 15u) != 0) return (cudaError_t) FORMHP_XC_H_ALIGN;
    if (((uintptr_t) seat_ctl & 7u) != 0) return (cudaError_t) FORMHP_XC_CTL_ALIGN;
    formhp_xchg_put_skip_kernel<<<1, FORMHP_XCHG_PUT_THREADS, 0, stream>>>(ep, (const uint4*) h, ids, w, n_rows, layer, tier_row, n_experts,
                                                                          (formhp_u64*) seat_ctl);
    return cudaGetLastError();
}

// formhp-devdraft-c-1028 (FORMHP-PUTDOOR): put_skip + door store_credit in one launch (<<<2, 256>>>). The door checks are the door
// launcher's (formhp_door_kernels.cu check_ep + the store's n_rows / alignment), returned as cudaErrorInvalidValue like there.
static cudaError_t check_dep(const FormhpDoorEndpoint& ep)
{
    if (ep.door == nullptr || ep.d_state == nullptr || ep.layers_per_round == 0) return cudaErrorInvalidValue;
    if (((uintptr_t) ep.door & (FORMHP_DOOR_LINE_BYTES - 1u)) != 0) return cudaErrorInvalidValue;
    if (ep.geom.hidden % 4u != 0 || ep.geom.max_rows == 0 || ep.geom.nslot == 0) return cudaErrorInvalidValue;
    if (ep.n_mirrors < 0 || ep.n_mirrors > FORMHP_ABORT_MAX_PARTICIPANTS) return cudaErrorInvalidValue;
    if ((ep.probe_mask & (ep.probe_mask + 1u)) != 0) return cudaErrorInvalidValue;
    if (ep.load_mode > FORMHP_LD_MMIO || ep.claim_mode > FORMHP_CLAIM_LOADSTORE) return cudaErrorInvalidValue;
    return cudaSuccess;
}

cudaError_t formhp_putdoor_launch_skip(FormhpXchgEndpoint xep, FormhpDoorEndpoint dep, const void* h, const int32_t* ids, const float* w,
                                       int32_t n_rows, int32_t layer, const uint8_t* tier_row, uint32_t n_experts, unsigned long long* seat_ctl,
                                       const int32_t* door_ids, const float* door_w, unsigned long long* door_ctl, cudaStream_t stream)
{
    cudaError_t e = check_xep(xep);
    if (e != cudaSuccess) return e;
    if (n_rows <= 0) return (cudaError_t) FORMHP_XC_N_ROWS;
    if (h == nullptr || ids == nullptr || w == nullptr || tier_row == nullptr || seat_ctl == nullptr || n_experts == 0u)
        return (cudaError_t) FORMHP_XC_ARG_NULL;
    if (((uintptr_t) h & 15u) != 0) return (cudaError_t) FORMHP_XC_H_ALIGN;
    if (((uintptr_t) seat_ctl & 7u) != 0) return (cudaError_t) FORMHP_XC_CTL_ALIGN;
    e = check_dep(dep);
    if (e != cudaSuccess) return e;
    if ((uint32_t) n_rows > dep.geom.max_rows) return cudaErrorInvalidValue;
    if (door_ids == nullptr || door_w == nullptr || door_ctl == nullptr || ((uintptr_t) door_ctl & 7u) != 0) return cudaErrorInvalidValue;
    formhp_putdoor_skip_kernel<<<2, FORMHP_PUTDOOR_THREADS, 0, stream>>>(xep, dep, (const uint4*) h, ids, w, n_rows, layer, tier_row, n_experts,
                                                                         (formhp_u64*) seat_ctl, door_ids, door_w, (formhp_u64*) door_ctl);
    return cudaGetLastError();
}

int formhp_putdoor_abi(void) { return 1; }

// formhp-barput-1029 (FORMHP-PUTGRID / FORMHP-TAIL): the grid launchers. grid_ctl = VRAM u64[FORMHP_GRID_CTL_WORDS] of the backend, zeroed
// once, 8 B aligned; the put grid uses words [0, 8), the tail [8, 16) (the caller passes the base, the launcher the half). blocks <= 0 =
// sized from the rows: ceil(vectors / (threads x unroll)), at most the *_BLOCKS_MAX of the kernel.
static int formhp_grid_blocks(uint32_t vectors, uint32_t threads, int32_t unroll, int32_t blocks, int32_t blocks_max)
{
    if (blocks > 0) return blocks > blocks_max ? blocks_max : blocks;
    const uint32_t per = threads * (uint32_t) (unroll < 1 ? 1 : unroll);
    uint32_t b = (vectors + per - 1u) / per;
    if (b < 1u) b = 1u;
    if (b > (uint32_t) blocks_max) b = (uint32_t) blocks_max;
    return (int) b;
}

cudaError_t formhp_putgrid_launch(FormhpXchgEndpoint xep, FormhpDoorEndpoint dep, const void* h, const int32_t* ids, const float* w, int32_t n_rows,
                                  int32_t layer, const uint8_t* tier_row, uint32_t n_experts, unsigned long long* seat_ctl, const int32_t* door_ids,
                                  const float* door_w, unsigned long long* door_ctl, unsigned long long* grid_ctl, int32_t blocks, int32_t unroll,
                                  int32_t door_keep, cudaStream_t stream)
{
    cudaError_t e = check_xep(xep);
    if (e != cudaSuccess) return e;
    if (n_rows <= 0) return (cudaError_t) FORMHP_XC_N_ROWS;
    if (h == nullptr || ids == nullptr || w == nullptr || tier_row == nullptr || seat_ctl == nullptr || n_experts == 0u || grid_ctl == nullptr)
        return (cudaError_t) FORMHP_XC_ARG_NULL;
    if (((uintptr_t) h & 15u) != 0) return (cudaError_t) FORMHP_XC_H_ALIGN;
    if (((uintptr_t) seat_ctl & 7u) != 0 || ((uintptr_t) grid_ctl & 7u) != 0) return (cudaError_t) FORMHP_XC_CTL_ALIGN;
    if (unroll < 1 || unroll > FORMHP_PUTGRID_UNROLL_MAX) return (cudaError_t) FORMHP_XC_UNROLL;
    e = check_dep(dep);
    if (e != cudaSuccess) return e;
    if ((uint32_t) n_rows > dep.geom.max_rows || n_rows > FORMHP_DOOR_ROWS_MAX || dep.geom.hidden != xep.hidden) return cudaErrorInvalidValue;
    if (door_ids == nullptr || door_w == nullptr || door_ctl == nullptr || ((uintptr_t) door_ctl & 7u) != 0) return cudaErrorInvalidValue;
    const int g = formhp_grid_blocks((uint32_t) n_rows * xep.hidden / 8u, FORMHP_PUTGRID_THREADS, unroll, blocks, FORMHP_PUTGRID_BLOCKS_MAX);
    formhp_putgrid_kernel<<<g, FORMHP_PUTGRID_THREADS, 0, stream>>>(xep, dep, (const uint4*) h, ids, w, n_rows, layer, tier_row, n_experts,
                                                                    (formhp_u64*) seat_ctl, door_ids, door_w, (formhp_u64*) door_ctl,
                                                                    (formhp_u64*) grid_ctl, unroll, door_keep);
    return cudaGetLastError();
}

// ``more``: the shared expert's update, BF16 [n_rows, hidden] on the 16-byte grid, or null (FORMHP-TAIL-SHARED); ``how`` bit 0: the tail that asks for everything at once (FORMHP-TAIL-QUICK), bits 8 and up:
// the seats whose answers lie in the host's memory (formhp_xchg_far_seats)
cudaError_t formhp_tailx_launch(FormhpXchgEndpoint xep, FormhpDoorEndpoint dep, float* total, void* out, const void* more, int32_t how, const int32_t* cpu_slots, int32_t topk,
                                int32_t n_rows, int32_t layer, int32_t unroll, unsigned long long* seat_ctl, const long long* n_cold,
                                unsigned long long* door_ctl, unsigned long long* grid_ctl, int32_t blocks, cudaStream_t stream)
{
    cudaError_t e = check_xep(xep);
    if (e != cudaSuccess) return e;
    if (n_rows <= 0) return (cudaError_t) FORMHP_XC_N_ROWS;
    if (total == nullptr || seat_ctl == nullptr || grid_ctl == nullptr || cpu_slots == nullptr) return (cudaError_t) FORMHP_XC_ARG_NULL;
    if (((uintptr_t) total & 15u) != 0) return (cudaError_t) FORMHP_XC_TOTAL_ALIGN;
    if (unroll < 1 || unroll > FORMHP_TAIL_UNROLL_MAX) return (cudaError_t) FORMHP_XC_UNROLL;
    if (((uintptr_t) seat_ctl & 7u) != 0 || ((uintptr_t) grid_ctl & 7u) != 0) return (cudaError_t) FORMHP_XC_CTL_ALIGN;
    e = check_dep(dep);
    if (e != cudaSuccess) return e;
    if ((uint32_t) n_rows > dep.geom.max_rows || n_rows > FORMHP_DOOR_ROWS_MAX || dep.geom.hidden != xep.hidden) return cudaErrorInvalidValue;
    if (topk <= 0 || (uint32_t) topk != dep.geom.topk) return cudaErrorInvalidValue;
    if (out != nullptr && ((uintptr_t) out & 7u) != 0) return cudaErrorInvalidValue;
    if (((uintptr_t) more & 15u) != 0) return cudaErrorInvalidValue;
    if (n_cold == nullptr || ((uintptr_t) n_cold & 7u) != 0 || door_ctl == nullptr || ((uintptr_t) door_ctl & 7u) != 0) return cudaErrorInvalidValue;
    const bool quick = (how & 1) != 0;
    const int g = formhp_grid_blocks((uint32_t) n_rows * xep.hidden / 8u, FORMHP_TAIL_THREADS, quick ? 1 : unroll, blocks, FORMHP_TAIL_BLOCKS_MAX);
    if (quick)
        formhp_tailq_kernel<<<g, FORMHP_TAIL_THREADS, 0, stream>>>(xep, dep, (float4*) total, (uint2*) out, cpu_slots, topk, n_rows, layer, unroll, (formhp_u64*) seat_ctl, n_cold,
                                                                   (formhp_u64*) door_ctl, (formhp_u64*) grid_ctl + 8, (const uint4*) more, (uint32_t) how >> 8);
    else
        formhp_tail_kernel<<<g, FORMHP_TAIL_THREADS, 0, stream>>>(xep, dep, (float4*) total, (uint2*) out, cpu_slots, topk, n_rows, layer, unroll, (formhp_u64*) seat_ctl, n_cold,
                                                                  (formhp_u64*) door_ctl, (formhp_u64*) grid_ctl + 8, (const uint4*) more);
    return cudaGetLastError();
}
cudaError_t formhp_tail_launch(FormhpXchgEndpoint xep, FormhpDoorEndpoint dep, float* total, void* out, const int32_t* cpu_slots, int32_t topk,
                               int32_t n_rows, int32_t layer, int32_t unroll, unsigned long long* seat_ctl, const long long* n_cold,
                               unsigned long long* door_ctl, unsigned long long* grid_ctl, int32_t blocks, cudaStream_t stream)
{
    return formhp_tailx_launch(xep, dep, total, out, nullptr, 0, cpu_slots, topk, n_rows, layer, unroll, seat_ctl, n_cold, door_ctl, grid_ctl, blocks, stream);
}

// [0] FORMHP_GRID_CTL_WORDS [1] put threads [2] put unroll max [3] put blocks max [4] tail threads [5] tail unroll max [6] tail blocks max
int formhp_grid_abi(uint64_t* out, int n)
{
    const uint64_t v[7] = {FORMHP_GRID_CTL_WORDS, FORMHP_PUTGRID_THREADS, FORMHP_PUTGRID_UNROLL_MAX, FORMHP_PUTGRID_BLOCKS_MAX,
                           FORMHP_TAIL_THREADS, FORMHP_TAIL_UNROLL_MAX, FORMHP_TAIL_BLOCKS_MAX};
    if (n < 7) return -1;
    for (int i = 0; i < 7; ++i) out[i] = v[i];
    return 7;
}

cudaError_t formhp_xchg_launch_wait_add_skip(FormhpXchgEndpoint ep, float* total, int32_t n_rows, int32_t layer, int32_t unroll,
                                             unsigned long long* seat_ctl, cudaStream_t stream)
{
    cudaError_t e = check_xep(ep);
    if (e != cudaSuccess) return e;
    if (n_rows <= 0) return (cudaError_t) FORMHP_XC_N_ROWS;
    if (total == nullptr || seat_ctl == nullptr) return (cudaError_t) FORMHP_XC_ARG_NULL;
    if (((uintptr_t) total & 15u) != 0) return (cudaError_t) FORMHP_XC_TOTAL_ALIGN;
    if (unroll < 1 || unroll > FORMHP_XCHG_UNROLL_MAX) return (cudaError_t) FORMHP_XC_UNROLL;
    if (((uintptr_t) seat_ctl & 7u) != 0) return (cudaError_t) FORMHP_XC_CTL_ALIGN;
    formhp_xchg_wait_add_skip_kernel<<<1, FORMHP_XCHG_WAIT_THREADS, 0, stream>>>(ep, (float4*) total, n_rows, layer, unroll, (formhp_u64*) seat_ctl);
    return cudaGetLastError();
}

// S-E1 step 3 / s-e3 C.15: the LENT landing wait as its own one-block kernel -- the device test of the SAME device function the put kernels call (system-scope acquire spin
// on host-mapped words, the __device__ configuration global). Not a production launch.
__global__ void __launch_bounds__(FORMHP_XCHG_PUT_THREADS)
formhp_lent_wait_selftest_kernel(const int32_t* __restrict__ ids, uint32_t n_ids, const uint8_t* __restrict__ tier_row, uint32_t n_experts, int32_t layer)
{
    formhp_lent_wait(ids, n_ids, tier_row, n_experts, layer);
}

cudaError_t formhp_xchg_launch_lent_wait_selftest(const int32_t* ids, uint32_t n_ids, const uint8_t* tier_row, uint32_t n_experts, int32_t layer, int32_t threads,
                                                  cudaStream_t stream)
{
    if (ids == nullptr || tier_row == nullptr) return (cudaError_t) FORMHP_XC_ARG_NULL;
    if (threads < 1 || threads > FORMHP_XCHG_PUT_THREADS) return cudaErrorInvalidValue;
    formhp_lent_wait_selftest_kernel<<<1, threads, 0, stream>>>(ids, n_ids, tier_row, n_experts, layer);
    return cudaGetLastError();
}

cudaError_t formhp_xchg_launch_count_selftest(const int32_t* ids, uint32_t n_ids, const uint8_t* tier_row, uint32_t n_experts, uint32_t* out,
                                              int32_t threads, cudaStream_t stream)
{
    if (ids == nullptr || tier_row == nullptr || out == nullptr) return (cudaError_t) FORMHP_XC_ARG_NULL;
    if (threads < 1 || threads > FORMHP_XCHG_PUT_THREADS) return cudaErrorInvalidValue;
    formhp_xchg_count_selftest_kernel<<<1, threads, 0, stream>>>(ids, n_ids, tier_row, n_experts, out);
    return cudaGetLastError();
}

int formhp_xchg_seat_ctl_words(void) { return FORMHP_XCHG_SEAT_CTL_WORDS; }

// ---------------------------------------------------------------------------------------------------------------
// formhp-v100-1106: the N-partner launchers -- the legacy launchers' contract and arguments with FormhpXchgEndpointN (count: + n_peers), the
// kernel instance picked by ep.n_peers. Same contract codes (FORMHP_XC_*, + N_PEERS); the Python wrapper (formhp_graph_ops.NPeerLib) gives
// them the legacy names, so the window code is the same for every partner count.
// ---------------------------------------------------------------------------------------------------------------
static cudaError_t check_xepn(const FormhpXchgEndpointN& ep)
{
    const uint32_t n = ep.n_peers;
    if (n < (uint32_t) FORMHP_XCHGN_NP_MIN || n > (uint32_t) FORMHP_XCHG_MAX_PEERS) return (cudaError_t) FORMHP_XC_N_PEERS;
    if (ep.host_win == nullptr || ep.d_state == nullptr) return (cudaError_t) FORMHP_XC_NULL_PTR;
    for (uint32_t s = 0; s < n; ++s)
        if (ep.peer_win[s] == nullptr) return (cudaError_t) FORMHP_XC_NULL_PTR;
    if (ep.layers_per_round == 0 || ep.max_uses_per_window == 0) return (cudaError_t) FORMHP_XC_ZERO_COUNTER;
    if (ep.hidden % 8u != 0 || ep.topk == 0) return (cudaError_t) FORMHP_XC_GEOMETRY;
    if ((ep.peer_req_slot_off & 15u) != 0) return (cudaError_t) FORMHP_XC_SLOT_OFF_ALIGN;
    for (uint32_t s = 0; s < n; ++s)
        if ((ep.host_part_slot_off[s] & 15u) != 0) return (cudaError_t) FORMHP_XC_SLOT_OFF_ALIGN;
    if (((uintptr_t) ep.host_win & 15u) != 0) return (cudaError_t) FORMHP_XC_WINDOW_ALIGN;
    for (uint32_t s = 0; s < n; ++s)
        if (((uintptr_t) ep.peer_win[s] & 15u) != 0) return (cudaError_t) FORMHP_XC_WINDOW_ALIGN;
    if ((ep.peer_req_flag_off & 3u) != 0 || (ep.peer_consumed_flag_off & 3u) != 0) return (cudaError_t) FORMHP_XC_FLAG_OFF_ALIGN;
    for (uint32_t s = 0; s < n; ++s)
        if ((ep.host_part_flag_off[s] & 3u) != 0) return (cudaError_t) FORMHP_XC_FLAG_OFF_ALIGN;
    if (ep.part_bytes != 2u && ep.part_bytes != 4u) return (cudaError_t) FORMHP_XC_PART_BYTES;
    return cudaSuccess;
}

// the kernel instance of ep.n_peers (checked by check_xepn before): CALL sees the compile-time seat count NP
#define FORMHP_XCHGN_DISPATCH(n, ...)                                                                                                      \
    switch ((int) (n)) {                                                                                                                   \
    case 3: { constexpr int NP = 3; __VA_ARGS__; } break;                                                                                         \
    case 4: { constexpr int NP = 4; __VA_ARGS__; } break;                                                                                         \
    case 5: { constexpr int NP = 5; __VA_ARGS__; } break;                                                                                         \
    case 6: { constexpr int NP = 6; __VA_ARGS__; } break;                                                                                         \
    default: return (cudaError_t) FORMHP_XC_N_PEERS;                                                                                       \
    }
static_assert(FORMHP_XCHGN_NP_MIN == 3 && FORMHP_XCHG_MAX_PEERS == 6, "FORMHP_XCHGN_DISPATCH lists the instances 3..6");

cudaError_t formhp_xchgn_launch_put(FormhpXchgEndpointN ep, const void* h, const int32_t* ids, const float* w, int32_t n_rows, int32_t layer,
                                    cudaStream_t stream)
{
    cudaError_t e = check_xepn(ep);
    if (e != cudaSuccess) return e;
    if (n_rows <= 0) return (cudaError_t) FORMHP_XC_N_ROWS;
    if (h == nullptr || ids == nullptr || w == nullptr) return (cudaError_t) FORMHP_XC_ARG_NULL;
    if (((uintptr_t) h & 15u) != 0) return (cudaError_t) FORMHP_XC_H_ALIGN;
    FORMHP_XCHGN_DISPATCH(ep.n_peers, formhp_xchgn_put_kernel<NP><<<1, FORMHP_XCHG_PUT_THREADS, 0, stream>>>(ep, (const uint4*) h, ids, w, n_rows, layer));
    return cudaGetLastError();
}

cudaError_t formhp_xchgn_launch_wait_add(FormhpXchgEndpointN ep, float* total, int32_t n_rows, int32_t layer, int32_t unroll, cudaStream_t stream)
{
    cudaError_t e = check_xepn(ep);
    if (e != cudaSuccess) return e;
    if (n_rows <= 0) return (cudaError_t) FORMHP_XC_N_ROWS;
    if (total == nullptr) return (cudaError_t) FORMHP_XC_ARG_NULL;
    if (((uintptr_t) total & 15u) != 0) return (cudaError_t) FORMHP_XC_TOTAL_ALIGN;
    if (unroll < 1 || unroll > FORMHP_XCHG_UNROLL_MAX) return (cudaError_t) FORMHP_XC_UNROLL;
    FORMHP_XCHGN_DISPATCH(ep.n_peers, formhp_xchgn_wait_add_kernel<NP><<<1, FORMHP_XCHG_WAIT_THREADS, 0, stream>>>(ep, (float4*) total, n_rows, layer, unroll));
    return cudaGetLastError();
}

cudaError_t formhp_xchgn_launch_put_skip(FormhpXchgEndpointN ep, const void* h, const int32_t* ids, const float* w, int32_t n_rows, int32_t layer,
                                         const uint8_t* tier_row, uint32_t n_experts, unsigned long long* seat_ctl, cudaStream_t stream)
{
    cudaError_t e = check_xepn(ep);
    if (e != cudaSuccess) return e;
    if (n_rows <= 0) return (cudaError_t) FORMHP_XC_N_ROWS;
    if (h == nullptr || ids == nullptr || w == nullptr || tier_row == nullptr || seat_ctl == nullptr || n_experts == 0u)
        return (cudaError_t) FORMHP_XC_ARG_NULL;
    if (((uintptr_t) h & 15u) != 0) return (cudaError_t) FORMHP_XC_H_ALIGN;
    if (((uintptr_t) seat_ctl & 7u) != 0) return (cudaError_t) FORMHP_XC_CTL_ALIGN;
    FORMHP_XCHGN_DISPATCH(ep.n_peers, formhp_xchgn_put_skip_kernel<NP><<<1, FORMHP_XCHG_PUT_THREADS, 0, stream>>>(
                                          ep, (const uint4*) h, ids, w, n_rows, layer, tier_row, n_experts, (formhp_u64*) seat_ctl));
    return cudaGetLastError();
}

cudaError_t formhp_putdoorn_launch_skip(FormhpXchgEndpointN xep, FormhpDoorEndpoint dep, const void* h, const int32_t* ids, const float* w,
                                        int32_t n_rows, int32_t layer, const uint8_t* tier_row, uint32_t n_experts, unsigned long long* seat_ctl,
                                        const int32_t* door_ids, const float* door_w, unsigned long long* door_ctl, cudaStream_t stream)
{
    cudaError_t e = check_xepn(xep);
    if (e != cudaSuccess) return e;
    if (n_rows <= 0) return (cudaError_t) FORMHP_XC_N_ROWS;
    if (h == nullptr || ids == nullptr || w == nullptr || tier_row == nullptr || seat_ctl == nullptr || n_experts == 0u)
        return (cudaError_t) FORMHP_XC_ARG_NULL;
    if (((uintptr_t) h & 15u) != 0) return (cudaError_t) FORMHP_XC_H_ALIGN;
    if (((uintptr_t) seat_ctl & 7u) != 0) return (cudaError_t) FORMHP_XC_CTL_ALIGN;
    e = check_dep(dep);
    if (e != cudaSuccess) return e;
    if ((uint32_t) n_rows > dep.geom.max_rows) return cudaErrorInvalidValue;
    if (door_ids == nullptr || door_w == nullptr || door_ctl == nullptr || ((uintptr_t) door_ctl & 7u) != 0) return cudaErrorInvalidValue;
    FORMHP_XCHGN_DISPATCH(xep.n_peers, formhp_putdoorn_skip_kernel<NP><<<2, FORMHP_PUTDOOR_THREADS, 0, stream>>>(
                                           xep, dep, (const uint4*) h, ids, w, n_rows, layer, tier_row, n_experts, (formhp_u64*) seat_ctl, door_ids,
                                           door_w, (formhp_u64*) door_ctl));
    return cudaGetLastError();
}

cudaError_t formhp_putgridn_launch(FormhpXchgEndpointN xep, FormhpDoorEndpoint dep, const void* h, const int32_t* ids, const float* w, int32_t n_rows,
                                   int32_t layer, const uint8_t* tier_row, uint32_t n_experts, unsigned long long* seat_ctl, const int32_t* door_ids,
                                   const float* door_w, unsigned long long* door_ctl, unsigned long long* grid_ctl, int32_t blocks, int32_t unroll,
                                   int32_t door_keep, cudaStream_t stream)
{
    cudaError_t e = check_xepn(xep);
    if (e != cudaSuccess) return e;
    if (n_rows <= 0) return (cudaError_t) FORMHP_XC_N_ROWS;
    if (h == nullptr || ids == nullptr || w == nullptr || tier_row == nullptr || seat_ctl == nullptr || n_experts == 0u || grid_ctl == nullptr)
        return (cudaError_t) FORMHP_XC_ARG_NULL;
    if (((uintptr_t) h & 15u) != 0) return (cudaError_t) FORMHP_XC_H_ALIGN;
    if (((uintptr_t) seat_ctl & 7u) != 0 || ((uintptr_t) grid_ctl & 7u) != 0) return (cudaError_t) FORMHP_XC_CTL_ALIGN;
    if (unroll < 1 || unroll > FORMHP_PUTGRID_UNROLL_MAX) return (cudaError_t) FORMHP_XC_UNROLL;
    e = check_dep(dep);
    if (e != cudaSuccess) return e;
    if ((uint32_t) n_rows > dep.geom.max_rows || n_rows > FORMHP_DOOR_ROWS_MAX || dep.geom.hidden != xep.hidden) return cudaErrorInvalidValue;
    if (door_ids == nullptr || door_w == nullptr || door_ctl == nullptr || ((uintptr_t) door_ctl & 7u) != 0) return cudaErrorInvalidValue;
    const int g = formhp_grid_blocks((uint32_t) n_rows * xep.hidden / 8u, FORMHP_PUTGRID_THREADS, unroll, blocks, FORMHP_PUTGRID_BLOCKS_MAX);
    FORMHP_XCHGN_DISPATCH(xep.n_peers, formhp_putgridn_kernel<NP><<<g, FORMHP_PUTGRID_THREADS, 0, stream>>>(
                                           xep, dep, (const uint4*) h, ids, w, n_rows, layer, tier_row, n_experts, (formhp_u64*) seat_ctl, door_ids,
                                           door_w, (formhp_u64*) door_ctl, (formhp_u64*) grid_ctl, unroll, door_keep));
    return cudaGetLastError();
}

cudaError_t formhp_tailnx_launch(FormhpXchgEndpointN xep, FormhpDoorEndpoint dep, float* total, void* out, const void* more, int32_t how, const int32_t* cpu_slots, int32_t topk,
                                 int32_t n_rows, int32_t layer, int32_t unroll, unsigned long long* seat_ctl, const long long* n_cold,
                                 unsigned long long* door_ctl, unsigned long long* grid_ctl, int32_t blocks, cudaStream_t stream)
{
    cudaError_t e = check_xepn(xep);
    if (e != cudaSuccess) return e;
    if (n_rows <= 0) return (cudaError_t) FORMHP_XC_N_ROWS;
    if (total == nullptr || seat_ctl == nullptr || grid_ctl == nullptr || cpu_slots == nullptr) return (cudaError_t) FORMHP_XC_ARG_NULL;
    if (((uintptr_t) total & 15u) != 0) return (cudaError_t) FORMHP_XC_TOTAL_ALIGN;
    if (unroll < 1 || unroll > FORMHP_TAIL_UNROLL_MAX) return (cudaError_t) FORMHP_XC_UNROLL;
    if (((uintptr_t) seat_ctl & 7u) != 0 || ((uintptr_t) grid_ctl & 7u) != 0) return (cudaError_t) FORMHP_XC_CTL_ALIGN;
    e = check_dep(dep);
    if (e != cudaSuccess) return e;
    if ((uint32_t) n_rows > dep.geom.max_rows || n_rows > FORMHP_DOOR_ROWS_MAX || dep.geom.hidden != xep.hidden) return cudaErrorInvalidValue;
    if (topk <= 0 || (uint32_t) topk != dep.geom.topk) return cudaErrorInvalidValue;
    if (out != nullptr && ((uintptr_t) out & 7u) != 0) return cudaErrorInvalidValue;
    if (((uintptr_t) more & 15u) != 0) return cudaErrorInvalidValue;
    if (n_cold == nullptr || ((uintptr_t) n_cold & 7u) != 0 || door_ctl == nullptr || ((uintptr_t) door_ctl & 7u) != 0) return cudaErrorInvalidValue;
    const bool quick = (how & 1) != 0;
    const int g = formhp_grid_blocks((uint32_t) n_rows * xep.hidden / 8u, FORMHP_TAIL_THREADS, quick ? 1 : unroll, blocks, FORMHP_TAIL_BLOCKS_MAX);
    if (quick) {
        FORMHP_XCHGN_DISPATCH(xep.n_peers, formhp_tailqn_kernel<NP><<<g, FORMHP_TAIL_THREADS, 0, stream>>>(
                                               xep, dep, (float4*) total, (uint2*) out, cpu_slots, topk, n_rows, layer, unroll, (formhp_u64*) seat_ctl,
                                               n_cold, (formhp_u64*) door_ctl, (formhp_u64*) grid_ctl + 8, (const uint4*) more, (uint32_t) how >> 8));
    } else {
        FORMHP_XCHGN_DISPATCH(xep.n_peers, formhp_tailn_kernel<NP><<<g, FORMHP_TAIL_THREADS, 0, stream>>>(
                                               xep, dep, (float4*) total, (uint2*) out, cpu_slots, topk, n_rows, layer, unroll, (formhp_u64*) seat_ctl,
                                               n_cold, (formhp_u64*) door_ctl, (formhp_u64*) grid_ctl + 8, (const uint4*) more));
    }
    return cudaGetLastError();
}
cudaError_t formhp_tailn_launch(FormhpXchgEndpointN xep, FormhpDoorEndpoint dep, float* total, void* out, const int32_t* cpu_slots, int32_t topk,
                                int32_t n_rows, int32_t layer, int32_t unroll, unsigned long long* seat_ctl, const long long* n_cold,
                                unsigned long long* door_ctl, unsigned long long* grid_ctl, int32_t blocks, cudaStream_t stream)
{
    return formhp_tailnx_launch(xep, dep, total, out, nullptr, 0, cpu_slots, topk, n_rows, layer, unroll, seat_ctl, n_cold, door_ctl, grid_ctl, blocks, stream);
}

cudaError_t formhp_xchgn_launch_wait_add_skip(FormhpXchgEndpointN ep, float* total, int32_t n_rows, int32_t layer, int32_t unroll,
                                              unsigned long long* seat_ctl, cudaStream_t stream)
{
    cudaError_t e = check_xepn(ep);
    if (e != cudaSuccess) return e;
    if (n_rows <= 0) return (cudaError_t) FORMHP_XC_N_ROWS;
    if (total == nullptr || seat_ctl == nullptr) return (cudaError_t) FORMHP_XC_ARG_NULL;
    if (((uintptr_t) total & 15u) != 0) return (cudaError_t) FORMHP_XC_TOTAL_ALIGN;
    if (unroll < 1 || unroll > FORMHP_XCHG_UNROLL_MAX) return (cudaError_t) FORMHP_XC_UNROLL;
    if (((uintptr_t) seat_ctl & 7u) != 0) return (cudaError_t) FORMHP_XC_CTL_ALIGN;
    FORMHP_XCHGN_DISPATCH(ep.n_peers, formhp_xchgn_wait_add_skip_kernel<NP><<<1, FORMHP_XCHG_WAIT_THREADS, 0, stream>>>(
                                          ep, (float4*) total, n_rows, layer, unroll, (formhp_u64*) seat_ctl));
    return cudaGetLastError();
}

cudaError_t formhp_xchgn_launch_count_selftest(const int32_t* ids, uint32_t n_ids, const uint8_t* tier_row, uint32_t n_experts, uint32_t* out,
                                               int32_t threads, int32_t n_peers, cudaStream_t stream)
{
    if (ids == nullptr || tier_row == nullptr || out == nullptr) return (cudaError_t) FORMHP_XC_ARG_NULL;
    if (threads < 1 || threads > FORMHP_XCHG_PUT_THREADS) return cudaErrorInvalidValue;
    FORMHP_XCHGN_DISPATCH(n_peers, formhp_xchgn_count_selftest_kernel<NP><<<1, threads, 0, stream>>>(ids, n_ids, tier_row, n_experts, out));
    return cudaGetLastError();
}

int formhp_xchgn_seat_ctl_words(void) { return FORMHP_XCHGN_SEAT_CTL_WORDS; }

// formhp-peerdev-1026: the peer launchers. Distinct contract codes 1021+ (formhp_peer_graph.PEER_CONTRACT_NAMES mirrors this table).
enum {
    FORMHP_PC_NULL_PTR = 1021,          // own_win, host_win or d_state is null
    FORMHP_PC_ZERO_COUNTER = 1022,      // layers_per_round or max_uses_per_window is 0
    FORMHP_PC_GEOMETRY = 1023,          // hidden % 8 != 0 or topk == 0
    FORMHP_PC_SLOT_OFF_ALIGN = 1024,    // req_slot_off or host_part_slot_off is not 16 B aligned
    FORMHP_PC_WINDOW_ALIGN = 1025,      // own_win or host_win is not 16 B aligned
    FORMHP_PC_FLAG_OFF_ALIGN = 1026,    // a flag offset is not 4 B aligned
    FORMHP_PC_MIRROR_ALIGN = 1027,      // abort_mirror is not 8 B aligned
    FORMHP_PC_PROBE_MASK = 1028,        // probe_mask + 1 is not a power of two
    FORMHP_PC_PART_BYTES = 1029,        // formhp-peerrtt-1026 (G): part_bytes is not 2 or 4, or src_bf16 is not 0 / 1
    FORMHP_PC_N_ROWS = 1030,            // n_rows <= 0
    FORMHP_PC_ARG_NULL = 1031,          // h_out / ids_out / w_out / partial is null
    FORMHP_PC_ARG_ALIGN = 1032,         // h_out or partial is not 16 B aligned
};

static cudaError_t check_pep(const FormhpPeerEndpoint& ep)
{
    if (ep.own_win == nullptr || ep.host_win == nullptr || ep.d_state == nullptr) return (cudaError_t) FORMHP_PC_NULL_PTR;
    if (ep.layers_per_round == 0 || ep.max_uses_per_window == 0) return (cudaError_t) FORMHP_PC_ZERO_COUNTER;
    if (ep.hidden % 8u != 0 || ep.topk == 0) return (cudaError_t) FORMHP_PC_GEOMETRY;
    if ((ep.req_slot_off & 15u) != 0 || (ep.host_part_slot_off & 15u) != 0) return (cudaError_t) FORMHP_PC_SLOT_OFF_ALIGN;
    if (((uintptr_t) ep.own_win & 15u) != 0 || ((uintptr_t) ep.host_win & 15u) != 0) return (cudaError_t) FORMHP_PC_WINDOW_ALIGN;
    if ((ep.req_flag_off & 3u) != 0 || (ep.host_consumed_flag_off & 3u) != 0 || (ep.host_part_flag_off & 3u) != 0)
        return (cudaError_t) FORMHP_PC_FLAG_OFF_ALIGN;
    if (((uintptr_t) ep.abort_mirror & 7u) != 0) return (cudaError_t) FORMHP_PC_MIRROR_ALIGN;
    if ((ep.probe_mask & (ep.probe_mask + 1u)) != 0) return (cudaError_t) FORMHP_PC_PROBE_MASK;
    if ((ep.part_bytes != 2u && ep.part_bytes != 4u) || ep.src_bf16 > 1u) return (cudaError_t) FORMHP_PC_PART_BYTES;
    return cudaSuccess;
}

// formhp-spinwait-1110 (E2') + formhp-ctxcas-1111 B1: the memop switch of THIS process. Off until formhp_xchg_peerwait_memop_enable says otherwise. BOTH card families run it through the shared
// python module (formhp_peer_memop.peerwait_memop_setup): the 3080's runtime (formhp_peer_graph) declares ctx_path "vmm", the V100 peer declares what FLLIPER_FORMHP_MEMOP_CTX_V100_PATH names
// (alloc by default); while the V100's value is "undecided" its setup stays on the spin loop with the named line and never calls the switch.
static int peerwait_ctx_setup(int dev);                            // below: the CAS context 2 + stream + host slots + PTX module, created by the switch
static int peerwait_win_map(int dev, const void* own_win, int* detail);  // below: the flag window into context 2 the way the CALLER declared (formhp-ctxcas-1111 U2/B1); detail = the driver rc behind code 10
static void peerwait_ctx_down(int dev);                            // below: closes a half-built / refused ctx 2 (so a refused switch holds NO second context's VRAM)
static void peerwait_ctx2_measure(int dev);                        // below: the AFTER half of the ctx-2 MiB measurement, run by the switch once the warm-up CAS answered (B2)
extern "C" int formhp_xchg_peerwait_ctx_map(int cuda_device, const void* own_win, int* detail);  // the exported twin of peerwait_win_map for a caller outside this file (G0 probe); detail = rc behind code 10
extern "C" int formhp_xchg_peerwait_cas(int cuda_device, void* addr, uint32_t expect, uint32_t desired, uint32_t* old_out, int timeout_ms);
typedef int (*FormhpWaitValue32Fn)(void* stream, unsigned long long addr, unsigned int value, unsigned int flags);
typedef int (*FormhpDevAttrFn)(int* v, int attr, int dev);
typedef int (*FormhpCuDeviceGetFn)(int* dev, int ordinal);
static int g_peerwait_memop_on = 0;
static int g_peerwait_memop_scope = 0;  // 0 = the node in front of every wait (in-round + pre-armed), 1 = only in front of the pre-armed idle wait (the between-rounds burn)
static int g_peerwait_memop_gate = 1;  // 0 = no node is queued (the eager dry warm-ups / self-tests: nothing will ever write the flag they would wait for)
static int g_peerwait_arm_solo = 0;    // nemochonk-1219 (m1x): 1 = the arm waits launched from now on stand ALONE in their graph (the C++ round loop's arm graph); read by the arm launcher, baked into the kernel's parameters at capture
static unsigned long long g_peerwait_memop_nodes = 0ull;
static int g_peerwait_memop_err = 0;
static int g_peerwait_ctx2_mib[16] = {0};  // formhp-ctxcas-1111 U4/B2: the MEASURED cost of the CAS's second context PER CARD (same bound as kCasDev): free-MiB delta from before cuCtxCreate to AFTER the successful warm-up CAS, both read under the card's PRIMARY context -- module/JIT/stream count in. Negative = cuMemGetInfo failed (-rc), named on the line, never a silent 0.
static int g_peerwait_ctx2_map[16] = {0};  // how the window of each card reached ctx 2: 1 = vmm (retain + re-map), 2 = direct (alloc path); named on the line as map=vmm / map=direct
static int g_peerwait_ctx2_dev = -1;       // the card the switch last armed (whose number state[3] answers with)
static int g_peerwait_ctx_path = 0;        // formhp-ctxcas-1111 B1: HOW the window reaches ctx 2, set per process by formhp_xchg_peerwait_ctx_path: 0 = not set (the switch refuses, code 10 "ctx path not set"), 1 = vmm (retain + re-map), 2 = alloc (same-process UVA pointer as it is)
static FormhpWaitValue32Fn g_peerwait_wait32 = nullptr;

// B1: switch the DEVICE-side drain off only when that is safe -- nothing queued yet (no captured graph still needs the drain) and no capture running.
// Called by the switch at setup and by a poison / a driver refusal afterwards. Once graphs hold nodes the word must STAY 1: their kernels' drain lets parked
// nodes go, and cudaMemcpyToSymbol behind a queue that is itself wedged (the poison's own reason) could hang the caller -- the host-side flags
// (g_peerwait_memop_on = 0, the named state) stop every NEW node without any blocking CUDA work. Callers set those flags themselves around this helper.
static void peerwait_drain_off_if_safe(int cuda_device)
{
    if (g_peerwait_memop_nodes != 0ull) return;
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(nullptr, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) return;
    (void) cudaGetLastError();  // clear any error the capture check left behind BEFORE the memcpyToSymbol (the check queries the LEGACY stream; a capture running on another stream is invisible to it, so the guard must not trust it alone -- the error drain keeps a later CUDA call from inheriting a stale error)
    int prevd = 0;
    (void) cudaGetDevice(&prevd);
    (void) cudaSetDevice(cuda_device);
    const uint32_t zero = 0u;
    (void) cudaMemcpyToSymbol(g_formhp_peerwait_on, &zero, sizeof(zero));
    (void) cudaSetDevice(prevd);
}

// formhp-ctxcas-1111 U4/B2: the switch's SUCCESS line carries the measured price of the CAS's second context (" ctx2=NNN MiB") AND the way the window was mapped
// (" map=vmm" / " map=direct") so the Hauptverteiler can book it. Plain append onto the already-written `why` text; a too-small buffer just keeps what is there.
// A negative stored number is a FAILED cuMemGetInfo: the line says ctx2=read-failed(-rc), never a silent 0.
static void peerwait_append_num(char* why, int why_n, int& i, int v)
{
    if (v < 0) { if (i < why_n - 2) why[i++] = '-'; v = -v; }
    char dig[12];
    int dn = 0;
    if (v == 0) dig[dn++] = '0';
    while (v > 0 && dn < 11) { dig[dn++] = (char) ('0' + v % 10); v /= 10; }
    while (dn > 0 && i < why_n - 1) why[i++] = dig[--dn];
}

static void peerwait_ctx2_note(char* why, int why_n, int dev)
{
    if (why == nullptr || why_n < 24) return;
    int i = 0;
    while (i < why_n - 1 && why[i] != 0) ++i;
    const int v = (dev >= 0 && dev < 16) ? g_peerwait_ctx2_mib[dev] : 0;
    const char* pre = v < 0 ? " ctx2=read-failed(" : " ctx2=";
    for (int k = 0; pre[k] != 0 && i < why_n - 10; ++k) why[i++] = pre[k];
    peerwait_append_num(why, why_n, i, v);
    const char* suf = v < 0 ? ")" : " MiB";
    for (int k = 0; suf[k] != 0 && i < why_n - 14; ++k) why[i++] = suf[k];
    if (dev >= 0 && dev < 16) {   // which mapping way the window actually took (B1): named on the same line
        const int mode = g_peerwait_ctx2_map[dev];
        const char* mp = mode == 2 ? " map=direct" : (mode == 1 ? " map=vmm" : "");
        for (int k = 0; mp[k] != 0 && i < why_n - 1; ++k) why[i++] = mp[k];
    }
    why[i] = 0;
}

// small formatter for the refusal texts: "<fixed> rc=<n>" -- the driver's own answer is part of the named reason (B1: code 10 must say WHY the retain failed)
static void peerwait_say_rc(char* why, int why_n, const char* fixed, int rc)
{
    if (why == nullptr || why_n <= 0) return;
    int i = 0;
    for (; fixed[i] != 0 && i < why_n - 12; ++i) why[i] = fixed[i];
    const char* mid = " rc=";
    for (int k = 0; mid[k] != 0 && i < why_n - 2; ++k) why[i++] = mid[k];
    peerwait_append_num(why, why_n, i, rc);
    why[i] = 0;
}

// formhp-ctxcas-1111 B1: the expected mapping way of THIS process, set right after the library is loaded and BEFORE the switch runs -- the caller declares it,
// the C side never guesses: the 3080's runtime sets 1 (vmm), the V100 peer sets what FLLIPER_FORMHP_MEMOP_CTX_V100_PATH names (alloc default -> 2).
// 0 = never set: peerwait_win_map then refuses with code 10 "ctx path not set" instead of deciding on its own. Returns the previous value.
extern "C" int formhp_xchg_peerwait_ctx_path(int path)
{
    const int prev = g_peerwait_ctx_path;
    g_peerwait_ctx_path = (path == 2) ? 2 : ((path == 1) ? 1 : 0);
    return prev;
}

// 0 = on; else a reason code: 1 M is 0, 2 L is odd, 3 L is 0, 5 no libcuda / no cuStreamWaitValue32, 6 the device cannot do the NOR memop
// (CU_DEVICE_ATTRIBUTE_CAN_USE_STREAM_WAIT_VALUE_NOR = 123) or the attribute cannot be read, 7 the geometry check of the first layer failed,
// 8 the window is not the card's own VRAM. formhp-ctxcas-1111 U4/B1 (the CAS's own context replaces the old primary-context stream; the CALLER declares the mapping way):
// 9 the CAS context's host slot / stream could not be created, 10 the ctx path is not set ("ctx path not set") or the vmm way refused the window (the text carries the driver rc),
// 11 cuCtxCreate for the second context failed, 12 the CAS PTX module could not be loaded, 13 the window could not be mapped into ctx 2 (or the table is full),
// 14 the warm-up CAS in ctx 2 did not answer, 16 the window IS VMM-backed but path alloc was requested ("window is VMM-backed but path alloc was requested"),
// 17 the ctx-2 view and a primary-context read of the same word disagree ("ctx-2 view of the window differs from the primary-context read");
// the CAS itself answers: -3 address outside the table, -4 ctx 2 not ready / push refused, 2 invalid argument, driver refusals OFFSET by 1000 (text names rc-1000).
// `why` (may be null) gets a short named text for the FORMHP-PEERWAIT MEMOP line.
// `own_win` = the peer's window base (the request flag lives at req_flag_off inside it): the memop is ON only when that memory is the CARD'S OWN VRAM
// (cuPointerGetAttribute MEMORY_TYPE = DEVICE). A flag in host RAM would be polled by the GPU over PCIe, which saves no power and adds PCIe traffic.
int formhp_xchg_peerwait_memop_enable(int cuda_device, const void* own_win, uint32_t counter_base, uint64_t layers_per_round,
                                      uint64_t max_uses_per_window, int on, char* why, int why_n)
{
    auto say = [&](const char* t) {
        if (why != nullptr && why_n > 0) {
            int i = 0;
            for (; t[i] != 0 && i < why_n - 1; ++i) why[i] = t[i];
            why[i] = 0;
        }
    };
    g_peerwait_memop_on = 0;     // host-side flag first: it stops every NEW node on its own (B1)
    peerwait_drain_off_if_safe(cuda_device);   // the device word only while nothing is queued and no capture runs (setup; a later poison must not reach into captured graphs)
    if (!on) {
        say("switched off (FLLIPER_FORMHP_PEERWAIT_MEMOP=0)");
        return 0x100;
    }
    uint32_t v = 0, m = 0;
    const int rc = formhp_peerwait_memop_bit(counter_base, layers_per_round, max_uses_per_window, 0, &v, &m);
    if (rc == 1) { say("max_uses_per_window has no usable flip bit"); return rc; }
    if (rc == 2) { say("layers_per_round is odd: the round would decide the parity bit"); return rc; }
    if (rc != 0) { say("layer geometry refused"); return 7; }
    void* h = dlopen("libcuda.so.1", RTLD_NOW | RTLD_NOLOAD);
    if (!h) h = dlopen("libcuda.so.1", RTLD_NOW);
    FormhpWaitValue32Fn f = nullptr;
    FormhpDevAttrFn attr = nullptr;
    FormhpCuDeviceGetFn devget = nullptr;
    if (h) {
        f = (FormhpWaitValue32Fn) dlsym(h, "cuStreamWaitValue32_v2");
        if (!f) f = (FormhpWaitValue32Fn) dlsym(h, "cuStreamWaitValue32");
        attr = (FormhpDevAttrFn) dlsym(h, "cuDeviceGetAttribute");
        devget = (FormhpCuDeviceGetFn) dlsym(h, "cuDeviceGet");
    }
    if (f == nullptr || attr == nullptr || devget == nullptr) { say("libcuda has no cuStreamWaitValue32 / cuDeviceGetAttribute"); return 5; }
    int cu = -1, nor = 0;
    if (devget(&cu, cuda_device) != 0 || attr(&nor, 123 /* CAN_USE_STREAM_WAIT_VALUE_NOR */, cu) != 0) { say("device attribute CAN_USE_STREAM_WAIT_VALUE_NOR unreadable"); return 6; }
    if (nor == 0) { say("CAN_USE_STREAM_WAIT_VALUE_NOR = 0 on this device"); return 6; }
    if (own_win != nullptr) {
        typedef int (*PtrAttrFn)(void* data, int attribute, unsigned long long dptr);
        PtrAttrFn pa = (PtrAttrFn) dlsym(h, "cuPointerGetAttribute");
        unsigned int mtype = 0;
        if (pa == nullptr || pa(&mtype, 2 /* CU_POINTER_ATTRIBUTE_MEMORY_TYPE */, (unsigned long long) (uintptr_t) own_win) != 0) {
            say("loc=unknown: the memory type of the request window is unreadable");
            return 8;
        }
        if (mtype != 2u /* CU_MEMORYTYPE_DEVICE */) {
            say("loc=host: the request flag is in host memory, the GPU would poll it over PCIe (no power saved)");
            return 8;
        }
    }
    {   // formhp-ctxcas-1111 (G0 finding on 3080 + V100): the CAS runs on an OWN context (ctx 2), NOT on a primary-context stream -- such a stream shares its hardware
        // queue (CUDA_DEVICE_MAX_CONNECTIONS) with parked cuStreamWaitValue32 nodes and then never answers. Named codes 9 / 11 / 12 for the context itself, 10 / 13 / 16 for the window.
        int detail = 0;
        const int cr = peerwait_ctx_setup(cuda_device);
        if (cr == 9) { say("host slot / stream of the CAS context could not be created"); return cr; }
        if (cr == 11) { say("ctx-create failed for the CAS context"); return cr; }
        if (cr == 12) { say("module load failed for the CAS PTX"); return cr; }
        if (cr != 0) { say("CAS context setup refused"); return cr; }
        const int mr = peerwait_win_map(cuda_device, own_win, &detail);
        if (mr == 10) { peerwait_ctx_down(cuda_device); if (detail == 0) say("ctx path not set"); else peerwait_say_rc(why, why_n, "window is not VMM-backed: memop-ctx needs cuMemCreate memory", detail); return mr; }
        if (mr == 13) { peerwait_ctx_down(cuda_device); say("map/access of the window in ctx 2 failed"); return mr; }
        if (mr == 16) { peerwait_ctx_down(cuda_device); say("window is VMM-backed but path alloc was requested"); return mr; }
        if (mr != 0) { peerwait_ctx_down(cuda_device); say("window mapping refused"); return mr; }   // B1: every refusal after ctx 2 exists closes it -- a refused switch holds no second context's VRAM
    }
    {   // warm the CAS module BEFORE the drain is armed (CUDA_MODULE_LOADING=LAZY loads the PTX with this first launch, NOT inside the first release behind a parked queue): CAS(0, 0) never changes a word.
        // The warm-up needs no drain word (nodes only enter captures, which start after the switch), so a failure here leaves the device word exactly as peerwait_drain_off_if_safe set it at the top (B3).
        uint32_t old = 0;
        const int wr = formhp_xchg_peerwait_cas(cuda_device, const_cast<void*>(own_win), 0u, 0u, &old, 5000);
        if (wr != 0) { peerwait_ctx_down(cuda_device); say("the compare-and-swap kernel could not be warmed up in ctx 2"); return 14; }
        {   // N5: the ctx-2 view must be the SAME memory the primary context sees -- CAS(0, 0) changed nothing, so a plain primary-context read must return the word the CAS found.
            int prevd5 = 0;
            (void) cudaGetDevice(&prevd5);
            (void) cudaSetDevice(cuda_device);
            uint32_t seen = 0;
            const cudaError_t er = cudaMemcpy(&seen, own_win, sizeof(seen), cudaMemcpyDeviceToHost);
            (void) cudaSetDevice(prevd5);
            if (er != cudaSuccess || seen != old) { peerwait_ctx_down(cuda_device); say("ctx-2 view of the window differs from the primary-context read"); return 17; }
        }
    }
    peerwait_ctx2_measure(cuda_device);   // B2: free-delta NOW (after module + JIT + stream + warm-up all paid), under the card's primary context -- that is the number the Hauptverteiler must book
    {   // the device-side drain of the wait kernels is armed with the switch (and only then)
        int prevd = 0;
        (void) cudaGetDevice(&prevd);
        (void) cudaSetDevice(cuda_device);
        const uint32_t one = 1u;
        const cudaError_t ed = cudaMemcpyToSymbol(g_formhp_peerwait_on, &one, sizeof(one));
        (void) cudaSetDevice(prevd);
        if (ed != cudaSuccess) { peerwait_ctx_down(cuda_device); say("the device-side drain switch could not be set"); return 9; }
    }
    g_peerwait_wait32 = f;
    g_peerwait_memop_nodes = 0ull;
    g_peerwait_memop_err = 0;
    g_peerwait_memop_on = 1;
    g_peerwait_ctx2_dev = cuda_device;    // state[*] answers with this card's numbers
    say("loc=vram CAN_USE_STREAM_WAIT_VALUE_NOR = 1, L even: the parity bit of the request flag (own VRAM) is waited by a stream memop in front of the wait kernel");
    peerwait_ctx2_note(why, why_n, cuda_device);  // + " ctx2=NNN MiB map=vmm|direct" -- price and mapping way of the second context on this card (U4/B1/B2)
    return 0;
}

// The gate: 0 = no node is queued from now on (returns the previous value). The eager dry warm-ups and the boot self-tests run under it -- a node in front
// of work the HOST waits for synchronously would wait for a request that nobody sends (formb 7xc5b2: the lean self-test's int(ids.max())).
// Scope switch (bisect): 0 = all waits, 1 = only the pre-armed idle wait. Returns the previous value.
int formhp_xchg_peerwait_memop_scope(int scope)
{
    const int prev = g_peerwait_memop_scope;
    g_peerwait_memop_scope = scope == 1 ? 1 : 0;
    return prev;
}

// nemochonk-1219 (m1x): the SOLO switch of the arm launcher (a setter like the gate and the scope; returns the previous value). 1 while a caller launches / captures an arm
// wait that is its graph's only wait (formhp_peer_memop.memop_arm_solo around PeerArmProgram.run): the kernel then never lowers a standing request -- its successor is the
// next graph launch's layer-0 node, which waits for that request's own parity. 0 (the default) = an arm wait with the round's later layers behind it in the same graph
// (the Python round driver's full-graph pre-arm, the V100 peers' hot graph): rule A1 as before.
int formhp_xchg_peerwait_arm_solo(int on)
{
    const int prev = g_peerwait_arm_solo;
    g_peerwait_arm_solo = on ? 1 : 0;
    return prev;
}

// formhp-spinwait-1110 (7xc5c4 fix 2 + review), formhp-ctxcas-1111 U1-U4: EVERY write the HOST's release makes into a peer's request flag is a COMPARE-AND-SWAP ON THE DEVICE, launched
// on the card's OWN SECOND CONTEXT (cuCtxCreate on the same device). The G0 runs (3080 + V100) showed why: a stream of the PRIMARY context shares its hardware queue
// (CUDA_DEVICE_MAX_CONNECTIONS = 8) with parked cuStreamWaitValue32 nodes and then never answers inside the deadline; ctx 2 gets its own queue for free. Everything lives in ctx 2:
// a NON_BLOCKING highest-priority stream, the result slots from cuMemHostAlloc PORTABLE (ctx 2 sees them; cudaMallocHost was the old primary-context twin), and the one-thread CAS
// kernel as PTX text (driver JIT via cuModuleLoadData -- CUDA_MODULE_LOADING=LAZY makes the switch's warm-up CAS do the actual code load). The peer's window is re-mapped into ctx 2
// from its PRIMARY-context address (peerwait_win_map: cuMemRetainAllocationHandle + cuMemGetAddressRange + cuMemAddressReserve / cuMemMap / cuMemSetAccess, one table entry per window).
// The CAS call translates addr -> va2 + (addr - primary_base), launches bracketed by cuCtxPushCurrent / cuCtxPopCurrent and waits BOUNDED + event driven (cuLaunchHostFunc signals
// a condition variable; no cudaStreamSynchronize, no lock held while waiting). Deadline exceeded -> -1, the device is poisoned (-2 afterwards); an address outside the table returns 1 --
// NO fallback onto the old primary-context stream (that shared-queue path WAS the defect; it is removed, not kept as a second choice).
// Returns 0 with *old_out = the word found (== expect: the swap happened); the CAS code table (N4): -1 deadline, -2 poisoned, -3 address outside the table, -4 ctx 2 not ready / push refused,
// 2 invalid argument, 1000 + driver rc for every driver refusal (cas_io names rc-1000). There is NO fallback onto the old primary-context stream (removed, not a second choice).

namespace {
constexpr int kCasDev = 16, kCasSlots = 8, kCasWins = 4;

// the one-thread CAS kernel as PTX (template: ctxcost_g0_1111.py; sm_70 is enough -- the driver JITs it for every card)
const char kCasPtx[] = ".version 7.0\n"
                       ".target sm_70\n"
                       ".address_size 64\n"
                       ".visible .entry cas1(.param .u64 p, .param .u32 e, .param .u32 n, .param .u64 o)\n"
                       "{\n"
                       "  .reg .u64 %a, %o; .reg .u32 %e, %n, %old;\n"
                       "  ld.param.u64 %a, [p]; ld.param.u32 %e, [e]; ld.param.u32 %n, [n]; ld.param.u64 %o, [o];\n"
                       "  atom.global.sys.cas.b32 %old, [%a], %e, %n;\n"
                       "  st.volatile.global.u32 [%o], %old;\n"
                       "  ret;\n"
                       "}\n";

struct CasWin {  // one mapped peer window: the PRIMARY-context range -> the ctx-2 range of the same physical granules
    uintptr_t primary_base = 0;
    size_t size = 0;
    uintptr_t va2 = 0;
};

struct CasDev {
    void* ctx2 = nullptr;         // CUcontext: this card's OWN CAS context (its queue cannot share with the parked memops of the primary context)
    void* mod = nullptr;          // CUmodule: the CAS PTX inside ctx 2
    void* fn = nullptr;           // CUfunction cas1
    void* st2 = nullptr;          // CUstream: NON_BLOCKING, highest priority where the driver gives one
    uint32_t* res = nullptr;      // the kCasSlots result words, cuMemHostAlloc PORTABLE
    uintptr_t res_dev = 0;        // the same slots as ctx 2 sees them (cuMemHostGetDevicePointer)
    size_t free0 = 0;             // B2: the PRIMARY-context free bytes BEFORE cuCtxCreate (ctx2_measure pairs them with the AFTER-read)
    int mib_rc = 0;               // the rc of that first read (0 = it worked; nonzero is named on the line, never folded into a silent 0)
    CasWin win[kCasWins];
    std::atomic<unsigned> next{0};
    std::atomic<int> poisoned{0};
};
CasDev g_cas[kCasDev];

struct CasWait {
    std::mutex m;
    std::condition_variable cv;
    bool done = false;
};
void CUDART_CB cas_done_cb(void* ud)
{
    auto* sp = static_cast<std::shared_ptr<CasWait>*>(ud);
    {
        std::lock_guard<std::mutex> lk((*sp)->m);
        (*sp)->done = true;
    }
    (*sp)->cv.notify_all();
    delete sp;
}

// CUmemAccessDesc (ctxcost_g0_1111.py:47): location {DEVICE = 1, id} + flags READWRITE = 3
struct CasAccess {
    int loc_type;
    int loc_id;
    int flags;
};

// every driver entry point this path needs, resolved by dlsym out of libcuda exactly like the memop functions in the switch above
struct CasDrv {
    bool ok = false;
    int (*cuCtxGetCurrent)(void**);
    int (*cuCtxSetCurrent)(void*);
    int (*cuCtxCreate_v2)(void**, unsigned, int);
    int (*cuCtxDestroy)(void*);
    int (*cuCtxPushCurrent_v2)(void*);
    int (*cuCtxPopCurrent_v2)(void**);
    int (*cuMemGetInfo_v2)(size_t*, size_t*);
    int (*cuDeviceGet)(int*, int);
    int (*cuDevicePrimaryCtxRetain)(void**, int);              // optional: only peerwait_free_primary needs it when the thread has NO current context
    int (*cuDevicePrimaryCtxRelease_v2)(void*);                // optional, same
    int (*cuStreamCreate)(void**, unsigned);
    int (*cuStreamCreateWithPriority)(void**, unsigned, int);
    int (*cuCtxGetStreamPriorityRange)(int*, int*);
    int (*cuMemHostAlloc)(void**, size_t, unsigned);
    int (*cuMemHostGetDevicePointer_v2)(unsigned long long*, void*, unsigned);
    int (*cuMemFreeHost)(void*);
    int (*cuModuleLoadData)(void**, const char*);
    int (*cuModuleGetFunction)(void**, void*, const char*);
    int (*cuLaunchKernel)(void*, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void*, void**, void**);
    int (*cuLaunchHostFunc)(void*, void (*)(void*), void*);
    int (*cuMemRetainAllocationHandle)(unsigned long long*, void*);
    int (*cuMemGetAddressRange_v2)(void**, size_t*, void*);
    int (*cuMemAddressReserve)(unsigned long long*, size_t, size_t, unsigned long long, unsigned long long);
    int (*cuMemAddressFree)(unsigned long long, size_t);
    int (*cuMemMap)(unsigned long long, size_t, size_t, unsigned long long, unsigned long long);
    int (*cuMemSetAccess)(unsigned long long, size_t, const CasAccess*, size_t);
    int (*cuMemUnmap)(unsigned long long, size_t);
    int (*cuMemRelease)(unsigned long long);
};
CasDrv g_casd;

void cas_drv_load()
{
    if (g_casd.ok) return;
    CasDrv& d = g_casd;
    void* h = dlopen("libcuda.so.1", RTLD_NOW | RTLD_NOLOAD);
    if (!h) h = dlopen("libcuda.so.1", RTLD_NOW);
    if (h == nullptr) return;
    auto res = [h](const char* a, const char* b) -> void* {
        void* p = dlsym(h, a);
        return p ? p : (b ? dlsym(h, b) : nullptr);
    };
    d.cuCtxGetCurrent = (int (*)(void**)) res("cuCtxGetCurrent", nullptr);
    d.cuCtxSetCurrent = (int (*)(void*)) res("cuCtxSetCurrent", nullptr);
    d.cuCtxCreate_v2 = (int (*)(void**, unsigned, int)) res("cuCtxCreate_v2", "cuCtxCreate");
    d.cuCtxDestroy = (int (*)(void*)) res("cuCtxDestroy_v2", "cuCtxDestroy");
    d.cuCtxPushCurrent_v2 = (int (*)(void*)) res("cuCtxPushCurrent_v2", "cuCtxPushCurrent");
    d.cuCtxPopCurrent_v2 = (int (*)(void**)) res("cuCtxPopCurrent_v2", "cuCtxPopCurrent");
    d.cuMemGetInfo_v2 = (int (*)(size_t*, size_t*)) res("cuMemGetInfo_v2", "cuMemGetInfo");
    d.cuDeviceGet = (int (*)(int*, int)) res("cuDeviceGet", nullptr);
    d.cuDevicePrimaryCtxRetain = (int (*)(void**, int)) res("cuDevicePrimaryCtxRetain", nullptr);
    d.cuDevicePrimaryCtxRelease_v2 = (int (*)(void*)) res("cuDevicePrimaryCtxRelease_v2", "cuDevicePrimaryCtxRelease");
    d.cuStreamCreate = (int (*)(void**, unsigned)) res("cuStreamCreate", nullptr);
    d.cuStreamCreateWithPriority = (int (*)(void**, unsigned, int)) res("cuStreamCreateWithPriority", nullptr);  // optional: plain cuStreamCreate is the fallback
    d.cuCtxGetStreamPriorityRange = (int (*)(int*, int*)) res("cuCtxGetStreamPriorityRange", nullptr);          // optional, same
    d.cuMemHostAlloc = (int (*)(void**, size_t, unsigned)) res("cuMemHostAlloc", nullptr);
    d.cuMemHostGetDevicePointer_v2 = (int (*)(unsigned long long*, void*, unsigned)) res("cuMemHostGetDevicePointer_v2", "cuMemHostGetDevicePointer");
    d.cuMemFreeHost = (int (*)(void*)) res("cuMemFreeHost", nullptr);
    d.cuModuleLoadData = (int (*)(void**, const char*)) res("cuModuleLoadData", nullptr);
    d.cuModuleGetFunction = (int (*)(void**, void*, const char*)) res("cuModuleGetFunction", nullptr);
    d.cuLaunchKernel = (int (*)(void*, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void*, void**, void**)) res("cuLaunchKernel", nullptr);
    d.cuLaunchHostFunc = (int (*)(void*, void (*)(void*), void*)) res("cuLaunchHostFunc", nullptr);
    d.cuMemRetainAllocationHandle = (int (*)(unsigned long long*, void*)) res("cuMemRetainAllocationHandle", nullptr);
    d.cuMemGetAddressRange_v2 = (int (*)(void**, size_t*, void*)) res("cuMemGetAddressRange_v2", "cuMemGetAddressRange");
    d.cuMemAddressReserve = (int (*)(unsigned long long*, size_t, size_t, unsigned long long, unsigned long long)) res("cuMemAddressReserve", nullptr);
    d.cuMemAddressFree = (int (*)(unsigned long long, size_t)) res("cuMemAddressFree", nullptr);
    d.cuMemMap = (int (*)(unsigned long long, size_t, size_t, unsigned long long, unsigned long long)) res("cuMemMap", nullptr);
    d.cuMemSetAccess = (int (*)(unsigned long long, size_t, const CasAccess*, size_t)) res("cuMemSetAccess", nullptr);
    d.cuMemUnmap = (int (*)(unsigned long long, size_t)) res("cuMemUnmap", nullptr);
    d.cuMemRelease = (int (*)(unsigned long long)) res("cuMemRelease", nullptr);
    d.ok = d.cuCtxGetCurrent && d.cuCtxSetCurrent && d.cuCtxCreate_v2 && d.cuCtxPushCurrent_v2 && d.cuCtxPopCurrent_v2 && d.cuMemGetInfo_v2 && d.cuDeviceGet &&
           d.cuStreamCreate && d.cuMemHostAlloc && d.cuMemHostGetDevicePointer_v2 && d.cuMemFreeHost && d.cuModuleLoadData && d.cuModuleGetFunction &&
           d.cuLaunchKernel && d.cuLaunchHostFunc && d.cuMemRetainAllocationHandle && d.cuMemGetAddressRange_v2 && d.cuMemAddressReserve && d.cuMemAddressFree &&
           d.cuMemMap && d.cuMemSetAccess && d.cuMemUnmap && d.cuMemRelease;
}

// teardown of a half-created ctx 2 (every error path of the setup): what exists is closed in the reverse order of creation, g_peerwait_memop_on stays 0.
// N2: the Pop only runs after a SUCCESSFUL Push (a Pop without the matching Push would eat the caller's own stack entry).
void cas_dev_down(CasDev& d)
{
    CasDrv& dr = g_casd;
    void* prev = nullptr;
    (void) dr.cuCtxGetCurrent(&prev);
    const bool pushed = d.ctx2 != nullptr && dr.cuCtxPushCurrent_v2(d.ctx2) == 0;
    for (CasWin& w : d.win) {
        if (w.primary_base == 0) continue;
        if (w.va2 != w.primary_base) {  // a RETAIN-ed entry: ours to close. A DIRECT entry reuses the primary context's own mapping -- it stays, only the table clears.
            if (dr.cuMemUnmap) (void) dr.cuMemUnmap((unsigned long long) w.va2, w.size);
            if (dr.cuMemAddressFree) (void) dr.cuMemAddressFree((unsigned long long) w.va2, w.size);
        }
        w = CasWin{};
    }
    if (d.res != nullptr && dr.cuMemFreeHost) (void) dr.cuMemFreeHost((void*) d.res);
    d.res = nullptr;
    d.res_dev = 0;
    d.st2 = nullptr;   // streams and the module die with the context; a full cuCtxDestroy closes them together
    if (pushed) {
        void* popped = nullptr;
        if (dr.cuCtxPopCurrent_v2(&popped) != 0 && prev != nullptr) (void) dr.cuCtxSetCurrent(prev);
    }
    if (d.ctx2 != nullptr && dr.cuCtxDestroy) (void) dr.cuCtxDestroy(d.ctx2);
    d.ctx2 = nullptr;
    d.mod = nullptr;
    d.fn = nullptr;
}
}  // namespace

// Reads this card's FREE device bytes under its PRIMARY context (the view both measurements of the ctx-2 delta are taken from, B2). Returns 0, else the driver's rc;
// a thread without any current context gets the primary explicitly (Retain + SetCurrent, released again on the way out) so the number is never read from ctx 2 itself.
static int peerwait_free_primary(int dev, size_t* free_out)
{
    cas_drv_load();
    CasDrv& dr = g_casd;
    void* prev = nullptr;
    if (!dr.ok || dr.cuCtxGetCurrent(&prev) != 0) return 9;
    void* holder = nullptr;
    if (prev == nullptr) {
        if (dr.cuDevicePrimaryCtxRetain == nullptr || dr.cuDevicePrimaryCtxRelease_v2 == nullptr) return 9;
        int cu = -1;
        if (dr.cuDeviceGet(&cu, dev) != 0) return 11;
        if (dr.cuDevicePrimaryCtxRetain(&holder, cu) != 0 || holder == nullptr) return 11;
        if (dr.cuCtxSetCurrent(holder) != 0) { (void) dr.cuDevicePrimaryCtxRelease_v2(holder); return 11; }
    }
    size_t f = 0, t = 0;
    const int r = dr.cuMemGetInfo_v2(&f, &t);
    if (prev != nullptr) (void) dr.cuCtxSetCurrent(prev);
    else { (void) dr.cuCtxSetCurrent(nullptr); (void) dr.cuDevicePrimaryCtxRelease_v2(holder); }
    if (r != 0) return r;
    *free_out = f;
    return 0;
}

// Creates ctx 2 + its stream + the host slots + the PTX module of the device (idempotent). 0 = ok; else the named reason code of the switch (9 slot/stream, 11 ctx, 12 module).
// N1: cuCtxCreate STACKS ctx 2 on the thread -- the restore pops it back (cuCtxPopCurrent) and verifies the old context is current again; SetCurrent(prev) is only the net.
static int peerwait_ctx_setup(int dev)
{
    if (dev < 0 || dev >= kCasDev) return 2;
    cas_drv_load();
    CasDrv& dr = g_casd;
    if (!dr.ok) return 9;
    CasDev& d = g_cas[dev];
    if (d.ctx2 != nullptr) return 0;
    int cu = -1;
    if (dr.cuDeviceGet(&cu, dev) != 0) return 11;
    void* prev = nullptr;
    (void) dr.cuCtxGetCurrent(&prev);  // may legitimately be NULL on a fresh thread -- then the restore drops back to NULL, exactly as before
    size_t free0 = 0;
    d.mib_rc = peerwait_free_primary(dev, &free0);            // B2: BEFORE the create, under the primary context; a failing read is kept as its rc and NAMED on the line (never a silent 0)
    d.free0 = free0;
    if (dr.cuCtxCreate_v2(&d.ctx2, 0u, cu) != 0 || d.ctx2 == nullptr) { d.ctx2 = nullptr; d.mib_rc = 0; d.free0 = 0; return 11; }
    void* popped = nullptr;
    if (dr.cuCtxPopCurrent_v2(&popped) != 0 && prev != nullptr) (void) dr.cuCtxSetCurrent(prev);  // N1: undo the push of cuCtxCreate by POPPING (SetCurrent alone would leave the stack uneven)
    void* now = nullptr;
    (void) dr.cuCtxGetCurrent(&now);
    if (now != prev) (void) dr.cuCtxSetCurrent(prev);         // the net: torch's context must be current again BEFORE anything else runs
    if (dr.cuCtxPushCurrent_v2(d.ctx2) != 0) { cas_dev_down(d); return 9; }
    int rc = 0;
    int lo = 0, hi = 0;
    if (dr.cuStreamCreateWithPriority && dr.cuCtxGetStreamPriorityRange && dr.cuCtxGetStreamPriorityRange(&lo, &hi) == 0 &&
        dr.cuStreamCreateWithPriority(&d.st2, 1u /* CU_STREAM_NON_BLOCKING */, hi) == 0) {  // hi = the greatest priority (a number <= lo), like the old runtime call
    } else if (dr.cuStreamCreate(&d.st2, 1u /* CU_STREAM_NON_BLOCKING */) != 0) {
        rc = 9;
    }
    if (rc == 0 && dr.cuMemHostAlloc((void**) &d.res, kCasSlots * sizeof(uint32_t), 1u /* CU_MEMHOSTALLOC_PORTABLE: ctx 2 sees the slots */) != 0) rc = 9;
    unsigned long long rp = 0;
    if (rc == 0 && dr.cuMemHostGetDevicePointer_v2(&rp, (void*) d.res, 0u) != 0) rc = 9;
    if (rc == 0) d.res_dev = (uintptr_t) rp;
    if (rc == 0 && dr.cuModuleLoadData(&d.mod, kCasPtx) != 0) rc = 12;
    if (rc == 0 && dr.cuModuleGetFunction(&d.fn, d.mod, "cas1") != 0) rc = 12;
    void* popped2 = nullptr;
    if (dr.cuCtxPopCurrent_v2(&popped2) != 0 && prev != nullptr) (void) dr.cuCtxSetCurrent(prev);
    if (rc != 0) { cas_dev_down(d); return rc; }
    return 0;
}

// B2: the second half of the measurement -- called by the switch AFTER the warm-up CAS answered, so module + JIT + stream + first launch all count into ctx2=.
static void peerwait_ctx2_measure(int dev)
{
    if (dev < 0 || dev >= kCasDev) return;
    CasDev& d = g_cas[dev];
    if (d.ctx2 == nullptr) return;
    size_t free1 = 0;
    const int r = peerwait_free_primary(dev, &free1);
    if (d.mib_rc != 0) { g_peerwait_ctx2_mib[dev] = -d.mib_rc; return; }                 // the BEFORE-read failed: name ITS rc
    if (r != 0) { g_peerwait_ctx2_mib[dev] = -r; return; }                               // the AFTER-read failed: name its rc
    g_peerwait_ctx2_mib[dev] = (int) ((free1 < d.free0 ? d.free0 - free1 : 0) >> 20);
}

// B1/ctx_down: closes ctx 2 of the card after ANY refusal that happened once the context existed -- a refused switch must hold no second context's VRAM
// (the measured 220-310 MiB belong to a switch that says on). The card's booked numbers are reset with it so a later re-enable measures fresh.
static void peerwait_ctx_down(int dev)
{
    if (dev < 0 || dev >= kCasDev) return;
    cas_drv_load();
    if (!g_casd.ok || g_cas[dev].ctx2 == nullptr) return;
    g_cas[dev].poisoned.store(0);
    cas_dev_down(g_cas[dev]);
    g_peerwait_ctx2_mib[dev] = 0;   // ctx_down sets the MiB back to 0 (the number describes a context that no longer exists)
    g_peerwait_ctx2_map[dev] = 0;
}

// Maps the peer's flag window into ctx 2 (formhp-ctxcas-1111 U2, both ways decided on the metal 11.11.): cuMemGetAddressRange sizes the allocation exactly even when own_win sits INSIDE a bigger
// arena. A RETAIN-ed allocation (cuMemCreate memory -- the 3080's DirectedRegion) is re-mapped at a fresh ctx-2 address via cuMemRetainAllocationHandle + cuMemAddressReserve / cuMemMap /
// cuMemSetAccess; an allocation that does not retain (plain cuMemAlloc -- the V100's window) keeps its SAME UVA number inside ctx 2 of the same process (ctxcost_g0_1111.py: plain_direct answered
// on r3 + r4). path 0 = nobody declared: refuse code 10 "ctx path not set" rather than guess; a mismatch is named, never silently folded (the retain fails under vmm ->
// code 10 with the driver rc in *detail; the window retains under alloc -> code 16). If even the address range is unreadable the switch names code 10 too. No new VRAM
// either way: the same physical memory, one table entry per window.
static int peerwait_win_map(int dev, const void* own_win, int* detail)
{
    if (dev < 0 || dev >= kCasDev || own_win == nullptr) return 2;
    if (detail != nullptr) *detail = 0;
    cas_drv_load();
    CasDrv& dr = g_casd;
    if (!dr.ok) return 9;
    CasDev& d = g_cas[dev];
    if (d.ctx2 == nullptr) return 9;  // ctx 2 not up: mapping alone would be pointless (named by the switch)
    const int path = g_peerwait_ctx_path;
    if (path == 0) return 10;                                                      // B1: unset is a refusal ("ctx path not set"), not a silent choice
    void* base = nullptr;
    size_t size = 0;
    unsigned long long hh = 0;
    const int rr = dr.cuMemGetAddressRange_v2(&base, &size, const_cast<void*>(own_win));
    if (rr != 0 || base == nullptr || size == 0) { if (detail != nullptr) *detail = rr != 0 ? rr : -1; return 10; }
    const int ret_rc = dr.cuMemRetainAllocationHandle(&hh, base);                  // 0 + handle = VMM-backed; anything else = the plain-allocation way
    const bool retained = ret_rc == 0 && hh != 0;
    if (path == 2) {  // alloc: a retainable window is the WRONG shape for this way -- named (code 16), never silently folded into the vmm way
        if (retained) { (void) dr.cuMemRelease(hh); return 16; }
        int si = 0;
        for (; si < kCasWins && d.win[si].primary_base != (uintptr_t) base && d.win[si].primary_base != 0; ++si) { }
        if (si < kCasWins && d.win[si].primary_base == (uintptr_t) base) { g_peerwait_ctx2_map[dev] = 2; return 0; }
        if (si >= kCasWins) return 13;                                             // N3: a full table refuses by name -- it never overwrites a live window
        d.win[si] = CasWin{(uintptr_t) (uintptr_t) base, size, (uintptr_t) (uintptr_t) base};  // DIRECT entry: the SAME number is valid inside ctx 2 of this process -- no Retain, no Map
        g_peerwait_ctx2_map[dev] = 2;
        return 0;
    }
    // path == 1 (vmm): the retain IS the way; a failing retain refuses with the driver rc in *detail (B1: code 10 names WHY)
    if (!retained) { if (detail != nullptr) *detail = ret_rc != 0 ? ret_rc : -1; return 10; }
    int slot = -1;
    for (int i = 0; i < kCasWins; ++i) {
        if (d.win[i].primary_base == (uintptr_t) (uintptr_t) base) { (void) dr.cuMemRelease(hh); g_peerwait_ctx2_map[dev] = 1; return 0; }  // mapped already (a re-enable of the same device)
        if (slot < 0 && d.win[i].primary_base == 0) slot = i;
    }
    if (slot < 0) { (void) dr.cuMemRelease(hh); return 13; }                       // the table is full: a fourth distinct window on one card -- refused by name, never silently overwritten
    void* prev = nullptr;
    (void) dr.cuCtxGetCurrent(&prev);
    const bool pushed = dr.cuCtxPushCurrent_v2(d.ctx2) == 0;
    unsigned long long va2 = 0;
    int rc = 0;
    if (!pushed) rc = 9;                                                           // N2: nothing pops that did not push
    else if (dr.cuMemAddressReserve(&va2, size, 0, 0ull, 0ull) != 0) rc = 13;
    else if (dr.cuMemMap(va2, size, 0, hh, 0ull) != 0) rc = 13;
    else {
        const CasAccess acc = {1 /* CU_MEM_LOCATION_TYPE_DEVICE */, dev, 3 /* READWRITE */};
        if (dr.cuMemSetAccess(va2, size, &acc, 1) != 0) rc = 13;
    }
    if (rc != 0 && va2 != 0) { (void) dr.cuMemUnmap(va2, size); (void) dr.cuMemAddressFree(va2, size); }
    if (pushed) {
        void* popped = nullptr;
        if (dr.cuCtxPopCurrent_v2(&popped) != 0 && prev != nullptr) (void) dr.cuCtxSetCurrent(prev);
    }
    (void) dr.cuMemRelease(hh);  // the mapping keeps the memory: this only drops OUR reference to the handle
    if (rc != 0) return rc;
    d.win[slot] = CasWin{(uintptr_t) (uintptr_t) base, size, (uintptr_t) va2};
    g_peerwait_ctx2_map[dev] = 1;
    return 0;
}

// The exported twin for callers outside this file (the G0 probe maps its own window with it after enabling the switch). Codes as peerwait_win_map; *detail gets the driver rc behind a code 10.
extern "C" int formhp_xchg_peerwait_ctx_map(int cuda_device, const void* own_win, int* detail)
{
    if (cuda_device < 0 || cuda_device >= kCasDev || own_win == nullptr) return 2;
    cas_drv_load();
    if (!g_casd.ok) return 5;
    if (g_cas[cuda_device].ctx2 == nullptr) return -4;   // same table as the CAS call: -4 = ctx 2 not ready
    return peerwait_win_map(cuda_device, own_win, detail);
}

int formhp_xchg_peerwait_cas(int cuda_device, void* addr, uint32_t expect, uint32_t desired, uint32_t* old_out, int timeout_ms)
{
    // N4 code table: 0 ok; -1 deadline; -2 poisoned; -3 address outside the table; -4 ctx 2 not ready / push refused; 2 invalid argument; driver refusals OFFSET by 1000 (cas_io names rc-1000).
    if (cuda_device < 0 || cuda_device >= kCasDev || addr == nullptr || old_out == nullptr || ((uintptr_t) addr & 3u) != 0) return 2;
    cas_drv_load();
    CasDrv& dr = g_casd;
    CasDev& d = g_cas[cuda_device];
    if (!dr.ok || d.ctx2 == nullptr || d.fn == nullptr || d.st2 == nullptr || d.res == nullptr) return -4;  // not set up by the switch: never created lazily here
    if (d.poisoned.load()) return -2;
    const CasWin* w = nullptr;
    for (const CasWin& x : d.win) {
        if (x.primary_base != 0 && (uintptr_t) addr >= x.primary_base && (uintptr_t) addr - x.primary_base < x.size) { w = &x; break; }
    }
    if (w == nullptr) return -3;  // outside the map: named by cas_io ("address not in the memop-ctx map"). There is NO fallback onto the primary-context stream -- the shared queue was the defect.
    const unsigned long long a2 = (unsigned long long) (w->va2 + ((uintptr_t) addr - w->primary_base));  // the SAME offset inside the ctx-2 mapping of the window
    const unsigned idx = d.next.fetch_add(1u) % kCasSlots;
    volatile uint32_t* slot = d.res + idx;
    *slot = 0xFFFFFFFFu;
    unsigned long long outp = (unsigned long long) (d.res_dev + (uintptr_t) idx * sizeof(uint32_t));
    uint32_t e32 = expect, n32 = desired;
    void* params[4] = { (void*) &a2, (void*) &e32, (void*) &n32, (void*) &outp };
    auto wait = std::make_shared<CasWait>();
    void* prev = nullptr;
    (void) dr.cuCtxGetCurrent(&prev);
    if (dr.cuCtxPushCurrent_v2(d.ctx2) != 0) { if (prev != nullptr) (void) dr.cuCtxSetCurrent(prev); return -4; }  // ctx 2 not attachable: same named code as "not ready"
    int r = dr.cuLaunchKernel(d.fn, 1, 1, 1, 1, 1, 1, 0u, d.st2, params, nullptr);
    if (r == 0) r = dr.cuLaunchHostFunc(d.st2, cas_done_cb, new std::shared_ptr<CasWait>(wait));
    void* popped = nullptr;
    if (dr.cuCtxPopCurrent_v2(&popped) != 0 && prev != nullptr) (void) dr.cuCtxSetCurrent(prev);  // the caller's context stays current, exactly as before the launch
    if (r != 0) return 1000 + r;  // N4: the driver's own rc, OFFSET by 1000 so it cannot collide with the small table; cas_io names rc-1000
    std::unique_lock<std::mutex> lk(wait->m);
    if (!wait->cv.wait_for(lk, std::chrono::milliseconds(timeout_ms < 1 ? 1 : timeout_ms), [&] { return wait->done; })) {
        d.poisoned.store(1);  // the late result could land in a slot a later call reuses: the device's CAS is dead from here on (named by the caller)
        return -1;
    }
    *old_out = *slot;
    return 0;
}

int formhp_xchg_peerwait_memop_gate(int on)
{
    const int prev = g_peerwait_memop_gate;
    g_peerwait_memop_gate = on ? 1 : 0;
    return prev;
}

// [0] switch (1 = on), [1] memop nodes queued so far, [2] the driver's last refusal (0 = none; the switch then went off: named fallback to the loop),
// [3] (only when n >= 4, formhp-ctxcas-1111 U5/B2) the measured size of ctx 2 in MiB FOR THE ARMED CARD (g_peerwait_ctx2_dev; negative = cuMemGetInfo rc), None-readable before the switch ran,
// [4] (only when n >= 5) the window way of that card: 1 = map=vmm, 2 = map=direct -- the machine-readable twin of the success line for the Hauptverteiler's booking.
int formhp_xchg_peerwait_memop_state(uint64_t* out, int n)
{
    if (n < 3) return -1;
    out[0] = (uint64_t) g_peerwait_memop_on;
    out[1] = g_peerwait_memop_nodes;
    out[2] = (uint64_t) (int64_t) g_peerwait_memop_err;
    const int dev = g_peerwait_ctx2_dev;   // the card the switch last armed -- its numbers, not another card's
    if (n >= 4) { out[3] = (uint64_t) (int64_t) (dev >= 0 && dev < 16 ? g_peerwait_ctx2_mib[dev] : -1); }
    if (n >= 5) { out[4] = (uint64_t) (dev >= 0 && dev < 16 ? g_peerwait_ctx2_map[dev] : 0); return 5; }
    return n >= 4 ? 4 : 3;
}

// The node in front of a peer in-round wait kernel (plain and classify-folded): waits for the parity bit of this layer's request flag. A refusal
// of the driver (e.g. a window the memop cannot address) switches the feature off for the rest of the process and records the code: the layers
// captured from then on keep the loop only -- named by formhp_xchg_peerwait_memop_state, never silent.
static void peerwait_memop_node(const FormhpPeerEndpoint& ep, int32_t layer, cudaStream_t stream, int arm)
{
    if (!g_peerwait_memop_on || !g_peerwait_memop_gate) return;
    if (g_peerwait_memop_scope == 1 && !arm) return;  // bisect switch FLLIPER_FORMHP_PEERWAIT_MEMOP_SCOPE=arm
    // spinwait3: the gate (eager warm-ups / self-tests) AND the capture check below
    // hotfix 10.11. (7xc5b2-Boothaenger): the memop belongs ONLY into a graph being captured. Eager launches (the capture's dry runs, the
    // lean self-tests behind them, an eager fallback) would park the stream on a request bit that no sender sets -- every later host sync
    // (e.g. the leanslots wall's ids.max()) then waits forever. Not capturing -> no node, the kernel's own loop waits as before.
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusActive) { (void) cudaGetLastError(); return; }
    uint32_t value = 0, mode = 0;
    if (formhp_peerwait_memop_bit(ep.counter_base, ep.layers_per_round, ep.max_uses_per_window, layer, &value, &mode) != 0) return;
    const unsigned long long addr = (unsigned long long) (uintptr_t) (ep.own_win + ep.req_flag_off);
    const int r = g_peerwait_wait32((void*) stream, addr, value, mode);
    if (r != 0) {
        g_peerwait_memop_err = r;
        g_peerwait_memop_on = 0;                                  // host flag: no further node (B1)
        (void) cudaGetLastError();                                // clear the driver's error behind the refusal, right here
        // B1: the DEVICE word is NOT touched here -- a symbol write mid-capture lands IN the graph being recorded when the capture runs on a stream that
        // the legacy-stream check does not see. The switch drains the device word outside the capture instead (setup / the next enable call, while safe).
        return;
    }
    ++g_peerwait_memop_nodes;
}

cudaError_t formhp_xchg_launch_peer_wait(FormhpPeerEndpoint ep, void* h_out, int32_t* ids_out, float* w_out, int32_t n_rows, int32_t layer,
                                         cudaStream_t stream)
{
    cudaError_t e = check_pep(ep);
    if (e != cudaSuccess) return e;
    if (n_rows <= 0) return (cudaError_t) FORMHP_PC_N_ROWS;
    if (h_out == nullptr || ids_out == nullptr || w_out == nullptr) return (cudaError_t) FORMHP_PC_ARG_NULL;
    if (((uintptr_t) h_out & 15u) != 0) return (cudaError_t) FORMHP_PC_ARG_ALIGN;
    peerwait_memop_node(ep, layer, stream, 0);  // formhp-spinwait-1110 (E2'): the event wait, then the kernel's loop as the net
    formhp_xchg_peer_wait_kernel<<<1, FORMHP_PEER_WAIT_THREADS, 0, stream>>>(ep, (uint4*) h_out, ids_out, w_out, n_rows, layer);
    return cudaGetLastError();
}

// formhp-peerchain-1029 (FORMHP-PEERCLS): the plain wait with the classify + weight mask folded in (contract codes as the plain wait; the
// classify pointers must be non-null, my_tier < 4, layer < num_layers).
static cudaError_t check_pcls(const FormhpPeerClassify& c, int32_t layer)
{
    if (c.tier_of == nullptr || c.slot_of == nullptr || c.cpu_row == nullptr || c.tier_out == nullptr || c.slot_out == nullptr ||
        c.row_out == nullptr || c.by_tier == nullptr || c.counts == nullptr || c.err == nullptr || c.wts_out == nullptr)
        return (cudaError_t) FORMHP_PC_ARG_NULL;
    const uint32_t nt = c.n_tiers ? c.n_tiers : 4u;   // formhp-einecode LA12g A3: my_tier < the lanes written (4 by default, up to FORMHP_PEER_CLS_MAX_TIERS)
    if (nt > FORMHP_PEER_CLS_MAX_TIERS || c.my_tier >= nt || c.num_experts == 0u || layer < 0 || (uint32_t) layer >= c.num_layers) return (cudaError_t) FORMHP_PC_GEOMETRY;
    return cudaSuccess;
}

cudaError_t formhp_xchg_launch_peer_wait_cls(FormhpPeerEndpoint ep, FormhpPeerClassify c, void* h_out, int32_t* ids_out, float* w_out,
                                             int32_t n_rows, int32_t layer, cudaStream_t stream)
{
    cudaError_t e = check_pep(ep);
    if (e != cudaSuccess) return e;
    if (n_rows <= 0) return (cudaError_t) FORMHP_PC_N_ROWS;
    if (h_out == nullptr || ids_out == nullptr || w_out == nullptr) return (cudaError_t) FORMHP_PC_ARG_NULL;
    if (((uintptr_t) h_out & 15u) != 0) return (cudaError_t) FORMHP_PC_ARG_ALIGN;
    e = check_pcls(c, layer);
    if (e != cudaSuccess) return e;
    peerwait_memop_node(ep, layer, stream, 0);  // formhp-spinwait-1110 (E2')
    formhp_xchg_peer_wait_cls_kernel<<<1, FORMHP_PEER_WAIT_THREADS, 0, stream>>>(ep, c, (uint4*) h_out, ids_out, w_out, n_rows, layer);
    return cudaGetLastError();
}

cudaError_t formhp_xchg_launch_peer_classify(FormhpPeerClassify c, const int32_t* ids, const float* w, int32_t n, int32_t layer, cudaStream_t stream)
{
    if (n <= 0) return (cudaError_t) FORMHP_PC_N_ROWS;
    if (ids == nullptr || w == nullptr) return (cudaError_t) FORMHP_PC_ARG_NULL;
    cudaError_t e = check_pcls(c, layer);
    if (e != cudaSuccess) return e;
    formhp_xchg_peer_classify_kernel<<<1, FORMHP_PEER_WAIT_THREADS, 0, stream>>>(c, ids, w, (uint32_t) n, layer);
    return cudaGetLastError();
}

// formhp-peerpipe-1026 (D2b): the pre-armed layer-0 wait. arm = VRAM i64[FORMHP_PEER_ARM_WORDS] (ctrl flag offset or -1, ctrl want [bit FORMHP_PEER_ARM_EVENT_SHIFT = the idle spin watches the inbox itself, formhp-ackevent-1107; bit FORMHP_PEER_ARM_PREPARE_SHIFT = the idle spin additionally takes a pending PREPARE as its own occasion, formhp-v100ack-1111], ctrl header offset or -1),
// started = a mapped host u64 (device-visible address), both 8 B aligned.
cudaError_t formhp_xchg_launch_peer_arm_wait(FormhpPeerEndpoint ep, void* h_out, int32_t* ids_out, float* w_out, int32_t n_rows, int32_t layer,
                                             const long long* arm, unsigned long long* started, cudaStream_t stream)
{
    cudaError_t e = check_pep(ep);
    if (e != cudaSuccess) return e;
    if (n_rows <= 0) return (cudaError_t) FORMHP_PC_N_ROWS;
    if (h_out == nullptr || ids_out == nullptr || w_out == nullptr || arm == nullptr || started == nullptr) return (cudaError_t) FORMHP_PC_ARG_NULL;
    if (((uintptr_t) h_out & 15u) != 0 || ((uintptr_t) arm & 7u) != 0 || ((uintptr_t) started & 7u) != 0) return (cudaError_t) FORMHP_PC_ARG_ALIGN;
    // formhp-spinwait-1110 (E2'): the idle layer-0 spin was the loop that burned between the rounds. The same parity node as the in-round wait (the
    // flag is the same word, layer 0's bit); its other exits are released from the host: the abort mirror (PeerWaitRelease via the mirror-word hook) and a
    // control record (the sender's pulse, formhp_control.HostControl._wake_idle_peers: an older flag value with the node's parity). The kernel behind keeps
    // every exit of its loop (request, mirror, ctl_ev), so a node that lets go early costs a short spin.
    peerwait_memop_node(ep, layer, stream, 1);
    formhp_xchg_peer_arm_wait_kernel<<<1, FORMHP_PEER_WAIT_THREADS, 0, stream>>>(ep, (uint4*) h_out, ids_out, w_out, n_rows, layer, arm,
                                                                                 (formhp_u64*) started, (int32_t) g_peerwait_arm_solo);
    return cudaGetLastError();
}

// formhp-d2d-1029 (FORMHP-PEERPUTGRID): the grid put; `blocks` is clamped to 1..FORMHP_PEER_PUTGRID_BLOCKS_MAX (fixed per captured bucket).
cudaError_t formhp_xchg_launch_peer_putgrid(FormhpPeerEndpoint ep, const float* partial, int32_t n_rows, int32_t layer, unsigned long long* gctl,
                                            int32_t blocks, cudaStream_t stream)
{
    cudaError_t e = check_pep(ep);
    if (e != cudaSuccess) return e;
    if (n_rows <= 0) return (cudaError_t) FORMHP_PC_N_ROWS;
    if (partial == nullptr || gctl == nullptr) return (cudaError_t) FORMHP_PC_ARG_NULL;
    if (((uintptr_t) partial & 15u) != 0 || ((uintptr_t) gctl & 7u) != 0) return (cudaError_t) FORMHP_PC_ARG_ALIGN;
    const int32_t b = blocks < 1 ? 1 : (blocks > FORMHP_PEER_PUTGRID_BLOCKS_MAX ? FORMHP_PEER_PUTGRID_BLOCKS_MAX : blocks);
    formhp_xchg_peer_putgrid_kernel<<<b, FORMHP_PEER_PUTGRID_THREADS, 0, stream>>>(ep, (const uint4*) partial, n_rows, layer, (formhp_u64*) gctl);
    return cudaGetLastError();
}

cudaError_t formhp_xchg_launch_peer_put(FormhpPeerEndpoint ep, const float* partial, int32_t n_rows, int32_t layer, cudaStream_t stream)
{
    cudaError_t e = check_pep(ep);
    if (e != cudaSuccess) return e;
    if (n_rows <= 0) return (cudaError_t) FORMHP_PC_N_ROWS;
    if (partial == nullptr) return (cudaError_t) FORMHP_PC_ARG_NULL;
    if (((uintptr_t) partial & 15u) != 0) return (cudaError_t) FORMHP_PC_ARG_ALIGN;
    formhp_xchg_peer_put_kernel<<<1, FORMHP_PEER_PUT_THREADS, 0, stream>>>(ep, (const uint4*) partial, n_rows, layer);
    return cudaGetLastError();
}

// formhp-v100pfkern-1109: the prefill piece's two kernels (contract codes: check_pep 1021..1032 on ep.base first, then FORMHP_PFC_* 1040..).
// h_out bf16 [>= B, hidden], ids_out i32 / w_out f32 [>= B, topk], n_dev i32[1]; the layer, B and phase are the captured piece's constants.
cudaError_t formhp_xchg_launch_peer_wait_pf(FormhpPeerPfEndpoint ep, int32_t layer, void* h_out, int32_t* ids_out, float* w_out, int32_t* n_dev, int32_t B,
                                            int32_t phase, cudaStream_t stream)
{
    cudaError_t e = check_pep(ep.base);
    if (e != cudaSuccess) return e;
    const int c = formhp_pf_contract(ep, layer, B, phase);
    if (c != 0) return (cudaError_t) c;
    if (h_out == nullptr || ids_out == nullptr || w_out == nullptr || n_dev == nullptr) return (cudaError_t) FORMHP_PFC_ARG;
    if (((uintptr_t) h_out & 15u) != 0 || ((uintptr_t) n_dev & 3u) != 0) return (cudaError_t) FORMHP_PFC_ALIGN;
    formhp_xchg_peer_wait_pf_kernel<<<1, FORMHP_PEER_WAIT_THREADS, 0, stream>>>(ep, layer, (uint4*) h_out, ids_out, w_out, n_dev, B, phase);
    return cudaGetLastError();
}

// formhp-pfgridcopy-1122: the grid copy behind a HEAD wait (same buffers as the wait; `blocks` 1..FORMHP_PF_COPY_BLOCKS_MAX is the captured piece's constant)
cudaError_t formhp_xchg_launch_peer_copy_pf(FormhpPeerPfEndpoint ep, int32_t layer, void* h_out, int32_t* ids_out, float* w_out, const int32_t* n_dev,
                                            int32_t blocks, cudaStream_t stream)
{
    cudaError_t e = check_pep(ep.base);
    if (e != cudaSuccess) return e;
    const int c = formhp_pf_contract(ep, layer, 1, FORMHP_PF_PHASE_HEAD);
    if (c != 0) return (cudaError_t) c;
    if (h_out == nullptr || ids_out == nullptr || w_out == nullptr || n_dev == nullptr) return (cudaError_t) FORMHP_PFC_ARG;
    if (((uintptr_t) h_out & 15u) != 0 || ((uintptr_t) n_dev & 3u) != 0) return (cudaError_t) FORMHP_PFC_ALIGN;
    if (blocks < 1 || blocks > FORMHP_PF_COPY_BLOCKS_MAX || (ep.base.hidden & 7u) != 0) return (cudaError_t) FORMHP_PFC_ARG;
    formhp_xchg_peer_copy_pf_kernel<<<(unsigned) blocks, FORMHP_PF_COPY_THREADS, 0, stream>>>(ep, layer, (uint4*) h_out, ids_out, w_out, n_dev);
    return cudaGetLastError();
}

cudaError_t formhp_xchg_launch_peer_put_pf(FormhpPeerPfEndpoint ep, int32_t layer, const float* out32, const int32_t* n_dev, cudaStream_t stream)
{
    cudaError_t e = check_pep(ep.base);
    if (e != cudaSuccess) return e;
    const int c = formhp_pf_contract(ep, layer, 1, FORMHP_PF_PHASE_FULL);
    if (c != 0) return (cudaError_t) c;
    if (out32 == nullptr || n_dev == nullptr) return (cudaError_t) FORMHP_PFC_ARG;
    if (((uintptr_t) out32 & 15u) != 0 || ((uintptr_t) n_dev & 3u) != 0) return (cudaError_t) FORMHP_PFC_ALIGN;
    formhp_xchg_peer_put_pf_kernel<<<1, FORMHP_PEER_PUT_THREADS, 0, stream>>>(ep, layer, (const uint4*) out32, n_dev);
    return cudaGetLastError();
}

// formhp-d2d-1029 (FORMHP-PEER-ORDER): the probe's launch loops (one call per row size; the probe's state / stats / sources are the caller's
// VRAM). Every round: the host = prep (tx stream) -> the real request put (grid when `grid_ctl` != null, else the one-block put) -> the
// verify of both partials (rx stream); a peer = the verify of its request (rx) -> prep (tx) -> the real partial put (grid of `grid_blocks`
// when > 0, else the one-block put). This launch order needs no second stream to make progress (the two directions only overlap when the
// device runs the streams side by side); every dependency points at an earlier round.
static cudaError_t check_order(const FormhpOrderTx& tx, const FormhpOrderRx& rx)
{
    if (tx.src == nullptr || tx.state == nullptr || tx.stats == nullptr || rx.state == nullptr || rx.stats == nullptr) return cudaErrorInvalidValue;
    if (tx.n_credit > 2u || rx.lanes < 1u || rx.lanes > 2u) return cudaErrorInvalidValue;
    for (uint32_t k = 0; k < tx.n_credit; ++k)
        if (tx.credit[k] == nullptr || ((uintptr_t) tx.credit[k] & 3u) != 0) return cudaErrorInvalidValue;
    for (uint32_t k = 0; k < rx.lanes; ++k) {
        if (rx.slot[k] == nullptr || rx.flag[k] == nullptr || rx.credit[k] == nullptr) return cudaErrorInvalidValue;
        if (((uintptr_t) rx.slot[k] & 15u) != 0 || ((uintptr_t) rx.flag[k] & 3u) != 0 || ((uintptr_t) rx.credit[k] & 3u) != 0)
            return cudaErrorInvalidValue;
    }
    if (tx.kind == FORMHP_ORDER_KIND_REQUEST && (tx.ids == nullptr || tx.w == nullptr)) return cudaErrorInvalidValue;
    if (tx.rows == 0u || tx.hidden % 8u != 0u || rx.rows != tx.rows || rx.hidden != tx.hidden) return cudaErrorInvalidValue;
    return cudaSuccess;
}

cudaError_t formhp_order_host_run(FormhpXchgEndpoint xep, FormhpDoorEndpoint dep, FormhpOrderTx tx, FormhpOrderRx rx, const uint8_t* tier_row,
                                  uint32_t n_experts, unsigned long long* seat_ctl, const int32_t* door_ids, const float* door_w,
                                  unsigned long long* door_ctl, unsigned long long* grid_ctl, int32_t unroll, uint32_t r0, uint32_t rounds,
                                  cudaStream_t s_tx, cudaStream_t s_rx)
{
    cudaError_t e = check_xep(xep);
    if (e != cudaSuccess) return e;
    e = check_order(tx, rx);
    if (e != cudaSuccess) return e;
    if (tx.kind != FORMHP_ORDER_KIND_REQUEST || rx.kind != FORMHP_ORDER_KIND_PARTIAL || rx.lanes != 2u || tx.n_credit != 2u) return cudaErrorInvalidValue;
    const int32_t rows = (int32_t) tx.rows, layer = (int32_t) rx.layer;
    if (tier_row == nullptr || n_experts == 0u || seat_ctl == nullptr || ((uintptr_t) tx.src & 15u) != 0) return cudaErrorInvalidValue;
    int g = 0;
    if (grid_ctl != nullptr) {
        e = check_dep(dep);
        if (e != cudaSuccess) return e;
        if ((uint32_t) rows > dep.geom.max_rows || rows > FORMHP_DOOR_ROWS_MAX || dep.geom.hidden != xep.hidden) return cudaErrorInvalidValue;
        if (door_ids == nullptr || door_w == nullptr || door_ctl == nullptr || unroll < 1 || unroll > FORMHP_PUTGRID_UNROLL_MAX) return cudaErrorInvalidValue;
        g = formhp_grid_blocks((uint32_t) rows * xep.hidden / 8u, FORMHP_PUTGRID_THREADS, unroll, 0, FORMHP_PUTGRID_BLOCKS_MAX);
    }
    for (uint32_t k = 0; k < rounds; ++k) {
        const uint32_t r = r0 + k;
        formhp_order_prep_kernel<<<1, FORMHP_ORDER_THREADS, 0, s_tx>>>(tx, r);
        if (grid_ctl != nullptr)
            formhp_putgrid_kernel<<<g, FORMHP_PUTGRID_THREADS, 0, s_tx>>>(xep, dep, (const uint4*) tx.src, (const int32_t*) tx.ids, (const float*) tx.w,
                                                                          rows, layer, tier_row, n_experts, (formhp_u64*) seat_ctl, door_ids, door_w,
                                                                          (formhp_u64*) door_ctl, (formhp_u64*) grid_ctl, unroll, 0);
        else
            formhp_xchg_put_kernel<<<1, FORMHP_XCHG_PUT_THREADS, 0, s_tx>>>(xep, (const uint4*) tx.src, (const int32_t*) tx.ids, (const float*) tx.w,
                                                                             rows, layer);
        formhp_order_verify_kernel<<<2, FORMHP_ORDER_THREADS, 0, s_rx>>>(rx, r, -1);
        if ((k & 63u) == 0u && (e = cudaGetLastError()) != cudaSuccess) return e;
    }
    return cudaGetLastError();
}

cudaError_t formhp_order_peer_run(FormhpPeerEndpoint pep, FormhpOrderTx tx, FormhpOrderRx rx, unsigned long long* grid_ctl, int32_t grid_blocks,
                                  uint32_t r0, uint32_t rounds, cudaStream_t s_tx, cudaStream_t s_rx)
{
    cudaError_t e = check_pep(pep);
    if (e != cudaSuccess) return e;
    e = check_order(tx, rx);
    if (e != cudaSuccess) return e;
    if (tx.kind != FORMHP_ORDER_KIND_PARTIAL || rx.kind != FORMHP_ORDER_KIND_REQUEST || rx.lanes != 1u || tx.n_credit != 1u) return cudaErrorInvalidValue;
    if (((uintptr_t) tx.src & 15u) != 0 || (grid_blocks > 0 && (grid_ctl == nullptr || ((uintptr_t) grid_ctl & 7u) != 0))) return cudaErrorInvalidValue;
    const int32_t rows = (int32_t) tx.rows, layer = (int32_t) rx.layer;
    const int32_t b = grid_blocks > FORMHP_PEER_PUTGRID_BLOCKS_MAX ? FORMHP_PEER_PUTGRID_BLOCKS_MAX : grid_blocks;
    for (uint32_t k = 0; k < rounds; ++k) {
        const uint32_t r = r0 + k;
        formhp_order_verify_kernel<<<1, FORMHP_ORDER_THREADS, 0, s_rx>>>(rx, r, -1);
        formhp_order_prep_kernel<<<1, FORMHP_ORDER_THREADS, 0, s_tx>>>(tx, r);
        if (b > 0)
            formhp_xchg_peer_putgrid_kernel<<<b, FORMHP_PEER_PUTGRID_THREADS, 0, s_tx>>>(pep, (const uint4*) tx.src, rows, layer, (formhp_u64*) grid_ctl);
        else
            formhp_xchg_peer_put_kernel<<<1, FORMHP_PEER_PUT_THREADS, 0, s_tx>>>(pep, (const uint4*) tx.src, rows, layer);
        if ((k & 63u) == 0u && (e = cudaGetLastError()) != cudaSuccess) return e;
    }
    return cudaGetLastError();
}

// formhp-v100-1106: the host's half of an N-partner probe (FormhpXchgEndpointN, n_peers lanes): prep (credits of every seat) -> the real
// N-partner put (grid when `grid_ctl` != null, else one block; the endpoint copy carries hdr_flags = FORMHP_XCHG_HDR_PROBE) -> the verify
// of every partial. The TP partners run formhp_order_peer_run; an external partner answers each flagged request with the same three
// steps on its own card (formhp_peer_order.serve_external_probe).
extern "C++" {
template <class TX, class RX>
static cudaError_t check_order_t(const TX& tx, const RX& rx, uint32_t lanes_max)
{
    if (tx.src == nullptr || tx.state == nullptr || tx.stats == nullptr || rx.state == nullptr || rx.stats == nullptr) return cudaErrorInvalidValue;
    if (tx.n_credit > lanes_max || rx.lanes < 1u || rx.lanes > lanes_max) return cudaErrorInvalidValue;
    for (uint32_t k = 0; k < tx.n_credit; ++k)
        if (tx.credit[k] == nullptr || ((uintptr_t) tx.credit[k] & 3u) != 0) return cudaErrorInvalidValue;
    for (uint32_t k = 0; k < rx.lanes; ++k) {
        if (rx.slot[k] == nullptr || rx.flag[k] == nullptr || rx.credit[k] == nullptr) return cudaErrorInvalidValue;
        if (((uintptr_t) rx.slot[k] & 15u) != 0 || ((uintptr_t) rx.flag[k] & 3u) != 0 || ((uintptr_t) rx.credit[k] & 3u) != 0)
            return cudaErrorInvalidValue;
    }
    if (tx.kind == FORMHP_ORDER_KIND_REQUEST && (tx.ids == nullptr || tx.w == nullptr)) return cudaErrorInvalidValue;
    if (tx.rows == 0u || tx.hidden % 8u != 0u || rx.rows != tx.rows || rx.hidden != tx.hidden) return cudaErrorInvalidValue;
    return cudaSuccess;
}
}  // extern "C++"

cudaError_t formhp_order_host_run_n(FormhpXchgEndpointN xep, FormhpDoorEndpoint dep, FormhpOrderTxN tx, FormhpOrderRxN rx, const uint8_t* tier_row,
                                    uint32_t n_experts, unsigned long long* seat_ctl, const int32_t* door_ids, const float* door_w,
                                    unsigned long long* door_ctl, unsigned long long* grid_ctl, int32_t unroll, uint32_t r0, uint32_t rounds,
                                    cudaStream_t s_tx, cudaStream_t s_rx)
{
    cudaError_t e = check_xepn(xep);
    if (e != cudaSuccess) return e;
    e = check_order_t(tx, rx, (uint32_t) FORMHP_XCHG_MAX_PEERS);
    if (e != cudaSuccess) return e;
    if (tx.kind != FORMHP_ORDER_KIND_REQUEST || rx.kind != FORMHP_ORDER_KIND_PARTIAL || rx.lanes != xep.n_peers || tx.n_credit != xep.n_peers)
        return cudaErrorInvalidValue;
    const int32_t rows = (int32_t) tx.rows, layer = (int32_t) rx.layer;
    if (tier_row == nullptr || n_experts == 0u || seat_ctl == nullptr || ((uintptr_t) tx.src & 15u) != 0) return cudaErrorInvalidValue;
    int g = 0;
    if (grid_ctl != nullptr) {
        e = check_dep(dep);
        if (e != cudaSuccess) return e;
        if ((uint32_t) rows > dep.geom.max_rows || rows > FORMHP_DOOR_ROWS_MAX || dep.geom.hidden != xep.hidden) return cudaErrorInvalidValue;
        if (door_ids == nullptr || door_w == nullptr || door_ctl == nullptr || unroll < 1 || unroll > FORMHP_PUTGRID_UNROLL_MAX) return cudaErrorInvalidValue;
        g = formhp_grid_blocks((uint32_t) rows * xep.hidden / 8u, FORMHP_PUTGRID_THREADS, unroll, 0, FORMHP_PUTGRID_BLOCKS_MAX);
    }
    for (uint32_t k = 0; k < rounds; ++k) {
        const uint32_t r = r0 + k;
        formhp_order_prep_n_kernel<<<1, FORMHP_ORDER_THREADS, 0, s_tx>>>(tx, r);
        if (grid_ctl != nullptr) {
            FORMHP_XCHGN_DISPATCH(xep.n_peers, formhp_putgridn_kernel<NP><<<g, FORMHP_PUTGRID_THREADS, 0, s_tx>>>(
                                                   xep, dep, (const uint4*) tx.src, (const int32_t*) tx.ids, (const float*) tx.w, rows, layer, tier_row,
                                                   n_experts, (formhp_u64*) seat_ctl, door_ids, door_w, (formhp_u64*) door_ctl, (formhp_u64*) grid_ctl,
                                                   unroll, 0));
        } else {
            FORMHP_XCHGN_DISPATCH(xep.n_peers, formhp_xchgn_put_kernel<NP><<<1, FORMHP_XCHG_PUT_THREADS, 0, s_tx>>>(
                                                   xep, (const uint4*) tx.src, (const int32_t*) tx.ids, (const float*) tx.w, rows, layer));
        }
        formhp_order_verify_n_kernel<<<rx.lanes, FORMHP_ORDER_THREADS, 0, s_rx>>>(rx, r, -1);
        if ((k & 63u) == 0u && (e = cudaGetLastError()) != cudaSuccess) return e;
    }
    return cudaGetLastError();
}

cudaError_t formhp_xchg_launch_poke(void* slot, uint32_t h0, uint32_t h1, uint32_t h2, uint32_t h3, void* flag, uint32_t value, cudaStream_t stream)
{
    if (slot == nullptr || flag == nullptr || ((uintptr_t) slot & 15u) != 0 || ((uintptr_t) flag & 3u) != 0) return cudaErrorInvalidValue;
    formhp_xchg_poke_kernel<<<1, 32, 0, stream>>>((uint8_t*) slot, make_uint4(h0, h1, h2, h3), (uint32_t*) flag, value);
    return cudaGetLastError();
}

cudaError_t formhp_xchg_launch_peek_u64(const void* src, unsigned long long* dst, uint32_t n, cudaStream_t stream)
{
    if (src == nullptr || dst == nullptr || ((uintptr_t) src & 7u) != 0 || ((uintptr_t) dst & 7u) != 0) return cudaErrorInvalidValue;
    formhp_xchg_peek_u64_kernel<<<1, 32, 0, stream>>>((const formhp_u64*) src, (formhp_u64*) dst, n);
    return cudaGetLastError();
}

cudaError_t formhp_xchgn_launch_readback_time(FormhpXchgEndpointN ep, uint32_t reads, unsigned long long* out_ns, cudaStream_t stream)
{
    if (ep.n_peers < 1u || ep.n_peers > (uint32_t) FORMHP_XCHG_MAX_PEERS || out_ns == nullptr) return (cudaError_t) FORMHP_XC_N_PEERS;
    for (uint32_t s = 0; s < ep.n_peers; ++s)
        if (ep.peer_win[s] == nullptr) return (cudaError_t) FORMHP_XC_NULL_PTR;
    formhp_xchgn_readback_time_kernel<<<1, 32, 0, stream>>>(ep, reads, (formhp_u64*) out_ns);
    return cudaGetLastError();
}

#endif  // FORMHP_HOST_SIM

// formhp-v100-1106: ABI of the N-lane probe structs (both builds): [0] sizeof TxN [1] sizeof RxN [2] offsetof RxN.lanes [3] offsetof RxN.hdr1
// [4] offsetof TxN.n_experts [5] FORMHP_XCHG_HDR_PROBE [6] FORMHP_XCHG_HDR_PROBE_END [7] offsetof FormhpXchgEndpointN.hdr_flags
int formhp_order_n_abi(uint64_t* out, int n)
{
    const uint64_t v[8] = {sizeof(FormhpOrderTxN), sizeof(FormhpOrderRxN), offsetof(FormhpOrderRxN, lanes), offsetof(FormhpOrderRxN, hdr1),
                           offsetof(FormhpOrderTxN, n_experts), FORMHP_XCHG_HDR_PROBE, FORMHP_XCHG_HDR_PROBE_END,
                           offsetof(FormhpXchgEndpointN, hdr_flags)};
    if (n < 8) return -1;
    for (int i = 0; i < 8; ++i) out[i] = v[i];
    return 8;
}

// formhp-v100-1106: ABI of the N-partner endpoint (both builds; formhp_graph_ops.XchgEndpointNC is refused when it disagrees):
// [0] sizeof [1] offsetof deadline_ns [2] offsetof host_part_flag_off [3] offsetof counter_base [4] offsetof n_peers [5] FORMHP_XCHG_MAX_PEERS
// [6] FORMHP_XCHGN_NP_MIN (the smallest kernel instance of this build) [7] FORMHP_XCHGN_SEAT_CTL_WORDS
int formhp_xchgn_abi(uint64_t* out, int n)
{
    const uint64_t v[8] = {sizeof(FormhpXchgEndpointN), offsetof(FormhpXchgEndpointN, deadline_ns), offsetof(FormhpXchgEndpointN, host_part_flag_off),
                           offsetof(FormhpXchgEndpointN, counter_base), offsetof(FormhpXchgEndpointN, n_peers), FORMHP_XCHG_MAX_PEERS,
                           FORMHP_XCHGN_NP_MIN, FORMHP_XCHGN_SEAT_CTL_WORDS};
    if (n < 8) return -1;
    for (int i = 0; i < 8; ++i) out[i] = v[i];
    return 8;
}

// formhp-d2d-1029 (FORMHP-PEER-ORDER): [0] sizeof Tx [1] sizeof Rx [2] offsetof Rx.lanes [3] offsetof Tx.n_experts [4] stats words [5] threads
// (both builds; formhp_peer_order.py refuses a ctypes mirror that disagrees)
int formhp_order_abi(uint64_t* out, int n)
{
    const uint64_t v[6] = {sizeof(FormhpOrderTx), sizeof(FormhpOrderRx), offsetof(FormhpOrderRx, lanes), offsetof(FormhpOrderTx, n_experts),
                           FORMHP_ORDER_STATS_WORDS, FORMHP_ORDER_THREADS};
    if (n < 6) return -1;
    for (int i = 0; i < 6; ++i) out[i] = v[i];
    return 6;
}

// Host twins of the two arithmetic helpers the kernels use (the SAME functions, __host__ __device__): the CPU tests compare them with
// formhp_exchange.seq_of / FormhpExchangeV2._use / seq_not_older over wrap-around rounds, so the device arithmetic is pinned without a GPU.
void formhp_xchg_ids_host(uint32_t counter_base, uint64_t layers_per_round, uint64_t max_uses_per_window, uint64_t round, int32_t layer,
                          uint32_t* seq32, uint32_t* use32)
{
    FormhpXchgEndpoint ep;
    formhp_xchg_endpoint_defaults(&ep);
    ep.counter_base = counter_base;
    ep.layers_per_round = layers_per_round;
    ep.max_uses_per_window = max_uses_per_window;
    formhp_xchg_ids(ep, round, layer, seq32, use32);
}

int formhp_serial_not_older_host(uint32_t a, uint32_t b) { return formhp_serial_not_older(a, b) ? 1 : 0; }

// formhp-peerpipe-1026: the soft-decline encoding of the pre-armed wait (both builds): [0] reason [1] rows [2] chunks [3] ctrl [4] stop
// [5] FORMHP_PEER_ARM_WORDS. formhp_peer_graph.py compares its mirror at load.
int formhp_peer_soft_codes(uint64_t* out, int n)
{
    const uint64_t v[6] = {FORMHP_PEER_SOFT_REASON, FORMHP_PEER_SOFT_ROWS, FORMHP_PEER_SOFT_CHUNKS, FORMHP_PEER_SOFT_CTRL, FORMHP_PEER_SOFT_STOP,
                           FORMHP_PEER_ARM_WORDS};
    if (n < 6) return -1;
    for (int i = 0; i < 6; ++i) out[i] = v[i];
    return 6;
}

// formhp-ackevent-1107: capability + constants of the kernel's idle control event: [0] FORMHP_PEER_ARM_EVENT_SHIFT (the bit of arm[1] that arms it)
// [1] FORMHP_PEER_IDLE_CTRL_MAGIC (the HDR slot value of its exit). A library without this symbol has no event: Python's tick release stays.
int formhp_peer_idle_ctrl_event(uint64_t* out, int n)
{
    if (n < 2) return -1;
    out[0] = FORMHP_PEER_ARM_EVENT_SHIFT;
    out[1] = FORMHP_PEER_IDLE_CTRL_MAGIC;
    return 2;
}

// formhp-v100ack-1111: capability of the SECOND opt-in bit of the idle control event: [0] FORMHP_PEER_ARM_PREPARE_SHIFT -- with this bit of
// arm[1] set (armed by the V100 peer only; the 3080s arm the event bit alone), a pending PREPARE is due in the idle spin itself: an idle V100
// starts the swap job on the record's ARRIVAL (ack at the job's end, unchanged) instead of at the next request. A library WITHOUT this symbol
// has no bit: the old rule (PREPARE applied at the next round start) stays.
int formhp_peer_idle_prepare_bit(uint64_t* out, int n)
{
    if (n < 1) return -1;
    out[0] = FORMHP_PEER_ARM_PREPARE_SHIFT;
    return 1;
}

// nemochonk-1222: this library's armed waits read a record's round stamp (formhp_peer_ctrl_held); named at the attach (formhp_peer_graph). An instrument:
// without it such a round is given up and served again behind a blind arm -- slower, never wrong.
int formhp_peer_ctrl_stamp(void) { return 1; }

// formhp-peerdev-1026: ABI table of the peer endpoint (both builds: the CUDA library and the host simulation). The Python loader
// (formhp_peer_graph.py) refuses a ctypes mirror that disagrees. [0] sizeof [1] offsetof deadline_ns [2] offsetof counter_base
// [3] offsetof seat [4] FORMHP_PEER_WAIT_THREADS [5] FORMHP_PEER_PUT_THREADS [6] FORMHP_PEER_DSTATE_HDR
// formhp-d2d-1029 (FORMHP-PEERPUTGRID): [0] threads [1] blocks max [2] control words (both builds)
int formhp_peer_putgrid_abi(uint64_t* out, int n)
{
    const uint64_t v[3] = {FORMHP_PEER_PUTGRID_THREADS, FORMHP_PEER_PUTGRID_BLOCKS_MAX, FORMHP_PEER_PUTGRID_CTL_WORDS};
    if (n < 3) return -1;
    for (int i = 0; i < 3; ++i) out[i] = v[i];
    return 3;
}

// formhp-peerchain-1029 (FORMHP-PEERCLS): ABI of the classify struct (both builds). [0] sizeof [1] offsetof wts_out [2] offsetof num_experts
// [3] offsetof my_tier. LA12g A3: [4] FORMHP_PEER_CLS_MAX_TIERS (the lanes the struct's n_tiers may name; a library without the fifth word knows four) -- asked with n >= 5
int formhp_peer_cls_abi(uint64_t* out, int n)
{
    const uint64_t v[5] = {sizeof(FormhpPeerClassify), offsetof(FormhpPeerClassify, wts_out), offsetof(FormhpPeerClassify, num_experts),
                           offsetof(FormhpPeerClassify, my_tier), (uint64_t) FORMHP_PEER_CLS_MAX_TIERS};
    if (n < 4) return -1;
    const int m = n >= 5 ? 5 : 4;
    for (int i = 0; i < m; ++i) out[i] = v[i];
    return m;
}

// formhp-v100pfkern-1109: ABI table of the prefill piece's endpoint (both builds). The Python mirror (formhp_v100_pfkern.py) refuses a layout that
// disagrees. [0] sizeof [1] offsetof pf_state [2] offsetof req_slot_stride [3] offsetof consume_in_put [4] offsetof compact [5] FORMHP_PF_STATE_WORDS
// [6] FORMHP_PEER_WAIT_THREADS [7] FORMHP_PEER_PUT_THREADS
int formhp_peer_pf_abi(uint64_t* out, int n)
{
    const uint64_t v[8] = {sizeof(FormhpPeerPfEndpoint), offsetof(FormhpPeerPfEndpoint, pf_state), offsetof(FormhpPeerPfEndpoint, req_slot_stride),
                           offsetof(FormhpPeerPfEndpoint, consume_in_put), offsetof(FormhpPeerPfEndpoint, compact), FORMHP_PF_STATE_WORDS,
                           FORMHP_PEER_WAIT_THREADS, FORMHP_PEER_PUT_THREADS};
    if (n < 8) return -1;
    for (int i = 0; i < 8; ++i) out[i] = v[i];
    return 8;
}

int formhp_peer_abi(uint64_t* out, int n)
{
    const uint64_t v[7] = {sizeof(FormhpPeerEndpoint), offsetof(FormhpPeerEndpoint, deadline_ns), offsetof(FormhpPeerEndpoint, counter_base),
                           offsetof(FormhpPeerEndpoint, seat), FORMHP_PEER_WAIT_THREADS, FORMHP_PEER_PUT_THREADS, FORMHP_PEER_DSTATE_HDR};
    if (n < 7) return -1;
    for (int i = 0; i < 7; ++i) out[i] = v[i];
    return 7;
}

#ifndef FORMHP_HOST_SIM
// ABI table: the Python loader (formhp_graph_ops.py) refuses a ctypes mirror that disagrees with the compiled layout.
// [0] sizeof(FormhpDoorEndpoint) [1] sizeof(FormhpXchgEndpoint) [2] offsetof(FormhpXchgEndpoint, deadline_ns) [3] offsetof(.., counter_base)
// [4] offsetof(FormhpDoorEndpoint, deadline_ns) [5] offsetof(FormhpDoorEndpoint, trace) [6] FORMHP_XCHG_UNROLL_MAX [7] FORMHP_XCHG_WAIT_THREADS
int formhp_graph_abi(uint64_t* out, int n)
{
    const uint64_t v[8] = {sizeof(FormhpDoorEndpoint), sizeof(FormhpXchgEndpoint), offsetof(FormhpXchgEndpoint, deadline_ns),
                           offsetof(FormhpXchgEndpoint, counter_base), offsetof(FormhpDoorEndpoint, deadline_ns),
                           offsetof(FormhpDoorEndpoint, trace), FORMHP_XCHG_UNROLL_MAX, FORMHP_XCHG_WAIT_THREADS};
    if (n < 8) return -1;
    for (int i = 0; i < 8; ++i) out[i] = v[i];
    return 8;
}

#endif  // FORMHP_HOST_SIM

}  // extern "C"

// v100-1225 (FORMHP-ROUND-TALLY): who computed which expert of which row, in a recorded round
#include "formhp_round_tally.cuh"
