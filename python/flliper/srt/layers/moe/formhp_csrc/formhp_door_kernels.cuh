// SPDX-License-Identifier: Apache-2.0
// Form B spin-door: the one-block kernels (WP15 part A). The kernels come from exactly ONE translation unit (formhp_door_kernels.cu); a
// second TU may take the device bodies only (#define FORMHP_DOOR_BODIES_ONLY: formhp_xchg_kernels.cu, the fused put+door, devdraft-c-1028);
// the endpoint struct and all device functions live in formhp_door_device.cuh. Design/protocol notes are at the top of that file.
//
//   producer P = the host card's captured decode graph. Per MoE layer, in this order, all one-block kernels:
//     formhp_door_store_kernel      payload rows, trailer, release fence, REQ = seq        (design s3')
//     ... host tier compute on the same stream ...
//     formhp_door_wait_kernel       spin on DONE >= seq (deadline, abort), check trailer   (design s7)
//     formhp_door_copy_resp_kernel  response rows -> device (zero rows when aborted)
//   (formhp-o-1025: wait + copy may be ONE kernel, formhp_door_wait_copy_kernel, the default; the copy pulls with unroll-deep MLP)
//   and once at the end of the round formhp_round_advance_kernel (the round counter lives in VRAM: the same captured graph
//   is replayed every round, so seq = round*layers+layer+1 cannot be baked at capture).
//   A peer card's replay loop is the CONSUMER: the same wait kernel with role CONSUMER, then formhp_door_respond_kernel.
#ifndef FORMHP_DOOR_KERNELS_CUH
#define FORMHP_DOOR_KERNELS_CUH

#include "formhp_door_device.cuh"

// ---------------------------------------------------------------------------------------------------------------
// kernels
// ---------------------------------------------------------------------------------------------------------------
// One block, FORMHP_DOOR_STORE_THREADS threads. Publishes this layer's request: x rows (bf16), masked ids, weights,
// trailer (n_rows, stamp = seq), release, REQ = seq. Skips everything when the graph is already aborted.
// (Basalt doorbell_publish_value_kernel: copy, __threadfence_system, __syncthreads, one store of the sequence word.)
// (formhp-peerpipe-1026: the body is a device function so the credit variant below runs the identical store after its settle step.)
__device__ __forceinline__ void formhp_door_store_body(const FormhpDoorEndpoint& ep, const uint4* __restrict__ x, const int32_t* __restrict__ ids,
                                                       const float* __restrict__ w, int32_t n_rows, int32_t layer)
{
    __shared__ formhp_u64 s_seq;
    __shared__ int s_skip;
    if (threadIdx.x == 0) {
        formhp_trace(ep, layer, FORMHP_TRACE_STORE_ENTER, formhp_now_ns());
        volatile formhp_u64* st = ep.d_state;
        formhp_u64 seq = formhp_door_seq(st[FORMHP_DSTATE_ROUND], (formhp_u64) layer, ep.layers_per_round);
        int skip = st[FORMHP_DSTATE_ABORT] != 0ull;
        if (!skip && (n_rows < 0 || (uint32_t) n_rows > ep.geom.max_rows)) {
            formhp_door_abort(ep, FORMHP_ABORT_OVERFLOW, seq, (formhp_u64*) formhp_door_req_word(ep.door), seq, (formhp_u64) n_rows, 0ull);
            skip = 1;
        }
        s_seq = seq;
        s_skip = skip;
    }
    __syncthreads();
    if (s_skip) return;
    const formhp_u64 seq = s_seq;
    uint8_t* slot = ep.door + formhp_geom_req_slot_off(&ep.geom, seq);
    const uint32_t x_words = (uint32_t) n_rows * ep.geom.hidden / 2u;  // bf16 pairs; hidden is even (host launcher checks)
    const uint32_t x_vec = x_words / 4u;
    for (uint32_t i = threadIdx.x; i < x_vec; i += blockDim.x) formhp_st_wt_v4(slot + 16u * i, x[i]);
    for (uint32_t i = 4u * x_vec + threadIdx.x; i < x_words; i += blockDim.x)
        formhp_st_wt_u32(slot + 4u * i, ((const uint32_t*) x)[i]);
    uint8_t* ids_dst = slot + formhp_geom_req_ids_off(&ep.geom);
    uint8_t* w_dst = slot + formhp_geom_req_w_off(&ep.geom);
    const uint32_t n_ids = (uint32_t) n_rows * ep.geom.topk;
    for (uint32_t i = threadIdx.x; i < n_ids; i += blockDim.x) {
        formhp_st_wt_u32(ids_dst + 4u * i, (uint32_t) ids[i]);
        formhp_st_wt_u32(w_dst + 4u * i, __float_as_uint(w[i]));
    }
    if (threadIdx.x == 0) {
        formhp_u64* trailer = (formhp_u64*) (slot + formhp_geom_req_trailer_off(&ep.geom));
        formhp_st_relaxed_sys(trailer + FORMHP_TRAILER_NROWS_WORD, (formhp_u64) n_rows);
        formhp_st_relaxed_sys(trailer + FORMHP_TRAILER_STAMP_WORD, seq);
    }
#if FORMHP_STORE_FENCE_ALL_THREADS
    __threadfence_system();
#endif
    __syncthreads();
    if (threadIdx.x == 0) {
        formhp_st_release_sys(formhp_door_req_word(ep.door), seq);  // payload -> release -> flag
        formhp_trace(ep, layer, FORMHP_TRACE_REQ_STORED, formhp_now_ns());
    }
}

#ifndef FORMHP_DOOR_BODIES_ONLY  // formhp-devdraft-c-1028: a second TU takes the device bodies only (fused put+door)
__global__ void formhp_door_store_kernel(FormhpDoorEndpoint ep, const uint4* __restrict__ x, const int32_t* __restrict__ ids,
                                         const float* __restrict__ w, int32_t n_rows, int32_t layer)
{
    formhp_door_store_body(ep, x, ids, w, n_rows, layer);
}
#endif

// One block, ONE thread (launch <<<1, 1>>>). Waits for this layer's flag and checks the slot trailer. Producer role: spin
// on DONE >= seq (release word REQ, timeout reason DEADLINE_DONE, trailer = response slot, expect_rows = rows sent).
// Consumer role (peer replay loop): spin on REQ >= seq (release word DONE, DEADLINE_REQ, trailer = request slot).
// Result in d_state: LAST_CODE (FORMHP_WAIT_*), LAST_VALUE, WAIT_NS, SEQ; ABORT is set (sticky) on any abort/release.
// A stamp != seq, a flag value != seq (skipped request), n_rows over the slot or != expect_rows aborts with PROTOCOL/OVERFLOW.
__device__ __forceinline__ void formhp_door_wait_body(const FormhpDoorEndpoint& ep, int32_t role, int32_t layer, int32_t expect_rows)
{
    volatile formhp_u64* st = ep.d_state;
    if (st[FORMHP_DSTATE_ABORT] != 0ull) return;  // already aborted: drain without touching the door
    const formhp_u64 seq = formhp_door_seq(st[FORMHP_DSTATE_ROUND], (formhp_u64) layer, ep.layers_per_round);
    const bool producer = role == FORMHP_ROLE_PRODUCER;
    formhp_u64* word = producer ? formhp_door_done_word(ep.door) : formhp_door_req_word(ep.door);
    formhp_u64* release = producer ? formhp_door_req_word(ep.door) : formhp_door_done_word(ep.door);
    const formhp_u64 reason = producer ? FORMHP_ABORT_DEADLINE_DONE : FORMHP_ABORT_DEADLINE_REQ;
    formhp_u64 v = 0, elapsed = 0, late = 0;
#ifndef FORMHP_DOOR_DONE_FOLLOWS_BEAT
#define FORMHP_DOOR_DONE_FOLLOWS_BEAT 1  /* formhp-cpucold2: the producer's DONE wait outlives the deadline while the poller beats */
#endif
    const formhp_u64* alive = (producer && FORMHP_DOOR_DONE_FOLLOWS_BEAT) ? (const formhp_u64*) formhp_door_beat_word(ep.door) : nullptr;
    // formhp-bootwindow-1220: never below the boot window's floor (d_state[FORMHP_DSTATE_DEADLINE_NS], 0 outside the window)
    const int rc = formhp_wait_ge(ep, word, seq, formhp_boot_floor(ep.deadline_ns, (const formhp_u64*) st), &v, &elapsed, alive, &late);
    if (late != 0ull) st[FORMHP_DSTATE_LATE] = st[FORMHP_DSTATE_LATE] + late;  // read by the host one round late (FORMHP-DOOR-LATE)
    st[FORMHP_DSTATE_LAST_CODE] = (formhp_u64) rc;
    st[FORMHP_DSTATE_LAST_VALUE] = v;
    st[FORMHP_DSTATE_WAIT_NS] = elapsed;
    st[FORMHP_DSTATE_SEQ] = seq;
    if (rc == FORMHP_WAIT_TIMEOUT) {
        formhp_door_abort(ep, reason, seq, release, seq, v, elapsed);
        return;
    }
    if (rc == FORMHP_WAIT_ABORTED) {
        st[FORMHP_DSTATE_ABORT] = formhp_local_abort_word(ep);  // leave; publish nothing
        return;
    }
    // rc == OK: the payload is valid only if the flag value is exactly this seq and the slot trailer carries its stamp
    const uint8_t* trailer_p = ep.door + (producer ? formhp_geom_resp_slot_off(&ep.geom, seq) + formhp_geom_resp_trailer_off(&ep.geom)
                                                   : formhp_geom_req_slot_off(&ep.geom, seq) + formhp_geom_req_trailer_off(&ep.geom));
    const formhp_u64* trailer = (const formhp_u64*) trailer_p;
    const formhp_u64 n_rows = formhp_ld_relaxed_sys(trailer + FORMHP_TRAILER_NROWS_WORD);
    const formhp_u64 stamp = formhp_ld_relaxed_sys(trailer + FORMHP_TRAILER_STAMP_WORD);
    if (v != seq || stamp != seq) {
        formhp_door_abort(ep, FORMHP_ABORT_PROTOCOL, seq, release, seq, v, elapsed);
    } else if (n_rows > ep.geom.max_rows) {
        formhp_door_abort(ep, FORMHP_ABORT_OVERFLOW, seq, release, seq, n_rows, elapsed);
    } else if (expect_rows >= 0 && n_rows != (formhp_u64) expect_rows) {
        formhp_door_abort(ep, FORMHP_ABORT_PROTOCOL, seq, release, seq, n_rows, elapsed);
    }
}

// The wait as its own one-thread kernel (the unfused form: wait, then a separate copy kernel).
#ifndef FORMHP_DOOR_BODIES_ONLY  // formhp-devdraft-c-1028: a second TU takes the device bodies only (fused put+door)
__global__ void formhp_door_wait_kernel(FormhpDoorEndpoint ep, int32_t role, int32_t layer, int32_t expect_rows)
{
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    formhp_trace(ep, layer, FORMHP_TRACE_WAIT_ENTER, formhp_now_ns());
    formhp_door_wait_body(ep, role, layer, expect_rows);
    formhp_trace(ep, layer, FORMHP_TRACE_WAIT_OK, formhp_now_ns());
}
#endif

// One block, FORMHP_DOOR_STORE_THREADS threads. CONSUMER role on a GPU (peer card replay loop): publishes this layer's
// response, the mirror image of the store kernel: f32 rows -> response slot, trailer (n_rows, stamp = seq), release,
// DONE = seq. The consumer keeps its OWN round counter in its own d_state. Skips everything when its graph is aborted.
#ifndef FORMHP_DOOR_BODIES_ONLY  // formhp-devdraft-c-1028: a second TU takes the device bodies only (fused put+door)
__global__ void formhp_door_respond_kernel(FormhpDoorEndpoint ep, const float4* __restrict__ rows, int32_t n_rows, int32_t layer)
{
    __shared__ formhp_u64 s_seq;
    __shared__ int s_skip;
    if (threadIdx.x == 0) {
        volatile formhp_u64* st = ep.d_state;
        s_seq = formhp_door_seq(st[FORMHP_DSTATE_ROUND], (formhp_u64) layer, ep.layers_per_round);
        s_skip = st[FORMHP_DSTATE_ABORT] != 0ull || n_rows < 0 || (uint32_t) n_rows > ep.geom.max_rows;
    }
    __syncthreads();
    if (s_skip) return;
    const formhp_u64 seq = s_seq;
    uint8_t* slot = ep.door + formhp_geom_resp_slot_off(&ep.geom, seq);
    const uint32_t n4 = (uint32_t) n_rows * ep.geom.hidden / 4u;
    for (uint32_t i = threadIdx.x; i < n4; i += blockDim.x) {
        const float4 f = rows[i];
        formhp_st_wt_v4(slot + 16u * i, make_uint4(__float_as_uint(f.x), __float_as_uint(f.y), __float_as_uint(f.z), __float_as_uint(f.w)));
    }
    if (threadIdx.x == 0) {
        formhp_u64* trailer = (formhp_u64*) (slot + formhp_geom_resp_trailer_off(&ep.geom));
        formhp_st_relaxed_sys(trailer + FORMHP_TRAILER_NROWS_WORD, (formhp_u64) n_rows);
        formhp_st_relaxed_sys(trailer + FORMHP_TRAILER_STAMP_WORD, seq);
    }
#if FORMHP_STORE_FENCE_ALL_THREADS
    __threadfence_system();
#endif
    __syncthreads();
    if (threadIdx.x == 0) formhp_st_release_sys(formhp_door_done_word(ep.door), seq);
}
#endif

// Response rows (f32) -> dst (device), pulled from the mapped mailbox over PCIe. When the graph is aborted the rows are zero-filled
// (deterministic, never read from the mailbox) and the host replaces the round. (Basalt remote_expert_opt.cu copy_cpu_rows: uncached
// reads of the mapped rows, zero when skipped.)
//
// WHY MLP (formhp-o-1025): a PCIe read of host memory costs ~1-2 us round trip whatever its size. The WP15 copy did ONE 16 B load per
// thread per loop trip and used the result at once, so an 8-row response (80 KiB = 5120 x 16 B) over 256 threads was 20 serialised
// round trips = 20-40 us per layer, the bulk of the 52 us "door floor". Here every thread first ISSUES `unroll` independent loads
// (asm volatile keeps their order, but a load only stalls at its first USE) and only then stores; unroll x threads x 16 B = 80 KiB
// per trip with the defaults (10 x 512), i.e. the whole response in one round trip (or a few, if the SM's request queue is shorter).
#define FORMHP_COPY_ROWS_BODY                                                                                                       \
    volatile formhp_u64* st = ep.d_state;                                                                                           \
    const formhp_u64 seq = formhp_door_seq(st[FORMHP_DSTATE_ROUND], (formhp_u64) layer, ep.layers_per_round);                      \
    const bool aborted = st[FORMHP_DSTATE_ABORT] != 0ull;                                                                           \
    const uint4* src = (const uint4*) (ep.door + formhp_geom_resp_slot_off(&ep.geom, seq));                                         \
    const uint32_t n4 = (uint32_t) n_rows * ep.geom.hidden / 4u; /* f32 x 4 per 16 B; hidden % 4 == 0 (host launcher checks) */      \
    const uint32_t nt = blockDim.x;                                                                                                 \
    const uint32_t u = (unroll < 1) ? 1u : (unroll > FORMHP_DOOR_COPY_UNROLL_MAX ? (uint32_t) FORMHP_DOOR_COPY_UNROLL_MAX : (uint32_t) unroll); \
    for (uint32_t base = 0; base < n4; base += nt * u) {                                                                            \
        uint4 v[FORMHP_DOOR_COPY_UNROLL_MAX];                                                                                       \
        _Pragma("unroll") for (int j = 0; j < FORMHP_DOOR_COPY_UNROLL_MAX; ++j) {                                                   \
            const uint32_t idx = base + (uint32_t) j * nt + threadIdx.x;                                                            \
            v[j] = make_uint4(0u, 0u, 0u, 0u);                                                                                      \
            if (!aborted && (uint32_t) j < u && idx < n4) v[j] = formhp_ld_cv_v4(src + idx);                                        \
        }                                                                                                                           \
        _Pragma("unroll") for (int j = 0; j < FORMHP_DOOR_COPY_UNROLL_MAX; ++j) {                                                   \
            const uint32_t idx = base + (uint32_t) j * nt + threadIdx.x;                                                            \
            if ((uint32_t) j < u && idx < n4)                                                                                       \
                dst[idx] = make_float4(__uint_as_float(v[j].x), __uint_as_float(v[j].y), __uint_as_float(v[j].z), __uint_as_float(v[j].w)); \
        }                                                                                                                           \
    }

// One block, blockDim <= FORMHP_DOOR_COPY_THREADS_MAX threads. After a passed wait (separate kernel): see FORMHP_COPY_ROWS_BODY.
#ifndef FORMHP_DOOR_BODIES_ONLY  // formhp-devdraft-c-1028: a second TU takes the device bodies only (fused put+door)
__global__ void __launch_bounds__(FORMHP_DOOR_COPY_THREADS_MAX) formhp_door_copy_resp_kernel(FormhpDoorEndpoint ep, int32_t layer, float4* __restrict__ dst,
                                                                                            int32_t n_rows, int32_t unroll)
{
    FORMHP_COPY_ROWS_BODY
    __syncthreads();
    if (threadIdx.x == 0) formhp_trace(ep, layer, FORMHP_TRACE_COPY_END, formhp_now_ns());
}
#endif

// FUSED: one block does the wait (thread 0 spins exactly like formhp_door_wait_kernel: ONE spinning thread, one block, own deadline,
// so no co-residency demand) and then the whole block pulls the response. Saves one kernel boundary per layer (~2-3 us in a graph) and
// starts the first response load the moment the flag is seen. The aborted/zero-fill path is the same: rows are zeroed when the wait
// ended in an abort. Producer role only (the response copy exists only on P).
#ifndef FORMHP_DOOR_BODIES_ONLY  // formhp-devdraft-c-1028: a second TU takes the device bodies only (fused put+door)
__global__ void __launch_bounds__(FORMHP_DOOR_COPY_THREADS_MAX) formhp_door_wait_copy_kernel(FormhpDoorEndpoint ep, int32_t layer, int32_t expect_rows,
                                                                                             float4* __restrict__ dst, int32_t n_rows, int32_t unroll)
{
    if (threadIdx.x == 0) {
        formhp_trace(ep, layer, FORMHP_TRACE_WAIT_ENTER, formhp_now_ns());
        formhp_door_wait_body(ep, FORMHP_ROLE_PRODUCER, layer, expect_rows);
        formhp_trace(ep, layer, FORMHP_TRACE_WAIT_OK, formhp_now_ns());
    }
    __syncthreads();  // thread 0's acquire (and its writes of d_state) are ordered before every thread's loads below
    FORMHP_COPY_ROWS_BODY
    __syncthreads();
    if (threadIdx.x == 0) formhp_trace(ep, layer, FORMHP_TRACE_COPY_END, formhp_now_ns());
}
#endif

// ---------------------------------------------------------------------------------------------------------------
// formhp-peerpipe-1026 (D2a): wait on the CPU tier only when the layer HAS CPU-tier entries (Basalt dec_moe: "waits only where the
// layer has entries"). The door stays lockstep (one slot, REQ = seq every layer, the poller answers an empty request in microseconds);
// what moves is the PRODUCER's DONE wait of an empty layer: it is deferred into the next layer's store (the credit before the slot is
// overwritten), where it is long satisfied -- so an empty CPU tier costs no spin on the critical path. The last layer of a round is
// never deferred (a round ends with the door settled; an eager round in between finds the classic state).
//   door_ctl: VRAM u64[FORMHP_DOOR_CTL_WORDS] of the backend: [0] = layer + 1 of the deferred DONE wait (0 = none), [1] = its rows.
// ---------------------------------------------------------------------------------------------------------------
#define FORMHP_DOOR_CTL_WORDS 2

// v100-1224 (FORMHP-DOOR-EARLY). The answer a put off wait asks for has been there since the layer before, but asking takes two trips over the bus, one behind the other: the flag, and only behind it the
// slot's trailer. On the Qwen (start 16, 24.12.2026, GRAPHCLOCK put_confirm / put_own) that was 3.1 us of the put's lead in 47 of 48 layers, with everybody waiting for the put. So the put's leader asks for
// both at its first step and goes on counting its lookups; where the settle comes, they are in.
//
// Nothing but these three words is read early: the answer of such a layer has no rows anybody reads (its share is zero by definition), and a layer with CPU lookups is waited for by the window's tail as
// ever. They count only if all three are THIS answer's. The flag is the consumer's last write, behind rows and stamp and behind its last look at the request, and each number occurs once: a flag that
// reads as this number was read after all of that, whenever the other two were. A trailer read too early then still carries the slot's last stamp and is refused, and so is a stamp without its flag (the
// test lets the consumer write between any two of the reads, in any order of them). Everything refused goes the way of before from its first look, with its deadline and its verdicts.
struct FormhpDoorEarly {
    alignas(16) formhp_u64 done[2];     // the 16 bytes that begin with the flag
    alignas(16) formhp_u64 trailer[2];  // (n_rows, stamp)
    formhp_u64 seq, rows;               // whose answer was asked for (0: nobody's), the rows sent with it
};
__device__ __forceinline__ void formhp_door_settle_ask(const FormhpDoorEndpoint& ep, const formhp_u64* door_ctl, FormhpDoorEarly* e)
{
    e->seq = 0ull;
#if FORMHP_CAN_ASK
    if ((ep.how & FORMHP_DOOR_HOW_ASK_LATE) != 0u) return;
    const volatile formhp_u64* ctl = door_ctl;
    const volatile formhp_u64* st = ep.d_state;
    const formhp_u64 pend = ctl[0], rows = ctl[1], round = st[FORMHP_DSTATE_ROUND], over = st[FORMHP_DSTATE_ABORT];
    if (pend == 0ull || over != 0ull) return;
    const formhp_u64 seq = formhp_door_seq(round, pend - 1ull, ep.layers_per_round);
    static_assert(FORMHP_TRAILER_NROWS_WORD == 0 && FORMHP_TRAILER_STAMP_WORD == 1 && FORMHP_DOOR_OFF_DONE % 16 == 0 && FORMHP_DOOR_LINE_BYTES % 16 == 0, "both lie on the 16-byte grid of a door on its own page");
    formhp_ask_16(e->done, formhp_door_done_word(ep.door));
    formhp_ask_16(e->trailer, ep.door + formhp_geom_resp_slot_off(&ep.geom, seq) + formhp_geom_resp_trailer_off(&ep.geom));
    e->rows = rows;
    e->seq = seq;
#endif
}

// thread 0: the deferred DONE wait of the previous layer, if any (the same wait body: deadline, heartbeat, trailer, abort). ``e``: what the same thread asked for beforehand.
__device__ __forceinline__ void formhp_door_settle(const FormhpDoorEndpoint& ep, formhp_u64* door_ctl, const FormhpDoorEarly* e = nullptr)
{
    volatile formhp_u64* ctl = door_ctl;
#if FORMHP_CAN_ASK
    if (e != nullptr && e->seq != 0ull) {
        formhp_asked_wait();
        const volatile FormhpDoorEarly* in = e;
        const formhp_u64 seq = in->seq, n_rows = in->trailer[FORMHP_TRAILER_NROWS_WORD];
#if defined(FORMHP_DOOR_EARLY_MUTANT) && FORMHP_DOOR_EARLY_MUTANT == 1
        if (in->done[0] == seq && n_rows <= ep.geom.max_rows) {  // MUTANT (CPU tests only): the stamp is not looked at
#elif defined(FORMHP_DOOR_EARLY_MUTANT) && FORMHP_DOOR_EARLY_MUTANT == 2
        if (in->trailer[FORMHP_TRAILER_STAMP_WORD] == seq && n_rows == in->rows) {  // MUTANT (CPU tests only): the flag is not looked at
#else
        if (in->done[0] == seq && in->trailer[FORMHP_TRAILER_STAMP_WORD] == seq && n_rows == in->rows && n_rows <= ep.geom.max_rows) {
#endif
            volatile formhp_u64* st = ep.d_state;  // what the wait body leaves behind
            ctl[0] = 0ull;
            st[FORMHP_DSTATE_LAST_CODE] = (formhp_u64) FORMHP_WAIT_OK;
            st[FORMHP_DSTATE_LAST_VALUE] = seq;
            st[FORMHP_DSTATE_WAIT_NS] = 0ull;
            st[FORMHP_DSTATE_SEQ] = seq;
            return;
        }
    }
#endif
    const formhp_u64 pend = ctl[0];
    if (pend == 0ull) return;
    ctl[0] = 0ull;
    formhp_door_wait_body(ep, FORMHP_ROLE_PRODUCER, (int32_t) (pend - 1ull), (int32_t) ctl[1]);
}

// The store with the credit step first (one block, FORMHP_DOOR_STORE_THREADS threads).
#ifndef FORMHP_DOOR_BODIES_ONLY  // formhp-devdraft-c-1028: a second TU takes the device bodies only (fused put+door)
__global__ void formhp_door_store_credit_kernel(FormhpDoorEndpoint ep, const uint4* __restrict__ x, const int32_t* __restrict__ ids,
                                                const float* __restrict__ w, int32_t n_rows, int32_t layer, formhp_u64* door_ctl)
{
    if (threadIdx.x == 0) formhp_door_settle(ep, door_ctl);
    __syncthreads();  // a settle that aborted is seen by the body's own ABORT check
    formhp_door_store_body(ep, x, ids, w, n_rows, layer);
}
#endif

// The fused wait + copy with the skip: n_cold = this layer's distinct CPU-tier experts (GraphStats.cold[layer], written by the window
// prep earlier on the same stream). 0 (and not the last layer, not aborted) = no spin: the wait is deferred (door_ctl), dst is zero-
// filled (the CPU tier's answer for zero lookups IS zero rows, so `total += dst` is unchanged), trace DOOR_SKIPPED = 1.
#ifndef FORMHP_DOOR_BODIES_ONLY  // formhp-devdraft-c-1028: a second TU takes the device bodies only (fused put+door)
__global__ void __launch_bounds__(FORMHP_DOOR_COPY_THREADS_MAX) formhp_door_wait_copy_skip_kernel(FormhpDoorEndpoint ep, int32_t layer, int32_t expect_rows,
                                                                                                  float4* __restrict__ dst, int32_t n_rows, int32_t unroll,
                                                                                                  const long long* n_cold, formhp_u64* door_ctl)
{
    __shared__ int s_defer;
    if (threadIdx.x == 0) {
        formhp_trace(ep, layer, FORMHP_TRACE_WAIT_ENTER, formhp_now_ns());
        volatile formhp_u64* st = ep.d_state;
        const bool defer = n_cold != nullptr && *(const volatile long long*) n_cold == 0ll && (formhp_u64) layer + 1ull < ep.layers_per_round &&
                           st[FORMHP_DSTATE_ABORT] == 0ull;
        if (defer) {
            volatile formhp_u64* ctl = door_ctl;
            ctl[1] = (formhp_u64) expect_rows;
            ctl[0] = (formhp_u64) layer + 1ull;
        } else {
            formhp_door_wait_body(ep, FORMHP_ROLE_PRODUCER, layer, expect_rows);
        }
        s_defer = defer ? 1 : 0;
        formhp_trace(ep, layer, FORMHP_TRACE_WAIT_OK, formhp_now_ns());
        formhp_trace(ep, layer, FORMHP_TRACE_DOOR_SKIPPED, defer ? 1ull : 0ull);
    }
    __syncthreads();
    if (s_defer) {
        const uint32_t n4 = (uint32_t) n_rows * ep.geom.hidden / 4u;
        for (uint32_t i = threadIdx.x; i < n4; i += blockDim.x) dst[i] = make_float4(0.f, 0.f, 0.f, 0.f);
    } else {
        FORMHP_COPY_ROWS_BODY
    }
    __syncthreads();
    if (threadIdx.x == 0) formhp_trace(ep, layer, FORMHP_TRACE_COPY_END, formhp_now_ns());
}
#endif

// ---------------------------------------------------------------------------------------------------------------
// formhp-fenster-1027 (DOOR-ROWS): the door's tail as ONE kernel -- wait, read only the rows that can be non-zero, add, cast.
//
// formb75 (bs2, 16 verify rows): the window's `add` term was 2.76 ms (57 us a layer); after the CPU's DONE the 5090 copied ALL
// n_rows x hidden f32 of the response (16 x 2560 x 4 B = 160 KiB) over PCIe into a resp tensor (one block), then ran
// total.add_(resp) and total.to(bf16) as two more kernels. The CPU tier writes +0.0f into every row WITHOUT a CPU-tier lookup
// (formhp_nvfp4_avx2.cpp tier_run: "a row without a CPU expert is written 0"), and which rows have one is known on the device:
// cpu_slots[r][j] >= 0 (the very ids the door request carried; the poller skips exactly the ids < 0). With ~1.8 distinct cold
// experts a layer only a few of the 16 rows have one. So: thread 0 waits exactly like formhp_door_wait_copy_skip_kernel (same defer
// of an empty layer, same abort), the block reads ONLY the flagged rows (uncached, `unroll` loads in flight per thread), every other
// element gets `+ 0.0f` (bit-equal to adding the zero row the CPU wrote, -0.0 included), the sum goes into total in place (the eager
// order: host + peers, then the CPU tier) and -- when out is given -- the bf16 output row is written with torch's own device
// conversion (__float2bfloat16, what c10::BFloat16(float) uses on sm_80+). An aborted graph adds zeros (the old zero-filled resp).
// ---------------------------------------------------------------------------------------------------------------
/* n_rows bound of the row mask (the door slot holds geom.max_rows <= this; the launcher checks). formhp-sitze16-1110 (review A2): ONE source with the host's row cap,
   formhp_rows.DOOR_ADAPTER_MAX_ROWS -- every build passes it as -DFORMHP_DOOR_ROWS_MAX=<that number> (the Makefile's DOOR_ROWS_MAX=, build_graph_library, the V100 peer's nvcc).
   The literal below is only the fall-back of a direct build (tests, JIT of a single TU); a test pins it equal to the Python source. It was 64: at 16 seats (128 rows) the
   DOOR-ROWS, TAIL and PUTGRID self-tests failed and every bucket ran unfused. */
#ifndef FORMHP_DOOR_ROWS_MAX
#define FORMHP_DOOR_ROWS_MAX 256
#endif

#ifdef FORMHP_HOST_SIM
inline uint16_t formhp_f32_to_bf16_bits(float f)  // c10 round_to_nearest_even (the CPU tests compare with torch on the CPU)
{
    uint32_t b;
    std::memcpy(&b, &f, 4);
    if (f != f) return (uint16_t) 0x7FC0u;
    b += 0x7FFFu + ((b >> 16) & 1u);
    return (uint16_t) (b >> 16);
}
#else
#include <cuda_bf16.h>
__device__ __forceinline__ uint16_t formhp_f32_to_bf16_bits(float f) { return __bfloat16_as_ushort(__float2bfloat16(f)); }
#endif

// The add body (also the boot self-test's): s_row[r] != 0 = row r is read from src; n_rows <= FORMHP_DOOR_ROWS_MAX, hidden % 4 == 0.
__device__ __forceinline__ void formhp_door_add_rows_body(const uint4* __restrict__ src, const int* s_row, float4* __restrict__ total,
                                                          uint2* __restrict__ out, int32_t n_rows, uint32_t hidden, int32_t unroll)
{
    const uint32_t per_row = hidden / 4u;
    const uint32_t n4 = (uint32_t) n_rows * per_row;
    const uint32_t nt = blockDim.x;
    const uint32_t u = (unroll < 1) ? 1u : (unroll > FORMHP_DOOR_COPY_UNROLL_MAX ? (uint32_t) FORMHP_DOOR_COPY_UNROLL_MAX : (uint32_t) unroll);
    for (uint32_t base = 0; base < n4; base += nt * u) {
        uint4 v[FORMHP_DOOR_COPY_UNROLL_MAX];
        _Pragma("unroll") for (int j = 0; j < FORMHP_DOOR_COPY_UNROLL_MAX; ++j) {
            const uint32_t idx = base + (uint32_t) j * nt + threadIdx.x;
            v[j] = make_uint4(0u, 0u, 0u, 0u);  // +0.0f: the CPU tier's value of a row without a CPU-tier lookup
            if ((uint32_t) j < u && idx < n4 && s_row[idx / per_row] != 0) v[j] = formhp_ld_cv_v4(src + idx);
        }
        _Pragma("unroll") for (int j = 0; j < FORMHP_DOOR_COPY_UNROLL_MAX; ++j) {
            const uint32_t idx = base + (uint32_t) j * nt + threadIdx.x;
            if ((uint32_t) j < u && idx < n4) {
                float4 t = total[idx];
                t.x = t.x + __uint_as_float(v[j].x);
                t.y = t.y + __uint_as_float(v[j].y);
                t.z = t.z + __uint_as_float(v[j].z);
                t.w = t.w + __uint_as_float(v[j].w);
                total[idx] = t;
                if (out != nullptr)
                    out[idx] = make_uint2((uint32_t) formhp_f32_to_bf16_bits(t.x) | ((uint32_t) formhp_f32_to_bf16_bits(t.y) << 16),
                                          (uint32_t) formhp_f32_to_bf16_bits(t.z) | ((uint32_t) formhp_f32_to_bf16_bits(t.w) << 16));
            }
        }
    }
}

// row r is flagged iff any cpu_slots[r][j] >= 0 (and the rows are to be read at all)
__device__ __forceinline__ void formhp_door_row_mask(int* s_row, const int32_t* __restrict__ cpu_slots, int32_t topk, int32_t n_rows, bool read)
{
    for (int32_t r = (int32_t) threadIdx.x; r < n_rows; r += (int32_t) blockDim.x) {
        int any = 0;
        if (read)
            for (int32_t j = 0; j < topk; ++j) any |= cpu_slots[(size_t) r * (size_t) topk + (size_t) j] >= 0 ? 1 : 0;
        s_row[r] = any;
    }
}

#ifndef FORMHP_DOOR_BODIES_ONLY  // formhp-devdraft-c-1028: a second TU takes the device bodies only (fused put+door)
__global__ void __launch_bounds__(FORMHP_DOOR_COPY_THREADS_MAX) formhp_door_wait_add_rows_kernel(FormhpDoorEndpoint ep, int32_t layer, int32_t expect_rows,
                                                                                                 float4* __restrict__ total, uint2* __restrict__ out,
                                                                                                 const int32_t* __restrict__ cpu_slots, int32_t topk,
                                                                                                 int32_t n_rows, int32_t unroll, const long long* n_cold,
                                                                                                 formhp_u64* door_ctl)
{
    __shared__ int s_defer;
    __shared__ int s_row[FORMHP_DOOR_ROWS_MAX];
    if (threadIdx.x == 0) {
        formhp_trace(ep, layer, FORMHP_TRACE_WAIT_ENTER, formhp_now_ns());
        volatile formhp_u64* st = ep.d_state;
        const bool defer = n_cold != nullptr && *(const volatile long long*) n_cold == 0ll && (formhp_u64) layer + 1ull < ep.layers_per_round &&
                           st[FORMHP_DSTATE_ABORT] == 0ull;
        if (defer) {
            volatile formhp_u64* ctl = door_ctl;
            ctl[1] = (formhp_u64) expect_rows;
            ctl[0] = (formhp_u64) layer + 1ull;
        } else {
            formhp_door_wait_body(ep, FORMHP_ROLE_PRODUCER, layer, expect_rows);
        }
        s_defer = defer ? 1 : 0;
        formhp_trace(ep, layer, FORMHP_TRACE_WAIT_OK, formhp_now_ns());
        formhp_trace(ep, layer, FORMHP_TRACE_DOOR_SKIPPED, defer ? 1ull : 0ull);
    }
    __syncthreads();  // thread 0's acquire (and its writes of d_state) are ordered before every thread's loads below
    volatile formhp_u64* st = ep.d_state;
    const formhp_u64 seq = formhp_door_seq(st[FORMHP_DSTATE_ROUND], (formhp_u64) layer, ep.layers_per_round);
    const bool read = s_defer == 0 && st[FORMHP_DSTATE_ABORT] == 0ull;
    formhp_door_row_mask(s_row, cpu_slots, topk, n_rows, read);
    __syncthreads();
    formhp_door_add_rows_body((const uint4*) (ep.door + formhp_geom_resp_slot_off(&ep.geom, seq)), s_row, total, out, n_rows, ep.geom.hidden, unroll);
    __syncthreads();
    if (threadIdx.x == 0) formhp_trace(ep, layer, FORMHP_TRACE_COPY_END, formhp_now_ns());
}
#endif

// Boot self-test of the add body (the one new piece of arithmetic): src = a device response, the row mask from cpu_slots.
#ifndef FORMHP_DOOR_BODIES_ONLY  // formhp-devdraft-c-1028: a second TU takes the device bodies only (fused put+door)
__global__ void __launch_bounds__(FORMHP_DOOR_COPY_THREADS_MAX) formhp_door_add_rows_selftest_kernel(const uint4* __restrict__ src, float4* __restrict__ total,
                                                                                                     uint2* __restrict__ out, const int32_t* __restrict__ cpu_slots,
                                                                                                     int32_t topk, int32_t n_rows, uint32_t hidden, int32_t unroll)
{
    __shared__ int s_row[FORMHP_DOOR_ROWS_MAX];
    formhp_door_row_mask(s_row, cpu_slots, topk, n_rows, true);
    __syncthreads();
    formhp_door_add_rows_body(src, s_row, total, out, n_rows, hidden, unroll);
}
#endif

// LEGACY (WP15 part A), kept only as the A/B baseline of the selftest: one dependent 16 B load per thread per trip.
#ifndef FORMHP_DOOR_BODIES_ONLY  // formhp-devdraft-c-1028: a second TU takes the device bodies only (fused put+door)
__global__ void formhp_door_copy_resp_serial_kernel(FormhpDoorEndpoint ep, int32_t layer, float4* __restrict__ dst, int32_t n_rows)
{
    volatile formhp_u64* st = ep.d_state;
    const formhp_u64 seq = formhp_door_seq(st[FORMHP_DSTATE_ROUND], (formhp_u64) layer, ep.layers_per_round);
    const bool aborted = st[FORMHP_DSTATE_ABORT] != 0ull;
    const uint4* src = (const uint4*) (ep.door + formhp_geom_resp_slot_off(&ep.geom, seq));
    const uint32_t n4 = (uint32_t) n_rows * ep.geom.hidden / 4u;
    for (uint32_t i = threadIdx.x; i < n4; i += blockDim.x) {
        if (aborted) {
            dst[i] = make_float4(0.f, 0.f, 0.f, 0.f);
        } else {
            const uint4 u = formhp_ld_cv_v4(src + i);
            dst[i] = make_float4(__uint_as_float(u.x), __uint_as_float(u.y), __uint_as_float(u.z), __uint_as_float(u.w));
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) formhp_trace(ep, layer, FORMHP_TRACE_COPY_END, formhp_now_ns());
}
#endif

// One thread: end of the round. The round counter is the only per-replay input of the whole door kernel family.
#ifndef FORMHP_DOOR_BODIES_ONLY  // formhp-devdraft-c-1028: a second TU takes the device bodies only (fused put+door)
__global__ void formhp_round_advance_kernel(formhp_u64* d_state)
{
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        volatile formhp_u64* st = d_state;
        if (st[FORMHP_DSTATE_ABORT] == 0ull) st[FORMHP_DSTATE_ROUND] = st[FORMHP_DSTATE_ROUND] + 1ull;
    }
}
#endif

#endif  // FORMHP_DOOR_KERNELS_CUH
