// SPDX-License-Identifier: Apache-2.0
// Form B spin-door: endpoint struct and CUDA device functions (WP15 part A). Header-only, defines NO kernel
// (so a second translation unit may include it; the kernels are in formhp_door_kernels.cuh).
//
// What runs where (design nf-formb-design-1025.md 3.1 s3'/s7, 4.4):
//   producer P = the host card's captured decode graph. Per MoE layer, in this order, all one-block kernels:
//     formhp_door_store_kernel      payload rows, trailer, release fence, REQ = seq        (s3')
//     ... host tier compute on the same stream ...
//     formhp_door_wait_kernel       spin on DONE >= seq (deadline, abort), check trailer   (s7)
//     formhp_door_copy_resp_kernel  response rows -> device (zero rows when aborted)
//   and once at the end of the round formhp_round_advance_kernel (round counter lives in VRAM, because the
//   same captured graph is replayed every round and seq = round*layers+layer+1 cannot be baked at capture).
//   The same wait kernel with role CONSUMER is the peer card's replay-loop wait on REQ.
//
// Protocol (WP6, model-checked): u64 absolute seq, ">=" waits, payload -> release -> flag, acquire after the spin,
// deadline with ONE fresh re-read before any verdict, abort = sticky mirrors + RELEASE_WORD stored only by the
// word's normal writer + diag record whose "published" word is stored last. Op order of formhp_door_abort() is
// the order of DoorModel.ops_for(): claim, other mirrors, own mirror, release, [fence], diag fields, [fence],
// published, [fence].
//
// Graph capture: every kernel is launched <<<1, N>>> with no dynamic shared memory, no cooperative launch, no
// device-side allocation, no host call; the endpoint (by-value kernel parameter, < 4 KiB, static_assert below)
// is baked at capture, only VRAM words (d_state) vary per replay. A spin kernel is ONE block of ONE thread:
// it cannot demand co-residency (the WDSPIN-1023 / MPS wait-cycle lesson of barlink_bar1.py), and it ends by its
// own deadline, never by a neighbour.
//
// PTX used: ld.acquire.sys / ld.relaxed.sys / ld.mmio.relaxed.sys (the last from barlink LA_MMIO),
// st.release.sys / st.relaxed.sys, fence.acq_rel.sys (sm_70+), %globaltimer (ns, same unit as the Python deadline),
// atom.cas.sys via atomicCAS_system (sm_60+; only when claim_mode == FORMHP_CLAIM_ATOMIC).
#ifndef FORMHP_DOOR_DEVICE_CUH
#define FORMHP_DOOR_DEVICE_CUH

#ifndef FORMHP_HOST_SIM
#include <cuda_runtime.h>
#endif
#include <stdint.h>

#include "formhp_door_common.h"

#ifndef FORMHP_STORE_FENCE_ALL_THREADS
// Basalt doorbell_publish_value_kernel fences in every thread before the barrier. 1 = do that (default, safe);
// 0 = rely on bar.sync + the cumulative release of thread 0 (PTX memory model) - A/B on the GPU, see the report.
#define FORMHP_STORE_FENCE_ALL_THREADS 1
#endif

typedef formhp_word_t formhp_u64;

enum FormhpDoorRole { FORMHP_ROLE_PRODUCER = 0, FORMHP_ROLE_CONSUMER = 1 };

// Everything one party needs about one door. All pointers are DEVICE-VISIBLE addresses (cudaHostGetDevicePointer of the
// pinned mailbox; a peer's BAR window for the peer's mirror). Passed by value, captured in the graph.
typedef struct FormhpDoorEndpoint {
    uint8_t* door;                                           // mailbox base (control block + slots)
    formhp_u64* mirrors[FORMHP_ABORT_MAX_PARTICIPANTS];      // abort mirror of participant i (null = absent)
    formhp_u64* d_state;                                     // FORMHP_DSTATE_WORDS u64 in VRAM
    FormhpDoorGeom geom;
    uint64_t deadline_ns;                                    // wait deadline, 0 = none (idle wait)
    uint64_t layers_per_round;                               // FORMHP_DOOR_LAYERS_PER_ROUND (tests may use less)
    int32_t self;                                            // participant index = mirror index = `who`
    int32_t n_mirrors;
    uint32_t probe_mask;                                     // FORMHP_DOOR_PROBE_MASK for a PCIe-resident mirror
    uint32_t load_mode;                                      // FORMHP_LD_*
    uint32_t claim_mode;                                     // FORMHP_CLAIM_*
    uint32_t how;                                            // FORMHP_DOOR_HOW_* (was pad_, 0)
    formhp_u64* trace;                                       // null = off; else VRAM, FORMHP_TRACE_STRIDE u64 per layer: %globaltimer stamps
} FormhpDoorEndpoint;

static_assert(sizeof(FormhpDoorEndpoint) <= 4096, "kernel parameter limit (graph-capturable by value)");

// ---------------------------------------------------------------------------------------------------------------
// memory primitives
// ---------------------------------------------------------------------------------------------------------------
#ifdef FORMHP_HOST_SIM
// formhp-cpucold2 (CPU tests only): the door wait/abort bodies over formhp_host_sim.h, which already provides
// formhp_ld_relaxed_sys / formhp_now_ns / formhp_st_wt_* / formhp_ld_cv_v4; the rest as std atomics.
inline formhp_u64 formhp_ld_acquire_sys(const formhp_u64* p) { return __atomic_load_n(p, __ATOMIC_ACQUIRE); }
inline formhp_u64 formhp_ld_mmio_sys(const formhp_u64* p) { return __atomic_load_n(p, __ATOMIC_RELAXED); }
inline void formhp_st_release_sys(formhp_u64* p, formhp_u64 v) { __atomic_store_n(p, v, __ATOMIC_RELEASE); }
inline void formhp_st_relaxed_sys(formhp_u64* p, formhp_u64 v) { __atomic_store_n(p, v, __ATOMIC_RELAXED); }
inline void formhp_fence_acq_rel_sys() { std::atomic_thread_fence(std::memory_order_acq_rel); }
inline float4 make_float4(float a, float b, float c, float d) { return float4{a, b, c, d}; }
inline formhp_u64 atomicCAS_system(formhp_u64* p, formhp_u64 expect, formhp_u64 v)
{
    __atomic_compare_exchange_n(p, &expect, v, false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE);
    return expect;
}
#else
__device__ __forceinline__ formhp_u64 formhp_ld_acquire_sys(const formhp_u64* p)
{
    formhp_u64 v;
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ formhp_u64 formhp_ld_relaxed_sys(const formhp_u64* p)
{
    formhp_u64 v;
    asm volatile("ld.relaxed.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ formhp_u64 formhp_ld_mmio_sys(const formhp_u64* p)
{
    formhp_u64 v;  // barlink_bar1_pipe_ext.py readFlag<LA_MMIO>
    asm volatile("ld.mmio.relaxed.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ void formhp_st_release_sys(formhp_u64* p, formhp_u64 v)
{
    asm volatile("st.release.sys.global.u64 [%0], %1;" ::"l"(p), "l"(v) : "memory");
}
__device__ __forceinline__ void formhp_st_relaxed_sys(formhp_u64* p, formhp_u64 v)
{
    asm volatile("st.relaxed.sys.global.u64 [%0], %1;" ::"l"(p), "l"(v) : "memory");
}
__device__ __forceinline__ void formhp_fence_acq_rel_sys() { asm volatile("fence.acq_rel.sys;" ::: "memory"); }
__device__ __forceinline__ formhp_u64 formhp_now_ns()
{
    formhp_u64 t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}
// payload stores to host-mapped memory: write-through, 16 B (barlink writeV4) / 4 B tail
__device__ __forceinline__ void formhp_st_wt_v4(void* p, uint4 v)
{
    asm volatile("st.global.wt.v4.u32 [%0], {%1,%2,%3,%4};" ::"l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ void formhp_st_wt_u32(void* p, uint32_t v)
{
    asm volatile("st.global.wt.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
// response reads after the acquire: uncached (barlink readV4), never a stale line
__device__ __forceinline__ uint4 formhp_ld_cv_v4(const void* p)
{
    uint4 v;
    asm volatile("ld.global.cv.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
    return v;
}
#endif  // FORMHP_HOST_SIM

// v100-1224 (FORMHP-DOOR-EARLY): 16 bytes of the host's memory asked for into shared memory, on their way while the block goes on, barriers included (a load would be waited for at the next one).
// The same thread waits for what it asked and only then looks. Not on sm_70, which has no such copy.
#define FORMHP_DOOR_HOW_ASK_LATE 1u  /* the settle of a put off DONE wait asks when it comes to it, as before (FLLIPER_FORMHP_DOOR_EARLY=0) */
#if defined(FORMHP_HOST_SIM)
#define FORMHP_CAN_ASK 1
// (CPU tests) The card may read the four words at any moment between the question and the wait, in any order: here the test says in which order, and is called before each of them and once behind the
// last, so that the writer can be anywhere in between.
struct FormhpSimAsk {
    formhp_u64* d;
    const formhp_u64* s;
};
inline thread_local FormhpSimAsk t_formhp_asked[2];
inline thread_local int t_formhp_n_asked = 0;
inline int g_formhp_ask_order[4] = {0, 1, 2, 3};
inline void (*g_formhp_ask_look)(int) = nullptr;
inline void formhp_ask_16(formhp_u64* d, const void* s) { t_formhp_asked[t_formhp_n_asked++ & 1] = FormhpSimAsk{d, (const formhp_u64*) s}; }
inline void formhp_asked_wait()
{
    for (int k = 0; k < 4; ++k) {
        if (g_formhp_ask_look != nullptr) g_formhp_ask_look(k);
        const int w = g_formhp_ask_order[k];
        t_formhp_asked[w >> 1].d[w & 1] = __atomic_load_n(t_formhp_asked[w >> 1].s + (w & 1), __ATOMIC_ACQUIRE);
    }
    if (g_formhp_ask_look != nullptr) g_formhp_ask_look(4);
    t_formhp_n_asked = 0;
}
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#define FORMHP_CAN_ASK 1
__device__ __forceinline__ void formhp_ask_16(formhp_u64* d, const void* s)
{
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"((unsigned) __cvta_generic_to_shared(d)), "l"(s) : "memory");
}
__device__ __forceinline__ void formhp_asked_wait() { asm volatile("cp.async.wait_all;" ::: "memory"); }
#else
#define FORMHP_CAN_ASK 0
#endif

// optional per-layer timestamps (selftest breakdown; null in production): one VRAM store of thread 0, never a PCIe access
__device__ __forceinline__ void formhp_trace(const FormhpDoorEndpoint& ep, int32_t layer, int slot, formhp_u64 t)
{
    if (ep.trace != nullptr) ep.trace[(size_t) layer * FORMHP_TRACE_STRIDE + (size_t) slot] = t;
}

__device__ __forceinline__ formhp_u64 formhp_spin_load(const FormhpDoorEndpoint& ep, const formhp_u64* p)
{
    switch (ep.load_mode) {
    case FORMHP_LD_RELAXED_FENCE: return formhp_ld_relaxed_sys(p);
    case FORMHP_LD_MMIO: return formhp_ld_mmio_sys(p);
    default: return formhp_ld_acquire_sys(p);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// formhp-bootwindow-1220 (dflash): the boot window's floor of the HOST's deadlines. The deadlines are kernel arguments
// baked into the captured graphs, so they cannot follow FORMHP-BOOTWINDOW; the floor is a device word of the window's state
// (d_state[FORMHP_DSTATE_DEADLINE_NS]) the host fills while its boot window stands and clears at the warm phases' verdict. A deadline is
// never below it; 0 (no deadline) stays 0. Device 20.12.: the first DFlash round after 12 s of cold kernel builds aborted the boot
// ("deadline_done raised by participant 4 at seq 0", 1 s) -- the same class as the peers' in-round deadline (formhp_boot_window 191b).
// ---------------------------------------------------------------------------------------------------------------
#ifndef FORMHP_BOOT_FLOOR_DEFINED  // the same body in formhp_xchg_kernels.cu (its host-sim build includes this header after its first use)
#define FORMHP_BOOT_FLOOR_DEFINED
__device__ __forceinline__ formhp_u64 formhp_boot_floor(formhp_u64 deadline_ns, const formhp_u64* d_state)
{
    if (deadline_ns == 0ull || d_state == nullptr) return deadline_ns;
    const formhp_u64 floor_ns = formhp_ld_relaxed_sys(d_state + FORMHP_DSTATE_DEADLINE_NS);
    return floor_ns > deadline_ns ? floor_ns : deadline_ns;
}
#endif

// ---------------------------------------------------------------------------------------------------------------
// wait: GPU twin of formhp_door.spin_wait / formhp_spin_wait (C++)
// ---------------------------------------------------------------------------------------------------------------
// Returns FORMHP_WAIT_{OK,ABORTED,TIMEOUT}; RELEASE_WORD passes the compare and is reported as ABORTED. The abort mirror
// of `self` is probed once per probe_mask+1 failed reads, after the flag read; at the deadline ONE fresh read decides.
// formhp-cpucold2-1026 (`alive`, may be null): the poller's heartbeat word. At the deadline, if the word changed since the
// last check the party on the other side is ALIVE (slow, not dead): the wait counts one late window (*late_out) and goes on
// for another deadline; only a heartbeat that stood still for a whole deadline is a TIMEOUT. Slowness
// never stops the server (formb19b died twice on deadline_done with the poller alive under host load).
__device__ __forceinline__ int formhp_wait_ge(const FormhpDoorEndpoint& ep, const formhp_u64* word, formhp_u64 want,
                                              formhp_u64 deadline_ns, formhp_u64* value_out, formhp_u64* elapsed_out,
                                              const formhp_u64* alive = nullptr, formhp_u64* late_out = nullptr)
{
    const formhp_u64* mir = (ep.self >= 0 && ep.self < ep.n_mirrors) ? ep.mirrors[ep.self] : nullptr;
    const formhp_u64 t_start = formhp_now_ns();
    formhp_u64 t0 = t_start;
    formhp_u64 beat = alive != nullptr ? formhp_ld_relaxed_sys(alive) : 0ull;
    formhp_u64 fails = 0, v = 0, late = 0;
    int rc;
    for (;;) {
        v = formhp_spin_load(ep, word);
        if (formhp_wait_satisfied(v, want)) {
            rc = (v == FORMHP_DOOR_RELEASE_WORD) ? FORMHP_WAIT_ABORTED : FORMHP_WAIT_OK;
            break;
        }
        ++fails;
        if ((fails & ep.probe_mask) == 0u && mir != nullptr && formhp_ld_relaxed_sys(mir) != 0ull) {
            rc = FORMHP_WAIT_ABORTED;
            break;
        }
        if (deadline_ns != 0ull && formhp_now_ns() - t0 > deadline_ns) {
            v = formhp_spin_load(ep, word);  // the fresh read: the verdict is never made on a stale value
            if (formhp_wait_satisfied(v, want)) {
                rc = (v == FORMHP_DOOR_RELEASE_WORD) ? FORMHP_WAIT_ABORTED : FORMHP_WAIT_OK;
            } else if (mir != nullptr && formhp_ld_relaxed_sys(mir) != 0ull) {
                rc = FORMHP_WAIT_ABORTED;
            } else {
                if (alive != nullptr) {
                    const formhp_u64 now_beat = formhp_ld_relaxed_sys(alive);
                    if (now_beat != beat) {  // alive: one more deadline window
                        beat = now_beat;
                        t0 = formhp_now_ns();
                        ++late;
                        continue;
                    }
                }
                rc = FORMHP_WAIT_TIMEOUT;
            }
            break;
        }
    }
    if (ep.load_mode != FORMHP_LD_ACQUIRE) formhp_fence_acq_rel_sys();  // the acquire after the spin (model: "READ" after "wait:ok")
    *value_out = v;
    *elapsed_out = formhp_now_ns() - t_start;
    if (late_out != nullptr) *late_out = late;
    return rc;
}

// ---------------------------------------------------------------------------------------------------------------
// abort: GPU twin of the model's abort procedure (thread 0 of the one block calls it)
// ---------------------------------------------------------------------------------------------------------------
// `release_word` = the word this party NORMALLY writes (REQ for the producer, DONE for a consumer); the aborter stores
// RELEASE_WORD only there (a release by any other writer would create two writers, see mutant ext_writes_release).
__device__ __forceinline__ void formhp_door_abort(const FormhpDoorEndpoint& ep, formhp_u64 reason, formhp_u64 seq,
                                                  formhp_u64* release_word, formhp_u64 want, formhp_u64 last_value,
                                                  formhp_u64 elapsed_ns)
{
    formhp_u64* diag = (formhp_u64*) formhp_door_diag(ep.door);
    const formhp_u64 aw = formhp_abort_word(reason, (formhp_u64) ep.self, seq);
    bool won;
    if (ep.claim_mode == FORMHP_CLAIM_ATOMIC) {
        won = atomicCAS_system(diag + FORMHP_DIAG_CLAIM, 0ull, aw) == 0ull;
    } else {
        won = formhp_ld_relaxed_sys(diag + FORMHP_DIAG_CLAIM) == 0ull;
        if (won) formhp_st_relaxed_sys(diag + FORMHP_DIAG_CLAIM, aw);
    }
    // mirror_other, then mirror_self (set-if-zero, sticky)
    for (int pass = 0; pass < 2; ++pass) {
        for (int i = 0; i < ep.n_mirrors && i < FORMHP_ABORT_MAX_PARTICIPANTS; ++i) {
            if ((pass == 0) == (i == ep.self)) continue;
            formhp_u64* m = ep.mirrors[i];
            if (m != nullptr && formhp_ld_relaxed_sys(m) == 0ull) formhp_st_relaxed_sys(m, aw);
        }
    }
    if (release_word != nullptr) formhp_st_relaxed_sys(release_word, FORMHP_DOOR_RELEASE_WORD);
    __threadfence_system();
    if (won) {
        formhp_st_relaxed_sys(diag + FORMHP_DIAG_BEAT, formhp_ld_relaxed_sys((const formhp_u64*) formhp_door_beat_word(ep.door)));
        formhp_st_relaxed_sys(diag + FORMHP_DIAG_REQ_SEEN, formhp_ld_relaxed_sys((const formhp_u64*) formhp_door_req_word(ep.door)));
        formhp_st_relaxed_sys(diag + FORMHP_DIAG_DONE_SEEN, formhp_ld_relaxed_sys((const formhp_u64*) formhp_door_done_word(ep.door)));
        formhp_st_relaxed_sys(diag + FORMHP_DIAG_WANT, want);
        formhp_st_relaxed_sys(diag + FORMHP_DIAG_ELAPSED_NS, elapsed_ns);
        formhp_st_relaxed_sys(diag + FORMHP_DIAG_LAST_VALUE, last_value);
        __threadfence_system();
        formhp_st_release_sys(diag + FORMHP_DIAG_PUBLISHED, aw);  // the record is complete once this is nonzero
    }
    __threadfence_system();
    volatile formhp_u64* st = ep.d_state;  // local sticky word: the rest of the graph drains
    if (st[FORMHP_DSTATE_ABORT] == 0ull) st[FORMHP_DSTATE_ABORT] = aw;
}

__device__ __forceinline__ formhp_u64 formhp_local_abort_word(const FormhpDoorEndpoint& ep)
{
    // Something released us (RELEASE_WORD or a mirror): record a nonzero local word. Prefer the mirror's word (it names
    // reason/who/seq); a release seen before the mirror landed is recorded as the release sentinel itself.
    const formhp_u64* mir = (ep.self >= 0 && ep.self < ep.n_mirrors) ? ep.mirrors[ep.self] : nullptr;
    formhp_u64 w = mir != nullptr ? formhp_ld_relaxed_sys(mir) : 0ull;
    if (w == 0ull) w = formhp_ld_relaxed_sys((const formhp_u64*) formhp_door_diag(ep.door) + FORMHP_DIAG_CLAIM);
    return w != 0ull ? w : FORMHP_DOOR_RELEASE_WORD;
}

#endif  // FORMHP_DOOR_DEVICE_CUH
