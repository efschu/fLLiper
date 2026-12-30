// SPDX-License-Identifier: Apache-2.0
// formhp-pkgc-1027: the Form B verify replay's per-round STREAM work in one native call each, instead of 2-7 torch dispatches.
//
// Why. The verify launch path of the Form B host (formhp_graph_window.FormhpGraphRuntime.before_replay / after_replay and the
// pre-planned load_batch of decode_cuda_graph_runner) issued per round: two input copies (``buffers[:n].copy_``), the device
// round word (``d_state[ROUND].fill_`` / the dry clear), the replay-done event, four D2H stats copies, the heat ``zero_`` and
// the stats event -- ~10 torch dispatches, and every one of them drops and re-takes the GIL (torch's Python bindings release it
// around the dispatch). In the serial stretch where the 5090 waits for the host and the swap cascade's staging thread is
// runnable, each re-take can wait a whole switch interval. Here the pointers, buffers and events are resolved ONCE
// (``fwl_create`` / ``fwl_add_snapshot`` / ``fwl_set_zero``); per round one call issues the same stream operations in the same
// order on the same stream, and the loader calls it through ``ctypes.PyDLL`` (the GIL stays held: no hand-over point).
//
// Bit-equality. The ops are the ones torch issues: D2D / H2D / D2H async copies (``cuMemcpy*Async``), a 32-bit memset for the
// int32 heat ``zero_`` (all-zero bytes either way), event records on torch's own ``cudaEvent_t`` handles. The round word comes
// from a pinned staging ring (Basalt's stage_batch pattern: host writes the staging slot, the stream copies it): slot ``i % RING``
// is rewritten only RING rounds later, and the host meets every verify round's publish before the next one (FORMHP-DSTEP
// ``d_wait``), so no in-flight copy reads a rewritten slot. The graph launch itself stays torch's ``CUDAGraph.replay`` (its RNG
// prologue -- the registered generators' seed/offset fills -- and the backend's barlink / offload gates are not ours to skip).
//
// The driver API is resolved with dlopen("libcuda.so.1") (no CUDA headers, no toolkit, g++ only); ``cudaStream_t`` / ``cudaEvent_t``
// of the runtime ARE the driver's ``CUstream`` / ``CUevent``. ``sim`` = the same call sequence over host memcpy / memset and an
// event counter (CPU tests compare it op for op and byte for byte against the torch path).
//
// Return codes: 0 ok; -2 refused BEFORE any op was issued (the caller runs the torch path for this call); -1 a driver call failed
// after the sequence began (the caller raises: CUDA errors are sticky anyway).
//
// Fremdprojekte: Basalt (MIT, Basalt) src/core/verify.cpp:4618 stage_batch (pinned staging of the window inputs,
// written by the host, consumed by the stream), :4743 run_slot_segs / :4891 batch_launch (one native call stages, orders and
// launches; pointers and graph execs resolved once). The pattern, adapted to torch's graph objects; no code copied.

#include <dlfcn.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

using CUresult = int;
using CUstream = void*;
using CUevent = void*;
using CUcontext = void*;
using CUdeviceptr = unsigned long long;

struct Ops {
    CUresult (*h2d)(CUdeviceptr, const void*, size_t, CUstream);
    CUresult (*d2h)(void*, CUdeviceptr, size_t, CUstream);
    CUresult (*d2d)(CUdeviceptr, CUdeviceptr, size_t, CUstream);
    CUresult (*memset32)(CUdeviceptr, unsigned int, size_t, CUstream);
    CUresult (*record)(CUevent, CUstream);
    CUresult (*ctx_get)(CUcontext*);
    CUresult (*ctx_set)(CUcontext);
    CUresult (*err_str)(CUresult, const char**);
};

// ---- the host simulation (CPU tests): "device" pointers are host pointers, an event is a uint64 counter -----------------
CUresult sim_h2d(CUdeviceptr d, const void* h, size_t n, CUstream) { std::memcpy((void*) d, h, n); return 0; }
CUresult sim_d2h(void* h, CUdeviceptr d, size_t n, CUstream) { std::memcpy(h, (const void*) d, n); return 0; }
CUresult sim_d2d(CUdeviceptr d, CUdeviceptr s, size_t n, CUstream) { std::memmove((void*) d, (const void*) s, n); return 0; }
CUresult sim_memset32(CUdeviceptr d, unsigned int v, size_t n, CUstream) {
    uint32_t* p = (uint32_t*) d;
    for (size_t i = 0; i < n; ++i) p[i] = v;
    return 0;
}
CUresult sim_record(CUevent e, CUstream) { ++*(volatile uint64_t*) e; return 0; }
CUresult sim_ctx_get(CUcontext* c) { *c = (CUcontext) 1; return 0; }
CUresult sim_ctx_set(CUcontext) { return 0; }
CUresult sim_err_str(CUresult, const char** s) { *s = "sim"; return 0; }
const Ops kSim = {sim_h2d, sim_d2h, sim_d2d, sim_memset32, sim_record, sim_ctx_get, sim_ctx_set, sim_err_str};

// ---- the driver (resolved once per process) -------------------------------------------------------------------------
Ops g_drv{};
bool g_drv_ok = false;
std::string g_drv_err;

template <class F>
bool sym(void* lib, const char* name, F& out) {
    out = reinterpret_cast<F>(dlsym(lib, name));
    if (out == nullptr) g_drv_err = std::string("libcuda.so.1 has no ") + name;
    return out != nullptr;
}

bool load_driver() {
    if (g_drv_ok) return true;
    void* lib = dlopen("libcuda.so.1", RTLD_NOW | RTLD_NOLOAD);
    if (lib == nullptr) lib = dlopen("libcuda.so.1", RTLD_NOW);
    if (lib == nullptr) {
        const char* e = dlerror();
        g_drv_err = std::string("dlopen libcuda.so.1: ") + (e ? e : "?");
        return false;
    }
    // the _v2 entry points (64-bit CUdeviceptr); default-stream semantics = legacy, as torch's runtime calls
    g_drv_ok = sym(lib, "cuMemcpyHtoDAsync_v2", g_drv.h2d) && sym(lib, "cuMemcpyDtoHAsync_v2", g_drv.d2h) &&
               sym(lib, "cuMemcpyDtoDAsync_v2", g_drv.d2d) && sym(lib, "cuMemsetD32Async", g_drv.memset32) &&
               sym(lib, "cuEventRecord", g_drv.record) && sym(lib, "cuCtxGetCurrent", g_drv.ctx_get) &&
               sym(lib, "cuCtxSetCurrent", g_drv.ctx_set) && sym(lib, "cuGetErrorString", g_drv.err_str);
    return g_drv_ok;
}

struct Snap {
    void* host;
    CUdeviceptr dev;
    size_t bytes;
};

struct Trace {
    char op;  // 'H' h2d, 'D' d2h, 'd' d2d, 'Z' memset32, 'E' event record
    uint64_t bytes;
};

constexpr int kTraceCap = 64;

struct Handle {
    const Ops* ops = nullptr;
    CUcontext ctx = nullptr;
    CUdeviceptr dstate = 0;
    int64_t* ring = nullptr;  // pinned, ring_slots x 2 int64 (ROUND, ABORT)
    int ring_slots = 0;
    uint64_t ring_i = 0;
    CUevent replay_ev = nullptr;
    CUevent stats_ev = nullptr;
    std::vector<Snap> snaps;
    CUdeviceptr zero_ptr = 0;
    size_t zero_n32 = 0;
    uint64_t n_pre = 0, n_post = 0, n_copy = 0;
    Trace trace[kTraceCap];
    int trace_n = 0;
    std::string err;
};

void note(Handle* h, char op, uint64_t bytes) {
    if (h->trace_n < kTraceCap) h->trace[h->trace_n++] = Trace{op, bytes};
}

// -2 when the thread's current context is another one than at create (nothing issued); sets ours when the thread has none
int enter(Handle* h) {
    h->trace_n = 0;
    CUcontext c = nullptr;
    if (h->ops->ctx_get(&c) != 0) {
        h->err = "cuCtxGetCurrent failed";
        return -2;
    }
    if (c == h->ctx) return 0;
    if (c != nullptr) {
        h->err = "the calling thread's current CUDA context is not the one the launcher was created on";
        return -2;
    }
    if (h->ops->ctx_set(h->ctx) != 0) {
        h->err = "cuCtxSetCurrent failed";
        return -2;
    }
    return 0;
}

int fail(Handle* h, const char* what, CUresult r) {
    const char* s = nullptr;
    h->ops->err_str(r, &s);
    h->err = std::string(what) + ": CUresult " + std::to_string(r) + " (" + (s ? s : "?") + ")";
    return -1;
}

}  // namespace

extern "C" {

const char* fwl_driver_error() { return g_drv_err.c_str(); }

const char* fwl_last_error(void* hp) { return hp ? static_cast<Handle*>(hp)->err.c_str() : g_drv_err.c_str(); }

// ``dstate`` = d_state (int64 [>=2]: ROUND, ABORT), ``ring`` = pinned int64 [ring_slots * 2], events = torch's handles (sim: the
// address of a uint64 counter; 0 = that record is not issued)
void* fwl_create(int sim, uint64_t dstate, void* ring, int ring_slots, uint64_t replay_ev, uint64_t stats_ev) {
    if (!sim && !load_driver()) return nullptr;
    if (dstate == 0 || ring == nullptr || ring_slots < 2) {
        g_drv_err = "fwl_create: d_state / ring missing or a ring of fewer than 2 slots";
        return nullptr;
    }
    Handle* h = new Handle();
    h->ops = sim ? &kSim : &g_drv;
    if (h->ops->ctx_get(&h->ctx) != 0 || h->ctx == nullptr) {
        g_drv_err = "fwl_create: no current CUDA context on the creating thread";
        delete h;
        return nullptr;
    }
    h->dstate = (CUdeviceptr) dstate;
    h->ring = static_cast<int64_t*>(ring);
    h->ring_slots = ring_slots;
    h->replay_ev = (CUevent) (uintptr_t) replay_ev;
    h->stats_ev = (CUevent) (uintptr_t) stats_ev;
    return h;
}

void fwl_destroy(void* hp) { delete static_cast<Handle*>(hp); }

// the stats snapshot's D2H copies, in the order they are issued (GraphStats.snapshot_async: err, cold, d_state, heat)
int fwl_add_snapshot(void* hp, void* host, uint64_t dev, uint64_t bytes) {
    Handle* h = static_cast<Handle*>(hp);
    if (host == nullptr || dev == 0) return -2;
    h->snaps.push_back(Snap{host, (CUdeviceptr) dev, (size_t) bytes});
    return 0;
}

// the buffer zeroed behind the snapshot copies (``heat.zero_()``), n32 = its size in 32-bit words
int fwl_set_zero(void* hp, uint64_t dev, uint64_t n32) {
    Handle* h = static_cast<Handle*>(hp);
    h->zero_ptr = (CUdeviceptr) dev;
    h->zero_n32 = (size_t) n32;
    return 0;
}

// before_replay: d_state[ROUND] = round (and d_state[ABORT] = 0 when the dry sentinel is set), one H2D from the staging ring
int fwl_pre(void* hp, uint64_t stream, int64_t round_no, int clear_abort) {
    Handle* h = static_cast<Handle*>(hp);
    const int e = enter(h);
    if (e != 0) return e;
    int64_t* slot = h->ring + (size_t) (h->ring_i % (uint64_t) h->ring_slots) * 2;
    ++h->ring_i;
    slot[0] = round_no;
    slot[1] = 0;
    const size_t n = clear_abort ? 16 : 8;
    const CUresult r = h->ops->h2d(h->dstate, slot, n, (CUstream) (uintptr_t) stream);
    if (r != 0) return fail(h, "fwl_pre: round word H2D", r);
    note(h, 'H', n);
    ++h->n_pre;
    return 0;
}

// after_replay: replay-done event, the stats snapshot (D2H copies), the heat zero, the stats event -- the torch order
int fwl_post(void* hp, uint64_t stream, int record_replay) {
    Handle* h = static_cast<Handle*>(hp);
    const int e = enter(h);
    if (e != 0) return e;
    CUstream s = (CUstream) (uintptr_t) stream;
    CUresult r;
    if (record_replay && h->replay_ev != nullptr) {
        if ((r = h->ops->record(h->replay_ev, s)) != 0) return fail(h, "fwl_post: replay-done event", r);
        note(h, 'E', 0);
    }
    for (const Snap& sn : h->snaps) {
        if ((r = h->ops->d2h(sn.host, sn.dev, sn.bytes, s)) != 0) return fail(h, "fwl_post: stats D2H", r);
        note(h, 'D', sn.bytes);
    }
    if (h->zero_ptr != 0 && h->zero_n32 != 0) {
        if ((r = h->ops->memset32(h->zero_ptr, 0u, h->zero_n32, s)) != 0) return fail(h, "fwl_post: heat zero", r);
        note(h, 'Z', (uint64_t) h->zero_n32 * 4);
    }
    if (h->stats_ev != nullptr) {
        if ((r = h->ops->record(h->stats_ev, s)) != 0) return fail(h, "fwl_post: stats event", r);
        note(h, 'E', 0);
    }
    ++h->n_post;
    return 0;
}

// load_batch (pre-planned): n D2D copies (dst[i] <- src[i], bytes[i]) in order -- ``buffers.x[:n].copy_(fb.x)`` with equal dtypes
int fwl_copies(void* hp, uint64_t stream, int n, const uint64_t* dst, const uint64_t* src, const uint64_t* bytes) {
    Handle* h = static_cast<Handle*>(hp);
    const int e = enter(h);
    if (e != 0) return e;
    CUstream s = (CUstream) (uintptr_t) stream;
    for (int i = 0; i < n; ++i) {
        if (bytes[i] == 0) continue;
        const CUresult r = h->ops->d2d((CUdeviceptr) dst[i], (CUdeviceptr) src[i], (size_t) bytes[i], s);
        if (r != 0) return fail(h, "fwl_copies: input D2D", r);
        note(h, 'd', bytes[i]);
    }
    ++h->n_copy;
    return 0;
}

// the last call's ops (tests: order and bytes) -> count
int fwl_trace(void* hp, char* ops, uint64_t* bytes, int cap) {
    Handle* h = static_cast<Handle*>(hp);
    const int n = h->trace_n < cap ? h->trace_n : cap;
    for (int i = 0; i < n; ++i) {
        ops[i] = h->trace[i].op;
        bytes[i] = h->trace[i].bytes;
    }
    return n;
}

void fwl_counts(void* hp, uint64_t* out3) {
    Handle* h = static_cast<Handle*>(hp);
    out3[0] = h->n_pre;
    out3[1] = h->n_post;
    out3[2] = h->n_copy;
}

}  // extern "C"
