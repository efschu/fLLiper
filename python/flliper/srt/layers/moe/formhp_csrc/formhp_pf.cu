// SPDX-License-Identifier: Apache-2.0
// formhp-pfcpp-1026: the CUDA build of the prefill window's per-layer control (contract: formhp_pf_common.h). nvcc, sm_86 + sm_120,
// -Werror; loaded by layers/moe/formhp_pfcpp.py with ctypes (the formhp_graph_ops build path: Makefile target, one .so per source hash).
#include <cuda_runtime.h>
#include <dlfcn.h>

#include <atomic>
#include <chrono>
#include <cstring>
#include <mutex>
#include <thread>

#include "formhp_pf_common.h"

namespace {

__global__ void fhpf_classify_kernel(FormhpPfClassify a)
{
    const int64_t stride = (int64_t) gridDim.x * blockDim.x;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < a.n; i += stride) {
        const FhpfLookup o = fhpf_lookup(a, i);
        if (fhpf_store(a, i, o)) atomicAdd((unsigned long long*) a.over, 1ull);
        if (a.stats) {
            unsigned long long* st = (unsigned long long*) a.stats;
            if (o.bad) atomicAdd(st + 0, 1ull);
            if (a.flags & FORMHP_PF_COUNTS) atomicAdd(st + 2 + o.safe, 1ull);
            if ((a.flags & FORMHP_PF_COLD_UNIQUE) && o.tier == FORMHP_PF_TIER_CPU) {
                // hits.index_fill_(0, where(cold, safe, E), 1); n_cold = hits[:E].sum(): the first lookup of an expert counts it
                if (atomicExch(st + 2 + a.E + o.safe, 1ull) == 0ull) atomicAdd(st + 1, 1ull);
            }
        }
    }
}

// formhp-pfwarm-1030: EVERY __global__ of this file, in one table -- formhp_pf_warm loads and launches each of them once at library
// load (test_formhp_pfwarm_1030 checks the table against the source: a new kernel without a row here fails the test)
// formhp-se5-1108: the stream's wait for a flag word when the driver's stream wait is not usable -- ONE thread, acquire loads at system
// scope (the word is host-mapped memory or a peer's BAR1 landing window), a short sleep between polls, a time budget on the global timer.
// On timeout it writes 1 to ``status`` and returns: the stream goes on, the host decides (FormhpPfStreamOp contract).
__device__ __forceinline__ uint64_t fhpf_globaltimer()
{
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

__device__ __forceinline__ uint32_t fhpf_ld_acquire_sys(const uint32_t* p)
{
    uint32_t v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__global__ void fhpf_stream_wait_kernel(const uint32_t* addr, uint32_t want, uint64_t timeout_ns, uint32_t* status)
{
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    const uint64_t t0 = fhpf_globaltimer();
    for (;;) {
        const uint32_t v = fhpf_ld_acquire_sys(addr);
        if ((int32_t) (v - want) >= 0) break;  // seq_not_older == CU_STREAM_WAIT_VALUE_GEQ
        if (fhpf_globaltimer() - t0 >= timeout_ns) {
            if (status) {
                *(volatile uint32_t*) status = 1u;
                __threadfence_system();
            }
            return;
        }
        __nanosleep(256);
    }
    __threadfence_system();  // everything after this kernel on the stream sees what the writer put before its flag
}

// formhp-se5-1108: the stream's store of a word (a credit / flag) when the driver's stream write is not usable: every write before it on
// the stream is ordered by the stream; the system fence makes them visible to a peer before the word
__global__ void fhpf_stream_write_kernel(uint32_t* addr, uint32_t value)
{
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    __threadfence_system();
    *(volatile uint32_t*) addr = value;
    __threadfence_system();
}

struct WarmKernel {
    const void* fn;
    const char* name;
};
const WarmKernel kWarmKernels[] = {
    {(const void*) fhpf_classify_kernel, "fhpf_classify_kernel"},
    {(const void*) fhpf_stream_wait_kernel, "fhpf_stream_wait_kernel"},
    {(const void*) fhpf_stream_write_kernel, "fhpf_stream_write_kernel"},
};
constexpr int kWarmKernelCount = (int) (sizeof(kWarmKernels) / sizeof(kWarmKernels[0]));

int64_t now_ns()
{
    return (int64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// One private non-blocking stream + one pinned word buffer per (CALLING THREAD, CUDA device): the flag / header reads never queue
// behind the compute stream (the Python ``.item()`` / ``.tolist()`` of a CUDA window waited for every kernel queued there).
//
// formhp-pdconcfix-1030: per THREAD, no process-wide lock. Before, the context was per device, shared by every thread under one
// mutex, and the mutex was held across cudaStreamSynchronize. With pdconc (formhp-pdconc1b-lane-1029) a peer reads from TWO threads:
// lane D's main thread (the armed round's ack-release poll, formhp_peer_graph._ack_release_due -> PeerControl.ack_due) and lane P's
// thread (await_request of every prefill window). Boot 2eab684f82 1030_071049, py-spy of TP1: the main thread sat in this
// read's cudaStreamSynchronize inside the idle armed round (its own layer-0 spin the only unfinished work on the card, released only
// by a decode request or a mirror word that very thread writes), lane P sat in pthread_mutex_lock for the same lock with seq 96's
// request already in its window, and the host's prefill ran into its 10 s FormhpPeerDeadline on rank 1 -- a cycle. Now a thread's
// read can stall only that thread, and ``budget_ns`` bounds a read whose caller must not stall at all (formhp_pf_read_try).
struct ReadCtx {
    cudaStream_t s;
    unsigned char* pinned;
    size_t cap;
    int inflight;  // a copy of an earlier call that ran out of its budget is still queued on ``s`` (into ``pinned``)
};
thread_local ReadCtx t_read[64] = {};
// a flag spin's read gets at least this long even at the budget end (a healthy 4-byte copy lands in tens of microseconds; the old
// unbounded read always completed one): the budget-0 call at the caller's deadline still reads the word once
constexpr int64_t kReadFloorNs = 2000000;

// cudaSuccess when ``s`` drained, cudaErrorNotReady when ``budget_ns`` (>= 0; 0 = one query) ran out first, else the failure;
// budget_ns < 0 = no bound (cudaStreamSynchronize)
cudaError_t drain(cudaStream_t s, int64_t budget_ns)
{
    if (budget_ns < 0) return cudaStreamSynchronize(s);
    const int64_t t0 = now_ns();
    for (int n = 0;; ++n) {
        cudaError_t e = cudaStreamQuery(s);
        if (e != cudaErrorNotReady) return e;
        (void) cudaGetLastError();  // NOT_READY is no error: never leave it as this thread's last error (torch's Event.query does the same)
        if (now_ns() - t0 >= budget_ns) return cudaErrorNotReady;
        if (n >= 64) std::this_thread::yield();
    }
}

// device -> host copy of a few bytes on this thread's private stream; the caller holds the device current. ``budget_ns`` as drain():
// cudaErrorNotReady = the copy did not land in time (it stays in flight, the next call of this thread lands it before reusing the
// buffer)
int dev_read(int dev, const void* src, void* dst, size_t n, int64_t budget_ns)
{
    if (dev < 0 || dev >= 64) return (int) cudaErrorInvalidDevice;
    ReadCtx& c = t_read[dev];
    if (!c.s) {
        cudaError_t e = cudaStreamCreateWithFlags(&c.s, cudaStreamNonBlocking);
        if (e != cudaSuccess) {
            c.s = nullptr;
            return (int) e;
        }
    }
    const int64_t t0 = now_ns();
    if (c.inflight) {
        cudaError_t e = drain(c.s, budget_ns);
        if (e == cudaErrorNotReady) return (int) e;
        c.inflight = 0;
        if (e != cudaSuccess) return (int) e;
    }
    if (c.cap < n) {
        // grow WITHOUT cudaFreeHost: freeing pinned memory may synchronize the device, i.e. wait behind an armed spin. The old
        // buffer is left (geometric growth: a handful of small buffers per thread over the process life)
        size_t cap = c.cap ? c.cap : 4096;
        while (cap < n) cap *= 2;
        unsigned char* p = nullptr;
        cudaError_t e = cudaHostAlloc((void**) &p, cap, cudaHostAllocDefault);
        if (e != cudaSuccess) return (int) e;
        c.pinned = p;
        c.cap = cap;
    }
    cudaError_t ce = cudaMemcpyAsync(c.pinned, src, n, cudaMemcpyDeviceToHost, c.s);
    if (ce != cudaSuccess) return (int) ce;
    int64_t left = -1;
    if (budget_ns >= 0) {
        left = budget_ns - (now_ns() - t0);
        if (left < 0) left = 0;
    }
    ce = drain(c.s, left);
    if (ce == cudaErrorNotReady) {
        c.inflight = 1;
        return (int) ce;
    }
    if (ce != cudaSuccess) return (int) ce;
    std::memcpy(dst, c.pinned, n);
    return 0;
}

struct DeviceScope {
    int prev = -1;
    int ok = 1;
    explicit DeviceScope(int want)
    {
        if (want < 0) return;
        if (cudaGetDevice(&prev) != cudaSuccess) {
            ok = 0;
            return;
        }
        if (prev != want && cudaSetDevice(want) != cudaSuccess) ok = 0;
    }
    ~DeviceScope()
    {
        int cur = -1;
        if (prev >= 0 && cudaGetDevice(&cur) == cudaSuccess && cur != prev) cudaSetDevice(prev);
    }
};

// ----- etappe 4: the put ring (header + flag words staged through LOCAL device memory) ------------------------------------------------
constexpr int kRing = 256;
constexpr int kWords = 8;  // per slot: header[4], flag, pad
struct PutRing {
    uint32_t* host = nullptr;   // pinned
    uint32_t* dev = nullptr;    // device
    cudaEvent_t ev[kRing] = {};
    bool live[kRing] = {};
    int next = 0;
};
std::mutex g_put_mu;
PutRing g_ring[64];

int ring_for(int dev, PutRing** out)
{
    if (dev < 0 || dev >= 64) return (int) cudaErrorInvalidDevice;
    PutRing& r = g_ring[dev];
    if (!r.host) {
        cudaError_t e = cudaHostAlloc((void**) &r.host, sizeof(uint32_t) * kRing * kWords, cudaHostAllocDefault);
        if (e != cudaSuccess) return (int) e;
        e = cudaMalloc((void**) &r.dev, sizeof(uint32_t) * kRing * kWords);
        if (e != cudaSuccess) return (int) e;
        for (int i = 0; i < kRing; ++i) {
            e = cudaEventCreateWithFlags(&r.ev[i], cudaEventDisableTiming);
            if (e != cudaSuccess) return (int) e;
        }
    }
    *out = &r;
    return 0;
}

// the driver's stream write, resolved once from libcuda (no link dependency; the v2 entry point of CUDA 12)
typedef int (*WriteValue32Fn)(void* stream, unsigned long long addr, unsigned int value, unsigned int flags);
typedef int (*DevAttrFn)(int* v, int attr, int dev);
std::atomic<int> g_memop_state{0};  // 0 unknown, 1 usable, -1 not usable
WriteValue32Fn g_write32 = nullptr;

WriteValue32Fn memop_fn()
{
    int st = g_memop_state.load();
    if (st == 1) return g_write32;
    if (st == -1) return nullptr;
    void* h = dlopen("libcuda.so.1", RTLD_NOW | RTLD_NOLOAD);
    if (!h) h = dlopen("libcuda.so.1", RTLD_NOW);
    WriteValue32Fn f = nullptr;
    if (h) {
        f = (WriteValue32Fn) dlsym(h, "cuStreamWriteValue32_v2");
        if (!f) f = (WriteValue32Fn) dlsym(h, "cuStreamWriteValue32");
    }
    g_write32 = f;
    g_memop_state.store(f ? 1 : -1);
    return f;
}

// formhp-se5-1108: the driver's stream WAIT, resolved once like the stream write; plus "can this device flush remote writes" per device
// (CU_DEVICE_ATTRIBUTE_CAN_FLUSH_REMOTE_WRITES = 98, cuda.h 12.x) for CU_STREAM_WAIT_VALUE_FLUSH (1 << 30)
typedef int (*WaitValue32Fn)(void* stream, unsigned long long addr, unsigned int value, unsigned int flags);
typedef int (*CuDeviceGetFn)(int* dev, int ordinal);
constexpr unsigned kWaitGeq = 0x0u;
constexpr unsigned kWaitFlush = 1u << 30;
constexpr int kAttrCanFlushRemoteWrites = 98;
constexpr int kMaxDev = 64;
std::atomic<int> g_wait_state{0};  // 0 unknown, 1 usable, -1 not usable
WaitValue32Fn g_wait32 = nullptr;
DevAttrFn g_cu_attr = nullptr;
CuDeviceGetFn g_cu_devget = nullptr;
std::atomic<int> g_flush_ok[kMaxDev];  // 0 unknown, 1 yes, -1 no (zero-initialised: static storage)

WaitValue32Fn wait_fn()
{
    int st = g_wait_state.load();
    if (st == 1) return g_wait32;
    if (st == -1) return nullptr;
    void* h = dlopen("libcuda.so.1", RTLD_NOW | RTLD_NOLOAD);
    if (!h) h = dlopen("libcuda.so.1", RTLD_NOW);
    WaitValue32Fn f = nullptr;
    if (h) {
        f = (WaitValue32Fn) dlsym(h, "cuStreamWaitValue32_v2");
        if (!f) f = (WaitValue32Fn) dlsym(h, "cuStreamWaitValue32");
        g_cu_attr = (DevAttrFn) dlsym(h, "cuDeviceGetAttribute");
        g_cu_devget = (CuDeviceGetFn) dlsym(h, "cuDeviceGet");
    }
    g_wait32 = f;
    g_wait_state.store(f ? 1 : -1);
    return f;
}

bool can_flush(int dev)
{
    if (dev < 0 || dev >= kMaxDev) return false;
    int st = g_flush_ok[dev].load();
    if (st != 0) return st == 1;
    int v = 0, cu = -1;
    bool ok = g_cu_attr && g_cu_devget && g_cu_devget(&cu, dev) == 0 && g_cu_attr(&v, kAttrCanFlushRemoteWrites, cu) == 0 && v != 0;
    g_flush_ok[dev].store(ok ? 1 : -1);
    return ok;
}

// the device-visible address of a word: a device pointer as it is, registered host memory through cudaHostGetDevicePointer
int device_view(const void* p, int is_device, void** out)
{
    if (is_device) {
        *out = (void*) p;
        return 0;
    }
    void* d = nullptr;
    cudaError_t e = cudaHostGetDevicePointer(&d, (void*) p, 0);
    if (e != cudaSuccess || !d) {
        cudaGetLastError();  // consume: a host pointer that is not registered + mapped
        return (int) (e != cudaSuccess ? e : cudaErrorInvalidValue);
    }
    *out = d;
    return 0;
}

// the status word's device view: registered host memory or device memory (a failed host lookup = it is device memory)
uint32_t* status_view(uint32_t* p)
{
    if (!p) return nullptr;
    void* d = nullptr;
    if (cudaHostGetDevicePointer(&d, (void*) p, 0) == cudaSuccess && d) return (uint32_t*) d;
    cudaGetLastError();
    return p;
}

struct HostFlag {
    uint32_t* p;
    uint32_t v;
};

void CUDART_CB host_flag_fn(void* arg)
{
    HostFlag* hf = (HostFlag*) arg;
    __atomic_store_n(hf->p, hf->v, __ATOMIC_RELEASE);
    delete hf;
}

}  // namespace

extern "C" {

// the request put + fence + flag of one chunk to one peer, on ``p->stream``, the Python order; never blocks except to recycle a ring slot
// whose previous use (256 puts ago) has not run yet
int formhp_pf_put(const FormhpPfPut* p)
{
    if (!p || p->n_parts < 0 || p->n_parts > FORMHP_PF_MAX_PARTS || (p->n_parts && !p->dst) || (p->has_header && !p->dst)) return FORMHP_PF_EARG;
    if (p->fence_src && !p->fence_dst) return FORMHP_PF_EARG;
    DeviceScope ds(p->cuda_device);
    if (!ds.ok) return FORMHP_PF_ECUDA;
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess) return FORMHP_PF_ECUDA;
    cudaStream_t s = (cudaStream_t) p->stream;
    std::lock_guard<std::mutex> lk(g_put_mu);
    PutRing* r = nullptr;
    int e0 = ring_for(dev, &r);
    if (e0) return FORMHP_PF_ECUDA | (e0 << 16);
    const int i = r->next;
    r->next = (r->next + 1) % kRing;
    cudaError_t e = cudaSuccess;
    if (r->live[i]) e = cudaEventSynchronize(r->ev[i]);  // normally long done: the slot's previous put is 256 puts back
    uint32_t* hs = r->host + i * kWords;
    uint32_t* dw = r->dev + i * kWords;
    if (e == cudaSuccess) {
        for (int k = 0; k < 4; ++k) hs[k] = p->header[k];
        hs[4] = p->flag_value;
    }
    unsigned char* dst = (unsigned char*) p->dst;
    if (e == cudaSuccess && p->has_header) {
        e = cudaMemcpyAsync(dw, hs, 16, cudaMemcpyHostToDevice, s);
        if (e == cudaSuccess) e = cudaMemcpyAsync(dst, dw, 16, cudaMemcpyDefault, s);
    }
    int64_t off = p->has_header ? 16 : 0;
    for (int k = 0; e == cudaSuccess && k < p->n_parts; ++k) {
        if (p->nbytes[k] > 0) e = cudaMemcpyAsync(dst + off, p->src[k], (size_t) p->nbytes[k], cudaMemcpyDefault, s);
        off += p->nbytes[k];
    }
    if (e == cudaSuccess && p->fence_src) e = cudaMemcpyAsync(p->fence_dst, p->fence_src, 4, cudaMemcpyDefault, s);
    if (e == cudaSuccess && p->flag_dst) {
        e = cudaMemcpyAsync(dw + 4, hs + 4, 4, cudaMemcpyHostToDevice, s);
        if (e == cudaSuccess) e = cudaMemcpyAsync(p->flag_dst, dw + 4, 4, cudaMemcpyDefault, s);
    }
    if (e == cudaSuccess) {
        e = cudaEventRecord(r->ev[i], s);
        r->live[i] = (e == cudaSuccess);
    }
    return e == cudaSuccess ? FORMHP_PF_OK : (FORMHP_PF_ECUDA | ((int) e << 16));
}

// a flag word in registered host memory, in stream order, without blocking the issuing thread
int formhp_pf_stream_flag(FormhpPfFlag* f)
{
    if (!f || !f->host_ptr) return FORMHP_PF_EARG;
    f->used = 0;
    f->cuda_error = 0;
    DeviceScope ds(f->cuda_device);
    if (!ds.ok) return FORMHP_PF_ECUDA;
    cudaStream_t s = (cudaStream_t) f->stream;
    if (f->mode == FORMHP_PF_FLAG_AUTO || f->mode == FORMHP_PF_FLAG_MEMOP) {
        WriteValue32Fn w = memop_fn();
        void* dptr = nullptr;
        if (w && cudaHostGetDevicePointer(&dptr, f->host_ptr, 0) == cudaSuccess && dptr) {
            int rc = w((void*) s, (unsigned long long) (uintptr_t) dptr, f->value, 0u /* default: fence before the write */);
            if (rc == 0) {
                f->used = FORMHP_PF_FLAG_MEMOP;
                return FORMHP_PF_OK;
            }
            f->cuda_error = rc;
            if (f->mode == FORMHP_PF_FLAG_AUTO) g_memop_state.store(-1);  // not usable here: auto goes straight to the host function
        } else {
            cudaGetLastError();  // a failed cudaHostGetDevicePointer leaves its code as the last error: consume it
        }
        if (f->mode == FORMHP_PF_FLAG_MEMOP) return FORMHP_PF_ECUDA;
    }
    HostFlag* hf = new HostFlag{(uint32_t*) f->host_ptr, f->value};
    cudaError_t e = cudaLaunchHostFunc(s, host_flag_fn, hf);
    if (e != cudaSuccess) {
        delete hf;
        f->cuda_error = (int64_t) e;
        return FORMHP_PF_ECUDA;
    }
    f->used = FORMHP_PF_FLAG_HOSTFUNC;
    return FORMHP_PF_OK;
}

// formhp-se5-1108: the stream waits for a flag word (FormhpPfStreamOp contract in formhp_pf_common.h); never blocks the thread
int formhp_pf_stream_wait_u32(FormhpPfStreamOp* w)
{
    if (!w || !w->addr || w->mode < FORMHP_PF_SWAIT_AUTO || w->mode > FORMHP_PF_SWAIT_KERNEL) return FORMHP_PF_EARG;
    w->used = 0;
    w->cuda_error = 0;
    w->flushed = 0;
    DeviceScope ds(w->cuda_device);
    if (!ds.ok) return FORMHP_PF_ECUDA;
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess) return FORMHP_PF_ECUDA;
    cudaStream_t s = (cudaStream_t) w->stream;
    void* d = nullptr;
    int ev = device_view(w->addr, w->device, &d);
    if (ev) {
        w->cuda_error = ev;
        return FORMHP_PF_EARG;
    }
    if (w->mode != FORMHP_PF_SWAIT_KERNEL) {
        WaitValue32Fn f = wait_fn();
        if (f) {
            const unsigned flags = kWaitGeq | ((w->flush && can_flush(dev)) ? kWaitFlush : 0u);
            const int rc = f((void*) s, (unsigned long long) (uintptr_t) d, w->value, flags);
            if (rc == 0) {
                w->used = FORMHP_PF_SWAIT_MEMOP;
                w->flushed = (flags & kWaitFlush) ? 1 : 0;
                return FORMHP_PF_OK;
            }
            w->cuda_error = rc;
            if (w->mode == FORMHP_PF_SWAIT_AUTO) g_wait_state.store(-1);  // not usable here: auto takes the kernel from now on
        }
        if (w->mode == FORMHP_PF_SWAIT_MEMOP) return FORMHP_PF_ECUDA;
    }
    const uint64_t to = (uint64_t) (w->timeout_ns > 0 ? w->timeout_ns : FORMHP_PF_SWAIT_DEFAULT_TIMEOUT_NS);
    fhpf_stream_wait_kernel<<<1, 32, 0, s>>>((const uint32_t*) d, w->value, to, status_view(w->status));
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        w->cuda_error = (int64_t) e;
        return FORMHP_PF_ECUDA | ((int) e << 16);
    }
    w->used = FORMHP_PF_SWAIT_KERNEL;
    return FORMHP_PF_OK;
}

// formhp-se5-1108: the stream writes a word (host-mapped or device memory, e.g. a credit into a peer's BAR1 window); never blocks the thread
int formhp_pf_stream_write_u32(FormhpPfStreamOp* w)
{
    if (!w || !w->addr || w->mode < FORMHP_PF_SWAIT_AUTO || w->mode > FORMHP_PF_SWAIT_KERNEL) return FORMHP_PF_EARG;
    w->used = 0;
    w->cuda_error = 0;
    w->flushed = 0;
    DeviceScope ds(w->cuda_device);
    if (!ds.ok) return FORMHP_PF_ECUDA;
    cudaStream_t s = (cudaStream_t) w->stream;
    void* d = nullptr;
    int ev = device_view(w->addr, w->device, &d);
    if (ev) {
        w->cuda_error = ev;
        return FORMHP_PF_EARG;
    }
    if (w->mode != FORMHP_PF_SWAIT_KERNEL) {
        WriteValue32Fn f = memop_fn();
        if (f) {
            const int rc = f((void*) s, (unsigned long long) (uintptr_t) d, w->value, 0u /* default: fence before the write */);
            if (rc == 0) {
                w->used = FORMHP_PF_SWAIT_MEMOP;
                return FORMHP_PF_OK;
            }
            w->cuda_error = rc;
        }
        if (w->mode == FORMHP_PF_SWAIT_MEMOP) return FORMHP_PF_ECUDA;
    }
    fhpf_stream_write_kernel<<<1, 32, 0, s>>>((uint32_t*) d, w->value);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        w->cuda_error = (int64_t) e;
        return FORMHP_PF_ECUDA | ((int) e << 16);
    }
    w->used = FORMHP_PF_SWAIT_KERNEL;
    return FORMHP_PF_OK;
}

// formhp-se5-1108: the stream ops' own ABI (optional symbols; the library's ABI 6 vector is unchanged)
int formhp_pf_se5_abi(uint64_t* out, int n)
{
    const uint64_t v[5] = {FORMHP_PF_SE5_ABI_VERSION, sizeof(FormhpPfStreamOp), offsetof(FormhpPfStreamOp, timeout_ns),
                           offsetof(FormhpPfStreamOp, status), 1u /* cuda build */};
    if (!out || n < 5) return -1;
    for (int i = 0; i < 5; ++i) out[i] = v[i];
    return 5;
}

int formhp_pf_abi(uint64_t* out, int n)
{
    const uint64_t v[10] = {FORMHP_PF_ABI_VERSION, sizeof(FormhpPfClassify), offsetof(FormhpPfClassify, n), offsetof(FormhpPfClassify, flags),
                            sizeof(FormhpPfWait), sizeof(FormhpPfWaitOut), sizeof(FormhpPfRead), 1u /* cuda build */, sizeof(FormhpPfPut),
                            sizeof(FormhpPfFlag)};
    if (!out || n < 10) return -1;
    for (int i = 0; i < 10; ++i) out[i] = v[i];
    return 10;
}

// ONE call per MoE layer: [memset of the stats block] + one kernel on ``stream`` (the caller's current stream). Returns 0 or a code.
int formhp_pf_classify(const FormhpPfClassify* a, void* stream)
{
    if (!a || !fhpf_args_ok(*a)) return FORMHP_PF_EARG;
    cudaStream_t s = (cudaStream_t) stream;
    if ((a->flags & FORMHP_PF_ZERO_STATS) && a->stats) {
        cudaError_t e = cudaMemsetAsync(a->stats, 0, (size_t) fhpf_stats_words(*a) * sizeof(int64_t), s);
        if (e != cudaSuccess) return FORMHP_PF_ECUDA | ((int) e << 16);
    }
    if (a->n == 0) return FORMHP_PF_OK;
    const int threads = 256;
    int64_t blocks = (a->n + threads - 1) / threads;
    if (blocks > 1024) blocks = 1024;
    fhpf_classify_kernel<<<(unsigned) blocks, threads, 0, s>>>(*a);
    cudaError_t e = cudaGetLastError();
    return e == cudaSuccess ? FORMHP_PF_OK : (FORMHP_PF_ECUDA | ((int) e << 16));
}

// spin on one flag word until ``fhpf_not_older(word, want)`` or ``budget_ns`` passed. The GIL is released by ctypes for the call.
int formhp_pf_wait_u32(const FormhpPfWait* w, FormhpPfWaitOut* o)
{
    if (!w || !o || !w->addr) return FORMHP_PF_EARG;
    std::memset(o, 0, sizeof(*o));
    const int64_t t0 = now_ns();
    DeviceScope ds(w->device ? w->cuda_device : -1);
    if (!ds.ok) {
        o->cuda_error = (int64_t) cudaErrorInvalidDevice;
        return FORMHP_PF_ECUDA;
    }
    int dev = -1;
    if (w->device && cudaGetDevice(&dev) != cudaSuccess) return FORMHP_PF_ECUDA;
    for (;;) {
        uint32_t v = 0;
        if (w->device) {
            // formhp-pdconcfix-1030: bounded by what is left of the budget -- a copy that does not land is no failure, the spin
            // goes on (or returns not ready at the budget end; Python checks deadline + liveness between calls)
            const int64_t left = w->budget_ns - (now_ns() - t0);
            int e = dev_read(dev, w->addr, &v, 4, left > kReadFloorNs ? left : kReadFloorNs);
            if (e == (int) cudaErrorNotReady) {
                if (now_ns() - t0 >= w->budget_ns) {
                    o->end_ns = now_ns();
                    return FORMHP_PF_OK;
                }
                continue;
            }
            if (e) {
                o->cuda_error = e;
                return FORMHP_PF_ECUDA;
            }
        } else {
            v = __atomic_load_n((const uint32_t*) w->addr, __ATOMIC_ACQUIRE);
        }
        o->polls += 1;
        o->value = v;
        if (fhpf_not_older(v, w->want)) {
            o->ready = 1;
            if (w->hdr_addr && w->hdr_words > 0 && w->hdr_words <= 4) {  // formhp-pfglue-1028: the header in the same call
                const size_t n = (size_t) w->hdr_words * 4u;
                if (w->device) {
                    const int64_t left = w->budget_ns - (now_ns() - t0);
                    int e = dev_read(dev, w->hdr_addr, o->hdr, n, left > kReadFloorNs ? left : kReadFloorNs);
                    if (e == (int) cudaErrorNotReady) {  // the flag is in, its header not yet read: not ready, the next call reads both
                        o->ready = 0;
                        std::memset(o->hdr, 0, sizeof(o->hdr));
                        o->end_ns = now_ns();
                        return FORMHP_PF_OK;
                    }
                    if (e) {
                        o->cuda_error = e;
                        return FORMHP_PF_ECUDA;
                    }
                } else {
                    __atomic_thread_fence(__ATOMIC_ACQUIRE);
                    std::memcpy(o->hdr, w->hdr_addr, n);
                }
            }
            o->end_ns = now_ns();
            return FORMHP_PF_OK;
        }
        if (fhpf_is_stale(v, w->want)) o->stale += 1;
        const int64_t t = now_ns();
        if (t - t0 >= w->budget_ns) {
            o->end_ns = t;
            return FORMHP_PF_OK;
        }
    }
}

// formhp-pfcollect-1107: the first of several host-memory flag words (one shared body, formhp_pf_common.h; no CUDA call)
// DEVICE mode (``w->block_addr``): a landing window in device memory (the live host window is a CUDA uint8 tensor: the 3080s and V100s write into it).
// One copy of the whole flag block per scan, then the header of each ready word; all on this thread's private read stream, bounded by the budget.
static int wait_any_dev(const FormhpPfWaitAny* w, FormhpPfWaitAnyOut* o)
{
    if (!w || !o || w->n < 1 || w->n > FORMHP_PF_MAX_ANY || w->open_mask == 0 || (w->open_mask >> w->n) != 0) return FORMHP_PF_EARG;
    if (w->block_words < 1 || w->block_words > FORMHP_PF_ANY_BLOCK_WORDS) return FORMHP_PF_EARG;
    for (int i = 0; i < w->n; ++i)
        if (((w->open_mask >> i) & 1) && (w->word_idx[i] < 0 || w->word_idx[i] >= w->block_words)) return FORMHP_PF_EARG;
    std::memset(o, 0, sizeof(*o));
    const int64_t t0 = now_ns();
    DeviceScope ds(w->cuda_device);
    if (!ds.ok) return FORMHP_PF_ECUDA;
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess) return FORMHP_PF_ECUDA;
    uint32_t blk[FORMHP_PF_ANY_BLOCK_WORDS];
    const size_t nbytes = (size_t) w->block_words * 4u;
    for (;;) {
        const int64_t left = w->budget_ns - (now_ns() - t0);
        int e = dev_read(dev, w->block_addr, blk, nbytes, left > kReadFloorNs ? left : kReadFloorNs);
        if (e == (int) cudaErrorNotReady) {
            if (now_ns() - t0 >= w->budget_ns) {
                o->end_ns = now_ns();
                return FORMHP_PF_OK;
            }
            continue;
        }
        if (e) {
            o->cuda_error = e;
            return FORMHP_PF_ECUDA;
        }
        o->polls += 1;
        int32_t mask = 0;
        for (int i = 0; i < w->n; ++i) {
            if (!((w->open_mask >> i) & 1)) continue;
            const uint32_t v = blk[w->word_idx[i]];
            if (fhpf_not_older(v, w->want[i])) mask |= (1 << i);
            else if (fhpf_is_stale(v, w->want[i])) o->stale += 1;
        }
        if (mask) {
            if (w->hdr_words > 0 && w->hdr_words <= 4) {
                for (int i = 0; i < w->n; ++i) {
                    if (!((mask >> i) & 1) || !w->hdr_addr[i]) continue;
                    const int64_t l2 = w->budget_ns - (now_ns() - t0);
                    int h = dev_read(dev, w->hdr_addr[i], o->hdr[i], (size_t) w->hdr_words * 4u, l2 > kReadFloorNs ? l2 : kReadFloorNs);
                    if (h == (int) cudaErrorNotReady) {  // a flag is in, its header copy not landed: not ready, the next call reads both again
                        std::memset(o->hdr, 0, sizeof(o->hdr));
                        o->ready_mask = 0;
                        o->end_ns = now_ns();
                        return FORMHP_PF_OK;
                    }
                    if (h) {
                        o->cuda_error = h;
                        return FORMHP_PF_ECUDA;
                    }
                }
            }
            o->ready_mask = mask;
            o->end_ns = now_ns();
            return FORMHP_PF_OK;
        }
        const int64_t t = now_ns();
        if (t - t0 >= w->budget_ns) {
            o->end_ns = t;
            return FORMHP_PF_OK;
        }
    }
}

int formhp_pf_wait_any_u32(const FormhpPfWaitAny* w, FormhpPfWaitAnyOut* o)
{
    if (w && w->block_addr) return wait_any_dev(w, o);
    return fhpf_wait_any_host(w, o);
}

int formhp_pf_read(const FormhpPfRead* r)
{
    if (!r || !r->src || !r->dst || r->nbytes < 0) return FORMHP_PF_EARG;
    if (!r->device) {
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
        std::memcpy(r->dst, r->src, (size_t) r->nbytes);
        return FORMHP_PF_OK;
    }
    DeviceScope ds(r->cuda_device);
    if (!ds.ok) return FORMHP_PF_ECUDA;
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess) return FORMHP_PF_ECUDA;
    int e = dev_read(dev, r->src, r->dst, (size_t) r->nbytes, -1);
    return e ? (FORMHP_PF_ECUDA | (e << 16)) : FORMHP_PF_OK;
}

// formhp-pdconcfix-1030: formhp_pf_read that never waits longer than ``budget_ns`` (>= 0; 0 = one query) for a device copy:
// FORMHP_PF_EBUSY when it did not land (r->dst untouched). For a caller that must stay responsive -- lane D's ack-release poll inside
// the armed round, whose own loop is the only thing that can release the spin a stalled copy might be queued behind.
int formhp_pf_read_try(const FormhpPfRead* r, int64_t budget_ns)
{
    if (!r || !r->src || !r->dst || r->nbytes < 0) return FORMHP_PF_EARG;
    if (!r->device) {
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
        std::memcpy(r->dst, r->src, (size_t) r->nbytes);
        return FORMHP_PF_OK;
    }
    DeviceScope ds(r->cuda_device);
    if (!ds.ok) return FORMHP_PF_ECUDA;
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess) return FORMHP_PF_ECUDA;
    int e = dev_read(dev, r->src, r->dst, (size_t) r->nbytes, budget_ns < 0 ? 0 : budget_ns);
    if (e == (int) cudaErrorNotReady) return FORMHP_PF_EBUSY;
    return e ? (FORMHP_PF_ECUDA | (e << 16)) : FORMHP_PF_OK;
}

// formhp-pfwarm-1030: every kernel of this library loaded + launched once on ``cuda_device`` (or the current device when < 0),
// synchronized on a private stream, and the device's put ring made -- at library load, BEFORE any armed spin exists on the card.
//
// Why. CUDA loads a kernel lazily at its first launch (CUDA_MODULE_LOADING=LAZY, the default since CUDA 12.2/12.3; the engine
// exports "AUTO" (entrypoints/engine.py), not a documented value -- the live ranks of formb211 run with exactly that). "Loading kernels might require context synchronization" (CUDA
// Programming Guide, Lazy Loading, "Concurrent execution"): the loader takes the context's lock and waits for the device to drain.
// formb211 (boot 16e34ba40 1030_225003, py-spy of TP1 and TP2): the FIRST prefill chunk of the boot reached the peers
// while lane D sat in its idle armed round (no decode running) -- lane P hung in cuLaunchKernel of fhpf_classify_kernel (the load,
// waiting for the drain), lane D's main thread in pthread_rwlock_rdlock under cuMemcpyDtoHAsync (the ack-release read), and the
// armed layer-0 spin, whose only release is that very thread's mirror word, never left: the host's FormhpPeerDeadline after 10 s.
// NVIDIA's remedy: "preload all kernels that you hope to execute concurrently prior to launching them"; cudaFuncGetAttributes
// "will ensure that the kernel is loaded without changing the state". The launch (n = 0: the grid-stride loop runs no iteration)
// covers whatever the attribute query does not.
int formhp_pf_warm(int cuda_device, int64_t* out, int n)
{
    if (!out || n < FORMHP_PF_WARM_WORDS) return FORMHP_PF_EARG;
    for (int i = 0; i < n; ++i) out[i] = 0;
    const int64_t t0 = now_ns();
    out[0] = kWarmKernelCount;
    DeviceScope ds(cuda_device);
    if (!ds.ok) {
        out[4] = (int64_t) cudaErrorInvalidDevice;
        return FORMHP_PF_ECUDA;
    }
    int dev = -1;
    cudaError_t e = cudaGetDevice(&dev);
    cudaStream_t s = nullptr;
    if (e == cudaSuccess) e = cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
    for (int k = 0; e == cudaSuccess && k < kWarmKernelCount; ++k) {
        cudaFuncAttributes fa;
        e = cudaFuncGetAttributes(&fa, kWarmKernels[k].fn);
        if (e == cudaSuccess) out[1] += 1;
    }
    if (e == cudaSuccess) {
        FormhpPfClassify a;
        std::memset(&a, 0, sizeof(a));  // n = 0, no stats: the kernel runs no iteration and touches no memory
        fhpf_classify_kernel<<<1, 32, 0, s>>>(a);
        e = cudaGetLastError();
        // formhp-se5-1108: the stream ops' kernels on a scratch word that is already "in" (0 not older than 0): no wait, one store
        uint32_t* scratch = nullptr;
        if (e == cudaSuccess) e = cudaMalloc((void**) &scratch, 4);
        if (e == cudaSuccess) e = cudaMemsetAsync(scratch, 0, 4, s);
        if (e == cudaSuccess) {
            fhpf_stream_wait_kernel<<<1, 32, 0, s>>>(scratch, 0u, 1000000ull, nullptr);
            e = cudaGetLastError();
        }
        if (e == cudaSuccess) {
            fhpf_stream_write_kernel<<<1, 32, 0, s>>>(scratch, 0u);
            e = cudaGetLastError();
        }
        if (e == cudaSuccess) e = cudaStreamSynchronize(s);
        if (scratch) {
            const cudaError_t ef = cudaFree(scratch);
            if (e == cudaSuccess) e = ef;
        }
        if (e == cudaSuccess) out[2] = kWarmKernelCount;
    }
    if (e == cudaSuccess) {
        // the put ring (pinned + device words + 256 events) of this device: made here, not by the first put inside a window
        std::lock_guard<std::mutex> lk(g_put_mu);
        PutRing* r = nullptr;
        const int e0 = ring_for(dev, &r);
        if (e0) e = (cudaError_t) e0;
        else out[3] = 1;
    }
    if (e == cudaSuccess) {
        // formhp-se5-1108: the driver's stream wait / write and this device's flush capability resolved here, not inside a window
        (void) memop_fn();
        (void) wait_fn();
        (void) can_flush(dev);
    }
    if (s) (void) cudaStreamDestroy(s);
    out[4] = (int64_t) e;
    out[5] = now_ns() - t0;
    return e == cudaSuccess ? FORMHP_PF_OK : (FORMHP_PF_ECUDA | ((int) e << 16));
}

}  // extern "C"
