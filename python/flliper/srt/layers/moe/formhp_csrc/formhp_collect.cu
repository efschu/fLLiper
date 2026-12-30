// SPDX-License-Identifier: Apache-2.0
// nemochonk-1223 FORMHP-COLLECT-WINDOW, the CUDA build (contract and the why: formhp_collect.h). nvcc, one .so per source hash, loaded by layers/moe/formhp_collect_window.py.
#include <cuda_runtime.h>

#include <atomic>
#include <chrono>
#include <cstring>
#include <new>
#include <thread>
#include <vector>

#include "formhp_collect.h"

namespace {

typedef int (*StreamOpFn)(FormhpPfStreamOp*);

__global__ void fhcol_add_dense_kernel(FhcolDense a)
{
    const int64_t stride = (int64_t) gridDim.x * blockDim.x;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < a.units; i += stride) fhcol_dense_unit(a, i);
}

__global__ void fhcol_add_hits_kernel(FhcolHits a)
{
    const int64_t stride = (int64_t) gridDim.x * blockDim.x;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < a.units; i += stride) fhcol_hit_unit(a, i);
}

// A slot in host memory: only the card knows how many rows count, so a kernel reads them through the slot's device address -- a copy of fixed length moved every row of the
// chunk over the link (10 MiB a chunk) for the few that hit. The writer put rows -> fence -> flag; the stream's wait saw the flag, and every reading thread loads it once
// more with acquire at system scope: its loads behind that see the rows the writer had finished before the flag.
struct LandArgs {
    const uint32_t* flag;
    const unsigned char* slot;      // header first
    unsigned char* dst;
    const int32_t* hits;            // null = every row
    uint32_t* header;               // pinned row or null
    int64_t rows, row_bytes;
    int32_t k, pad_;
};

__device__ __forceinline__ uint32_t fhcol_acquire(const uint32_t* p)
{
    uint32_t v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__global__ void fhcol_land_kernel(LandArgs a)
{
    (void) fhcol_acquire(a.flag);
    int64_t rows = a.rows;
    if (a.hits) {
        const int64_t n = a.hits[a.k];
        rows = n < 0 ? 0 : (n < a.rows ? n : a.rows);
    }
    const uint2* src = (const uint2*) (a.slot + FORMHP_COL_HEADER_BYTES);
    uint2* dst = (uint2*) a.dst;
    const int64_t units = rows * a.row_bytes / 8;
    const int64_t stride = (int64_t) gridDim.x * blockDim.x;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < units; i += stride) dst[i] = src[i];
    if (a.header && blockIdx.x == 0 && threadIdx.x < 4) {
        // the third word (n_chunks) nobody reads here: with hit rows the card's own count of them goes out in it, the host compares it with the seat's
        a.header[threadIdx.x] = (a.hits && threadIdx.x == 2) ? (uint32_t) a.hits[a.k] : ((const uint32_t*) a.slot)[threadIdx.x];
        __threadfence_system();
    }
}

struct WarmKernel {
    const void* fn;
    const char* name;
};
// every __global__ of this file (test_formhp_collect_window_1223 checks the table against the source)
const WarmKernel kKernels[] = {
    {(const void*) fhcol_add_dense_kernel, "fhcol_add_dense_kernel"},
    {(const void*) fhcol_add_hits_kernel, "fhcol_add_hits_kernel"},
    {(const void*) fhcol_land_kernel, "fhcol_land_kernel"},
};
constexpr int kKernelCount = (int) (sizeof(kKernels) / sizeof(kKernels[0]));

int64_t now_ns()
{
    return (int64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

int cuda_rc(cudaError_t e) { return e == cudaSuccess ? FORMHP_PF_OK : (FORMHP_PF_ECUDA | ((int) e << 16)); }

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
        if (prev == want) prev = -1;
    }
    ~DeviceScope()
    {
        if (prev >= 0) cudaSetDevice(prev);
    }
};

struct Handle {
    FormhpColOpen o;                // flags, slots, credits, header rows: as this card addresses them
    uint32_t* header_card = nullptr;
    std::vector<FormhpColExpect> expect;
    std::vector<cudaEvent_t> ev;
    std::atomic<int64_t> next{0};

    cudaEvent_t event_of(int64_t ticket) const { return ev[(size_t) (ticket % (int64_t) ev.size())]; }
    // a ticket whose event was given out again: its work ran long ago (the exchange never leads by that many links)
    bool gone(int64_t ticket) const { return ticket < 0 || next.load() - ticket > (int64_t) ev.size(); }
};

int card_address(uint64_t* p)
{
    void* d = nullptr;
    const cudaError_t e = cudaHostGetDevicePointer(&d, (void*) (uintptr_t) *p, 0);
    if (e != cudaSuccess || !d) {
        cudaGetLastError();
        return cuda_rc(e != cudaSuccess ? e : cudaErrorInvalidValue);
    }
    *p = (uint64_t) (uintptr_t) d;
    return FORMHP_PF_OK;
}

struct CudaOps {
    Handle& h;
    FormhpColQueue& q;

    int fail(cudaError_t e)
    {
        q.cuda_error = (int64_t) e;
        return cuda_rc(e);
    }

    int wait(int s, int slot, uint32_t use)
    {
        const FormhpColSeat& c = h.o.seat[s];
        FormhpPfStreamOp op;
        std::memset(&op, 0, sizeof(op));
        op.stream = c.stream;
        op.addr = (const void*) (uintptr_t) c.flag[slot];
        op.value = use;
        op.device = 1;                                      // the address of this card, whatever memory it is
        op.mode = FORMHP_PF_SWAIT_AUTO;
        op.flush = (h.o.flush && c.mem_device) ? 1 : 0;
        op.cuda_device = -1;
        op.timeout_ns = h.o.timeout_ns;
        op.status = c.status;
        const int rc = ((StreamOpFn) h.o.wait_fn)(&op);
        if (rc) {
            q.cuda_error = op.cuda_error;
            return rc;
        }
        if (op.used == FORMHP_PF_SWAIT_MEMOP) q.waits_memop += 1;
        else q.waits_kernel += 1;
        return FORMHP_PF_OK;
    }

    int land(int s, int slot, uint32_t /*use*/, uint64_t dst, int64_t rows, uint64_t hits, int k, int header_row)
    {
        const FormhpColSeat& c = h.o.seat[s];
        const unsigned char* src = (const unsigned char*) (uintptr_t) c.slot[slot];
        cudaStream_t st = (cudaStream_t) c.stream;
        if (c.mem_device && !hits) {
            cudaError_t e = cudaSuccess;
            if (header_row >= 0) e = cudaMemcpyAsync(h.o.header_rows + (size_t) header_row * 4, src, FORMHP_COL_HEADER_BYTES, cudaMemcpyDeviceToHost, st);
            if (e == cudaSuccess)
                e = cudaMemcpyAsync((void*) (uintptr_t) dst, src + FORMHP_COL_HEADER_BYTES, (size_t) (rows * q.row_bytes), cudaMemcpyDeviceToDevice, st);
            return e == cudaSuccess ? FORMHP_PF_OK : fail(e);
        }
        LandArgs a;
        std::memset(&a, 0, sizeof(a));
        a.flag = (const uint32_t*) (uintptr_t) c.flag[slot];
        a.slot = src;
        a.dst = (unsigned char*) (uintptr_t) dst;
        a.hits = (const int32_t*) (uintptr_t) hits;
        a.header = header_row >= 0 ? h.header_card + (size_t) header_row * 4 : nullptr;
        a.rows = rows;
        a.row_bytes = q.row_bytes;
        a.k = k;
        const int64_t units = rows * q.row_bytes / 8;
        int64_t blocks = (units + 256 * 8 - 1) / (256 * 8);
        blocks = blocks < 1 ? 1 : (blocks > 1024 ? 1024 : blocks);
        fhcol_land_kernel<<<(unsigned) blocks, 256, 0, st>>>(a);
        const cudaError_t e = cudaGetLastError();
        return e == cudaSuccess ? FORMHP_PF_OK : fail(e);
    }

    int credit(int s, int slot, uint32_t use, int64_t ticket)
    {
        const FormhpColSeat& c = h.o.seat[s];
        if (c.credit_kind == FORMHP_COL_CREDIT_COPY) {
            const size_t i = (size_t) (ticket % (int64_t) h.ev.size());
            h.o.words_host[i] = use;                        // the word's last copy ran as long ago as its event
            cudaError_t e = cudaMemcpyAsync(h.o.words_card + i, h.o.words_host + i, 4, cudaMemcpyHostToDevice, (cudaStream_t) c.stream);
            if (e == cudaSuccess) e = cudaMemcpyAsync((void*) (uintptr_t) c.credit[slot], h.o.words_card + i, 4, cudaMemcpyDefault, (cudaStream_t) c.stream);
            return e == cudaSuccess ? FORMHP_PF_OK : fail(e);
        }
        FormhpPfStreamOp op;
        std::memset(&op, 0, sizeof(op));
        op.stream = c.stream;
        op.addr = (const void*) (uintptr_t) c.credit[slot];
        op.value = use;
        op.device = 1;
        op.mode = FORMHP_PF_SWAIT_AUTO;
        op.cuda_device = -1;
        const int rc = ((StreamOpFn) h.o.write_fn)(&op);
        if (rc) q.cuda_error = op.cuda_error;
        return rc;
    }

    int stamp(int s, int64_t ticket)
    {
        const cudaError_t e = cudaEventRecord(h.event_of(ticket), (cudaStream_t) h.o.seat[s].stream);
        return e == cudaSuccess ? FORMHP_PF_OK : fail(e);
    }
};

unsigned add_blocks(int64_t units)
{
    int64_t b = (units + 256 * 8 - 1) / (256 * 8);
    return (unsigned) (b < 1 ? 1 : (b > 8192 ? 8192 : b));
}

}  // namespace

extern "C" {

int formhp_col_abi(uint64_t* out, int n)
{
    const uint64_t v[8] = {FORMHP_COL_ABI_VERSION, sizeof(FormhpColOpen), sizeof(FormhpColQueue), sizeof(FormhpColAdd), offsetof(FormhpColOpen, wait_fn),
                           offsetof(FormhpColQueue, event0), offsetof(FormhpColAdd, rows), 1u /* cuda build */};
    if (!out || n < 8) return -1;
    for (int i = 0; i < 8; ++i) out[i] = v[i];
    return 8;
}

int formhp_col_close(void* handle)
{
    Handle* h = (Handle*) handle;
    if (!h) return FORMHP_PF_OK;
    for (cudaEvent_t e : h->ev)
        if (e) cudaEventDestroy(e);
    delete h;
    return FORMHP_PF_OK;
}

int formhp_col_open(const FormhpColOpen* o, void** out)
{
    if (!out || !fhcol_open_ok(o) || !o->wait_fn || !o->write_fn) return FORMHP_PF_EARG;
    *out = nullptr;
    DeviceScope ds(o->cuda_device);
    if (!ds.ok) return FORMHP_PF_ECUDA;
    Handle* h = new (std::nothrow) Handle;
    if (!h) return FORMHP_PF_EARG;
    h->o = *o;
    int rc = FORMHP_PF_OK;
    for (int s = 0; s < FORMHP_COL_MAX_SEATS && !rc; ++s) {
        FormhpColSeat& c = h->o.seat[s];
        if (!c.in_use) continue;
        for (int d = 0; d < o->depth && !rc; ++d) {
            if (!c.mem_device) rc = card_address(&c.flag[d]);
            if (!rc && !c.mem_device) rc = card_address(&c.slot[d]);
            if (!rc && !c.credit_device) rc = card_address(&c.credit[d]);
        }
    }
    if (!rc && o->header_cap) {
        uint64_t p = (uint64_t) (uintptr_t) o->header_rows;
        rc = card_address(&p);
        h->header_card = (uint32_t*) (uintptr_t) p;
    }
    h->expect.assign((size_t) o->header_cap + 1, FormhpColExpect{});
    h->ev.assign((size_t) o->events, nullptr);
    for (size_t i = 0; i < h->ev.size() && !rc; ++i) rc = cuda_rc(cudaEventCreateWithFlags(&h->ev[i], cudaEventDefault));
    if (rc) {
        formhp_col_close(h);
        return rc;
    }
    *out = h;
    return FORMHP_PF_OK;
}

int formhp_col_queue(void* handle, FormhpColQueue* q)
{
    Handle* h = (Handle*) handle;
    if (!h || !fhcol_queue_ok(h->o, q)) return FORMHP_PF_EARG;
    DeviceScope ds(h->o.cuda_device);
    if (!ds.ok) return FORMHP_PF_ECUDA;
    int seats = 0;
    for (int s = 0; s < FORMHP_COL_MAX_SEATS; ++s) seats += (int) ((q->seat_mask >> s) & 1);
    CudaOps ops{*h, *q};
    return fhcol_walk(h->o, q, h->next.fetch_add((int64_t) seats * (q->k1 - q->k0)), h->expect.data(), ops);
}

// after the links ran: the first header row of [first, first + n) that does not say what its link expected (``want``), -1 = all do
int formhp_col_check(void* handle, int first, int n, FormhpColExpect* want)
{
    Handle* h = (Handle*) handle;
    if (!h || first < 0 || n < 0 || first + n > h->o.header_cap) return -2;
    const int bad = fhcol_check(h->o, h->expect.data(), first, n);
    if (bad >= 0 && want) *want = h->expect[(size_t) bad];
    return bad;
}

int formhp_col_add(void* handle, FormhpColAdd* a)
{
    Handle* h = (Handle*) handle;
    FhcolDense dense;
    FhcolHits hits[FORMHP_COL_MAX_SEATS];
    int n_hits = 0;
    if (!h || !a || !fhcol_split(h->o, *a, &dense, hits, &n_hits)) return FORMHP_PF_EARG;
    a->cuda_error = 0;
    DeviceScope ds(h->o.cuda_device);
    if (!ds.ok) return FORMHP_PF_ECUDA;
    cudaStream_t st = (cudaStream_t) a->stream;
    cudaError_t e = cudaSuccess;
    for (int s = 0; s < FORMHP_COL_MAX_SEATS && e == cudaSuccess; ++s)
        if (((a->seat_mask >> s) & 1) && !h->gone(a->event[s])) e = cudaStreamWaitEvent(st, h->event_of(a->event[s]), 0);
    if (e == cudaSuccess && dense.n) {
        fhcol_add_dense_kernel<<<add_blocks(dense.units), 256, 0, st>>>(dense);
        e = cudaGetLastError();
    }
    for (int i = 0; i < n_hits && e == cudaSuccess; ++i) {
        fhcol_add_hits_kernel<<<add_blocks(hits[i].units), 256, 0, st>>>(hits[i]);
        e = cudaGetLastError();
    }
    a->cuda_error = (int64_t) e;
    return cuda_rc(e);
}

// an event of the ring on any stream (the round's zero): the ticket, or -1
int64_t formhp_col_stamp(void* handle, void* stream)
{
    Handle* h = (Handle*) handle;
    if (!h) return -1;
    DeviceScope ds(h->o.cuda_device);
    const int64_t t = h->next.fetch_add(1);
    return ds.ok && cudaEventRecord(h->event_of(t), (cudaStream_t) stream) == cudaSuccess ? t : -1;
}

// 1 = ran, 0 = not yet, else a code
int formhp_col_event_query(void* handle, int64_t ticket)
{
    Handle* h = (Handle*) handle;
    if (!h) return FORMHP_PF_EARG;
    if (h->gone(ticket)) return 1;
    const cudaError_t e = cudaEventQuery(h->event_of(ticket));
    if (e == cudaSuccess) return 1;
    if (e == cudaErrorNotReady) {
        cudaGetLastError();
        return 0;
    }
    return cuda_rc(e);
}

// ``stream`` runs what is queued on it from now on only after the ticket's work
int formhp_col_event_wait(void* handle, int64_t ticket, void* stream)
{
    Handle* h = (Handle*) handle;
    if (!h) return FORMHP_PF_EARG;
    if (h->gone(ticket)) return FORMHP_PF_OK;
    return cuda_rc(cudaStreamWaitEvent((cudaStream_t) stream, h->event_of(ticket), 0));
}

// the calling thread waits, at most ``budget_ns``: 1 = ran, 0 = the time is up, else a code. It sleeps between two looks: the host keeps a lead of a whole window, a wake-up
// some ten microseconds late costs the card nothing, and the core is free for the loaders meanwhile
int formhp_col_event_sync(void* handle, int64_t ticket, int64_t budget_ns)
{
    const int64_t t0 = now_ns();
    for (int n = 0;; ++n) {
        const int got = formhp_col_event_query(handle, ticket);
        if (got) return got;
        if (now_ns() - t0 >= budget_ns) return 0;
        if (n < 32) std::this_thread::yield();
        else std::this_thread::sleep_for(std::chrono::microseconds(20));
    }
}

// ms from ``from`` to each ticket, on the card's clock (both ran); -1 where the card has no answer
int formhp_col_event_ms(void* handle, int64_t from, const int64_t* tickets, int n, float* out)
{
    Handle* h = (Handle*) handle;
    if (!h || !tickets || !out || n < 0) return FORMHP_PF_EARG;
    for (int i = 0; i < n; ++i) {
        float ms = -1.0f;
        if (h->gone(from) || h->gone(tickets[i]) || cudaEventElapsedTime(&ms, h->event_of(from), h->event_of(tickets[i])) != cudaSuccess) {
            cudaGetLastError();
            ms = -1.0f;
        }
        out[i] = ms;
    }
    return FORMHP_PF_OK;
}

// how many kernels the library has; with a device every one of them is loaded onto it (no launch: the self-test of formhp_collect_window runs them all)
int formhp_col_warm(int cuda_device)
{
    if (cuda_device >= 0) {
        DeviceScope ds(cuda_device);
        if (!ds.ok) return -1;
        for (int i = 0; i < kKernelCount; ++i) {
            cudaFuncAttributes at;
            if (cudaFuncGetAttributes(&at, kKernels[i].fn) != cudaSuccess) {
                cudaGetLastError();
                return -1;
            }
        }
    }
    return kKernelCount;
}

}  // extern "C"
