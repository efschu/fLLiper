// SPDX-License-Identifier: Apache-2.0
// nemochonk-1224 FORMHP-SEND-WINDOW, the CUDA build (contract and the why: formhp_send.h). nvcc, one .so per source hash, loaded by layers/moe/formhp_send_window.py.
#include <cuda_runtime.h>

#include <cstring>
#include <new>

#include "formhp_send.h"

// a scanned seat's two kernels are those of FORMHP-SEATPUT, from their one source; without their launchers, which want tvm_ffi (the guard is that file's own)
#define SRP_ON_HOST
#include "../../../../jit_kernel/csrc/moe/seat_rows_put.cuh"

namespace {

struct WarmKernel {
    const void* fn;
    const char* name;
};
const WarmKernel kKernels[] = {
    {(const void*) srp::scan_kernel, "srp::scan_kernel"},
    {(const void*) srp::pack_kernel, "srp::pack_kernel"},
};
constexpr int kKernelCount = (int) (sizeof(kKernels) / sizeof(kKernels[0]));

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

struct Ring {
    int64_t next = 0;
    cudaEvent_t ev[FORMHP_SND_SEGMENTS] = {};
    bool live[FORMHP_SND_SEGMENTS] = {};
};

struct Handle {
    FormhpSndOpen o;
    Ring ring[FORMHP_SND_MAX_SEATS];

    size_t word(int s, int64_t place) const { return ((size_t) s * (size_t) o.ring + (size_t) place) * FORMHP_SND_WORDS; }
};

struct CudaOps {
    Handle& h;
    FormhpSndPut& p;

    cudaStream_t st(int s) const { return (cudaStream_t) h.o.seat[s].stream; }
    int fail(cudaError_t e)
    {
        p.cuda_error = (int64_t) e;
        return cuda_rc(e);
    }
    int done(cudaError_t e, int calls)
    {
        p.calls += calls;
        return e == cudaSuccess ? FORMHP_PF_OK : fail(e);
    }

    struct Hooks {
        CudaOps& ops;
        int s;
        int leave(int g)
        {
            Ring& r = ops.h.ring[s];
            const cudaError_t e = cudaEventRecord(r.ev[g], ops.st(s));
            r.live[g] = e == cudaSuccess;
            return ops.done(e, 1);
        }
        int enter(int g)
        {
            Ring& r = ops.h.ring[s];
            if (!r.live[g]) return FORMHP_PF_OK;
            const cudaError_t e = cudaEventQuery(r.ev[g]);
            if (e == cudaErrorNotReady) {
                cudaGetLastError();
                return FORMHP_PF_EBUSY;     // the caller comes back: it holds the interpreter's lock, and who frees a stuck stream needs that
            }
            if (e != cudaSuccess) return ops.fail(e);
            r.live[g] = false;
            return FORMHP_PF_OK;
        }
    };

    int64_t words(int s, int n)
    {
        Hooks k{*this, s};
        return fhsnd_place(h.ring[s].next, h.o.ring, n, k);
    }
    uint32_t* host_words(int s, int64_t place) { return h.o.words_host + h.word(s, place); }

    int begin(int s)
    {
        if (p.scanned) return FORMHP_PF_OK;
        cudaError_t e = cudaSuccess;
        if (p.ready) {
            e = cudaStreamWaitEvent(st(s), (cudaEvent_t) p.ready, 0);
            p.calls += 1;
        }
        if (e == cudaSuccess && h.o.seat[s].kind == FORMHP_SND_HITS) {
            srp::scan_kernel<<<(unsigned) (p.k1 - p.k0), srp::SCAN_THREADS, srp::SCAN_THREADS * 4, st(s)>>>(
                (const int32_t*) (uintptr_t) p.ids[s], (const uint8_t*) (uintptr_t) p.tier, h.o.experts, h.o.seat[s].code, (int) p.rows, h.o.topk, p.sub, (int64_t*) (uintptr_t) p.ridx[s],
                (int32_t*) (uintptr_t) p.hits[s], (int32_t*) (uintptr_t) p.hits_host[s]);
            e = cudaGetLastError();
            if (e == cudaSuccess && p.lists[s]) e = cudaEventRecord((cudaEvent_t) p.lists[s], st(s));
            p.calls += 2;
        }
        return done(e, 0);
    }

    int send_words(int s, int64_t place, int n)
    {
        const size_t at = h.word(s, place);
        return done(cudaMemcpyAsync(h.o.words_card + at, h.o.words_host + at, (size_t) n * FORMHP_SND_WORDS * 4, cudaMemcpyHostToDevice, st(s)), 1);
    }

    int order(int s, int64_t ticket)
    {
        p.calls += 1;
        return ((FormhpSndOrderFn) p.order_fn)(p.order_handle, ticket, h.o.seat[s].stream);
    }

    int put(int s, const FhsndChunk& c)
    {
        const FormhpSndSeat& seat = h.o.seat[s];
        unsigned char* dst = (unsigned char*) (uintptr_t) seat.slot[c.slot];
        const uint32_t* words = h.o.words_card + h.word(s, c.words);
        const int64_t rb = (int64_t) h.o.hidden * 2, kb = (int64_t) h.o.topk * 4;
        const unsigned char* rows = (const unsigned char*) (uintptr_t) p.h + c.first * rb;
        const unsigned char* ids = (const unsigned char*) (uintptr_t) p.ids[s] + c.first * kb;
        const unsigned char* w = (const unsigned char*) (uintptr_t) p.w[s] + c.first * kb;
        cudaStream_t q = st(s);
        cudaError_t e;
        if (seat.kind == FORMHP_SND_HITS) {
            const int64_t strips = (c.rows + srp::PACK_ROWS - 1) / srp::PACK_ROWS;
            srp::pack_kernel<<<(unsigned) (seat.blocks > 0 && seat.blocks < strips ? seat.blocks : strips), srp::PACK_THREADS, 0, q>>>(
                dst, (const uint4*) rows, (const int32_t*) ids, (const int32_t*) w, (const int64_t*) (uintptr_t) p.ridx[s] + c.first, (const int32_t*) (uintptr_t) p.hits[s] + c.nth,
                (int32_t*) h.o.sink + s, (int) c.rows, h.o.hidden / 8, h.o.topk, p.seq, (uint32_t) c.k, (uint32_t) p.n_chunks);
            e = cudaGetLastError();
            p.calls += 1;
        } else {
            e = cudaMemcpyAsync(dst, words, FORMHP_SND_HEADER_BYTES, cudaMemcpyDefault, q);
            dst += FORMHP_SND_HEADER_BYTES;
            if (e == cudaSuccess) e = cudaMemcpyAsync(dst, rows, (size_t) (c.rows * rb), cudaMemcpyDefault, q);
            dst += c.rows * rb;
            if (e == cudaSuccess) e = cudaMemcpyAsync(dst, ids, (size_t) (c.rows * kb), cudaMemcpyDefault, q);
            dst += c.rows * kb;
            if (e == cudaSuccess) e = cudaMemcpyAsync(dst, w, (size_t) (c.rows * kb), cudaMemcpyDefault, q);
            p.calls += 4;
        }
        if (e == cudaSuccess && seat.fence) {
            e = cudaMemcpyAsync(h.o.sink + s, (const void*) (uintptr_t) seat.fence, 4, cudaMemcpyDefault, q);
            p.calls += 1;
        }
        if (e == cudaSuccess && seat.flag_fn) {     // host memory: behind the kernel, which has read its rows back, the stream writes the word (HostStagedExchangeTransport.set_flag)
            FormhpPfFlag f = {seat.stream, (void*) (uintptr_t) seat.flag[c.slot], h.o.words_host[h.word(s, c.words) + 4], FORMHP_PF_FLAG_AUTO, -1, 0, 0};
            const int rc = ((int (*)(FormhpPfFlag*)) seat.flag_fn)(&f);
            if (rc) p.cuda_error = f.cuda_error;
            return rc ? rc : done(e, 1);
        }
        if (e == cudaSuccess) e = cudaMemcpyAsync((void*) (uintptr_t) seat.flag[c.slot], words + 4, 4, cudaMemcpyDefault, q);
        return done(e, 1);
    }

    int end(int s, int64_t place, int n)
    {
        Hooks k{*this, s};
        return fhsnd_taken(&h.ring[s].next, h.o.ring, place, n, k);
    }
};

}  // namespace

extern "C" {

int formhp_snd_abi(uint64_t* out, int n)
{
    const uint64_t v[7] = {FORMHP_SND_ABI_VERSION, sizeof(FormhpSndSeat), sizeof(FormhpSndOpen), sizeof(FormhpSndPut), offsetof(FormhpSndOpen, words_host), offsetof(FormhpSndPut, order),
                           1u /* cuda build */};
    if (!out || n < 7) return -1;
    for (int i = 0; i < 7; ++i) out[i] = v[i];
    return 7;
}

int formhp_snd_close(void* handle)
{
    Handle* h = (Handle*) handle;
    if (!h) return FORMHP_PF_OK;
    for (Ring& r : h->ring)
        for (cudaEvent_t e : r.ev)
            if (e) cudaEventDestroy(e);
    delete h;
    return FORMHP_PF_OK;
}

int formhp_snd_open(const FormhpSndOpen* o, void** out)
{
    if (!out || !fhsnd_open_ok(o)) return FORMHP_PF_EARG;
    *out = nullptr;
    DeviceScope ds(o->cuda_device);
    if (!ds.ok) return FORMHP_PF_ECUDA;
    Handle* h = new (std::nothrow) Handle;
    if (!h) return FORMHP_PF_EARG;
    h->o = *o;
    cudaError_t e = cudaSuccess;
    for (int s = 0; s < FORMHP_SND_MAX_SEATS && e == cudaSuccess; ++s)
        for (int g = 0; h->o.seat[s].in_use && g < FORMHP_SND_SEGMENTS && e == cudaSuccess; ++g) e = cudaEventCreateWithFlags(&h->ring[s].ev[g], cudaEventDisableTiming);
    if (e != cudaSuccess) {
        formhp_snd_close(h);
        return cuda_rc(e);
    }
    *out = h;
    return FORMHP_PF_OK;
}

// ROWS and SCAN of the range alone (see the contract): formhp_snd_put with ``scanned`` 1 sends it afterwards
int formhp_snd_scan(void* handle, FormhpSndPut* p)
{
    Handle* h = (Handle*) handle;
    if (!h || !fhsnd_put_ok(h->o, p) || p->scanned) return FORMHP_PF_EARG;
    DeviceScope ds(h->o.cuda_device);
    if (!ds.ok) return FORMHP_PF_ECUDA;
    CudaOps ops{*h, *p};
    const int rc = fhsnd_scan(p, ops);
    p->scanned = rc == FORMHP_PF_OK;
    return rc;
}

// FORMHP_PF_OK = every request of the range is queued; FORMHP_PF_EBUSY = none is, ask again; else the round cannot go on
int formhp_snd_put(void* handle, FormhpSndPut* p)
{
    Handle* h = (Handle*) handle;
    if (!h || !fhsnd_put_ok(h->o, p)) return FORMHP_PF_EARG;
    DeviceScope ds(h->o.cuda_device);
    if (!ds.ok) return FORMHP_PF_ECUDA;
    CudaOps ops{*h, *p};
    return fhsnd_walk(h->o, p, ops);
}

// how many kernels the library has; with a device every one of them is loaded onto it
int formhp_snd_warm(int cuda_device)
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
