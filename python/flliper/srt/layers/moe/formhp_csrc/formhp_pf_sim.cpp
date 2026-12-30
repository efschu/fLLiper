// SPDX-License-Identifier: Apache-2.0
// formhp-pfcpp-1026: the CPU build of the prefill window's per-layer control (contract: formhp_pf_common.h). The SAME per-lookup functions
// as the CUDA kernel, run as a serial loop over host tensors (CPU ranks / the CPU tests: the rig's prefill windows run through it, and
// the tests compare it bit for bit with the Python tensor chain). A device-memory wait / read is refused (FORMHP_PF_ENOCUDA).
#include <chrono>
#include <cstring>

#include "formhp_pf_common.h"

namespace {
int64_t now_ns()
{
    return (int64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
}  // namespace

extern "C" {

int formhp_pf_abi(uint64_t* out, int n)
{
    const uint64_t v[10] = {FORMHP_PF_ABI_VERSION, sizeof(FormhpPfClassify), offsetof(FormhpPfClassify, n), offsetof(FormhpPfClassify, flags),
                            sizeof(FormhpPfWait), sizeof(FormhpPfWaitOut), sizeof(FormhpPfRead), 0u /* cpu build */, sizeof(FormhpPfPut),
                            sizeof(FormhpPfFlag)};
    if (!out || n < 10) return -1;
    for (int i = 0; i < 10; ++i) out[i] = v[i];
    return 10;
}

int formhp_pf_classify(const FormhpPfClassify* a, void* /*stream*/)
{
    if (!a || !fhpf_args_ok(*a)) return FORMHP_PF_EARG;
    if ((a->flags & FORMHP_PF_ZERO_STATS) && a->stats) std::memset(a->stats, 0, (size_t) fhpf_stats_words(*a) * sizeof(int64_t));
    for (int64_t i = 0; i < a->n; ++i) {
        const FhpfLookup o = fhpf_lookup(*a, i);
        if (fhpf_store(*a, i, o)) *a->over += 1;
        if (a->stats) {
            int64_t* st = a->stats;
            if (o.bad) st[0] += 1;
            if (a->flags & FORMHP_PF_COUNTS) st[2 + o.safe] += 1;
            if ((a->flags & FORMHP_PF_COLD_UNIQUE) && o.tier == FORMHP_PF_TIER_CPU && st[2 + a->E + o.safe] == 0) {
                st[2 + a->E + o.safe] = 1;
                st[1] += 1;
            }
        }
    }
    return FORMHP_PF_OK;
}

int formhp_pf_wait_u32(const FormhpPfWait* w, FormhpPfWaitOut* o)
{
    if (!w || !o || !w->addr) return FORMHP_PF_EARG;
    std::memset(o, 0, sizeof(*o));
    if (w->device) return FORMHP_PF_ENOCUDA;
    const int64_t t0 = now_ns();
    for (;;) {
        const uint32_t v = __atomic_load_n((const uint32_t*) w->addr, __ATOMIC_ACQUIRE);
        o->polls += 1;
        o->value = v;
        if (fhpf_not_older(v, w->want)) {
            o->ready = 1;
            if (w->hdr_addr && w->hdr_words > 0 && w->hdr_words <= 4) {  // formhp-pfglue-1028: the header in the same call
                __atomic_thread_fence(__ATOMIC_ACQUIRE);
                std::memcpy(o->hdr, w->hdr_addr, (size_t) w->hdr_words * 4u);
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
int formhp_pf_wait_any_u32(const FormhpPfWaitAny* w, FormhpPfWaitAnyOut* o)
{
    return fhpf_wait_any_host(w, o);
}

// etappe 4, CPU build: the same sequence with every address in host memory (memcpy in issue order) -- the tests check the layout /
// offsets / fence / flag order against the Python path; the CUDA build issues the same copies on a stream
int formhp_pf_put(const FormhpPfPut* p)
{
    if (!p || p->n_parts < 0 || p->n_parts > FORMHP_PF_MAX_PARTS || (p->n_parts && !p->dst) || (p->has_header && !p->dst)) return FORMHP_PF_EARG;
    if (p->fence_src && !p->fence_dst) return FORMHP_PF_EARG;
    unsigned char* dst = (unsigned char*) p->dst;
    if (p->has_header) std::memcpy(dst, p->header, 16);
    int64_t off = p->has_header ? 16 : 0;
    for (int k = 0; k < p->n_parts; ++k) {
        if (p->nbytes[k] > 0) std::memcpy(dst + off, p->src[k], (size_t) p->nbytes[k]);
        off += p->nbytes[k];
    }
    if (p->fence_src) std::memcpy(p->fence_dst, p->fence_src, 4);
    if (p->flag_dst) __atomic_store_n((uint32_t*) p->flag_dst, p->flag_value, __ATOMIC_RELEASE);
    return FORMHP_PF_OK;
}

int formhp_pf_stream_flag(FormhpPfFlag* f)
{
    if (!f || !f->host_ptr) return FORMHP_PF_EARG;
    f->used = 0;
    f->cuda_error = 0;
    return FORMHP_PF_ENOCUDA;  // no stream on a CPU rank: the caller stores directly
}

int formhp_pf_read(const FormhpPfRead* r)
{
    if (!r || !r->src || !r->dst || r->nbytes < 0) return FORMHP_PF_EARG;
    if (r->device) return FORMHP_PF_ENOCUDA;
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
    std::memcpy(r->dst, r->src, (size_t) r->nbytes);
    return FORMHP_PF_OK;
}

// formhp-pdconcfix-1030: the bounded read (CUDA build) -- host memory never waits, so it is the plain read here
int formhp_pf_read_try(const FormhpPfRead* r, int64_t /*budget_ns*/)
{
    return formhp_pf_read(r);
}

// formhp-se5-1108: the stream ops on a CPU rank -- no stream: the calling thread waits (with the budget, status on timeout) / stores
int formhp_pf_stream_wait_u32(FormhpPfStreamOp* w)
{
    if (!w || !w->addr || w->mode < FORMHP_PF_SWAIT_AUTO || w->mode > FORMHP_PF_SWAIT_KERNEL) return FORMHP_PF_EARG;
    return fhpf_stream_wait_host(w);
}

int formhp_pf_stream_write_u32(FormhpPfStreamOp* w)
{
    if (!w || !w->addr || w->mode < FORMHP_PF_SWAIT_AUTO || w->mode > FORMHP_PF_SWAIT_KERNEL) return FORMHP_PF_EARG;
    if (w->device) return FORMHP_PF_ENOCUDA;
    w->cuda_error = 0;
    w->flushed = 0;
    __atomic_store_n((uint32_t*) w->addr, w->value, __ATOMIC_RELEASE);
    w->used = FORMHP_PF_SWAIT_HOST;
    return FORMHP_PF_OK;
}

int formhp_pf_se5_abi(uint64_t* out, int n)
{
    const uint64_t v[5] = {FORMHP_PF_SE5_ABI_VERSION, sizeof(FormhpPfStreamOp), offsetof(FormhpPfStreamOp, timeout_ns),
                           offsetof(FormhpPfStreamOp, status), 0u /* cpu build */};
    if (!out || n < 5) return -1;
    for (int i = 0; i < 5; ++i) out[i] = v[i];
    return 5;
}

// formhp-pfwarm-1030: the CPU build has no kernels -- nothing to load, nothing that can wait behind an armed spin
int formhp_pf_warm(int /*cuda_device*/, int64_t* out, int n)
{
    if (!out || n < FORMHP_PF_WARM_WORDS) return FORMHP_PF_EARG;
    for (int i = 0; i < n; ++i) out[i] = 0;
    return FORMHP_PF_OK;
}

}  // extern "C"
