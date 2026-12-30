// SPDX-License-Identifier: Apache-2.0
// nemochonk-1224 FORMHP-SEND-WINDOW, the CPU build (contract and the why: formhp_send.h): a thread per seat is the seat's stream -- it runs what formhp_snd_put queued, in order, while the
// caller goes on, as on a card. The walk and the ring of the words are the CUDA build's own (formhp_send.h). CPU ranks, the CPU tests.
#include <atomic>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <new>
#include <thread>

#include "formhp_send.h"

namespace {

struct Stream {
    std::mutex m;
    std::condition_variable cv;
    std::deque<std::function<void()>> q;
    bool stop = false;
    std::thread th;

    Stream()
    {
        th = std::thread([this]() {
            for (;;) {
                std::function<void()> f;
                {
                    std::unique_lock<std::mutex> lk(m);
                    cv.wait(lk, [this]() { return stop || !q.empty(); });
                    if (q.empty()) return;
                    f = std::move(q.front());
                    q.pop_front();
                }
                f();
            }
        });
    }
    void put(std::function<void()> f)
    {
        {
            std::lock_guard<std::mutex> lk(m);
            q.push_back(std::move(f));
        }
        cv.notify_one();
    }
};

struct Ring {
    int64_t next = 0;
    std::atomic<int64_t> recorded[FORMHP_SND_SEGMENTS] = {};
    std::atomic<int64_t> ran[FORMHP_SND_SEGMENTS] = {};
};

struct Handle {
    FormhpSndOpen o;
    Ring ring[FORMHP_SND_MAX_SEATS];
    std::unique_ptr<Stream> st[FORMHP_SND_MAX_SEATS];

    size_t word(int s, int64_t place) const { return ((size_t) s * (size_t) o.ring + (size_t) place) * FORMHP_SND_WORDS; }
};

struct SimOps {
    Handle& h;
    FormhpSndPut& p;

    struct Hooks {
        SimOps& ops;
        int s;
        int leave(int g)
        {
            Ring& r = ops.h.ring[s];
            const int64_t n = r.recorded[g].fetch_add(1) + 1;
            std::atomic<int64_t>* ran = &r.ran[g];
            ops.h.st[s]->put([ran, n]() { ran->store(n); });
            return FORMHP_PF_OK;
        }
        int enter(int g)
        {
            const Ring& r = ops.h.ring[s];
            return r.ran[g].load() == r.recorded[g].load() ? FORMHP_PF_OK : FORMHP_PF_EBUSY;
        }
    };

    int64_t words(int s, int n)
    {
        Hooks k{*this, s};
        return fhsnd_place(h.ring[s].next, h.o.ring, n, k);
    }
    uint32_t* host_words(int s, int64_t place) { return h.o.words_host + h.word(s, place); }

    int send_words(int s, int64_t place, int n)
    {
        const size_t at = h.word(s, place);
        uint32_t *from = h.o.words_host + at, *to = h.o.words_card + at;
        const size_t bytes = (size_t) n * FORMHP_SND_WORDS * 4;
        h.st[s]->put([from, to, bytes]() { std::memcpy(to, from, bytes); });
        p.calls += 1;
        return FORMHP_PF_OK;
    }

    int begin(int s)
    {
        if (p.scanned || h.o.seat[s].kind != FORMHP_SND_HITS) return FORMHP_PF_OK;
        const int32_t* ids = (const int32_t*) (uintptr_t) p.ids[s];
        const uint8_t* tier = (const uint8_t*) (uintptr_t) p.tier;
        int64_t* ridx = (int64_t*) (uintptr_t) p.ridx[s];
        int32_t *hits = (int32_t*) (uintptr_t) p.hits[s], *hits_host = (int32_t*) (uintptr_t) p.hits_host[s];
        const int code = h.o.seat[s].code, experts = h.o.experts, topk = h.o.topk, sub = p.sub, n = p.k1 - p.k0;
        const int64_t rows = p.rows;
        h.st[s]->put([=]() {                                    // seat_rows_put.cuh scan_kernel
            for (int i = 0; i < n; ++i) {
                const int64_t first = (int64_t) i * sub, c = rows - first < sub ? rows - first : sub;
                int64_t go = 0;
                for (int pass = 0; pass < 2; ++pass)
                    for (int64_t r = 0; r < c; ++r) {
                        bool any = false;
                        for (int k = 0; k < topk; ++k) {
                            const int e = ids[(first + r) * topk + k];
                            any = any || (e >= 0 && e < experts && tier[e] == code);
                        }
                        if (any == (pass == 0)) ridx[first + go++] = r;
                        if (pass == 0 && r == c - 1) hits[i] = hits_host[i] = (int32_t) go;
                    }
            }
        });
        return FORMHP_PF_OK;
    }

    int order(int s, int64_t ticket)
    {
        FormhpSndOrderFn fn = (FormhpSndOrderFn) p.order_fn;
        void* handle = p.order_handle;
        h.st[s]->put([fn, handle, ticket]() { (void) fn(handle, ticket, nullptr); });
        p.calls += 1;
        return FORMHP_PF_OK;
    }

    int put(int s, const FhsndChunk& c)
    {
        const FormhpSndSeat& seat = h.o.seat[s];
        unsigned char* dst = (unsigned char*) (uintptr_t) seat.slot[c.slot];
        uint32_t* flag = (uint32_t*) (uintptr_t) seat.flag[c.slot];
        const uint32_t* words = h.o.words_card + h.word(s, c.words);
        const int64_t rb = (int64_t) h.o.hidden * 2, kb = (int64_t) h.o.topk * 4, rows = c.rows;
        const unsigned char* h0 = (const unsigned char*) (uintptr_t) p.h + c.first * rb;
        const unsigned char* i0 = (const unsigned char*) (uintptr_t) p.ids[s] + c.first * kb;
        const unsigned char* w0 = (const unsigned char*) (uintptr_t) p.w[s] + c.first * kb;
        const int64_t* ridx = seat.kind == FORMHP_SND_HITS ? (const int64_t*) (uintptr_t) p.ridx[s] + c.first : nullptr;
        const int32_t* hits = seat.kind == FORMHP_SND_HITS ? (const int32_t*) (uintptr_t) p.hits[s] + c.nth : nullptr;
        h.st[s]->put([=]() {
            uint32_t head[4] = {words[0], words[1], words[2], words[3]};
            const int64_t n = ridx ? *hits : rows;
            if (ridx) head[3] = 0x80000000u | (uint32_t) rows << 16 | (uint32_t) n;
            std::memcpy(dst, head, FORMHP_SND_HEADER_BYTES);
            for (int64_t r = 0; r < n; ++r) {
                const int64_t from = ridx ? ridx[r] : r;
                std::memcpy(dst + FORMHP_SND_HEADER_BYTES + r * rb, h0 + from * rb, (size_t) rb);
                std::memcpy(dst + FORMHP_SND_HEADER_BYTES + n * rb + r * kb, i0 + from * kb, (size_t) kb);
                std::memcpy(dst + FORMHP_SND_HEADER_BYTES + n * (rb + kb) + r * kb, w0 + from * kb, (size_t) kb);
            }
            __atomic_store_n(flag, words[4], __ATOMIC_RELEASE);
        });
        p.calls += 1;
        return FORMHP_PF_OK;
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
                           0u /* cpu build */};
    if (!out || n < 7) return -1;
    for (int i = 0; i < 7; ++i) out[i] = v[i];
    return 7;
}

int formhp_snd_open(const FormhpSndOpen* o, void** out)
{
    if (!out || !fhsnd_open_ok(o)) return FORMHP_PF_EARG;
    *out = nullptr;
    Handle* h = new (std::nothrow) Handle;
    if (!h) return FORMHP_PF_EARG;
    h->o = *o;
    for (int s = 0; s < FORMHP_SND_MAX_SEATS; ++s)
        if (o->seat[s].in_use) h->st[s].reset(new Stream());
    *out = h;
    return FORMHP_PF_OK;
}

int formhp_snd_close(void* handle)
{
    Handle* h = (Handle*) handle;
    if (!h) return FORMHP_PF_OK;
    for (auto& st : h->st) {
        if (!st) continue;
        {
            std::lock_guard<std::mutex> lk(st->m);
            st->stop = true;
        }
        st->cv.notify_one();
        st->th.join();
    }
    delete h;
    return FORMHP_PF_OK;
}

int formhp_snd_put(void* handle, FormhpSndPut* p)
{
    Handle* h = (Handle*) handle;
    if (!h || !fhsnd_put_ok(h->o, p) || p->ready) return FORMHP_PF_EARG;
    SimOps ops{*h, *p};
    return fhsnd_walk(h->o, p, ops);
}

// on the CPU nobody records an event behind the lists: the call comes back when they are written
int formhp_snd_scan(void* handle, FormhpSndPut* p)
{
    Handle* h = (Handle*) handle;
    if (!h || !fhsnd_put_ok(h->o, p) || p->ready || p->scanned) return FORMHP_PF_EARG;
    SimOps ops{*h, *p};
    const int rc = fhsnd_scan(p, ops);
    std::atomic<int> left{0};
    for (int s = 0; s < FORMHP_SND_MAX_SEATS; ++s) left += (int) ((p->seat_mask >> s) & 1);
    for (int s = 0; s < FORMHP_SND_MAX_SEATS; ++s)
        if ((p->seat_mask >> s) & 1) h->st[s]->put([&left]() { left -= 1; });
    while (left.load() > 0) std::this_thread::yield();
    p->scanned = rc == FORMHP_PF_OK;
    return rc;
}

int formhp_snd_warm(int /*cuda_device*/) { return 0; }

}  // extern "C"
