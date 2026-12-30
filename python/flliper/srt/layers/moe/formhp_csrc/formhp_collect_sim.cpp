// SPDX-License-Identifier: Apache-2.0
// nemochonk-1223 FORMHP-COLLECT-WINDOW, the CPU build (contract and the why: formhp_collect.h): a thread per seat is the seat's stream -- it runs what formhp_col_queue put on it in
// order, while the caller goes on, exactly as on a card. The walk over the links and the arithmetic of the adds are the CUDA build's own (formhp_collect.h). CPU ranks, the tests.
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <new>
#include <thread>
#include <vector>

#include "formhp_collect.h"

namespace {

int64_t now_ns()
{
    return (int64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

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

struct Handle {
    FormhpColOpen o;
    std::vector<FormhpColExpect> expect;
    std::unique_ptr<Stream> st[FORMHP_COL_MAX_SEATS];
    std::unique_ptr<std::atomic<int64_t>[]> ran;    // the ticket + 1 that last ran on this slot of the ring
    std::unique_ptr<std::atomic<int64_t>[]> at;     // when (ns)
    std::atomic<int64_t> next{0};
    std::atomic<bool> closing{false};

    size_t slot(int64_t t) const { return (size_t) (t % (int64_t) o.events); }
    bool gone(int64_t t) const { return t < 0 || next.load() - t > (int64_t) o.events; }
    void set(int64_t t)
    {
        at[slot(t)].store(now_ns());
        ran[slot(t)].store(t + 1);
    }
};

struct SimOps {
    Handle& h;
    FormhpColQueue& q;

    int wait(int s, int slot, uint32_t use)
    {
        const FormhpColSeat c = h.o.seat[s];
        const int64_t budget = h.o.timeout_ns > 0 ? h.o.timeout_ns : FORMHP_PF_SWAIT_DEFAULT_TIMEOUT_NS;
        Handle* hp = &h;
        h.st[s]->put([c, slot, use, budget, hp]() {
            const uint32_t* p = (const uint32_t*) (uintptr_t) c.flag[slot];
            const int64_t t0 = now_ns();
            while (!fhpf_not_older(__atomic_load_n(p, __ATOMIC_ACQUIRE), (int64_t) use)) {
                if (hp->closing.load()) return;
                if (now_ns() - t0 >= budget) {
                    if (c.status) __atomic_store_n(c.status, 1u, __ATOMIC_RELEASE);
                    return;                                 // as the kernel: the stream goes on, the caller reads the word
                }
                std::this_thread::sleep_for(std::chrono::microseconds(20));
            }
        });
        q.waits_kernel += 1;
        return FORMHP_PF_OK;
    }

    int land(int s, int slot, uint32_t /*use*/, uint64_t dst, int64_t rows, uint64_t hits, int k, int header_row)
    {
        const unsigned char* src = (const unsigned char*) (uintptr_t) h.o.seat[s].slot[slot];
        int32_t* header = header_row >= 0 ? h.o.header_rows + (size_t) header_row * 4 : nullptr;
        const int64_t rb = q.row_bytes;
        h.st[s]->put([src, header, dst, rows, rb, hits, k]() {
            if (header) std::memcpy(header, src, FORMHP_COL_HEADER_BYTES);
            int64_t n = rows;
            if (hits) {
                n = ((const int32_t*) (uintptr_t) hits)[k];
                if (header) header[2] = (int32_t) n;        // as the CUDA build's kernel
                n = n < 0 ? 0 : (n < rows ? n : rows);
            }
            if (n > 0) std::memcpy((void*) (uintptr_t) dst, src + FORMHP_COL_HEADER_BYTES, (size_t) (n * rb));
        });
        return FORMHP_PF_OK;
    }

    int credit(int s, int slot, uint32_t use, int64_t ticket)
    {
        const FormhpColSeat c = h.o.seat[s];
        uint32_t* word = (uint32_t*) (uintptr_t) c.credit[slot];
        if (c.credit_kind == FORMHP_COL_CREDIT_COPY) {
            const size_t i = h.slot(ticket);
            h.o.words_host[i] = use;
            uint32_t *a = h.o.words_host + i, *b = h.o.words_card + i;
            h.st[s]->put([a, b, word]() {
                *b = *a;
                __atomic_store_n(word, *b, __ATOMIC_RELEASE);
            });
            return FORMHP_PF_OK;
        }
        h.st[s]->put([word, use]() { __atomic_store_n(word, use, __ATOMIC_RELEASE); });
        return FORMHP_PF_OK;
    }

    int stamp(int s, int64_t ticket)
    {
        Handle* hp = &h;
        h.st[s]->put([hp, ticket]() { hp->set(ticket); });
        return FORMHP_PF_OK;
    }
};

}  // namespace

extern "C" {

int formhp_col_abi(uint64_t* out, int n)
{
    const uint64_t v[8] = {FORMHP_COL_ABI_VERSION, sizeof(FormhpColOpen), sizeof(FormhpColQueue), sizeof(FormhpColAdd), offsetof(FormhpColOpen, wait_fn),
                           offsetof(FormhpColQueue, event0), offsetof(FormhpColAdd, rows), 0u /* cpu build */};
    if (!out || n < 8) return -1;
    for (int i = 0; i < 8; ++i) out[i] = v[i];
    return 8;
}

int formhp_col_open(const FormhpColOpen* o, void** out)
{
    if (!out || !fhcol_open_ok(o)) return FORMHP_PF_EARG;
    *out = nullptr;
    for (int s = 0; s < FORMHP_COL_MAX_SEATS; ++s)
        if (o->seat[s].in_use && o->seat[s].mem_device) return FORMHP_PF_ENOCUDA;
    Handle* h = new (std::nothrow) Handle;
    if (!h) return FORMHP_PF_EARG;
    h->o = *o;
    h->expect.assign((size_t) o->header_cap + 1, FormhpColExpect{});
    h->ran.reset(new std::atomic<int64_t>[(size_t) o->events]());
    h->at.reset(new std::atomic<int64_t>[(size_t) o->events]());
    for (int s = 0; s < FORMHP_COL_MAX_SEATS; ++s)
        if (o->seat[s].in_use) h->st[s].reset(new Stream());
    *out = h;
    return FORMHP_PF_OK;
}

int formhp_col_close(void* handle)
{
    Handle* h = (Handle*) handle;
    if (!h) return FORMHP_PF_OK;
    h->closing.store(true);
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

int formhp_col_queue(void* handle, FormhpColQueue* q)
{
    Handle* h = (Handle*) handle;
    if (!h || !fhcol_queue_ok(h->o, q)) return FORMHP_PF_EARG;
    int seats = 0;
    for (int s = 0; s < FORMHP_COL_MAX_SEATS; ++s) seats += (int) ((q->seat_mask >> s) & 1);
    SimOps ops{*h, *q};
    return fhcol_walk(h->o, q, h->next.fetch_add((int64_t) seats * (q->k1 - q->k0)), h->expect.data(), ops);
}

int formhp_col_check(void* handle, int first, int n, FormhpColExpect* want)
{
    Handle* h = (Handle*) handle;
    if (!h || first < 0 || n < 0 || first + n > h->o.header_cap) return -2;
    const int bad = fhcol_check(h->o, h->expect.data(), first, n);
    if (bad >= 0 && want) *want = h->expect[(size_t) bad];
    return bad;
}

int formhp_col_event_query(void* handle, int64_t ticket)
{
    Handle* h = (Handle*) handle;
    if (!h) return FORMHP_PF_EARG;
    return h->gone(ticket) || h->ran[h->slot(ticket)].load() >= ticket + 1 ? 1 : 0;
}

int formhp_col_event_sync(void* handle, int64_t ticket, int64_t budget_ns)
{
    const int64_t t0 = now_ns();
    for (;;) {
        const int got = formhp_col_event_query(handle, ticket);
        if (got) return got;
        if (now_ns() - t0 >= budget_ns) return 0;
        std::this_thread::sleep_for(std::chrono::microseconds(20));
    }
}

// the caller's thread is the compute stream and every other one: it waits itself
int formhp_col_event_wait(void* handle, int64_t ticket, void* /*stream*/)
{
    Handle* h = (Handle*) handle;
    if (!h) return FORMHP_PF_EARG;
    const int64_t budget = 2 * (h->o.timeout_ns > 0 ? h->o.timeout_ns : FORMHP_PF_SWAIT_DEFAULT_TIMEOUT_NS);
    return formhp_col_event_sync(handle, ticket, budget) == 1 ? FORMHP_PF_OK : FORMHP_PF_EBUSY;
}

int formhp_col_add(void* handle, FormhpColAdd* a)
{
    Handle* h = (Handle*) handle;
    FhcolDense dense;
    FhcolHits hits[FORMHP_COL_MAX_SEATS];
    int n_hits = 0;
    if (!h || !a || !fhcol_split(h->o, *a, &dense, hits, &n_hits)) return FORMHP_PF_EARG;
    a->cuda_error = 0;
    for (int s = 0; s < FORMHP_COL_MAX_SEATS; ++s) {
        if (!((a->seat_mask >> s) & 1) || a->event[s] < 0) continue;
        const int rc = formhp_col_event_wait(handle, a->event[s], nullptr);
        if (rc) return rc;
    }
    if (dense.n)
        for (int64_t i = 0; i < dense.units; ++i) fhcol_dense_unit(dense, i);
    for (int k = 0; k < n_hits; ++k)
        for (int64_t i = 0; i < hits[k].units; ++i) fhcol_hit_unit(hits[k], i);
    return FORMHP_PF_OK;
}

int64_t formhp_col_stamp(void* handle, void* /*stream*/)
{
    Handle* h = (Handle*) handle;
    if (!h) return -1;
    const int64_t t = h->next.fetch_add(1);
    h->set(t);
    return t;
}

int formhp_col_event_ms(void* handle, int64_t from, const int64_t* tickets, int n, float* out)
{
    Handle* h = (Handle*) handle;
    if (!h || !tickets || !out || n < 0) return FORMHP_PF_EARG;
    for (int i = 0; i < n; ++i) {
        const bool ok = !h->gone(from) && !h->gone(tickets[i]) && formhp_col_event_query(handle, from) && formhp_col_event_query(handle, tickets[i]);
        out[i] = ok ? (float) ((double) (h->at[h->slot(tickets[i])].load() - h->at[h->slot(from)].load()) / 1e6) : -1.0f;
    }
    return FORMHP_PF_OK;
}

int formhp_col_warm(int /*cuda_device*/) { return 0; }

}  // extern "C"
