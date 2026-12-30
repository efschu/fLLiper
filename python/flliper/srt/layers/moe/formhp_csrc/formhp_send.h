// SPDX-License-Identifier: Apache-2.0
// nemochonk-1224 FORMHP-SEND-WINDOW: the requests of a prefill window to its partners, queued by one call for whole pieces of it. The counterpart of formhp_collect.h.
//
// WHY. A request (seat, chunk) left by a chain of Python: a stream context, three slices, checks, a ctypes struct, eight copies in formhp_pf_put, and around all of them an event, a wait per
// stream, a hold on the rows. Logs of 24.12.2026 (Qwen 16g2, 7a43071145), host thread per pass of one chunk (97 to 1 024 rows, 48 layers, four seats): setting up 15 ms, copying 14, the rest of
// the loop 7.5 -- 36 of some 330 ms, the same for 100 rows as for 1 000, because it is all calls. The 5090 waits for this thread meanwhile. At eight chunks: 147 of 1 594 ms.
//
// WHAT. formhp_snd_put: for the chunks [k0, k1) of a window, per seat and on the seat's OWN stream
//     ROWS    wait for what made the rows (the caller's event)
//     SCAN    a seat that takes only rows with a place on its experts: which rows of every chunk go (one kernel for the range, seat_rows_put.cuh), and the caller's event behind it.
//             formhp_snd_scan does these two alone: the answers to these requests are queued by who needs the lists, and a request that waits for an answer has to stand behind it
//     WORDS   the headers and use counters of all these chunks, one copy to the card
//   and then, chunk by chunk,
//     ORDER   the slot's request before was read: the event of the answer to it (formhp_col_event_wait), where there is one
//     PUT     header, rows, ids, weights into the seat's request slot -- copies as formhp_pf_put's; a scanned seat: one kernel (seat_rows_put.cuh)
//     FENCE   a word of the seat's window read back: no write in front of it is still on its way
//     FLAG    the slot's arrive word = the use of this chunk
// The bytes, their order and the counters are those of formhp_exchange.place_request_chunk: a partner cannot tell the two ways apart, and any chunk may go either way.
//
// One body for both builds: the walk (fhsnd_walk) and the checks are compiled into the CUDA library (formhp_send.cu) and into the CPU library (formhp_send_sim.cpp: a thread per seat is its
// stream).
#ifndef FORMHP_SEND_H
#define FORMHP_SEND_H

#include "formhp_pf_common.h"

#define FORMHP_SND_ABI_VERSION 1u
#define FORMHP_SND_MAX_SEATS 8
#define FORMHP_SND_MAX_DEPTH 16
#define FORMHP_SND_HEADER_BYTES 16      // formhp_exchange.HEADER_BYTES: [seq, chunk, n_chunks, rows] as u32
#define FORMHP_SND_WORDS 8              // of the ring, per request: the header, the use counter, three spare
#define FORMHP_SND_SEGMENTS 16          // of a seat's ring: words are written again when the event behind the last request of their segment has run

#define FORMHP_SND_ALL 0                // the seat takes every row of its chunk
#define FORMHP_SND_HITS 1               // only those with a place on an expert of its tier (formhp_prefill_compact)

typedef struct FormhpSndSeat {
    void* stream;                               // the stream this seat's requests leave on (the CPU build has a thread per seat instead)
    uint64_t slot[FORMHP_SND_MAX_DEPTH];        // request slot s of the seat's window as this card addresses it, header first
    uint64_t flag[FORMHP_SND_MAX_DEPTH];        // its arrive word
    uint64_t fence;                             // a word of the same window to read back in front of a flag, 0 = this route needs none
    void* flag_fn;                              // formhp_pf_stream_flag: the arrive word is registered host memory and the stream writes it; null = it is copied
    int32_t in_use;
    int32_t kind;                               // FORMHP_SND_ALL / _HITS
    int32_t code;                               // HITS: the seat's tier
    int32_t blocks;                             // HITS: how many of the kernel's blocks write a request (FORMHP-SEATPUT-BLOCKS), 0 = one for eight rows
} FormhpSndSeat;

typedef struct FormhpSndOpen {
    FormhpSndSeat seat[FORMHP_SND_MAX_SEATS];
    uint32_t* words_host;                       // pinned [seats][ring][FORMHP_SND_WORDS]
    uint32_t* words_card;                       // the same on the card
    uint32_t* sink;                             // on the card, a word per seat: where the fence's read goes
    int64_t slot_bytes;                         // the most bytes of a request, header included
    int32_t ring;                               // requests a seat's words hold: a multiple of FORMHP_SND_SEGMENTS
    int32_t depth;
    int32_t cuda_device;
    int32_t hidden;                             // bf16 a row, a multiple of 8
    int32_t topk;
    int32_t experts;
} FormhpSndOpen;

typedef struct FormhpSndPut {
    void* ready;                                // the caller's event behind which the rows are made, null = they are there
    void* lists[FORMHP_SND_MAX_SEATS];          // HITS: the caller's event to record behind the scan, null = none
    uint64_t h;                                 // bf16 [rows][hidden]: from the first row of chunk k0 on
    uint64_t ids[FORMHP_SND_MAX_SEATS];         // int32 [rows][topk], fp32 [rows][topk]: per seat, a relieved one has its own
    uint64_t w[FORMHP_SND_MAX_SEATS];
    uint64_t tier;                              // HITS: uint8 [experts], the tier of every expert of this layer
    uint64_t ridx[FORMHP_SND_MAX_SEATS];        // HITS, written by the scan: int64 [rows], per chunk its rows from 0, those that go in front
    uint64_t hits[FORMHP_SND_MAX_SEATS];        // int32 [k1 - k0] on the card: how many go
    uint64_t hits_host[FORMHP_SND_MAX_SEATS];   // the same in pinned memory
    const int64_t* order;                       // [seats of the mask by number][k1 - k0]: the ticket of the answer the request waits for, -1 = none; null = none at all
    void* order_fn;                             // int (*)(void* handle, int64_t ticket, void* stream) -- formhp_col_event_wait
    void* order_handle;
    int64_t rows;                               // rows of the chunks [k0, k1)
    int64_t cuda_error;                         // out
    uint32_t seq;
    uint32_t use0;                              // the use of chunk 0 of this window; chunk k carries use0 + k / depth
    uint32_t seat_mask;
    int32_t sub;                                // rows of a chunk (the window's last one: what is left)
    int32_t k0, k1, n_chunks;
    int32_t scanned;                            // 1 = formhp_snd_scan ran for this range: the seats' streams stand behind the rows, the lists are on their way
    int32_t bad_seat, bad_chunk;                // out: where a call was refused (-1 = before the first chunk)
    int32_t calls;                              // out: what went to the driver
} FormhpSndPut;

#if defined(__cplusplus)

typedef int (*FormhpSndOrderFn)(void*, int64_t, void*);

inline int64_t fhsnd_request_bytes(const FormhpSndOpen& o, int64_t rows) { return FORMHP_SND_HEADER_BYTES + rows * ((int64_t) o.hidden * 2 + (int64_t) o.topk * 8); }

inline int fhsnd_open_ok(const FormhpSndOpen* o)
{
    if (!o || o->depth < 1 || o->depth > FORMHP_SND_MAX_DEPTH || o->hidden < 8 || o->hidden % 8 || o->topk < 1 || o->ring < FORMHP_SND_SEGMENTS || o->ring % FORMHP_SND_SEGMENTS) return 0;
    if (!o->words_host || !o->words_card || !o->sink || o->slot_bytes < fhsnd_request_bytes(*o, 1)) return 0;
    int seats = 0;
    for (int s = 0; s < FORMHP_SND_MAX_SEATS; ++s) {
        const FormhpSndSeat& c = o->seat[s];
        if (!c.in_use) continue;
        ++seats;
        if ((c.kind != FORMHP_SND_ALL && c.kind != FORMHP_SND_HITS) || (c.kind == FORMHP_SND_HITS && (o->experts < 1 || c.code < 0 || c.code > 255)) || (c.fence & 3)) return 0;
        for (int d = 0; d < o->depth; ++d)
            if (!c.slot[d] || (c.slot[d] & 15) || !c.flag[d] || (c.flag[d] & 3)) return 0;
    }
    return seats;
}

// 0 = something does not fit, and nothing was queued
inline int fhsnd_put_ok(const FormhpSndOpen& o, const FormhpSndPut* p)
{
    if (!p || !p->h || (p->h & 15) || p->sub < 1 || p->k0 < 0 || p->k1 <= p->k0 || p->k1 > p->n_chunks || !p->seat_mask || (p->seat_mask >> FORMHP_SND_MAX_SEATS)) return 0;
    const int64_t n = p->k1 - p->k0;
    if (n > o.ring / FORMHP_SND_SEGMENTS || p->rows <= (n - 1) * p->sub || p->rows > n * p->sub) return 0;
    if (p->k1 < p->n_chunks && p->rows != n * p->sub) return 0;             // only the window's last chunk is a short one
    if (fhsnd_request_bytes(o, p->rows < p->sub ? p->rows : p->sub) > o.slot_bytes) return 0;
    if (p->order && !p->order_fn) return 0;
    for (int s = 0; s < FORMHP_SND_MAX_SEATS; ++s) {
        if (!((p->seat_mask >> s) & 1)) continue;
        if (!o.seat[s].in_use || !p->ids[s] || !p->w[s] || (p->ids[s] & 3) || (p->w[s] & 3)) return 0;
        if (o.seat[s].kind == FORMHP_SND_HITS && (!p->tier || !p->ridx[s] || (p->ridx[s] & 7) || !p->hits[s] || !p->hits_host[s])) return 0;
    }
    return 1;
}

// one request: where it lies in the window and in the ring
typedef struct FhsndChunk {
    int k, slot;
    int64_t first, rows;                        // from the first row of the call
    int64_t words;                              // its place in the seat's ring
    int nth;                                    // k - k0
} FhsndChunk;

// Ops, all 0 = queued: int64_t words(seat, n) = the place of n requests that lie side by side in the seat's ring, < 0 = -code (nothing is taken before end) / uint32_t* host_words(seat, place) /
// int begin(seat) = rows and scan, unless formhp_snd_scan did them / int send_words(seat, place, n) / int order(seat, ticket) / int put(seat, chunk) / int end(seat, place, n). Nothing is queued before every seat has its words: FORMHP_PF_EBUSY says "later", and the
// same call may be made again. Chunks outside, seats inside: every partner has its first chunk before one gets its second.
template <class Ops>
inline int fhsnd_scan(FormhpSndPut* p, Ops& ops)
{
    p->bad_seat = p->bad_chunk = -1;
    p->cuda_error = 0;
    p->calls = 0;
    for (int s = 0; s < FORMHP_SND_MAX_SEATS; ++s) {
        if (!((p->seat_mask >> s) & 1)) continue;
        const int rc = ops.begin(s);
        if (rc) {
            p->bad_seat = s;
            return rc;
        }
    }
    return FORMHP_PF_OK;
}

template <class Ops>
inline int fhsnd_walk(const FormhpSndOpen& o, FormhpSndPut* p, Ops& ops)
{
    const int n = p->k1 - p->k0;
    int64_t at[FORMHP_SND_MAX_SEATS];
    p->bad_seat = p->bad_chunk = -1;
    p->cuda_error = 0;
    p->calls = 0;
    for (int s = 0; s < FORMHP_SND_MAX_SEATS; ++s) {
        if (!((p->seat_mask >> s) & 1)) continue;
        p->bad_seat = s;
        at[s] = ops.words(s, n);
        if (at[s] < 0) return (int) -at[s];
        for (int i = 0; i < n; ++i) {
            const int k = p->k0 + i;
            const int64_t left = p->rows - (int64_t) i * p->sub;
            uint32_t* w = ops.host_words(s, at[s] + i);
            w[0] = p->seq;
            w[1] = (uint32_t) k;
            w[2] = (uint32_t) p->n_chunks;
            w[3] = (uint32_t) (left < p->sub ? left : p->sub);
            w[4] = p->use0 + (uint32_t) (k / o.depth);
        }
    }
    for (int s = 0; s < FORMHP_SND_MAX_SEATS; ++s) {
        if (!((p->seat_mask >> s) & 1)) continue;
        p->bad_seat = s;
        int rc = ops.begin(s);
        if (!rc) rc = ops.send_words(s, at[s], n);
        if (rc) return rc;
    }
    for (int i = 0; i < n; ++i) {
        int nth = 0;
        for (int s = 0; s < FORMHP_SND_MAX_SEATS; ++s) {
            if (!((p->seat_mask >> s) & 1)) continue;
            FhsndChunk c;
            c.k = p->k0 + i;
            c.nth = i;
            c.slot = c.k % o.depth;
            c.first = (int64_t) i * p->sub;
            c.rows = p->rows - c.first < p->sub ? p->rows - c.first : p->sub;
            c.words = at[s] + i;
            p->bad_seat = s;
            p->bad_chunk = c.k;
            const int64_t ticket = p->order ? p->order[(int64_t) nth * n + i] : -1;
            int rc = ticket >= 0 ? ops.order(s, ticket) : FORMHP_PF_OK;
            if (!rc) rc = ops.put(s, c);
            if (rc) return rc;
            ++nth;
        }
    }
    p->bad_chunk = -1;
    for (int s = 0; s < FORMHP_SND_MAX_SEATS; ++s) {
        if (!((p->seat_mask >> s) & 1)) continue;
        p->bad_seat = s;
        const int rc = ops.end(s, at[s], n);
        if (rc) return rc;
    }
    p->bad_seat = -1;
    return FORMHP_PF_OK;
}

// The place of n requests side by side in a ring of FORMHP_SND_SEGMENTS segments whose next free place is ``next``. ``leave(g)``: the last request of segment g is queued, record its event;
// ``enter(g)``: have the requests that lay there run (0), or FORMHP_PF_EBUSY. >= 0 = the place, else -code; the caller moves its ``next`` when the requests are queued (fhsnd_taken).
template <class Hooks>
inline int64_t fhsnd_place(int64_t next, int ring, int n, Hooks& hooks)
{
    const int seg = ring / FORMHP_SND_SEGMENTS;
    int64_t at = next;
    const int into = (int) (at % seg);
    if (into && into + n > seg) {                   // they do not fit into what is left of this segment
        const int rc = hooks.leave((int) (at / seg));
        if (rc) return -(int64_t) rc;
        at = at - into + seg;
        if (at >= ring) at = 0;
    }
    if (at % seg == 0) {
        const int rc = hooks.enter((int) (at / seg));
        if (rc) return -(int64_t) rc;
    }
    return at;
}

// behind the last of n requests from ``at`` on: the next free place, and the event of a segment that is full now
template <class Hooks>
inline int fhsnd_taken(int64_t* next, int ring, int64_t at, int n, Hooks& hooks)
{
    const int seg = ring / FORMHP_SND_SEGMENTS;
    const int64_t end = at + n;
    *next = end >= ring ? 0 : end;
    return end % seg ? FORMHP_PF_OK : hooks.leave((int) ((end - 1) / seg));
}

#endif  // __cplusplus

#endif  // FORMHP_SEND_H
