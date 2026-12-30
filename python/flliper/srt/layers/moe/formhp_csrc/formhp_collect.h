// SPDX-License-Identifier: Apache-2.0
// nemochonk-1223 FORMHP-COLLECT-WINDOW: the answers of a prefill window, collected by calls for whole pieces of it instead of one chain per answer.
//
// WHY. Every answer (seat, chunk) was a chain of its own, queued by Python: an allocation, a stream wait, two copies, a credit, two events, a hand-off to the compute
// stream, a ticket for the buffer, an add -- 0.43 ms of the host thread, 672 of them in a pass of 14 336 rows (48 layers x 7 chunks x 2 seats; device run of 23.12.2026,
// f595a521af: 292 of the thread's 1 266 ms). And a seat got its slot back only when the thread came by. All of it but the counters is fixed when the server starts.
//
// WHAT. formhp_col_queue: for the chunks [k0, k1) of a window, per seat and on the seat's OWN stream
//     WAIT    until the arrive word is not older than this chunk's use       (formhp_pf_stream_wait_u32 -- the wait in use since formhp-se5-1108)
//     LAND    the header into its pinned row, the rows into the seat's landing area of the pass; out of a slot in host memory by a kernel, only the rows that count
//     CREDIT  the seat's consumed word                                       (a stream write; a copy where the route has no stream-writable word)
//     EVENT   for the adds, for the next request into the same slot, for the watchdog
// formhp_col_add: for a range of rows whose answers are queued, on the compute stream: the seats' last events, then one kernel that adds every seat that answers all rows,
// and one per seat that answers its hit rows only.
//
// WHEN A LANDING ROW IS WRITTEN AGAIN. The area lives for the pass; the next window's answer to chunk k lands where this window's did. That answer exists only after the seat
// read the next window's request for the same rows, and that request is made of the output formhp_col_add wrote after it read the landing: the data orders the two.
//
// One body for both builds: the walk over seats and chunks (fhcol_walk) and the arithmetic of the adds (fhcol_dense_unit, fhcol_hit_unit) are compiled into the CUDA library
// (formhp_collect.cu: streams, events, kernels) and into the CPU library (formhp_collect_sim.cpp: a thread per seat is its stream).
#ifndef FORMHP_COLLECT_H
#define FORMHP_COLLECT_H

#include "formhp_pf_common.h"

#define FORMHP_COL_ABI_VERSION 1u
#define FORMHP_COL_MAX_SEATS 8
#define FORMHP_COL_MAX_DEPTH 16
#define FORMHP_COL_HEADER_BYTES 16      // formhp_exchange.HEADER_BYTES: [seq, chunk, n_chunks, rows] as u32
#define FORMHP_COL_UNIT 4               // the adds move four elements at a time: the hidden size is a multiple of it

#define FORMHP_COL_CREDIT_WRITE 0       // formhp_pf_stream_write_u32
#define FORMHP_COL_CREDIT_COPY 1        // host word -> word on the card -> the address (the way of formhp_pf_put's flag)

#define FORMHP_COL_BF16 0
#define FORMHP_COL_F32 1

typedef struct FormhpColSeat {
    void* stream;                               // the seat's own stream (the CPU build has a thread per seat instead)
    uint64_t flag[FORMHP_COL_MAX_DEPTH];        // the arrive word of answer slot s
    uint64_t slot[FORMHP_COL_MAX_DEPTH];        // answer slot s, header first; in the same memory as the word
    uint64_t credit[FORMHP_COL_MAX_DEPTH];      // the seat's consumed word of slot s
    uint32_t* status;                           // pinned word: 1 = a wait gave up (formhp_pf_stream_wait_u32's kernel, the CPU build)
    int32_t in_use;
    int32_t mem_device;                         // 1 = flags and slots are in this card's memory, 0 = in registered host memory
    int32_t credit_device;                      // 1 = credit[] are addresses of this card, 0 = pointers into registered host memory
    int32_t credit_kind;                        // FORMHP_COL_CREDIT_*
} FormhpColSeat;

typedef struct FormhpColOpen {
    FormhpColSeat seat[FORMHP_COL_MAX_SEATS];
    void* wait_fn;                              // formhp_pf_stream_wait_u32 of the loaded libformhp_pf (null in the CPU build)
    void* write_fn;                             // formhp_pf_stream_write_u32
    int32_t* header_rows;                       // pinned int32 [header_cap][4]
    uint32_t* words_host;                       // pinned u32 [events]: the values of the copied credits (null = no seat needs them)
    uint32_t* words_card;                       // the same on the card
    int64_t timeout_ns;                         // a wait that gives up (<= 0: FORMHP_PF_SWAIT_DEFAULT_TIMEOUT_NS)
    int32_t header_cap;
    int32_t events;                             // events of the ring; a ticket is good for that many later ones
    int32_t depth;
    int32_t cuda_device;
    int32_t flush;                              // as FormhpPfStreamOp.flush, for words in this card's memory
    int32_t rows_max;                           // the most rows an answer's header may name (the slot's stride)
} FormhpColOpen;

typedef struct FormhpColQueue {
    uint64_t land[FORMHP_COL_MAX_SEATS];        // the seat's landing area: row r of the window at land + r * row_bytes
    uint64_t hits[FORMHP_COL_MAX_SEATS];        // 0 = the answer holds every row of its chunk; else int32 per chunk (on the card): its first hits[k] rows count
    int64_t row_bytes;
    uint32_t use0;                              // the use of chunk 0 of this window; chunk k carries use0 + k / depth
    uint32_t seat_mask;
    int32_t rows;                               // rows of the window
    int32_t sub;                                // rows of a chunk (the last one: what is left)
    int32_t k0, k1;                             // queue the chunks [k0, k1)
    int32_t header0;                            // the first header row to write (see fhcol_walk for the order), -1 = none; with hits the third word is the card's own hits[k]
    int32_t bad_seat, bad_chunk;                // out: where a call was refused
    int32_t waits_memop, waits_kernel;          // out: which wait ran
    uint32_t seq;                               // what the headers of this window must say (with the chunk's number)
    int64_t event0;                             // out: the first ticket (same order as the headers)
    int64_t cuda_error;                         // out
} FormhpColQueue;

// what a header row must say; the exchange's check of a dense answer (formhp_exchange._check_header_full). An answer of hit rows carries both row counts in its fourth word:
// ``rows_max`` 0 = the caller reads that word itself
typedef struct FormhpColExpect {
    uint32_t seq, chunk;
    int32_t rows_max;
    int32_t seat;
} FormhpColExpect;

typedef struct FormhpColAdd {
    void* stream;                               // the compute stream
    float* total;                               // fp32 [rows][hidden]
    uint64_t land[FORMHP_COL_MAX_SEATS];
    uint64_t hits[FORMHP_COL_MAX_SEATS];        // as in FormhpColQueue
    uint64_t ridx[FORMHP_COL_MAX_SEATS];        // with hits: int64 per row of the window; answer row p of chunk k is row k * sub + ridx[k * sub + p]
    int64_t event[FORMHP_COL_MAX_SEATS];        // the ticket of the seat's last chunk of this range, -1 = nothing to wait for
    int64_t row0, row1;                         // the range: row0 on a chunk's first row, row1 on a chunk's end
    int64_t cuda_error;                         // out
    int32_t rows, sub, hidden;
    int32_t kind;                               // FORMHP_COL_BF16 / FORMHP_COL_F32
    uint32_t seat_mask;
    int32_t pad_;
} FormhpColAdd;

// ----- the adds, element for element the same in both builds ----------------------------------------------------------------------------
typedef struct FhcolDense {
    float* total;                               // the range's first row
    const unsigned char* land[FORMHP_COL_MAX_SEATS];
    int64_t units;
    int32_t n;
    int32_t kind;
} FhcolDense;

typedef struct FhcolHits {
    float* total;                               // row 0 of the window
    const unsigned char* land;                  // row 0 of the window
    const int64_t* ridx;
    const int32_t* hits;
    int64_t row0, units;                        // units = (row1 - row0) * hidden / FORMHP_COL_UNIT
    int64_t row_bytes;
    int32_t units_per_row, sub, kind, pad_;
} FhcolHits;

typedef struct FhcolFour {
    float v[FORMHP_COL_UNIT];
} FhcolFour;

FHPF_HD FhcolFour fhcol_load(const unsigned char* p, int64_t unit, int kind)
{
    FhcolFour o;
#if defined(__CUDA_ARCH__)
    if (kind == FORMHP_COL_BF16) {
        const uint2 b = ((const uint2*) p)[unit];
        o.v[0] = __uint_as_float(b.x << 16);
        o.v[1] = __uint_as_float(b.x & 0xffff0000u);
        o.v[2] = __uint_as_float(b.y << 16);
        o.v[3] = __uint_as_float(b.y & 0xffff0000u);
    } else {
        const float4 f = ((const float4*) p)[unit];
        o.v[0] = f.x;
        o.v[1] = f.y;
        o.v[2] = f.z;
        o.v[3] = f.w;
    }
#else
    for (int j = 0; j < FORMHP_COL_UNIT; ++j) {
        if (kind == FORMHP_COL_BF16) o.v[j] = fhpf_bf16_to_f32(((const uint16_t*) p)[unit * FORMHP_COL_UNIT + j]);
        else o.v[j] = ((const float*) p)[unit * FORMHP_COL_UNIT + j];
    }
#endif
    return o;
}

FHPF_HD void fhcol_store(float* p, int64_t unit, const FhcolFour& a)
{
#if defined(__CUDA_ARCH__)
    ((float4*) p)[unit] = make_float4(a.v[0], a.v[1], a.v[2], a.v[3]);
#else
    for (int j = 0; j < FORMHP_COL_UNIT; ++j) p[unit * FORMHP_COL_UNIT + j] = a.v[j];
#endif
}

FHPF_HD void fhcol_dense_unit(const FhcolDense& a, int64_t i)
{
    FhcolFour t = fhcol_load((const unsigned char*) a.total, i, FORMHP_COL_F32);
    for (int s = 0; s < a.n; ++s) {
        const FhcolFour v = fhcol_load(a.land[s], i, a.kind);
        for (int j = 0; j < FORMHP_COL_UNIT; ++j) t.v[j] += v.v[j];
    }
    fhcol_store(a.total, i, t);
}

// the rows of one seat's answers are different rows of the window: no two units of a call write the same place
FHPF_HD void fhcol_hit_unit(const FhcolHits& a, int64_t i)
{
    const int64_t r = a.row0 + i / a.units_per_row;     // the answer's row, counted over the window
    const int64_t u = i % a.units_per_row;
    const int64_t k = r / a.sub, start = k * a.sub;
    if (r - start >= (int64_t) a.hits[k]) return;       // behind the last hit row: nothing was sent
    const int64_t at = (start + a.ridx[r]) * a.units_per_row + u;
    FhcolFour t = fhcol_load((const unsigned char*) a.total, at, FORMHP_COL_F32);
    const FhcolFour v = fhcol_load(a.land + r * a.row_bytes, u, a.kind);
    for (int j = 0; j < FORMHP_COL_UNIT; ++j) t.v[j] += v.v[j];
    fhcol_store(a.total, at, t);
}

#if defined(__cplusplus)

inline int64_t fhcol_elem_bytes(int kind) { return kind == FORMHP_COL_BF16 ? 2 : 4; }

inline int fhcol_open_ok(const FormhpColOpen* o)
{
    if (!o || o->depth < 1 || o->depth > FORMHP_COL_MAX_DEPTH || o->events < 1 || o->header_cap < 0 || (o->header_cap && !o->header_rows) || o->rows_max < 1) return 0;
    for (int s = 0; s < FORMHP_COL_MAX_SEATS; ++s) {
        const FormhpColSeat& c = o->seat[s];
        if (!c.in_use) continue;
        if (c.credit_kind != FORMHP_COL_CREDIT_WRITE && c.credit_kind != FORMHP_COL_CREDIT_COPY) return 0;
        if (c.credit_kind == FORMHP_COL_CREDIT_COPY && (!o->words_host || !o->words_card)) return 0;
        for (int d = 0; d < o->depth; ++d)
            if (!c.flag[d] || (c.flag[d] & 3) || !c.slot[d] || (c.slot[d] & 15) || !c.credit[d] || (c.credit[d] & 3)) return 0;
    }
    return 1;
}

inline int fhcol_queue_ok(const FormhpColOpen& o, const FormhpColQueue* q)
{
    if (!q || q->rows < 1 || q->sub < 1 || q->k0 < 0 || q->k1 <= q->k0 || q->row_bytes < 1 || (q->row_bytes & 7) || !q->seat_mask) return 0;
    if ((int64_t) (q->k1 - 1) * q->sub >= q->rows || (q->seat_mask >> FORMHP_COL_MAX_SEATS)) return 0;
    int seats = 0;
    for (int s = 0; s < FORMHP_COL_MAX_SEATS; ++s) {
        if (!((q->seat_mask >> s) & 1)) continue;
        if (!o.seat[s].in_use || !q->land[s]) return 0;
        ++seats;
    }
    if (q->header0 >= 0 && (int64_t) q->header0 + (int64_t) seats * (q->k1 - q->k0) > o.header_cap) return 0;
    return (int64_t) seats * (q->k1 - q->k0) <= o.events;
}

// One link: what the seat's stream does for chunk k, in this order.
// The order of the tickets and of the header rows: the seats of the mask by number, in each its chunks k0 .. k1 - 1.
// Ops: int wait(seat, slot, use) / int land(seat, slot, use, dst, rows, hits, k, header_row) / int credit(seat, slot, use, ticket) / int stamp(seat, ticket) -- 0 = queued
template <class Ops>
inline int fhcol_walk(const FormhpColOpen& o, FormhpColQueue* q, int64_t first_ticket, FormhpColExpect* expect, Ops& ops)
{
    const int n = q->k1 - q->k0;
    q->event0 = first_ticket;
    q->bad_seat = q->bad_chunk = -1;
    q->waits_memop = q->waits_kernel = 0;
    q->cuda_error = 0;
    int nth = 0;
    for (int s = 0; s < FORMHP_COL_MAX_SEATS; ++s) {
        if (!((q->seat_mask >> s) & 1)) continue;
        for (int k = q->k0; k < q->k1; ++k) {
            const int slot = k % o.depth;
            const uint32_t use = q->use0 + (uint32_t) (k / o.depth);
            const int64_t start = (int64_t) k * q->sub;
            const int64_t rows = (int64_t) q->rows - start < q->sub ? (int64_t) q->rows - start : q->sub;
            const int at = nth * n + (k - q->k0);
            const int64_t ticket = first_ticket + at;
            if (q->header0 >= 0) {
                FormhpColExpect& x = expect[q->header0 + at];
                x.seq = q->seq;
                x.chunk = (uint32_t) k;
                x.rows_max = q->hits[s] ? 0 : o.rows_max;
                x.seat = s;
            }
            int rc = ops.wait(s, slot, use);
            if (!rc) rc = ops.land(s, slot, use, q->land[s] + (uint64_t) (start * q->row_bytes), rows, q->hits[s], k, q->header0 < 0 ? -1 : q->header0 + at);
            if (!rc) rc = ops.credit(s, slot, use, ticket);
            if (!rc) rc = ops.stamp(s, ticket);
            if (rc) {
                q->bad_seat = s;
                q->bad_chunk = k;
                return rc;
            }
        }
        ++nth;
    }
    return FORMHP_PF_OK;
}

// the first header row of [first, first + n) that does not say what it must, -1 = all of them do
inline int fhcol_check(const FormhpColOpen& o, const FormhpColExpect* expect, int first, int n)
{
    for (int i = first; i < first + n; ++i) {
        const uint32_t* w = (const uint32_t*) o.header_rows + (size_t) i * 4;
        const FormhpColExpect& x = expect[i];
        if (w[0] != x.seq || w[1] != x.chunk) return i;
        if (x.rows_max > 0 && (w[3] < 1u || w[3] > (uint32_t) x.rows_max)) return i;
    }
    return -1;
}

// The range of formhp_col_add as the arguments of its kernels: the seats with all their rows in one, the seats with hit rows one by one. 0 = something does not fit.
inline int fhcol_split(const FormhpColOpen& o, const FormhpColAdd& a, FhcolDense* dense, FhcolHits* hits, int* n_hits)
{
    *n_hits = 0;
    std::memset(dense, 0, sizeof(*dense));
    if (!a.total || a.hidden < 1 || a.hidden % FORMHP_COL_UNIT || a.sub < 1 || a.row0 < 0 || a.row1 <= a.row0 || a.row1 > a.rows || a.row0 % a.sub) return 0;
    if (a.row1 != a.rows && a.row1 % a.sub) return 0;
    if ((a.kind != FORMHP_COL_BF16 && a.kind != FORMHP_COL_F32) || !a.seat_mask || (a.seat_mask >> FORMHP_COL_MAX_SEATS)) return 0;
    const int64_t rb = a.hidden * fhcol_elem_bytes(a.kind);
    const int64_t units = (a.row1 - a.row0) * (a.hidden / FORMHP_COL_UNIT);
    dense->total = a.total + a.row0 * a.hidden;
    dense->units = units;
    dense->kind = a.kind;
    for (int s = 0; s < FORMHP_COL_MAX_SEATS; ++s) {
        if (!((a.seat_mask >> s) & 1)) continue;
        if (!o.seat[s].in_use || !a.land[s] || (a.hits[s] != 0) != (a.ridx[s] != 0)) return 0;
        if (!a.hits[s]) {
            dense->land[dense->n++] = (const unsigned char*) (uintptr_t) a.land[s] + a.row0 * rb;
            continue;
        }
        FhcolHits& h = hits[(*n_hits)++];
        std::memset(&h, 0, sizeof(h));
        h.total = a.total;
        h.land = (const unsigned char*) (uintptr_t) a.land[s];
        h.ridx = (const int64_t*) (uintptr_t) a.ridx[s];
        h.hits = (const int32_t*) (uintptr_t) a.hits[s];
        h.row0 = a.row0;
        h.units = units;
        h.row_bytes = rb;
        h.units_per_row = a.hidden / FORMHP_COL_UNIT;
        h.sub = a.sub;
        h.kind = a.kind;
    }
    return 1;
}

#endif  // __cplusplus

#endif  // FORMHP_COLLECT_H
