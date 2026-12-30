// SPDX-License-Identifier: MIT AND Apache-2.0
//
// formhp_kvstream_many.cuh - v100-1224: a decode round's K/V cells found on MANY blocks, and its new cells stored in one launch. The map, its one writer and the ring of the
// other streams are formhp_kvstream_kernels.cuh's, unchanged; both forms of the resolve may follow each other on one map.
//
// WHY. `resolve_kernel` is one block of 1024 threads: 8 rows x 2112 cells cost it 13 us an attention layer, eight sessions' rows 46 to 54 us (its own clock, FORMHP-KVSTREAM
// `resolve~`, eight boots of the Qwen, 22. to 24.12.2026), and two small kernels stand around it: position -> pool row in front, and behind it the lanes without a page taken
// out of the selection -- which the attention reader has masked by itself since it reads through the map (verify_direct._lane_slots).
//
// `resolve_many_kernel`: a thread a lane, spread over as many blocks as that takes. Three things tie the blocks together, and nobody ever waits for a block that is not on the card:
//   * the block that comes FIRST (a ticket, whichever it is) drains the ring and then says so (kCtlGo = this call's epoch); the others wait for that word -- of a block that is running;
//   * every block stamps the resident slots its lanes use and claims missing blocks into one list, by atomics;
//   * the block that is through LAST (a count) gives the missing blocks their slots and re-points the map, exactly as the one block did.
// The scheme is Basalt's (v0.10.0, src/models/qwen4exp/kernels/kv_stream.cu `resolve_part`: "the last of the map's blocks to finish runs phases 2 and 3"), Copyright (c) 2026 Jesus
// Gulfo, MIT License (the text stands in formhp_kvstream_kernels.cuh). Added here: the ring's drain by the first block, positions as lanes, the counters of this tree.
//
// OWN ROWS. A pass resolves right after it has stored its new cells, so their entries are in the ring and the drain would read them back over PCIe from the host copy written a moment
// ago. `Own` says where the same bytes still lie on the card; a row that is not among them is read from the host copy as before. It only shortens the way: the ring decides WHAT is
// refreshed, and a row with a SECOND entry (its session has ended and another stream has written the row anew) is read from the host copy, whose bytes are the newer ones.
//
// `store_kernel`: BF16 K and V of a pass's new cells -> the packed int8 cell (formhp_kvint8: the codes, then one FP16 scale for 64 values), into the host copy and into a buffer on the
// card (the `Own` of the resolve that follows), then the row pushed: one launch instead of six (an index each, the quantiser each, the index in int32, the append).
#ifndef FORMHP_KVSTREAM_MANY_CUH
#define FORMHP_KVSTREAM_MANY_CUH

#include "formhp_kvstream_kernels.cuh"

#ifndef FORMHP_LOOK
#define FORMHP_LOOK()   // the CPU bench lets the other blocks go on here
#endif

namespace formhp_kvs {

constexpr int kOwnMax = 512;   // own rows the first block keeps in its shared memory
constexpr int kMostBlocks = 160;

struct Pick {              // what the lanes name: rows of the pool, or (r2t set) positions of the query's request
    const int32_t* lanes;  // (n_q, cap), -1 = not attended
    const void* len;       // (n_q,) a position counts below this one
    const void* req;       // (n_q,) the query's line of r2t
    const int32_t* r2t;    // (lines, stride): position -> row of the pool
    int64_t stride;
    int32_t n_q, cap, max_col;
    int32_t len8, req8;    // 1 = int64, 0 = int32
    int32_t pad;
};

struct Own {               // the rows this pass has stored: their packed bytes on the card
    const void* loc;       // (n,)
    const uint8_t* src[2]; // K and V, (n, row bytes)
    int32_t n, loc8;
};

__device__ __forceinline__ long long word_at(const void* p, int i, int wide) {
    return wide ? reinterpret_cast<const long long*>(p)[i] : (long long) reinterpret_cast<const int32_t*>(p)[i];
}

// The first block's part: what the other streams (and this pass's own store) have pushed since the last call. `go` as soon as the map stands; the bytes follow.
static __device__ inline void drain_first(const Map& m, const Runs& r, const Own& own, int epoch) {
    __shared__ unsigned long long s_head, s_tail;
    __shared__ int s_flag, s_nref, s_told;
    __shared__ long long s_off_h[RT], s_off_a[RT];
    __shared__ int s_idx[RT], s_own[kOwnMax], s_seen[kOwnMax];   // s_seen: a row's entries so far
    unsigned long long* rc = reinterpret_cast<unsigned long long*>(m.ctl + 14);
    const int n_own = own.loc != nullptr && own.n <= kOwnMax ? own.n : 0;
    if (threadIdx.x == 0) {
        *reinterpret_cast<unsigned long long*>(m.ctl + kCtlT0) = formhp_now_ns();
        s_head = rc[0];
        s_tail = *(volatile unsigned long long*) (rc + 1);
        s_flag = atomicExch(m.ctl + 18, 0);   // a flag set after this read belongs to the next call
        s_told = 0;
    }
    if ((int) threadIdx.x < n_own) {
        s_own[threadIdx.x] = (int) word_at(own.loc, threadIdx.x, own.loc8);
        s_seen[threadIdx.x] = 0;
    }
    __syncthreads();
    const long long cap_all = m.ring_cap + kRingSlack, rbytes = (long long) (r.len[0] >> kCellShift);
    const int words = (int) (rbytes / 16);
    const unsigned long long n_ent = s_tail - s_head;
    int refreshed = 0, invalidated = 0;
    for (unsigned long long base = 0; base < n_ent; base += RT) {
        if (threadIdx.x == 0) s_nref = 0;
        __syncthreads();
        const unsigned long long i = s_head + base + threadIdx.x;
        if (i < s_tail) {
            volatile int32_t* slot = m.ring + (long long) (i % (unsigned long long) cap_all);
            int v;
            while ((v = *slot) == 0) { FORMHP_LOOK(); }   // a producer between its reservation and its store: it is running, it finishes
            __threadfence();                              // the host bytes are read only after the entry was seen
            *slot = 0;
            const long long row = (v > 0 ? v : -v) - 1, b = row >> kCellShift;
            if (!s_flag && b < m.n_blocks) {
                const int sl = m.page_table[b];
                if (sl >= 0 && v > 0) {
                    int at = -1;
                    for (int t = 0; t < n_own; ++t) if (s_own[t] == (int) row) at = t;
                    if (at >= 0) atomicAdd(&s_seen[at], 1);
                    const int k = atomicAdd(&s_nref, 1);
                    s_off_h[k] = row * rbytes;
                    s_off_a[k] = (((long long) sl << kCellShift) + (row & ((1 << kCellShift) - 1))) * rbytes;
                    s_idx[k] = at;
                    ++refreshed;
                } else if (sl >= 0) {
                    m.slot_block[sl] = -1;
                    m.slot_ref[sl] = 0;
                    m.slot_stamp[sl] = -1;
                    m.page_table[b] = -1;
                    if (m.block_stamp) m.block_stamp[b] = -1;   // a coherence leave, not space pressure
                    ++invalidated;
                }
            }
        }
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0 && !s_flag && base + RT >= n_ent) {
            *(volatile int32_t*) (m.ctl + kCtlGo) = epoch;     // the map stands: the others may look
            s_told = 1;
        }
        const int nref = s_nref, items = nref * 2 * words;
        for (int t = (int) threadIdx.x; t < items; t += RT) {
            const int k = t / (2 * words), rem = t - k * 2 * words, a = rem / words, w = rem - a * words, at = s_idx[k];
            uint4* dst = reinterpret_cast<uint4*>((a ? r.dst[1] : r.dst[0]) + s_off_a[k]);
            dst[w] = at >= 0 && s_seen[at] == 1 ? reinterpret_cast<const uint4*>((a ? own.src[1] : own.src[0]) + (long long) at * rbytes)[w]
                             : __ldcv(reinterpret_cast<const uint4*>((a ? r.src[1] : r.src[0]) + s_off_h[k]) + w);   // past L1 / L2: two entries of one row must not return the first one's bytes
        }
        __syncthreads();
    }
    if (refreshed > 0) atomicAdd(m.ctl + 21, refreshed);
    if (invalidated > 0) atomicAdd(m.ctl + 22, invalidated);
    __syncthreads();
    if (s_flag) {                                              // a full ring, or a coherence reset somebody asked for: nobody is resident any more
        for (long long i = threadIdx.x; i < m.n_blocks; i += RT) {
            const int32_t was = m.page_table[i];
            m.page_table[i] = -1;
            if (was >= 0 && m.block_stamp) m.block_stamp[i] = -1;
        }
        for (long long i = threadIdx.x; i < m.n_slots; i += RT) {
            m.slot_block[i] = -1;
            m.slot_stamp[i] = -1;
            m.slot_ref[i] = 0;
        }
    }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        rc[0] = s_tail;
        if (s_flag) m.ctl[20] += 1;
        if (!s_told) *(volatile int32_t*) (m.ctl + kCtlGo) = epoch;
    }
    __syncthreads();
}

__global__ void __launch_bounds__(RT) resolve_many_kernel(Map m, Runs r, Pick p, Own own) {
    __shared__ int s_first, s_last, s_lookups, s_bad, s_set, s_cut, s_new, s_ev;
    __shared__ int warp_sums[32];
    const int epoch = m.ctl[0] + 1;   // read before this block is counted as through: only the last one moves it
    const int s_live = live_slots(m);
    if (threadIdx.x == 0) {
        s_lookups = 0;
        s_bad = 0;
        s_set = 0;
        s_new = 0;
        s_ev = 0;
        s_first = atomicAdd(m.ctl + kCtlTicket, 1) == 0;
    }
    __syncthreads();
    // 0. the first block on the card drains the ring, the others wait for its word
    if (s_first) {
        drain_first(m, r, own, epoch);
    } else {
        if (threadIdx.x == 0) {
            while (*(volatile int32_t*) (m.ctl + kCtlGo) != epoch) { FORMHP_LOOK(); }
        }
        __threadfence();
        __syncthreads();
    }
    // 1. a resident block gets this call's epoch and its reference bit, a missing one is claimed exactly once (-1 -> -2)
    const long long total = (long long) p.n_q * p.cap, step = (long long) gridDim.x * RT;
    int lookups = 0, bad = 0;
    for (long long j = (long long) blockIdx.x * RT + threadIdx.x; j < total; j += step) {
        const int q = (int) (j / p.cap);
        int row = p.lanes[j], left = j - (long long) q * p.cap > 0 ? p.lanes[j - 1] : -1;
        if (p.r2t != nullptr) {
            const long long len = word_at(p.len, q, p.len8), line = word_at(p.req, q, p.req8) * p.stride;
            row = row >= 0 && row < len ? p.r2t[line + (row < p.max_col ? row : p.max_col)] : -1;
            left = left >= 0 && left < len ? p.r2t[line + (left < p.max_col ? left : p.max_col)] : -1;
        }
        if (row < 0) continue;                                        // not attended
        const int b = row >> kCellShift;
        if (b >= m.n_blocks) { ++bad; continue; }                     // a row outside the pool: counted, never an index
        if (left >= 0 && (left >> kCellShift) == b) continue;         // neighbours of one block: one lookup
        ++lookups;
        const int s = m.page_table[b];
        if (s >= 0) {
            // a slot counts once: the plain read may be old (another block's stamp), the exchange decides
            if (m.slot_stamp[s] != epoch && atomicExch(&m.slot_stamp[s], epoch) != epoch) atomicAdd(&s_set, 1);
            m.slot_ref[s] = 1;
        } else if (s == -1 && atomicCAS(&m.page_table[b], -1, -2) == -1) {
            const int k = atomicAdd(m.ctl + kCtlMiss, 1);
            if (k < s_live) m.miss_block[k] = b;
            else m.page_table[b] = -1;                                // more distinct blocks than slots: the claim goes back; the count says so
        }
    }
    if (lookups > 0) atomicAdd(&s_lookups, lookups);
    if (bad > 0) atomicAdd(&s_bad, bad);
    __threadfence();                                                  // this thread's stamps and claims, before the block is counted as through
    __syncthreads();
    if (threadIdx.x == 0) {
        if (s_lookups > 0) atomicAdd(reinterpret_cast<unsigned long long*>(m.ctl + 4) + 1, (unsigned long long) s_lookups);
        if (s_bad > 0) atomicAdd(m.ctl + 13, s_bad);
        if (s_set > 0) atomicAdd(m.ctl + kCtlSet, s_set);
        __threadfence();
        s_last = atomicAdd(m.ctl + kCtlDone, 1) == (int) gridDim.x - 1;
    }
    __syncthreads();
    if (!s_last) return;
    __threadfence();                                                  // the other blocks' stores are there; they are read past L1 (__ldcg)
    // 2. one victim per miss: a clock sweep from the hand. A slot this call uses (stamp == epoch) is never taken; a referenced one loses its bit as the hand passes it and is taken on
    //    the next pass.
    const int distinct = __ldcg(m.ctl + kCtlMiss), set = __ldcg(m.ctl + kCtlSet);
    const int need = distinct < s_live ? distinct : s_live, n = s_live;
    int hand = m.ctl[1], got = 0;
    for (int scanned = 0; got < need && scanned < 3 * n; scanned += RT) {
        const int j = (int) (((long long) hand + threadIdx.x) % n);
        const bool mine = __ldcg(&m.slot_stamp[j]) == epoch;
        const bool cand = !mine && (__ldcg(&m.slot_block[j]) < 0 || __ldcg(&m.slot_ref[j]) == 0);
        int total_c = 0;
        const int rank = block_scan(cand ? 1 : 0, warp_sums, total_c);
        const int want = need - got;
        if (threadIdx.x == 0) s_cut = RT;
        __syncthreads();
        if (cand && rank == want - 1) s_cut = threadIdx.x + 1;        // the hand stops just past the last slot taken
        __syncthreads();
        const int cut = s_cut;
        if (cand && rank < want) {
            m.miss_slot[got + rank] = j;
            m.slot_stamp[j] = epoch;                                  // taken: a sweep that wraps around must not take it twice
        } else if ((int) threadIdx.x < cut && !mine) {
            m.slot_ref[j] = 0;
        }
        got += total_c < want ? total_c : want;
        hand = (int) (((long long) hand + cut) % n);
        __syncthreads();
    }
    // 3. re-point the map
    const int placed = got < need ? got : need, win = m.recent_win > 0 ? m.recent_win : kRecentWinDefault;
    for (int k = threadIdx.x; k < need; k += RT) {
        const int b = __ldcg(&m.miss_block[k]);
        if (k >= placed) { m.page_table[b] = -1; continue; }          // not enough victims: never with a legal n_slots
        const int sl = __ldcg(&m.miss_slot[k]), old = __ldcg(&m.slot_block[sl]);
        if (old >= 0) {
            m.page_table[old] = -1;
            if (m.block_stamp) m.block_stamp[old] = epoch;            // the sweep took its slot: its next miss sees this epoch
        }
        m.slot_block[sl] = b;
        m.slot_stamp[sl] = epoch;
        m.slot_ref[sl] = 1;
        m.page_table[b] = sl;
        if (m.block_stamp) {
            const int bs = __ldcg(&m.block_stamp[b]);
            if (bs >= 0 && (unsigned) (epoch - bs) <= (unsigned) win) atomicAdd(&s_ev, 1);
            else atomicAdd(&s_new, 1);
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        m.ctl[0] = epoch;
        m.ctl[1] = hand;
        m.ctl[2] = placed;
        if (placed < distinct) m.ctl[3] += 1;
        if (distinct > m.ctl[12]) m.ctl[12] = distinct;
        if (set + distinct > m.ctl[23]) m.ctl[23] = set + distinct;
        unsigned long long* c = reinterpret_cast<unsigned long long*>(m.ctl + 4);
        c[0] += (unsigned long long) placed;
        c[2] += 1ull;
        unsigned long long* h = reinterpret_cast<unsigned long long*>(m.ctl + 24);
        h[0] += (unsigned long long) s_new;
        h[1] += (unsigned long long) s_ev;
        h[2] += (unsigned long long) (formhp_now_ns() - __ldcg(reinterpret_cast<const unsigned long long*>(m.ctl + kCtlT0)));
        h[4] += (unsigned long long) (set + distinct);
        m.ctl[kCtlTicket] = 0;                                        // for the next call
        m.ctl[kCtlDone] = 0;
        m.ctl[kCtlMiss] = 0;
        m.ctl[kCtlSet] = 0;
    }
}

// The lanes' rows inside the resident arena (-1 for a lane that is not attended or a block without a page), for a reader that does not go through the map itself.
__global__ void translate_kernel(Map m, const int32_t* __restrict__ rows, int32_t* __restrict__ rows_out, long long total) {
    for (long long j = (long long) blockIdx.x * blockDim.x + threadIdx.x; j < total; j += (long long) gridDim.x * blockDim.x) {
        const int v = rows[j];
        int o = -1;
        if (v >= 0 && (v >> kCellShift) < m.n_blocks) {
            const int sl = m.page_table[v >> kCellShift];
            if (sl >= 0) o = (sl << kCellShift) + (v & ((1 << kCellShift) - 1));
        }
        rows_out[j] = o;
    }
}

constexpr int kStoreThreads = 256;   // half of them K, half V: 16 a group of 64 values, so a warp takes two groups at once: an even number of them, or its shuffles miss lanes

struct Cells {                       // the new cells of a pass
    const void* loc;                 // (n,) rows of the pool
    const uint16_t* x[2];            // BF16 K and V: value d of head h of cell i at i * cell_step + h * head_step + d
    uint8_t* card[2];                // (n, row_bytes) packed, on the card
    uint8_t* host[2];                // the host copy, row r at r * row_bytes
    int64_t cell_step[2], head_step[2];
    int32_t n, loc8, heads, head_dim, row_bytes, pad;
};

__device__ __forceinline__ float bf16_value(uint16_t b) {
    union { uint32_t u; float f; } c;
    c.u = (uint32_t) b << 16;
    return c.f;
}

__global__ void __launch_bounds__(kStoreThreads) store_kernel(Map m, Cells c) {
    const long long limit = (long long) m.n_blocks << kCellShift;
    const int half = threadIdx.x / (kStoreThreads / 2), t = threadIdx.x % (kStoreThreads / 2), member = t % 16, values = c.heads * c.head_dim, groups = values / 64;
    const uint16_t* const from = half ? c.x[1] : c.x[0];
    uint8_t *const cards = half ? c.card[1] : c.card[0], *const hosts = half ? c.host[1] : c.host[0];
    const long long cell_step = half ? c.cell_step[1] : c.cell_step[0], head_step = half ? c.head_step[1] : c.head_step[0];
    for (int i = blockIdx.x; i < c.n; i += gridDim.x) {
        const long long row = word_at(c.loc, i, c.loc8);
        const bool ok = row >= 0 && row < limit;
        if (threadIdx.x == 0 && row >= limit) {                       // APPEND-OOB, as append_kernel counts it
            atomicAdd(m.ctl + 35, 1);
            if (atomicAdd(m.ctl + 38, 1) == 0) {
                m.ctl[36] = i;
                m.ctl[37] = (int32_t) row;
                __threadfence();
                m.ctl[38] = 1;
            }
        }
        uint8_t* card = cards + (long long) i * c.row_bytes;
        uint8_t* host = hosts + (ok ? row : 0) * c.row_bytes;
        for (int g = t / 16; g < groups; g += kStoreThreads / 2 / 16) {
            const int h = g * 64 / c.head_dim;
            const uint16_t* x = from + i * cell_step + h * head_step + (g * 64 - h * c.head_dim) + member * 4;
            float v[4], top = 0.0f;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                v[e] = bf16_value(x[e]);
                const float a = v[e] < 0.0f ? -v[e] : v[e];
                if (a > top) top = a;
            }
            for (int o = 8; o > 0; o >>= 1) {
                const float y = __shfl_xor_sync(0xffffffffu, top, o);
                if (y > top) top = y;
            }
            const float exact = top / 127.0f;                         // (IEEE division, as the quantiser it replaces)
            const __half s16 = __float2half_rn(exact > 65504.0f ? 65504.0f : exact);
            const float s = __half2float(s16);
            uint32_t codes = 0;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                int q = s > 0.0f ? __float2int_rn(v[e] / s) : 0;      // half to even
                q = q < -127 ? -127 : q > 127 ? 127 : q;
                codes |= (uint32_t) (q & 0xff) << (8 * e);
            }
            const int at = g * 64 + member * 4, sc = values + 2 * g;
            *reinterpret_cast<uint32_t*>(card + at) = codes;
            if (ok) *reinterpret_cast<uint32_t*>(host + at) = codes;
            if (member == 0) {
                *reinterpret_cast<__half*>(card + sc) = s16;
                if (ok) *reinterpret_cast<__half*>(host + sc) = s16;
            }
        }
        for (int b = values + 2 * groups + t; b < c.row_bytes; b += kStoreThreads / 2) {   // the pad is zero
            card[b] = 0;
            if (ok) host[b] = 0;
        }
        __threadfence_system();                                       // the host bytes are there before the entry is
        __syncthreads();
        if (threadIdx.x == 0 && ok) ring_push(m, (int32_t) (row + 1));
        __syncthreads();
    }
}

}  // namespace formhp_kvs

#endif  // FORMHP_KVSTREAM_MANY_CUH
