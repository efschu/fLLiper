// SPDX-License-Identifier: MIT AND Apache-2.0
//
// formhp_kvstream_kernels.cuh - KV streaming for the QSA layers of the Form B host (formhp-kvstream-1102).
//
// The authoritative K/V of every cell lives in pinned, device-mapped host memory (the pool, identity layout: row r = token slot r). The card
// holds a pool of `n_slots` pages (one page = 4 cells = one indexer block, K and V) and a residency map `page_table[block] = slot | -1`.
// After the selection and before the attention `resolve_kernel` makes every block the selection names resident, on device, inside the
// captured graphs:
//   1. one block of 1024 threads walks the selected rows: a resident block gets this call's epoch and its clock reference bit, a missing
//      block is claimed exactly once (page_table -1 -> -2) into a miss list;
//   2. the same block picks one victim slot per miss with a CLOCK sweep (second chance) that never takes a slot this call uses and re-points
//      the map (old block -> -1, new block -> slot);
//   3. the same block TRANSLATES the selection: rows_out = slot * 4 + (row & 3), -1 stays -1 -- so the attention readers run UNCHANGED, on the
//      resident arena, with the translated rows;
//   then `copy_kernel` reads the missed blocks from the host copy (zero-copy, over PCIe) into their slots.
//
// ONE WRITER OF THE MAP (formhp-kvstream-review9-1102, review 9 MUST 1). Basalt runs every kernel on ONE stream. Here the PDCONC side thread appends
// prefill rows on its own stream and the HiCache load stream writes foreign rows while the main stream resolves, so a map WRITER on another stream would race
// the resolve's claims / evictions (silent wrong reads: a cell missed in a newly copied slot, another block's slot overwritten). The protocol therefore never
// lets another stream touch the map: `append_kernel` writes the host copy (authoritative) and PUSHES its row into a lock-free ring; `invalidate_kernel` PUSHES
// the rows of a foreign write; `resolve_kernel` is the only kernel that reads or writes `page_table` / the slot arrays (plus `reset_kernel`, boot / test only,
// no concurrent producer), and DRAINS the ring first, inside its single block: a pushed row of a RESIDENT block is refreshed host -> slot (no stale slot, the
// resident window keeps its hits), an invalidated row's block is evicted. Every drain step is order independent (refresh and invalidate of one block end in the
// same map state either way; two refreshes copy the same host bytes). A full ring (more pending rows than ``ring_cap``) sets a flag instead of pushing: the next
// resolve then drops the WHOLE map (never a lost invalidation). A cell appended while a resolve runs is visible to the NEXT resolve; no reader of one stream
// reads another stream's cells in the same round (different requests), and a stream's own appends precede its own resolve.
//
// Adopted from Basalt, https://github.com/jesdga95/basalt @ b9f9b125, src/kernels/cuda/kv_stream.cu and include/basalt/kernels/kv_stream.hpp,
// Copyright (c) 2026 Jesus Gulfo, MIT License:
//
//   Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
//   documentation files (the "Software"), to deal in the Software without restriction, including without limitation
//   the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and
//   to permit persons to whom the Software is furnished to do so, subject to the following conditions: The above
//   copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.
//   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED.
//
// What differs from Basalt (each is named at its line below): (a) the selection is `rows[n_q][cap]` PHYSICAL pool rows with -1 for invalid, not
// ids + a per-query width; (b) the block of a row is `row >> 2` and the translated rows are an OUTPUT (Basalt's readers go through the page
// table; ours read the arena by row id); (c) n_q goes up to 48 verify rows, so the miss list is bounds-checked (an overflow is COUNTED and the
// claim is released, never a write past the array); (d) the copy kernel's byte runs are one K and one V run of `row_bytes * 4` (our cells are
// row-major [row][head][dim]); (e) the second level of the block scan runs in every warp (the host simulation of warp shuffles needs a uniform
// call), the result is the same; (f) `append_kernel` copies packed rows (fp8 bytes, or int8 codes + scales: the same bytes).
#ifndef FORMHP_KVSTREAM_KERNELS_CUH
#define FORMHP_KVSTREAM_KERNELS_CUH

#include <cstdint>

// formhp-d2b1-1104 (review G3): the instrument clock is %globaltimer nanoseconds on BOTH sides -- the same primitive as formhp_now_ns() in
// formhp_door_device.cuh (re-defined here because the kv-stream library builds without the door headers; the host sim gets it from formhp_host_sim.h).
// No SM-clock conversion, no nvidia-smi: ctl[28..31] holds ns directly.
#ifndef FORMHP_HOST_SIM
__device__ __forceinline__ unsigned long long formhp_now_ns()
{
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}
#endif

namespace formhp_kvs {

constexpr int RT = 1024;       // the resolve block
constexpr int kCtlLive = 34;   // formhp-seats-1109 (stage 2b): the LIVE ring size in slots, a DEVICE WORD (0 = the Map's n_slots). The captured graphs hold
                               // Map by value, so n_slots is baked into them; the seats' dynamic ring (formhp_seats) moves THIS word instead -- resolve's
                               // clock sweep reads it at its start -- and no graph is re-recorded. Never zeroed by reset (it is configuration, not a counter).
constexpr int kCtlTicket = 39, kCtlGo = 40, kCtlDone = 41, kCtlMiss = 42, kCtlSet = 43, kCtlT0 = 46;   // v100-1224 (formhp_kvstream_many.cuh): the running call's own words -- blocks begun, the
                               // epoch whose drain is through, blocks through, missing blocks claimed, resident slots used, its start in ns (u64). Zero between two calls but for [40] and [46..47]
constexpr int kCtlInts = 48;   // [0] epoch [1] hand [2] misses of the last call [3] overflow [4..5] u64 misses [6..7] u64 lookups [8..9] u64 calls
                               // [12] max distinct blocks of one call (max_need) [13] bad block ids seen [14..15] u64 ring head [16..17] u64 ring tail
                               // [18] ring-full flag [19] u32 drained entries [20] whole-map drops (ring full) [21] refreshed rows [22] invalidated rows
                               // [23] max WORKING SET of one call: distinct hit slots + distinct missed blocks (formhp-ringset-1102; [12] counts misses only)
                               // formhp-d2b1-1104 (H5a): [24..25] u64 misses_new (missed blocks with no residence in the last k resolves: fresh rows, never
                               // or long out of the ring; a coherence leave -- a foreign invalidation, a whole-map drop -- stamps -1 and therefore counts
                               // as NEW: review G1/G2, neither is space pressure a bigger ring would take) [26..27] u64 misses_evicted (missed blocks
                               // the CLOCK SWEEP pushed out within the last k resolves: space pressure, the only class a bigger ring takes)
                               // [28..29] u64 resolve_ns (formhp_now_ns window of the resolve block -- ns on device AND in the sim, review G3)
                               // [30..31] u64 copy_ns (block-0 window of the copy launch: every block copies an equal run and the launch is co-resident,
                               // so it stands for the kernel -- approximate by design) [32..33] u64 working-set sum (sum of s_set + distinct over calls;
                               // / calls = the average ring need per call)
                               // misses_new + misses_evicted == misses exactly (both count a PLACED miss of this call, in phase 3).
                               // formhp-kvs-oob-1111 (APPEND-OOB instrument): [35] append_oob -- rows append_kernel found at or above the pool limit
                               // (n_blocks * CELLS_PER_BLOCK -- a bad out_cache_loc cell: allocator or an unclaimed req_to_token slot; the hf6s Xid 13
                               // wrote loc[7] = 54 849 536 into a 2 097 216-row pool). Such a row is NEVER written and NEVER pushed; the
                               // valid path stays byte-equal. [36] oob_t / [37] oob_row: the FIRST case (token position + row), written once by the
                               // winner of the first ctl[38] add under __threadfence; [38] oob_first: 0 = no case yet, >=1 = [36..37] hold the first one.
constexpr int kRecentWinDefault = 8;  // the H5a window k when Map.recent_win is unset
constexpr int kRingSlack = 16384;  // producers that passed the capacity check together: the ring holds ring_cap + kRingSlack entries
constexpr int kCellShift = 2;  // a page = 4 cells = one indexer block

struct Map {
    int32_t* page_table;  // (n_blocks,) block -> slot, or -1 (-2 while claimed inside a call)
    int32_t* slot_block;  // (n_slots,) slot -> block, or -1
    int32_t* slot_stamp;  // (n_slots,) the resolve epoch that last used the slot
    int32_t* slot_ref;    // (n_slots,) clock reference bit
    int32_t* ctl;         // kCtlInts
    int32_t* miss_block;  // (n_slots,)
    int32_t* miss_slot;   // (n_slots,)
    int32_t* ring;        // (ring_cap + kRingSlack,) pending writes of other streams: row + 1 = refresh, -(row + 1) = invalidate, 0 = empty
    int64_t ring_cap;
    int64_t n_blocks;
    int64_t n_slots;
    // formhp-d2b1-1104 (H5a counter). block_stamp: (n_blocks,) the epoch on which the clock sweep LAST pushed the block out of the ring -- the ONLY
    // way to an epoch stamp. -1 = "never in the ring" for the instrument: it also covers a leave by foreign invalidation or whole-map drop (coherence,
    // review G1/G2: a bigger ring takes neither away, so they must not read as space pressure). Null = the counter is off (env), split fields stay 0.
    // recent_win: the window k in resolve epochs -- formhp-plan-v8 D2b-1: "Block war vor <= k Calls resident" splits a miss into EVICTED (inside the
    // window: space pushed it out although it was wanted again soon -- a bigger ring pays for it) and NEW (outside: fresh rows / long-dead context --
    // only pipelining the copies helps). The epoch is per layer, so age = epoch - stamp needs no global clock; the unsigned subtraction survives wrap.
    int32_t* block_stamp;
    int32_t recent_win;
};

// formhp-seats-1109 (2b): the slots the clock sweep may place a block in: the device word when it is set (and below the Map's n_slots), else n_slots.
__host__ __device__ inline int live_slots(const Map& m) {
    const int v = m.ctl[kCtlLive];
    return (v > 0 && v < (int) m.n_slots) ? v : (int) m.n_slots;
}

struct Runs {  // per-block byte runs of the (up to four) pool arrays: block b of array i is bytes [b * len, (b + 1) * len)
    const uint8_t* src[4];
    uint8_t* dst[4];
    int32_t len[4];
    int32_t n;
};

// The lock-free ring of pending writes of OTHER streams (multi producer, the resolve block the single consumer). A producer never overwrites an entry the
// consumer has not zeroed (the capacity check reads the consumer's head, conservatively old, and the slack covers producers that pass it together); a full
// ring sets the flag and pushes nothing (the next resolve drops the whole map).
__device__ inline void ring_push(const Map& m, int32_t v) {
    unsigned long long* rc = reinterpret_cast<unsigned long long*>(m.ctl + 14);  // [14..15] head, [16..17] tail
    const unsigned long long head = *(volatile unsigned long long*) rc;
    const unsigned long long tail = *(volatile unsigned long long*) (rc + 1);
    if ((long long) (tail - head) >= m.ring_cap) {
        atomicExch(m.ctl + 18, 1);
        return;
    }
    const unsigned long long idx = atomicAdd(rc + 1, 1ull);
    *(volatile int32_t*) (m.ring + (long long) (idx % (unsigned long long) (m.ring_cap + kRingSlack))) = v;
}

// Block-wide exclusive prefix sum of one int per thread (RT threads); `total` is the sum over the block.
__device__ inline int block_scan(int v, int* warp_sums, int& total) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    int x = v;
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) warp_sums[w] = x;
    __syncthreads();
    int t = warp_sums[lane];  // (e) every warp scans the 32 warp sums (Basalt: warp 0 only): a uniform shuffle, the same values
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, t, o);
        if (lane >= o) t += y;
    }
    __syncthreads();
    if (w == 0) warp_sums[lane] = t;
    __syncthreads();
    total = warp_sums[31];
    const int excl = x - v + (w > 0 ? warp_sums[w - 1] : 0);
    __syncthreads();
    return excl;
}

__global__ void __launch_bounds__(RT) resolve_kernel(Map m, Runs r, const int32_t* __restrict__ rows, int32_t* __restrict__ rows_out, int n_q, int cap) {
    __shared__ int s_nmiss, s_lookups, s_cut, s_overflow, s_bad, s_flag, s_set, s_new, s_ev;
    __shared__ unsigned long long s_head, s_tail, s_t0;
    __shared__ int warp_sums[32];
    const int epoch = m.ctl[0] + 1;
    const int s_live = live_slots(m);   // formhp-seats-1109 (2b): constant for the whole call (only set_live_kernel writes the word, in stream order)
    unsigned long long* rc = reinterpret_cast<unsigned long long*>(m.ctl + 14);
    if (threadIdx.x == 0) {
        s_nmiss = 0;
        s_set = 0;
        s_lookups = 0;
        s_overflow = 0;
        s_bad = 0;
        s_new = 0;
        s_ev = 0;
        s_t0 = formhp_now_ns();  // formhp-d2b1-1104 (G3): the resolve block's own window (drain + map walk + victims + translation), ns into ctl[28..29]
        s_head = rc[0];
        s_tail = *(volatile unsigned long long*) (rc + 1);
        s_flag = atomicExch(m.ctl + 18, 0);  // a flag set after this read belongs to the next call
    }
    __syncthreads();
    // 0. DRAIN the pending writes of other streams (see the header): refresh a pushed row of a resident block, evict an invalidated row's block; a full ring
    //    (flag) drops the whole map after the entries are consumed. Entries are consumed in any order (order independent), zeroed, and only then is the head moved.
    {
        const long long cap_all = m.ring_cap + kRingSlack;
        const long long rbytes = (long long) (r.len[0] >> kCellShift);  // one K (or V) row of the pool
        // formhp-kvsdrain-1102 (strand 5): the refresh copy is spread over the WHOLE block. Before, one thread copied a refreshed row alone: 2 x rbytes/16
        // dependent zero-copy loads in a row (64 PCIe round trips for 512 B rows, ~100 us per call at 8..48 refreshed rows, x 12 QSA layers per round), the
        // round's decode verify paying it for rows the card had written a moment earlier. Now a batch of up to RT entries is CLAIMED first (one thread per
        // entry: spin, acquire, zero, map lookup, evict), then every thread copies 16 B of the batch's refreshed rows (one round trip per row instead of 64).
        // The claim / evict logic and its order independence are unchanged; the barrier between the claim and the copy orders the claimer's acquire before
        // every reader of the host row. The trip count of the batch loop is block-uniform (s_head / s_tail are shared), so every thread meets every barrier.
        const int words = (int) (rbytes / 16);  // uint4 per row of one array
        __shared__ long long s_off_h[RT];
        __shared__ long long s_off_a[RT];
        __shared__ int s_nref;
        int refreshed = 0, invalidated = 0;
        const unsigned long long n_ent = s_tail - s_head;
        for (unsigned long long base = 0; base < n_ent; base += RT) {
            if (threadIdx.x == 0) s_nref = 0;
            __syncthreads();
            const unsigned long long i = s_head + base + threadIdx.x;
            if (i < s_tail) {
                volatile int32_t* slot = m.ring + (long long) (i % (unsigned long long) cap_all);
                int v;
                while ((v = *slot) == 0) {
                }  // a producer between its reservation and its store: resident, it finishes
                __threadfence();  // ACQUIRE (re-review 9 MUST): the host bytes the producer wrote before its entry are read only after the entry was seen
                *slot = 0;
                const long long row = (v > 0 ? v : -v) - 1;
                const long long b = row >> kCellShift;
                if (!s_flag && b < m.n_blocks) {
                    const int sl = m.page_table[b];
                    if (sl >= 0 && v > 0) {
                        const int k = atomicAdd(&s_nref, 1);
                        s_off_h[k] = row * rbytes;
                        s_off_a[k] = (((long long) sl << kCellShift) + (row & ((1 << kCellShift) - 1))) * rbytes;
                        ++refreshed;
                    } else if (sl >= 0) {
                        m.slot_block[sl] = -1;
                        m.slot_ref[sl] = 0;
                        m.slot_stamp[sl] = -1;
                        m.page_table[b] = -1;
                        if (m.block_stamp) m.block_stamp[b] = -1;  // formhp-d2b1-1104 (review G2): a foreign write is a COHERENCE leave, not space
                        // pressure -- the block goes back to "never in the ring" so its re-miss counts NEW (only copy/attention overlap helps it;
                        // a bigger ring changes nothing about a load-back). Stamping epoch here skewed ev_share toward "bigger ring" (probe R3).
                        ++invalidated;
                    }
                }
            }
            __syncthreads();  // the claimers' acquire is ordered before every thread's read of the host rows below
            const int nref = s_nref;
            const int items = nref * 2 * words;  // <= RT x 2 x (row bytes / 16): 32-bit index arithmetic (no 64-bit division call in the loop)
            for (int t = (int) threadIdx.x; t < items; t += RT) {
                const int k = t / (2 * words);
                const int rem = t - k * 2 * words;
                const int a = rem / words, w = rem - a * words;
                const uint4* src = reinterpret_cast<const uint4*>(r.src[a] + s_off_h[k]);
                uint4* dst = reinterpret_cast<uint4*>(r.dst[a] + s_off_a[k]);
                // ld.global.cv: no L1 / L2 line serves it -- two entries of the SAME row (two batches) must not return the bytes the first read cached
                // before the later producer wrote them
                dst[w] = __ldcv(src + w);
            }
            __syncthreads();  // the batch's shared offsets are reused by the next batch
        }
        if (refreshed > 0) atomicAdd(m.ctl + 21, refreshed);
        if (invalidated > 0) atomicAdd(m.ctl + 22, invalidated);
        __syncthreads();
        if (s_flag) {
            const long long st = RT;
            for (long long i = threadIdx.x; i < m.n_blocks; i += st) {
                const int32_t was = m.page_table[i];
                m.page_table[i] = -1;
                // formhp-d2b1-1104 (review G1): a whole-map drop is producer pressure on the OTHER writers' ring buffer (ring full) or a requested
                // coherence reset (reset_residency after a HiCache load-back / KV-BACK) -- NOT slot-space pressure, and a bigger slot ring would not
                // take it away. A resident block goes back to "never in the ring" (its next miss counts NEW); a block that was never resident keeps
                // its own history, it did not "leave" here. Stamping every block with the epoch counted 100 first touches as evicted (probe R2).
                if (was >= 0 && m.block_stamp) m.block_stamp[i] = -1;
            }
            for (long long i = threadIdx.x; i < m.n_slots; i += st) {
                m.slot_block[i] = -1;
                m.slot_stamp[i] = -1;
                m.slot_ref[i] = 0;
            }
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            rc[0] = s_tail;
            if (s_flag) m.ctl[20] += 1;
        }
        __syncthreads();
    }
    // 1. hits take this epoch and their reference bit; a missing block is claimed exactly once (-1 -> -2)
    //
    // formhp-kvsattn-1103: the lanes of ALL n_q rows are one flat range (lane j = row j / cap, column j % cap), and each thread handles kLookupBatch
    // of its lanes at a time in three load waves -- the selected rows with their left neighbours, then their map entries, then the slot stamps --
    // before it acts on any of them. Wave 1 never branches on a loaded value (review kvsattn-1103 B1: a `continue` on rows[j] made the compiler wait
    // per lane; now all 2 x kLookupBatch row loads issue without a wait, the lane filter runs in registers afterwards). Before, one lane's load chain (row -> page_table -> slot_stamp) ran to its end before the next lane's first load, so the single
    // resolve block paid n_q * cap / RT dependent L2 round trips in a row (bs1 verify 8 x 2048 / 1024 = 16 chains a call: the measured +34.8 us
    // attn a QSA layer since 7556c6e96). The ACTIONS are the same per lane and order independent as before: a hit's stamp is still decided by the
    // atomicExch (a stale plain read only costs the atomic it would have skipped -- the s_set count stays exact), a miss is still claimed by the
    // CAS (a lane that read -1 after another lane's claim fails the CAS, as before). The map does not change in phase 1 except -1 -> -2 claims and
    // their overflow release, so an early read of page_table is a read the old loop could also have made.
    int lookups = 0;
    {
        constexpr int kLookupBatch = 8;
        const long long total = (long long) n_q * cap;
        for (long long base = threadIdx.x; base < total; base += (long long) kLookupBatch * RT) {
            int blk[kLookupBatch], sl[kLookupBatch], st[kLookupBatch];
#pragma unroll
            for (int u = 0; u < kLookupBatch; ++u) {   // wave 1: the selected rows and their left neighbours, no branch on a loaded value
                const long long j = base + (long long) u * RT;
                const bool in = j < total;
                const bool left = in && (j % cap) != 0;
                sl[u] = in ? rows[j] : -1;        // (sl / st hold the row and its neighbour until wave 2 / 3 overwrite them)
                st[u] = left ? rows[j - 1] : -1;
            }
#pragma unroll
            for (int u = 0; u < kLookupBatch; ++u) {   // the lane filter: registers only (+ the shared bad counter)
                blk[u] = -1;
                const int r = sl[u];
                if (r < 0) continue;                                       // (a) -1 = not attended
                const int b = r >> kCellShift;
                if (b >= m.n_blocks) { atomicAdd(&s_bad, 1); continue; }  // a row outside the pool: counted, never indexed
                const int p = st[u];
                if (p >= 0 && (p >> kCellShift) == b) continue;            // neighbours of one block: one lookup
                blk[u] = b;
            }
#pragma unroll
            for (int u = 0; u < kLookupBatch; ++u) sl[u] = blk[u] >= 0 ? m.page_table[blk[u]] : -3;   // wave 2: the map entries
#pragma unroll
            for (int u = 0; u < kLookupBatch; ++u) st[u] = sl[u] >= 0 ? m.slot_stamp[sl[u]] : epoch;  // wave 3: the stamps of the hits
#pragma unroll
            for (int u = 0; u < kLookupBatch; ++u) {
                if (blk[u] < 0) continue;
                ++lookups;
                const int b = blk[u], s = sl[u];
                if (s >= 0) {
                    // formhp-ringset-1102: each resident slot this call uses counts ONCE (the call's working set = these + its misses).
                    // Review 77: a plain read first -- a slot already stamped by this call skips the atomic (no L2 round trip per repeated
                    // hit); the exchange stays the arbiter, so the count is exact (phase 1 stamps epoch only here, after counting).
                    if (st[u] != epoch && atomicExch(&m.slot_stamp[s], epoch) != epoch) atomicAdd(&s_set, 1);
                    m.slot_ref[s] = 1;
                } else if (s == -1 && atomicCAS(&m.page_table[b], -1, -2) == -1) {
                    const int k = atomicAdd(&s_nmiss, 1);
                    if (k < s_live) {   // formhp-seats-1109: the LIVE ring size (device word), not the baked n_slots
                        m.miss_block[k] = b;
                    } else {                                                // (c) more distinct blocks than slots: release the claim, flag it
                        m.page_table[b] = -1;
                        s_overflow = 1;
                    }
                }
            }
        }
    }
    if (lookups > 0) atomicAdd(&s_lookups, lookups);
    __syncthreads();
    // 2. one victim per miss: a clock sweep from the hand. A slot this call uses (stamp == epoch) is never taken; a referenced one loses its bit
    //    as the hand passes it and is taken on the next pass.
    const int distinct = s_nmiss;
    const int need = distinct < s_live ? distinct : s_live, n = s_live;
    int hand = m.ctl[1], got = 0;
    for (int scanned = 0; got < need && scanned < 3 * n; scanned += RT) {
        const int j = (int) (((long long) hand + threadIdx.x) % n);
        const bool mine = m.slot_stamp[j] == epoch;
        const bool cand = !mine && (m.slot_block[j] < 0 || m.slot_ref[j] == 0);
        int total = 0;
        const int rank = block_scan(cand ? 1 : 0, warp_sums, total);
        const int want = need - got;
        if (threadIdx.x == 0) s_cut = RT;
        __syncthreads();
        if (cand && rank == want - 1) s_cut = threadIdx.x + 1;   // the hand stops just past the last slot taken
        __syncthreads();
        const int cut = s_cut;
        if (cand && rank < want) {
            m.miss_slot[got + rank] = j;
            m.slot_stamp[j] = epoch;   // taken: a sweep that wraps around must not take it twice
        } else if ((int) threadIdx.x < cut && !mine) {
            m.slot_ref[j] = 0;
        }
        got += total < want ? total : want;
        hand = (int) (((long long) hand + cut) % n);
        __syncthreads();
    }
    // 3. re-point the map
    const int placed = got < need ? got : need;
    const int win = m.recent_win > 0 ? m.recent_win : kRecentWinDefault;
    for (int k = threadIdx.x; k < need; k += RT) {
        const int b = m.miss_block[k];
        if (k >= placed) { m.page_table[b] = -1; continue; }   // not enough victims: never with a legal n_slots
        const int sl = m.miss_slot[k];
        const int old = m.slot_block[sl];
        if (old >= 0) {
            m.page_table[old] = -1;
            if (m.block_stamp) m.block_stamp[old] = epoch;  // formhp-d2b1-1104: the sweep took its slot -- its next miss sees this epoch
        }
        m.slot_block[sl] = b;
        m.slot_stamp[sl] = epoch;
        m.slot_ref[sl] = 1;
        m.page_table[b] = sl;
        if (m.block_stamp) {
            // formhp-d2b1-1104 (H5a): split this PLACED miss -- EVICTED when the block left the ring within the last `win` resolves (space pushed it out
            // although it was wanted again soon: a bigger ring is the lever), NEW otherwise (fresh rows of this round -- never stamped -- or long-dead
            // context beyond the window: pipelining the copies is the lever). The stamp of b cannot move inside this call: b is not in any slot
            // (its map entry was -1 when claimed), so no victim scan here touches it. Counts land in s_new / s_ev, summed once per call.
            const int bs = m.block_stamp[b];
            if (bs >= 0 && (unsigned) (epoch - bs) <= (unsigned) win) atomicAdd(&s_ev, 1);
            else atomicAdd(&s_new, 1);
        }
    }
    __syncthreads();
    // 4. (b) translate the selection: the row inside the resident arena (-1 for an invalid row or a block that could not be placed).
    //    formhp-kvsattn-1103: rows_out == nullptr skips it -- the xqa pack (QwenSparseAttnBackend._kvs_resolve_for_pack) reads the arena through
    //    page_table itself and never used these rows (another n_q * cap / RT dependent round trips of the single block per call).
    for (int q = 0; rows_out != nullptr && q < n_q; ++q) {
        const int32_t* qi = rows + (long long) q * cap;
        int32_t* qo = rows_out + (long long) q * cap;
        for (int i = threadIdx.x; i < cap; i += RT) {
            const int r = qi[i];
            int o = -1;
            if (r >= 0 && (r >> kCellShift) < m.n_blocks) {
                const int sl = m.page_table[r >> kCellShift];
                if (sl >= 0) o = (sl << kCellShift) + (r & ((1 << kCellShift) - 1));
            }
            qo[i] = o;
        }
    }
    if (threadIdx.x == 0) {
        m.ctl[0] = epoch;
        m.ctl[1] = hand;
        m.ctl[2] = placed;
        if (placed < distinct || s_overflow) m.ctl[3] += 1;               // every call that found too few places
        if (distinct > m.ctl[12]) m.ctl[12] = distinct;
        if (s_set + distinct > m.ctl[23]) m.ctl[23] = s_set + distinct;   // formhp-ringset-1102: the ring must hold this (hits + misses)
        m.ctl[13] += s_bad;
        unsigned long long* c = reinterpret_cast<unsigned long long*>(m.ctl + 4);
        c[0] += (unsigned long long) placed;
        c[1] += (unsigned long long) s_lookups;
        c[2] += 1ull;
        // formhp-d2b1-1104 (H5a): the miss split (sums exactly placed = the misses word), the resolve window, the working-set sum per call
        unsigned long long* h = reinterpret_cast<unsigned long long*>(m.ctl + 24);
        h[0] += (unsigned long long) s_new;                              // [24..25] misses_new
        h[1] += (unsigned long long) s_ev;                               // [26..27] misses_evicted
        h[2] += (unsigned long long) (formhp_now_ns() - s_t0);           // [28..29] resolve_ns (%globaltimer on device AND in the sim)
        h[4] += (unsigned long long) (s_set + distinct);                 // [32..33] working-set sum (avg per call = h[4] / calls)
    }
}

// One block per missed block (grid-stride): copy its runs from the host copy into its slot, 16 B per thread.
__global__ void copy_kernel(Map m, Runs r) {
    unsigned long long t0 = 0;
    if (blockIdx.x == 0 && threadIdx.x == 0) t0 = formhp_now_ns();  // formhp-d2b1-1104 (G3): block-0 window of the launch -- every block copies an equal-sized run
    //  and the launch is co-resident (96 x 128 threads), so block 0 spans the kernel; approximate by design (an instrument, not a profiler)
    const int need = m.ctl[2];
    for (int k = blockIdx.x; k < need; k += gridDim.x) {
        const long long b = m.miss_block[k], sl = m.miss_slot[k];
        for (int a = 0; a < r.n; ++a) {
            const uint4* src = reinterpret_cast<const uint4*>(r.src[a] + b * r.len[a]);
            uint4* dst = reinterpret_cast<uint4*>(r.dst[a] + sl * r.len[a]);
            for (int i = threadIdx.x; i < r.len[a] / 16; i += blockDim.x) dst[i] = src[i];
        }
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        unsigned long long* h = reinterpret_cast<unsigned long long*>(m.ctl + 24);
        h[3] += formhp_now_ns() - t0;  // [30..31] copy_ns -- the H5 copy time that sits serial in the critical path
    }
}

// After boot another stream (or the host) must never zero the map / ring / ctl while a resolve may be draining them (a hang or a wrong read): it only asks.
// The next resolve drops the whole map (the same path as a full ring) -- ``ctl[18]`` is the one word every stream may write.
__global__ void request_drop_kernel(Map m) {
    if (blockIdx.x == 0 && threadIdx.x == 0) atomicExch(m.ctl + 18, 1);
}

// BOOT / TEST ONLY: no resolve, append or invalidate runs (see LayerStream.reset).
__global__ void reset_kernel(Map m) {
    const long long i0 = (long long) blockIdx.x * blockDim.x + threadIdx.x, st = (long long) gridDim.x * blockDim.x;
    for (long long i = i0; i < m.n_blocks; i += st) {
        m.page_table[i] = -1;
        if (m.block_stamp) m.block_stamp[i] = -1;  // formhp-d2b1-1104: after a full reset every block is "never in the ring" again (NEW until it leaves once)
    }
    for (long long i = i0; i < m.n_slots; i += st) {
        m.slot_block[i] = -1;
        m.slot_stamp[i] = -1;
        m.slot_ref[i] = 0;
    }
    for (long long i = i0; i < m.ring_cap + kRingSlack; i += st) m.ring[i] = 0;
    if (i0 < kCtlInts && i0 != kCtlLive) m.ctl[i0] = 0;   // formhp-seats-1109: the live ring size is configuration, it survives a reset
}

// formhp-seats-1109 (2b): move the LIVE ring size. Runs on the resolve stream (stream order is the fence: no resolve / copy runs beside it). Every block resident in a
// slot at or above ``n_live`` is evicted (page_table -1, its slot words cleared) so the next resolve fetches it again from the host copy; slots below keep their
// blocks. ``n_live >= n_slots`` clears the word (the Map's own size). A grow needs no eviction: the new slots are free (slot_block -1 since the last shrink / birth).
__global__ void set_live_kernel(Map m, int n_live) {
    const long long i0 = (long long) blockIdx.x * blockDim.x + threadIdx.x, st = (long long) gridDim.x * blockDim.x;
    const int nl = (n_live > 0 && n_live < (int) m.n_slots) ? n_live : (int) m.n_slots;
    for (long long i = i0; i < m.n_blocks; i += st) {
        const int sl = m.page_table[i];
        if (sl >= nl) {   // -1 free, -2 claimed (never between calls)
            m.page_table[i] = -1;
            if (m.block_stamp) m.block_stamp[i] = -1;   // a coherence leave, not space pressure: the next miss counts NEW
        }
    }
    for (long long i = i0 + nl; i < m.n_slots; i += st) {
        m.slot_block[i] = -1;
        m.slot_stamp[i] = -1;
        m.slot_ref[i] = 0;
    }
    if (i0 == 0) {
        m.ctl[kCtlLive] = (nl >= (int) m.n_slots) ? 0 : nl;
        if (m.ctl[1] >= nl) m.ctl[1] = 0;   // the clock hand stays inside the live ring
    }
}

// Foreign writers (a HiCache load-back into rows that may still be RESIDENT under another owner's bytes): PUSH the rows; the next resolve evicts their blocks
// (map entry -1, slot free) so it fetches the new bytes from the host copy. It never touches the map itself (it runs on the load stream).
__global__ void invalidate_kernel(Map m, const int32_t* __restrict__ rows, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const int r = rows[i];
        if (r < 0) continue;
        ring_push(m, -(r + 1));
    }
}

// One block per cell: the host copy (identity layout, row = token slot; the AUTHORITATIVE bytes) is written, then the row is PUSHED into the ring -- this kernel
// never reads or writes the residency map, so it may run on any stream beside a resolve; the next resolve refreshes the slot of a resident block from the host
// copy. `k_src` / `v_src` are the packed rows (n, row_bytes); `loc` the token slots. Row 0 (the pool's padding slot) is written like any other.
__global__ void append_kernel(Map m, const int32_t* __restrict__ loc, const uint8_t* __restrict__ k_src, const uint8_t* __restrict__ v_src,
                              int n, int row_bytes, uint8_t* host_k, uint8_t* host_v) {
    const long long limit = ((long long) m.n_blocks) << kCellShift;   // pool rows = n_blocks * CELLS_PER_BLOCK (a page is 4 cells -- kCellShift)
    for (int t = blockIdx.x; t < n; t += gridDim.x) {
        const long long row = loc[t];
        bool ok = row >= 0;
        if (ok && row >= limit) {                                       // APPEND-OOB: a loc cell past the pool -- count it, name the FIRST one, write nothing
            ok = false;
            if (threadIdx.x == 0) {                                     // one count per discarded row; the first add on ctl[38] owns the case words
                atomicAdd(m.ctl + 35, 1);                               // [35] append_oob
                if (atomicAdd(m.ctl + 38, 1) == 0) {                    // winner: alter Wert 0
                    m.ctl[36] = t;                                      // [36] oob_t: the token position of the first case
                    m.ctl[37] = (int32_t) row;                          // [37] oob_row
                    __threadfence();                                    // the case words before the flag
                    m.ctl[38] = 1;                                      // [38] oob_first: >=1 = [36..37] hold the first case
                }
            }
        }
        if (ok) {
            const long long off_h = row * row_bytes;
            const uint8_t* ks = k_src + (long long) t * row_bytes;
            const uint8_t* vs = v_src + (long long) t * row_bytes;
            for (int i = threadIdx.x; i < row_bytes; i += blockDim.x) {
                host_k[off_h + i] = ks[i];
                host_v[off_h + i] = vs[i];
            }
        }
        __threadfence_system();  // the host bytes are visible to the consumer before the entry is
        __syncthreads();
        if (threadIdx.x == 0 && ok) ring_push(m, (int32_t) (row + 1));
        __syncthreads();
    }
}

// Prefill staging: dst row i = src row idx[i] (16 B per thread). `src` is the host copy of one layer (device-mapped), `dst` a card staging buffer in
// sequence order; idx < 0 gives a zero row. Basalt stages one layer's whole prefix per chunk by DMA of its identity-layout pool; our pool is global and
// paged, so the rows of one sequence are gathered through its req_to_token row.
__global__ void gather_kernel(const uint8_t* __restrict__ src, const int32_t* __restrict__ idx, uint8_t* __restrict__ dst, int n, int row_bytes) {
    for (int t = blockIdx.x; t < n; t += gridDim.x) {
        const long long r = idx[t];
        uint4* d = reinterpret_cast<uint4*>(dst + (long long) t * row_bytes);
        if (r < 0) {
            for (int i = threadIdx.x; i < row_bytes / 16; i += blockDim.x) d[i] = make_uint4(0u, 0u, 0u, 0u);
            continue;
        }
        const uint4* s = reinterpret_cast<const uint4*>(src + r * row_bytes);
        for (int i = threadIdx.x; i < row_bytes / 16; i += blockDim.x) d[i] = s[i];
    }
}

// The same rows WHILE the card computes something else, on a stream of its own (the prompt arena's loads ahead). gather_kernel takes the whole card for as long as the bus needs: 4 096 blocks of 128
// threads, all of them waiting for host memory. Here a few blocks keep as many reads under way: 512 threads read `span` rows at a time, one word each. Timed on a 5090, 382 080 rows of 528 B that lie in
// runs of three pages: 32 blocks load them in 8 ms alone, in 9 beside matrix products (which lose nothing that could be told from their spread, 1 of 249 ms) and in 15 beside a sum over the card's
// memory (which loses 0.2 of 80); the copy engine, one copy a run, holds the host's thread for 4.8 ms.
__global__ void gather_beside_kernel(const uint8_t* __restrict__ src, const int32_t* __restrict__ idx, uint8_t* __restrict__ dst, int n, int row_bytes, int span) {
    const int q = row_bytes / 16;
    for (long long a = (long long) blockIdx.x * span; a < n; a += (long long) gridDim.x * span) {
        const int m = (int) (n - a < span ? n - a : span) * q;
        for (int i = threadIdx.x; i < m; i += blockDim.x) {
            const int t = i / q, w = i - t * q;
            const long long r = idx[a + t];
            reinterpret_cast<uint4*>(dst + (a + t) * row_bytes)[w] = r < 0 ? make_uint4(0u, 0u, 0u, 0u) : reinterpret_cast<const uint4*>(src + r * row_bytes)[w];
        }
    }
}

}  // namespace formhp_kvs

#endif  // FORMHP_KVSTREAM_KERNELS_CUH
