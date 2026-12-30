// SPDX-License-Identifier: Apache-2.0
// formhp-pkgb-1027: the Form B DFLASH decode round's tail as fixed C++/CUDA steps instead of eager torch op chains.
//
// Contract shared by the CUDA build (formhp_round_tail.cu) and the CPU build (formhp_round_tail_sim.cpp); the Python side is
// formhp_round_tail.py (ctypes). Every function here is the per-row / per-entry body of ONE eager op chain of
// dflash_worker_v2.py / dflash_solo_pool.py, in the same integer arithmetic, so both builds are bit-identical to that chain:
//
//   * translate  -- DraftKVSlotMapper._translate_write_sync_free (+ the prefix-valid mask the x_kv writer builds with an
//                   arange): ~40 torch ops -> one launch. Phases A (read / need), B (exclusive rank = the cumsum), C (the
//                   pops + the three index_put_), D (the re-read map[g], the index_fill_ of the epoch), as in the chain.
//                   n <= RT_TR_MAX_N: ONE block (block scan). formhp-pkgh-1028: n > RT_TR_MAX_N (the live x_kv commit sent
//                   9472 entries, 36-42 eager fallbacks per detector run in boot e0772cbe50 1028_020911): a GRID in four
//                   stream-ordered steps -- A (need/valid per entry -> scratch), B (cub::DeviceScan::ExclusiveSum of the
//                   need flags = the chain's cumsum - 1, entry order), C (the pops at rank), D (hole consts + re-read +
//                   epoch + counter). The kernel boundaries are the chain's own op boundaries (every A read before any C
//                   write, every C write before any D read), so the j-th needing entry pops the SAME stack cell.
//   * tail       -- _commit_accept + new_seq_lens + the GDN commit's step math (_update_target_mamba_state_after_verify):
//                   ~20 ops -> one launch.
//   * compact    -- _compute_compact_draft_seq_lens + suffix_start + block_end of the draft prep: ~7 ops -> one launch.
//   * accept     -- formhp-accepttail-1028: the greedy accept of the DFLASH round (dflash_worker_v2.py a_acc + a_mamba):
//                   torch.argmax over the verify logits (or the vocab-parallel argmax's ids) + the Triton accept/bonus kernel
//                   (_dflash_accept_bonus_contig_kernel: accept_len, commit_lens, bonus int32, out_tokens, new_seq_lens) + the
//                   GDN commit's step math, in ONE host call (two stream-ordered launches: argmax rows, accept rows), straight
//                   into the slot of the fused accept flat buffer -- the round then broadcasts that ONE buffer.
//   * tailgather -- formhp-tailgather-1028: the window pool's per-round draft prep (dflash_solo_pool.py
//                   clear_window_tail_for_rows + rebuild_window_rows_sync_free, LEAN and non-lean bodies alike): the
//                   per-request window-tail clear with lookback (_tail_slots + index_fill_ of slot_tail) and the sync-free
//                   row rebuild (target row gather, translate_read_rows: map read, hole count, epoch fill, masked write of
//                   the draft row, optional hole block) -- 42 torch ops (44 with the hole block) -> ONE launch. The two
//                   halves touch disjoint state (clear: slot_tail only; gather: slot_epoch, counters[1], the draft table,
//                   holes_out) and read only what neither writes (target table, map, rows/start/lengths), so every entry is
//                   independent: one grid, no barrier. Row shape after the in-tree #31468 Triton rebuild
//                   (rebuild_compact_draft_req_to_token, sglang, Apache-2.0): one program row per request, no host read.
//
// Shape after Basalt (Basalt @31aacda2, MIT): src/core/verify.cpp:4833 commit_slots_begin / :4551
// capture_commit_batch / :4085 commit -- the commit's per-row control words (n_keep, n_keep - 1, the positions) are derived in
// one place and handed to ONE device launch instead of being rebuilt by the host op by op. The arithmetic is the fork's own.
#pragma once

#include <stdint.h>

#ifdef __CUDACC__
#define RT_HD __host__ __device__ __forceinline__
#else
#define RT_HD inline
#endif

#define FORMHP_RT_ABI 6  // formhp-cxxloop-1029: + epoch_dev (translate / tail-gather read the epoch from a device word); 5: formhp-tailgather-1028: + RtTailGatherArgs / formhp_rt_tailgather (4: formhp-accepttail-1028 RtAcceptArgs; 3: formhp-rtpartial-1028 RT_E_PARTIAL; 2: formhp-pkgh-1028 grid scratch)

// dtype kinds of the integer inputs (the Python side maps torch dtypes onto these)
#define RT_I32 0
#define RT_I64 1

// tail flags
#define RT_TAIL_COMMIT 1  // out_tokens / commit_out from cand, accept_len, bonus (_commit_accept)
#define RT_TAIL_NSL 2     // nsl_out = prefix_lens + commit (new_seq_lens)
#define RT_TAIL_MAMBA 4   // last_correct = commit - 1
#define RT_TAIL_TRACK 8   // steps = the track step (mamba_steps_to_track), needs interval > 0

// accept modes
#define RT_ACC_ARGMAX 1  // the target ids are the argmax of `logits` (written to target_out), else read from target_in
#define RT_ACC_MAMBA 2   // last_correct = commit - 1
#define RT_ACC_TRACK 4   // steps = the track step, needs RT_ACC_MAMBA and interval > 0

// logits dtype kinds (accept)
#define RT_F32 0
#define RT_BF16 1

// translate: the most entries the ONE-block launch takes (RT_TR_THREADS x RT_TR_PER_THREAD); more -> the grid path
// (formhp-pkgh-1028) up to RT_TR_GRID_MAX_N (int32 ranks of the scan); more -> the Python path
#define RT_TR_THREADS 1024
#define RT_TR_PER_THREAD 4
#define RT_TR_MAX_N (RT_TR_THREADS * RT_TR_PER_THREAD)
#define RT_TR_GRID_MAX_N (1LL << 30)
// formhp-dbuild-1028: the accept's row bound (bs * block): the CUDA grid.x maximum, so the argmax launch's (unsigned) grid
// never wraps
#define RT_ACC_MAX_ROWS 2147483647LL
// tailgather flags
#define RT_TG_CLEAR 1   // the window-tail clear half
#define RT_TG_GATHER 2  // the row rebuild half
// tailgather: the grid's y axis is the batch row (CUDA grid.y maximum)
#define RT_TG_MAX_BS 65535LL
#define RT_TG_MAX_COLS (1LL << 30)
// grid path scratch: [need flags int32 n][ranks int32 n][valid uint8 n][cub temp], each part RT_TR_ALIGN-aligned
#define RT_TR_ALIGN 256

// return codes
#define RT_OK 0
#define RT_E_ARGS -1
#define RT_E_TOO_MANY -2
#define RT_E_LAUNCH -3
// formhp-rtpartial-1028: the translate GRID path failed AFTER its Phase C launch was enqueued -- the mapper (map, free stack,
// slot_*, counters[0]) may be partly written; the caller must NOT run its eager chain on top of it (double pops)
#define RT_E_PARTIAL -4

#ifdef __cplusplus
extern "C" {
#endif

typedef struct RtTranslateArgs {
    const int64_t* g;    // [n] global slots (row-major [rows, width] when commit_lens is set)
    const void* commit_lens;  // [rows] (cl_kind) or NULL = every entry valid
    int64_t* d_out;      // [n] draft slots
    int32_t* map;        // [map_len] global -> draft (-1 unmapped)
    const int32_t* free_stack;  // [S] the device free stack
    int64_t* slot_global;  // [S]
    uint8_t* slot_tail;    // [S] (torch.bool)
    int64_t* slot_epoch;   // [S]
    int64_t* counters;     // [2]: [0] free count
    int64_t n;
    int64_t width;      // entries per row (commit_lens set)
    int64_t map_len;    // num_global_slots + 1
    int64_t epoch;      // the mapper's host epoch (index_fill_ value)
    int32_t cl_kind;
    int32_t pad_;
    void* scratch;          // n > RT_TR_MAX_N (CUDA build): formhp_rt_translate_scratch(n) bytes of device memory, else NULL
    int64_t scratch_bytes;
    // formhp-cxxloop-1029: the epoch from a DEVICE word instead of the by-value `epoch` (NULL = `epoch`). A launch captured into the
    // C++ round engine's recorded round reads the epoch the engine stages per round (the mapper's host epoch moves every round).
    const int64_t* epoch_dev;
} RtTranslateArgs;

typedef struct RtTailArgs {
    const void* cand;        // [bs, block] (cand_kind)
    const void* accept_len;  // [bs] (acc_kind)
    const int64_t* bonus;    // [bs]
    const void* prefix_lens; // [bs] (pre_kind) -- NSL
    const void* seq_pre;     // [bs] (sp_kind) -- TRACK: the pre-verify lengths
    const int32_t* commit_in;  // [bs] when !COMMIT
    const void* nsl_in;        // [bs] (nsl_kind) when !NSL
    int64_t* out_tokens;     // [bs, block]
    int32_t* commit_out;     // [bs]
    void* nsl_out;           // [bs] (nsl_kind)
    int64_t* last_correct;   // [bs]
    int64_t* steps;          // [bs]
    int64_t bs;
    int64_t block;
    int64_t interval;        // the track grid (TRACK)
    int32_t cand_kind, acc_kind, pre_kind, sp_kind, nsl_kind, flags;
} RtTailArgs;

typedef struct RtCompactArgs {
    const void* seq_lens;    // [bs] (sl_kind) the committed prefix lengths
    int32_t* draft_lens;     // [bs] int32 (_compute_compact_draft_seq_lens)
    int64_t* suffix_start;   // [bs] int64 (prefix - draft_lens) or NULL
    int32_t* block_end;      // [bs] int32 (draft_lens + block) or NULL
    int64_t bs;
    int64_t window;
    int64_t page;
    int64_t block;
    int32_t sl_kind;
    int32_t pad_;
} RtCompactArgs;

// formhp-accepttail-1028: the greedy accept of one DFLASH round (dtypes = the Triton accept's buffers of the fused flat)
typedef struct RtAcceptArgs {
    const void* logits;       // [rows, ld] (log_kind), inner stride 1 -- ARGMAX
    const void* target_in;    // [rows] (tgt_kind) -- !ARGMAX (the vocab-parallel argmax's ids)
    int64_t* target_out;      // [rows] int64 scratch: the argmax (ARGMAX) = the round's target_predict
    const void* cand;         // [bs, block] (cand_kind)
    const void* prefix_lens;  // [bs] (pre_kind)
    const void* seq_pre;      // [bs] (sp_kind) -- TRACK: the pre-verify lengths
    int32_t* accept_len;      // [bs]
    int32_t* commit_out;      // [bs]
    int32_t* bonus;           // [bs] (the Triton path's int32 bonus buffer)
    int64_t* out_tokens;      // [bs, block]
    int64_t* nsl_out;         // [bs]
    int64_t* last_correct;    // [bs] -- MAMBA
    int64_t* steps;           // [bs] -- TRACK
    int64_t bs;
    int64_t block;
    int64_t vocab;            // ARGMAX: columns [0, vocab) of each logits row
    int64_t ld;               // ARGMAX: the logits row stride (elements), >= vocab
    int64_t interval;         // TRACK: the track grid
    int32_t log_kind, tgt_kind, cand_kind, pre_kind, sp_kind, mode;
} RtAcceptArgs;

// formhp-tailgather-1028: the window pool's per-round draft prep (clear + gather) in one launch
typedef struct RtTailGatherArgs {
    const void* target;       // [target_rows, target_ld] (tgt_kind) the target req_to_token, inner stride 1
    void* draft;              // [draft_rows, draft_ld] (drf_kind) the draft's private req_to_token, inner stride 1
    const void* rows;         // [bs] (row_kind) req_pool_indices
    const void* start;        // [bs] (st_kind) suffix start
    const void* lengths;      // [bs] (len_kind) draft prefix lengths
    const int32_t* map;       // [map_len] global -> draft (-1 unmapped)
    uint8_t* slot_tail;       // [n_slots] (torch.bool) -- CLEAR
    int64_t* slot_epoch;      // [n_slots] -- GATHER
    int64_t* counters;        // [2]: [1] holes read (+=) -- GATHER
    uint8_t* holes_out;       // [bs, max_len] (torch.bool) or NULL -- GATHER
    int64_t bs;
    int64_t max_len;          // the host bound (rebuild width; the clear adds lookback)
    int64_t lookback;         // the window (clear: rows that slid out since the prefill marked them)
    int64_t epoch;            // the mapper's host epoch
    int64_t map_len;          // num_global_slots + 1
    int64_t n_slots;          // the draft slots (slot_tail / slot_epoch length)
    int64_t target_rows, target_cols, target_ld;
    int64_t draft_rows, draft_cols, draft_ld;
    int32_t tgt_kind, drf_kind, row_kind, st_kind, len_kind, flags;
    const int64_t* epoch_dev;  // formhp-cxxloop-1029: see RtTranslateArgs.epoch_dev (NULL = `epoch`)
} RtTailGatherArgs;

#ifdef __cplusplus
}
#endif

RT_HD int64_t rt_ld(const void* p, int32_t kind, int64_t i) {
    return kind == RT_I64 ? ((const int64_t*) p)[i] : (int64_t) ((const int32_t*) p)[i];
}

RT_HD void rt_st(void* p, int32_t kind, int64_t i, int64_t v) {
    if (kind == RT_I64)
        ((int64_t*) p)[i] = v;
    else
        ((int32_t*) p)[i] = (int32_t) v;
}

// torch's // on integers (floor division) and torch.remainder (sign of the divisor), b > 0
RT_HD int64_t rt_floordiv(int64_t a, int64_t b) {
    int64_t q = a / b;
    if ((a % b != 0) && ((a < 0) != (b < 0))) --q;
    return q;
}

RT_HD int64_t rt_floormod(int64_t a, int64_t b) { return a - rt_floordiv(a, b) * b; }

// ---- translate ----------------------------------------------------------------------------------------------------------
// valid = arange(width)[None, :] < commit_lens[:, None] (int32 commit, promoted compare)
RT_HD bool rt_tr_valid(const RtTranslateArgs& a, int64_t i) {
    if (a.commit_lens == nullptr) return true;
    const int64_t row = i / a.width, col = i - row * a.width;
    return col < rt_ld(a.commit_lens, a.cl_kind, row);
}

// Phase A: cur = map[g]; need = (cur < 0) & valid. An out-of-range g (the eager gather asserts) is taken as not valid.
RT_HD bool rt_tr_need(const RtTranslateArgs& a, int64_t i, bool* valid_out) {
    const int64_t g = a.g[i];
    bool valid = rt_tr_valid(a, i);
    if (g < 0 || g >= a.map_len) valid = false;
    *valid_out = valid;
    if (!valid) return false;
    return a.map[g] < 0;
}

// Phase C for a needing entry of exclusive rank `rank` among n needing entries: the j-th takes _free[count - n + j]
// (clamped at 0, as the chain clamps), map[g] := slot, slot_global[slot] := g, slot_tail[slot] := False.
RT_HD void rt_tr_alloc(const RtTranslateArgs& a, int64_t i, int64_t rank, int64_t n, int64_t count) {
    int64_t pos = count - n + rank;
    if (pos < 0) pos = 0;
    const int32_t slot = a.free_stack[pos];
    const int64_t g = a.g[i];
    a.map[g] = slot;
    a.slot_global[(int64_t) slot] = g;
    a.slot_tail[(int64_t) slot] = 0;
}

// The non-needing entries' writes of the chain (index 0 of all three index_put_ / index_fill_): constants the hole slot
// already holds, written exactly when at least one entry does not need a slot.
RT_HD void rt_tr_hole_consts(const RtTranslateArgs& a) {
    a.map[0] = 0;
    a.slot_global[0] = -1;
    a.slot_tail[0] = 0;
}

// Phase D: the chain's re-read map[g] (after its writes) -> d; _slot_epoch[d] := epoch.
RT_HD void rt_tr_finish(const RtTranslateArgs& a, int64_t i, bool valid) {
    int64_t d = 0;
    if (valid) {
        const int32_t cur = a.map[a.g[i]];
        d = cur >= 0 ? (int64_t) cur : 0;
    }
    a.d_out[i] = d;
    a.slot_epoch[d] = a.epoch_dev != nullptr ? *a.epoch_dev : a.epoch;
}

// ---- translate, grid path (formhp-pkgh-1028) ----------------------------------------------------------------------------
RT_HD int64_t rt_tr_align(int64_t b) { return (b + RT_TR_ALIGN - 1) / RT_TR_ALIGN * RT_TR_ALIGN; }

// the scratch parts' byte offsets for n entries: flags, ranks, valid, cub temp
RT_HD void rt_tr_scratch_layout(int64_t n, int64_t* o_flags, int64_t* o_ranks, int64_t* o_valid, int64_t* o_temp) {
    *o_flags = 0;
    *o_ranks = rt_tr_align(n * 4);
    *o_valid = *o_ranks + rt_tr_align(n * 4);
    *o_temp = *o_valid + rt_tr_align(n);
}

// Phase D of the grid: the hole consts are written by ONE thread in the same step, so an entry of global 0 does not read
// map[0] (a race with that write) but the value the hole consts leave there (0) -- exactly what the one-block kernel and the
// chain read after their writes. Every other global is untouched by the hole consts.
RT_HD void rt_tr_grid_finish(const RtTranslateArgs& a, int64_t i, bool valid, bool any_free_entry) {
    int64_t d = 0;
    if (valid) {
        const int64_t g = a.g[i];
        const int32_t cur = (g == 0 && any_free_entry) ? 0 : a.map[g];
        d = cur >= 0 ? (int64_t) cur : 0;
    }
    a.d_out[i] = d;
    a.slot_epoch[d] = a.epoch_dev != nullptr ? *a.epoch_dev : a.epoch;
}

// ---- tail -----------------------------------------------------------------------------------------------------------------
// the GDN commit's track step (_update_target_mamba_state_after_verify):
// to_track = pre // I != post // I; tp = post // I * I; ith = clamp(tp - pre - 1, min=0); can = to_track & (ith < commit);
// steps = can ? ith : -1
RT_HD int64_t rt_track_step(int64_t pre, int64_t post, int64_t commit, int64_t I) {
    const bool to_track = rt_floordiv(pre, I) != rt_floordiv(post, I);
    const int64_t tp = rt_floordiv(post, I) * I;
    int64_t ith = tp - pre - 1;
    if (ith < 0) ith = 0;
    return (to_track && ith < commit) ? ith : -1;
}

RT_HD void rt_tail_row(const RtTailArgs& a, int64_t r) {
    int64_t commit;
    if (a.flags & RT_TAIL_COMMIT) {
        // _commit_accept: out[:, :-1] = cand[:, 1:]; out[:, -1] = 0; out[r, accept_len[r]] = bonus[r]
        const int64_t B = a.block;
        int64_t* out = a.out_tokens + r * B;
        for (int64_t j = 0; j + 1 < B; ++j) out[j] = rt_ld(a.cand, a.cand_kind, r * B + j + 1);
        out[B - 1] = 0;
        const int64_t acc = rt_ld(a.accept_len, a.acc_kind, r);
        if (acc >= 0 && acc < B) out[acc] = a.bonus[r];
        // accept_len.to(int32) + 1 (int32 arithmetic)
        commit = (int64_t) (int32_t) ((uint32_t) (int32_t) acc + 1u);
        a.commit_out[r] = (int32_t) commit;
    } else {
        commit = (int64_t) a.commit_in[r];
    }
    int64_t post;
    if (a.flags & RT_TAIL_NSL) {
        // prefix_lens + commit_lens.to(prefix_lens.dtype)
        const int64_t p = rt_ld(a.prefix_lens, a.pre_kind, r);
        if (a.pre_kind == RT_I64)
            post = (int64_t) ((uint64_t) p + (uint64_t) commit);
        else
            post = (int64_t) (int32_t) ((uint32_t) p + (uint32_t) commit);
        rt_st(a.nsl_out, a.nsl_kind, r, post);
    } else if (a.nsl_in != nullptr) {
        post = rt_ld(a.nsl_in, a.nsl_kind, r);
    } else {
        post = 0;
    }
    if (a.flags & RT_TAIL_MAMBA) a.last_correct[r] = commit - 1;
    if (a.flags & RT_TAIL_TRACK) a.steps[r] = rt_track_step(rt_ld(a.seq_pre, a.sp_kind, r), post, commit, a.interval);
}

// ---- compact --------------------------------------------------------------------------------------------------------------
RT_HD void rt_compact_row(const RtCompactArgs& a, int64_t r) {
    const int64_t s64 = rt_ld(a.seq_lens, a.sl_kind, r);
    // seq_lens.to(int32) then clamp(max=window)
    int64_t vis = (int64_t) (int32_t) s64;
    if (vis > a.window) vis = a.window;
    int64_t dl;
    if (a.page <= 1) {
        dl = vis;
    } else {
        const int64_t start = s64 - vis;
        const int64_t aligned = start - rt_floormod(start, a.page);
        dl = (int64_t) (int32_t) (s64 - aligned);
    }
    a.draft_lens[r] = (int32_t) dl;
    if (a.suffix_start != nullptr) a.suffix_start[r] = s64 - dl;  // prefix.to(int64) - draft.to(int64)
    if (a.block_end != nullptr) a.block_end[r] = (int32_t) ((uint32_t) (int32_t) dl + (uint32_t) a.block);
}

// ---- accept (formhp-accepttail-1028) ---------------------------------------------------------------------------------------
// one logit as float: fp32 as is, bf16 widened (exact) -- torch's CUDA argmax compares bf16 in float as well
RT_HD float rt_logit(const void* p, int32_t kind, int64_t i) {
    if (kind == RT_BF16) {
        const uint32_t bits = ((uint32_t) ((const uint16_t*) p)[i]) << 16;
#ifdef __CUDA_ARCH__
        return __uint_as_float(bits);
#else
        float f;
        __builtin_memcpy(&f, &bits, 4);
        return f;
#endif
    }
    return ((const float*) p)[i];
}

// torch.argmax's comparator (ATen SharedReduceOps GreaterOrNan): NaN is the largest value, equal values -> the lower index.
// A strict total order on (value, index), so the winner (the FIRST maximal index, NaN first) does not depend on the
// reduction order -- the block reduction of the CUDA build and the running scan of the CPU build pick the same column.
RT_HD bool rt_am_better(float a, int64_t ia, float b, int64_t ib) {
    if (a != a) return (b != b) ? ia < ib : true;
    return (a == b) ? ia < ib : a > b;
}

// one row of _dflash_accept_bonus_contig_kernel (+ the GDN step math), the target ids row-major [bs, block] (tkind)
RT_HD void rt_accept_row(const RtAcceptArgs& a, const void* tgt, int32_t tkind, int64_t r) {
    const int64_t B = a.block;
    const int64_t c0 = r * B;
    // accept while candidates[:, 1:] == target[:, :-1] consecutively (int32 count)
    int32_t acc = 0;
    bool live = true;
    for (int64_t col = 0; col + 1 < B; ++col) {
        const bool m = rt_ld(a.cand, a.cand_kind, c0 + col + 1) == rt_ld(tgt, tkind, c0 + col);
        if (live && m) ++acc;
        live = live && m;
    }
    const int32_t commit = acc + 1;
    const int64_t bonus_id = rt_ld(tgt, tkind, c0 + acc);
    // tl.load(prefix_lens) + commit_len: the prefix dtype's arithmetic (int32 wraps), stored into the int64 buffer
    const int64_t p = rt_ld(a.prefix_lens, a.pre_kind, r);
    const int64_t nsl = a.pre_kind == RT_I64 ? (int64_t) ((uint64_t) p + (uint64_t) (int64_t) commit)
                                             : (int64_t) (int32_t) ((uint32_t) p + (uint32_t) commit);
    a.accept_len[r] = acc;
    a.commit_out[r] = commit;
    a.bonus[r] = (int32_t) bonus_id;  // the int32 buffer's store (truncation)
    a.nsl_out[r] = nsl;
    int64_t* out = a.out_tokens + c0;
    for (int64_t j = 0; j < B; ++j) out[j] = (j + 1 < B) ? rt_ld(a.cand, a.cand_kind, c0 + j + 1) : 0;
    out[acc] = bonus_id;  // the int64 bonus (not the truncated store)
    if (a.mode & RT_ACC_MAMBA) {
        a.last_correct[r] = (int64_t) commit - 1;  // commit_lens.to(int64) - 1
        if (a.mode & RT_ACC_TRACK) a.steps[r] = rt_track_step(rt_ld(a.seq_pre, a.sp_kind, r), nsl, (int64_t) commit, a.interval);
    }
}

// the argument check both builds run before anything is written (0 = take it)
RT_HD int rt_accept_check(const RtAcceptArgs* a) {
    if (a == nullptr || a->bs < 0 || a->block < 1 || a->cand == nullptr || a->prefix_lens == nullptr) return RT_E_ARGS;
    if (a->accept_len == nullptr || a->commit_out == nullptr || a->bonus == nullptr || a->out_tokens == nullptr ||
        a->nsl_out == nullptr)
        return RT_E_ARGS;
    if (a->mode & RT_ACC_ARGMAX) {
        if (a->logits == nullptr || a->target_out == nullptr || a->vocab < 1 || a->ld < a->vocab) return RT_E_ARGS;
        if (a->log_kind != RT_F32 && a->log_kind != RT_BF16) return RT_E_ARGS;
    } else if (a->target_in == nullptr) {
        return RT_E_ARGS;
    }
    if ((a->mode & RT_ACC_MAMBA) && a->last_correct == nullptr) return RT_E_ARGS;
    if (a->mode & RT_ACC_TRACK) {
        if (!(a->mode & RT_ACC_MAMBA) || a->interval < 1 || a->steps == nullptr || a->seq_pre == nullptr) return RT_E_ARGS;
    }
    if (a->bs > (1LL << 24) || a->block > (1LL << 16)) return RT_E_TOO_MANY;
    // formhp-dbuild-1028 (review r_qh2c R-1): the ARGMAX launch takes one block per row, grid.x = bs * block cast to
    // unsigned -- the two per-axis caps above still allow 2^40 rows, which the cast would wrap and silently skip rows.
    // Bound the product by the grid.x maximum (2^31 - 1 < UINT32_MAX) for every mode: one rule, both builds.
    if (a->bs * a->block > RT_ACC_MAX_ROWS) return RT_E_TOO_MANY;
    return RT_OK;
}

// ---- tailgather (formhp-tailgather-1028) -----------------------------------------------------------------------------------
// torch's advanced-index rule for one index into an axis of n: negative wraps once, anything else outside [0, n) is the
// eager chain's device assert -- here -1 ("not readable"), which every caller below turns into the hole (never a stray read).
RT_HD int64_t rt_wrap(int64_t i, int64_t n) {
    if (i < 0) i += n;
    return (i >= 0 && i < n) ? i : -1;
}

// target[rows[b], pos] (int64), or -1 when the eager gather would assert (row or column outside the table)
RT_HD int64_t rt_tg_target(const RtTailGatherArgs& a, int64_t b, int64_t pos, bool* ok) {
    const int64_t r = rt_wrap(rt_ld(a.rows, a.row_kind, b), a.target_rows);
    const int64_t c = rt_wrap(pos, a.target_cols);
    *ok = r >= 0 && c >= 0;
    return *ok ? rt_ld(a.target, a.tgt_kind, r * a.target_ld + c) : 0;
}

// the clear half's width: max_len (+ lookback when lookback > 0), as clear_window_tail_for_rows pads it
RT_HD int64_t rt_tg_clear_width(const RtTailGatherArgs& a) { return a.lookback > 0 ? a.max_len + a.lookback : a.max_len; }

// clear_window_tail_for_rows, entry (b, c): lo = max(start - lookback, 0), len = lengths + (start - lo) (lookback > 0),
// mask = c < len, g = mask ? target[row, lo + c] : 0; _tail_slots: ok = 0 <= g <= map_len - 1, d = ok && map[g] > 0 ? map[g]
// : 0; index_fill_(slot_tail, d, False). Every entry stores False at slot_tail[d] (d = 0 for padding / unmapped / out of
// range: the hole slot, as the eager index_fill_ writes it) -- one value, so the order of the stores does not matter.
RT_HD void rt_tg_clear_entry(const RtTailGatherArgs& a, int64_t b, int64_t c) {
    int64_t s = rt_ld(a.start, a.st_kind, b);
    int64_t len = rt_ld(a.lengths, a.len_kind, b);
    if (a.lookback > 0) {
        int64_t lo = s - a.lookback;
        if (lo < 0) lo = 0;
        len = len + (s - lo);
        s = lo;
    }
    int64_t d = 0;
    if (c < len) {
        bool rd;
#ifdef RT_TG_MUTANT_WRONG_ROW
        // MUTANT (tests only, danger direction "wrong row cleared"): the clear reads the NEXT request's target row
        const int64_t g = rt_tg_target(a, (b + 1) % a.bs, s + c, &rd);
#else
        const int64_t g = rt_tg_target(a, b, s + c, &rd);
#endif
        if (rd && g >= 0 && g <= a.map_len - 1) {
            const int64_t v = (int64_t) a.map[g];
            d = v > 0 ? v : 0;
        }
    }
    if (d < a.n_slots) a.slot_tail[d] = 0;
}

// rebuild_window_rows_sync_free, entry (b, c), c < max_len: mask = c < lengths[b]; g = target[row, start + c]; v = map[g]
// (torch wrap for a negative g); hole = mask && v < 0 (counted); d = mask && v >= 0 ? v : 0; slot_epoch[d] = epoch (every
// entry, the index_fill_ over the whole padded block); draft[row, c] = d where mask (the masked write keeps the rest);
// holes_out[b, c] = mask && d == 0. Returns whether this entry is a counted hole. An entry the eager chain would assert on
// (row / column / g outside its table) reads as a counted hole.
RT_HD bool rt_tg_gather_entry(const RtTailGatherArgs& a, int64_t b, int64_t c) {
    const bool mask = c < rt_ld(a.lengths, a.len_kind, b);
    int64_t d = 0;
    bool hole = false;
    if (mask) {
        bool rd;
        const int64_t g = rt_tg_target(a, b, rt_ld(a.start, a.st_kind, b) + c, &rd);
        const int64_t gi = rd ? rt_wrap(g, a.map_len) : -1;
        const int64_t v = gi >= 0 ? (int64_t) a.map[gi] : -1;
        hole = v < 0;
        d = hole ? 0 : v;
    }
    if (d < a.n_slots) a.slot_epoch[d] = a.epoch_dev != nullptr ? *a.epoch_dev : a.epoch;
    if (mask) {
        const int64_t r = rt_wrap(rt_ld(a.rows, a.row_kind, b), a.draft_rows);
        if (r >= 0) {
            const int64_t at = r * a.draft_ld + c;
#ifdef RT_TG_MUTANT_STALE_SLOT
            // MUTANT (tests only, danger direction "gather reads a stale slot"): a draft cell that already holds a slot keeps it
            if (rt_ld(a.draft, a.drf_kind, at) == 0)
#endif
            rt_st(a.draft, a.drf_kind, at, (int64_t) (int32_t) d);
        }
    }
    if (a.holes_out != nullptr) a.holes_out[b * a.max_len + c] = (mask && d == 0) ? 1 : 0;
    return hole;
}

// the argument check both builds run before anything is written (0 = take it)
RT_HD int rt_tailgather_check(const RtTailGatherArgs* a) {
    if (a == nullptr || a->bs < 0 || a->max_len < 0 || a->lookback < 0) return RT_E_ARGS;
    if (a->target == nullptr || a->rows == nullptr || a->start == nullptr || a->lengths == nullptr || a->map == nullptr)
        return RT_E_ARGS;
    if ((a->flags & RT_TG_CLEAR) && a->slot_tail == nullptr) return RT_E_ARGS;
    if ((a->flags & RT_TG_GATHER) && (a->draft == nullptr || a->slot_epoch == nullptr || a->counters == nullptr))
        return RT_E_ARGS;
    if (a->map_len < 1 || a->n_slots < 1 || a->target_rows < 1 || a->target_cols < 1 || a->target_ld < a->target_cols)
        return RT_E_ARGS;
    if ((a->flags & RT_TG_GATHER) && (a->draft_rows < 1 || a->draft_cols < a->max_len || a->draft_ld < a->draft_cols))
        return RT_E_ARGS;
    if (a->bs > RT_TG_MAX_BS || a->max_len + a->lookback > RT_TG_MAX_COLS) return RT_E_TOO_MANY;
    return RT_OK;
}
