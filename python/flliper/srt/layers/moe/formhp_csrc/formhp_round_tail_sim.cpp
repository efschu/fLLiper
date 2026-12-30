// SPDX-License-Identifier: Apache-2.0
// formhp-pkgb-1027: the decode round tail's CPU build -- the same per-entry bodies (formhp_round_tail_common.h) run phase by
// phase in entry order on host tensors: the CPU reference the tests hold against the eager chains, and the path a CPU mapper
// (tests) takes. The CUDA build differs only in WHO runs an entry (and the block scan instead of the running count).
#include <vector>

#include <stddef.h>

#include "formhp_round_tail_common.h"

extern "C" {

int formhp_rt_abi(void) { return FORMHP_RT_ABI; }

// struct sizes + the offset of the last field of each struct: the Python ctypes mirror is checked against these at load
int formhp_rt_layout(int64_t* out, int n) {
    if (out == nullptr || n < 10) return -1;
    out[0] = (int64_t) sizeof(RtTranslateArgs);
    out[1] = (int64_t) offsetof(RtTranslateArgs, scratch_bytes);
    out[2] = (int64_t) sizeof(RtTailArgs);
    out[3] = (int64_t) offsetof(RtTailArgs, flags);
    out[4] = (int64_t) sizeof(RtCompactArgs);
    out[5] = (int64_t) offsetof(RtCompactArgs, sl_kind);
    out[6] = (int64_t) sizeof(RtAcceptArgs);
    out[7] = (int64_t) offsetof(RtAcceptArgs, mode);
    out[8] = (int64_t) sizeof(RtTailGatherArgs);
    out[9] = (int64_t) offsetof(RtTailGatherArgs, flags);
    return 10;
}

int formhp_rt_build_is_cuda(void) { return 0; }

// the CPU build keeps its phase buffers on the host (std::vector): no device scratch
int64_t formhp_rt_translate_scratch(int64_t n) { return (n < 0 || n > RT_TR_GRID_MAX_N) ? RT_E_TOO_MANY : 0; }

// formhp-rtpartial-1028: the tests' fault hook for the grid path (CPU build only; 0 = off): 1 = fail after Phase B (the CUDA
// build's failure before Phase C: RT_E_LAUNCH, nothing written), 2 = fail after Phase C (the CUDA build's failure of the
// Phase D launch: the free stack popped + map/slot_* written, counters[0] not yet decremented -> RT_E_PARTIAL). One shot.
static int g_grid_fault = 0;

void formhp_rt_sim_grid_fault(int stage) { g_grid_fault = stage; }

// formhp-pkgh-1028: the CUDA grid path's four steps on the host, the same per-entry bodies (Phase B = the sequential
// exclusive scan cub::DeviceScan::ExclusiveSum computes, Phase D = rt_tr_grid_finish with its hole-const substitution)
static int rt_translate_grid(const RtTranslateArgs* a) {
    const int64_t n = a->n;
    std::vector<int32_t> flags((size_t) n), ranks((size_t) n);
    std::vector<uint8_t> valid((size_t) n);
    for (int64_t i = 0; i < n; ++i) {  // Phase A
        bool v = false;
        flags[(size_t) i] = rt_tr_need(*a, i, &v) ? 1 : 0;
        valid[(size_t) i] = v ? 1 : 0;
    }
    int32_t run = 0;
    for (int64_t i = 0; i < n; ++i) {  // Phase B
        ranks[(size_t) i] = run;
        run += flags[(size_t) i];
    }
    const int fault = g_grid_fault;
    g_grid_fault = 0;
    if (fault == 1) return RT_E_LAUNCH;
    const int64_t n_need = (int64_t) ranks[(size_t) (n - 1)] + (int64_t) flags[(size_t) (n - 1)];
    const int64_t count = a->counters[0];
    for (int64_t i = 0; i < n; ++i)  // Phase C
        if (flags[(size_t) i]) rt_tr_alloc(*a, i, (int64_t) ranks[(size_t) i], n_need, count);
    if (fault == 2) return RT_E_PARTIAL;
    const bool any_free_entry = n_need < n;  // Phase D
    if (any_free_entry) rt_tr_hole_consts(*a);
    a->counters[0] = a->counters[0] - n_need;
    for (int64_t i = 0; i < n; ++i) rt_tr_grid_finish(*a, i, valid[(size_t) i] != 0, any_free_entry);
    return RT_OK;
}

int formhp_rt_translate(const RtTranslateArgs* a, void* stream) {
    (void) stream;
    if (a == nullptr || a->n < 0 || a->map_len < 1) return RT_E_ARGS;
    if (a->n == 0) return RT_OK;
    if (a->n > RT_TR_GRID_MAX_N) return RT_E_TOO_MANY;
    if (a->commit_lens != nullptr && a->width < 1) return RT_E_ARGS;
    if (a->n > RT_TR_MAX_N) return rt_translate_grid(a);
    const int64_t n = a->n;
    std::vector<char> valid((size_t) n), need((size_t) n);
    int64_t n_need = 0;
    bool any_free_entry = false;
    for (int64_t i = 0; i < n; ++i) {  // Phase A
        bool v = false;
        need[(size_t) i] = rt_tr_need(*a, i, &v) ? 1 : 0;
        valid[(size_t) i] = v ? 1 : 0;
        n_need += need[(size_t) i];
        any_free_entry |= need[(size_t) i] == 0;
    }
    const int64_t count = a->counters[0];
    for (int64_t i = 0, rank = 0; i < n; ++i)  // Phases B + C
        if (need[(size_t) i]) rt_tr_alloc(*a, i, rank++, n_need, count);
    if (any_free_entry) rt_tr_hole_consts(*a);
    for (int64_t i = 0; i < n; ++i) rt_tr_finish(*a, i, valid[(size_t) i] != 0);  // Phase D
    a->counters[0] = count - n_need;
    return RT_OK;
}

int formhp_rt_tail(const RtTailArgs* a, void* stream) {
    (void) stream;
    if (a == nullptr || a->bs < 0 || a->block < 1) return RT_E_ARGS;
    if ((a->flags & RT_TAIL_TRACK) && a->interval < 1) return RT_E_ARGS;
    for (int64_t r = 0; r < a->bs; ++r) rt_tail_row(*a, r);
    return RT_OK;
}

int formhp_rt_compact(const RtCompactArgs* a, void* stream) {
    (void) stream;
    if (a == nullptr || a->bs < 0 || a->window < 0) return RT_E_ARGS;
    for (int64_t r = 0; r < a->bs; ++r) rt_compact_row(*a, r);
    return RT_OK;
}

// formhp-accepttail-1028: the argmax as a running scan in column order (the CUDA build's block reduction picks the same
// column: rt_am_better is a strict total order), then the accept rows
int formhp_rt_accept(const RtAcceptArgs* a, void* stream) {
    (void) stream;
    const int chk = rt_accept_check(a);
    if (chk != RT_OK) return chk;
    if (a->mode & RT_ACC_ARGMAX) {
        const int64_t rows = a->bs * a->block;
        for (int64_t row = 0; row < rows; ++row) {
            const int64_t base = row * a->ld;
            float bv = rt_logit(a->logits, a->log_kind, base);
            int64_t bi = 0;
            for (int64_t j = 1; j < a->vocab; ++j) {
                const float v = rt_logit(a->logits, a->log_kind, base + j);
                if (rt_am_better(v, j, bv, bi)) {
                    bv = v;
                    bi = j;
                }
            }
            a->target_out[row] = bi;
        }
    }
    for (int64_t r = 0; r < a->bs; ++r) {
        if (a->mode & RT_ACC_ARGMAX)
            rt_accept_row(*a, a->target_out, RT_I64, r);
        else
            rt_accept_row(*a, a->target_in, a->tgt_kind, r);
    }
    return RT_OK;
}

// formhp-tailgather-1028: the same entry bodies, request by request, column by column (the CUDA build differs only in WHO runs
// an entry and in summing the hole count per block)
int formhp_rt_tailgather(const RtTailGatherArgs* a, void* stream) {
    (void) stream;
    const int chk = rt_tailgather_check(a);
    if (chk != RT_OK) return chk;
    if (a->max_len == 0) return RT_OK;
    int64_t holes = 0;
    for (int64_t b = 0; b < a->bs; ++b) {
        if (a->flags & RT_TG_CLEAR)
            for (int64_t c = 0; c < rt_tg_clear_width(*a); ++c) rt_tg_clear_entry(*a, b, c);
        if (a->flags & RT_TG_GATHER)
            for (int64_t c = 0; c < a->max_len; ++c) holes += rt_tg_gather_entry(*a, b, c) ? 1 : 0;
    }
    if (holes) a->counters[1] += holes;
    return RT_OK;
}

}  // extern "C"
