# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1219 (s4): the DSA indexer's scores of a token-exact index, as one kernel over the K/V pool's page table.

``score[t, n] = sum_h w[t, h] * relu(q[t, h] . key[slot(n)])`` for the T query rows of ONE request against the keys of its positions
``n < n_ctx`` (``slot(n)`` = the request's page-table row, the runtime's ``req_to_token``; ``key`` = the pool's index buffer, one key a
slot). Mistral Large 5's indexer picks the top-k positions of these scores for every token.

Why a kernel (measured 19.12., karte/nc_sel_1219.log, the torch chain -- gather the keys, widen to float32, two einsums -- on the 5090):
0.27 ms a token and layer at 100k keys, linear in the keys: ~22 ms a token over 8 layers at 1M. The chain moves the keys three times
(gather, float32 copy, product) and its [T, H, N] float32 intermediate is 16 B a key and row; here every program loads a tile of keys
once (bf16, through the page table) and writes 4 B a key and row.

Why not an existing one (read 19.12.): the QSA scoring kernels (``srt/layers/attention/qsa/mqa.py``) sum ``relu(q_h . k)`` WITHOUT head
weights (``torch_qsa_mqa_decode``) -- a negative weight cannot be folded into q; the DSA path's ``fp8_paged_mqa_logits`` is DeepGEMM,
off on sm_120 and below sm_90 (``srt/layers/deep_gemm_wrapper/configurer.py``). The top-k after it IS the existing kernel
(``kernels/ops/elementwise/fast_topk``, 2048 a row, a length a row).

Arithmetic: bf16 x bf16 products accumulated in float32 (``tl.dot``), the ReLU and the weighted head sum in float32 -- the torch
chain's values up to the order of the float32 sums.

ONE kernel for every length (nemochonk-1219 p9): the row stride of ``out`` is the run-time ``n_ctx`` and ``n_ctx`` is not
specialised (``do_not_specialize``: Triton would otherwise build one variant for n_ctx == 1 and one for n_ctx % 16 == 0). Until p9
the stride was a ``tl.constexpr`` (``OUT_STRIDE=int(n_ctx)``): an eager prefill scores the sequence length, so EVERY new length was
a new kernel, built on the scheduler thread inside the pass (device 20.12.: the first prefill of a prompt length 532.7 against
65.7 ms; the on-disk cache is the container's, so every boot built them again). The variants left are (dtype, H, D, MASK, FP8).

nemochonk-1220 (k36): FP8 KEYS -- the pool's index rows as Basalt keeps them (``include/basalt/models/mistral5/kernels.hpp``
kIdxRowBytes, MIT): ``D`` e4m3 codes + an fp32 power-of-two scale, ``D + 4`` bytes a key (``mem_cache.sparse_mqa_kv_pool
.quant_index_rows``). The program loads the codes (half the bytes of the bf16 key), decodes them by bit arithmetic
(``qsa.sparse_attn._fp8_e4m3_bytes_to_f32_bits``: every architecture, the 3080's sm_86 has no fp8 type in Triton) into the
query dtype -- exact, an e4m3 value is a bf16 value -- and multiplies each key's product by its scale: a power of two, so
``scale x (q . codes)`` is ``q . (codes x scale)`` up to the float32 sums' order, the scores of the dequantised key. The
queries stay bf16 (Basalt rounds them to e4m3 as well, ``idx_prepare_stage``: not taken over -- a precision step nobody asked for).
"""
import torch
import triton
import triton.language as tl

from flliper.srt.layers.attention.qsa.sparse_attn import _fp8_e4m3_bytes_to_f32_bits

__all__ = ["dsa_index_scores", "FP8_SCALE_BYTES", "persistent_programs", "rows_kernel_on", "rows_selftest"]

#: bytes of a key's fp32 scale behind its codes (Basalt kIdxRowBytes = kIdxDim + 4)
FP8_SCALE_BYTES = 4

_BN = 64          # keys a program
_HP = 16          # head columns of the tile product (tl.dot wants >= 16; the surplus heads are zero)


@triton.jit
def _page_row(page, prow, pb, pstride, PROW: tl.constexpr):
    """The request's page-table row: ``page`` itself, or (PROW, the table form) the row ``prow[pb]`` of the table ``page`` (row stride
    ``pstride``) -- read from the device, no copy of the row (Basalt's decode reads its page table the same way)."""
    if PROW:
        return page + tl.load(prow + pb).to(tl.int64) * pstride
    else:
        return page


@triton.jit(do_not_specialize=["n_ctx", "pb", "pstride"])
def _dsa_score_kernel(q, w, keys, kscale, page, prow, pb, pstride, out, pos, n_ctx,
                      H: tl.constexpr, HP: tl.constexpr, D: tl.constexpr, BN: tl.constexpr,
                      MASK: tl.constexpr, FP8: tl.constexpr, ROW: tl.constexpr, PROW: tl.constexpr):
    i_n, i_t = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    offs_n = i_n * BN + tl.arange(0, BN).to(tl.int64)
    m_n = offs_n < n_ctx
    if MASK:
        # a tile wholly behind the row's position: nothing to load, nothing to multiply -- a captured pass scores the page table's
        # whole width (the context length) whatever the sequence holds, so its cost follows the sequence, not the width
        if i_n * BN > tl.load(pos + i_t).to(tl.int64):
            tl.store(out + i_t * n_ctx + offs_n, tl.full([BN], float("-inf"), tl.float32), mask=m_n)
            return
        # (behind the row's position the page table names slots of an earlier request: their keys may have no memory at the moment, FORMHP-KEYS-REST -- key 0 instead, -inf below)
        m_s = m_n & (offs_n <= tl.load(pos + i_t).to(tl.int64))
    else:
        m_s = m_n
    slot = tl.load(_page_row(page, prow, pb, pstride, PROW) + offs_n, mask=m_s, other=0).to(tl.int64)
    offs_d = tl.arange(0, D).to(tl.int64)
    offs_h = tl.arange(0, HP).to(tl.int64)
    m_h = offs_h < H
    qt = tl.load(q + (i_t * H + offs_h[None, :]) * D + offs_d[:, None], mask=m_h[None, :], other=0.0)     # [D, HP]
    if FP8:
        # k36: a key = ROW bytes (D e4m3 codes, then its fp32 scale at byte D; ``kscale`` = the same bytes as float32)
        kc = tl.load(keys + slot[:, None] * ROW + offs_d[None, :], mask=m_n[:, None], other=0)            # [BN, D] codes
        k = _fp8_e4m3_bytes_to_f32_bits(kc).to(qt.dtype)                                                 # exact
        ks = tl.load(kscale + slot * (ROW // 4) + D // 4, mask=m_n, other=0.0)                            # [BN] fp32
        s = tl.dot(k, qt, out_dtype=tl.float32) * ks[:, None]                                             # [BN, HP]
    else:
        k = tl.load(keys + slot[:, None] * D + offs_d[None, :], mask=m_n[:, None], other=0.0)             # [BN, D]
        s = tl.dot(k, qt, out_dtype=tl.float32)                                                           # [BN, HP]
    wv = tl.load(w + i_t * H + offs_h, mask=m_h, other=0.0)
    sc = tl.sum(tl.maximum(s, 0.0) * wv[None, :], axis=1)
    if MASK:                                                 # what lies behind the row's position never wins a top-k
        sc = tl.where(offs_n > tl.load(pos + i_t).to(tl.int64), float("-inf"), sc)
    tl.store(out + i_t * n_ctx + offs_n, sc, mask=m_n)


#: v100 mixer: programs a
#: row of the persistent launch = ceil(SCORE_BLOCKS_PER_SM x SMs / rows), at most the width's tiles. A captured pass scores the page table's
#: whole width (2M positions): the one-program-a-tile launch started 16385 x rows programs a request and layer and filled every tile behind
#: the row with -inf (profile 21.12.: 31 us a call, 64 calls a round at 8 seats = 2.0 ms) -- the persistent one starts the card's
#: worth, each program walks the tiles of its row up to the row's position, read from the device (graph-fixed shape, real length).
SCORE_BLOCKS_PER_SM = 4
_SMS: dict = {}


def _sms(device) -> int:
    key = str(device)
    if key not in _SMS:
        try:
            _SMS[key] = int(torch.cuda.get_device_properties(device).multi_processor_count) if torch.device(device).type == "cuda" else 1
        except Exception:  # noqa: BLE001 -- no properties: one program a row
            _SMS[key] = 1
    return _SMS[key]


def persistent_programs(rows: int, n_ctx: int, sms: int) -> int:
    """Programs a row of the persistent launch: the card's ``SCORE_BLOCKS_PER_SM x sms`` over ``rows``, at most the width's tiles, at least 1."""
    tiles = max(1, (int(n_ctx) + _BN - 1) // _BN)
    want = (SCORE_BLOCKS_PER_SM * max(1, int(sms)) + max(1, int(rows)) - 1) // max(1, int(rows))
    return max(1, min(tiles, want))


@triton.jit(do_not_specialize=["n_ctx", "progs", "pb", "pstride"])
def _dsa_score_persistent_kernel(q, w, keys, kscale, page, prow, pb, pstride, out, pos, n_ctx, progs,
                                 H: tl.constexpr, HP: tl.constexpr, D: tl.constexpr, BN: tl.constexpr, FP8: tl.constexpr,
                                 ROW: tl.constexpr, PROW: tl.constexpr):
    """``_dsa_score_kernel`` (MASK) with ``progs`` programs a row walking the row's tiles ``i_n = pid, pid + progs, ...`` up to the row's
    causal length ``min(pos + 1, n_ctx)`` (read from the device). Nothing is written behind that length: the reader (the SDSA top-k,
    ``kernels.ops.elementwise.sdsa_topk``: positions 0 .. pos of a row) never looks there."""
    i_p, i_t = tl.program_id(0), tl.program_id(1).to(tl.int64)
    p_t = tl.load(pos + i_t).to(tl.int64)
    n_row = tl.minimum(p_t + 1, n_ctx)
    tiles = (n_row + BN - 1) // BN
    offs_d = tl.arange(0, D).to(tl.int64)
    offs_h = tl.arange(0, HP).to(tl.int64)
    m_h = offs_h < H
    qt = tl.load(q + (i_t * H + offs_h[None, :]) * D + offs_d[:, None], mask=m_h[None, :], other=0.0)     # [D, HP]
    wv = tl.load(w + i_t * H + offs_h, mask=m_h, other=0.0)
    page_row = _page_row(page, prow, pb, pstride, PROW)
    for i_n in range(i_p, tiles, progs):
        offs_n = i_n * BN + tl.arange(0, BN).to(tl.int64)
        m_n = offs_n < n_ctx
        slot = tl.load(page_row + offs_n, mask=offs_n < n_row, other=0).to(tl.int64)      # (never a slot behind the row's position: _dsa_score_kernel)
        if FP8:
            kc = tl.load(keys + slot[:, None] * ROW + offs_d[None, :], mask=m_n[:, None], other=0)
            k = _fp8_e4m3_bytes_to_f32_bits(kc).to(qt.dtype)
            ks = tl.load(kscale + slot * (ROW // 4) + D // 4, mask=m_n, other=0.0)
            s = tl.dot(k, qt, out_dtype=tl.float32) * ks[:, None]
        else:
            k = tl.load(keys + slot[:, None] * D + offs_d[None, :], mask=m_n[:, None], other=0.0)
            s = tl.dot(k, qt, out_dtype=tl.float32)
        sc = tl.sum(tl.maximum(s, 0.0) * wv[None, :], axis=1)
        sc = tl.where(offs_n > p_t, float("-inf"), sc)
        tl.store(out + i_t * n_ctx + offs_n, sc, mask=m_n)


# ---------------------------------------------------------------------------------------------------------------------------------------
# nemochonk-1222 (v100).
#
# What a decode round pays for its context (c11 + c12, one request, FORMHP-GRAPHCLOCK dense_ms): 3.70 ms at 1.6k tokens, 4.36 at 161k, 4.96 at 372k, 5.36 at
# 531k. The persistent launch above gives every ROW programs of its own: a request's four verify rows read all its keys four times (4 x 132 B a key and layer:
# 85 MB a layer at 161k), and three quarters of each MMA are the padding of its 16 columns.
#
# Basalt v0.10.0 (MIT, Copyright (c) 2026 Jesus Gulfo), src/models/mistral5/kernels/sdsa.cu:280-351 idx_scores_decode_stage: a block = kDecScoreRows 4 rows x
# kDecScoreKeys 64 keys, ONE key tile for the four rows, whose 4 x 4 heads are the MMA's 16. Taken over: that tile. Kept from the kernel above: the page table
# read in place, the walk up to the row's position read from the device (a recording's shape is fixed, a sequence's length is not), and the queries in bf16
# against the decoded keys -- the arithmetic of today's decode, so the values move by nothing but the order of the float32 sums (PTX ISA, mma: "The accumulation
# order, rounding and handling of subnormal inputs are unspecified"). Not taken over: Basalt's e4m3 queries (they save MMA time, and the reads are what costs here).
# ---------------------------------------------------------------------------------------------------------------------------------------
ROWS_ENV = "FLLIPER_ML5_INDEX_ROWS"
#: on since the card has shown it: the empty 5090, 23.12., us a layer for a request's four rows, today's launch -> this one: 5.3 -> 3.7 at 1.6k tokens, 49.4 -> 17.2
#: at 161k, 118.0 -> 35.4 at 372k, 167.6 -> 51.4 at 531k (a round of eight layers: 0.26 ms at 161k, 0.93 ms at 531k); every score the same, 108 cases of the self-test
ROWS_DEFAULT = "1"
#: why the new kernel is not used although the switch is on (the boot self-test's word)
_ROWS_OFF: list = [None]
#: ... and the same for the persistent launch itself (a self-test that fails turns its way off and names it, it does not stop the boot): a
#: ``causal_only`` pass then takes the tile launch, which fills what lies behind a row with -inf (its reader takes nothing from there)
_PERSIST_OFF: list = [None]


def persistent_off_why() -> "str | None":
    return _PERSIST_OFF[0]


def rows_a_tile(heads: int) -> int:
    """Rows of one request that share a key tile: the four of a verify pass (Basalt's kDecScoreRows) where their heads fill 16 or 32 columns of the product -- 4 heads (the 95B) or 8 (the 422B: two rows a tile
    would read every key twice) --, else what fits 16; 1 = nothing to share."""
    h = int(heads)
    if h * 4 in (_HP, 2 * _HP):
        return 4
    return _HP // h if h > 0 and _HP % h == 0 else 1


def rows_kernel_on() -> bool:
    """``FLLIPER_ML5_INDEX_ROWS`` = 1: a request's rows share one key tile in the persistent launch. Read when a pass is recorded: a recording keeps its kernel.
    Off with the persistent launch too: like that one it writes nothing behind a row, and the reader's check for exactly this is the persistent self-test's."""
    import os

    return _ROWS_OFF[0] is None and _PERSIST_OFF[0] is None and str(os.environ.get(ROWS_ENV, ROWS_DEFAULT) or ROWS_DEFAULT).strip() == "1"


@triton.jit(do_not_specialize=["n_ctx", "t_n", "progs", "pb", "pstride"])
def _dsa_score_rows_kernel(q, w, keys, kscale, page, prow, pb, pstride, out, pos, n_ctx, t_n, progs,
                           H: tl.constexpr, BR: tl.constexpr, D: tl.constexpr, BN: tl.constexpr, FP8: tl.constexpr, ROW: tl.constexpr, PROW: tl.constexpr):
    """:func:`_dsa_score_persistent_kernel` for BR rows of ONE request a program: the rows' BR x H heads are the product's columns, the key tile is read once for
    all of them. Programs ``pid, pid + progs, ...`` walk the block's tiles up to its deepest row; nothing is written behind that row's length."""
    i_p, i_b = tl.program_id(0), tl.program_id(1).to(tl.int64)
    rows = i_b * BR + tl.arange(0, BR).to(tl.int64)
    m_r = rows < t_n
    p = tl.load(pos + rows, mask=m_r, other=-1).to(tl.int64)
    n_blk = tl.minimum(tl.max(p, axis=0) + 1, n_ctx)
    tiles = (n_blk + BN - 1) // BN
    offs_d = tl.arange(0, D).to(tl.int64)
    offs_c = i_b * BR * H + tl.arange(0, BR * H).to(tl.int64)                                              # the columns: (row, head) in order
    m_c = offs_c < t_n * H
    qt = tl.load(q + offs_c[None, :] * D + offs_d[:, None], mask=m_c[None, :], other=0.0)                  # [D, BR x H]
    wv = tl.load(w + offs_c, mask=m_c, other=0.0)
    page_row = _page_row(page, prow, pb, pstride, PROW)
    for i_n in range(i_p, tiles, progs):
        offs_n = i_n * BN + tl.arange(0, BN).to(tl.int64)
        m_n = offs_n < n_ctx
        slot = tl.load(page_row + offs_n, mask=offs_n < n_blk, other=0).to(tl.int64)      # (never a slot behind the deepest row's position)
        if FP8:
            kc = tl.load(keys + slot[:, None] * ROW + offs_d[None, :], mask=m_n[:, None], other=0)
            k = _fp8_e4m3_bytes_to_f32_bits(kc).to(qt.dtype)
            ks = tl.load(kscale + slot * (ROW // 4) + D // 4, mask=m_n, other=0.0)
            s = tl.dot(k, qt, out_dtype=tl.float32) * ks[:, None]                                            # [BN, BR x H]
        else:
            k = tl.load(keys + slot[:, None] * D + offs_d[None, :], mask=m_n[:, None], other=0.0)
            s = tl.dot(k, qt, out_dtype=tl.float32)
        s = tl.maximum(s, 0.0) * wv[None, :]
        sc = tl.trans(tl.sum(tl.reshape(s, [BN, BR, H]), axis=2))                                            # [BR, BN]
        sc = tl.where(offs_n[None, :] > p[:, None], float("-inf"), sc)
        tl.store(out + rows[:, None] * n_ctx + offs_n[None, :], sc, mask=m_r[:, None] & m_n[None, :])


#: nemochonk-1222 (v100 d1):
#: MiB of the prefill indexer's ONE persistent score buffer on the host card. Every eager staged prefill step writes its
#: float32 [step rows, ctx] scores into it, so a step takes ``buffer // (4 ctx)`` rows instead of 128 (59k deep: 1137 rows, 7 steps for a
#: 7090-row pass instead of 56). The planner books it as a named host item (formhp_construct.ML5_INDEX_SCORE_ITEM, phase load); the
#: model allocates it in the boot's selftest block. FLLIPER_ML5_INDEX_SCORE_MIB=0: no buffer, so the steps allocate their scores as before
#: (128 rows, at most the model's INDEX_SCORE_BYTES).
INDEX_SCORE_MIB_DEFAULT = 256


def index_score_mib() -> int:
    """``FLLIPER_ML5_INDEX_SCORE_MIB`` (default :data:`INDEX_SCORE_MIB_DEFAULT`; 0 = off). ONE reading for the planner's booking and the model's
    allocation."""
    import os

    raw = str(os.environ.get("FLLIPER_ML5_INDEX_SCORE_MIB", "") or "").strip()
    try:
        v = int(raw) if raw else INDEX_SCORE_MIB_DEFAULT
    except ValueError:
        v = INDEX_SCORE_MIB_DEFAULT
    return max(0, v)


def _scores_out(out: "torch.Tensor | None", t_n: int, n_ctx: int, device) -> torch.Tensor:
    """float32 [t_n, n_ctx]: a view of the head of the flat float32 buffer ``out`` (the persistent score buffer), or a new tensor."""
    if out is None:
        return torch.empty(t_n, int(n_ctx), dtype=torch.float32, device=device)
    need = int(t_n) * int(n_ctx)
    if out.dtype != torch.float32 or out.dim() != 1 or not out.is_contiguous() or int(out.numel()) < need or out.device != torch.device(device):
        raise ValueError(f"dsa_index_scores: the score buffer {out.dtype} {tuple(out.shape)} on {out.device} cannot hold [{t_n}, {n_ctx}] float32 "
                         f"on {device} (a contiguous flat float32 buffer of >= {need} elements)")
    return out[:need].view(int(t_n), int(n_ctx))


def dsa_index_scores(q: torch.Tensor, w: torch.Tensor, keys: torch.Tensor, page: torch.Tensor, n_ctx: int,
                     pos: torch.Tensor = None, causal_only: bool = False, prow: torch.Tensor = None, pb: int = 0,
                     out: torch.Tensor = None, rows_tile: "bool | None" = None) -> torch.Tensor:
    """``q`` [T, H, D] (the index queries of T rows of one request), ``w`` float32 [T, H] (their head weights), ``keys`` [slots, D]
    (the pool's index buffer, the dtype of ``q``) -- or (k36) uint8 [slots, D + 4]: e4m3 codes + an fp32 power-of-two scale a
    key --, ``page`` int32 [>= n_ctx] (position -> slot). -> float32 [T, n_ctx] scores.
    ``pos`` int32 [T] (each row's position): the scores behind it are -inf (for an exact ``topk``); without it they are the
    caller's to ignore (the fast top-k takes a length a row). Contiguous CUDA tensors.
    ``causal_only`` (with ``pos``): the reader takes only positions 0 .. pos of a row (the SDSA top-k) -- the persistent launch
    (:func:`persistent_programs` programs a row, the row's length read from the device) leaves the scores behind a row unwritten.
    ``prow`` (v100 p3, as Basalt's decode does): ``page`` is the runtime's whole table
    int32 [rows, width >= n_ctx] (``req_to_token``) and the request's row is ``prow[pb]`` (``req_pool_indices``, any int dtype, on the
    device) -- the kernels read the row in place, nothing gathers [requests, width] a layer.
    ``out`` (nemochonk-1222 d1): the flat float32 buffer the scores are written into (its head, viewed [T, n_ctx]); None = a new tensor.
    ``rows_tile`` (nemochonk-1222, with ``causal_only``): the T rows share their key tiles (:func:`_dsa_score_rows_kernel`); None = the switch
    (:func:`rows_kernel_on`)."""
    t_n, h, d = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
    fp8 = keys.dtype == torch.uint8
    if q.dtype not in (torch.bfloat16, torch.float16) or (q.dtype != keys.dtype and not fp8):
        raise ValueError(f"dsa_index_scores: queries {q.dtype} and keys {keys.dtype} must both be bf16 (or fp16), or the keys "
                         f"uint8 e4m3 rows (codes + fp32 scale)")
    width = d + FP8_SCALE_BYTES if fp8 else d
    if h > _HP or d < 16 or int(keys.shape[1]) != width or w.dtype != torch.float32 or tuple(w.shape) != (t_n, h):
        raise ValueError(f"dsa_index_scores: q {tuple(q.shape)}, w {tuple(w.shape)} {w.dtype}, keys {tuple(keys.shape)} "
                         f"(at most {_HP} heads, keys of the queries' width{' + 4 scale bytes' if fp8 else ''}, float32 weights)")
    if fp8 and (not keys.is_contiguous() or width % 4 or d % 4):
        raise ValueError(f"dsa_index_scores: fp8 key rows {tuple(keys.shape)} must be contiguous with a 4-byte aligned fp32 scale")
    if prow is None:
        if page.dtype != torch.int32 or page.dim() != 1 or int(page.shape[0]) < int(n_ctx):
            raise ValueError(f"dsa_index_scores: page {page.dtype} {tuple(page.shape)} for {n_ctx} positions (int32, one slot a position)")
        prow_t, pstride = page, 0
    else:
        if page.dtype != torch.int32 or page.dim() != 2 or int(page.stride(1)) != 1 or int(page.shape[1]) < int(n_ctx):
            raise ValueError(f"dsa_index_scores: page table {page.dtype} {tuple(page.shape)} stride {tuple(page.stride())} for {n_ctx} "
                             f"positions (int32 [rows, >= n_ctx], unit column stride)")
        if prow.dim() != 1 or not 0 <= int(pb) < int(prow.shape[0]) or prow.dtype not in (torch.int32, torch.int64):
            raise ValueError(f"dsa_index_scores: prow {prow.dtype} {tuple(prow.shape)} index {pb} (an int32 / int64 row index a request)")
        prow_t, pstride = prow, int(page.stride(0))
    if pos is not None and (pos.dtype != torch.int32 or int(pos.shape[0]) != t_n):
        raise ValueError(f"dsa_index_scores: pos {pos.dtype} {tuple(pos.shape)} for {t_n} rows (int32, one position a row)")
    out = _scores_out(out, t_n, int(n_ctx), q.device)
    if causal_only and pos is not None and t_n > 0 and (rows_kernel_on() if rows_tile is None else rows_tile) and rows_a_tile(h) > 1:
        br = rows_a_tile(h)
        blocks = triton.cdiv(t_n, br)
        progs = persistent_programs(blocks, int(n_ctx), _sms(q.device))
        _dsa_score_rows_kernel[(progs, blocks)](
            q, w, keys, keys.view(torch.float32) if fp8 else keys, page, prow_t, int(pb), pstride, out, pos, int(n_ctx), t_n, int(progs), H=h,
            BR=br, D=d, BN=_BN, FP8=fp8, ROW=width, PROW=prow is not None, num_warps=4)
        return out
    if causal_only and pos is not None and t_n > 0 and _PERSIST_OFF[0] is None:
        progs = persistent_programs(t_n, int(n_ctx), _sms(q.device))
        _dsa_score_persistent_kernel[(progs, t_n)](
            q, w, keys, keys.view(torch.float32) if fp8 else keys, page, prow_t, int(pb), pstride, out, pos, int(n_ctx), int(progs), H=h,
            HP=_HP, D=d, BN=_BN, FP8=fp8, ROW=width, PROW=prow is not None, num_warps=4)
        return out
    _dsa_score_kernel[(triton.cdiv(int(n_ctx), _BN), t_n)](
        q, w, keys, keys.view(torch.float32) if fp8 else keys, page, prow_t, int(pb), pstride, out, page if pos is None else pos,
        int(n_ctx), H=h, HP=_HP, D=d, BN=_BN, MASK=pos is not None, FP8=fp8, ROW=width, PROW=prow is not None, num_warps=4)
    return out


# ---------------------------------------------------------------------------------------------------------------------------------------
# v100 (2):
# the model's
# own config says ``dsa.fp8_indexer: true`` and ``quantization.quantize_indexer_q_projection: true`` (params.json of the release) -- the
# Mistral reference scores in FP8 (tests nc_ref: "the FP8 K/V and indexer rows ... dsa.fp8_indexer"; vLLM's DSA indexer the same:
# deepseek_v2.Indexer per_token_group_quant_fp8 of q). Basalt v0.10.0 (MIT), src/models/mistral5/kernels/sdsa.cu:
#   * idx_prepare_stage (:131-145): per row and head the power-of-two scale s = pow2_scale(max|q|) (:38-43, the smallest power of two >=
#     max / 448), the q codes e4m3(q / s) saturated (to_e4m3, :45-47), the head weight w x s;
#   * idx_scores_wide_stage (:189-269): a block = kScoreRows 32 rows x kScoreKeys 128 keys; the rows' 4 heads are the MMA's M (32 x 4 = 128:
#     no padded heads), ONE key tile in shared memory for the 32 rows, mma_e4m3 (m16n8k32 e4m3 x e4m3 -> f32), relu x the head weight
#     summed over the 4 heads by two shuffles, x the key's scale; a tile wholly behind the block's rows is not computed.
# Taken over as a Triton kernel (the tree's form for this path): the same tile and arithmetic, tl.dot of the two e4m3 operands (the plain
# m16n8k32 e4m3 MMA, sm_89+; Basalt calls the block-scaled kind::mxf8f6f4 form with unit scales -- the same products), the head sum as a
# reshape-sum. Ours before: ONE row x 64 keys a program, bf16 q against the decoded keys, 16 head columns for 4 heads (75 % of the MMA on
# zeros) and the key tile read again for every row -- trace 21.12. prof_kalt2210: 10.7 ms a 1k tokens against Basalt's idx_scores 2.3.
SCORE_TILE_ROWS = 32
SCORE_TILE_KEYS = 128


#: why the FP8 tile is not used although the switch is on (the boot self-test's word; off and named, not a stop)
_TILE_OFF: list = [None]


def tile_off(why: str) -> None:
    _TILE_OFF[0] = str(why)


def score_tile_on(device) -> bool:
    """The FP8 score tile on this card: ``FLLIPER_ML5_INDEX_TILE`` (default 1) and an FP8 tensor-core MMA (sm 8.9+; the 3080's sm_86 has
    none -- it keeps :func:`dsa_index_scores`), its boot check not failed."""
    import os

    if _TILE_OFF[0] is not None or str(os.environ.get("FLLIPER_ML5_INDEX_TILE", "1") or "1").strip() == "0":
        return False
    try:
        dev = torch.device(device)
        if dev.type != "cuda":
            return False
        major, minor = torch.cuda.get_device_capability(dev)
        return (major, minor) >= (8, 9)
    except Exception:  # noqa: BLE001 -- no properties: not here
        return False


def pow2_scale(amax: torch.Tensor) -> torch.Tensor:
    """Basalt's pow2_scale (sdsa.cu:38-43) on float32: the smallest power of two >= amax / 448 (0 for 0) -- the float's exponent rounded up
    by its mantissa bits."""
    s = (amax.float() / 448.0).contiguous()
    b = s.view(torch.int32)
    up = ((b + 0x7FFFFF) & 0x7F800000).view(torch.float32)
    return torch.where(s == 0, torch.zeros_like(up), up)


def q_fp8_rows(q: torch.Tensor, w: torch.Tensor) -> "tuple[torch.Tensor, torch.Tensor]":
    """Basalt's idx_prepare_stage (sdsa.cu:131-145) for the index queries: ``q`` [T, H, D] (bf16 / fp16 / float32), ``w`` [T, H] the head
    weights -> (codes uint8 [T, H, D] = e4m3(q / s) saturated at +-448, round to nearest even; weights float32 [T, H] = w x s) with s the
    row-head's :func:`pow2_scale`. A power-of-two scale: ``relu(s q' . k) w = relu(q' . k) (w s)`` exactly."""
    qf = q.float()
    s = pow2_scale(qf.abs().amax(-1))                                           # [T, H]
    inv = torch.where(s == 0, torch.zeros_like(s), 1.0 / torch.where(s == 0, torch.ones_like(s), s))
    codes = (qf * inv[..., None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(torch.uint8)
    return codes.contiguous(), (w.float() * s).contiguous()


@triton.jit(do_not_specialize=["n_ctx", "t_n", "pb", "pstride"])
def _dsa_score_tile_kernel(qc, qw, keys, kscale, page, prow, pb, pstride, out, pos, n_ctx, t_n,
                           H: tl.constexpr, D: tl.constexpr, BN: tl.constexpr, BR: tl.constexpr, ROW: tl.constexpr,
                           PROW: tl.constexpr):
    """Scores of BR rows x BN keys: the rows' H heads as one [BR x H, D] e4m3 operand, the BN keys (through the page table) as the other,
    relu x the head weight (w x the q scale) summed over the heads, x the key's power-of-two scale; -inf behind each row's position."""
    i_n, i_r = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    offs_n = i_n * BN + tl.arange(0, BN).to(tl.int64)
    m_n = offs_n < n_ctx
    rows = i_r * BR + tl.arange(0, BR).to(tl.int64)
    m_r = rows < t_n
    p = tl.load(pos + rows, mask=m_r, other=-1).to(tl.int64)
    p_hi = tl.max(p, axis=0)
    if i_n * BN > p_hi:
        # a key tile wholly behind every row of the block: nothing to load or multiply (Basalt: "if (key0 >= s_n) return")
        tl.store(out + rows[:, None] * n_ctx + offs_n[None, :], tl.full([BR, BN], float("-inf"), tl.float32),
                 mask=m_r[:, None] & m_n[None, :])
        return
    slot = tl.load(_page_row(page, prow, pb, pstride, PROW) + offs_n, mask=m_n & (offs_n <= p_hi), other=0).to(tl.int64)      # (never a slot behind the deepest row's position)
    offs_d = tl.arange(0, D).to(tl.int64)
    kc = tl.load(keys + slot[:, None] * ROW + offs_d[None, :], mask=m_n[:, None], other=0)               # [BN, D] e4m3 codes
    ks = tl.load(kscale + slot * (ROW // 4) + D // 4, mask=m_n, other=0.0)                                # [BN] fp32 pow2
    rh = tl.arange(0, BR * H).to(tl.int64)
    rr = i_r * BR + rh // H
    m_rh = rr < t_n
    qt = tl.load(qc + (rr * H + rh % H)[:, None] * D + offs_d[None, :], mask=m_rh[:, None], other=0)     # [BR x H, D] codes
    s = tl.dot(qt.to(tl.float8e4nv, bitcast=True), tl.trans(kc.to(tl.float8e4nv, bitcast=True)), out_dtype=tl.float32)
    wv = tl.load(qw + rr * H + rh % H, mask=m_rh, other=0.0)                                             # [BR x H]
    s = tl.maximum(s, 0.0) * wv[:, None]
    sc = tl.sum(tl.reshape(s, [BR, H, BN]), axis=1) * ks[None, :]                                        # [BR, BN]
    sc = tl.where(offs_n[None, :] > p[:, None], float("-inf"), sc)
    tl.store(out + rows[:, None] * n_ctx + offs_n[None, :], sc, mask=m_r[:, None] & m_n[None, :])


def dsa_index_scores_tile(qc: torch.Tensor, qw: torch.Tensor, keys: torch.Tensor, page: torch.Tensor, n_ctx: int, pos: torch.Tensor,
                          prow: torch.Tensor = None, pb: int = 0, out: torch.Tensor = None) -> torch.Tensor:
    """The scores of :func:`dsa_index_scores` (with ``pos``: -inf behind each row's position) from the FP8 operands of :func:`q_fp8_rows`
    (``qc`` uint8 [T, H, D] codes, ``qw`` float32 [T, H] = w x the q scale) and the pool's e4m3 index rows (uint8 [slots, D + 4]), in
    Basalt's tile (SCORE_TILE_ROWS rows x SCORE_TILE_KEYS keys, the heads in the MMA's rows). ``page`` / ``prow`` / ``pb`` / ``out`` as there.
    -> float32 [T, n_ctx]. A row's scores are the same arithmetic wherever the row sits in a block (a key tile skipped for a block lies
    behind every row of it), but the backend's summation may still move the last bit with the block's other rows. Triton's interpreter:
    205 of 55050 finite scores moved by an ulp between steps of 7 and 100 rows. nemochonk-1222 d1 judges the step size by the tolerance
    contract (:func:`judge_picks`), on the card in :func:`step_selftest`."""
    t_n, h, d = int(qc.shape[0]), int(qc.shape[1]), int(qc.shape[2])
    width = d + FP8_SCALE_BYTES
    if qc.dtype != torch.uint8 or keys.dtype != torch.uint8 or int(keys.shape[1]) != width or not keys.is_contiguous():
        raise ValueError(f"dsa_index_scores_tile: q codes {qc.dtype} {tuple(qc.shape)}, keys {keys.dtype} {tuple(keys.shape)} (uint8 codes; "
                         f"uint8 rows of {width} bytes, contiguous)")
    if (SCORE_TILE_ROWS * h) & (SCORE_TILE_ROWS * h - 1) or d % 32 or qw.dtype != torch.float32 or tuple(qw.shape) != (t_n, h):
        raise ValueError(f"dsa_index_scores_tile: {h} heads x {SCORE_TILE_ROWS} rows (a power of two), D {d} (a multiple of 32), "
                         f"weights {qw.dtype} {tuple(qw.shape)}")
    if pos is None or pos.dtype != torch.int32 or int(pos.shape[0]) != t_n:
        raise ValueError(f"dsa_index_scores_tile: pos {None if pos is None else (pos.dtype, tuple(pos.shape))} for {t_n} rows (int32)")
    if prow is None:
        prow_t, pstride = page, 0
    else:
        prow_t, pstride = prow, int(page.stride(0))
    out = _scores_out(out, t_n, int(n_ctx), qc.device)
    if t_n == 0 or int(n_ctx) == 0:
        return out
    _dsa_score_tile_kernel[(triton.cdiv(int(n_ctx), SCORE_TILE_KEYS), triton.cdiv(t_n, SCORE_TILE_ROWS))](
        qc, qw, keys, keys.view(torch.float32), page, prow_t, int(pb), pstride, out, pos, int(n_ctx), t_n, H=h, D=d, BN=SCORE_TILE_KEYS,
        BR=SCORE_TILE_ROWS, ROW=width, PROW=prow is not None, num_warps=8)
    return out


def scores_tile_reference(qc: torch.Tensor, qw: torch.Tensor, keys: torch.Tensor, page_row: torch.Tensor, n_ctx: int,
                          pos: torch.Tensor) -> torch.Tensor:
    """The FP8 tile's arithmetic in float64 (the exact rule): the q codes and the key codes decoded exactly, the dot in float64, relu x the
    head weight summed over the heads, x the key scale; -inf behind each row's position. ``page_row`` int [>= n_ctx] the request's slots."""
    d = int(qc.shape[2])
    slots = page_row[:n_ctx].long()
    kr = keys[slots]
    kv = kr[:, :d].contiguous().view(torch.float8_e4m3fn).to(torch.float64)                             # [n, D]
    ks = kr[:, d: d + 4].contiguous().view(torch.float32).reshape(-1).to(torch.float64)                 # [n]
    qv = qc.view(torch.float8_e4m3fn).to(torch.float64)                                                 # [T, H, D]
    s = torch.relu(torch.einsum("thd,nd->thn", qv, kv)) * qw.to(torch.float64)[..., None]
    sc = s.sum(1) * ks[None, :]
    col = torch.arange(n_ctx, device=sc.device)
    return sc.masked_fill(col[None, :] > pos.long()[:, None], float("-inf"))


SELFTEST_DEPTHS = (1024, 65536, 262144, 1048576)
SELFTEST_ROWS = 4
SELFTEST_SLOTS = 4096


def persistent_selftest_bytes(heads: int, dim: int, fp8: bool, topk: int, sms: int, depths=SELFTEST_DEPTHS, rows: int = SELFTEST_ROWS,
                              slots: int = SELFTEST_SLOTS) -> int:
    """Bytes :func:`persistent_selftest` holds at its peak on the card (booked BEFORE it allocates, formhp_vram_ledger.scope): the deepest
    depth's page row and (v100 p3) its [3, depth + 7] table, three score rows (tile + persistent launch + the table form's), the SDSA
    top-k's candidates (``sdsa_topk.plan``: rows x chunks x k x 8 B) and picks twice, the queries, weights and keys."""
    d = max(int(x) for x in depths)
    keys = int(slots) * ((int(dim) + FP8_SCALE_BYTES) if fp8 else int(dim) * 2)
    small = int(rows) * int(heads) * (int(dim) * 2 + 4) + keys + int(slots) * int(dim) * 2 + int(rows) * 4
    top = 0
    if int(topk) > 0:
        from flliper.kernels.ops.elementwise import sdsa_topk as _st

        chunks, _chunk = _st.plan(int(rows), int(topk), d, int(sms))
        top = int(rows) * int(chunks) * int(topk) * 8 + int(rows) * int(chunks) * 4 * 2 + 2 * int(rows) * int(topk) * 4
    return d * 4 + 3 * (d + 7) * 4 + 3 * int(rows) * d * 4 + top + small


def persistent_selftest(device, heads: int, dim: int, fp8: bool, topk: int = 0, depths=SELFTEST_DEPTHS, rows: int = SELFTEST_ROWS,
                        slots: int = SELFTEST_SLOTS) -> str:
    """:func:`_persistent_check`, and what follows from it: a violation turns the persistent launch off for this process (``_PERSIST_OFF``) and is the line's text;
    the boot goes on with the tile launch."""
    try:
        return _persistent_check(device, heads, dim, fp8, topk, depths, rows, slots)
    except RuntimeError as exc:
        if "ML5-INDEX-PERSIST SELFTEST" not in str(exc):
            raise                                            # the card's own error (out of memory, a launch): not a verdict on the kernel
        _PERSIST_OFF[0] = str(exc).replace("ML5-INDEX-PERSIST SELFTEST ", "")
        return _PERSIST_OFF[0]


def _persistent_check(device, heads: int, dim: int, fp8: bool, topk: int, depths, rows: int, slots: int) -> str:
    """v100 mixer: on the card, the persistent score launch (``causal_only``) against the
    tile launch at every depth (the page width): bf16 queries, the pool's key format (``fp8``: e4m3 rows + fp32 scale, quantised like
    the pool writes them), a shuffled page table into ``slots`` keys, rows at the depth's last position, its middle, 100 and 0 -- the
    scores at every position <= a row's are the tile launch's within the tolerance contract (nemochonk-1222; the line says how many are the same bits. It
    asked for all of them until then, and stopped a boot for one: the rule 07.11., no bit identity of arithmetic). ``topk`` > 0: the reader's
    side too -- the persistent launch leaves the scores behind a row unwritten, so the SDSA top-k (``sdsa_topk.sdsa_topk_slots``, the only
    reader of a ``causal_only`` pass) must pick the same slots when everything behind each row's position is NaN (the order key ranks a
    NaN above every score: a read behind the position would be picked). -> one line; raises on the first difference."""
    g = torch.Generator(device="cpu").manual_seed(1221)
    q = torch.randn(int(rows), int(heads), int(dim), generator=g).to(torch.bfloat16).to(device)
    w = torch.randn(int(rows), int(heads), generator=g).float().to(device)
    raw = torch.randn(int(slots), int(dim), generator=g).to(torch.bfloat16)
    if fp8:
        from flliper.srt.mem_cache.sparse_mqa_kv_pool import quant_index_rows

        keys = quant_index_rows(raw.to(device)).contiguous()
    else:
        keys = raw.to(device).contiguous()
    del raw
    from flliper.srt.layers.formhp_tolerance import tol_pair

    parts, bits, seen = [], 0, 0

    def judge(want, have, where: str) -> None:
        nonlocal bits, seen
        for t in range(int(rows)):
            n = int(pos[t]) + 1
            ok, why, _w = tol_pair(want[t, :n], have[t, :n])
            if not ok:
                raise RuntimeError(f"ML5-INDEX-PERSIST SELFTEST depth {depth} row {t}{where}: {why}")
            bits += int((want[t, :n] == have[t, :n]).sum())
            seen += n

    for depth in depths:
        page = torch.randint(0, int(slots), (int(depth),), generator=g, dtype=torch.int32).to(device)
        pos = torch.tensor([int(depth) - 1, int(depth) // 2, min(int(depth) - 1, 100), 0][: int(rows)], dtype=torch.int32).to(device)
        ref = dsa_index_scores(q, w, keys, page, int(depth), pos=pos)
        got = dsa_index_scores(q, w, keys, page, int(depth), pos=pos, causal_only=True, rows_tile=False)      # nemochonk-1222: THIS launch, whatever the switch says
        judge(ref, got, " against the tile launch")
        # v100 p3: the TABLE form in the same boot (the runtime's page table read in place) -- the page as row 2 of a [3, depth + 7] table
        # (a row stride that is not the width), the request's entry prow[1] = 2: the persistent and the tile launch give the row form's
        # scores; row 0 of the table must NOT (the comparison sees the row it reads)
        table = torch.randint(0, int(slots), (3, int(depth) + 7), generator=g, dtype=torch.int32)
        table[2, : int(depth)] = page.cpu()
        table = table.to(device)
        prow = torch.tensor([0, 2, 1], dtype=torch.int64).to(device)
        for causal, want_t in ((True, got), (False, ref)):
            have = dsa_index_scores(q, w, keys, table, int(depth), pos=pos, causal_only=causal, prow=prow, pb=1, rows_tile=False)
            judge(want_t, have, f" table form ({'persistent' if causal else 'tile'}) against the copied row")
            del have
        wrong = dsa_index_scores(q, w, keys, table, int(depth), pos=pos, causal_only=True, prow=prow, pb=0, rows_tile=False)
        if all(tol_pair(got[t, : int(pos[t]) + 1], wrong[t, : int(pos[t]) + 1])[0] for t in range(int(rows))):
            raise RuntimeError(f"ML5-INDEX-PERSIST SELFTEST depth {depth} table form: row 0 of the table gives the scores of row 2 -- the "
                               f"comparison does not see the row it reads")
        del wrong, table, ref
        picks = ""
        if int(topk) > 0:
            from flliper.kernels.ops.elementwise.sdsa_topk import sdsa_topk_slots

            # the SAME scores twice, -inf and then NaN behind every row: only what the reader must not read differs. (Against the tile launch's scores a tie
            # at the k-th one, which the contract above allows, would be named a read behind the row.)
            behind = []
            for fill in (float("-inf"), float("nan")):
                for t in range(int(rows)):
                    got[t, int(pos[t]) + 1:] = fill
                behind.append(sdsa_topk_slots(got, pos, page, int(topk)))
            want, have = behind
            if not torch.equal(want, have):
                bad = (want != have).any(dim=1).nonzero().flatten().tolist()
                raise RuntimeError(f"ML5-INDEX-PERSIST SELFTEST depth {depth}: the SDSA top-k of rows {bad} reads behind the row's position "
                                   f"(NaN there changed its picks) -- the persistent launch leaves those scores unwritten")
            picks = "+topk"
        del got
        parts.append(f"{depth}:{persistent_programs(int(rows), int(depth), _sms(q.device))}{picks}")
    return (f"depths:programs-a-row {' '.join(parts)} ({'fp8' if fp8 else 'bf16'} keys) -- the tile launch up to each row's position by the tolerance "
            f"contract, {bits} of {seen} scores the same bits, the table form (row index 2, stride != width) = the copied row"
            f"{'; the top-k picks the same slots with NaN behind every row' if int(topk) > 0 else ''}")


#: nemochonk-1222: lengths about
#: a tile's edge, about the first tile of a second program round, and deep; the positions of the rows of a request are consecutive, as a verify pass has them
ROWS_SELFTEST_LENGTHS = (4, 63, 64, 65, 2048, 43519, 43520, 43521, 430017)
ROWS_SELFTEST_REQUESTS = 3
_ROWS_DRAW = 65536


def rows_selftest_bytes(dim: int, fp8: bool = True, topk: int = 2048, lengths=ROWS_SELFTEST_LENGTHS, requests: int = ROWS_SELFTEST_REQUESTS) -> int:
    """Card bytes :func:`rows_selftest` holds at its peak (booked before it allocates): the keys of the deepest length as the pool keeps them (drawn and quantised
    _ROWS_DRAW at a time), the requests' table, two score blocks of 4 rows and what the comparison and the two top-k make of them."""
    n = max(int(x) for x in lengths)
    keys = n * ((int(dim) + FP8_SCALE_BYTES) if fp8 else 2 * int(dim)) + 2 * _ROWS_DRAW * 2 * int(dim)
    return keys + int(requests) * (n + 9) * 4 + 7 * 4 * n * 4 + 2 * 4 * 64 * int(topk) * 8


def rows_selftest(device, heads: int, dim: int, fp8: bool = True, topk: int = 2048, lengths=ROWS_SELFTEST_LENGTHS, requests: int = ROWS_SELFTEST_REQUESTS,
                  seed: int = 1226) -> str:
    """The boot's check of :func:`_dsa_score_rows_kernel` on the card, by the TOLERANCE contract (never bits: PTX promises none for another arrangement of the
    same sums): for every length, 1 to 4 rows of each of several requests (the table form, every request its own row of it, a stride that is not the width)

      * the scores up to each row's position against today's persistent launch, within tol_pair (float32);
      * the SDSA top-k of both: a pick may differ only where its score ties the row's k-th (:func:`judge_picks`);
      * and the comparison has to see an error: the same scores of the rows in another order, and of another request, must NOT pass.

    A violation turns the kernel off for this process (``_ROWS_OFF``), named: today's launch stays, the boot goes on. -> the line's text."""
    from flliper.srt.layers.formhp_tolerance import tol_pair

    g = torch.Generator(device="cpu").manual_seed(int(seed))
    dev = torch.device(device)
    qdt = torch.bfloat16 if dev.type == "cuda" else torch.float16                  # the CPU interpreter of the kernels has no bf16 product
    top, r_max = max(int(x) for x in lengths), rows_a_tile(heads)
    from flliper.srt.mem_cache.sparse_mqa_kv_pool import quant_index_rows

    keys = torch.empty((top, int(dim) + FP8_SCALE_BYTES), dtype=torch.uint8, device=dev) if fp8 else torch.empty((top, int(dim)), dtype=qdt, device=dev)
    for a in range(0, top, _ROWS_DRAW):
        raw = torch.randn(min(_ROWS_DRAW, top - a), int(dim), generator=g)
        keys[a: a + raw.shape[0]] = quant_index_rows(raw.to(torch.bfloat16).to(dev)) if fp8 else raw.to(qdt).to(dev)
    table = torch.stack([torch.randperm(top + 9, generator=g).clamp(max=top - 1) for _ in range(int(requests))]).to(torch.int32).to(dev).contiguous()
    prow = torch.arange(int(requests) - 1, -1, -1, dtype=torch.int64).to(dev)      # request b reads row requests - 1 - b
    worst, moved, cases, why = 0.0, 0, 0, None
    for n in (int(x) for x in lengths):
        for t in range(1, r_max + 1):
            if t > n:
                continue
            for b in range(int(requests)):
                q = torch.randn(t, int(heads), int(dim), generator=g).to(qdt).to(dev)
                w = torch.randn(t, int(heads), generator=g).float().to(dev)
                pos = torch.arange(n - t, n, dtype=torch.int32).to(dev)
                run = lambda new, qq=q, ww=w, pb=b: dsa_index_scores(qq, ww, keys, table, top, pos=pos, causal_only=True, prow=prow, pb=pb, rows_tile=new)[:, :n]
                ref, got = run(False), run(True)
                live = torch.arange(n, device=dev)[None, :] <= pos[:, None]
                ref, got = ref.masked_fill(~live, float("-inf")), got.masked_fill(~live, float("-inf"))
                ok, msg, dev_ = tol_pair(ref, got)
                worst, cases = max(worst, float(dev_)), cases + 1
                if ok and n > int(topk):
                    from flliper.kernels.ops.elementwise.sdsa_topk import sdsa_topk_slots

                    rows_moved, bad = judge_picks(sdsa_topk_slots(ref.contiguous(), pos, None, int(topk)), sdsa_topk_slots(got.contiguous(), pos, None, int(topk)), ref, int(topk))
                    moved += rows_moved
                    ok, msg = bad is None, bad
                if ok and t == r_max and n == 2048:
                    seen = {"rows in another order": run(True, q.flip(0).contiguous(), w.flip(0).contiguous()), "another request's row of the table": run(True, pb=(b + 1) % int(requests))}
                    for what, other in seen.items():
                        if tol_pair(ref, other.masked_fill(~live, float("-inf")))[0]:
                            ok, msg = False, f"{what} passes too: the comparison proves nothing"
                if not ok:
                    why = f"length {n}, {t} row(s), request {b}: {msg}"
                    break
            if why:
                break
        if why:
            break
    if why:
        _ROWS_OFF[0] = why
        return why
    return (f"{cases} cases, lengths {min(lengths)} to {top} with the tile's edges, 1 to {r_max} rows of {requests} requests: scores within {worst:.1e} of today's (contract "
            f"{2.0 ** -12:.1e}, relative), top-{topk} the same but for {moved} row(s) moved at a k-th-score tie; rows or requests exchanged are seen")


#: v100 (2): the FP8 tile against its exact rule (float64 of the same codes): fp32 sums of exact e4m3 x e4m3 products, ~1e-7 of a row's largest
TILE_TOL = 1e-5
TILE_SELFTEST_DEPTHS = (1024, 16384, 65536)
TILE_SELFTEST_ROWS = 96


def tile_selftest_bytes(heads: int, dim: int, depths=TILE_SELFTEST_DEPTHS, rows: int = TILE_SELFTEST_ROWS) -> int:
    """Card bytes of :func:`tile_selftest` at its peak: the deepest depth's two score matrices (tile + the bf16 launch), its page, the keys,
    the queries and their codes."""
    d = max(int(x) for x in depths)
    return 2 * int(rows) * d * 4 + d * 4 + d * (int(dim) + FP8_SCALE_BYTES) + int(rows) * int(heads) * (int(dim) * 3 + 8)


def tile_selftest(device, heads: int, dim: int, topk: int = 0, depths=TILE_SELFTEST_DEPTHS, rows: int = TILE_SELFTEST_ROWS) -> str:
    """v100 (2), the boot's check on the card: the FP8 score tile (:func:`dsa_index_scores_tile`, table form and page form) on random rows
    of the indexer's geometry against its exact rule (:func:`scores_tile_reference`, float64): at most TILE_TOL of a row's largest score,
    -inf exactly behind each row's position. NAMED beside it (no stop -- the release's own config scores in FP8, ``dsa.fp8_indexer``): how
    many of the top-``topk`` picks the FP8 queries change against today's bf16 queries on the same keys. -> one line; raises on a fault."""
    from flliper.srt.mem_cache.sparse_mqa_kv_pool import quant_index_rows

    g = torch.Generator(device="cpu").manual_seed(1222)
    dev = torch.device(device)
    worst, moved, total = 0.0, 0, 0
    for depth in depths:
        n = int(depth)
        q = torch.randn(int(rows), int(heads), int(dim), generator=g).to(torch.bfloat16).to(dev)
        w = torch.randn(int(rows), int(heads), generator=g).float().to(dev)
        keys = quant_index_rows(torch.randn(n, int(dim), generator=g).to(torch.bfloat16).to(dev)).contiguous()
        page = torch.randperm(n, generator=g).to(torch.int32).to(dev)
        pos = torch.cat([torch.tensor([n - 1, n // 2, 0]), torch.randint(0, n, (int(rows) - 3,), generator=g)]).to(torch.int32).to(dev)
        qc, qw = q_fp8_rows(q, w)
        table = torch.zeros(3, n + 5, dtype=torch.int32, device=dev)
        table[1, :n] = page
        for form, got in (("page", dsa_index_scores_tile(qc, qw, keys, page, n, pos)),
                          ("table", dsa_index_scores_tile(qc, qw, keys, table, n, pos, prow=torch.tensor([0, 1, 2], device=dev), pb=1))):
            ref = scores_tile_reference(qc.cpu(), qw.cpu(), keys.cpu(), page.cpu(), n, pos.cpu())
            g_cpu = got.cpu()
            fin = torch.isfinite(ref)
            if not torch.equal(fin, torch.isfinite(g_cpu)) or bool((g_cpu[~fin] != float("-inf")).any()):
                raise RuntimeError(f"ML5-INDEX-TILE SELFTEST depth {n} ({form}): the -inf behind the rows' positions differs from the rule")
            scale = ref.masked_fill(~fin, 0.0).abs().amax(-1).clamp_min(1e-30)
            rel = float(((g_cpu.double() - ref).masked_fill(~fin, 0.0).abs() / scale[:, None]).max())
            if not rel <= TILE_TOL:
                raise RuntimeError(f"ML5-INDEX-TILE SELFTEST depth {n} ({form}): {rel:.2e} of a row's largest from the exact rule "
                                   f"(contract <= {TILE_TOL:.0e}) -- FLLIPER_ML5_INDEX_TILE=0 is the way back")
            worst = max(worst, rel)
            del ref
        if int(topk) > 0:
            k = min(int(topk), n)
            old = dsa_index_scores(q, w, keys, page, n, pos=pos)
            a = torch.topk(got, k, dim=-1).indices
            b = torch.topk(old, k, dim=-1).indices
            for t in range(int(rows)):
                live = min(k, int(pos[t]) + 1)
                sa, sb = set(a[t, :live].tolist()), set(b[t, :live].tolist())
                moved += len(sa - sb)
                total += live
            del old, a, b
        del got, keys, page, table
    picks = (f"; against today's bf16 queries {moved} of {total} top-{int(topk)} picks moved ({100.0 * moved / max(1, total):.2f} %)"
             if int(topk) > 0 else "")
    return (f"depths {' '.join(str(int(x)) for x in depths)} x {int(rows)} rows, H {int(heads)} D {int(dim)}: the FP8 tile (Basalt's idx_prepare + "
            f"idx_scores, {SCORE_TILE_ROWS} rows x {SCORE_TILE_KEYS} keys) against its exact rule {worst:.1e} of a row's largest (contract <= "
            f"{TILE_TOL:.0e}), page and table form{picks}")


# ---------------------------------------------------------------------------------------------------------------------------------------
# nemochonk-1222 (v100 d1):
# the prefill indexer's persistent score buffer -- its booking name, the switches that decide it (ONE
# reading for the planner and the model), and the card's check that the step size moves no pick.
# ---------------------------------------------------------------------------------------------------------------------------------------
#: the named host item the planner books it as (formhp_construct._ml5_plan_profile, phase "load")
INDEX_SCORE_ITEM = "ML5 prefill index score buffer (d1: the indexer's step scores, one a card)"
#: the phase the buffer becomes real in: the boot's selftest block runs at load, beside the MXFP8 workspaces
INDEX_SCORE_PHASE = "load"
STEP_SELFTEST_DEPTH = 8192
STEP_SELFTEST_ROWS = 384
#: the rows a step took before d1 (the model's query_chunk)
STEP_BEFORE_ROWS = 128


def index_score_buffer_split() -> "tuple[int, int, str]":
    """(buffer MiB, work MiB, why) of what the host allocates at load for the index selection: the persistent score buffer -- 0 when ``FLLIPER_ML5_INDEX_SCORE_MIB=0`` -- and beside
    it what flashinfer's top-k kernels hold (``topk_flashinfer.work_mib``: the radix kernel's row states, CUB's work bytes a stream; nemochonk-1223).
    Both 0 when the index kernel is off (``FLLIPER_ML5_INDEX_KERNEL`` 0 / fast) or the SDSA top-k is off (``FLLIPER_ML5_SDSA_TOPK=0``) -- the switches
    and defaults the model reads (models.mistral_large_5.INDEX_KERNEL / SDSA_TOPK), so the booking and the allocation never part."""
    import os

    from flliper.kernels.ops.elementwise.topk_flashinfer import work_mib

    kern = str(os.environ.get("FLLIPER_ML5_INDEX_KERNEL", "1")).strip().lower()
    topk = str(os.environ.get("FLLIPER_ML5_SDSA_TOPK", "1")).strip().lower() not in ("0", "false", "no", "off")
    mib, work = index_score_mib(), work_mib()
    if kern in ("0", "fast"):
        return 0, 0, f"FLLIPER_ML5_INDEX_KERNEL={kern!r} (no score kernel with the SDSA top-k)"
    if not topk:
        return 0, 0, "FLLIPER_ML5_SDSA_TOPK=0 (the scores go to torch's top-k)"
    more = f" + {work} MiB for flashinfer's top-k kernels (FLLIPER_ML5_TOPK_FLASHINFER)" if work else ""
    if mib <= 0:
        return 0, work, f"FLLIPER_ML5_INDEX_SCORE_MIB=0{more}"
    return mib, work, f"{mib} MiB (FLLIPER_ML5_INDEX_SCORE_MIB, default {INDEX_SCORE_MIB_DEFAULT}){more}"


def index_score_buffer_plan() -> "tuple[int, str]":
    """(MiB, why) the planner books as :data:`INDEX_SCORE_ITEM`: both parts of :func:`index_score_buffer_split`."""
    mib, work, why = index_score_buffer_split()
    return mib + work, why


def step_rows(buf_elems: int, n_ctx: int) -> int:
    """The rows a step of a request ``n_ctx`` deep takes in a buffer of ``buf_elems`` float32 scores (>= 1). From one score tile up, the
    count is rounded down to whole tiles (SCORE_TILE_ROWS = 32 rows), so no step ends in a part-empty tile. The tiles then also sit where
    the 128-row steps put them."""
    r = max(1, int(buf_elems) // max(1, int(n_ctx)))
    return r - r % SCORE_TILE_ROWS if r >= SCORE_TILE_ROWS else r


def judge_picks(ref: torch.Tensor, got: torch.Tensor, scores: torch.Tensor, k: int) -> "tuple[int, str | None]":
    """The tolerance contract on two pick matrices of the same rows: ``ref`` / ``got``
    int [rows, k] (positions, -1 behind), ``scores`` float32 [rows, ctx] of the reference (-inf behind a row's position). A row may differ
    only in picks whose score ties the row's k-th largest within tol_pair (float32). -> (rows that differ, None) or (.., the first
    violation named)."""
    from flliper.srt.layers.formhp_tolerance import tol_pair

    moved_rows = 0
    for t in torch.nonzero((got != ref).any(dim=-1)).reshape(-1).tolist():
        row = scores[t]
        live = row[torch.isfinite(row)]
        kth = torch.topk(live, min(int(k), int(live.numel()))).values[-1:]
        sa, sb = set(ref[t].tolist()) - {-1}, set(got[t].tolist()) - {-1}
        for p in sorted(sa ^ sb):
            ok, why, _ = tol_pair(kth, row[int(p)].reshape(1))
            if not ok:
                return moved_rows, (f"row {t}: position {p} is picked on one side only, away from the k-th score "
                                    f"({float(kth[0]):.6g} vs {float(row[int(p)]):.6g}: {why})")
        moved_rows += 1
    return moved_rows, None


def step_selftest_bytes(heads: int, dim: int, topk: int, depth: int = STEP_SELFTEST_DEPTH, rows: int = STEP_SELFTEST_ROWS) -> int:
    """Card bytes of :func:`step_selftest` beside the persistent buffer: the 128-row steps' scores of the whole request (kept for the
    comparison) + one step's own tensor, the comparison's temporaries (128 rows at a time: four [128, depth] float32 / bool), the keys (bf16
    draw + e4m3 rows) and their page, the queries and their codes, the two pick matrices."""
    return (int(rows) + STEP_BEFORE_ROWS) * int(depth) * 4 + 4 * STEP_BEFORE_ROWS * int(depth) * 4 \
        + int(depth) * (4 + 2 * int(dim) + int(dim) + FP8_SCALE_BYTES) \
        + int(rows) * int(heads) * (int(dim) * 3 + 8) + 2 * int(rows) * int(topk) * 4 + int(rows) * 8


def index_steps(score, topk_rows, rows: int, n_ctx: int, step: int, buf=None, picks=None) -> "tuple[torch.Tensor, list]":
    """The prefill's step loop of the persistent buffer, in ONE place (models.mistral_large_5._mqa_pool_attend calls it; the CPU test and the
    card's check drive it with both step sizes): rows [a, a + step) of the request are scored -- ``score(a, e, out)`` -> [e - a, n_ctx]
    float32, written into ``buf`` when given -- and their top-k goes to ``picks[a:e]`` (the staged prefill's picks [rows, k]; None = made
    here) through ``topk_rows(scores, a, e, out_rows)``, which may write ``out_rows`` in place. -> (picks, [(a, e), ...])."""
    spans = []
    for a in range(0, int(rows), int(step)):
        e = min(int(rows), a + int(step))
        sc = score(a, e, buf)
        out_rows = None if picks is None else picks[a:e]
        part = topk_rows(sc, a, e, out_rows)
        if picks is None:
            picks = torch.empty((int(rows), int(part.shape[1])), dtype=part.dtype, device=part.device)
            out_rows = picks[a:e]
        if part.data_ptr() != out_rows.data_ptr():
            out_rows.copy_(part)
        spans.append((a, e))
    return picks, spans


#: why the persistent score buffer is not used although it was made (the boot self-test's word; off and named, not a stop)
_STEP_OFF: list = [None]


def step_off_why() -> "str | None":
    return _STEP_OFF[0]


def step_selftest(device, heads: int, dim: int, topk: int, buf: "torch.Tensor | None", tile: bool = True, depth: int = STEP_SELFTEST_DEPTH,
                  rows: int = STEP_SELFTEST_ROWS, fp8: bool = True) -> str:
    """:func:`_step_check`, and what follows from it: a violation (or a buffer nobody could hold: None) is the line's text and ``_STEP_OFF``. The model then gives
    the buffer back, and a prefill step allocates its scores as before (at most STEP_BEFORE_ROWS rows): the boot goes on."""
    try:
        if buf is None:
            raise RuntimeError("ML5-INDEX-STEP SELFTEST: the persistent score buffer made at load could not be held for its check")
        return _step_check(device, heads, dim, topk, buf, tile, depth, rows, fp8)
    except RuntimeError as exc:
        if "ML5-INDEX-STEP SELFTEST" not in str(exc):
            raise                                            # the card's own error (out of memory, a launch): not a verdict on the steps
        _STEP_OFF[0] = str(exc).replace("ML5-INDEX-STEP SELFTEST", "").lstrip(": ")
        return _STEP_OFF[0]


def _step_check(device, heads: int, dim: int, topk: int, buf: torch.Tensor, tile: bool, depth: int, rows: int, fp8: bool) -> str:
    """nemochonk-1222 (v100 d1), the boot's check on the card: one synthetic prefill chunk (``rows`` rows at the END of a request ``depth``
    deep, as a chunk of a long prompt sits) scored as the prefill scores it -- the FP8 tile (``tile``; else :func:`dsa_index_scores`) into the
    persistent buffer ``buf`` in its steps, once as ONE step and once in steps of a third, the SDSA top-k of every step -- against the same
    chunk in 128-row steps with their own score tensors. Contract (the tolerance contract, never bits):
    - the scores agree within tol_pair (float32);
    - a pick may differ only where its score ties the row's k-th score within tol_pair (:func:`judge_picks`).
    The line names how many rows are bit-equal and how many picks equal. -> one line; raises on a violation."""
    from flliper.kernels.ops.elementwise.sdsa_topk import sdsa_topk_slots
    from flliper.srt.layers.formhp_tolerance import tol_pair
    from flliper.srt.mem_cache.sparse_mqa_kv_pool import quant_index_rows

    g = torch.Generator(device="cpu").manual_seed(2212)
    dev = torch.device(device)
    n, r, k = int(depth), int(rows), int(topk)
    q = torch.randn(r, int(heads), int(dim), generator=g).to(torch.bfloat16).to(dev)
    w = torch.randn(r, int(heads), generator=g).float().to(dev)
    kb = torch.randn(n, int(dim), generator=g).to(torch.bfloat16).to(dev)
    keys = quant_index_rows(kb).contiguous() if (fp8 or tile) else kb.contiguous()     # the pool's index rows: e4m3 + scale, or bf16
    page = torch.randperm(n, generator=g).to(torch.int32).to(dev)
    pos = torch.arange(n - r, n, dtype=torch.int32).to(dev)
    qc, qw = q_fp8_rows(q, w) if tile else (None, None)

    def score(a, e, out):
        if tile:
            return dsa_index_scores_tile(qc[a:e], qw[a:e], keys, page, n, pos[a:e], out=out)
        return dsa_index_scores(q[a:e].contiguous(), w[a:e].contiguous(), keys, page, n, pos=pos[a:e], out=out)

    kept = torch.empty((r, n), dtype=torch.float32, device=dev)        # the 128-row steps' scores, kept for the comparison

    def topk_small(sc, a, e, out_rows):
        kept[a:e] = sc
        return sdsa_topk_slots(sc, pos[a:e], None, k)

    ref, spans_small = index_steps(score, topk_small, r, n, STEP_BEFORE_ROWS)
    checks = []
    for label, step in (("one step", step_rows(buf.numel(), n)), ("steps of a third", max(1, -(-r // 3)))):
        if step * n > int(buf.numel()):
            continue                                                    # a buffer too small for this form: the other form checks it
        seen = {"rows_bitequal": 0, "worst": 0.0}

        def topk_big(sc, a, e, out_rows, seen=seen):
            for s0 in range(a, e, STEP_BEFORE_ROWS):                  # the comparison 128 rows at a time (its temporaries are booked so)
                s1 = min(e, s0 + STEP_BEFORE_ROWS)
                x, y = kept[s0:s1], sc[s0 - a:s1 - a]
                same = (y == x) | (torch.isinf(y) & torch.isinf(x) & ((y > 0) == (x > 0)))
                seen["rows_bitequal"] += int(same.all(dim=-1).sum())
                del same
                ok, why, worst = tol_pair(x, y)
                if not ok:
                    raise RuntimeError(f"ML5-INDEX-STEP SELFTEST ({label}, rows {s0}..{s1}): the scores in the persistent buffer differ from "
                                       f"the 128-row steps' beyond the tolerance contract: {why}")
                seen["worst"] = max(seen["worst"], float(worst))
            return sdsa_topk_slots(sc, pos[a:e], None, k)

        got, spans = index_steps(score, topk_big, r, n, step, buf)
        moved_rows, bad = judge_picks(ref, got, kept, k)
        if bad is not None:
            raise RuntimeError(f"ML5-INDEX-STEP SELFTEST ({label}, steps of {step} rows against 128): {bad}")
        checks.append(f"{label} ({min(step, r)} rows, {len(spans)} step(s)): scores bit-equal in {seen['rows_bitequal']} of {r} rows (worst "
                      f"{seen['worst']:.1e} of the contract), picks equal in {r - moved_rows} of {r} rows"
                      + (f", {moved_rows} row(s) moved only at a k-th-score tie" if moved_rows else ""))
    if not checks:
        raise RuntimeError(f"ML5-INDEX-STEP SELFTEST: the buffer of {buf.numel() * 4 / 2**20:.0f} MiB holds no step at depth {n}")
    return (f"depth {n} x {r} rows (positions {n - r}..{n - 1}), top-{k}, {'FP8 tile' if tile else 'bf16 queries'}: the persistent buffer "
            f"({buf.numel() * 4 / 2**20:.0f} MiB) against {len(spans_small)} steps of {STEP_BEFORE_ROWS} rows -- " + "; ".join(checks))
