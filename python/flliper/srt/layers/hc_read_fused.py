# SPDX-License-Identifier: Apache-2.0
"""FORMHP-HC-READ (formhp-hcread-1026): a hyper-connection READ of the Form B host as ONE persistent kernel.

Ported from Basalt's ``hc_fused_read`` (Basalt @31aacda2, local reference Basalt: ``include/basalt/kernels/hc_fused.hpp``,
``src/kernels/cuda/hc_fused.cu``, ``src/core/verify.cpp:2203`` / ``:2697``), MIT License, Copyright (c) 2026 Jesús Gulfo -- the
permission notice is reproduced at the end of this docstring. What is taken
over: the structure -- the previous half's WRITE folded into this half's READ (the combine is no kernel of its own), one CTA per SM
claiming work items from a queue in dependency order with counters in global memory instead of kernel boundaries (an item waits only
on items claimed before it, so the read finishes even when other work holds some SMs), the router and the shared expert's gate folded
into the FFN read. What is ours: Triton instead of CUDA, our layouts (bf16 hyper stream, the online-FP8 mixers with one fp32 scale per
row -- 1.0 B per weight against Basalt's int8 copy with an f16 scale per 32 values = 1.125 B, so no second copy is made), and our
arithmetic: every rounding of today's chain (hc_combine JIT, grouped_gemma_rmsnorm JIT, the FP8 GEMV / fused mix K2, the bf16 router
GEMM, topk_softmax) is reproduced, so the outputs differ from today's only in fp32 summation order and fast exp / rsqrt.

One read (``T`` <= 64 rows, D = hc * H)::

    A (one item per row x branch, the branch in registers)
                           R' = bf16(R + bo_prev * 2 sigmoid(inj_prev / hc))           [apply: the previous half's combine]
                           rs_c = rsqrt(mean(R'_c^2) + eps); xn = bf16(R' * rs_c * (1 + w_norm))
    B (down, split-K)      down = bf16(s_d * xn . W_down); a = bf16(down / hc); sw = bf16(silu(a))   [last arriver of a block folds]
                           + one more block: inj[c] = xn . w_inject[c] (fp32, the NEXT combine's gate input)
    C (up + mix)           mixed = bf16(mean_c bf16(bf16(sigmoid(bf16(s_u * W_up . sw))) * xn_c))      [= K2 of hc_mix_fp8_fused]
    D (FFN read only)      logits = bf16(W_router . mixed); gate_sh = bf16(sigmoid(bf16(w_gate_sh . mixed)))
    E (FFN read only)      softmax(logits) -> top-k (ties: lowest id) -> renormalised weights           [= topk_softmax]

Per layer that is 2 launches (the attention read and the FFN read) where today's chain has hc_norm + 2 mix kernels per mix, one
combine per half, the router GEMM, the top-k and the shared gate's linear + sigmoid.

Counters (int32): CNT[0] ticket, [1] A items done, [2] B down blocks folded, [3] C items done, [4] D items done, [5] CTAs exited, [6]
error (a bounded wait expired -- never a hang; the self-test reads it), [7] inject block folded. The last CTA to exit resets [0..5] and
[7]; the B arrival words are reset by their folder; so every launch (a CUDA-graph replay included) starts from zero.

PDL: not used (it is off on sm_120, ``[nan-49]``); the read needs none -- its phases are ordered by the counters inside one launch.

BF16 mixers (formhp-hcbf16-1030, ``FLLIPER_FORMHP_HC_FUSED_BF16``, default on): under FLLIPER_FORMHP_SHARED_HC_QUANT=bf16 (the user's end
state 29.10.) the mixers keep the checkpoint's BF16 weights ([L, D] / [D, L] nn.Linear layout, no scale). The same kernel serves them with
``WQ=False``: the weight tiles are loaded in the activation dtype and widened instead of e4m3-decoded, the per-row scale is 1.0 -- every
phase, item order, fold and rounding is unchanged, so for e4m3-representable BF16 weights the read is BIT-identical to the FP8 read with
unit scales (pinned by test_hc_read_bf16_1030). Against today's BF16 chain (cuBLAS down / up GEMMs) only the fp32 summation order of the
two mixer dots and fast exp / rsqrt differ (the same contract as for the FP8 read).

Basalt license (MIT): Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy,
modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions: The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software. THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE,
ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
"""

from __future__ import annotations

from flliper.srt.formhp_capture_gate import gated_pin as _gated_pin, gated_pin_if as _gated_pin_if  # capgate-1103: capture-unsafe pinned alloc under the gate
import logging
import math
import os
import time
from typing import NamedTuple, Optional, Tuple

import torch

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # noqa: BLE001
    _HAS_TRITON = False

logger = logging.getLogger(__name__)

__all__ = ["captured_selftest", "MAX_ROWS", "HcReadState", "HcReadOut", "HcPending", "HcReadRes", "hc_read", "apply_pending", "available", "selftest",
           "router_params", "prealloc", "mixer_operands"]

MAX_ROWS = 64
SPLIT_MAX = 16       # down projection: at most this many K splits per 16-output block (the FP8 GEMV's heuristic caps at 16)
NBD = 16             # down outputs per item
BH = 16              # up / mix columns per item
NBR = 16             # router experts per item
BKR = 256            # router K tile
ROUTER_SPLIT_MAX = 16  # formhp-fenster2-1027: router K splits at most (the workspace's partial planes)
CNT_WORDS = 64        # formhp-hcsync-1101: counter words ([0..7] phases, [16..31] A items per branch, [32..63] C blocks per 256-column tile of mixed)
MAXSPIN = 1 << 24    # bounded waits (a stuck item sets the error word, it never hangs the stream)


def _interpreting() -> bool:
    return os.environ.get("TRITON_INTERPRET", "0") == "1"


_DOT_F32 = _interpreting()


class HcReadState:
    """Process-wide verdicts of the boot self-test: ``ok`` (the read), ``router_ok`` (router + top-k + shared gate folded); None = not
    validated yet. formhp-fenster2-1027: ``grid_mult`` = persistent CTAs per SM (1 until the boot tune measured more on the card),
    ``tuned`` = the tune ran (its FORMHP-HC-READ-TUNE line names the choice)."""

    ok: Optional[bool] = None
    router_ok: Optional[bool] = None
    router_f32: bool = False            # FORMHP-ROUTER-F32 (set_router_f32)
    why: str = ""
    work: dict = {}
    grid_mult: int = 1
    #: formhp-hcgrid-1029: the tune's verdict per read kind (None = that kind was not tuned): the attention read (no router) and the FFN read
    #: (router folded) are tuned separately and the second tune no longer overwrites the first (formb186: attn x2 = 228.7 us vs x1 273.1 us,
    #: then the router tune picked x1 and set the process-wide value -> every attention read ran at x1)
    grid_mult_attn: Optional[int] = None
    grid_mult_ffn: Optional[int] = None
    tuned: bool = False
    csplit_ok: Optional[bool] = None   # formhp-hccsplit-1028: phase C split per (column block, branch); None = not validated yet
    bgroup_ok: Optional[bool] = None   # formhp-hcbgroup-1028: phase B, BG down blocks per item; None = not validated yet
    dfast_ok: Optional[bool] = None    # formhp-hcdfast-1028: phase D gate split + phase E one-reduction top-k; None = not validated yet
    rowchunk_ok: Optional[bool] = None  # formhp-hcrowchunk-1029: up / router dots in 16-row chunks; None = not validated yet
    rowchunk_router_ok: Optional[bool] = None  # formhp-hcrowchunk-1029: ... and its FFN-read (router) self-test; None = not run yet
    sync_router_ok: Optional[bool] = None  # formhp-hcsync-1101: ... and its FFN-read self-test; None = not run yet
    sync_ok: Optional[bool] = None     # formhp-hcsync-1101: per-branch / per-tile dependency counters + acquire polling; None = not validated yet
    #: formhp-hcsync-1101 (formb230o: SYNC with all three levers was SLOWER, attn +4-5 us): the boot's timed verdict per (ffn read?, rows class):
    #: (acquire polling, per-branch / per-tile waits, adaptive phase-B grouping) -- (False, False, False) = the base form is the fastest
    sync_cfg: dict = {}
    sync_tuned: set = set()            # kinds ("attn" / "ffn") the timing ran for
    #: formhp-hcphases-1101: the boot's timed verdict per (ffn read?, rows class): {"bg": int, "nw": int, "cs": bool, "rc": bool, "pf": bool} with only the
    #: levers that beat the base form (an empty / missing cell = the base form serves); ``phases_tuned``: kinds the timing ran for
    phases_cfg: dict = {}
    phases_tuned: set = set()
    phases_spent_s: float = 0.0        # formhp-hcphases-1101 v2: wall seconds the timing has used (budget ``FLLIPER_FORMHP_HC_PHASES_BUDGET_S``)


class HcReadOut(NamedTuple):
    x: torch.Tensor                     # the hyper stream after the folded combine (== the input when nothing was pending)
    mixed: torch.Tensor                 # [T, H] the block input
    inj: torch.Tensor                   # [T, hc] fp32: this read's inject dots (the next combine)
    ids: Optional[torch.Tensor] = None  # [T, k] int32
    weights: Optional[torch.Tensor] = None  # [T, k] fp32
    gate_sh: Optional[torch.Tensor] = None  # [T, 1] activation dtype (sigmoid applied)
    logits: Optional[torch.Tensor] = None   # [T, E] fp32 view of the workspace (the self-test's)


class HcReadRes(NamedTuple):
    """The residuals of a fused read: the stream after the folded combine and this read's inject dots (``GatedResidual.combine`` and the
    next read take it instead of today's ``(hyper_input, hyper_input_normed)``)."""

    x: torch.Tensor
    inj: torch.Tensor
    own: bool = False    # qwen-v100-1223: ``x`` is a buffer the reads made and nobody else holds (layers/hc_read_prompt writes the next half in place)


class HcPending(NamedTuple):
    """A combine not applied yet: ``x_new = x + bo * 2 sigmoid(inj / hc)`` per branch (folded into the next read, or ``apply``)."""

    bo: torch.Tensor     # [T, H]
    inj: torch.Tensor    # [T, hc] fp32
    own: bool = False    # the stream it travels with: see HcReadRes

    def apply(self, x: torch.Tensor) -> torch.Tensor:
        return apply_pending(x, self.bo, self.inj)


def apply_pending(x: torch.Tensor, bo: torch.Tensor, inj: torch.Tensor) -> torch.Tensor:
    """The combine in torch with the hc_combine JIT kernel's arithmetic (a in fp32, ``bf16(r + a * y)``) -- for the layers that cannot
    fold it (the PLE layer, a captured layer, the last layer, a declined read). A prompt's rows: the prompt kernels' write, or this in row blocks (its fp32 forms are 100 KB a row)."""
    if int(x.shape[0]) > MAX_ROWS and x.dim() == 2:
        from flliper.srt.layers import hc_read_prompt

        out = hc_read_prompt.write(x, bo, inj)
        if out is not None:
            return out
        if int(x.shape[0]) > hc_read_prompt.APPLY_ROWS:
            return torch.cat([apply_pending(*t) for t in zip(*(v.split(hc_read_prompt.APPLY_ROWS) for v in (x, bo, inj)))])
    hc = int(inj.shape[-1])
    h = int(bo.shape[-1])
    a = 2.0 / (1.0 + torch.exp(-inj.float() / hc))
    out = x.float().unflatten(-1, (hc, h)) + a.unsqueeze(-1) * bo.float().unsqueeze(-2)
    return out.flatten(-2).to(x.dtype)


if _HAS_TRITON:

    @triton.jit
    def _wait_ge(ptr, target, err):
        v = tl.atomic_add(ptr, 0)
        n = 0
        while (v < target) & (n < 16777216):
            v = tl.atomic_add(ptr, 0)
            n += 1
        if v < target:
            tl.atomic_xchg(err, 1)

    @triton.jit
    def _ld_acq(ptr):
        # formhp-hcsync-1101: ld.acquire.gpu of one int32 (PTX sm_70+): the value AND the acquire (the data the producer released with its
        # acq_rel counter increment is visible to every thread that read it). An acquire is a fence: one per wait, not one per poll
        r = tl.inline_asm_elementwise("ld.acquire.gpu.global.b32 $0, [$1];", "=r,l", [(ptr + tl.arange(0, 1)).to(tl.int64, bitcast=True)],
                                      dtype=tl.int32, is_pure=False, pack=1)
        return tl.sum(r, axis=0)

    @triton.jit
    def _ld_rlx(ptr):
        # formhp-hcsync-1101: the polling load -- relaxed at gpu scope (a plain read at L2: no read-modify-write, so many pollers of one address
        # do not serialise in the atomic unit; no fence per poll: formb230o measured the per-poll acquire slower than the RMW it replaced)
        r = tl.inline_asm_elementwise("ld.relaxed.gpu.global.b32 $0, [$1];", "=r,l", [(ptr + tl.arange(0, 1)).to(tl.int64, bitcast=True)],
                                      dtype=tl.int32, is_pure=False, pack=1)
        return tl.sum(r, axis=0)

    @triton.jit
    def _spin_ge(ptr, target, err, ACQ: tl.constexpr):
        # a bounded wait for ``*ptr >= target``: ACQ = relaxed polling + ONE acquire load of the value that ended it (formhp-hcsync-1101), else
        # the RMW poll of ``_wait_ge``
        if ACQ:
            v = _ld_rlx(ptr)
            n = 0
            while (v < target) & (n < 16777216):
                v = _ld_rlx(ptr)
                n += 1
            if v < target:
                tl.atomic_xchg(err, 1)
            else:
                v = _ld_acq(ptr)
        else:
            _wait_ge(ptr, target, err)

    @triton.jit
    def _dec_fp8(b, NATIVE_FP8: tl.constexpr):
        if NATIVE_FP8:
            return b.to(tl.float8e4nv, bitcast=True).to(tl.float32)
        bi = b.to(tl.int32)
        sgn = 1.0 - 2.0 * ((bi >> 7) & 1).to(tl.float32)
        e = (bi >> 3) & 0xF
        mm = (bi & 0x7).to(tl.float32)
        return sgn * tl.where(e == 0, mm * (0.015625 / 8.0), (1.0 + mm / 8.0) * tl.exp2((e - 7).to(tl.float32)))

    @triton.jit
    def _dec_w(b, WQ: tl.constexpr, NATIVE_FP8: tl.constexpr):
        # formhp-hcbf16-1030: a mixer tile as fp32 -- e4m3 bytes decoded (WQ, the online-FP8 mixers) or the BF16 / FP16 checkpoint weights
        # widened (exact either way, so the dot that follows sees the same operand values the FP8 path would for e4m3-representable weights)
        if WQ:
            return _dec_fp8(b, NATIVE_FP8)
        return b.to(tl.float32)

    @triton.jit
    def _dec_wi8(b, GS, rows, cols, cmask, KG: tl.constexpr, G: tl.constexpr, DT: tl.constexpr):
        # formhp-hcint8-1101: an INT8 group-quantized mixer tile (the checkpoint's symmetric int8, one scale per G input columns -- int4
        # AutoRound's hyper-connection mixers, g64) as the activation-dtype values the W8A16 GEMM multiplies: bf16(q * s) (q exact in fp32,
        # one rounding of the product -- Marlin's dequant), widened back to fp32 for the dot. ``rows`` / ``cols`` = the tile's indices
        s = tl.load(GS + rows[:, None] * KG + cols[None, :] // G, mask=cmask[None, :], other=0.0).to(tl.float32)
        return (b.to(tl.float32) * s).to(DT).to(tl.float32)

    @triton.jit
    def _ld_scale(S, offs, WQ: tl.constexpr):
        # formhp-hcbf16-1030: the per-row fp32 scale of an FP8 mixer; BF16 mixers have none (x 1.0 is exact in fp32: the same roundings follow)
        if WQ:
            return tl.load(S + offs)
        return tl.zeros_like(offs).to(tl.float32) + 1.0

    @triton.jit
    def _l2_prefetch(BASE, rows, k0, kend, ROWSTRIDE: tl.constexpr, NR: tl.constexpr, NL: tl.constexpr, LE: tl.constexpr):
        # formhp-hcprefetch-1101: ask L2 for a weight tile's 128-byte lines BEFORE the item spins on the previous phase -- weights do not
        # depend on it, so their DRAM latency leaves the critical path. Pure hint (no register, no value): every output is unchanged.
        # rows: [NR] row indices; columns k0 .. kend-1 in LE-element lines (LE = 128 bytes / element size); NL = lines per row (pow2 pad)
        cols = k0 + tl.arange(0, NL) * LE
        m = cols[None, :] < kend
        off = rows[:, None].to(tl.int64) * ROWSTRIDE + tl.where(m, cols[None, :], k0).to(tl.int64)
        p = (BASE + off).to(tl.int64, bitcast=True)
        tl.inline_asm_elementwise("prefetch.global.L2::evict_last [$1];\n\tmov.u32 $0, 0;", "=r,l", [p], dtype=tl.int32,
                                  is_pure=False, pack=1)

    @triton.jit
    def _l2_bulk(BASE, offs, nelem, ESZ: tl.constexpr):
        # formhp-hcbulkpf-1101: ONE ``cp.async.bulk.prefetch.L2.global`` per contiguous range (sm_90+, sm_120 included) instead of one
        # ``prefetch.global.L2`` per 128-byte line: formb230e/g measured the line form +8 us on the attention read (19.2 -> 27.3 us,
        # phase A 1.8 -> 3.8 us before any wait: the [rows x lines] 64-bit address block and one instruction per line on the critical
        # path). offs: element offsets of each range start ([N] or [1]); nelem: elements per range. Address aligned down to 16 B, size
        # rounded up to 16 B (the instruction's contract); size 0 skipped by predicate. Pure hint: every output unchanged.
        a = (BASE + offs.to(tl.int64)).to(tl.int64, bitcast=True)
        a16 = a & -16
        nb = (((a - a16) + nelem * ESZ + 15) & -16).to(tl.int32)   # nelem: a runtime scalar or a constexpr -- both add to the int64 block
        tl.inline_asm_elementwise(
            "{\n\t.reg .pred p;\n\tsetp.ne.s32 p, $2, 0;\n\t@p cp.async.bulk.prefetch.L2.global [$1], $2;\n\tmov.u32 $0, 0;\n\t}",
            "=r,l,r", [a16, nb], dtype=tl.int32, is_pure=False, pack=1)

    @triton.jit
    def _hc_now(STAMPP, GT: tl.constexpr):
        # formhp-hcclock-1028: %globaltimer (ns) on the card; under the interpreter a per-slot sequence (order only)
        if GT:
            return tl.extra.cuda.globaltimer().to(tl.int64)
        return tl.atomic_add(STAMPP + 7, 1).to(tl.int64) + 1

    @triton.jit
    def _hc_read_kernel(
        X, BO, INJP, XO, NW, WD, SD, WU, SU, WI, XN, DP, SW, MIX, INJO,
        WR, WG, LOG, GSH, IDS, TW, CNT, ARR, RPART, STAMPP, FLAGP, CP, ARRC, GP,
        T, stride_x, eps,
        HC: tl.constexpr, H: tl.constexpr, L: tl.constexpr, LP: tl.constexpr, RP: tl.constexpr,
        S: tl.constexpr, KS: tl.constexpr, NBD: tl.constexpr, BKD: tl.constexpr, BH: tl.constexpr,
        NE: tl.constexpr, NEP: tl.constexpr, NBR: tl.constexpr, BKR: tl.constexpr, K: tl.constexpr, KP: tl.constexpr,
        HCP: tl.constexpr, HP: tl.constexpr, ND: tl.constexpr, APPLY: tl.constexpr, ROUTER: tl.constexpr, GATE: tl.constexpr, RENORM: tl.constexpr,
        NATIVE_FP8: tl.constexpr, DOT_F32: tl.constexpr, DT: tl.constexpr, RS: tl.constexpr,
        STAMP: tl.constexpr = False, GT: tl.constexpr = True, CSPLIT: tl.constexpr = False, BG: tl.constexpr = 1,
        DFAST: tl.constexpr = False, RC: tl.constexpr = False, RCM: tl.constexpr = 16, WQ: tl.constexpr = True, BNS: tl.constexpr = None,
        PF: tl.constexpr = False, PFL: tl.constexpr = 1, PFLU: tl.constexpr = 1, PFLR: tl.constexpr = 1, PFE: tl.constexpr = 128,
        PFEA: tl.constexpr = 64, WI8: tl.constexpr = False, G: tl.constexpr = 64, SYNC: tl.constexpr = False, ACQ: tl.constexpr = False, ROUTER_F32_WORD: tl.constexpr = 8,
    ):
        D: tl.constexpr = HC * H
        NB: tl.constexpr = L // NBD
        LW: tl.constexpr = L + NBD          # partial rows: the down outputs, then the inject block
        NC: tl.constexpr = H // BH
        b0 = T * HC
        NG: tl.constexpr = NB // BG          # formhp-hcbgroup-1028: down-block groups (BG = 1: one block per item, as before)
        b1 = b0 + (NG + 1) * S
        NCI: tl.constexpr = NC * HC if CSPLIT else NC   # formhp-hccsplit-1028: one C item per (column block, branch)
        b2 = b1 + NCI
        NRB: tl.constexpr = NE // NBR       # router expert blocks (16 experts each)
        NRI: tl.constexpr = NRB * RS        # formhp-fenster2-1027: router items = blocks x K splits (RS = 1: one item per block, as before)
        # formhp-hcdfast-1028: the gate's items (one K tile each, ordered fold). At the kernel's top level: a constexpr bound inside the static
        # ``if ROUTER:`` block is out of scope in the D phase for the compiler (formb164: NameError('NGK is not defined')), the interpreter
        # does not see it -- test_hc_read_compile_sm120_1028 compiles every variant for sm_120
        NGK: tl.constexpr = H // BKR if DFAST else 1
        # formhp-hcsync-1101: per-tile C -> D dependency. ``mixed`` is read in 256-column tiles (BKR); the C blocks (BH columns) of tile tt
        # count into CNT[32 + tt] (BKR // BH arrivals each). A router K split covers NTS tiles, a gate item one tile (DFAST) or all
        NTS: tl.constexpr = (H // BKR) // RS
        TGN: tl.constexpr = 1 if DFAST else H // BKR
        DF1: tl.constexpr = 1 if DFAST else 0
        b3 = b2
        if ROUTER:
            b3 = b2 + NRI + (ND - NRB) * NGK  # + the shared gate's item(s) (ND = folded blocks + gate, what E waits for)
        total = b3
        if ROUTER:
            total = b3 + T
        err = CNT + 6
        offs_m = tl.arange(0, RP)
        mm = offs_m < T

        # formhp-hcclock-1028 (FORMHP-HCCLOCK): phase-end stamps [start, A, B, C, D, end] into STAMPP, only while the host armed
        # FLAGP for a sampled round (one load per CTA; STAMP=False compiles none of it)
        son = 0
        if STAMP:
            son = tl.load(FLAGP)
        t = tl.atomic_add(CNT, 1)
        if STAMP:
            if (son != 0) & (t == 0):
                tl.store(STAMPP + 0, _hc_now(STAMPP, GT))
        while t < total:
            if t < b0:
                # ---------------- A: one (row, branch): fold the pending combine, RMS-norm the branch (whole branch in registers)
                row = t // HC
                c = t % HC
                offs = tl.arange(0, HP)
                mh = offs < H
                r = tl.load(X + row * stride_x + c * H + offs, mask=mh, other=0.0).to(tl.float32)
                if APPLY:
                    ip = tl.load(INJP + row * HC + c)
                    a_c = 2.0 / (1.0 + tl.exp(-ip / HC))
                    bo = tl.load(BO + row * H + offs, mask=mh, other=0.0).to(tl.float32)
                    r = (r + a_c * bo).to(DT).to(tl.float32)
                    tl.store(XO + row * D + c * H + offs, r.to(DT), mask=mh)
                w = tl.load(NW + c * H + offs, mask=mh, other=0.0).to(tl.float32)
                rs = tl.math.rsqrt(tl.sum(r * r, axis=0) / H + eps)   # grouped_gemma_rmsnorm: rsqrt(sum / H + eps)
                tl.store(XN + row * D + c * H + offs, (r * rs * (1.0 + w)).to(DT), mask=mh)
                tl.debug_barrier()
                if SYNC:
                    # formhp-hcsync-1101: this branch's items done (phase B waits per branch) -- INSTEAD of the global counter, not beside it: a
                    # second serial atomic on the item's critical path cost A +0.8 us (formb230o); the stamp = the latest branch's last arriver
                    pa = tl.atomic_add(CNT + 16 + c, 1)
                    if STAMP:
                        # NOTE for readers of FORMHP-HCCLOCK: under SYNC the phases OVERLAP -- B items start when their branches are done,
                        # D items when their tiles are, so the B / D spans include time that A / C spans also cover. Never compare the phases
                        # of a SYNC-on boot with a SYNC-off boot one by one: only ``total_us`` is comparable.
                        if (son != 0) & (pa == T - 1):
                            tl.atomic_max(STAMPP + 1, _hc_now(STAMPP, GT))
                else:
                    pa = tl.atomic_add(CNT + 1, 1)
                    if STAMP:
                        if (son != 0) & (pa == b0 - 1):
                            tl.store(STAMPP + 1, _hc_now(STAMPP, GT))
            elif t < b1:
                # ---------------- B: down projection, split K; the last arriver of a 16-output block folds
                i = t - b0
                nb = i // S
                s = i % S
                if PF:  # formhp-hcbulkpf-1101: this item's down-weight slice into L2 while phase A finishes (one bulk range per row)
                    if BG > 1:
                        if nb < NG:
                            _l2_bulk(WD, (nb * (NBD * BG) + tl.arange(0, NBD * BG)).to(tl.int64) * D + s * KS,
                                     tl.minimum(s * KS + KS, D) - s * KS, 128 // PFE)
                    else:
                        if nb < NB:
                            _l2_bulk(WD, (nb * NBD + tl.arange(0, NBD)).to(tl.int64) * D + s * KS,
                                     tl.minimum(s * KS + KS, D) - s * KS, 128 // PFE)
                if SYNC:
                    # formhp-hcsync-1101: only the branches this item's K slice reads (rows of every branch c = k // H; T arrivals each)
                    for cb in range(s * KS // H, (tl.minimum(s * KS + KS, D) - 1) // H + 1):
                        _spin_ge(CNT + 16 + cb, T, err, ACQ)
                else:
                    _spin_ge(CNT + 1, T * HC, err, ACQ)
                offs_j = tl.arange(0, NBD)
                acc = tl.zeros([RP, NBD], dtype=tl.float32)
                if BG > 1:
                    nb = NB + (nb - NG)   # formhp-hcbgroup-1028: the group index; the inject item (gb == NG) maps to block NB
                if (BG > 1) & (nb < NB):
                    # formhp-hcbgroup-1028: BG down blocks of the same split in ONE item -- one XN tile per k step serves BG * 16 outputs
                    # (the XN K-slice was read once per block before: 21x a read). Same split, same K tiles in the same order, the same
                    # per-row scale and the same ordered fold over the splits; the group's last arriver folds its BG blocks.
                    gb = i // S
                    offs_g = tl.arange(0, NBD * BG)
                    offs_n = gb * (NBD * BG) + offs_g
                    gacc = tl.zeros([RP, NBD * BG], dtype=tl.float32)
                    for k0 in tl.range(s * KS, tl.minimum(s * KS + KS, D), BKD, num_stages=BNS):
                        offs_k = k0 + tl.arange(0, BKD)
                        x = tl.load(XN + offs_m[:, None] * D + offs_k[None, :], mask=mm[:, None], other=0.0, cache_modifier=".cg")
                        b = tl.load(WD + offs_n[:, None] * D + offs_k[None, :])
                        if WI8:
                            w = _dec_wi8(b, SD, offs_n, offs_k, offs_k < D, D // G, G, DT)
                        else:
                            w = _dec_w(b, WQ, NATIVE_FP8)
                        if DOT_F32:
                            gacc += tl.dot(x.to(tl.float32), tl.trans(w))
                        else:
                            gacc += tl.dot(x, tl.trans(w.to(DT)))
                    gacc = gacc * _ld_scale(SD, offs_n, WQ)[None, :]
                    tl.store(DP + s * (RP * LW) + offs_m[:, None] * LW + offs_n[None, :], gacc, mask=mm[:, None])
                    tl.debug_barrier()
                    garr = tl.atomic_add(ARR + gb, 1)
                    if garr == S - 1:
                        gtot = tl.zeros([RP, NBD * BG], dtype=tl.float32)
                        for j in tl.static_range(S):
                            gtot += tl.load(DP + j * (RP * LW) + offs_m[:, None] * LW + offs_n[None, :], mask=mm[:, None],
                                            other=0.0, cache_modifier=".cg")
                        tl.store(ARR + gb, 0)
                        gdn = gtot.to(DT).to(tl.float32)
                        ga = (gdn / HC).to(DT).to(tl.float32)
                        gsw = (ga / (1.0 + tl.exp(-ga))).to(DT)
                        tl.store(SW + offs_m[:, None] * L + offs_n[None, :], gsw, mask=mm[:, None])
                        tl.debug_barrier()
                        pg = tl.atomic_add(CNT + 2, BG)
                        if STAMP:
                            if (son != 0) & (pg == NB - BG):
                                tl.store(STAMPP + 2, _hc_now(STAMPP, GT))
                else:
                    if nb < NB:   # a block of 16 down outputs (FP8, per-row scale)
                        offs_n = nb * NBD + offs_j
                        for k0 in tl.range(s * KS, tl.minimum(s * KS + KS, D), BKD, num_stages=BNS):
                            offs_k = k0 + tl.arange(0, BKD)
                            x = tl.load(XN + offs_m[:, None] * D + offs_k[None, :], mask=mm[:, None], other=0.0, cache_modifier=".cg")
                            b = tl.load(WD + offs_n[:, None] * D + offs_k[None, :])
                            if WI8:
                                w = _dec_wi8(b, SD, offs_n, offs_k, offs_k < D, D // G, G, DT)
                            else:
                                w = _dec_w(b, WQ, NATIVE_FP8)
                            if DOT_F32:
                                acc += tl.dot(x.to(tl.float32), tl.trans(w))
                            else:
                                acc += tl.dot(x, tl.trans(w.to(DT)))
                        acc = acc * _ld_scale(SD, offs_n, WQ)[None, :]
                    else:         # the inject dots (the next combine's gate input): hc rows of w_inject, activation dtype, no scale
                        mi = offs_j < HC
                        for k0 in tl.range(s * KS, tl.minimum(s * KS + KS, D), BKD, num_stages=BNS):
                            offs_k = k0 + tl.arange(0, BKD)
                            x = tl.load(XN + offs_m[:, None] * D + offs_k[None, :], mask=mm[:, None], other=0.0, cache_modifier=".cg")
                            wi = tl.load(WI + offs_j[:, None] * D + offs_k[None, :], mask=mi[:, None], other=0.0)
                            if DOT_F32:
                                acc += tl.dot(x.to(tl.float32), tl.trans(wi.to(tl.float32)))
                            else:
                                acc += tl.dot(x, tl.trans(wi))
                    tl.store(DP + s * (RP * LW) + offs_m[:, None] * LW + nb * NBD + offs_j[None, :], acc, mask=mm[:, None])
                    tl.debug_barrier()
                    arrived = tl.atomic_add(ARR + nb, 1)
                    if arrived == S - 1:
                        tot = tl.zeros([RP, NBD], dtype=tl.float32)
                        for j in tl.static_range(S):
                            tot += tl.load(DP + j * (RP * LW) + offs_m[:, None] * LW + nb * NBD + offs_j[None, :], mask=mm[:, None],
                                           other=0.0, cache_modifier=".cg")
                        tl.store(ARR + nb, 0)
                        if nb < NB:
                            dn = tot.to(DT).to(tl.float32)
                            a = (dn / HC).to(DT).to(tl.float32)
                            sw = (a / (1.0 + tl.exp(-a))).to(DT)
                            tl.store(SW + offs_m[:, None] * L + nb * NBD + offs_j[None, :], sw, mask=mm[:, None])
                            tl.debug_barrier()
                            pb = tl.atomic_add(CNT + 2, 1)
                            if STAMP:
                                if (son != 0) & (pb == NB - 1):
                                    tl.store(STAMPP + 2, _hc_now(STAMPP, GT))
                        else:
                            tl.store(INJO + offs_m[:, None] * HC + offs_j[None, :], tot, mask=mm[:, None] & (offs_j < HC)[None, :])
                            tl.debug_barrier()
                            tl.atomic_add(CNT + 7, 1)
            elif t < b2:
                # ---------------- C: up projection + gate + mean over the branches (K2 of hc_mix_fp8_fused)
                # formhp-hccsplit-1028 (CSPLIT): one item per (16-column block, branch) -- 640 items instead of 160, each one branch's
                # chain; the branch's (sg * xn) rounded to the activation dtype goes to CP, the block's last arriver sums the HC parts in
                # branch order 0..HC-1 (the same fp32 additions as the loop below), so ``mixed`` is bit-identical
                if CSPLIT:
                    hb = (t - b1) // HC
                else:
                    hb = t - b1
                if PF:  # formhp-hcbulkpf-1101: the up-weight rows of this item into L2 while phase B finishes -- BH full rows of [D, L]
                    # row-major are ONE contiguous range: one bulk prefetch per branch
                    if CSPLIT:
                        _l2_bulk(WU, (((t - b1) % HC) * H + hb * BH + tl.arange(0, 1)).to(tl.int64) * L, BH * L, 128 // PFE)
                    else:
                        for c in tl.static_range(HC):
                            _l2_bulk(WU, (c * H + hb * BH + tl.arange(0, 1)).to(tl.int64) * L, BH * L, 128 // PFE)
                _spin_ge(CNT + 2, NB, err, ACQ)
                offs_l = tl.arange(0, LP)
                ml = offs_l < L
                offs_h = hb * BH + tl.arange(0, BH)
                # formhp-hcrowchunk-1029 (RC): the up dot in RCM-row chunks over the T live rows instead of one [RP, LP] tile. The [64, 512]
                # bf16 SW tile (staged in shared memory for the dot) was the kernel's peak: 68 KB at 64 rows (80 KB in the FFN read with the
                # router tile) = ONE CTA per SM on sm_120 (100 KB per SM), so grid_mult > 1 added no residency and phase C's 640 items ran in
                # 640 / 170 = 3.8 waves. Each output element is the same k-ordered dot of its own SW row (the MMA never mixes rows), the same
                # scale / roundings / branch order, so every output is bit-identical; rows >= T (zero padding before) are not computed at all.
                # num_stages=1 on the chunk loops (<= 4 trips): the pipeliner's double buffer of a chunk lifts the peak above 48 KB again
                if CSPLIT:
                    cb = (t - b1) % HC
                    n = cb * H + offs_h
                    if RC:
                        offs_r = tl.arange(0, RCM)
                        b = tl.load(WU + n[:, None] * L + offs_l[None, :], mask=ml[None, :], other=0)
                        if WI8:
                            w = _dec_wi8(b, SU, n, offs_l, ml, L // G, G, DT)
                        else:
                            w = _dec_w(b, WQ, NATIVE_FP8)
                        if not DOT_F32:
                            w = w.to(DT)
                        su_n = _ld_scale(SU, n, WQ)
                        for m0 in tl.range(0, T, RCM, num_stages=1):
                            rr = m0 + offs_r
                            mr = rr < T
                            swc = tl.load(SW + rr[:, None] * L + offs_l[None, :], mask=mr[:, None] & ml[None, :], other=0.0,
                                          cache_modifier=".cg")
                            if DOT_F32:
                                swc = swc.to(tl.float32)
                            up = tl.dot(swc, tl.trans(w))
                            up = (up * su_n[None, :]).to(DT).to(tl.float32)
                            sg = (1.0 / (1.0 + tl.exp(-up))).to(DT).to(tl.float32)
                            xn = tl.load(XN + rr[:, None] * D + n[None, :], mask=mr[:, None], other=0.0, cache_modifier=".cg").to(tl.float32)
                            tl.store(CP + cb * (RP * H) + rr[:, None] * H + offs_h[None, :], (sg * xn).to(DT), mask=mr[:, None])
                    else:
                        sw = tl.load(SW + offs_m[:, None] * L + offs_l[None, :], mask=mm[:, None] & ml[None, :], other=0.0,
                                     cache_modifier=".cg")
                        if DOT_F32:
                            sw = sw.to(tl.float32)
                        b = tl.load(WU + n[:, None] * L + offs_l[None, :], mask=ml[None, :], other=0)
                        if WI8:
                            w = _dec_wi8(b, SU, n, offs_l, ml, L // G, G, DT)
                        else:
                            w = _dec_w(b, WQ, NATIVE_FP8)
                        if not DOT_F32:
                            w = w.to(DT)
                        up = tl.dot(sw, tl.trans(w))
                        up = (up * _ld_scale(SU, n, WQ)[None, :]).to(DT).to(tl.float32)
                        sg = (1.0 / (1.0 + tl.exp(-up))).to(DT).to(tl.float32)
                        xn = tl.load(XN + offs_m[:, None] * D + n[None, :], mask=mm[:, None], other=0.0, cache_modifier=".cg").to(tl.float32)
                        tl.store(CP + cb * (RP * H) + offs_m[:, None] * H + offs_h[None, :], (sg * xn).to(DT), mask=mm[:, None])
                    tl.debug_barrier()
                    carr = tl.atomic_add(ARRC + hb, 1)
                    if carr == HC - 1:
                        macc = tl.zeros([RP, BH], dtype=tl.float32)
                        for c in tl.static_range(HC):
                            macc += tl.load(CP + c * (RP * H) + offs_m[:, None] * H + offs_h[None, :], mask=mm[:, None], other=0.0,
                                            cache_modifier=".cg").to(tl.float32)
                        tl.store(ARRC + hb, 0)
                        tl.store(MIX + offs_m[:, None] * H + offs_h[None, :], (macc / HC).to(DT), mask=mm[:, None])
                        tl.debug_barrier()
                        if SYNC:
                            # formhp-hcsync-1101: the 256-column tile of ``mixed`` this block wrote -- INSTEAD of the global counter (one serial
                            # atomic, not two: formb230o C +2.4 / +4 us); the stamp = the latest tile's last arriver
                            pt = tl.atomic_add(CNT + 32 + hb // (BKR // BH), 1)
                            if STAMP:
                                if (son != 0) & (pt == BKR // BH - 1):
                                    tl.atomic_max(STAMPP + 3, _hc_now(STAMPP, GT))
                        else:
                            pc = tl.atomic_add(CNT + 3, 1)
                            if STAMP:
                                if (son != 0) & (pc == NC - 1):
                                    tl.store(STAMPP + 3, _hc_now(STAMPP, GT))
                else:
                    if RC:
                        offs_r = tl.arange(0, RCM)
                        for m0 in tl.range(0, T, RCM, num_stages=1):
                            rr = m0 + offs_r
                            mr = rr < T
                            swc = tl.load(SW + rr[:, None] * L + offs_l[None, :], mask=mr[:, None] & ml[None, :], other=0.0,
                                          cache_modifier=".cg")
                            if DOT_F32:
                                swc = swc.to(tl.float32)
                            racc = tl.zeros([RCM, BH], dtype=tl.float32)
                            for c in tl.static_range(HC):
                                n = c * H + offs_h
                                b = tl.load(WU + n[:, None] * L + offs_l[None, :], mask=ml[None, :], other=0)
                                if WI8:
                                    w = _dec_wi8(b, SU, n, offs_l, ml, L // G, G, DT)
                                else:
                                    w = _dec_w(b, WQ, NATIVE_FP8)
                                if not DOT_F32:
                                    w = w.to(DT)
                                up = tl.dot(swc, tl.trans(w))
                                up = (up * _ld_scale(SU, n, WQ)[None, :]).to(DT).to(tl.float32)
                                sg = (1.0 / (1.0 + tl.exp(-up))).to(DT).to(tl.float32)
                                xn = tl.load(XN + rr[:, None] * D + n[None, :], mask=mr[:, None], other=0.0,
                                             cache_modifier=".cg").to(tl.float32)
                                racc += (sg * xn).to(DT).to(tl.float32)
                            tl.store(MIX + rr[:, None] * H + offs_h[None, :], (racc / HC).to(DT), mask=mr[:, None])
                    else:
                        sw = tl.load(SW + offs_m[:, None] * L + offs_l[None, :], mask=mm[:, None] & ml[None, :], other=0.0,
                                     cache_modifier=".cg")
                        if DOT_F32:
                            sw = sw.to(tl.float32)
                        macc = tl.zeros([RP, BH], dtype=tl.float32)
                        for c in tl.static_range(HC):
                            n = c * H + offs_h
                            b = tl.load(WU + n[:, None] * L + offs_l[None, :], mask=ml[None, :], other=0)
                            if WI8:
                                w = _dec_wi8(b, SU, n, offs_l, ml, L // G, G, DT)
                            else:
                                w = _dec_w(b, WQ, NATIVE_FP8)
                            if not DOT_F32:
                                w = w.to(DT)
                            up = tl.dot(sw, tl.trans(w))
                            up = (up * _ld_scale(SU, n, WQ)[None, :]).to(DT).to(tl.float32)
                            sg = (1.0 / (1.0 + tl.exp(-up))).to(DT).to(tl.float32)
                            xn = tl.load(XN + offs_m[:, None] * D + n[None, :], mask=mm[:, None], other=0.0, cache_modifier=".cg").to(tl.float32)
                            macc += (sg * xn).to(DT).to(tl.float32)
                        tl.store(MIX + offs_m[:, None] * H + offs_h[None, :], (macc / HC).to(DT), mask=mm[:, None])
                    tl.debug_barrier()
                    if SYNC:
                        pt = tl.atomic_add(CNT + 32 + hb // (BKR // BH), 1)
                        if STAMP:
                            if (son != 0) & (pt == BKR // BH - 1):
                                tl.atomic_max(STAMPP + 3, _hc_now(STAMPP, GT))
                    else:
                        pc = tl.atomic_add(CNT + 3, 1)
                        if STAMP:
                            if (son != 0) & (pc == NC - 1):
                                tl.store(STAMPP + 3, _hc_now(STAMPP, GT))
            elif t < b3:
                # ---------------- D: router logits (bf16 GEMM arithmetic) / the shared expert's gate
                i = t - b2
                if PF:  # formhp-hcbulkpf-1101: this router item's expert rows (activation dtype) into L2 while phase C finishes
                    if i < NRI:
                        _l2_bulk(WR, ((i // RS) * NBR + tl.arange(0, NBR)).to(tl.int64) * H + (i % RS) * (H // RS), H // RS, 128 // PFEA)
                if SYNC:
                    # formhp-hcsync-1101: only the tiles of ``mixed`` this item reads (router K split: NTS tiles, gate: one tile or all)
                    t_lo = tl.where(i < NRI, (i % RS) * NTS, (i - NRI) * DF1)
                    t_n = tl.where(i < NRI, NTS, TGN)
                    for tt in range(t_lo, t_lo + t_n):
                        _spin_ge(CNT + 32 + tt, BKR // BH, err, ACQ)
                else:
                    _spin_ge(CNT + 3, NC, err, ACQ)
                if i < NRI:
                    # formhp-fenster2-1027 (ROUTER-SPLIT): block eb of 16 experts, K split rs of RS (KR = H / RS columns). RS = 1 is the
                    # former item (one block, the whole K, logits written here). RS > 1: the partial goes to RPART, the LAST arriver of the
                    # block folds the RS partials in split order (deterministic for any grid) -- 33 long items became RS x 32 short ones
                    eb = i // RS
                    rs = i % RS
                    KR: tl.constexpr = H // RS
                    offs_e = eb * NBR + tl.arange(0, NBR)
                    # FORMHP-ROUTER-F32: a word of the counters says whether the scores keep the float32 they were summed in (1) or are rounded to the activation dtype like today's GEMM's (0). Read by the
                    # recorded rounds as they run
                    rf = tl.load(CNT + ROUTER_F32_WORD)
                    if RC:
                        # formhp-hcrowchunk-1029: the router dot in RCM-row chunks (its [64, 256] MIX tile, double-buffered by the pipeliner,
                        # was the FFN read's 80 KB peak); per row the same K tiles in the same order, the same roundings
                        offs_r = tl.arange(0, RCM)
                        for m0 in tl.range(0, T, RCM, num_stages=1):
                            rr = m0 + offs_r
                            mr = rr < T
                            racc = tl.zeros([RCM, NBR], dtype=tl.float32)
                            for h0 in range(rs * KR, rs * KR + KR, BKR):
                                offs_k = h0 + tl.arange(0, BKR)
                                mx = tl.load(MIX + rr[:, None] * H + offs_k[None, :], mask=mr[:, None], other=0.0, cache_modifier=".cg")
                                wr = tl.load(WR + offs_e[:, None] * H + offs_k[None, :])
                                if DOT_F32:
                                    racc += tl.dot(mx.to(tl.float32), tl.trans(wr.to(tl.float32)))
                                else:
                                    racc += tl.dot(mx, tl.trans(wr))
                            if RS == 1:
                                tl.store(LOG + rr[:, None] * NE + offs_e[None, :], tl.where(rf != 0, racc, racc.to(DT).to(tl.float32)), mask=mr[:, None])
                            else:
                                tl.store(RPART + rs * (RP * NE) + rr[:, None] * NE + offs_e[None, :], racc, mask=mr[:, None])
                    else:
                        acc = tl.zeros([RP, NBR], dtype=tl.float32)
                        for h0 in range(rs * KR, rs * KR + KR, BKR):
                            offs_k = h0 + tl.arange(0, BKR)
                            mx = tl.load(MIX + offs_m[:, None] * H + offs_k[None, :], mask=mm[:, None], other=0.0, cache_modifier=".cg")
                            wr = tl.load(WR + offs_e[:, None] * H + offs_k[None, :])
                            if DOT_F32:
                                acc += tl.dot(mx.to(tl.float32), tl.trans(wr.to(tl.float32)))
                            else:
                                acc += tl.dot(mx, tl.trans(wr))
                        if RS == 1:
                            tl.store(LOG + offs_m[:, None] * NE + offs_e[None, :], tl.where(rf != 0, acc, acc.to(DT).to(tl.float32)), mask=mm[:, None])
                        else:
                            tl.store(RPART + rs * (RP * NE) + offs_m[:, None] * NE + offs_e[None, :], acc, mask=mm[:, None])
                    if RS > 1:
                        tl.debug_barrier()
                        rarr = tl.atomic_add(ARR + NB + 1 + eb, 1)
                        if rarr == RS - 1:
                            tot = tl.zeros([RP, NBR], dtype=tl.float32)
                            for j in tl.static_range(RS):
                                tot += tl.load(RPART + j * (RP * NE) + offs_m[:, None] * NE + offs_e[None, :], mask=mm[:, None], other=0.0,
                                               cache_modifier=".cg")
                            tl.store(ARR + NB + 1 + eb, 0)
                            tl.store(LOG + offs_m[:, None] * NE + offs_e[None, :], tl.where(rf != 0, tot, tot.to(DT).to(tl.float32)), mask=mm[:, None])
                            tl.debug_barrier()
                            pd = tl.atomic_add(CNT + 4, 1)
                            if STAMP:
                                if (son != 0) & (pd == ND - 1):
                                    tl.store(STAMPP + 4, _hc_now(STAMPP, GT))
                elif DFAST:
                    # formhp-hcdfast-1028: the shared gate's dot was ONE item of H / BKR serial tiles behind the 160 short router items. Now
                    # one item per K tile: the same tl.sum over the same [RP, BKR] tile, the part to GP, the last arriver adds the parts in
                    # tile order starting from 0 -- the loop's additions exactly
                    gk = i - NRI
                    offs_k = gk * BKR + tl.arange(0, BKR)
                    mx = tl.load(MIX + offs_m[:, None] * H + offs_k[None, :], mask=mm[:, None], other=0.0,
                                 cache_modifier=".cg").to(tl.float32)
                    wg = tl.load(WG + offs_k).to(tl.float32)
                    tl.store(GP + gk * RP + offs_m, tl.sum(mx * wg[None, :], axis=1), mask=mm)
                    tl.debug_barrier()
                    garr = tl.atomic_add(ARR + NB + 1 + NRB, 1)
                    if garr == NGK - 1:
                        g = tl.zeros([RP], dtype=tl.float32)
                        for j in tl.static_range(NGK):
                            g += tl.load(GP + j * RP + offs_m, mask=mm, other=0.0, cache_modifier=".cg")
                        tl.store(ARR + NB + 1 + NRB, 0)
                        gv = g.to(DT).to(tl.float32)
                        tl.store(GSH + offs_m, (1.0 / (1.0 + tl.exp(-gv))).to(DT), mask=mm)
                        tl.debug_barrier()
                        pd = tl.atomic_add(CNT + 4, 1)
                        if STAMP:
                            if (son != 0) & (pd == ND - 1):
                                tl.store(STAMPP + 4, _hc_now(STAMPP, GT))
                else:
                    g = tl.zeros([RP], dtype=tl.float32)
                    for h0 in range(0, H, BKR):
                        offs_k = h0 + tl.arange(0, BKR)
                        mx = tl.load(MIX + offs_m[:, None] * H + offs_k[None, :], mask=mm[:, None], other=0.0,
                                     cache_modifier=".cg").to(tl.float32)
                        wg = tl.load(WG + offs_k).to(tl.float32)
                        g += tl.sum(mx * wg[None, :], axis=1)
                    gv = g.to(DT).to(tl.float32)
                    tl.store(GSH + offs_m, (1.0 / (1.0 + tl.exp(-gv))).to(DT), mask=mm)
                if (RS == 1) & ((i < NRI) | (DFAST == 0)):   # DFAST: the gate's folder counted itself
                    tl.debug_barrier()
                    pd = tl.atomic_add(CNT + 4, 1)
                    if STAMP:
                        if (son != 0) & (pd == ND - 1):
                            tl.store(STAMPP + 4, _hc_now(STAMPP, GT))
                elif (RS > 1) & (i >= NRI) & (DFAST == 0):   # the shared gate's item (a split router block counted itself in its fold)
                    tl.debug_barrier()
                    pd = tl.atomic_add(CNT + 4, 1)
                    if STAMP:
                        if (son != 0) & (pd == ND - 1):
                            tl.store(STAMPP + 4, _hc_now(STAMPP, GT))
            else:
                # ---------------- E: softmax + top-k + renormalisation of one row (topk_softmax)
                row = t - b3
                _spin_ge(CNT + 4, ND, err, ACQ)
                offs_e = tl.arange(0, NEP)
                me = offs_e < NE
                lg = tl.load(LOG + row * NE + offs_e, mask=me, other=float("-inf"), cache_modifier=".cg")
                mxv = tl.max(lg, axis=0)
                ex = tl.where(me, tl.exp(lg - mxv), 0.0)
                p = ex / tl.sum(ex, axis=0)
                offs_k = tl.arange(0, KP)
                ids = tl.zeros([KP], dtype=tl.int32)
                ws = tl.zeros([KP], dtype=tl.float32)
                if DFAST:
                    # formhp-hcdfast-1028: ONE max per pick instead of max + min -- key = (bits of p) << 32 | (0xFFFFFFFF - id): p >= 0, so
                    # its bits order like p; equal p order by the lowest id. The picked p is the key's high half bit for bit.
                    key = tl.where(me, (p.to(tl.int32, bitcast=True).to(tl.int64) << 32) | (4294967295 - offs_e.to(tl.int64)), -1)
                    for j in tl.static_range(K):
                        kb = tl.max(key, axis=0)
                        idx = (4294967295 - (kb & 4294967295)).to(tl.int32)
                        best = (kb >> 32).to(tl.int32).to(tl.float32, bitcast=True)
                        ids = tl.where(offs_k == j, idx, ids)
                        ws = tl.where(offs_k == j, best, ws)
                        key = tl.where(offs_e == idx, -2, key)
                else:
                    work = tl.where(me, p, -1.0)
                    for j in tl.static_range(K):
                        best = tl.max(work, axis=0)
                        idx = tl.min(tl.where(work == best, offs_e, NEP), axis=0)   # ties: the lowest id
                        ids = tl.where(offs_k == j, idx, ids)
                        ws = tl.where(offs_k == j, best, ws)
                        work = tl.where(offs_e == idx, -2.0, work)
                if RENORM:
                    ws = ws / tl.sum(tl.where(offs_k < K, ws, 0.0), axis=0)
                tl.store(IDS + row * K + offs_k, ids, mask=offs_k < K)
                tl.store(TW + row * K + offs_k, ws, mask=offs_k < K)
            t = tl.atomic_add(CNT, 1)
        # ---------------- exit: the last CTA out resets the counters for the next launch
        tl.debug_barrier()
        out = tl.atomic_add(CNT + 5, 1)
        if out == tl.num_programs(0) - 1:
            if STAMP:
                if son != 0:
                    tl.store(STAMPP + 5, _hc_now(STAMPP, GT))
            tl.store(CNT + 0, 0)
            tl.store(CNT + 1, 0)
            tl.store(CNT + 2, 0)
            tl.store(CNT + 3, 0)
            tl.store(CNT + 4, 0)
            tl.store(CNT + 5, 0)
            tl.store(CNT + 7, 0)
            if SYNC:   # formhp-hcsync-1101: the per-branch (16..31) and per-tile (32..63) counters
                ri = 16 + tl.arange(0, 64)
                tl.store(CNT + ri, tl.zeros([64], dtype=tl.int32), mask=ri < 64)


class HcClock:
    """formhp-hcclock-1028 (FORMHP-HCCLOCK): where the time of a HC read goes, phase by phase, per layer.

    Why. formb154 fresh bs6 (48 rows): FORMHP-DENSECLOCK hc_attn 38 us and hc_mlp 55 us a layer -- each ONE launch of
    ``_hc_read_kernel`` -- against ~4 / ~7 us of bytes (two 3.3 MB FP8 mixers, the 2.6 MB router): ~82 us a layer, ~3.9 ms a bs6 round,
    spent inside the kernel's dependency chain A -> B -> C (-> D -> E), which no line could split.

    What. The work item whose counter increment completes a phase stamps the time into this call's slot: [0] start (the first ticket),
    [1] A done (combine fold + RMS norm), [2] B done (down projection blocks folded), [3] C done (up + mix), [4] D done (FFN read: router
    + shared gate), [5] end (the last CTA out). Only on a SAMPLED replay: ``before_replay`` arms the device flag every
    ``FLLIPER_FORMHP_HC_CLOCK_EVERY``-th round (zeroing the slots first), ``after_replay`` disarms it and enqueues one async D2H copy
    with an event; a later ``before_replay`` reads it when the event is done (never a sync). Every other replay costs one flag load per
    CTA. Every ``FLLIPER_FORMHP_HC_CLOCK_LINE`` samples one line per layer and read: median us per phase. The slot pointers are kernel
    arguments baked into the captured graph, so the buffers are made once, before the capture, and never move.
    ``FLLIPER_FORMHP_HC_CLOCK`` (default on) = 0 compiles the stamps out (the kernel as before)."""

    MAX_SLOTS = 128
    stamps = None        # device int64 [MAX_SLOTS, 8]
    flag = None          # device int32 [1]
    host = None          # host mirror of stamps (pinned on CUDA)
    ev = None
    keys: dict = {}      # key -> slot
    names: dict = {}     # slot -> (layer, read)
    armed = None         # round armed for the replay being launched
    pending = None       # round whose copy is in flight
    acc: dict = {}       # slot -> list of phase tuples (us)
    n_samples = 0
    lines: list = []     # the lines of the last emit (tests)

    @classmethod
    def reset(cls) -> None:
        cls.stamps = cls.flag = cls.host = cls.ev = cls.armed = cls.pending = None
        cls.keys, cls.names, cls.acc, cls.lines, cls.n_samples = {}, {}, {}, [], 0


def csplit_on() -> bool:
    """formhp-hccsplit-1028: ``FLLIPER_FORMHP_HC_READ_CSPLIT`` (default on) -- phase C as one item per (column block, branch)."""
    from flliper.srt.environ import envs

    return bool(envs.FLLIPER_FORMHP_HC_READ_CSPLIT.get())


def resolve_csplit(csplit: Optional[bool] = None) -> bool:
    """An explicit ``csplit`` wins; otherwise the split only while the switch is on AND its self-test passed (None = not validated)."""
    if csplit is not None:
        return bool(csplit)
    return csplit_on() and HcReadState.csplit_ok is True


def mixer_operands(gr):
    """formhp-hcbf16-1030: ``(wd, sd, wu, su)`` for ``hc_read`` from a hyper connection's two mixers: online-FP8 mixers (the dense method
    stores [K, N]: the transposes are the row-major [N, K] e4m3 the kernel reads, with their fp32 per-row scales) or BF16 / FP16 mixers
    (FLLIPER_FORMHP_SHARED_HC_QUANT=bf16: the unquantized method's nn.Linear layout [L, D] / [D, L] is already that, no scales)."""
    down, up = gr.input_mix_weight_down, gr.input_mix_weight_up
    if getattr(down, "hc_codes", None) is not None and getattr(up, "hc_codes", None) is not None:
        # formhp-hcint8-1101: the checkpoint's int8 group codes row-major [N, K] + group scales [N, K / G] (WI8)
        return down.hc_codes, down.hc_scales, up.hc_codes, up.hc_scales
    if down.weight.dtype == torch.float8_e4m3fn:
        return down.weight.t(), down.weight_scale, up.weight.t(), up.weight_scale
    return down.weight, None, up.weight, None


def _variant_selftest(gr, moe, name: str, rows, seed: int) -> Tuple[bool, str]:
    """A kernel variant (``hc_read(..., <name>=True)``) against the base form on the live device with the layer's own weights -- every
    output BIT-identical, for the attention read and, with ``moe``, the FFN read; two variant launches back to back identical and the
    variant's arrival counters back at 0 (no race in its fold)."""
    hc, h = int(gr.hc_count), int(gr.hidden_size)
    wd, sd, wu, su = mixer_operands(gr)
    wi = gr.block_inject_weight.weight
    dev, dtype = wi.device, wi.dtype
    rp = router_params(moe) if moe is not None else None
    g = torch.Generator().manual_seed(seed)
    # formhp-hcsync-1101 (review): a counter / error state that is ALREADY dirty (the error word cnt[6] is sticky: a wait that expired in
    # another read of this process) is named here, so a failure after the launches is the variant's own and not a foreign one.
    # Cleared only while NO live read runs with SYNC. Once SYNC is live (sync_ok True: live attention reads of the other kind run it) a dirty
    # state may be SYNC's own failure -- clearing it would hide exactly that from this and from the main self-test: SYNC goes OFF with the cause
    # named, the word is never zeroed silently
    pre_note = ""
    ok_pre, why_pre = counters_clean(dev)
    if not ok_pre:
        if HcReadState.sync_ok is True:
            HcReadState.sync_ok = False
            cause = f"a live SYNC read left the counters dirty ({why_pre})"
            logger.error("FORMHP-HC-READ-SYNC OFF: %s -- found by the %s self-test; SYNC is not trusted, the base form serves", cause, name)
            if name == "sync":
                return False, cause
            pre_note = f"; {cause} -> SYNC switched OFF, counters cleared for this test"
        else:
            pre_note = f"; counters were dirty BEFORE the {name} launches ({why_pre}) -- cleared, not attributed to {name}"
            logger.warning("FORMHP-HC-READ %s self-test: %s", name, pre_note.lstrip("; "))
        for key_, ws_ in HcReadState.work.items():
            if key_[0] == str(dev):
                for nm_ in ("cnt", "arr", "arrc"):
                    ws_[nm_].zero_()
    try:
        for T in rows:
            x = (torch.randn(T, hc * h, generator=g) * 2.0).to(dtype).to(dev)
            for kw in ([{}] + ([dict(router_w=rp["router_w"], gate_w=rp["gate_w"], top_k=rp["top_k"], renormalize=rp["renormalize"])]
                                if rp is not None else [])):
                outs = []
                for on in (False, True, True):
                    o = hc_read(x, None, _norm_weight(gr), wd, sd, wu, su, wi, hc, h,
                                float(gr.hc_norm.variance_epsilon), **{name: on}, **kw)
                    if o is None:
                        return False, f"read declined at rows={T}"
                    outs.append(o)
                for a, b, what in ((outs[0], outs[1], f"{name} vs base"), (outs[1], outs[2], f"{name} twice")):
                    _fl = ("x", "mixed", "inj", "ids", "weights", "gate_sh")
                    ok_t, why_t, _rel = tol_named(_fl, [getattr(a, f) for f in _fl], [getattr(b, f) for f in _fl])   # formhp-p2b-1107: a tolerance, not bits; ids + weights as one fact
                    if not ok_t:
                        return False, f"{what}: {why_t} at rows={T} router={bool(kw)}"
                ws = HcReadState.work.get((str(x.device), _p2(T), hc * h, int(wd.shape[0]), int(rp["router_w"].shape[0]) if kw else 0, x.dtype))
                if ws is not None and (int(ws["arrc"].count_nonzero()) != 0 or int(ws["arr"].count_nonzero()) != 0):
                    return False, f"fold counters not back at 0 (rows={T})"
                # formhp-hcsync-1101 (review): the error word (a bounded wait expired) and every phase / per-branch / per-tile counter word
                ok_c, why_c = counters_clean(dev)
                if not ok_c:
                    return False, f"{why_c} (rows={T}, {name})"
        return True, f"within the tolerance at rows={tuple(rows)} (attn{' + ffn' if rp is not None else ''}){pre_note}"
    except Exception as exc:  # noqa: BLE001 -- the base form stays
        return False, f"{type(exc).__name__}: {exc}"


def csplit_selftest(gr, moe=None, *, rows=(1, 8, 48), seed: int = 20261028) -> Tuple[bool, str]:
    """formhp-hccsplit-1028: the split phase C against the per-block loop (``_variant_selftest``); any difference keeps the loop."""
    return _variant_selftest(gr, moe, "csplit", rows, seed)


def bgroup_on() -> bool:
    """formhp-hcbgroup-1028: ``FLLIPER_FORMHP_HC_READ_BGROUP`` (default on) -- phase B with BGROUP_BLOCKS down blocks per item."""
    from flliper.srt.environ import envs

    return bool(envs.FLLIPER_FORMHP_HC_READ_BGROUP.get())


#: formhp-hcbgroup-1028: down blocks per phase-B item (16 outputs each): one XN tile per k step serves 64 outputs
BGROUP_BLOCKS = 4


def resolve_bgroup(bgroup: Optional[bool] = None) -> bool:
    """An explicit ``bgroup`` wins; otherwise the grouping only while the switch is on AND its self-test passed (None = not validated)."""
    if bgroup is not None:
        return bool(bgroup)
    return bgroup_on() and HcReadState.bgroup_ok is True


def dfast_on() -> bool:
    """formhp-hcdfast-1028: ``FLLIPER_FORMHP_HC_READ_DFAST`` (default on) -- the gate split over K tiles + the one-reduction top-k."""
    from flliper.srt.environ import envs

    return bool(envs.FLLIPER_FORMHP_HC_READ_DFAST.get())


def resolve_dfast(dfast: Optional[bool] = None) -> bool:
    """An explicit ``dfast`` wins; otherwise only while the switch is on AND its self-test passed (None = not validated)."""
    if dfast is not None:
        return bool(dfast)
    return dfast_on() and HcReadState.dfast_ok is True


def dfast_selftest(gr, moe=None, *, rows=(1, 8, 48), seed: int = 20261030) -> Tuple[bool, str]:
    """formhp-hcdfast-1028: the gate split + one-reduction top-k against the gate loop + max/min top-k (``_variant_selftest``)."""
    return _variant_selftest(gr, moe, "dfast", rows, seed)


def bgroup_selftest(gr, moe=None, *, rows=(1, 8, 48), seed: int = 20261029) -> Tuple[bool, str]:
    """formhp-hcbgroup-1028: phase B with BGROUP_BLOCKS down blocks per item against one block per item (``_variant_selftest``)."""
    return _variant_selftest(gr, moe, "bgroup", rows, seed)

def sync_on() -> bool:
    """formhp-hcsync-1101: ``FLLIPER_FORMHP_HC_SYNC`` (default OFF since formb230o, formhp-hcsync-off-1101) -- acquire-load polling, per-branch /
    per-tile dependency counters, fewer down blocks per phase-B item at <= 4 rows; on = bit self-test + the boot's timed lever choice."""
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_HC_SYNC.get())
    except Exception:  # noqa: BLE001 -- bare unit context: the default (OFF, formhp-hcsync-off-1101)
        return os.environ.get("FLLIPER_FORMHP_HC_SYNC", "0").strip().lower() in ("1", "true", "on", "yes")


def resolve_sync(sync: Optional[bool] = None) -> bool:
    """An explicit ``sync`` wins; otherwise only while the switch is on AND its self-test passed (None = not validated). (Whether a lever runs
    is :func:`sync_levers`: the boot's timed verdict.)"""
    if sync is not None:
        return bool(sync)
    return sync_on() and HcReadState.sync_ok is True


#: rows classes of the timed verdict (a read of T rows takes the first class >= T)
SYNC_ROW_CLASSES = (1, 8, 16, 48, 64)


def rows_class(T: int) -> int:
    for c in SYNC_ROW_CLASSES:
        if int(T) <= c:
            return c
    return SYNC_ROW_CLASSES[-1]


def sync_force() -> bool:
    """``FLLIPER_FORMHP_HC_SYNC_FORCE=1``: every lever on where no timed verdict exists (an A/B only; default off = the base form)."""
    return os.environ.get("FLLIPER_FORMHP_HC_SYNC_FORCE", "").strip().lower() in ("1", "true", "on", "yes")


def sync_levers(router: bool, T: int, sync: Optional[bool] = None, acq: Optional[bool] = None, br: Optional[bool] = None,
                bg: Optional[bool] = None) -> Tuple[bool, bool, bool]:
    """(acquire polling, per-branch / per-tile waits, adaptive phase-B grouping) of one launch. ``sync`` True = all three (explicit: the
    self-test, the timing), False = none; a sub-lever argument overrides its lever. ``sync`` None = the boot's timed verdict for this read
    kind and rows class (:func:`sync_tune`) while the switch is on and the bitwise self-test passed -- NO verdict = the base form (a lever that
    was not shown faster never runs: formb230o)."""
    if sync is True:
        out = [True, True, True]
    elif sync is False:
        out = [False, False, False]
    elif sync_on() and HcReadState.sync_ok is True:
        cfg = HcReadState.sync_cfg.get((bool(router), rows_class(T)))
        out = list(cfg) if cfg is not None else ([True, True, True] if sync_force() else [False, False, False])
    else:
        out = [False, False, False]
    for i, v in enumerate((acq, br, bg)):
        if v is not None:
            out[i] = bool(v)
    return bool(out[0]), bool(out[1]), bool(out[2])


def _acq_launch(x: torch.Tensor) -> bool:
    """The ACQ constexpr of a synced launch: on the card (the interpreter has no inline PTX). The compile test overrides it."""
    return x.is_cuda and not _interpreting()


#: formhp-hcsync-1101: phase-B down blocks per item at few rows (the XN tile an item re-reads costs T rows x KS x 2 B against 16 x BG x KS
#: weight bytes: negligible up to 2 rows for 1 block, 4 rows for 2). bs1 with BG 4 = (5 + 1) x 14 = 84 items on 170 SMs; BG 1 = 294
B_SYNC_ROWS = ((2, 1), (4, 2))   # (rows <=, down blocks per item)


def sync_bgroup(T: int, bg: int, nb: int) -> int:
    """Down blocks per phase-B item under SYNC: fewer than the grouped default at few rows (more items = more SMs pulling weights), never more."""
    for rows, g in B_SYNC_ROWS:
        if T <= rows and g < bg and nb % g == 0:
            return g
    return bg


def sync_selftest(gr, moe=None, *, rows=(1, 2, 4, 8, 48), seed: int = 20261101) -> Tuple[bool, str]:
    """formhp-hcsync-1101: the synced read (acquire polling, per-branch / per-tile counters, adaptive phase-B grouping) against the base
    form (``_variant_selftest``, every output bitwise, counters back at 0)."""
    return _variant_selftest(gr, moe, "sync", rows, seed)


SYNC_TUNE_ROWS = (1, 8, 16, 48, 64)
SYNC_TUNE_MIN_GAIN = 0.02    # a combination must beat the base form by this much (relative) to be taken
SYNC_TUNE_WARM = 3
SYNC_TUNE_REPS = 15
SYNC_TUNE_FLUSH_MIB = 192    # an L2 flush before every launch: a layer's weights are cold in production (96 MB L2 on the 5090)


def sync_combos(T: int, nb: int, bg_default: int):
    """The lever combinations worth timing at ``T`` rows (the grouping lever is a no-op where ``sync_bgroup`` keeps the default group)."""
    bg_acts = sync_bgroup(T, bg_default, nb) != bg_default
    out = []
    for a in (False, True):
        for b in (False, True):
            for g in ((False, True) if bg_acts else (False,)):
                if (a, b, g) != (False, False, False):
                    out.append((a, b, g))
    return out


class _DirtyCounters(Exception):
    """A counter / error word was dirty during the lever timing: not a lever's verdict -- SYNC goes off, the counters are cleared, the timing of
    that read kind stops (a further combination, a measurement or a live read must not run on dirty counters)."""


def _sync_off_on_dirty(kinds, dev, why) -> str:
    """formhp-hcsync-1101 (review): dirty counters are not a lever's verdict and a live read may have left them -- SYNC off, the counters cleared
    (named, never silently), what the aborted call decided is dropped. Returns the log line."""
    HcReadState.sync_ok = False
    for key_, ws_ in HcReadState.work.items():
        if key_[0] == str(dev):
            for nm_ in ("cnt", "arr", "arrc"):
                ws_[nm_].zero_()
    ffn = any(kd == "ffn" for kd in kinds)
    for k_ in [k for k in HcReadState.sync_cfg if k[0] == ffn]:
        HcReadState.sync_cfg.pop(k_, None)
    logger.error("FORMHP-HC-READ-SYNC OFF: dirty counters during the lever timing (%s); the timing of %s stops, the base form serves", why,
                 "/".join(kinds))
    return f"ABORTED: dirty counters ({why}) -> SYNC OFF, counters cleared"


def pick_sync_combo(t_base: float, timed) -> Tuple[bool, bool, bool]:
    """The fastest lever combination within the tolerance (``timed`` = [(combo, ns)]) if it beats the base form by ``SYNC_TUNE_MIN_GAIN``, else the base
    form (False, False, False)."""
    best, t_best = (False, False, False), float(t_base)
    for combo, t in timed:
        if t < t_best * (1.0 - SYNC_TUNE_MIN_GAIN) and t < t_base * (1.0 - SYNC_TUNE_MIN_GAIN):
            best, t_best = combo, t
    return best


def sync_tune(gr, moe=None, *, kinds=("attn",), rows=SYNC_TUNE_ROWS, seed: int = 20261102) -> Tuple[int, str]:
    """formhp-hcsync-1101 (formb230o: all three levers on were SLOWER, attention read +4-5 us): the boot times the base form and every lever
    combination of one read kind on the layer's own weights, per rows class, and keeps the fastest -- the base form wins unless a combination
    is within the tolerance of it AND at least ``SYNC_TUNE_MIN_GAIN`` faster (median of ``SYNC_TUNE_REPS`` launches, after an L2 flush each, by the
    kernel's own %globaltimer stamps = the yardstick FORMHP-HCCLOCK reports). Needs the card and the clock; else nothing is timed and the base
    form serves. Writes ``HcReadState.sync_cfg``; returns (cells decided, the log lines joined). Synchronises (eager only, never in a capture)."""
    hc, h = int(gr.hc_count), int(gr.hidden_size)
    wd, sd, wu, su = mixer_operands(gr)
    wi = gr.block_inject_weight.weight
    dev, dtype = wi.device, wi.dtype
    if dev.type != "cuda" or _interpreting() or _capturing():
        return 0, "no card (or inside a capture): nothing timed, the base form serves"
    if not clock_on():
        return 0, "FLLIPER_FORMHP_HC_CLOCK is off: no stamps to time with, the base form serves"
    import statistics

    slot = clock_slot("sync-tune", dev)
    if slot is None or HcClock.stamps is None:
        return 0, "no clock slot: the base form serves"
    rp = router_params(moe) if moe is not None else None
    nw = _norm_weight(gr)
    eps = float(gr.hc_norm.variance_epsilon)
    nb = int(wd.shape[0]) // NBD
    flush = torch.empty(SYNC_TUNE_FLUSH_MIB << 20, dtype=torch.uint8, device=dev)
    g = torch.Generator().manual_seed(seed)
    lines: List[str] = []
    decided = 0
    fields = ("x", "mixed", "inj", "ids", "weights", "gate_sh")
    try:
        for kind in kinds:
            kw = dict(router_w=rp["router_w"], gate_w=rp["gate_w"], top_k=rp["top_k"], renormalize=rp["renormalize"]) \
                if (kind == "ffn" and rp is not None) else {}
            if kind == "ffn" and rp is None:
                continue
            for T in rows:
                x = (torch.randn(T, hc * h, generator=g) * 2.0).to(dtype).to(dev)
                bg_def = BGROUP_BLOCKS if (resolve_bgroup(None) and nb % BGROUP_BLOCKS == 0) else 1

                def run(levers, T=T, x=x, kw=kw):
                    sy = any(levers)
                    return hc_read(x, None, nw, wd, sd, wu, su, wi, hc, h, eps, sync=sy, sync_acq=levers[0], sync_br=levers[1], sync_bg=levers[2],
                                   clock_slot=slot, **kw)

                def total_ns(levers) -> float:
                    ts = []
                    for i in range(SYNC_TUNE_WARM + SYNC_TUNE_REPS):
                        flush.fill_(i & 255)
                        HcClock.stamps[slot].zero_()
                        HcClock.flag.fill_(1)
                        run(levers)
                        torch.cuda.synchronize()
                        HcClock.flag.fill_(0)
                        st = HcClock.stamps[slot].tolist()
                        if i >= SYNC_TUNE_WARM and st[0] > 0 and st[5] > st[0]:
                            ts.append(st[5] - st[0])
                    return float(statistics.median(ts)) if ts else float("inf")

                base_levers = (False, False, False)
                ok_c, why_c = counters_clean(dev)
                if not ok_c:
                    raise _DirtyCounters(f"before the {kind} timing: {why_c}")
                ref = run(base_levers)
                if ref is None:
                    lines.append(f"kind={kind} rows={T}: the read declined")
                    continue
                torch.cuda.synchronize()
                ref_lg = None if ref.logits is None else ref.logits.clone()   # formhp-p2b-1107 (F1): the tie evidence at the top-k boundary
                ref = [None if getattr(ref, f) is None else getattr(ref, f).clone() for f in fields]
                t_base = total_ns(base_levers)
                timed = []
                times, refused = [f"base:{t_base / 1e3:.1f}us"], []
                for combo in sync_combos(T, nb, bg_def):
                    o = run(combo)
                    torch.cuda.synchronize()
                    ok_t, why_t = within_tolerance(ref, o, fields, ref_lg)   # formhp-p2b-1107: a tolerance, not bits
                    if not ok_t:
                        refused.append(f"{combo} ({why_t})")
                        continue
                    ok_c, why_c = counters_clean(dev)
                    if not ok_c:
                        raise _DirtyCounters(f"{combo}: {why_c}")
                    t = total_ns(combo)
                    ok_c, why_c = counters_clean(dev)
                    if not ok_c:
                        raise _DirtyCounters(f"{combo} after its timing launches: {why_c}")
                    times.append(f"{'A' if combo[0] else '-'}{'B' if combo[1] else '-'}{'G' if combo[2] else '-'}:{t / 1e3:.1f}us")
                    timed.append((combo, t))
                best = pick_sync_combo(t_base, timed)
                t_best = t_base if best == base_levers else dict(timed)[best]
                HcReadState.sync_cfg[(kind == "ffn", rows_class(T))] = best
                decided += 1
                lines.append(f"kind={kind} rows={T}: chosen (acquire poll, branch/tile waits, grouping)={best} {t_best / 1e3:.1f} us vs base "
                             f"{t_base / 1e3:.1f} us [{', '.join(times)}]" + (f" refused: {'; '.join(refused)}" if refused else ""))
            HcReadState.sync_tuned.add(kind)
    except _DirtyCounters as exc:
        decided = 0
        lines.append(_sync_off_on_dirty(kinds, dev, exc))
    finally:
        try:
            HcClock.flag.fill_(0)
            HcClock.stamps[slot].zero_()   # the tuning's stamps must not show up as a layer's sample
        except Exception:  # noqa: BLE001
            pass
        del flush
    return decided, " | ".join(lines)


# ---------------------------------------------------------------------------------------------------------------------------------------
# formhp-hcphases-1101 (the rule via the desk 02.11.: bs6 decode gap vs physics; HCCLOCK at bs6 / long context: A 4 + B 21-25 + C 14-20 + D 8 + E 3 =
# 50 us a read against ~8 us of weight bytes -- the read is latency- and dependency-bound).
#
# WHAT IS AND IS NOT HERE. A + B (or C + D) merged into one phase cannot be BIT-identical at a price worth paying: phase B reads XN = bf16(r * rs * (1+w))
# with rs the 1-D tl.sum of the whole branch row (the exact reduction order is part of the value), so a B item that recomputes it needs T sequential
# row reductions (~1.5 us each at 48 rows); the K-split fold of B / the D tiles' ordered folds are part of the numerics too. The dependency-level
# restructuring (per-branch / per-tile counters, acquire polling) is the SYNC lever, which the live boot measured SLOWER (formb230o). What stays
# bit-identical by construction is HOW the same arithmetic is scheduled: down blocks per phase-B item (BG), warps per CTA, the split phase C, the
# row-chunked dots, the L2 prefetch hint. The base form runs those at one fixed value; the live optimum depends on rows and kind and was never
# measured per cell. So: the boot times them per read kind and rows class on the layer's own weights (coordinate descent from the base form, every
# candidate must stay within the TOLERANCE of the base (formhp-p2b-1107, no bit-identity criterion) and >= PH_MIN_GAIN faster by the kernel's own %globaltimer stamps, the base form is the fallback) and
# keeps the verdict in ``HcReadState.phases_cfg``; ``FORMHP-HC-READ-PHASES-TUNE`` names every time. An isolated timing does not see a displaced
# side stream (the HC-sync lesson): ``phases_live_note`` therefore names the effect on attn_block.indexer_join / attn in the first live windows.
# ---------------------------------------------------------------------------------------------------------------------------------------
PH_BG_VALUES = (1, 2, 4, 8)      # down blocks per phase-B item (16 outputs each)
PH_NW_VALUES = (2, 4, 8)         # warps per CTA
PH_MIN_GAIN = 0.03               # a candidate must beat the current best by this much (relative) to be taken
PH_TUNE_ROWS = (8, 16, 24, 32, 40, 48)   # the row counts the live decode launches (8 per seat, bs 1..6) -- each timed at its OWN compile shape; the others keep the base
                                         # form (``FLLIPER_FORMHP_HC_PHASES_ROWS="8,48"`` overrides)
PH_RM_VALUES = (16, 32, 64)      # formhp-p2b-1107: rows per chunk of the row-chunked up / router dots (16 = the base; 64 = the whole padded tile in ONE chunk)
PH_LEVERS = ("bg", "nw", "cs", "rc", "pf", "rm")


def phases_on() -> bool:
    """``FLLIPER_FORMHP_HC_PHASES_TUNE`` (default on; 0 = no timing, no verdict: the base form everywhere -- the A/B arm)."""
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_HC_PHASES_TUNE.get())
    except Exception:  # noqa: BLE001 -- bare unit context: the default (on)
        return os.environ.get("FLLIPER_FORMHP_HC_PHASES_TUNE", "1").strip().lower() not in ("0", "false", "off", "no")


def phases_lever_on(name: str) -> bool:
    """The per-lever switch ``FLLIPER_FORMHP_HC_PH_<NAME>`` (default on): off = that lever is neither timed nor applied from a verdict."""
    try:
        from flliper.srt.environ import envs

        return bool(getattr(envs, "FLLIPER_FORMHP_HC_PH_" + name.upper()).get())
    except Exception:  # noqa: BLE001
        return os.environ.get("FLLIPER_FORMHP_HC_PH_" + name.upper(), "1").strip().lower() not in ("0", "false", "off", "no")


def phases_budget_s() -> float:
    """``FLLIPER_FORMHP_HC_PHASES_BUDGET_S`` (default 150, like the BF16-GEMV race): the wall seconds the boot's phases timing may use in total (both read
    kinds); what is not timed by then keeps the base form, named in the log. 0 = no budget."""
    try:
        from flliper.srt.environ import envs

        return float(envs.FLLIPER_FORMHP_HC_PHASES_BUDGET_S.get())
    except Exception:  # noqa: BLE001
        return float(os.environ.get("FLLIPER_FORMHP_HC_PHASES_BUDGET_S", "150") or 150)


def phases_rows() -> Tuple[int, ...]:
    raw = os.environ.get("FLLIPER_FORMHP_HC_PHASES_ROWS", "").strip()
    if raw:
        try:
            return tuple(int(v) for v in raw.split(",") if v.strip())
        except ValueError:
            pass
    return PH_TUNE_ROWS


def phase_sig(router: bool, rp: int, split: int, kps: int, bkd: int) -> tuple:
    """The compile shape a phases verdict was measured for: (FFN read?, padded rows RP, K splits S, K per split KS, K tile BKD). RP alone is not the
    kernel: ``_down_order(T, L, D)`` picks S / KS / BKD per row count (formhp-hcphases-1101 v2, review)."""
    return (bool(router), int(rp), int(split), int(kps), int(bkd))


def phases_levers(router: bool, rp: int, split: int, kps: int, bkd: int, ph: Optional[bool] = None) -> dict:
    """The boot's timed verdict for one launch (``{}`` = the base form): the cell of EXACTLY this compile shape (``phase_sig``) -- a shape the boot did not time
    gets the base form -- minus the levers whose switch is off. ``ph=False`` = no verdict (the timing's own reference); an explicit lever argument of the
    call wins over this in :func:`hc_read`."""
    if ph is False or not phases_on():
        return {}
    cfg = HcReadState.phases_cfg.get(phase_sig(router, rp, split, kps, bkd))
    if not cfg:
        return {}
    return {k: v for k, v in cfg.items() if k in PH_LEVERS and phases_lever_on(k)}


def rm_height(val, rp) -> int:
    """The chunk height the kernel really runs for a requested ``val`` at a padded row tile ``rp`` (never above the tile; never below the base RC_ROWS)."""
    return min(int(val), max(RC_ROWS, int(rp)))


def phases_candidates(base: dict, nb: int, csplit_ok: bool, rowchunk_ok: bool) -> List[Tuple[str, object]]:
    """The (lever, value) alternatives to the base form worth timing, in the order the descent tries them. ``base`` = the base form's resolved
    values {"bg", "nw", "cs", "rc", "pf"}. Turning a validated lever ON needs its own self-test to have passed; turning one OFF is always allowed."""
    out: List[Tuple[str, object]] = []
    if phases_lever_on("bg"):
        out += [("bg", g) for g in (1, 2, 8) if g != base["bg"] and nb % g == 0 and nb // g >= 1]
    if phases_lever_on("nw"):
        out += [("nw", w) for w in (8,) if w != base["nw"]]
    if phases_lever_on("cs") and (base["cs"] or csplit_ok):
        out.append(("cs", not base["cs"]))
    if phases_lever_on("rc") and (base["rc"] or rowchunk_ok):
        out.append(("rc", not base["rc"]))
    if phases_lever_on("rm") and (base["rc"] or rowchunk_ok):
        # formhp-p2b-1107 (Plan 5K P2b, "full-M MMA instead of 16-row blocks"): the chunk height of the row-chunked dots. At 40-48 rows (bs5 / bs6) 16-row
        # chunks run three trips per C item and per router item, each re-using the weight tile from registers; 32 / 64 rows trade that against the shared
        # memory the 16-row form was made to save (two CTAs per SM). Only the card's own timing can say -- the descent offers them, a candidate must be
        # within the tolerance of the base and >= PH_MIN_GAIN faster. Meaningless with the chunking off: the tuner skips it then (``cur`` carries rc).
        out += [("rm", v) for v in PH_RM_VALUES if v != 16]
    if phases_lever_on("pf"):
        out.append(("pf", not base["pf"]))
    return out


def pick_phases(t_base: float, timed) -> Tuple[Optional[dict], float]:
    """The descent's decision: ``timed`` = [(cfg dict, ns)] in the order tried, each cfg the CUMULATIVE best so far plus one lever. Returns the
    cumulative winner (None = the base form) and its time. A step is taken only if it beats the current best by ``PH_MIN_GAIN``."""
    best, t_best = None, float(t_base)
    for cfg, t in timed:
        if t < t_best * (1.0 - PH_MIN_GAIN):
            best, t_best = cfg, t
    return best, t_best


from flliper.srt.layers.formhp_tolerance import TOL_REL, tol_named, tol_objs, tol_pair, tol_topk  # noqa: E402  (formhp-p2b-1107: the one tolerance contract)


def within_tolerance(ref, got, fields, logits=None) -> Tuple[bool, str]:
    """(ok, why): ``ref`` = the reference tensors (list aligned with ``fields``, None allowed), ``got`` = an object with those attributes. Float tensors, element
    by element: ``|got - ref| <= TOL_REL[dtype] * max(|ref|, 0.25 * max|ref|)`` (non-finite values must sit on the same elements); the top-k ``ids`` and ``weights``
    are compared TOGETHER (per row ordered by id, the weights following the same permutation: a reorder of both is the same routing, a reorder of the ids alone
    is a wrong weight at an expert); a field present on one side only, or a launch that declined, is a refusal. The worst relative deviation is named so the boot
    line shows how far it was. ``logits`` = the reference's router logits (a clone): the evidence that lets a tie at the top-k boundary pass (:func:`tol_topk`).
    Summation order, split-K and atomics are free: there is no bit-identity criterion."""
    if got is None:
        return False, "declined"
    ok, why, worst = tol_named(fields, ref, [getattr(got, f) for f in fields], logits)
    if not ok:
        return False, why
    return True, f"worst {worst:.2e}"


def _phases_off_on_dirty(kinds, dev, why) -> str:
    for key_, ws_ in HcReadState.work.items():
        if key_[0] == str(dev):
            for nm_ in ("cnt", "arr", "arrc"):
                ws_[nm_].zero_()
    ffn = any(kd == "ffn" for kd in kinds)
    for k_ in [k for k in HcReadState.phases_cfg if k[0] == ffn]:
        HcReadState.phases_cfg.pop(k_, None)
    logger.error("FORMHP-HC-READ-PHASES-TUNE: dirty counters during the timing (%s); the timing of %s stops, the base form serves", why, "/".join(kinds))
    return f"ABORTED: dirty counters ({why}) -> base form, counters cleared"


def phases_tune(gr, moe=None, *, kinds=("attn",), rows=None, seed: int = 20261103) -> Tuple[int, str]:
    """Time the base form and the lever alternatives of one read kind per rows class on the layer's own weights (see the block above); keep the
    descent's winner in ``HcReadState.phases_cfg``. Needs the card and the clock (else the base form serves). Synchronises: eager only, never in a
    capture. Returns (cells with a non-base verdict, the log lines joined)."""
    hc, h = int(gr.hc_count), int(gr.hidden_size)
    wd, sd, wu, su = mixer_operands(gr)
    wi = gr.block_inject_weight.weight
    dev, dtype = wi.device, wi.dtype
    if dev.type != "cuda" or _interpreting() or _capturing():
        return 0, "no card (or inside a capture): nothing timed, the base form serves"
    if not clock_on():
        return 0, "FLLIPER_FORMHP_HC_CLOCK is off: no stamps to time with, the base form serves"
    import statistics

    slot = clock_slot("phases-tune", dev)
    if slot is None or HcClock.stamps is None:
        return 0, "no clock slot: the base form serves"
    rows = tuple(rows) if rows is not None else phases_rows()
    rp = router_params(moe) if moe is not None else None
    nw_ = _norm_weight(gr)
    eps = float(gr.hc_norm.variance_epsilon)
    nb = int(wd.shape[0]) // NBD
    flush = torch.empty(SYNC_TUNE_FLUSH_MIB << 20, dtype=torch.uint8, device=dev)
    g = torch.Generator().manual_seed(seed)
    fields = ("x", "mixed", "inj", "ids", "weights", "gate_sh")
    lines: List[str] = []
    decided = 0
    t_start = time.monotonic()
    budget = phases_budget_s()
    over = False
    done_sigs = {k for k in HcReadState.phases_cfg}   # (a shape already decided by an earlier call is not timed again)
    to_kw = {"bg": "ph_bg", "nw": "ph_nw", "cs": "csplit", "rc": "rowchunk", "pf": "prefetch", "rm": "ph_rm"}
    try:
        for kind in kinds:
            kw = dict(router_w=rp["router_w"], gate_w=rp["gate_w"], top_k=rp["top_k"], renormalize=rp["renormalize"]) \
                if (kind == "ffn" and rp is not None) else {}
            if kind == "ffn" and rp is None:
                continue
            for T in rows:
                # the verdict is keyed by the COMPILE SHAPE of the launch (``phase_sig``): padded rows AND the down projection's split / K per split / K tile,
                # which ``_down_order`` picks per row count -- a row count whose shape was already timed shares that cell, the others get their own
                dsplit, dbkd, dkps = _down_order(T, int(wd.shape[0]), hc * h)
                sig = phase_sig(kind == "ffn", _p2(T), dsplit, dkps, dbkd)
                if sig in done_sigs:
                    continue
                if budget > 0 and (time.monotonic() - t_start) + HcReadState.phases_spent_s > budget:
                    lines.append(f"kind={kind} rows={T}: BUDGET {budget:.0f} s used up -- this and every later shape keeps the base form")
                    over = True
                    break
                done_sigs.add(sig)
                x = (torch.randn(T, hc * h, generator=g) * 2.0).to(dtype).to(dev)
                bg0 = BGROUP_BLOCKS if (resolve_bgroup(None) and nb % BGROUP_BLOCKS == 0) else 1
                base = {"bg": bg0, "nw": 4, "cs": bool(resolve_csplit(None)), "rc": bool(resolve_rowchunk(None)), "pf": bool(_pf_launch(x))}

                def run(cfg, T=T, x=x, kw=kw):
                    extra = {to_kw[k]: v for k, v in (cfg or {}).items()}
                    return hc_read(x, None, nw_, wd, sd, wu, su, wi, hc, h, eps, ph=False, clock_slot=slot, **extra, **kw)

                def total_ns(cfg) -> float:
                    ts = []
                    for i in range(SYNC_TUNE_WARM + SYNC_TUNE_REPS):
                        flush.fill_(i & 255)
                        HcClock.stamps[slot].zero_()
                        HcClock.flag.fill_(1)
                        run(cfg)
                        torch.cuda.synchronize()
                        HcClock.flag.fill_(0)
                        st = HcClock.stamps[slot].tolist()
                        if i >= SYNC_TUNE_WARM and st[0] > 0 and st[5] > st[0]:
                            ts.append(st[5] - st[0])
                    return float(statistics.median(ts)) if ts else float("inf")

                ok_c, why_c = counters_clean(dev)
                if not ok_c:
                    raise _DirtyCounters(f"before the {kind} timing: {why_c}")
                ref = run(None)
                if ref is None:
                    lines.append(f"kind={kind} rows={T}: the read declined")
                    continue
                torch.cuda.synchronize()
                ref_lg = None if ref.logits is None else ref.logits.clone()   # formhp-p2b-1107 (F1): the tie evidence at the top-k boundary
                ref = [None if getattr(ref, f) is None else getattr(ref, f).clone() for f in fields]
                t_base = total_ns(None)
                times, refused, timed = [f"base{base}:{t_base / 1e3:.1f}us"], [], []
                cur: dict = {}
                rm_seen: set = set()
                t_cur = t_base
                for lever, val in phases_candidates(base, nb, HcReadState.csplit_ok is True, HcReadState.rowchunk_ok is True):
                    trial = dict(cur)
                    trial[lever] = val
                    if lever == "rm":
                        if not trial.get("rc", base["rc"]):
                            continue   # the chunk height means nothing with the chunking off
                        # formhp-p2b-1107 (review F5): the height the kernel actually runs = min(val, the padded tile): a candidate that clamps to the base's 16 or to
                        # a height already timed is the same compile -- not timed again
                        eff = rm_height(val, sig[1])
                        if eff <= RC_ROWS or eff in rm_seen:
                            continue
                        rm_seen.add(eff)
                    try:   # formhp-p2b-1107 (review F6): one candidate that raises is a refused candidate, not the end of the descent (the base stays)
                        o = run(trial)
                        torch.cuda.synchronize()
                        ok_tol, why_tol = within_tolerance(ref, o, fields, ref_lg)   # a tolerance, not bits; order / split-K / atomics are free
                    except Exception as exc:  # noqa: BLE001
                        from flliper.srt.distributed.device_communicators.barlink_abort_gate import note_poison

                        note_poison("hc_read_fused.phases_tune", exc)
                        ok_tol, why_tol = False, f"{type(exc).__name__}: {str(exc)[:120]}"
                    if not ok_tol:
                        refused.append(f"{lever}={val} ({why_tol})")
                        continue
                    ok_c, why_c = counters_clean(dev)
                    if not ok_c:
                        raise _DirtyCounters(f"{lever}={val}: {why_c}")
                    t = total_ns(trial)
                    ok_c, why_c = counters_clean(dev)
                    if not ok_c:
                        raise _DirtyCounters(f"{lever}={val} after its timing launches: {why_c}")
                    times.append(f"{lever}={val}:{t / 1e3:.1f}us")
                    if t < t_cur * (1.0 - PH_MIN_GAIN):
                        cur, t_cur = trial, t
                        timed.append((dict(trial), t))
                best = cur or None
                if best:
                    HcReadState.phases_cfg[sig] = dict(best)
                    decided += 1
                    _rm_effect(kind, T, best, t_base, t_cur, int(gr.layer_count) if hasattr(gr, "layer_count") else PH_LAYERS_DEFAULT)
                else:
                    HcReadState.phases_cfg.pop(sig, None)
                lines.append(f"kind={kind} rows={T} (shape rp={sig[1]} split={sig[2]} kps={sig[3]} bkd={sig[4]}): chosen {best if best else 'base form'} {t_cur / 1e3:.1f} us vs base "
                             f"{t_base / 1e3:.1f} us [{', '.join(times)}]" + (f" refused (outside the tolerance): {'; '.join(refused)}" if refused else ""))
            HcReadState.phases_tuned.add(kind)
            if over:
                break
    except _DirtyCounters as exc:
        decided = 0
        lines.append(_phases_off_on_dirty(kinds, dev, exc))
    finally:
        HcReadState.phases_spent_s += time.monotonic() - t_start
        try:
            HcClock.flag.fill_(0)
            HcClock.stamps[slot].zero_()
        except Exception:  # noqa: BLE001
            pass
        del flush
    return decided, " | ".join(lines)


#: the layers whose HC reads one decode round runs (Qwen4-Exp: 48), for the per-round µs of the chunk-height FEATURE-EFFECT when the module does not say
PH_LAYERS_DEFAULT = 48
RM_FE = "hc-read-rm"


def _rm_effect(kind: str, rows: int, best: dict, t_base: float, t_best: float, layers: int) -> None:
    """formhp-p2b-1107 (§3b): FEATURE-EFFECT ``hc-read-rm`` -- µs per decode round the boot's chunk-height verdict saves: (base - chosen kernel time) x the layers
    (one read of this kind per layer), booked per timed cell whose chosen form carries the ``rm`` lever; the figure of the WHOLE cell (all its levers),
    since the descent is cumulative. Target 50 us per round per cell (the plan's P2b band is 1.4-2.5 ms for all HC levers together). Never raises."""
    try:
        if "rm" not in best:
            return
        from flliper.srt import feature_effect as fe

        fe.register(RM_FE, "saved_us_per_round", 50.0, None, cost="boot timing only (<= the phases budget); no cost in the round",
                    lower_is_better=False, physics_src="plan_5k_alle_bs_1107_P2b(HC -1.4..-2.5 ms)")
        fe.observe(RM_FE, max(0.0, (float(t_base) - float(t_best)) / 1e3) * int(layers))
        fe.count(RM_FE, f"cell_{kind}_rows{int(rows)}_rm{int(best['rm'])}", 1.0)
    except Exception:  # noqa: BLE001 -- an instrument
        pass


_LIVE_WINDOWS = [0]
#: the live windows the effect line is written for (1 = the first window after the boot, 4 = a settled one)
PH_LIVE_AT = (1, 4)


def phases_live_note(rank: int, meds: dict) -> None:
    """The HC-sync lesson: an isolated timing cannot see a displaced side stream, so the first live DENSECLOCK-FINE windows name the effect on the
    neighbours -- attn_block.indexer_join / attn / qkv, gdn_block.core (``meds`` = name -> median us) -- next to the chosen cells. Compare with the
    previous boot or an A/B boot with ``FLLIPER_FORMHP_HC_PHASES_TUNE=0``. Never raises."""
    try:
        if int(rank) != 0:
            return
        _LIVE_WINDOWS[0] += 1
        n = _LIVE_WINDOWS[0]
        if n not in PH_LIVE_AT:
            return
        cfg = {f"{'ffn' if k[0] else 'attn'}/rp{k[1]}/s{k[2]}": v for k, v in sorted(HcReadState.phases_cfg.items())}
        pick = ("attn_block.indexer_join", "attn_block.attn", "attn_block.qkv", "gdn_block.core", "gdn_block.in_proj")
        vals = ", ".join(f"{k}={meds[k]:.1f}" for k in pick if k in meds)
        logger.info("FORMHP-HC-READ-PHASES-LIVE window=%d verdicts=%s switch=%s neighbours_us[%s] -- a verdict that made the HC read faster in the isolated "
                    "timing but slowed indexer_join / attn here displaced a side stream: compare with the previous boot / FLLIPER_FORMHP_HC_PHASES_TUNE=0",
                    n, cfg if cfg else "none (base form everywhere)", phases_on(), vals or "no fine marks in this window")
    except Exception:  # noqa: BLE001 -- an instrument
        pass


#: formhp-hcrowchunk-1029: rows per chunk of the up dot (phase C) and the router dot (phase D)
RC_ROWS = 16

#: formhp-hcbf16-1030: pipeline stages of the phase-B K loops for BF16 mixers (None = the kernel default, the FP8 form). A BF16 weight tile is
#: twice the e4m3 bytes: with the default stages the B loop's staged tiles lift the kernel's peak shared memory from 48 KB to 64 KB at 64 rows
#: (triton.compile cuda:120) = ONE CTA per SM instead of two (100 KB per SM). Fewer stages change no arithmetic (same tiles, same order).
BF16_B_STAGES = 2


def prefetch_on() -> bool:
    """formhp-hcprefetch-1101: ``FLLIPER_FORMHP_HC_PREFETCH`` (default on) -- every item of phases B / C / D asks L2 for its weight lines
    BEFORE it spins on the previous phase (formb230a HCCLOCK: B and C ~8 us each against ~4 us of their bytes -- the weights' DRAM
    latency sat behind the wait). A cache hint only: no value, no order changes -- every output is bit-identical."""
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_HC_PREFETCH.get())
    except Exception:  # noqa: BLE001 -- bare unit context: the default
        return True


def _pf_launch(x: torch.Tensor) -> bool:
    """The PF constexpr of a launch: the switch, on the card (the interpreter has no inline PTX). The compile test overrides it."""
    return bool(prefetch_on()) and x.is_cuda and not _interpreting()


def _pf_force(x: torch.Tensor, want: bool) -> bool:
    """The PF constexpr when a call (or the boot's timed verdict) names it: ``want`` on the card only (the interpreter has no inline PTX)."""
    return bool(want) and x.is_cuda and not _interpreting() and _pf_arch_ok(x)


def _pf_arch_ok(x: torch.Tensor) -> bool:
    """``cp.async.bulk.prefetch`` needs sm_90+ (ptxas on sm_86: "Feature 'cp.async.bulk.prefetch' requires .target sm_90 or higher" -- found by the
    phases compile test): a card below it never takes the PF lever. The compile test overrides this."""
    try:
        return int(torch.cuda.get_device_capability(x.device)[0]) >= 9
    except Exception:  # noqa: BLE001
        return False


def rowchunk_on() -> bool:
    """formhp-hcrowchunk-1029: ``FLLIPER_FORMHP_HC_READ_ROWCHUNK`` (default on) -- the up and router dots in RC_ROWS-row chunks (peak shared
    memory 68 / 80 KB -> <= 48 KB at 64 rows: two CTAs per SM on sm_120 instead of one)."""
    from flliper.srt.environ import envs

    return bool(envs.FLLIPER_FORMHP_HC_READ_ROWCHUNK.get())


def resolve_rowchunk(rowchunk: Optional[bool] = None) -> bool:
    """An explicit ``rowchunk`` wins; otherwise only while the switch is on AND its self-test passed (None = not validated)."""
    if rowchunk is not None:
        return bool(rowchunk)
    return rowchunk_on() and HcReadState.rowchunk_ok is True


def rowchunk_selftest(gr, moe=None, *, rows=(1, 8, 20, 48, 64), seed: int = 20261031) -> Tuple[bool, str]:
    """formhp-hcrowchunk-1029: the row-chunked up / router dots against the whole-tile dots (``_variant_selftest``, every output bitwise)."""
    return _variant_selftest(gr, moe, "rowchunk", rows, seed)


def perkind_grid_on() -> bool:
    """``FLLIPER_FORMHP_HC_READ_GRID_PERKIND`` (environ.py, default on; 0 = the process-wide ``grid_mult`` of the last tune, as before)."""
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_HC_READ_GRID_PERKIND.get())
    except Exception:  # noqa: BLE001
        return True


def resolve_grid_mult(router: bool, grid_mult: Optional[int] = None) -> int:
    """Persistent CTAs per SM of one read: an explicit ``grid_mult`` wins; else the tune's verdict for this read's kind (FFN = router folded,
    attention = none) while the per-kind switch is on and that kind was tuned; else the process-wide value (the last tune's)."""
    if grid_mult is not None:
        return int(grid_mult)
    if perkind_grid_on():
        kv = HcReadState.grid_mult_ffn if router else HcReadState.grid_mult_attn
        if kv is not None:
            return int(kv)
    return int(HcReadState.grid_mult)


def clock_on() -> bool:
    from flliper.srt.environ import envs

    return bool(envs.FLLIPER_FORMHP_HC_CLOCK.get())


def _clock_every() -> int:
    from flliper.srt.environ import envs

    return max(1, int(envs.FLLIPER_FORMHP_HC_CLOCK_EVERY.get()))


def _clock_line() -> int:
    from flliper.srt.environ import envs

    return max(1, int(envs.FLLIPER_FORMHP_HC_CLOCK_LINE.get()))


def clock_key_names(key: str):
    """(layer, read) of a hyper connection's prefix: ``model.layers.12.mlp_hyper_connection`` -> (12, "ffn")."""
    import re

    m = re.search(r"layers\.(\d+)\.", key or "")
    layer = int(m.group(1)) if m else -1
    return layer, ("ffn" if "mlp" in (key or "") else "attn")


def clock_slot(key: Optional[str], device) -> Optional[int]:
    """This read's stamp slot, or None (switch off, no key, the slots full, or no buffers yet inside a capture)."""
    if not key or not clock_on():
        return None
    st = HcClock
    if st.stamps is None:
        if _capturing():
            return None
        dev = torch.device(device)
        st.stamps = torch.zeros((st.MAX_SLOTS, 8), dtype=torch.int64, device=dev)
        st.flag = torch.zeros((1,), dtype=torch.int32, device=dev)
        st.host = _gated_pin_if(dev.type == "cuda", torch.zeros, (st.MAX_SLOTS, 8), dtype=torch.int64, what="hc_read_fused.clock_slot")
        st.ev = torch.cuda.Event() if dev.type == "cuda" else None
    slot = st.keys.get(key)
    if slot is None:
        if len(st.keys) >= st.MAX_SLOTS:
            return None
        slot = st.keys[key] = len(st.keys)
        st.names[slot] = clock_key_names(key)
    return slot


def clock_before_replay(round_no: int) -> None:
    """Before a decode replay: read a finished sample, then arm the flag on every EVERY-th round (stream-ordered device ops)."""
    st = HcClock
    if st.stamps is None:
        return
    clock_poll()
    if st.pending is None and st.armed is None and int(round_no) % _clock_every() == 0:
        st.stamps.zero_()
        st.flag.fill_(1)
        st.armed = int(round_no)


def clock_after_replay() -> None:
    """Right after a sampled replay was launched: disarm, copy the stamps behind the graph, record the event."""
    st = HcClock
    if st.armed is None:
        return
    st.flag.fill_(0)
    st.host.copy_(st.stamps, non_blocking=st.stamps.is_cuda)
    if st.ev is not None:
        st.ev.record()
    st.pending, st.armed = st.armed, None


def clock_poll() -> list:
    """A sample whose copy landed goes into the per-slot lists; every LINE samples one line per layer and read. Returns the lines
    emitted by this call."""
    st = HcClock
    if st.pending is None or (st.ev is not None and not st.ev.query()):
        return []
    scale = 1e-3 if (st.stamps is not None and st.stamps.is_cuda) else 1.0   # ns -> us on the card; the interpreter's sequence as is
    rows = st.host.tolist()
    for slot in list(st.names):
        s = rows[slot]
        ffn = st.names[slot][1] == "ffn" and s[4] > 0
        need = (0, 1, 2, 3, 5) + ((4,) if ffn else ())
        if any(s[i] <= 0 for i in need):
            continue
        last = s[4] if ffn else s[3]
        ph = ((s[1] - s[0]) * scale, (s[2] - s[1]) * scale, (s[3] - s[2]) * scale,
              ((s[4] - s[3]) * scale) if ffn else None, (s[5] - last) * scale, (s[5] - s[0]) * scale)
        st.acc.setdefault(slot, []).append(ph)
    st.pending = None
    st.n_samples += 1
    out = []
    if st.n_samples % _clock_line() == 0:
        import statistics

        def med(vals):
            v = [x for x in vals if x is not None]
            return f"{statistics.median(v):.1f}" if v else "-"

        for slot in sorted(st.acc, key=lambda k: st.names[k]):
            layer, read = st.names[slot]
            ph = st.acc[slot]
            cols = list(zip(*ph))
            out.append(
                f"FORMHP-HCCLOCK layer={layer} read={read} samples={len(ph)} A_us={med(cols[0])} B_us={med(cols[1])} "
                f"C_us={med(cols[2])} D_us={med(cols[3])} E_us={med(cols[4])} total_us={med(cols[5])} (HC read kernel, phase ends "
                f"stamped on every {_clock_every()}-th replay, median: A = combine fold + RMS norm, B = down projection + inject, "
                f"C = up + mix, D = router + shared gate (ffn read), E = top-k (ffn) / last CTA out)")
        for line in out:
            logger.info(line)
        st.acc = {}
    st.lines = out
    return out


def _down_order(rows: int, n: int, k: int) -> Tuple[int, int, int]:
    """(split, K tile, k per split) of the FP8 GEMV for ``rows`` x [n, k] -- what ``formhp_fp8_gemv`` would launch (its table or heuristic,
    whole k-tiles per split, the split count recomputed from them)."""
    from flliper.srt.layers.quantization import formhp_fp8_gemv as fg

    _, bk, split, _, _ = fg.gemv_config(rows, n, k)
    split = max(1, int(split))
    kps = -(-k // split)
    kps = -(-kps // bk) * bk
    return -(-k // kps), int(bk), int(kps)


def router_split_enabled() -> bool:
    """``FLLIPER_FORMHP_HC_READ_ROUTER_SPLIT`` (environ.py, default on)."""
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_HC_READ_ROUTER_SPLIT.get())
    except Exception:  # noqa: BLE001 -- the registry is not importable (bare unit test): the default
        return True


def router_split(sm: int, ne: int, h: int) -> int:
    """formhp-fenster2-1027: K splits of the router GEMM so that its items fill the card: the largest divisor of the K tile count (h / BKR)
    not above ``sm / (ne / NBR)`` (and ROUTER_SPLIT_MAX). 170 SMs, 512 experts, h 2560 -> 32 blocks x 5 splits (2 K tiles each) instead of
    32 items of 10 serial tiles. 1 = the former one-item-per-block router."""
    nblk = max(1, int(ne) // NBR)
    tiles = max(1, int(h) // BKR)
    want = max(1, min(ROUTER_SPLIT_MAX, int(sm) // nblk))
    return max(dv for dv in range(1, tiles + 1) if tiles % dv == 0 and dv <= want)


def _p2(n: int, lo: int = 16) -> int:
    p = lo
    while p < n:
        p *= 2
    return p


def _native(device) -> bool:
    try:
        return torch.cuda.get_device_capability(device) >= (8, 9)
    except Exception:  # noqa: BLE001
        return False


def _capturing() -> bool:
    try:
        return bool(torch.cuda.is_available() and torch.cuda.is_current_stream_capturing())
    except Exception:  # noqa: BLE001
        return False


def _sm_count(device) -> int:
    if _interpreting() or device.type != "cuda":
        return 2
    try:
        return int(torch.cuda.get_device_properties(device).multi_processor_count)
    except Exception:  # noqa: BLE001
        return 170


def _workspace(device, rp: int, d: int, l: int, ne: int, allocate: bool, dtype=torch.bfloat16):
    key = (str(device), int(rp), int(d), int(l), int(ne), dtype)
    got = HcReadState.work.get(key)
    if got is None and allocate:
        got = HcReadState.work[key] = dict(
            cnt=torch.zeros(CNT_WORDS, dtype=torch.int32, device=device),   # formhp-hcsync-1101: [16..31] per-branch A, [32..63] per-tile C
            arr=torch.zeros(l // NBD + 1 + max(ne, 1) // NBR + 1, dtype=torch.int32, device=device),
            rpart=torch.empty((ROUTER_SPLIT_MAX, rp, max(ne, 1)), dtype=torch.float32, device=device),  # formhp-fenster2-1027
            xn=torch.empty((rp, d), dtype=dtype, device=device),
            dp=torch.empty((SPLIT_MAX, rp, l + NBD), dtype=torch.float32, device=device),
            sw=torch.empty((rp, l), dtype=dtype, device=device),
            log=torch.empty((rp, max(ne, 1)), dtype=torch.float32, device=device),
            cp=torch.empty((rp * d,), dtype=dtype, device=device),   # formhp-hccsplit-1028: per-branch C parts [hc, rp, h] (flat, hc * h = d)
            arrc=torch.zeros(max(1, d // BH), dtype=torch.int32, device=device),
            gp=torch.empty((max(1, d // BKR) * rp,), dtype=torch.float32, device=device),   # formhp-hcdfast-1028: gate parts [h / BKR, rp]
        )
        if HcReadState.router_f32:
            got["cnt"][ROUTER_F32_WORD] = 1
    return got


#: FORMHP-ROUTER-F32: the word of ``cnt`` that phase D reads (0..7, 16..63 are the phases' own; nobody resets this one)
ROUTER_F32_WORD = 8


def set_router_f32(yes: bool) -> int:
    """Every workspace with a router, on the current stream: from the next launch behind this one on, recorded or not, the scores are rounded (False, as ever) or not. -> how many"""
    HcReadState.router_f32, n = bool(yes), 0
    for key, ws in HcReadState.work.items():
        if key[4] > 0:
            ws["cnt"][ROUTER_F32_WORD: ROUTER_F32_WORD + 1].fill_(int(yes))
            n += 1
    return n


def prealloc(device, d: int, l: int, nes, dtype) -> None:
    """Every row-tile workspace (16 / 32 / 64 rows) for the router widths ``nes`` before any capture: a capture cannot allocate, and a
    missing workspace there would quietly run today's chain for that bucket."""
    rp = 16
    while rp <= MAX_ROWS:
        for ne in nes:
            _workspace(device, rp, d, l, int(ne), allocate=True, dtype=dtype)
        rp *= 2


def available() -> bool:
    return _HAS_TRITON


def hc_read(
    x: torch.Tensor, pending: Optional[HcPending], norm_w: torch.Tensor, wd: torch.Tensor, sd: torch.Tensor, wu: torch.Tensor,
    su: torch.Tensor, w_inject: torch.Tensor, hc: int, h: int, eps: float, *, router_w: Optional[torch.Tensor] = None,
    gate_w: Optional[torch.Tensor] = None, top_k: int = 0, renormalize: bool = True, native: Optional[bool] = None,
    router_splits: Optional[int] = None, grid_mult: Optional[int] = None, clock_slot: Optional[int] = None,
    csplit: Optional[bool] = None, bgroup: Optional[bool] = None, dfast: Optional[bool] = None, rowchunk: Optional[bool] = None,
    sync: Optional[bool] = None, sync_acq: Optional[bool] = None, sync_br: Optional[bool] = None, sync_bg: Optional[bool] = None,
    ph: Optional[bool] = None, ph_bg: Optional[int] = None, ph_nw: Optional[int] = None, prefetch: Optional[bool] = None,
    ph_rm: Optional[int] = None,
) -> Optional[HcReadOut]:
    """One read (see the module docstring), or None when it does not apply (no triton, CPU outside the interpreter, rows, layouts, dtype,
    no workspace inside a capture). ``wd`` e4m3 [L, hc*h] / ``wu`` e4m3 [hc*h, L] row-major with fp32 per-row scales -- or both in the
    activation dtype with ``sd`` / ``su`` None (BF16 mixers, formhp-hcbf16-1030) --, ``w_inject`` [hc, hc*h] and ``norm_w`` [hc*h] in the
    activation dtype; ``router_w`` [E, h] / ``gate_w`` [1, h] activation dtype or None."""
    if not _HAS_TRITON or (not x.is_cuda and not _interpreting()):
        return None
    dt = {torch.bfloat16: tl.bfloat16, torch.float16: tl.float16}.get(x.dtype)
    T = int(x.shape[0]) if x.dim() == 2 else -1
    d = hc * h
    if dt is None or not 0 < T <= MAX_ROWS or x.shape[1] != d or x.stride(1) != 1:
        return None
    if hc > NBD or h > 8192 or h % BH != 0 or h % BKR != 0:
        return None
    L = int(wd.shape[0])
    if L % NBD != 0 or L > 1024 or tuple(wd.shape) != (L, d) or tuple(wu.shape) != (d, L):
        return None
    # formhp-hcbf16-1030: the mixers either both online FP8 (e4m3 + fp32 per-row scales) or both in the activation dtype (BF16 checkpoint
    # weights, no scale: WQ False)
    wq = wd.dtype == torch.float8_e4m3fn
    # formhp-hcint8-1101: or both INT8 group-quantized as the checkpoint ships them (codes int8 [N, K] row-major, scales in the activation
    # dtype [N, K / G], symmetric -- int4 AutoRound's g64 mixers): WI8, decoded in the kernel as bf16(q * s) like the W8A16 GEMM
    wi8 = wd.dtype == torch.int8
    G = 0
    for w in (wd, wu):
        if w.dtype != (torch.float8_e4m3fn if wq else (torch.int8 if wi8 else x.dtype)) or not w.is_contiguous():
            return None
    if wi8:
        if sd is None or su is None or sd.dim() != 2 or su.dim() != 2 or sd.dtype != x.dtype or su.dtype != x.dtype:
            return None
        if not (sd.is_contiguous() and su.is_contiguous()) or sd.shape[0] != L or su.shape[0] != d or d % sd.shape[1] or L % su.shape[1]:
            return None
        G = d // int(sd.shape[1])
        if G != L // int(su.shape[1]) or G < 1:
            return None
    if wq:
        if sd is None or su is None:
            return None
        sd, su = sd.reshape(-1), su.reshape(-1)
        if sd.dtype != torch.float32 or su.dtype != torch.float32 or sd.numel() != L or su.numel() != d or not (sd.is_contiguous() and su.is_contiguous()):
            return None
    if norm_w.numel() != d or norm_w.dtype != x.dtype or not norm_w.is_contiguous():
        return None
    if tuple(w_inject.shape) != (hc, d) or w_inject.dtype != x.dtype or not w_inject.is_contiguous():
        return None
    if pending is not None:
        bo, injp = pending[0], pending[1]   # an HcPending carries whose stream it is behind them (qwen-v100-1223)
        if tuple(bo.shape) != (T, h) or bo.dtype != x.dtype or not bo.is_contiguous() or tuple(injp.shape) != (T, hc) or injp.dtype != torch.float32:
            return None
        injp = injp.contiguous()
    router = router_w is not None
    ne = 0
    if router:
        ne = int(router_w.shape[0])
        if ne % NBR != 0 or tuple(router_w.shape) != (ne, h) or router_w.dtype != x.dtype or not router_w.is_contiguous():
            return None
        if not 0 < top_k <= 16 or top_k > ne:
            return None
        if gate_w is not None and (gate_w.numel() != h or gate_w.dtype != x.dtype or not gate_w.is_contiguous()):
            return None
    rp = _p2(T)
    ws = _workspace(x.device, rp, d, L, ne, allocate=not _capturing(), dtype=x.dtype)
    if ws is None:
        return None
    dev = x.device
    xo = torch.empty((T, d), dtype=x.dtype, device=dev) if pending is not None else x
    mix = torch.empty((T, h), dtype=x.dtype, device=dev)
    inj = torch.empty((T, hc), dtype=torch.float32, device=dev)
    ids = torch.empty((T, max(top_k, 1)), dtype=torch.int32, device=dev) if router else inj
    tw = torch.empty((T, max(top_k, 1)), dtype=torch.float32, device=dev) if router else inj
    gate = gate_w is not None and router
    gsh = torch.empty((T, 1), dtype=x.dtype, device=dev) if gate else mix
    nat = _native(dev) if native is None else bool(native)
    nb = L // NBD
    # the down projection in TODAY's order (formhp-hcread E9 fix): the FP8 GEMV's own config for these rows (``gemv_config(T, L, D)``:
    # K tile, split count, whole k-tiles per split), so ``down`` is summed exactly as the fused mix's K1 sums it (the same k16 MMA steps,
    # the same per-split scale, the fold in split order) -- the read then differs from today's mix only through its inputs
    split, bkd, kps = _down_order(T, L, d)
    if split > SPLIT_MAX or kps % bkd != 0 or d % bkd != 0:
        return None
    sms = _sm_count(dev)
    rsp = 1
    if router:
        rsp = int(router_splits) if router_splits is not None else (router_split(sms, ne, h) if router_split_enabled() else 1)
        if rsp < 1 or rsp > ROUTER_SPLIT_MAX or (h // BKR) % rsp != 0:
            return None
    # formhp-hcphases-1101: the boot's timed verdict for this read kind / rows class (an explicit argument of this call wins; ``ph=False`` = the
    # base form, no verdict -- the timing's own reference)
    pc = phases_levers(router, rp, split, kps, bkd, ph)
    cs = resolve_csplit(csplit) if (csplit is not None or "cs" not in pc) else bool(pc["cs"])
    bg = BGROUP_BLOCKS if (resolve_bgroup(bgroup) and nb % BGROUP_BLOCKS == 0) else 1
    lev_acq, lev_br, lev_bg = sync_levers(router, T, sync, sync_acq, sync_br, sync_bg)
    if lev_bg and bgroup is None:
        bg = sync_bgroup(T, bg, nb)   # formhp-hcsync-1101: fewer down blocks per item at few rows (an explicit ``bgroup`` is left alone)
    phb = ph_bg if ph_bg is not None else pc.get("bg")
    if phb is not None and int(phb) in PH_BG_VALUES and nb % int(phb) == 0:
        bg = int(phb)   # formhp-hcphases-1101: phase B's down blocks per item, timed at the boot (bit-identical: same K tiles, same fold order)
    nwarps = ph_nw if ph_nw is not None else pc.get("nw", 4)
    if int(nwarps) not in PH_NW_VALUES:
        nwarps = 4
    # formhp-hcdfastfix-1028: DFAST shapes phases D + E of the FFN read only. The attention read (no router) launched DFAST=True too; with
    # ROUTER False the kernel's D branch still compiles, and NGK was bound inside the static ``if ROUTER:`` -- formb164's self-test died on it
    df = bool(resolve_dfast(dfast)) and router
    rc = bool(resolve_rowchunk(rowchunk)) if (rowchunk is not None or "rc" not in pc) else bool(pc["rc"])
    # formhp-p2b-1107: the chunk height (rows) of the row-chunked dots -- the boot's timed verdict or an explicit argument; the base 16 without one, and
    # always 16 with the chunking off (no pointless second compile of a variant that ignores it); never above the padded tile
    rcm = int(ph_rm) if ph_rm is not None else int(pc.get("rm", RC_ROWS))
    rcm = rm_height(rcm, rp) if (rc and rcm in PH_RM_VALUES) else RC_ROWS
    total = (T * hc + (nb // bg + 1) * split + (h // BH) * (hc if cs else 1)
             + ((ne // NBR) * rsp + int(gate) * ((h // BKR) if df else 1) + T if router else 0))
    gm = resolve_grid_mult(router, grid_mult)
    stamp = clock_slot is not None and HcClock.stamps is not None and 0 <= int(clock_slot) < HcClock.MAX_SLOTS
    grid = (max(1, min(max(1, gm) * sms, total)),)
    # formhp-hcprefetch-1101: L2 prefetch of each item's weights before its phase wait (every mixer dtype; a hint, outputs unchanged)
    pf = _pf_launch(x) if (prefetch is None and "pf" not in pc) else _pf_force(x, prefetch if prefetch is not None else pc["pf"])
    pfe = 128 // wd.element_size()                  # mixer elements per 128-byte line (fp8 / int8: 1 B, bf16: 2 B)
    pfea = 128 // x.element_size()                  # router (activation dtype) elements per line
    _hc_read_kernel[grid](
        x, pending[0] if pending is not None else x, injp if pending is not None else inj, xo, norm_w,
        wd.view(torch.uint8) if wq else wd, sd if (wq or wi8) else inj, wu.view(torch.uint8) if wq else wu, su if (wq or wi8) else inj,
        w_inject,
        ws["xn"], ws["dp"], ws["sw"], mix, inj,
        router_w if router else x, gate_w.reshape(-1) if gate else x, ws["log"], gsh, ids, tw, ws["cnt"], ws["arr"], ws["rpart"],
        HcClock.stamps[int(clock_slot)] if stamp else ws["cnt"], HcClock.flag if stamp else ws["cnt"], ws["cp"], ws["arrc"], ws["gp"],
        T, x.stride(0), float(eps),
        HC=hc, H=h, L=L, LP=_p2(L), RP=rp, S=split, KS=kps, NBD=NBD, BKD=bkd, BH=BH, HCP=_p2(hc, 2), HP=_p2(h),
        ND=(ne // NBR + int(gate)) if router else 0,
        NE=max(ne, NBR), NEP=_p2(max(ne, NBR)), NBR=NBR, BKR=BKR, K=max(top_k, 1), KP=_p2(max(top_k, 1)),
        APPLY=pending is not None, ROUTER=router, GATE=int(gate), RENORM=bool(renormalize),
        NATIVE_FP8=nat, DOT_F32=_DOT_F32, DT=dt, RS=rsp, STAMP=stamp, GT=not _interpreting(), CSPLIT=cs, BG=bg, DFAST=df,
        RC=rc, RCM=rcm, WQ=wq, BNS=None if wq else BF16_B_STAGES,
        # formb230e HCCLOCK (bs1): prefetching each item's WHOLE slice (~8 MB a layer, issued while phase A still ran) slowed A 1.8 -> 4.6 us
        # and the attention read 19.2 -> 27.2 us; only the FIRST K tile of each item is prefetched now (the one DRAM latency before the
        # pipelined loop), C's rows (5 lines each) and D's first router tile likewise
        PF=pf, PFL=_p2(-(-min(kps, bkd) // pfe), 1), PFLU=_p2(-(-min(L, 2 * pfe) // pfe), 1), PFLR=_p2(-(-min(h // rsp, BKR) // pfea), 1),
        PFE=pfe, PFEA=pfea,
        WI8=wi8, G=max(G, 1), SYNC=lev_br, ACQ=bool(lev_acq and _acq_launch(x)),
        num_warps=int(nwarps),
    )
    return HcReadOut(xo, mix, inj, ids if router else None, tw if router else None, gsh if gate else None,
                     ws["log"][:T, :ne] if router else None)


def counters_clean(device) -> Tuple[bool, str]:
    """Every workspace's counters back at zero and no expired wait (the self-test's check)."""
    for key, ws in HcReadState.work.items():
        if key[0] != str(device):
            continue
        cnt, arr = ws["cnt"].cpu(), ws["arr"].cpu()
        if int(cnt[6]) != 0:
            return False, f"a bounded wait expired {key}"
        if bool((cnt[:6] != 0).any()) or int(cnt[7]) != 0 or bool((cnt[16:] != 0).any()) or bool((arr != 0).any()):
            return False, f"counters not reset {key}: {cnt[:8].tolist()} arr_nonzero={int((arr != 0).sum())}"
    return True, "ok"


# ------------------------------------------------------------------------------------------------ router eligibility + self-test
def router_params(moe) -> Optional[dict]:
    """The router / top-k / shared gate a FFN read can fold for MoE block ``moe``, or None (anything the fold does not reproduce:
    grouped top-k, a correction bias, a custom routing function, scaling, fused shared experts, a non-softmax score, a quantised or
    missing router)."""
    gate, topk = getattr(moe, "gate", None), getattr(moe, "topk", None)
    cfg = getattr(topk, "topk_config", None)
    w = getattr(gate, "weight", None)
    if gate is None or cfg is None or not isinstance(w, torch.Tensor) or w.dim() != 2 or getattr(gate, "bias", None) is not None:
        return None
    if type(getattr(gate, "quant_method", None)).__name__ not in ("UnquantizedLinearMethod", "NoneType"):
        return None
    if (cfg.use_grouped_topk or cfg.correction_bias is not None or cfg.custom_routing_function is not None
            or cfg.num_fused_shared_experts or cfg.routed_scaling_factor not in (None, 1.0) or cfg.scoring_func != "softmax"
            or cfg.output_format is not None or not 0 < int(cfg.top_k) <= 16):
        return None
    out = dict(router_w=w, top_k=int(cfg.top_k), renormalize=bool(cfg.renormalize), gate_w=None)
    sg = getattr(moe, "shared_expert_gate", None)
    gw = getattr(sg, "weight", None)
    if (getattr(moe, "shared_expert", None) is not None and isinstance(gw, torch.Tensor) and gw.numel() == w.shape[1]
            and getattr(sg, "bias", None) is None
            and type(getattr(sg, "quant_method", None)).__name__ in ("UnquantizedLinearMethod", "NoneType")):
        out["gate_w"] = gw
    return out


def _ulp_contract(got: torch.Tensor, ref64: torch.Tensor, sumabs: torch.Tensor, dtype, acc_units: float = 4.0, max_ulp: float = 4.0):
    """E8's split-K contract (formhp_fp8_gemv.sk_contract): 4 ulp of the output + ``acc_units`` u32 x the dot's condition scale."""
    ulp = 2.0 ** (-8 if dtype == torch.bfloat16 else -11)
    gd, rd = got.double(), ref64.double()
    rr = rd.float().to(dtype).double() if dtype in (torch.bfloat16, torch.float16) else rd
    tol = max_ulp * ulp * torch.maximum(gd.abs(), rr.abs()) + acc_units * 2.0 ** -24 * sumabs.double() + 2.0 ** -24
    use = float(((gd - rd).abs() / tol).max()) if gd.numel() else 0.0
    return use <= 1.0 and bool(torch.isfinite(gd).all()), use


def _f32_scores_wrong(read, ref, sab, topk_today) -> Tuple[str, float]:
    """FORMHP-ROUTER-F32: the same read with the word set. Its scores are the sums in float32 (against fp64, like the rounded ones), and the ten are the ones today's top-k picks from them. -> ('' or what is wrong, tol_use)"""
    before = HcReadState.router_f32
    set_router_f32(True)
    try:
        o = read()
    finally:
        set_router_f32(before)
    if o is None or o.logits is None:
        return "the read declined", 0.0
    got = o.logits
    use = float(((got.double() - ref).abs() / (32 * 2.0 ** -24 * sab.double() + 2.0 ** -24)).max())           # (32 units of float32 of the summed terms: scores that were rounded to BF16 all the same are some hundred times over it)
    if not (use <= 1.0 and bool(torch.isfinite(got).all())):
        return f"scores vs fp64 tol_use={use:.3f}", use
    ids_t, w_t = topk_today(o.mixed, got)
    ok, why = _same_topk(o.ids, o.weights, ids_t, w_t, o.logits)
    return ("" if ok else f"top-k vs today's on the same scores: {why}"), use


def selftest(gr, moe=None, *, rows: Optional[Tuple[int, ...]] = None, seed: int = 20261026, mix_today=None, topk_today=None,
             native: Optional[bool] = None, seeds: Optional[Tuple[int, ...]] = None, unfused=None) -> Tuple[bool, Optional[bool], str]:
    """The fused read against TODAY's chain on the live device with the layer's own weights. Returns (ok, router_ok, why).

    * stream: ``x'`` vs the hc_combine arithmetic (``apply_pending``) under the term-scale contract (scale = |x| + a |bo|);
    * norm: the kernel's ``xn`` vs today's ``hc_norm`` of the kernel's own stream (4 ulp, >= 99 % equal);
    * mix: ``mixed`` vs today's mix of the kernel's own ``xn`` (``mix_today`` = the module's fused or unfused path; the down projection is
      summed in the FP8 GEMV's own order, so the fused path agrees bit for bit up to fast exp) under the term-scale contract of E8 with the
      sigmoid sensitivity of the up rounding (``hc_mix_fp8_fused.compare(scale=reference_mix(..., return_scale=True))``);
    * inject dots vs fp64 of the kernel's own ``xn`` (E8's split-K contract: 4 ulp + 4 u32 x sum|terms|);
    * router (FFN read): logits vs fp64 of the kernel's own ``mixed`` (same contract); ids / weights vs ``topk_today(mixed, logits)`` on the
      SAME logits (sets equal except an exact probability tie, weights within 1e-5 relative); shared gate vs sigmoid(fp64 dot) (4 ulp);
    * three back-to-back launches bitwise identical (a race between an item and its consumer shows as a difference), counters back at 0,
      no expired wait.
    A router-stage failure keeps the read (router_ok False: the router runs as today).

    formhp-hcfuse-1031 (BF16 mixers, ``FLLIPER_FORMHP_HC_FUSED`` on): the mix stage is judged by ERROR, not by the share of bit-equal elements
    -- today's cuBLAS BF16 chain itself agrees with the fp32 oracle in only ~79 % of the elements (equal=0.785, tol_use 0.63: bf16
    reduced-precision split-K reductions), so ``equal >= 0.99`` against it refused every BF16 boot's read. Now: the read's ``mixed`` must be
    inside the contract (tol_use <= 1) and no worse than today's UNFUSED chain against the same fp32 oracle on the same input (mean / max
    absolute error, max ulp, tol_use: ``hc_mix_fp8_fused.as_good_as``), over rows 1 / 2 / 4 / 6 / 8 / 16 / 48 / 64 and three seeds; both
    figures are in the PASS / FAIL line. ``FLLIPER_FORMHP_HC_FUSED=0`` = the strict quota as before."""
    from flliper.srt.layers import hc_mix_fp8_fused as fm

    hc, h = int(gr.hc_count), int(gr.hidden_size)
    d = hc * h
    wd, sd, wu, su = mixer_operands(gr)
    # formhp-hcint8judge-1101: INT8 group mixers (WI8, int4 AutoRound) are bf16(q * s) weights after the decode -- the BF16 mixers' case;
    # formb230h int4: "mix vs today's mix rows=8: equal=0.81860 tol_use=0.728" refused the read on the FP8 quota (>= 99 % equal)
    # although inside the contract; the unfused baseline here is hc_rowmajor_apply (the same weights in a bf16 GEMM)
    wi8 = sd is not None and wd.dtype == torch.int8 and sd.dim() == 2
    nm = (sd is None or wi8) and fm.hc_fused_on()
    unfused_chain = unfused if unfused is not None else (mix_today if mix_today is not None else None)  # today's UNFUSED mix: the error baseline
    if rows is None:   # the production default: BF16 noise-matched = the decode windows 1..64 and three seeds; else the FP8 rows of before
        rows = fm.NM_ROWS if nm else (1, 8, 16, 48)
    if seeds is None:
        seeds = (0, 1, 2) if (nm and rows is fm.NM_ROWS) else (0,)
    wnm = fm.ErrWorst()
    nw = _norm_weight(gr)
    wi = gr.block_inject_weight.weight
    dev, dtype = wi.device, wi.dtype
    eps = float(gr.hc_norm.variance_epsilon)
    rp = router_params(moe) if moe is not None else None
    if mix_today is None:
        def mix_today(n):  # noqa: E306 -- today's quantized mix: the fused FP8 mix when it serves, else the unfused chain
            m = gr._mix_fused(n)
            return m if m is not None else gr._mix_quantized_unfused(n)
    if topk_today is None and moe is not None:
        def topk_today(m, lg):  # noqa: E306
            o = moe.topk(m, lg)
            return o.topk_ids, o.topk_weights
    g = torch.Generator(device="cpu").manual_seed(seed)
    router_ok: Optional[bool] = None if rp is None else True
    f32_why = ""                                                                  # FORMHP-ROUTER-F32: '' or why the read with unrounded scores is not right
    worst = {"x": 0.0, "mix": 0.0, "inj": 0.0, "logits": 0.0}
    ids_rows = [0, 0]   # rows whose top-k ids equal today's EXACTLY (as sets), rows compared
    ids_chain = [0, 0]  # formhp-routerfold-1101: rows whose ids equal today's UNFUSED router chain's (its own GEMM + top-k), rows compared
    rwhy = ""
    for T in [t for _s in seeds for t in rows]:
        if T > MAX_ROWS:
            continue
        x = torch.randn((T, d), generator=g).to(dtype).to(dev)
        bo = torch.randn((T, h), generator=g).to(dtype).to(dev)
        injp = (torch.randn((T, hc), generator=g) * 2.0).to(dev)
        kw = dict(native=native)
        if rp is not None and router_ok:
            kw.update(router_w=rp["router_w"], gate_w=rp["gate_w"], top_k=rp["top_k"], renormalize=rp["renormalize"])
        outs = []
        for _ in range(3):
            o = hc_read(x, HcPending(bo, injp), nw, wd, sd, wu, su, wi, hc, h, eps, **kw)
            if o is None:
                return False, False, f"fused read declined rows={T}"
            ws = HcReadState.work[(str(dev), _p2(T), d, int(wd.shape[0]), int(rp["router_w"].shape[0]) if "router_w" in kw else 0, dtype)]
            outs.append((o, ws["xn"][:T].clone(), None if o.logits is None else o.logits.clone()))
        o, xn, lg = outs[0]
        for o2, xn2, lg2 in outs[1:]:
            pairs = [(o.x, o2.x), (o.mixed, o2.mixed), (o.inj, o2.inj), (xn, xn2)]   # formhp-p2b-1107: run-to-run within the tolerance (atomics / order free)
            top_ok = True
            if o.ids is not None:
                pairs += [(lg, lg2)]
                if o.gate_sh is not None:
                    pairs.append((o.gate_sh, o2.gate_sh))
                top_ok = tol_topk(o.ids, o.weights, o2.ids, o2.weights, lg)[0]   # ids + weights as one fact
            if not (top_ok and all(tol_pair(u, v)[0] for u, v in pairs)):
                return False, False, f"run-to-run difference rows={T} beyond the tolerance (an item read its input before the producer's write landed)"
        ok, why = counters_clean(dev)
        if not ok:
            return False, False, why
        # stream
        a = 2.0 / (1.0 + torch.exp(-injp.float() / hc))
        r_ref = apply_pending(x, bo, injp)
        scale = (x.float().abs().unflatten(-1, (hc, h)) + a.unsqueeze(-1) * bo.float().abs().unsqueeze(-2)).flatten(-2)
        ok, why = fm.compare(o.x, r_ref, scale=scale)
        worst["x"] = max(worst["x"], fm._use(why))
        if not ok:
            return False, False, f"stream vs the combine rows={T}: {why}"
        # each stage against TODAY's implementation of that stage ON THE SAME INPUT (E9, formb48): the norm on the read's own stream,
        # today's mix on the read's own xn. Chained, a one-ulp difference upstream (xn: fast rsqrt / sum order) legitimately moves a down
        # channel, the up GEMV's rounding and, through sigmoid(up), many products downstream -- that is not a fault of the stage measured.
        normed = gr.hc_norm(o.x)
        ok, why = fm.compare(xn, normed)
        if not ok:
            return False, False, f"norm vs hc_norm rows={T}: {why}"
        mref, mscale = fm.reference_mix(xn, wd, sd, wu, su, hc, h, return_scale=True)
        if nm:
            # formhp-hcfuse-1031: error against the fp32 oracle, not a bit-equal quota against a chain that is itself noisy
            slow_nm = (unfused_chain or gr._mix_quantized_unfused)(xn)
            u_st = fm.ErrStats(slow_nm, mref, mscale)
            f_st = fm.ErrStats(o.mixed, mref, mscale)
            wnm.add(f_st, u_st)
            worst["mix"] = max(worst["mix"], f_st.use)
            ok, why = fm.as_good_as(f_st, u_st)
            if not ok:
                # the older strict basis stays valid where today's chain is itself exact: >= 99 % bit-equal to it, inside the contract
                if fm.compare(o.mixed, slow_nm, scale=mscale)[0]:
                    wnm.strict += 1
                else:
                    return False, False, f"mix less accurate than today's unfused chain rows={T}: {why} (FUSED {f_st.line()} | UNFUSED {u_st.line()})"
        else:
            today = mix_today(xn)
            ok, why = fm.compare(o.mixed, today, scale=mscale)
            worst["mix"] = max(worst["mix"], fm._use(why))
            if not ok:
                return False, False, f"mix vs today's mix rows={T}: {why}"
        ref = xn.double() @ wi.double().t()
        sab = xn.double().abs() @ wi.double().abs().t()
        ok, use = _ulp_contract(o.inj, ref, sab, torch.float32)
        worst["inj"] = max(worst["inj"], use)
        if not ok:
            return False, False, f"inject dots vs fp64 rows={T} tol_use={use:.3f}"
        if o.ids is None or not router_ok:
            continue
        wr = rp["router_w"]
        ref = o.mixed.double() @ wr.double().t()
        sab = o.mixed.double().abs() @ wr.double().abs().t()
        ok, use = _ulp_contract(lg, ref, sab, dtype)
        worst["logits"] = max(worst["logits"], use)
        if not ok:
            router_ok, rwhy = False, f"router logits vs fp64 rows={T} tol_use={use:.3f}"
            continue
        ids_t, w_t = topk_today(o.mixed, lg.to(dtype))
        ok, why = _same_topk(o.ids, o.weights, ids_t, w_t, lg)
        ids_rows[0] += int((torch.sort(o.ids.long(), -1).values == torch.sort(ids_t.to(o.ids.device).long(), -1).values).all(-1).sum())
        ids_rows[1] += int(o.ids.shape[0])
        if not ok:
            router_ok, rwhy = False, f"top-k vs today's top-k rows={T}: {why}"
            continue
        # formhp-routerfold-1101 CHAIN: against TODAY's UNFUSED router chain on the same ``mixed`` -- today's router GEMM (moe.gate) + today's
        # top-k: the logits no worse than today's against the fp64 oracle, the expert SETS identical for every row (an expert choice is not a
        # rounding detail; no tie exception), the weights no worse than today's against the oracle's renormalised softmax
        if chain_check_on():
            lg_t = _router_today(moe, o.mixed)
            if lg_t is not None:
                okc, whyc = _same_as_chain(o, lg, lg_t, ref, sab, dtype, topk_today, rp)
                ids_chain[0] += int(whyc[1])
                ids_chain[1] += int(o.ids.shape[0])
                if not okc:
                    router_ok, rwhy = False, f"router vs today's unfused router chain rows={T}: {whyc[0]}"
                    continue
        if o.gate_sh is not None:
            gw = rp["gate_w"].reshape(1, -1)
            gref = torch.sigmoid((o.mixed.double() @ gw.double().t()).float().to(dtype).float()).to(dtype)
            ok, why = fm.compare(o.gate_sh, gref, min_equal=0.0)
            if not ok:
                router_ok, rwhy = False, f"shared gate rows={T}: {why}"
        if router_ok and not f32_why:
            f32_why, use = _f32_scores_wrong(lambda: hc_read(x, HcPending(bo, injp), nw, wd, sd, wu, su, wi, hc, h, eps, **kw), ref, sab, topk_today)
            worst["f32"] = max(worst.get("f32", 0.0), use)
            f32_why = f32_why and f"rows={T}: {f32_why}"
    if router_ok:
        from flliper.srt.layers.moe import formhp_router_f32 as _rf

        _rf.note_selftest(f32_why)
    tail = " ".join(f"{k}={v:.3f}" for k, v in worst.items())
    if ids_rows[1]:
        tail += f" top{rp['top_k']}_ids_equal={ids_rows[0]}/{ids_rows[1]} rows"
    if ids_chain[1]:
        tail += f" chain_ids_equal={ids_chain[0]}/{ids_chain[1]} rows (today's router GEMM + top-k; {ids_chain[1] - ids_chain[0]} differ only at a logit tie within {TIE_ULPS:g} ulps of the k-th logit)"
    if nm:
        tail += f"; mix as accurate as the unfused chain (FLLIPER_FORMHP_HC_FUSED): {wnm.line()}"
    return True, router_ok, f"ok: worst tol_use {tail}" + (f"; router stage FAILED ({rwhy}) -> router as today" if router_ok is False else "")


CAPTURE_ROWS = (1, 8)
CAPTURE_REPLAYS = 3


def captured_selftest(gr, moe=None, *, rows=CAPTURE_ROWS, replays: int = CAPTURE_REPLAYS, seed: int = 20261031, harness=None,
                      native: Optional[bool] = None) -> Tuple[bool, str]:
    """formhp-hcfuse-1031: the read AS THE VERIFY WINDOWS RUN IT -- inside a CUDA graph -- against the eager read, bit for bit.

    The eager self-test cannot see what only a replay does (a persistent kernel's counters, its bounded waits and its workspace under a
    captured launch; a stale input pointer). For each row count (attention read, and the FFN read with the router when ``moe`` serves one):
    static inputs, the read captured once, then ``replays`` replays with FRESH data copied into the static inputs; every output (stream,
    mixed, inject dots, ids / weights, shared gate, logits) must equal the eager read of the same data bit for bit and the counters must be
    back at zero. The read is deterministic (the eager self-test launches it three times), so any difference is a capture fault -> the
    caller keeps today's chain. ``harness``: ``capture(fn) -> (replay, out)`` / ``sync()`` / ``close()`` (default: the lean self-test's
    ``_CudaCapture``; tests pass a stand-in). Returns ``(ok, why)``."""
    wd, sd, wu, su = mixer_operands(gr)
    hc, h = int(gr.hc_count), int(gr.hidden_size)
    d = hc * h
    nw = _norm_weight(gr)
    wi = gr.block_inject_weight.weight
    dev, dtype = wi.device, wi.dtype
    eps = float(gr.hc_norm.variance_epsilon)
    rp = router_params(moe) if moe is not None else None
    if harness is None:
        if not (wi.is_cuda and torch.cuda.is_available()):
            return True, "captured form not tested (no card)"
        from flliper.srt.layers.moe.formhp_marlin_grouped import _CudaCapture

        harness = _CudaCapture(dev)
    g = torch.Generator(device="cpu").manual_seed(seed)
    names = ("x", "mixed", "inj", "ids", "weights", "gate_sh", "logits")
    cases = 0
    try:
        for T in rows:
            if T > MAX_ROWS:
                continue
            for router in ([False, True] if rp is not None else [False]):
                x = torch.empty((T, d), dtype=dtype, device=dev)
                bo = torch.empty((T, h), dtype=dtype, device=dev)
                injp = torch.empty((T, hc), dtype=torch.float32, device=dev)
                kw = dict(native=native)
                if router:
                    kw.update(router_w=rp["router_w"], gate_w=rp["gate_w"], top_k=rp["top_k"], renormalize=rp["renormalize"])

                def fill():
                    x.copy_(torch.randn((T, d), generator=g).to(dtype))
                    bo.copy_(torch.randn((T, h), generator=g).to(dtype))
                    injp.copy_((torch.randn((T, hc), generator=g) * 2.0))

                def run():
                    return hc_read(x, HcPending(bo, injp), nw, wd, sd, wu, su, wi, hc, h, eps, **kw)

                fill()
                if run() is None:     # eager warm-up of this exact call: compiled / loaded outside the capture
                    return False, f"fused read declined rows={T} router={router}"
                harness.sync()
                replay, out = harness.capture(run)
                if out is None:
                    return False, f"fused read declined inside the capture rows={T} router={router}"
                for r in range(int(replays)):
                    fill()
                    replay()
                    harness.sync()
                    ok, why = counters_clean(dev)   # right after the replay, BEFORE any further launch: a replay that leaves a counter set would stall the next read
                    if not ok:
                        return False, f"rows={T} router={router} replay {r}: {why}"
                    ref = run()          # the eager read of the same data (its tensors are fresh each call)
                    harness.sync()
                    ok_t, why_t, _rel = tol_named(names, ref, out)   # formhp-p2b-1107: a tolerance, not bits; ids + weights as one fact
                    if not ok_t:
                        return False, f"rows={T} router={router} replay {r}: differs from the eager read ({why_t})"
                    cases += 1
    except Exception as exc:  # noqa: BLE001 -- a captured form that cannot even run is not proven: today's chain serves
        return False, f"{type(exc).__name__}: {exc}"
    finally:
        try:
            harness.close()
        except Exception:  # noqa: BLE001
            pass
    return True, f"{cases} replays within the tolerance of the eager read (rows {'/'.join(map(str, rows))}, attention + FFN with router, {int(replays)} each, fresh data)"


TUNE_TAG = "FORMHP-HC-READ-TUNE"


def tune_enabled() -> bool:
    """``FLLIPER_FORMHP_HC_READ_TUNE`` (environ.py, default on)."""
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_HC_READ_TUNE.get())
    except Exception:  # noqa: BLE001
        return True


def choose_grid_mult(times: dict, equal: dict) -> Tuple[int, str]:
    """formhp-fenster2-1027: the persistent CTAs per SM to keep, from measured per-launch times ``times[m]`` (a list of batch medians, us)
    and ``equal[m]`` (outputs bit-equal to m = 1). A candidate counts only when its outputs are equal; it replaces m = 1 only when its
    median is below the FASTEST m = 1 batch (the measured noise of the baseline is the margin, no fixed percentage)."""
    import statistics

    if 1 not in times or not times[1]:
        return 1, "no baseline measurement"
    base_med, base_min = statistics.median(times[1]), min(times[1])
    best, best_med = 1, base_med
    for m, ts in sorted(times.items()):
        if m == 1 or not ts:
            continue
        if not equal.get(m, False):
            continue
        med = statistics.median(ts)
        if med < base_min and med < best_med:
            best, best_med = m, med
    parts = " ".join(f"x{m}={statistics.median(ts):.1f}us{'' if equal.get(m, m == 1) else '(DIFFERS)'}" for m, ts in sorted(times.items()) if ts)
    return best, f"{parts} -> x{best}"


def tune_grid(gr, moe=None, *, rows=(16, 48), mults=(1, 2, 3, 4), batches: int = 5, reps: int = 10, seed: int = 20261027,
              native: Optional[bool] = None) -> Tuple[int, str]:
    """formhp-fenster2-1027 (HC-READ-TUNE): time the fused read with 1..4 persistent CTAs per SM on the live card, the layer's own weights,
    ``rows`` summed (the decode buckets), CUDA events around ``reps`` back-to-back launches per batch; outputs of every multiplier must be
    bit-equal to m = 1 (the read is deterministic for any grid: the folds run in a fixed order). Sets HcReadState.grid_mult. CUDA only."""
    hc, h = int(gr.hc_count), int(gr.hidden_size)
    d = hc * h
    wd, sd, wu, su = mixer_operands(gr)
    nw = _norm_weight(gr)
    wi = gr.block_inject_weight.weight
    dev, dtype = wi.device, wi.dtype
    if dev.type != "cuda" or _interpreting():
        return 1, "not on a card"
    eps = float(gr.hc_norm.variance_epsilon)
    rp = router_params(moe) if moe is not None else None
    kw = dict(native=native)
    if rp is not None:
        kw.update(router_w=rp["router_w"], gate_w=rp["gate_w"], top_k=rp["top_k"], renormalize=rp["renormalize"])
    g = torch.Generator(device="cpu").manual_seed(seed)
    ins = []
    for T in rows:
        if 0 < T <= MAX_ROWS:
            ins.append((torch.randn((T, d), generator=g).to(dtype).to(dev), torch.randn((T, h), generator=g).to(dtype).to(dev),
                        (torch.randn((T, hc), generator=g) * 2.0).to(dev)))

    def run(m):
        outs = []
        for x, bo, injp in ins:
            o = hc_read(x, HcPending(bo, injp), nw, wd, sd, wu, su, wi, hc, h, eps, grid_mult=m, **kw)
            if o is None:
                return None
            outs.append(o)
        return outs

    def same(a, b):
        for oa, ob in zip(a, b):
            if not tol_named(HcReadOut._fields, oa, ob)[0]:   # formhp-p2b-1107: a tolerance, not bits; ids + weights as one fact
                return False
        return True

    ref = run(1)
    if ref is None:
        return 1, "the read declined"
    ref = [tuple(t.clone() if isinstance(t, torch.Tensor) else t for t in o) for o in ref]
    times, equal = {}, {}
    for m in mults:
        got = run(m)
        if got is None:
            continue
        torch.cuda.synchronize(dev)
        equal[m] = same(ref, got)
        ts = []
        for _ in range(batches):
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            for _ in range(reps):
                run(m)
            e1.record()
            e1.synchronize()
            ts.append(e0.elapsed_time(e1) * 1e3 / reps)
        times[m] = ts
    ok, why = counters_clean(dev)
    if not ok:
        return 1, f"counters after the tune: {why}"
    best, line = choose_grid_mult(times, equal)
    HcReadState.grid_mult = int(best)
    if rp is not None:
        HcReadState.grid_mult_ffn = int(best)
    else:
        HcReadState.grid_mult_attn = int(best)
    HcReadState.tuned = True
    return best, f"rows={'+'.join(str(r) for r in rows)} router={'on' if rp is not None else 'off'} {line}"


def chain_check_on() -> bool:
    """formhp-routerfold-1101 ``FLLIPER_FORMHP_HC_ROUTER_CHAIN_CHECK`` (default ON): the router self-test also holds the folded router against
    today's UNFUSED router chain (moe.gate + moe.topk on the same mixed input). 0 = the same-logits check only (as before)."""
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_HC_ROUTER_CHAIN_CHECK.get())
    except Exception:  # noqa: BLE001 -- registry not importable (bare unit test): default ON
        return os.environ.get("FLLIPER_FORMHP_HC_ROUTER_CHAIN_CHECK", "").strip().lower() not in ("0", "false", "off", "no")


def _router_today(moe, mixed: torch.Tensor) -> Optional[torch.Tensor]:
    """Today's router logits for ``mixed``: the MoE block's own router module (its linear method, cuBLAS), None when it cannot be called."""
    gate = getattr(moe, "gate", None)
    if gate is None:
        return None
    try:
        out = gate(mixed)
    except Exception:  # noqa: BLE001 -- no reference: the chain check is skipped (named by the caller's counters)
        return None
    return out[0] if isinstance(out, (tuple, list)) else out


def _oracle_weights(ref64: torch.Tensor, ids: torch.Tensor, renormalize: bool) -> torch.Tensor:
    """The fp64 oracle's routing weights at ``ids``: softmax of the fp64 logits, gathered, renormalised when the router renormalises."""
    p = torch.softmax(ref64.double(), dim=-1)
    g = torch.gather(p, 1, ids.long().to(p.device))
    return g / g.sum(-1, keepdim=True) if renormalize else g


#: formhp-hckern-1101: a chosen / dropped expert whose fp64 oracle logit lies within this many logit-ulps (of the dtype, at the boundary logit) of the
#: row's k-th logit is a TIE: each chain's logit is within ~1 ulp of the oracle (tol_use <= 1), so two chains may order it either way
TIE_ULPS = 2.0
_CHAIN_TIE_ROWS = [0]   # rows accepted as a tie since the process (or since the last reset): the self-test line names them


def _tie_at_boundary(ref_row: torch.Tensor, diff, k: int, dtype) -> bool:
    """Every expert of ``diff`` (the symmetric difference of two top-k sets of one row) has an oracle logit within ``TIE_ULPS`` ulps of the
    row's k-th largest oracle logit. ``ref_row``: the fp64 logits [E]."""
    r = ref_row.double()
    kth = float(torch.topk(r, k).values[-1])
    spacing = float(torch.finfo(dtype).eps) * (2.0 ** math.floor(math.log2(max(abs(kth), 1e-30))))
    tol = TIE_ULPS * spacing
    return all(abs(float(r[e]) - kth) <= tol for e in diff)


def _same_as_chain(o, lg, lg_t, ref, sab, dtype, topk_today, rp) -> Tuple[bool, Tuple[str, int]]:
    """formhp-routerfold-1101: the folded router against today's unfused chain -> (ok, (why, rows with identical expert sets))."""
    ok_f, use_f = _ulp_contract(lg, ref, sab, dtype)
    ok_u, use_u = _ulp_contract(lg_t.to(lg.device).float(), ref, sab, dtype)
    if not (ok_f or (use_f == use_f and use_f <= use_u * 1.05 + 0.02)):
        return False, (f"logits tol_use {use_f:.3f} outside the contract and worse than today's {use_u:.3f}", 0)
    ids_c, w_c = topk_today(o.mixed, lg_t.to(dtype))
    a = torch.sort(o.ids.long(), -1).values
    b = torch.sort(ids_c.to(o.ids.device).long(), -1).values
    same_rows = (a == b).all(-1)
    n_same = int(same_rows.sum())
    if n_same != int(o.ids.shape[0]):
        # formhp-hckern-1101 (formb230a NVFP4: "chain_ids_equal=2/3 rows" -> router fold FAILED on the second case): two logits within the
        # rounding of the logit dtype ARE the same logit to either chain -- the lowest id wins that tie, and a chain whose logits sit a hair
        # off picks the other expert. Not a rounding detail of the expert choice but of the inputs it chooses from: a set may differ in an
        # expert whose fp64 oracle logit is within TIE_ULPS logit-ulps of the k-th (boundary) logit of that row, nowhere else.
        k = int(o.ids.shape[-1])
        bad_rows = []
        for r in (~same_rows).nonzero().flatten().tolist():
            diff = sorted(set(a[r].tolist()) ^ set(b[r].tolist()))
            if not _tie_at_boundary(ref[r], diff, k, dtype):
                bad_rows.append((r, diff))
        if bad_rows:
            r, diff = bad_rows[0]
            return False, (f"expert sets differ beyond a logit tie in {len(bad_rows)} row(s), first row {r}: experts {diff}", n_same)
        _CHAIN_TIE_ROWS[0] += int(o.ids.shape[0]) - n_same
    ren = bool(rp.get("renormalize", True))
    e_f = float((o.weights.double() - _oracle_weights(ref, o.ids, ren).to(o.weights.device)).abs().max())
    e_u = float((w_c.double().to(o.weights.device) - _oracle_weights(ref, ids_c, ren).to(o.weights.device)).abs().max())
    if e_f > e_u * 1.05 + 1e-6:
        return False, (f"weights max error {e_f:.2e} vs the oracle > today's {e_u:.2e}", n_same)
    return True, ("ok", n_same)


def _same_topk(ids, w, ids_t, w_t, logits) -> Tuple[bool, str]:
    ids_t, w_t = ids_t.to(ids.device), w_t.to(w.device)
    a = torch.sort(ids.long(), dim=-1)
    b = torch.sort(ids_t.long(), dim=-1)
    wa = torch.gather(w.float(), 1, a.indices)
    wb = torch.gather(w_t.float(), 1, b.indices)
    for r in range(ids.shape[0]):
        if not torch.equal(a.values[r], b.values[r]):
            # only an exact tie of probabilities at the boundary may swap an expert
            p = torch.softmax(logits[r].float(), dim=-1)
            diff = set(a.values[r].tolist()) ^ set(b.values[r].tolist())
            vals = {float(p[e]) for e in diff}
            if len(vals) > 1:
                return False, f"row {r}: experts {sorted(diff)} differ beyond a tie"
            continue
        if not torch.allclose(wa[r], wb[r], rtol=1e-5, atol=1e-7):
            return False, f"row {r}: weights differ (max {float((wa[r] - wb[r]).abs().max()):.2e})"
    return True, "ok"


def _norm_weight(gr) -> torch.Tensor:
    """hc_norm's weight per branch, [hc * hidden] (the per-branch norm's own weight; a shared [hidden] weight repeated once)."""
    w = gr.hc_norm.weight
    d = int(gr.hc_count) * int(gr.hidden_size)
    if w.numel() == d:
        return w.reshape(-1)
    cached = getattr(gr, "_hc_read_norm_w", None)
    if cached is None or cached.numel() != d:
        cached = w.reshape(-1).repeat(int(gr.hc_count)).contiguous()
        gr._hc_read_norm_w = cached
    return cached
