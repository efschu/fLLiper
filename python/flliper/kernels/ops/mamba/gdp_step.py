# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1219: the Gated-DeltaProduct mixer's decode / verify step (Mistral Large 5, ``models.mistral_large_5.GDPMixer``) as
THREE kernels between the mixer's two GEMMs, on per-slot static buffers.

Why. The host's decode round is a CUDA graph, and a replayed graph is bound by the NUMBER of kernels, not by their work: measured
19.12.2026 on the 5090 (``karte/nc_graph.py``, the trunk alone, verify pass of 4 tokens): 17.0 ms a replay for 6349 kernel launches,
of it the 32 GDP mixers 8.3 ms / 2400 launches -- 75 launches a block of gathers, casts, small elementwise ops, two launches of fla's
recurrent kernel and the index copies around them. Here a block is: one GEMM (the six input projections as one weight), the conv
kernel, the delta kernel, the output kernel, one GEMM.

What the kernels compute is the torch path's arithmetic (``GDPMixer.decode_step`` / ``verify_step``), step for step:

* conv (``_gdp_conv_kernel``): the causal 4-tap convolution over [the last 3 committed raw rows | the new raw rows] in float32, term by
  term in the same order, SiLU, rounded to the model dtype. Under SPEC (a verify pass) the 3 committed rows are first read off
  [conv_buf | the previous pass's raw rows] at the accepted count, and written back.
* delta (``_gdp_delta_kernel``): fla's recurrent gated delta rule (``fused_recurrent_gated_delta_rule_fwd_kernel``: the same loop body,
  the same tiles BV 32 x BK 128) over the R Householder steps of each token, reading k / v / q straight out of the conv rows; the decay
  ``g = max(-exp(A_log) softplus(decay + dt_bias), lower)`` and ``beta = sigmoid(.)`` are computed here. Under SPEC the previous
  pass's steps are replayed first from the committed state with the rejected tokens' steps the identity (g = 0, beta = 0 -- what the
  torch path multiplies in), the committed state is stored, and the new tokens run from it WITHOUT being stored (nothing speculative
  enters the recurrent state).
* out (``_gdp_out_kernel``): ``o * silu(gate)``, the per-head RMS norm, the output scale, rounded to the model dtype.

Not bit-identical with the torch path, by construction: softplus / sigmoid / the norm's mean are the device library's and one
reduction instead of torch's kernels, and the six projections are one GEMM. The difference is measured against the torch path on the
real weights (``karte/nc_gdpf.py``) before this path serves.

The previous pass's inputs live in a per-slot PAIR of buffers (``[slot, 2, WMAX, ...]``, index ``par[slot]`` = the pass before, the
other = this pass): a kernel never reads what another program of the same launch writes. The caller flips ``par`` after the pass.

PACKED PROJECTIONS (v100-1224). A checkpoint whose projections stay packed (EXL3, the 422B) cannot hold q | k | v | gate as one weight: they are several products, and the
kernel that computes one writes contiguous rows of its own. ``gdp_step(gate=...)`` reads them where they were written -- q | k | v one block behind the other, the gate in its own
tensor -- so nothing copies them side by side; the rows are fp16, what that kernel writes, and every row value is widened to float32 before it meets the pool's bf16 history.

Fremdprojekte: fla-org/flash-linear-attention (MIT) ``fused_recurrent.py`` -- the loop body of the delta kernel, taken over (already in
tree: ``srt/layers/attention/fla/fused_recurrent.py``); the conv / output kernels have no counterpart there (their mixers run them
as separate modules).
"""
import os
from typing import Optional, Tuple

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

__all__ = ["gdp_step", "reference_step", "GDP_TAPS"]

#: the conv kernel's width this file is written for (3 history rows held in three registers)
GDP_TAPS = 4


@triton.jit
def _gdp_to_places(p_win, places, j, x, m, W: tl.constexpr):
    # raw row j of a verify pass (-2 and -1: the committed ones in front of it) into the windows of the states that are asked for. The window behind token s is the rows s - 2 .. s; the one of place p lies in the columns 3 p ..
    for d in tl.static_range(3):
        s = j + d
        pl = tl.load(places + tl.minimum(tl.maximum(s, 0), W - 1)).to(tl.int64)
        tl.store(p_win + tl.maximum(pl, 0) * 3 + (2 - d), x, mask=m & (s >= 0) & (s < W) & (pl >= 0))


@triton.jit
def _gdp_conv_kernel(raw, cw, conv_buf, spec_raw, spec_mixed, mixed, slots, acc, par, inter_conv, irows, places,
                     C: tl.constexpr, RAW_STRIDE: tl.constexpr, W: tl.constexpr, WMAX: tl.constexpr, SPEC: tl.constexpr,
                     BC: tl.constexpr, CS: tl.constexpr, TS: tl.constexpr, INTER: tl.constexpr, IWIN: tl.constexpr,
                     PARTS: tl.constexpr = False, QDIM: tl.constexpr = 0, KDIM: tl.constexpr = 0, SLOT: tl.constexpr = 0, ROW: tl.constexpr = 0, PLACED: tl.constexpr = False):
    # CS / TS: the committed tail's layout -- [slot, 3, C] (CS 1, TS C: the model's own buffers) or [slot, C, 3] (CS 3, TS 1: the
    # runtime's state pool, ``(conv_dim, kernel - 1)`` a slot). INTER: a verify pass on the runtime's pool -- the tail is read, never
    # written; the pass's window [c1, c2, raw_0 .. raw_{W-1}] goes to the pool's intermediate conv buffer [row, C, IWIN].
    i_c, i_b = tl.program_id(0), tl.program_id(1)
    cols = (i_c * BC + tl.arange(0, BC)).to(tl.int64)
    m = cols < C
    slot = tl.load(slots + i_b).to(tl.int64)
    if slot < 0:                                             # a padded row of a captured batch: nothing read, nothing written
        return
    if SLOT > 0:                                             # (SLOT / ROW: elements from one slot of the state, one row of the window, to the next; 0 = they lie one behind the other)
        p_conv = conv_buf + slot * SLOT + cols * CS
    else:
        p_conv = conv_buf + slot * (3 * C) + cols * CS
    if PARTS:
        # v100-1224: q | k | v are three products' own rows, one block [rows, width] behind the other; a program's BC columns lie in one of them
        at = i_c * BC
        b0 = tl.where(at < QDIM, 0, tl.where(at < QDIM + KDIM, QDIM, QDIM + KDIM)).to(tl.int64)
        ld = tl.where(at < QDIM, QDIM, tl.where(at < QDIM + KDIM, KDIM, C - QDIM - KDIM)).to(tl.int64)
        p_raw = raw + b0 * (tl.num_programs(1) * W) + (i_b * W).to(tl.int64) * ld + (cols - b0)
    else:
        ld = RAW_STRIDE
        p_raw = raw + (i_b * W).to(tl.int64) * RAW_STRIDE + cols
    p_out = mixed + (i_b * W).to(tl.int64) * C + cols
    p_cw = cw + cols * 4
    if SPEC:
        a = tl.load(acc + i_b).to(tl.int64)
        p = tl.load(par + slot).to(tl.int64)
        p_old = spec_raw + ((slot * 2 + p) * WMAX) * C + cols
        p_new = spec_raw + ((slot * 2 + 1 - p) * WMAX) * C + cols
        p_mx = spec_mixed + ((slot * 2 + 1 - p) * WMAX) * C + cols
        # the 3 committed rows: rows a .. a + 2 of [conv_buf (3) | the previous pass's raw rows (WMAX)]
        i0, i1, i2 = a, a + 1, a + 2
        c0 = tl.where(i0 < 3, tl.load(p_conv + tl.minimum(i0, 2) * TS, mask=m, other=0).to(tl.float32),
                      tl.load(p_old + tl.minimum(tl.maximum(i0 - 3, 0), WMAX - 1) * C, mask=m, other=0).to(tl.float32))
        c1 = tl.where(i1 < 3, tl.load(p_conv + tl.minimum(i1, 2) * TS, mask=m, other=0).to(tl.float32),
                      tl.load(p_old + tl.minimum(tl.maximum(i1 - 3, 0), WMAX - 1) * C, mask=m, other=0).to(tl.float32))
        c2 = tl.where(i2 < 3, tl.load(p_conv + tl.minimum(i2, 2) * TS, mask=m, other=0).to(tl.float32),
                      tl.load(p_old + tl.minimum(tl.maximum(i2 - 3, 0), WMAX - 1) * C, mask=m, other=0).to(tl.float32))
    else:
        c0 = tl.load(p_conv, mask=m, other=0).to(tl.float32)
        c1 = tl.load(p_conv + TS, mask=m, other=0).to(tl.float32)
        c2 = tl.load(p_conv + 2 * TS, mask=m, other=0).to(tl.float32)
    if INTER:
        if ROW > 0:
            p_win = inter_conv + tl.load(irows + i_b).to(tl.int64) * ROW + cols * IWIN
        else:
            p_win = inter_conv + (tl.load(irows + i_b).to(tl.int64) * C + cols) * IWIN
        if PLACED:
            _gdp_to_places(p_win, places, -2, c1, m, W)
            _gdp_to_places(p_win, places, -1, c2, m, W)
        else:
            tl.store(p_win, c1, mask=m)
            tl.store(p_win + 1, c2, mask=m)
    w0 = tl.load(p_cw, mask=m, other=0).to(tl.float32)
    w1 = tl.load(p_cw + 1, mask=m, other=0).to(tl.float32)
    w2 = tl.load(p_cw + 2, mask=m, other=0).to(tl.float32)
    w3 = tl.load(p_cw + 3, mask=m, other=0).to(tl.float32)
    for j in range(0, W):
        # rows j .. j + 3 of [c0, c1, c2 | raw_0 .. raw_{W-1}]
        r0 = tl.load(p_raw + tl.minimum(tl.maximum(j - 3, 0), W - 1) * ld, mask=m, other=0).to(tl.float32)
        r1 = tl.load(p_raw + tl.minimum(tl.maximum(j - 2, 0), W - 1) * ld, mask=m, other=0).to(tl.float32)
        r2 = tl.load(p_raw + tl.minimum(tl.maximum(j - 1, 0), W - 1) * ld, mask=m, other=0).to(tl.float32)
        r3 = tl.load(p_raw + j * ld, mask=m, other=0).to(tl.float32)
        s0 = tl.where(j == 0, c0, tl.where(j == 1, c1, tl.where(j == 2, c2, r0)))
        s1 = tl.where(j == 0, c1, tl.where(j == 1, c2, r1))
        s2 = tl.where(j == 0, c2, r2)
        conv = s0 * w0
        conv = conv + s1 * w1
        conv = conv + s2 * w2
        conv = conv + r3 * w3
        out = (conv * tl.sigmoid(conv)).to(mixed.dtype.element_ty)
        tl.store(p_out + j * C, out, mask=m)
        if SPEC:
            tl.store(p_mx + j * C, out, mask=m)
            tl.store(p_new + j * C, r3, mask=m)
        if INTER and PLACED:
            _gdp_to_places(p_win, places, j, r3, m, W)
        elif INTER:
            tl.store(p_win + 2 + j, r3, mask=m)
    if SPEC:
        tl.store(p_conv, c0, mask=m)
        tl.store(p_conv + TS, c1, mask=m)
        tl.store(p_conv + 2 * TS, c2, mask=m)
    elif not INTER:
        # committed at once: the last 3 rows of [c0, c1, c2 | raw_0 .. raw_{W-1}] (W is a compile-time constant)
        if W == 1:
            n0 = c1
            n1 = c2
        elif W == 2:
            n0 = c2
            n1 = tl.load(p_raw, mask=m, other=0).to(tl.float32)
        else:
            n0 = tl.load(p_raw + (W - 3) * ld, mask=m, other=0).to(tl.float32)
            n1 = tl.load(p_raw + (W - 2) * ld, mask=m, other=0).to(tl.float32)
        n2 = tl.load(p_raw + (W - 1) * ld, mask=m, other=0).to(tl.float32)
        tl.store(p_conv, n0, mask=m)
        tl.store(p_conv + TS, n1, mask=m)
        tl.store(p_conv + 2 * TS, n2, mask=m)


@triton.jit
def _gdp_conv_tok_kernel(raw, cw, conv_buf, mixed, slots, inter_conv, irows, places, C: tl.constexpr, RAW_STRIDE: tl.constexpr, W: tl.constexpr,
                         BC: tl.constexpr, CS: tl.constexpr, TS: tl.constexpr, IWIN: tl.constexpr, PARTS: tl.constexpr = False,
                         QDIM: tl.constexpr = 0, KDIM: tl.constexpr = 0, SLOT: tl.constexpr = 0, ROW: tl.constexpr = 0, PLACED: tl.constexpr = False):
    # v100 1c: an INTER verify pass's conv with ONE token a program (program_id(2) = j) instead of one program walking the W tokens: rows
    # j .. j + 3 of [the 3 committed rows | the pass's raw rows], the same terms in the same order, SiLU, rounded to the model dtype -- per
    # output element the arithmetic of _gdp_conv_kernel's INTER path. Program j writes raw_j into the pool's intermediate conv window,
    # program 0 also the committed rows c1, c2; the tail is read, never written (INTER) -- so no program writes what another reads.
    i_c, i_b, j = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    cols = (i_c * BC + tl.arange(0, BC)).to(tl.int64)
    m = cols < C
    slot = tl.load(slots + i_b).to(tl.int64)
    if slot < 0:                                             # a padded row of a captured batch: nothing read, nothing written
        return
    if SLOT > 0:                                             # (SLOT / ROW: elements from one slot of the state, one row of the window, to the next; 0 = they lie one behind the other)
        p_conv = conv_buf + slot * SLOT + cols * CS
    else:
        p_conv = conv_buf + slot * (3 * C) + cols * CS
    if PARTS:
        # v100-1224: q | k | v are three products' own rows, one block [rows, width] behind the other; a program's BC columns lie in one of them
        at = i_c * BC
        b0 = tl.where(at < QDIM, 0, tl.where(at < QDIM + KDIM, QDIM, QDIM + KDIM)).to(tl.int64)
        ld = tl.where(at < QDIM, QDIM, tl.where(at < QDIM + KDIM, KDIM, C - QDIM - KDIM)).to(tl.int64)
        p_raw = raw + b0 * (tl.num_programs(1) * W) + (i_b * W).to(tl.int64) * ld + (cols - b0)
    else:
        ld = RAW_STRIDE
        p_raw = raw + (i_b * W).to(tl.int64) * RAW_STRIDE + cols
    p_out = mixed + (i_b * W).to(tl.int64) * C + cols
    p_cw = cw + cols * 4
    c0 = tl.load(p_conv, mask=m, other=0).to(tl.float32)
    c1 = tl.load(p_conv + TS, mask=m, other=0).to(tl.float32)
    c2 = tl.load(p_conv + 2 * TS, mask=m, other=0).to(tl.float32)
    if ROW > 0:
        p_win = inter_conv + tl.load(irows + i_b).to(tl.int64) * ROW + cols * IWIN
    else:
        p_win = inter_conv + (tl.load(irows + i_b).to(tl.int64) * C + cols) * IWIN
    if j == 0:
        if PLACED:
            _gdp_to_places(p_win, places, -2, c1, m, W)
            _gdp_to_places(p_win, places, -1, c2, m, W)
        else:
            tl.store(p_win, c1, mask=m)
            tl.store(p_win + 1, c2, mask=m)
    w0 = tl.load(p_cw, mask=m, other=0).to(tl.float32)
    w1 = tl.load(p_cw + 1, mask=m, other=0).to(tl.float32)
    w2 = tl.load(p_cw + 2, mask=m, other=0).to(tl.float32)
    w3 = tl.load(p_cw + 3, mask=m, other=0).to(tl.float32)
    r0 = tl.load(p_raw + tl.minimum(tl.maximum(j - 3, 0), W - 1) * ld, mask=m, other=0).to(tl.float32)
    r1 = tl.load(p_raw + tl.minimum(tl.maximum(j - 2, 0), W - 1) * ld, mask=m, other=0).to(tl.float32)
    r2 = tl.load(p_raw + tl.minimum(tl.maximum(j - 1, 0), W - 1) * ld, mask=m, other=0).to(tl.float32)
    r3 = tl.load(p_raw + j * ld, mask=m, other=0).to(tl.float32)
    s0 = tl.where(j == 0, c0, tl.where(j == 1, c1, tl.where(j == 2, c2, r0)))
    s1 = tl.where(j == 0, c1, tl.where(j == 1, c2, r1))
    s2 = tl.where(j == 0, c2, r2)
    conv = s0 * w0
    conv = conv + s1 * w1
    conv = conv + s2 * w2
    conv = conv + r3 * w3
    out = (conv * tl.sigmoid(conv)).to(mixed.dtype.element_ty)
    tl.store(p_out + j * C, out, mask=m)
    if PLACED:
        _gdp_to_places(p_win, places, j, r3, m, W)
    else:
        tl.store(p_win + 2 + j, r3, mask=m)


def conv_form() -> str:
    """FLLIPER_ML5_GDP_CONV (v100 1c): "tok" (default) = an INTER verify pass's conv one token a program (_gdp_conv_tok_kernel, W x the
    programs), "seq" = one program walking the W tokens (_gdp_conv_kernel). Decode steps and SPEC passes keep the sequence kernel (they
    commit the tail, which a token-parallel launch would race)."""
    v = str(os.environ.get("FLLIPER_ML5_GDP_CONV", "tok") or "tok").strip().lower()
    return "seq" if v == "seq" or "conv" in _OFF else "tok"


#: what the boot's self-test turned off, {"conv" | "tiles": why} (a failure turns its way off and names it, it does not stop the boot): the token
#: conv -> the sequence conv, Basalt's delta tile -> the reference tile
_OFF: dict = {}


@triton.jit
def _gdp_delta_kernel(mixed, spec_mixed, lin, spec_g, spec_b, a_log, dt_bias, s_buf, o, slots, acc, par, scale, lower,
                      inter_ssm, irows, places,
                      H: tl.constexpr, K: tl.constexpr, V: tl.constexpr, R: tl.constexpr, W: tl.constexpr, WMAX: tl.constexpr,
                      C: tl.constexpr, QDIM: tl.constexpr, KDIM: tl.constexpr, LIN_STRIDE: tl.constexpr, DEC_OFF: tl.constexpr,
                      BETA_OFF: tl.constexpr, HAS_LOWER: tl.constexpr, SPEC: tl.constexpr, BV: tl.constexpr, BK: tl.constexpr,
                      INTER: tl.constexpr, ID: tl.constexpr, INTERP: tl.constexpr = False, SLOT: tl.constexpr = 0,
                      ROW: tl.constexpr = 0, PLACED: tl.constexpr = False):
    # PLACED: places [W] = where in the row the state after token j goes, -1 = nobody asks for it and it is not written (a prompt's rest: every token is known, the state behind the last one is wanted and one that is kept).
    # The conv kernels do the same with the window behind it (_gdp_to_places)
    # INTERP (v100 7a): Triton's CPU interpreter has no libdevice (the tests) -- the softplus as log(1 + exp(x)) there; the card's
    # path is the one it was (log1p)
    # INTER: a verify pass on the runtime's state pool -- the committed state is read, never written; the state after token j goes
    # to the pool's intermediate cache [row, ID, H, V, K] (the runtime commits the accepted one after the pass).
    i_v, i_bh = tl.program_id(0), tl.program_id(1)
    i_b, i_h = (i_bh // H).to(tl.int64), (i_bh % H).to(tl.int64)
    o_k = tl.arange(0, BK).to(tl.int64)
    o_v = (i_v * BV + tl.arange(0, BV)).to(tl.int64)
    mask_k = o_k < K
    mask_v = o_v < V
    mask_h = mask_v[:, None] & mask_k[None, :]
    slot = tl.load(slots + i_b).to(tl.int64)
    if slot < 0:                                             # a padded row of a captured batch
        return
    if SLOT > 0:                                             # (SLOT / ROW: as in the conv kernel, of the state and of the state after every token)
        p_h = s_buf + slot * SLOT + i_h * (V * K) + o_v[:, None] * K + o_k[None, :]
    else:
        p_h = s_buf + (slot * H + i_h) * (V * K) + o_v[:, None] * K + o_k[None, :]
    b_h = tl.load(p_h, mask=mask_h, other=0).to(tl.float32)
    k_off = QDIM + (i_h * R) * K
    v_off = QDIM + KDIM + (i_h * R) * V
    if SPEC:
        a = tl.load(acc + i_b).to(tl.int64)
        p = tl.load(par + slot).to(tl.int64)
        b_old = (slot * 2 + p) * WMAX
        b_new = (slot * 2 + 1 - p) * WMAX
        for j in range(0, WMAX):
            keep = tl.where(j < a, 1.0, 0.0)
            g_j = tl.load(spec_g + (b_old + j) * H + i_h).to(tl.float32) * keep
            for r in range(0, R):
                b_k = tl.load(spec_mixed + (b_old + j) * C + k_off + r * K + o_k, mask=mask_k, other=0).to(tl.float32)
                b_v = tl.load(spec_mixed + (b_old + j) * C + v_off + r * V + o_v, mask=mask_v, other=0).to(tl.float32)
                b_k = b_k / (tl.sqrt(tl.sum(b_k * b_k) + 1e-6))
                b_beta = tl.load(spec_b + (b_old + j) * (H * R) + i_h * R + r).to(tl.float32) * keep
                b_h *= tl.exp(tl.where(r == 0, g_j, 0.0))
                b_v -= tl.sum(b_h * b_k[None, :], 1)
                b_v *= b_beta
                b_h += b_v[:, None] * b_k[None, :]
        tl.store(p_h, b_h, mask=mask_h)                       # the committed state
    first = i_v == 0
    for j in range(0, W):
        row = i_b * W + j
        # v100 7a-1 fix (boot b50c3cb75f: the selftest's bf16 parameters met tl.exp -- "Expected dtype ['fp32', 'fp64'] but got
        # bf16"): every parameter load widened to float32 explicitly (a no-op for the model's float32 A_log / dt_bias)
        x = tl.load(lin + row * LIN_STRIDE + DEC_OFF + i_h).to(tl.float32) + tl.load(dt_bias + i_h).to(tl.float32)
        if INTERP:
            sp = tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(x)))
        else:
            sp = tl.where(x > 20.0, x, libdevice.log1p(tl.exp(x)))
        g_j = -tl.exp(tl.load(a_log + i_h).to(tl.float32)) * sp
        if HAS_LOWER:
            g_j = tl.maximum(g_j, lower)
        if SPEC:
            tl.store(spec_g + (b_new + j) * H + i_h, g_j, mask=first)
        b_q = tl.load(mixed + row * C + i_h * K + o_k, mask=mask_k, other=0).to(tl.float32)
        b_q = b_q / (tl.sqrt(tl.sum(b_q * b_q) + 1e-6))
        b_q = b_q * scale
        for r in range(0, R):
            b_k = tl.load(mixed + row * C + k_off + r * K + o_k, mask=mask_k, other=0).to(tl.float32)
            b_v = tl.load(mixed + row * C + v_off + r * V + o_v, mask=mask_v, other=0).to(tl.float32)
            b_k = b_k / (tl.sqrt(tl.sum(b_k * b_k) + 1e-6))
            b_beta = tl.sigmoid(tl.load(lin + row * LIN_STRIDE + BETA_OFF + i_h * R + r).to(tl.float32))
            if SPEC:
                tl.store(spec_b + (b_new + j) * (H * R) + i_h * R + r, b_beta, mask=first)
            b_h *= tl.exp(tl.where(r == 0, g_j, 0.0))
            b_v -= tl.sum(b_h * b_k[None, :], 1)
            b_v *= b_beta
            b_h += b_v[:, None] * b_k[None, :]
        # the token's output reads the state after its last Householder step
        b_o = tl.sum(b_h * b_q[None, :], 1)
        tl.store(o + (row * H + i_h) * V + o_v, b_o.to(o.dtype.element_ty), mask=mask_v)
        if INTER and PLACED:
            pl = tl.load(places + j).to(tl.int64)
            p_i = inter_ssm + tl.load(irows + i_b).to(tl.int64) * ROW + (tl.maximum(pl, 0) * H + i_h) * (V * K) + o_v[:, None] * K + o_k[None, :]
            tl.store(p_i, b_h.to(p_i.dtype.element_ty), mask=mask_h & (pl >= 0))
        elif INTER:
            if ROW > 0:
                p_i = inter_ssm + tl.load(irows + i_b).to(tl.int64) * ROW + (j * H + i_h) * (V * K) + o_v[:, None] * K + o_k[None, :]
            else:
                p_i = inter_ssm + ((tl.load(irows + i_b).to(tl.int64) * ID + j) * H + i_h) * (V * K) + o_v[:, None] * K + o_k[None, :]
            tl.store(p_i, b_h.to(p_i.dtype.element_ty), mask=mask_h)
    if not SPEC:
        if not INTER:
            tl.store(p_h, b_h.to(p_h.dtype.element_ty), mask=mask_h)     # a decode step is final


@triton.jit
def _gdp_out_kernel(o, lin, o_norm, y, eps,
                    H: tl.constexpr, V: tl.constexpr, LIN_STRIDE: tl.constexpr, GATE_OFF: tl.constexpr, BV: tl.constexpr):
    i_row, i_h = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    offs = tl.arange(0, BV).to(tl.int64)
    m = offs < V
    b_o = tl.load(o + (i_row * H + i_h) * V + offs, mask=m, other=0).to(tl.float32)
    b_g = tl.load(lin + i_row * LIN_STRIDE + GATE_OFF + i_h * V + offs, mask=m, other=0).to(tl.float32)
    b_y = b_o * (b_g * tl.sigmoid(b_g))
    b_y = b_y * tl.rsqrt(tl.sum(b_y * b_y) / V + eps)
    b_w = tl.load(o_norm + i_h * V + offs, mask=m, other=0).to(tl.float32)
    tl.store(y + (i_row * H + i_h) * V + offs, (b_y * b_w).to(y.dtype.element_ty), mask=m)


#: v100 (7a): the delta kernel's tile in Basalt's form -- ``gdp_scan_kernel``
#: (src/models/mistral5/kernels/ops.cu:401-440, MIT) runs a WARP per (head, value row), the row of the state in registers (4 values a lane
#: of the 128 keys), 8 warps a block. Here: DELTA_BV value rows a program with one warp each (num_warps = BV): a [BV, K] tile whose rows the
#: warps hold, the key reductions inside a warp. The tile before (fla's BV 32 x BK 128 on ONE warp: 128 state values a thread, 2 x B x H
#: programs of 32 threads -- trace 21.12. bs1: 32 calls x 15.1 us a round, 786 KB of state a call = ~52 GB/s, latency-bound) stays
#: the reference (``tiles=(32, 1)``): the same arithmetic element by element, the boot holds the two against each other on the card.
DELTA_BV = 8
REFERENCE_TILES = (32, 1)


def delta_tiles(value_dim: int, tiles: Optional[Tuple[int, int]] = None) -> Tuple[int, int]:
    """(BV, num_warps) of the delta kernel: ``tiles`` as given (the reference), else DELTA_BV value rows a program, a warp each."""
    if tiles is None and "tiles" in _OFF:
        tiles = REFERENCE_TILES
    if tiles is not None:
        return min(triton.next_power_of_2(int(value_dim)), int(tiles[0])), int(tiles[1])
    bv = min(triton.next_power_of_2(int(value_dim)), DELTA_BV)
    return bv, bv


def gdp_step(lin: torch.Tensor, *, cw: torch.Tensor, conv_buf: torch.Tensor, s_buf: torch.Tensor, slots: torch.Tensor,
             a_log: torch.Tensor, dt_bias: torch.Tensor, o_norm: torch.Tensor, heads: int, key_dim: int, value_dim: int,
             householder: int, eps: float, lower: Optional[float], width: int,
             spec: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = None,
             conv_cm: bool = False, inter: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
             ab: Optional[torch.Tensor] = None, tiles: Optional[Tuple[int, int]] = None, conv: Optional[str] = None,
             gate: Optional[torch.Tensor] = None, places: Optional[torch.Tensor] = None) -> torch.Tensor:
    """``places`` int32 [width] with ``inter``: the state after token j goes to place ``places[j]`` of the row and its conv window to the columns 3 p .. 3 p + 2, a negative one is not written; the row then holds as many states
    and windows as there are places, not one a token.

    The mixer between its two GEMMs. ``lin`` [B * width, C + H V + H + H R]: the fused input projection's rows
    ``[q | k | v | gate | decay | beta]`` of ``width`` new tokens of each of B sequences (``slots`` [B]); ``cw`` [C, 4] the conv
    taps; ``conv_buf`` [slots, 3, C] / ``s_buf`` [slots, H, V, K] float32 the committed state. ``spec`` = None: a decode step, the
    state takes the tokens. ``spec`` = (raw [slots, 2, WMAX, C], mixed [slots, 2, WMAX, C], g [slots, 2, WMAX, H] float32,
    beta [slots, 2, WMAX, H R] float32, acc [B], par [slots]): a verify pass -- the state takes the ``acc`` tokens of the slot's
    PREVIOUS pass, the new tokens stay speculative (kept in the other half of the pair). -> y [B * width, H V] for the output
    projection. Allocates the three intermediates (rows x C, rows x H V twice); contiguous inputs on one CUDA device.

    The runtime's state pool (nemochonk-1219 s4): ``conv_cm`` = the committed tail is ``[slots, C, 3]`` (the pool's ``(conv_dim,
    kernel - 1)`` a slot), ``slots`` are the pool's slot ids (< 0 = a padded row, skipped). ``inter`` = (intermediate states
    [rows, D, H, V, K], intermediate conv window [rows, C, D + 2], rows [B]): a verify pass in the pool's own form -- the committed
    state is not touched, the state after every token and the pass's conv window are left for the runtime's commit
    (``HybridLinearAttnBackend.update_mamba_state_after_mtp_verify``). Not together with ``spec``.

    nemochonk-1221 (mmvf): ``ab`` [B * width, H + H R] = the decay | beta columns as their own tensor (the MXFP8 mixer's BF16 tail,
    ml5_mmvf) -- ``lin`` then holds only ``[q | k | v | gate]`` and the delta kernel reads decay / beta from ``ab`` (row stride, offsets
    0 and H) instead of lin's last columns: the same numbers without the torch.cat that joined the two products.

    v100-1224 (packed projections): ``gate`` [B * width, H V] = the gate's rows as their own tensor. ``lin`` is then ONE flat block of q's rows, k's rows and v's rows, each product's
    rows contiguous as its kernel wrote them ([rows, H K] | [rows, H R K] | [rows, H R V]), and ``ab`` must be given (any float type: it is widened where it is read)."""
    h, kd, vd, r, w = int(heads), int(key_dim), int(value_dim), int(householder), int(width)
    qdim, kdim, vdim = h * kd, h * r * kd, h * r * vd
    c = qdim + kdim + vdim
    b_n = int(slots.shape[0])
    parts = gate is not None
    if parts:
        rows, stride = b_n * w, 0                              # (q | k | v have a stride each: the conv kernels' PARTS)
        if (ab is None or lin.dim() != 1 or int(lin.shape[0]) != rows * c or not lin.is_contiguous() or tuple(gate.shape) != (rows, h * vd)
                or not gate.is_contiguous() or gate.dtype != lin.dtype or gate.device != lin.device or int(cw.shape[0]) != c
                or int(cw.shape[1]) != GDP_TAPS):
            raise ValueError(f"gdp_step: q | k | v behind one another {tuple(lin.shape)} {lin.dtype}, gate {tuple(gate.shape)} {gate.dtype}, ab "
                             f"{None if ab is None else tuple(ab.shape)} for {b_n} sequences x {w} tokens (expected a flat [{rows * c}], a "
                             f"contiguous gate [{rows}, {h * vd}] of the same type, ab [{rows}, {h + h * r}], taps [{c}, {GDP_TAPS}])")
    else:
        rows, stride = int(lin.shape[0]), int(lin.shape[1])
        want = c + h * vd + (0 if ab is not None else h + h * r)
        if rows != b_n * w or stride != want or int(cw.shape[0]) != c or int(cw.shape[1]) != GDP_TAPS:
            raise ValueError(f"gdp_step: lin {tuple(lin.shape)} for {b_n} sequences x {w} tokens, conv taps {tuple(cw.shape)} "
                             f"(expected rows {b_n * w}, columns {want}, taps [{c}, {GDP_TAPS}])")
    if ab is not None:
        if (ab.dim() != 2 or int(ab.shape[0]) != rows or int(ab.shape[1]) != h + h * r or ab.stride(1) != 1
                or (ab.dtype != lin.dtype and not parts) or ab.device != lin.device):
            raise ValueError(f"gdp_step: ab {tuple(ab.shape)} {ab.dtype} stride {tuple(ab.stride())} (expected [{rows}, {h + h * r}] "
                             f"{lin.dtype}, unit column stride)")
        dec_src, dec_stride, dec_off = ab, int(ab.stride(0)), 0
    else:
        dec_src, dec_stride, dec_off = lin, stride, c + h * vd
    is_spec = spec is not None
    is_inter = inter is not None
    if is_spec and is_inter:
        raise ValueError("gdp_step: spec (the model's own pair buffers) and inter (the runtime pool's intermediate caches) exclude each other")
    if is_inter:
        i_ssm, i_conv, i_rows = inter
        i_d, i_win = int(i_ssm.shape[1]), int(i_conv.shape[-1])
        if places is not None and (places.dtype != torch.int32 or tuple(places.shape) != (w,) or not places.is_contiguous()):
            raise ValueError(f"gdp_step: the places of {w} states are {tuple(places.shape)} {places.dtype}")
        if (places is None and (w > i_d or w + 2 > i_win)) or (places is not None and i_win % 3) or tuple(i_ssm.shape[2:]) != (h, vd, kd) or int(i_conv.shape[1]) != c:
            raise ValueError(f"gdp_step: a verify pass of {w} tokens against intermediate caches {tuple(i_ssm.shape)} / {tuple(i_conv.shape)} "
                             f"(expected [rows, >= {w}, {h}, {vd}, {kd}] and [rows, {c}, >= {w + 2}])")
    else:
        i_ssm = i_conv = i_rows = lin                          # never read (INTER is a compile-time switch)
        i_d = i_win = 1
    # a slot of the pool lies in one piece, conv and state of all layers behind one another, or every layer's slots do (formhp_talks): what lies INSIDE a slot is contiguous either way
    inside = [("state", s_buf, (vd * kd, kd, 1)), ("conv tail", conv_buf, (3, 1) if conv_cm else (c, 1))]
    if is_inter:
        inside += [("states of the pass", i_ssm, (h * vd * kd, vd * kd, kd, 1)), ("conv window of the pass", i_conv, (i_win, 1))]
    for what, t, want_ in inside:
        if tuple(t.stride()[1:]) != want_ or t.stride(0) < 0:
            raise ValueError(f"gdp_step: {what} {tuple(t.shape)} with strides {tuple(t.stride())}: a slot's own numbers must lie one behind the other (expected {want_} inside a slot)")
    if is_spec:
        s_raw, s_mixed, s_g, s_b, acc, par = spec
        wmax = int(s_raw.shape[2])
        if w > wmax:
            raise ValueError(f"gdp_step: {w} tokens a pass, the pair buffers hold {wmax}")
    else:
        s_raw = s_mixed = s_g = s_b = acc = par = lin          # never read (SPEC is a compile-time switch)
        wmax = w
    mixed = torch.empty(rows, c, dtype=lin.dtype, device=lin.device)
    o = torch.empty(rows, h * vd, dtype=lin.dtype, device=lin.device)
    y = torch.empty(rows, h * vd, dtype=lin.dtype, device=lin.device)
    bc = 256
    layout = {}
    if parts:
        layout = dict(PARTS=True, QDIM=qdim, KDIM=kdim)
        while bc > 16 and any(n % bc for n in (qdim, kdim, vdim)):
            bc //= 2                                           # a program's columns lie in ONE of the three blocks
        if any(n % bc for n in (qdim, kdim, vdim)):
            raise ValueError(f"gdp_step: q | k | v of {qdim} | {kdim} | {vdim} columns behind one another: no tile of 16 or more columns divides all three")
    if is_inter and not is_spec and (conv if conv in ("tok", "seq") else conv_form()) == "tok":
        # v100 1c: trace 21.12. (bs1): _gdp_conv_kernel 3.75 us a call, 32 a round -- 66 programs of one warp each walking the 4
        # tokens of a verify pass in turn; one token a program here (4 x the programs, no loop)
        _gdp_conv_tok_kernel[(triton.cdiv(c, bc), b_n, w)](
            lin, cw, conv_buf, mixed, slots, i_conv, i_rows, i_rows if places is None else places, C=c, RAW_STRIDE=stride, W=w, BC=bc, CS=3 if conv_cm else 1,
            TS=1 if conv_cm else c, IWIN=i_win, SLOT=conv_buf.stride(0), ROW=i_conv.stride(0), PLACED=places is not None, **layout, num_warps=1)
    else:
        _gdp_conv_kernel[(triton.cdiv(c, bc), b_n)](
            lin, cw, conv_buf, s_raw, s_mixed, mixed, slots, acc, par, i_conv, i_rows, i_rows if places is None else places,
            C=c, RAW_STRIDE=stride, W=w, WMAX=wmax, SPEC=is_spec, BC=bc, CS=3 if conv_cm else 1, TS=1 if conv_cm else c,
            INTER=is_inter, IWIN=i_win, SLOT=conv_buf.stride(0), ROW=i_conv.stride(0) if is_inter else 0, PLACED=is_inter and places is not None, **layout, num_warps=1)
    bk = triton.next_power_of_2(kd)
    bv, warps = delta_tiles(vd, tiles)                       # v100 (7a): Basalt's warp a value row; ``tiles`` = the reference form
    if triton.cdiv(kd, bk) != 1:
        raise ValueError("gdp_step: one key tile a program")
    _gdp_delta_kernel[(triton.cdiv(vd, bv), b_n * h)](
        mixed, s_mixed, dec_src, s_g, s_b, a_log, dt_bias, s_buf, o, slots, acc, par, float(kd) ** -0.5,
        float(lower) if lower is not None else 0.0, i_ssm, i_rows, i_rows if places is None else places,
        H=h, K=kd, V=vd, R=r, W=w, WMAX=wmax, C=c, QDIM=qdim, KDIM=kdim, LIN_STRIDE=dec_stride, DEC_OFF=dec_off,
        BETA_OFF=dec_off + h, HAS_LOWER=lower is not None, SPEC=is_spec, BV=bv, BK=bk, INTER=is_inter, ID=i_d,
        INTERP=str(os.environ.get("TRITON_INTERPRET", "") or "") not in ("", "0"), SLOT=s_buf.stride(0), ROW=i_ssm.stride(0) if is_inter else 0, PLACED=is_inter and places is not None,
        num_warps=warps, num_stages=3)
    _gdp_out_kernel[(rows, h)](
        o, gate if parts else lin, o_norm, y, float(eps), H=h, V=vd, LIN_STRIDE=h * vd if parts else stride, GATE_OFF=0 if parts else c,
        BV=triton.next_power_of_2(vd), num_warps=1)
    return y


def reference_step(raw: torch.Tensor, gate: torch.Tensor, ab: torch.Tensor, *, cw: torch.Tensor, tail: torch.Tensor, s0: torch.Tensor, a_log: torch.Tensor, dt_bias: torch.Tensor,
                   o_norm: torch.Tensor, heads: int, key_dim: int, value_dim: int, householder: int, eps: float, lower: Optional[float] = None
                   ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """v100-1224: the step written out in float64, what the three kernels are measured against. ``raw`` [B, W, C] the q | k | v rows of W tokens of B sequences, ``gate`` [B, W, H V],
    ``ab`` [B, W, H + H R] decay | beta logits, ``tail`` [B, 3, C] the committed conv rows, ``s0`` [B, H, V, K] the committed state -> (y [B, W, H V], the state after every token
    [B, W, H, V, K], the conv window [B, C, W + 2])."""
    f = lambda t: t.to(torch.float64)                                                     # noqa: E731
    h, kd, vd, r = int(heads), int(key_dim), int(value_dim), int(householder)
    b, w, c = (int(n) for n in raw.shape)
    seq, taps = torch.cat((f(tail), f(raw)), dim=1), f(cw)
    conv = sum(seq[:, j:j + w] * taps[:, j] for j in range(GDP_TAPS))
    mixed = conv * torch.sigmoid(conv)
    unit = lambda t: t / (t.pow(2).sum(-1, keepdim=True) + 1e-6).sqrt()                    # noqa: E731
    q = unit(mixed[..., : h * kd].reshape(b, w, h, kd)) * float(kd) ** -0.5
    k = unit(mixed[..., h * kd: h * kd * (1 + r)].reshape(b, w, h, r, kd))
    v = mixed[..., h * kd * (1 + r):].reshape(b, w, h, r, vd)
    g = -torch.exp(f(a_log)) * torch.nn.functional.softplus(f(ab)[..., :h] + f(dt_bias))
    if lower is not None:
        g = g.clamp_min(float(lower))
    beta = torch.sigmoid(f(ab)[..., h:]).reshape(b, w, h, r)
    s, states, outs = f(s0), [], []
    for t in range(w):
        s = s * torch.exp(g[:, t])[..., None, None]
        for i in range(r):
            kk = k[:, t, :, i]
            e = (v[:, t, :, i] - torch.einsum("bhvk,bhk->bhv", s, kk)) * beta[:, t, :, i, None]
            s = s + e[..., None] * kk[:, :, None, :]
        states.append(s)
        outs.append(torch.einsum("bhvk,bhk->bhv", s, q[:, t]))
    y = torch.stack(outs, dim=1) * (f(gate) * torch.sigmoid(f(gate))).reshape(b, w, h, vd)
    y = y / (y.pow(2).mean(-1, keepdim=True) + float(eps)).sqrt() * f(o_norm).reshape(h, vd)
    return y.reshape(b, w, h * vd), torch.stack(states, dim=1), seq[:, 1:].transpose(1, 2)


def delta_tiles_case(device, heads: int, key_dim: int, value_dim: int, householder: int, width: int = 4, seqs: int = 2,
                     dtype: torch.dtype = torch.bfloat16, seed: int = 1221, param_dtype: torch.dtype = torch.float32):
    """Random inputs of one gdp_step call (``seqs`` sequences x ``width`` tokens, the decay | beta columns in ``lin``) and the runtime
    pool's intermediate caches -- the boot self-test's and the tests' case. -> (kwargs of gdp_step without ``inter`` / ``tiles``, the
    intermediate caches' shapes)."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    h, kd, vd, r, w = int(heads), int(key_dim), int(value_dim), int(householder), int(width)
    c = h * kd + h * r * kd + h * r * vd
    cols = c + h * vd + h + h * r
    # v100 7a-1 fix: every tensor in the MODEL's dtype, named (boot b50c3cb75f: under the loader's default dtype bf16 the unnamed randn made
    # bf16 parameters -- GDPMixer: A_log / dt_bias float32, cw_all / o_norm / lin / conv_buf the model dtype, the state float32)
    rnd = lambda *s, sc=1.0: (torch.randn(*s, generator=g, dtype=torch.float32) * sc)  # noqa: E731
    kw = dict(lin=rnd(seqs * w, cols).to(dtype).to(device), cw=rnd(c, GDP_TAPS, sc=0.5).to(dtype).to(device),
              conv_buf=rnd(seqs + 1, GDP_TAPS - 1, c).to(dtype).to(device), s_buf=rnd(seqs + 1, h, vd, kd, sc=0.1).to(device),
              slots=torch.tensor([seqs - i for i in range(seqs)], dtype=torch.int64).to(device),
              a_log=rnd(h, sc=0.3).to(param_dtype).to(device), dt_bias=rnd(h, sc=0.3).to(param_dtype).to(device),
              o_norm=(rnd(h * vd, sc=0.1) + 1.0).to(dtype).to(device),
              heads=h, key_dim=kd, value_dim=vd, householder=r, eps=1e-6, lower=None, width=w)
    return kw, ((seqs + 1, w, h, vd, kd), (seqs + 1, c, w + 2))


def delta_tiles_selftest(device, heads: int, key_dim: int, value_dim: int, householder: int, width: int = 4) -> str:
    """v100 (7a): on the card, the delta kernel in Basalt's tile (``delta_tiles``: a warp a value row) against the reference tile
    (``REFERENCE_TILES``, fla's) at the model's geometry: a decode step (the state it leaves) and a verify pass on the runtime pool's
    intermediate caches (the states after every token), bf16 activations. The outputs y under the tolerance contract (tol_pair), the
    float32 states to 1e-5 relative (the key reductions may sum in another order). -> one line; a difference turns its way off (:data:`_OFF`), named."""
    from flliper.srt.layers.formhp_tolerance import tol_pair

    kw, (ssm_shape, conv_shape) = delta_tiles_case(device, heads, key_dim, value_dim, householder, width)
    out = {}
    for name, tl_ in (("ref", REFERENCE_TILES), ("new", None)):
        a = dict(kw, s_buf=kw["s_buf"].clone(), conv_buf=kw["conv_buf"].clone())
        y_dec = gdp_step(**a, tiles=tl_)
        b = dict(kw, s_buf=kw["s_buf"].clone(), conv_buf=kw["conv_buf"].clone())
        i_ssm = torch.zeros(ssm_shape, dtype=torch.float32, device=device)
        i_conv = torch.zeros(conv_shape, dtype=kw["lin"].dtype, device=device)
        irows = kw["slots"].clone()
        y_int = gdp_step(**b, inter=(i_ssm, i_conv, irows), conv_cm=False, tiles=tl_)
        out[name] = (y_dec, a["s_buf"], y_int, i_ssm)
    # v100 1c: the INTER pass's conv one token a program = one program walking the tokens (output, states, the pool's window), by the tolerance contract
    # (nemochonk-1222: it asked for the same bits and stopped the boot without them; no bit identity of arithmetic)
    conv_same = []
    for form in ("seq", "tok"):
        b2 = dict(kw, s_buf=kw["s_buf"].clone(), conv_buf=kw["conv_buf"].clone())
        i_ssm2 = torch.zeros(ssm_shape, dtype=torch.float32, device=device)
        i_conv2 = torch.zeros(conv_shape, dtype=kw["lin"].dtype, device=device)
        y2 = gdp_step(**b2, inter=(i_ssm2, i_conv2, kw["slots"].clone()), conv_cm=False, conv=form)
        conv_same.append((y2, i_ssm2, i_conv2))
    for k_, what in enumerate(("y", "intermediate states", "intermediate conv window")):
        ok, why, _w = tol_pair(conv_same[0][k_], conv_same[1][k_])
        if not ok:
            _OFF["conv"] = f"the verify conv one token a program differs from the sequence conv ({what}: {why}) -- it stays the sequence conv (as FLLIPER_ML5_GDP_CONV=seq)"
            break
    for i, what in enumerate(("decode y", "decode state", "verify y", "verify states")):
        ref, got = out["ref"][i], out["new"][i]
        if ref.dtype == torch.float32:
            ok = bool(((ref - got).abs() <= 1e-5 * (1.0 + ref.abs())).all())
            why = "" if ok else f"max {float((ref - got).abs().max()):.3g}"
        else:
            ok, why, _w = tol_pair(ref, got)
        if not ok:
            _OFF["tiles"] = f"{what}: Basalt's tile {delta_tiles(value_dim)} differs from the reference {REFERENCE_TILES} ({why}) -- the delta kernel keeps the reference tile"
            break
    if _OFF:
        return "; ".join(_OFF.values())
    return (f"tiles {delta_tiles(value_dim)} (BV, warps) against the reference {REFERENCE_TILES} at H {heads} K {key_dim} V {value_dim} "
            f"R {householder}, {width} tokens: decode + verify (intermediate states) within the tolerance contract; verify conv "
            f"{conv_form()} (one token a program = the sequence conv by the tolerance contract)")
