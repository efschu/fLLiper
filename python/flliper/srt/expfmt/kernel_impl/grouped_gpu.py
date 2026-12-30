# SPDX-License-Identifier: Apache-2.0
"""formhp-coldh2d-1031 (3/n): THE GPU row kernel of every group-quantised expert format, straight on the grouped-blk rows.

A format brings (a) a GPU MoE kernel over a slot list and
(b) a CPU kernel; no stage refuses it. The group formats had (b) (``layers/moe/csrc/formhp_grouped_blk.h``, AVX2) and Marlin for the
descriptors Marlin has an instance for; every other descriptor (int 2/3/5/6/7 bit, int-zp 8 bit, groups Marlin lacks, fp8 groups other
than channel / 128) had NO GPU kernel, so the cold ring and the zero-copy assist refused them, and the zero-copy assist refused every
group format (its kernel decodes ggml NVFP4 / i4 rows only).

This module is the GPU twin of ``formhp_grouped_blk.h`` on the SAME bytes (the CPU tier's grouped-blk rows: a row of C values =
C/64 blocks of ``blk_bytes``: 64 codes LSB-first bit stream, the groups' scales as shipped, int-zp zero points, pad to 4):

  w = fp32(fp32(code - zp) * fp32(scale))                                     (fp kinds: the E2M1 / E4M3 value table)
  acc[L] = fma(w[v], x[v], acc[L])  for v = 64 b + 8 c + L, b then c ascending   (the AVX2 8-lane FMA order)
  y = ((a0 + a4) + (a2 + a6)) + ((a1 + a5) + (a3 + a7))                        (the _mm hsum)
  ff = (g / (1 + det_expf(-g))) * u,  g = y_gate * sg,  u = y_up * su          (formhp_det_exp.h, ported op for op)
  down = y * sd;  per token o = fma(w_k, down_k, o) over the live slots in ascending k   (the tier's combine)

so a row gives the CPU door's bits (the GPU parity script checks it on a 3080 / 5090; the Triton interpreter on the CPU is
tolerance-checked: its fma is not guaranteed fused). One call = one layer's lanes ``slots`` [T, K] (row id or -1) over ONE row
tensor (any strides: a ring on the card, or a mapped host view -- the zero-copy assist reads the host rows over the link).
Dead lanes return at once (graph-capture safe: no host read, no data-dependent shape). Per-row factors sg / su / sd optional.

Users: the cold ring for descriptors without a Marlin instance (identity converter, grouped layer call), the zero-copy assist for
every group descriptor. Notaus: FLLIPER_FORMHP_GROUPED_GPU=0 (the stages fall back to their old refusal by name).
Fremdprojekte: the arithmetic is ``formhp_grouped_blk.h`` (this tree; llama.cpp ggml-cpu block structure, MIT); the bit-stream decode
is the same LSB-first stream as GPTQ/AWQ packing (gptq_marlin_repack reads it too). Nothing imported.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

import torch

try:
    import triton
    import triton.language as tl
except Exception:  # noqa: BLE001 -- no triton: the stage refuses by name (grouped_gpu_refusal)
    triton = None
    tl = None

__all__ = ["GroupedBlkBlock", "grouped_gpu_on", "grouped_gpu_refusal", "masked_moe", "tables"]

BLK = 64
_KIND = {"int-sym": 0, "int-zp": 1, "fp4-e2m1": 2, "fp8-e4m3": 3}
_SDT = {"float16": 0, "bfloat16": 1, "float32": 2, "float8_e8m0fnu": 3, "float8_e4m3fn": 4}


def grouped_gpu_on() -> bool:
    return os.environ.get("FLLIPER_FORMHP_GROUPED_GPU", "1").strip().lower() not in ("0", "off", "false")


def grouped_gpu_refusal(d) -> Optional[str]:
    """None when this kernel computes descriptor ``d`` on its grouped-blk rows (the same rows the CPU stage holds), else why not."""
    if not grouped_gpu_on():
        return "FLLIPER_FORMHP_GROUPED_GPU=0 (Notaus)"
    if triton is None:
        return "triton is not importable in this process"
    from flliper.srt.expfmt.kernel_impl import grouped_cpu as gc

    why = gc.cpu_refusal(d)
    return None if why is None else f"no grouped-blk rows for this descriptor ({why})"


_TABLES = {}


def tables(device) -> torch.Tensor:
    """[16 + 256] fp32: the E2M1 values then the E4M3 values (formhp_grouped_blk.h ``Tables``), once per device."""
    key = str(torch.device(device))
    t = _TABLES.get(key)
    if t is None:
        e2m1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]
        e4m3 = []
        import math

        for u in range(256):
            s, e, m = u >> 7, (u >> 3) & 15, u & 7
            if e == 15 and m == 7:
                v = float("nan")
            elif e == 0:
                v = math.ldexp(float(m), -9)
            else:
                v = math.ldexp(1.0 + m / 8.0, e - 7)
            e4m3.append(-v if s else v)
        t = torch.tensor(e2m1 + e4m3, dtype=torch.float32, device=device)
        _TABLES[key] = t
    return t


@dataclass
class GroupedBlkBlock:
    """A slot-addressed stack of grouped-blk experts (``w13`` uint8 [S, 2I, H/64, B] gate rows then up rows, ``w2`` uint8
    [S, H, I/64, B]; any strides on the slot dimension) + its descriptor; optional per-slot factors. The tier call
    (formhp_marlin_grouped.marlin_masked_moe) hands it to :func:`masked_moe` (``foreign`` + the group format's ``owns_arena``)."""

    w13: torch.Tensor
    w2: torch.Tensor
    desc: object
    sg: Optional[torch.Tensor] = None
    su: Optional[torch.Tensor] = None
    sd: Optional[torch.Tensor] = None
    foreign = True

    @property
    def num_experts(self) -> int:
        return int(self.w13.shape[0])

    @property
    def inter(self) -> int:
        # nemochonk-1219 (e1): the down rows' K (blocks x 64) -- NOT half the first GEMM's rows: a one-matrix expert's w13 is the up
        # rows alone ([S, I, H/64, B]); read as halves it would compute SwiGLU over the wrong rows and run w2 past the workspace
        return int(self.w2.shape[2]) * BLK

    @property
    def hidden(self) -> int:
        return int(self.w2.shape[1])

    @property
    def shards(self) -> int:
        """Matrices in the first GEMM (2 = gate rows then up rows, 1 = the up rows alone), read off the stacks' shapes."""
        from flliper.srt.expfmt.kernel_impl import grouped_cpu as gc

        return gc.rows_shards(int(self.w13.shape[1]), self.inter, "a grouped-blk stack")


def _geom(d):
    from flliper.srt.expfmt.kernel_impl import grouped_cpu as gc

    code, n_s, sb, zp, B = gc.geom(d)
    return code, n_s, sb, zp, B


if triton is not None:

    @triton.jit
    def _det_expf(x):
        # formhp_det_exp.h op for op; rint by the 1.5 * 2^23 add (exact round-half-even for |x| < 2^22, IEEE rn on card and numpy)
        t = x * 1.44269504088896341
        n = (t + 12582912.0) - 12582912.0
        r = tl.fma(-n, 0.693359375, x)
        r = tl.fma(-n, -2.12194440e-4, r)
        p = tl.fma(tl.zeros_like(r) + 1.9875691500e-4, r, 1.3981999507e-3)
        p = tl.fma(p, r, 8.3334519073e-3)
        p = tl.fma(p, r, 4.1665795894e-2)
        p = tl.fma(p, r, 1.6666665459e-1)
        p = tl.fma(p, r, 5.0000001201e-1)
        r2 = r * r
        y = tl.fma(p, r2, r)
        y = y + 1.0
        ni = n.to(tl.int32)
        big = ni > 127
        y = tl.where(big, y * 2.0, y)
        ni = tl.where(big, ni - 1, ni)
        ni = tl.maximum(ni, -126)
        res = y * ((ni + 127) << 23).to(tl.float32, bitcast=True)
        res = tl.where(x > 88.72283935546875, float("inf"), res)
        res = tl.where(x < -87.33654022216797, 0.0, res)
        return tl.where(x != x, x, res)

    @triton.jit
    def _scale_zp(W, off, TAB, K_GRP: tl.constexpr, CODE_B: tl.constexpr, NS: tl.constexpr, SB: tl.constexpr, SDT: tl.constexpr,
                  KIND: tl.constexpr, ZPC: tl.constexpr, mask):
        """The scale and the zero point (fp32) of group K_GRP of the blocks at byte offsets ``off`` [R] (formhp_grouped_blk.h
        block_sz)."""
        p = CODE_B + K_GRP * SB
        if SDT == 0:
            u = tl.load(W + off + p, mask=mask, other=0).to(tl.int32) | (tl.load(W + off + p + 1, mask=mask, other=0).to(tl.int32) << 8)
            sc = u.to(tl.int16).to(tl.float16, bitcast=True).to(tl.float32)
        elif SDT == 1:
            u = tl.load(W + off + p, mask=mask, other=0).to(tl.int32) | (tl.load(W + off + p + 1, mask=mask, other=0).to(tl.int32) << 8)
            sc = (u << 16).to(tl.float32, bitcast=True)
        elif SDT == 2:
            u = (tl.load(W + off + p, mask=mask, other=0).to(tl.int32)
                 | (tl.load(W + off + p + 1, mask=mask, other=0).to(tl.int32) << 8)
                 | (tl.load(W + off + p + 2, mask=mask, other=0).to(tl.int32) << 16)
                 | (tl.load(W + off + p + 3, mask=mask, other=0).to(tl.int32) << 24))
            sc = u.to(tl.float32, bitcast=True)
        elif SDT == 3:
            b = tl.load(W + off + p, mask=mask, other=127).to(tl.int32)
            sc = tl.where(b == 0, (0x00400000 + b * 0).to(tl.float32, bitcast=True), (b << 23).to(tl.float32, bitcast=True))
            sc = tl.where(b == 255, float("nan"), sc)
        else:
            b = tl.load(W + off + p, mask=mask, other=0).to(tl.int32)
            sc = tl.load(TAB + 16 + b, mask=mask, other=0.0)
        if KIND == 1:
            zf = tl.load(W + off + CODE_B + NS * SB + K_GRP, mask=mask, other=0).to(tl.float32)
        elif KIND == 0:
            zf = tl.zeros_like(sc) + ZPC
        else:
            zf = tl.zeros_like(sc)
        return sc, zf

    @triton.jit
    def _chunk_w(W, off, TAB, C: tl.constexpr, BITS: tl.constexpr, KIND: tl.constexpr, sc, zf, mask, Q4: tl.constexpr,
                 COFF: tl.constexpr):
        """The 8 fp32 weights [R, 8] of chunk C (values 8C .. 8C+7) of the blocks at byte offsets ``off`` [R]. formhp-awqway-1031
        ``Q4``: q4w16 rows (the 4-bit integer formats on the NVFP4 way) -- the 32 code bytes at COFF in the ggml nibble order (byte
        8m + i: value 16m + i low nibble, 16m + 8 + i high)."""
        lane = tl.arange(0, 8)
        m2 = mask[:, None]
        if Q4:
            v4 = C * 8 + lane
            byte = COFF + (v4 // 16) * 8 + (v4 % 8)
            shift = ((v4 % 16) // 8) * 4
            q = (tl.load(W + off[:, None] + byte[None, :], mask=m2, other=0).to(tl.int32) >> shift[None, :]) & 15
            v = q.to(tl.float32) - zf[:, None]
            return v * sc[:, None]
        bitpos = (C * 8 + lane) * BITS
        byte = bitpos // 8
        shift = bitpos % 8
        lo = tl.load(W + off[:, None] + byte[None, :], mask=m2, other=0).to(tl.int32)
        if BITS == 8:
            q = lo
        else:
            hi = tl.load(W + off[:, None] + byte[None, :] + 1, mask=m2 & ((shift[None, :] + BITS) > 8), other=0).to(tl.int32)
            q = ((lo | (hi << 8)) >> shift[None, :]) & ((1 << BITS) - 1)
        if KIND <= 1:
            v = q.to(tl.float32) - zf[:, None]
        elif KIND == 2:
            v = tl.load(TAB + (q & 15), mask=m2, other=0.0)
        else:
            v = tl.load(TAB + 16 + (q & 255), mask=m2, other=0.0)
        return v * sc[:, None]

    @triton.jit
    def _row_dot(W, row_off, X, xoff, nb, TAB, B: tl.constexpr, BITS: tl.constexpr, KIND: tl.constexpr, GROUP: tl.constexpr,
                 NS: tl.constexpr, CODE_B: tl.constexpr, SB: tl.constexpr, SDT: tl.constexpr, ZPC: tl.constexpr, R: tl.constexpr,
                 mask, Q4: tl.constexpr, COFF: tl.constexpr):
        """y [R] = dot(rows at ``row_off``, X[xoff ..]) in the AVX2 order (8 lanes, blocks then chunks, the _mm hsum)."""
        acc = tl.zeros((R, 8), dtype=tl.float32)
        lane = tl.arange(0, 8)
        for b in range(nb):
            off = row_off + b * B
            if NS == 1:
                sc, zf = _scale_zp(W, off, TAB, 0, CODE_B, NS, SB, SDT, KIND, ZPC, mask)
            for c in tl.static_range(8):
                if NS != 1:
                    sc, zf = _scale_zp(W, off, TAB, (c * 8) // GROUP, CODE_B, NS, SB, SDT, KIND, ZPC, mask)
                w = _chunk_w(W, off, TAB, c, BITS, KIND, sc, zf, mask, Q4, COFF)
                x8 = tl.load(X + xoff + b * 64 + c * 8 + lane)
                acc = tl.fma(w, x8[None, :], acc)
        s4 = tl.sum(tl.reshape(acc, (R, 2, 4)), axis=1)     # s4[i] = a[i] + a[i + 4]
        s2 = tl.sum(tl.reshape(s4, (R, 2, 2)), axis=1)      # s2[i] = s4[i] + s4[i + 2]
        return tl.sum(s2, axis=1)                           # s2[0] + s2[1]

    @triton.jit
    def _gu_kernel(X, W13, SLOT, SG, SU, HB, TAB, kk, K, HID, I, nb_h, s_e, s_r, HAS_F: tl.constexpr, B: tl.constexpr,
                   BITS: tl.constexpr, KIND: tl.constexpr, GROUP: tl.constexpr, NS: tl.constexpr, CODE_B: tl.constexpr,
                   SB: tl.constexpr, SDT: tl.constexpr, ZPC: tl.constexpr, R: tl.constexpr, Q4: tl.constexpr, COFF: tl.constexpr):
        t = tl.program_id(0)
        s = tl.load(SLOT + t * K + kk)
        if s < 0:
            return
        rows = tl.program_id(1) * R + tl.arange(0, R)
        mask = rows < I
        base = s.to(tl.int64) * s_e
        xoff = t.to(tl.int64) * HID
        yg = _row_dot(W13, base + rows.to(tl.int64) * s_r, X, xoff, nb_h, TAB, B, BITS, KIND, GROUP, NS, CODE_B, SB, SDT, ZPC, R,
                      mask, Q4, COFF)
        yu = _row_dot(W13, base + (rows + I).to(tl.int64) * s_r, X, xoff, nb_h, TAB, B, BITS, KIND, GROUP, NS, CODE_B, SB, SDT,
                      ZPC, R, mask, Q4, COFF)
        if HAS_F:
            g = yg * tl.load(SG + s)
            u = yu * tl.load(SU + s)
        else:
            g = yg
            u = yu
        ff = (g / (1.0 + _det_expf(-g))) * u
        tl.store(HB + t.to(tl.int64) * I + rows, ff, mask=mask)

    @triton.jit
    def _bf16_rne(v):
        # fp32 -> bf16 -> fp32, round to nearest even: formhp_grouped_blk.h ``fhg::bf16_rne`` op for op (bits + 0x7fff + the kept LSB,
        # the low half dropped; NaN -> the canonical quiet NaN). Integer ops: no dependence on how a target lowers the bf16 cast.
        u = v.to(tl.int32, bitcast=True)
        u = (u + (((u >> 16) & 1) + 0x7FFF)) & -65536
        r = u.to(tl.float32, bitcast=True)
        return tl.where(v != v, float("nan"), r)

    @triton.jit
    def _tanh64(z):
        # tanh in float64 without an extern call (the interpreter runs it): (1 - e) / (1 + e), e = exp(-2|z|); below 1e-3 the odd
        # series (the quotient loses 1 - e there). Relative error < 6e-14: rounded to fp32 it is the correctly rounded fp32 tanh in
        # all but ~1e-6 of the inputs -- the value of fhg::clamped_relu2's std::tanh(double) and of the float64 oracle.
        a = tl.abs(z)
        e = tl.exp(-2.0 * a)
        big = (1.0 - e) / (1.0 + e)
        z2 = z * z
        small = a * (1.0 + z2 * (-1.0 / 3.0 + z2 * (2.0 / 15.0 + z2 * (-17.0 / 315.0))))
        t = tl.where(a < 1.0e-3, small, big)
        return tl.where(z < 0.0, -t, t)

    @triton.jit
    def _u_kernel(X, W13, SLOT, SU, HB, TAB, kk, K, HID, I, nb_h, s_e, s_r, CLAMP: tl.constexpr, HAS_F: tl.constexpr, B: tl.constexpr,
                  BITS: tl.constexpr, KIND: tl.constexpr, GROUP: tl.constexpr, NS: tl.constexpr, CODE_B: tl.constexpr,
                  SB: tl.constexpr, SDT: tl.constexpr, ZPC: tl.constexpr, R: tl.constexpr, Q4: tl.constexpr, COFF: tl.constexpr):
        # nemochonk-1219 (e1): the first GEMM of the ONE-MATRIX kind -- ff = bf16(relu(bf16(clamp * tanh(su u / clamp)))^2), the chain
        # of formhp_grouped_blk.h ``fhg::clamped_relu2`` / grouped_common.clamped_relu2_f32 op for op
        t = tl.program_id(0)
        s = tl.load(SLOT + t * K + kk)
        if s < 0:
            return
        rows = tl.program_id(1) * R + tl.arange(0, R)
        mask = rows < I
        base = s.to(tl.int64) * s_e
        xoff = t.to(tl.int64) * HID
        yu = _row_dot(W13, base + rows.to(tl.int64) * s_r, X, xoff, nb_h, TAB, B, BITS, KIND, GROUP, NS, CODE_B, SB, SDT, ZPC, R,
                      mask, Q4, COFF)
        if HAS_F:
            u = yu * tl.load(SU + s)
        else:
            u = yu
        z = u / CLAMP
        c = _tanh64(z.to(tl.float64)).to(tl.float32) * CLAMP
        r = _bf16_rne(c)
        r = tl.where(r < 0.0, 0.0, r)
        tl.store(HB + t.to(tl.int64) * I + rows, _bf16_rne(r * r), mask=mask)

    @triton.jit
    def _down_kernel(HB, W2, SLOT, WT, SD, O, TAB, kk, K, HID, I, nb_i, s_e, s_r, HAS_F: tl.constexpr, B: tl.constexpr,
                     BITS: tl.constexpr, KIND: tl.constexpr, GROUP: tl.constexpr, NS: tl.constexpr, CODE_B: tl.constexpr,
                     SB: tl.constexpr, SDT: tl.constexpr, ZPC: tl.constexpr, R: tl.constexpr, Q4: tl.constexpr, COFF: tl.constexpr):
        t = tl.program_id(0)
        s = tl.load(SLOT + t * K + kk)
        if s < 0:
            return
        rows = tl.program_id(1) * R + tl.arange(0, R)
        mask = rows < HID
        base = s.to(tl.int64) * s_e
        y = _row_dot(W2, base + rows.to(tl.int64) * s_r, HB, t.to(tl.int64) * I, nb_i, TAB, B, BITS, KIND, GROUP, NS, CODE_B, SB,
                     SDT, ZPC, R, mask, Q4, COFF)
        if HAS_F:
            y = y * tl.load(SD + s)
        w = tl.load(WT + t * K + kk)
        optr = O + t.to(tl.int64) * HID + rows
        o = tl.load(optr, mask=mask, other=0.0)
        tl.store(optr, tl.fma(tl.zeros_like(y) + w, y, o), mask=mask)

    @triton.jit
    def _act_rows_kernel(G, O, NV, R, NI, NV_FIXED, USE_NV: tl.constexpr, CLAMP: tl.constexpr, RB: tl.constexpr, CB: tl.constexpr,
                         LIVE_ONLY: tl.constexpr):
        # nemochonk-1220 (v100 S1): the one-matrix kind's activation over the [R, NI] first-stage rows ANOTHER stage computed (the V100's TurboMind
        # stage writes fp16): rows < nvalid get bf16(relu(bf16(clamp * tanh(g / clamp)))^2) -- _u_kernel's chain op for op, so a card without bf16
        # holds the model's bf16 roundings exactly; the rows beyond are 0 (LIVE_ONLY: not written at all)
        r = tl.program_id(0) * RB + tl.arange(0, RB)[:, None]
        col = tl.program_id(1) * CB + tl.arange(0, CB)[None, :]
        if USE_NV:
            nvalid = tl.load(NV)
        else:
            nvalid = NV_FIXED
        if LIVE_ONLY:
            # nemochonk-1220 (v10, device 20.12.2026 "FORMHP-PEER-PFTIME rank=4 ... mid_ms=161.5 ... us_per_piece=...,mid:2884" with 1-2 experts
            # a layer: the prefill piece ran this fp64 tanh over all R x NI rows of the bucket) -- a block of dead rows computes and writes nothing
            if tl.program_id(0) * RB >= nvalid:
                return
        mk = (r < nvalid) & (col < NI)
        g = tl.load(G + r.to(tl.int64) * NI + col, mask=mk, other=0.0).to(tl.float32)
        z = g / CLAMP
        c = _tanh64(z.to(tl.float64)).to(tl.float32) * CLAMP
        v = _bf16_rne(c)
        v = tl.where(v < 0.0, 0.0, v)
        v = _bf16_rne(v * v)
        if LIVE_ONLY:
            tl.store(O + r.to(tl.int64) * NI + col, v.to(O.dtype.element_ty), mask=mk)
        else:
            tl.store(O + r.to(tl.int64) * NI + col, v.to(O.dtype.element_ty), mask=(r < R) & (col < NI))

    # ---- nemochonk-1219 (e29a): ALL K lanes in one launch per kernel -- 2 K + 0 launches a layer became 3 (device 20.12.2026:
    # the zero-copy assist's format path ran its 20 launches a layer as captured graph nodes with nothing owned, host_zc_ms 0.72-0.75 and
    # the 3080s' peer_wait 1.73-2.00 ms a round: decode 113.9-117.2 against 129.4). Program (t * K + kk, row tile): the SAME row dots as
    # _u_kernel / _gu_kernel / _down_kernel of lane kk (the same code, the token t = program // K), the lanes' y kept apart; the combine
    # then adds them per token in ascending k exactly as the per-lane _down_kernel did (o = 0, o = fma(w, y, o) for every live lane, a
    # dead lane leaves o as it is) -- the same bits.
    #
    # nemochonk-1219 (e29): STAGED -- a lane whose row the call staged (``SLOT2`` = its item, >= 0) reads the item's copy in the card's
    # stage buffer ``W13S`` (item stride ``s_e2``, the row layout of the source), any other live lane reads the source rows as before
    # (an item beyond the stage's capacity: correct, only not faster). The row dots are the same code on the same bytes: the same bits.
    @triton.jit
    def _src(W, WS, SLOT2, tk, s, s_e, s_e2, STAGED: tl.constexpr):
        """nemochonk-1219 (e29): (rows, base) of lane ``tk`` -- the stage buffer when its row was staged, else the source."""
        if STAGED:
            it = tl.load(SLOT2 + tk)
            if it >= 0:
                Wp = WS
                base = it.to(tl.int64) * s_e2
            else:
                Wp = W
                base = s.to(tl.int64) * s_e
        else:
            Wp = W
            base = s.to(tl.int64) * s_e
        return Wp, base

    @triton.jit
    def _gu_lanes_kernel(X, W13, SLOT, SG, SU, HB, TAB, K, HID, I, nb_h, s_e, s_r, W13S, SLOT2, s_e2, HAS_F: tl.constexpr,
                         B: tl.constexpr, BITS: tl.constexpr, KIND: tl.constexpr, GROUP: tl.constexpr, NS: tl.constexpr,
                         CODE_B: tl.constexpr, SB: tl.constexpr, SDT: tl.constexpr, ZPC: tl.constexpr, R: tl.constexpr, Q4: tl.constexpr,
                         COFF: tl.constexpr, STAGED: tl.constexpr):
        tk = tl.program_id(0)
        s = tl.load(SLOT + tk)
        if s < 0:
            return
        t = tk // K
        rows = tl.program_id(1) * R + tl.arange(0, R)
        mask = rows < I
        Wp, base = _src(W13, W13S, SLOT2, tk, s, s_e, s_e2, STAGED)
        xoff = t.to(tl.int64) * HID
        yg = _row_dot(Wp, base + rows.to(tl.int64) * s_r, X, xoff, nb_h, TAB, B, BITS, KIND, GROUP, NS, CODE_B, SB, SDT, ZPC, R,
                      mask, Q4, COFF)
        yu = _row_dot(Wp, base + (rows + I).to(tl.int64) * s_r, X, xoff, nb_h, TAB, B, BITS, KIND, GROUP, NS, CODE_B, SB, SDT,
                      ZPC, R, mask, Q4, COFF)
        if HAS_F:
            g = yg * tl.load(SG + s)
            u = yu * tl.load(SU + s)
        else:
            g = yg
            u = yu
        ff = (g / (1.0 + _det_expf(-g))) * u
        tl.store(HB + tk.to(tl.int64) * I + rows, ff, mask=mask)

    @triton.jit
    def _u_lanes_kernel(X, W13, SLOT, SU, HB, TAB, K, HID, I, nb_h, s_e, s_r, W13S, SLOT2, s_e2, CLAMP: tl.constexpr,
                        HAS_F: tl.constexpr, B: tl.constexpr, BITS: tl.constexpr, KIND: tl.constexpr, GROUP: tl.constexpr,
                        NS: tl.constexpr, CODE_B: tl.constexpr, SB: tl.constexpr, SDT: tl.constexpr, ZPC: tl.constexpr, R: tl.constexpr,
                        Q4: tl.constexpr, COFF: tl.constexpr, STAGED: tl.constexpr):
        tk = tl.program_id(0)
        s = tl.load(SLOT + tk)
        if s < 0:
            return
        t = tk // K
        rows = tl.program_id(1) * R + tl.arange(0, R)
        mask = rows < I
        Wp, base = _src(W13, W13S, SLOT2, tk, s, s_e, s_e2, STAGED)
        xoff = t.to(tl.int64) * HID
        yu = _row_dot(Wp, base + rows.to(tl.int64) * s_r, X, xoff, nb_h, TAB, B, BITS, KIND, GROUP, NS, CODE_B, SB, SDT, ZPC, R,
                      mask, Q4, COFF)
        if HAS_F:
            u = yu * tl.load(SU + s)
        else:
            u = yu
        z = u / CLAMP
        c = _tanh64(z.to(tl.float64)).to(tl.float32) * CLAMP
        r = _bf16_rne(c)
        r = tl.where(r < 0.0, 0.0, r)
        tl.store(HB + tk.to(tl.int64) * I + rows, _bf16_rne(r * r), mask=mask)

    @triton.jit
    def _down_lanes_kernel(HB, W2, SLOT, SD, Y, TAB, HID, I, nb_i, s_e, s_r, W2S, SLOT2, s_e2, HAS_F: tl.constexpr, B: tl.constexpr,
                           BITS: tl.constexpr, KIND: tl.constexpr, GROUP: tl.constexpr, NS: tl.constexpr, CODE_B: tl.constexpr,
                           SB: tl.constexpr, SDT: tl.constexpr, ZPC: tl.constexpr, R: tl.constexpr, Q4: tl.constexpr, COFF: tl.constexpr,
                           STAGED: tl.constexpr):
        tk = tl.program_id(0)
        s = tl.load(SLOT + tk)
        if s < 0:
            return
        rows = tl.program_id(1) * R + tl.arange(0, R)
        mask = rows < HID
        Wp, base = _src(W2, W2S, SLOT2, tk, s, s_e, s_e2, STAGED)
        y = _row_dot(Wp, base + rows.to(tl.int64) * s_r, HB, tk.to(tl.int64) * I, nb_i, TAB, B, BITS, KIND, GROUP, NS, CODE_B, SB,
                     SDT, ZPC, R, mask, Q4, COFF)
        if HAS_F:
            y = y * tl.load(SD + s)
        tl.store(Y + tk.to(tl.int64) * HID + rows, y, mask=mask)

    @triton.jit
    def _combine_lanes_kernel(Y, SLOT, WT, O, K, HID, R: tl.constexpr):
        t = tl.program_id(0)
        rows = tl.program_id(1) * R + tl.arange(0, R)
        mask = rows < HID
        o = tl.zeros((R,), dtype=tl.float32)
        for kk in range(K):   # ascending k: the combine order of the tier
            s = tl.load(SLOT + t * K + kk)
            if s >= 0:
                w = tl.load(WT + t * K + kk)
                y = tl.load(Y + (t * K + kk).to(tl.int64) * HID + rows, mask=mask, other=0.0)
                o = tl.fma(tl.zeros_like(y) + w, y, o)
        tl.store(O + t.to(tl.int64) * HID + rows, o, mask=mask)

    # ---- nemochonk-1219 (e29): the zero-copy assist reads a row ONCE a call, in wide coalesced loads (Qwen's zc_slot pattern:
    # formhp_zc_kernels.cu zc_setup_kernel -> items, zc_stage -> the row copied before it is computed). Device 20.12.2026
    # (zc_profil.py): 222 / 354 / 404 us a lookup on the 5090 (15.9 / 10.0 / 8.8 GB/s; the link carries ~135 us an expert), one expert in
    # 4 tokens +1312 us = 4 x 328 -- the row kernels read the mapped host rows token by token in 1-byte loads (Befund 55 / 56).
    # N (= T x K) and NT never specialise the kernel: one compiled variant serves every window of a capture (the window sizes are
    # warmed per layer view, but a variant per "N divisible by 16" would be compiled -- and loaded -- inside a capture otherwise)
    @triton.jit(do_not_specialize=["N", "NT", "Z"])
    def _items_kernel(SLOT, N, NT, FLAG, ITEM_ROW, SLOT2, META, Z, NP: tl.constexpr, NTP: tl.constexpr):
        """ONE program: the distinct rows ``r`` (0 <= r < NT) of the call's N lanes -> items in ascending row order: ITEM_ROW[item] =
        row, SLOT2[lane] = the lane's item (-1: dead, or an item beyond the capacity Z -- that lane reads the source), META[0] = the
        items staged (<= Z), META[1] = the items beyond Z (a host check names them; the lanes stay correct). FLAG: NT int32 scratch."""
        r = tl.arange(0, NTP)
        rin = r < NT
        tl.store(FLAG + r, tl.zeros((NTP,), dtype=tl.int32), mask=rin)
        tl.debug_barrier()
        i = tl.arange(0, NP)
        s = tl.load(SLOT + i, mask=i < N, other=-1)
        ok = (s >= 0) & (s < NT)
        tl.store(FLAG + s, tl.full((NP,), 1, tl.int32), mask=ok)
        tl.debug_barrier()
        f = tl.load(FLAG + r, mask=rin, other=0)
        c = tl.cumsum(f, axis=0)                       # item of row r = c[r] - 1 where f[r] = 1
        n_items = tl.sum(f, axis=0)
        tl.store(ITEM_ROW + (c - 1), r, mask=rin & (f > 0) & (c <= Z))
        tl.debug_barrier()
        tl.store(FLAG + r, c, mask=rin & (f > 0))
        tl.debug_barrier()
        it = tl.load(FLAG + s, mask=ok, other=0) - 1
        tl.store(SLOT2 + i, tl.where(ok & (it < Z), it, -1), mask=i < N)
        tl.store(META, tl.minimum(n_items, Z))
        tl.store(META + 1, tl.maximum(n_items - Z, 0))

    @triton.jit
    def _stage_kernel(SRC, DST, ITEM_ROW, META, s_e_src, s_e_dst, n_units, CH: tl.constexpr, WORD: tl.constexpr):
        """Copies item ``program_id(0)``'s row (``n_units`` units of WORD bytes from SRC + row * s_e_src) to DST + item * s_e_dst,
        CH units a program -- contiguous, coalesced (WORD = 4: int32 units; strides and sizes in units)."""
        it = tl.program_id(0)
        if it >= tl.load(META):
            return
        row = tl.load(ITEM_ROW + it)
        o = tl.program_id(1) * CH + tl.arange(0, CH)
        m = o < n_units
        if WORD == 4:
            src = SRC.to(tl.pointer_type(tl.int32))
            dst = DST.to(tl.pointer_type(tl.int32))
        else:
            src = SRC
            dst = DST
        v = tl.load(src + row.to(tl.int64) * s_e_src + o, mask=m)
        tl.store(dst + it.to(tl.int64) * s_e_dst + o, v, mask=m)


def clamped_relu2_rows(g: torch.Tensor, clamp: float, nvalid: Optional[torch.Tensor] = None, out: Optional[torch.Tensor] = None,
                       live_only: bool = False) -> torch.Tensor:
    """nemochonk-1220 (v100 S1): ``out[r] = bf16(relu(bf16(clamp * tanh(g[r] / clamp)))^2)`` for the rows r < ``nvalid`` (a device scalar; None = every
    row), 0 beyond -- the one-matrix kind's activation (``grouped_common.clamped_relu2_f32``, THE definition; ``_u_kernel``'s chain) on a contiguous
    [R, I] tensor another stage wrote (fp16 / fp32 / bf16); ``out`` in ``g``'s dtype unless given. The values are bf16 values: held exactly by fp16
    in its normal range. Capturable (no host read). ``live_only`` (v10): the rows >= nvalid are neither computed nor written."""
    if triton is None:
        raise RuntimeError("clamped_relu2_rows: triton is not importable")
    if g.dim() != 2 or not g.is_contiguous():
        raise ValueError(f"clamped_relu2_rows: g must be a contiguous [R, I] tensor, got {tuple(g.shape)} contiguous={g.is_contiguous()}")
    R, I = int(g.shape[0]), int(g.shape[1])
    o = out if out is not None else torch.empty((R, I), dtype=g.dtype, device=g.device)
    if tuple(o.shape) != (R, I) or not o.is_contiguous():
        raise ValueError(f"clamped_relu2_rows: out {tuple(o.shape)} against g {(R, I)}")
    if R and I:
        RB, CB = 16, min(128, triton.next_power_of_2(I))
        _act_rows_kernel[(triton.cdiv(R, RB), triton.cdiv(I, CB))](g, o, nvalid if nvalid is not None else g, R, I, R,
                                                                   USE_NV=nvalid is not None, CLAMP=float(clamp), RB=RB, CB=CB,
                                                                   LIVE_ONLY=bool(live_only) and nvalid is not None)
    return o


def _consts(d):
    from flliper.srt.expfmt.kernel_impl import grouped_cpu as gc

    code, n_s, sb, zp, B = _geom(d)
    g = int(d.group_size)
    c = dict(B=int(B), BITS=int(d.bits), KIND=_KIND[d.number], GROUP=(g if 0 < g < BLK else BLK), NS=int(n_s), CODE_B=int(code),
             SB=int(sb), SDT=_SDT[d.scale_dtype], ZPC=(1 << (int(d.bits) - 1)) if d.number == "int-sym" else 0, Q4=False, COFF=0)
    if gc.q4way_active(d):
        # formhp-awqway-1031: the CPU rows are q4w16 (header first: scales / zeros at 0, the 32 code bytes at the header's end)
        h, _n_s, _sb, _zpb, b4 = gc.q4_geom(d)
        c.update(B=int(b4), CODE_B=0, Q4=True, COFF=int(h))
    return c


ROWS = 32  # output rows per program


def _moe_inputs(hidden_states: torch.Tensor, block: GroupedBlkBlock, ids_local: torch.Tensor, topk_weights: torch.Tensor, kind=None):
    """The checks and the operands of one grouped-blk tier call (shared by :func:`masked_moe` and :func:`masked_moe_per_lane`)."""
    if triton is None:
        raise RuntimeError("grouped GPU kernel: triton is not importable")
    d = block.desc
    T, K = int(ids_local.shape[0]), int(ids_local.shape[1])
    I, H = block.inter, block.hidden
    if int(hidden_states.shape[-1]) != H:
        raise ValueError(f"grouped GPU kernel: hidden {int(hidden_states.shape[-1])} != the block's {H}")
    from flliper.srt.expfmt.kernel_impl import grouped_cpu as _gc

    ek = _gc._kind(kind)
    sh = block.shards
    if sh != int(ek.shards):
        raise ValueError(f"grouped GPU kernel: a stack of {sh}-matrix first GEMMs under the expert kind {ek.key} ({ek.shards} matrices)")
    c = _consts(d)
    if sh == 1 and c["Q4"]:
        raise ValueError("grouped GPU kernel: q4w16 rows are gate + up rows (the NVFP4 way); a one-matrix kind has grouped-blk rows")
    dev = hidden_states.device
    x = hidden_states.to(torch.float32).contiguous()
    slots = ids_local.to(torch.int32).contiguous()
    wts = torch.where(slots >= 0, topk_weights.to(torch.float32), torch.zeros((), dtype=torch.float32, device=dev)).contiguous()
    w13, w2 = block.w13, block.w2
    for name, t_, rows_ in (("w13", w13, sh * I), ("w2", w2, H)):
        if t_.dtype != torch.uint8 or t_.dim() != 4 or int(t_.shape[1]) != rows_ or int(t_.shape[3]) != c["B"]:
            raise ValueError(f"grouped GPU kernel: {name} {tuple(t_.shape)} {t_.dtype} is not [S, {rows_}, n, {c['B']}] uint8")
        if int(t_.stride(3)) != 1 or int(t_.stride(2)) != c["B"]:
            raise ValueError(f"grouped GPU kernel: {name} blocks must be contiguous within a row (strides {tuple(t_.stride())})")
    has_f = block.sg is not None
    one = torch.ones(1, dtype=torch.float32, device=dev)
    sg, su, sd = (block.sg, block.su, block.sd) if has_f else (one, one, one)
    return dict(T=T, K=K, I=I, H=H, ek=ek, sh=sh, c=c, dev=dev, x=x, slots=slots, wts=wts, w13=w13, w2=w2, has_f=has_f, sg=sg, su=su,
                sd=sd, tab=tables(dev), nb_h=int(w13.shape[2]), nb_i=int(w2.shape[2]))


def _moe_finish(o: torch.Tensor, hidden_states: torch.Tensor, routed_scaling_factor, out_fp32: bool, add) -> torch.Tensor:
    if routed_scaling_factor is not None and float(routed_scaling_factor) != 1.0:
        o = o * float(routed_scaling_factor)
    if out_fp32:
        a = add() if callable(add) else add
        return o if a is None else (o + a.to(torch.float32)).contiguous()
    if add is not None:
        raise ValueError("an add needs out_fp32 (the host total)")
    return o.to(hidden_states.dtype)


#: nemochonk-1219 (e29): units (int32 words, or bytes) one stage program copies
STAGE_CH = 2048


def _pow2(n: int) -> int:
    return 1 << max(0, int(n) - 1).bit_length()


class GroupedStage:
    """nemochonk-1219 (e29): the stage buffer of the zero-copy assist's format path on ONE card. A call's distinct source rows (items,
    at most ``z``) are copied into VRAM before they are computed -- each row read ONCE a call in contiguous coalesced loads, however many
    of the window's tokens route to it (Qwen's zc_setup_kernel / zc_stage, formhp_zc_kernels.cu:266 / :545). One matrix at a time: the
    first GEMM's rows, then the down rows into the same bytes. Static buffers (graph capture): ``buf`` [z * item_bytes] uint8, ``flag``
    [nt] int32, ``item_row`` [z] int32, ``meta`` [4] int32 (items staged, items beyond z), ``slot2`` [n] int32. A call that does not fit
    (:meth:`why_not`) computes on the source rows as before; a lane whose row is beyond ``z`` items does so too (correct, only not
    faster; ``meta[1]`` counts them)."""

    def __init__(self, z: int, item_bytes: int, nt: int, n: int, device):
        self.z = max(1, int(z))
        self.item_bytes = (max(1, int(item_bytes)) + 15) // 16 * 16
        self.nt = max(1, int(nt))
        self.n = max(1, int(n))
        dev = torch.device(device)
        self.buf = torch.empty(self.z * self.item_bytes, dtype=torch.uint8, device=dev)
        self.flag = torch.zeros(self.nt, dtype=torch.int32, device=dev)
        self.item_row = torch.zeros(self.z, dtype=torch.int32, device=dev)
        self.meta = torch.zeros(4, dtype=torch.int32, device=dev)
        self.slot2 = torch.full((self.n,), -1, dtype=torch.int32, device=dev)
        self.calls = 0            # staged calls (host count of launches, not of items)
        self.skipped = 0          # calls that did not fit and ran on the source rows
        self.skip_why = ""

    @staticmethod
    def need_mib(z: int, item_bytes: int, nt: int, n: int) -> float:
        ib = (max(1, int(item_bytes)) + 15) // 16 * 16
        return (max(1, int(z)) * ib + 4 * (max(1, int(nt)) + max(1, int(z)) + 4 + max(1, int(n)))) / float(1 << 20)

    @property
    def mib(self) -> float:
        return self.need_mib(self.z, self.item_bytes, self.nt, self.n)

    def why_not(self, w: torch.Tensor, n_lanes: int, dev) -> str:
        """'' when ``w`` (one matrix's source rows [rows, R, nb, B], rows contiguous) and a call of ``n_lanes`` lanes can stage here."""
        if self.buf.device != torch.device(dev):
            return f"stage on {self.buf.device}, call on {dev}"
        if int(n_lanes) > self.n:
            return f"{int(n_lanes)} lanes > the stage's {self.n}"
        if int(w.shape[0]) > self.nt:
            return f"{int(w.shape[0])} source rows > the stage's {self.nt}"
        rb = int(w.shape[2]) * int(w.shape[3])
        if int(w.stride(1)) != rb:
            return f"rows not contiguous (stride {int(w.stride(1))} != {rb})"
        if int(w.shape[1]) * rb > self.item_bytes:
            return f"a row's matrix {int(w.shape[1]) * rb} B > the stage's item {self.item_bytes} B"
        return ""

    def items(self, slots: torch.Tensor, nt: int) -> None:
        """The call's items (one program): ``slot2`` / ``item_row`` / ``meta`` for the lanes ``slots`` [T * K] over ``nt`` source rows."""
        n = int(slots.numel())
        _items_kernel[(1,)](slots, n, int(nt), self.flag, self.item_row, self.slot2, self.meta, self.z, NP=_pow2(self.n),
                            NTP=_pow2(self.nt))

    def stage(self, w: torch.Tensor, at: int = 0) -> None:
        """Copies the items' rows of matrix ``w`` [rows, R, nb, B] into ``buf`` (item stride ``item_bytes``), ``at`` bytes into each item (EXL3: the
        down run behind the gate / up run)."""
        buf = self.buf if not at else self.buf[int(at):]
        nbytes = int(w.shape[1]) * int(w.shape[2]) * int(w.shape[3])
        s_e = int(w.stride(0))
        word = 4 if (nbytes % 4 == 0 and s_e % 4 == 0 and self.item_bytes % 4 == 0 and int(w.data_ptr()) % 4 == 0) else 1
        units = nbytes // word
        _stage_kernel[(self.z, triton.cdiv(units, STAGE_CH))](w, buf, self.item_row, self.meta, s_e // word,
                                                              self.item_bytes // word, units, CH=STAGE_CH, WORD=word)


def masked_moe(hidden_states: torch.Tensor, block: GroupedBlkBlock, ids_local: torch.Tensor, topk_weights: torch.Tensor,
               mode=None, workspace=None, inplace=False, routed_scaling_factor=None, *, masked_weights: bool = False,
               out_fp32: bool = False, add=None, kind=None, stage: Optional[GroupedStage] = None, **_kw) -> torch.Tensor:
    """The grouped-blk tier call (marlin_masked_moe's contract: lanes with id -1 add exactly 0): sum over the live lanes of
    ``w * sd * down(ff)``, the lanes combined per token in ascending k (``o = fma(w, y, o)``). fp32 [T, H] internally.
    nemochonk-1219 (e1): of the boot's expert KIND (``kind`` None = ``entry.current_kind``) -- gated SwiGLU over [gate; up] rows or
    the one-matrix kind over the up rows alone; a stack whose shapes are not the kind's is refused by name (never computed as the
    other kind).

    nemochonk-1219 (e29a): THREE launches for all K lanes (the first GEMM over (T x K, I / R) programs, the second over (T x K, H / R)
    into one y per lane, the combine over (T, H / R) in ascending k) -- the per-lane loop launched 2 K kernels a layer, captured as 2 K
    graph nodes that cost the zero-copy assist ~1 ms a round with nothing owned (device 20.12.2026). The same bits as the per-lane
    loop (:func:`masked_moe_per_lane`, test_formhp_grouped_lanes_1220).

    nemochonk-1219 (e29): ``stage`` (the zero-copy assist's :class:`GroupedStage` of this card) -- the call's distinct rows are copied
    into VRAM once (items, then one stage launch per matrix) and the lanes compute on the copies: the same row dots on the same bytes,
    the same bits; each mapped host row crosses the link once a call in wide loads instead of once per token in 1-byte loads. A call the
    stage cannot take runs on the source rows (counted in ``stage.skipped``, the reason in ``stage.skip_why``)."""
    p = _moe_inputs(hidden_states, block, ids_local, topk_weights, kind)
    T, K, I, H, c, dev = p["T"], p["K"], p["I"], p["H"], p["c"], p["dev"]
    hb = torch.empty((T * K, I), dtype=torch.float32, device=dev)
    y = torch.empty((T * K, H), dtype=torch.float32, device=dev)
    o = torch.empty((T, H), dtype=torch.float32, device=dev)
    w13, w2 = p["w13"], p["w2"]
    st = None
    if stage is not None:
        why = stage.why_not(w13, T * K, dev) or stage.why_not(w2, T * K, dev)
        if why:
            stage.skipped += 1
            stage.skip_why = why
        else:
            st = stage
            st.calls += 1
            st.items(p["slots"], int(w13.shape[0]))
            st.stage(w13)
    sx = dict(W13S=st.buf if st is not None else w13, SLOT2=st.slot2 if st is not None else p["slots"],
              s_e2=st.item_bytes if st is not None else int(w13.stride(0)), STAGED=st is not None)
    if p["sh"] == 1:
        _u_lanes_kernel[(T * K, triton.cdiv(I, ROWS))](p["x"], w13, p["slots"], p["su"], hb, p["tab"], K, H, I, p["nb_h"], int(w13.stride(0)),
                                                       int(w13.stride(1)), CLAMP=float(p["ek"].clamp), HAS_F=p["has_f"], R=ROWS, **sx, **c)
    else:
        _gu_lanes_kernel[(T * K, triton.cdiv(I, ROWS))](p["x"], w13, p["slots"], p["sg"], p["su"], hb, p["tab"], K, H, I, p["nb_h"],
                                                        int(w13.stride(0)), int(w13.stride(1)), HAS_F=p["has_f"], R=ROWS, **sx, **c)
    if st is not None:
        st.stage(w2)
    sx = dict(W2S=st.buf if st is not None else w2, SLOT2=st.slot2 if st is not None else p["slots"],
              s_e2=st.item_bytes if st is not None else int(w2.stride(0)), STAGED=st is not None)
    _down_lanes_kernel[(T * K, triton.cdiv(H, ROWS))](hb, w2, p["slots"], p["sd"], y, p["tab"], H, I, p["nb_i"], int(w2.stride(0)),
                                                      int(w2.stride(1)), HAS_F=p["has_f"], R=ROWS, **sx, **c)
    _combine_lanes_kernel[(T, triton.cdiv(H, ROWS))](y, p["slots"], p["wts"], o, K, H, R=ROWS)
    return _moe_finish(o, hidden_states, routed_scaling_factor, out_fp32, add)


def masked_moe_per_lane(hidden_states: torch.Tensor, block: GroupedBlkBlock, ids_local: torch.Tensor, topk_weights: torch.Tensor,
                        routed_scaling_factor=None, *, out_fp32: bool = False, add=None, kind=None) -> torch.Tensor:
    """The per-lane loop of before e29a (2 K launches: for each lane kk ascending the first GEMM of the token's lane kk, then its down
    projection fma'd into the total) -- the reference :func:`masked_moe` is compared with bit for bit; not called by the server."""
    p = _moe_inputs(hidden_states, block, ids_local, topk_weights, kind)
    T, K, I, H, c, dev = p["T"], p["K"], p["I"], p["H"], p["c"], p["dev"]
    hb = torch.empty((T, I), dtype=torch.float32, device=dev)
    o = torch.zeros((T, H), dtype=torch.float32, device=dev)
    w13, w2 = p["w13"], p["w2"]
    for kk in range(K):  # ascending k: the combine order of the tier
        if p["sh"] == 1:
            _u_kernel[(T, triton.cdiv(I, ROWS))](p["x"], w13, p["slots"], p["su"], hb, p["tab"], kk, K, H, I, p["nb_h"], int(w13.stride(0)),
                                                 int(w13.stride(1)), CLAMP=float(p["ek"].clamp), HAS_F=p["has_f"], R=ROWS, **c)
        else:
            _gu_kernel[(T, triton.cdiv(I, ROWS))](p["x"], w13, p["slots"], p["sg"], p["su"], hb, p["tab"], kk, K, H, I, p["nb_h"],
                                                  int(w13.stride(0)), int(w13.stride(1)), HAS_F=p["has_f"], R=ROWS, **c)
        _down_kernel[(T, triton.cdiv(H, ROWS))](hb, w2, p["slots"], p["wts"], p["sd"], o, p["tab"], kk, K, H, I, p["nb_i"], int(w2.stride(0)),
                                                int(w2.stride(1)), HAS_F=p["has_f"], R=ROWS, **c)
    return _moe_finish(o, hidden_states, routed_scaling_factor, out_fp32, add)
