# SPDX-License-Identifier: Apache-2.0
"""FORMHP-MTP-RING (D4-M2 building block, formhp-mtpring-1104): the MTP drafter's own K/V as a RING per seat, INT8 with one fp16
scale per 64 values, and the drafter's DENSE window attention over it (fp16 tensor-core products, fp32 accumulation).

Basalt (v0.2.1 snapshot bbf2f5bb, MIT): the draft K/V is a ring over ``window + 4 * max_t + 64`` cells per slot (mtp.hpp:65-66,
default window 32768), refilled after a resume; the draft attention is DENSE over the ring -- identical to the model's QSA selection
below 2 051 cells -- so speculative cells never touch indexer state and are simply overwritten (mtp.hpp:14-16); the draft K/V follows
the main KV format: int8 + fp16 scale per 64 values under int8 KV, never 4 bit (layer.cpp:578, mtp/load.cpp:106-133); the draft
attention runs fp16 tensor-core products with fp32 accumulation and an online softmax over 64-cell tiles (qsa_dec_attn.cu:430 ff.:
"the verify decides every token, it need not be the reference arithmetic").

Here the 95B's and the 422B's draft K/V are int8 with that scale, too (:func:`smqa_cells`), whatever Basalt keeps for them.

Here (no draft L2/L3, the window fills itself): a resumed sequence's positions below
``valid_from`` are holes the attention masks out (accept-degrading only, for <= W tokens); nothing is restored from host memory.

Format = the int8-KV package Q's packed row (``formhp_kvint8``: ``[codes kv_heads x head_dim int8 | scales kv_heads x head_dim/64 fp16]``,
``scale = fp16(max|x| / 127)`` saturating at 65504, ``code = clamp(rint(x / scale), -127, 127)`` against the STORED scale), a row padded to
16 B. On the card the target's own writer writes it (``formhp_kvint8.quant_store``, v100-1224); :func:`quantize_rows` is the same formula in torch.

Bytes per cell and seat (2 kv heads x 256): int8 g64 = 2 x 528 = 1056 B against BF16 2 x 1024 = 2048 B (-48.4 %) and fp8 1024 B
(int8 is a precision step over fp8, not a saving). Ring of a seat at window 32768, max_t 8: 32 864 cells = 33.1 MiB int8 (BF16 64.2 MiB).
"""

from __future__ import annotations

import dataclasses
import math
import os
from dataclasses import dataclass
from typing import Optional, Tuple

import torch

MARK = "FORMHP-MTP-RING"
GROUP = 64
#: a row starts where the card loads 16 bytes at once
ALIGN = 16
DEFAULT_WINDOW = 32768
TILE = 64
#: (tile, num_stages) rungs of the ring kernel launch, tried in order; the first that fits the card's shared memory is kept
_LAUNCH_RUNGS = ((64, 2), (64, 1), (32, 1))
_LAUNCH = {"rung": 0}

try:
    import triton
    import triton.language as tl

    _HAVE_TRITON = True
except Exception:  # noqa: BLE001
    triton = tl = None
    _HAVE_TRITON = False


@dataclass(frozen=True)
class RingGeometry:
    seats: int
    window: int
    max_t: int
    kv_heads: int
    head_dim: int
    #: the cell format -- "int8" (int8 + fp16 scale per 64) or "bf16" (plain rows; nemochonk-1220 k33, Mistral Large 5's drafter as Basalt keeps it, :func:`ring_form`)
    fmt: str = "int8"

    @property
    def cells(self) -> int:
        """Cells per seat (Basalt: window + 4 * max_t + 64): the window, the rows a verify / chain may write ahead, a margin."""
        return self.window + 4 * self.max_t + 64

    @property
    def groups(self) -> int:
        return self.head_dim // GROUP

    @property
    def row_bytes(self) -> int:
        if self.fmt == "bf16":
            return self.kv_heads * self.head_dim * 2
        # 2 x 256 = 528 B; 1 x 256 (Mistral Large 5) 264 -> 272 with zero pad behind the scales, the row of its target's pool
        return -(-(self.kv_heads * self.head_dim + self.kv_heads * self.groups * 2) // ALIGN) * ALIGN

    @property
    def bytes_total(self) -> int:
        """K + V of all seats plus the hole row."""
        return 2 * (self.seats * self.cells + 1) * self.row_bytes

    def bytes_bf16(self) -> int:
        return 2 * (self.seats * self.cells + 1) * self.kv_heads * self.head_dim * 2


def geometry(seats: int, window: int = DEFAULT_WINDOW, max_t: int = 8, kv_heads: int = 2, head_dim: int = 256,
             fmt: str = "int8") -> RingGeometry:
    if fmt not in ("int8", "bf16"):
        raise ValueError(f"{MARK}: ring format {fmt!r} (int8 | bf16)")
    if head_dim % GROUP:
        raise ValueError(f"{MARK}: head_dim {head_dim} is not a multiple of {GROUP}")
    return RingGeometry(int(seats), int(window), int(max_t), int(kv_heads), int(head_dim), str(fmt))


def pack_rows(x: torch.Tensor, fmt: str = "int8") -> torch.Tensor:
    """[N, H, D] -> the ring's row bytes: int8 g64 (:func:`quantize_rows`) or, k33, the bf16 values as they are."""
    if fmt == "bf16":
        n = x.shape[0]
        return x.to(torch.bfloat16).contiguous().reshape(n, -1).view(torch.uint8)
    return quantize_rows(x)


def unpack_rows(rows: torch.Tensor, kv_heads: int, head_dim: int, fmt: str = "int8") -> torch.Tensor:
    """The ring's row bytes -> float [N, H, D] (the reference's yardstick)."""
    if fmt == "bf16":
        n = rows.shape[0]
        return rows.contiguous().view(torch.bfloat16).float().reshape(n, kv_heads, head_dim)
    return dequantize_rows(rows, kv_heads, head_dim)


def quantize_rows(x: torch.Tensor) -> torch.Tensor:
    """[N, H, D] float -> packed uint8 [N, row_bytes]: the target's row (``formhp_kvint8``) in torch, padded to 16 B."""
    from flliper.srt.formhp_kvint8 import quantize_rows as target_rows

    return target_rows(x, ALIGN)


def dequantize_rows(packed: torch.Tensor, kv_heads: int, head_dim: int) -> torch.Tensor:
    from flliper.srt.formhp_kvint8 import dequantize_rows as target_values

    return target_values(packed, kv_heads, head_dim, align=ALIGN)


class MtpDraftRing:
    """K and V rings of all seats in one uint8 buffer each ([seats * cells + 1, row_bytes]; the last row is the zero HOLE row).
    Cell of (seat, pos) = seat * cells + pos % cells. ``valid_from[seat]``: the first position whose K/V this ring holds."""

    def __init__(self, geo: RingGeometry, device="cpu"):
        self.geo = geo
        rows = geo.seats * geo.cells + 1
        self.k = torch.zeros(rows, geo.row_bytes, dtype=torch.uint8, device=device)
        self.v = torch.zeros(rows, geo.row_bytes, dtype=torch.uint8, device=device)
        self.valid_from = torch.zeros(geo.seats, dtype=torch.int64, device=device)
        self.hole = rows - 1

    def slots(self, seat: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        return seat.to(torch.int64) * self.geo.cells + torch.remainder(pos.to(torch.int64), self.geo.cells)

    def write(self, seat: torch.Tensor, pos: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> None:
        """Rows (seat[i], pos[i]) get k[i], v[i] ([N, H, D]); a rejected speculative cell is simply overwritten later."""
        s = self.slots(seat, pos)
        # 230cm (Xid 13): a row outside the ring's seats (seat < 0 or >= seats) or at a negative position never indexes past the
        # buffer -- it is written to the HOLE row (never read: no window reaches it) instead of an address beyond ring.k / ring.v
        ok = (seat >= 0) & (seat < self.geo.seats) & (pos >= 0)
        s = torch.where(ok.to(s.device), s, torch.full_like(s, self.hole))
        if self.geo.fmt == "int8":
            # v100-1224: the target's writer, on the card one launch for K and one for V (written out in torch the recipe is a dozen launches a half, in every draft step)
            from flliper.srt.formhp_kvint8 import quant_store

            row = self.geo.row_bytes
            quant_store(k, v, self.k.view(-1, 1, row), self.v.view(-1, 1, row), s, self.geo.kv_heads, self.geo.head_dim, align=ALIGN)
            return
        self.k[s] = pack_rows(k, self.geo.fmt)
        self.v[s] = pack_rows(v, self.geo.fmt)

    def reset(self, seat: int, valid_from: int) -> None:
        """A seat (re)starts at ``valid_from`` (new request: 0; resume after L2/L3: the resume position -- holes below)."""
        self.valid_from[seat] = int(valid_from)

    def bytes(self) -> int:
        return self.k.numel() + self.v.numel()


# ------------------------------------------------------------------------------------------------------------------- attention
def window_attention_reference(q: torch.Tensor, ring: MtpDraftRing, seat: torch.Tensor, pos: torch.Tensor,
                               sm_scale: Optional[float] = None) -> torch.Tensor:
    """q [R, Hq, D]; row r of seat[r] at position pos[r] attends positions max(valid_from, pos - W + 1) .. pos (causal, dense, GQA).
    fp32 math (the yardstick of the kernel)."""
    geo = ring.geo
    r_n, hq, d = q.shape
    gqa = hq // geo.kv_heads
    scale = sm_scale if sm_scale is not None else 1.0 / math.sqrt(d)
    out = torch.zeros(r_n, hq, d, dtype=torch.float32, device=q.device)
    for r in range(r_n):
        s, p = int(seat[r]), int(pos[r])
        if not (0 <= s < geo.seats) or p < 0:
            continue                                    # a row outside the ring attends nothing: zero output (the kernel's contract)
        lo = max(int(ring.valid_from[s]), p - geo.window + 1, 0)
        if lo > p:
            continue                                    # empty window (valid_from beyond the position): a zero row
        ps = torch.arange(lo, p + 1, device=q.device)
        sl = ring.slots(torch.full_like(ps, s), ps)
        kk = unpack_rows(ring.k[sl], geo.kv_heads, d, geo.fmt)
        vv = unpack_rows(ring.v[sl], geo.kv_heads, d, geo.fmt)
        for h in range(hq):
            kh = kk[:, h // gqa]
            att = torch.softmax((q[r, h].float() @ kh.t()) * scale, -1)
            out[r, h] = att @ vv[:, h // gqa]
    return out


if _HAVE_TRITON:

    @triton.jit
    def _ring_attn_kernel(q_ptr, k_ptr, v_ptr, seat_ptr, pos_ptr, vfrom_ptr, o_ptr, SEATS, CELLS, WINDOW, sm_scale, stride_qr, stride_qh,
                          stride_or, stride_oh, ROW: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr, GQA: tl.constexpr,
                          GQA_P: tl.constexpr, TILE_C: tl.constexpr, BF16: tl.constexpr = False):
        r = tl.program_id(0)
        hk = tl.program_id(1)
        seat_in = tl.load(seat_ptr + r).to(tl.int64)
        pos_in = tl.load(pos_ptr + r).to(tl.int64)
        # 230cm (Xid 13): a row outside the ring (seat < 0 or >= SEATS, negative position) loads nothing and stores zeros -- every address
        # this kernel forms stays inside ring.k / ring.v / valid_from
        ok = (seat_in >= 0) & (seat_in < SEATS) & (pos_in >= 0)
        seat = tl.where(ok, seat_in, 0)
        lo = tl.maximum(tl.maximum(tl.load(vfrom_ptr + seat), pos_in - WINDOW + 1), 0)
        pos = tl.where(ok, pos_in, lo - 1)
        gi = tl.arange(0, GQA_P)
        di = tl.arange(0, D)
        gmask = gi < GQA
        q = tl.load(q_ptr + r * stride_qr + (hk * GQA + gi)[:, None] * stride_qh + di[None, :], mask=gmask[:, None], other=0.0)
        q = q.to(tl.float16)
        m_i = tl.full([GQA_P], float("-inf"), tl.float32)
        l_i = tl.zeros([GQA_P], tl.float32)
        acc = tl.zeros([GQA_P, D], tl.float32)
        ci = tl.arange(0, TILE_C)
        for start in range(lo, pos + 1, TILE_C):
            p_c = start + ci
            cmask = p_c <= pos
            slot = seat * CELLS + (p_c % CELLS)
            if BF16:
                # nemochonk-1220 (k33): a bf16 cell -- the row holds HKV x D bf16 values, no scales
                kf = tl.load((k_ptr + slot[:, None] * ROW + (hk * D + di[None, :]) * 2).to(tl.pointer_type(tl.bfloat16)),
                             mask=cmask[:, None], other=0.0).to(tl.float16)
            else:
                codes_k = tl.load((k_ptr + slot[:, None] * ROW + hk * D + di[None, :]).to(tl.pointer_type(tl.int8)), mask=cmask[:, None],
                                  other=0)
                sk = tl.load((k_ptr + slot[:, None] * ROW + HKV * D + (hk * (D // 64) + di[None, :] // 64) * 2).to(
                    tl.pointer_type(tl.float16)), mask=cmask[:, None], other=0.0)
                kf = (codes_k.to(tl.float32) * sk.to(tl.float32)).to(tl.float16)
            s = tl.dot(q, tl.trans(kf)) * sm_scale
            s = tl.where(cmask[None, :], s, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(s, 1))
            alpha = tl.exp(m_i - m_new)
            pexp = tl.exp(s - m_new[:, None])
            l_i = l_i * alpha + tl.sum(pexp, 1)
            if BF16:
                vf = tl.load((v_ptr + slot[:, None] * ROW + (hk * D + di[None, :]) * 2).to(tl.pointer_type(tl.bfloat16)),
                             mask=cmask[:, None], other=0.0).to(tl.float16)
            else:
                codes_v = tl.load((v_ptr + slot[:, None] * ROW + hk * D + di[None, :]).to(tl.pointer_type(tl.int8)), mask=cmask[:, None],
                                  other=0)
                sv = tl.load((v_ptr + slot[:, None] * ROW + HKV * D + (hk * (D // 64) + di[None, :] // 64) * 2).to(
                    tl.pointer_type(tl.float16)), mask=cmask[:, None], other=0.0)
                vf = (codes_v.to(tl.float32) * sv.to(tl.float32)).to(tl.float16)
            acc = acc * alpha[:, None] + tl.dot(pexp.to(tl.float16), vf)
            m_i = m_new
        out = acc / tl.where(l_i > 0, l_i, 1.0)[:, None]   # an empty window (outside row, valid_from > pos) is a zero row, not 0/0
        tl.store(o_ptr + r * stride_or + (hk * GQA + gi)[:, None] * stride_oh + di[None, :], out, mask=gmask[:, None])


if _HAVE_TRITON:

    @triton.jit
    def _ring_attn_split_kernel(q_ptr, k_ptr, v_ptr, seat_ptr, pos_ptr, vfrom_ptr, m_ptr, l_ptr, a_ptr, SEATS, CELLS, WINDOW, sm_scale,
                                stride_qr, stride_qh, NSPLIT, ROW: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr, GQA: tl.constexpr,
                                GQA_P: tl.constexpr, TILE_C: tl.constexpr, BF16: tl.constexpr = False):
        """nemochonk-1221 (v100 mr1, main):
        ``_ring_attn_kernel``'s tile body over ONE of NSPLIT contiguous spans of the row's window (program axis 2) -- the span's online
        softmax state (m, l, acc) to the scratch, merged by ``_ring_merge_kernel``. The single-program kernel walks the whole window on
        one SM (at bs1 ONE program a draft step: n_kv_heads 1; 512 tiles at W 32768 -- gpu_cxx_draft 15.2 + tail 7.7 ms a round at
        47k context, K3^5 21.12.)."""
        r = tl.program_id(0)
        hk = tl.program_id(1)
        sp = tl.program_id(2)
        seat_in = tl.load(seat_ptr + r).to(tl.int64)
        pos_in = tl.load(pos_ptr + r).to(tl.int64)
        ok = (seat_in >= 0) & (seat_in < SEATS) & (pos_in >= 0)
        seat = tl.where(ok, seat_in, 0)
        lo = tl.maximum(tl.maximum(tl.load(vfrom_ptr + seat), pos_in - WINDOW + 1), 0)
        pos = tl.where(ok, pos_in, lo - 1)
        total = pos - lo + 1
        per = ((tl.maximum(total, 0) + NSPLIT - 1) // NSPLIT + TILE_C - 1) // TILE_C * TILE_C
        s0 = lo + sp * per
        s1 = tl.minimum(pos, s0 + per - 1)
        gi = tl.arange(0, GQA_P)
        di = tl.arange(0, D)
        gmask = gi < GQA
        q = tl.load(q_ptr + r * stride_qr + (hk * GQA + gi)[:, None] * stride_qh + di[None, :], mask=gmask[:, None], other=0.0)
        q = q.to(tl.float16)
        m_i = tl.full([GQA_P], float("-inf"), tl.float32)
        l_i = tl.zeros([GQA_P], tl.float32)
        acc = tl.zeros([GQA_P, D], tl.float32)
        ci = tl.arange(0, TILE_C)
        for start in range(s0, s1 + 1, TILE_C):
            p_c = start + ci
            cmask = p_c <= s1
            slot = seat * CELLS + (p_c % CELLS)
            if BF16:
                kf = tl.load((k_ptr + slot[:, None] * ROW + (hk * D + di[None, :]) * 2).to(tl.pointer_type(tl.bfloat16)),
                             mask=cmask[:, None], other=0.0).to(tl.float16)
            else:
                codes_k = tl.load((k_ptr + slot[:, None] * ROW + hk * D + di[None, :]).to(tl.pointer_type(tl.int8)), mask=cmask[:, None],
                                  other=0)
                sk = tl.load((k_ptr + slot[:, None] * ROW + HKV * D + (hk * (D // 64) + di[None, :] // 64) * 2).to(
                    tl.pointer_type(tl.float16)), mask=cmask[:, None], other=0.0)
                kf = (codes_k.to(tl.float32) * sk.to(tl.float32)).to(tl.float16)
            sc = tl.dot(q, tl.trans(kf)) * sm_scale
            sc = tl.where(cmask[None, :], sc, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(sc, 1))
            alpha = tl.exp(m_i - m_new)
            pexp = tl.exp(sc - m_new[:, None])
            l_i = l_i * alpha + tl.sum(pexp, 1)
            if BF16:
                vf = tl.load((v_ptr + slot[:, None] * ROW + (hk * D + di[None, :]) * 2).to(tl.pointer_type(tl.bfloat16)),
                             mask=cmask[:, None], other=0.0).to(tl.float16)
            else:
                codes_v = tl.load((v_ptr + slot[:, None] * ROW + hk * D + di[None, :]).to(tl.pointer_type(tl.int8)), mask=cmask[:, None],
                                  other=0)
                sv = tl.load((v_ptr + slot[:, None] * ROW + HKV * D + (hk * (D // 64) + di[None, :] // 64) * 2).to(
                    tl.pointer_type(tl.float16)), mask=cmask[:, None], other=0.0)
                vf = (codes_v.to(tl.float32) * sv.to(tl.float32)).to(tl.float16)
            acc = acc * alpha[:, None] + tl.dot(pexp.to(tl.float16), vf)
            m_i = m_new
        base = (r * HKV + hk) * NSPLIT + sp
        tl.store(m_ptr + base * GQA_P + gi, m_i)
        tl.store(l_ptr + base * GQA_P + gi, l_i)
        tl.store(a_ptr + (base * GQA_P + gi)[:, None] * D + di[None, :], acc)

    @triton.jit
    def _ring_merge_kernel(m_ptr, l_ptr, a_ptr, o_ptr, NSPLIT, stride_or, stride_oh, HKV: tl.constexpr, D: tl.constexpr,
                           GQA: tl.constexpr, GQA_P: tl.constexpr, BG: tl.constexpr = 0, BD: tl.constexpr = 0, NS_P: tl.constexpr = 0):
        """The spans of one (row, kv head) merged: m = max m_s, l = sum l_s e^(m_s - m), acc = sum acc_s e^(m_s - m), out = acc / l (an
        empty window -- every span empty -- a zero row, the single kernel's contract). BD > 0 (v100 2b): program_id(2) takes the query
        rows [BG gb, BG gb + BG) of the GQA group and the head-dimension slice [BD db, BD db + BD), and the spans are ONE tile [NS_P, BG(, BD)]
        (NS_P = NSPLIT rounded up to a power of two, the tail masked): the max and the sums are tile reductions instead of NSPLIT dependent
        steps (device 21.12.: slicing alone kept the split attention's merge at 15.3 of 16.6 us -- the serial loop over 64 splits is
        the latency, not the program count). The sums associate as a tree (the one-program merge's order is the loop's): the same terms."""
        r = tl.program_id(0)
        hk = tl.program_id(1)
        base = (r * HKV + hk) * NSPLIT
        if BD > 0:
            gb = tl.program_id(2) // (D // BD)
            db = tl.program_id(2) % (D // BD)
            gi = gb * BG + tl.arange(0, BG)
            di = db * BD + tl.arange(0, BD)
            gmask = gi < GQA
            sp = tl.arange(0, NS_P)
            spm = sp < NSPLIT
            ms = tl.load(m_ptr + (base + sp)[:, None] * GQA_P + gi[None, :], mask=spm[:, None], other=float("-inf"))   # [NS_P, BG]
            m = tl.max(ms, axis=0)
            w = tl.where(ms == float("-inf"), 0.0, tl.exp(ms - m[None, :]))
            ls = tl.load(l_ptr + (base + sp)[:, None] * GQA_P + gi[None, :], mask=spm[:, None], other=0.0)
            l_tot = tl.sum(ls * w, axis=0)
            a = tl.load(a_ptr + ((base + sp)[:, None, None] * GQA_P + gi[None, :, None]) * D + di[None, None, :], mask=spm[:, None, None],
                        other=0.0)                                                                                   # [NS_P, BG, BD]
            acc = tl.sum(a * w[:, :, None], axis=0)
            out = acc / tl.where(l_tot > 0, l_tot, 1.0)[:, None]
            tl.store(o_ptr + r * stride_or + (hk * GQA + gi)[:, None] * stride_oh + di[None, :], out, mask=gmask[:, None])
        else:
            gi = tl.arange(0, GQA_P)
            di = tl.arange(0, D)
            gmask = gi < GQA
            m = tl.full([GQA_P], float("-inf"), tl.float32)
            l_tot = tl.zeros([GQA_P], tl.float32)
            acc = tl.zeros([GQA_P, D], tl.float32)
            for sp in range(0, NSPLIT):
                m = tl.maximum(m, tl.load(m_ptr + (base + sp) * GQA_P + gi))
            for sp in range(0, NSPLIT):
                m_s = tl.load(m_ptr + (base + sp) * GQA_P + gi)
                w = tl.where(m_s == float("-inf"), 0.0, tl.exp(m_s - m))
                l_tot += tl.load(l_ptr + (base + sp) * GQA_P + gi) * w
                acc += tl.load(a_ptr + ((base + sp) * GQA_P + gi)[:, None] * D + di[None, :]) * w[:, None]
            out = acc / tl.where(l_tot > 0, l_tot, 1.0)[:, None]
            tl.store(o_ptr + r * stride_or + (hk * GQA + gi)[:, None] * stride_oh + di[None, :], out, mask=gmask[:, None])


def ring_kernel() -> str:
    """FLLIPER_FORMHP_MTP_RING_KERNEL: "split" (default) = the window in NSPLIT spans over the
    card's SMs + a merge, "single" = ``_ring_attn_kernel`` (one program a row and kv head walks the whole window)."""
    v = str(os.environ.get("FLLIPER_FORMHP_MTP_RING_KERNEL", "split") or "split").strip().lower()
    return "single" if v == "single" else "split"


#: v100 2b: trace 21.12. (Betrieb b455429624, bs1, Mistral Large 5: bf16 1 x 256, GQA 16,
#: W 32768 -> 64 spans): ``_ring_merge_kernel`` 22.7 us a call, 3 calls a round -- ONE program a (row, kv head) reading 64 spans x 16 KB of
#: partial outputs in turn. Sliced: RING_MERGE_BG query rows x RING_MERGE_BD head values a program (32 programs a call here) AND the spans
#: as one tile (tile reductions instead of 64 dependent steps -- device: the split attention's merge sliced the same way but kept its
#: serial loop and stayed at 15.3 of 16.6 us). Basalt's merge_kernel (models/mistral5/kernels/sdsa.cu:507, MIT): 2.3 us.
RING_MERGE_BG = 8
RING_MERGE_BD = 16


def ring_merge_slices(gqa_p: int, d: int) -> Tuple[int, int]:
    """(BG, BD) of the sliced merge, (0, 0) = the one-program merge: FLLIPER_FORMHP_MTP_RING_MERGE "sliced" (default) / "one" (the way
    back); a geometry the slices do not divide keeps the one-program merge."""
    v = str(os.environ.get("FLLIPER_FORMHP_MTP_RING_MERGE", "sliced") or "sliced").strip().lower()
    if v == "one":
        return 0, 0
    bg, bd = min(RING_MERGE_BG, int(gqa_p)), RING_MERGE_BD
    if int(gqa_p) % bg or int(d) % bd:
        return 0, 0
    return bg, bd


def ring_splits(window: int) -> int:
    """Spans a (row, kv head) is cut into: one a 512 cells of the window, 1 .. 64 (W 32768 -> 64); fixed by the geometry, not by the
    position -- a captured graph keeps its grid; spans beyond a short window's end store an empty state."""
    return max(1, min(64, -(-int(window) // 512)))


def window_attention(q: torch.Tensor, ring: MtpDraftRing, seat: torch.Tensor, pos: torch.Tensor,
                     sm_scale: Optional[float] = None) -> torch.Tensor:
    """The kernel (CUDA or TRITON_INTERPRET), else the reference. Returns float32 [R, Hq, D]."""
    interp = str(os.environ.get("TRITON_INTERPRET", "") or "") not in ("", "0")
    if not _HAVE_TRITON or not (q.is_cuda or interp):
        return window_attention_reference(q, ring, seat, pos, sm_scale)
    geo = ring.geo
    r_n, hq, d = q.shape
    gqa = hq // geo.kv_heads
    out = torch.empty(r_n, hq, d, dtype=torch.float32, device=q.device)
    scale = sm_scale if sm_scale is not None else 1.0 / math.sqrt(d)
    gqa_p = max(16, triton.next_power_of_2(gqa))
    # 05.11. (230cl boot): the default num_stages needed 108544 B shared memory > 101376 (sm_86 / sm_120 opt-in limit) and killed the
    # boot in the capture warmup. Launch from the learned (tile, stages) rung; on OutOfResources step down and remember it (bit-equal:
    # tiling and pipelining change no arithmetic order per tile of the online softmax -- the tile size does, so tile 64 is tried first
    # with fewer stages before tile 32).
    # 230cm review: the strides belong to the tensor that is passed -- q.contiguous() of a strided view (a row stride wider than Hq x D)
    # was indexed with the VIEW's strides, i.e. rows read past the copy's end
    qc = q.contiguous()
    if ring_kernel() == "split" and r_n > 0:
        nsplit = ring_splits(geo.window)
        m_s = torch.empty(r_n * geo.kv_heads * nsplit * gqa_p, dtype=torch.float32, device=q.device)
        l_s = torch.empty_like(m_s)
        a_s = torch.empty(r_n * geo.kv_heads * nsplit * gqa_p * d, dtype=torch.float32, device=q.device)
        sargs = (qc, ring.k, ring.v, seat.to(torch.int64).contiguous(), pos.to(torch.int64).contiguous(), ring.valid_from, m_s, l_s, a_s,
                 geo.seats, geo.cells, geo.window, scale, qc.stride(0), qc.stride(1), nsplit)
        while True:
            tile, stages = _LAUNCH_RUNGS[_LAUNCH["rung"]]
            try:
                _ring_attn_split_kernel[(r_n, geo.kv_heads, nsplit)](*sargs, ROW=geo.row_bytes, HKV=geo.kv_heads, D=d, GQA=gqa,
                                                                     GQA_P=gqa_p, TILE_C=tile, BF16=(geo.fmt == "bf16"),
                                                                     num_stages=stages)
                break
            except Exception as exc:  # noqa: BLE001 -- only triton OutOfResources steps down, everything else is raised
                if type(exc).__name__ != "OutOfResources" or _LAUNCH["rung"] + 1 >= len(_LAUNCH_RUNGS):
                    raise
                _LAUNCH["rung"] += 1
        bg, bd = ring_merge_slices(gqa_p, d)
        _ring_merge_kernel[(r_n, geo.kv_heads, (gqa_p // bg) * (d // bd) if bd else 1)](
            m_s, l_s, a_s, out, nsplit, out.stride(0), out.stride(1), HKV=geo.kv_heads, D=d, GQA=gqa, GQA_P=gqa_p, BG=bg, BD=bd,
            NS_P=triton.next_power_of_2(nsplit) if bd else 0)
        return out
    args = (qc, ring.k, ring.v, seat.to(torch.int64).contiguous(), pos.to(torch.int64).contiguous(), ring.valid_from, out,
            geo.seats, geo.cells, geo.window, scale, qc.stride(0), qc.stride(1), out.stride(0), out.stride(1))
    while True:
        tile, stages = _LAUNCH_RUNGS[_LAUNCH["rung"]]
        try:
            _ring_attn_kernel[(r_n, geo.kv_heads)](*args, ROW=geo.row_bytes, HKV=geo.kv_heads, D=d, GQA=gqa, GQA_P=gqa_p, TILE_C=tile,
                                                   BF16=(geo.fmt == "bf16"), num_stages=stages)
            return out
        except Exception as exc:  # noqa: BLE001 -- only triton OutOfResources steps down, everything else is raised
            if type(exc).__name__ != "OutOfResources" or _LAUNCH["rung"] + 1 >= len(_LAUNCH_RUNGS):
                raise
            _LAUNCH["rung"] += 1
            __import__("logging").getLogger(__name__).warning("FORMHP-MTP-RING kernel %s at tile=%d stages=%d -> rung %s", exc, tile, stages,
                           _LAUNCH_RUNGS[_LAUNCH["rung"]])


# ------------------------------------------------------------------------------------------------------------------- M2a: NEXTN/EAGLE draft hook
#: D4-M2a (formhp-mtpring-1104): the ring is installed by the EAGLE/NEXTN worker of the Form B host when it drafts with the MTP head
#: (``EAGLEWorkerV2._configure_mtp_ring``); the MTP layer's ``self_attention`` (models/qwen4_exp.py, ``is_nextn``) then writes its K/V
#: into the ring and attends densely over it instead of the draft KV pool + QSA indexer. Multi-step graph, verify and accept of the EAGLE
#: worker are unchanged. Only DRAFT numerics change: every emitted token is decided by the exact verify.
_ACTIVE: dict = {"ring": None, "rids": {}}
FE_NAME = "mtp-ring-attn"


def ring_wanted() -> bool:
    """The ring switch AND the main KV format (formhp-kvdtype-1105): Qwen's draft K/V follow the main KV format (Basalt layer.cpp:578) -- the ring hangs on the same
    ``--kv-cache-dtype int8_g64`` as the target's cell, the L3 / HiCache identity and the planner. Under another dtype the MTP drafter keeps its draft KV pool as before
    the ring existed (and the planner books it: ``stub_planned_env``). nemochonk-1220 (k33): a sparse-MQA drafter has its ring under ``auto`` (:func:`ring_form`)."""
    return ring_form() is not None


#: nemochonk-1220 (k33): the MTP drafters whose attention runs on the ring (``EAGLEWorkerV2._configure_mtp_ring``)
RING_DRAFTERS = ("Qwen4ExpForCausalLMMTP", "MistralLarge5MTP")
_SMQA_MODEL: dict = {}


def _sparse_mqa_model() -> bool:
    """The served checkpoint is Mistral Large 5 (params.json; its MTP head is one sparse-MQA block, K/V in the model dtype). Read once
    from the server args' model path; False without server args (a bare unit context)."""
    if "v" in _SMQA_MODEL:
        return bool(_SMQA_MODEL["v"])
    try:
        from flliper.srt.configs.mistral_large_5 import declared_config_view
        from flliper.srt.runtime_context import get_server_args

        path = getattr(get_server_args(), "model_path", None)
    except Exception:  # noqa: BLE001 -- no server args yet: not decided, not cached
        return False
    if not path:
        return False                                  # no model named yet: not decided, not cached
    v = declared_config_view(path) is not None
    _SMQA_MODEL["v"] = v
    return v


CELLS_ENV = "FLLIPER_FORMHP_MTP_RING_CELLS"


def smqa_cells() -> str:
    """``FLLIPER_FORMHP_MTP_RING_CELLS`` ("" = int8 | bf16): the cells of the 95B's and the 422B's MTP ring: int8 with a scale, as every drafter's K/V here. Before that they
    were BF16, as Basalt keeps its MTP block (``kv_row_bytes(KvFmt::Bf16)``). 544 B a cell instead of 1024: the 95B's ring takes 153 MiB instead of 289, the 422B's 51 instead of 96. Read by
    the plan's booking and by the worker that makes the ring; a word that is no format ends the start."""
    from flliper.srt.environ import envs

    v = str(envs.FLLIPER_FORMHP_MTP_RING_CELLS.get() or "").strip().lower()
    if v not in ("", "int8", "bf16"):
        raise ValueError(f"{MARK}: {CELLS_ENV}={v!r} is not one of int8, bf16 (or empty: int8)")
    return v or "int8"


def ring_form() -> Optional[str]:
    """The ring's cell format, or None (no ring). ``int8``: the int8_g64 main K/V (formhp-kvdtype-1105, unchanged), and Mistral Large 5 (nemochonk-1220 k33: its drafter's K/V lie in the ring, too, under
    --kv-cache-dtype auto; its main K/V rows are int8 by a switch of their own, ``sparse_mqa_kv_pool.kv_int8_on``), whose cells :func:`smqa_cells` names. Every other model under a bf16 main K/V keeps
    its draft pool, as before."""
    from flliper.srt import formhp_kvint8 as _ki
    from flliper.srt.environ import envs

    if not bool(envs.FLLIPER_FORMHP_MTP_RING.get()):
        return None
    if _ki.switch_on():
        return "int8"
    if _ki.args_kv_dtype() in ("auto", "bfloat16", "bf16", "") and _sparse_mqa_model():
        return smqa_cells()
    return None


def ring_window() -> int:
    from flliper.srt.environ import envs

    w = int(envs.FLLIPER_FORMHP_MTP_WINDOW.get())
    if w < TILE:
        raise ValueError(f"{MARK}: FLLIPER_FORMHP_MTP_WINDOW={w} < {TILE}")
    return w


#: the chain length the ring's geometry is built for, whatever the current chain (adaptive states and the planner share it)
RING_MAX_T = 8


def norm_device(device) -> torch.device:
    """``device`` as the device a tensor created on it reports: an index-less accelerator name (``"cuda"``, as ``ModelRunner.device``
    passes it) becomes ``cuda:<current device>`` -- what ``torch.empty(0, device="cuda").device`` says -- so ``"cuda"`` and the
    ring's ``cuda:0`` compare equal (review M2a v4 MUSS: the string compare refused every second ``install_once``)."""
    d = torch.device(device)
    if d.type == "cuda" and d.index is None:
        d = torch.device("cuda", torch.cuda.current_device())
    return d


#: v100-1224: of what an output adds up (its probabilities and values are FP16), the most an int8 ring's attention may be off
CELLS_TOLERANCE = 2.0 ** -7


@torch.no_grad()
def _cells_fault(geo: RingGeometry, device: torch.device, heads: int) -> Optional[str]:
    from flliper.srt import formhp_vram_ledger as _fvl

    kvh, d = geo.kv_heads, geo.head_dim
    small = geometry(2, geo.window, geo.max_t, kv_heads=kvh, head_dim=d, fmt="int8")      # two seats of the served window: the kernels it warms are the ones that serve
    states = 4 * kvh * ring_splits(small.window) * max(16, heads // kvh) * (2 + d) * 4
    with _fvl.scope("MTP ring cells self-test", (small.bytes_total + 2 * states) / float(1 << 20)):
        g = torch.Generator().manual_seed(1224)
        n, short, late = small.cells + 37, min(200, small.cells), min(150, small.cells - 50)      # seat 0 has wrapped, seat 1 is short and starts late
        k, v = ((torch.randn((n, kvh, d), generator=g) * (0.2 + 3 * torch.rand((n, 1, 1), generator=g)) * s).to(torch.bfloat16) for s in (0.5, 1.0))
        q = (torch.randn((4, heads, d), generator=g) * 1.5).to(torch.bfloat16)
        card, host, size = MtpDraftRing(small, device=device), MtpDraftRing(small), MtpDraftRing(small)
        for r, dev, vals in ((card, device, v), (host, torch.device("cpu"), v), (size, torch.device("cpu"), v.abs())):
            for seat, rows in ((0, n), (1, short)):
                r.write(torch.full((rows,), seat, device=dev), torch.arange(rows, device=dev), k[:rows].to(dev), vals[:rows].to(dev))
            r.reset(1, late)
        for name, a, b in (("K", card.k.cpu(), host.k), ("V", card.v.cpu(), host.v)):
            if bool((a[(b == 0).all(1)] != 0).any()):
                return f"the writer touched a {name} row nobody wrote"
            x, y = (dequantize_rows(t, kvh, d) for t in (a, b))
            if float(((x - y).abs().amax(-1) / y.abs().amax(-1).clamp_min(1e-6)).max()) > 1.01 / 127:
                return f"the writer's {name} codes are more than one step off formhp_kvint8's"
        seats, pos = torch.tensor([0, 0, 1, 1]), torch.tensor([n - 1, n - 9, short - 1, late - 1])      # two full windows, 50 cells, none
        scale = d ** -0.5
        got = window_attention(q.to(device), card, seats.to(device), pos.to(device), scale).float().cpu()
        ref, adds = window_attention_reference(q, host, seats, pos, scale), window_attention_reference(q, size, seats, pos, scale)
        off = float(((got - ref).abs() / (adds + CELLS_TOLERANCE * float(v.float().abs().max()))).max())
        if not bool(torch.isfinite(got).all()) or not off <= CELLS_TOLERANCE:
            return f"its attention is off by {off:.2e} of what an output adds up ({CELLS_TOLERANCE:.2e} allowed)"
        return "a row with an empty window is not zero" if bool(got[3].any()) else None


def cells_fault(geo: RingGeometry, device, heads: int) -> Optional[str]:
    """What this card does wrong with int8 cells: the writer against the recipe in torch, the reader's kernels against the reference, on a ring of two seats. None = nothing. Never raises."""
    try:
        return _cells_fault(geo, norm_device(device), int(heads))
    except Exception as exc:  # noqa: BLE001 -- a kernel that does not build is an answer, too
        return f"{type(exc).__name__}: {exc}"


def settle(geo: RingGeometry, device, heads: Optional[int] = None) -> RingGeometry:
    """v100-1224: the cells this card gets, asked before the ring is made. A card that does not write or read int8 cells right starts with BF16 ones, as before, and one ERROR line says so: a start without
    a model helps nobody. ``FLLIPER_FORMHP_MTP_RING_CELLS=int8``, spelled out, ends the start instead."""
    if geo.fmt != "int8":
        return geo
    if _ACTIVE["ring"] is None:
        dev = norm_device(device)
        if dev.type != "cuda" or not _HAVE_TRITON or torch.cuda.is_current_stream_capturing():
            return geo
        why = cells_fault(geo, dev, heads or 16 * geo.kv_heads)
        if why is None:
            return geo
        from flliper.srt.environ import envs

        if str(envs.FLLIPER_FORMHP_MTP_RING_CELLS.get() or "").strip().lower() == "int8":
            raise RuntimeError(f"{MARK}: the ring's int8 cells cannot be used: {why} ({CELLS_ENV}=bf16 starts with the cells of before)")
        _ACTIVE["fell"] = why
        import logging as _lg

        _lg.getLogger(__name__).error("%s FALLBACK: the MTP head starts with bf16 cells, as before: %s. Its answers are right either way. The plan booked int8 cells: the ring takes %.1f MiB, %.1f more "
                                      "than that", MARK, why, geo.bytes_bf16() / 2**20, (geo.bytes_bf16() - geo.bytes_total) / 2**20)
    return dataclasses.replace(geo, fmt="bf16") if _ACTIVE.get("fell") else geo


def install_once(geo: RingGeometry, device="cpu", heads: Optional[int] = None) -> "MtpDraftRing":
    """Install the ring once per process: an installed ring of the same geometry and device is returned as is (graphs captured against
    it stay valid); a different geometry is refused by name (review M2a v3 MUSS 1 -- never a second ring under captured graphs). ``heads``:
    the query heads of the layer that reads it (:func:`settle` asks the card about int8 cells with them)."""
    geo = settle(geo, device, heads)
    cur = _ACTIVE["ring"]
    if cur is not None:
        want = norm_device(device)
        if cur.geo == geo and norm_device(cur.k.device) == want:
            return cur
        if cur.geo == geo:
            raise RuntimeError(f"{MARK}: a ring is installed on {norm_device(cur.k.device)} and the same geometry is requested on {want} "
                               "-- refusing a second ring")
        raise RuntimeError(f"{MARK}: a ring is installed ({cur.geo}) and another geometry is requested ({geo}) -- captured draft graphs "
                           "point into the installed one; refusing a second ring")
    ring = MtpDraftRing(geo, device=device)
    install(ring)
    import logging as _lg

    line = on_line(ring)
    dev = norm_device(device)
    if dev.type == "cuda" and _HAVE_TRITON and not torch.cuda.is_current_stream_capturing():
        line += "; " + merge_selftest(dev, geo.kv_heads, geo.head_dim, ring_splits(geo.window))
    _lg.getLogger(__name__).info("%s", line)
    return ring


def merge_selftest_bytes(kv_heads: int, head_dim: int, nsplit: int, rows: int = 2, gqa_p: int = 16) -> int:
    """The merge selftest's tensors: the span states (m, l, acc) and two outputs."""
    states = rows * int(kv_heads) * int(nsplit) * gqa_p * (2 + int(head_dim))
    return 4 * (states + 2 * rows * int(kv_heads) * gqa_p * int(head_dim))


@torch.no_grad()
def merge_selftest(device, kv_heads: int, head_dim: int, nsplit: int, rows: int = 2) -> str:
    """v100 2b, the boot's hard stop: the sliced merge against the one-program merge on the card at the ring's geometry (kv heads, head
    dim, spans), a full and a masked GQA group (16 / 12 query rows), spans of their own maxima, empty spans (-inf) and an empty row (every
    span empty: zero) -- every element to 1e-5 x (1 + |one|) (the span sums associate as a tree). Booked first (formhp_vram_ledger.scope).
    -> one text for the ON line; raises on a difference (FLLIPER_FORMHP_MTP_RING_MERGE=one is the way back)."""
    from flliper.srt import formhp_vram_ledger as _fvl

    gqa_p, hkv, d, ns = 16, int(kv_heads), int(head_dim), int(nsplit)
    bg, bd = ring_merge_slices(gqa_p, d)
    if not bd:
        return f"merge one-program ({'FLLIPER_FORMHP_MTP_RING_MERGE=one' if os.environ.get('FLLIPER_FORMHP_MTP_RING_MERGE') else 'head dim not sliceable'})"
    with _fvl.scope("MTP ring merge selftest (span states + two outputs)", merge_selftest_bytes(hkv, d, ns, rows, gqa_p) / float(1 << 20)):
        g = torch.Generator(device="cpu").manual_seed(2207)
        n_st = rows * hkv * ns * gqa_p
        m_s = (torch.randn(n_st, generator=g) * 4.0)
        m_s[torch.rand(n_st, generator=g) < 0.25] = float("-inf")                # empty spans
        m_s.view(rows, hkv, ns, gqa_p)[rows - 1] = float("-inf")                  # an empty row
        l_s = torch.rand(n_st, generator=g) * 50.0
        a_s = torch.randn(n_st * d, generator=g)
        m_s, l_s, a_s = (t.to(device) for t in (m_s, l_s, a_s))
        worst = 0.0
        for gqa in (16, 12):
            outs = []
            for kbg, kbd in ((0, 0), (bg, bd)):
                o = torch.empty(rows, hkv * gqa, d, dtype=torch.float32, device=device)
                _ring_merge_kernel[(rows, hkv, (gqa_p // kbg) * (d // kbd) if kbd else 1)](
                    m_s, l_s, a_s, o, ns, o.stride(0), o.stride(1), HKV=hkv, D=d, GQA=gqa, GQA_P=gqa_p, BG=kbg, BD=kbd,
                    NS_P=triton.next_power_of_2(ns) if kbd else 0)
                outs.append(o)
            dev_ = (outs[1] - outs[0]).abs()
            if not bool((dev_ <= 1e-5 * (1.0 + outs[0].abs())).all()):
                raise RuntimeError(f"{MARK} MERGE SELFTEST gqa {gqa}: the sliced merge (BG {bg}, BD {bd}) differs from the one-program merge "
                                   f"(max abs {float(dev_.max()):.3e}) -- FLLIPER_FORMHP_MTP_RING_MERGE=one is the way back")
            worst = max(worst, float((dev_ / (1.0 + outs[0].abs())).max()))
            if float(outs[1][rows - 1].abs().max()) != 0.0:
                raise RuntimeError(f"{MARK} MERGE SELFTEST gqa {gqa}: an empty row is not a zero row")
    return (f"merge sliced BG {bg} x BD {bd} ({(gqa_p // bg) * (d // bd)} programs a (row, kv head), the {ns} spans one tile) = one-program "
            f"merge to {worst:.1e} at {ns} spans")


def install(ring: Optional["MtpDraftRing"]) -> None:
    _ACTIVE["ring"] = ring
    _ACTIVE["rids"] = {}
    if ring is not None:
        from flliper.srt import feature_effect as fe

        geo = ring.geo
        fe.register(FE_NAME, "attn_us", target=40.0, physics=None,
                    cost=f"ring {ring.bytes() / 2**20:.1f} MiB {geo.fmt} (BF16 {geo.bytes_bf16() / 2**20:.1f} MiB)",
                    physics_src=f"window cells x {2 * geo.row_bytes} B / 1792 GB/s per row", physics_fn=_physics)


def active() -> Optional["MtpDraftRing"]:
    return _ACTIVE["ring"]


def on_line(ring: "MtpDraftRing") -> str:
    g = ring.geo
    return (f"{MARK} ON window={g.window} seats={g.seats} cells={g.cells} row_bytes={g.row_bytes} "
            f"ring_mib={ring.bytes() / 2**20:.1f} format={g.fmt} bf16_mib={g.bytes_bf16() / 2**20:.1f} attn=dense-window fp16-tc/fp32-acc "
            f"kernel={ring_kernel()}{('x' + str(ring_splits(g.window))) if ring_kernel() == 'split' else ''} (FLLIPER_FORMHP_MTP_RING_KERNEL) "
            f"(the MTP layer's K/V leave the draft KV pool and the QSA indexer; FLLIPER_FORMHP_MTP_RING=0 = the pool path)")


def note_prefill(ring: "MtpDraftRing", seats: list, rids: list, starts: list) -> int:
    """Host side, once per target-prefill draft extend: a seat whose request changed starts its ring at the first position this request
    writes (``valid_from`` = the extend's prefix length). Cells below it are holes -- a prefix-cache hit never reads the previous occupant's
    cells. Returns the number of seats reset."""
    n = 0
    for s, rid, st in zip(seats, rids, starts):
        if _ACTIVE["rids"].get(int(s)) != rid:
            ring.reset(int(s), int(st))
            _ACTIVE["rids"][int(s)] = rid
            n += 1
    return n


def mark_cold(seat: int, upto: int, rid) -> bool:
    """The ring's form of the draft-KV scrub (phase_flip_draft_bootstrap, boot 230cn): positions below ``upto`` of the request in ``seat``
    hold no draft K/V (a prefix restored without draft rows, a seam re-admission, a flip cutover) -> they become holes. A seat whose
    request changed starts at ``upto`` (as note_prefill would); the same request keeps max(valid_from, upto). Host ints, no sync."""
    ring = _ACTIVE["ring"]
    if ring is None or not (0 <= int(seat) < ring.geo.seats) or int(upto) < 0:
        return False
    s = int(seat)
    if _ACTIVE["rids"].get(s) != rid:
        ring.valid_from[s:s + 1].fill_(int(upto))
        _ACTIVE["rids"][s] = rid
    else:
        ring.valid_from[s:s + 1].clamp_(min=int(upto))
    return True


def prefill_chunk_skippable(ends: list, totals: list, window: int) -> bool:
    """A prefill batch whose every request ends this chunk at or before ``total - window`` writes no cell any later draft reads
    (a draft at position p >= total reads p - W + 1 .. p): its draft extend is skipped (the stub draft input; chunked requests do not
    decode). Host ints only."""
    return bool(ends) and all(int(e) <= int(t) - int(window) for e, t in zip(ends, totals))


def row_seats(forward_batch, n_rows: int) -> torch.Tensor:
    """The ring seat (req_pool index) of each row of this forward, device-only (no host sync, capture-safe): rows of an eager extend
    follow ``extend_seq_lens``; every other shape (draft decode steps, a captured draft extend) is request-major with a uniform
    number of rows per request."""
    rpi = forward_batch.req_pool_indices.to(torch.int64)
    bs = int(rpi.shape[0])
    if bs == 0:
        return rpi
    fm = forward_batch.forward_mode
    esl = getattr(forward_batch, "extend_seq_lens", None)
    capturing = rpi.is_cuda and torch.cuda.is_current_stream_capturing()
    if fm.is_extend() and esl is not None and not capturing:
        return torch.repeat_interleave(rpi, esl.to(torch.int64), output_size=n_rows)
    per = max(1, n_rows // bs)
    return rpi.repeat_interleave(per)[:n_rows]


#: nemochonk-1220 (k33p): the prefill extend attends only the rows the draft reads (``FLLIPER_FORMHP_MTP_RING_PREFILL_LAST``, default on;
#: 0/false/no/off = every row, as before)
PREFILL_LAST_ENV = "FLLIPER_FORMHP_MTP_RING_PREFILL_LAST"
_PREFILL_LAST_MODES = ("EXTEND", "MIXED")


def prefill_read_rows(forward_batch, n_rows: int) -> Optional[torch.Tensor]:
    """nemochonk-1220 (k33p): the rows of a PREFILL draft extend whose attention output anything reads -> their indices (int64, on the
    rows' device), or None = every row (the full path).

    The draft extend after a target prefill (``EAGLEWorkerV2._draft_extend``) runs with ``CaptureHiddenMode.LAST`` and
    ``return_logprob=False``: the LogitsProcessor keeps the LAST row of each request (``cumsum(extend_seq_lens) - 1``), the next
    draft step starts from that row's hidden. The other rows' outputs are never read -- and they were not even right: a chunk writes
    all its cells first (``cells`` = window + 96), so row i < n - 98 of an n-row chunk read cells the chunk had just overwritten with
    LATER positions. Their K/V only depend on the rows' inputs, and ``attend`` writes every row's K/V as before. Device 20.12.
    (K3'' 9dd33284ee, Mistral Large 5 MTP: 16 query heads, 1 K/V head, hd 256): FEATURE-EFFECT mtp-ring-attn 137 921 / 152 520 us
    for one 3925-row chunk of the last 32768 tokens (IMPL_GAP, physics 77 ms; a decode call 0.27 ms) = the 58k first turn's
    14.0 s against 12.4 s on the ring-less production.

    None (every row) for: the switch off; any mode but EXTEND / MIXED (decode, verify, the draft extend after a verify read the
    cells' outputs by index); ``return_logprob`` (SPEC_TRACE teacher forcing reads every prompt row); ``CaptureHiddenMode.FULL``;
    a CUDA graph capture (fixed shapes); no host copy of ``extend_seq_lens`` or one that does not add up to ``n_rows``; nothing to
    save (as many rows as requests). Host ints only, no device read."""
    last = prefill_last_rows(forward_batch, n_rows)
    return None if last is None else torch.tensor(last, dtype=torch.int64).to(forward_batch.req_pool_indices.device, non_blocking=True)


def prefill_last_rows(forward_batch, n_rows: int) -> Optional[list]:
    """The host half of :func:`prefill_read_rows`: the last row of each request as ints, or None (every row). qwen-mtp-1224: formhp_mtp_prefill
    asks the same question for the whole layer."""
    if str(os.environ.get(PREFILL_LAST_ENV, "1")).strip().lower() in ("0", "false", "no", "off"):
        return None
    fm = getattr(forward_batch, "forward_mode", None)
    if fm is None or getattr(fm, "name", "") not in _PREFILL_LAST_MODES:
        return None
    if bool(getattr(forward_batch, "return_logprob", False)):
        return None
    chm = getattr(forward_batch, "capture_hidden_mode", None)
    if chm is not None and callable(getattr(chm, "is_full", None)) and chm.is_full():
        return None
    lens = getattr(forward_batch, "extend_seq_lens_cpu", None)
    if not lens:
        return None
    lens = [int(x) for x in lens]
    if sum(lens) != int(n_rows) or min(lens) <= 0 or len(lens) >= int(n_rows):
        return None
    dev = forward_batch.req_pool_indices.device
    if dev.type == "cuda" and torch.cuda.is_current_stream_capturing():
        return None
    last, acc = [], 0
    for n in lens:
        acc += n
        last.append(acc - 1)
    return last


def attend(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, positions: torch.Tensor, forward_batch, num_heads: int,
           num_kv_heads: int, head_dim: int, scaling: Optional[float]) -> torch.Tensor:
    """The MTP layer's attention on the ring: write this forward's K/V cells, then dense window attention. q [T, Hq*D], k/v [T, Hkv*D]
    (as ``_prepare_qkv_gate`` returns them) -> [T, Hq*D] in q's dtype.

    nemochonk-1220 (k33p): a prefill draft extend attends only the rows it reads (:func:`prefill_read_rows`); the other rows' output is
    zero. Every row's K/V is written as before."""
    ring = _ACTIVE["ring"]
    t = int(q.shape[0])
    pos = positions[0] if positions.dim() == 2 else positions
    pos = pos.reshape(-1)[:t].to(torch.int64)
    seats = row_seats(forward_batch, t)
    read = prefill_read_rows(forward_batch, t)
    timer = _timer_begin(q, t if read is None else int(read.shape[0]))
    ring.write(seats, pos, k.reshape(t, num_kv_heads, head_dim), v.reshape(t, num_kv_heads, head_dim))
    q3 = q.reshape(t, num_heads, head_dim)
    if read is None:
        out = window_attention(q3, ring, seats, pos, scaling)
        _timer_end(timer)
        return out.to(q.dtype).reshape(t, num_heads * head_dim)
    sub = window_attention(q3.index_select(0, read), ring, seats.index_select(0, read), pos.index_select(0, read), scaling)
    _timer_end(timer)
    out = torch.zeros(t, num_heads, head_dim, dtype=q.dtype, device=q.device)
    out.index_copy_(0, read, sub.to(q.dtype))
    return out.reshape(t, num_heads * head_dim)


# FEATURE-EFFECT: sampled CUDA events, never a sync on the forward path
_FE = {"calls": 0, "pending": []}
SAMPLE_EVERY = 64
DRAM_BPS = 1.792e12


def _physics(f, win_s):
    vals = f.samples.get("physics_us") or []
    if not vals:
        return None, "no sample"
    vals = sorted(vals)
    return vals[len(vals) // 2], "rows x window cells x the bytes of K and V / 1792 GB/s (upper bound: full window)"


def _timer_begin(q: torch.Tensor, rows: int):
    if not q.is_cuda or torch.cuda.is_current_stream_capturing():
        return None
    _FE["calls"] += 1
    _poll()
    if _FE["calls"] % SAMPLE_EVERY:
        return None
    try:
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        return (a, b, rows)
    except Exception:  # noqa: BLE001
        return None


def _timer_end(t) -> None:
    if t is None:
        return
    try:
        t[1].record()
        _FE["pending"].append(t)
    except Exception:  # noqa: BLE001
        pass


def _poll() -> None:
    pend = _FE["pending"]
    if not pend:
        return
    from flliper.srt import feature_effect as fe

    ring = _ACTIVE["ring"]
    keep = []
    for a, b, rows in pend:
        try:
            if b.query():
                fe.observe(FE_NAME, a.elapsed_time(b) * 1000.0)
                fe.observe(FE_NAME, float(rows), key="rows")   # prefill (draft extend) calls show here with their row count
                if ring is not None:
                    fe.observe(FE_NAME, rows * ring.geo.window * 2 * ring.geo.row_bytes / DRAM_BPS * 1e6, key="physics_us")
            else:
                keep.append((a, b, rows))
        except Exception:  # noqa: BLE001
            pass
    _FE["pending"] = keep[-16:]


# ------------------------------------------------------------------------------------------------------------------- M2a-2: the stub draft pool
#: D4-M2a-2 (formhp-mtpstub-1105): with the ring the MTP draft layer never reads or writes its draft KV pool (models/qwen4_exp.py
#: ``_self_attention_mtp_ring``), so the EAGLE draft runner gets a STUB pool of a few pages instead of one sized to the global context:
#: the planner books no MTP KV per token, the target's KV cell carries no draft term, HiCache never registers the stub, and every KV
#: accessor of the stub raises by name -- a leftover reader stops loudly instead of indexing past the stub (danger direction (a)).
#: ONE predicate decides it everywhere (planner, target cell, draft pool, ring install); FLLIPER_FORMHP_MTP_RING=0 = the pool as before.
STUB_PAGES = 2
_STUB_ATTR = "_formhp_mtp_ring_stub"
#: every public DATA access a stub refuses (the pool's own and its inner full-attention pool's): K/V, the QSA index K / compressed K / RoPE
#: positions, prefix-valid stores, moves, CPU copies and the transfer descriptors HiCache/disaggregation read (review M2a-2 v2 SOLL).
#: Their indices are global target slots: on a 2-page stub they would assert or write out of bounds, so they stop by name instead.
STUB_REFUSED = (
    "set_kv_buffer", "get_key_buffer", "get_value_buffer", "get_kv_buffer",
    "set_kv_buffer_prefix_valid", "set_kv_buffer_prefix_valid_layers", "move_kv_cache",
    "get_cpu_copy", "load_cpu_copy", "get_contiguous_buf_infos", "get_state_buf_infos",
    "get_mla_kv_buffer", "set_mla_kv_buffer",
    "get_qsa_key_state_buffer", "set_qsa_key_state_buffer", "get_qsa_compressed_k_buffer", "set_qsa_compressed_k_buffer",
    "get_qsa_rope_position_buffer", "set_qsa_rope_position_buffer",
    # nemochonk-1220 (k33): the sparse-MQA pool's index keys (Mistral Large 5's draft pool) -- global target slots like the K/V
    "get_index_k_buffer", "set_index_k_buffer", "move_index_rows",
)
#: public get_/set_/move_ methods a stub KEEPS: sizes, shapes and the stub's own backing -- they never take a target slot. Every other
#: get_/set_/move_ of the pool classes must be listed in one of the two tuples (pinned by a test, so a new accessor is classified).
STUB_ALLOWED = (
    "get_kv_size_bytes", "get_kv_buffer_shape", "get_v_head_dim", "get_state_dim_per_tensor", "get_state_dim_offsets",
    "get_conv_subblock_spec", "get_conv_transfer_segments", "set_stage_backed_rows",
)
#: the buffer lists a stub guards against INDEXING from outside the pool modules (a direct ``pool.k_buffer[layer]`` reader); iteration
#: and len stay (sizes, data_ptrs of the stub's own small tensors, backing management such as vram_dial's zip over k/v)
STUB_GUARDED_LISTS = ("k_buffer", "v_buffer", "qsa_key_state_buffer_pool", "qsa_compressed_k_buffer_pool", "qsa_compressed_flat",
                      "index_k_buffer_pool")
_STUB_OWN_MODULES = frozenset({"flliper.srt.mem_cache.memory_pool", "flliper.srt.mem_cache.qsa_kv_pool",
                               "flliper.srt.mem_cache.sparse_mqa_kv_pool", __name__})


def _stub_refusal(what: str) -> RuntimeError:
    return RuntimeError(f"{MARK}: the MTP draft KV pool is a stub under the ring ({what}) -- a reader of the draft KV pool is left on the "
                        "ring path (FLLIPER_FORMHP_MTP_RING=0 restores the full pool)")


class _StubBufferList(list):
    """A stub pool's buffer list: indexing from outside the pool's own modules raises by name; the pool's own methods (backing,
    shapes) and iteration keep working."""

    __slots__ = ("_name",)

    def __init__(self, items, name: str):
        super().__init__(items)
        self._name = name

    def _check(self):
        import sys

        caller = sys._getframe(2).f_globals.get("__name__", "")
        if caller not in _STUB_OWN_MODULES:
            raise _stub_refusal(f"{self._name}[...] indexed from {caller}")

    def __getitem__(self, i):
        self._check()
        return list.__getitem__(self, i)

    def __setitem__(self, i, v):
        self._check()
        list.__setitem__(self, i, v)


def _guard_lists(obj) -> None:
    d = getattr(obj, "__dict__", None)
    names = [n for n in STUB_GUARDED_LISTS if d is not None and isinstance(d.get(n), list)]
    if not names:
        return
    ns = {}
    for n in names:
        store = "_formhp_stub_" + n
        d[store] = _StubBufferList(d.pop(n), n)

        def fget(self, _s=store):
            return self.__dict__[_s]

        def fset(self, v, _s=store, _n=n):   # the pool re-assigns its lists (post-capture backing): the guard follows
            self.__dict__[_s] = v if isinstance(v, _StubBufferList) else _StubBufferList(v, _n)

        ns[n] = property(fget, fset)
    cls = type(obj)
    sub = type(cls)(cls.__name__, (cls,), ns)  # same name and metaclass (ABCMeta)
    sub.__qualname__, sub.__module__ = cls.__qualname__, cls.__module__
    obj.__class__ = sub


def stub_planned_env(drafter: Optional[str] = None) -> bool:
    """The env half of the predicate (what the planner can see): Form B, the MTP drafter, the ring switch on."""
    from flliper.srt.environ import envs

    d = str(drafter if drafter is not None else (envs.FLLIPER_FORMHP_DRAFTER.get() or ""))
    return bool(envs.FLLIPER_FORMHP.get()) and d.startswith("mtp") and ring_wanted()


class MtpStubRefused(RuntimeError):
    """The planner (env half) booked no MTP KV per token, but the speculative shape would build the full draft pool -- refused by name
    (review M2a-2 v2 MUSS: unbooked VRAM, ~1 GiB at 1M on the host card, never a WARNING)."""


def stub_planned(server_args) -> bool:
    """THE predicate: the env half plus a NEXTN/EAGLE chain (topk 1) -- the only shape whose MTP layer runs on the ring.

    The planner sees only the env half (``stub_planned_env``) and books no MTP KV per token on it. A speculative shape that does not fit
    (another algorithm, topk > 1) would build the full draft pool and the draft term of the target cell UNBOOKED, so it is refused here
    -- at pool time, before anything is allocated -- instead of returning False. No speculative algorithm at all builds no draft pool
    and is no mismatch (False)."""
    if not stub_planned_env():
        return False
    raw = getattr(server_args, "speculative_algorithm", None)
    algo = str(getattr(raw, "name", raw) or "").upper()
    topk = getattr(server_args, "speculative_eagle_topk", None)
    if algo in ("", "NONE"):
        return False
    if algo in ("EAGLE", "NEXTN") and (topk is None or int(topk) == 1):
        return True
    raise MtpStubRefused(f"{MARK}: Form B with FLLIPER_FORMHP_DRAFTER=mtp and FLLIPER_FORMHP_MTP_RING=1 plans no MTP draft KV per token, "
                         f"but speculative algorithm {algo} with topk {topk} would build the full draft KV pool unbooked -- use "
                         "NEXTN/EAGLE with --speculative-eagle-topk 1 (the Form B launch words) or FLLIPER_FORMHP_MTP_RING=0")


def stub_rows(page_size: int) -> int:
    return max(int(page_size), 1) * STUB_PAGES


def guard_stub_pool(pool) -> None:
    """Mark the stub and make every public data access raise by name (the wrapper and, if present, its inner full-attention pool):
    the ``STUB_REFUSED`` methods, and indexing of the buffer lists (``STUB_GUARDED_LISTS``) from outside the pool modules."""
    def refuse(name):
        def _r(*a, **k):
            raise _stub_refusal(f"{name} called")
        return _r

    for obj in (pool, getattr(pool, "full_kv_pool", None)):
        if obj is None:
            continue
        setattr(obj, _STUB_ATTR, True)
        for name in STUB_REFUSED:
            if hasattr(obj, name):
                setattr(obj, name, refuse(name))
        _guard_lists(obj)


def is_stub_pool(pool) -> bool:
    # ``is True``: a test double / MagicMock answers every attribute with a truthy object -- only guard_stub_pool's literal True marks a stub
    return pool is not None and getattr(pool, _STUB_ATTR, False) is True


def stub_line(rows: int, pool_bytes: int, full_rows: int, full_cell_bytes: int) -> str:
    return (f"{MARK} STUB draft KV pool rows={rows} pool_mib={pool_bytes / 2**20:.2f} (instead of {full_rows} rows x {full_cell_bytes} B = "
            f"{full_rows * full_cell_bytes / 2**20:.1f} MiB; plan books no MTP KV per token, the ring holds the drafter's K/V)")


def stub_pool_rows_for(server_args, is_draft_pool_worker: bool, has_qsa: bool, page_size: int, has_smqa: bool = False) -> Optional[int]:
    """The KV mixin's decision: the stub's row count for THIS pool, or None (the full pool). Only a draft-pool runner with a QSA profile
    -- or (k33) a sparse-MQA pool (Mistral Large 5's MTP block) -- under the one predicate; a target runner never."""
    if not (is_draft_pool_worker and (has_qsa or has_smqa)) or not stub_planned(server_args):
        return None
    return stub_rows(page_size)
