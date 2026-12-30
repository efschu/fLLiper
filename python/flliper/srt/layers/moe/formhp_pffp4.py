# SPDX-License-Identifier: Apache-2.0
"""Form B prefill: the streamed cold experts computed STRAIGHT FROM THEIR NVFP4 BYTES on the host card's FP4 tensor cores
(formhp-pffp4-1026).

Before: every wave of a prefill window's cold experts (``formhp_cold_stream.GpuStreamColdWave``) was converted on the card
from the CPU tier's ggml NVFP4 block layout to Marlin (``nvfp4_expert_layout_kernels.ggml_gate_up_to_marlin_gpu``,
``cold_convert`` ms in FORMHP-PREFILLCLOCK) and then run through the host tier's Marlin W4A16 call.

Now (host card, compute capability 12.0 = RTX 5090): Basalt's grouped NVFP4 prefill kernels (jesdga95/basalt, MIT,
``src/prefill/fp4/moe_fp4.cu``; ported in ``formhp_csrc/formhp_pffp4_kernels.cu`` with the notice) read the ring slot's
bytes IN PLACE -- the B operand row of ``mma kind::mxf4nvf4`` is the ggml block (4 UE4M3 scales + 32 code bytes per 64
values), the same bytes the CPU tier's arena holds (``formhp_cpu_nvfp4_avx2.ExpertGGML``: ``gu`` = [gate rows; up rows]
``[1280][40][36]``, ``down`` ``[2560][10][36]``) and the ring copies verbatim. Layout check against Basalt's blob
(``prefill.cpp`` fmt / ``moe_fp4.cu`` b_row): gate rows then up rows (``half`` = 640), row bytes = cols / 64 x 36, down a
separate matrix, tail {s_gate, s_up, s_down, 0} -- identical except that the tail and the down matrix are not inside one
blob, so the kernel takes per-expert gate/up and down POINTERS and a tail array (no adapter copy of the bytes).

SERVING DEFAULT OFF (desk/formhp-prefill-w4a16-1030, the routed experts compute W4A16 in decode AND prefill,
W4A4 / W4A8 only measured): this path attaches only under an explicit ``FLLIPER_FORMHP_EXP_PREFILL_5090=w4a4`` (bench switch).

Numerics: **W4A4** (``formhp_host_prefill_arith``: the 5090 computes its prefill experts W4A4). The
window's input and the SwiGLU output are rounded to E2M1 with a UE4M3 scale per 16 values and one fp32 scale per token
(amax / (6 x 448)); fp32 accumulate; h = s_down * silu(s_gate g) * (s_up u) in the gate/up epilogue. Basalt documents
(docs/precision/index.md, "Prompt path, NVFP4 experts (FP4 tensor cores)"): gate/up rel rms 9.4e-2 against a double
reference on the unrounded input (MMQ 1.6e-2), 1.4e-7 / 3.7e-7 against a reference with the same activation rounding;
PPL 2.9556 vs 2.9547 (MMQ) on 4096-token chunks. That is the documented tolerance this module holds the kernel to:

* **exact contract** (the kernel's own FP4 inputs): every gate/up output (H) and every window output against a float64
  reference on the SAME rounded activations (this module's torch emulation of the quantiser, bit-for-bit its fp32 steps;
  for the down product the kernel's own H is re-rounded), per element within ``acc_units x 2^-24 x sum|summands|`` (the E8
  contract form of ``formhp_fp8_gemv.sk_contract``) -- a layout or scale error is off by ~|y| ~ sum|summands| / sqrt(K);
* **against the Marlin path** (the old convert + W4A16 call on the same wave): rel rms of the window output within
  ``FLLIPER_FORMHP_PFFP4_REL_RMS_MAX`` (default 0.3; measured on CPU at real geometry 0.15-0.16 -- two roundings, the input
  and H, where Basalt's 9.4e-2 is the gate/up product alone -- and 0.64 for two swapped experts) and every element within
  ``MARLIN_SUMABS_UNITS x sum|summands|`` (0.15; measured worst 0.066).

Both run as the boot self-test (``FORMHP-PFFP4 selftest=PASSED|FAILED(...)``); the Marlin comparison also runs on ONE real
wave per prefill round (sampled A/B, ``FLLIPER_FORMHP_PFFP4_AB``), which also times both paths on the same wave: the
round's line ``FORMHP-PFFP4 round=...`` carries ``fused_ms`` (all waves) and the measured ``ab_fused_ms`` vs
``ab_convert_ms + ab_compute_ms`` of that wave. A failed self-test, a refused call or an A/B over the bound switch the
card back to convert + Marlin, by name (``FORMHP-PFFP4 FALLBACK ...``). Peers (sm_86) never take this path.

The combine: the down product adds weight x row into the window's fp32 output row of its token with atomics (Basalt stores
per-row results and combines later), so the <= k adds of one output element are not in a fixed order (fp32 rounding only).
"""

from __future__ import annotations

import ctypes
import dataclasses
import fcntl
import hashlib
import logging
import math
import os
import shutil
import subprocess
import tempfile
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch

logger = logging.getLogger(__name__)

MARK = "FORMHP-PFFP4"
HIDDEN = 2560
INTER = 640
GGML_BLOCK_VALUES = 64
GGML_BLOCK_BYTES = 36
MAX_WAVE = 1024
#: the exact contract's accumulation allowance (u32 of sum|summands|): fp32 MMA chains over K = 2560 / 640 plus the fp32
#: epilogue products; Basalt measured 1.4e-7 / 3.7e-7 rel rms against the same-rounding reference
ACC_UNITS = 256
#: ex2.approx / rcp.approx of the SwiGLU epilogue, relative to |h|
SWIGLU_REL = 2.0 ** -18
#: against the Marlin W4A16 path (CPU calibration, real geometry, test_formhp_pffp4_1026: W4A4 vs W4A16 window output rel rms
#: 0.15-0.16 with uniform / Gaussian-quantised NVFP4 weights and Gaussian / outlier-channel inputs, worst element 0.057-0.066 x
#: sum|summands|; two swapped experts: rel rms 0.64): the bounds sit ~2x above the W4A4 rounding and well below an error
MARLIN_SUMABS_UNITS = 0.15
DEFAULT_REL_RMS_MAX = 0.3
#: formhp-oomab-1027: the sampled A/B's own VRAM, BOOKED before it runs (the whole card may be used, but only by a
#: need booked in advance; an unbooked peak is a defect). Boot 1faa54d51 27.10. (log line 8921): the reference wave raised --
#:  100.00 MiB = 104857600 B = 2048 rows x topk 10 x 2560 x
#: 2 B, the Marlin call's third intermediate cache of ONE reference sub-chunk. The price (:func:`ab_need_bytes`, a calculation from
#: the shapes, not a measurement): the fused wave's own output [T, H] fp32, the converted Marlin block of the wave's n experts
#: (EXPERT_LAYER_BYTES each, formhp_plan), the Marlin call of one sub-chunk (its three bf16 intermediate caches c x k x (2I + I + H),
#: its bf16 result and the fp32 copy) and the per-sub-chunk reduction (the fp32 difference and its float64 copy) -- times AB_SLACK
#: for the allocator's block rounding. Before formhp-oomab-1027 the reference kept a whole [T, H] fp32 reference plus two [T, H]
#: float64 temporaries alive (~5 x 80 MiB at 8129 rows) on top of that.
MARLIN_EXPERT_BYTES = __import__("flliper.srt.formhp_expert_format", fromlist=["NVFP4"]).NVFP4.marlin_layer_bytes(2560, 640)  # NVFP4-only path (FP4 tensor cores)
AB_SLACK = 1.25
#: the near-OOM line (the one hard line; the 1-GB corridor is a plan target) -- the A/B never books below it
AB_NEAR_OOM_MIB = 400

_HERE = os.path.dirname(os.path.abspath(__file__))
CSRC_DIR = os.path.join(_HERE, "formhp_csrc")
SOURCES = (os.path.join(CSRC_DIR, "formhp_pffp4_kernels.cu"), os.path.join(CSRC_DIR, "Makefile"))

__all__ = ["MARK", "Pffp4Unavailable", "Pffp4Engine", "Pffp4Wave", "FusedColdWave", "quantize_fp4_rows_reference",
           "dequant_ggml_rows", "expert_w4a4_reference", "window_reference", "exact_contract", "marlin_contract",
           "selftest", "attach_pffp4", "note_cold_ring_convert", "build_library", "lib", "ab_need_bytes", "card_room_bytes", "cold_ring_state"]

#: desk/formhp-prefill-w4a16-1030: what ``attach_pffp4`` decided per cold stream device, for the FORMHP-PRECISION line
#: (formhp_precision): {device key: FusedColdWave (attached; its ``ready`` turns False on a named runtime FALLBACK) | str (why the
#: cold waves convert + run the arena's tier call)}. Absent = no cold stream on that device asked (attach_pffp4 never ran there).
_COLD_RING: Dict[str, Any] = {}


def _dev_key(dev: Any) -> str:
    try:
        d = torch.device(dev)
    except Exception:  # noqa: BLE001
        return str(dev)
    if d.type == "cuda":
        return f"cuda:{d.index if d.index is not None else (torch.cuda.current_device() if torch.cuda.is_available() else 0)}"
    return str(d)


def cold_ring_state(device: Any) -> Optional[Tuple[str, str]]:
    """desk/formhp-prefill-w4a16-1030: the cold ring's path on ``device`` as it stands NOW -- ("pffp4", "") = the waves run on the
    FP4 tensor cores (W4A4, NVFP4 activations); ("convert", why) = ggml->Marlin conversion + the arena's tier call (whose
    arithmetic is the card's prefill arena switch); None = attach_pffp4 never ran for that device (no cold stream there)."""
    got = _COLD_RING.get(_dev_key(device))
    if got is None:
        return None
    if isinstance(got, str):
        return "convert", got
    if bool(getattr(got, "ready", False)):
        return "pffp4", ""
    return "convert", f"FALLBACK: {getattr(got, 'reason', '') or '?'}"


class Pffp4Unavailable(RuntimeError):
    """The fused path cannot run here (no nvcc / make, no sm_120 card, build or ABI error): a NAMED refusal."""


# =====================================================================================================================
# the torch reference (CPU or card): Basalt's quantiser bit for bit in fp32, the products in float64
# =====================================================================================================================
#: E2M1 code points by |code| (bits EEM)
_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _f32(v: float, dev) -> torch.Tensor:
    return torch.tensor(v, dtype=torch.float32, device=dev)


def e2m1_round(v: torch.Tensor) -> torch.Tensor:
    """``cvt.rn.satfinite.e2m1x2.f32`` on fp32 values: nearest E2M1 code point, ties to the EVEN code (LSB 0), |v| > 6 -> 6;
    returns the code's value (signed; -0 for a negative tie to 0)."""
    a = v.abs()
    # (upper edge of each code's interval, whether the edge itself belongs to the lower code = the lower code is even)
    # codes 0..7: values 0, .5, 1, 1.5, 2, 3, 4, 6; midpoints .25 .75 1.25 1.75 2.5 3.5 5; even codes 0, 2, 4, 6
    mids = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
    out = torch.full_like(a, 6.0)
    for i in reversed(range(7)):
        lo_even = (i % 2) == 0
        sel = (a <= mids[i]) if lo_even else (a < mids[i])
        out = torch.where(sel, torch.full_like(a, _E2M1[i]), out)
    return torch.where(v < 0, -out, out)


def quantize_fp4_rows_reference(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Basalt ``quantize_kernel`` in torch fp32 (same operations in the same order, so the same codes): x fp32 [R, C]
    (C % 16 == 0) -> (E2M1 values fp32 [R, C], UE4M3 sub-block scales as fp32 [R, C / 16], token scales g fp32 [R]).
    The rounded activation is ``code x scale[16-block] x g``."""
    x = x.to(torch.float32)
    R, C = x.shape
    dev = x.device
    bm = x.abs().reshape(R, C // 16, 16).amax(-1)
    amax = bm.amax(-1)
    c_g = _f32(1.0, dev) / (_f32(6.0, dev) * _f32(448.0, dev))
    g = amax * c_g
    one = _f32(1.0, dev)
    inv_g = torch.where(amax > 0, one / torch.where(g > 0, g, one), torch.zeros_like(g))
    c6 = one / _f32(6.0, dev)
    t = (bm * inv_g[:, None]) * c6
    sb = t.clamp(max=448.0).to(torch.float8_e4m3fn).to(torch.float32)  # RN-even, satfinite
    den = sb * g[:, None]
    inv = torch.where(sb > 0, one / torch.where(den > 0, den, one), torch.zeros_like(sb))
    v = x.reshape(R, C // 16, 16) * inv[..., None]
    codes = e2m1_round(v).reshape(R, C)
    return codes, sb, g


def dequant_fp4_rows(codes: torch.Tensor, sb: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    """(E2M1 values, sub-block scales, token scales) -> float64 [R, C], the value the tensor cores multiply."""
    R, C = codes.shape
    return (codes.double().reshape(R, C // 16, 16) * sb.double()[..., None]).reshape(R, C) * g.double()[:, None]


def dequant_ggml_rows(blocks: torch.Tensor) -> torch.Tensor:
    """uint8 [R, C / 64, 36] ggml NVFP4 blocks -> float64 [R, C] as the kernel reads them: per 16-value sub-block s the
    UE4M3 scale byte d[s] (bit 7 ignored, 0x7F as 0), values j / j + 8 in the low / high nibble of code byte 8 s + j."""
    R, nb, _ = blocks.shape
    b = blocks.to(torch.int64)
    d = b[..., :4] & 0x7F
    d = torch.where(d == 0x7F, torch.zeros_like(d), d)
    sc = (d.to(torch.uint8).view(torch.float8_e4m3fn)).double()  # [R, nb, 4]
    qs = b[..., 4:].reshape(R, nb, 4, 8)
    nib = torch.cat((qs & 0xF, qs >> 4), dim=-1)  # [R, nb, 4, 16] in value order
    lut = torch.tensor(_E2M1 + tuple(-v for v in _E2M1), dtype=torch.float64, device=blocks.device)
    vals = lut[nib] * sc[..., None]
    return vals.reshape(R, nb * 64)


def _silu64(x: torch.Tensor) -> torch.Tensor:
    return x * torch.sigmoid(x)


@dataclasses.dataclass
class ExpertRef:
    """One expert's dequantised weights (float64) and its tail."""

    wg: torch.Tensor  # [640, 2560]
    wu: torch.Tensor  # [640, 2560]
    wd: torch.Tensor  # [2560, 640]
    sg: float
    su: float
    sd: float


def expert_ref_from_blocks(gu: torch.Tensor, down: torch.Tensor, sg: float, su: float, sd: float) -> ExpertRef:
    w13 = dequant_ggml_rows(gu)
    i = w13.shape[0] // 2
    return ExpertRef(w13[:i], w13[i:], dequant_ggml_rows(down), float(sg), float(su), float(sd))


def expert_w4a4_reference(x: torch.Tensor, e: ExpertRef, h_kernel: Optional[torch.Tensor] = None
                          ) -> Dict[str, torch.Tensor]:
    """One expert, W4A4 as the kernels compute it, products in float64. ``x`` fp32 [R, 2560] (each row = a lookup's token).
    Returns ``h`` (fp64 [R, 640], SwiGLU on the rounded input), its error budget ``h_tol`` (the exact contract), ``y``
    (fp64 [R, 2560], the down product of the ROUNDED ``h_kernel`` if given, else of the rounded ``h``) and ``y_sumabs``
    (sum |summand| of y). The token / H rounding is :func:`quantize_fp4_rows_reference`."""
    cx, sx, gx = quantize_fp4_rows_reference(x)
    xq = dequant_fp4_rows(cx, sx, gx)
    G = xq @ e.wg.T
    U = xq @ e.wu.T
    Ga = xq.abs() @ e.wg.abs().T
    Ua = xq.abs() @ e.wu.abs().T
    g1, u1 = G * e.sg, U * e.su
    sig = torch.sigmoid(g1)
    h = e.sd * (g1 * sig) * u1
    # |dh/dG| |dG| + |dh/dU| |dU|, dG <= ACC x 2^-24 x Ga (silu' <= 1.1)
    eps = ACC_UNITS * 2.0 ** -24
    h_tol = abs(e.sd) * (1.1 * abs(e.sg) * eps * Ga * u1.abs() + (g1 * sig).abs() * abs(e.su) * eps * Ua) \
        + SWIGLU_REL * h.abs() + 1e-30
    hsrc = h if h_kernel is None else h_kernel.to(torch.float64)
    ch, sh, gh = quantize_fp4_rows_reference(hsrc.to(torch.float32))
    hq = dequant_fp4_rows(ch, sh, gh)
    y = hq @ e.wd.T
    ya = hq.abs() @ e.wd.abs().T
    return {"h": h, "h_tol": h_tol, "y": y, "y_sumabs": ya}


def window_reference(h: torch.Tensor, slots: torch.Tensor, weights: torch.Tensor, experts: Sequence[ExpertRef],
                     h_kernel_rows: Optional[Dict[Tuple[int, int], torch.Tensor]] = None) -> Dict[str, torch.Tensor]:
    """The window's W4A4 output in float64: out[t] = sum_c w[t, c] y_{slots[t, c]}(h[t]); ``h_kernel_rows`` maps
    (token, expert) -> the kernel's fp32 H row (the down product then starts from the kernel's own H). Returns out, its
    sum|summands| (weights x y_sumabs), and per (token, expert) h / h_tol for the gate/up check."""
    T, Hd = int(h.shape[0]), int(h.shape[1])
    x = h.to(torch.float32)
    out = torch.zeros((T, Hd), dtype=torch.float64)
    sab = torch.zeros((T, Hd), dtype=torch.float64)
    hs: Dict[Tuple[int, int], Tuple[torch.Tensor, torch.Tensor]] = {}
    sl = slots.to(torch.int64).cpu()
    ww = weights.to(torch.float64).cpu()
    for e_idx, e in enumerate(experts):
        tok, ch = (sl == e_idx).nonzero(as_tuple=True)
        if tok.numel() == 0:
            continue
        hk = None
        if h_kernel_rows is not None:
            hk = torch.stack([h_kernel_rows[(int(t), e_idx)] for t in tok.tolist()])
        r = expert_w4a4_reference(x[tok].cpu(), e, hk)
        w = ww[tok, ch][:, None]
        out.index_add_(0, tok, w * r["y"])
        sab.index_add_(0, tok, w.abs() * r["y_sumabs"])
        for i, t in enumerate(tok.tolist()):
            hs[(int(t), e_idx)] = (r["h"][i], r["h_tol"][i])
    return {"out": out, "sumabs": sab, "h": hs}


#: elements of one check allowed above tol_use 1 (an E2M1 / UE4M3 rounding TIE resolved differently by one fp32 ulp of
#: the SwiGLU's approximate ex2 / rcp moves one H code by one step: ~sum|summands| / 640 x step / |code|, tol_use ~10^2)
FLIP_FRAC = 1e-3
#: ... and no element beyond this tol_use (a layout / scale / expert error moves EVERY element by ~|y|, tol_use ~10^3..10^5)
FLIP_CAP = 2000.0


def contract_use(y: torch.Tensor, ref: torch.Tensor, tol: torch.Tensor) -> Tuple[float, float]:
    """(worst |y - ref| / tol, fraction of elements above 1)."""
    u = (y.double().cpu() - ref.double().cpu()).abs() / tol.double().cpu()
    if u.numel() == 0:
        return 0.0, 0.0
    return float(u.max().item()), float((u > 1.0).double().mean().item())


def exact_contract(y: torch.Tensor, ref: torch.Tensor, sumabs: torch.Tensor, acc_units: float = ACC_UNITS,
                   rel: float = SWIGLU_REL, flip_frac: float = FLIP_FRAC, flip_cap: float = FLIP_CAP
                   ) -> Tuple[bool, float, float]:
    """|y - ref| <= acc_units x 2^-24 x sum|summands| + rel x |ref| per element (the E8 form), except at most ``flip_frac`` of
    the elements (rounding ties), none beyond ``flip_cap``. Returns (ok, worst tol_use, fraction above 1)."""
    rd = ref.double().cpu()
    tol = acc_units * 2.0 ** -24 * sumabs.double().cpu() + rel * rd.abs() + 1e-30
    use, frac = contract_use(y, rd, tol)
    return bool(torch.isfinite(y.double()).all()) and frac <= flip_frac and use <= flip_cap, use, frac


def marlin_contract(y: torch.Tensor, ym: torch.Tensor, sumabs: torch.Tensor, rel_rms_max: float,
                    units: float = MARLIN_SUMABS_UNITS) -> Tuple[bool, float, float]:
    """The fused W4A4 window output against the Marlin W4A16 one: rel rms <= rel_rms_max and |diff| <= units x
    sum|summands| per element. Returns (ok, rel_rms, worst element use)."""
    yd, md = y.double().cpu(), ym.double().cpu()
    den = float(md.pow(2).sum().item())
    rr = math.sqrt(float((yd - md).pow(2).sum().item()) / den) if den > 0 else 0.0
    use = float(((yd - md).abs() / (units * sumabs.double().cpu() + 1e-30)).max().item()) if yd.numel() else 0.0
    return bool(torch.isfinite(yd).all()) and rr <= rel_rms_max and use <= 1.0, rr, use


# =====================================================================================================================
# the device grouping, mirrored (CPU tests: the workspace bounds the host sizes the grids and buffers with)
# =====================================================================================================================
TILE = 64
PAIR = 128


def rows_bound(tokens: int, k: int, n: int) -> int:
    """The wave's row bound (a token routes to an expert at most once): tokens x min(k, n)."""
    return int(tokens) * min(int(k), int(n))


def pairs_bound(rows_ub: int, n: int) -> int:
    return -(-int(rows_ub) // PAIR) + int(n)


def tiles_bound(rows_ub: int, n: int) -> int:
    return -(-int(rows_ub) // TILE) + int(n)


def grouping_reference(slots: torch.Tensor, weights: torch.Tensor, n: int, tok0: int = 0) -> Dict[str, Any]:
    """count_kernel / scan_kernel / place_kernel of the .cu in Python (row order inside an expert by lookup order; the
    device's atomic placement may permute it, nothing downstream depends on that order): per expert cnt / off / toff /
    poff, the pair list, row -> token, row -> weight."""
    sl = slots.to(torch.int64).reshape(-1).tolist()
    wl = weights.to(torch.float32).reshape(-1).tolist()
    k = int(slots.shape[1])
    cnt = [0] * n
    for e in sl:
        if 0 <= e < n:
            cnt[e] += 1
    off, toff, poff, pairs = [0], [0], [0], []
    for e in range(n):
        off.append(off[-1] + cnt[e])
        toff.append(toff[-1] + -(-cnt[e] // TILE))
        np_ = -(-cnt[e] // PAIR)
        pairs += [(e, i) for i in range(np_)]
        poff.append(poff[-1] + np_)
    fill = off[:-1].copy()
    ids = [0] * off[-1]
    wts = [0.0] * off[-1]
    for i, e in enumerate(sl):
        if 0 <= e < n:
            p = fill[e]
            fill[e] += 1
            ids[p] = tok0 + i // k
            wts[p] = wl[i]
    return {"cnt": cnt, "off": off, "toff": toff, "poff": poff, "pairs": pairs, "ids": ids, "wts": wts}


# =====================================================================================================================
# the library
# =====================================================================================================================
class Pffp4Wave(ctypes.Structure):
    """Mirror of ``struct FormhpPffp4Wave`` (checked through formhp_pffp4_abi)."""

    _fields_ = [
        ("gu_ptrs", ctypes.c_void_p), ("down_ptrs", ctypes.c_void_p), ("tails", ctypes.c_void_p),
        ("slots", ctypes.c_void_p), ("weights", ctypes.c_void_p), ("a4x", ctypes.c_void_p), ("gsx", ctypes.c_void_p),
        ("out", ctypes.c_void_p), ("ws", ctypes.c_void_p),
        ("tok0", ctypes.c_int64), ("tokens", ctypes.c_int64), ("total_tokens", ctypes.c_int64), ("ld_out", ctypes.c_int64),
        ("rows_ub", ctypes.c_int64), ("ws_bytes", ctypes.c_int64), ("k", ctypes.c_int32), ("n", ctypes.c_int32),
    ]


WAVE_ERRORS = {-1: "n out of range", -2: "k / tokens out of range", -3: "rows bound too small", -4: "workspace too small",
               -5: "null pointer", -6: "grid bound (pairs > 65535)", -7: "alignment"}


def _cache_dir() -> str:
    d = os.environ.get("FLLIPER_FORMHP_PFFP4_LIB_DIR") or os.path.join(tempfile.gettempdir(), "flliper_formhp_pffp4_lib")
    os.makedirs(d, exist_ok=True)
    return d


def _sources_tag() -> str:
    h = hashlib.sha256()
    for p in SOURCES:
        with open(p, "rb") as f:
            h.update(f.read())
    return h.hexdigest()[:16]


def build_library(force: bool = False) -> str:
    """``libformhp_pffp4.so`` (nvcc sm_86 + sm_120a, -Werror) through the Makefile, once per source hash, serialised on a
    file lock. A missing make / nvcc or a failed build is a named :class:`Pffp4Unavailable`."""
    out_dir = _cache_dir()
    so = os.path.join(out_dir, f"libformhp_pffp4_{_sources_tag()}.so")
    if os.path.exists(so) and not force:
        return so
    with open(os.path.join(out_dir, ".build.lock"), "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        if os.path.exists(so) and not force:
            return so
        if shutil.which("make") is None:
            raise Pffp4Unavailable("make not found (libformhp_pffp4.so is built at first use)")
        nvcc = os.environ.get("NVCC") or ("/usr/local/cuda/bin/nvcc" if os.path.exists("/usr/local/cuda/bin/nvcc")
                                          else shutil.which("nvcc"))
        if nvcc is None:
            raise Pffp4Unavailable("nvcc not found (libformhp_pffp4.so is built at first use)")
        tmp = f"{so}.{os.getpid()}.tmp"
        cmd = ["make", "-C", CSRC_DIR, f"NVCC={nvcc}", f"PFFP4_SO={tmp}", tmp]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise Pffp4Unavailable(f"build failed ({' '.join(cmd)}): {(r.stdout + r.stderr)[-1500:]}")
        os.replace(tmp, so)
    return so


_LIB: Optional[ctypes.CDLL] = None
_LIB_LOCK = threading.Lock()


def lib() -> ctypes.CDLL:
    global _LIB
    with _LIB_LOCK:
        if _LIB is not None:
            return _LIB
        L = ctypes.CDLL(build_library())
        u64, vp, i64, ci = ctypes.c_uint64, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int
        L.formhp_pffp4_abi.argtypes = [ctypes.POINTER(u64), ci]
        L.formhp_pffp4_abi.restype = ci
        buf = (u64 * 8)()
        L.formhp_pffp4_abi(buf, 8)
        want = (HIDDEN, INTER, 64, MAX_WAVE, ctypes.sizeof(Pffp4Wave), Pffp4Wave.k.offset)
        if tuple(buf)[:6] != want:
            raise Pffp4Unavailable(f"ABI drift: library {tuple(buf)[:6]} python {want}")
        L.formhp_pffp4_device_supported.argtypes = [ci]
        L.formhp_pffp4_device_supported.restype = ci
        L.formhp_pffp4_ws_bytes.argtypes = [i64, ci]
        L.formhp_pffp4_ws_bytes.restype = ctypes.c_size_t
        L.formhp_pffp4_ws_offsets.argtypes = [i64, ci, ctypes.POINTER(u64), ci]
        L.formhp_pffp4_ws_offsets.restype = ci
        L.formhp_pffp4_token_bytes.argtypes = [i64]
        L.formhp_pffp4_token_bytes.restype = ctypes.c_size_t
        L.formhp_pffp4_quantize_tokens.argtypes = [vp, ci, i64, i64, vp, vp, vp]
        L.formhp_pffp4_quantize_tokens.restype = ci
        L.formhp_pffp4_wave.argtypes = [ctypes.POINTER(Pffp4Wave), vp]
        L.formhp_pffp4_wave.restype = ci
        _LIB = L
        return L


# =====================================================================================================================
# the engine: one window's token planes + the waves
# =====================================================================================================================
class Pffp4Engine:
    """``f(h, gu_ptrs, down_ptrs, tails, slots, weights) -> out`` on the card -- the interface for a ring of expert slots:
    ``gu_ptrs`` / ``down_ptrs`` device int64 [n] (one expert's gate/up matrix [1280][40][36] and down matrix [2560][10][36],
    ggml NVFP4 blocks, wherever its ring slot holds them), ``tails`` device fp32 [n, 4] {s_gate, s_up, s_down, 0},
    ``slots`` int32 [T, k] (wave-local expert or -1), ``weights`` fp32 [T, k]. ``begin(h)`` rounds the window's input once
    (token planes), then any number of ``wave`` calls add into one fp32 output. No host synchronisation."""

    def __init__(self, device: Any, *, sub_chunk_rows: int = 2048, library: Optional[ctypes.CDLL] = None):
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise Pffp4Unavailable(f"device {self.device} is not a CUDA card")
        self.L = library if library is not None else lib()
        idx = self.device.index if self.device.index is not None else torch.cuda.current_device()
        sup = int(self.L.formhp_pffp4_device_supported(int(idx)))
        if sup != 1:
            cap = torch.cuda.get_device_capability(idx)
            raise Pffp4Unavailable(f"card {idx} (sm_{cap[0]}{cap[1]}) has no FP4 block-scaled MMA code in the library "
                                   f"(supported={sup}; sm_120a only)")
        self.sub_chunk_rows = max(64, int(sub_chunk_rows))
        self._a4x: Optional[torch.Tensor] = None
        self._gsx: Optional[torch.Tensor] = None
        self._T = 0
        self._ptr_cache: Dict[Tuple[int, int, int], torch.Tensor] = {}
        self.last_ws: Optional[Tuple[torch.Tensor, int, int]] = None  # (workspace, rows_ub, n) of the last sub-chunk
        self.keep_ws = False

    def _stream(self) -> int:
        return int(torch.cuda.current_stream(self.device).cuda_stream)

    def begin(self, h: torch.Tensor) -> None:
        """Round the window's input [T, 2560] (bf16 or fp32) to FP4 token planes, once per window."""
        if h.dim() != 2 or int(h.shape[1]) != HIDDEN:
            raise Pffp4Unavailable(f"input shape {tuple(h.shape)} is not [T, {HIDDEN}]")
        if h.dtype not in (torch.bfloat16, torch.float32):
            h = h.to(torch.float32)
        if h.stride(1) != 1 or (h.stride(0) % 8) or (h.data_ptr() % 16):
            h = h.clone(memory_format=torch.contiguous_format)  # (a contiguous but misaligned view: contiguous() is a no-op)
        T = int(h.shape[0])
        self._T = T
        self._a4x = torch.empty((max(1, int(self.L.formhp_pffp4_token_bytes(T))),), dtype=torch.uint8, device=self.device)
        self._gsx = torch.empty((max(1, T),), dtype=torch.float32, device=self.device)
        with torch.cuda.device(self.device):  # the library's runtime launches on the thread's current context
            err = int(self.L.formhp_pffp4_quantize_tokens(ctypes.c_void_p(h.data_ptr()), int(h.dtype == torch.bfloat16), T,
                                                          int(h.stride(0)), ctypes.c_void_p(self._a4x.data_ptr()),
                                                          ctypes.c_void_p(self._gsx.data_ptr()),
                                                          ctypes.c_void_p(self._stream())))
        if err != 0:
            raise Pffp4Unavailable(f"quantize_tokens cudaError {err}")

    def ptrs_of(self, buf: torch.Tensor, n: int) -> torch.Tensor:
        """Device int64 [n] pointers of the first n experts of a contiguous slot buffer [W, ...] (cached per buffer)."""
        if not buf.is_contiguous():
            raise Pffp4Unavailable("slot buffer is not contiguous")
        stride = int(buf.stride(0)) * buf.element_size()
        key = (int(buf.data_ptr()), int(n), stride)
        t = self._ptr_cache.get(key)
        if t is None:
            if len(self._ptr_cache) > 256:
                self._ptr_cache.clear()
            t = torch.arange(int(n), dtype=torch.int64, device=self.device) * stride + int(buf.data_ptr())
            self._ptr_cache[key] = t
        return t

    def wave(self, out: torch.Tensor, slots: torch.Tensor, weights: torch.Tensor, gu_ptrs: torch.Tensor,
             down_ptrs: torch.Tensor, tails: torch.Tensor, n: int) -> None:
        """out [T, 2560] fp32 += the wave's experts (``n`` of them) for every lookup of ``slots`` in [0, n)."""
        if self._a4x is None:
            raise Pffp4Unavailable("wave() before begin()")
        T, k = int(slots.shape[0]), int(slots.shape[1])
        if T != self._T or tuple(out.shape) != (T, HIDDEN) or out.dtype != torch.float32 or not out.is_contiguous():
            raise Pffp4Unavailable(f"out {tuple(out.shape)}/{out.dtype} or slots T={T} do not match the window T={self._T}")
        if not (0 < n <= MAX_WAVE):
            raise Pffp4Unavailable(f"wave of {n} experts (1..{MAX_WAVE})")
        slots = slots.to(torch.int32).contiguous()
        weights = weights.to(torch.float32).contiguous()
        tails = tails.to(torch.float32).contiguous()
        st = self._stream()
        for s in range(0, T, self.sub_chunk_rows):
            c = min(self.sub_chunk_rows, T - s)
            rows_ub = rows_bound(c, k, n)
            nbytes = int(self.L.formhp_pffp4_ws_bytes(rows_ub, n))
            ws = torch.empty((nbytes,), dtype=torch.uint8, device=self.device)
            a = Pffp4Wave(gu_ptrs.data_ptr(), down_ptrs.data_ptr(), tails.data_ptr(), slots[s:].data_ptr(),
                          weights[s:].data_ptr(), self._a4x.data_ptr(), self._gsx.data_ptr(), out.data_ptr(),
                          ws.data_ptr(), s, c, T, HIDDEN, rows_ub, nbytes, k, int(n))
            with torch.cuda.device(self.device):
                err = int(self.L.formhp_pffp4_wave(ctypes.byref(a), ctypes.c_void_p(st)))
            if err != 0:
                raise Pffp4Unavailable(f"wave refused: {WAVE_ERRORS.get(err, f'cudaError {err}')}")
            if self.keep_ws:
                self.last_ws = (ws, rows_ub, int(n))

    def end(self) -> None:
        self._a4x = self._gsx = None
        self._T = 0

    def forward(self, h: torch.Tensor, gu_ptrs: torch.Tensor, down_ptrs: torch.Tensor, tails: torch.Tensor,
                slots: torch.Tensor, weights: torch.Tensor, n: Optional[int] = None) -> torch.Tensor:
        """The ring interface in one call: fp32 [T, 2560]."""
        out = torch.zeros((int(h.shape[0]), HIDDEN), dtype=torch.float32, device=self.device)
        self.begin(h)
        try:
            self.wave(out, slots, weights, gu_ptrs, down_ptrs, tails, int(gu_ptrs.shape[0]) if n is None else int(n))
        finally:
            self.end()
        return out

    # -- selftest views of the last workspace -------------------------------------------------------------------
    def ws_views(self) -> Dict[str, torch.Tensor]:
        if self.last_ws is None:
            return {}
        ws, rows_ub, n = self.last_ws
        buf = (ctypes.c_uint64 * 12)()
        self.L.formhp_pffp4_ws_offsets(rows_ub, n, buf, 12)
        o = list(buf)

        def i32(a: int, cnt: int) -> torch.Tensor:
            return ws[o[a]: o[a] + 4 * cnt].view(torch.int32)

        return {"cnt": i32(0, n), "off": i32(1, n + 1), "ids": i32(6, rows_ub),
                "H": ws[o[8]: o[8] + 4 * rows_ub * INTER].view(torch.float32).view(rows_ub, INTER)}


# =====================================================================================================================
# the boot self-test
# =====================================================================================================================
def _sync(dev: torch.device) -> None:
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def _device_wave(experts: Sequence[Any], device: Any) -> Tuple[torch.Tensor, torch.Tensor]:
    w13 = torch.stack([e.gu for e in experts]).to(device)
    w2 = torch.stack([e.down for e in experts]).to(device)
    return w13.contiguous(), w2.contiguous()


def _routing(T: int, n: int, k: int, g: torch.Generator, empty_every: int = 7) -> Tuple[torch.Tensor, torch.Tensor]:
    """Random top-k of n distinct experts per token; every ``empty_every``-th token has no lookup in the wave, and about a
    third of the lookups are -1 (other tiers' experts)."""
    sc = torch.rand((T, n), generator=g)
    slots = sc.topk(k, dim=1).indices.to(torch.int32)
    drop = torch.rand((T, k), generator=g) < 0.33
    slots = torch.where(drop, torch.full_like(slots, -1), slots)
    slots[::empty_every] = -1
    w = torch.softmax(torch.randn((T, k), generator=g), dim=1).to(torch.float32)
    return slots, w


def selftest(engine: Pffp4Engine, experts: Sequence[Any], *, convert: Optional[Callable] = None,
             tier_fn: Optional[Callable] = None, rel_rms_max: float = DEFAULT_REL_RMS_MAX, seed: int = 20261026,
             tokens: int = 160, timing_tokens: int = 512) -> Tuple[bool, str, Dict[str, float]]:
    """The boot self-test on the live card with REAL experts (``ExpertGGML`` of the CPU tier):

    1. exact contract: the kernel's H rows (gate/up + SwiGLU) and its window output against :func:`window_reference` on
       the same FP4 rounding (the down reference re-rounds the kernel's own H);
    2. Marlin contract: against ``convert`` + ``tier_fn`` (the old path) on the same wave (tails with s_up := s_gate, as
       Marlin carries one w13 global scale);
    3. repeat: a second run equal within the combine's fp32 rounding;
    4. timing: the same wave with ``timing_tokens`` tokens through both paths (CUDA events, best of 3; 0 = skip) -- small on
       purpose (the boot's VRAM is the experts'); the per-round sampled A/B times a real wave.
    Synchronises (never inside a capture). Returns (ok, reason, numbers)."""
    dev = engine.device
    g = torch.Generator(device="cpu").manual_seed(seed)
    ex = list(experts)[: min(16, len(experts))]
    n = len(ex)
    if n == 0:
        return False, "no experts to test", {}
    k = min(10, n)
    nums: Dict[str, float] = {}
    w13, w2 = _device_wave(ex, dev)
    h = (torch.randn((tokens, HIDDEN), generator=g) * 0.7).to(torch.bfloat16)
    slots, w = _routing(tokens, n, k, g)
    tails_true = torch.tensor([[e.sg, e.su, e.sd, 0.0] for e in ex], dtype=torch.float32)
    tails_m = torch.tensor([[e.sg, e.sg, e.sd, 0.0] for e in ex], dtype=torch.float32)
    gp, dp = engine.ptrs_of(w13, n), engine.ptrs_of(w2, n)
    hd, sd_, wd = h.to(dev), slots.to(dev), w.to(dev)
    engine.keep_ws = True
    try:
        out = engine.forward(hd, gp, dp, tails_true.to(dev), sd_, wd)
        _sync(dev)
        v = {k_: t.cpu() for k_, t in engine.ws_views().items()}
    finally:
        engine.keep_ws = False
        engine.last_ws = None
    # the kernel's H rows by (token, expert)
    off, ids, H = v["off"], v["ids"], v["H"]
    hk: Dict[Tuple[int, int], torch.Tensor] = {}
    for e_idx in range(n):
        for r in range(int(off[e_idx]), int(off[e_idx + 1])):
            hk[(int(ids[r]), e_idx)] = H[r]
    want = int((slots >= 0).sum().item())
    if len(hk) != want or int(off[n]) != want:
        return False, f"grouping: {len(hk)} distinct rows / off[n]={int(off[n])} for {want} lookups", nums
    refs = [expert_ref_from_blocks(e.gu, e.down, e.sg, e.su, e.sd) for e in ex]
    ref = window_reference(h, slots, w, refs, h_kernel_rows=hk)
    keys = list(ref["h"])
    hu, hf = contract_use(torch.stack([hk[q] for q in keys]), torch.stack([ref["h"][q][0] for q in keys]),
                          torch.stack([ref["h"][q][1] for q in keys]))
    nums["h_tol_use"], nums["h_over_frac"] = hu, hf
    if not (hf <= FLIP_FRAC and hu <= FLIP_CAP):
        return False, (f"gate/up+SwiGLU differs from the fp64 same-rounding reference: tol_use={hu:.3g} "
                       f"over_frac={hf:.3g}"), nums
    ok, use, frac = exact_contract(out, ref["out"], ref["sumabs"])
    nums["out_tol_use"], nums["out_over_frac"] = use, frac
    if not ok:
        return False, f"window output differs from the fp64 same-rounding reference: tol_use={use:.3g} over_frac={frac:.3g}", nums
    out2 = engine.forward(hd, gp, dp, tails_true.to(dev), sd_, wd)
    rep = float(((out2 - out).abs().max() / out.abs().max().clamp_min(1e-30)).item())
    nums["repeat_rel"] = rep
    if not rep <= 1e-5:
        return False, f"repeat differs by {rep:.3g} (more than the combine's fp32 rounding)", nums
    if convert is not None and tier_fn is not None:
        out_f = engine.forward(hd, gp, dp, tails_m.to(dev), sd_, wd)
        sg = tails_m[:, 0].to(dev)
        sdn = tails_m[:, 2].to(dev)
        mb = convert(w13, w2, sg, sdn)
        out_m = tier_fn(mb, hd, sd_, wd).to(torch.float32)
        _sync(dev)
        refm = window_reference(h, slots, w, [dataclasses.replace(r, su=r.sg) for r in refs])
        okm, rr, um = marlin_contract(out_f, out_m, refm["sumabs"], rel_rms_max)
        nums["marlin_rel_rms"], nums["marlin_sumabs_use"] = rr, um
        if not okm:
            return False, (f"vs the Marlin path: rel_rms={rr:.3g} (max {rel_rms_max}) sumabs_use={um:.3g} (W4A4 vs W4A16 "
                           f"beyond the documented FP4 tolerance)"), nums
        del mb, out_m, out_f
        if timing_tokens > 0 and dev.type == "cuda":
            try:  # an instrument: a failure here is named in the numbers, never the self-test's verdict
                nums.update(_time_ab(engine, w13, w2, tails_m.to(dev), convert, tier_fn, timing_tokens, g))
            except Exception as exc:  # noqa: BLE001
                logger.warning("%s selftest timing skipped: %s: %s", MARK, type(exc).__name__, str(exc)[:200])
    return True, "ok", nums


def _time_ab(engine: Pffp4Engine, w13: torch.Tensor, w2: torch.Tensor, tails: torch.Tensor, convert: Callable,
             tier_fn: Callable, T: int, g: torch.Generator) -> Dict[str, float]:
    dev = engine.device
    n = int(w13.shape[0])
    k = min(10, n)
    h = (torch.randn((T, HIDDEN), generator=g) * 0.7).to(torch.bfloat16).to(dev)
    slots, w = _routing(T, n, k, g, empty_every=1 << 30)
    slots, w = slots.to(dev), w.to(dev)
    gp, dp = engine.ptrs_of(w13, n), engine.ptrs_of(w2, n)
    best = {"ab_fused_ms": 1e30, "ab_convert_ms": 1e30, "ab_compute_ms": 1e30}
    for _ in range(3):
        e0, e1, e2, e3 = (torch.cuda.Event(enable_timing=True) for _ in range(4))
        e0.record()
        engine.forward(h, gp, dp, tails, slots, w)
        e1.record()
        mb = convert(w13, w2, tails[:, 0], tails[:, 2])
        e2.record()
        tier_fn(mb, h, slots, w)
        e3.record()
        e3.synchronize()
        best["ab_fused_ms"] = min(best["ab_fused_ms"], e0.elapsed_time(e1))
        best["ab_convert_ms"] = min(best["ab_convert_ms"], e1.elapsed_time(e2))
        best["ab_compute_ms"] = min(best["ab_compute_ms"], e2.elapsed_time(e3))
        del mb
    best["ab_tokens"] = float(T)
    best["ab_experts"] = float(n)
    return best


# =====================================================================================================================
# the cold stream's hook
# =====================================================================================================================
def ab_need_bytes(T: int, n: int, k: int, sub_chunk_rows: int = 2048, hidden: int = HIDDEN, inter: int = INTER) -> int:
    """formhp-oomab-1027: VRAM the sampled A/B of one wave (``T`` window rows, ``n`` experts, ``k`` routed per token) adds at its
    peak (module constants above: a calculation from the shapes, AB_SLACK for the block rounding). Bounded in T except for the
    fused part's own [T, H] fp32 output: the reference runs and is reduced one sub-chunk at a time."""
    T, n, k = max(0, int(T)), max(0, int(n)), max(1, int(k))
    c = min(T, max(1, int(sub_chunk_rows)))
    part = T * hidden * 4
    block = n * MARLIN_EXPERT_BYTES
    marlin = c * k * (2 * inter * 2 + inter * 2 + hidden * 2) + c * hidden * (2 + 4)
    reduce = c * hidden * (4 + 8)
    return int(AB_SLACK * (part + block + marlin + reduce))


def card_room_bytes(device: Any) -> Optional[int]:
    """formhp-oomab-1027: the bytes an allocation of THIS process can take on ``device`` now. nemochonk-1223: formhp_card_room's figure -- not the whole of torch's cache. None off a card or
    when the driver cannot be asked (no booking possible: the caller decides without it)."""
    from flliper.srt.formhp_card_room import available_bytes

    return available_bytes(device)


def _capturing() -> bool:
    try:
        return bool(torch.cuda.is_available() and torch.cuda.is_current_stream_capturing())
    except Exception:  # noqa: BLE001
        return False


class FusedColdWave:
    """Attached to ``GpuStreamColdWave.fused`` on the host card: computes a wave straight from its ring half
    (``wave_from_ring``) instead of convert + Marlin; keeps the round's timing and the sampled A/B, and emits one
    ``FORMHP-PFFP4 round=...`` line per prefill round (``take_round``, at the cold stream's ``take_times``)."""

    def __init__(self, engine: Pffp4Engine, *, rank: int = 0, ab: bool = True, rel_rms_max: float = DEFAULT_REL_RMS_MAX,
                 emit: Optional[Callable[[str], None]] = None, selftest_line: str = ""):
        self.engine = engine
        self.rank = int(rank)
        self.ab = bool(ab)
        self.rel_rms_max = float(rel_rms_max)
        self.emit = emit if emit is not None else logger.info
        self.ready = True
        self.reason = ""
        self.selftest_line = selftest_line
        self.stats = {"calls": 0, "waves": 0, "experts": 0, "refused": 0, "ab_waves": 0, "ab_fail": 0, "rounds": 0,
                      "ab_skip_room": 0, "ab_skip_oom": 0}
        self._tails: Optional[torch.Tensor] = None
        self._layer = -1
        self._round_events: List[Tuple[Any, Any]] = []
        self._round = {"waves": 0, "experts": 0, "calls": 0, "tokens": 0}
        self._ab_pending: Optional[Dict[str, Any]] = None
        self._ab_done_this_round = False
        #: timing event factory (CUDA events; tests inject a host clock)
        self.event: Callable[[], Any] = lambda: torch.cuda.Event(enable_timing=True)
        #: formhp-oomab-1027: the card's bytes an allocation can take now (None = no figure); tests inject a fixed room
        self.room_fn: Callable[[], Optional[int]] = lambda: card_room_bytes(self.engine.device)
        #: why this round's A/B did not run (the round line names it), "" = it ran or was not due
        self._ab_skip_why = ""

    #: unread event pairs kept at most (no take_round -- PREFILLCLOCK off -- must not grow a list per wave)
    MAX_PENDING = 8192

    # -- per call ----------------------------------------------------------------------------------------------
    def begin_call(self, layer: int, h: torch.Tensor, experts: Sequence[Any], rows: Sequence[int],
                   sg_all: Optional[torch.Tensor] = None, sd_all: Optional[torch.Tensor] = None) -> None:
        """Token planes of the window + the tails {s_gate, s_up, s_down, 0} of every streamed expert of the call: s_gate /
        s_down are the cold stream's own per-call scales (``_plan``, already on the card), s_up is read here (one small
        transfer) -- the true up scale, as the CPU tier uses it (Marlin carries gate's for both)."""
        self.engine.begin(h)
        dev = self.engine.device
        su = torch.tensor([float(experts[r].su) for r in rows], dtype=torch.float32)
        from flliper.srt.formhp_pin_fallback import to_card

        su = to_card(su, dev, "pffp4.scales") if dev.type == "cuda" else su.to(dev)
        if sg_all is None or sd_all is None:
            sg_all = torch.tensor([float(experts[r].sg) for r in rows], dtype=torch.float32, device=dev)
            sd_all = torch.tensor([float(experts[r].sd) for r in rows], dtype=torch.float32, device=dev)
        self._tails = torch.stack((sg_all.to(dev, torch.float32), su, sd_all.to(dev, torch.float32), torch.zeros_like(su)),
                                  dim=1).contiguous()
        self._layer = int(layer)
        self.stats["calls"] += 1
        self._round["calls"] += 1
        self._round["tokens"] = max(self._round["tokens"], int(h.shape[0]))

    def end_call(self) -> None:
        self.engine.end()
        self._tails = None

    def fallback(self, why: str) -> None:
        if self.ready:
            self.ready = False
            self.reason = why
            logger.error("%s FALLBACK convert+marlin rank=%d: %s -- the cold waves of this card go through the ggml->Marlin "
                         "conversion and the Marlin W4A16 call again", MARK, self.rank, why)

    def wave_from_ring(self, out: torch.Tensor, h: torch.Tensor, local: torch.Tensor, weights: torch.Tensor,
                       w13b: torch.Tensor, w2b: torch.Tensor, wi: int, n: int, *, convert: Optional[Callable] = None,
                       tier_fn: Optional[Callable] = None, sg: Optional[torch.Tensor] = None,
                       sd: Optional[torch.Tensor] = None, sub_chunk_rows: int = 2048) -> bool:
        """One ring half's wave (``n`` experts, positions ``wi .. wi + n`` of the call's rows) into ``out``. Returns False
        (nothing computed) when the engine refuses -- the caller then runs convert + Marlin for this wave."""
        if not self.ready or self._tails is None:
            return False
        eng = self.engine
        tails = self._tails[wi: wi + n]
        try:
            gp, dp = eng.ptrs_of(w13b, n), eng.ptrs_of(w2b, n)
            do_ab = (self.ab and not self._ab_done_this_round and convert is not None and tier_fn is not None
                     and sg is not None and sd is not None)
            part = None
            if do_ab and self._ab_booked(int(h.shape[0]), n, int(local.shape[1]) if local.dim() > 1 else 1, sub_chunk_rows):
                try:
                    part = torch.zeros_like(out)
                except torch.OutOfMemoryError:  # formhp-oomab-1027: booked, but no block of that size: this round's sample only
                    self._ab_done_this_round = True
                    self.stats["ab_skip_oom"] += 1
                    self._ab_skip_why = "oom(part)"
                    try:  # review Q1 MUSS 3: a caught OOM is no OOM step (formhp_vram_ledger.oom_caught)
                        from flliper.srt import formhp_vram_ledger as _fvl

                        _fvl.oom_caught("FORMHP-PFFP4 A/B sample (part)", None)
                    except Exception:  # noqa: BLE001 -- an instrument
                        pass
            ev = (self.event(), self.event())
            ev[0].record()
            if part is not None:
                # the A/B wave uses s_up := s_gate like Marlin (one w13 global scale), so the comparison is W4A4 vs W4A16
                # alone; this one wave then carries the old path's scale semantics (the stream's gs_mismatch counts the rest)
                tails = tails.clone()
                tails[:, 1] = tails[:, 0]
                eng.wave(part, local, weights, gp, dp, tails, n)
                ev[1].record()
                out += part
                try:
                    self._sample_ab(part, h, local, weights, w13b, w2b, n, convert, tier_fn, sg, sd, sub_chunk_rows, ev)
                except torch.OutOfMemoryError as exc:
                    # formhp-oomab-1027: an OOM of the reference wave (booked above, but the cache can be fragmented) costs THIS
                    # round's sample only -- the instrument stays ON (new features stay on) and nothing of the
                    # window is half written: ``out`` already holds the fused wave, every reference tensor dies with this frame
                    self._ab_pending = None
                    self.stats["ab_skip_oom"] += 1
                    self._ab_skip_why = f"oom({str(exc).splitlines()[0][:80]})"
                    try:  # review Q1 MUSS 3: a caught OOM is no OOM step (formhp_vram_ledger.oom_caught)
                        from flliper.srt import formhp_vram_ledger as _fvl

                        _fvl.oom_caught("FORMHP-PFFP4 A/B reference wave", None)
                    except Exception:  # noqa: BLE001 -- an instrument
                        pass
                    del exc
                    logger.warning("%s sampled A/B skipped this round: the convert + Marlin reference wave hit a CUDA OOM "
                                   "(count=%d); the fused wave's output is complete, the next round samples again", MARK,
                                   self.stats["ab_skip_oom"])
                except Exception as exc:  # noqa: BLE001 -- the reference path failing is not the fused path's failure
                    self.ab = False
                    self._ab_pending = None
                    logger.warning("%s sampled A/B off: the convert + Marlin reference wave raised %s: %s", MARK,
                                   type(exc).__name__, str(exc)[:200])
                del part
            else:
                eng.wave(out, local, weights, gp, dp, tails, n)
                ev[1].record()
        except Pffp4Unavailable as exc:
            self.stats["refused"] += 1
            self.fallback(f"wave refused at layer {self._layer}: {exc}")
            return False
        if len(self._round_events) >= self.MAX_PENDING:
            self._round_events.clear()
        self._round_events.append(ev)
        self.stats["waves"] += 1
        self.stats["experts"] += n
        self._round["waves"] += 1
        self._round["experts"] += n
        return True

    def _ab_booked(self, T: int, n: int, k: int, sub_chunk_rows: int) -> bool:
        """formhp-oomab-1027: the A/B runs only when its need (:func:`ab_need_bytes`) fits the card's room above the near-OOM
        line NOW -- booked before the first byte, never taken unbooked. No room: this round's sample is skipped (named in the
        round line), the instrument stays on and samples the next round. Off a card (no room figure) the A/B runs as before."""
        self._ab_skip_why = ""
        if _capturing():
            self._ab_done_this_round = True
            self._ab_skip_why = "capture"
            return False
        try:
            room = self.room_fn()
        except Exception:  # noqa: BLE001 -- no figure: decide without it
            room = None
        if room is None:
            return True
        need = ab_need_bytes(T, n, k, sub_chunk_rows)
        budget = int(room) - AB_NEAR_OOM_MIB * (1 << 20)
        if need <= budget:
            return True
        self._ab_done_this_round = True  # one ask per round (each ask is a driver call), the next round asks again
        self.stats["ab_skip_room"] += 1
        self._ab_skip_why = f"room(need={need >> 20}MiB,room={int(room) >> 20}MiB,near_oom={AB_NEAR_OOM_MIB})"
        return False

    def _sample_ab(self, part, h, local, weights, w13b, w2b, n, convert, tier_fn, sg, sd, sub_chunk_rows, ev) -> None:
        """The same wave through convert + Marlin (both with s_up := s_gate). formhp-oomab-1027: run AND reduced one sub-chunk at
        a time (sum of squares in float64 per sub-chunk) -- no [T, H] reference and no [T, H] float64 temporaries; the only
        T-sized tensor of the A/B is the fused part itself (the bound of :func:`ab_need_bytes`)."""
        self._ab_done_this_round = True
        c1, c2 = self.event(), self.event()
        mb = convert(w13b[:n], w2b[:n], sg, sd)
        c1.record()
        T = int(h.shape[0])
        diff2 = torch.zeros((), dtype=torch.float64, device=part.device)
        ref2 = torch.zeros((), dtype=torch.float64, device=part.device)
        for s in range(0, T, sub_chunk_rows):
            c = min(sub_chunk_rows, T - s)
            from flliper.srt.layers.moe import formhp_exprec as _xp

            with _xp.force(_xp.W4A16):   # formhp-exprec-1029: the A/B's reference stays Marlin W4A16
                r = tier_fn(mb, h[s: s + c], local[s: s + c], weights[s: s + c]).to(torch.float32)
            d = (part[s: s + c] - r).double().reshape(-1)
            diff2 += torch.dot(d, d)
            del d
            r64 = r.double().reshape(-1)
            ref2 += torch.dot(r64, r64)
            del r, r64
        c2.record()
        del mb
        self._ab_pending = {"ev": ev, "c1": c1, "c2": c2, "diff2": diff2, "ref2": ref2, "n": n, "T": T}
        self.stats["ab_waves"] += 1

    # -- per round -----------------------------------------------------------------------------------------------
    def take_round(self) -> str:
        """The round's line (CUDA events resolved now: call after the round's sync, at the cold stream's take_times)."""
        evs, self._round_events = self._round_events, []
        r, self._round = self._round, {"waves": 0, "experts": 0, "calls": 0, "tokens": 0}
        ab, self._ab_pending = self._ab_pending, None
        self._ab_done_this_round = False
        skip, self._ab_skip_why = self._ab_skip_why, ""
        if not evs and ab is None:
            return ""
        fused_ms = 0.0
        for a, b in evs:
            b.synchronize()
            fused_ms += float(a.elapsed_time(b))
        self.stats["rounds"] += 1
        ab_txt = "ab=off" if not self.ab else (f"ab=skip ab_skip={skip}" if skip else "ab=none")
        if ab is not None:
            ab["c2"].synchronize()
            f_ms = float(ab["ev"][0].elapsed_time(ab["ev"][1]))
            cv_ms = float(ab["ev"][1].elapsed_time(ab["c1"]))  # includes the fused part's add into out (one [T,H] add)
            cp_ms = float(ab["c1"].elapsed_time(ab["c2"]))
            den = float(ab["ref2"].item())
            rr = math.sqrt(float(ab["diff2"].item()) / den) if den > 0 else 0.0
            ratio = (cv_ms + cp_ms) / f_ms if f_ms > 0 else 0.0
            ok = math.isfinite(rr) and rr <= self.rel_rms_max
            ab_txt = (f"ab_wave_experts={ab['n']} ab_tokens={ab['T']} ab_fused_ms={f_ms:.2f} ab_convert_ms={cv_ms:.2f} "
                      f"ab_compute_ms={cp_ms:.2f} ab_speedup={ratio:.2f} ab_rel_rms={rr:.4f} ab={'ok' if ok else 'FAIL'} "
                      f"round_convert_compute_ms_est={fused_ms * ratio:.1f}")
            if not ok:
                self.stats["ab_fail"] += 1
                self.fallback(f"sampled A/B vs convert+Marlin rel_rms={rr:.4f} > {self.rel_rms_max} (W4A4 beyond the "
                              f"documented FP4 tolerance on a real wave)")
        if self.stats["ab_skip_room"] or self.stats["ab_skip_oom"]:  # formhp-oomab-1027: cumulative, so a skip is never silent
            ab_txt += f" ab_skip_room={self.stats['ab_skip_room']} ab_skip_oom={self.stats['ab_skip_oom']}"
        line = (f"{MARK} rank={self.rank} round={self.stats['rounds']} tokens={r['tokens']} fused_ms={fused_ms:.1f} "
                f"calls={r['calls']} waves={r['waves']} experts={r['experts']} {ab_txt} path={'fused' if self.ready else 'marlin'} "
                f"(fused_ms = CUDA-event ms of every fused wave on the compute stream, the old path spent cold_convert_ms + "
                f"cold_compute_ms of FORMHP-PREFILLCLOCK on the same work; ab_* = ONE wave of this round through both paths, "
                f"measured; round_convert_compute_ms_est = fused_ms x ab_speedup, an estimate from that wave)")
        self.emit(line)
        return line


# =====================================================================================================================
# attach (host card, construction)
# =====================================================================================================================
def _env_bool(name: str, default: bool) -> bool:
    try:
        from flliper.srt.environ import envs

        return bool(getattr(envs, name).get())
    except Exception:  # noqa: BLE001 -- no registry (unit context)
        v = os.environ.get(name)
        return default if v is None else v.strip().lower() not in ("0", "false", "no", "off", "")


def _env_float(name: str, default: float) -> float:
    try:
        from flliper.srt.environ import envs

        return float(getattr(envs, name).get())
    except Exception:  # noqa: BLE001
        v = os.environ.get(name)
        return default if v is None else float(v)


def attach_pffp4(cs: Any, *, rank: int = 0, emit: Optional[Callable[[str], None]] = None,
                 engine_factory: Optional[Callable[..., Pffp4Engine]] = None) -> Optional[FusedColdWave]:
    """formhp-pffp4-1026: give the host card's cold stream (``GpuStreamColdWave``) the fused path, default ON
    (``FLLIPER_FORMHP_PFFP4``). Builds / loads the library, runs :func:`selftest` on real experts of the CPU tier against the
    stream's own convert + Marlin, logs ``FORMHP-PFFP4 selftest=PASSED|FAILED(...)``, and sets ``cs.fused`` only on PASS.
    Every refusal is named and leaves convert + Marlin in place; never raises.

    desk/formhp-prefill-w4a16-1030: attaches only under FLLIPER_FORMHP_EXP_PREFILL_5090=w4a4 (explicit measurement switch; the
    default is w4a16), and records the outcome per device for :func:`cold_ring_state`."""
    say = emit if emit is not None else logger.info
    fz = _attach_pffp4(cs, rank=rank, say=say, emit=emit, engine_factory=engine_factory)
    try:
        _COLD_RING[_dev_key(getattr(cs, "device", None) or "cpu")] = fz if fz is not None else _ATTACH_WHY.get("why", "refused")
    except Exception:  # noqa: BLE001 -- bookkeeping of an instrument, never into the boot
        pass
    return fz


def note_cold_ring_convert(cs: Any, why: str) -> None:
    """formhp-int4gil-1031: a cold stream whose format has no FP4 fused path (INT4 / grouped / GGUF: ``attach_pffp4`` is never called)
    still HAS a cold ring -- its waves convert + run the arena's tier call. Record that for the FORMHP-PRECISION line, which printed
    ``cold_ring=none`` for INT4 (boot dkrnfint4bbar1sw310312039: COLDSTREAM on, COLDISSUE waves=121) because only ``attach_pffp4``
    wrote the state. Bookkeeping of an instrument, never into the boot."""
    try:
        # formhp-i4layout-1031 callers hand the device itself, the cold stream callers the stream (merge formb229d)
        dev = getattr(cs, "device", cs)
        _COLD_RING[_dev_key(dev or "cpu")] = str(why)
    except Exception:  # noqa: BLE001
        pass


#: the refusal reason of the last ``_attach_pffp4`` (single-threaded construction; read right after the call)
_ATTACH_WHY: Dict[str, str] = {}


def _attach_pffp4(cs: Any, *, rank: int, say: Callable[[str], None], emit: Optional[Callable[[str], None]],
                  engine_factory: Optional[Callable[..., Pffp4Engine]]) -> Optional[FusedColdWave]:
    _ATTACH_WHY.clear()
    # formhp-exprec-1029: the ARITHMETIC of the 5090's prefill experts is FLLIPER_FORMHP_EXP_PREFILL_5090 (default w4a16 since
    # desk/formhp-prefill-w4a16-1030, was w4a4); PFFP4 is one kernel of w4a4 and attaches only under it. Under w4a8 / w4a16 the cold
    # waves convert and run the tier call (formhp_marlin_grouped -> formhp_exprec.decide, the prefill arena switch).
    from flliper.srt.layers.moe import formhp_exprec as _xp

    # desk/formhp-prefill-w4a16-1030: the 5090 prefill default is w4a16 (experts W4A16 everywhere, W4A4 only
    # measured) -- PFFP4 attaches only under an explicit FLLIPER_FORMHP_EXP_PREFILL_5090=w4a4. The converted waves' tier call follows
    # the card's prefill ARENA switch (formhp_exprec.effective_prefill, default 5090 w4a16 = Marlin), not this switch: name what runs.
    pf_arith = _xp.configured(_xp.CARD_5090, _xp.PREFILL)
    try:
        tier_arith, tier_kern = _xp.effective_prefill(_xp.CARD_5090)
        tier = f"{tier_arith}/{tier_kern or _xp.w16_kernel()}"
    except Exception as exc:  # noqa: BLE001 -- the tier call names its own switch error
        tier = f"? ({type(exc).__name__})"
    if pf_arith != _xp.W4A4:
        _ATTACH_WHY["why"] = f"5090 prefill = {pf_arith}"
        say(f"{MARK} off (expert precision 5090 prefill = {pf_arith}, FLLIPER_FORMHP_EXP_PREFILL_5090 / Notaus "
            f"FLLIPER_FORMHP_EXPREC): cold waves convert ggml->Marlin and run the tier call ({tier}, the prefill arena switch)")
        return None
    if not _env_bool("FLLIPER_FORMHP_PFFP4", True):
        _ATTACH_WHY["why"] = "FLLIPER_FORMHP_PFFP4=0"
        say(f"{MARK} off (FLLIPER_FORMHP_PFFP4=0): cold waves convert ggml->Marlin and run the tier call ({tier}, the prefill "
            "arena switch)")
        return None
    _ATTACH_WHY["why"] = "selftest not passed"
    try:
        dev = getattr(cs, "device", None)
        if dev is None or torch.device(dev).type != "cuda":
            say(f"{MARK} selftest=FAILED(not a CUDA card) -> convert+marlin")
            return None
        t0 = time.perf_counter()
        eng = (engine_factory or Pffp4Engine)(dev, sub_chunk_rows=int(getattr(cs, "sub_chunk_rows", 2048)))
        arenas = getattr(cs, "arenas", {}) or {}
        sample: List[Any] = []  # up to 16 real experts with live scales (an arena row never written holds zeros)
        for l in sorted(arenas):
            for e in arenas[l]:
                if float(e.sg) > 0 and float(e.su) > 0 and float(e.sd) > 0:
                    sample.append(e)
                if len(sample) >= 16:
                    break
            if len(sample) >= 16:
                break
        if not sample:
            say(f"{MARK} selftest=FAILED(no CPU-tier experts to test on) -> convert+marlin")
            return None
        e0 = sample[0]
        if tuple(e0.gu.shape) != (2 * INTER, HIDDEN // GGML_BLOCK_VALUES, GGML_BLOCK_BYTES) or \
                tuple(e0.down.shape) != (HIDDEN, INTER // GGML_BLOCK_VALUES, GGML_BLOCK_BYTES):
            say(f"{MARK} selftest=FAILED(expert geometry gu={tuple(e0.gu.shape)} down={tuple(e0.down.shape)} is not "
                f"[1280,40,36]/[2560,10,36]) -> convert+marlin")
            return None
        rel = _env_float("FLLIPER_FORMHP_PFFP4_REL_RMS_MAX", DEFAULT_REL_RMS_MAX)
        try:
            with _xp.force(_xp.W4A16):   # the comparison path is Marlin W4A16, whatever the switches say
                ok, why, nums = selftest(eng, sample, convert=getattr(cs, "convert", None), tier_fn=getattr(cs, "tier_fn", None),
                                         rel_rms_max=rel)
        finally:
            if torch.cuda.is_initialized():
                torch.cuda.empty_cache()  # the self-test's buffers go back (the card's free VRAM is the experts')
        ms = (time.perf_counter() - t0) * 1000.0
        num = " ".join(f"{k}={v:.4g}" for k, v in nums.items())
        if not ok:
            logger.error("%s selftest=FAILED(%s) %s ms=%.0f -> convert+marlin (the cold waves keep the ggml->Marlin conversion)",
                         MARK, why, num, ms)
            return None
        line = f"{MARK} selftest=PASSED {num} ms={ms:.0f}"
        fz = FusedColdWave(eng, rank=rank, ab=_env_bool("FLLIPER_FORMHP_PFFP4_AB", True), rel_rms_max=rel,
                           emit=emit, selftest_line=line)
        cs.fused = fz
        say(line + (f" (exact: H and window output vs fp64 on the same FP4 rounding, tol_use <= 1 for all but "
                    f"{FLIP_FRAC:g} of the elements (rounding ties), none above {FLIP_CAP:g}; vs convert+Marlin W4A16: "
                    f"rel_rms <= {rel:.2f}; ab_* = the same wave timed on both paths) -> cold waves computed in place "
                    f"from the ring on the FP4 tensor cores (no ggml->Marlin conversion)"))
        return fz
    except Exception as exc:  # noqa: BLE001 -- named fall-back
        msg = str(exc).strip().splitlines()[0][:300] if str(exc).strip() else ""
        logger.error("%s selftest=FAILED(%s: %s) -> convert+marlin", MARK, type(exc).__name__, msg)
        return None
