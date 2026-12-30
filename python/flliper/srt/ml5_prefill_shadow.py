# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1222 (v100, prefill, condition 2 of the decision on FP16): the prefill's two W8A16 products side by side on the activations
a RUNNING server really has -- every projection (the MTP's too), any context depth, code, tool JSON, images.

OFF unless FLLIPER_ML5_PREFILL_SHADOW is set (the runtime switch file carries it): ``N`` or ``N:<way>`` = every N-th product of a projection is looked at.
Of such a product, :data:`ROWS` rows spread over the pass are taken: the output the server USES (whichever kernel made it), the output of the OTHER way
for the same rows (``unpack`` = the BF16 GEMM, ``f16``, ``halves``; default: "halves" beside a served BF16 GEMM, the BF16 GEMM beside the others) and the
exact product in float64. Kept per projection, on the card: the relative error of both a row, the largest FP16 partial sum the
rows really make (in units of the kernel: |x| < 2, the matrix's largest block scale), non-finite outputs. Every :data:`FLUSH` looks the sums are
read (a wait: this is a measuring mode) and written to FLLIPER_ML5_PREFILL_SHADOW_FILE (default: beside the runtime switch file), one JSON object
of numbers only -- no activation leaves the card.

Memory: transient, below ~64 MiB a look (the reference runs in slices of the weight's rows). The served output is never touched."""
from __future__ import annotations

import json
import logging
import os
import time
from typing import Dict, List, Optional, Tuple

import torch

logger = logging.getLogger(__name__)

ROWS = 64
FLUSH = 512
SLICE_BYTES = 24 << 20
#: weights with more rows are not looked at (the head: no projection of a pass)
N_MAX = 32768
#: per projection on the card (float64): looks, rows, served err^2 a row, other err^2 a row, served err^2, other err^2, ref^2, largest partial
#: sum, non-finite served, non-finite other
FIELDS = ("looks", "rows", "served_row2", "other_row2", "served2", "other2", "ref2", "partial", "served_nonfinite", "other_nonfinite")

_SEEN: Dict[str, int] = {}
_ACC: Dict[str, torch.Tensor] = {}
_META: Dict[str, dict] = {}
_LOOKS = 0


WAYS = ("unpack", "f16", "halves")


def wanted() -> Tuple[int, str]:
    """(every how many products of a projection one is looked at -- 0 = off --, the other way or "")."""
    n, _, way = str(os.environ.get("FLLIPER_ML5_PREFILL_SHADOW", "0") or "0").strip().partition(":")
    return (int(n), way) if n.isdigit() and way in WAYS + ("",) else (0, "")


def reset() -> None:
    global _LOOKS
    _SEEN.clear()
    _ACC.clear()
    _META.clear()
    _LOOKS = 0


def file() -> str:
    p = os.environ.get("FLLIPER_ML5_PREFILL_SHADOW_FILE", "")
    if p:
        return p
    from flliper.srt import formhp_pf2b_switches as sw

    return os.path.join(os.path.dirname(sw.path() or "") or "/tmp", "ml5-prefill-shadow.json")


def spread(m: int, rows: int = ROWS) -> List[int]:
    """At most ``rows`` rows spread over [0, m), the last one included."""
    n = min(int(m), int(rows))
    return sorted({(i * (m - 1)) // max(1, n - 1) for i in range(n)}) if n > 1 else [0]


def largest_partial(xs: torch.Tensor, w: torch.Tensor, back: torch.Tensor, wback: float, fold: int) -> torch.Tensor:
    """The largest |partial sum| after each k16 step inside the fold windows, in the kernel's units: ``xs`` [R, K] and ``w`` [N, K] float."""
    r, k = xs.shape
    a = (xs / back[:, None]).float().view(r, k // 16, 16).transpose(0, 1)                      # [K / 16, R, 16]
    b = (w * wback).float().view(-1, k // 16, 16).permute(1, 2, 0)                               # [K / 16, 16, N]
    p = torch.bmm(a, b)
    return p.view(k // fold, fold // 16, -1).cumsum_(1).abs_().amax()


@torch.no_grad()
def look(x2: torch.Tensor, w, y: torch.Tensor, served: str, other) -> bool:
    """One product of the server: ``x2`` [M, K] its rows, ``w`` the MXFP8 view, ``y`` [M, N] the served output of the way ``served``;
    ``other(rows, way)`` = another way's output for given rows. -> True when it was looked at."""
    global _LOOKS
    n_th, way = wanted()
    if n_th <= 0 or int(w.n) > N_MAX:
        return False
    c = _SEEN[w.label] = _SEEN.get(w.label, 0) + 1
    if (c - 1) % n_th:
        return False
    way = way or ("halves" if served == "unpack" else "unpack")
    from flliper.srt.models import ml5_mxfp8 as X

    idx = torch.tensor(spread(int(x2.shape[0])), device=x2.device)
    xs, ys = x2.index_select(0, idx), y.index_select(0, idx).double()
    yo = other(xs, way).double()
    x64 = xs.double()
    amax = x64.abs().amax(1)
    back = torch.where((amax > 0) & torch.isfinite(amax), torch.pow(2.0, torch.floor(torch.log2(amax.clamp_min(1e-300)))), torch.ones_like(amax))
    wback, sb = 2.0 ** (127 - w.smax()), w.sbytes()
    fold = X.prefill_fold()
    es, eo, rr = (torch.zeros(len(idx), dtype=torch.float64, device=x2.device) for _ in range(3))
    part = torch.zeros((), dtype=torch.float32, device=x2.device)
    step = max(32, SLICE_BYTES // (int(w.k) * 8 + int(w.k) // 16 * len(idx) * 4) // 32 * 32)
    for r0 in range(0, int(w.n), step):
        r1 = min(int(w.n), r0 + step)
        w64 = X.dequant_mxfp8(w.codes[r0:r1], sb[r0:r1], torch.float64)
        ref = x64 @ w64.t()
        es += (ys[:, r0:r1] - ref).pow(2).nan_to_num(0.0).sum(1)
        eo += (yo[:, r0:r1] - ref).pow(2).nan_to_num(0.0).sum(1)
        rr += ref.pow(2).nan_to_num(0.0).sum(1)
        part = torch.maximum(part, largest_partial(x64, w64, back, wback, fold))
    ok = rr > 0
    acc = _ACC.get(w.label)
    if acc is None:
        acc = _ACC[w.label] = torch.zeros(len(FIELDS), dtype=torch.float64, device=x2.device)
        _META[w.label] = {"n": int(w.n), "k": int(w.k), "smax": w.smax(), "rows_pass": 0}
    _META[w.label].update(served=served, other=way, fold=fold, rows_pass=max(_META[w.label]["rows_pass"], int(x2.shape[0])))
    d = rr.clamp_min(1e-300)
    acc += torch.stack([torch.ones((), dtype=torch.float64, device=x2.device), ok.sum().double(), torch.where(ok, es / d, 0).sum(), torch.where(ok, eo / d, 0).sum(),
                        es.sum(), eo.sum(), rr.sum(), torch.zeros((), dtype=torch.float64, device=x2.device), (~torch.isfinite(ys)).sum().double(),
                        (~torch.isfinite(yo)).sum().double()])
    acc[7] = torch.maximum(acc[7], part.double())
    _LOOKS += 1
    if _LOOKS % FLUSH == 0:
        flush()
    return True


def table() -> Dict[str, dict]:
    """What was measured so far, read from the card."""
    out = {}
    for nm, acc in _ACC.items():
        v = dict(zip(FIELDS, acc.tolist()))
        rows = max(1.0, v["rows"])
        out[nm] = {**_META[nm], "looks": int(v["looks"]), "rows": int(v["rows"]), "served_rel": (v["served_row2"] / rows) ** 0.5,
                   "other_rel": (v["other_row2"] / rows) ** 0.5, "served_rel_all": (v["served2"] / max(v["ref2"], 1e-300)) ** 0.5,
                   "other_rel_all": (v["other2"] / max(v["ref2"], 1e-300)) ** 0.5, "partial": v["partial"], "served_nonfinite": int(v["served_nonfinite"]),
                   "other_nonfinite": int(v["other_nonfinite"])}
    return out


def flush(path: Optional[str] = None) -> str:
    """Writes :func:`table` (atomically) and says so. -> the path."""
    path = path or file()
    t = table()
    tmp = f"{path}.{os.getpid()}.tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "looks": _LOOKS, "projections": t}, f)
        os.replace(tmp, path)
    except OSError as e:
        logger.warning("ML5-PREFILL-SHADOW could not write %s: %s", path, e)
    worst = max(t.items(), key=lambda kv: kv[1]["other_rel"] / max(kv[1]["served_rel"], 1e-30), default=None)
    if worst is not None:
        nm, r = worst
        logger.info("ML5-PREFILL-SHADOW %d looks at %d projections -> %s; worst of %s against the served %s: %s %.3e / %.3e (%.3f); largest FP16 "
                    "partial sum %.0f", _LOOKS, len(t), path, r["other"], r["served"], nm, r["other_rel"], r["served_rel"], r["other_rel"] / max(r["served_rel"], 1e-30),
                    max(v["partial"] for v in t.values()))
    return path
