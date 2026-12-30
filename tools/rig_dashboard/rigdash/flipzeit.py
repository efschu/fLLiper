"""Flip time -- THE one computation (explicit spec, only definition):

    P>D = last P chunk done  ->  first decode token produced
    D>P = last decode token produced  ->  first prefill chunk starts computing
    Exception: no flip counts if no prefill or decode is pending (idle flip).

Every flip-time number on the page -- overview tile, history tile, chart, boot list, Grafana points -- is
``stats()`` over the same points (``Point``: flip-begin t, direction, total_ms), which ``from_marks()`` reads from the
history's ``flip_t2t`` marks (history.Recorder writes them from ipcboot.flip_views, each flip once).
The tiles differ only in the WINDOW, and the window is stated in the label:

    Overview     the last OVERVIEW_S (60 min) of this model                      (``window``)
    History      the chosen time range or the zoomed section                     (same function)
    Boot list    the whole boot (start .. last sign of life)                     (same function)

Only a COMPLETED, MEASURED flip counts (``counted``): kind "ok", total_ms present, not provisional.
Not counted, nowhere and not even as "last": open flips, provisional ones (D>P whose start is not yet
established in the D log), flips with a missing endpoint, idle flips.  Layer/warmup/cooldown are only the
BREAKDOWN of the one number (``parts``, sum = total), never a head value of their own.

Pure (no in-/output), Python tests: tests/test_flipzeit_1006.py."""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Optional

DIRS = ("P>D", "D>P")

#: the ONE definition (the wording 06.10.); index.html (FLIP_DEF) and grafik.js carry the same text,
#: tests/test_flipzeit_1006.py checks the equality
DEFINITION = {
    "P>D": "last P chunk done → first decode token produced",
    "D>P": "last decode token produced → first prefill chunk starts computing (first forward on PP0)",
}
EXCEPTION = "No flip counts when no prefill or decode is pending (idle flip)."

#: window of the overview tile (= the "1h" range of the history)
OVERVIEW_S = 3600.0
#: this many most recent flips are carried by ``recent`` (the bar strip of the boot card)
RECENT_N = 24

MARK_KIND = "flip_t2t"          # Mark with value: a counted flip
SKIP_KIND = "flip_skip"         # Mark without value: an idle flip (not counted, only its counter)

#: Breakdown in the mark label, in this order (sum = total, remainder explicit)
PART_KEYS = ("warmup_ms", "layer_ms", "wake_kv_dc_ms", "nachlauf_ms", "rest_ms")
VOR_KEYS = ("leer_ms", "halt_ms", "park_ms", "vor_rest_ms")



def window_label(span_s: float, zoomed: bool = False) -> str:
    """The window's label: "last 60 min" / "last 6 h" / "last 7 d" or "zoomed section (n min)"."""
    if span_s <= 5400:
        w = "%d min" % round(span_s / 60.0)
    elif span_s < 48 * 3600:
        w = "%d h" % round(span_s / 3600.0)
    else:
        w = "%d d" % round(span_s / 86400.0)
    return "zoomed section (%s)" % w if zoomed else "last " + w


def counted(row: dict) -> bool:
    """A flip of the ipcboot.flip_views rows, which goes into EVERY number (and otherwise into none)."""
    return (row.get("kind") == "ok" and row.get("total_ms") is not None and not row.get("provisional")
            and row.get("dir") in DIRS)


def mark_label(row: dict) -> str:
    """``<dir> v=.. l=.. w=.. n=.. r=.. [(leer=.. halt=.. park=.. vr=..)]`` -- the breakdown behind the mark."""
    parts = "v=%d l=%d w=%d n=%d r=%d" % tuple(int(round(row.get(k) or 0)) for k in PART_KEYS)
    if row.get("leer_ms") is not None:
        parts += " (leer=%d halt=%d park=%d vr=%d)" % tuple(int(round(row.get(k) or 0)) for k in VOR_KEYS)
    return "%s %s" % (row["dir"], parts)


def parse_label(label: str) -> Optional[dict]:
    """Inversion of ``mark_label``: {"dir", "parts": {warmup_ms.. rest_ms, leer_ms..}}; None for a foreign label.
    (The label is our own format, not a log: token cut without regular expression.)"""
    toks = (label or "").replace("(", " ").replace(")", " ").split()
    if len(toks) < 6 or toks[0] not in DIRS:
        return None
    try:
        kv = {k: int(v) for k, v in (t.split("=", 1) for t in toks[1:] if "=" in t)}
        parts = {k: kv[c] for k, c in zip(PART_KEYS, ("v", "l", "w", "n", "r"))}
        if "leer" in kv:
            parts.update({k: kv[c] for k, c in zip(VOR_KEYS, ("leer", "halt", "park", "vr"))})
    except (KeyError, ValueError):
        return None
    return {"dir": toks[0], "parts": parts}


def quantile(xs: Iterable[Optional[float]], p: float) -> Optional[float]:
    """Nearest-rank (ceil), the only percentile computation of the flip time."""
    v = sorted(x for x in xs if x is not None)
    return v[max(0, math.ceil(p * len(v)) - 1)] if v else None


def from_marks(marks: Iterable[dict]) -> List[dict]:
    """Points {t, dir, ms, parts} from the marks ``flip_t2t`` (history.HistoryDB.marks), sorted by t."""
    out = []
    for m in marks:
        if m.get("kind") != MARK_KIND or m.get("v") is None:
            continue
        lab = parse_label(m.get("label") or "")
        d = lab["dir"] if lab else next((x for x in DIRS if (m.get("label") or "").startswith(x)), None)
        if d is None:
            continue
        out.append({"t": m["t"], "dir": d, "ms": float(m["v"]), "parts": lab["parts"] if lab else None})
    return sorted(out, key=lambda x: x["t"])


def skipped_from_marks(marks: Iterable[dict]) -> Dict[str, int]:
    """Idle flips per direction (marks ``flip_skip``): not counted, only named."""
    n = {d: 0 for d in DIRS}
    for m in marks:
        if m.get("kind") == SKIP_KIND:
            d = next((x for x in DIRS if (m.get("label") or "").startswith(x)), None)
            if d:
                n[d] += 1
    return n


def from_views(views: Iterable[dict]) -> List[dict]:
    """Points from ipcboot.flip_views rows -- only ``counted`` (same set that writes the history)."""
    return sorted(({"t": x["begin"], "dir": x["dir"], "ms": float(x["total_ms"]),
                    "parts": parse_label(mark_label(x))["parts"]} for x in views if counted(x)),
                  key=lambda p: p["t"])


def window(points: Iterable[dict], lo: Optional[float], hi: Optional[float]) -> List[dict]:
    """The points with lo <= t <= hi (None = open)."""
    return [p for p in points if (lo is None or p["t"] >= lo) and (hi is None or p["t"] <= hi)]


def stats(points: Iterable[dict], d: str) -> dict:
    """n, last, p50, p90, max of direction ``d`` -- THE metrics of the flip time (milliseconds)."""
    mine = sorted((p for p in points if p["dir"] == d), key=lambda p: p["t"])
    vals = [p["ms"] for p in mine]
    last = mine[-1] if mine else None
    return {"n": len(vals), "last_ms": last["ms"] if last else None, "last_t": last["t"] if last else None,
            "parts": last.get("parts") if last else None,
            "p50_ms": quantile(vals, 0.5), "p90_ms": quantile(vals, 0.9), "max_ms": max(vals) if vals else None}


def summary(points: Iterable[dict], skipped: Optional[Dict[str, int]] = None) -> dict:
    """{dir: stats + idle_n} for both directions (the payload of each tile)."""
    pts = list(points)
    sk = skipped or {}
    return {d: dict(stats(pts, d), idle_n=int(sk.get(d, 0))) for d in DIRS}


def recent(points: Iterable[dict], n: int = RECENT_N) -> List[dict]:
    """The n most recently counted flips (t, dir, ms) for the bar strip."""
    return [{"t": p["t"], "dir": p["dir"], "ms": p["ms"]} for p in sorted(points, key=lambda p: p["t"])[-n:]]


def tile(marks: List[dict], lo: Optional[float], hi: Optional[float], label: str) -> dict:
    """The tile payload of a window from the marks: {"window": {lo, hi, label}, "P>D": .., "D>P": ..,
    "recent": [..]}.  Overview, history and boot list call exactly this function."""
    inside = [m for m in marks if (lo is None or m["t"] >= lo) and (hi is None or m["t"] <= hi)]
    pts = from_marks(inside)
    out = summary(pts, skipped_from_marks(inside))
    out["recent"] = recent(pts)
    out["window"] = {"lo": lo, "hi": hi, "label": label}
    return out
