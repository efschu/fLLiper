# SPDX-License-Identifier: Apache-2.0
"""§83 (plan-1106 item 3, step 1) FORMHP-ROOM-FLOOR: a floor under the long-rest lend, by the MEASURED decode price.

WHY: after every restart the prefix cache is empty, six agents re-prefill 60-85k tokens, the long-rest room
(formhp_chunk_fit, formhp-paket-p-1104) lends up to Basalt's plan_lend ceiling (12087 MiB), the host expert slots per layer fall from 88-131 to 12-24 and
the card time of the decoding seats rises to ~100 ms for five to seven minutes. The long-rest room bypasses every balance on purpose
(room for wide chunks) and books the decode's extra cold share only as a measurement (LONGREST END line). This module closes that loop: the lend a long rest
may take is the one whose prefill gain still outweighs the decode price, both from this rig's own measurements. The same trade as §57 (room hold, decode-cost)
and ``decode_balance``, applied to the lend HEIGHT.

MODEL (every term measured, nothing assumed in favour of the lend):
* prefill time of a rest ``rem`` at width ``w`` = ceil(rem / w) x a + b x rem on the measured pass line (wide line for w >= 2048 rows, else the all-pass line);
  the width a lend ``L`` buys is the chunk fit's own (``ChunkFit._rows_for_extra``);
* decode price of a lend ``L`` = extra cold share(L) x the prefill time x the pdconc time factor (decode_balance's model: the cold share is the share of
  the decode's time lost). extra(L) comes from this rig's own EPISODES: every ended long-rest episode with decode rounds beside it contributes
  (mean lent MiB over those rounds, cold per round / free cold per round - 1). The points persist across restarts (``formhp-room-price.json`` beside the heat
  prior): the first episodes after a boot are priced by the last boots' measurements, which is exactly when the storm hits. Piecewise-linear through (0, 0),
  made monotone (pool adjacent violators: a deeper lend never costs less); BEYOND the deepest measured lend the steepest measured slope continues
  (pessimistic: no assumption in favour of the lend);
* the lend that minimises prefill time + decode price wins (ties: the larger lend). It never goes below what is held (no shrink inside an episode, the caller
  keeps that) and never below the old 0.25-of-arena cap of ``room_cap_bytes`` (prefill too narrow is the danger direction of this module: the floor is a
  ceiling on the LEND, the old cap is its floor).
* Without points, without a pass line or without decoding seats the answer is the ceiling, as before this module ("ohne Messpunkte keine Annahme").

Pure functions (``choose_cap``, ``extra_at``, ``slots_for_lend``) take their measurements as arguments; the store is the only I/O.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

MARK = "FORMHP-ROOM-FLOOR"
MIB = 1 << 20
#: a decode window of fewer rounds than this is no measurement of the decode price
MIN_EPISODE_ROUNDS = 16
#: points kept per arena key (the newest win)
POINTS_KEEP = 48
#: candidate lends between the old cap and the ceiling
GRID_STEPS = 16
#: an extra cold share is clamped to the decode time it can at most take (decode_balance's bound)
EXTRA_MAX = 1.0


def floor_on() -> bool:
    """``FLLIPER_FORMHP_ROOM_FLOOR`` (default ON; 0 = the long-rest lend runs to the plan_lend ceiling as before, for a bisect only)."""
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_ROOM_FLOOR.get())
    except Exception:  # noqa: BLE001 -- no env layer (unit context)
        raw = str(os.environ.get("FLLIPER_FORMHP_ROOM_FLOOR", "") or "").strip().lower()
        return not raw or raw not in ("0", "false", "off", "no")


# ------------------------------------------------------------------------------------------------------------------ the store
def store_path(env: Optional[Mapping[str, str]] = None) -> str:
    env = os.environ if env is None else env
    p = str(env.get("FLLIPER_FORMHP_ROOM_PRICE_FILE", "") or "").strip()
    if p:
        return p
    base = str(env.get("FLLIPER_PDFLIP_EVIDENCE_DIR", "") or "").strip() or tempfile.gettempdir()
    return os.path.join(base, "formhp-room-price.json")


def key_of(arena_mib: int) -> str:
    """The points belong to an arena geometry (another card / plan = another price curve)."""
    return f"arena{int(round(int(arena_mib) / 256.0)) * 256}MiB"


#: ``{key: [(lent_mib, extra, rounds), ...]}`` -- loaded once per key from the store, appended per episode
_POINTS: Dict[str, List[Tuple[float, float, int]]] = {}
_LOADED: Dict[str, str] = {}   # key -> path it was loaded from


def _load(path: str) -> Dict[str, Any]:
    try:
        with open(path) as fh:
            got = json.load(fh)
    except (OSError, ValueError):
        return {}
    return got if isinstance(got, dict) else {}


def points(key: str, path: Optional[str] = None) -> List[Tuple[float, float, int]]:
    """This boot's points for ``key``: the store's (earlier boots) plus the ones recorded since. Loaded once per (key, path)."""
    path = path or store_path()
    if _LOADED.get(key) != path:
        got = (_load(path).get(key) or {}).get("points") or []
        pts: List[Tuple[float, float, int]] = []
        for p in got:
            try:
                pts.append((float(p["lent_mib"]), float(p["extra"]), int(p.get("rounds", 1))))
            except (KeyError, TypeError, ValueError):
                continue
        _POINTS[key] = pts[-POINTS_KEEP:]
        _LOADED[key] = path
    return _POINTS.setdefault(key, [])


def record(key: str, lent_mib: float, extra: float, rounds: int, *, path: Optional[str] = None, boot: str = "") -> bool:
    """One ended episode's measured price point; True when it was kept (and the store written). Never raises."""
    try:
        if int(rounds) < MIN_EPISODE_ROUNDS or float(lent_mib) <= 0.0 or float(extra) != float(extra):
            return False
        path = path or store_path()
        pts = points(key, path)
        pts.append((float(lent_mib), max(0.0, float(extra)), int(rounds)))
        del pts[:-POINTS_KEEP]
        data = _load(path)
        data[key] = {"points": [{"lent_mib": round(a, 1), "extra": round(b, 4), "rounds": c} for a, b, c in pts], "t": int(time.time()),
                     "boot": boot}
        d = os.path.dirname(path) or "."
        os.makedirs(d, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=".formhp-room-price-", dir=d)
        with os.fdopen(fd, "w") as fh:
            json.dump(data, fh, indent=1, sort_keys=True)
        os.replace(tmp, path)
        return True
    except Exception as exc:  # noqa: BLE001 -- an instrument/learner never breaks the give-back
        logger.warning("%s: point not stored: %s: %s", MARK, type(exc).__name__, exc)
        return False


# ------------------------------------------------------------------------------------------------------------------ the price curve
def extra_curve(pts: Sequence[Tuple[float, float, int]]) -> List[Tuple[float, float]]:
    """Knots ``[(lent_mib, extra)]`` from (0, 0) up: one knot per distinct lent level (rounds-weighted mean), made monotone non-decreasing (PAV)."""
    by: Dict[float, List[float]] = {}
    for lent, extra, rounds in pts:
        if float(lent) <= 0.0:
            continue
        w = by.setdefault(round(float(lent), 0), [0.0, 0.0])
        r = float(max(1, int(rounds)))
        w[0] += min(EXTRA_MAX, max(0.0, float(extra))) * r
        w[1] += r
    blocks: List[List[float]] = [[x, v[0] / v[1], v[1]] for x, v in sorted(by.items()) if v[1] > 0]  # [x, mean, weight]
    out: List[List[float]] = []
    for b in blocks:
        out.append(list(b))
        while len(out) >= 2 and out[-2][1] > out[-1][1]:   # PAV: pool adjacent violators
            y2 = out.pop()
            y1 = out.pop()
            wt = y1[2] + y2[2]
            out.append([y2[0], (y1[1] * y1[2] + y2[1] * y2[2]) / wt, wt])
    return [(0.0, 0.0)] + [(float(x), float(m)) for x, m, _w in out]


def extra_at(pts: Sequence[Tuple[float, float, int]], lent_mib: float) -> Optional[float]:
    """The decode's extra cold share at a lend of ``lent_mib`` (piecewise-linear through (0, 0); the steepest measured slope beyond the deepest point).
    None = no point measured."""
    knots = extra_curve(pts)
    if len(knots) < 2:
        return None
    x = max(0.0, float(lent_mib))
    for (x0, y0), (x1, y1) in zip(knots, knots[1:]):
        if x <= x1:
            return min(EXTRA_MAX, y0 + (y1 - y0) * (x - x0) / max(1e-9, x1 - x0))
    steep = max((y1 - y0) / max(1e-9, x1 - x0) for (x0, y0), (x1, y1) in zip(knots, knots[1:]))
    xl, yl = knots[-1]
    return min(EXTRA_MAX, yl + steep * (x - xl))


# ------------------------------------------------------------------------------------------------------------------ the arena level
def slots_for_lend(arena: Any, lend_bytes: int, lo: int = 1) -> Optional[int]:
    """Slots per layer left on the arena once ``lend_bytes`` are lent: the smallest level k whose freed bytes (mapped(boot) - mapped(k)) stay within
    the lend. None without an arena geometry."""
    try:
        boot = int(arena.slots_boot)
        full = int(arena.mapped(boot))
        a, b = int(lo), boot   # freed(k) falls with k: the smallest k with freed(k) <= lend
        while a < b:
            m = (a + b) // 2
            if full - int(arena.mapped(m)) <= int(lend_bytes):
                b = m
            else:
                a = m + 1
        return a
    except Exception:  # noqa: BLE001
        return None


# ------------------------------------------------------------------------------------------------------------------ the decision
@dataclass
class Choice:
    cap: int                      # the lend cap in bytes (ceiling when not decided)
    decided: bool                 # priced from measurements (False = not measured: the ceiling, as before)
    reason: str
    width: int = 0
    width_ceiling: int = 0
    prefill_ms: float = 0.0       # prefill time of the rest at the chosen lend
    price_ms: float = 0.0         # decode price at the chosen lend
    gain_ms: float = 0.0          # prefill time saved against the narrowest lend allowed (the old cap)
    prefill_ceiling_ms: float = 0.0
    price_ceiling_ms: float = 0.0
    extra: Optional[float] = None
    extra_ceiling: Optional[float] = None
    n_points: int = 0
    slots: Optional[int] = None
    slots_ceiling: Optional[int] = None
    detail: Dict[str, Any] = field(default_factory=dict)

    @property
    def total_ms(self) -> float:
        return self.prefill_ms + self.price_ms


def choose_cap(*, held: int, ceiling: int, old: int, rem: int, width_for_lend: Callable[[int], int],
               line_for_width: Callable[[int], Optional[Tuple[float, float]]], pts: Sequence[Tuple[float, float, int]],
               time_factor: float = 1.0, steps: int = GRID_STEPS) -> Choice:
    """The lend cap that minimises prefill time + decode price. ``width_for_lend(L)`` = rows a lend of L bytes buys, ``line_for_width(w)`` = (a ms, b ms/row)
    of the pass line at that width, ``pts`` = the measured price points. Not measured (no points / no line) -> the ceiling, ``decided=False``."""
    ceiling, held, old, rem = int(ceiling), int(held), int(old), int(rem)
    n = len(pts)
    if rem <= 0 or ceiling <= 0:
        return Choice(ceiling, False, "no rest", n_points=n)
    if n == 0:
        return Choice(ceiling, False, "decode price not measured (no episode point yet): the ceiling, as before", n_points=n)
    lo = min(ceiling, max(held, old))
    cands = sorted({int(lo + (ceiling - lo) * j / max(1, steps)) for j in range(max(1, steps) + 1)} | {lo, ceiling})
    evals: List[Tuple[int, int, float, float, float]] = []   # (L, width, T, price, extra)
    for lend in cands:
        w = int(width_for_lend(lend))
        ln = line_for_width(w) if w > 0 else None
        if ln is None:
            return Choice(ceiling, False, f"prefill line not measured at width {w}: the ceiling, as before", n_points=n)
        a, b = ln
        chunks = -(-rem // max(1, w))
        t_ms = chunks * float(a) + float(b) * rem
        ex = extra_at(pts, lend / MIB)
        if ex is None:
            return Choice(ceiling, False, "decode price not measured: the ceiling, as before", n_points=n)
        evals.append((lend, w, t_ms, float(ex) * t_ms * float(time_factor), float(ex)))
    best = evals[0]
    for e in evals[1:]:
        if e[2] + e[3] <= best[2] + best[3]:   # ties: the larger lend (prefill first)
            best = e
    first, last = evals[0], evals[-1]
    why = (f"priced: lend {best[0] // MIB} MiB buys {best[1]} rows = {best[2]:.0f} ms prefill + {best[3]:.0f} ms decode price (extra cold {best[4]:.2f}) "
           f"= {best[2] + best[3]:.0f} ms against the ceiling {last[0] // MIB} MiB {last[1]} rows = {last[2]:.0f} + {last[3]:.0f} (extra {last[4]:.2f}) "
           f"= {last[2] + last[3]:.0f} ms; gain {first[2] - best[2]:.0f} ms over the old cap {first[0] // MIB} MiB")
    return Choice(best[0], True, why, width=best[1], width_ceiling=last[1], prefill_ms=best[2], price_ms=best[3], gain_ms=first[2] - best[2],
                  prefill_ceiling_ms=last[2], price_ceiling_ms=last[3], extra=best[4], extra_ceiling=last[4], n_points=n)
