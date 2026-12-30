"""LANDED-HOLD (formb149 2927c84cc, 28.10.): the host chain a waiting request's store read just landed is the LAST
victim of the host-only spill, not the first.

METAL (boot ..._2927c84ccc_1028_143312.D.log, D TP0), rid a62ded91:
  ``PDFLIP-LOAD-DEVICE tokens=195584 ... GB/s=0.81`` (2.4 GB read L3 -> L2, 4.7 s)
  ``MATCH-CENSUS-DEEP ... prefix=214528``; the admission's ``pop_prefetch_loaded_tokens`` releases the span pin
           (``_pin_prefetched_span``) -- before the adder seats it: ``D-ADMIT-REFUSED gate=lifetime`` x19 over 41 s
  ``W3-HOST-LEAF SPILL released_pages=3056 leaves=1`` (room for ANOTHER waiting request's read): 3056 pages =
           exactly the 195584 tokens; the leaf had no reader reference left, so the group order (fewest references
           first) took it first
  ``prefix=18944`` -> admitted from 18944, 181056 tokens recomputed (the whole 62 s cache window:
           ``L3KEEP CACHE-SHARE share=47.1%``). Same shape (72835f57) and (230bf438).

THE RULE: when the admission pops a read whose span was pinned (the request may still be refused and wait), the
span's nodes are remembered with the time; ``host_only_spill`` sorts those leaves BEHIND every other candidate for
``FLLIPER_PDFLIP_LANDED_HOLD_S`` seconds (default 180: the longest lifetime-gate wait measured on formb149 was
83.6 s, rid 201ddd15 ``D-ADMIT-AFTER-REFUSALS waited_s=83.6``; 180 covers it twice). NO LOCK: a held leaf stays a
candidate, so a spill that finds nothing else still takes it (no hang) -- the L2-LOST REREAD then reads it back.
The hold ends at the request's admission (``release``), its abort, or the deadline. ``0`` = off (old order).
"""
from __future__ import annotations

import os
import time
from typing import Any, Iterable, Optional

ENV = "FLLIPER_PDFLIP_LANDED_HOLD_S"
DEFAULT_S = 180.0
#: bound on remembered rids (as ``_PREFETCH_SPAN_PINS_MAX``)
MAX_RIDS = 64
ATTR = "_pdflip_landed_hold"


def hold_s() -> float:
    raw = str(os.environ.get(ENV, "") or "").strip()
    try:
        v = float(raw) if raw else DEFAULT_S
    except ValueError:
        v = DEFAULT_S
    return max(0.0, v)


def note_landed(tree: Any, rid: Any, nodes: Iterable[Any], now: Optional[float] = None) -> int:
    """Remember the span a request's read landed (called where its pin is released before the seat)."""
    if hold_s() <= 0.0:
        return 0
    ids = frozenset(id(n) for n in nodes or () if n is not None)
    if not ids:
        return 0
    d = getattr(tree, ATTR, None)
    if d is None:
        d = {}
        try:
            setattr(tree, ATTR, d)
        except Exception:  # noqa: BLE001 - a hold never breaks the admission
            return 0
    d.pop(str(rid), None)
    d[str(rid)] = (time.monotonic() if now is None else float(now), ids)
    while len(d) > MAX_RIDS:
        d.pop(next(iter(d)))
    return len(ids)


def release(tree: Any, rid: Any) -> None:
    d = getattr(tree, ATTR, None)
    if d:
        d.pop(str(rid), None)


def held_ids(tree: Any, now: Optional[float] = None) -> frozenset:
    """Node ids held now; expired entries are dropped."""
    d = getattr(tree, ATTR, None)
    if not d:
        return frozenset()
    limit = hold_s()
    if limit <= 0.0:
        return frozenset()
    t = time.monotonic() if now is None else float(now)
    out = set()
    for rid in list(d):
        t0, ids = d[rid]
        if t - t0 > limit:
            d.pop(rid, None)
            continue
        out |= ids
    return frozenset(out)
