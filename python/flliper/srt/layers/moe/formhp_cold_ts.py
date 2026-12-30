# SPDX-License-Identifier: Apache-2.0
"""formhp-cold-ts-1110 (swap T0.1: the decision about shadow copies of experts on the 3080s): the COLDEST experts per (layer, 3080 tier) once per MINUTE as a jsonl
line, with the overlap against the minute before and ten minutes before, plus the DISTINCT refused (layer, expert) pairs of the ending minute (all reasons, and only
why=no_spare).

Two readings per minute, ONE line (never in the round path -- the hook sits in ``formhp_tier_inv.count_plan`` on the PLAN THREAD, exactly one numpy round per minute;
every plan inside the same minute returns immediately):

* ``cold``: for each 3080 tier (``expert_heat_migration.TIER_PEER1`` / ``TIER_PEER2``) and each layer the ``FLLIPER_FORMHP_COLD_TS_K`` experts with the smallest
  usage (ascending; ties by ascending expert id; a layer with fewer than K experts on the tier: all of them). These are the experts a shadow copy would have to
  keep warm first. Experts of a STATIC tier (``STATIC_CLASS``) take no part.
* ``ov1`` / ``ov10``: the share of THIS minute's ``(tier, layer, expert)`` triples that the same set of one (resp. ten) minutes EARLIER contained -- the stability
  of the cold set, ``|a and b| / |a|``. ``null`` when that minute holds no snapshot or this minute's set is empty; the history keeps roughly the last eleven
  minutes.
* ``ref_prev``: the refusal book of the ENDING minute -- ``distinct`` different ``(layer, expert)`` pairs the admission refused, ``distinct_no_spare`` among them
  the ones whose reason was ``no_spare``, ``n`` every refusal call. The booking happens at the take loop's refusal sites (``formhp_swap_cascade``, next to the
  tier-inv refusals).

The line goes to ``FLLIPER_FORMHP_COLD_TS_PATH`` ("" = ``<evidence dir>/formhp-cold-ts.jsonl``; evidence dir = ``$FLLIPER_PDFLIP_EVIDENCE_DIR``, else
``/var/lib/htsglang/evidence`` when it exists, else the temp dir -- the same rule as ``formhp_swap_cascade.default_heat_dump_path``, rebuilt here to keep the
import acyclic). Default ON (``FLLIPER_FORMHP_COLD_TS=0`` = off, bisect only). An instrument: never raises into the plan.

Fremdprojekte: nothing to take, rides on formhp_tier_inv / feature_effect machinery (numpy sorts for the coldest K; the jsonl is one self-describing line per
minute -- EPLB / vLLM / SGLang have no per-minute cold-set history to take).
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from flliper.srt.layers.moe.expert_heat_migration import STATIC_CLASS, TIER_PEER1, TIER_PEER2

logger = logging.getLogger(__name__)

#: the two tiers whose experts this instrument watches (the two 3080s)
PEER_TIERS = (TIER_PEER1, TIER_PEER2)
#: the (layer, expert) -> int key of the refusal sets (layer ids and expert ids stay far below 65536)
_KEY_STRIDE = 65536
#: how many past minutes the history keeps for ``ov1`` / ``ov10``
_HIST_MINUTES = 11


def enabled() -> bool:
    """``FLLIPER_FORMHP_COLD_TS`` (default ON; ``0/false/off/no`` = off, bisect only). When the variable IS SET, the documented OFF words are checked
    against the raw value -- the Form B ``EnvBool`` (environ.py) does not parse ``"off"``, so an explicitly set switch answers the same through both
    paths (the rule of ``formhp_shadow.enabled``); an UNSET variable still answers through the env layer, so its profile default keeps working."""
    raw = str(os.environ.get("FLLIPER_FORMHP_COLD_TS", "") or "").strip().lower()
    if raw:
        return raw not in ("0", "false", "off", "no")
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_COLD_TS.get())
    except Exception:  # noqa: BLE001
        return True


def _env_str(name: str) -> str:
    try:
        from flliper.srt.environ import envs

        return str(getattr(envs, name).get() or "")
    except Exception:  # noqa: BLE001
        return str(os.environ.get(name, "") or "")


def cold_k() -> int:
    """``FLLIPER_FORMHP_COLD_TS_K``: the coldest K per layer and 3080 tier (default 64)."""
    raw = _env_str("FLLIPER_FORMHP_COLD_TS_K")
    try:
        k = int(raw) if raw else 64
    except ValueError:
        k = 64
    return max(1, k)


def default_cold_ts_path() -> str:
    """``FLLIPER_FORMHP_COLD_TS_PATH``, else ``<evidence dir>/formhp-cold-ts.jsonl`` -- the evidence-dir rule of
    ``formhp_swap_cascade.default_heat_dump_path`` rebuilt here (importing it would cycle formhp_swap_cascade <- this module)."""
    p = _env_str("FLLIPER_FORMHP_COLD_TS_PATH").strip()
    if p:
        return p
    d = os.environ.get("FLLIPER_PDFLIP_EVIDENCE_DIR", "").strip()
    if not d:
        d = "/var/lib/htsglang/evidence" if os.path.isdir("/var/lib/htsglang/evidence") else tempfile.gettempdir()
    return os.path.join(d, "formhp-cold-ts.jsonl")


def coldest(usage: np.ndarray, tier_of: np.ndarray, tier_class: Sequence[int], k: int) -> Dict[int, Dict[int, List[int]]]:
    """For every 3080 tier and every layer the ``k`` experts with the SMALLEST usage (ascending, ties by ascending expert id; fewer than ``k`` experts of the tier
    in a layer: all of them). ``usage`` / ``tier_of`` are ``[L, E]`` like in :func:`formhp_tier_inv.inversions_by_boundary`; ``tier_class`` drops a layer's
    experts that sit on a STATIC tier (they take no part in planning). One numpy pass per (tier, layer) row slice, no Python loop over experts; layers and the
    two tiers are small loops and stay loops."""
    u = np.asarray(usage, dtype=np.float64)
    if u.ndim != 2:
        raise ValueError(f"usage must be [L, E], got shape {u.shape}")
    t = np.asarray(tier_of).astype(np.int64).reshape(u.shape)
    tc = tuple(int(c) for c in tier_class)
    lut = np.full(max(1, len(tc)), STATIC_CLASS, np.int64)
    for i, c in enumerate(tc):
        lut[i] = c
    cls = lut[np.minimum(t, lut.size - 1)]
    kk = max(1, int(k))
    out: Dict[int, Dict[int, List[int]]] = {}
    for tier in PEER_TIERS:
        sel = (t == tier) & (cls != STATIC_CLASS)
        per_layer: Dict[int, List[int]] = {}
        for l in range(u.shape[0]):
            idx = np.flatnonzero(sel[l])
            if idx.size == 0:
                per_layer[l] = []
                continue
            # primary: usage ascending; tie-break: expert id ascending (lexsort: last key is primary)
            order = np.lexsort((idx, u[l, idx]))
            per_layer[l] = [int(e) for e in idx[order[:kk]]]
        out[int(tier)] = per_layer
    return out


def _flat(cold: Dict[int, Dict[int, List[int]]]) -> set:
    return {(tier, layer, e) for tier, layers in cold.items() for layer, experts in layers.items() for e in experts}


def overlap(a: Optional[Dict[int, Dict[int, List[int]]]], b: Optional[Dict[int, Dict[int, List[int]]]]) -> Optional[float]:
    """The share of ``a``'s ``(tier, layer, expert)`` triples that ``b`` contains as well, ``|a and b| / |a|``; None when ``b`` is None or ``a`` is empty."""
    if b is None:
        return None
    sa = _flat(a or {})
    if not sa:
        return None
    sb = _flat(b)
    return len(sa & sb) / len(sa)


class ColdTS:
    """The book of one executor (plan thread only): the minute that wrote the last line, the cold snapshots of the last ~11 minutes and the refusal sets of the
    running minute. Plain sets and ints; the sets are SWAPPED (not cleared) when the minute ends, so a concurrent reader never sees a half-cleared set."""

    __slots__ = ("minute", "hist", "ref_all", "ref_ns", "ref_n", "path")

    def __init__(self) -> None:
        self.minute: Optional[int] = None
        self.hist: Dict[int, Dict[int, Dict[int, List[int]]]] = {}
        self.ref_all: set = set()
        self.ref_ns: set = set()
        self.ref_n: int = 0
        self.path: str = default_cold_ts_path()


def book_of(ex: Any) -> ColdTS:
    """The executor's cold-ts book (created on first use; the same ``__dict__`` slot pattern as :func:`formhp_tier_inv.book_of`)."""
    d = getattr(ex, "__dict__", None)
    b = d.get("_cold_ts") if d is not None else None
    if b is None:
        b = ColdTS()
        if d is not None:
            d["_cold_ts"] = b
    return b


def book(ex: Any, layer: int, expert: int, why: Optional[str]) -> None:
    """One refusal at the take loop: the ``(layer, expert)`` pair into the running minute's sets (every call counts into ``ref_n``; ``why == "no_spare"`` also
    into the no-spare set). No lock: ``set.add`` is atomic under the GIL. Never raises."""
    try:
        b = book_of(ex)
        key = int(layer) * _KEY_STRIDE + int(expert)
        b.ref_all.add(key)
        if why == "no_spare":
            b.ref_ns.add(key)
        b.ref_n += 1
    except Exception as exc:  # noqa: BLE001 -- an instrument
        logger.debug("FORMHP-COLD-TS refusal booking failed: %s", exc)


_SAID = {"on": False}


def say_on() -> None:
    """The ON line, once per process."""
    if _SAID["on"]:
        return
    _SAID["on"] = True
    logger.info("FORMHP-COLD-TS on: once per minute the coldest K experts per (layer, 3080 tier %s) from the plan's own heat snapshot into one jsonl line "
                "(ov1 / ov10 = overlap against minute m-1 / m-10) plus the distinct refusals of the ending minute (distinct, distinct_no_spare, n); "
                "FLLIPER_FORMHP_COLD_TS / _K / _PATH", "|".join(str(t) for t in PEER_TIERS))


def observe_plan(ex: Any, usage: np.ndarray, tier_of: np.ndarray, tier_class: Sequence[int], now: Optional[float] = None) -> None:
    """The plan thread's hook (behind :func:`formhp_tier_inv.count_plan`): on the FIRST plan of a new minute, write the minute's cold-set line; every further
    plan inside the same minute returns immediately. Never raises into the plan."""
    if not enabled():
        return
    say_on()
    try:
        b = book_of(ex)
        t = time.time() if now is None else float(now)
        minute = int(t // 60)
        if minute == b.minute:
            return
        k = cold_k()
        snap = coldest(usage, tier_of, tier_class, k)
        ov1 = overlap(snap, b.hist.get(minute - 1))
        ov10 = overlap(snap, b.hist.get(minute - 10))
        prev_minute = None if b.minute is None else minute - 1
        ref_all, ref_ns, ref_n = b.ref_all, b.ref_ns, b.ref_n  # the ENDING minute's refusal sets ...
        b.ref_all, b.ref_ns, b.ref_n = set(), set(), 0         # ... replaced by fresh ones (swap, not clear)
        line = {"t": float(t), "minute": minute, "k": k, "cold": snap, "ov1": ov1, "ov10": ov10,
                "ref_prev": {"minute": prev_minute, "distinct": len(ref_all), "distinct_no_spare": len(ref_ns), "n": int(ref_n)}}
        try:
            os.makedirs(os.path.dirname(b.path) or ".", exist_ok=True)
            with open(b.path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(line, separators=(",", ":")) + "\n")
        except Exception as exc:  # noqa: BLE001 -- the reading survives a dead evidence dir
            logger.debug("FORMHP-COLD-TS write to %s failed: %s", b.path, exc)
        cold_n = sum(len(v) for layers in snap.values() for v in layers.values())
        fmt = lambda x: "-" if x is None else f"{x:.3f}"  # noqa: E731
        logger.info("FORMHP-COLD-TS minute=%d k=%d ov1=%s ov10=%s cold_n=%d distinct=%d distinct_no_spare=%d refused=%d path=%s",
                    minute, k, fmt(ov1), fmt(ov10), cold_n, len(ref_all), len(ref_ns), int(ref_n), b.path)
        b.hist[minute] = snap
        for m in [m for m in b.hist if m < minute - _HIST_MINUTES]:
            del b.hist[m]
        b.minute = minute
    except Exception as exc:  # noqa: BLE001 -- an instrument
        logger.debug("FORMHP-COLD-TS plan count failed: %s", exc)
