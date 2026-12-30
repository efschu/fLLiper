# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-snapshot-1123 (86): the REAL state at an episode's plan and READY, written to a file -- so that planning questions are computed offline.

23.11.: four device runs (40 min each) were lost to mistakes the device was not needed for -- the V100s counted as Marlin cards in the ring's
selection ("116 record(s)"), the ring's take-over while today's path still lent, a cut proposed without its memory sum (24/12/12, 28/10/10), a test
prompt the normal path finished first. Every one of them is arithmetic over tables the server has.

``note_plan`` (formhp_pf2b_lbswap.LayerSwap._plan_now): the tier table, the 5090's slot table, the heat, and per stage card exactly what ``plan_card``
was given. ``dump`` (the READY): + the shared ring's state, the 5090's room, the card's free memory. One ``.npz`` per episode in the evidence folder
(``FLLIPER_FORMHP_PF2B_SNAPSHOT_DIR``, default ``/var/lib/htsglang/evidence``; ``FLLIPER_FORMHP_PF2B_SNAPSHOT=0`` = none). Never raises.
The reader: ``load`` -> a dict; ``replan(snap, cut)`` runs formhp_pf2b_lbpool.plan_card on the snapshot for any cut."""
from __future__ import annotations

import json
import logging
import os
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)

MARK = "FORMHP-PF2B-SNAPSHOT"
_PLAN: Dict[int, Dict[str, Any]] = {}


def on() -> bool:
    return str(os.environ.get("FLLIPER_FORMHP_PF2B_SNAPSHOT", "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def folder() -> str:
    return str(os.environ.get("FLLIPER_FORMHP_PF2B_SNAPSHOT_DIR", "/var/lib/htsglang/evidence") or "")


def note_plan(episode: int, T: Any, SL: Any, heat: Any, by_card: Mapping[int, Sequence[int]], cards: Sequence[Mapping[str, Any]], host_tier: int = 0) -> None:
    """The inputs of the episode's plan (kept until ``dump``; the last 2 episodes)."""
    if not on():
        return
    try:
        _PLAN[int(episode)] = {"T": np.array(T, copy=True), "SL": np.array(SL, copy=True), "heat": None if heat is None else np.array(heat, np.float32),
                               "by_card": {int(c): [int(l) for l in ls] for c, ls in by_card.items()}, "host_tier": int(host_tier),
                               "cards": [dict(c) for c in cards]}
        for old in sorted(_PLAN)[:-2]:
            del _PLAN[old]
    except Exception as exc:  # noqa: BLE001 -- an instrument
        logger.info("%s episode=%s plan not noted (%s: %s)", MARK, episode, type(exc).__name__, str(exc)[:100])


def dump(episode: int, ring: Any = None, extra: Optional[Mapping[str, Any]] = None) -> str:
    """Write the episode's snapshot. -> the path ("" = nothing written)."""
    if not on() or not folder():
        return ""
    try:
        t0 = time.perf_counter()
        pl = _PLAN.get(int(episode)) or {}
        meta: Dict[str, Any] = {"episode": int(episode), "unix": time.time(), "pid": os.getpid(), "by_card": pl.get("by_card", {}),
                                "host_tier": pl.get("host_tier", 0), "cards": [], "extra": dict(extra or {})}
        arrs: Dict[str, Any] = {}
        if pl:
            arrs["T"], arrs["SL"] = pl["T"], pl["SL"]
            if pl.get("heat") is not None:
                arrs["heat"] = pl["heat"]
            for c in pl["cards"]:
                card = int(c["card"])
                so = c.get("slot_of") or {}
                arrs[f"slot_of_{card}"] = np.asarray([(int(l), int(e), int(r)) for (l, e), r in so.items()], np.int32).reshape(-1, 3)
                ps = c.get("peer_src") or {}
                arrs[f"peer_src_{card}"] = np.asarray([(int(l), int(e), int(c2), int(r2)) for (l, e), (c2, r2) in ps.items()], np.int32).reshape(-1, 4)
                meta["cards"].append({k: (v if not isinstance(v, (dict,)) else {str(a): b for a, b in v.items()}) for k, v in c.items()
                                      if k not in ("slot_of", "peer_src")})
        if ring is not None:
            try:
                with ring.lock:
                    lru = [(int(l), int(e)) for (l, e) in ring.lru]
                    keep = [(int(l), int(e)) for (l, e) in (getattr(ring, "keep", ()) or ())]
                    meta["ring"] = {"n_slots": int(getattr(ring, "n_slots", 0)), "free": len(getattr(ring, "free_slots", ()) or ()),
                                    "inflight": len(ring.inflight), "stride": int(getattr(ring, "stride", 0))}
                arrs["ring_lru"] = np.asarray(lru, np.int32).reshape(-1, 2)
                arrs["ring_keep"] = np.asarray(keep, np.int32).reshape(-1, 2)
            except Exception as exc:  # noqa: BLE001
                meta["ring"] = {"unreadable": f"{type(exc).__name__}: {str(exc)[:80]}"}
        arrs["meta"] = np.asarray(json.dumps(meta, default=str))
        p = os.path.join(folder(), f"pf2b-snap-{os.getpid()}-ep{int(episode)}.npz")
        np.savez_compressed(p, **arrs)
        logger.info("%s episode=%d written: %s (%d KiB, %.0f ms; replan offline: formhp_pf2b_snapshot.replan)", MARK, int(episode), p,
                    os.path.getsize(p) >> 10, (time.perf_counter() - t0) * 1e3)
        return p
    except Exception as exc:  # noqa: BLE001 -- an instrument never ends an episode
        logger.info("%s episode=%s not written (%s: %s)", MARK, episode, type(exc).__name__, str(exc)[:120])
        return ""


def load(path: str) -> Dict[str, Any]:
    z = np.load(path, allow_pickle=False)
    snap: Dict[str, Any] = {"meta": json.loads(str(z["meta"]))}
    for k in z.files:
        if k != "meta":
            snap[k] = z[k]
    return snap


def replan(snap: Mapping[str, Any], cut: Mapping[int, Sequence[int]], *, work_mib: Optional[float] = None) -> List[Tuple[int, Any]]:
    """``plan_card`` on the snapshot for ``cut`` = {card rank: its stage layers}. -> [(card, CardPool or the refusal text)]. The dense need is scaled by
    the layer count against the snapshot's cut (the dense weights of a stage layer are about the same size each); ``work_mib`` overrides the snapshot's."""
    from flliper.srt import formhp_pf2b_lbpool as LB

    T, SL = snap["T"], snap["SL"]
    heat = snap.get("heat")
    out: List[Tuple[int, Any]] = []
    cards = {int(c["card"]): c for c in snap["meta"]["cards"]}
    for card, layers in sorted(cut.items()):
        c = cards[int(card)]
        so = {(int(l), int(e)): int(r) for l, e, r in snap[f"slot_of_{int(card)}"].tolist()}
        slots = {int(l): int(n) for l, n in c["slots"].items()}
        row_b = int(c["row_b"])
        n0 = max(1, len(c["stage_layers"]))
        dn = int(c["dense_bytes"]) * len(layers) // n0
        wm = float(c["work_mib"] if work_mib is None else work_mib)
        min_rows = int(-(-2 * dn // row_b)) + int(-(-int(wm * (1 << 20)) // row_b))
        others = [int(l) for c2, ls in cut.items() if int(c2) != int(card) for l in ls]
        psrc = {}
        tier_card = {int(x["tier"]): int(x["card"]) for x in snap["meta"]["cards"]}
        slots_of = {int(x["card"]): {(int(l), int(e)): int(r) for l, e, r in snap[f"slot_of_{int(x['card'])}"].tolist()} for x in snap["meta"]["cards"]}
        for l in layers:
            for e in np.flatnonzero(T[int(l)] != int(c["tier"])).tolist():
                c2 = tier_card.get(int(T[int(l), e]))
                r2 = slots_of[c2].get((int(l), int(e))) if c2 is not None and c2 != int(card) else None
                if r2 is not None:
                    psrc[(int(l), int(e))] = (int(c2), int(r2))
        try:
            cp = LB.plan_card(int(card), int(c["tier"]), slots, so, [int(l) for l in layers], T, SL, heat, host_tier=int(snap["meta"].get("host_tier", 0)),
                              lend_min_rows=min_rows, p2p=True, peer_src=psrc, peer_layers=others)
            out.append((int(card), cp))
        except Exception as exc:  # noqa: BLE001 -- the refusal is the answer
            out.append((int(card), f"{type(exc).__name__}: {exc}"))
    return out
