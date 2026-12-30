# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2brun-b5-3-1113 (decision PH2B5): the plan memo that spares the gate worker the exact plan
of an episode whose verdict the boot already measured.

Measured (OM1B5 log ..._1113_180530, report): the gate worker (``formhp-pf2b-gate``, ``formhp_pf2b_gate._plan_into`` -> ``formhp_pf2b_stages.plan``) burns 1.3-3.3 s
of Python CPU per long-rest episode (15 episodes, plan_ms mean 1588, max 3335, ALL verdict=pf2a; hf5: 144 episodes, 90-97 % pf2a) and holds the GIL against the prefill collect
(``FORMHP-PFPY round=4910 top=coll_other:465.5 ... thr=formhp-pf2b-gate_0:717.1``; collect ~ 0.22-0.36 x gate CPU ms, R2 0.94-0.97).

Option chosen: (a), a cheap pre-filter that needs NO plan -- built from the boot's OWN priced plans (the planner stays the only price, nothing new is modelled):
every exact plan is booked as a point ``(tokens, prefix0, gain, pf2a_ms, by_gain)`` under the SIGNATURE of the inputs that decide the verdict (the cards' rates and which V100 are
measured / excluded / QSA-capable, the request count, the QSA flag; the volatile free MiB figures are not in it). A new episode of the same signature is answered from the memo
-- verdict pf2a, no plan -- only when it is BRACKETED by two booked pf2a plans of that signature:
  * the nearest booked point below and the nearest above its token count are both pf2a *by gain* (reason ``gain ... below ...``, never a rules / vram refusal) with
    ``gain <= MIN_GAIN - MARGIN`` (5 points clear of the line),
  * the two points are at most ``MAX_RATIO`` (2.0) apart in tokens and their ``prefix0`` within ``PREFIX_TOL`` (8192) of this episode's,
  * a booked plan with verdict ``stages`` (a point on the line's other side) between them breaks the bracket by construction: it IS the nearest point.
Every ``SPOT_EVERY``-th bracketed episode is planned anyway (spot check: a verdict that moved is booked and the bracket is gone), so the memo can never stay wrong for long.
Cold start / a signature never seen / a gain near the line: the exact plan runs as before. Forced PF2b test episodes are not touched (they do not read this memo).

Why not (b) a process: the plan reads module state (``_CTX``, qsa capability, exclusion set, live rates) that a worker process would have to mirror at every event, and a second
process is a new failure surface for a gain the memo gets without it. Why not (c) a table per form: the form's signature moves with the live owner shares and the household's offers,
so a table is stale the moment it is built; the memo is exactly that table, filled lazily by the boot's own episodes and keyed by what moves.

Event driven, no thread, no clock. Switch ``FLLIPER_FORMHP_PF2B_PREFILTER`` (default ON; 0 = every episode plans, as before). FEATURE-EFFECT ``pf2b-prefilter`` counts planned / skipped /
spot and the plan ms saved per window."""

from __future__ import annotations

import logging
import os
import threading
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

MARK = "FORMHP-PF2B-PREFILTER"
ENV = "FLLIPER_FORMHP_PF2B_PREFILTER"
NAME = "pf2b-prefilter"
#: both bracket points must be at least this far BELOW the planner's MIN_GAIN (in gain points, 0.05 = 5 percentage points)
MARGIN = 0.05
#: the bracket's upper / lower token ratio
MAX_RATIO = 2.0
#: |prefix0 of the point - prefix0 of the episode| must stay within this (the cached prefix prices the KV_IN, so it moves the gain)
PREFIX_TOL = 8192
#: every n-th bracketed episode is planned anyway
SPOT_EVERY = 8
#: points kept per signature / signatures kept
MAX_POINTS = 64
MAX_SIGS = 8

_LOCK = threading.Lock()
_ST: Dict[str, Any] = {}


def _fresh() -> Dict[str, Any]:
    return {"sigs": {}, "order": [], "hits": 0, "skipped": 0, "planned": 0, "spot": 0, "saved_ms": 0.0, "plan_ms": {}, "on_said": False}


_ST.update(_fresh())


def reset_for_tests() -> None:
    with _LOCK:
        _ST.clear()
        _ST.update(_fresh())


def enabled() -> bool:
    return str(os.environ.get(ENV, "1")).strip().lower() not in ("0", "false", "no", "off")


def signature(rs: Any, S: Any, *, v100_qsa: Any, requests: int) -> Tuple[Any, ...]:
    """The inputs that decide the verdict, coarse: per card its rates (owner share in 5 % buckets, link, dense path, QSA rate), whether a V100 is measured, the excluded set, the QSA-capable
    set, the QSA flag and the request count. Free MiB figures are NOT in it (they move every event and never change a stage plan's verdict: room is no plan refusal)."""
    def bucket(v: float) -> int:
        if v <= 0.0:
            return 0
        import math

        return int(round(math.log(v) / math.log(1.05)))

    cards = []
    for c in sorted(rs):
        r = rs[c]
        cards.append((c, bucket(float(r.moe_ms_per_row)), round(float(r.link_gbps), 1), bool(r.dense_ok), str(r.qsa_rate), str(r.owner_src),
                      (float(r.free_mib) > 0.0) if c in S.V100_CARDS else True))
    unm = tuple(sorted(getattr(rs, "unmeasured", ()) or ()))
    ex = tuple(sorted(dict(S.pf2b_excluded()).keys()))
    cap = tuple(sorted(getattr(S, "QSA_CAPABLE", None) or ()))
    try:   # formhp-pf2b-pf5b-1113: the measured-gain calibration moves the verdict -- a bracket of another factor is another signature
        from flliper.srt import formhp_pf2b_calib as _cal

        cb = int(_cal.bucket())
    except Exception:  # noqa: BLE001
        cb = 0
    return (tuple(cards), unm, ex, cap, None if v100_qsa is None else bool(v100_qsa), int(requests), cb)


def note_plan(sig: Tuple[Any, ...], tokens: int, prefix0: int, p: Any, plan_ms: float) -> None:
    """Book an exact plan of this signature. Only the points the memo can use are kept as ``by_gain`` (pf2a because the gain is below the line); a ``stages`` plan or a rules / vram
    refusal is kept as a point that is NOT usable, so it stands in a bracket's way. Never raises."""
    if not enabled():
        return
    try:
        verdict = str(getattr(p, "verdict", ""))
        reason = str(getattr(p, "reason", "") or "")
        by_gain = verdict == "pf2a" and reason.startswith("gain ")
        gain = float(p.gain) if by_gain else 0.0
        pf2a_ms = float(getattr(p, "pf2a_ms", 0.0) or 0.0)
        with _LOCK:
            pts = _ST["sigs"].get(sig)
            if pts is None:
                if len(_ST["order"]) >= MAX_SIGS:
                    old = _ST["order"].pop(0)
                    _ST["sigs"].pop(old, None)
                    _ST["plan_ms"].pop(old, None)
                pts = _ST["sigs"][sig] = []
                _ST["order"].append(sig)
            pts.append((int(tokens), int(prefix0), gain, pf2a_ms, bool(by_gain)))
            if len(pts) > MAX_POINTS:
                del pts[0]
            _ST["planned"] += 1
            lst = _ST["plan_ms"].setdefault(sig, [])
            lst.append(float(plan_ms))
            if len(lst) > 16:
                del lst[0]
        _fx_count("planned")
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def _bracket(pts: List[Tuple[int, int, float, float, bool]], tokens: int, prefix0: int) -> Optional[Tuple[Tuple[Any, ...], Tuple[Any, ...]]]:
    lo = [q for q in pts if q[0] <= tokens]
    hi = [q for q in pts if q[0] >= tokens]
    if not lo or not hi:
        return None
    a = max(lo, key=lambda q: q[0])
    b = min(hi, key=lambda q: q[0])
    return a, b


def decide(sig: Tuple[Any, ...], tokens: int, prefix0: int, min_gain: float) -> Optional[Dict[str, Any]]:
    """None = plan exactly. A dict = skip the plan: ``{"gain", "pf2a_ms", "below", "above", "saved_ms"}`` (the interpolated figures for the stub plan and the line). Never raises."""
    if not enabled():
        return None
    try:
        with _LOCK:
            pts = list(_ST["sigs"].get(sig) or ())
            ms = list(_ST["plan_ms"].get(sig) or ())
        br = _bracket(pts, int(tokens), int(prefix0))
        if br is None:
            return None
        a, b = br
        for q in (a, b):
            if not q[4] or q[2] > float(min_gain) - MARGIN or abs(int(q[1]) - int(prefix0)) > PREFIX_TOL:
                return None
        if a[0] <= 0 or b[0] > a[0] * MAX_RATIO:
            return None
        with _LOCK:
            _ST["hits"] += 1
            if _ST["hits"] % SPOT_EVERY == 0:
                _ST["spot"] += 1
                spot = True
            else:
                spot = False
        if spot:
            _fx_count("spot")
            return None
        t = (int(tokens) - a[0]) / float(b[0] - a[0]) if b[0] > a[0] else 0.0
        gain = a[2] + (b[2] - a[2]) * t
        pf2a_ms = a[3] + (b[3] - a[3]) * t
        saved = (sum(ms) / len(ms)) if ms else 0.0
        with _LOCK:
            _ST["skipped"] += 1
            _ST["saved_ms"] += saved
        _fx_count("skipped")
        _fx_saved(saved)
        return {"gain": gain, "pf2a_ms": pf2a_ms, "below": (a[0], round(a[2], 3)), "above": (b[0], round(b[2], 3)), "saved_ms": saved}
    except Exception:  # noqa: BLE001 -- no verdict from the memo: the exact plan runs
        return None


def stub_plan(S: Any, d: Dict[str, Any], tokens: int, prefix0: int, rs: Any) -> Any:
    """The pf2a plan object the rest of ``_plan_into`` reads (verdict / reason / tokens / pf2a_ms, empty stages) -- the same shape the planner returns for a refusal, so nothing downstream
    needs a second branch."""
    reason = (f"prefilter: bracketed by plans of this boot at {d['below'][0]} tokens (gain {100 * d['below'][1]:+.1f} %) and {d['above'][0]} tokens (gain {100 * d['above'][1]:+.1f} %), "
              f"interpolated gain {100 * d['gain']:+.1f} % below the line -- no plan made")
    return S.StagePlan("pf2a", reason, 0, 0, [], 0.0, float(d["pf2a_ms"]), float(d["pf2a_ms"]), int(tokens), int(prefix0), "-", {}, {}, {}, False, "-",
                       owner_src={c: rs[c].owner_src for c in rs})


def line(d: Dict[str, Any], tokens: int) -> str:
    with _LOCK:
        sk, pl, sp, sv = _ST["skipped"], _ST["planned"], _ST["spot"], _ST["saved_ms"]
    return (f"{MARK} episode of {tokens} tokens: NO plan made (bracket {d['below'][0]}/{d['below'][1]:+.3f} .. {d['above'][0]}/{d['above'][1]:+.3f}, interpolated gain {d['gain']:+.3f}); "
            f"~{d['saved_ms']:.0f} ms of gate-thread CPU saved [boot: skipped {sk} planned {pl} spot {sp} saved ~{sv:.0f} ms]")


def stats() -> Dict[str, Any]:
    with _LOCK:
        return {"skipped": _ST["skipped"], "planned": _ST["planned"], "spot": _ST["spot"], "saved_ms": _ST["saved_ms"], "sigs": len(_ST["sigs"])}


# -- FEATURE-EFFECT -----------------------------------------------------------------------------------------------------------------------------------------------
def _fe() -> Any:
    from flliper.srt import feature_effect as fe

    def verdict(f: Any, win_s: float) -> Tuple[str, str, str]:
        c = f.counters
        sk, pl, sp = int(c.get("skipped", 0)), int(c.get("planned", 0)), int(c.get("spot", 0))
        saved = sum(f.samples.get("saved_ms", []))
        extra = f"win_planned={pl} win_skipped={sk} win_spot={sp} win_saved_ms={saved:.0f}"
        if sk + pl == 0:
            return "idle", "no episode planned or skipped in this window", extra
        return ("good" if sk > 0 else "unknown"), f"{sk} of {sk + pl} episodes answered from the memo (~{saved:.0f} ms gate CPU saved)", extra

    fe.register(NAME, "plans_skipped_share", 0.0, None, cost="a_spot_check_plan_every_8th_hit", lower_is_better=False, physics_src="boot memo of exact plans", verdict_fn=verdict)
    return fe


def _fx_count(key: str) -> None:
    try:
        fe = _fe()
        fe.count(NAME, key)
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def _fx_saved(ms: float) -> None:
    try:
        fe = _fe()
        fe.observe(NAME, float(ms), key="saved_ms")
    except Exception:  # noqa: BLE001 -- an instrument
        pass
