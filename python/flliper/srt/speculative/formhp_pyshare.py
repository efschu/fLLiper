# SPDX-License-Identifier: Apache-2.0
"""FORMHP-PYSHARE (P1 of entkopplung-stand-7xb2-1109.md, section 4): the two honest instruments of "how much of the decode still waits for Python".

1. FEATURE-EFFECT ``cxxloop-python`` (metric ``python_share``, target 0, physics 0). Until 7xb2 it was fed only by rounds Python started: the
   CXXWARM warm-up rounds before READY (``_py_fe(1.0)``) and the engine-tail rounds (``_py_fe(0.0)``); the C++ RUN rounds -- 10 304 of them after
   READY on 7xb2 -- never entered, the line fell silent after READY and its last verdict (IMPL_GAP) stayed standing. Now four counters per window:

     py_live   a decode round that ran the post-verify stretch in Python and is NOT a CXXWARM boot round (a DEFECT, as before)
     py_warm   the same for a batch that carries a CXXWARM rid (formhp_cxxwarm.is_warm_rid, the rule of ``_warm_batch`` in formhp_round_run_sched):
               the recording / capturing / self-test rounds of the boot's own phases, a Python round BY DESIGN before READY -- counted apart, no DEFECT
               line, no share. NOT the scheduler's ``warm_fallbacks`` (FORMHP-CXXRUN sched: warm batches the RUN refused); that counter stays its own
     eng_tail  a round the Python path launched whose post-verify stretch ran on the C++ engine (``CxxTail`` engine round)
     run       a round consumed from a C++ RUN (formhp_round_run_sched ``SchedRun.consume``, one integer add per consumed round)

   share = py_live / (py_live + eng_tail + run). The line exists in EVERY window with an armed counter: a window without a single round prints
   ``verdict=NO_DATA`` with the reason instead of letting the previous verdict stand (the collector books a zero counter, so the window has data).

2. FEATURE-EFFECT ``card-wait-python`` (metric ms per minute, target 0): how long the card waits for the host / Python, split like
   ``/srv/flliper/gpu-arb/devtools/merge_tor.py`` splits it -- SAME sources, SAME formulas, so the window's total matches merge_tor's ``idle/min``:

     end_<why>  RUN switch by end reason   <- FORMHP-CXXRUN RUNGAP by_why: n x (idle p50 - pass p50 of that reason)
     pass       the scheduler pass at a switch <- RUNGAP pass_by_why: n x pass p50 of that reason
     decode     pauses / back-pressure / rest INSIDE the RUN <- FORMHP-HOSTIDLE (idle_ms - rungap_ms) x n (merge_tor's name ``decode``; the
                architect's "Pausen im RUN")
     pf         the prefill lead-in in the scheduler <- FORMHP-PFGAP sched_ms
   Not in the sum (as in merge_tor): the storm, the prefill windows of HOSTIDLE (pf_fenster), the Python rounds (they are the share above).

Cost. The round path gets ONE integer add per consumed RUN round (``note_run_round``). The card-wait numbers are booked where the sources already
emit their line (RUNGAP every 64 switches, HOSTIDLE every 64 rounds, PFGAP per prefill pass): a dict add on the scheduler thread, nothing new in
the round. The FE counters are folded from these plain numbers by a COLLECTOR on feature-effect's side thread (every collect_s and right before a
window closes): no new clock, no new thread, no timer. Never raises. Switch ``FLLIPER_FORMHP_PYSHARE`` (default ON).
"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Tuple

logger = logging.getLogger(__name__)

MARK = "FORMHP-PYSHARE"
PY_FE = "cxxloop-python"
CW_FE = "card-wait-python"
CW_TARGET_MS_PER_MIN = 0.0
#: the observed running figure of ``card-wait-python`` waits for this much of the window before it is a ms/min reading at all
_CW_MIN_ELAPSED_S = 5.0
PY_KEYS = ("py_live", "py_warm", "eng_tail", "run")

_S: Dict[str, Any] = {"py_live": 0, "py_warm": 0, "eng_tail": 0, "run": 0, "armed": False, "off": False, "said_on": False,
                      "folded": {}, "cw": {}, "cw_folded": {}}


def on() -> bool:
    return str(os.environ.get("FLLIPER_FORMHP_PYSHARE", "1") or "1").strip().lower() not in ("0", "false", "off", "no")


def reset_for_tests() -> None:
    _S.update(py_live=0, py_warm=0, eng_tail=0, run=0, armed=False, off=False, said_on=False, folded={}, cw={}, cw_folded={})


# ---------------------------------------------------------------------------------------------------------------------------------
# bookkeeping (plain numbers; the FE counters are folded from them off the round path)
# ---------------------------------------------------------------------------------------------------------------------------------
def note_run_round(n: int = 1) -> None:
    """One round consumed from a C++ RUN (the scheduler's consumer, once per consumed round): ONE integer add."""
    _S["run"] += n
    if not _S["armed"]:
        _arm()


def note_engine_tail_round() -> None:
    """A Python-launched round whose post-verify stretch ran on the C++ engine."""
    _S["eng_tail"] += 1
    if not _S["armed"]:
        _arm()


def note_python_round(warm: bool = False) -> None:
    """A decode round that ran the post-verify stretch in Python: ``warm`` = a CXXWARM boot round (counted apart), else live (the DEFECT)."""
    _S["py_warm" if warm else "py_live"] += 1
    if not _S["armed"]:
        _arm()


def note_card_wait(bucket: str, ms: float) -> None:
    """Card idle caused by the host/Python, booked by bucket (merge_tor's names: ``end_<why>`` / ``pass`` / ``decode`` / ``pf``)."""
    if ms <= 0.0:
        return
    cw = _S["cw"]
    cw[bucket] = cw.get(bucket, 0.0) + float(ms)
    if not _S["armed"]:
        _arm()


def rungap_buckets(idle_by_why: Dict[str, List[float]], pass_by_why: Dict[str, List[float]]) -> Dict[str, float]:
    """merge_tor's ``idle_cells`` for ONE RUNGAP window, from the same values its line prints: per end reason n x p50 of the switch's idle
    (``sorted(v)[len(v) // 2]``, the RUNGAP line's by_why) split into the pass part (n x pass p50 of that reason, capped at the idle p50) and the
    rest (``end_<why>``)."""
    out: Dict[str, float] = {}
    for why, v in idle_by_why.items():
        if not v:
            continue
        n = len(v)
        idle_p = sorted(v)[n // 2]
        pv = pass_by_why.get(why)
        p = min(float(sorted(pv)[len(pv) // 2]) if pv else 0.0, idle_p)
        out["end_" + why] = out.get("end_" + why, 0.0) + n * max(0.0, idle_p - p)
        out["pass"] = out.get("pass", 0.0) + n * p
    return out


def note_rungap(idle_by_why: Dict[str, List[float]], pass_by_why: Dict[str, List[float]]) -> None:
    """RunGap.emit (every 64 switches): the window's RUN-switch idle by end reason + pass."""
    for k, v in rungap_buckets(idle_by_why, pass_by_why).items():
        note_card_wait(k, v)


# ---------------------------------------------------------------------------------------------------------------------------------
# arming, collector, verdicts
# ---------------------------------------------------------------------------------------------------------------------------------
def _arm() -> None:
    """First booking: register both FEs and the collector (idempotent). Off (switch 0): the numbers stay plain, nothing registers."""
    if _S["armed"]:
        return
    _S["armed"] = True
    if not on():
        _S["off"] = True
        return
    try:
        from flliper.srt import feature_effect as fe

        fe.register(PY_FE, "python_share", 0.0, 0.0, cost="one integer add per consumed RUN round; counters folded off the round path",
                    physics_src="every decode round runs on the C++ engine (no Python round after READY)", verdict_fn=_py_verdict)
        fe.register(CW_FE, "card_wait_ms_per_min", CW_TARGET_MS_PER_MIN, 0.0,
                    cost="a dict add where RUNGAP / HOSTIDLE / PFGAP already emit; folded off the round path",
                    physics_src="the card needs no host decision between rounds (target 0; same sources as merge_tor idle/min)", verdict_fn=_cw_verdict)
        fe.add_collector(_fold)
        if not _S["said_on"]:
            _S["said_on"] = True
            logger.info("%s ON fe=%s,%s (share = py_live / (py_live + eng_tail + run) with the C++ RUN rounds counted; py_warm = CXXWARM boot rounds, apart, "
                        "no DEFECT; the scheduler's warm_fallbacks is its own count; %s = ms/min the card waits for the host, merge_tor's buckets "
                        "end_<why>/pass/decode/pf from the same RUNGAP / HOSTIDLE / PFGAP numbers; a window without a round prints NO_DATA; "
                        "FLLIPER_FORMHP_PYSHARE=0 = off)", MARK, PY_FE, CW_FE, CW_FE)
    except Exception:  # noqa: BLE001 -- an instrument
        _S["off"] = True


def _fold() -> None:
    """Collector (feature-effect side thread, every collect_s and right before a window closes): books the plain numbers' growth since the last
    fold into the FE counters, a zero counter so an empty window still prints (NO_DATA), and the running share / ms-per-min as the metric."""
    try:
        from flliper.srt import feature_effect as fe

        f = fe._FEATURES.get(PY_FE)
        if f is not None:
            fo = _S["folded"]
            for k in PY_KEYS:
                v = _S[k]
                d = v - fo.get(k, 0)
                if d:
                    fo[k] = v
                    fe.count(PY_FE, k, float(d))
            fe.count(PY_FE, "alive", 0.0)
            live = f.counters.get("py_live", 0.0)
            tot = live + f.counters.get("eng_tail", 0.0) + f.counters.get("run", 0.0)
            if tot > 0:
                fe.observe(PY_FE, live / tot)
        g = fe._FEATURES.get(CW_FE)
        if g is not None:
            cf = _S["cw_folded"]
            for k, v in list(_S["cw"].items()):
                d = v - cf.get(k, 0.0)
                if d:
                    cf[k] = v
                    fe.count(CW_FE, "ms:" + k, d)
            fe.count(CW_FE, "alive", 0.0)
            t0 = fe._STATE.get("t0")
            if t0 is not None:
                el = fe._clock() - t0
                total = sum(v for k, v in g.counters.items() if k.startswith("ms:"))
                if el >= _CW_MIN_ELAPSED_S and total > 0:
                    fe.observe(CW_FE, total / el * 60.0)
    except Exception:  # noqa: BLE001 -- an instrument never breaks the side thread
        pass


def py_share(live: float, eng_tail: float, run: float) -> float:
    tot = live + eng_tail + run
    return live / tot if tot > 0 else 0.0


def _py_verdict(f: Any, win_s: float) -> Tuple[str, str, str]:
    c = f.counters
    live, warm, eng, run = (int(c.get(k, 0)) for k in ("py_live", "py_warm", "eng_tail", "run"))
    tot = live + eng + run
    share = py_share(live, eng, run)
    extra = f"py_live={live} py_warm={warm} eng_tail={eng} run={run} rounds={tot} share={share:.4f}"
    if tot == 0:
        why = "no decode round in the window" + (f" (only {warm} CXXWARM boot rounds in Python, counted apart)" if warm else "")
        return "NO_DATA", why, extra
    if live == 0:
        return "OK", f"share 0.00: {run} RUN + {eng} engine-tail rounds, 0 Python rounds" + (f" ({warm} CXXWARM boot rounds apart)" if warm else ""), extra
    return "IMPL_GAP", f"{live} of {tot} decode rounds ran the stretch in Python (share {share:.4f}, target 0)", extra


def _cw_verdict(f: Any, win_s: float) -> Tuple[str, str, str]:
    from flliper.srt import feature_effect as fe

    comps = {k[3:]: float(v) for k, v in f.counters.items() if k.startswith("ms:")}
    win = max(1e-9, float(win_s))
    total = sum(comps.values())
    per_min = total / win * 60.0
    parts = ",".join(f"{k}={v / win * 60.0:.0f}" for k, v in sorted(comps.items(), key=lambda kv: -kv[1])) or "-"
    extra = (f"ms_per_min={per_min:.0f} wall_share={total / (win * 1e3):.4f} components_ms_per_min={parts} (merge_tor idle/min: end_<why> + pass from RUNGAP, "
             "decode from HOSTIDLE, pf from PFGAP sched_ms; not the storm, not pf_fenster)")
    if not comps:
        return "NO_DATA", "no RUN switch, RUN pause or prefill pass in the window", extra
    if per_min <= CW_TARGET_MS_PER_MIN:
        return "OK", f"the card waited {fe.fmt(per_min)} ms/min for the host", extra
    top = max(comps.items(), key=lambda kv: kv[1])[0]
    return "IMPL_GAP", f"the card waited {fe.fmt(per_min)} ms/min for the host/Python (target {fe.fmt(CW_TARGET_MS_PER_MIN)}); largest: {top}", extra
