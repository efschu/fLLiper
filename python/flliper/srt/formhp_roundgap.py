# SPDX-License-Identifier: Apache-2.0
"""formhp-roundside-1105 (FORMHP-ROUNDGAP): the host time between taking round N's result and launching round N+1, as its own item.

 In ``event_loop_overlap`` the decode round's critical edge on the host is: ``pop_and_process`` (result N-1 taken over) ->
recv / lane / WAR / ``get_next_batch_to_run`` (+ the Form B round tick and its hooks) / ``round_boundary`` (FORMHP-ROUND-SIDE) ->
``run_batch`` (launch). Everything between the two marks is bookkeeping the round waits for.

Per ``EVERY`` (64) decode gaps one line
  FORMHP-ROUNDGAP n=64 gap_ms=<med>/<max> spans=<name>:<med>/<max>,... other_ms=<med>/<max>
(spans = the remaining hooks, each timed where it runs; ``other`` = gap minus the named spans), and the FEATURE-EFFECT feature
``round-gap`` (metric gap_ms, target 0.5, physics 0: launching needs no host work beyond the hand-over; verdict DEFECT when the window's
p90 is above the target). One ``FORMHP-ROUNDGAP ON`` line at the first gap.

Cost: two ``perf_counter`` reads per mark, a list append; the line once per 64 gaps. Switch ``FLLIPER_FORMHP_ROUNDGAP`` (default on; 0 =
no marks, no lines). Never raises into the loop.
"""

from __future__ import annotations

import logging
import os
import time
from typing import Dict, List, Optional

from flliper.srt import formhp_pfgap as _pfgap

logger = logging.getLogger(__name__)

__all__ = ["ENV", "MARK", "on", "result_done", "span", "pass_open", "pass_take", "launch", "run_gap", "reset_for_tests", "FE_NAME", "TARGET_MS"]

ENV = "FLLIPER_FORMHP_ROUNDGAP"
MARK = "FORMHP-ROUNDGAP"
FE_NAME = "round-gap"
TARGET_MS = 0.5
EVERY = 64

_on: Optional[bool] = None
_S: Dict = {"t_res": None, "res_decode": False, "spans": {}, "gaps": [], "span_hist": {}, "other": [], "said": False, "lines": 0,
           "res": {}, "res_open": False, "adm_t": None, "res_hist": {}, "run_gaps": [], "run_lines": 0, "run_said": False}


def on() -> bool:
    global _on
    if _on is None:
        _on = str(os.environ.get(ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")
    return _on


def _is_decode(batch) -> bool:
    try:
        return batch is not None and bool(batch.forward_mode.is_decode())
    except Exception:  # noqa: BLE001
        return False


def result_done(batch=None) -> None:
    """``pop_and_process`` returned: round N's result is taken over. Opens the gap."""
    if not on():
        return
    _S["t_res"] = time.perf_counter()
    _S["res_decode"] = _is_decode(batch)
    _S["spans"] = {}
    if _S.get("res_open"):
        _S["res_open"] = False
        for k, v in _S.get("res", {}).items():
            _S["res_hist"].setdefault(k, []).append(v)


def pass_open() -> None:
    """§75 (run-laenge-roundgap-1106: pass_ms ~18 ms per RUN switch, a single number): a RUN just ended -- the spans of the scheduler pass up to the next RUN's offer collect
    from here (the same ``span`` / ``span_next`` marks the Python round's gap uses); :func:`pass_take` hands them to FORMHP-CXXRUN RUNGAP. Opens a gap that is no decode
    gap (``launch`` does not count it)."""
    if not on():
        return
    _S["t_res"] = time.perf_counter()
    _S["res_decode"] = False
    _S["spans"] = {}


def pass_take() -> Dict[str, float]:
    """§75: the spans (ms per name) collected since :func:`pass_open`; closes the collection ({} = none open / switch off)."""
    if not on() or _S["t_res"] is None or _S["res_decode"]:
        return {}
    out = dict(_S["spans"])
    _S["t_res"] = None
    _S["spans"] = {}
    return out


def span(name: str, t0: float) -> None:
    """A named hook inside the open gap took ``now - t0``. (A prompt's pass names it too, with the gap closed: ``formhp_pfgap``.)"""
    d = (time.perf_counter() - float(t0)) * 1e3
    _pfgap.part(name, d)
    if not on() or _S["t_res"] is None:
        return
    sp = _S["spans"]
    sp[name] = sp.get(name, 0.0) + d


def span_next(name: str, t0: float) -> float:
    """formhp-roundgap-a3-1105: :func:`span` for consecutive sub-spans -- books ``now - t0`` under ``name`` and returns ``now`` (one clock
    read per mark; the next sub-span starts where this one ended). With the gap closed / switch off: only the clock read."""
    now = time.perf_counter()
    _pfgap.part(name, (now - float(t0)) * 1e3)
    if _on is not False and _S["t_res"] is not None:
        sp = _S["spans"]
        sp[name] = sp.get(name, 0.0) + (now - float(t0)) * 1e3
    return now


def admit_begin() -> None:
    """§79 (RUNGAP 230ef: s_admit 11-22 ms p50, p90 to 125 ms of a 19-31 ms pass; the pass admitted nobody in 62 of 64 RUN switches): the
    admission's own clock starts -- :func:`admit_mark` books the time since the previous mark under ``s_admit_<name>`` (nested in ``s_admit``,
    which is what RUNGAP's ``pass_split`` prints; ``s_admit_rest`` = ``s_admit`` less the marks, the tail after the last mark and the gates
    before the first). No-op with the gap closed / the switch off."""
    if _on is False or _S["t_res"] is None:
        _S["adm_t"] = None
        return
    _S["adm_t"] = time.perf_counter()


def admit_mark(name: str) -> None:
    """§79: the admission segment since the previous mark (or :func:`admit_begin`) took ``now - last`` -> ``s_admit_<name>``. One clock read;
    only the clock when no pass collection is open."""
    t = _S.get("adm_t")
    if t is None:
        return
    now = time.perf_counter()
    if _S["t_res"] is not None:
        sp = _S["spans"]
        k = "s_admit_" + name
        sp[k] = sp.get(k, 0.0) + (now - t) * 1e3
    _S["adm_t"] = now


def result_begin(batch=None) -> None:
    """formhp-roundgap-a3-1105: ``pop_and_process`` starts -- the result's own sub-spans (``res_span``) collect from here (DSTEP ``s_rest``'s
    result part: copy_done wait = the device, the rest = host)."""
    if not on():
        return
    _S["res"] = {}
    _S["res_open"] = _is_decode(batch)


def res_span(name: str, t0: float) -> float:
    """A named part of the decode result processing (``r_wait`` = copy_done.synchronize, the device; ``r_tokens`` / ``r_stream`` /
    ``r_post`` host). Returns now."""
    now = time.perf_counter()
    if _on is not False and _S.get("res_open"):
        r = _S["res"]
        r[name] = r.get(name, 0.0) + (now - float(t0)) * 1e3
    return now


def _verdict(f, win_s):
    m = f.samples.get("metric", [])
    if not m:
        return "OK", "no decode gap in the window", ""
    s = sorted(m)
    p90 = s[min(len(s) - 1, int(0.9 * len(s)))]
    if p90 <= TARGET_MS:
        return "OK", f"p90 {p90:.3f} ms <= {TARGET_MS} ms", ""
    return "DEFECT", f"p90 {p90:.3f} ms > {TARGET_MS} ms: bookkeeping in the round path", ""


def _fe():
    try:
        from flliper.srt import feature_effect as fe

        fe.register(FE_NAME, "gap_ms", TARGET_MS, 0.0, cost="two clock reads per mark",
                    physics_src="launching the next round needs no host work beyond the hand-over", verdict_fn=_verdict)
        return fe
    except Exception:  # noqa: BLE001
        return None


def launch(batch=None) -> Optional[float]:
    """``run_batch`` is about to launch: closes the gap of a decode -> decode pair. Returns the gap in ms (None = not counted)."""
    if not on():
        return None
    t_res = _S["t_res"]
    _S["t_res"] = None
    if t_res is None or not _S["res_decode"] or not _is_decode(batch):
        return None
    try:
        gap = (time.perf_counter() - t_res) * 1e3
        if not _S["said"]:
            _S["said"] = True
            logger.info("%s ON: the host time from round N's result to round N+1's launch, its own item (Soll <= %.1f ms; one line per %d "
                        "decode gaps, FEATURE-EFFECT %s)", MARK, TARGET_MS, EVERY, FE_NAME)
        _S["gaps"].append(gap)
        named = 0.0
        for k, v in _S["spans"].items():
            _S["span_hist"].setdefault(k, []).append(v)
            named += v
        _S["other"].append(max(0.0, gap - named))
        fe = _fe()
        if fe is not None:
            fe.observe(FE_NAME, gap)
        if len(_S["gaps"]) >= EVERY:
            _line()
        return gap
    except Exception:  # noqa: BLE001 -- an instrument never breaks the loop
        return None


def run_gap(gap_ms: float) -> None:
    """cxx-dauerschleife-1105 S2b (4): under a RUN of the C++ round engine no Python launches a round -- the gap between two rounds is the
    ENGINE's (its trace: issue time outside its waits + the time between the previous round's issue end and this round's start). Same
    target, same FEATURE-EFFECT, own line tagged ``run`` (one per ``EVERY`` RUN rounds)."""
    if not on():
        return
    try:
        g = float(gap_ms)
        if not _S["run_said"]:
            _S["run_said"] = True
            logger.info("%s ON tag=run: under a RUN the gap is the C++ engine's between two rounds (trace), Soll <= %.1f ms", MARK, TARGET_MS)
        _S["run_gaps"].append(g)
        fe = _fe()
        if fe is not None:
            fe.observe(FE_NAME, g)
            fe.observe(FE_NAME, g, "run_gap_ms")
        if len(_S["run_gaps"]) >= EVERY:
            logger.info("%s tag=run n=%d gap_ms=%s target_ms=%s (engine trace: issue outside waits + inter-round)", MARK, len(_S["run_gaps"]),
                        _mm(_S["run_gaps"]), TARGET_MS)
            _S["run_gaps"] = []
            _S["run_lines"] += 1
    except Exception:  # noqa: BLE001 -- an instrument never breaks its caller
        pass


def _mm(v: List[float]) -> str:
    s = sorted(v)
    return f"{s[len(s) // 2]:.3f}/{s[-1]:.3f}" if s else "-"


def _line() -> str:
    g = _S["gaps"]
    n = len(g)
    spans = ",".join(f"{k}:{_mm(v)}" for k, v in sorted(_S["span_hist"].items(), key=lambda kv: -sorted(kv[1])[len(kv[1]) // 2]))
    res = ",".join(f"{k}:{_mm(v)}" for k, v in sorted(_S["res_hist"].items(), key=lambda kv: -sorted(kv[1])[len(kv[1]) // 2]))
    line = (f"{MARK} n={n} gap_ms={_mm(g)} spans={spans or '-'} other_ms={_mm(_S['other'])} target_ms={TARGET_MS}"
            f" result_spans={res or '-'}")
    logger.info(line)
    _S["gaps"], _S["span_hist"], _S["other"], _S["res_hist"] = [], {}, [], {}
    _S["lines"] += 1
    return line


def reset_for_tests() -> None:
    global _on
    _on = None
    _S.update(t_res=None, res_decode=False, spans={}, gaps=[], span_hist={}, other=[], said=False, lines=0, res={}, res_open=False,
              res_hist={}, run_gaps=[], run_lines=0, run_said=False)
