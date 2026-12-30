# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-pf5a-1113 (PF5a): the MEASURED GAIN of a PF2b stage episode against today's path (PF2a), one ``FORMHP-PF2B-PIPE`` line per episode that ran.

Why (read at the code, rev 478c707bec): ``HostPassExecutor.note_today_pass`` had NO caller -- ``today_rate`` stayed empty, so every ``FORMHP-PF2B-RUN`` line said ``today_tok_s=0``, the
FEATURE-EFFECT ``pf2b-run`` stayed "unknown, no today's base yet" and ``pf2b-forced-run`` printed ``today_tok_s_p50=0``: even a stage pass that ran on the device could not be
priced against today's path. Second, the stage pass wall was a host ``perf_counter`` around the pass WITHOUT the final stream sync (the host's own last segment may still run on the card),
while today's wall (``PrefillClock.end_window``) syncs the stream -- the two rates did not measure the same thing.

What this module does (no model, no price, no clock, no thread -- it only keeps and divides measured numbers):

* ``note_round(tokens, wall_ms)``: fed from ``PrefillClock.end_window`` (FORMHP-PREFILLCLOCK's own figures, the wall includes the stream sync) next to ``chunk_fit.note_prefill_round``.
  A round that belongs to a STAGE pass is dropped: one that closes while a stage pass runs, and the one that closes right after it with the same token count (the host's layer 0 .. L-1
  window of the pass). Every round carries the executor's activity tag (``idle`` = no PF2b attempt running; ``setup`` = an attempt is booking / swapping / arming; ``stage``).
* ``predict_today_ms(tokens)``: today's wall of a pass of ``tokens`` rows = tokens / the MEDIAN tok/s of the recent today's rounds within ``NEAR_LO .. NEAR_HI`` x tokens (rounds taken
  while no attempt ran are preferred; with fewer than ``MIN_QUIET`` of them every non-stage round counts, named ``src=near-all``). None when no round is near: no baseline is invented.
* ``episode_baseline(passes)``: Sum of the predicted today's walls of the episode's stage passes -> today's tok/s over the COVERED tokens, the coverage ``covered/total``.
* ``pipe_line``: ONE line per episode that ran (passes >= 1): stages, layers per card, passes, micro-batches, tokens, the synced stage wall, tok/s, today's tok/s (measured; else the planner's
  pf2a prediction, said as ``today_src=planner``), ``gain_vs_today`` (measured) and ``gain_planned`` (the planner's own figure) side by side, and the time the attempt needed to reach its first GO.

Switch ``FLLIPER_FORMHP_PF2B_GAIN`` (default ON; 0 = the old zero baseline, no PIPE line, the stage pass wall as before). FEATURE-EFFECT ``pf2b-gain``: Soll = at least one stage episode
with a MEASURED baseline in the window (the gain is printed, its sign is the result, never a claim)."""

from __future__ import annotations

import logging
import os
import threading
from typing import Any, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

MARK = "FORMHP-PF2B-PIPE"
ENV = "FLLIPER_FORMHP_PF2B_GAIN"
NAME = "pf2b-gain"
#: today's rounds kept (the newest)
KEEP = 128
#: a today's round counts for a pass of ``n`` rows when ``NEAR_LO * n <= rows <= NEAR_HI * n`` (the tok/s of a prefill round grows with its rows: 3995 at 8k, 4319 at 14k)
NEAR_LO = 0.6
NEAR_HI = 1.7
#: the newest this many near rounds enter the median
NEAR_USE = 24
#: rounds taken while no PF2b attempt ran are the baseline when there are at least this many near ones
MIN_QUIET = 2

_LOCK = threading.Lock()
_ST: Dict[str, Any] = {}


def _fresh() -> Dict[str, Any]:
    return {"rounds": [], "act": "idle", "in_stage": False, "skip": 0, "dropped": 0, "taken": 0, "episodes": 0, "measured": 0, "on_said": False}


_ST.update(_fresh())


def reset_for_tests() -> None:
    with _LOCK:
        _ST.clear()
        _ST.update(_fresh())


def enabled() -> bool:
    return str(os.environ.get(ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


# -- the executor's side ----------------------------------------------------------------------------------------------------------------------


def set_activity(act: str) -> None:
    """``idle`` (no PF2b attempt running), ``setup`` (booking / swap / lend / arm of an attempt), ``stage`` is set by :func:`stage_pass_begin`. Never raises."""
    try:
        with _LOCK:
            if not _ST["in_stage"]:
                _ST["act"] = str(act)
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def stage_pass_begin() -> None:
    """A stage pass starts: rounds that close until :func:`stage_pass_end` belong to it (dropped)."""
    with _LOCK:
        _ST["in_stage"] = True


def stage_pass_end(tokens: int) -> None:
    """The stage pass is over: the next round that closes with the same token count is the pass's own PrefillClock window (host layer 0 .. L-1) -- dropped once."""
    with _LOCK:
        _ST["in_stage"] = False
        _ST["skip"] = int(tokens)


# -- the PrefillClock's side -------------------------------------------------------------------------------------------------------------------


def note_round(tokens: int, wall_ms: float) -> None:
    """One closed prefill round of this process (FORMHP-PREFILLCLOCK's tokens and synced wall). Never raises."""
    if not enabled():
        return
    try:
        t, w = int(tokens), float(wall_ms)
        if t <= 0 or w <= 0.0:
            return
        with _LOCK:
            if _ST["in_stage"]:
                _ST["dropped"] += 1
                return
            if _ST["skip"] and _ST["skip"] == t:
                _ST["skip"] = 0
                _ST["dropped"] += 1
                return
            _ST["skip"] = 0
            _ST["rounds"].append((t, w, str(_ST["act"])))
            del _ST["rounds"][:-KEEP]
            _ST["taken"] += 1
    except Exception:  # noqa: BLE001 -- an instrument never breaks the round
        pass


def _median(v: Sequence[float]) -> float:
    s = sorted(float(x) for x in v)
    n = len(s)
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def predict_today_ms(tokens: int) -> Tuple[Optional[float], str]:
    """(today's wall ms of a pass of ``tokens`` rows, source) -- ``(None, "-")`` when no recent today's round is near that size."""
    n = int(tokens)
    if n <= 0:
        return None, "-"
    with _LOCK:
        pts = [(t, w, a) for t, w, a in _ST["rounds"] if NEAR_LO * n <= t <= NEAR_HI * n]
    if not pts:
        return None, "-"
    quiet = [p for p in pts if p[2] == "idle"]
    use, src = (quiet, "near-idle") if len(quiet) >= MIN_QUIET else (pts, "near-all")
    rate = _median([t * 1000.0 / w for t, w, _a in use[-NEAR_USE:]])
    return (n * 1000.0 / rate, src) if rate > 0 else (None, "-")


def today_rate_high(tokens: int) -> float:
    """formhp-pf2b-lbgate-1125 (187): today's tok/s of a pass of ``tokens`` rows, the HIGHER of the idle rounds' and all rounds' medians near
    that size (0.0 = none). :func:`predict_today_ms` answers with the idle rounds when there are enough -- Z1C86 boot a: "3455 tok/s,
    near-idle" at one plan and "4791 tok/s, near-all" at the next, break-even "39401 tokens" and "NEVER". A verdict that sends a request to
    the stage pipeline is made against the faster reading of today's path: never slower than today's by a slow baseline."""
    n = int(tokens)
    if n <= 0:
        return 0.0
    with _LOCK:
        pts = [(t, w, a) for t, w, a in _ST["rounds"] if NEAR_LO * n <= t <= NEAR_HI * n]
    if not pts:
        return 0.0
    quiet = [p for p in pts if p[2] == "idle"]
    rates = [_median([t * 1000.0 / w for t, w, _a in use[-NEAR_USE:]]) for use in (quiet, pts) if use]
    return max(rates) if rates else 0.0


def episode_baseline(pass_rows: Sequence[int]) -> Tuple[float, float, str]:
    """(today's tok/s over the covered passes, coverage = covered rows / all rows, source) for the rows of one episode's stage passes; ``(0.0, 0.0, "-")`` without any near round."""
    cov_rows, ms_sum, srcs = 0, 0.0, set()
    total = sum(int(r) for r in pass_rows)
    for r in pass_rows:
        ms, src = predict_today_ms(int(r))
        if ms is not None and ms > 0:
            cov_rows += int(r)
            ms_sum += ms
            srcs.add(src)
    if cov_rows <= 0 or ms_sum <= 0:
        return 0.0, 0.0, "-"
    return cov_rows * 1000.0 / ms_sum, (cov_rows / float(total)) if total > 0 else 0.0, ("near-all" if "near-all" in srcs else "near-idle")


# -- the line ----------------------------------------------------------------------------------------------------------------------------------


def _pct(x: Optional[float]) -> str:
    return "?" if x is None else f"{x * 100.0:+.1f}%"


def pipe_line(*, episode: Any, stages: str, layers: str, cards: int, passes: int, mbs: int, tokens: int, wall_ms: float, pass_rows: Sequence[int], planned_tok_s: float,
              planner_pf2a_tok_s: float, ready_ms: Optional[float], forced: Optional[int], went: bool, track_carried: int = 0) -> Tuple[str, Dict[str, float]]:
    """(the FORMHP-PF2B-PIPE line, the figures {tok_s, today, gain}) of one episode. ``wall_ms`` = the SYNCED sum of the stage passes' walls."""
    tok_s = tokens * 1000.0 / wall_ms if wall_ms > 0 else 0.0
    today, cover, src = episode_baseline(pass_rows)
    if today <= 0 and planner_pf2a_tok_s > 0:
        today, cover, src = float(planner_pf2a_tok_s), 0.0, "planner"
    gain = (tok_s / today - 1.0) if (tok_s > 0 and today > 0) else None
    gain_pl = (planned_tok_s / planner_pf2a_tok_s - 1.0) if (planned_tok_s > 0 and planner_pf2a_tok_s > 0) else None
    line = (f"{MARK} episode={episode} result={'RAN' if went else 'REFUSED'} stages={stages} layers_per_card={layers} cards={cards} passes={passes} mbs={mbs} tokens={tokens} "
            f"wall_ms={wall_ms:.0f} tok_s={tok_s:.0f} today_tok_s={today:.0f} today_src={src} today_cover={cover:.2f} gain_vs_today={_pct(gain)} "
            f"planned_tok_s={planned_tok_s:.0f} planner_pf2a_tok_s={planner_pf2a_tok_s:.0f} gain_planned={_pct(gain_pl)} ready_ms={'-' if ready_ms is None else f'{ready_ms:.0f}'} "
            f"forced={'#' + str(forced) if forced else '-'} track_carried={int(track_carried)} (wall = the stage passes' synced wall, as FORMHP-PREFILLCLOCK's; today = the median tok/s of today's rounds of the same size, never a model)")
    return line, {"tok_s": tok_s, "today": today if src != "planner" else 0.0, "gain": gain if (gain is not None and src != "planner") else float("nan"),
                  "gain_planned": gain_pl if gain_pl is not None else float("nan"), "cover": cover, "src": src}


def _reg() -> None:
    from flliper.srt import feature_effect as fe

    def verdict(f, win_s):
        v = f.samples.get("gain", [])
        c = f.counters
        extra = f"win_episodes={int(c.get('episodes', 0))} win_measured={len(v)} win_unmeasured={int(c.get('unmeasured', 0))}"
        if not int(c.get("episodes", 0)):
            return "idle", "no stage episode ran in this window", extra
        if not v:
            return "NO_EFFECT", "stage episodes ran but no today's baseline was measured (no today's round near their pass size)", extra
        p = fe.pct(v, 0.5)
        return ("good" if p > 0 else "harm"), f"measured gain vs today p50 {p:+.1%} over {len(v)} episode(s)", f"{extra} gain_p50={p:+.1%} gain_min={min(v):+.1%} gain_max={max(v):+.1%}"

    return fe.register(NAME, "measured_gain_vs_today", 0.0, None, cost="stage_pass_sync_wall", lower_is_better=False, physics_src="measured_today_rounds", verdict_fn=verdict)


def note_episode(figs: Dict[str, float]) -> None:
    """Book one episode's measured gain into the FEATURE-EFFECT (``gain`` is NaN when the baseline was the planner's). Never raises."""
    try:
        from flliper.srt import feature_effect as fe

        _reg()
        with _LOCK:
            _ST["episodes"] += 1
            if figs.get("gain") == figs.get("gain"):     # not NaN
                _ST["measured"] += 1
        fe.count(NAME, "episodes")
        g = figs.get("gain")
        if g is not None and g == g:
            fe.observe(NAME, float(g), key="gain")
        else:
            fe.count(NAME, "unmeasured")
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def on_line() -> str:
    return (f"{MARK} ON: a stage episode that ran prints ONE line with the synced stage wall, tok/s and the gain against today's path measured from today's own FORMHP-PREFILLCLOCK rounds "
            f"(Soll: at least one stage episode with a measured baseline; the sign of the gain is the result); {ENV}=0 = no line, today's baseline stays 0")


def say_on_once() -> None:
    with _LOCK:
        if _ST["on_said"]:
            return
        _ST["on_said"] = True
    logger.info("%s", on_line())


def stats() -> Dict[str, Any]:
    with _LOCK:
        return {"rounds": len(_ST["rounds"]), "dropped": _ST["dropped"], "taken": _ST["taken"], "episodes": _ST["episodes"], "measured": _ST["measured"], "act": _ST["act"]}
