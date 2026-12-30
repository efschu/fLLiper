"""FEATURE-EFFECT pf-bundle (strand 4, formhp-pfbundle2-1103): does a prefill bundle hold pay for itself?

230ao3 (boot ..._fa861408ee_1103_011415): 3 holds, 0 joins, waited 1332 / 1373 / 1544 ms against fixed 1113 / 1028 / 970 ms --
pure latency (phase-choice HARM, queue_wait p90 1229 / max 1523 ms, free_seat_waits 45 / 60 s).

HYPOTHESIS: with the rate gate (hold only while lambda x fixed_ms >= 1) and the predicted release, every hold saves at least what it
waits: metric = saved_ms - waited_ms per hold (saved = SMALL joins x the chunk's fixed ms: each partner spares one chunk; waited = the
holder's wait + the partners' own waits -- formhp-pfbundle3-1103), target >= 0. A hold is released at its first small partner.
Extra: holds, joins per hold, hold_ms p50 / max, overshoot past the cap (max), skipped holds by reason (rate / rate_unmeasured),
releases by reason. Switch ``FLLIPER_FORMHP_PFBUNDLE_EFFECT`` (default on)."""

from __future__ import annotations

import os
from typing import Optional, Tuple

from flliper.srt import feature_effect as fe

NAME = "pf-bundle"
ENV = "FLLIPER_FORMHP_PFBUNDLE_EFFECT"


def enabled() -> bool:
    return str(os.environ.get(ENV, "1")).strip().lower() not in ("0", "false", "off", "no")


def _verdict(f: "fe.Feature", win_s: float) -> Tuple[str, str, str]:
    c = f.counters
    m = f.samples.get("metric", [])
    hold = f.samples.get("hold_ms", [])
    over = f.samples.get("overshoot_ms", [])
    joins = float(c.get("joins", 0))
    holds = len(m)
    rel = ",".join(f"{k[2:]}:{int(v)}" for k, v in sorted(c.items()) if k.startswith("r_")) or "-"
    skip = ",".join(f"{k[2:]}:{int(v)}" for k, v in sorted(c.items()) if k.startswith("s_")) or "-"
    extra = (f"holds={holds} joins_per_hold={fe.fmt(joins / holds if holds else 0.0)} hold_ms_p50={fe.fmt(fe.pct(hold, 0.5))} "
             f"hold_ms_max={fe.fmt(max(hold) if hold else 0.0)} overshoot_ms_max={fe.fmt(max(over) if over else 0.0)} "
             f"join_wait_ms_max={fe.fmt(max(f.samples.get('join_wait_ms', []) or [0.0]))} released_by={rel} skipped_by={skip}")
    if not m:
        return "OK", "no hold in the window", extra
    tot = sum(m)
    if tot < 0:
        return "HARM", f"the holds waited {fe.fmt(-tot)} ms more than their partners saved", extra
    return "OK", f"the holds saved {fe.fmt(tot)} ms net", extra


def _reg() -> None:
    fe.register(NAME, "saved_ms_minus_waited_ms_per_hold", 0.0, None, cost="the_holding_prompt_waits",
                lower_is_better=False, physics_src="unknown", verdict_fn=_verdict)


def note_release(waited_ms: float, joins: int, fixed_ms: Optional[float], *, overshoot_ms: float = 0.0, reason: str = "",
                 join_wait_ms: float = 0.0) -> None:
    """One released hold: saved = small joins x the chunk's fixed ms; waited = the holder's wait + every partner's own wait
    (formhp-pfbundle3-1103, delta review B: the holder's wait alone biased the line toward OK)."""
    if not enabled():
        return
    try:
        _reg()
        saved = float(joins) * float(fixed_ms or 0.0)
        fe.observe(NAME, saved - float(waited_ms) - max(0.0, float(join_wait_ms)))
        fe.observe(NAME, max(0.0, float(join_wait_ms)), key="join_wait_ms")
        fe.observe(NAME, float(waited_ms), key="hold_ms")
        fe.observe(NAME, max(0.0, float(overshoot_ms)), key="overshoot_ms")
        if joins:
            fe.count(NAME, "joins", float(joins))
        fe.count(NAME, "r_" + str(reason or "?"))
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def note_skip(reason: str) -> None:
    if not enabled():
        return
    try:
        _reg()
        fe.count(NAME, "s_" + str(reason))
    except Exception:  # noqa: BLE001
        pass
