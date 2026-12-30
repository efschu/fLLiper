"""FEATURE-EFFECT tail-sum (strand 4, formhp-tailsum-1103): waiting small requests ride in the pass of the head that ends in it
(formhp_pdconc.tail_sum_rows) -- bundling without holding.

HYPOTHESIS: every joined request spares one prefill pass, its fixed part a (~0.9-1 s on Form B) and a decode turn, while the pass stays
within the deadline + TAIL_OVERRUN_FRAC. metric = fixed ms spared per decision (joined x a), higher is better; extra: passes spared,
fixed ms spared per minute, the estimated overrun's max, and the MEASURED overrun of the joined passes (v2, delta review LOW: the
estimate is <= 10 % by construction and could never say HARM). ``formhp_pdconc._pass_vs_promise`` hands every deadline-bound pass's
measured wall: a joined pass's excess over the base its bound was taken from (max(deadline, the deadline chunk's own price)), a plain
deadline pass's residual against its prediction. v3 (review of v2): the joined passes' overrun is measured against the RESIDUAL of
the plain deadline passes of the same window (the line's own miss, which a joined pass shares, is not the join's) -- corrected overrun
= (wall - base) / deadline - median(plain (wall - pred) / deadline), 0 without plain passes (named ``resid_src``); HARM when its p90
exceeds the bound over at least MIN_MEASURED joined passes, NO_DATA below that (with a few passes the p90 is the maximum and one slow
pass would say HARM). Every pass decision counts its gate (``note_gate``), so the line appears every window with prefill decisions.
Switch ``FLLIPER_FORMHP_TAILSUM_EFFECT`` (default on)."""

from __future__ import annotations

import os
from typing import Tuple

from flliper.srt import feature_effect as fe

NAME = "tail-sum"
ENV = "FLLIPER_FORMHP_TAILSUM_EFFECT"
#: v3 (review of v2): joined passes measured in a window before the measured overrun may say HARM (below: NO_DATA)
MIN_MEASURED = 5


def _bound() -> float:
    """The overrun bound of a joined pass as a share of the deadline -- formhp_pdconc.TAIL_OVERRUN_FRAC (the rule's own constant)."""
    try:
        from flliper.srt import formhp_pdconc as _pdc

        return float(_pdc.TAIL_OVERRUN_FRAC)
    except Exception:  # noqa: BLE001 -- unit context without the module
        return 0.10


def enabled() -> bool:
    return str(os.environ.get(ENV, "1")).strip().lower() not in ("0", "false", "off", "no")


def _verdict(f: "fe.Feature", win_s: float) -> Tuple[str, str, str]:
    c = f.counters
    m = f.samples.get("metric", [])
    over = f.samples.get("overrun_frac", [])
    per_min = (sum(m) * 60.0 / win_s) if (m and win_s > 0) else 0.0
    bound = _bound()
    gates = ",".join(f"{k[5:]}:{int(v)}" for k, v in sorted(c.items()) if k.startswith("gate:")) or "-"
    exc = f.samples.get("join_excess_frac", [])
    res = f.samples.get("plain_resid_frac", [])
    walls = f.samples.get("measured_wall_ms", [])
    rmed = fe.pct(res, 0.5) if res else 0.0
    meas = [max(0.0, float(x) - rmed) for x in exc]
    extra = (f"decisions={len(m)} passes_spared={int(c.get('joined', 0))} fixed_ms_spared={fe.fmt(sum(m))} "
             f"fixed_ms_spared_per_min={fe.fmt(per_min)} overrun_frac_max={fe.fmt(max(over) if over else 0.0)} "
             f"measured_passes={len(meas)} min_measured={MIN_MEASURED} measured_over_frac_p90={fe.fmt(fe.pct(meas, 0.9) if meas else 0.0)} "
             f"measured_over_frac_max={fe.fmt(max(meas) if meas else 0.0)} plain_resid_frac_p50={fe.fmt(rmed)} "
             f"resid_src={'plain_n=%d' % len(res) if res else 'none'} measured_wall_ms_p50={fe.fmt(fe.pct(walls, 0.5) if walls else 0.0)} "
             f"bound={fe.fmt(bound)} considered={int(c.get('considered', 0))} gates={gates}")
    if len(meas) >= MIN_MEASURED and fe.pct(meas, 0.9) > bound + 1e-9:
        return "HARM", (f"the joined passes overran the deadline by p90 {fe.fmt(fe.pct(meas, 0.9))} x the deadline beyond the plain "
                        f"passes' residual {fe.fmt(rmed)} (bound {fe.fmt(bound)}, {len(meas)} passes)"), extra
    if not m and not meas:
        # v2: the line exists every window with pass decisions (note_gate) -- no join = the rule did not apply, the gates say why
        return "NO_EFFECT", f"no join in the window (gates {gates})", extra
    if len(meas) < MIN_MEASURED:
        return "NO_DATA", f"{len(meas)} joined pass(es) measured < {MIN_MEASURED} (a p90 of so few is their maximum)", extra
    return "OK", f"{int(c.get('joined', 0))} pass(es) spared", extra


def _reg() -> None:
    fe.register(NAME, "fixed_ms_spared_per_decision", 0.0, None, cost="the_pass_overruns_the_deadline_by_<=10pct",
                lower_is_better=False, physics_src="unknown", verdict_fn=_verdict)


def note_join(joined: int, a_ms: float, overrun_ms: float, deadline_ms: float) -> None:
    if not enabled() or int(joined) <= 0:
        return
    try:
        _reg()
        fe.count(NAME, "joined", float(joined))
        fe.observe(NAME, float(joined) * float(a_ms))
        fe.observe(NAME, float(overrun_ms) / float(deadline_ms) if deadline_ms else 0.0, key="overrun_frac")
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def note_pass(wall_ms: float, base_ms: float, deadline_ms: float, joined: int) -> None:
    """formhp-tailsum-1103 v2: one joined pass ran -- its measured wall over ``base_ms`` (max(deadline, the deadline chunk's own price),
    the base the bound was taken from), as a share of the deadline (v3: corrected by the plain passes' residual in the verdict)."""
    if not enabled() or int(joined) <= 0 or not float(deadline_ms) > 0.0:
        return
    try:
        _reg()
        fe.count(NAME, "measured")
        fe.observe(NAME, (float(wall_ms) - float(base_ms)) / float(deadline_ms), key="join_excess_frac")
        fe.observe(NAME, float(wall_ms), key="measured_wall_ms")
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def note_plain(wall_ms: float, pred_ms: float, deadline_ms: float) -> None:
    """formhp-tailsum-1103 v3 (review of v2): one deadline-bound pass WITHOUT a join -- its residual against the line's prediction,
    as a share of the deadline: the miss every deadline pass of the window shares, which the joined passes' overrun is measured against."""
    if not enabled() or not float(deadline_ms) > 0.0 or not float(pred_ms) > 0.0:
        return
    try:
        _reg()
        fe.observe(NAME, (float(wall_ms) - float(pred_ms)) / float(deadline_ms), key="plain_resid_frac")
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def note_gate(why: str) -> None:
    """formhp-tailsum-1103 v2: one prefill pass decision (formhp_pdconc.pass_deadline_rows) and where the tail-sum rule stood -- registers
    the line at the first pass decision, not at the first join (formb230as: no tail-sum line at all)."""
    if not enabled():
        return
    try:
        _reg()
        fe.count(NAME, "considered")
        fe.count(NAME, "gate:" + str(why))
    except Exception:  # noqa: BLE001 -- an instrument
        pass
