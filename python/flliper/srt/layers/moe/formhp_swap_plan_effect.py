"""FEATURE-EFFECT swap-plan (strand 4, R7 1102): what the Form B swap cascade's PLANNING costs the scheduler thread, on the
feature_effect framework (one line per 60-s window, metric / target / physics / cost / verdict).

EVIDENCE (R1 boot ..._862730a3c3_1102_193243):
- py-spy (stall_194310.txt): TP0 MainThread in ``plan_layers_cpp`` <- ``plan_lfu`` <- ``plan_programs`` <- ``_plan_compute``
  <- ``_plan`` <- ``_advance`` <- ``idle_tick`` <- ``scheduler_idle_tick`` <- ``round_tick``; the plan thread ``formhp-swap-plan_0`` idle.
- ``FORMHP-SWAP-SUMMARY``: ``inline_plans=6765`` vs ``tick_async=121`` (``lag_inline=0``), so ~98 % of plans on the
  scheduler thread (~6.6/s). ``idle_tick`` plans only with an EMPTY running batch -> ``unbounded`` (idle push), kept inline by
  ``_plan`` / ``_tick_plan_handoff`` (fixed by formhp-idleplan-1102: the idle push goes to the plan thread too).
- ``plan_ms`` (``plan_programs``, formhp_swap_cascade.py) prints only for job-producing plans (6-25 ms; 1284 jobs vs 6765 inline plans).
- The log shows no 6 s stall: TP0 logged every second, DECODE-HOST-SPLIT sched_ms max 203-338 ms per 64 rounds.
- ``formhp_plan_lfu_layers`` is loaded with ``ctypes.CDLL`` (GIL released), so a plan on the plan thread runs beside the scheduler.

HYPOTHESIS: scheduler-thread planning <= 10 ms per plan (physics: only taking over a finished plan, ``_take_pre``; measured as the
window's take-over p50). ``metric`` = the ms of a plan computed INLINE on the scheduler thread (review 71: a p50 over take-overs
and inline plans together hides the inline cost; judge the window on its inline ms, inline_mean_ms and sched_share_pct against the
R1 boot 193243). ``ack_busy_total`` = HostControl.acked reads that did not land within ACK_POLL_BUDGET_S (formhp-acknowait-1102). Extra fields: inline plans per reason (idle_push / round / overdue), take-overs and their share, the scheduler
thread's share of the window spent planning inline, the plan thread's compute ms. Switch ``FLLIPER_FORMHP_SWAP_PLAN_EFFECT``
(default on)."""

from __future__ import annotations

import os
from typing import Optional, Tuple

from flliper.srt import feature_effect as fe

NAME = "swap-plan"
ENV = "FLLIPER_FORMHP_SWAP_PLAN_EFFECT"
TARGET_MS = 10.0


def enabled() -> bool:
    return str(os.environ.get(ENV, "1")).strip().lower() not in ("0", "false", "off", "no")


def _physics(f: "fe.Feature", win_s: float) -> Tuple[Optional[float], str]:
    tk = f.samples.get("take_ms", [])
    if not tk:
        return None, "take_over_only(no_take_over_in_window)"
    return fe.pct(tk, 0.5), "take_over_p50(_take_pre_of_a_finished_plan)"


def _verdict(f: "fe.Feature", win_s: float) -> Tuple[str, str, str]:
    c = f.counters
    inl = {k[len("inline_"):]: int(v) for k, v in c.items() if k.startswith("inline_") and k != "inline_ms"}
    n_inl = sum(inl.values())
    tk = int(c.get("taken", 0))
    share = 100.0 * tk / (tk + n_inl) if (tk + n_inl) else 0.0
    sched_pct = 100.0 * float(c.get("inline_ms", 0.0)) / 1000.0 / max(win_s, 1e-6)
    bg = f.samples.get("bg_ms", [])
    try:
        from flliper.srt.layers.moe import formhp_control as _ctl

        ack_busy = int(_ctl.ACKED_STATS.get("busy", 0))
    except Exception:  # noqa: BLE001
        ack_busy = -1
    mean_ms = float(c.get("inline_ms", 0.0)) / n_inl if n_inl else 0.0
    extra = ("inline=" + (",".join(f"{k}:{v}" for k, v in sorted(inl.items())) or "0")
             + f" inline_mean_ms={mean_ms:.1f} taken={tk} share_taken_pct={share:.0f} sched_share_pct={sched_pct:.2f}"
             + f" ack_busy_total={ack_busy}"
             + f" bg_n={len(bg)} bg_ms_p50={fe.fmt(fe.pct(bg, 0.5))} bg_ms_max={fe.fmt(max(bg) if bg else 0.0)}")
    v, why = fe.default_verdict(f, win_s)
    return v, why, extra


def _reg() -> None:
    fe.register(NAME, "sched_ms_per_swap_plan", TARGET_MS, None, cost="plan_lag<=PLAN_ASYNC_MAX_LAG_boundaries",
                physics_src="take_over_only", verdict_fn=_verdict, physics_fn=_physics)


def inline(reason: str, ms: float) -> None:
    """A plan computed on the scheduler thread (``_plan`` -> ``_plan_compute``), its reason and ms."""
    if not enabled():
        return
    try:
        _reg()
        fe.count(NAME, "inline_" + str(reason))
        fe.count(NAME, "inline_ms", float(ms))
        fe.observe(NAME, float(ms))
    except Exception:  # noqa: BLE001 -- an instrument never breaks the plan
        pass


def taken(ms: float) -> None:
    """A finished plan of the plan thread taken over at a boundary (``_take_pre``), the scheduler thread's ms for it."""
    if not enabled():
        return
    try:
        _reg()
        fe.count(NAME, "taken")
        fe.observe(NAME, float(ms), key="take_ms")   # Review 71: take-overs stay out of the metric (a mixed p50 hides inline ms)
    except Exception:  # noqa: BLE001
        pass


def bg(ms: float) -> None:
    """The plan thread's compute ms of one plan (``_plan_bg``)."""
    if not enabled():
        return
    try:
        _reg()
        fe.observe(NAME, float(ms), key="bg_ms")
    except Exception:  # noqa: BLE001
        pass
