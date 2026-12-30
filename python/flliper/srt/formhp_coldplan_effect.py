"""FEATURE-EFFECT cold-plan-ahead (strand 4, formhp-coldplan-1102 LEVER 3, review 49): the host plan of a cold-stream layer
(``GpuStreamColdWave._plan``: position LUT + every streamed row's global scales) is built while the previous window's copies run,
for the layers the cross-layer prefetch walk just queued; the layer's own call only reads it.

SCOPE (measured, boot ..._43bb153efd_1102_235433, 241 FORMHP-COLDISSUE rank=0 lines): only the 72 stream-all rounds run the
prefetch walk (plan_ms median 16.9 of host_ms 283.5); the 169 routed rounds -- every small agent pass -- prefetch nothing
(prefetched_waves=0, miss_waves=calls) and plan inline (plan_ms 9.9 of host_ms 104.4). This lever therefore does not move a small
pass's cold_h2d_ms / h2d_exposed_ms (that is PrefillCpuSplit's and the copy path's figure); its figure is the plan time left on the
call path of a stream-all round.

HYPOTHESIS: plan_ms per stream-all round on the call path falls from 16.9 ms (preboot) toward 0 (the cached consume clones three
small tensors). metric = plan_ms per round with prefetched_waves > 0; extra: plans_ahead / plans_cached / plans_stale, hit share,
the routed rounds' plan_ms (out of scope, shown so nobody reads it as an effect). Switch ``FLLIPER_FORMHP_COLD_PLAN_AHEAD``."""

from __future__ import annotations

import os
from typing import Tuple

from flliper.srt import feature_effect as fe

NAME = "cold-plan-ahead"
ENV_EFFECT = "FLLIPER_FORMHP_COLDPLAN_EFFECT"
TARGET_MS = 2.0
PREBOOT_PLAN_MS = 16.9


def enabled() -> bool:
    return str(os.environ.get(ENV_EFFECT, "1")).strip().lower() not in ("0", "false", "off", "no")


def _verdict(f: "fe.Feature", win_s: float) -> Tuple[str, str, str]:
    c = f.counters
    routed = f.samples.get("routed_plan_ms", [])
    ahead, cached, stale = int(c.get("plans_ahead", 0)), int(c.get("plans_cached", 0)), int(c.get("plans_stale", 0))
    used = cached + stale
    extra = (f"preboot_plan_ms={fe.fmt(PREBOOT_PLAN_MS)} plans_ahead={ahead} plans_cached={cached} plans_stale={stale} "
             f"hit_share={fe.fmt(cached / used if used else 0.0)} stream_all_rounds={len(f.samples.get('metric', []))} "
             f"routed_rounds={len(routed)} routed_plan_ms_p50={fe.fmt(fe.pct(routed, 0.5))}(out_of_scope)")
    if not f.samples.get("metric"):
        return "OK", "no stream-all round in the window (the lever has nothing to do)", extra
    v, why = fe.default_verdict(f, win_s)
    return v, why, extra


def _reg() -> None:
    fe.register(NAME, "plan_ms_on_the_call_path_per_stream_all_round", TARGET_MS, 0.0, cost="host_plan_moved_into_the_prefetch_walk",
                physics_src="0=the_plan_off_the_call_path", verdict_fn=_verdict)


def note_round(plan_ms: float, prefetched_waves: int, ahead: int, cached: int, stale: int) -> None:
    """One prefill round's FORMHP-COLDISSUE figures (rank 0)."""
    if not enabled():
        return
    try:
        _reg()
        if int(prefetched_waves) > 0:
            fe.observe(NAME, float(plan_ms))
        else:
            fe.observe(NAME, float(plan_ms), key="routed_plan_ms")
        for k, v in (("plans_ahead", ahead), ("plans_cached", cached), ("plans_stale", stale)):
            if int(v):
                fe.count(NAME, k, float(v))
    except Exception:  # noqa: BLE001 -- an instrument
        pass
