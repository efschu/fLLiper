# SPDX-License-Identifier: Apache-2.0
"""formhp-roomprice-1103 FEATURE-EFFECT ``room-price``: what a KV-elastic grow / give-back costs the scheduler thread.

Hypothesis: the price of a room change on the scheduler thread falls to its physical part. Two levers (formhp_kv_elastic):
* planning: the level search (``slots_for_stage`` -> ``ArenaRows.k_paying``) bisects instead of walking ~370 levels, the plans are
  memoised per (allocation, rows) and the mapped bytes need no row cuts -- 230ap2 planned 16184.7 ms (layer floors dropped
  the caches; py-spy in ``_alloc_spans <- _plan <- mapped <- freed <- slots_for_stage``);
* give-back fence: a shrink that only maps rows back no longer waits for the decode round in flight (230an shrink 107-138 ms).

Metric ``room_change_ms`` = one grow / shrink on the scheduler thread (target 10 ms for a pass into the standing room).

Physics (formhp-roomchg-1105, (6)): per change, TWO named parts --
* ``reader_ms``: the readers in flight the unmap must wait for = the grow's sync1 + sync2 + the pre-unmap fence (a give-back that
  only maps up has none);
* ``driver_ms``: the saver's page work of the unmap / map path = ``ArenaRows.set_rows``' set_spans time (unmap + release per handle on a
  grow, cuMemCreate + map + access per handle on a give-back).
The window's physics is the p90 of (reader + driver) per change. Before, it was the p90 of the THIRD sync alone (0.03-0.12 ms on an empty
card): every window said IMPL_GAP against a fence that is not the cause. Everything else -- plan, pre (ahead_stop's adoption), move,
publish, settle, Python around the saver -- is the implementation gap, named by its largest part (``gap_top``). Fields: grow_ms /
shrink_ms p50 / p90, reader / driver / plan / pre / stop / move ms p90, handles p90, us per handle p50, fence_ms p90 (kept), peak_ms,
shrink fences skipped. ``FLLIPER_FEATURE_EFFECT`` switches all lines.
"""
from __future__ import annotations

from typing import Any, Optional, Tuple

NAME = "room-price"
TARGET_MS = 10.0


#: the parts of a change that are not physics (named in ``gap_top``)
GAP_PARTS = ("plan", "pre", "move", "publish", "settle", "down")  # KV / GDN mapping (grow "map", shrink "kv_gdn") is page work, no gap


def _fe():
    try:
        from flliper.srt import feature_effect as fe
    except Exception:  # noqa: BLE001
        return None
    if NAME not in fe._FEATURES:
        def physics(f: Any, win_s: float) -> Tuple[Optional[float], str]:
            v = f.samples.get("phys_ms", [])
            if not v:
                return None, "no change with a measured reader / driver part in the window"
            return float(fe.pct(v, 0.9)), "p90 of (reader wait + driver page work) per change"

        def verdict(f: Any, win_s: float) -> Tuple[str, str, str]:
            m = f.samples.get("metric", [])
            p90 = fe.pct(m, 0.9) if m else 0.0
            g, sh = f.samples.get("grow_ms", []), f.samples.get("shrink_ms", [])
            pl, fn = f.samples.get("plan_ms", []), f.samples.get("fence_ms", [])
            q = lambda v, x: fe.fmt(fe.pct(v, x)) if v else "-"  # noqa: E731
            sm = lambda k: f.samples.get(k, [])  # noqa: E731
            gaps = [(p, fe.pct(sm(f"gap_{p}_ms"), 0.9)) for p in GAP_PARTS if sm(f"gap_{p}_ms")]
            top = max(gaps, key=lambda x: x[1]) if gaps else None
            extra = (f"grow_ms_p50={q(g, 0.5)} grow_ms_p90={q(g, 0.9)} shrink_ms_p50={q(sh, 0.5)} shrink_ms_p90={q(sh, 0.9)} "
                     f"reader_ms_p90={q(sm('reader_ms'), 0.9)} driver_ms_p90={q(sm('driver_ms'), 0.9)} "
                     f"plan_ms_p90={q(pl, 0.9)} pre_ms_p90={q(sm('gap_pre_ms'), 0.9)} stop_ms_p90={q(sm('stop_ms'), 0.9)} "
                     f"move_ms_p90={q(sm('gap_move_ms'), 0.9)} handles_p90={q(sm('handles'), 0.9)} "
                     f"us_per_handle_p50={q(sm('us_per_handle'), 0.5)} fence_ms_p90={q(fn, 0.9)} "
                     f"gap_top={(top[0] + ':' + fe.fmt(top[1])) if top else '-'} peak_ms={fe.fmt(max(m)) if m else '-'} "
                     f"shrink_fence_skipped={int(f.counters.get('shrink_fence_skipped', 0))} grows={len(g)} shrinks={len(sh)}")
            if p90 <= TARGET_MS:
                return "OK", f"p90 {fe.fmt(p90)} <= target {fe.fmt(TARGET_MS)} ms", extra
            phys, _src = physics(f, win_s)
            if phys is not None and p90 <= phys * (1.0 + fe.AT_PHYSICS_TOL) + TARGET_MS:
                return ("AT_PHYSICS", f"p90 {fe.fmt(p90)} ms is the reader wait + driver page work {fe.fmt(phys)} ms + <= "
                        f"{fe.fmt(TARGET_MS)} ms", extra)
            return ("IMPL_GAP", f"p90 {fe.fmt(p90)} ms > target {fe.fmt(TARGET_MS)} ms (physics reader+driver "
                    f"{fe.fmt(phys) if phys is not None else '-'}; largest gap {(top[0] + ' ' + fe.fmt(top[1])) if top else '-'})", extra)

        try:
            fe.register(NAME, "room_change_ms", TARGET_MS, None, cost="none_on_the_gpu:_planning_memo_+_a_skipped_fence_only_where_no_page_goes",
                        physics_src="per window: p90 of (reader wait + driver page work) per change", verdict_fn=verdict,
                        physics_fn=physics)
        except TypeError:
            fe.register(NAME, "room_change_ms", TARGET_MS, 0.0)
    return fe


def observe(ch: Any, fence_ms: Optional[float]) -> None:
    fe = _fe()
    if fe is None:
        return
    ms = float(getattr(ch, "ms", 0.0) or 0.0)
    parts = getattr(ch, "parts", None) or {}
    fe.observe(NAME, ms)
    if ch.direction == "grow":
        fe.observe(NAME, ms, "grow_ms")
        if "plan" in parts:
            fe.observe(NAME, float(parts["plan"]), "plan_ms")
        if fence_ms:
            fe.observe(NAME, float(fence_ms), "fence_ms")
        if "stop" in parts:
            fe.observe(NAME, float(parts["stop"]), "stop_ms")
    else:
        fe.observe(NAME, ms, "shrink_ms")
        if parts.get("skipped"):
            fe.count(NAME, "shrink_fence_skipped")
    # formhp-roomchg-1105: the physics parts and the gap parts of this change
    if "reader" in parts or "driver" in parts:
        rd, dv = float(parts.get("reader", 0.0)), float(parts.get("driver", 0.0))
        fe.observe(NAME, rd, "reader_ms")
        fe.observe(NAME, dv, "driver_ms")
        fe.observe(NAME, rd + dv, "phys_ms")
        h = float(parts.get("handles", 0.0))
        if h > 0:
            fe.observe(NAME, h, "handles")
            fe.observe(NAME, dv * 1e3 / h, "us_per_handle")
    for p in GAP_PARTS:
        if p in parts:
            fe.observe(NAME, float(parts[p]), f"gap_{p}_ms")
