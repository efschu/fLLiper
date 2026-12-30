"""FEATURE-EFFECT p3-peer-chain (formhp-p3-1107, plan 5k P3): what does a partner's turn cost per layer after the fixed-chain cuts?

230v5r: the 3080's per-layer turn at bs1 (``FORMHP-PEERGRAPH turn_layer_us``, wait-OK -> partial flag) was 73.2 us: its fixed kernel chain (align 15.4 +
act 5-6 + epilog 3-5 + classify / where / tail 4 = ~28 us against ~6 us of weight streaming at 8 rows). Two cuts of this package: the deterministic align
(15 us at bs1, +70 us a layer at bs6) is gone for the sgl align (~5 us), and silu_and_mul + the cache3 zero are one launch (one graph node less).

HYPOTHESIS: ``turn_layer_us`` at bs1 (rows <= 8) <= ``TURN_SOLL_US`` (55 us, plan acceptance) -- about -10 us of align, -3 us of the fused act node, the rest
of the 73 -> 55 from the gap nodes. METRIC = the median ``turn_layer_us`` of a PEERGRAPH line (a sample of the kernels' %globaltimer stamps), judged on the
bs1 lines (rows <= 8); the other row counts are booked as extras (``turn_us@rows``). HARM = the bs1 p50 above the Soll. The PEERGRAPH line itself
(and its split fields) runs as before. Switch ``FLLIPER_FORMHP_P3_EFFECT`` (default on)."""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, Tuple

from flliper.srt import feature_effect as fe

logger = logging.getLogger(__name__)

NAME = "p3-peer-chain"
ENV = "FLLIPER_FORMHP_P3_EFFECT"
TURN_SOLL_US = 55.0
#: the HOST tier (the 5090's own Marlin chain, GRAPHCLOCK host_tier per layer) at bs1: formb178d 104 us a layer; the same two cuts (sgl align, fused act + zero) are
#: worth ~13 us there -- a design number, judged as HARM above it
HOST_TIER_SOLL_US = 95.0
BS1_ROWS = 8
_STATE: Dict[str, Any] = {"said": False}


def enabled() -> bool:
    return str(os.environ.get(ENV, "1")).strip().lower() not in ("0", "false", "no", "off")


def reset_for_tests() -> None:
    _STATE.update(said=False)


def on_line() -> str:
    return ("FORMHP-P3 ON (partner chain): the deterministic align is removed (sgl align ~5 us a layer), silu_and_mul + the cache3 zero are one launch "
            "(FLLIPER_FORMHP_MOE_LEAN_ACT_FUSE), the lean self-test checks in tolerance; FEATURE-EFFECT p3-peer-chain judges PEERGRAPH turn_layer_us at bs1 "
            f"against {TURN_SOLL_US:.0f} us (was 73.2); FORMHP-PEERGRAPH / GRAPHCLOCK run as before")


def _verdict(f: "fe.Feature", win_s: float) -> Tuple[str, str, str]:
    v = f.samples.get("turn_us:bs1", [])
    extra_parts = []
    for k, vals in sorted(f.samples.items()):
        if k.startswith("turn_us@") and vals:
            extra_parts.append(f"{k}[n={len(vals)} p50={fe.fmt(fe.pct(vals, 0.5))}]")
        if k.startswith("host_tier_us@") and vals:
            extra_parts.append(f"{k}[n={len(vals)} p50={fe.fmt(fe.pct(vals, 0.5))}]")
    extra = (f"bs1[n={len(v)} turn_layer_us_p50={fe.fmt(fe.pct(v, 0.5)) if v else '-'} soll<={TURN_SOLL_US:.0f}] " + " ".join(extra_parts)).strip()
    hv = f.samples.get("host_tier_us:bs1", [])
    if hv:
        extra += f" host_tier_us_per_layer_bs1[n={len(hv)} p50={fe.fmt(fe.pct(hv, 0.5))} soll<={HOST_TIER_SOLL_US:.0f}]"
    if hv and fe.pct(hv, 0.5) > HOST_TIER_SOLL_US:
        return "HARM", f"bs1 host tier {fe.fmt(fe.pct(hv, 0.5))} us a layer above the Soll {HOST_TIER_SOLL_US:.0f} (formb178d: 104)", extra
    if not v:
        return "OK", "no bs1 PEERGRAPH sample in the window", extra
    p50 = fe.pct(v, 0.5)
    if p50 > TURN_SOLL_US:
        return "HARM", f"bs1 turn_layer_us p50 {fe.fmt(p50)} above the Soll {TURN_SOLL_US:.0f} (230v5r: 73.2)", extra
    return "OK", f"bs1 turn_layer_us p50 {fe.fmt(p50)} <= {TURN_SOLL_US:.0f}", extra


def _reg() -> None:
    fe.register(NAME, "peer_turn_layer_us_bs1", TURN_SOLL_US, None, cost="none_(reads_the_PEERGRAPH_sample_the_graph_already_took)",
                physics_src="plan 5k P3: fixed chain 28 us -> ~15 us (design numbers); 230v5r bs1 73.2 us", verdict_fn=_verdict)


def note_peergraph(rows: int, turn_us: float) -> None:
    """One PEERGRAPH line of a partner: its median ``turn_layer_us`` at ``rows`` rows (called from the partner's serve loop, an instrument)."""
    if not enabled() or turn_us is None:
        return
    try:
        _reg()
        if not _STATE["said"]:
            _STATE["said"] = True
            logger.info("%s", on_line())
        fe.observe(NAME, float(turn_us), key="turn_us:bs1" if int(rows) <= BS1_ROWS else f"turn_us@{int(rows)}")
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def note_host_tier(rows: int, host_tier_ms: float, layers: int) -> None:
    """One FORMHP-GRAPHCLOCK line of the host (rank 0): the median ``host_tier`` of the replay per layer (the host card's own Marlin chain + shared expert),
    at the DSTEP rows of that round. The measurement of the same two cuts on the HOST tier (the partners' is ``note_peergraph``)."""
    if not enabled() or host_tier_ms is None or not layers:
        return
    try:
        _reg()
        us = float(host_tier_ms) * 1000.0 / float(layers)
        fe.observe(NAME, us, key="host_tier_us:bs1" if int(rows) <= BS1_ROWS else f"host_tier_us@{int(rows)}")
    except Exception:  # noqa: BLE001 -- an instrument
        pass
