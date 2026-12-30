"""FEATURE-EFFECT room-churn (strand 4, formhp-roomkeep-1103 v2): what lending / giving back the chunk room costs the scheduler thread,
PER PREFILL PASS -- the price the room's grow / give-back puts on every pass (review 86 (4)).

230an (..._43bb153efd_1102_235433): small agent passes grew the room (KV-elastic grow: unmap 95-165 ms, plan 20-30 ms,
1.2 s with CPU conversions) and gave it back right after (shrink 107-138 ms). Codegraph (devindex where/symbol_profile, pin
0c6d4eb9b): both run ``ArenaRows.set_rows`` -> ``tms_set_spans(now=1)`` once per arena allocation, which unmaps + releases every
extent outside the new plan and cuMemCreate + cuMemMap + cuMemSetAccess's every gap -- on the row lattice that is one VMM call
set per (row x field x layer) moved, i.e. the cost follows the EXTENT count, not the bytes; plus ``_pre_unmap``'s device sync.

HYPOTHESIS: the room's price on the scheduler thread is <= 10 ms per pass. metric = room ms between two prefill passes (every
``set_transient`` call on the scheduler thread, refused attempts included: their time is spent too). Extra fields: room changes per
SMALL pass (< ROOM_MIN_ROWS rows: the agent-load class of 230an), grows / give-backs / refused, grow_ms_p50, giveback_ms_p50.
Switch ``FLLIPER_FORMHP_ROOM_CHURN_EFFECT`` (default on)."""

from __future__ import annotations

import os
from typing import Dict, Tuple

from flliper.srt import feature_effect as fe

NAME = "room-churn"
ENV = "FLLIPER_FORMHP_ROOM_CHURN_EFFECT"
TARGET_MS = 10.0
#: the small-pass class (formhp_chunk_fit.ROOM_MIN_ROWS: below it a rest is "small")
SMALL_ROWS = 1024
_PEND: Dict[str, float] = {"ms": 0.0, "changes": 0}


def enabled() -> bool:
    return str(os.environ.get(ENV, "1")).strip().lower() not in ("0", "false", "off", "no")


def _verdict(f: "fe.Feature", win_s: float) -> Tuple[str, str, str]:
    c = f.counters
    g = f.samples.get("grow_ms", [])
    b = f.samples.get("giveback_ms", [])
    sc = f.samples.get("small_changes", [])
    extra = (f"passes={int(c.get('passes', 0))} small_passes={len(sc)} changes_per_small_pass_mean="
             f"{fe.fmt(sum(sc) / len(sc) if sc else 0.0)} changes_per_small_pass_p90={fe.fmt(fe.pct(sc, 0.9))} "
             f"grows={int(c.get('grow', 0))} givebacks={int(c.get('giveback', 0))} refused={int(c.get('refused', 0))} "
             f"grow_ms_p50={fe.fmt(fe.pct(g, 0.5))} giveback_ms_p50={fe.fmt(fe.pct(b, 0.5))}")
    v, why = fe.default_verdict(f, win_s)
    return v, why, extra


def _reg() -> None:
    fe.register(NAME, "room_ms_per_prefill_pass_on_the_scheduler_thread", TARGET_MS, None,
                cost="experts_off_the_5090_while_lent", physics_src="unknown(no_measured_floor_of_a_room_change)",
                verdict_fn=_verdict)


def note_change(kind: str, ms: float, ok: bool = True) -> None:
    """One ``set_transient`` call: ``kind`` grow / giveback, its ms; ``ok`` False = refused (time spent, nothing changed)."""
    if not enabled():
        return
    try:
        _reg()
        _PEND["ms"] += max(0.0, float(ms))
        if ok:
            _PEND["changes"] += 1
            fe.count(NAME, str(kind))
            fe.observe(NAME, float(ms), key=f"{kind}_ms")
        else:
            fe.count(NAME, "refused")
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def note_pass(rows: int) -> None:
    """One prefill forward ran ``rows`` rows: the room ms / changes since the previous pass are its price."""
    if not enabled():
        return
    try:
        _reg()
        fe.count(NAME, "passes")
        fe.observe(NAME, float(_PEND["ms"]))
        if 0 < int(rows) < SMALL_ROWS:
            fe.observe(NAME, float(_PEND["changes"]), key="small_changes")
    except Exception:  # noqa: BLE001
        pass
    finally:
        _PEND["ms"], _PEND["changes"] = 0.0, 0


def reset_for_tests() -> None:
    _PEND["ms"], _PEND["changes"] = 0.0, 0
