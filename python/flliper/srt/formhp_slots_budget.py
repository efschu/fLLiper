# SPDX-License-Identifier: Apache-2.0
"""§88 FORMHP-SLOTS: expert slots per layer on the 5090 IN THE RUN against the plan -- the budget of the gap, from what the card holds.

Why (L1, 230ei = faeee3930, no agent load): bs6 4k 60.3 ms against 230bw's 41.3 ms; the 5090 holds 92 expert slots per layer in the run,
FORMHP-PLAN planned 104 (230bw: 127 against a plan of 114). The gap is made in the run, so only a standing measurement can say where it goes.

What the 230ei log closes by itself (the commit message of §88 has the table with the line numbers):

    physical identity (VRAMLEDGER UNBOOKED): used 30246 MiB of 32607 = the whole card but the floor (free 2361, floor 2320 = near-OOM 400 +
    OOM step 1920); experts 92 slots x 126.8 MiB = 11665 MiB, the posts the ledger books 17098 -> the non-expert use is 18581 MiB = 1483 MiB (11.7 slots) above
    its booking. Of that: the graph/tag pools' free bytes grew from 806 MiB (FORMHP-POOLS) to 1872 MiB (allocated flat at 17711:
    seven NEW private pools of ~150 MiB, nearly empty); the general cache holds 1336 MiB free against the decode cache booked at 1044.

This module is the standing form: every FORMHP-POOLS sample (the stream census's segment list, no snapshot of its own) feeds :func:`sample` with the pool
census's growth since its first sample; the KV-elastic change line and the plan feed :func:`note_slots` / :func:`set_plan`. One FEATURE-EFFECT feature
``slots-vs-plan`` (metric = plan slots - slots now, target <= 0) names in its verdict which measured item is the largest part of the gap. A pure
INSTRUMENT: it changes no budget (the verdict is a finding label, feature_effect module doc). Nothing runs in the decode round path: the callers are the
KV-elastic executor's change line, the boot plan and the census tick.

main-1224: ``now`` was the executor's level, the rows of the WIDEST layer, and it was held against the plan's mean: "plan=111 now=129 gap=-18 slots (-2282 MiB)" for a card with 109 experts a layer in the mean (24.12.2026,
host_slots 5 229). Both are means over the layers now, counted experts; the widest layer stands beside them.

Never raises."""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, Optional, Sequence

logger = logging.getLogger(__name__)

MARK = "FORMHP-SLOTS"
FE_NAME = "slots-vs-plan"
MIB = 1 << 20
#: one expert slot in every layer (2.6367 MiB x 48 layers, FORMHP-PLAN geometry line)
SLOT_MIB = 126.8
#: the decode cache the plan books as its own post (FORMHP-PLAN post allocator_cache_gib 1.020 GiB, measured 1044 MiB)
DECODE_CACHE_BOOKED_MIB = 1044

STATE: Dict[str, Any] = {"plan": None, "widest": None, "floor_mib": None, "oom_step_mib": None, "now": None, "kv_tokens": None, "t_now": 0.0, "samples": 0, "growth": None,
                         "general_free_mib": None, "last_line_t": -1e18}
LINE_EVERY_S = 60.0


def set_plan(slots: Sequence[int], floor_mib: Optional[int] = None, oom_step_mib: Optional[int] = None) -> None:
    """The boot plan's slots of the host card (card 0), its floor and OOM step (``formhp_construct`` after the ledger's plan)."""
    try:
        STATE["plan"] = int(slots[0])
        STATE["floor_mib"] = None if floor_mib is None else int(floor_mib)
        STATE["oom_step_mib"] = None if oom_step_mib is None else int(oom_step_mib)
        logger.info("%s ON plan=%d slots/layer (host card; floor %s MiB = near-OOM 400 + user reserve + OOM step %s MiB; FEATURE-EFFECT name=%s: plan - slots now per "
                    "FORMHP-POOLS sample, target <= 0; the line FORMHP-SLOTS closes the gap every %.0f s from the census)", MARK, STATE["plan"],
                    "-" if floor_mib is None else int(floor_mib), "-" if oom_step_mib is None else int(oom_step_mib), FE_NAME, LINE_EVERY_S)
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def note_slots(slots: int, kv_tokens: Optional[int] = None, host_slots: Optional[int] = None, layers: int = 0) -> None:
    """What the KV-elastic executor holds now (its ON line and every change line): ``slots`` = the rows of its widest layer, ``host_slots`` = the experts on the card over all ``layers`` (None = unknown: every layer is taken
    to be as wide). Where the boot's own count lies less than a slot beside the plan's whole number it is the plan."""
    STATE["widest"] = int(slots)
    first, STATE["now"] = STATE["now"] is None, float(slots) if host_slots is None or int(layers) <= 0 else float(host_slots) / int(layers)
    if first and STATE["plan"] is not None and abs(STATE["now"] - float(STATE["plan"])) < 1.0:
        STATE["plan"] = STATE["now"]
    if kv_tokens is not None:
        STATE["kv_tokens"] = int(kv_tokens)
    STATE["t_now"] = time.monotonic()


def _verdict(f, win_s):
    from flliper.srt import feature_effect as fe

    gap = fe.pct(f.samples.get("metric", []), 0.5) if f.samples.get("metric") else 0.0
    n = int(f.seen.get("metric", 0))
    items = items_now()
    big = max(items.items(), key=lambda kv: kv[1])[0] if items else "-"
    extra = (f"plan={_n(STATE['plan'])} now={_n(STATE['now'])} kv_tokens={STATE['kv_tokens']} floor_mib={STATE['floor_mib']} oom_step_mib={STATE['oom_step_mib']} "
             + " ".join(f"{k}_mib={int(v)}" for k, v in items.items()) + f" samples={n}")
    if gap <= 0:
        return "OK", f"slots in the run p50 gap {fe.fmt(gap)} (plan - now) <= 0", extra
    return "SLOTS_GAP", f"p50 {fe.fmt(gap)} slots below the plan = {gap * SLOT_MIB:.0f} MiB; largest measured item: {big}", extra


def _n(x: Any) -> str:
    return "-" if x is None else f"{round(float(x), 1):g}"


def items_now() -> Dict[str, float]:
    """The measured items of the gap in MiB (empty until a census sample brought them): private-pool free growth since the first census, the general
    cache's free bytes above the decode cache the plan books."""
    g = STATE.get("growth") or {}
    out: Dict[str, float] = {}
    if g:
        out["pool_growth"] = float(g.get("free_mib", 0.0))
    gf = STATE.get("general_free_mib")
    if gf is not None:
        out["general_over_cache"] = max(0.0, float(gf) - DECODE_CACHE_BOOKED_MIB)
    return out


def sample(growth: Optional[Dict[str, Any]], general_free_mib: Optional[float], emit=None) -> None:
    """One FORMHP-POOLS sample (``formhp_pool_census.sample``): the pool census's growth since its first sample and the general pool's free MiB. Books the
    FEATURE-EFFECT sample (plan - now) and at most every LINE_EVERY_S the FORMHP-SLOTS line."""
    STATE["growth"] = growth
    STATE["general_free_mib"] = general_free_mib
    STATE["samples"] = int(STATE["samples"]) + 1
    plan, now = STATE["plan"], STATE["now"]
    if plan is None or now is None:
        return
    gap = float(plan) - float(now)
    try:
        from flliper.srt import feature_effect as fe

        fe.register(FE_NAME, "slots_gap=plan_slots_minus_slots_now_per_layer_at_each_FORMHP-POOLS_sample", 0.0, None,
                    cost="each missing slot is one expert more cold per layer and round (230ei: 444 cold per round against 154 at 126 slots)",
                    physics_src="unknown(the budget of the gap decides)", verdict_fn=_verdict)
        fe.observe(FE_NAME, gap)
    except Exception:  # noqa: BLE001 -- an instrument
        pass
    t = time.monotonic()
    if t - float(STATE["last_line_t"]) >= LINE_EVERY_S:
        STATE["last_line_t"] = t
        items = items_now()
        parts = " ".join(f"{k}={v:.0f}MiB({v / SLOT_MIB:.1f} slots)" for k, v in items.items()) or "-"
        listed = sum(items.values())
        # formhp-om1-1113: the measured items explain a gap ABOVE zero (slots missing against the plan: free bytes that sit in pools / cache). A gap BELOW zero is the
        # arena holding MORE rows than the boot plan (target <= 0: the verdict is OK) -- there is nothing missing to explain, so ``unlisted`` was a negative
        # number that read like unbooked VRAM (BC1B5 "gap=-36 ... unlisted=-4565MiB"). The surplus is named for what it is: opportunistic rows above the plan
        # (the plan's other posts -- the credit of unmapped seat pairs, the room's lend line, the remainder -- hold those bytes in its books), taken back by the
        # room lend and the floor line when a pass or a seat map needs them; the safety is the pass's / the seat's own physical decision, not this line.
        if gap < 0:
            parts = (parts + " " if parts != "-" else "") + (f"over_plan={-gap * SLOT_MIB:.0f}MiB({_n(-gap)} slots, opportunistic rows above the boot plan, "
                                                              f"revocable by the room lend)")
        unlisted_mib = max(0.0, gap * SLOT_MIB - listed)
        try:   # review 87-2: what the context-driven empty_cache costs (counts and the device sync's ms) beside the gap
            from flliper.srt import formhp_pfpool as _pp

            _st = _pp.STATS
            emp = (f" | empty_cache: emptied={int(_st.get('emptied', 0))} for_ctx={int(_st.get('emptied_ctx', 0))} wanted_ctx={int(_st.get('ctx_empty_wanted', 0))} "
                   f"skipped_free_enough={int(_st.get('ctx_empty_free_enough', 0))} empty_ms={float(_st.get('empty_ms', 0.0)):.1f}")
        except Exception:  # noqa: BLE001 -- an instrument
            emp = ""
        line = (f"{MARK} plan={_n(plan)} now={_n(now)} gap={round(gap, 1):+g} slots ({gap * SLOT_MIB:.0f} MiB) a layer in the mean, the widest layer {STATE['widest']}; kv_tokens={STATE['kv_tokens']} floor_mib={STATE['floor_mib']} "
                f"oom_step_mib={STATE['oom_step_mib']} | measured items: {parts} | unlisted={unlisted_mib:.0f}MiB{emp} "
                f"(the room lent and held, the KV stage's QSA keys and the floor are named by FORMHP-CHUNK-ROOM / KVELASTIC / VRAMLEDGER; pool_growth = free bytes of "
                f"private pools since the first FORMHP-POOLS sample, the NEW pools are named there; §88)")
        try:
            (emit or logger.info)(line)
        except Exception:  # noqa: BLE001
            pass


def reset_for_tests() -> None:
    STATE.update(plan=None, widest=None, floor_mib=None, oom_step_mib=None, now=None, kv_tokens=None, t_now=0.0, samples=0, growth=None, general_free_mib=None,
                 last_line_t=-1e18)
