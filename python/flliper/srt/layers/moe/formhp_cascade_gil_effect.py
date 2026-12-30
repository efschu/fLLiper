"""FEATURE-EFFECT cascade-plan-gil (formhp-v100-bpfix-1106): what one swap-cascade pair plan holds the GIL for, how often it runs and where.

EVIDENCE (230v5i, boot ..._a475dc5e87_1106_214156, 5 cards, V100 swaps=1): FEATURE-EFFECT swap-plan inline=round:880 per 60 s,
inline_mean_ms 63, taken 0; FORMHP-HOSTIDLE bp_ms 40-48 (swaps=0: 0.01-0.12) -- the plan ran on the C++ round engine's ring consumer at every
idle round boundary, on the Python rule (the C++ rule was gated to partner tiers 1 / 2) and building every refused V100 candidate.

HYPOTHESIS: the GIL-held part of a plan (its wall minus the plan library's GIL-free call) <= 5 ms, and with the RUN tick's handoff no plan on
the consumer thread. ``metric`` = GIL ms per plan (inline and plan thread). Extras: plans per second, inline / plan-thread counts, the wall
and the C++ ms, GIL ms per second in all and on the scheduler thread (inline), the V100 room plan's ms, the pre-build refusals and the NOFLIP
retry waits. Switch ``FLLIPER_FORMHP_CASCADE_GIL_EFFECT`` (default on)."""

from __future__ import annotations

import logging
import os
from typing import Tuple

from flliper.srt import feature_effect as fe

logger = logging.getLogger(__name__)

NAME = "cascade-plan-gil"
ENV = "FLLIPER_FORMHP_CASCADE_GIL_EFFECT"
TARGET_MS = 5.0
_SAID = {"on": False}


def enabled() -> bool:
    return str(os.environ.get(ENV, "1")).strip().lower() not in ("0", "false", "off", "no")


def _verdict(f: "fe.Feature", win_s: float) -> Tuple[str, str, str]:
    c = f.counters
    w = max(float(win_s), 1e-6)
    n_in, n_bg = int(c.get("inline", 0)), int(c.get("bg", 0))
    wall = f.samples.get("wall_ms", [])
    cpp = f.samples.get("cpp_ms", [])
    room = f.samples.get("room_ms", [])
    extra = (f"plans_per_s={(n_in + n_bg) / w:.2f} inline={n_in} bg={n_bg}"
             f" wall_ms_p50={fe.fmt(fe.pct(wall, 0.5))} wall_ms_p90={fe.fmt(fe.pct(wall, 0.9))} cpp_ms_p50={fe.fmt(fe.pct(cpp, 0.5))}"
             f" gil_ms_per_s={float(c.get('gil_ms', 0.0)) / w:.2f} sched_gil_ms_per_s={float(c.get('gil_ms_inline', 0.0)) / w:.2f}"
             f" room_n={len(room)} room_ms_p90={fe.fmt(fe.pct(room, 0.9))}"
             f" prebuild_refused={int(c.get('refused', 0))}")
    v, why = fe.default_verdict(f, win_s)
    return v, why, extra


def _reg() -> None:
    fe.register(NAME, "gil_ms_per_plan", TARGET_MS, None, cost="two_clock_reads_per_plan",
                physics_src="unknown(the_accepted_pairs'_PairProgram_build_stays_Python)", verdict_fn=_verdict)


def plan(wall_ms: float, cpp_ms: float, where: str, refused: int = 0) -> None:
    """One pair plan (``CascadeSwapDriver._plan_compute``): its wall ms, the GIL-free plan-library ms in it, ``where`` = inline | bg."""
    if not enabled():
        return
    try:
        _reg()
        gil = max(0.0, float(wall_ms) - float(cpp_ms))
        fe.count(NAME, "inline" if where == "inline" else "bg")
        fe.count(NAME, "gil_ms", gil)
        if where == "inline":
            fe.count(NAME, "gil_ms_inline", gil)
        if refused:
            fe.count(NAME, "refused", float(refused))
        fe.observe(NAME, float(wall_ms), key="wall_ms")
        fe.observe(NAME, float(cpp_ms), key="cpp_ms")
        fe.observe(NAME, gil)
    except Exception:  # noqa: BLE001 -- an instrument never breaks the plan
        pass


def room(ms: float) -> None:
    """One V100 room plan step (``CascadeSwapDriver._plan_room_v100``), its ms on the scheduler thread."""
    if not enabled():
        return
    try:
        _reg()
        fe.observe(NAME, float(ms), key="room_ms")
    except Exception:  # noqa: BLE001
        pass


def on_line(prebuild: bool, run_async: bool, cpp: bool, n_partners: int, *, run_switch: bool = True, external: int = 0) -> None:
    """The ON line, once per process (first pair plan). ``run_async`` = the EFFECTIVE RUN handoff (the switch AND external seats present);
    ``run_switch`` / ``external`` name its two inputs. formhp-v100-directlane-1107: the V100 NOFLIP rule and the flip-partial rescue are gone
    (an external seat's incoming experts are LANDED before the COMMIT in the pair form too)."""
    if _SAID["on"]:
        return
    _SAID["on"] = True
    logger.info("FORMHP-SWAP-BPFIX ON: plan rule=%s for %d swapping partner(s) (V100 margin per tier), pre-build lane refusal=%s "
                "(FLLIPER_FORMHP_SWAP_PREBUILD_REFUSE), EVERY tick kind's plan on the plan thread (no inline plan, formhp-noinline-1107)=%s (FLLIPER_FORMHP_PLAN_ASYNC and TICK_PLAN_ASYNC; RUN_PLAN_ASYNC=%s, external seats=%d); "
                "FEATURE-EFFECT %s per window", "C++" if cpp else "Python", int(n_partners), "on" if prebuild else "off",
                "on" if run_async else "off", "on" if run_switch else "off", int(external), NAME)


def reset_for_tests() -> None:
    _SAID["on"] = False
