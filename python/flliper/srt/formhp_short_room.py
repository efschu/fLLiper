# SPDX-License-Identifier: Apache-2.0
"""nemochonk-422b-1225 (FORMHP-SHORT-ROOM): a short prompt pass runs beside the expert rows a decode is lent, instead of having them given back in front of it.

WHAT WAS SEEN (422B, short questions of several sessions). In front of 10 of 29 passes of 67 to 1 367 new rows lent levels went back: 47 to 640 ms each, 218 in the mean, on the
scheduler's thread. Two reasons:

  * the plan line. 1 024 MiB had to stay free beside the pass, whatever it takes. The gigabyte is a planning target, soft while the server runs; hard is the physical line;
  * what the passes before left in torch's cache was not counted. A short pass takes its buffers from there again: the driver gave 0 to 4 MiB for seven passes of 67 to 336 rows, 60 for one of 850,
    where one of the kind had run before, and 864 to 1 872 where the cache had just gone back. 6 of the 10 give-backs were for passes that then took nothing.

THE RULE, for a pass that runs outside the pass pool (fewer than ``formhp_chunk_fit.MIN_SAMPLE_ROWS`` rows, no pool kept): the driver has to give the chunk fit's price less what lies in the cache from
such passes, and beside it stay the physical line and what the user keeps free for others. Levels go back only for what is missing then. A pass that takes more than was asked for it is named, and the
next ones are priced by so much more: a price that was short, no reserve. What lies in the cache is bytes the card has: should a block not fit, the allocator gives the unused ones back and asks
again. The exchange's staging room is not kept free beside the pass: that staging takes nothing below 512 free MiB by its own rule (``formhp_swap_cascade.SWAP_HARD_MIB``). A lend GROWS as before,
up to the plan line.

One ``FORMHP-SHORT-ROOM`` line a short pass. ``FLLIPER_FORMHP_PF_SHORT_ROOM=0`` (read at every question, also from the switch file) = the plan line, nothing counted, as before."""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, NamedTuple, Optional, Tuple

logger = logging.getLogger(__name__)

MARK = "FORMHP-SHORT-ROOM"
ENV = "FLLIPER_FORMHP_PF_SHORT_ROOM"
MIB = float(1 << 20)
#: what a pass may take although as much lies in the cache: blocks of another size than its own (the most seen: 60 MiB, 850 rows behind one of 67)
MISFIT_MIB = 64.0


class Ask(NamedTuple):
    """What one short pass needs of the card."""

    rows: int
    need_mib: float        # the chunk fit's price
    net_mib: float         # .. less what lies in torch's cache for it, and by how much such a price was short before: what the driver has to give
    warm_mib: float
    rest_mib: float        # what stays free beside it


#: the last short pass looked at, the most one held at its highest point since memory last went back to the driver (bytes, its K/V staging apart), the count of returned bytes and what was in use then
_WARM: Dict[str, int] = {"id": 0, "take": 0, "freed": -1, "live": 0}
#: the most a short pass of this run took beyond what was asked for it: by so much its price was short
_OVER: Dict[str, float] = {"mib": 0.0, "n": 0}
#: the pass that was decided (rows, MiB of its hold) and the one that launched (rows, MiB asked of the driver; ``ring_in``: the experts of host RAM it brings are in its price)
_DECIDED: Dict[str, float] = {"rows": 0, "mib": -1.0}
_LAUNCHED: Dict[str, Any] = {"rows": 0, "net": None, "took": None, "ring_in": False}
#: levels of lent expert rows that went back in front of short passes, and in front of how many of them
_BACK: Dict[str, int] = {"levels": 0, "passes": 0}
#: the pass that went without a decision (FORMHP-SHORT-REST) and has not launched: (rows, MiB it takes at the most)
_REST: Dict[str, Any] = {"pass": None}


def on() -> bool:
    return str(os.environ.get(ENV, "") or "1").strip().lower() not in ("0", "false", "off", "no")


def cache_stats() -> Optional[Tuple[int, int, int]]:
    """(reserved, allocated, given back to the driver since the start) of torch's cache on this card, bytes; None off a card."""
    try:
        import torch

        if not torch.cuda.is_available():
            return None
        st = torch.cuda.memory_stats_as_nested_dict()
        return int(st["reserved_bytes"]["all"]["current"]), int(st["allocated_bytes"]["all"]["current"]), int(st["reserved_bytes"]["all"]["freed"])
    except Exception:  # noqa: BLE001 -- another allocator, a stand-in: nothing is counted
        return None


def _learn() -> None:
    """The short pass that ended since the last look (``formhp_pfpool.small_pass_reading``): what it held, and whether it took more of the driver than was asked for it."""
    from flliper.srt import formhp_pfpool as _pp

    rd = _pp.small_pass_reading()
    if rd is None or int(rd["id"]) == _WARM["id"]:
        return
    ring = int(rd.get("ring", 0))                # (experts of host RAM of a pass whose price knows nothing of them: formhp_chunk_fit.short_stage gave them what was over; ``ring_drawn`` of it came from the driver, the rest out of
    #                                              torch's cache)
    held, freed = max(0, int(rd["peak_alloc"]) - int(rd["base_alloc"]) - int(rd.get("staged", 0)) - ring), int(rd.get("freed", -1))
    _WARM.update(id=int(rd["id"]), take=max(held, _WARM["take"] if 0 <= freed == _WARM["freed"] else 0), freed=freed, live=int(rd.get("live", 0)))
    drawn = 0 if _LAUNCHED["ring_in"] else int(rd.get("ring_drawn", ring))
    took, asked = max(0, int(rd["peak_res"]) - int(rd["base_res"]) - drawn) / MIB, _LAUNCHED["net"]
    if asked is None or int(rd["rows"]) != int(_LAUNCHED["rows"]):
        return
    _LAUNCHED.update(net=None, took=(took, float(asked)))
    if took - float(asked) > _OVER["mib"] + 0.5:
        _OVER["mib"], _OVER["n"] = took - float(asked), _OVER["n"] + 1
        logger.warning("%s a pass of %d rows took %.0f MiB of the driver, %.0f were asked for it: its price was short, the next ones are asked %.0f MiB more (no. %d)", MARK, int(rd["rows"]), took,
                       float(asked), _OVER["mib"], int(_OVER["n"]))


def warm_bytes() -> int:
    """What lies in torch's cache from the short passes before: the most one of them held, less every byte that went back to the driver or came into use since, never more than lies there unused."""
    _learn()
    now = cache_stats()
    if now is None or _WARM["freed"] < 0:
        return 0
    reserved, allocated, freed = now
    return max(0, min(reserved - allocated, _WARM["take"] - (freed - _WARM["freed"]) - max(0, allocated - _WARM["live"])))


def over_mib() -> float:
    """By how much the price of such a pass was short before, the most in this run: every :class:`Ask` has it on top."""
    return float(_OVER["mib"])


def rest_mib() -> float:
    """What stays free beside a short pass whose price is taken off already."""
    from flliper.srt import formhp_chunk_fit as _cf

    return float(_cf.NEAR_OOM_MIB + _cf.lend_keep_oom_step_mib()) + (_cf.user_reserve_bytes() + _cf.side_transient_bytes()[0]) / MIB


def ask(rows: Optional[int], need_mib: Optional[float]) -> Optional[Ask]:
    """The question of a pass of ``rows`` rows priced ``need_mib``; None = the plan line's rule (switched off, no price, a wide pass, one inside the kept pass pool). Never raises."""
    try:
        from flliper.srt import formhp_chunk_fit as _cf
        from flliper.srt import formhp_pfpool as _pp

        if rows is None or need_mib is None or not on() or not 0 < int(rows) < int(_cf.MIN_SAMPLE_ROWS) or _pp.pool_pass_rows(int(rows)):
            return None
        need, warm = max(0.0, float(need_mib)), warm_bytes() / MIB
        stage = min(need, _cf._kv_staging(int(rows)) / MIB)          # a copy of the conversation so far: longer each time, so the last one's block does not take it
        net = need if warm <= 0.0 else min(need, max(0.0, need - stage - warm) + stage + MISFIT_MIB)
        return Ask(int(rows), need, net + _OVER["mib"], warm, rest_mib())
    except Exception as exc:  # noqa: BLE001 -- the plan line, by name
        if not _OVER.get("failed"):
            _OVER["failed"] = 1.0
            logger.warning("%s the question failed (%s: %s): the plan line decides (said once)", MARK, type(exc).__name__, exc)
        return None


def note_decided(rows: int, hold_mib: float) -> None:
    """The chunk fit's decision: the rows the pass carries and what is held for them."""
    _REST["pass"] = None
    _DECIDED.update(rows=int(rows), mib=float(hold_mib))


def decided(need_mib: Optional[float]) -> Optional[Ask]:
    """:func:`ask` for the pass that was decided, if ``need_mib`` is its hold."""
    return ask(int(_DECIDED["rows"]), need_mib) if need_mib is not None and abs(float(need_mib) - _DECIDED["mib"]) < 0.5 else None


def note_rest(rows: int, need_mib: float) -> None:
    """A pass goes without a decision (``formhp_scheduler_hooks.short_rest_width``): nothing is held for it, its need is known all the same. Without it every lent level went back in front of such a
    pass, "a pass of ? MiB": DeepSeek-V4.1, 36 rows of 123 MiB with 536 free, 280 experts off the 5090, and the answer behind it began at 42 tokens a second instead of 77."""
    _REST["pass"] = (int(rows), float(need_mib))


def take_rest() -> Optional[Tuple[int, float]]:
    """(rows, MiB) of the pass that went without a decision, asked for once: at its launch."""
    was, _REST["pass"] = _REST["pass"], None
    return was


def launch(a: Ask, stay: int, line_stay: int, lent: int) -> None:
    """A short pass launches: ``stay`` of ``lent`` levels may stay beside it, ``line_stay`` by the plan line. The line, and what the pass will be held against."""
    from flliper.srt import formhp_chunk_fit as _cf

    was, _LAUNCHED["took"] = _LAUNCHED["took"], None
    # 422b-1229: only a pass priced by what the last short ones took has those experts beside its price (formhp_chunk_fit.short_stage); by the formula they are in it, and what it takes beyond that is a price that was short
    _LAUNCHED.update(rows=a.rows, net=a.net_mib, ring_in=_cf.short_pass_bytes(a.rows) is None)
    back = lent - min(stay, lent)
    if back > 0:
        _BACK["levels"], _BACK["passes"] = _BACK["levels"] + back, _BACK["passes"] + 1
    logger.info("%s rows=%d priced=%.0f MiB in_cache=%.0f driver=%.0f stay_free=%.0f levels=%d of %d stay (plan line: %d)%s | so far %s; %d levels (a row a layer each) went back in front of %d passes (a short pass beside lent expert rows: in_cache = "
                "what the short passes before left in torch's cache, driver = what the card has to give then; %s=0 = the plan line decides, nothing is counted)", MARK, a.rows, a.need_mib, a.warm_mib, a.net_mib, a.rest_mib,
                min(stay, lent), lent, min(line_stay, lent), "" if was is None else f" last_pass_took={was[0]:.0f} of {was[1]:.0f}", _cf.short_stages_text(), _BACK["levels"], _BACK["passes"], ENV)


def reset_for_tests() -> None:
    _WARM.update(id=0, take=0, freed=-1, live=0)
    _OVER.clear()
    _OVER.update(mib=0.0, n=0)
    _DECIDED.update(rows=0, mib=-1.0)
    _REST["pass"] = None
    _LAUNCHED.update(rows=0, net=None, took=None, ring_in=False)
    _BACK.update(levels=0, passes=0)
