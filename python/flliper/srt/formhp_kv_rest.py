# SPDX-License-Identifier: Apache-2.0
"""FORMHP-KV-REST: while nobody asks, the K/V of ONE conversation keeps its place on the card; that of all others leaves as soon as it is kept elsewhere.

The stage of the K/V (formhp_kv_elastic.scheduler_tick) followed the running requests alone. Between two questions of a conversation nobody runs, so it wanted down to the smallest behind every answer and up again with the
next question: experts out of the 5090, the index of the K/V back out of host RAM. Three clocks stood against that swing: no shrink for 30 s behind a grow, none while the last 30 s had needed more, and an idle server
kept the K/V of everybody for ten minutes before it let go of any. So they kept the place of conversations that were over, and of the one that goes on only if it came back in time.

The rule without a clock:
  * nobody runs and nobody waits: the stage is that of one conversation, the longest that lies on the card, for as long as it takes. A server with a single seat holds no less, and a conversation finds its K/V behind any pause;
  * what lies above that stage leaves as soon as it is kept elsewhere, at once. What the disk alone has is copied into host RAM first, from where it is back in a moment, and goes without a copy only where it finds no place
    there (``l2_room.keep``). It can be the end of the one conversation as well, whose pages lie high since others ran beside it: it goes where host RAM has all of what has to go, and comes back lower with its next question.
    From the disk it would take seconds: then the stage waits for it;
  * somebody comes: nothing that only rests has a claim beside him. The stage is what runs and waits, as behind the end of a request, and the pages above it leave in the thin slices beside his rounds;
  * a host that is short of RAM (below its account's floor) takes the one conversation's place too, as before.

Only for the lean stage (FORMHP-KV-STAGE-LEAN: the K/V in host RAM, its index on the card). ``FLLIPER_FORMHP_KV_REST=0``: the clocks as before.

Fremdprojekte: none taken. Basalt (MIT) keeps a session's K/V where it is until another session needs the arena; the swing guard of Kubernetes' autoscaler (a stabilization window) is the clock this replaces."""
from __future__ import annotations

import logging
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

__all__ = ["ENV", "MARK", "on", "longest", "place", "spare", "into_ram", "wakes", "tokens_of", "room_goes"]

MARK = "FORMHP-KV-REST"
ENV = "FLLIPER_FORMHP_KV_REST"
_SAID = {"n": 0}


def on() -> bool:
    """The switch (default ON), and the stage is the lean one."""
    if os.environ.get(ENV, "1").strip().lower() in ("0", "false", "off", "no"):
        return False
    from flliper.srt import formhp_kvstream_stage as _kss

    return bool(_kss.lean_active())


class Rest:
    """What the stage machine carries along while nobody runs: ``tokens`` = the place that is held, ``mark`` = what lay on the card when it was measured, ``stay`` = the stage stays where it is."""

    __slots__ = ("tokens", "mark", "stay", "short")

    def __init__(self) -> None:
        self.tokens, self.mark, self.stay, self.short = 0, None, False, False


def _of(ms: Any) -> Optional[Rest]:
    return getattr(ms, "formhp_rest", None)


def tokens_of(ms: Any) -> int:
    """The place that is held now (0: somebody runs, or nothing lies on the card)."""
    r = _of(ms)
    return 0 if r is None or r.short else int(r.tokens)


def longest(tree: Any) -> Tuple[int, List[Any]]:
    """(tokens, nodes from the first one on) of the longest conversation that lies on the card from its beginning. Host values only."""
    from flliper.srt.formhp_kv_down import _cd, _ct

    root, base = getattr(tree, "root_node", None), _ct()[0]
    best, end = 0, None
    todo = [(n, 0) for n in (getattr(root, "children", None) or {}).values()]
    while todo:
        n, before = todo.pop()
        v = getattr(_cd(n, base), "value", None)
        if v is None or getattr(n, "evicted", False):
            continue                                                    # (not on the card, and nothing behind it is)
        here = before + len(v)
        if here > best:
            best, end = here, n
        todo.extend((c, here) for c in n.children.values())
    chain: List[Any] = []
    while end is not None and end is not root:
        chain.append(end)
        end = end.parent
    return best, chain[::-1]


def _mark(tree: Any) -> Any:
    """Changes with what the tree holds on the card (its own counts, host numbers); None = it cannot be told."""
    try:
        return id(tree), int(tree.evictable_size()), int(tree.protected_size())
    except Exception:  # noqa: BLE001 -- a tree without the counts: measured at every look
        return None


def _host_short(now: Optional[float]) -> bool:
    from flliper.srt import formhp_kv_elastic as _ke

    return bool(_ke._lean_host_short(float(_ke._lean_clock()) if now is None else float(now)))


def _between(sched: Any) -> bool:
    """Somebody's pass is out, or its result not taken yet: he is in no list the census reads, and he is not gone."""
    return any(getattr(getattr(sched, name, None), "reqs", None) for name in ("cur_batch", "last_batch"))


def place(sched: Any, ms: Any, used: int, incoming: int) -> Tuple[int, bool]:
    """The scheduler's tick, before the machine's step: (the tokens the stage holds a place for, is it news). ``used`` while anybody runs or waits to run. News = a rest begins or ends, or its place goes: the machine decides at
    once, as behind a request's end, and not behind so many rounds."""
    r, asked = _of(ms), int(used) + int(incoming)
    if not on():
        return used, False
    if asked > 0:
        ms.formhp_rest, ms.formhp_asked = None, asked
        return used, r is not None                                      # (who waits and is not counted -- his K/V is being read back -- has not come yet: his place is the one that stays)
    if _between(sched):
        return (max(0, min(int(getattr(ms, "formhp_asked", 0) or 0), int(ms.stage_tokens[ms.stage]) - int(ms.air_tokens))) if r is None else tokens_of(ms)), False
    begins = r is None
    if begins:
        r = ms.formhp_rest = Rest()
    tree, was, was_short = getattr(sched, "tree_cache", None), tokens_of(ms), r.short
    mark = _mark(tree)
    if mark is None or mark != r.mark:
        n, r.mark = longest(tree)[0], mark
        # (the largest of this rest: when the end of the conversation has left for a lower place, or all of it, the place is still that of the whole; an empty cache holds none)
        r.tokens = max(r.tokens, n) if getattr(getattr(tree, "root_node", None), "children", None) else 0
    r.short = bool(r.tokens) and _host_short(None)
    top = int(ms.stage_tokens[ms.stage]) - int(ms.air_tokens)            # (it never asks for a larger stage than the one it lies in)
    held = tokens_of(ms)
    if held and not was:
        _say("nobody runs: the place of one conversation stays, %d tokens (stage %d); what lies above leaves as soon as it is kept elsewhere%s", held, int(ms.stage_tokens[ms.stage]),
             " -- the host has its RAM again" if was_short else "")
    elif was and not held:
        _say("the place of %d tokens goes: %s", was, "the host is short of RAM" if r.short else "nothing of it lies on the card any more")
    return max(0, top if r.stay and held else min(held, top)), begins or bool(was and not held)


def _say(msg: str, *args: Any) -> None:
    _SAID["n"] += 1
    n = _SAID["n"]
    if n <= 16 or (n & (n - 1)) == 0:
        logger.info("%s " + msg + " (n=%d)", MARK, *args, n)


def spare(ms: Any, tree: Any, above: Dict[int, int]) -> Dict[int, int]:
    """What may leave of ``above`` ({id(node): its tokens above the wanted stage}) while nobody runs: everybody else's, and the one conversation's end where host RAM has all of it that has to go."""
    r = _of(ms)
    if r is None or r.short or not above or not on():
        return above
    from flliper.srt.formhp_kv_down import kv_state

    chain = longest(tree)[1]
    first = next((i for i, n in enumerate(chain) if id(n) in above), None)
    if first is None or all(kv_state(n) != "l3" for n in chain[first:]):  # (a copy that is still being made is waited for by the walk itself)
        return above
    mine = {id(n) for n in chain}
    others = {k: v for k, v in above.items() if k not in mine}
    if not others and not r.stay:
        r.stay = True
        _say("the one conversation lies above its place and only the disk has a copy: the stage waits for it")
    return others


def into_ram(ms: Any) -> bool:
    """While nobody runs: does what leaves the card go into host RAM first, where only the disk has it (``formhp_kv_down._demote``)? Not where the host wants its RAM back at once."""
    r = _of(ms)
    return r is not None and not r.short and on()


def wakes(sched: Any) -> bool:
    """The gate of the idle state: the host is short of RAM while a conversation's place is held -- the tick has to look (:func:`place`)."""
    ms = getattr(sched, "_formhp_mem_sched", None)
    return tokens_of(ms) > 0 and on() and _host_short(None)


def room_goes(chain_open: bool) -> bool:
    """The room of a prompt's passes (formhp_kv_elastic._room_hold): it goes back when it is asked back, unless prompts are still being read -- and with the VRAM household also then, which knows them. Nothing is kept for a clock."""
    if not on():
        return False
    haus = getattr(sys.modules.get("flliper.srt.formhp_vram_haus"), "get", None)
    return not chain_open or (callable(haus) and haus(0) is not None)


def reset_for_tests() -> None:
    _SAID["n"] = 0
