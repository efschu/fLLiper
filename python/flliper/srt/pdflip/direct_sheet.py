# SPDX-License-Identifier: Apache-2.0
"""The front's part of the way from card to card (:mod:`flliper.srt.pdflip.direct_handover`, :mod:`flliper.srt.pdflip.direct_back`): what the ranks have said becomes one sheet, the same for all of them.
Only the front knows in which order the pieces of the weights go in this change, and what every card has; so how many conversations have room is counted here. The front has no torch, so this stands
alone."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

from flliper.srt.pdflip.wake_credit import WakeCard, WakeRun, simulate

#: why nothing goes directly although there is something to hand over
NO_ROOM = "no room on a card"
#: what a stage of group P says of a conversation it has read in this phase and does not hold whole any more
ROWS_GONE, STATE_GONE = "its rows are not all on the card", "its state is not on the card"
#: what the places of the conversations are called beside the pieces of the weights
_PLACES = "their places"
#: a piece without bytes here that has to arrive all the same
_NOTHING = 1e-12

Answers = Sequence[Dict[str, Any]]


def places(items: Sequence[Dict[str, Any]]) -> int:
    """How many places these conversations fill (as :func:`flliper.srt.pdflip.direct_handover.places`)."""
    return max([0, *(int(b) for it in items for _a, b in it["path"])])


def behind_first(order: Sequence[str], tags: Optional[Sequence[str]]) -> int:
    """The place in ``order`` of the first piece of the weights that a rank has for another card (``tags``: all of these). What goes from card to card beside the weights comes right behind it on each
    of the rank's lanes: by then its places on the other side are mapped, and the weights have begun. -1, in front of all of them, where it has none."""
    mine = set(tags or ())
    return next((i for i, tag in enumerate(order) if tag in mine), -1)


def displaced(givers: Optional[Sequence[Optional[Dict[str, Any]]]]) -> Tuple[Dict[str, int], bool, str]:
    """({conversation: its tokens}, whether that is by right, in words): what group P has read in this phase and does not hold whole any more at the change, because it has given the room to others. It is by
    right where P could not hold all of it at once: more tokens than its pool has rows (one in a hundred is the reading's own), or more conversations than it has states. Else something that nobody goes on
    with stood in the way."""
    gone = {str(rid): (int(n), str(why)) for g in givers or () if g for rid, n, why in g.get("left") or () if int(n) > 0}
    if not gone:
        return {}, True, ""
    said = [g for g in givers or () if g]
    items = max((g["items"] for g in said), key=len)
    rows, states = (min((int(g[x]) for g in said if g.get(x)), default=0) for x in ("pool", "slots"))
    tokens, n = places(items) + sum(t for t, _why in gone.values()), len(items) + len(gone)
    why = {why for _t, why in gone.values()}
    by_right = tokens > rows - rows // 100 if ROWS_GONE in why else why == {STATE_GONE} and n > states
    return {rid: t for rid, (t, _why) in gone.items()}, by_right, (f"{tokens} tokens in {n} conversations go on, and group P's cards hold {rows} tokens and {states} states at once ("
                                                                  + "; ".join(f"{rid}: {why}" for rid, (_t, why) in gone.items()) + ")")


def _parcels(card: int) -> str:
    return f"the parcels of card {card}"


def change(givers: Answers, takers: Answers, order: Sequence[str], taken: Sequence[int], behind: Sequence[int]) -> Tuple[List[str], List[WakeCard]]:
    """The change with so many bytes of places on every card (``taken``) as :func:`flliper.srt.pdflip.wake_credit.simulate` has it: what goes, one behind the other, and the cards. The places are mapped at
    the beginning. The parcels of a card go behind the piece ``behind`` of the weights (-1: in front of all of them) and leave their room when every other card has come so far and this one has its
    places. As long as nobody has planned what of a piece stays on its card (``stays``), it is at most what both groups have of it."""
    whole = [_PLACES, *(_parcels(c) for c, at in enumerate(behind) if at < 0)]
    for i, tag in enumerate(order):
        whole += [tag, *(_parcels(c) for c, at in enumerate(behind) if at == i)]
    cards = []
    for c, (g, t, n) in enumerate(zip(givers, takers, taken)):
        gives, needs, stays = g["gives"], t["weights"], g.get("stays")
        cards.append(WakeCard(card=c, free_mib=float(g["free"]), floor_mib=float(g["line"]), release_mib={**gives, _parcels(c): int(g["bytes"])},
                              demand_mib={**needs, _PLACES: int(n), **{_parcels(x): _NOTHING for x in range(len(givers)) if x != c}},
                              oncard_mib={tag: min(int(gives.get(tag, 0)), int(needs.get(tag, 0))) for tag in order} if stays is None else stays))
    return whole, cards                                # (bytes, not MiB: it only compares and adds)


def through(givers: Answers, takers: Answers, order: Sequence[str], taken: Sequence[int], behind: Sequence[int]) -> WakeRun:
    """:func:`change`, played through as the ranks do it."""
    return simulate(*change(givers, takers, order, taken, behind), one_staging=True, unstaged=(_PLACES,), behind_these=[_parcels(c) for c in range(len(givers))])


def lacks(givers: Answers, takers: Answers, order: Sequence[str], n: int, behind: Sequence[int] = ()) -> str:
    """"" where the first ``n`` conversations have room on every card, beside the parcels at the beginning and beside the weights to the end; else the card, and what is missing there."""
    if any(len(g["want"]) < n for g in givers):
        return f"no more than {min(len(g['want']) for g in givers)} conversations have a place"
    taken = [int(g["want"][n - 1]) for g in givers]
    run = through(givers, takers, order, taken, behind or [-1] * len(givers))
    return "" if run.complete else "; ".join(f"card {x.card} lacks {_mib(x.deficit_mib)} MiB for {x.waker_tag}" + (f" beside {_mib(taken[x.card])} of places" if x.waker_tag != _PLACES else "")
                                             for x in run.cards if x.waker_tag and x.deficit_mib > 0) or "the change does not come to its end"


def _mib(nbytes: float) -> int:
    return -(-int(nbytes) >> 20)


def _sheet(givers: Answers, takers: Answers, order: Sequence[str], behind: Sequence[int]) -> Tuple[Optional[Dict[str, Any]], str]:
    """The answers with the largest number of conversations that every card has room for, or why it has none for a single one."""
    short = next((str(g["short"]) for g in givers if g.get("short")), "")
    n = 0 if short else next((n for n in range(len(givers[0]["items"]), 0, -1) if not lacks(givers, takers, order, n, behind)), 0)
    if n <= 0:
        return None, f"{NO_ROOM}: {short or lacks(givers, takers, order, 1, behind)}"
    taken = [int(g["want"][n - 1]) for g in givers]
    run = through(givers, takers, order, taken, behind)
    # what the weights need on this card beside the places: all that is there but what was left over when they went through (nobody there takes more than that before them)
    walks = [max(0, int(g["free"]) + int(g["bytes"]) - int(g["line"]) - p - round(x.min_headroom_mib or 0)) for g, p, x in zip(givers, taken, run.cards)]
    more = lacks(givers, takers, order, n + 1, behind) if n < len(givers[0]["items"]) else ""           # (for the log: why not one more)
    return {"givers": [{**g, "walk": w} for g, w in zip(givers, walks)], "takers": [dict(t) for t in takers], "n": n, "behind": list(behind), "lacks": more}, ""


def _in_order(givers: Answers, takers: Answers) -> bool:
    return [int(g["stage"]) for g in givers] == list(range(len(givers))) and [int(t["rank"]) for t in takers] == list(range(len(takers))) and len(givers) == len(takers)


def _alike(givers: Answers, *names: str) -> bool:
    return all(g[name] == givers[0][name] for g in givers for name in names)


def sheet_of(givers: Optional[Sequence[Optional[Dict[str, Any]]]], takers: Optional[Sequence[Optional[Dict[str, Any]]]], order: Sequence[str]) -> Tuple[Optional[Dict[str, Any]], str]:
    """The change from group P to group D: (what goes to both legs, "") or (None, why nothing goes directly). The stages have to name the same conversations, owned by the same rule. ``order``: the
    pieces of the weights as they go in this change."""
    if not givers or any(not g for g in givers):
        return None, "group P has nothing noted"
    if not takers or any(not t for t in takers):
        return None, "group D has not said how it owns its rows"
    if not _in_order(givers, takers):
        return None, "the answers do not stand in the order of the ranks"
    why = [str(g["why"]) for g in givers if g.get("why")]
    if why:
        return None, why[0]
    if not _alike(givers, "items", "crc", "cell"):
        return None, "the stages do not name the same conversations"
    if not givers[0]["items"]:
        return None, "no conversation to hand over"
    return _sheet(givers, takers, order, [-1] * len(givers))


def back_sheet_of(givers: Optional[Sequence[Optional[Dict[str, Any]]]], takers: Optional[Sequence[Optional[Dict[str, Any]]]], order: Sequence[str],
                  beside: bool = True) -> Tuple[Optional[Dict[str, Any]], str]:
    """The change from group D to group P (pdflip/direct_back.py), as :func:`sheet_of`. ``givers``: what every rank of D has packed, ``takers``: what every stage of P said it needs. The parcels of a card
    go behind the first piece of the weights that it has for another one (:func:`behind_first`), so that the weights begin first; ``beside`` False: in front of all of them."""
    if not givers or any(not g for g in givers):
        return None, "group D has nothing noted"
    if not takers or any(not t for t in takers):
        return None, "group P has not said what its stages need"
    if not _in_order(givers, takers):
        return None, "the answers do not stand in the order of the ranks"
    why = [str(g["why"]) for g in givers if g.get("why")]
    if why:
        return None, why[0]
    if not _alike(givers, "items", "crc", "cell") or any(t["cell"] != givers[0]["cell"] for t in takers):
        return None, "the ranks do not name the same conversations"
    if not givers[0]["items"]:
        return None, "no conversation to hand over"
    if not givers[0].get("owners") and not givers[0].get("short"):
        return None, "nobody says which rank holds which token"
    wants = [_wants(t, givers[0]["items"]) for t in takers]
    sheet, why = _sheet([{**g, "want": w} for g, w in zip(givers, wants)], takers, order, [behind_first(order, g.get("tags")) if beside else -1 for g in givers])
    return None if sheet is None else {"back": 1, **sheet}, why


def _wants(stage: Dict[str, Any], items: Sequence[Dict[str, Any]]) -> List[int]:
    """The most that the places of the first conversation take of this stage of P, those of the first two, and so on: every token has a row there."""
    out = []
    for k in range(1, 1 + min(len(items), len(stage["states"]))):
        rows = places(items[:k])
        if rows > int(stage["rows"]):
            break
        out.append(int(stage["bufs"]) * ((rows + 1) * int(stage["cell"]) + int(stage["granule"])) + int(stage["small"]) + int(stage["states"][k - 1]))
    return out
