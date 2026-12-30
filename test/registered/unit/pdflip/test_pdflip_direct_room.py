# SPDX-License-Identifier: Apache-2.0
"""How many conversations have room on every card beside the pieces of the weights, in either direction (pdflip/direct_sheet.py).

The front plays the change through with the simulation of its credit that the planner has (pdflip/wake_credit.py), which was held against the logs of real changes; ``one_staging`` is how the ranks go about
the pieces that stay on their card. Here that is compared with the change played by three sleepers and three wakers that take their steps in any order at all."""
from __future__ import annotations

import random

import pytest

from flliper.srt.pdflip import direct_sheet as DS
from flliper.srt.pdflip import wake_credit as WC
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

NAMES = [f"weights_{i}" for i in range(8)]
#: the 27B on a 5090 and two 3080s, in MiB: what a rank of D holds of each piece, what a stage of P does, and what of it stays on the card
D = [{**dict.fromkeys(NAMES, 1678), "weights_0": 1758, "weights_draft": 1284, "weights": 1218}] + [{**dict.fromkeys(NAMES, 672), "weights_0": 756, "weights_draft": 606, "weights": 1218}] * 2
P = [{**dict.fromkeys(NAMES[1:5], 2918), "weights_0": 2988, "weights_5": 1460, "weights": 1216}, {"weights_5": 1590, "weights_6": 2562, "weights": 14},
     {"weights_6": 488, "weights_7": 2918, "weights_draft": 2194, "weights": 2428}]
STAYS = [{**dict.fromkeys(NAMES[:5], 1656), "weights_5": 829, "weights": 404}, {"weights_5": 313, "weights_6": 550}, {"weights_6": 76, "weights_7": 626, "weights_draft": 463, "weights": 808}]
TO_D = [f"weights{x}" for x in ("_6", "_0", "_7", "_1", "_draft", "_2", "_3", "_4", "_5", "")]
TO_P = [f"weights{x}" for x in ("_0", "_6", "_7", "_1", "_2", "_3", "_4", "_5", "_draft", "")]
#: driver-free MiB behind the release of the pool, as they were read on these cards
FREE = {"to group D": (10952, 12934, 8846), "to group P": (12342, 9842, 9624)}
MIB = 1 << 20


def said(way, line=400, parcels=(0, 0, 0), stays=STAYS, want=((0,),) * 3, free=None):
    """What the group that falls asleep says behind the release of its pool, and what the other one said before."""
    b = lambda d: {k: v * MIB for k, v in d.items()}  # noqa: E731
    gives, needs = (P, D) if way == "to group D" else (D, P)
    free = free or FREE[way]
    givers = [{"stage": c, "items": [{"path": [[0, 10 * (i + 1)]]} for i in range(len(want[c]))], "crc": 7, "cell": 64, "why": "", "short": "", "free": (free[c] - parcels[c]) * MIB, "line": line * MIB,
               "bytes": parcels[c] * MIB, "gives": b(gives[c]), "stays": None if stays is None else b(stays[c]), "want": [n * MIB for n in want[c]]} for c in range(3)]
    return givers, [{"rank": c, "weights": b(needs[c])} for c in range(3)]


def played(order, cards, unstaged, rng):
    """The change step by step, whoever can take one drawn by lot. -> (did it end, the fewest bytes above the line on each card).

    A waker maps its next piece when the card has the room and the staging's as well, unless that stands already. A sleeper puts what stays on its card into the staging, which stands from the first of
    these pieces to the last, once the waker there has taken the one before; it gives the piece up when that is done and every other card it goes to has mapped its own."""
    n = range(len(cards))
    gives, needs, stays = [c.release_mib for c in cards], [c.demand_mib for c in cards], [c.oncard_mib for c in cards]
    free = [c.free_mib - c.floor_mib for c in cards]
    least, mapped, gone = list(free), [0 for _ in n], [0 for _ in n]
    shares = [[i for i, t in enumerate(order) if stays[c].get(t, 0)] for c in n]
    most, stands, laid = [max([0, *stays[c].values()]) for c in n], [False for _ in n], [set() for _ in n]
    parcels = {t for t in order if t.startswith("the parcels")}

    def steps():
        for c in n:
            if mapped[c] < len(order):
                t = order[mapped[c]]
                owed = 0 if stands[c] or t in unstaged or all(i in laid[c] for i in shares[c]) else most[c]
                if free[c] - owed >= needs[c].get(t, 0) - 1e-9 or needs[c].get(t, 0) < 1e-9:           # (what only has to arrive needs no room)
                    yield "map", c
            if gone[c] < len(order):
                i, t = gone[c], order[gone[c]]
                if i in shares[c] and i not in laid[c]:
                    if all(j < mapped[c] for j in shares[c] if j < i) and (stands[c] or free[c] >= most[c] - 1e-9):
                        yield "lay", c
                elif t in parcels and not mapped[c]:                                                  # its own parcel is copied into the places as well
                    pass
                elif not gives[c].get(t, 0) or all(mapped[r] > i for r in n if r != c and needs[r].get(t, 0)):
                    yield "give up", c
            if stands[c] and all(i in laid[c] and mapped[c] > i for i in shares[c]):
                yield "free the staging", c

    while True:
        can = list(steps())
        if not can:
            return all(m == g == len(order) for m, g in zip(mapped, gone)), least
        what, c = rng.choice(can)
        if what == "map":
            free[c] -= needs[c].get(order[mapped[c]], 0)
            mapped[c] += 1
        elif what == "lay":
            if not stands[c]:
                free[c], stands[c] = free[c] - most[c], True
            laid[c].add(gone[c])
        elif what == "give up":
            free[c] += gives[c].get(order[gone[c]], 0)
            gone[c] += 1
        else:
            free[c], stands[c], shares[c] = free[c] + most[c], False, []
        least[c] = min(least[c], free[c])


def simulated(whole, cards):
    return WC.simulate(whole, cards, one_staging=True, unstaged=whole[:1], behind_these=[t for t in whole if t.startswith("the parcels")])


@pytest.mark.parametrize("way, order, behind, least", [("to group D", TO_D, (-1, -1, -1), 2586), ("to group P", TO_P, (1, 0, 0), 4490)])
def test_the_27b_on_its_tightest_card(way, order, behind, least):
    """What the 5090 has to have free for the weights alone, and how much of it goes to the places."""
    rng, room = random.Random(2), FREE[way][0] - 400 - least
    for places, ends in ((room, True), (room + 1, False)):
        whole, cards = DS.change(*said(way), order, [places * MIB, 0, 0], behind)
        assert simulated(whole, cards).complete is ends
        assert all(played(whole, cards, whole[:1], rng)[0] is ends for _ in range(100))


def test_what_goes_through_there_ends_in_whatever_order_the_steps_come():
    rng, ended, stuck, waited = random.Random(1), 0, 0, 0
    for i in range(4000):
        order = [f"w{k}" for k in range(rng.randrange(1, 8))]
        some = lambda most, often: {t: rng.randrange(1, most) for t in order if rng.random() < often}  # noqa: E731
        gives, needs = ([some(60, rng.choice((0.4, 0.9))) for _ in range(3)] for _ in range(2))
        stays = [{t: rng.randrange(0, 1 + min(g.get(t, 0), n.get(t, 0))) for t in order} for g, n in zip(gives, needs)]
        free, parcels = [rng.randrange(40, 200) for _ in range(3)], [rng.randrange(0, 40) for _ in range(3)]
        behind = [rng.randrange(-1, len(order)) for _ in range(3)]
        givers = [{"gives": g, "stays": s, "free": f - p, "line": 0, "bytes": p} for g, s, f, p in zip(gives, stays, free, parcels)]
        whole, cards = DS.change(givers, [{"weights": n} for n in needs], order, [rng.randrange(0, 40) for _ in range(3)], behind)
        if simulated(whole, cards).complete:
            for _ in range(5):
                end, least = played(whole, cards, whole[:1], rng)
                assert end and min(least) >= -1e-3, (i, whole, cards)
            ended += 1
            waited += any(c.free_mib < sum(c.demand_mib.values()) - sum(c.release_mib.values()) + max([0, *c.oncard_mib.values()]) for c in cards)
        else:
            stuck += not played(whole, cards, whole[:1], rng)[0]
    assert ended > 500 and stuck > 500, (ended, stuck, waited)


# -- what the front does with it ----------------------------------------------------------------------------------------------------------------------------------------------------------
def test_a_card_that_gets_nothing_needs_no_room():
    """Somebody has left it with less than it is to keep free. It takes no places and no weights in this change, only the word that the others' parcels have gone."""
    givers, takers = said("to group D", free=(10952, 300, 8846), want=((500,), (0,), (500,)))
    givers[1].update(gives={}, stays={})
    takers[1]["weights"] = {}
    sheet, why = DS.sheet_of(givers, takers, TO_D)
    assert why == "" and sheet["n"] == 1
    givers[1]["want"] = [MIB]
    assert DS.sheet_of(givers, takers, TO_D) == (None, "no room on a card: card 1 lacks 101 MiB for their places")


def test_as_many_conversations_as_every_card_can_take():
    want = ((500, 2000, 9000),) * 3
    givers, takers = said("to group D", parcels=(800, 160, 200), want=want)
    sheet, why = DS.sheet_of(givers, takers, TO_D)
    assert why == "" and sheet["n"] == 2 and sheet["behind"] == [-1] * 3 and [g["want"] for g in sheet["givers"]] == [g["want"] for g in givers]
    assert "card 0 lacks" in sheet["lacks"] and "for their places" in sheet["lacks"] and sheet["lacks"] == DS.lacks(givers, takers, TO_D, 3)
    assert "no more than 3 conversations" in DS.lacks(givers, takers, TO_D, 4)
    room = FREE["to group D"][0] - 400 - 2586                                                        # behind the parcels: all but what the weights need and what stays free
    for places, n in ((room, 2), (room + 1, 1)):
        givers, takers = said("to group D", want=((500, places), (0, 0), (0, 0)))
        got, _why = DS.sheet_of(givers, takers, TO_D)
        assert got["n"] == n and (got["lacks"] == "") is (n == 2), places
    assert "card 0 lacks 1 MiB for weights_" in got["lacks"] and f"beside {room + 1} of places" in got["lacks"]
    givers, takers = said("to group D", want=((500,),) * 3, free=(3000, *FREE["to group D"][1:]))
    assert DS.sheet_of(givers, takers, TO_D) == (None, f"{DS.NO_ROOM}: {DS.lacks(givers, takers, TO_D, 1)}")


def test_beside_the_parcels_at_the_beginning():
    givers, takers = said("to group D", parcels=(6000, 0, 0), want=((4552, 4553), (0, 0), (0, 0)))    # 10 952 - 6 000 - 400
    got, _why = DS.sheet_of(givers, takers, TO_D)
    assert got["n"] == 1 and got["lacks"] == "card 0 lacks 1 MiB for their places"


def test_on_the_way_back_the_parcels_stand_until_the_weights_have_begun():
    """They go behind the first piece that the card has for another one: until then P's places and its first pieces have to find their room beside them."""
    def back(rows, beside, parcels=5000):
        givers, takers = said("to group P", parcels=(parcels, 0, 0), want=((0,),) * 3)
        givers = [{**g, "owners": "x", "tags": TO_P[1:] if g["stage"] == 0 else TO_P, "items": [{"path": [[0, rows]]}]} for g in givers]
        takers = [{**t, "cell": 64, "granule": 0, "bufs": MIB // 64, "small": 0, "states": [0], "rows": 10 ** 6} for t in takers]
        return givers, takers, DS.back_sheet_of(givers, takers, TO_P, beside)
    rng, most = random.Random(3), {}
    for beside, behind in ((True, [1, 0, 0]), (False, [-1, -1, -1])):
        most[beside] = _most(lambda n: back(n, beside)[2][0] is not None, 0, 12000)
        givers, takers, (got, why) = back(most[beside], beside)
        assert why == "" and got["back"] == 1 and got["n"] == 1 and got["behind"] == behind and got["givers"][0]["want"] == [(most[beside] + 1) * MIB]          # (a row more than the tokens)
        for more in (0, 1):
            whole, cards = DS.change(givers, takers, TO_P, [(most[beside] + 1 + more) * MIB] * 3, behind)
            assert all(played(whole, cards, whole[:1], rng)[0] for _ in range(50)) is (more == 0), (beside, more)
        assert back(most[beside] + 1, beside)[2][1].startswith(f"{DS.NO_ROOM}: card ")
    assert most[True] < most[False], "in front of the weights they stand in nobody's way"
    assert back(10 ** 6 + 1, True)[2] == (None, f"{DS.NO_ROOM}: no more than 0 conversations have a place")


def _most(goes, lo, hi):
    """The largest number with which it goes: it goes with ``lo``, and not with ``hi``."""
    assert goes(lo) and not goes(hi)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        lo, hi = (mid, hi) if goes(mid) else (lo, mid)
    return lo


def test_a_little_less_room_as_long_as_nobody_has_planned_what_stays():
    known, unknown = (max(x for x in range(4000, 9000, 50) if DS.lacks(*said("to group D", stays=s, want=((x,), (0,), (0,))), TO_D, 1) == "") for s in (STAYS, None))
    assert 0 <= known - unknown <= 700


def test_what_may_be_taken_early_is_what_was_left_over():
    """``walk``, which the wakers go by for what they take before the weights: with so much less on the card from the beginning the change still ends, and nobody waits longer."""
    givers, takers = said("to group D", parcels=(800, 160, 200), want=((500, 2000, 9000),) * 3)
    sheet, _ = DS.sheet_of(givers, takers, TO_D)
    places = [g["want"][1] for g in givers]
    before = DS.through(givers, takers, TO_D, places, [-1] * 3)
    early = [g["free"] + g["bytes"] - g["line"] - n - g["walk"] for g, n in zip(sheet["givers"], places)]
    assert all(x > 0 for x in early) and early[0] < 2000 * MIB
    behind = DS.through(givers, takers, TO_D, [n + x for n, x in zip(places, early)], [-1] * 3)
    assert behind.complete and [round(x.min_headroom_mib) for x in behind.cards] == [0] * 3 and [x.min_headroom_tag for x in behind.cards] == [x.min_headroom_tag for x in before.cards]


def test_nothing_goes_where_the_ranks_do_not_agree():
    givers, takers = said("to group P", want=((0,),) * 3)
    givers = [{**g, "owners": "x", "tags": []} for g in givers]
    takers = [{**t, "cell": 64, "granule": 0, "bufs": 1, "small": 0, "states": [0], "rows": 100} for t in takers]
    of = lambda g, t: DS.back_sheet_of(g, t, TO_P)  # noqa: E731
    assert of(givers, takers)[0]["n"] == 1 and of(givers, takers)[0]["behind"] == [-1] * 3
    for g, t, why in ((None, takers, "group D has nothing noted"), ([givers[0], None, givers[2]], takers, "group D has nothing noted"), (givers, None, "group P has not said"),
                      (givers, [takers[0], None, takers[2]], "group P has not said"), (givers[::-1], takers, "in the order of the ranks"), (givers, takers[:2], "in the order of the ranks"),
                      ([givers[0], {**givers[1], "crc": 1}, givers[2]], takers, "the same conversations"), (givers, [{**takers[0], "cell": 1}, *takers[1:]], "the same conversations"),
                      ([givers[0], {**givers[1], "why": "no direct lane"}, givers[2]], takers, "no direct lane"), ([{**g, "items": []} for g in givers], takers, "no conversation"),
                      ([{**givers[0], "owners": ""}, *givers[1:]], takers, "which rank holds which token"), ([givers[0], {**givers[1], "short": "not one table"}, givers[2]], takers, "no room on a card: not one table")):
        got, said_ = of(g, t)
        assert got is None and why in said_, (why, said_)
