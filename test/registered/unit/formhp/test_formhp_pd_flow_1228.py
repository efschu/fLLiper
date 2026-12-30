# SPDX-License-Identifier: Apache-2.0
"""FORMHP-PD, the plan of a line (``formhp_pd_plan.flow``, ``lines``, ``best_line``): a prompt's walk through cards with one place each, and the cut and width it finds by the cards' rates."""

import random

import pytest

from flliper.srt import formhp_pd_plan as P
from flliper.srt.formhp_pd_line import split
from flliper.srt.formhp_pd_stage import turns

CUT = P.runs([0, 0, 0, 3, 1, 1, 1, 1, 0, 4, 2, 2, 2, 2, 0, 0, 0, 0, 0, 0])


def walk(cut, ms, pieces, over=0.0, **k):
    return P.flow(cut, [[ms[s.rank] * (s.end - s.first) for s in cut] for _ in range(pieces)], [over] * len(cut), **k)


def test_one_card_alone_and_one_piece_alone():
    assert walk(P.runs([0] * 20), {0: 10.0}, 7) == (1400.0, {0: 1400.0})
    ms = {0: 200.0, 1: 530.0, 2: 540.0, 3: 560.0, 4: 570.0}
    took, work = walk(CUT, ms, 1, over=50.0)
    assert took == pytest.approx(10 * 200 + 4 * 530 + 4 * 540 + 560 + 570 + 6 * 50) and work == {0: 2000.0, 1: 2120.0, 2: 2160.0, 3: 560.0, 4: 570.0}


def test_the_walk_goes_by_the_cards_own_order():
    """The rule every card computes by (``formhp_pd_stage.turns``) and the plan's are one."""
    for cut in (CUT, P.runs([0, 1, 2, 0, 3, 0]), P.runs([0, 0, 1, 1, 0])):
        for lag in (0, 1, 2, 3):
            at = P.beats(cut, 0, lag)
            for r in {s.rank for s in cut}:
                assert turns(cut, 9, r, lag=lag) == sorted(((k, s) for k in range(9) for s, seg in enumerate(cut) if seg.rank == r), key=lambda t: (t[0] + at[t[1]], -t[1]))
                assert not r or turns(cut, 9, r, lag=lag) == turns(cut, 9, r)
    assert P.beats(MORE) == [0, 0, 1, 2, 2, 3, 3, 4] and P.beats(MORE, 0, 0b101) == [0, 0, 1, 3, 3, 4, 4, 6]


def test_a_line_never_stands_still_and_is_no_faster_than_its_busiest_card():
    rng = random.Random(5)
    for _ in range(300):
        owner, cards = [0], [1, 2, 3, 4]
        rng.shuffle(cards)
        for c in cards[: rng.randrange(1, 5)]:
            owner += [c] * rng.randrange(1, 5) + [0] * rng.randrange(0, 4)
        cut, n = P.runs(owner + [0]), rng.randrange(1, 12)
        ms = {c: rng.uniform(1, 50) for c in range(5)}
        took, work = walk(cut, ms, n, rng.uniform(0, 5), hold=rng.randrange(2), alone=(3, 4) if rng.random() < 0.5 else ())
        assert took >= max(work.values()) - 1e-6 and took >= sum(ms[s.rank] * (s.end - s.first) for s in cut) - 1e-6
    with pytest.raises(RuntimeError, match="stands still"):                                   # (the prompt's state ends on home: a last card without a next one keeps its piece)
        walk(P.runs([0, 0, 1, 1]), {0: 1.0, 1: 1.0}, 3)


def test_two_cards_that_must_not_compute_at_once():
    cut = P.runs([0, 3, 0, 4, 0])
    ms = {0: 1.0, 3: 100.0, 4: 100.0}
    both, one = walk(cut, ms, 12)[0], walk(cut, ms, 12, alone=(3, 4))[0]
    assert both < 1.2 * 12 * 100 + 200 and one > 1.9 * 12 * 100


MORE = P.runs([0, 0, 0, 3, 3, 4, 4, 4, 0, 1, 1, 1, 1, 0, 0, 2, 2, 2, 0, 0])


def test_a_second_place_lets_home_do_something_else():
    """A partner card that is still at a piece holds home up where home's next segment is that piece's. With a second place there home takes it a beat later, and the next piece has come meanwhile."""
    ms = {0: 330.0, 1: 775.0, 2: 797.0, 3: 777.0, 4: 777.0}
    busy, over = [[ms[s.rank] * (s.end - s.first) for s in MORE] for _ in range(11)], [60.0] * len(MORE)
    one, two = P.with_lag(MORE, busy, over), P.with_lag(MORE, busy, over, places=2)
    assert one[2] == 0 and two[2] > 0 and two[0] < 0.9 * one[0] and one[1] == two[1]
    assert P.with_lag(MORE, busy, over, places=2)[0] <= P.flow(MORE, busy, over, places=2)[0] <= P.flow(MORE, busy, over)[0]


def test_whether_a_line_stands_still_goes_by_order_and_places_alone():
    """Whatever the cards' times are: the lag the plan has walked once with its own times holds for the times the cards really take."""
    rng = random.Random(7)
    for _ in range(120):
        owner, cards = [0], [1, 2, 3, 4]
        rng.shuffle(cards)
        for c in cards[: rng.randrange(1, 5)]:
            owner += [c] * rng.randrange(1, 4) + [0] * rng.randrange(0, 3)
        cut, n, places, hold = P.runs(owner + [0]), rng.randrange(1, 9), rng.randrange(1, 4), rng.randrange(2)
        chains = sum(x.rank != 0 and y.rank == 0 for x, y in zip(cut, cut[1:]))
        for lag in range(1 << chains):
            stands = set()
            for _t in range(4):
                busy = [[rng.choice((0.1, 1.0, 50.0)) * rng.random() for _s in cut] for _k in range(n)]
                try:
                    P.flow(cut, busy, [rng.random()] * len(cut), 0, hold, (), places, lag)
                    stands.add(False)
                except RuntimeError:
                    stands.add(True)
            assert len(stands) == 1 and (lag or stands == {False}), (cut, n, places, hold, lag)


def the_model():
    kinds = ["window"] * 2 + ["source" if b in (2, 8, 14) else "reads" for b in range(2, 20)]
    blocks = tuple(P.Block(384, 6, k, only=(0,) if k != "reads" else ()) for k in kinds)
    return P.Model(blocks, 11_100_000, 43184, 31000, tail=2549, unit=2)


def machine(v100=True):
    cards = [P.Card(0, "5090", 0, 26.0), P.Card(1, "3080", 0, 20.4), P.Card(2, "3080", 0, 13.3), P.Card(3, "v100", 0, 13.3, stage=v100), P.Card(4, "v100", 0, 13.3, stage=v100)]
    held = {(r, b): n for b in range(20) for r, n in ((0, 19), (1, 41), (2, 41), (3, 33), (4, 33))}
    return P.Machine(tuple(cards), 28.0, held, {(a, b): 12.0 for a in range(5) for b in range(5) if a != b})


def rates(v100=1.0):
    us = lambda some, f=1.0: [(r, f * t / r) for r, t in some]                                # noqa: E731
    dense = {("5090", k): [(8192, 8.192 * ms), (32768, 32.768 * ms)] for k, ms in (("window", 3.2), ("reads", 4.3), ("source", 4.6))}
    dense.update({("3080", "reads"): [(2048, 22), (8192, 81), (16384, 169), (24576, 257)], ("v100", "reads"): [(n, v100 * t) for n, t in ((2048, 22), (8192, 83), (16384, 170), (24576, 256))]})
    experts = {"5090": us(((64, 198), (256, 264), (512, 352))), "3080": us(((32, 282), (128, 404), (256, 554), (384, 705))), "v100": us(((32, 411), (128, 527), (256, 652), (384, 788)), v100)}
    return P.Rates(dense, experts, {("5090", "source"): 0.035})


WIDTHS = (12288, 16384, 20480, 25088)


def find(whole, m=None, r=None, **k):
    return P.best_line(the_model(), m or machine(), r or rates(), 0, lambda w: split(0, whole, w, 2, 2549), WIDTHS, (3, 4), **k)


def test_the_plan_finds_a_line_at_least_as_fast_as_the_first_one():
    for whole in (100962, 357503):
        p, first = find(whole), find(whole, only=CUT)
        assert p.seconds <= first.seconds and p.width in range(12000, 25089)
        assert p.cut[0].rank == p.cut[-1].rank == 0 and p.cut[-1].end == 20
        own = [s for s in p.cut if s.rank]
        assert sorted(s.rank for s in own) == [1, 2, 3, 4]                                    # (every card computes blocks of its own)
        assert all(the_model().blocks[b].kind == "reads" for s in own for b in range(s.first, s.end))
    assert 35 < find(357503, only=CUT).seconds < 55


def test_a_slower_card_gets_less_and_a_card_that_computes_nothing_nothing():
    size = lambda p, r: sum(s.end - s.first for s in p.cut if s.rank == r)                    # noqa: E731
    quick, slow = find(357503), find(357503, r=rates(3.0))
    assert size(slow, 3) + size(slow, 4) <= size(quick, 3) + size(quick, 4) and slow.seconds >= quick.seconds
    without = find(357503, m=machine(v100=False))
    assert {s.rank for s in without.cut} == {0, 1, 2}


def test_a_cards_turn_is_what_it_computes_and_what_it_waits_for():
    """The longer of the two; of a card whose experts' way has been measured, some of the other as well where both are about as long. So a piece of half the tokens does not take half the time."""
    plain, known = P.Rates({}, {}), P.Rates({}, {}, slow={"5090": 2.0})
    assert plain.turn("5090", 3.0, 2.0) == known.turn("3080", 3.0, 2.0) == 3.0 and plain.turn("5090", 1.0, 2.0) == 2.0
    assert 3000 < known.turn("5090", 3000.0, 1000.0) < 3200 and abs(known.turn("5090", 2000.0, 1000.0) / 2000 - 2 ** 0.25) < 1e-9 and 2000 < known.turn("5090", 1000.0, 1000.0) < 2050
    was = known.turn("5090", 3000.0, 1000.0)
    known.scale["5090"] = 0.5                                # (what a prompt teaches holds for all of a turn: ``compute`` has it already)
    assert abs(known.turn("5090", 1500.0, 1000.0) / (0.5 * was) - 1) < 1e-9


def test_what_home_stands_for_in_front_of_its_first_piece_counts():
    was, now = find(357503, only=CUT), find(357503, only=CUT, start=lambda n: n / 32.0)
    assert 0.3 < now.seconds - was.seconds < 1.2 and now.width <= 25088
    if now.parts["asked"] == was.parts["asked"]:             # (it is no part of what the card computes: that is what a prompt is held against)
        assert abs(now.parts["card0_s"] - was.parts["card0_s"]) < 1e-9


def test_no_single_prompt_moves_the_rates():
    r = P.Rates({}, {})
    r.scale["3080"] = 1.2
    said = []
    for took in (300.0, 100.0, 90.0, 110.0, 100.0, 500.0, 100.0):
        r.note("3080", 100.0, took)
        said.append(round(r.scale["3080"], 3))
    assert said == [1.2] * 7                                 # (three times as long, once, and five times, once)
    for _ in range(3):
        r.note("3080", 120.0 * r.scale["3080"] / 1.2, 240.0)
    assert abs(r.scale["3080"] - 2.4) < 0.01                 # (twice as long, three times)


def test_measured_times_move_the_plan():
    r = rates()
    was = find(357503, r=r)
    for _ in range(30):
        r.note("3080", 100.0, 200.0)                         # (the server's 3080s take twice as long as the card alone did)
    now = find(357503, r=r)
    size = lambda p: sum(s.end - s.first for s in p.cut if s.rank in (1, 2))                  # noqa: E731
    assert size(now) < size(was)


def test_what_a_card_needs_behind_its_last_piece():
    """The last card's experts come home while the ones behind it still compute: only what is left then counts."""
    free = find(100962, only=CUT)
    some = find(100962, only=CUT, refill=lambda rank, width: 0.5)
    late = find(100962, only=CUT, refill=lambda rank, width: 6.0 if rank == 2 else 0.0)
    assert some.seconds == free.seconds and late.seconds > free.seconds + 3.0


def test_no_rates_no_plan_and_pieces_that_do_not_fit():
    r = rates()
    del r.experts["v100"]
    assert find(100962, r=r) is None
    assert find(2000) is None
