# SPDX-License-Identifier: Apache-2.0
"""FLLIPER_FORMHP_XCHG_ROUND_END: the exchange of experts ends with the round it runs beside and goes on beside the next one (BufSwapHost._round_over).

Behind a start and behind a new topic hundreds of experts change places in every round, and the scheduler's thread is at it longer than the round lasts: the card stood for half of each of the first 256 rounds of
DeepSeek-V4.1. The world is test_formhp_ram_rule_1225's: the real driver, executor and lanes, the bytes of every row checked behind every round."""

from types import SimpleNamespace as NS

import numpy as np
import pytest
import test_formhp_ram_rule_1225 as W
from test_formhp_ram_rule_1225 import _clean  # noqa: F401

from flliper.srt.layers.moe import formhp_bufswap_exec as BX
from flliper.srt.layers.moe import formhp_heat_order as HO
from flliper.srt.layers.moe import formhp_lent_heat as LH
from flliper.srt.layers.moe import formhp_xchg_batch as XB

ENV = "FLLIPER_FORMHP_XCHG_ROUND_END"
L, E = 12, 48


class Round:
    """The event behind a round: over from the question behind ``at`` on, None = it lasts longer than any scan."""

    def __init__(self, at):
        self.at, self.asked = at, 0

    def query(self):
        self.asked += 1
        return self.at is not None and self.asked > self.at


def _run(mp, at, rounds, hot=np.arange(E - 16, E), k=8):
    """An answer on ``k`` of the experts ``hot`` a round and layer, who all lie in RAM at first -> (world, groups that set out behind each launch, the moves of each, the rounds' events)."""
    w = W.World(mp, [[2, 5, 5, 4, 4]] * L, E, np.tile(np.arange(E, 0, -1, dtype=np.float64), (L, 1)))
    rng, scan, sent, moves, ends = np.random.default_rng(3), w.bx.after_launch, [], [], []

    def after_launch():
        gid, had = w.bx.next_gid, {id(f) for f in w.bx.flights}
        try:
            return scan()
        finally:
            sent.append(w.bx.next_gid - gid)
            moves.append(sorted(tuple(int(x) for x in m) for f in w.bx.flights if id(f) not in had for m in f.moves))

    w.bx.after_launch = after_launch
    for _ in range(rounds):
        ends.append(Round(at))
        w.d.host = NS(replay_done_event=ends[-1], next_layer=0)
        R = np.zeros((L, E))
        for l in range(L):
            R[l, rng.choice(hot, k, replace=False)] = 1.0
        w.round(R)
    return w, sent, moves, ends


def _on_cards(w):
    return int((np.asarray(w.tables.tier_of)[:, E - 16:] != W.C).sum())


def test_a_round_that_is_over_ends_the_scan(monkeypatch):
    """The first scan would send some fifty groups; with the round over it sends the least and stops at the layer it is in. The same experts come up, only later, and nobody is asked twice."""
    long_, sent, _, _ = _run(monkeypatch, None, 40)
    short, cut, _, ends = _run(monkeypatch, 0, 40)
    least, a_layer = BX.BufSwapHost.LEAST_RAM, 2 * len(W.CARDS)
    assert max(sent) >= 3 * least, sent
    assert least <= max(cut) < least + a_layer < max(sent), cut
    assert BX.STATS["round_end_cuts"] >= BX.STATS["ram_round_stops"] > 5
    assert BX.STATS["round_end_before"] == 40                                   # (the round was over before the search began, every time)
    assert max(e.asked for e in ends) <= 2                                      # (once for the count above, once by the scan)
    assert _on_cards(short) >= _on_cards(long_) - 6 and _on_cards(short) > 0.9 * 16 * L, (_on_cards(short), _on_cards(long_))


def test_the_exchange_between_the_cards_ends_with_the_round(monkeypatch):
    """The answer asks for five experts of a 3080 in every layer, for nobody in RAM and for neither of the 5090's two: a layer after the other gives its two away, until the round is over."""
    (long_, sent, _, _), (short, cut, _, _) = (_run(monkeypatch, at, 40, np.arange(2, 7), 4) for at in (None, 0))
    on_5090 = [int((np.asarray(w.tables.tier_of)[:, 2:7] == W.H).sum()) for w in (long_, short)]
    assert max(sent) >= 3 * BX.BufSwapHost.LEAST >= 3 * max(cut) > 0 and min(on_5090) >= 2 * L - 2, (sent, cut, on_5090)


def test_every_layer_has_its_turn(monkeypatch):
    """Where one scan ends the next one begins."""
    _, _, moves, _ = _run(monkeypatch, 0, 14)
    assert {m[0] for ms in moves for m in ms if m[2] == W.C} == set(range(L)), [sorted({m[0] for m in ms}) for ms in moves]


def test_a_round_that_lasts_changes_nothing(monkeypatch):
    """The scan asks whether the round is over and sends what it sent before; switched off it does not even ask."""
    _, _, there, ends = _run(monkeypatch, None, 25)
    assert sum(e.asked for e in ends) > 25 and not BX.STATS.get("round_end_cuts") and not BX.STATS.get("round_end_before")
    monkeypatch.setenv(ENV, "0")
    _, _, off, ends = _run(monkeypatch, 0, 25)
    assert off == there and any(there) and not any(e.asked for e in ends)


def test_what_comes_behind_the_ram_has_its_turn(monkeypatch):
    """The pairs of the V100s and the 3080s come behind the exchange with the RAM: every fourth scan cut short in a row goes on to them."""
    cut, step = [], HO.step
    monkeypatch.setattr(HO, "step", lambda bx, *a, **kw: (cut.append(bx._round_end is True), step(bx, *a, **kw))[1])
    w, _, _, _ = _run(monkeypatch, 0, 12)
    assert w.bx._ram_cuts >= 2 * w.bx.CUT_TURN and sum(cut) == w.bx._ram_cuts // w.bx.CUT_TURN, (w.bx._ram_cuts, cut)


def test_nobody_is_asked_outside_of_a_round(monkeypatch):
    """A tick without a round (a pause, the C++ engine's rounds) is not cut short, whatever the last round's event says; a scan that breaks leaves none behind."""
    w, _, _, _ = _run(monkeypatch, 0, 3)
    bx = w.bx
    assert bx._round_end is None and not bx._round_over(10 ** 6)
    ev = Round(1)
    bx._round_end = ev
    assert not bx._round_over(1) and ev.asked == 0                              # (the least goes out unasked)
    assert not bx._round_over(2) and bx._round_over(2) and bx._round_over(9) and ev.asked == 2 and not bx._round_over(1)
    w.d.host = NS(replay_done_event=Round(0), next_layer=0)
    bx._scan_due, bx.exchange_now = True, lambda: 1 / 0
    with pytest.raises(ZeroDivisionError):
        type(bx).after_launch(bx)
    assert bx._round_end is None


def _pairs_a_scan(mp, at):
    """What is hot lies on the V100s, what is cold on the 3080s -> the pairs that go from card to card behind each launch."""
    import test_formhp_card_push as CP
    import test_formhp_heat_order_1227 as TO

    w, rng, n = CP.Straight(mp), np.random.default_rng(5), [int(BX.STATS.get("order_straight", 0))]
    for _ in range(90):
        w.d.host = NS(replay_done_event=Round(at), next_layer=0)
        TO._rounds(w, rng, TO.HOT, 1, TO.REST)
        n.append(int(BX.STATS.get("order_straight", 0)))
    assert CP._wrong(w) == 0, w.bx.line()
    return np.diff(n)


def test_pairs_from_card_to_card_end_with_the_round(monkeypatch):
    """Two set out in any case, and the order of the cards is right in the end."""
    long_, cut = _pairs_a_scan(monkeypatch, None), _pairs_a_scan(monkeypatch, 0)
    assert long_.max() > BX.BufSwapHost.LEAST == cut.max(), (long_, cut)


@pytest.mark.parametrize("over", [False, True])
def test_the_lent_rows_fill_with_the_rounds(monkeypatch, over):
    """Behind a long prompt every lent row is empty: the least a round when it is over, the hottest first."""
    import test_formhp_lent_heat as LT

    w = LT.Lent(monkeypatch)
    w.back(0)
    assert w.lend.grow(LT.LENT) == 0
    w.bx._round_end = True if over else None
    T, SL, cr = (np.asarray(x) for x in (w.tables.tier_of, w.tables.slot_of, w.tables.cpu_row))
    score, sent = np.tile(np.arange(LT.E_, dtype=np.float64), (LT.L_, 1)) / LT.E_, []
    launch = lambda g, tiers, _cr: sent.append(g.moves[0].expert) or NS(rows=[(W.H, g.moves[0].layer, g.moves[0].dst_row)], moves=[], xchg=False, own=False)  # noqa: E731
    n = LH.step(w.bx, score, 0.034, T, SL, cr, np.ones(T.shape, bool), None, host=0, tiers=[W.H], res={}, launch=launch, most=99, STATS={})
    w.bx.flights.clear()
    assert (n == w.bx.LEAST_RAM if over else n > w.bx.LEAST_RAM) and sent[0] == LT.E_ - 1, (n, sent)


@pytest.mark.parametrize("over", [False, True])
def test_the_exchanges_of_all_layers_in_one_step_end_with_the_round(over):
    """Six pairs with ways of their own from card to card: two when the round is over, and the scan says that there is more to do."""
    bx = NS(drv=NS(seat_of_tier={1: 0, 4: 2}, executor=NS(tables=NS(cpu_row=np.full((6, 8), -1)))), straight=lambda a, b, seats, lanes: True, flights=[], _launch_miss="", _place_full=None, _round_end=True if over else None)
    bx._launch = lambda g, tiers, cr: NS(rows=[(m.dst_card, m.layer, m.dst_row) for m in g.moves], xchg=False)
    bx._round_over = lambda sent, least=BX.BufSwapHost.LEAST: BX.BufSwapHost._round_over(bx, sent, least)
    rows = np.array([(l, 1, 4, 0, 1, 3, 2, 0, 5) for l in range(6)], np.int64)
    rest, n, more = XB._straight(bx, {}, rows, (None, None), [0, 1, 4], {0: 0, 1: 1, 4: 2}, {}, None)
    assert (n, more, len(rest), len(bx.flights)) == ((2, True, 0, 2) if over else (6, False, 0, 6))
