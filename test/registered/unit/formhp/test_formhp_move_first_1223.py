# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1223 FORMHP-MOVE-FIRST: the 5090 gives rows away only when the experts that stood in them answer from a partner card.

In the rig of five cards (the real driver, exchange, lane board and card loaders, the rounds in the C++ RUN: test_formhp_xchg_batch_five_1223), the x2 V100 with places to spare:
  * asked for rows, the coldest experts above them move to free rows of their layer; not one of them is ever on the CPU tier, none answers from a row its bytes are not in; then the asker is called, once,
    and hears "ready" -- MUTANT (the rows at once, as before): the CPU tier holds them for rounds;
  * meanwhile the exchange goes on one for one, no free row of the 5090 is filled, every card keeps its buffer row;
  * the same question is the same order, another one takes its place; nobody asks any more: gone, and the rows are filled again;
  * no place in one layer: nothing moves at all, and the answer names the layer;
  * nothing decodes, or a prompt is read: nobody waits (its boundary would not come round);
  * HostKvElastic.clear_rows_for asks for exactly the rows the give would leave, and a give behind "ready" demotes nobody."""
from __future__ import annotations

import os
import sys
from types import SimpleNamespace as NS

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

import test_formhp_room_va_1223 as RV  # noqa: E402
import test_formhp_xchg_batch_five_1223 as F5  # noqa: E402
from flliper.srt import formhp_seats as SEATS  # noqa: E402
from flliper.srt.layers.moe import formhp_bufswap_exec as BX  # noqa: E402
from flliper.srt.layers.moe import formhp_move_first as MF  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=60, suite="base-a-test-cpu")
_world = pytest.fixture(autouse=True)(F5._world.__wrapped__ if hasattr(F5._world, "__wrapped__") else F5._world)
_fresh = RV._fresh
H, P1, P2, VA, VB, CPU, L = F5.H, F5.P1, F5.P2, F5.VA, F5.VB, F5.CPU, F5.L
T = lambda w: np.asarray(w.tabs.tier_of)                                       # noqa: E731
on = lambda w, t: (T(w) == t).sum(1)                                            # noqa: E731


class Rig(F5.Five):
    """... and every round leaves its time, as CascadeSwapDriver.tick does (a RUN's rounds come through it as well)."""

    def round(self, R):
        self.d._last_round_t = MF.time.monotonic()
        return super().round(R)


@pytest.fixture
def clock(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(MF.time, "monotonic", lambda: now[0])
    return now


@pytest.fixture
def rung(monkeypatch):
    n = []
    monkeypatch.setattr(SEATS, "note_rows_cleared", lambda: n.append(1), raising=False)
    return n


def _until(w, rows, key, clock, rounds=60, topic=0):
    """Ask, a round, ask again -- as the waiting seat does. -> (rounds it took, the answers)"""
    said = []
    for i in range(rounds):
        said.append(MF.ask(w.bx, rows, key))
        if said[-1][0] != "moving":
            return i, said
        clock[0] += 0.02
        w.round(w.counts(topic))
        w.check()
        assert not on(w, CPU).any(), "an expert of the 5090 stands on the CPU"
    raise AssertionError(said[-1])


@pytest.mark.parametrize("batch", ["1", "0"])
def test_they_move_first_and_nobody_is_ever_on_the_cpu(monkeypatch, clock, rung, caplog, batch):
    w = Rig(monkeypatch, seed=3, batch=batch, places=10 ** 6)
    for i in range(30):                                                         # the exchange has seen a topic
        w.round(w.counts(0))
    before, look = T(w).copy(), MF._heat(w.bx, T(w).shape).copy()
    rows = np.full(L, F5.CAP[H] - 3)                                            # three rows a layer are asked for: eleven experts, eight may stay
    with caplog.at_level("INFO"):
        n, said = _until(w, rows, "seat", clock)
    assert 1 < n < 40 and said[-1][0] == "ready" and rung == [1] and "FORMHP-MOVE-FIRST done: " in caplog.text
    assert (on(w, H) <= rows - 1).all() and on(w, H).sum() >= (rows - 1).sum() - 2          # as many as had to, the buffer row stays free
    assert all((on(w, t) <= F5.CAP[t] - 1).all() for t in (P1, P2, VA, VB))
    gone = [(l, e) for l in range(L) for e in np.flatnonzero((before[l] == H) & (T(w)[l] != H)).tolist()]
    cold = np.mean([look[l, e] <= np.sort(look[l][before[l] == H])[5] for l, e in gone])
    assert len(gone) >= 3 * L and cold > 0.7, cold                              # the coldest of them (the exchange goes on meanwhile and takes its own)
    assert not BX.STATS.get("stale_groups")


def test_the_exchange_goes_on_and_fills_no_row_meanwhile(monkeypatch, clock, rung):
    w = Rig(monkeypatch, seed=1, places=2)                                   # the V100's ring is small: the move takes its time
    for i in range(20):
        w.round(w.counts(0))
    w.launched.clear()
    rows, most = np.full(L, F5.CAP[H] - 2), on(w, H).copy()
    for i in range(80):
        st, _t = MF.ask(w.bx, rows, 1)
        clock[0] += 0.02
        w.round(w.counts(1 + i // 40))
        w.check()
        assert (on(w, H) <= most).all(), "a row that is to go was filled again"
        most = np.minimum(most, on(w, H))
    assert st == "ready" and w.launched[(P1, H)] + w.launched[(P2, H)] > 20 and rung == [1]
    clock[0] += MF.EXPIRE_S + 0.1                                               # nobody took the rows and nobody asks any more
    for i in range(30):
        w.round(w.counts(2))
        w.check()
    assert MF.standing(w.bx) is None and (on(w, H) == F5.CAP[H] - 1).all()       # used as before


def test_the_same_question_is_the_same_order(monkeypatch, clock, rung):
    w = Rig(monkeypatch, seed=1, places=10 ** 6)
    w.round(w.counts(0))
    rows = np.full(L, F5.CAP[H] - 1)
    assert MF.ask(w.bx, rows, 5)[0] == "moving"
    o = MF.standing(w.bx)
    assert MF.ask(w.bx, rows.copy(), 5)[0] == "moving" and MF.standing(w.bx) is o and o.first == L
    assert MF.ask(w.bx, rows - 1, 4)[0] == "moving" and MF.standing(w.bx) is not o and MF.standing(w.bx).first == 2 * L
    n = len(w.bx.flights)
    clock[0] += MF.EXPIRE_S + 0.1
    assert MF.standing(w.bx) is None and MF.step(w.bx) == 0 and len(w.bx.flights) == n
    w.round(w.counts(0))
    assert MF.ask(w.bx, np.full(L, F5.CAP[H]), 6) == ("ready", "nobody stands in these rows") and rung == []


def test_the_half_behind_a_rounds_launch_moves_them_too(monkeypatch, clock, rung):
    """The rounds that run as a replayed graph leave their scan to ``after_launch``."""
    w = Rig(monkeypatch, seed=2, places=10 ** 6)
    w.round(w.counts(0))
    assert MF.ask(w.bx, np.full(L, F5.CAP[H] - 3), 1)[0] == "moving"
    have = len(w.bx.flights)
    monkeypatch.setattr(w.bx, "exchange_now", lambda: 0)
    n = 0
    for _ in range(4):                                                          # (the first look starts the reads of the records)
        w.bx._scan_due, w.bx._switch_due = True, False
        n += w.bx.after_launch()
        w.pump()
    new = [m for f in w.bx.flights[have:] for m in f.moves]
    assert n == len(new) > 0 and all(m[2] == H and m[4] in (P1, P2, VA, VB) for m in new) and MF.standing(w.bx).moved == n


def test_an_idle_server_and_a_prompt_wait_for_nobody(monkeypatch, clock, rung):
    """The exchange's boundary comes with the decode's rounds: without one the seat would have waited for good. In a prompt's chain nothing is placed either."""
    w = Rig(monkeypatch, seed=1, places=10 ** 6)
    rows = np.full(L, F5.CAP[H] - 2)
    w.round(w.counts(0))
    assert MF.ask(w.bx, rows, 1)[0] == "moving"                                  # rounds run
    w.round(w.counts(0))
    clock[0] += MF.QUIET_S + 0.01                                               # ... and stop: the next question is answered, whatever was under way
    st, text = MF.ask(w.bx, rows, 1)
    assert st == "ready" and "nothing decodes" in text and MF.standing(w.bx) is None and MF.step(w.bx) == 0
    w.round(w.counts(0))
    assert MF.ask(w.bx, rows, 2)[0] == "moving"
    monkeypatch.setattr(BX, "_prefill_open", lambda: True)
    monkeypatch.setattr(w.d, "_run_tick", False, raising=False)
    assert MF.ask(w.bx, rows, 2)[0] == "ready" and MF.standing(w.bx) is None


def test_one_layer_without_a_place_and_nothing_moves(monkeypatch, clock, rung):
    w = Rig(monkeypatch, seed=1, places=10 ** 6)
    w.round(w.counts(0))
    n = len(w.bx.flights)
    w.d._caps[(5, VB)] = F5.HELD[VB] + 1                                        # layer 5 of the x2 V100: its buffer row and no more
    st, text = MF.ask(w.bx, np.full(L, F5.CAP[H] - 2), 1)
    assert st == "no_place" and "layer 5" in text and "2 from the 5090" in text and "for 0 free" in text, text
    assert MF.standing(w.bx) is None and MF.step(w.bx) == 0 and len(w.bx.flights) == n
    for i in range(5):
        w.round(w.counts(0))
    assert (on(w, H) == F5.HELD[H]).all()


def test_the_bell_that_fails_is_named(monkeypatch, clock, caplog):
    monkeypatch.setattr(SEATS, "note_rows_cleared", lambda: 1 // 0, raising=False)
    w = Rig(monkeypatch, seed=1, places=10 ** 6)
    w.round(w.counts(0))
    with caplog.at_level("INFO"):
        _until(w, np.full(L, F5.CAP[H] - 1), 1, clock)
    assert "where=move_first_tell" in caplog.text


def test_the_elastic_asks_for_the_rows_the_give_leaves(monkeypatch, _fresh):
    w = RV._world()
    ex, asked = w.ex, []
    monkeypatch.setattr(MF, "ask", lambda bx, rows, key: asked.append((bx, rows.tolist(), key)) or ("moving", "x"))
    assert ex.clear_rows_for(0.01) == ("ready", "no levels")                    # an arena without headroom has no levels to give
    ex.arena.layer_va = {l: 1 for l in range(RV.L)}
    assert ex.clear_rows_for(0.01)[0] == "ready" and "no exchange executor" in ex.clear_rows_for(0.01)[1]
    ex.v100_room = NS(_bufswap="bx", room_places_by_layer=lambda lend: {(l, VB): 9 for l in range(RV.L)})
    lv = ex.arena.level_bytes()
    for n in (1, 2):
        assert ex.clear_rows_for(n * lv / 2 ** 20) == ("moving", "x")
        assert asked[-1][0] == "bx" and asked[-1][1] == [ex.arena.rows_of(l, 6 - n) for l in range(RV.L)] and asked[-1][2][0] == 6 - n
    assert ex.victims_without_place(2 * lv / 2 ** 20) == 0                       # (the check it replaces counts the same rows)
    monkeypatch.setenv(MF.ENV, "0")
    assert ex.clear_rows_for(1.0) == ("ready", "FLLIPER_FORMHP_MOVE_FIRST=0")
