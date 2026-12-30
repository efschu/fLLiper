# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1223: a seat beside a running decode, from the refusal to the open seat, with the real move of the experts (pd-v100's 522da79697 / 570482dd78 on FORMHP-MOVE-FIRST).

Device, start 11 of 23.12.: a pair's 702 MiB came to the card while 380 MiB were on their way back to the experts, the 5090 fell to 397 MiB; and after nearly every such give the decode's
next second asked the CPU for experts (4.4 lookups a layer and round). main: the seat waits until the approved give is done, and the experts move before the rows go.

TWO REAL HALVES, one clock: the Hauptverteiler with the seat runtime and the 5090's arena (test_formhp_qwen_seat_room_1223's world), and the exchange of five cards that moves the experts, round by round of
the C++ RUN (test_formhp_xchg_batch_five_1223's rig). Between them only the translation of "so many levels of the arena" into rows of the rig: the question, the answers, the order, the moves, the bell
and the seat's second ask are the server's."""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

import test_formhp_move_first_1223 as MV  # noqa: E402
import test_formhp_qwen_seat_room_1223 as SR  # noqa: E402
from flliper.srt import formhp_seats as fs  # noqa: E402
from flliper.srt.layers.moe import formhp_move_first as MF  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=60, suite="base-a-test-cpu")
_world, _clean = MV._world, SR._clean


@pytest.fixture
def both(monkeypatch):
    w = SR._World(monkeypatch, over=0.0)
    monkeypatch.setattr(MF.time, "monotonic", lambda: w.t)                      # one clock for the seat, the order and the rounds
    rig = MV.Rig(monkeypatch, seed=3, places=10 ** 6)
    for _ in range(30):                                                         # a decode runs and the exchange has seen a topic
        w.t += 0.02
        rig.round(rig.counts(0))
    real, w.said = MF.ask, []
    top = [int(w.ex.arena.rows_of(l, int(w.ex.k))) for l in range(w.w.L)]

    def ask(bx, rows, key):
        assert bx is rig.bx
        given = max(t - int(r) for t, r in zip(top, rows))                      # levels the arena is to give -> as many rows of every layer here
        w.said.append(real(bx, np.full(MV.L, MV.F5.CAP[MV.H] - given), key))
        return w.said[-1]

    monkeypatch.setattr(MF, "ask", ask)
    w.ex.v100_room = MV.NS(_bufswap=rig.bx, room_places_by_layer=lambda lend: {})
    w.rig, w.cpu = rig, 0
    return w


def _rounds(w, n):
    for _ in range(n):
        w.t += 0.02
        w.rig.round(w.rig.counts(0))
        w.rig.check()                                                           # every expert of the round answered from a row its bytes are in
        w.cpu += int(MV.on(w.rig, MV.CPU).sum())


def _until_asked(w, n=100):
    """The decode goes on; the seat asks when the bell rang or its second is over. -> (seats open, rounds)"""
    cap = w.ex.arena.k_cap
    for i in range(n):
        _rounds(w, 1)
        assert w.ex.arena.k_cap == cap and w.free() >= SR.FLOOR, "a row went while somebody stood in it"
        if fs.waiter_due():
            return w.want(), i + 1
    raise AssertionError("nobody rang")


def test_the_pair_waits_the_experts_move_the_bell_rings_the_seat_opens(both, caplog):
    w = both
    caplog.set_level("INFO")
    cap, before = w.ex.arena.k_cap, MV.on(w.rig, MV.H).copy()
    w.busy = "FORMHP-KVELASTIC: a map-up to 136 rows runs on the map thread (committed at the next round boundary)"      # experts are on their way back: the arena gives nothing
    assert w.want() == 6 and w.said[-1][0] == "moving"                          # they start to move, no row went, no page came
    got, n = _until_asked(w)
    while w.said[-1][0] == "moving":
        got, k = _until_asked(w)
        n += k
    assert w.said[-1][0] == "ready" and "FORMHP-MOVE-FIRST done: " in caplog.text and 1 < n < 60
    assert got == 6 and w.ex.arena.k_cap == cap                                 # nobody stands there any more, but the give is refused: the pair waits on
    w.busy = None
    got, n = _until_asked(w)
    assert got == 8 and n * 0.02 < 1.2 and w.said[-1][0] == "ready"             # asked again within a second, and open
    assert w.free() >= SR.FLOOR and w.ex.arena.k_cap < cap
    _rounds(w, 20)
    assert w.cpu == 0 and (MV.on(w.rig, MV.H) < before).all()                   # nobody was ever on the CPU, and in every layer the rows are free


def test_mutant_the_rows_at_once_puts_experts_on_the_cpu(both, monkeypatch):
    """The switch off = the give of before: the seat opens at once -- and its experts are the CPU's."""
    w = both
    monkeypatch.setenv(MF.ENV, "0")
    t = w.tiers()
    assert w.want() == 8 and not w.said
    assert ((t == SR.ke.TIER_HOST) & (w.tiers() != SR.ke.TIER_HOST)).sum() > 0


def test_under_the_hard_line_they_move_too(both):
    """The line is soft: 5090 a little under it, somebody can move: first the experts, then the rows; under 400 MiB of the driver's free it does not wait."""
    w = both
    give = getattr(w.boss, "_back_over_the_line", None)
    assert callable(give)
    state = w.ex.clear_rows_for(SR.LEVEL)
    assert state[0] == "moving"
    for _ in range(100):
        _rounds(w, 1)
        state = w.ex.clear_rows_for(SR.LEVEL)
        if state[0] == "ready":
            break
    assert state[0] == "ready" and w.cpu == 0
