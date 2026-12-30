# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1223: the two grows whose wait ended with the old room jobs ask the exchange first (HostKvElastic._exchange_moves_first).

Device, start 11 of 23.12.: ``FORMHP-LEND-VICTIMS why=seat-hold victims=336 partner=0 cpu=336 .. free_partner_places=3219 .. cpu_because=config`` when a 7th session asked for its graphs' place, and
``why=stage victims=48 cpu=48`` when the K/V stage rose: "no room job is ever launched". The rule is: no expert answers from the CPU in the decode while a partner card has a free place.

The rig is test_formhp_seat_moves_experts_1223's: the real 5090 arena and seats, and the real exchange of five cards round by round."""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

import test_formhp_seat_moves_experts_1223 as SM  # noqa: E402
from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.srt.layers.moe import formhp_move_first as MF  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=60, suite="base-a-test-cpu")
both, _world, _clean, MV, SR = SM.both, SM._world, SM._clean, SM.MV, SM.SR


@pytest.fixture
def w(both, monkeypatch):
    monkeypatch.setattr(both.ex, "clock", lambda: both.t)
    monkeypatch.setattr(ke, "ahead_on", lambda: True)
    monkeypatch.setattr(ke, "room_planner_live", lambda drv: False)              # the buffer-swap executor plans the placement
    return both


def _hold(w):
    return w.ex.set_seat_hold(int(2 * SR.LEVEL * SR.MIB))


def _stage(w):
    to = int(w.ex.tokens)
    while w.ex.k_for(to) is not None and int(w.ex.k_for(to)) >= int(w.ex.k):
        to *= 2
    assert w.ex.k_for(to) is not None
    return w.ex.grow(to, why="stage")


@pytest.mark.parametrize("ask", [_hold, _stage])
def test_the_experts_move_the_decode_goes_on_then_the_rows_go(w, ask):
    k0, hold0, tok0, before = int(w.ex.k), int(getattr(w.ex, "seat_hold", 0) or 0), int(w.ex.tokens), MV.on(w.rig, MV.H).copy()
    refused = 0
    for _ in range(80):
        try:
            ask(w)
            break
        except ke.ElasticRefused as exc:
            refused += 1
            assert str(exc).startswith(ke.AHEAD_REFUSAL) and ke.room_gate_reason(str(exc)) == "lane"      # every asker knows it: an open question
            assert (int(w.ex.k), int(getattr(w.ex, "seat_hold", 0) or 0), int(w.ex.tokens)) == (k0, hold0, tok0)      # nothing went
        SM._rounds(w, 3)
    assert 1 <= refused < 60 and int(w.ex.k) < k0 and w.said[0][0] == "moving" and w.said[-1][0] == "ready"
    SM._rounds(w, 20)
    assert w.cpu == 0 and (MV.on(w.rig, MV.H) < before).all()                    # nobody was ever on the CPU
    assert w.ex.counters["move_first_waits"] == refused


def test_a_move_that_does_not_end_is_named_and_the_rows_go(w, caplog):
    for _ in range(4):
        with pytest.raises(ke.ElasticRefused):
            _hold(w)
        w.t += 0.9                                                               # nobody runs the exchange: no round, no step ..
        w.rig.bx.drv._last_round_t = w.t                                         # .. though something decodes
    _hold(w)
    assert "MOVE-FIRST EXHAUSTED: 3.6 s after the first ask" in caplog.text and w.ex.seat_hold > 0


@pytest.mark.parametrize("why", ["idle", "off", "no place"])
def test_the_rows_go_at_once(w, why, monkeypatch):
    if why == "idle":
        w.t += 5.0                                                               # nothing decodes (the start's warm phases, a prompt's chain)
    elif why == "off":
        monkeypatch.setenv(MF.ENV, "0")
    else:
        monkeypatch.setattr(MF, "ask", lambda bx, rows, key: ("no_place", "3 expert(s) would find no place"))
    assert _hold(w) is not None and "move_first_waits" not in w.ex.counters


def test_an_error_is_no_stop(w, monkeypatch):
    monkeypatch.setattr(MF, "ask", lambda *a: 1 / 0)
    assert _hold(w) is not None


def test_a_prompt_s_room_never_waits(w, monkeypatch):
    monkeypatch.setattr(ke.HostKvElastic, "_exchange_moves_first", lambda *a: pytest.fail("asked"))
    w.ex._lane_hold_wait(int(w.ex.tokens), "room")
