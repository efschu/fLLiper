# SPDX-License-Identifier: Apache-2.0
"""formhp-7xb5-1109 F5: before a decode round NO room stands above the decode's need (Entscheidung 04.11. prefill-first like sglang, the chunks one after another, the decode
pauses).

Live evidence 7xb4 (image aeb82714d, ``boot_weg2_dkrnfnvfp4bbar1sw311092044_aeb82714d6_1109_204500.D.log``): the chunk room is granted 12310 MiB (experts 1488 MiB), pass_end
"steht 12310 MiB grund=naechster Pass zugelassen (Episode offen)", then DECODE rounds beside the standing room (FORMHP-ROUND 10599 / 10600 cold_total 2659 / 2662, 55 per layer;
36 rounds >= 1000 cold since READY); room 4430-5450 MiB nearly without a gap, ~20 pass_end "steht" in 33 s, experts 7.6-10 GiB, TIER-HITS host share ~40 %,
peer_rtt p50 17.3 ms > 15.6.

Rule: a decode batch (the gate) / a decode round in the chain (the round tick) gives the WHOLE room back -- through the existing non-blocking hand-back, nothing brakes it, no trim, no
episode stand beside the decode; the next pass is paid by the relocation per EVENT at its pass_start. A next pass that stands ready runs BEFORE the decode (pass_end still stands for
an admitted next pass with no decode in between). ``FLLIPER_FORMHP_VRAMHAUS_DECODE_RETURN=0`` = the EPISODE-DECODE rules of before (pinned in the old files).
Real paths: ``Hauptverteiler.tick`` through ``formhp_scheduler_hooks.handback_tick`` (the round tick) and ``_handback_gate_body`` (the decode gate) on the scaffolds of the episode tests.
MUTANT: "decode beside a standing room" (the switch off) is caught. One file, plain pytest, never -n.
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

import test_formhp_vramhaus_episode_1109 as E  # noqa: E402
from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.srt import formhp_scheduler_hooks as hooks  # noqa: E402
from flliper.srt import formhp_vram_haus as vh  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

VRAMHAUS_ON = True


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMHAUS", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMHAUS_EPISODE", "1")
    monkeypatch.delenv("FLLIPER_FORMHP_VRAMHAUS_DECODE_RETURN", raising=False)
    vh.reset_for_tests()
    hooks._HAUS_EV.update(n=0, force=False)
    cf._CHAIN.update(open=False, t0=None, listeners=[], r0=None, ends_run=0)
    yield
    vh.reset_for_tests()
    hooks.HAUS_HOLD["active"] = False


def test_the_household_decode_batch_gives_the_whole_room_back_no_trim_no_stand():
    h, clk = E._haus()
    assert h.pass_end(True, event=1, room_mib=3429.0, episode_open=True).stand and h.standing()
    r = h.decode_break(room_mib=3429.0, episode_open=True)
    assert not r.stand and r.give_mib == pytest.approx(3429.0), r
    assert not h.standing() and h.counters.get("decode_return") == 1 and h.counters.get("episode_decode_end") == 1
    assert not h.counters.get("episode_decode_beside") and not h.counters.get("episode_decode_trim")


def test_a_room_inside_the_last_grant_does_not_stand_beside_the_decode_either():
    """The EPISODE-DECODE rule kept the part the next pass needs; F5: not before a decode round (the next pass is lent again at its pass_start)."""
    h, clk = E._haus()
    h.pass_start(vh.Ask("chunk-room", 3000.0))
    h.room_landed(3000.0)
    assert h.pass_end(True, event=1, room_mib=3000.0, episode_open=True).stand
    r = h.decode_break(room_mib=3000.0, episode_open=True)
    assert not r.stand and r.give_mib == pytest.approx(3000.0) and not h.standing()


def test_a_next_pass_that_stands_ready_still_stands_until_its_pass_start_prefill_first():
    h, clk = E._haus()
    r = h.pass_end(True, event=7, room_mib=3429.0, why="1 Anfrage(n), die der nächste Pass nimmt", episode_open=True)
    assert r.stand and h.standing(), "no decode in between: the room stands for the pass that runs first"
    h.note_pass()
    assert h.state == vh.IN_USE


def test_the_round_tick_of_a_chain_with_a_decode_round_gives_the_room_back(monkeypatch):
    """The real ``handback_tick`` (the scheduler's round tick): a decode round ran in the chain while a prefill waits -- before F5 'held: vramhaus: prefill episode open'."""
    s, ex, fit, h = E._tick(monkeypatch, admitted=0)
    hooks._HAUS_EV["n"] = 1
    s._cxxrun.rounds = 101                                  # a decode round ran in the chain
    did = hooks.handback_tick(s, ex)
    assert did == "give-back", did
    assert fit.rooms[-1][1] == 0 and ex.starts == ["prefill-done"] and not h.standing()
    assert h.counters.get("episode_decode_end") == 1


def test_the_real_gate_of_a_decode_batch_returns_the_room_before_the_round(monkeypatch):
    """The real ``_handback_gate_body`` (the decode gate, ``_HAUS_EV['force']``): before F5 'held: vramhaus ...' and the decode launched beside the room."""
    s, ex, fit, h = E._tick(monkeypatch)
    hooks._HAUS_EV["n"] = 1
    hooks.handback_tick(s, ex)                              # a pass ended with the next pass admitted or the episode open: the room stands
    assert h.standing()
    ex._handback = {"gate_t0": None}
    steps = []
    ex.handback_gate = lambda room_step=None, **_k: steps.append(room_step)
    monkeypatch.setattr(ke, "installed", lambda: ex)
    monkeypatch.setattr(ke, "handback_gate_on", lambda: True)
    monkeypatch.setattr(hooks, "_long_forward", lambda b: False)
    did = hooks._handback_gate_body(s, object())
    assert not str(did).startswith("held: vramhaus"), did
    assert h.counters.get("decode_return") == 1 and not h.standing(), (did, h.counters)


def test_mutant_a_decode_beside_a_standing_room_is_caught(monkeypatch):
    """The mutant IS the old behaviour (the switch off): the real-path test above fails on it."""
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMHAUS_DECODE_RETURN", "0")
    h, clk = E._haus()
    assert h.pass_end(True, event=1, room_mib=3429.0, episode_open=True).stand
    assert h.decode_break(room_mib=3429.0, episode_open=True).stand, "the old rule: the room stands beside the decode"
    with pytest.raises(AssertionError):
        assert not h.standing(), "the real F5 test: no room stands before a decode round"


def test_switch_zero_is_the_episode_decode_rule_of_before(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMHAUS_DECODE_RETURN", "0")
    assert not vh.decode_return_on()
    h, clk = E._haus()
    assert h.pass_end(False, event=1, room_mib=3429.0, episode_open=True).stand
    assert h.decode_break(room_mib=3429.0, episode_open=True).stand and h.standing()
    assert not h.counters.get("decode_return")


def test_the_effect_names_the_returns():
    h, clk = E._haus()
    h.pass_end(True, event=1, room_mib=3429.0, episode_open=True)
    h.decode_break(room_mib=3429.0, episode_open=True)
    e = h.effect()
    assert e["decode_return"] == 1.0 and e["episode_decode_end"] == 1.0 and e["episode_decode_beside"] == 0.0
