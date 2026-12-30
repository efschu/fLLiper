# SPDX-License-Identifier: Apache-2.0
"""formhp-vramnext-1111: the pass start NAMES which condition made the F5-1 net sizing off (log only).

Evidence boot f0c90c054c (``boot_..._f0c90c054c_1111_010801.D.log``): 142 pass_starts with room > 0, NOT ONE "F5-1" line -- the bare ``net`` flag said
nothing about WHY the net sizing was off. The round hook notes every pass BEFORE the next pass start asks (formhp_scheduler_hooks.py:2054 -> ``note_pass``,
formhp_vram_haus.py ``note_pass``: STANDING -> IN_USE), so the ``state`` condition misses by design most of the time -- the hint spells that out, with the
real state value, the room figure, ``gave`` and the switch. Only appended when room > 0 (below the plan line a miss is noise); every grant number is computed
before the hint and stays identical (test f: the same figures with and without the hint's text). One file, plain pytest, never -n.
MUTANT: hint removed -> (a)-(c) red; wrong state name -> (a) red.
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

import test_formhp_vramhaus_episode_1109 as E  # noqa: E402
from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
from flliper.srt import formhp_scheduler_hooks as hooks  # noqa: E402
from flliper.srt import formhp_vram_haus as vh  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMHAUS", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMHAUS_EPISODE", "1")
    monkeypatch.delenv("FLLIPER_FORMHP_HAUS_ROOM_NET", raising=False)
    vh.reset_for_tests()
    hooks._HAUS_EV.update(n=0, force=False)
    cf._CHAIN.update(open=False, t0=None, listeners=[], r0=None, ends_run=0)
    yield
    vh.reset_for_tests()
    hooks.HAUS_HOLD["active"] = False


def _ask() -> vh.Ask:
    return vh.Ask("chunk-room", 3000.0)


def test_a_note_pass_before_the_pass_start_names_the_state_it_left():
    """(a) room > 0, the round hook's note_pass already flipped STANDING -> IN_USE: the hint names the REAL state value and the note_pass cause."""
    h, clk = E._haus()
    assert h.pass_end(True, event=1, room_mib=3429.0, episode_open=True).stand and h.standing()
    h.note_pass()
    assert h.state == vh.IN_USE
    g = h.pass_start(_ask())
    assert "F5-1 net sizing off" in g.reason, g.reason
    assert f"state={vh.IN_USE}" in g.reason, g.reason                    # the real constant value ("in-use"), not a paraphrase
    assert "(not standing; note_pass ran before this pass start)" in g.reason, g.reason
    line = h.sink.lines[-1]
    assert "entscheidung=" in line and f"grund=F5-1 net sizing off: state={vh.IN_USE}" in line, line   # the hint reaches the FORMHP-VRAMHAUS line


def test_b_a_gave_before_the_ask_shows_in_the_hint():
    """(b) ``a._gave`` True (the last pass end gave the room back): the hint names gave=True."""
    h, clk = E._haus()
    h._gave = True
    g = h.pass_start(_ask())
    assert "gave=True, switch=on" in g.reason, g.reason


def test_c_the_switch_off_is_named_as_the_switch(monkeypatch):
    """(c) ``FLLIPER_FORMHP_HAUS_ROOM_NET=0``: the hint says switch=off -- the miss was the switch, not the state."""
    monkeypatch.setenv("FLLIPER_FORMHP_HAUS_ROOM_NET", "0")
    assert not vh.room_net_on()
    h, clk = E._haus()
    g = h.pass_start(_ask())
    assert "switch=off" in g.reason, g.reason
    assert f"state={vh.IDLE}" in g.reason, g.reason                       # fresh account: the idle state is named as it is


def test_d_a_standing_room_sizes_net_and_needs_no_hint():
    """(d) net holds (room > 0, STANDING, switch on, no gave): NO hint -- the reason carries the F5-1 surplus wording as before."""
    h, clk = E._haus()
    assert h.pass_end(True, event=1, room_mib=3429.0, episode_open=True).stand and h.standing()
    g = h.pass_start(_ask())
    assert "F5-1 net sizing off" not in g.reason, g.reason
    assert "F5-1)" in g.reason, g.reason                                  # the net branch's surplus note of F5-1 stays the wording of before
    assert g.room_target_mib == pytest.approx(3428.0), g                  # NET sizing: need 3000 - free above plan (-273) - pool 0 -> ceil to whole slots
    assert g.room_delta_mib == pytest.approx(-1.0), g


def test_e_no_room_no_hint():
    """(e) room == 0: the hint would be noise (every first pass starts here) -- nothing is appended."""
    h, clk = E._haus(room=0.0)
    g = h.pass_start(vh.Ask("chunk-room", 1200.0))
    assert "F5-1 net sizing off" not in g.reason, g.reason


def test_f_the_hint_never_touches_the_grant_numbers(monkeypatch):
    """(f) the same figures with and without the hint text: both households miss the net sizing (IDLE vs switch-off), only the NAME differs.

    The numbers are the old formula's, unchanged: need 3000, free above the plan line -273, pool 0 -> lack 3273 -> target 3429+3273 ceil'd to whole
    857-MiB slots = 6856, delta +3427 -> 4 lend slots, covered 3000 (the figures ``test_formhp_vramhaus_f5_1109.py``'s household pays for the same ask)."""
    h1, _clk1 = E._haus()
    g1 = h1.pass_start(_ask())                                            # hint present: state=idle, switch=on
    monkeypatch.setenv("FLLIPER_FORMHP_HAUS_ROOM_NET", "0")
    h2, _clk2 = E._haus()
    g2 = h2.pass_start(_ask())                                            # hint present too, named differently: switch=off
    assert g1.room_target_mib == pytest.approx(6856.0) and g1.room_delta_mib == pytest.approx(3427.0), g1
    assert (g1.room_target_mib, g1.room_delta_mib, g1.lend_slots, g1.covered_mib, g1.ok) == \
           (g2.room_target_mib, g2.room_delta_mib, g2.lend_slots, g2.covered_mib, g2.ok), (g1, g2)
    assert "gave=False, switch=on" in g1.reason and "switch=off" in g2.reason, (g1.reason, g2.reason)   # the texts differ, the figures do not
