# SPDX-License-Identifier: Apache-2.0
"""formhp-vramnext-1111 lendack EPISODE: the room episode ends with the chain, not with the next ask -- and the grant names the hold since the LAST refusal.

Boot evidence (boot_..._f0c90c054c_1111_010801.D.log): the ROOM-GRANTED span read 19062 ms although the real hold was 3584 ms -- one episode ran over several
passes WITHOUT any ask (first refusal, no grant). The episode must lapse at the chain end (counted ``episodes_lapsed``) and at a
decision that ends without refusal and without grant (``decision_ok``); ``next_decision`` keeps NOT closing it (the refusals repeat across decisions and belong
to the same episode). The grant text keeps the old sentence byte-for-byte and appends ``last refusal X ms ago`` -- what an actually waiting round paid.
CPU only, one file, plain pytest, never -n. MUTANT: the EP reset removed from chain_end -> the first test is red (two counted refusals, no lapse).
"""

from __future__ import annotations

import os
import re
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

from flliper.srt import formhp_lendack as la  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_LENDACK", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_LENDACK_BOUND_S", raising=False)
    la.reset_for_tests()
    yield
    la.reset_for_tests()


class _Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t

    def advance(self, s: float) -> None:
        self.t += s


def _drv():
    return types.SimpleNamespace(room_wanted=0.0)


def test_chain_end_lapses_the_episode_the_next_ask_starts_clean():
    """want(); +15 s; chain_end(); want(); granted() -> ONE refused decision (not two) and one lapsed episode."""
    drv, clk = _drv(), _Clock()
    la.want(drv, clock=clk, who="room")
    clk.advance(15.0)
    la.chain_end(drv, clock=clk)
    assert drv.room_wanted == 0.0                                   # the hold itself still ends at the chain end, as before
    assert la.STATS["episodes_lapsed"] == 1, la.STATS
    la.want(drv, clock=clk, who="room")
    g = la.granted(clock=clk)
    assert g is not None
    assert "granted after 1 refused decision(s)" in g, g            # the lapsed episode did NOT leak its count into the new one
    assert "episodes_lapsed=1)" in g, g                             # summary names the key, only appended: the old parts keep their form


def test_grant_names_the_hold_since_the_last_refusal():
    """Boot f0c90c054c: refusals at t=0 and t=+5, the grant at +6 -- the span from the FIRST is 6000 ms, the real hold since the LAST refusal is 1000 ms."""
    drv, clk = _drv(), _Clock()
    la.want(drv, clock=clk, who="room")
    clk.advance(5.0)
    la.want(drv, clock=clk, who="room")                             # the repeat keeps the episode's start, refreshes the last refusal
    clk.advance(1.0)
    g = la.granted(clock=clk)
    assert g is not None
    assert g.startswith("lendack: granted after 2 refused decision(s), 6000 ms after the first (")   # old sentence, byte-for-byte
    assert g.rstrip().endswith("last refusal 1000 ms ago"), g       # appended behind it, nothing reworded
    assert re.search(r"^lendack: granted after \d+ refused decision\(s\), \d+ ms after the first \(", g)


def test_a_decision_without_refusal_and_without_grant_lapses_the_episode():
    drv, clk = _drv(), _Clock()
    la.want(drv, clock=clk, who="room")
    clk.advance(2.0)
    la.decision_ok(clock=clk)
    assert la.STATS["episodes_lapsed"] == 1, la.STATS
    assert la.granted(clock=clk) is None                            # the episode is gone; the grant that follows is not this episode's


def test_next_decision_alone_does_not_lapse_the_episode():
    """Refusals repeat across decisions and belong to ONE episode: ``next_decision`` must NOT close it (that is what ``decision_ok`` is for)."""
    drv, clk = _drv(), _Clock()
    la.want(drv, clock=clk, who="room")
    clk.advance(1.0)
    la.next_decision(drv, who="room")
    assert la.STATS["episodes_lapsed"] == 0, la.STATS
    clk.advance(1.0)
    g = la.granted(clock=clk)                                       # still the SAME episode: one refused decision, 2000 ms
    assert g is not None and "granted after 1 refused decision(s), 2000 ms after the first" in g, g


def test_chain_end_without_an_episode_counts_nothing():
    drv, clk = _drv(), _Clock()
    la.chain_end(drv, clock=clk)
    assert la.STATS["episodes_lapsed"] == 0, la.STATS


def test_mutant_a_chain_end_without_the_lapse_is_caught():
    """The mutant is the old chain_end (no EP reset): the next ask would carry the old refusal in its count -> 'granted after 2' and no lapse counted.
    Emulated by a second ask WITHOUT chain_end; the first test pins the fixed order, this one shows the mutant's text difference."""
    drv, clk = _drv(), _Clock()
    la.want(drv, clock=clk, who="room")
    clk.advance(15.0)
    la.want(drv, clock=clk, who="room")                             # WITHOUT chain_end (the mutant): the episode keeps counting
    g = la.granted(clock=clk)
    assert g is not None and "granted after 2 refused decision(s)" in g, g
    assert la.STATS["episodes_lapsed"] == 0, la.STATS
