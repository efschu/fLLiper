# SPDX-License-Identifier: Apache-2.0
"""pf2b-prefill-pf2b-1111 review D4 (to fd63c0814f, 02ce9066af): the HOST's extra (card 0) is decided in the SAME booking decision as the stage
cards but DRY -- the 5090's grant is computed first (``BOSS.pass_start(..., dry=True)``, nothing booked), so a refusing 5090 books nothing and a
refusing stage card does not leave a booked host behind; and card 0 is NEVER booked inside ``begin`` (the extra rides the ONE existing route,
``_HOST_EXTRA`` + formhp_pf2b_lease): booking it in the joint decision as well would book it twice.

Pinned (CPU, household stand-ins as in test_formhp_pf2b_book_1108):
  * the host refuses -> no stage card is asked at all, the booking says 'card 0 ... refused', _HOST_EXTRA stays 0;
  * the host grants and a stage card refuses -> every taken account returns, the host's answer is unwound, _HOST_EXTRA stays 0;
  * everything grants -> the host account is asked exactly ONCE by begin (the dry decision; no second ask), _HOST_EXTRA carries the extra;
  * no host household or no extra -> nothing changes.
MUTANT (pytest.raises): begin without the host decision -> a refusing host no longer stops the episode."""

from __future__ import annotations

import types

import pytest

from flliper.srt import formhp_pf2b_book as B
from flliper.srt import formhp_vram_haus as VH
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class FakeHaus:
    def __init__(self, ok=True):
        self.ok, self.asks, self.ends = ok, [], []

    def pass_start(self, ask):
        self.asks.append(ask)
        return VH.Grant(ok=self.ok, room_delta_mib=ask.need_mib, room_target_mib=ask.need_mib, from_free_mib=0.0, from_pool_mib=0.0,
                        lend_slots=7, to_partner=7, to_cpu=0, wait="", max_wait_ms=0.0, reason="fits" if self.ok else "min does not fit")

    def pass_end(self, next_admitted, event=-1, why="", room_mib=None):
        self.ends.append(why)


@pytest.fixture(autouse=True)
def _reset():
    B._HOST_EXTRA["mib"] = 0.0
    yield
    B._HOST_EXTRA["mib"] = 0.0


def _dry_boss(monkeypatch):
    """The stand-ins are no Haushalt: BOSS.pass_start(h, ask, dry=True) refuses them, begin falls back to the household's own pass_start (same grant shape)."""
    monkeypatch.setattr(VH.BOSS, "pass_start", lambda h, ask, **kw: (_ for _ in ()).throw(TypeError("stand-in household")), raising=False)


def test_a_refusing_host_stops_the_episode_before_any_stage_card_is_asked(monkeypatch):
    _dry_boss(monkeypatch)
    hs = {0: FakeHaus(ok=False), 1: FakeHaus(), 2: FakeHaus()}
    b = B.begin({1: 3000.0, 2: 2500.0}, 900.0, rows=4096, haus_get=hs.get)
    assert not b.ok and "card 0" in b.reason and "refused" in b.reason
    assert hs[1].asks == [] and hs[2].asks == []                                   # no stage card was even asked
    assert B.host_extra_bytes() == 0


def test_a_refusing_stage_card_unwinds_the_host_answer_and_every_taken_account(monkeypatch):
    _dry_boss(monkeypatch)
    hs = {0: FakeHaus(), 1: FakeHaus(), 2: FakeHaus(ok=False)}
    b = B.begin({1: 3000.0, 2: 2500.0}, 900.0, rows=4096, haus_get=hs.get)
    assert not b.ok and "refused" in b.reason
    assert hs[1].ends and hs[2].ends                                               # the taken stage accounts return (all or nothing)
    assert hs[0].ends == ["pf2b dry host decision"]                                # a stand-in's booking is returned AT ONCE; nothing of card 0 is unwound later (F4)
    assert B.host_extra_bytes() == 0


def test_a_grant_asks_the_host_once_and_the_extra_rides_the_one_existing_route(monkeypatch):
    _dry_boss(monkeypatch)
    hs = {0: FakeHaus(), 1: FakeHaus(), 2: FakeHaus()}
    b = B.begin({1: 3000.0, 2: 2500.0}, 900.0, rows=4096, haus_get=hs.get)
    assert b.ok
    assert len(hs[0].asks) == 1 and hs[0].asks[0].min_mib == 900.0                 # ONE decision for card 0, never a second booking inside begin
    assert hs[0].ends == ["pf2b dry host decision"]                                # the stand-in's dry answer left nothing booked; begin never ends it again
    assert B.host_extra_bytes() == 900 * (1 << 20)                                 # the extra itself is carried by _HOST_EXTRA (the lease route)


def test_without_a_host_household_or_extra_nothing_changes(monkeypatch):
    _dry_boss(monkeypatch)
    hs = {1: FakeHaus(), 2: FakeHaus()}
    b = B.begin({1: 3000.0, 2: 2500.0}, 900.0, rows=4096, haus_get=hs.get)         # no household on card 0
    assert b.ok and B.host_extra_bytes() == 900 * (1 << 20)
    hs = {0: FakeHaus(), 1: FakeHaus(), 2: FakeHaus()}
    B._HOST_EXTRA["mib"] = 0.0
    b = B.begin({1: 3000.0, 2: 2500.0}, 0.0, rows=4096, haus_get=hs.get)           # no extra: card 0 is not asked
    assert b.ok and hs[0].asks == []


def test_mutant_begin_without_the_host_decision_is_red(monkeypatch):
    """MUTANT: begin ignores card 0 (the host answer is never asked) -> the refusing-host pin must go red."""
    orig = B.begin
    monkeypatch.setattr(B, "begin", lambda need, hx, **kw: orig(need, 0.0, **kw))
    with pytest.raises(AssertionError):
        test_a_refusing_host_stops_the_episode_before_any_stage_card_is_asked(monkeypatch)


class RealLike(VH.Haushalt):
    """An instance of the REAL household class whose own booking calls fail the test: begin may only reach it through BOSS.pass_start(..., dry=True)."""

    def __init__(self):
        self.booked = []

    def pass_start(self, ask):
        self.booked.append("pass_start")
        raise AssertionError("card 0 must never be booked inside begin")

    def pass_end(self, *a, **kw):
        self.booked.append("pass_end")
        raise AssertionError("card 0 was never booked: nothing to end (F4: room/pass of the 5090 stay untouched)")


def test_a_real_household_is_reached_only_dry_and_a_later_refusal_unwinds_nothing_on_card_0(monkeypatch):
    """Review F4 (12.11.): card 0 is decided dry; a refusing STAGE card afterwards must not call pass_end on the 5090 (it would zero ROOM/PASS and credit a room that
    was never booked); a dry exception is a named refusal, never a fall back to pass_start (a real booking + _HOST_EXTRA twice)."""
    r0 = RealLike()
    ok = VH.Grant(ok=True, room_delta_mib=900.0, room_target_mib=900.0, from_free_mib=0.0, from_pool_mib=0.0, lend_slots=7, to_partner=7, to_cpu=0, wait="",
                  max_wait_ms=0.0, reason="fits")
    monkeypatch.setattr(VH.BOSS, "pass_start", lambda h, ask, **kw: ok if kw.get("dry") else (_ for _ in ()).throw(AssertionError("not dry")), raising=False)
    hs = {0: r0, 1: FakeHaus(), 2: FakeHaus(ok=False)}
    b = B.begin({1: 3000.0, 2: 2500.0}, 900.0, rows=4096, haus_get=hs.get)
    assert not b.ok and r0.booked == [] and B.host_extra_bytes() == 0              # a refusing stage card: the 5090 is not touched at all
    # the dry decision itself fails: a named refusal, no pass_start fallback
    monkeypatch.setattr(VH.BOSS, "pass_start", lambda h, ask, **kw: (_ for _ in ()).throw(RuntimeError("boss down")), raising=False)
    hs = {0: r0, 1: FakeHaus(), 2: FakeHaus()}
    b = B.begin({1: 3000.0, 2: 2500.0}, 900.0, rows=4096, haus_get=hs.get)
    assert not b.ok and "dry decision failed" in b.reason and "boss down" in b.reason
    assert r0.booked == [] and hs[1].asks == [] and B.host_extra_bytes() == 0


def test_mutant_unwinding_card_0_after_the_dry_decision_is_red(monkeypatch):
    """MUTANT: the old unwind (pass_end(False) on card 0 after a stage refusal) -- RealLike's pass_end raises, so the pin above goes red."""
    src_ok = B.begin

    def mutated(need, hx, **kw):
        out = src_ok(need, hx, **kw)
        if not out.ok:
            kw["haus_get"](0).pass_end(False, why="pf2b episode not started")
        return out

    monkeypatch.setattr(B, "begin", mutated)
    with pytest.raises(AssertionError):
        test_a_real_household_is_reached_only_dry_and_a_later_refusal_unwinds_nothing_on_card_0(monkeypatch)
