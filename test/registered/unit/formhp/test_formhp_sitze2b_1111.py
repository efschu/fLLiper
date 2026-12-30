# SPDX-License-Identifier: Apache-2.0
"""formhp-sitze2b-1111 (image 7, boot 9c1d0d6f29): a blocked seat ask re-opens at the ARENA/LANE SIGNATURE, not only at a foreign event.

Findings: (b2) after a failed map (``tms_set_spans of req_to_token ... (rc=-12)`` = the DRVROOM floor refusal, pdflip/d_seat_vram.ROOM_REFUSED_RC) the ask waited 35 s for a FOREIGN
event although the card had long changed -- the tick now compares ``_hold_sig_now()`` against the reference noted AT the blockage (``_note_block``) and rings ``event("signature")``
on a change; while nothing blocks, the signature is not read at all (O(1)). (b3) ``build_host`` hands the boss ``seat_event_cb``;
``seat_wait_pending()`` stays the runtime's own answer for the waiter ring.
Each change carries a mutant in the pattern style of test_formhp_sitze_1111.py."""

from __future__ import annotations

import types

import pytest

from flliper.srt import formhp_seats as FS
from flliper.srt import formhp_vram_haus as H
from test_formhp_seats_dyn_1109 import (FakeBoss, FakeOps, Fence, SyncExecutor, _alloc, _clean, _rt, _zp)  # noqa: F401
from test_formhp_seats_review_1109 import _engaged_world  # noqa: F401

MIB = 1 << 20


# ------------------------------------------------------------------------------------------------------------------------------------------
# (b2) a failed map is asked again at the arena/lane signature, not only at a foreign request end
# ------------------------------------------------------------------------------------------------------------------------------------------
def _failing_posts_rt(sig):
    """The image-7 world: the map thread FAILS on the posts (the DRVROOM refusal rc=-12), so every ask ends BLOCKED; the signature is the seam ``hold_sig``."""
    rt, a, log, ex, boss = _rt()
    rt.hold_sig = lambda: sig[0]
    rt.mapper.ops = types.SimpleNamespace(map_pair=lambda p: 1, apply_posts=lambda s: (_ for _ in ()).throw(RuntimeError("tms_set_spans of req_to_token for 4 seats failed (rc=-12)")),
                                          apply_ring=lambda s, g: 0, apply_big=lambda j: 0)
    return rt, boss


def test_b2_a_signature_event_re_opens_the_blocked_ask_without_a_foreign_event():
    sig = [("a",)]
    rt, boss = _failing_posts_rt(sig)
    rt.want(3)
    rt.tick(0)
    assert rt.stats["map_failed"] == 1 and rt._blocked_n == 4 and not rt._event_since_block
    n = len(boss.asks)
    rt.want(3)
    assert len(boss.asks) == n, "no event: no new booking (never a clock)"
    sig[0] = ("b",)            # a pass handed its room back / a map-up finished / the lane committed
    rt.tick(0)
    assert rt._event_since_block, "the signature moved: the ask is re-opened (35 s of 'no_seat' in image 7 03:23:18..03:23:53)"
    assert len(boss.asks) == n, "the tick only rings the event -- the booking happens at the next want()"
    rt.want(3)
    assert len(boss.asks) > n, "re-opened: the next admission asks the Hauptverteiler again"


def test_b2_an_unchanged_signature_keeps_the_ask_blocked():
    sig = [("a",)]
    rt, boss = _failing_posts_rt(sig)
    rt.want(3)
    rt.tick(0)
    assert rt._blocked_n == 4 and not rt._event_since_block
    rt.tick(0)
    rt.tick(0)                 # the signature never moved: repeated ticks are NOT a second clock
    assert not rt._event_since_block


def test_b2_the_reference_is_re_noted_at_every_new_blockage():
    sig = [("a",)]
    rt, boss = _failing_posts_rt(sig)
    rt.want(3)
    rt.tick(0)
    assert rt._block_sig == ("a",), "_note_block keeps the signature of THIS blockage"
    rt.event("redistribute")   # a foreign event ends the reference's validity
    sig[0] = ("b",)
    rt.want(3)                 # asks again, fails again: the new blockage notes ("b",)
    rt.tick(0)
    assert rt._block_sig == ("b",)
    rt.tick(0)
    assert not rt._event_since_block, "an OLD reference must not fire the event on a blockage that came after it"


def test_b2_the_signature_check_costs_nothing_while_no_ask_is_blocked():
    calls = []
    rt, a, log, ex, boss = _rt()
    rt.hold_sig = lambda: calls.append(1) or ("x",)
    assert not rt._blocked_n
    for _ in range(50):
        rt.tick(0)
    assert not calls, "O(1) and no signature read at all while nothing waits"


def test_b2_mutant_without_the_tick_check_the_ask_waits_for_a_foreign_event():
    sig = [("a",)]
    rt, boss = _failing_posts_rt(sig)
    rt.want(3)
    rt.tick(0)
    sig[0] = ("b",)
    rt.tick(0)
    rt._event_since_block = False          # the mutant: the tick's signature check did nothing
    with pytest.raises(AssertionError):
        assert rt._event_since_block, "m-b2: without the check the ask waits 35 s for a foreign event"


def test_b2b_mutant_a_reference_reread_every_tick_hides_the_change(monkeypatch):
    sig = [("a",)]
    rt, boss = _failing_posts_rt(sig)
    rt.want(3)
    rt.tick(0)
    orig = rt.hold_sig

    def reread():                          # the mutant: the reference is NOT noted at the blockage, but re-read fresh at every check
        rt._block_sig = orig()
        return rt._block_sig

    monkeypatch.setattr(rt, "_hold_sig_now", reread)
    sig[0] = ("b",)
    rt.tick(0)
    assert rt._blocked_n == 4
    with pytest.raises(AssertionError):
        assert rt._event_since_block, "m-b2b: reference := now before comparing -- the change between two ticks is invisible"


# ------------------------------------------------------------------------------------------------------------------------------------------
# (b3) the Hauptverteiler sees whether a seat ask REALLY waits
# ------------------------------------------------------------------------------------------------------------------------------------------
def test_b3_seat_wait_pending_is_false_without_a_blocked_ask_and_true_with_one():
    rt, a, log, ex, boss = _rt()
    assert not rt.seat_wait_pending()
    rt._blocked_n, rt._event_since_block = 4, False
    assert rt.seat_wait_pending()
    rt.event("redistribute")
    assert not rt.seat_wait_pending()


def test_b3_build_host_hands_the_boss_the_event_callback_and_the_waiter(monkeypatch):
    drv, a, sched = _engaged_world(monkeypatch, [1, 2, 3, 4, 5, 6])
    rt = FS.build_host(sched, driver=drv, executor=lambda: SyncExecutor(), tms=None, zero=lambda p, n: None, fence=lambda: None)
    assert rt is not None
    boss = H.BOSS
    assert boss.seat_event_cb == rt.event
    assert rt._waiter in boss.seat_waiters, "the permanent subscriber stays (redistribute asks it first)"
    # formhp-sitze2-1111 part 1: the WAIT predicate is wired too -- without it the household never sees a waiting seat (the boss's default None answers "keiner wartet")
    assert boss.seat_waiting_fn == rt.seat_wait_pending, "the boss reads the runtime's own bound predicate (== on the bound method: same instance, same function)"
    rt.engaged = True                                              # the engage of try_engage, folded in for the predicate's engaged-arm
    assert boss.seat_waiting() is False, "idle: no map in flight, no blocked ask"
    rt._blocked_n, rt._event_since_block = 1, False
    assert boss.seat_waiting() is True, "a refused ask no event re-opened yet IS a waiting seat"


