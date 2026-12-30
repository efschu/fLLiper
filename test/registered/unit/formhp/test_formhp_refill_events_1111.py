# SPDX-License-Identifier: Apache-2.0
"""formhp-verein-1111 (review BLOCK on b8523db66b, Wiederbefuellung B1): what really blocks the refill, and no polling.

Evidence: int11b 11:31..11:33 -- 12 refusals in 60 s, 0 growth, 8.6 GiB free, host_slots 2011 instead of 4411: ``if self.seat_waiters`` was true for the whole life of the seats
(the seat runtime registers ``rt._waiter`` as a PERMANENT subscriber; whether a seat really waits is ``rt._blocked_n``).

Pinned: a subscriber that waits for nothing does not block (and the refill grows); a waiter with a refused ask does; a running seat map blocks; the map-thread margin (MAPUP_PARTIAL_MARGIN_MIB)
is taken from the FLOOR arm only; a standing state is re-tried once per real event (100 ticks on a standing state = at most one extra ``_grow_experts``); the async
refusal of a ceiling map-up re-arms the refill once; the closing of an open room ask is announced.
"""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

import concurrent.futures

import pytest


@pytest.fixture(autouse=True)
def _refill_old_two_arm_rule(monkeypatch):
    """formhp-hotfix-1111: these pins keep the old two-arm refill rule (plan line AND floor); the hard-line rule is pinned in test_formhp_refill_1111."""
    monkeypatch.setenv("FLLIPER_FORMHP_REFILL_HARD_LINE", "0")

from flliper.srt import formhp_vram_haus as VH
from test_formhp_surplus_f2_1109 import FakeCeiling, MIB, SeatRt, _acct, _log, boss, probe  # noqa: F401 -- fixtures


def test_a_subscriber_that_waits_for_nothing_does_not_block_and_the_refill_grows(boss):
    _acct(3000.0)
    ex = boss.surplus_exec = FakeCeiling()
    boss.surplus_probe = probe(3000.0)
    rt = SeatRt(blocked=0, serving=False)
    boss.seat_waiters.append(rt._waiter)               # the permanent subscriber of an engaged seat runtime
    assert not boss.seat_waiting() and not boss.seat_serving()
    out = boss.surplus_event("pass_end")
    assert out["grown"] > 0.0 and ex.grown and "entscheidung=gewachsen" in _log()
    rt._blocked_n = 2                                  # now an ask is refused and waits: the seats first
    ex2 = boss.surplus_exec = FakeCeiling()
    assert boss.seat_waiting() and boss.surplus_event("pass_end")["grown"] == 0.0 and ex2.grown == []


def test_the_refill_that_stands_back_for_a_waiting_seat_tells_the_seat_once_per_real_event(boss):
    """formhp-seatwake-1121 (P2B106: a seat ask refused 'Experten-Map-up in Flug' one second before the hand-back closed; the refill said 'Sitz-Warter'
    and nobody told the seat -- 182 s, the warm phase timed out): the surplus event that finds a waiting seat IS the seat's event."""
    _acct(3000.0)
    boss.surplus_exec = FakeCeiling()
    boss.surplus_probe = probe(3000.0)
    rt = SeatRt(blocked=2, serving=False)
    boss.seat_waiters.append(rt._waiter)
    told = []
    boss.seat_event_cb = told.append
    assert boss.surplus_event("handback-closed")["grown"] == 0.0
    assert told == ["surplus:handback-closed"]                       # the seat is asked again at THIS event
    boss.surplus_event("nachgeholt:seat_waiting")                    # the tick's own retry of the standing state is no event: no second call
    assert told == ["surplus:handback-closed"]
    rt._blocked_n = 0                                                # no waiter: nothing to tell, the refill grows
    assert boss.surplus_event("pass_end")["grown"] > 0.0 and told == ["surplus:handback-closed"]


def test_a_running_seat_map_blocks_the_refill_it_does_not_grow_into_the_booked_bytes(boss):
    _acct(3000.0)
    ex = boss.surplus_exec = FakeCeiling()
    boss.surplus_probe = probe(3000.0)
    boss.seat_waiters.append(SeatRt(blocked=0, serving=True)._waiter)
    assert boss.seat_serving()
    out = boss.surplus_event("pass_end")
    assert out["grown"] == 0.0 and ex.grown == [] and "Sitz-Map läuft" in _log()


@pytest.mark.parametrize("patched_margin", [200, 0])   # BOTH differ from the module's own default 64: the plan must follow the PATCHED constant, never a literal baked into the household
def test_the_async_margin_is_taken_from_the_floor_arm_only(boss, monkeypatch, patched_margin):
    from flliper.srt import formhp_kv_elastic as ke

    monkeypatch.setattr(ke, "MAPUP_PARTIAL_MARGIN_MIB", patched_margin)   # patch the REAL executor module; the household reads the constant off it by getattr

    class _Exec(FakeCeiling):                                             # production lookup, reproduced: ``sys.modules[type(ex).__module__]`` resolves to the EXECUTOR's module
        __module__ = ke.__name__

    _acct(3000.0)
    ex = boss.surplus_exec = _Exec()
    boss.surplus_probe = probe(3000.0, line=0.0)       # the plan arm binds (3000 - 1024 = 1976): NO margin on it, for EVERY patched margin
    boss.surplus_event("pass_end")
    assert ex.grown == [pytest.approx(1976.0)]
    ex2 = boss.surplus_exec = _Exec()
    boss.surplus_probe = lambda: {"avail_mib": 3000.0, "line_mib": 2000.0, "reserve_mib": 0.0, "prefill_waits": False, "note": "t"}   # the floor arm binds: 3000 - 2000 = 1000
    boss.surplus_event("pass_end")
    assert ex2.grown == [pytest.approx(1000.0 - patched_margin)]           # the planned figure sinks by EXACTLY the patched margin (200 -> 800, 0 -> 1000)


def test_a_standing_state_is_retried_once_per_event_not_every_tick(boss):
    h = _acct(3000.0)
    ex = boss.surplus_exec = FakeCeiling()
    boss.surplus_probe = probe(3000.0)
    h.state = VH.IN_USE
    calls = []
    orig = boss._grow_experts

    def counting(card, source, why):
        calls.append(source)
        return orig(card, source, why)

    boss._grow_experts = counting

    def kv_tick():                                      # ``HostKvElastic.surplus_deliver``: the remembered event goes to the household once
        src, ex._surplus_due = getattr(ex, "_surplus_due", None), None
        if src is not None:
            boss.surplus_event(f"nachgeholt:{src}")

    boss.surplus_event("pass_end")                      # the real event: refused (pass in use), remembered once
    n0 = len(calls)
    for _ in range(100):
        kv_tick()
    assert len(calls) - n0 <= 1, calls                  # the one retry; the same state again arms nothing
    assert getattr(ex, "_surplus_due", None) is None
    h.state = VH.IDLE                                   # the pass ended: the closing event grows
    out = boss.surplus_event("room_landed")
    assert out["grown"] > 0.0


def test_the_async_refusal_of_a_ceiling_map_up_rearms_the_refill_once_bounded():
    from test_formhp_surplus_experts_1109 import BOOT, V, _world, ke

    w = _world()
    ex = w.ex
    for n in range(1, 5):
        ex.arena.set_k_cap(BOOT + 2)
        ch = ke.Change("shrink", ex.tokens, ex.tokens, ex.k, ex.k)
        ch.arena_mib = 5.0
        fut = concurrent.futures.Future()
        fut.set_result((V.ROOM_REFUSED_RC, 1.0, 1.0))
        ex._mapup = {"k_to": BOOT + 2, "tokens_to": ex.tokens, "fut": fut, "t_submit": 0.0, "ch": ch, "a0": 0, "pipe": None, "ceiling_from": BOOT}
        ex._surplus_due = None
        assert ex.mapup_finish() is None
        assert ex._surplus_due == ("ceiling-refused-on-map" if n <= 3 else None), n    # re-armed for the KV tick; bounded at 3 consecutive refusals


def test_the_refusal_stop_after_three_is_named_and_a_commit_ends_it(caplog):
    import logging

    from test_formhp_surplus_experts_1109 import BOOT, V, _world, ke

    w = _world()
    ex = w.ex

    def refuse_once():                                      # one ceiling map-up refused on the map thread (the driver-room floor moved between measuring and mapping)
        ex.arena.set_k_cap(BOOT + 2)
        ch = ke.Change("shrink", ex.tokens, ex.tokens, ex.k, ex.k)
        ch.arena_mib = 5.0
        fut = concurrent.futures.Future()
        fut.set_result((V.ROOM_REFUSED_RC, 1.0, 1.0))
        ex._mapup = {"k_to": BOOT + 2, "tokens_to": ex.tokens, "fut": fut, "t_submit": 0.0, "ch": ch, "a0": 0, "pipe": None, "ceiling_from": BOOT}
        ex._surplus_due = None
        assert ex.mapup_finish() is None

    for n in range(1, 4):
        refuse_once()
        assert ex._surplus_due == "ceiling-refused-on-map", n      # each of the first three refusals re-arms the refill for the KV tick
        assert ex._ceil_retry == n, n
    with caplog.at_level(logging.WARNING, logger=ke.logger.name):
        refuse_once()
    assert ex._surplus_due is None                                 # the fourth: the refill is NOT re-armed any more
    assert "NOT re-armed any more" in caplog.text                  # ... and the stop itself is named on the log (no silent give-up)
    ch = ke.Change("shrink", ex.tokens, ex.tokens, ex.k, ex.k)     # a COMMIT of a map-up (the committed give-back's fill) ends the stop: the count starts anew
    ch.arena_mib, ch.parts = 0.0, {}
    fut = concurrent.futures.Future()
    fut.set_result((0, 1.0, 1.0))
    ex._mapup = {"k_to": ex.k, "tokens_to": ex.tokens, "fut": fut, "t_submit": 0.0, "ch": ch, "a0": int(ex.arena.mapped(ex.k)), "pipe": None}
    ex.mapup_finish()
    assert ex._ceil_retry == 0
    refuse_once()                                                  # after the reset the refusal re-arms again (budget 3, per new event-budget)
    assert ex._surplus_due == "ceiling-refused-on-map"


def test_closing_an_open_room_ask_announces_itself_for_the_refill(boss):
    h = _acct(3000.0)
    ex = boss.surplus_exec = FakeCeiling()
    h._wait_ep = {"kind": "x", "t0": 0.0, "n": 1, "waited": 0, "said": None, "t_last": 0.0}
    h._close_wait(granted=False)
    assert getattr(ex, "_surplus_due", None) == "wait-closed"


def test_a_real_event_resets_the_async_refusal_count_a_retry_does_not(boss):
    _acct(3000.0)
    ex = boss.surplus_exec = FakeCeiling()
    boss.surplus_probe = probe(3000.0)
    ex._ceil_retry = 5
    boss.surplus_event("nachgeholt:ceiling-refused-on-map")
    assert ex._ceil_retry == 5                         # the retry of a chain keeps the count
    boss.surplus_event("pass_end")
    assert ex._ceil_retry == 0                         # a real event starts a new budget
