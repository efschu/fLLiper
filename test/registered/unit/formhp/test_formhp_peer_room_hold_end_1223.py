# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1223 (Qwen): the exchange stands clear for a peer room only as long as the room needs it.

Qwen 92787686a3, 23.12.2026 (/tmp/qw/v2/D.log): "FORMHP-PEER-ROOM tier=1 seq=.. failed: 193 of 255 victim(s) of the tail have no partner home" 140 times in five minutes, and from the
hold one of them had set, not one exchange to the end of the log (pf2b_holds=1, no pf2b_hold_released, pf2b_hold_ticks 683 -> 3494, prefill_skips standing at 461). Only the
end of a PF2b episode released that hold; the boot had none (episodes from 2 million pending tokens), and a room of a 3080 is asked for by every wide pass of today's path.

The world is test_formhp_vramboss_s4d_1109's (the real planning functions and the real request book over a driver double); the exchange's executor is the real class, its hold the real
one."""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

import test_formhp_vramboss_s4d_1109 as S4  # noqa: E402
from flliper.srt.layers.moe import formhp_bufswap_exec as BX  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as sc  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=12, suite="base-a-test-cpu")

_clean, ctl = S4._clean, S4.ctl
D = sc.CascadeSwapDriver


def _host(d, flights=()):
    bx = BX.BufSwapHost.__new__(BX.BufSwapHost)
    bx.drv, bx.flights, bx.switched = d, list(flights), []
    d._bufswap = bx
    return bx


def _drv(ctl, monkeypatch, homes=True, tier=1, kept=0):
    """``homes``: the tail's victims find homes on the V100s; else none has one (no relay from a 3080 to a V100, every card full)."""
    for k in (sc.PEER_ROOM_BUFSWAP_ENV, sc.PEER_ROOM_NO_CPU_DST_ENV):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("FLLIPER_FORMHP_PEER_RELAY", "1" if homes else "0")
    d = S4._world(v100_homes=(4, 4))
    S4._attach(d, ctl)
    jobs = S4._launched(d)
    d.peer_room_request(tier, {0: kept, 1: kept}, 100.0)
    assert d._peer_room_req[tier]["state"] == "want-out"
    return d, jobs


def test_a_room_nobody_can_empty_never_stops_the_exchange(ctl, monkeypatch):
    held = BX.STATS.get("pf2b_holds", 0)
    for busy in ((), (object(),)):                                         # also with groups under way: they stay
        d, jobs = _drv(ctl, monkeypatch, homes=False)
        bx = _host(d, busy)
        for i in range(5):
            assert D._peer_room_plan_now(d) is False and jobs == []
            assert bx.__dict__.get("pf2b_hold") is None and bx.flights == list(busy)
            assert not d._peer_room_req and d.skips["peer_room_cpu_dst"] == i + 1          # failed by name, as before
            d.peer_room_request(1, {0: 0, 1: 0}, 100.0)                    # the next wide pass asks again
    assert BX.STATS.get("pf2b_holds", 0) == held


def test_the_hold_ends_with_the_room_that_asked_for_it(ctl, monkeypatch):
    d, jobs = _drv(ctl, monkeypatch, kept=1)
    bx = _host(d, [object()])
    assert D._peer_room_plan_now(d) is False and bx.pf2b_hold == BX.PEER_ROOM_HOLD          # a load is still writing: stand clear, nothing new
    bx.flights.clear()
    assert D._peer_room_plan_now(d) is True and len(jobs) == 1 and d._peer_room_req[1]["state"] == "out-launched"
    for _ in range(3):
        assert D._peer_room_plan_now(d) is False and bx.pf2b_hold == BX.PEER_ROOM_HOLD      # its job is under way: the rows it fills are free in the tables only
    released = BX.STATS.get("pf2b_hold_released", 0)
    for state in ("lend-sent", "lent", "want-return", "return-sent"):      # committed: the tail lies behind the cascade's bound
        d._peer_room_put(1, state=state)
        assert D._peer_room_plan_now(d) is False and bx.pf2b_hold is None
    assert BX.STATS["pf2b_hold_released"] == released + 1


@pytest.mark.parametrize("how", ["fails", "is aborted", "came back"])
def test_whatever_ends_the_room_ends_the_hold(ctl, monkeypatch, how):
    d, jobs = _drv(ctl, monkeypatch, kept=1)
    bx = _host(d)
    assert D._peer_room_plan_now(d) is True and bx.pf2b_hold == BX.PEER_ROOM_HOLD
    if how == "fails":
        D._peer_room_fail(d, 1, "refused")
    elif how == "is aborted":
        d._peer_room_del(1)
    else:
        d._peer_room_put(1, state="back", job=-1)
    if how == "fails" and d._peer_room_req:
        assert d._peer_room_req[1]["state"] == "back"                      # victims of the job on their way home: no stillness needed for that
    D._peer_room_plan_now(d)
    assert bx.pf2b_hold is None and jobs


def test_homes_that_were_there_at_the_first_look_and_are_gone_at_the_second(ctl, monkeypatch):
    d, jobs = _drv(ctl, monkeypatch, kept=0)
    bx = _host(d, [object()])
    assert D._peer_room_plan_now(d) is False and bx.pf2b_hold == BX.PEER_ROOM_HOLD
    bx.flights.clear()
    monkeypatch.setenv("FLLIPER_FORMHP_PEER_RELAY", "0")
    assert D._peer_room_plan_now(d) is False and jobs == [] and not d._peer_room_req
    assert bx.pf2b_hold is None                                            # in the same boundary: the executor's tick behind it exchanges


def test_a_hold_an_episode_took_over_is_the_episodes(ctl, monkeypatch):
    d, _jobs = _drv(ctl, monkeypatch, kept=1)
    bx = _host(d)
    n = BX.STATS.get("pf2b_holds", 0)
    assert D._peer_room_plan_now(d) is True
    bx.hold_for_pf2b(True, "pf2b place swap")                              # formhp_pf2b_swapbuild.bufswap_hold
    assert bx.pf2b_hold == "pf2b place swap" and BX.STATS["pf2b_holds"] == n + 1
    d._peer_room_del(1)
    for _ in range(3):
        D._peer_room_plan_now(d)
        assert bx.pf2b_hold == "pf2b place swap"
    bx.hold_for_pf2b(True, BX.PEER_ROOM_HOLD)                              # a room inside the episode changes nothing
    D._peer_room_plan_now(d)
    assert bx.pf2b_hold == "pf2b place swap"
    bx.hold_for_pf2b(False, "episode end")
    assert bx.pf2b_hold is None


def test_a_v100s_room_keeps_the_hold_until_it_is_gone(ctl, monkeypatch):
    """A PF2b stage asked for it: between its lend and the episode's own hold nothing new is loaded into a row the place swap plans with."""
    d, _jobs = _drv(ctl, monkeypatch, kept=1)
    bx = _host(d)
    assert D._peer_room_plan_now(d) is True
    d._peer_room_put(S4.T4, state="lent", kept={0: 1, 1: 1}, seq=9)
    d._peer_room_del(1)
    D._peer_room_plan_now(d)
    assert bx.pf2b_hold == BX.PEER_ROOM_HOLD
    d._peer_room_del(S4.T4)
    D._peer_room_plan_now(d)
    assert bx.pf2b_hold is None


def test_the_exchange_really_goes_on(monkeypatch, ctl):
    """In the integration rig: hot experts wait below the 5090, a hopeless room is asked for at every boundary -- they come up all the same. MUTANT: the hold without its end."""
    import test_formhp_bufswap_integration_1120 as BI

    monkeypatch.setenv("FLLIPER_FORMHP_PROMO", "0")

    def run(end):
        BI.ke.set_boot_tokens(None)
        BI.ke.install(None)
        for k, v in list(BX.STATS.items()):
            BX.STATS[k] = type(v)() if isinstance(v, (int, float)) else v
        rig = BI.Rig(monkeypatch, plan_thread=False, xchg=True)
        try:
            rig.settle()
            rig.bx.hold_for_pf2b(True, BX.PEER_ROOM_HOLD)                  # as the boot stood: the room has failed, its hold is still there
            rig.d._peer_room_req, rig.d._peer_ctx = {}, object()
            with monkeypatch.context() as m:
                if not end:
                    m.setattr(D, "_peer_room_hold_end", lambda self: None)
                T = BI.np.asarray(rig.w.mirror.tier_of)
                low = [(l, int(BI.np.flatnonzero(T[l] == BI.P1)[0])) for l in range(rig.L)]
                for l, e in low:
                    rig.heat[l, e] = 500.0
                rig.run(60)
            T = BI.np.asarray(rig.w.mirror.tier_of)
            return sum(int(T[l, e]) == BI.H for l, e in low), len(low), BX.STATS.get("pf2b_hold_ticks", 0)
        finally:
            BI.ke.install(None)

    up, n, ticks = run(True)
    assert up == n and ticks <= 1
    up, n, ticks = run(False)
    assert up == 0 and ticks > 50
