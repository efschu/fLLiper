# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-ownswitch-1126 (242): the PF2b episode's own cascade hold does not keep back the switch its place swap waits for.

Z1D43 (9ab28fbcc5), episode 7 (206478 tokens): "episode=7 PREP phases ms: plan 30 | book 37 | swap 57536 | lend 1 | ...", "FORMHP-PF2B-RUN
episode=7: the booked rows were not mapped within 4 events (FORMHP-PF2B-SWAPBUILD: the buffer-swap executor still has 0 group(s) in flight and 2 published",
"RELOC-EV job=1516 kind=ring mode=chain moves=2 wall_ms=55812.6 work_ms=11.0 ... top=gate_lendack_commit:55392" -- the request took 78.8 s (the ones beside it
44-46 s). The booking's hold (``want(cascade, who="pf2b", bound=2.0 * episode_s)``, 2 x 206478 / 7411 tok/s = 55.7 s) kept back the COMMIT of the published
switch whose end the place swap of the SAME episode waited for."""

import types

import pytest

from flliper.srt import formhp_lendack as LA


class Clock:
    def __init__(self, t=1000.0):
        self.t = float(t)

    def __call__(self):
        return self.t


@pytest.fixture
def world(monkeypatch):
    for k in (LA.ENV, LA.BOUND_ENV, LA.PF2B_OWN_ENV, "FLLIPER_FORMHP_LENDACK_PLACE_EXEMPT", "FLLIPER_FORMHP_LENDACK_PLACE_ROOM_FREE"):
        monkeypatch.delenv(k, raising=False)
    LA.reset_for_tests()
    LA.STATS.pop("pf2b_own_switch_through", None)
    clock = Clock()
    job = types.SimpleNamespace(room=None, moves=((0, 1, 0, 0, 1),), flip=False)           # RELOC-EV job=1516 kind=ring moves=2
    bx = types.SimpleNamespace(pf2b_hold="pf2b place swap", switched=[object(), object()], flights=[])   # "0 group(s) in flight and 2 published"
    drv = types.SimpleNamespace(room_wanted=0.0, job=job, skips={}, _idle=False, _bufswap=bx)
    LA.want(drv, clock=clock, who="pf2b", bound=2.0 * (206478 / 7411.0))                    # the booking: 55.7 s
    assert drv.room_wanted > 0.0 and LA._bound_of(drv, "pf2b") == pytest.approx(55.72, abs=0.01)
    yield drv, bx, job, clock
    LA.reset_for_tests()


def test_242_the_published_switch_commits_under_the_episode_s_own_hold(world, caplog):
    drv, bx, job, clock = world
    clock.t += 8.0                                                    # Four small passes bridged, the swap still waits
    assert LA.pf2b_waits_for(drv, job) is True
    with caplog.at_level("INFO"):
        assert LA.defer(drv, "commit", job, clock=clock) is False     # before: True until the 55.7 s net lapsed
    assert any("FORMHP-LENDACK PF2B-OWN-SWITCH #1: the commit of job" in r.getMessage() and "8000 ms old, net 56 s" in r.getMessage() for r in caplog.records)
    assert LA.defer(drv, "land", job, clock=clock) is False           # a flip job's LAND is the same step of the same job
    assert LA.STATS["pf2b_own_switch_through"] == 2 and LA.STATS["defer_commit"] == 0
    assert drv.room_wanted > 0.0                                      # the hold itself stands: the episode's end is its event


def test_242_the_hold_still_keeps_everything_else_back(world):
    drv, bx, job, clock = world
    clock.t += 8.0
    assert LA.defer(drv, "job", clock=clock) is True                  # no new job starts inside the episode
    other = types.SimpleNamespace(room=None, moves=(), flip=False)
    assert LA.defer(drv, "commit", other, clock=clock) is True        # a job that is not the running one
    assert LA.defer(drv, "prepare", job, clock=clock) is True         # only the step the swap waits for goes
    assert LA.STATS.get("pf2b_own_switch_through", 0) == 0


def test_242_no_executor_hold_no_published_switch_no_exception(world):
    drv, bx, job, clock = world
    clock.t += 8.0
    bx.switched = []                                                  # nothing published: the swap does not wait for this job
    assert LA.pf2b_waits_for(drv, job) is False and LA.defer(drv, "commit", job, clock=clock) is True
    bx.switched = [object()]
    bx.pf2b_hold = None                                               # the executor is not held: no place swap is waiting
    assert LA.pf2b_waits_for(drv, job) is False and LA.defer(drv, "commit", job, clock=clock) is True
    drv._bufswap = None
    assert LA.pf2b_waits_for(drv, job) is False
    assert LA.pf2b_waits_for(drv, None) is False and LA.pf2b_waits_for(None, job) is False


def test_242_a_room_s_wish_beside_the_episode_holds_as_before(world):
    drv, bx, job, clock = world
    clock.t += 1.0
    LA.want(drv, clock=clock, who="room")                             # a refused chunk room asks again at its next decision: the channel is its first
    assert LA.defer(drv, "commit", job, clock=clock) is True
    LA.next_decision(drv, who="room")
    assert LA.defer(drv, "commit", job, clock=clock) is False         # only the episode's hold is left


def test_242_switch_off_is_the_wait_of_the_device(world, monkeypatch):
    drv, bx, job, clock = world
    monkeypatch.setenv(LA.PF2B_OWN_ENV, "0")
    clock.t += 8.0
    assert LA.defer(drv, "commit", job, clock=clock) is True
    clock.t += 48.0                                                   # 56 s after the booking: the net lapsed
    assert LA.defer(drv, "commit", job, clock=clock) is False and LA.STATS["expired"] == 1
