# SPDX-License-Identifier: Apache-2.0
"""formhp-ll3-1114 (LL3B5): the idle cascade plans nothing while nothing it is built on moves, once the V100s refused every idle job.

METAL (boot ..._ac48d29253_1114_145319.D.log = XC6B5b, host=IDLE, 3080 at 115-131 W / P2 / 1710 MHz / util 0): every ~2 s ``FORMHP-SWAP-PEER seat=0/1 job=264 land n=66 ... mb=182.5``
on BOTH 3080s, each followed by ``FORMHP-SWAP V100-NACK job=264 LAND refused by peer 3 (seat 2) layer 12 expert 308 capacity 104 held 102 -- job DROPPED``; the IDLEKPI episode lines
name ``top_thread=formhp-swap-peer0 / peer1`` (spin_share_cpu 0.025-0.034) with spin_share_gpu 0. The idle push plans UNBOUNDED jobs on every idle iteration (CascadeSwapDriver.idle_tick) and
the plan is the same each time: nothing it is built on changes at idle. The driver is the real ``CascadeSwapDriver.idle_tick`` on a bare instance (``object.__new__``); ``_advance`` is the
only stand-in (it books a V100 NACK like ``_nack`` does: ``skips["v100_nack"] += 1``, state stays IDLE). FAKE (CPU, no card). Every docstring names the MUTANT that turns the test red.
"""
from __future__ import annotations

import os
import threading
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt.layers.moe import formhp_swap_cascade as sc  # noqa: E402


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.delenv(sc.IDLE_NACK_LATCH_ENV, raising=False)


def _driver(nack_per_tick=1):
    d = object.__new__(sc.CascadeSwapDriver)
    d.disabled = None
    d.state = d.IDLE
    d.skips = {}
    d.jobs_done = 0
    d.backlog = 0
    d._last_took = 0
    d._last_round_t = -1e9                       # no round for ever: quiet
    d.settings = SimpleNamespace(seed_round_s=0.01)
    d.executor = SimpleNamespace(tuner=None, obs=np.zeros(4), tables=SimpleNamespace(gen=1))
    d.host = SimpleNamespace(next_layer=0, lanes=None)
    d.device = torch.device("cpu")
    d.idle_ticks = d.ticks = 0
    d._tick_ev = threading.Event()
    d._caps = {(0, 4): 104, (1, 4): 104}
    d.external_seats = (3, 4)
    d.calls = []
    gen = {"g": 1}
    d._tables_gen_key = lambda: (7, gen["g"], 0)
    d._gen = gen

    def _advance():
        d.calls.append("advance")
        d.skips["v100_nack"] = d.skips.get("v100_nack", 0) + nack_per_tick    # a LAND refused by a V100: job DROPPED, driver back at IDLE

    d._advance = _advance
    return d


def test_1_four_idle_nacks_in_a_row_arm_the_latch_and_the_fifth_tick_plans_nothing():
    """LATCH default 4: ticks 1-4 advance (each ends in a V100 NACK), tick 5 returns False WITHOUT calling _advance (``idle_latched`` counted). MUTANT: no latch (the plan loop of before: _advance every tick)
    / the latch armed at the first NACK (the idle re-placement of other layers is cut short) -> red."""
    d = _driver()
    for i in range(4):
        assert d.idle_tick() is False
        assert len(d.calls) == i + 1 and (d.__dict__.get("_ll3_latch") is None or i == 3)
    assert d.skips.get("idle_latch_set") == 1 and d._ll3_latch is not None
    n = len(d.calls)
    for _ in range(50):
        assert d.idle_tick() is False
    assert len(d.calls) == n and d.skips["idle_latched"] == 50, (len(d.calls), n)


def test_2_a_placement_change_lifts_the_latch():
    """The tables generation moves (a commit / a KV row change): the next idle tick advances again (``idle_unlatched``). MUTANT: the generation is not in the view -> the latch never lifts -> red."""
    d = _driver()
    for _ in range(4):
        d.idle_tick()
    n = len(d.calls)
    d.idle_tick()
    assert len(d.calls) == n
    d._gen["g"] += 1
    d.idle_tick()
    assert len(d.calls) == n + 1 and d.skips["idle_unlatched"] == 1


def test_3_decode_heat_and_home_counts_lift_the_latch():
    """A decode window observed (``executor.obs`` moves) or the host's home count of a (layer, tier) changed (``_caps``, a grow / a reconcile): the latch lifts. MUTANT: heat or caps missing from the view -> red."""
    for mutate in (lambda d: d.executor.obs.__setitem__(0, 1.0), lambda d: d._caps.__setitem__((0, 4), 105)):
        d = _driver()
        for _ in range(4):
            d.idle_tick()
        n = len(d.calls)
        mutate(d)
        d.idle_tick()
        assert len(d.calls) == n + 1


def test_4_a_running_batch_ends_the_latch_and_the_run():
    """running=True clears the latch and the run count: after the batch the idle phase starts from scratch (4 more NACKs to latch). MUTANT: the latch survives a batch -> the first idle tick after it does not plan -> red."""
    d = _driver()
    for _ in range(4):
        d.idle_tick()
    assert d._ll3_latch is not None
    assert d.idle_tick(running=True) is False and d._ll3_latch is None
    n = len(d.calls)
    for i in range(3):
        d.idle_tick()
    assert len(d.calls) == n + 3 and d._ll3_latch is None
    d.idle_tick()
    assert d._ll3_latch is not None


def test_5_a_commit_resets_the_run():
    """3 NACK ticks, a tick that commits (jobs_done moves), 3 more NACK ticks: no latch (the idle re-placement made progress). MUTANT: the run is not reset by a commit -> latched at the 4th NACK -> red."""
    d = _driver()
    for _ in range(3):
        d.idle_tick()

    def _commit():
        d.calls.append("commit")
        d.jobs_done += 1

    adv = d._advance
    d._advance = _commit
    d.idle_tick()
    d._advance = adv
    for _ in range(3):
        d.idle_tick()
    assert d.__dict__.get("_ll3_latch") is None and d.skips.get("idle_latch_set") is None


def test_6_the_nack_hold_deadline_is_not_a_view_change():
    """The 30 s brake releasing a hold changes ``v100_hold`` / ``v100_hold_info`` only: the view is the same, the latch stays. MUTANT: the holds are part of the view (the clock the latch removes comes back) -> red."""
    d = _driver()
    for _ in range(4):
        d.idle_tick()
    d.__dict__["v100_hold"] = {(5, 4): 1.0}
    d.__dict__["v100_hold_info"] = {(5, 4): {"t0": 0.0}}
    n = len(d.calls)
    d.idle_tick()
    assert len(d.calls) == n


def test_7_the_switch_zero_is_the_old_loop():
    """FLLIPER_FORMHP_IDLE_NACK_LATCH=0: 30 ticks, 30 advances, never a latch. MUTANT: the switch is ignored -> red."""
    os.environ[sc.IDLE_NACK_LATCH_ENV] = "0"
    try:
        d = _driver()
        for _ in range(30):
            d.idle_tick()
        assert len(d.calls) == 30 and d.__dict__.get("_ll3_latch") is None
    finally:
        os.environ.pop(sc.IDLE_NACK_LATCH_ENV, None)


def test_8_a_tick_without_a_nack_never_counts():
    """Jobs that are not refused (no ``v100_nack`` booked) never arm the latch. MUTANT: every idle tick counts -> latched although nothing was refused -> red."""
    d = _driver(nack_per_tick=0)
    for _ in range(20):
        d.idle_tick()
    assert len(d.calls) == 20 and d.__dict__.get("_ll3_latch") is None


def test_9_a_nack_that_leaves_the_driver_one_tick_short_of_idle_still_counts():
    """The drop of a refused job can leave the state one tick short of IDLE: the NACK is counted at ITS tick, the latch is armed at the first tick the driver is IDLE and never half way through a job.
    MUTANT: the NACK counts only when the state is IDLE at that very tick (the run never reaches the limit) -> red."""
    d = _driver()
    busy = {"on": False}

    def _advance():
        d.calls.append("advance")
        d.skips["v100_nack"] = d.skips.get("v100_nack", 0) + 1
        d.state = d.STAGING_UP if busy["on"] else d.IDLE

    d._advance = _advance
    busy["on"] = True
    for _ in range(4):
        d.idle_tick()
    assert d.__dict__.get("_ll3_latch") is None, "armed while a job was in flight"
    busy["on"] = False
    d.state = d.IDLE
    d.idle_tick()
    assert d._ll3_latch is not None
