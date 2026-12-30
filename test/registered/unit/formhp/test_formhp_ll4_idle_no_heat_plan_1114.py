# SPDX-License-Identifier: Apache-2.0
"""formhp-ll4-1114 (LL4B5 / Z4C): the idle advance plans no pair (heat) job -- experts are re-placed during the decode only (NF FORM B rule 12.11.).

METAL (boot ..._d3c02df2ad_1114_190632.D.log = Z4B17): after the request blips the idle advance planned heat pair jobs again (FORMHP-SWAP-PEER seat=0/1 job=84 land n=107/59;
job=89 land n=16/25, one second after the 30 s NACK-hold brake released the holds): the 3080s at 150 W, then P8 again. The real ``_plan_body`` of a bare driver (``object.__new__``) runs
with the helpers it calls stubbed; ``_take_pre`` (the first step of the pair plan) raises a sentinel when it is reached. FAKE (CPU, no card). Every docstring names the MUTANT that turns the test red.
"""
from __future__ import annotations

import os
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt.layers.moe import formhp_swap_cascade as sc  # noqa: E402


class _Reached(Exception):
    """the pair plan's first step was reached"""


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.delenv(sc.IDLE_NO_HEAT_PLAN_ENV, raising=False)
    monkeypatch.setattr(sc, "static_partner_tiers", lambda d: ())


def _driver(aux=(False, None, None), nodecode=True, idle=True):
    d = object.__new__(sc.CascadeSwapDriver)
    d.skips = {}
    d.prewait_stats = {}
    d.backlog, d._last_took = 5, 3
    d._bpfix_said = True
    d._idle = idle
    d._nodecode = nodecode
    d.settings = SimpleNamespace(idle_push=True, background=True)
    d.launched = []
    d.urgent_now = lambda: False
    d._aux_step = lambda: aux
    d._aux_local = lambda: False
    d._flip_on = lambda: True
    d._flip_off_named = True
    d._lp_pending = None
    d._aux_fx = None

    def _take_pre(unbounded):
        raise _Reached(unbounded)

    d._take_pre = _take_pre
    d._ring_launch = lambda moves, caps: d.launched.append(("ring", len(moves))) or True
    d._aux_check_moves = lambda mv: None
    d._check_flip = lambda mv: None
    d._aux_apply_fx = lambda: None
    d._ring_back_take_trim = lambda r: r
    d.mailbox = SimpleNamespace(slots=8, bar=None)
    return d


def test_1_no_decode_no_pair_plan():
    """Nothing decodes (idle advance): ``_plan_body`` returns before the pair plan is taken or handed to the plan thread; backlog / last_took are cleared (the idle loop may park), the skip is counted.
    MUTANT: the gate dropped -> ``_take_pre`` is reached -> red."""
    d = _driver()
    d._plan_body()
    assert d.skips["idle_no_heat_plan"] == 1 and d.backlog == 0 and d._last_took == 0 and d.launched == []


def test_2_during_the_decode_the_pair_plan_runs_as_before():
    """A running batch / a forward in flight (``_nodecode`` False): the pair plan is reached (the heat swap DURING the decode is the rule). MUTANT: the gate ignores the decode (always on) -> red."""
    d = _driver(nodecode=False)
    with pytest.raises(_Reached):
        d._plan_body()
    assert "idle_no_heat_plan" not in d.skips


def test_3_the_round_boundary_has_no_nodecode_fact():
    """A round-boundary tick (``_plan`` without idle_tick) never set ``_nodecode``: the pair plan is reached. MUTANT: the attribute defaults to True -> red."""
    d = _driver()
    del d.__dict__["_nodecode"]
    with pytest.raises(_Reached):
        d._plan_body()


def test_4_the_switch_zero_is_the_idle_plan_of_before(monkeypatch):
    """FLLIPER_FORMHP_IDLE_NO_HEAT_PLAN=0: the pair plan is reached at idle. MUTANT: the switch is ignored -> red."""
    monkeypatch.setenv(sc.IDLE_NO_HEAT_PLAN_ENV, "0")
    d = _driver()
    with pytest.raises(_Reached):
        d._plan_body()


def test_5_a_room_job_is_still_planned_at_idle(monkeypatch):
    """What the next decode start needs stays: a room move set (out / ladder / back) from ``_aux_step`` is launched at idle (before the gate) and the plan returns. MUTANT: the gate sits before the room
    job (it is cut off) -> ``launched`` stays empty -> red."""
    d = _driver(aux=(True, ([(0, 0, 0, 0, 0, 0)], "back"), None))
    monkeypatch.setattr(sc.CascadeSwapDriver, "_launch_moves", lambda self, moves, kind, extra=None: self.launched.append(("room", kind)) or True)
    d._lent_park_book = lambda lp: None
    d._plan_body()
    assert d.launched == [("room", "back")] and "idle_no_heat_plan" not in d.skips


def test_6_the_ring_of_spares_is_planned_in_the_decode(monkeypatch):
    """The ring job (``aux_flip`` with a ring) is launched during the decode (``_nodecode`` False) and the plan returns before the pair plan. (Z4D 14.11.: at IDLE the ring-park is cut as well, a heat
    re-placement outside the decode -- test_formhp_z4d_idle_ring_prefill_1114.py.) MUTANT: the gate before the ring for every case -> red."""
    monkeypatch.setattr(sc, "_plan_bar", lambda mb: None)
    d = _driver(aux=(True, None, [(0, 0, 0, 0, 0, 0)]), nodecode=False)
    d._plan_body()
    assert d.launched == [("ring", 1)] and "idle_no_heat_plan" not in d.skips


def test_7_idle_tick_sets_and_clears_the_nodecode_fact():
    """``idle_tick(running=False, safe=True, device_busy=False)`` -> ``_nodecode`` True while ``_advance`` runs; ``device_busy=True`` (a forward in flight) -> False; cleared afterwards either way.
    MUTANT: the fact is not derived from device_busy / not cleared -> red."""
    import threading

    import torch

    seen = []
    d = object.__new__(sc.CascadeSwapDriver)
    d.disabled = None
    d.state = d.IDLE
    d.skips = {}
    d.jobs_done = 0
    d.backlog = d._last_took = 0
    d._last_round_t = -1e9
    d.settings = SimpleNamespace(seed_round_s=0.01)
    d.executor = SimpleNamespace(tuner=None)
    d.host = SimpleNamespace(next_layer=0, lanes=None)
    d.device = torch.device("cpu")
    d.idle_ticks = d.ticks = 0
    d._tick_ev = threading.Event()
    d.edit_ahead = lambda: False
    d._advance = lambda: seen.append(d.__dict__.get("_nodecode"))
    d.idle_tick(running=False, safe=True, device_busy=False)
    d.idle_tick(running=False, safe=True, device_busy=True)
    d.idle_tick(running=False)
    assert seen == [True, False, True], seen
    assert d._nodecode is False
