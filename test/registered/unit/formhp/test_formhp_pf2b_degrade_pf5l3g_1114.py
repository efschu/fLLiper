# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-pf5l3g-1114: NO PF2b episode is rejected for lack of space
(boot 4ddc500c7f: 10 of 10 episodes ended with passes=0 on "booking refused: card 0: household refused 6917-8405 MiB ... state=in-use, room 12272").

THE LIST of places on the episode's way where missing room ended an attempt (PF5L3f tree ee7d61aabe; file:line):
  P1  formhp_vram_haus.py ``pass_start`` ``ok = ask.min_mib <= 0 or covered >= ask.min_mib`` (the min of the PF2b asks = the whole need) -- through
  P2  formhp_pf2b_book.py ``begin`` (the dry host decision "card 0: household refused" and the joint stage booking "card N: household refused") -> formhp_pf2b_exec.py ``_book`` ``refuse("booking refused: ...")``
  P3  formhp_pf2b_exec.py ``_swap``: ``RowsPending`` bound ("the booked rows were not mapped within 24 events") and ``XferRefused`` out of formhp_pf2b_swapbuild.check_rows_need / formhp_pf2b_xfer.plan_xfer
      ("no layer can free N contiguous bytes", "the stages' dense weights need at least N 5090 expert rows ... the 5090 has M MAPPED")
  P4  formhp_pf2b_exec.py ``_v100_rooms_ready`` False for ever ("ended in phase swap: place swap was not built (the V100 rooms were not lent yet)") / None ("v100 room ... is gone before it landed")
  P5  formhp_pf2b_exec.py ``armwait``: a peer's NACK_VRAM ("peer N refused the ARM for VRAM")
  P6  formhp_pf2b_exec.py ``_book`` "regions not lent" (the lease, formhp_pf2b_lease) and ``_region_plan`` "episode requests > state capacity" (fixed for the per-episode mode in PF5L3e)
  P7  formhp_pf2b_gate.py: the planner's own limits (BOOT-CAPS "its boot pools hold 2" = FIXED_REQS, household caps, MIN_GAIN): plan-level, they shape the plan, they reject nothing
  (not space: ``track_pass_refusal`` -- a coherence refusal of the extra_buffer snapshot -- and ``pass_refusal`` MIXED batches)

THE RULE (this file): P2 / P3 / P4 / P5 (and the V100 part of P6) no longer end the episode: the stage card(s) that lack the room are LEFT OUT (``EpisodeRun.refuse(degrade=...)`` ->
``formhp_pf2b_gate.degrade_plan``: the planner re-plans with the remaining cards, "Teil-Zuteilung bis 0"), the attempt ends, a new one starts with the degraded plan; the last step is the 5090's own prefill
(no stage = today's path, the single-card path every prefill takes), reached by an economic verdict, never by a space refusal. The 5090 itself is never dropped.

  D1  a household refusal of the 5090's host extra drops the 3080 stages (their dense rows + buffers are what the extra carries), else the V100 stages; of a stage card -- that card
  D2  a place swap that cannot get its rows (XferRefused / RowsPending bound) drops the 3080 stages
  D3  V100 rooms not lent within V100_ROOMS_WAIT_EVENTS forwards drop the V100 stages
  D4  the degraded plan starts a NEW attempt (the old one is closed, its END reason says DEGRADED); a pf2a verdict of the degraded plan is today's path
  D5  at most DEGRADE_MAX per episode; the host card is never dropped

MUTANTS (each scenario must fail on its own): the booking refusal without the degrade, no restart with the degraded plan, the swap refusal without the degrade, the V100 rooms wait without the bound."""

from __future__ import annotations

import importlib.util
import logging
import os
import pathlib
import sys
import time
import types

import pytest

from flliper.srt import formhp_pf2b_book as B
from flliper.srt import formhp_pf2b_boot as BT
from flliper.srt import formhp_pf2b_exec as X
from flliper.srt import formhp_pf2b_gate as G
from flliper.srt import formhp_pf2b_order as OR
from flliper.srt import formhp_pf2b_regions as RG
from flliper.srt import formhp_pf2b_stages as S
from flliper.srt.layers.moe import formhp_control as FC
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

_HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("pf2b_exec_tests_for_degrade", os.path.join(_HERE, "test_formhp_pf2b_exec_1109.py"))
T = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(T)

SRT = pathlib.Path(X.__file__).parent
CAUGHT = (AssertionError, pytest.fail.Exception, AttributeError)
_N = [0]


def _mutant(old, new, tag, fname="formhp_pf2b_exec.py"):
    path = SRT / fname
    src = path.read_text()
    assert src.count(old) == 1, old
    _N[0] += 1
    name = f"_mutant_pf5l3g_{tag}_{_N[0]}"
    spec = importlib.util.spec_from_loader(name, loader=None)
    m = importlib.util.module_from_spec(spec)
    m.__file__ = str(path)
    sys.modules[name] = m
    exec(compile(src.replace(old, new), str(path), "exec"), m.__dict__)
    return m


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    X.reset_for_tests()
    G.reset_for_tests()
    B._HOST_EXTRA["mib"] = 0.0
    monkeypatch.setattr(FC, "tier_map_digest", lambda m, prefer_host=False: b"fp000000")
    monkeypatch.setattr(RG, "plan_regions", lambda ms, segs, ho, **kw: types.SimpleNamespace(routes=T._all_routes(segs), regions={}))
    monkeypatch.setattr(BT, "fits", lambda rp, specs: None)
    monkeypatch.setattr(B, "cover_caps", lambda: {})
    monkeypatch.setattr(B, "offers", lambda *a, **k: {})
    # the real Episode.ready needs a PUBLISHED plan (the harness' FakeEp only the flag): a degrade sets ``plan`` to None while the new one is made
    monkeypatch.setattr(T.FakeEp, "ready", property(lambda self: self._ready and not self.ended and self.plan is not None))
    yield
    X.reset_for_tests()


def _fake_planner(monkeypatch, stages, verdict="stages"):
    calls = []

    def plan(rows, prefix0, **kw):
        calls.append(tuple(kw.get("cards") or ()))
        p = T.plan_of(stages)
        p.verdict = verdict
        p.reason, p.tok_s, p.pf2a_tok_s = "gain +20.0 %", 6000.0, 5000.0
        return p

    monkeypatch.setattr(S, "plan", plan)
    return calls


def _wait(cond, timeout=5.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if cond():
            return True
        time.sleep(0.01)
    return False


def _episode(mod=X, *, stages=(("5090", 0, 4), ("3080a", 4, 8)), haus=None, swap=None, seats=0, replies=None, forwards=4):
    T.X = mod
    try:
        ex, ep, ctl, holder, finals, hs = T.make(list(stages), haus=haus, swap=swap if swap is not None else T.FakeSwap(), v100_seats=seats, replies=replies, v100_starter=lambda *a, **k: 1)
        ep.rows, ep.v100_qsa, ep.requests, ep.v100_free = [8192], True, 1, {}
        for _ in range(forwards):
            ex.on_forward(T.MR, T.batch([8]))
        return ex, ep
    finally:
        T.X = X


# ---------------------------------------------------------------------------------------------------------------------------------------------- D1 / D4
def scenario_booking(monkeypatch, mod=X):
    calls = _fake_planner(monkeypatch, [("5090", 0, 8)], verdict="pf2a")
    haus = {c: T.FakeHaus(ok=(c != 0)) for c in range(5)}          # the household refuses the 5090's extra (min does not fit)
    ex, ep = _episode(mod, haus=haus)
    run0 = ex.run
    assert run0 is not None and run0.phase == "ended" and run0.reason.startswith("DEGRADED:") and "3080a" in run0.reason, getattr(run0, "reason", None)
    assert "booking refused: card 0: household refused" in run0.reason
    assert _wait(lambda: ep.verdict != "planning"), "the degraded plan never settled"
    assert calls == [("5090",)] and ep.degrades == 1, calls
    assert ep.verdict == "pf2a" and ep.plan is None, "the 5090 alone is not a stage plan: today's path (an economic verdict, not a space refusal)"
    return ex, ep


def test_d1_a_household_refusal_of_the_hosts_extra_drops_the_3080_stage_and_replans(monkeypatch):
    scenario_booking(monkeypatch)


def test_mutant_d1_the_booking_refusal_without_the_degrade_is_caught(monkeypatch):
    mut = _mutant('''            self.refuse(f"booking refused: {b.reason}", degrade=self._drop_for_card(int(_m.group(1))) if _m else None)''', '''            self.refuse(f"booking refused: {b.reason}")''', "d1")
    with pytest.raises(CAUGHT):
        scenario_booking(monkeypatch, mut)


def scenario_restart(monkeypatch, mod=X):
    """The degraded plan keeps a stage card (5090 + a V100): a NEW attempt starts with it."""
    _fake_planner(monkeypatch, [("5090", 0, 6), ("v100a", 6, 8)])
    haus = {c: T.FakeHaus(ok=True) for c in range(5)}
    T.X = mod
    try:
        ex, ep, ctl, holder, finals, hs = T.make([("5090", 0, 3), ("3080a", 3, 6), ("v100a", 6, 8)], haus=haus, swap=T.FakeSwap(), v100_seats=2,
                                                 replies=[{"pf2b_stage": 1, "rank": 3, "pf2b_stage_info": {"stage_bytes": {"pool_mib": 900.0, "rewire_pending_mib": 40.0}}}, {"pf2b_stage": 1, "rank": 4}], v100_starter=lambda *a, **k: 1)
        ep.rows, ep.v100_qsa, ep.requests, ep.v100_free = [8192], True, 1, {}
        haus[0].ok = False
        for _ in range(3):
            ex.on_forward(T.MR, T.batch([8]))
            if ex.run is not None and ex.run.phase == "ended":
                break
        first = ex.run
        assert first is not None and first.phase == "ended" and first.degraded_for == ["3080a"], getattr(first, "reason", None)
        haus[0].ok = True                                  # the degraded episode's extra is smaller: the household covers it
        assert _wait(lambda: ep.ready), "the degraded stages plan never published"
        assert ep.plan.stages[0].card == "5090" and all(st.card != "3080a" for st in ep.plan.stages)
        n0 = ex.n_episodes
        for _ in range(3):
            ex.on_forward(T.MR, T.batch([8]))
        assert ex.n_episodes == n0 + 1 and ex.run is not first, "no new attempt started with the degraded plan"
        assert ex.run.plan is ep.plan
    finally:
        T.X = X


def test_d4_the_degraded_plan_starts_a_new_attempt(monkeypatch):
    scenario_restart(monkeypatch)


def test_mutant_d4_no_restart_with_the_degraded_plan_is_caught(monkeypatch):
    mut = _mutant("        elif run is not None and run.phase == \"ended\" and getattr(run, \"degraded_for\", None) and getattr(ep, \"ready\", False) and not getattr(run, \"_restarted\", False):", "        elif False:", "d4")
    with pytest.raises(CAUGHT):
        scenario_restart(monkeypatch, mut)


# ---------------------------------------------------------------------------------------------------------------------------------------------- D2
class _RowsRefusingSwap:
    pass


def scenario_swap(monkeypatch, mod=X):
    _fake_planner(monkeypatch, [("5090", 0, 8)], verdict="pf2a")
    from flliper.srt import formhp_pf2b_xfer as XF

    def builder(plan, booking, mr):
        raise XF.XferRefused("card 1: no layer can free 83886080 contiguous bytes for 'model.layers.0.linear_attn/in_proj_qkvz.weight' within the 5090's free rows")

    T.X = mod
    try:
        ex, ep, ctl, holder, finals, hs = T.make([("5090", 0, 4), ("3080a", 4, 8)], swap=None)
        ex.env_factory().swap_builder = builder
        ep.rows, ep.v100_qsa, ep.requests, ep.v100_free = [8192], True, 1, {}
        for _ in range(4):
            ex.on_forward(T.MR, T.batch([8]))
        run = ex.run
        assert run is not None and run.reason.startswith("DEGRADED:") and "place swap refused: XferRefused" in run.reason and run.degraded_for == ["3080a"], getattr(run, "reason", None)
        assert _wait(lambda: ep.verdict != "planning") and ep.degrades == 1
    finally:
        T.X = X


def test_d2_a_place_swap_without_rows_drops_the_3080_stage(monkeypatch):
    scenario_swap(monkeypatch)


def test_mutant_d2_the_swap_refusal_without_the_degrade_is_caught(monkeypatch):
    mut = _mutant('''self.refuse(f"place swap refused: {type(exc).__name__}: {str(exc)}", degrade=self._stage_cards(SWAP_CARDS) if "XferRefused" in type(exc).__name__ else None)''',
                  '''self.refuse(f"place swap refused: {type(exc).__name__}: {str(exc)}")''', "d2")
    with pytest.raises(CAUGHT):
        scenario_swap(monkeypatch, mut)


# ---------------------------------------------------------------------------------------------------------------------------------------------- D3
def scenario_rooms(monkeypatch, mod=X):
    _fake_planner(monkeypatch, [("5090", 0, 8)], verdict="pf2a")
    T.X = mod
    try:
        ex, ep, ctl, holder, finals, hs = T.make([("5090", 0, 4), ("v100a", 4, 8)], swap=T.FakeSwap(), v100_seats=2,
                                                 replies=[{"pf2b_stage": 1, "rank": 3, "pf2b_stage_info": {"stage_bytes": {"pool_mib": 900.0, "rewire_pending_mib": 40.0}}}, {"pf2b_stage": 1, "rank": 4}], v100_starter=lambda *a, **k: 1)
        ep.rows, ep.v100_qsa, ep.requests, ep.v100_free = [8192], True, 1, {}
        monkeypatch.setattr(mod.EpisodeRun, "_v100_rooms_ready", lambda self: False)      # the V100's room never lands
        run = None
        for _ in range(mod.V100_ROOMS_WAIT_EVENTS + 6):
            ex.on_forward(T.MR, T.batch([8]))
            run = ex.run
            if run is not None and run.phase == "ended":
                break
        assert run.phase == "ended" and run.reason.startswith("DEGRADED:") and run.degraded_for == ["v100a"], (run.phase, run.reason)
        assert _wait(lambda: ep.verdict != "planning") and ep.degrades == 1
    finally:
        T.X = X


def test_d3_v100_rooms_that_never_land_drop_the_v100_stage(monkeypatch):
    scenario_rooms(monkeypatch)


def test_mutant_d3_the_rooms_wait_without_the_bound_is_caught(monkeypatch):
    mut = _mutant("                if self.rooms_wait > V100_ROOMS_WAIT_EVENTS and self._stage_cards(V100_CARDS):", "                if False:", "d3")
    with pytest.raises(CAUGHT):
        scenario_rooms(monkeypatch, mut)


# ---------------------------------------------------------------------------------------------------------------------------------------------- D5
def test_d5_the_host_is_never_dropped_the_bound_holds_and_a_plain_refusal_stays_without_a_card_to_drop(monkeypatch):
    _fake_planner(monkeypatch, [("5090", 0, 8)], verdict="pf2a")
    ep = G.Episode(25694, 0)
    ep.rows, ep.plan = [8192], T.plan_of([("5090", 0, 4), ("3080a", 4, 8)])
    assert G.degrade_plan(ep, ["5090"], "x", sync=True) is False, "the host is never dropped"
    assert G.degrade_plan(ep, ["v100a"], "x", sync=True) is False, "a card that is not in the plan: nothing to drop"
    ep.plan = T.plan_of([("5090", 0, 4), ("3080a", 4, 6), ("3080b", 6, 8)])
    for i in range(G.DEGRADE_MAX):
        ep.plan = T.plan_of([("5090", 0, 4), ("3080a", 4, 6), ("3080b", 6, 8)])
        assert G.degrade_plan(ep, ["3080a"], "x", sync=True) is True
    ep.plan = T.plan_of([("5090", 0, 4), ("3080a", 4, 8)])
    assert G.degrade_plan(ep, ["3080a"], "x", sync=True) is False, "at most DEGRADE_MAX per episode"


def test_d1_the_drop_set_follows_the_card_that_lacks_the_room():
    run = object.__new__(X.EpisodeRun)
    run.plan = T.plan_of([("5090", 0, 3), ("3080a", 3, 5), ("3080b", 5, 6), ("v100a", 6, 8)])
    assert run._drop_for_card(0) == ["3080a", "3080b"], "the 5090's extra is carried by the 3080 stages (rows, buffers)"
    assert run._drop_for_card(3) == ["v100a"] and run._drop_for_card(1) == ["3080a"]
    run.plan = T.plan_of([("5090", 0, 4), ("v100a", 4, 8)])
    assert run._drop_for_card(0) == ["v100a"], "no 3080 stage: the V100 stage"
    run.plan = T.plan_of([("5090", 0, 8)])
    assert run._drop_for_card(0) == [] and run._drop_for_card(None) == []
