# SPDX-License-Identifier: Apache-2.0
"""formhp-ladder-1109 (audit): the 3080 ladder and its instruments.

L3 (this block, commit 1) -- instruments only, nothing moves:
  * ``plan_layer_cycles(why=...)`` names the condition that ended each layer (the former ``no_cycle_passes`` was eight conditions in one word); one key per
    layer, ``took`` for a layer that took a cycle; the executor's step sums them to the layers evaluated (+ ``refused`` for caps / admission);
  * the steps the plan did not run are counted once per PEERSKEW window (``peers_only`` = a prefill room is held, ``seq_wait``);
  * FORMHP-SWAP-TUNE: ``why_last`` / ``why_total`` / ``skips`` at the end of the partnerbal part, then ``idle_rounds`` ... at the end of the line;
  * FEATURE-EFFECT ``ladder`` exists with its zeros before the ladder moves anything.
"""

from __future__ import annotations

import dataclasses
import os
import re
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest

from flliper.srt import feature_effect as fe
from flliper.srt import formhp_partner_balance as pb
from flliper.srt import formhp_v100_room as vr
from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST, TIER_PEER1, TIER_PEER2
from flliper.srt.layers.moe import formhp_swap_cascade as sc
from flliper.srt.layers.moe.expert_heat_migration import tier_class_table
from flliper.srt.layers.moe.formhp_swap_tune import SwapTuner, TuneValue
from flliper.srt.layers.moe.formhp_swaps import TierTables
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

T4, T5 = 4, 5


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv(pb.ENV_ON, raising=False)
    monkeypatch.delenv(pb.ENV_PER_LAYER, raising=False)
    monkeypatch.delenv(vr.LADDER_ENV, raising=False)
    monkeypatch.setenv("FLLIPER_FORMHP_PLACE_COST_ON", "0")
    monkeypatch.delenv("FLLIPER_FEATURE_EFFECT", raising=False)
    monkeypatch.setenv("FLLIPER_FEATURE_EFFECT_WINDOW_S", "60")
    monkeypatch.setattr(fe, "_clock", lambda: 0.0)   # the window closes only by the test's explicit ``fe.tick(now=...)``
    fe.reset_for_tests()
    vr.reset_for_tests()
    yield
    pb.set_active(None)
    fe.reset_for_tests()
    vr.reset_for_tests()


# ---------------------------------------------------------------------------------------------------------------------------
# L3: the reason a layer's balance ended (pure rule; the fixtures are those of test_formhp_partnerbal_1108)
# ---------------------------------------------------------------------------------------------------------------------------
#        host 0-3            tier1 (3080) 4-8      tier4 (V100 x16) 9-13    CPU 14-16
ROW = [0] * 4 + [TIER_PEER1] * 5 + [T4] * 5 + [TIER_CPU] * 3
HEAT = [50, 50, 50, 5] + [20, 3, 3, 2, 2] + [20, 20, 20, 17, 3] + [4, 1, 1]
PRICES = [("distinct", 3.58), ("lookups", 6.7)]


def why_of(row=ROW, **kw):
    a = dict(tiers=[TIER_PEER1, T4], finish_us=[260.0, 140.0], prices=PRICES, share=[0.8, 0.2], lookups=16.0, horizon_rounds=1e5,
             cycle_cost_us=5600.0, host_per_us=1.5, host_us=60.0, cpu_per_us=None, max_cycles=2, tier_host=TIER_HOST, tier_cpu=TIER_CPU)
    a.update(kw)
    heat = a.pop("heat", HEAT)
    w: dict = {}
    cyc = pb.plan_layer_cycles(np.asarray(heat, np.float64), row, why=w, **a)
    assert sum(w.values()) == 1, w   # ONE key per layer and call
    return cyc, next(iter(w))


def test_each_condition_that_ends_a_layer_is_named():
    assert why_of()[1] == "took" and len(why_of()[0]) == 1
    assert why_of(horizon_rounds=100.0) == ([], "payback")
    assert why_of(finish_us=[200.0, 200.0])[1] == "balanced"
    assert why_of(finish_us=[141.0, 140.0])[1] == "overshoot"
    hot_host = list(HEAT)
    hot_host[3] = 25.0                                   # the 5090's coldest is hotter than the 3080's hottest
    assert why_of(heat=hot_host)[1] == "heat_order"
    hot_w = list(HEAT)
    hot_w[13] = 9.0                                      # the x16's coldest is hotter than the CPU's hottest, no CPU price
    assert why_of(heat=hot_w)[1] == "cpu_hotter"
    no_cpu_row = [t if t != TIER_CPU else T4 for t in ROW]   # the boot placement: the CPU row holds nothing (``cpu=0 [0..0]``)
    assert why_of(row=no_cpu_row)[1] == "z_none"
    assert why_of(blocked={0, 1, 2, 3})[1] == "v_none"
    assert why_of(blocked={4, 5, 6, 7, 8})[1] == "no_cand"
    assert why_of(finish_us=[float("nan"), 140.0])[1] == "no_finish"
    assert why_of(horizon_rounds=0.0)[1] == "pre_empty"
    assert why_of(host_us=1e6)[1] == "host_late"
    z_hot = list(HEAT)
    z_hot[14] = 500.0                                    # the CPU row's hottest is hotter than the slow partner's hottest: no relief
    assert why_of(heat=z_hot)[1] == "d_slow"


def test_the_reason_changes_nothing_about_the_cycles():
    """The instrument is a pure addition: the same call with and without ``why`` gives the same cycles."""
    kw = dict(tiers=[TIER_PEER1, T4], finish_us=[260.0, 140.0], prices=PRICES, share=[0.8, 0.2], lookups=16.0, horizon_rounds=1e5,
              cycle_cost_us=5600.0, host_per_us=1.5, host_us=60.0, cpu_per_us=None, max_cycles=2, tier_host=TIER_HOST, tier_cpu=TIER_CPU)
    h = np.asarray(HEAT, np.float64)
    assert pb.plan_layer_cycles(h, ROW, **kw) == pb.plan_layer_cycles(h, ROW, why={}, **kw)


# ---------------------------------------------------------------------------------------------------------------------------
# L3: the executor's step (fixtures as test_formhp_partnerbal_1108)
# ---------------------------------------------------------------------------------------------------------------------------
L, E = 4, 24
CAP = {TIER_HOST: 4, TIER_PEER1: 5, TIER_PEER2: 5, T4: 4, T5: 3, TIER_CPU: 3}
LAYER_HEAT = [50, 50, 50, 5] + [40, 10, 10, 10, 10] + [20, 10, 10, 10, 10] + [8, 8, 8, 2] + [6, 6, 6] + [3, 1, 1]
SEATS = (TIER_PEER1, TIER_PEER2, T4, T5)


class _Costs:
    def __init__(self):
        self._c = [types.SimpleNamespace(unit="distinct", per_us=3.58), types.SimpleNamespace(unit="distinct", per_us=3.58),
                   types.SimpleNamespace(unit="lookups", per_us=6.7), types.SimpleNamespace(unit="lookups", per_us=6.7)]

    def seat_cost(self, j):
        return self._c[j]


def world():
    tabs = TierTables.initial(L, E, CAP)
    s = dataclasses.replace(sc.CascadeSettings(), background=False, summary_every_s=0.0, tune_every_s=0.0)
    ex = sc.CascadeExecutor(tabs, s.executor_config(s.class_pairs(), tier_class=tier_class_table(4)), s, top_k=8)
    ex.heat[:] = np.asarray(LAYER_HEAT, np.float64)[None, :]
    ex._busy_layers = lambda *a: (np.zeros(L, bool), np.zeros(L, bool))
    ex.tuner.t_round = lambda: TuneValue(0.02, "measured")
    ex.tuner.memory_rounds = lambda: 100.0
    ex.tuner.swap_cost = lambda: TuneValue(0.0028, "measured")
    return tabs, ex


def balance():
    now = [0.0]
    b = pb.PartnerBalance(SEATS, layers=L, top_k=8, costs=_Costs(), host_costs=(30.6, 1.5), emit=lambda s: None, clock=lambda: now[0])
    pb.set_active(b)
    b.on_hits({"rows": 2.0, "distinct": [[4.0] * L] + [[3.0] * L] * 4, "lookups": [[4.0] * L] * 5})
    return b, now


def window(b, now, t, fin=(260.0, 255.0, 140.0, 185.0)):
    now[0] = t
    meds = [[fin[j]] * L for j in range(4)]
    b.on_skew(meds, {"seat_sum_med_ms": [fin[j] * L / 1e3 for j in range(4)], "last_share": [0.43, 0.41, 0.064, 0.097], "samples": 9})


def test_the_step_sums_its_reasons_to_the_layers_it_looked_at():
    _t, ex = world()
    b, now = balance()
    window(b, now, 0.0)                      # age 0 -> the horizon is the usage memory: no cycle pays back
    assert not ex.plan_programs()[0]
    assert b.why_last == {"payback": L - 1}, b.why_last          # layer 0 is skipped; every other layer ended on the payback gate
    window(b, now, 200.0)
    assert ex.plan_programs()[0]
    assert b.why_last == {"took": L - 1} and b.why_total == {"payback": L - 1, "took": L - 1}, (b.why_last, b.why_total)
    assert sum(b.why_last.values()) == L - 1


def test_a_layer_whose_cycle_caps_or_admission_refuse_counts_as_refused_not_took():
    tabs, ex = world()
    b, now = balance()
    window(b, now, 0.0)
    window(b, now, 200.0)
    n = ex._partner_balance_step(ex.heat, np.asarray(tabs.tier_of), lambda l: None, {}, lambda l, it: False)
    assert n == 0 and b.why_last == {"refused": L - 1}, b.why_last
    assert b.last_why == "refused by caps/admission"


def test_a_step_that_ends_before_any_layer_is_counted_by_its_cause():
    _t, ex = world()
    b, now = balance()
    b._lookups = None                         # (the SEAT-HITS window has not arrived)
    window(b, now, 0.0)
    ex.plan_programs()
    assert b.why_last == {"step_no_SEAT-HITS_window_yet": 1}, b.why_last


def test_plans_that_did_not_run_the_step_are_counted_once_per_window():
    _t, ex = world()
    b, now = balance()
    window(b, now, 0.0)
    window(b, now, 200.0)
    ex.peers_only = True                      # a prefill room is held
    ex.plan_programs()
    ex.plan_programs()                        # the same window again: still ONE
    assert b.skips == {"peers_only": 1}, b.skips
    window(b, now, 210.0)
    ex.plan_programs()
    assert b.skips == {"peers_only": 2}, b.skips
    ex.peers_only = False
    assert ex.plan_programs()[0] and b.last_cycles == L - 1       # the step ran on the last window
    window(b, now, 220.0)                     # seq + 1: the step's window has not measured it yet
    ex.plan_programs()
    assert b.skips.get("seq_wait") == 1, b.skips


def test_the_swap_tune_line_carries_the_new_fields_at_the_end():
    _t, ex = world()
    b, now = balance()
    window(b, now, 0.0)
    ex.plan_programs()
    for i in range(5):                        # 3 idle rounds then one busy: the denominators of the staging overhead
        ex.tuner.on_tick(float(i), busy=(i >= 3))
    line = ex.tuner.line()
    pbt = line[line.index("partnerbal "):]
    # the old fields keep their place and name; the new ones come after them
    assert pbt.index("last_why=") < pbt.index("cycles_total=") < pbt.index("steps=") < pbt.index("why_last=payback:3") < pbt.index("why_total=payback:3") < pbt.index("skips=-")
    assert pbt.index("skips=-") < pbt.index("idle_rounds=")
    assert re.search(r"idle_rounds=3 busy_rounds=1 busy_round_med_ms=1000\.00 idle_round_med_ms=1000\.00$", line), line[-120:]


def test_idle_rounds_count_the_rounds_without_a_job():
    tn = SwapTuner(sc.CascadeSettings(), layers=2)
    for i, busy in enumerate([False, False, True, True, True, False]):
        tn.on_tick(float(i), busy=busy)
    # a round is classified by the flag of the PREVIOUS boundary (the job in flight during the round that ended): rounds 1..5
    assert (tn.idle_rounds, tn.busy_rounds) == (2, 3)
    assert tn.idle_rounds + tn.busy_rounds == tn.rounds - 1


# ---------------------------------------------------------------------------------------------------------------------------
# L3: FEATURE-EFFECT ladder exists with zeros
# ---------------------------------------------------------------------------------------------------------------------------
def _fe_line(name="ladder", now=60.0):
    lines = [ln for ln in fe.tick(now=now) if f"name={name} " in ln]
    assert len(lines) == 1, lines
    return lines[0], dict(re.findall(r"(\w+)=(\S+)", lines[0]))


def test_the_ladder_line_exists_with_zeros_before_the_ladder_moves_anything(monkeypatch):
    monkeypatch.setattr(vr, "LADDER_BUILT", False)   # (opferkette-1110: the chain is wired now; the NOT_BUILT verdict path is pinned with the flag off)
    fe.tick(now=0.0)
    vr.ladder_touch()
    line, f = _fe_line()
    assert f["verdict"] == "NOT_BUILT" and f["active"] == "0", line     # review G1: the ladder code is not in this image -- no "active", no "no candidate"
    for k in ("plans", "pairs", "relay_moves", "relay_jobs", "hits", "discarded", "bal_pairs", "bal_discarded", "v100_places_used"):
        assert f[k] == "0", (k, line)
    assert "discarded_by=-" in line and "heat_to_3080=0.0" in line


def test_the_partner_balance_window_books_the_ladder_zeros_too(monkeypatch):
    """No room plan has run yet (a boot's first minute): the PEERSKEW window alone makes the line exist."""
    monkeypatch.setattr(vr, "LADDER_BUILT", False)
    fe.tick(now=0.0)
    b, now = balance()
    window(b, now, 5.0)
    _line, f = _fe_line()
    assert f["plans"] == "0" and f["verdict"] == "NOT_BUILT" and f["active"] == "0"


def test_the_room_plan_books_the_ladder_zeros(monkeypatch):
    """``_plan_room_v100`` is the room job's plan; with no live room tier it returns at once -- the line is booked BEFORE that return."""
    monkeypatch.setattr(vr, "LADDER_BUILT", False)
    fe.tick(now=0.0)
    drv = types.SimpleNamespace(room_tiers=(), external_seats=(), _chain_listening=True)
    drv.room_tiers_live = lambda: ()
    sc.CascadeSwapDriver._plan_room_v100(types.SimpleNamespace(**{**drv.__dict__, "executor": None}), {}, None, False, None, None)
    _line, f = _fe_line()
    assert f["verdict"] == "NOT_BUILT"


def test_a_booked_ladder_move_changes_the_verdict_and_the_counts(monkeypatch):
    monkeypatch.setattr(vr, "LADDER_BUILT", True)    # (L1 sets it: with the ladder wired the verdicts below are the real ones)
    fe.tick(now=0.0)
    vr.ladder_touch()
    vr.ladder_note("pairs", 3)
    vr.ladder_note("relay_moves", 3)
    vr.ladder_note("relay_jobs", 1)
    vr.ladder_note("discarded", 2, reason="gap")
    vr.ladder_note("heat_to_3080", 120.0)
    line, f = _fe_line()
    assert f["verdict"] == "RELAYED" and f["pairs"] == "3" and f["relay_moves"] == "3" and f["discarded"] == "2", line
    assert "discarded_by=gap:2" in line and "heat_to_3080=120.0" in line, line
    vr.ladder_note("hits", 3)
    vr.ladder_note("pairs", 3)
    _line, f = _fe_line(now=120.0)
    assert f["verdict"] == "LADDER" and f["total_pairs"] == "6", _line


def test_the_ladder_line_says_not_built_while_the_code_is_not_wired_and_active_follows_the_switch_once_it_is(monkeypatch):
    monkeypatch.setattr(vr, "LADDER_BUILT", False)
    fe.tick(now=0.0)
    vr.ladder_touch()
    assert _fe_line()[1]["verdict"] == "NOT_BUILT"
    monkeypatch.setattr(vr, "LADDER_BUILT", True)
    vr.ladder_touch()
    assert _fe_line(now=120.0)[1]["active"] == "1"
    monkeypatch.setenv(vr.LADDER_ENV, "0")
    vr.ladder_touch()
    assert _fe_line(now=180.0)[1]["active"] == "0"


def test_the_switch_is_in_the_environ_register():
    from flliper.srt.environ import envs

    assert envs.FLLIPER_FORMHP_V100_LADDER.get() is True
