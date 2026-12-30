# SPDX-License-Identifier: Apache-2.0
"""formhp-kvahead-1027 LADDER -- the cascade's step 0: a predicted KV / chunk-room grow's 5090 victims that are hotter than a
3080 expert of their layer change places with it AHEAD of the grow, so the grow demotes the 3080 expert (5090 -> 3080 -> CPU,
tier order 5090 > 3080 > CPU in every path). CPU only.

Evidence: formb98 (d04fcaf411) -- KV grows demoted 2976 hot 5090 rows straight to the CPU tier (``plan_layer_shrink`` dst=cpu);
formb101 (ed66dd7540, boot_..._1027_114844) -- three chunk-room grows demoted 576 / 1008 / 1584 dst=cpu.

Pinned:
  * the ladder pairs are taken first, as host <-> 3080 pairs, bounded only by the mailbox (not by the adapt caps);
  * nothing is planned when the victims are already the layer's coldest GPU experts (min_gap);
  * the predicted victims are pinned for steps 1-3: no 3080 expert is swapped into their slots, they are no step-1 victims;
  * after the ladder is applied, the next plan does not reverse it while ``kv_ahead`` names the new victims;
  * ``kv_ahead`` raising: the plan runs without the ladder, named once; ``kv_ahead`` None: the plan is the one before;
  * the driver's ``ahead_due`` is true while a ladder pair is pending (throttled).
"""

from __future__ import annotations

import dataclasses
import logging
import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest

from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST, TIER_PEER1, TIER_PEER2
from flliper.srt.layers.moe import formhp_swap_cascade as sc
from flliper.srt.layers.moe.formhp_swaps import TierTables
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def _strict_tier_order(monkeypatch):
    """formhp-coldstart-1029: host <-> 3080 exchanges are decided by the cost model by default (FLLIPER_FORMHP_PLACE_COST_ON); this file pins the strict
    5090 > 3080 > CPU order of the heat-ranked rule, i.e. the switch's OFF form (the A/B notaus)."""
    monkeypatch.setenv("FLLIPER_FORMHP_PLACE_COST_ON", "0")

E = 16
CAP = {TIER_HOST: 4, TIER_PEER1: 4, TIER_PEER2: 4, TIER_CPU: 4}  # host 0-3, peer1 4-7, peer2 8-11, cpu 12-15


def lsettings(**kw) -> sc.CascadeSettings:
    base = sc.CascadeSettings(background=False, summary_every_s=0.0, slots_per_peer=8, tune_every_s=0.0)
    return dataclasses.replace(base, **kw)


def world(heat_row, L=1, **kw):
    tabs = TierTables.initial(L, E, CAP)
    s = lsettings(**kw)
    ex = sc.CascadeExecutor(tabs, s.executor_config(s.class_pairs()), s, top_k=2)
    for l in range(L):
        ex.heat[l] = np.asarray(heat_row, np.float64)
    return tabs, ex


def moves(ex, chosen):
    mv = sc.net_moves(ex.tables, chosen)
    sc.check_permutation(mv)
    return {(l, e): (int(st), int(dt)) for l, e, st, _sa, dt, _da in mv}


#            host 0-3          peer1 4-7          peer2 8-11         cpu 12-15
HEAT = [10, 9, 30, 30] + [3, 25, 25, 25] + [2, 25, 25, 25] + [0, 0, 0, 0]


def test_ladder_pairs_go_first_as_host_peer_pairs_bounded_only_by_the_mailbox():
    _t, ex = world(HEAT, adapt_swaps=0)  # the adapt cap would take NO move into the 5090: the ladder is not bound by it
    ex.kv_ahead = lambda: {0: [1, 0]}
    chosen, *_ = ex.plan_programs()
    mv = moves(ex, chosen)
    # the hottest victim (0, heat 10) with the coldest 3080 expert (8 on peer2), then 1 with 4 (peer1)
    assert mv == {(0, 0): (TIER_HOST, TIER_PEER2), (0, 8): (TIER_PEER2, TIER_HOST),
                  (0, 1): (TIER_HOST, TIER_PEER1), (0, 4): (TIER_PEER1, TIER_HOST)}, mv
    assert all(sc.pair_route(p) == "host_peer" for p in chosen)
    assert ex.last_ladder == 2 and ex.ladder_total == 2
    # the mailbox bounds it
    _t, ex2 = world(HEAT, adapt_swaps=0)
    ex2.kv_ahead = lambda: {0: [1, 0]}
    n = {"n": 0}

    def admit(prog):
        n["n"] += 1
        return n["n"] <= 1

    chosen2, _pl, _li, deferred = ex2.plan_programs(admit)
    assert len(chosen2) == 1 and ex2.last_ladder == 1 and deferred >= 1 and ex2.gated.get("mailbox", 0) >= 1


def test_no_ladder_when_the_victims_are_already_the_coldest_gpu_experts():
    heat = [1, 2, 30, 30] + [3, 25, 25, 25] + [2.5, 25, 25, 25] + [0, 0, 0, 0]
    _t, ex = world(heat)
    ex.kv_ahead = lambda: {0: [0, 1]}
    assert ex.ladder_plan() == []
    chosen, *_ = ex.plan_programs()
    assert ex.last_ladder == 0
    assert not any(e in (0, 1) for (_l, e) in moves(ex, chosen))


def test_ahead_victims_are_pinned_for_the_lfu_steps():
    # hot 3080 experts (40) the LFU would promote over the 5090's coldest (9, 10) -- but those are the grow's victims
    heat = [10, 9, 50, 50] + [3, 40, 40, 40] + [2, 40, 40, 40] + [0, 0, 0, 0]
    _t, free = world(heat, peer_margin=0.0)
    chosen0, *_ = free.plan_programs()  # control: without kv_ahead the 40s take the victims' slots
    m0 = moves(free, chosen0)
    assert m0.get((0, 0)) and m0.get((0, 1)), m0
    _t, ex = world(heat, peer_margin=0.0)
    ex.kv_ahead = lambda: {0: [1, 0]}
    chosen, *_ = ex.plan_programs()
    mv = moves(ex, chosen)
    up = {e for (_l, e), (st, dt) in mv.items() if dt == TIER_HOST}
    assert up == {4, 8}, mv  # only the ladder's 3080 experts come up, into the victims' slots
    assert mv[(0, 0)][1] in (TIER_PEER1, TIER_PEER2) and mv[(0, 1)][1] in (TIER_PEER1, TIER_PEER2)
    assert ex.last_ladder == 2


def test_the_next_plan_does_not_reverse_the_ladder():
    heat = [10, 9, 30, 30] + [3, 25, 25, 25] + [2, 25, 25, 25] + [0, 0, 0, 0]
    tabs, ex = world(heat, peer_margin=0.0)
    ex.kv_ahead = lambda: {0: [1, 0]}
    chosen, *_ = ex.plan_programs()
    ex.apply_edits(chosen)
    row = np.asarray(tabs.tier_of[0])
    assert row[8] == TIER_HOST and row[4] == TIER_HOST and row[0] == TIER_PEER2 and row[1] == TIER_PEER1

    def new_victims():  # the executor's prediction now: the 5090's coldest = the former 3080 experts
        r = np.asarray(tabs.tier_of[0])
        host = [e for e in range(E) if r[e] == TIER_HOST]
        return {0: sorted(host, key=lambda e: (ex.heat[0, e], e))[:2]}

    ex.kv_ahead = new_victims
    assert new_victims() == {0: [8, 4]}
    chosen2, *_ = ex.plan_programs()
    mv2 = moves(ex, chosen2)
    assert not any(e in (0, 1) and dt == TIER_HOST for (_l, e), (_st, dt) in mv2.items()), mv2
    assert not any(e in (4, 8) for (_l, e) in mv2), mv2
    assert ex.last_ladder == 0
    # control: with nothing predicted the LFU takes 8/4 (2, 3) as its victims again and sends them back to a 3080 --
    # the pin is what keeps the ladder's result on the 5090 until the grow demotes it
    ex.kv_ahead = None
    mv3 = moves(ex, ex.plan_programs()[0])
    assert any(e in (4, 8) and dt != TIER_HOST for (_l, e), (_st, dt) in mv3.items()), mv3


def test_kv_ahead_raising_plans_without_the_ladder_named_once(caplog):
    _t, ex = world(HEAT)

    def boom():
        raise RuntimeError("no executor")

    ex.kv_ahead = boom
    with caplog.at_level(logging.WARNING, logger=sc.logger.name):
        ex.plan_programs()
        ex.plan_programs()
    said = [r for r in caplog.records if "kv-ahead ladder OFF" in r.getMessage()]
    assert len(said) == 1 and "RuntimeError" in said[0].getMessage()
    assert ex.last_ladder == 0


def _hot_cpu_world(L=6):
    tabs = TierTables.initial(L, E, CAP)
    s = lsettings(slots_per_peer=64)
    ex = sc.CascadeExecutor(tabs, s.executor_config(s.class_pairs()), s, top_k=2)
    rng = np.random.default_rng(0)
    for l in range(L):
        row = np.zeros(E)
        row[0:4] = 10.0
        row[4:12] = 5.0
        for e in range(12, 16):
            row[e] = 20.0 + rng.random() * 10
        ex.heat[l] = row
    return tabs, ex


def test_kv_ahead_none_or_empty_plans_exactly_as_before():
    _t, a = _hot_cpu_world()
    _t, b = _hot_cpu_world()
    b.kv_ahead = lambda: {}
    ca, *_ = a.plan_programs()
    cb, *_ = b.plan_programs()
    assert sc.net_moves(a.tables, ca) == sc.net_moves(b.tables, cb) and len(ca) > 0
    assert a.last_chains == b.last_chains and a.last_ladder == b.last_ladder == 0


def test_driver_ahead_due_while_a_ladder_pair_is_pending(monkeypatch):
    """formhp-p1cascade-1107: no 0.25 s throttle -- the answer is cached under the events (target / commit / room) and recomputed on a change."""
    _t, ex = world(HEAT)
    drv = types.SimpleNamespace(executor=ex, skips={}, jobs_done=0)
    assert sc.CascadeSwapDriver.ahead_due(drv) is False  # unwired
    ex.kv_ahead = lambda: {0: [1, 0]}
    drv._ahead_due = None
    assert sc.CascadeSwapDriver.ahead_due(drv) is True and drv.skips["kv_ahead"] == 1
    ex.kv_ahead = lambda: {}                              # the TARGET changed: recomputed at this very call, no clock
    assert sc.CascadeSwapDriver.ahead_due(drv) is False
