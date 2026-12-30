# SPDX-License-Identifier: Apache-2.0
"""formhp-chain-1027: the hottest chain 5090 > 3080 > CPU works in both directions between every tier.

Three defects, formb117/formb120 (95 of 95 grows dst=cpu, order_direct=0 on every line, 3080s ~1 % busy in decode):
  (1) the KV grow's ladder compared ``victim_heat`` SHARES in [0, 1] against ``LADDER_MIN_GAP`` 1.5 LOOKUPS -- no pair ever,
      every victim went 5090 -> CPU directly, ``order_direct`` always 0;
  (2) a held prefill room suppressed every repair job -- the victims stayed on the CPU tier, nothing went CPU <-> 3080;
  (3) Basalt's ``promote_margin`` 10: a 3080 expert needed 10 lookups over the 5090 victim, a CPU expert 1.5 -- the CPU
      jumped over hotter 3080 experts straight onto the 5090, the 3080s never moved up.

Pinned (CPU only, one file, plain pytest):
  * a 3080 expert hotter than the CPU candidate takes the 5090 slot (3080 -> 5090), its victim goes down to the 3080;
  * a CPU expert hotter than a 3080 expert goes CPU -> 3080, the 3080's coldest to the system RAM; hot enough, CPU -> 5090;
  * peers_only (a held room): nothing moves INTO the 5090, CPU <-> 3080 still does;
  * the driver opens the window under a held room and plans peers-only; after the room, the full chain again;
  * the KV grow's ladder counts in lookups (``ladder_heat``), not in shares;
  * defaults: peer_margin = min_gap = 1.5, env override.
"""

from __future__ import annotations

import dataclasses
import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest

from flliper.srt import formhp_kv_elastic as ke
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
PEERS = (TIER_PEER1, TIER_PEER2)


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_SWAP_PEER_MARGIN", raising=False)


def world(heat_row, **kw):
    tabs = TierTables.initial(1, E, CAP)
    base = sc.CascadeSettings(background=False, summary_every_s=0.0, slots_per_peer=8, tune_every_s=0.0)
    s = dataclasses.replace(base, **kw)
    ex = sc.CascadeExecutor(tabs, s.executor_config(s.class_pairs()), s, top_k=2)
    ex.heat[0] = np.asarray(heat_row, np.float64)
    return tabs, ex


def moves(ex, chosen):
    mv = sc.net_moves(ex.tables, chosen)
    sc.check_permutation(mv)
    return {e: (int(st), int(dt)) for _l, e, st, _sa, dt, _da in mv}


#                 host 0-3          peer1 4-7          peer2 8-11         cpu 12-15
HOT_PEER = [1, 30, 30, 30] + [20, 25, 25, 25] + [25, 25, 25, 25] + [18, 0, 0, 0]


def test_a_hotter_3080_expert_goes_up_to_the_5090_not_the_colder_cpu_expert():
    _t, ex = world(HOT_PEER)
    chosen, *_ = ex.plan_programs()
    mv = moves(ex, chosen)
    assert mv[5] == (TIER_PEER1, TIER_HOST), mv  # 3080 -> 5090: the layer's hottest non-5090 expert (25) goes up
    assert mv[0] == (TIER_HOST, TIER_PEER1)  # its victim takes the 3080 slot (5090 -> 3080, not -> CPU)
    assert 12 not in mv or mv[12][1] != TIER_HOST  # the CPU expert never jumps over the hotter 3080 expert
    # Basalt's promote_margin 10 (the old default) took the CPU expert instead -- the defect
    _t, old = world(HOT_PEER, peer_margin=10.0)
    chosen, *_ = old.plan_programs()
    assert moves(old, chosen).get(12, (0, 0))[1] == TIER_HOST


def test_cpu_to_3080_and_the_3080s_coldest_down_to_the_system_ram():
    heat = [30, 30, 30, 30] + [1, 25, 25, 25] + [25, 25, 25, 25] + [12, 0, 0, 0]  # 12 hotter than 4, colder than the 5090
    _t, ex = world(heat)
    chosen, *_ = ex.plan_programs()
    mv = moves(ex, chosen)
    assert mv[12] == (TIER_CPU, TIER_PEER1) and mv[4] == (TIER_PEER1, TIER_CPU), mv
    assert not any(dt == TIER_HOST for _st, dt in mv.values())


def test_a_hot_cpu_expert_goes_straight_up_to_the_5090_its_victim_to_a_3080():
    heat = [1, 30, 30, 30] + [5, 25, 25, 25] + [25, 25, 25, 25] + [40, 0, 0, 0]
    _t, ex = world(heat)
    chosen, *_ = ex.plan_programs()
    mv = moves(ex, chosen)
    assert mv[12] == (TIER_CPU, TIER_HOST), mv  # CPU -> 5090 (every tier to every tier)
    # the 5090's victim (1) is colder than the 3080's coldest (5) beyond min_gap -> it belongs on the CPU tier
    assert mv[0][1] == TIER_CPU


def test_peers_only_moves_nothing_into_the_5090_but_cpu_and_3080_still_swap():
    heat = [1, 30, 30, 30] + [2, 25, 25, 25] + [25, 25, 25, 25] + [40, 0, 0, 0]
    _t, ex = world(heat)
    ex.peers_only = True
    chosen, *_ = ex.plan_programs()
    mv = moves(ex, chosen)
    assert not any(dt == TIER_HOST or st == TIER_HOST for st, dt in mv.values()), mv
    assert mv[12] == (TIER_CPU, TIER_PEER1) and mv[4] == (TIER_PEER1, TIER_CPU)
    ex.peers_only = False
    chosen, *_ = ex.plan_programs()
    assert moves(ex, chosen)[12][1] == TIER_HOST  # the room went back: the full chain again


def _driver(room: bool):
    d = sc.CascadeSwapDriver.__new__(sc.CascadeSwapDriver)
    d.skips = {}
    d.room_held = lambda: room
    return d


def test_the_window_opens_under_a_held_room_and_is_peers_only():
    d = _driver(True)
    d.note_kv_grow("grow")
    assert d.urgent_now() and d.skips["urgent_room_held"] == 1 and d.skips["kv_urgent"] == 1
    seen = {}

    class _Exe:
        unbounded_job = urgent = peers_only = False

        def plan_programs(self, admit):
            seen["peers_only"] = self.peers_only
            return [], 0, None, 0

    d.executor = _Exe()
    d.executor.plan_programs(None)  # control
    # the driver's flag setting, as _plan_compute does it
    d.executor.peers_only = d.room_now()
    d.executor.plan_programs(None)
    assert seen["peers_only"] is True
    d2 = _driver(False)
    assert d2.room_now() is False


def test_the_kv_grow_ladder_counts_in_lookups_not_shares():
    tier = np.array([TIER_HOST] * 4 + [TIER_PEER1] * 4 + [TIER_CPU] * 8)
    lookups = np.array([10, 9, 30, 30] + [3, 25, 25, 25] + [0] * 8, np.float64)
    shares = lookups / lookups.sum()
    assert ke.ladder_pairs(shares, tier, [0, 1]) == []  # the defect: no gap of 1.5 between shares
    assert ke.ladder_pairs(lookups, tier, [0, 1]) == [(0, 4, TIER_PEER1)]
    ex = ke.HostKvElastic.__new__(ke.HostKvElastic)
    ex.heat = lambda: shares[None, :]
    ex.ladder_heat = None
    assert ex._ladder_rows() is not None and float(ex._ladder_rows()[0][0]) == pytest.approx(shares[0])
    ex.ladder_heat = lambda: lookups[None, :]
    assert float(ex._ladder_rows()[0][0]) == 10.0
    assert float(ex._ladder_rows(shares[None, :])[0][0]) == 10.0  # the grow's order_direct uses lookups too

    def boom():
        raise RuntimeError("x")

    ex.ladder_heat = boom
    assert float(ex._ladder_rows()[0][0]) == pytest.approx(shares[0])


def test_defaults_peer_margin_is_min_gap_env_overrides(monkeypatch):
    s = sc.CascadeSettings()
    assert s.peer_margin == s.min_gap == 1.5
    assert sc._peer_margin_env() == 1.5
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_PEER_MARGIN", "10")
    assert sc._peer_margin_env() == 10.0


def test_room_peers_switch_off_closes_the_window_under_a_held_room(monkeypatch):
    # FLLIPER_FORMHP_SWAP_ROOM_PEERS=0 (diagnosis A/B): no window under a held room, as before formhp-chain-1027
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_ROOM_PEERS", "0")
    d = _driver(True)
    d.note_kv_grow("grow")
    assert not d.urgent_now() and d.skips["urgent_room_held"] == 1 and "kv_urgent" not in d.skips
    d.executor = types.SimpleNamespace(fresh_cold_share=lambda: 0.3, cold_share=lambda: 0.006)
    assert d.drift_check() is None
    monkeypatch.delenv("FLLIPER_FORMHP_SWAP_ROOM_PEERS")
    assert sc._room_peers_on()


def test_ladder_and_room_switches_default_on():
    from flliper.srt.environ import envs

    assert envs.FLLIPER_FORMHP_LADDER_LOOKUPS.get() and envs.FLLIPER_FORMHP_SWAP_ROOM_PEERS.get()
