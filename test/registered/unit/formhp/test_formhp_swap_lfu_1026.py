"""formhp-swaplfu-1026 -- the decayed-LFU expert cascade with runtime-derived parameters, CPU only.

Boot formb17 (26.10., int-HEAD d84b9ac47): ``FORMHP-SWAP job=11 pairs=32 host<->peer=0 peer<->cpu=32 deferred=352
stage_down_ms=6084 stage_up_ms=4609 job_s=11.1`` -- 16 MB/s, the 5090 never swapped. These tests pin the replacement:

* the planner (:func:`plan_lfu_layer`): decayed least-frequently-used usage, per-route gaps (the host margin is the
  host<->peer gap), all layers best gain first; the 5090 takes CPU experts directly;
* every parameter comes from ``formhp_swap_tune.SwapTuner`` -- seeds are named start values with ``source=seed`` until
  the measurement exists (no fixed values): window time, staging seconds per pair per route, gaps
  from per-lookup tier costs and the commit cost, decay from the heat stability, ping-pong damping from measured waste,
  prompt seeding from the decode lookups;
* the ggml <-> Marlin re-layout runs through the fused layout kernels (TRITON_INTERPRET=1 runs the same Triton source on
  the CPU here), byte-identical to the host converters, and the production wiring moves experts host <-> CPU with exact
  outputs on the WP11b real-NVFP4 world.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

import dataclasses
import logging

import numpy as np
import pytest
import torch

from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST, TIER_PEER1, TIER_PEER2
from flliper.srt.layers.moe import formhp_cpu_nvfp4_avx2 as k
from flliper.srt.layers.moe import formhp_swap_cascade as sc
from flliper.srt.layers.moe import formhp_swap_tune as tune
from flliper.srt.layers.moe.formhp_swaps import TierTables
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=240, suite="base-a-test-cpu")

PEERS = (TIER_PEER1, TIER_PEER2)
E = 16


@pytest.fixture(autouse=True)
def _strict_tier_order(monkeypatch):
    """formhp-coldstart-1029: host <-> 3080 exchanges are decided by the cost model by default (FLLIPER_FORMHP_PLACE_COST_ON); these tests pin the
    strict 5090 > 3080 > CPU order of the heat-ranked rule, i.e. the switch's OFF form (the A/B notaus)."""
    monkeypatch.setenv("FLLIPER_FORMHP_PLACE_COST_ON", "0")
CAP = {TIER_HOST: 4, TIER_PEER1: 4, TIER_PEER2: 4, TIER_CPU: 4}
SEED_GAPS = {"host_peer": 11.5, "host_cpu": 1.5, "peer_cpu": 1.5}


def lsettings(**kw) -> sc.CascadeSettings:
    base = sc.CascadeSettings(background=False, summary_every_s=0.0, slots_per_peer=8, tune_every_s=0.0)
    return dataclasses.replace(base, **kw)


def tables(L: int) -> TierTables:
    return TierTables.initial(L, E, CAP)


def row_tiers(tabs, l=0):
    return np.asarray(tabs.tier_of[l]).astype(int)


def ids_of(tabs, tier, l=0):
    return [e for e in range(E) if row_tiers(tabs, l)[e] == tier]


# ---------------------------------------------------------------------------------------------------------------
# the planner (pure) -- formhp-chain-1026: Basalt's thresholds, CPU -> 5090 as an order-keeping CHAIN
# ---------------------------------------------------------------------------------------------------------------
S0 = sc.CascadeSettings()  # Basalt: min_usage 2, min_gap 1.5; peer_margin 1.5 (formhp-chain-1027, Basalt 10)


def apply_items(row, items):
    """The placement after a plan (tier per expert), chains as three moves."""
    row = np.asarray(row).copy()
    for it in items:
        if isinstance(it, sc.SwapChain):
            c, v, w = it.experts
            row[c], row[v], row[w] = TIER_HOST, it.peer, TIER_CPU
        else:
            row[it.promote], row[it.demote] = it.demote_from, it.promote_from
    return row


def order_holds(u, row, slack=0.0):
    """5090 > 3080s > CPU: the coldest of a better tier is not colder than the hottest of the next worse one."""
    h, p, c = u[row == TIER_HOST], u[np.isin(row, PEERS)], u[row == TIER_CPU]
    return h.min() + slack >= p.max() and p.min() + slack >= c.max()


@pytest.fixture(autouse=True)
def _no_lfu_noise_margin(monkeypatch):
    # formhp-lfunoise-1028: these tests pin the LFU algorithm on toy rates (heat 1-60 lookups, arrival within N rounds); the
    # noise margin (z sigma of the decayed count) is pinned on lookup-scale heat in test_formhp_lfunoise_1028
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_LFU_NOISE_Z", "0")


def test_chain_promotes_the_hot_cpu_expert_and_keeps_the_order():
    """formb21: a hot CPU expert was REFUSED the 5090 whenever any 3080 expert was colder than the 5090's victim
    (plan_lfu_layer rule C) -- now one chain: CPU -> 5090, the 5090's coldest -> a 3080, that 3080's coldest -> CPU."""
    tabs = tables(1)
    u = np.zeros(E)
    cpu, host = ids_of(tabs, TIER_CPU), ids_of(tabs, TIER_HOST)
    p1, p2 = ids_of(tabs, TIER_PEER1), ids_of(tabs, TIER_PEER2)
    u[host] = 40.0
    u[p1 + p2] = 20.0
    u[p1[0]] = 2.0
    u[cpu[0]] = 60.0
    row = row_tiers(tabs)
    assert not order_holds(u, row)
    sw = sc.plan_lfu_layer(u, row, S0)
    assert len(sw) == 1 and isinstance(sw[0], sc.SwapChain)
    ch = sw[0]
    assert ch.promote == cpu[0] and ch.demote == host[0] and ch.promote_from == TIER_CPU and ch.demote_from == TIER_HOST
    assert ch.evict == p1[0] and ch.peer == TIER_PEER1  # the only 3080 with an expert colder than the victim
    after = apply_items(row, sw)
    assert after[cpu[0]] == TIER_HOST and after[host[0]] == TIER_PEER1 and after[p1[0]] == TIER_CPU
    assert order_holds(u, after)
    for t in (TIER_HOST, TIER_PEER1, TIER_PEER2, TIER_CPU):
        assert int((after == t).sum()) == int((row == t).sum())
    # the hops the tables / cells are built from: c <-> v, then v (on the CPU after hop 0) <-> w
    h0, h1 = ch.hops
    assert (h0.promote, h0.demote, h0.promote_from, h0.demote_from) == (cpu[0], host[0], TIER_CPU, TIER_HOST)
    assert (h1.promote, h1.demote, h1.promote_from, h1.demote_from) == (host[0], p1[0], TIER_CPU, TIER_PEER1)


def test_victim_goes_to_the_cpu_directly_only_when_no_3080_expert_is_colder():
    tabs = tables(1)
    u = np.zeros(E)
    cpu, host = ids_of(tabs, TIER_CPU), ids_of(tabs, TIER_HOST)
    peers = ids_of(tabs, TIER_PEER1) + ids_of(tabs, TIER_PEER2)
    u[host] = 10.0
    u[peers] = 30.0  # every 3080 expert hotter than the 5090's victim (an inversion of its own, fixed by 3080 -> 5090)
    u[cpu[0]] = 80.0
    sw = sc.plan_lfu_layer(u, row_tiers(tabs), S0)
    direct = [s for s in sw if not isinstance(s, sc.SwapChain) and {s.promote_from, s.demote_from} == {TIER_CPU, TIER_HOST}]
    assert [s.promote for s in direct] == [cpu[0]]
    u[peers[0]] = 1.0  # now a 3080 holds a colder expert: the victim belongs on that 3080, not on the CPU
    sw = sc.plan_lfu_layer(u, row_tiers(tabs), S0)
    ch = [s for s in sw if isinstance(s, sc.SwapChain)]
    assert [(c.promote, c.evict) for c in ch] == [(cpu[0], peers[0])]
    assert not [s for s in sw if not isinstance(s, sc.SwapChain) and {s.promote_from, s.demote_from} == {TIER_CPU, TIER_HOST}]


def test_basalt_thresholds_min_usage_min_gap_and_peer_margin():
    tabs = tables(1)
    u = np.zeros(E)
    cpu, host = ids_of(tabs, TIER_CPU), ids_of(tabs, TIER_HOST)
    p1, p2 = ids_of(tabs, TIER_PEER1), ids_of(tabs, TIER_PEER2)
    row = row_tiers(tabs)
    u[host] = 100.0
    u[p1 + p2] = 10.0
    u[cpu[0]] = 11.0  # 1 above the coldest 3080 expert: below min_gap 1.5 (generate.cpp:5862)
    assert sc.plan_lfu_layer(u, row, S0) == []
    u[cpu[0]] = 11.5  # exactly min_gap: Basalt moves (`cand < vict + 1.5` breaks, equality passes)
    assert [(s.promote, s.promote_from) for s in sc.plan_lfu_layer(u, row, S0)] == [(cpu[0], TIER_CPU)]
    u[p1 + p2] = 0.0
    u[cpu[0]] = 1.9  # below min_usage 2 (generate.cpp:5853): never a candidate, whatever the gap
    assert sc.plan_lfu_layer(u, row, S0) == []
    # formhp-chain-1027: a 3080 expert reaches the 5090 with the same gate as a CPU expert (peer_margin = min_gap 1.5;
    # Basalt's promote_margin 10, generate.cpp:5824, let colder CPU experts jump over hotter 3080 experts)
    u[:] = 0.0
    u[host] = 30.0
    u[p1] = 5.0
    u[p1[0]] = 32.9  # 32.9 - 1.5 = 31.4 < 30 + 1.5
    assert sc.plan_lfu_layer(u, row, S0) == []
    u[p1[0]] = 33.0
    sw = sc.plan_lfu_layer(u, row, S0)
    assert [(s.promote, s.demote_from, s.promote_from) for s in sw] == [(p1[0], TIER_HOST, TIER_PEER1)]
    # Basalt's margin stays settable (FLLIPER_FORMHP_SWAP_PEER_MARGIN): 10 above the victim plus min_gap
    s10 = dataclasses.replace(S0, peer_margin=10.0)
    u[p1[0]] = 41.0  # 41 - 10 = 31 < 30 + 1.5
    assert sc.plan_lfu_layer(u, row, s10) == []
    u[p1[0]] = 41.5
    assert [s.promote for s in sc.plan_lfu_layer(u, row, s10)] == [p1[0]]


def test_first_pair_below_the_threshold_does_not_block_the_rest():
    """formb21: ``pair_run`` returned at the first pair under the noise/cost gap -- 40207 ``order`` + 50367 ``noise``
    refusals, 172 s of cascade without a job. A pair that fails only because it would reverse an unpaid move skips
    that one expert; the next pairs are still checked and taken."""
    tabs = tables(1)
    u = np.zeros(E)
    cpu, host = ids_of(tabs, TIER_CPU), ids_of(tabs, TIER_HOST)
    peers = ids_of(tabs, TIER_PEER1) + ids_of(tabs, TIER_PEER2)
    u[host] = 40.0
    u[host[0]] = 10.0  # the 5090's coldest -- promoted recently, not paid yet: demoting it needs gap x boost = 6
    u[host[1]] = 12.0
    u[peers] = 1.0
    u[cpu[0]], u[cpu[1]] = 6.0, 14.0  # cpu[1]: 4 above host[0] (< 6, refused), 2 above host[1] (>= 1.5, taken)
    rev = lambda e, d: e == host[0] and d == -1
    gated = {}
    sw = sc.plan_lfu_layer(u, row_tiers(tabs), S0, reversing=rev, gap_boost=4.0, gated=gated)
    assert host[0] not in {s.demote for s in sw} and gated.get("pingpong", 0) >= 1
    # the hottest CPU expert still reached the 5090 against the NEXT victim, the second one a 3080
    assert [(s.promote, s.demote) for s in sw if s.promote_from == TIER_CPU and s.demote_from == TIER_HOST] == \
        [(cpu[1], host[1])]
    assert (cpu[0], TIER_CPU) in {(s.promote, s.promote_from) for s in sw if s.demote_from in PEERS}
    # 3080 step: a reversing 3080 victim is skipped, the CPU candidate takes the next coldest 3080 expert
    u[:] = 0.0
    u[host] = 100.0
    u[peers] = 20.0
    u[peers[0]] = 1.0  # the coldest 3080 expert, unpaid: demoting it needs 1 + 6
    u[peers[1]] = 3.0  # the next coldest on the same 3080
    u[cpu[0]] = 5.0  # 4 above peers[0] (refused, that one expert waits), 2 above peers[1] (taken)
    rev2 = lambda e, d: e == peers[0] and d == -1
    gated = {}
    sw = sc.plan_lfu_layer(u, row_tiers(tabs), S0, reversing=rev2, gap_boost=4.0, gated=gated)
    assert [(s.promote, s.demote) for s in sw] == [(cpu[0], peers[1])] and gated.get("pingpong", 0) >= 1
    # without the unpaid move the coldest is the victim, as Basalt's PeerExperts::adapt pairs them
    sw = sc.plan_lfu_layer(u, row_tiers(tabs), S0)
    assert [(s.promote, s.demote) for s in sw] == [(cpu[0], peers[0])]


def test_two_3080s_share_the_hot_experts_balanced():
    """Two RTX 3080 -- the 5090's victims and the CPU promotions go to the 3080 with the lower load per
    bandwidth (Basalt spread_experts, gpu_select.cpp:231-257); both carry hot experts in every layer, neither is a dump."""
    Eb = 64
    cap = {TIER_HOST: 16, TIER_PEER1: 16, TIER_PEER2: 16, TIER_CPU: 16}
    tabs = TierTables.initial(1, Eb, cap)
    row = np.asarray(tabs.tier_of[0]).astype(int)
    rng = np.random.default_rng(3)
    u = np.zeros(Eb)
    u[row == TIER_HOST] = 50.0 + rng.random(16)
    u[row == TIER_PEER1] = rng.random(16)  # both 3080s cold, the CPU tier hot: a new topic
    u[row == TIER_PEER2] = rng.random(16)
    u[row == TIER_CPU] = 20.0 + 40.0 * rng.random(16)
    sw = sc.plan_lfu_layer(u, row, S0)
    after = apply_items(row, sw)
    l1, l2 = float(u[after == TIER_PEER1].sum()), float(u[after == TIER_PEER2].sum())
    assert l1 > 0 and l2 > 0 and abs(l1 - l2) / (l1 + l2) < 0.1, (l1, l2)
    into = {t: sum(1 for i in range(Eb) if after[i] == t and row[i] != t) for t in PEERS}
    assert min(into.values()) >= 6, into
    assert order_holds(u, after, slack=S0.min_gap)
    # a faster card takes more (load per bandwidth)
    sw2 = sc.plan_lfu_layer(u, row, S0, peer_bw={TIER_PEER1: 3.0, TIER_PEER2: 1.0})
    a2 = apply_items(row, sw2)
    assert float(u[a2 == TIER_PEER1].sum()) > float(u[a2 == TIER_PEER2].sum())


def test_pinned_experts_never_move():
    tabs = tables(1)
    u = np.zeros(E)
    host, peers = ids_of(tabs, TIER_HOST), ids_of(tabs, TIER_PEER1) + ids_of(tabs, TIER_PEER2)
    u[host] = 1.0
    u[peers] = 30.0
    sw = sc.plan_lfu_layer(u, row_tiers(tabs), S0, pinned=frozenset(host[:3]))
    assert not {s.demote for s in sw} & set(host[:3]) and sw


def test_tier_inversions_instrument():
    tabs = tables(1)
    u = np.zeros(E)
    cpu, peers = ids_of(tabs, TIER_CPU), ids_of(tabs, TIER_PEER1) + ids_of(tabs, TIER_PEER2)
    u[ids_of(tabs, TIER_HOST)] = 100.0
    u[peers] = 10.0
    u[cpu[0]] = 11.0
    assert sc.tier_inversions(u, row_tiers(tabs), decay=0.9) == (1, 0)
    u[cpu[0]] = 20.0
    assert sc.tier_inversions(u, row_tiers(tabs), decay=0.9) == (1, 1)


def test_net_moves_of_a_chain_are_one_move_per_expert():
    from flliper.srt.layers.moe.formhp_swaps import apply_pair_edit, build_pair_ops

    tabs = tables(1)
    cpu, host, p2 = ids_of(tabs, TIER_CPU), ids_of(tabs, TIER_HOST), ids_of(tabs, TIER_PEER2)
    ch = sc.SwapChain((sc.TieredSwap(cpu[1], host[2], TIER_CPU, TIER_HOST, 5.0),
                       sc.TieredSwap(host[2], p2[3], TIER_CPU, TIER_PEER2, 2.0)), 5.0)
    h0 = build_pair_ops(tabs, 0, ch.hops[0], 100)
    scratch = sc._LayerTables(tabs, 0)
    apply_pair_edit(scratch, h0)
    h1 = build_pair_ops(scratch, 0, ch.hops[1], 100)
    mv = sc.net_moves(tabs, [h0, h1])
    loc = lambda e: (int(tabs.tier_of[0][e]), int(tabs.cpu_row[0][e]) if int(tabs.tier_of[0][e]) == TIER_CPU
                     else int(tabs.slot_of[0][e]))
    assert sorted(mv) == sorted([(0, cpu[1], *loc(cpu[1]), *loc(host[2])), (0, host[2], *loc(host[2]), *loc(p2[3])),
                                 (0, p2[3], *loc(p2[3]), *loc(cpu[1]))])
    sc.check_permutation(mv)
    assert sc.move_directions(mv)["cpu>host"] == 1 and sc.move_directions(mv)["host>peer2"] == 1
    assert sc.move_directions(mv)["peer2>cpu"] == 1
    with pytest.raises(Exception, match="permutation"):
        sc.check_permutation(mv[:2])
    # the commit cells: last write wins -> the net homes
    from flliper.srt.layers.moe.formhp_control import cells_of_programs

    cells = {(int(c[1])): (int(c[2]), int(c[3]), int(c[4])) for c in cells_of_programs([h0, h1])}
    assert cells[host[2]][0] == TIER_PEER2 and cells[p2[3]][0] == TIER_CPU and cells[cpu[1]][0] == TIER_HOST


# ---------------------------------------------------------------------------------------------------------------
# the tuner: seeds until measured, then measured
# ---------------------------------------------------------------------------------------------------------------
def test_tuner_starts_on_named_seeds_and_says_so():
    s = lsettings()
    t = tune.SwapTuner(s, layers=1)
    assert t.t_round().source == "seed" and t.t_round().value == s.seed_round_s
    assert t.decay_per_round().source == "seed"
    assert t.decay_per_round().value == pytest.approx(s.seed_decay ** (1 / s.seed_decay_rounds))
    assert {r: t.gap(r).source for r in tune.ROUTES} == dict.fromkeys(tune.ROUTES, "seed")
    assert t.sec_per_pair("host_cpu").source == "seed" and t.waste_boost().value == 1.0
    line = t.line()
    assert line.startswith("FORMHP-SWAP-TUNE ") and "(seed)" in line and "(measured)" not in line
    tune.unregister(t)


def test_window_time_and_pairs_per_job_from_measurements():
    s = lsettings()
    t = tune.SwapTuner(s, layers=1)
    for i in range(5):
        t.on_tick(0.2 * i)
    assert t.t_round() .source == "measured" and t.t_round().value == pytest.approx(0.2)
    t.on_clock({"span_ms": 100.0})  # the graph clock's span wins over tick intervals
    assert t.t_round().value == pytest.approx(0.1)
    t.on_unit("host_cpu", 50_000_000, 0.02, 2.0)
    assert t.sec_per_pair("host_cpu").source == "measured" and t.sec_per_pair("host_cpu").value == pytest.approx(0.01)
    assert t.bw("host_cpu").value == pytest.approx(2.5e9)
    assert t.budget_s(False) == pytest.approx(0.1) and t.budget_s(True) == pytest.approx(0.2)
    tune.unregister(t)


def test_gaps_from_tier_costs_and_commit_cost():
    s = lsettings()
    lk = {0: 0, 1: 0, 2: 0, 3: 0}
    t = tune.SwapTuner(s, layers=1, lookups_fn=lambda: dict(lk))
    t.on_clock({"span_ms": 100.0, "host_tier_ms": 1.0, "peer_rtt_layer_us": 500.0, "cpu_rtt_layer_us": 2000.0})
    for _ in range(10):
        t.on_tick(0.0)
    lk.update({0: 100, 1: 50, 2: 50, 3: 20})  # per layer-window: host 10, per peer 5, cpu 2
    t.on_clock({"span_ms": 100.0, "host_tier_ms": 1.0, "peer_rtt_layer_us": 500.0, "cpu_rtt_layer_us": 2000.0})
    assert t.cost_lookup(0) == pytest.approx(1e-4) and t.cost_lookup(1) == pytest.approx(1e-4)
    assert t.cost_lookup(2) == pytest.approx(1e-3)
    assert t.gap("host_cpu").source == "seed"  # no commit measured yet
    t.on_commit(4, 0.036)  # 9 ms per pair
    assert t.gap("host_cpu").source == "measured" and t.gap("host_cpu").value == pytest.approx(10.0)
    assert t.gap("peer_cpu").value == pytest.approx(10.0)
    # the 3080s are not slower per lookup here. formhp-heatfix-1030 (HOSTEXP-31-8-1030):
    # the tier order is an invariant of the prices, an unresolved difference takes the route's seed gap; the
    # 12725d328 form (TUNE_MARGINAL off) said "no host<->peer moves" = inf, which pinned every promoted expert (formb206)
    assert t.gap("host_peer").source == "seed" and t.gap("host_peer").value == pytest.approx(11.5)
    t.fix["marginal"] = False
    assert t.gap("host_peer").value == float("inf")
    tune.unregister(t)


def test_decay_from_heat_stability():
    s = lsettings()
    t = tune.SwapTuner(s, layers=1)
    rng = np.random.default_rng(0)
    base = rng.random(64) * 10
    for _ in range(4):
        t.on_block(base.copy(), 5)  # a perfectly stable heat
    assert t.decay_per_round().source == "measured" and t.decay_per_round().value == pytest.approx(1.0)
    t2 = tune.SwapTuner(s, layers=1)
    a, b = rng.random(64), rng.random(64)
    # persistence 0.5 per block: x_t = mixes whose correlation falls with the lag; formhp-heatfix-1030: lookup-scale blocks
    # (x10: above the decode block minimum of 2 lookups per expert, TUNE_BLOCK_MIN -- smaller ones are pooled)
    blocks = [10 * (a + b), 10 * (a + 0.0 * b + b), 10 * (2 * a)]
    for blk in blocks:
        t2.on_block(np.asarray(blk), 4)
    d = t2.decay_per_round()
    assert d.source == "measured" and 0.0 <= d.value <= 1.0
    tune.unregister(t)
    tune.unregister(t2)


# ---------------------------------------------------------------------------------------------------------------
# the executor on the tuner
# ---------------------------------------------------------------------------------------------------------------
def lexec(tabs, s=None, top_k=2):
    s = s or lsettings()
    return sc.CascadeExecutor(tabs, s.executor_config(s.class_pairs()), s, top_k=top_k)


def test_usage_decays_per_round_at_the_seed_until_measured():
    s = lsettings()
    ex = lexec(tables(1), s)
    row = np.zeros(E)
    row[3] = 1.0
    for _ in range(8):
        ex.observe_row(0, row)
    ex.decay_usage()
    assert ex.heat[0, 3] == pytest.approx(8.0 * 0.7 ** 2)
    ex.decay_usage()
    assert ex.heat[0, 3] == pytest.approx(8.0 * 0.7 ** 2)


def test_prompt_seeds_the_usage_by_resemblance():
    s = lsettings(seed_prompt_tokens=4.0)
    ex = lexec(tables(1), s, top_k=2)  # seed threshold = 8 lookups
    ex.heat[0, 1] = 10.0
    big = np.zeros(E)
    big[5] = 100.0  # orthogonal to the usage: nothing of it is kept
    ex.observe_row(0, big)
    assert ex.heat[0, 1] == pytest.approx(0.0) and ex.heat[0, 5] == pytest.approx(8.0) and ex.seeds == 1
    ex.observe_row(0, big)  # the same topic again: all of it is kept
    assert ex.heat[0, 5] == pytest.approx(16.0)
    small = np.zeros(E)
    small[6] = 2.0
    ex.observe_row(0, small)
    assert ex.heat[0, 6] == pytest.approx(2.0) and ex.seeds == 2


def _hot_cpu_world(L, ncpu_hot=4, **kw):
    tabs = tables(L)
    ex = lexec(tabs, lsettings(slots_per_peer=64, **kw))
    rng = np.random.default_rng(0)
    for l in range(L):
        row = np.zeros(E)
        row[ids_of(tabs, TIER_HOST, l)] = 10.0
        row[ids_of(tabs, TIER_PEER1, l) + ids_of(tabs, TIER_PEER2, l)] = 5.0  # colder than the 5090's victims: chains
        for e in ids_of(tabs, TIER_CPU, l)[:ncpu_hot]:
            row[e] = 20.0 + rng.random() * 10
        ex.heat[l] = row
    return tabs, ex


def _into(ex, chosen):
    mv = sc.net_moves(ex.tables, chosen)
    dirs = sc.move_directions(mv)
    return (dirs["cpu>host"] + dirs["peer1>host"] + dirs["peer2>host"],
            {t: dirs[f"cpu>{t}"] + dirs[f"host>{t}"] for t in ("peer1", "peer2")})


def test_job_size_is_basalts_per_round_count_and_saturation():
    """formhp-chain-1026: Basalt xq_round -- up to adapt_swaps (96) moves into the 5090 per round, saturated
    (>= 2 x 96 ranked candidates in the previous round) 4 x 96; up to peer_adapt_swaps (= 96) into each 3080, best gain
    first; a chain counts once into the 5090 (its 3080 hop is bounded by the mailbox). formb21's staging-time budget
    allowed 19 pairs."""
    L = 60
    tabs, ex = _hot_cpu_world(L)  # 240 hot CPU experts against 4 5090 slots per layer
    chosen, planned, _li, deferred = ex.plan_programs()
    host_in, peer_in = _into(ex, chosen)
    assert host_in == 96 and ex.last_chains == 96, (host_in, ex.last_chains)
    gains = [p.swap.gain for p in chosen if sc.pair_route(p) == "host_cpu"]
    assert gains == sorted(gains, reverse=True)
    assert ex.saturated and ex.host_ranked == 240
    sc.check_permutation(sc.net_moves(ex.tables, chosen))
    # the 3080s took the next hottest CPU experts (not the 5090's): <= 96 each, both of them
    cpu_to_peer = {t: sum(1 for p in chosen if sc.pair_route(p) == "peer_cpu" and p.swap.promote_from == TIER_CPU
                          and p.swap.demote_from == tt and p.swap.promote not in
                          {q.swap.demote for q in chosen if sc.pair_route(q) == "host_cpu"}) for t, tt in
                   (("peer1", TIER_PEER1), ("peer2", TIER_PEER2))}
    assert all(0 < v <= 96 for v in cpu_to_peer.values()), cpu_to_peer
    # a saturated round: the 5090 takes up to 4 x 96, skipping what the 3080s take
    tabs, ex = _hot_cpu_world(L, peer_adapt_swaps=8)
    ex.saturated = True
    chosen2, *_ = ex.plan_programs()
    host2, _p2 = _into(ex, chosen2)
    # 16 CPU experts went to the 3080s (8 each); an extra chain whose 3080 victim a 3080 move took waits a round
    assert 2 * 96 < host2 <= 240 - 16, host2
    ex.saturated = False
    host3, _p3 = _into(ex, ex.plan_programs()[0])
    assert host3 == 96
    # the idle push: no decode to compete with -- only the mailbox bounds the job
    ex.unbounded_job = True
    chosen3, *_ = ex.plan_programs()
    ex.unbounded_job = False
    assert _into(ex, chosen3)[0] == ex.host_ranked == 4 * L


def test_mailbox_admits_a_chain_whole_or_not_at_all():
    tabs, ex = _hot_cpu_world(8, ncpu_hot=2)
    used = {"n": 0}

    def admit(prog):
        if sc.pair_route(prog) == "host_cpu":
            return True
        if used["n"] >= 5:
            return False
        used["n"] += 1
        return True

    chosen, _pl, _li, deferred = ex.plan_programs(admit)
    mv = sc.net_moves(ex.tables, chosen)
    sc.check_permutation(mv)  # no half chain: every vacated home is filled
    dirs = sc.move_directions(mv)
    assert dirs["cpu>host"] == ex.last_chains == 5 and dirs["host>peer1"] + dirs["host>peer2"] == 5
    assert deferred > 0 and ex.gated.get("mailbox", 0) > 0


def drive(ex, rates, rounds, latency=3, seed=0):
    rng = np.random.default_rng(seed)
    L = int(np.asarray(ex.tables.tier_of).shape[0])
    moves, pending = [], None
    for r in range(rounds):
        for l in range(L):
            ex.observe_row(l, rng.poisson(np.asarray(rates(r, l), np.float64)))
        if pending is not None and r >= pending[0]:
            _, chosen, planned, link, deferred = pending
            for p in chosen:
                moves.append((r, p.layer, int(p.swap.promote), int(p.swap.promote_from), int(p.swap.demote_from)))
            ex.apply_edits(chosen)
            ex.bookkeep(chosen, planned, link, deferred)
            pending = None
        if pending is None:
            chosen, planned, link, deferred = ex.plan_programs()
            if chosen:
                pending = (r + latency, chosen, planned, link, deferred)
    return moves


def test_misplaced_hot_experts_reach_the_host_and_it_goes_quiet(monkeypatch):
    # formhp-heatfix-1030: with the measured memory (pooled decode blocks: decay ~0.999 here, the 12725d328 estimator read
    # 0.57-0.67 on these thin blocks) the near-zero experts accumulate lookup-scale counts; Basalt's min_usage 2 / min_gap 1.5
    # alone then let their sampling noise move (6 late moves). What keeps them still in production is the noise margin
    # (FLLIPER_FORMHP_SWAP_LFU_NOISE_Z, default 2): this test runs with it.
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_LFU_NOISE_Z", "2")
    tabs = tables(2)
    hot = {0: ids_of(tabs, TIER_CPU, 0)[:2], 1: ids_of(tabs, TIER_PEER2, 1)[:2]}

    def rates(r, l):
        v = np.full(E, 0.05)
        v[hot[l]] = 2.0
        return v

    ex = lexec(tabs)
    moves = drive(ex, rates, 60)
    for l in (0, 1):
        for e in hot[l]:
            assert int(tabs.tier_of[l][e]) == TIER_HOST, (l, e, moves)
    # the hot experts arrive early and stay
    assert all(m[0] < 20 for m in moves if m[2] in hot[m[1]]), moves
    # formhp-chain-1026: Basalt's min_usage 2 / min_gap 1.5 keep sampling noise of the near-zero experts in place
    late = drive(ex, rates, 60, seed=1)
    assert not [m for m in late if m[2] in hot[m[1]]], late
    assert len(late) <= 2, late


def test_waste_is_measured_and_damps_only_reversing_demotions():
    tabs = tables(1)
    cpu = ids_of(tabs, TIER_CPU)
    ex = lexec(tabs)
    ex.heat[0, ids_of(tabs, TIER_HOST)] = 60.0
    ex.heat[0, ids_of(tabs, TIER_PEER1) + ids_of(tabs, TIER_PEER2)] = 30.0
    ex.heat[0, cpu[0]] = 80.0
    ch, pl, li, de = ex.plan_programs()
    # formhp-chain-1026: one chain -- cpu[0] to the 5090, the 5090's coldest to a 3080, that 3080's coldest to the CPU
    assert [(p.swap.promote, sc.pair_route(p)) for p in ch][0] == (cpu[0], "host_cpu") and ex.last_chains == 1
    ex.apply_edits(ch)
    ex.bookkeep(ch, pl, li, de)
    assert ex.tuner.waste_boost().value == 1.0
    assert int(ex.tables.tier_of[0][cpu[0]]) == TIER_HOST
    # its heat collapses before a single lookup: no cool-down -- it goes back at once, and that move is WASTE
    ex.heat[0, cpu[0]] = 0.0
    ex.heat[0, cpu[1]] = 90.0
    ch2, pl2, li2, de2 = ex.plan_programs()
    assert ch2[0].swap.promote == cpu[1] and ch2[0].swap.demote == cpu[0]
    ex.apply_edits(ch2)
    ex.bookkeep(ch2, pl2, li2, de2)
    assert ex.movebacks == 1 and ex.tuner.waste_boost().value > 1.0 and ex.tuner.waste_boost().source == "measured"
    assert ex.inversions[0] >= 1  # the plan saw the order violation it fixed


# ---------------------------------------------------------------------------------------------------------------
# the re-layout on the card (Triton source, interpreted on the CPU)
# ---------------------------------------------------------------------------------------------------------------
from test_formhp_construct_nvfp4_wp11b import (  # noqa: E402
    SyntheticNvfp4Source,
    make_boot,
)
from flliper.srt import formhp_construct as fc  # noqa: E402

pytest_avx2 = pytest.mark.skipif(not k.cpu_has_avx2(), reason="needs avx2/fma/f16c for the CPU tier engine")


@pytest.fixture(scope="module")
def nv(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("swaplfu")
    boot = make_boot(tmp)
    src = SyntheticNvfp4Source()
    gpu = {t: fc.MarlinArenas(fc.build_marlin_arenas(src, boot.tables, t)) for t in (TIER_HOST, TIER_PEER1, TIER_PEER2)}
    cpu = fc.build_cpu_arenas(src, boot.tables)
    return boot, src, gpu, cpu


def _eq_payload(a, b):
    for f in sc.MARLIN_FIELDS:
        x = a[0][f].reshape(-1).contiguous().cpu().view(torch.uint8)
        y = b[0][f].reshape(-1).contiguous().cpu().view(torch.uint8)
        assert torch.equal(x, y), f
    assert tuple(a[1]) == tuple(b[1])


def _eq_ggml(a, b):
    assert torch.equal(a.gu, b.gu) and torch.equal(a.down, b.down)
    assert (a.sg, a.su, a.sd) == (b.sg, b.su, b.sd)


def test_mover_is_byte_identical_to_the_host_converters(nv):
    boot, src, gpu, cpu = nv
    blk = gpu[TIER_HOST].blocks[0]
    mv = sc.ExpertLayoutMover("cpu", param_dtype=blk.gs13.dtype, batch=2, mode="auto")
    assert mv.mode == "gpu"  # TRITON_INTERPRET=1: the production kernels run here
    ref = sc.ExpertLayoutMover("cpu", param_dtype=blk.gs13.dtype, mode="cpu")
    exps = [cpu[0][r] for r in range(len(cpu[0]))]
    got = mv.cpu_to_marlin(exps)  # 3 experts in batches of 2
    want = ref.cpu_to_marlin(exps)
    for g, w in zip(got, want):
        _eq_payload(g, w)
    # Marlin -> ggml from payloads (a mailbox slot) and from slot ids (a 5090 slot), against the host converters
    pls = [(sc.block_read(blk, a), sc.block_exact(blk, a)) for a in range(3)]
    for g, w in zip(mv.marlin_to_cpu(pls), ref.marlin_to_cpu(pls)):
        _eq_ggml(g, w)
    for g, w in zip(mv.slots_to_cpu(blk, [2, 0, 1]), ref.marlin_to_cpu([pls[2], pls[0], pls[1]])):
        _eq_ggml(g, w)
    # round trip CPU -> Marlin -> CPU is the identity on the CPU tier's bytes
    back = mv.marlin_to_cpu(got)
    f32 = lambda x: float(np.float32(x))  # the CPU arena holds python floats; the tier computes with c_float
    for e, b in zip(exps, back):
        assert torch.equal(e.gu, b.gu) and torch.equal(e.down, b.down)
        assert (f32(e.sg), f32(e.su), f32(e.sd)) == (b.sg, b.su, b.sd)
    assert mv.bytes_h2d == 0 and mv.bytes_d2h == 0 or mv.device.type == "cpu"
    assert sc.mover_selfcheck(mv, gpu[TIER_HOST], cpu) is None and mv.mode == "gpu"


def test_perf1027_slots_to_cpu_into_is_byte_identical_and_reuses_one_staging(nv):
    """formb79 grow down=1902 mib=5015.0 down_ms=2809.0: the copy-down went through a fresh pageable .to("cpu")
    per mover batch. slots_to_cpu_into stages every batch in ONE reused buffer and hands each expert to the sink before
    the next batch overwrites it -- the bytes are exactly slots_to_cpu's."""
    boot, src, gpu, cpu = nv
    blk = gpu[TIER_HOST].blocks[0]
    mv = sc.ExpertLayoutMover("cpu", param_dtype=blk.gs13.dtype, batch=2, mode="auto")
    assert mv.mode == "gpu"
    want = mv.slots_to_cpu(blk, [2, 0, 1])
    got, ptrs, order = {}, set(), []

    def sink(i, g):
        order.append(i)
        ptrs.add(g.gu.untyped_storage().data_ptr())
        got[i] = k.ExpertGGML(g.gu.clone(), g.down.clone(), g.sg, g.su, g.sd)  # the sink copies (the contract)

    mv.slots_to_cpu_into(blk, [2, 0, 1], sink)
    assert order == [0, 1, 2]  # i indexes addrs, batches of 2 then 1
    for i in range(3):
        _eq_ggml(got[i], want[i])
    # formhp-latte-1029 COPYDOWN DOUBLE: two staging pairs alternate (batch i+1 on the card while batch i lands); off = one
    assert len(ptrs) == (2 if sc._copydown_double_on() else 1)
    # the host converters (mode cpu) take the plain path with the same result
    ref = sc.ExpertLayoutMover("cpu", param_dtype=blk.gs13.dtype, mode="cpu")
    got2 = {}
    ref.slots_to_cpu_into(blk, [2, 0, 1], lambda i, g: got2.__setitem__(i, g))
    for i in range(3):
        _eq_ggml(got2[i], want[i])


def test_latte1029_copy_down_single_pair_reuses_one_staging(nv, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_COPYDOWN_DOUBLE", "0")
    boot, src, gpu, cpu = nv
    blk = gpu[TIER_HOST].blocks[0]
    mv = sc.ExpertLayoutMover("cpu", param_dtype=blk.gs13.dtype, batch=2, mode="auto")
    want = mv.slots_to_cpu(blk, [2, 0, 1])
    got, ptrs = {}, set()

    def sink(i, g):
        ptrs.add(g.gu.untyped_storage().data_ptr())
        got[i] = k.ExpertGGML(g.gu.clone(), g.down.clone(), g.sg, g.su, g.sd)

    mv.slots_to_cpu_into(blk, [2, 0, 1], sink)
    for i in range(3):
        _eq_ggml(got[i], want[i])
    assert len(ptrs) == 1


def test_mover_selfcheck_catches_a_wrong_layout_and_falls_back_by_name(nv, monkeypatch):
    boot, src, gpu, cpu = nv
    blk = gpu[TIER_HOST].blocks[0]
    mv = sc.ExpertLayoutMover("cpu", param_dtype=blk.gs13.dtype, mode="gpu")
    orig = sc.ExpertLayoutMover._ggml_to_experts

    def broken(self, gb):  # gate / up halves NOT exchanged back: the classic order bug
        out = orig(self, gb)
        for e in out:
            n = e.gu.shape[0] // 2
            e.gu = torch.cat((e.gu[n:], e.gu[:n])).contiguous()
        return out

    monkeypatch.setattr(sc.ExpertLayoutMover, "_ggml_to_experts", broken)
    why = sc.mover_selfcheck(mv, gpu[TIER_HOST], cpu)
    assert why is not None and "Marlin -> ggml" in why


def test_codec_packs_device_fields_and_unpacks_views(nv):
    boot, src, gpu, cpu = nv
    blk = gpu[TIER_HOST].blocks[1]
    codec = sc.MarlinPayloadCodec.from_block(blk)
    mb = sc.SwapMailbox(torch.zeros(sc.SwapMailbox.bytes_needed(codec, 2), dtype=torch.uint8), codec, 2)
    mb.put(1, sc.DOWN, 1, 7, 1, 5, sc.block_view(blk, 2), sc.block_exact(blk, 2))
    v, ex = mb.get(1, sc.DOWN, 1, job=7, layer=1, expert=5, copy=False)
    for f in sc.MARLIN_FIELDS:
        assert torch.equal(v[f].view(torch.uint8), getattr(blk, f)[2:3].contiguous().view(torch.uint8))
    assert v["w13"].untyped_storage().data_ptr() == mb.tensor.untyped_storage().data_ptr()  # a view, no copy


# ---------------------------------------------------------------------------------------------------------------
# the production wiring, policy decayed_lfu, on the real-NVFP4 world
# ---------------------------------------------------------------------------------------------------------------
@pytest_avx2
@pytest.mark.parametrize("background", [False, True])
def test_lfu_cascade_climbs_cpu_peer_host_with_exact_outputs(nv, tmp_path, background, caplog, monkeypatch):
    """The PAIR cascade (``FLLIPER_FORMHP_CENTRAL_PLACE=0``): every exchange has a partner, every tier keeps its number of experts. The one distributor
    (production since 18.11.) lands an expert in a free row only, and every card of this world is full: its own test is
    ``test_the_one_distributor_...`` below."""
    import test_formhp_swap_cascade_1026 as base
    from flliper.srt.formhp_instruments import parse_round_line

    monkeypatch.setenv("FLLIPER_FORMHP_CENTRAL_PLACE", "0")
    boot, src, gpu, cpu = nv
    world, engine, col, _g, _c = base._world(
        (boot, src, gpu, cpu), tmp_path, background=background, policy="decayed_lfu", seed_gap_host_cpu=1.0,
        seed_gap_peer_cpu=1.0, seed_gap_host_peer=3.0, tune_every_s=0.0,
    )
    world.start_peers()
    parts = world.host
    drv = parts.driver
    with base.down(world, drv, engine):
        assert parts.executor.cfg.class_pairs == sc.ALL_CLASS_PAIRS
        assert drv.mover.mode == "gpu"  # self-check passed on the interpreted kernels
        tm0 = boot.tier_map()
        L = boot.num_layers
        # one CPU expert + one peer expert per layer hammered: the host card takes the CPU one DIRECTLY
        hot = {}
        for l in range(L):
            cold = [e for e in range(boot.num_experts) if int(tm0.tier_of[l, e]) == TIER_CPU]
            peer = [e for e in range(boot.num_experts) if int(tm0.tier_of[l, e]) in PEERS]
            hot[l] = [cold[0], cold[0], peer[0]]
        caplog.set_level(logging.INFO, logger=sc.logger.name)
        tmh = world.tier_maps["host"]
        for _ in range(80):
            base._run(world, src, col, 1, hot)
            if drv.state == drv.IDLE and all(int(tmh.tier_of[l, hot[l][0]]) == TIER_HOST for l in range(L)):
                break
        base._run(world, src, col, 2, hot)
        assert drv.disabled is None, drv.disabled
        routes = parts.executor.stats.by_route
        # the hot CPU expert reached the 5090 (at the cold start every card expert is colder than nothing: rule C's direct
        # hop is order-preserving there; the climb through the 3080s is pinned by the planner tests)
        assert any(TIER_HOST in (a, b) for a, b in routes), routes
        m = world.tier_maps
        for r in ("peer1", "peer2"):
            assert torch.equal(m["host"].tier_of, m[r].tier_of) and torch.equal(m["host"].cpu_row, m[r].cpu_row)
        for l in range(L):
            assert int(m["host"].tier_of[l, hot[l][0]]) == TIER_HOST, l
        for t in (TIER_HOST, TIER_PEER1, TIER_PEER2, TIER_CPU):
            assert int((m["host"].tier_of == t).sum()) == int((tm0.tier_of == t).sum())
        jobs = [r.getMessage() for r in caplog.records if "FORMHP-SWAP job=" in r.getMessage()]
        assert jobs, "no FORMHP-SWAP job line"
        for tok in ("moves=", "host<->cpu=", "mb=", "gbps=", "cold_before=", "cold_after=", "inversions=", "convert=gpu",
                    "link_bytes="):
            assert tok in jobs[0], (tok, jobs[0])
        sb = [parse_round_line(ln)["swap_bytes"] for ln in col.lines]
        assert sum(sb) > 0
        # formhp-chain-1026: the per-job direction instrument (the watcher reads it)
        dirs = [r.getMessage() for r in caplog.records if r.getMessage().startswith("FORMHP-SWAP-DIR job=")]
        assert len(dirs) == len(jobs), (len(dirs), len(jobs))
        for tok in ("chains=", "cpu>host=", "host>peer1=", "host>peer2=", "peer1>cpu=", "peer2>cpu=", "lookups host=",
                    "peer1=", "peer2=", "cpu=", "usage host=", "peer_imbalance_p90=", "plan_ms=", "totals chains="):
            assert tok in dirs[0], (tok, dirs[0])
        # a chain ran through the real data plane (5090 slot <- CPU row, 3080 slot <- 5090 slot, CPU row <- 3080 slot) with
        # every round's output equal to the dense reference (checked in _run) and the three maps equal (above)
        assert int(dirs[-1].split("totals chains=")[1].split()[0]) >= 1, dirs
    assert not world.errors, world.errors


# ---------------------------------------------------------------------------------------------------------------
# formhp-chain-1026 (plan E5): the swap never holds a window -- PREPARE off the peers' path, COMMIT in budgeted parts
# ---------------------------------------------------------------------------------------------------------------
@pytest_avx2
def test_commit_in_parts_and_async_prepare_keep_outputs_exact(nv, tmp_path, caplog, monkeypatch):
    """formb41: GRAPHCLOCK max peer_rtt_layer_us 98874-117940 during swap jobs -- the 3080s applied the PREPARE copy-out
    and the whole COMMIT landing inline before layer 0. Here every COMMIT part lands ONE expert per lane (the smallest
    budget), the PREPARE runs on the peers' swap thread: every round's output stays equal to the dense reference while
    the job flips part by part, the three maps agree, and the instruments say so."""
    import test_formhp_swap_cascade_1026 as base

    # formhp-noinline-1107: this test is about the PART mechanics (the smallest budget: one expert a part), not about the repair window or the wall-round
    # floor. With the plan on the plan thread the first plan comes a few ticks later than the old inline one: by then the CPU-tier DRIFT check has enough
    # lookups (fresh_cold 0.667 > planned 0.154) and opens the repair window -> the job is urgent = unpaced = ONE commit part, COMMITTING never seen between
    # two rounds (4 of 9 runs; the plan-time dependence is by design, the integration head passed 10 of 10 only because its inline plan came before the
    # lookups). Both are switched off here so the subject is deterministic: no repair window, no 5 %-of-the-wall-round floor on the part budget.
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_URGENT_S", "0")
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_COMMIT_WALL_FRAC", "0")
    monkeypatch.setenv("FLLIPER_FORMHP_CENTRAL_PLACE", "0")   # exchanges on full cards = the pair cascade (the distributor's parts: the test below)
    boot, src, gpu, cpu = nv
    world, engine, col, _g, _c = base._world(
        (boot, src, gpu, cpu), tmp_path, background=True, policy="decayed_lfu", tune_every_s=0.0,
        commit_budget_ms=1e-6, seed_land_gbps=1e-6, commit_fixed_amortise=False,  # formhp-fenster-1027: really one expert a part
        peer_margin=10.0,  # formhp-chain-1027: the commit mechanics under test need jobs long enough to be seen in parts
    )
    world.start_peers()
    parts = world.host
    drv = parts.driver
    with base.down(world, drv, engine):
        assert drv.commit_lane_items() == 1
        tm0 = boot.tier_map()
        L = boot.num_layers
        hot = {}
        for l in range(L):
            cold = [e for e in range(boot.num_experts) if int(tm0.tier_of[l, e]) == TIER_CPU]
            peer = [e for e in range(boot.num_experts) if int(tm0.tier_of[l, e]) in PEERS]
            hot[l] = [cold[0], cold[1], peer[0]]
        caplog.set_level(logging.INFO, logger=sc.logger.name)
        saw_committing = False
        for _ in range(120):
            base._run(world, src, col, 1, hot)  # checks every round's output against the dense reference
            saw_committing |= drv.state == drv.COMMITTING
            if drv.jobs_done >= 2 and drv.state == drv.IDLE:
                break
        base._run(world, src, col, 2, hot)
        assert drv.disabled is None, drv.disabled
        assert drv.jobs_done >= 1 and saw_committing
        m = world.tier_maps
        for r in ("peer1", "peer2"):
            assert torch.equal(m["host"].tier_of, m[r].tier_of) and torch.equal(m["host"].slot_of, m[r].slot_of)
            assert torch.equal(m["host"].cpu_row, m[r].cpu_row)
        for t in (TIER_HOST, TIER_PEER1, TIER_PEER2, TIER_CPU):
            assert int((m["host"].tier_of == t).sum()) == int((tm0.tier_of == t).sum())
        jobs = [r.getMessage() for r in caplog.records if r.getMessage().startswith("FORMHP-SWAP job=")]
        assert any(int(j.split("commit_parts=")[1].split()[0]) > 1 for j in jobs), jobs
        links = [r.getMessage() for r in caplog.records if r.getMessage().startswith("FORMHP-SWAP-LINKS")]
        assert links and all("commit_fixed_ms=" in ln for ln in links), links
        assert any("(measured,off)" in ln for ln in links), links  # measured, but this test keeps the budget alone
        peer = [r.getMessage() for r in caplog.records if r.getMessage().startswith("FORMHP-SWAP-PEER")]
        assert any(" prepare " in p and "async=1" in p for p in peer), peer
        assert any(" commit " in p for p in peer), peer
    assert not world.errors, world.errors


def _all_rows_hold_their_experts(src, tmap, gpu_priv):
    """Every resident row of every card holds the bytes of the expert the map names there -> rows compared."""
    from test_formhp_construct_nvfp4_wp11b import L as WL

    n = 0
    for tier, arenas in gpu_priv.items():
        for l in range(WL):
            for e in np.flatnonzero(np.asarray(tmap.tier_of[l]) == tier):
                got = fc._read_native_from_marlin(arenas.blocks[l], int(tmap.slot_of[l, int(e)]))
                want = src.native_expert(l, int(e))
                for g, w in ((got.gate, want.gate), (got.up, want.up), (got.down, want.down)):
                    assert torch.equal(g[0], w[0]) and torch.equal(g[1].view(torch.uint8), w[1].view(torch.uint8)), (tier, l, int(e))
                    assert g[2] == pytest.approx(w[2]), (tier, l, int(e))
                n += 1
    return n


@pytest_avx2
@pytest.mark.parametrize("background", [False, True])
def test_the_one_distributor_empties_the_cpu_and_sorts_the_cards_through_their_buffer_rows_with_exact_outputs(nv, tmp_path, caplog, monkeypatch, background):
    """nemochonk-1224: production plans with the ONE distributor (``FLLIPER_FORMHP_CENTRAL_PLACE`` default ON), and until now only its PLAN had tests -- its jobs never
    ran over two-matrix experts, a mailbox and partner cards (the one data-plane test, test_formhp_expert_kind_1219, brings one-matrix experts into the host's free row).
    Here every card has two free rows per layer: the CPU's experts go up into free rows at once (the CPU tier ends empty), one buffer row per card stays, and
    the hammered experts reach the host card through it while colder ones go down to the partners. Every round equals the dense reference, the three maps agree, and at the
    end every resident row of every card holds its expert's bytes. ``background``: the staging on the swap threads, as in the server. A job of the distributor has no
    parts: its rows LAND in free places beside the rounds, the COMMIT flips the maps."""
    import test_formhp_swap_cascade_1026 as base

    for name, v in (("FLLIPER_FORMHP_CENTRAL_PLACE", "1"), ("FLLIPER_FORMHP_CENTRAL_EVERY_MS", "0"), ("FLLIPER_FORMHP_CENTRAL_THREAD", "0"),
                    ("FLLIPER_FORMHP_CENTRAL_DUTY", "1.0")):   # every boundary plans, inline (the window, the thread and the duty have their own tests)
        monkeypatch.setenv(name, v)
    for k_ in list(sc.CENTRAL):
        sc.CENTRAL[k_] = 0
    caplog.set_level(logging.INFO, logger=sc.logger.name)
    boot, src, gpu, cpu = nv
    world, engine, col, gpu_priv, _c = base._world(
        (boot, src, gpu, cpu), tmp_path, background=background, policy="decayed_lfu", tune_every_s=0.0, spare_rows=2)
    world.start_peers()
    drv = world.host.driver
    tm0 = boot.tier_map()
    L = boot.num_layers
    hot = {}
    for l in range(L):
        cold = [e for e in range(boot.num_experts) if int(tm0.tier_of[l, e]) == TIER_CPU]
        peer = [e for e in range(boot.num_experts) if int(tm0.tier_of[l, e]) in PEERS]
        hot[l] = [cold[0], cold[1], peer[0]]
    m = world.tier_maps
    with base.down(world, drv, engine):
        for _ in range(160):
            base._run(world, src, col, 1, hot)   # checks every round's output against the dense reference
            if drv.state == drv.IDLE and all(int(m["host"].tier_of[l, e]) == TIER_HOST for l in range(L) for e in hot[l]):
                break
        base._run(world, src, col, 2, hot)       # the last COMMIT is applied and acked by both peers
        C = {k_: v for k_, v in sc.CENTRAL.items() if v}
        assert drv.disabled is None, drv.disabled
        assert C.get("plans", 0) > 0 and C.get("jobs", 0) >= 2 and C.get("errors", 0) == 0, C
        for r in ("peer1", "peer2"):
            assert torch.equal(m["host"].tier_of, m[r].tier_of) and torch.equal(m["host"].slot_of, m[r].slot_of)
            assert torch.equal(m["host"].cpu_row, m[r].cpu_row)
        for l in range(L):
            assert [int(m["host"].tier_of[l, e]) for e in hot[l]] == [TIER_HOST] * 3, (l, C)
            assert int((m["host"].tier_of[l] == TIER_CPU).sum()) == 0, (l, C)               # no expert stays on the CPU while a card has a free row
            for t in (TIER_HOST, TIER_PEER1, TIER_PEER2):
                rows = [int(x) for x in m["host"].slot_of[l][m["host"].tier_of[l] == t]]
                assert len(rows) == len(set(rows)) and max(rows) < gpu_priv[t].blocks[l].num_experts, (l, t, rows)
        # up from a partner, up from the CPU, and down from the host to make their rows: a move each, none of them an exchange (``by_route`` counts pairs only)
        assert C.get("moves", 0) >= 3 * L + L and not world.host.executor.stats.by_route, C
        assert _all_rows_hold_their_experts(src, m["host"], gpu_priv) == L * boot.num_experts
        peer_ln = [r.getMessage() for r in caplog.records if r.getMessage().startswith("FORMHP-SWAP-PEER")]
        landed, flips = [p for p in peer_ln if " land n=" in p], [p for p in peer_ln if " commit n=" in p]
        assert landed and flips and all(" commit n=0 " in p for p in flips), peer_ln[:6]      # nothing is copied at the switch
    assert not world.errors, world.errors


def test_units_keep_a_chains_two_exchanges_together():
    tabs = tables(1)
    cpu, host, p1, p2 = (ids_of(tabs, t) for t in (TIER_CPU, TIER_HOST, TIER_PEER1, TIER_PEER2))
    from flliper.srt.layers.moe.formhp_swaps import apply_pair_edit, build_pair_ops

    h0 = build_pair_ops(tabs, 0, sc.TieredSwap(cpu[0], host[0], TIER_CPU, TIER_HOST, 5.0), 100)
    scratch = sc._LayerTables(tabs, 0)
    apply_pair_edit(scratch, h0)
    h1 = build_pair_ops(scratch, 0, sc.TieredSwap(host[0], p1[0], TIER_CPU, TIER_PEER1, 2.0), 100)
    pr = build_pair_ops(tabs, 0, sc.TieredSwap(cpu[1], p2[0], TIER_CPU, TIER_PEER2, 2.0), 100)
    job = sc._Job(1, [h0, h1, pr], {}, 0, 0)
    assert sc.CascadeSwapDriver._units(None, job) == [[0, 1], [2]]


def test_prepare_failure_on_the_swap_thread_is_raised_by_name():
    from flliper.srt.layers.moe import formhp_control as fctl

    class H:
        job = 7
        done = __import__("threading").Event()
        error = RuntimeError("dma failed")

    H.done.set()
    pc = fctl.PeerControl.__new__(fctl.PeerControl)
    pc._inflight = (3, b"\0" * 8, H)
    with pytest.raises(fctl.FormhpControlError, match="PREPARE job 7 .*swap thread.*dma failed"):
        pc._finish_inflight()


def test_rule_inversions_count_what_the_planner_acts_on():
    """formb43: inversions_sig stayed at 19-47 with deferred=0 -- 3080 experts hotter than the coldest 5090 expert beyond
    one sigma but within Basalt's peer margin of 10. inversions_rule counts only what the rule moves: 0 once converged."""
    tabs = tables(1)
    ex = lexec(tabs, dataclasses.replace(lsettings(), peer_margin=10.0))  # Basalt's margin (formhp-chain-1027 default 1.5)
    host, p1, cpu = ids_of(tabs, TIER_HOST), ids_of(tabs, TIER_PEER1), ids_of(tabs, TIER_CPU)
    ex.heat[0, :] = 0.0
    ex.heat[0, host] = 30.0
    ex.heat[0, p1] = 5.0
    ex.heat[0, p1[0]] = 38.0  # beyond one sigma above the 5090's coldest, but 38 - 10 < 30 + 1.5
    assert ex.rule_inversions() == 0
    ex15 = lexec(tables(1))  # formhp-chain-1027: with peer_margin = min_gap the rule moves it (3080 -> 5090)
    ex15.heat[0, :] = ex.heat[0, :]
    assert ex15.rule_inversions() == 1
    assert sc.tier_inversions(ex.heat[0], row_tiers(tabs), decay=0.9)[1] >= 1
    ex.heat[0, cpu[0]] = 7.0  # 2 above the coldest 3080 expert: the rule moves it
    assert ex.rule_inversions() == 1
    ch, *_ = ex.plan_programs()
    assert ch and ch[0].swap.promote == cpu[0]
