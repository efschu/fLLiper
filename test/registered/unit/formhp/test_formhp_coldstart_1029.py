# SPDX-License-Identifier: Apache-2.0
"""formhp-coldstart-1029 stage 1: host <-> 3080 placement by a measured cost model per card, and the cold-driven bare pair rule."""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

import dataclasses
import json

import numpy as np
import pytest

from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST, TIER_PEER1, TIER_PEER2
from flliper.srt.layers.moe import formhp_place_cost as pc
from flliper.srt.layers.moe import formhp_swap_cascade as sc
from flliper.srt.layers.moe.formhp_swaps import TierTables
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

TIERS = (TIER_HOST, TIER_PEER1, TIER_PEER2)
E = 16


def _model(host_pe=20.0, peer_pe=3.5, fixed=50.0, top_k=1, rows=(2, 4)):
    h = pc.CardCost(fixed, tuple((r, host_pe) for r in rows))
    p = pc.CardCost(fixed, tuple((r, peer_pe) for r in rows))
    return pc.PlaceCost(h, p, p, rows=tuple(rows), top_k=top_k)


def _world():
    # E=16 experts: 0-5 on the 5090 (hot), 6-10 and 11-15 on the two 3080s (cold)
    tier = np.array([TIER_HOST] * 6 + [TIER_PEER1] * 5 + [TIER_PEER2] * 5)
    u = np.array([40.0, 30, 20, 10, 5, 2] + [0.3] * 10)
    return u, tier


def test_cost_pairs_move_touch_weight_off_the_slow_card():
    u, tier = _world()
    m = _model()
    out = pc.plan_cost_pairs(u, tier, m, TIERS, max_pairs=3)
    assert out, "the 5090 is the slow card in this model: its hottest expert must change places with a cold 3080 expert"
    e_a, a, e_b, b, gain = out[0]
    assert a == TIER_HOST and b in (TIER_PEER1, TIER_PEER2) and u[e_a] > u[e_b] and gain > 0
    # the max layer time did not rise in any decode class
    P = {R: pc.expected_touched(u / u.sum(), R * m.top_k) for R in m.rows}
    before = pc.layer_times(P, tier, m, TIERS)
    t2 = tier.copy()
    for e_a, a, e_b, b, _g in out:
        t2[e_a], t2[e_b] = b, a
    after = pc.layer_times(P, t2, m, TIERS)
    for R in m.rows:
        assert max(after[R].values()) <= max(before[R].values()) + 1e-9


def test_a_balanced_layer_is_left_alone():
    u, tier = _world()
    m = _model(host_pe=3.5, peer_pe=3.5)  # equal cards: moving touch weight gains little -> below the minimum gain
    out = pc.plan_cost_pairs(u, tier, m, TIERS, max_pairs=3, min_gain_frac=0.20)
    assert out == []


def test_the_seed_model_moves_little_at_decode_the_fixed_cost_dominates():
    # real geometry: 512 experts, a 5090 with 123 and two 3080s with ~135; seeds (89 us fixed, 1.5 / 3.5 us per expert)
    rng = np.random.default_rng(1)
    E_ = 512
    u = np.sort(rng.pareto(1.2, E_) + 0.01)[::-1] * 100.0
    tier = np.empty(E_, np.int64)
    tier[:123] = TIER_HOST
    tier[123:258] = TIER_PEER1
    tier[258:393] = TIER_PEER2
    tier[393:] = TIER_CPU
    m = pc.PlaceCost.seed()
    P = {R: pc.expected_touched(u / u.sum(), R * m.top_k) for R in m.rows}
    t0 = pc.layer_times(P, tier, m, TIERS)
    out = pc.plan_cost_pairs(u, tier, m, TIERS, max_pairs=8)
    t2 = tier.copy()
    for e_a, a, e_b, b, _g in out:
        t2[e_a], t2[e_b] = b, a
    t1 = pc.layer_times(P, t2, m, TIERS)
    for R in m.rows:
        # never worse, and the best case is a few us of ~110 (the fixed part is 89 / 74 us): the model does not support a 54/23/23 share at decode
        assert max(t1[R].values()) <= max(t0[R].values()) + 1e-9
        assert max(t0[R].values()) - max(t1[R].values()) < 0.15 * max(t0[R].values())


def test_measured_table_replaces_the_seeds(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PLACE_COST", json.dumps({
        "top_k": 1, "host": {"fixed_us": 10, "per_expert_us": {"2": 9, "4": 10}},
        "peer1": {"fixed_us": 20, "per_expert_us": {"2": 1, "4": 2}}}))
    m = pc.PlaceCost.from_env()
    assert m.top_k == 1 and m.rows == (2, 4) and m.host.per_expert(2) == 9 and m.peer2 == m.peer1
    monkeypatch.setenv("FLLIPER_FORMHP_PLACE_COST", "not json")
    assert pc.PlaceCost.from_env() == pc.PlaceCost.seed()


def test_per_expert_interpolates_between_row_classes():
    c = pc.CardCost(0.0, ((8, 1.0), (48, 3.0)))
    assert c.per_expert(8) == 1.0 and c.per_expert(48) == 3.0 and c.per_expert(28) == pytest.approx(2.0) and c.per_expert(1000) == 3.0


def test_cold_bare_threshold(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_COLD_BARE", "1")  # default off until the peer path is on D2D physics
    H = np.zeros((2, 8))
    rows = np.full((2, 8), TIER_HOST)
    rows[:, 6:] = TIER_CPU
    H[:, :6] = 10.0
    H[:, 6:] = 0.2  # cold share 0.4 / 60.4 = 0.0066: steady state
    on, cold = sc.cold_bare_active(H, rows)
    assert not on and cold < 0.01
    H[:, 6:] = 4.0  # 8 / 68 = 0.118: a cold start
    on, cold = sc.cold_bare_active(H, rows)
    assert on and cold > 0.1
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_COLD_BARE", "0")
    assert sc.cold_bare_active(H, rows) == (False, 0.0)


# ---------------------------------------------------------------------------------------------------------------
# the executor: host <-> 3080 by the cost model; the strict 5090 > 3080 promotion is off
# ---------------------------------------------------------------------------------------------------------------
CAP = {TIER_HOST: 6, TIER_PEER1: 5, TIER_PEER2: 5, TIER_CPU: 0}


def _lsettings(**kw):
    base = sc.CascadeSettings(background=False, summary_every_s=0.0, slots_per_peer=64, tune_every_s=0.0)
    return dataclasses.replace(base, **kw)


def _ex(monkeypatch, cost_on):
    monkeypatch.setenv("FLLIPER_FORMHP_PLACE_COST_ON", "1" if cost_on else "0")
    monkeypatch.setenv("FLLIPER_FORMHP_PLACE_COST", json.dumps({
        "top_k": 1, "host": {"fixed_us": 50, "per_expert_us": {"2": 20, "4": 20}},
        "peer1": {"fixed_us": 50, "per_expert_us": {"2": 3.5, "4": 3.5}}}))
    tabs = TierTables.initial(2, E, CAP)
    s = _lsettings()
    ex = sc.CascadeExecutor(tabs, s.executor_config(s.class_pairs()), s, top_k=1)
    tier = np.asarray(tabs.tier_of[0]).astype(int)
    hosts = [e for e in range(E) if tier[e] == TIER_HOST]
    peers = [e for e in range(E) if tier[e] in (TIER_PEER1, TIER_PEER2)]
    for l in range(2):
        row = np.full(E, 0.3)
        row[hosts] = [40.0, 30, 20, 10, 5, 2][: len(hosts)]
        ex.heat[l] = row
    return tabs, ex, hosts, peers


def test_executor_plans_cost_pairs_and_the_strict_order_would_not(monkeypatch):
    tabs, ex, hosts, peers = _ex(monkeypatch, cost_on=True)
    chosen, planned, link, deferred = ex.plan_programs(None)
    n_cost = ex.gated.get("cost_pair", 0)
    assert n_cost > 0 and len(chosen) >= n_cost
    mv = sc.net_moves(ex.tables, chosen)
    dirs = sc.move_directions(mv)
    assert dirs["host>peer1"] + dirs["host>peer2"] > 0  # a hot 5090 expert goes down to a 3080
    tabs2, ex2, _h, _p = _ex(monkeypatch, cost_on=False)
    chosen2, *_ = ex2.plan_programs(None)
    assert ex2.gated.get("cost_pair", 0) == 0
    dirs2 = sc.move_directions(sc.net_moves(ex2.tables, chosen2))
    assert dirs2["host>peer1"] + dirs2["host>peer2"] == 0  # the strict order never sends a hotter expert down


# ---------------------------------------------------------------------------------------------------------------------------
# stage 2a: the SM copy kernel op (FORMHP_SWAP_COPY_SM) for the DOWN field runs -- CPU build = memcpy, same bytes
# ---------------------------------------------------------------------------------------------------------------------------
import sys  # noqa: E402

import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
import test_formhp_directnative_1029 as DN  # noqa: E402, F401
from flliper.srt.layers.moe import formhp_swap_direct as sd  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_engine as se  # noqa: E402


@pytest.fixture()
def _eng(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_CPP_ENGINE", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_DIRECT_NATIVE", "1")
    monkeypatch.setattr(sc, "p2p_check_every", lambda: 0)
    se.prepare(["cpu"], wait=True)
    assert ("cpu", -1) in se._ENGINES, se._FAILED
    yield


def test_abi_names_the_sm_copy_kind():
    assert se.ABI_VERSION == 5 and se.COPY_SM == 4  # stage 2b: ABI 5 (moves form); the COPY_SM kind stays


def test_engine_selftest_covers_the_sm_copy_kind(_eng):
    # the engine's own selftest (run at open) includes a COPY_SM op and a misaligned COPY_SM; the engine is up only when it passed
    assert ("cpu", -1) in se._ENGINES


def test_copy_sm_op_copies_like_copy_and_a_batch_keeps_plan_order(_eng):
    src = torch.arange(3 * 8192, dtype=torch.int64).to(torch.uint8)
    dst = torch.zeros(3 * 8192 + 64, dtype=torch.uint8)
    ops = se.copy_ops(4)
    for i in range(3):
        ops["dst"][i], ops["src"][i], ops["width"][i] = dst.data_ptr() + 16 + i * 8192, src.data_ptr() + i * 8192, 8192
        ops["kind"][i] = se.COPY_SM
    ops["dst"][3], ops["src"][3], ops["width"][3] = dst.data_ptr() + 16, src.data_ptr() + 8192, 4096  # a COPY after the batch overwrites the head
    assert se.submit_copies(torch.device("cpu"), dst, ops, "t3_sm")
    want = dst.clone()
    want[16:16 + 3 * 8192] = src[: 3 * 8192]
    want[16:16 + 4096] = src[8192:8192 + 4096]  # plan order: the later op wins
    assert torch.equal(dst, want)


def test_copy_sm_with_rows_is_refused(_eng):
    ops = se.copy_ops(1)
    buf = torch.zeros(1 << 16, dtype=torch.uint8)
    ops["dst"][0], ops["src"][0], ops["width"][0], ops["height"][0], ops["dpitch"][0], ops["spitch"][0] = buf.data_ptr(), buf.data_ptr(), 8, 2, 16, 16
    ops["kind"][0] = se.COPY_SM
    assert not se.submit_copies(torch.device("cpu"), buf, ops, "t3_sm_rows")


_ORIG_SUBMIT = se.submit_copies


def _bits_after_down(monkeypatch, sm):
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_MOVES", "0")  # stage 2b: the 2a op path (the moves path has its own file)
    monkeypatch.setitem(sd._SM, "state", True if sm else None)
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_LARGE_ROUTE", "sm" if sm else "ce")  # stage 2b review: the one route decision
    seen = []

    def spy(dev, host, ops, what):
        seen.append((what, [int(k) for k in ops["kind"]]))
        return _ORIG_SUBMIT(dev, host, ops, what)

    monkeypatch.setattr(se, "submit_copies", spy)
    lanes, peers, moved, jobs = DN._down(True, monkeypatch)
    return peers, moved, seen


def test_down_with_the_sm_kind_writes_the_same_bytes_and_marks_only_the_field_runs(_eng, monkeypatch):
    p_off, m_off, seen_off = _bits_after_down(monkeypatch, sm=False)
    p_on, m_on, seen_on = _bits_after_down(monkeypatch, sm=True)
    assert m_on == m_off
    for s in range(2):
        for l in range(3):
            assert DN._same(DN._bits(p_on[s][l]), DN._bits(p_off[s][l])), (s, l)
    kinds_off = [k for w, ks in seen_off if w == "direct_write" for k in ks]
    kinds_on = [k for w, ks in seen_on if w == "direct_write" for k in ks]
    assert se.COPY_SM not in kinds_off and se.COPY_SM in kinds_on
    # the sidecar copy-merge-copy ops and the fence stay COPY / MERGE: only the field runs are SM
    assert kinds_on[-1] == se.COPY  # the last op is the fence read


def test_a_refused_probe_keeps_the_copy_engine_runs(_eng, monkeypatch):
    monkeypatch.setitem(sd._SM, "state", False)
    assert not sd.sm_copy_on()
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_LARGE_ROUTE", "ce")
    monkeypatch.setitem(sd._SM, "state", True)
    assert not sd.sm_copy_on()


def test_probe_without_material_is_retried_not_decided(_eng, monkeypatch):
    monkeypatch.setitem(sd._SM, "state", None)
    lanes = sd.DirectLanes.in_process(DN._peers())
    assert lanes.sm_probe(0) is False and sd._SM["state"] is None  # no probe material (CPU in-process): the copy-engine runs, probe retried
