# SPDX-License-Identifier: Apache-2.0
"""FORMHP-ZC-BESIDE (flliper.srt.formhp_graph_window, layers/moe/formhp_zc.arm_beside): the host card's kernels for experts in host RAM run on the shared expert's stream and add into its update.

The window is the real one over the simulated kernels of the exchange (test_v100_tail_shared_1224's rig); the share itself is a stand-in that adds what it is asked for, so that a share that is lost,
added twice or added at the wrong place shows in the sum and in the order of the round."""
from __future__ import annotations

import inspect
import logging
import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest
import torch

import test_v100_tail_shared_1224 as TS
from flliper.srt import formhp_model_switches as MS
from flliper.srt import formhp_pf2b_switches as SW
from flliper.srt.layers.formhp_tolerance import tol_pair
from flliper.srt.layers.moe import formhp_zc as Z
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=40, suite="base-a-test-cpu")

sim, _env, graph, world = TS.sim, TS._env, TS.graph, TS.world
ENV = "FLLIPER_FORMHP_ZC_BESIDE"
ALONE = ["side waits for round", "shared", "experts", "nothing", "round waits for side", "kept for the round", "tail adds"]


class Share:
    """The host card's share (formhp_zc.ZcHost): every lookup it is given adds one row of ``value`` to that row's sum."""

    enabled, cpu_ok, split_captured = True, True, False

    def __init__(self, log, beside, value):
        self.log, self.beside, self.value, self.given = log, beside, value, []

    def split(self, layer, slots):
        return slots, torch.zeros_like(slots)

    def compute(self, layer, h, slots, w):
        self.log.append("ram computes")
        self.given.append((layer, tuple(slots.shape), tuple(w.shape)))

    def _share(self, like):
        return torch.full_like(like, self.value)

    def add(self, layer, h, slots, w, total):
        assert total.dtype == torch.float32
        self.log.append("ram adds behind")
        total += self._share(total)

    def add_bf16(self, layer, h, slots, w, update):
        assert update.dtype == torch.bfloat16
        self.log.append("ram adds beside")
        update += self._share(update)


def _round(w, beside, no, shared, value=0.25):
    w.log.clear()
    w.g.window.zc = Share(w.log, beside, value)
    # (the round's own update is handed over: a share that goes into it must not reach the caller's)
    out = TS._run(w, no, None if shared is None else shared.clone())
    return out, list(w.log)


@pytest.fixture
def rig(graph):
    w = graph()
    layers = w.rig.shape[2]
    return w, layers, torch.randn(layers, w.rig.rows, 16, generator=torch.Generator().manual_seed(4)).to(torch.bfloat16)


def test_the_share_runs_beside_the_cards_own_experts_and_is_in_the_sum(rig):
    w, layers, shared = rig
    none, log0 = _round(w, False, 1, shared, value=0.0)
    behind, log1 = _round(w, False, 2, shared)
    beside, log2 = _round(w, True, 3, shared)
    turn = lambda *more: (ALONE[:4] + ["ram computes", "ram adds behind"] + ALONE[4:]) if not more else (ALONE[:2] + ["ram computes", "ram adds beside"] + ALONE[2:])  # noqa: E731
    assert log0 == log1 == turn() * layers + ["round ends"]
    assert log2 == turn(1) * layers + ["round ends"], "in front of the card's own experts, on the other stream, joined at the tail"
    assert tol_pair(behind, beside)[0] and not tol_pair(behind, none)[0], "the same share, there once"
    assert [g[0] for g in w.g.window.zc.given] == list(range(layers)) and all(g[1] == g[2] for g in w.g.window.zc.given)


@pytest.mark.parametrize("case", ["no update", "another precision", "not in one piece"])
def test_what_it_cannot_go_into_leaves_it_behind_them(rig, case):
    w, layers, shared = rig
    given = {"no update": None, "another precision": shared.float(), "not in one piece": torch.stack([s.t().contiguous() for s in shared]).transpose(1, 2)}[case]
    got, log = _round(w, True, 1, given)
    want, _ = _round(w, False, 2, given)
    assert log.count("ram adds behind") == log.count("ram computes") == layers and "ram adds beside" not in log
    assert tol_pair(got, want)[0]


def test_without_a_second_stream_it_stays_behind_them(graph):
    w = graph(beside=False)
    layers = w.rig.shape[2]
    _got, log = _round(w, True, 1, torch.zeros(layers, w.rig.rows, 16, dtype=torch.bfloat16))
    assert log.count("ram adds behind") == layers and "ram adds beside" not in log


def test_it_is_armed_by_the_folds_own_test_before_the_rounds_are_recorded(monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    asked = []

    def host(ok):
        return types.SimpleNamespace(beside=False, fold_selftest=lambda: (asked.append(1), (ok, "4 cases" if ok else "2 bf16 words differ"))[1])

    monkeypatch.setenv(ENV, "1")
    good, bad = host(True), host(False)
    assert Z.arm_beside(good) and good.beside and not Z.arm_beside(bad) and not bad.beside
    said = [r for r in caplog.records if "FORMHP-ZC-BESIDE" in r.getMessage()]
    assert [(" ON" in r.getMessage(), r.levelno) for r in said] == [(True, logging.INFO), (False, logging.WARNING)] and "2 bf16 words differ" in said[1].getMessage()
    monkeypatch.setenv(ENV, "0")
    off = host(True)
    assert not Z.arm_beside(off) and not off.beside and len(asked) == 2
    build = inspect.getsource(Z.attach_host_zc)
    assert build.index("selftest(zc)") < build.index("arm_beside(zc)") < build.index("install(zc)")
    assert Z.ZcHost.beside is False and Z.ZcHost.add_bf16 is Z.PeerZc.add_bf16


def test_the_plans_prices_do_not_take_the_missing_time_for_a_free_share():
    """Behind the card's own experts the share is part of the clock's host_tier and has a time of its own; beside them it is neither."""
    clock = {"host_tier": 48 * 100_000.0, "hsplit": {"zc": 48 * 10_000.0}}

    def seen(beside):
        zc = types.SimpleNamespace(beside=beside, stage=True, stage_last={"k_mean": 2.0, "s_mean": 0.0}, stage_meas={"gpu_e_us": 116.0}, last_rows=8, share=None, stats={}, last_counts=[{Z.OWNER_HOST: 2}],
                                   model=types.SimpleNamespace(alpha=1.0, base_ms={Z.OWNER_HOST: 0.0}, finish_ms=lambda mean: {Z.OWNER_HOST: 0.03}))
        zc._assist_ms, zc._peer_compute_ms = lambda st: Z.ZcHost._assist_ms(zc, st), lambda: {}
        Z.ZcHost.stage_observe(zc, clock, 48)
        Z.ZcHost.observe_clock(zc, {"host_tier": clock["host_tier"]}, 48)
        return zc.stage_meas["gpu_e_us"], zc.base_by_rows[8][Z.OWNER_HOST]

    assert seen(False) == (pytest.approx(5.0), pytest.approx(0.07)), "10 us a layer for two experts; 100 us of the card less the 30 the plan had given it"
    assert seen(True) == (116.0, pytest.approx(0.1))


def test_the_switch_is_read_at_the_start_only_and_off_where_nobody_has_measured_it():
    assert ENV not in SW.NAMES and all(d.get(ENV, "0") == "0" for d in MS.DEFAULTS.values())
