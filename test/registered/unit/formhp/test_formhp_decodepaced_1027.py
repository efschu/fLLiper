# SPDX-License-Identifier: Apache-2.0
"""formhp-decodepaced-1027: beside running decode rounds an urgent swap job stages PACED (no lanes); idle it stays unpaced.

formb123 A (78efa2e5b, bs6 kurz): 378 of 393 jobs urgent (ladder=64 on every job), scheduler GIL wait 11.1 ms, swap threads
26.5 ms CPU per round, 56.7 ms/round; Bestwert 5e3fb 5/168 urgent, 4.2 / 12 ms, 48.2 ms/round. CPU only.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import threading
import time
import types

import pytest

from flliper.srt.layers.moe import formhp_swap_cascade as sc
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_SWAP_DECODE_PACED", raising=False)


def _driver():
    d = sc.CascadeSwapDriver.__new__(sc.CascadeSwapDriver)
    d._tick_ev = threading.Event()
    d.pace_waits = 0
    d.settings = types.SimpleNamespace(lfu=False, stage_budget_ms=1.0, background=True, stage_idle_s=0.01)
    return d


def test_urgent_stages_paced_while_decode_rounds_run():
    d = _driver()
    d._last_round_t = time.monotonic()
    assert d._decode_live() and not d._staging_urgent(True)
    assert not d._staging_urgent(False)


def test_urgent_stays_unpaced_without_decode_and_with_the_switch_off(monkeypatch):
    d = _driver()
    d._last_round_t = time.monotonic() - 5.0
    assert not d._decode_live() and d._staging_urgent(True)
    d2 = _driver()
    assert d2._staging_urgent(True)  # no round seen yet
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_DECODE_PACED", "0")
    d3 = _driver()
    d3._last_round_t = time.monotonic()
    assert d3._staging_urgent(True)


def test_paced_loop_waits_for_the_round_boundary_beside_decode(monkeypatch):
    from flliper.srt import formhp_round_gate as rg

    monkeypatch.setattr(rg, "wait_outside", lambda: 0.0)
    d = _driver()
    d._last_round_t = time.monotonic()
    work = []

    def fn(it):
        work.append(it)
        time.sleep(0.003)  # > the 1 ms budget: every unit after the first waits for a boundary

    d._paced([1, 2, 3], fn, urgent=True)
    assert work == [1, 2, 3] and d.pace_waits >= 2
    d2 = _driver()
    d2._last_round_t = time.monotonic() - 5.0
    d2._paced([1, 2, 3], lambda it: time.sleep(0.003), urgent=True)
    assert d2.pace_waits == 0


def test_lanes_off_beside_decode(monkeypatch):
    monkeypatch.setattr(sc, "_FORCE_LANES", True)
    d = _driver()
    d.device = None
    job = types.SimpleNamespace(urgent=True, unbounded=False, path={})
    d._last_round_t = time.monotonic() - 5.0
    assert d._lanes_on(job)
    d._last_round_t = time.monotonic()
    # formhp-decodelanes-1028: beside the decode the lanes stay serial with Python units (formb171) and run in parallel
    # only with GIL-free units (lane_units_native); the decodepaced form (serial always) is FLLIPER_FORMHP_SWAP_DECODE_LANES=0
    assert not d._lanes_on(job)
    d.lane_units_native = True
    assert d._lanes_on(job)
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_DECODE_LANES", "0")
    assert not d._lanes_on(job)


def test_default_on():
    from flliper.srt.environ import envs

    assert envs.FLLIPER_FORMHP_SWAP_DECODE_PACED.get()
