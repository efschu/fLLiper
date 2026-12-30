# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1222: the MEASURING switch ``FLLIPER_FORMHP_BUFSWAP_XCHG_HOLD`` -- one arm of "a long answer with the expert exchange running against held, in the
same boot". On the integration rig (the real executor, the real cascade driver, the real KV world):

* default (unset): the exchange runs -- the heat order is reached as before;
* held in mid-flight: what is in flight lands and switches, nothing new is launched between the cards, the placement stands still; released: the heat order is reached;
* held, an expert on the CPU tier still takes a free home (the arm must not decode on the CPU: the comparison is about the exchange, not about cold experts);
* mutant: without the check at the scan the held arm keeps exchanging.
"""
from __future__ import annotations

import importlib.util
import logging
import os
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("FLLIPER_FORMHP_BUFSWAP_PEER_THREAD", "0")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from flliper.srt import formhp_pf2b_switches as SW  # noqa: E402
from flliper.srt.layers.moe import formhp_bufswap_exec as BX  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

ENV = "FLLIPER_FORMHP_BUFSWAP_XCHG_HOLD"


def _sibling(name):
    spec = importlib.util.spec_from_file_location("hold_" + name, Path(__file__).with_name(name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


RG = _sibling("test_formhp_bufswap_integration_1120")
H, C = RG.H, RG.C
_reset = RG._reset


def _want(rig):
    return {k for k, t in RG._by_heat_target(rig).items() if t == H}


def _place(rig):
    return np.asarray(rig.w.mirror.tier_of).copy(), np.asarray(rig.w.mirror.slot_of).copy()


def test_unset_the_exchange_runs(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    rig = RG.Rig(monkeypatch, plan_thread=False, xchg=True)
    rig.settle()
    rig.heat[:, 7] = 20.0
    rig.settle()
    assert RG._on_host(rig) == _want(rig) and not BX.STATS.get("xchg_measure_held", 0)
    rig.finish()


def _held_run(monkeypatch, caplog):
    monkeypatch.delenv(ENV, raising=False)
    rig = RG.Rig(monkeypatch, plan_thread=False, xchg=True)
    rig.settle()
    rig.heat[:, 7] = 20.0
    for _ in range(12):                                  # until an exchange is in flight
        rig.boundary()
        if rig.bx.flights:
            break
    assert rig.bx.flights, "the heat shift launched nothing"
    open_ = sum(len(f.moves) for f in rig.bx.flights)
    n0, f0 = BX.STATS.get("xchg_launched", 0), rig.flips
    with caplog.at_level(logging.INFO):
        monkeypatch.setenv(ENV, "1")
        rig.heat[:, 8] = 15.0                            # a second shift: under the hold it moves nobody
        rig.run(20)
    return rig, open_, n0, f0


def test_held_in_mid_flight_the_open_groups_land_and_nothing_new_goes_out(monkeypatch, caplog):
    rig, open_, n0, f0 = _held_run(monkeypatch, caplog)
    assert open_ > 0 and rig.flips > f0 and not rig.bx.flights and rig.d.job is None     # what was in flight switched
    assert BX.STATS.get("xchg_launched", 0) == n0 and BX.STATS["xchg_measure_held"] > 0  # nothing new
    before = _place(rig)
    rig.run(10)
    assert all(np.array_equal(a, b) for a, b in zip(before, _place(rig)))                # the placement stands still
    assert sum("XCHG-HOLD ON" in r.message for r in caplog.records) == 1                 # each edge named once
    with caplog.at_level(logging.INFO):
        monkeypatch.delenv(ENV)
        rig.settle()
    assert RG._on_host(rig) == _want(rig)                                                # released: the heat order, the second shift included
    assert sum("XCHG-HOLD OFF" in r.message for r in caplog.records) == 1
    rig.finish()


def test_mutant_without_the_check_the_held_arm_keeps_exchanging(monkeypatch, caplog):
    monkeypatch.setattr(BX.BufSwapHost, "_xchg_measure_hold", lambda self: False)
    rig, _open, n0, _f0 = _held_run(monkeypatch, caplog)
    assert BX.STATS.get("xchg_launched", 0) > n0


def test_held_an_expert_on_the_cpu_still_takes_its_free_home(monkeypatch):
    monkeypatch.setenv(ENV, "1")
    rig = RG.Rig(monkeypatch, plan_thread=False, xchg=True)
    T = np.asarray(rig.w.mirror.tier_of)
    assert (T == C).any()                                # the rig starts with experts on the CPU tier and free homes on the cards
    rig.settle()
    assert not (np.asarray(rig.w.mirror.tier_of) == C).any() and not BX.STATS.get("xchg_launched", 0)
    rig.finish()


def test_the_switch_file_carries_it():
    assert ENV in SW.NAMES
