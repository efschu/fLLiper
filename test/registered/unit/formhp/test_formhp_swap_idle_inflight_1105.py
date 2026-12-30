# SPDX-License-Identifier: Apache-2.0
"""formhp-swapidle-inflight-1105 (FORMHP-SWAP-IDLE-INFLIGHT, order A2 item 2): the swap cascade's idle advance (predrain + torch.cuda
.synchronize + _advance) never runs while a forward is in flight -- 230cq: 3 of 69 slow-sched stacks were idle_tick -> synchronize during
decode traffic with a momentarily empty running batch. CPU only.

Pinned:
  * a forward in flight (last batch / overlap result queue / chunked prefill) with an empty running batch: idle_tick sees running=True,
    0 device syncs on the scheduler thread;
  * nothing in flight: the advance runs exactly as before (the same call, the same arguments);
  * switch FLLIPER_FORMHP_SWAP_IDLE_INFLIGHT=0: the old form (the advance + its sync behind the in-flight forward);
  * mutant "in-flight test gone" -> red (the sync is counted); ON line once ("Zeile fehlt" -> red), FEATURE-EFFECT swap-idle-inflight.
"""

from __future__ import annotations

import logging
import os
import types
from collections import deque

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import feature_effect as fe  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as sc  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=8, suite="base-a-test-cpu")


class _Batch:
    def __init__(self, n):
        self.reqs = [object()] * n

    def is_empty(self):
        return not self.reqs


class _Drv:
    """The driver's idle_tick contract: running -> nothing; idle -> the advance with its device sync (counted)."""

    def __init__(self):
        self.calls, self.syncs = [], 0

    def idle_tick(self, running=False):
        self.calls.append(bool(running))
        if running:
            return False
        self.syncs += 1          # predrain(blocking) + torch.cuda.synchronize(dev) + _advance()
        return True


def _sched(running=0, last=0, rq=0, chunked=None):
    return types.SimpleNamespace(running_batch=_Batch(running), last_batch=_Batch(last) if last is not None else None,
                                 result_queue=deque([object()] * rq), enable_overlap=True, chunked_req=chunked, idle_sleeper=None)


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_SWAP_IDLE_INFLIGHT", raising=False)
    sc._IDLE_INFLIGHT.update(said=False, skipped=0)
    fe.reset_for_tests()
    d = _Drv()
    monkeypatch.setattr(sc, "_INSTALLED", d)
    yield d
    fe.reset_for_tests()


@pytest.mark.parametrize("kw", [dict(last=1), dict(rq=1), dict(last=0, chunked=object())])
def test_forward_in_flight_counts_as_running_no_sync(_reset, kw):
    d = _reset
    assert sc.scheduler_idle_tick(_sched(**kw)) is False
    assert d.calls == [True] and d.syncs == 0 and sc._IDLE_INFLIGHT["skipped"] == 1


def test_nothing_in_flight_advances_as_before(_reset):
    d = _reset
    s = _sched(last=None)
    assert sc.scheduler_idle_tick(s) is True
    assert d.calls == [False] and d.syncs == 1 and sc._IDLE_INFLIGHT["skipped"] == 0


def test_running_batch_is_unchanged(_reset):
    d = _reset
    sc.scheduler_idle_tick(_sched(running=2, last=2))
    assert d.calls == [True] and d.syncs == 0 and sc._IDLE_INFLIGHT["skipped"] == 0   # the old early return, not the new gate


def test_switch_off_is_the_old_form(_reset, monkeypatch):
    d = _reset
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_IDLE_INFLIGHT", "0")
    sc.scheduler_idle_tick(_sched(last=1))
    assert d.calls == [False] and d.syncs == 1


def test_mutant_in_flight_test_gone_is_red(_reset, monkeypatch):
    d = _reset
    monkeypatch.setattr(sc, "_forward_in_flight", lambda sched: False)
    sc.scheduler_idle_tick(_sched(last=1))
    assert d.syncs == 1            # what the gate prevents: a sync behind the in-flight forward


def test_on_line_once_and_fe(_reset, monkeypatch, caplog):
    t = {"now": 0.0}
    monkeypatch.setattr(fe, "_clock", lambda: t["now"])
    monkeypatch.setenv("FLLIPER_FEATURE_EFFECT_WINDOW_S", "1")
    with caplog.at_level(logging.INFO):
        for _ in range(5):
            sc.scheduler_idle_tick(_sched(rq=1))
    assert sum(1 for r in caplog.records if r.getMessage().startswith("FORMHP-SWAP-IDLE-INFLIGHT ON")) == 1
    t["now"] = 5.0
    lines = [ln for ln in fe.tick() if "name=swap-idle-inflight" in ln]
    assert lines and "metric=idle_tick_ms" in lines[0] and "verdict=OK" in lines[0], lines


def test_mutant_line_missing_is_red(_reset, monkeypatch, caplog):
    sc._IDLE_INFLIGHT["said"] = True     # mutant: the ON line suppressed
    with caplog.at_level(logging.INFO):
        sc.scheduler_idle_tick(_sched(rq=1))
    assert not any(r.getMessage().startswith("FORMHP-SWAP-IDLE-INFLIGHT ON") for r in caplog.records)
