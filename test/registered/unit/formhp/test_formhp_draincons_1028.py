# SPDX-License-Identifier: Apache-2.0
"""formhp-draincons-1028: the replay path drains the one-round-late snapshot before the launch (abort / err checks) but feeds the
collector and the heat observer only after the launch, beside the GPU window. CPU only.

Basalt (MIT, Basalt, src/core/verify.cpp run_begin 3794-3836) keeps the stretch between a window boundary and its
launch to staging; FORMHP-DSTEP formb156 bs1 priced our ``v_drain`` at 1.11 ms of that stretch (the card idle).
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch

from flliper.srt import formhp_graph_window as gw
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

L, E = 3, 4


class _Cursor:
    def __init__(self, r):
        self.round = r

    def expect(self, *_a, **_k):
        pass

    def advance_round(self):
        self.round += 1


class _Stats:
    def __init__(self):
        self.queue = []
        self._pending = False

    def read(self, force=False):
        return self.queue.pop(0) if self.queue else None

    def snapshot_async(self):
        self._pending = True


class _Col:
    def __init__(self, log):
        self.log = log

    def start_round(self, r):
        self.log.append(("start", r))

    def record_layers(self, cold, overflow_threshold=None):
        self.log.append(("cold", list(cold)))

    def finish_round(self):
        self.log.append(("finish",))


class _Obs:
    def __init__(self, log):
        self.log = log

    def counts_all(self, heat, rnd=None):
        self.log.append(("heat", int(heat.sum())))


class _Rt:
    def __init__(self, log, r=10):
        self._cursor = _Cursor(r)
        self.collector = _Col(log)
        self.observe = _Obs(log)
        self.overflow_threshold = 99
        self.swap_bytes_source = None
        self.hostclock = None
        self.after_layer0 = None
        self.round_start = None
        self.replay_done_event = None


class _State:
    dry = False

    def clear_dry(self):
        pass

    def set_round(self, r):
        pass


def _snap(state_words=None, err=0, heat=1):
    return {"err": err, "cold": [1, 2, 3], "state": state_words or [0] * 8, "heat": torch.full((L, E), heat, dtype=torch.int32)}


def _runtime(log, monkeypatch):
    g = object.__new__(gw.FormhpGraphRuntime)
    g.rt = _Rt(log)
    g.stats = _Stats()
    g.state = _State()
    g.errors = []
    g.clock = None
    g._wl = None
    g._wl_tried = True
    g._door_late_seen = 0
    g.rounds_replayed = 0
    g._drain_pending = None
    for name in ("check_tier_map_unmoved", "check_peers_alive", "_zc_announce", "_release_grant", "_record_replay_done"):
        monkeypatch.setattr(g, name, lambda *a, **k: None)
    monkeypatch.setattr(g, "_round_start", lambda *a, **k: log.append(("tick",)))
    monkeypatch.setattr(gw, "_hc_clock", lambda *a, **k: None)
    return g


def test_consumers_run_after_the_launch_not_before(monkeypatch):
    monkeypatch.setenv(gw.DRAIN_AFTER_ENV, "1")
    log = []
    g = _runtime(log, monkeypatch)
    g.stats.queue.append(_snap(heat=2))
    g.before_replay(8)
    assert log == [("tick",)], f"collector / heat consumed in the serial stretch before the launch: {log}"
    g.after_replay()
    # the round number is the one drained (cursor 10 -> round 9), not the advanced cursor
    assert log == [("tick",), ("start", 9), ("cold", [1, 2, 3]), ("finish",), ("heat", 2 * L * E)]


def test_switch_off_keeps_the_old_order(monkeypatch):
    monkeypatch.setenv(gw.DRAIN_AFTER_ENV, "0")
    log = []
    g = _runtime(log, monkeypatch)
    g.stats.queue.append(_snap(heat=1))
    g.before_replay(8)
    assert log == [("start", 9), ("cold", [1, 2, 3]), ("finish",), ("heat", L * E), ("tick",)]
    g.after_replay()
    assert len(log) == 5


def test_abort_still_raises_before_the_launch(monkeypatch):
    monkeypatch.setenv(gw.DRAIN_AFTER_ENV, "1")
    log = []
    g = _runtime(log, monkeypatch)
    words = [0] * 8
    words[gw.ST_ABORT] = 0x7
    g.stats.queue.append(_snap(state_words=words))
    monkeypatch.setattr(g, "_abort_names_a_dead_peer", lambda abort: None)
    with pytest.raises(gw.FormhpGraphWindowAborted):
        g.before_replay(8)
    assert log == []


def test_a_kept_snapshot_is_never_lost(monkeypatch):
    monkeypatch.setenv(gw.DRAIN_AFTER_ENV, "1")
    log = []
    g = _runtime(log, monkeypatch)
    g.stats.queue.append(_snap(heat=3))
    g.drain(consume=False)
    assert log == []
    g.drain()  # e.g. an eager round's begin: the kept snapshot first, nothing new to read
    assert log == [("start", 9), ("cold", [1, 2, 3]), ("finish",), ("heat", 3 * L * E)]
