# SPDX-License-Identifier: Apache-2.0
"""formhp-roomwindow-1027: a prefill chunk ROOM opens no repair window; a KV STAGE grow still does.

formb120 (3009835724, 1027_203347): 96 repair windows, 83 of them after a FORMHP-KVELASTIC change -- 47 "grow" (nearly all chunk
rooms, kv_tokens 458752->458752, slots_per_layer 92->61, demoted up to 1415) and 36 "drop" (the cascade job dropped for one);
869 of 992 jobs ran urgent = unpaced on 3 threads beside the decode: swap threads 76 ms CPU per bs6 round, scheduler GIL wait
26-37 ms, bs6 82 ms/round (Bestwert 5e3fb: 5 of 168 jobs urgent, swap 12 ms, GIL wait 4 ms, 48.2 ms/round). The room's victims
come back by the FILL at the hand-back (152 fills, 43302 experts, up to 12 GB/s). Pinned (CPU only):
  * a room grow calls no on_grow (counted), a stage grow does; FLLIPER_FORMHP_SWAP_ROOM_NO_WINDOW=0 restores the old call;
  * a job dropped for a KV change opens no window by itself (switch off: it does, as before).
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import threading
import types

import pytest

from flliper.srt import formhp_kv_elastic as ke
from flliper.srt.layers.moe import formhp_swap_cascade as sc
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_SWAP_ROOM_NO_WINDOW", raising=False)
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_URGENT_S", "8")
    monkeypatch.setattr(ke, "room_hold_s", lambda: 0.0)


def _world_told():
    import test_formhp_kv_elastic_1026 as kt

    w = kt._world()
    told = []
    w.ex.on_grow = told.append
    return w, told


def test_room_grow_opens_no_window_stage_grow_does():
    w, told = _world_told()
    w.ex.set_transient(600)  # a chunk room: k 6 -> 3, KV stage unchanged
    assert w.ex.k == 3 and told == [] and w.ex.room_no_window == 1
    w2, told2 = _world_told()
    ch = w2.ex.grow(7000)  # a KV stage grow
    assert ch.demoted > 0 and told2 == [f"grow demoted={ch.demoted}"]


def test_room_grow_switch_off_calls_on_grow(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_ROOM_NO_WINDOW", "0")
    w, told = _world_told()
    w.ex.set_transient(600)
    assert len(told) == 1 and told[0].startswith("grow demoted=") and not getattr(w.ex, "room_no_window", 0)


def _driver_stub():
    d = sc.CascadeSwapDriver.__new__(sc.CascadeSwapDriver)
    d.state, d.disabled, d.skips = d.IDLE, None, {}
    d._done, d._tick_ev = threading.Event(), threading.Event()
    d._urgent_until = 0.0
    d.urgent_jobs = 0
    d.state, d.job = d.STAGING_DOWN, types.SimpleNamespace(id=51, programs=[1, 2])
    d._done.set()
    d._bg_error = None
    return d


def test_dropped_job_opens_no_window_by_itself(monkeypatch):
    d = _driver_stub()
    assert d.yield_to_kv() is None and d.state == d.IDLE
    assert not d.urgent_now() and d.skips["drop_no_window"] == 1 and "kv_urgent" not in d.skips
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_ROOM_NO_WINDOW", "0")
    d2 = _driver_stub()
    assert d2.yield_to_kv() is None and d2.urgent_now() and d2.skips["kv_urgent"] == 1


def test_default_on():
    from flliper.srt.environ import envs

    assert envs.FLLIPER_FORMHP_SWAP_ROOM_NO_WINDOW.get()
