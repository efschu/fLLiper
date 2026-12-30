# SPDX-License-Identifier: Apache-2.0
"""The ways a prompt's pass and a decode round take on a card, run on the card for tests (``formhp_card_sim``): who writes a table, a buffer or a page while another stream may still read it is named
by the order rules alone, whatever the timing. Each case runs the code of the server; what a recorded graph reads inside itself is stated by the test, layer by layer."""

from __future__ import annotations

import os
import threading
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest
import torch

import formhp_card_sim as cs
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")


# -- 1. the owner table of the zero-copy share and the round that still reads it ---------------------------------------------------------------------------------------
def _zc(ready=(True, True), layers=3, rows=16):
    """The real host object of the zero-copy share on the card, its shared board published, a plan's inputs."""
    import test_formhp_zc3_1027 as w
    from flliper.srt.layers.moe import formhp_zc as Z

    real = Z.ZcHost
    made = {}

    def on_card(arenas, **k):
        k["device"] = "cuda:0"
        made["zc"] = real(arenas, **k)
        return made["zc"]

    Z.ZcHost = on_card
    try:
        arenas, sh, zc, tier, cpu_row, heat = w._world(L=layers, R=rows, ready=ready)
    finally:
        Z.ZcHost = real
    seats = torch.zeros(1, device="cuda")                                # FORMHP-RAM-SEATS: the word the put reads in every layer, written ahead of the owner table
    return SimpleNamespace(zc=zc, sh=sh, tier=tier, cpu_row=cpu_row, heat=heat, door=w.BS6_DOOR, seats=seats)


def _recorded_round(zc, fwd, inputs, early=True, seats=None):
    """A recorded decode round as the driver sees it: the inputs are read, the read-done event is recorded in front of the replay, then each layer's split kernel reads its row of the tables."""
    with torch.cuda.stream(fwd):
        seen = inputs + 0
        ev = torch.cuda.Event()
        ev.record()
        for l in range(zc.L):
            seen = seen + (0 if seats is None else seats.sum())
            for t in (zc.owner, zc.zc_ok, zc.stage_par, zc.tab_gu, zc.tab_dn, zc.tab_sg):
                seen = seen + t[l].sum().float()
    return SimpleNamespace(war_fastpath_read_done_event=ev if early else None)


def _tick(monkeypatch, w, fwd):
    """The scheduler's tick with a plan due, over the test's heat and map."""
    from flliper.srt.layers.moe import formhp_swap_cascade as sc
    from flliper.srt.layers.moe import formhp_zc as Z

    monkeypatch.setattr(sc, "_INSTALLED", SimpleNamespace(executor=SimpleNamespace(heat=w.heat, tables=SimpleNamespace(tier_of=w.tier, cpu_row=w.cpu_row))), raising=False)
    monkeypatch.setattr(Z, "_INSTALLED", w.zc)
    monkeypatch.setattr(w.zc, "replan_due", lambda: True)
    w.zc.last_rows, w.zc.door_measure_fn = 48, lambda: w.door
    before = w.zc.stats["plans"]
    Z.scheduler_tick(SimpleNamespace(forward_stream=fwd))
    assert w.zc.stats["plans"] == before + 1                             # the tick made its plan


@pytest.mark.parametrize("who", ["the tick", "a plan by itself"])
@pytest.mark.parametrize("early", [True, False], ids=["the inputs are read", "the round is through"])
def test_a_plan_beside_a_recorded_round(monkeypatch, early, who):
    """What stands in front of the scheduler's stream is the round's read-done event, set in front of its replay. The tick that makes a plan waits for the round itself (FORMHP-ZC); a plan by itself is what it was:
    the layers the round had left met the new tables."""
    from flliper.srt.layers.moe import formhp_graph_ops as go
    from flliper.srt.managers.scheduler import Scheduler

    with cs.card(monkeypatch) as c:
        sched, fwd = torch.cuda.Stream(name="the scheduler's stream"), torch.cuda.Stream(name="the forward stream")
        with torch.cuda.stream(sched):
            w = _zc()
            monkeypatch.setattr(go, "ask_ram_seats", lambda seats, lib=None, stream=None: w.seats.fill_(float(seats)))
            w.zc.plan(w.heat, w.tier, w.cpu_row, tier_cpu=3, rows=48, door=w.door)
            inputs = torch.zeros(4, device="cuda")
            fwd.wait_stream(sched)
            runner = _recorded_round(w.zc, fwd, inputs, early, w.seats)
            Scheduler._apply_war_barrier(SimpleNamespace(_war_barrier_enabled=True, model_worker=SimpleNamespace(war_fastpath_runner=runner), schedule_stream=sched, forward_stream=fwd))
            w.heat[:, -16:] = w.heat[:, -16:][:, ::-1].copy()
            if who == "the tick":
                _tick(monkeypatch, w, fwd)
            else:
                w.zc.plan(w.heat, w.tier, w.cpu_row, tier_cpu=3, rows=48, door=w.door)
        assert bool(c.races) == (early and who == "a plan by itself"), c.races


# -- 2. a row of host RAM an expert has left, and the thread that puts another expert's bytes into it ------------------------------------------------------------------
class _Store:
    """The form store's side of a copy job: an expert's bytes go into the row by the host's own hands."""

    def __init__(self):
        self.calls = []

    def fill(self, row, l, e):
        self.calls.append((int(l), int(e)))
        row.bytes.fill_(float(e))
        row.v = float(e)
        return 1.0, 1.0, 1.0

    def flush(self):
        pass


def _rows_world(c):
    """The K/V machine's world with three rows of host RAM a layer, all three some CPU expert's home (no free row), each page-locked and watched."""
    import test_formhp_roomcopy_1030 as w

    src = _Store()
    r = w._world(band=600, background=False, source=src)
    for l in range(r.L):
        r.store.cpu[l] = r.store.cpu[l][:3]
        for row in r.store.cpu[l]:
            row.bytes = c.pin(torch.full((4,), float(row.v)))
    return w, r, src


@pytest.fixture
def _rows_env(monkeypatch):
    from flliper.srt import formhp_kv_elastic as ke
    from flliper.srt import formhp_room_copy as rcm

    ke.set_boot_tokens(None), ke.install(None), rcm.reset_rate()
    monkeypatch.setenv("FLLIPER_FORMHP_ROOM_RAM_COPY", "1")
    monkeypatch.setenv(rcm.LANES_ENV, "1")
    yield
    ke.set_boot_tokens(None), ke.install(None), rcm.reset_rate()


@pytest.mark.parametrize("stream", [True, False], ids=["the job knows the forward stream", "nobody names it"])
@pytest.mark.parametrize("loop", ["the loop's order", "no result taken in between"])
def test_a_row_an_expert_left_is_written_only_when_nobody_reads_it(monkeypatch, _rows_env, loop, stream):
    """Pass N computes expert 9 out of row 0 on the card. Expert 9 moves to a partner card at the start of pass N + 1; the copy thread puts the next expert into the row it left. The loop has taken the
    result of pass N before it comes to the copy thread again. The copy thread does not rely on it: it waits for what was on the card when its job started."""
    with cs.card(monkeypatch) as c:
        fwd = torch.cuda.Stream(name="the forward stream")
        w, r, src = _rows_world(c)
        r.rc.ex.forward_stream = fwd if stream else None
        assert r.rc.pump() == "short" and not src.calls                  # every row is somebody's home
        with torch.cuda.stream(fwd):                                     # pass N: the card reads the row when it gets there
            seen = torch.zeros(4, device="cuda")
            seen.copy_(r.store.cpu[0][0].bytes, non_blocking=True)
            result = torch.cuda.Event()
            result.record()
        w._move(r, 0, 9, w.P1, slot=7)                                   # the switch at the start of pass N + 1
        r.n_commits[0] += 1
        if loop == "the loop's order":
            result.synchronize()                                         # the result of pass N
        r.t["now"] += w.rcm.SCAN_S + 0.1
        assert r.rc.pump() == "started" and src.calls and src.calls[0][0] == 0   # ... into the row expert 9 left
        assert seen.tolist() == [9.0] * 4
        assert bool(c.races) == (loop != "the loop's order" and not stream), c.races


@pytest.mark.parametrize("stop", [False, True], ids=["it waits", "a stop ends the wait"])
def test_a_copy_job_waits_for_the_pass_on_the_card_and_never_past_a_stop(stop):
    """The wait itself: nothing is written while the pass runs; somebody who is about to edit the map does not sit it out; and the time waited is not the copies' time."""
    from flliper.srt import formhp_kv_elastic as ke

    left = [5]
    job = {"stop": threading.Event(), "readers": SimpleNamespace(query=lambda: left.__setitem__(0, left[0] - 1) or left[0] < 0), "t0": 0.0}
    if stop:
        job["stop"].set()
    assert ke.readers_done(job) is not stop
    assert (left[0] >= 0 and job["t0"] == 0.0) if stop else (left[0] < 0 and job["t0"] > 0.0)
    assert ke.readers_done({"stop": threading.Event(), "readers": None}) and ke.row_readers(None) is None
