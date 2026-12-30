# SPDX-License-Identifier: Apache-2.0
"""formhp-oomcommit-1028: FLLIPER_FORMHP_SWAP_OOM_RECOVER (ffafed9b4) drops a swap job only BEFORE its commit.

Review of 2c6e62fc3 (image formb132): ``_oom_recover`` checked only ``state in (STAGING_DOWN, STAGING_UP)``. The commit
(``_commit`` -> ``_commit_part`` / ``_commit_flip`` -> ``_commit_finish``) runs in STAGING_UP until its first part is out
(COMMITTING) or the job is finished (IDLE) -- the host-slot landings, the CPU-row writes, ``executor.apply_edits`` and
``apply_cells`` (``.to(dev)`` allocations) all come before the COMMIT record. An OOM there was "recovered" by dropping the job:
(A) after apply_edits = the host tables flipped, no COMMIT to the peers -> rank divergence; (B) after the landings, before
apply_edits = host slots hold the new experts, the map routes the old ones -> silent wrong weights.

Pinned: an OOM inside the commit section keeps the named disable (as before ffafed9b4) and says that it came in the commit;
a staging OOM drops as before (also after a commit that returned early, and after a finished one); the per-drop error line is
named once, then counted and summed every 60 s.

CPU only, one file, plain pytest (never -n).
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import dataclasses  # noqa: E402
import logging  # noqa: E402
import threading  # noqa: E402
from types import SimpleNamespace  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST, TIER_PEER1, TIER_PEER2  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as sc  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _oom():
    return torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 118.00 MiB. GPU 0 ... 15.06 MiB is free.")


@pytest.fixture(autouse=True)
def _oomdiv(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_SWAP_OOM_RECOVER", raising=False)
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_COMMIT_EVERY", "1")
    sc._OOM_DIV[0], sc._OOM_OK_JOBS[0] = 1, 0
    yield
    sc._OOM_DIV[0], sc._OOM_OK_JOBS[0] = 1, 0


class _Rec:
    def __init__(self):
        self.calls = []
        self.fail = None  # the call that raises the OOM


@pytest.fixture
def fake_cuda(monkeypatch):
    rec = _Rec()

    class _Stream:
        def synchronize(self):
            rec.calls.append("stream.synchronize")

    class _Event:
        def record(self):
            rec.calls.append("event.record")

        def synchronize(self):
            rec.calls.append("event.synchronize")

        def query(self):
            return True

    def _apply_cells(m, cells, non_blocking=False):
        rec.calls.append("apply_cells")
        if rec.fail == "apply_cells":
            raise _oom()

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a, **k: _Stream())
    monkeypatch.setattr(torch.cuda, "Event", _Event)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(sc, "apply_cells", _apply_cells)
    monkeypatch.setattr(sc, "cells_of_programs", lambda progs: np.zeros((len(progs), 5), np.int32))
    monkeypatch.setattr(sc, "tier_map_digest", lambda m, prefer_host=False: b"\0" * 8)
    return rec


def _base(rec, *, acked=True):
    d = object.__new__(sc.CascadeSwapDriver)
    state = {"acked": acked}

    def _send(cells, dig, kind=None, job=None):
        rec.calls.append(f"send:{kind}")

    d.control = SimpleNamespace(acked=lambda: state["acked"], send=_send)
    d._acked = state
    d.settings = dataclasses.replace(sc.CascadeSettings(background=False, summary_every_s=0.0, tune_every_s=0.0))
    d.live_map = SimpleNamespace(tier_of=SimpleNamespace(device=SimpleNamespace(type="cuda")))

    def _apply_edits(progs):
        rec.calls.append("executor.apply_edits")
        if rec.fail == "apply_edits":
            raise _oom()

    d.executor = SimpleNamespace(apply_edits=_apply_edits, tuner=None)
    d.state = d.STAGING_UP
    d.disabled = None
    d.skips = {"bg_busy": 0, "publish_busy": 0}
    d._done = threading.Event()
    d._done.set()
    d._up_done = threading.Event()
    d._up_done.set()
    d._tick_ev = threading.Event()
    d._bg_error = d._up_error = None
    d._cancel = False
    d._prerow = None
    d._replay_tick = False
    d._commit_pending = []
    d.commit_ev_stats = {"ev1": 0, "sync1": 0, "ev2": 0, "sync2": 0, "fences": 0, "fence_ms": 0.0}
    d.host = SimpleNamespace(replay_done_event=None, next_layer=0)
    d._idle = False
    d._flush = False
    d.hold = None
    d.holder = None
    return d


def _parts_driver(rec, *, parts=1, acked=True):
    d = _base(rec, acked=acked)
    d.seat_of_tier = {TIER_PEER1: 0, TIER_PEER2: 1}
    d.commit_lane_items = lambda: 1
    d._land_rate = 0.0
    d._part_fixed_s = 0.0

    def _write(dst, l, a, st):
        rec.calls.append(f"store.write:{l}:{a}")
        if rec.fail == "store.write":
            raise _oom()

    d.store = SimpleNamespace(write=_write)
    d._commit_finish = lambda job: rec.calls.append("finish")
    progs = [SimpleNamespace(layer=l) for l in range(parts)]
    job = sc._Job(7, progs, {}, 0, 0)
    job.commit_parts = [([l], [(l, 5, TIER_CPU, 3, TIER_HOST, 10 + l)]) for l in range(parts)]
    job.staged = [(TIER_HOST, l, 10 + l, ({"w13": torch.zeros(4)}, (1.0, 1.0))) for l in range(parts)]
    d.job = job
    return d, job


def _flip_driver(rec, *, acked=True):
    d = _base(rec, acked=acked)
    d.store = SimpleNamespace(cpu={}, door_register=None)
    d.flip_totals = {"jobs": 0, "ring_jobs": 0, "moves": 0, "zero_copy": 0, "flip_ms_max": 0.0}
    d._commit_finish = lambda job: rec.calls.append("finish")
    job = sc._Job(9, [SimpleNamespace(layer=0)], {}, 0, 0)
    job.flip = True
    job.land_sent = True
    d.job = job
    return d, job


def _tick(d):
    """What ``tick`` / ``tick_idle`` do around the state machine."""
    try:
        d._advance()
    except BaseException as exc:  # noqa: BLE001
        d._disable(exc)


def _tick_torn(d):
    """formhp-flipguard-1103b/c: an OOM after the first in-place write (a landing, the host table flip) and before the COMMIT record
    is a TORN commit -- _disable keeps its named disable AND raises FormhpCommitTorn past itself (the process stops by name; the
    OOM-RESERVE step of the next boot handles the memory). Was: the disable alone, the host ahead of the peers."""
    from flliper.srt.layers.moe import formhp_control as _ctl

    with pytest.raises(_ctl.FormhpCommitTorn):
        _tick(d)


# ---------------------------------------------------------------------------------------------------------------------------
# (A)/(B) an OOM inside the commit keeps the named disable
# ---------------------------------------------------------------------------------------------------------------------------
def _assert_disabled_in_commit(d, caplog):
    assert d.disabled is not None and "OutOfMemoryError" in d.disabled
    assert d.state == d.IDLE and d.job is None
    assert "oom_drop" not in d.skips and sc._OOM_DIV[0] == 1  # NOT recovered: no drop, no back-off
    assert "FORMHP-SWAP DISABLED" in caplog.text and "inside the COMMIT" in caplog.text
    assert "dropped in staging_up" not in caplog.text
    assert not getattr(d, "_in_commit", False)


def test_repro_A_oom_in_apply_cells_after_apply_edits_disables_instead_of_dropping(fake_cuda, caplog):
    """(A): the host tables are flipped (apply_edits ran), the COMMIT record never went out -- a drop diverges the ranks."""
    rec = fake_cuda
    rec.fail = "apply_cells"
    d, _job = _parts_driver(rec)
    with caplog.at_level(logging.INFO, logger=sc.logger.name):
        _tick_torn(d)
    assert "executor.apply_edits" in rec.calls and not any(c.startswith("send:") for c in rec.calls)
    _assert_disabled_in_commit(d, caplog)
    assert "COMMIT-TORN" in caplog.text


def test_repro_B_oom_after_a_host_slot_landing_before_apply_edits_disables(fake_cuda, caplog):
    """(B): the host slot holds the new expert, the map routes the old one -- a drop leaves silent wrong weights."""
    rec = fake_cuda
    rec.fail = "store.write"
    d, _job = _parts_driver(rec)
    with caplog.at_level(logging.INFO, logger=sc.logger.name):
        _tick_torn(d)
    assert "executor.apply_edits" not in rec.calls
    _assert_disabled_in_commit(d, caplog)
    assert "COMMIT-TORN" in caplog.text


def test_oom_in_apply_edits_disables(fake_cuda, caplog):
    rec = fake_cuda
    rec.fail = "apply_edits"
    d, _job = _parts_driver(rec)
    with caplog.at_level(logging.INFO, logger=sc.logger.name):
        _tick_torn(d)
    _assert_disabled_in_commit(d, caplog)
    assert "COMMIT-TORN" in caplog.text


def test_flip_commit_oom_in_apply_cells_disables(fake_cuda, caplog):
    rec = fake_cuda
    rec.fail = "apply_cells"
    d, _job = _flip_driver(rec)
    with caplog.at_level(logging.INFO, logger=sc.logger.name):
        _tick(d)
    assert "executor.apply_edits" in rec.calls and not any(c.startswith("send:") for c in rec.calls)
    _assert_disabled_in_commit(d, caplog)


def test_oom_in_commit_finish_disables(fake_cuda, caplog):
    """The map is flipped and the COMMIT is out; the job's bookkeeping (``_commit_finish``) still runs in STAGING_UP."""
    rec = fake_cuda
    d, _job = _parts_driver(rec)

    def _finish(job):
        rec.calls.append("finish")
        raise _oom()

    d._commit_finish = _finish
    with caplog.at_level(logging.INFO, logger=sc.logger.name):
        _tick(d)
    assert rec.calls[-2:] == ["send:%d" % sc.KIND_COMMIT, "finish"]
    _assert_disabled_in_commit(d, caplog)


# ---------------------------------------------------------------------------------------------------------------------------
# a staging OOM still drops
# ---------------------------------------------------------------------------------------------------------------------------
def test_staging_oom_drops_as_before(fake_cuda, caplog):
    rec = fake_cuda
    d, _job = _parts_driver(rec)
    with caplog.at_level(logging.INFO, logger=sc.logger.name):
        d._disable(_oom())  # the staging worker's error, raised by _bg_finished in STAGING_UP
    assert d.disabled is None and d.state == d.IDLE and d.job is None
    assert d.skips["oom_drop"] == 1 and sc._OOM_DIV[0] == 2
    assert "FORMHP-SWAP OOM job=7 dropped in staging_up" in caplog.text and "DISABLED" not in caplog.text


@pytest.mark.parametrize("kind", ["parts", "flip"])
def test_a_commit_that_returned_early_leaves_no_commit_mark(fake_cuda, kind):
    """The record channel was busy: nothing written, the job keeps staging_up -- a later staging OOM still drops it."""
    rec = fake_cuda
    d, _job = (_parts_driver if kind == "parts" else _flip_driver)(rec, acked=False)
    d._commit()
    assert d.state == d.STAGING_UP and d.skips["publish_busy"] == 1 and rec.calls == []
    assert not getattr(d, "_in_commit", False)
    d._disable(_oom())
    assert d.disabled is None and d.skips["oom_drop"] == 1


def test_a_finished_commit_clears_the_mark(fake_cuda, monkeypatch):
    rec = fake_cuda
    monkeypatch.setattr(sc, "pair_route", lambda p: "host_cpu")
    d, job = _parts_driver(rec)
    for p in job.programs:
        p.swap = SimpleNamespace(promote=5, demote=6)
    del d._commit_finish  # the real one
    d.executor.bookkeep = lambda *a: None
    d.totals = {"pairs": 0, "host_peer": 0, "host_cpu": 0, "peer_cpu": 0, "link_bytes": 0}
    d.jobs_done = 0
    d._lookups = lambda: 0
    d._dir_line = d._path_line = lambda job: "-"
    d.mailbox = SimpleNamespace(xfer={})
    d.idle_ticks = d.pace_waits = d.ticks = 0
    d.prerow_str = lambda: "-"
    d.store.mover = SimpleNamespace(mode="cpu", convert_label="cpu")  # convert_label: the FORMHP-SWAP line names it (2c6793bef grpconv)
    job.t_plan = 0.0
    _tick(d)
    assert d.disabled is None and d.state == d.IDLE and d.job is None
    assert not getattr(d, "_in_commit", False)


def test_parts_commit_into_committing_clears_the_mark(fake_cuda):
    """The first part is out (COMMITTING protects the job from here on); the mark of that part is cleared."""
    rec = fake_cuda
    d, _job = _parts_driver(rec, parts=3)
    _tick(d)
    assert d.state == d.COMMITTING and d.disabled is None
    assert not getattr(d, "_in_commit", False)
    d._disable(_oom())  # COMMITTING: the old disable, as before
    assert d.disabled is not None


def test_recover_off_still_disables_in_commit(fake_cuda, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_OOM_RECOVER", "0")
    rec = fake_cuda
    rec.fail = "apply_cells"
    d, _job = _parts_driver(rec)
    _tick_torn(d)
    assert d.disabled is not None


# ---------------------------------------------------------------------------------------------------------------------------
# the per-drop error line: named once, then counted and summed every 60 s
# ---------------------------------------------------------------------------------------------------------------------------
def test_oom_drop_error_line_is_throttled(fake_cuda, caplog):
    rec = fake_cuda
    d, _job = _parts_driver(rec)

    def drop(jid):
        d.state, d.job = d.STAGING_DOWN, SimpleNamespace(id=jid)
        d._disable(_oom())

    with caplog.at_level(logging.INFO, logger=sc.logger.name):
        drop(1)
        drop(2)
        drop(3)
    errs = [r for r in caplog.records if r.levelno >= logging.ERROR]
    assert len(errs) == 1 and "FORMHP-SWAP OOM job=1 dropped in staging_down" in errs[0].getMessage()
    assert d.skips["oom_drop"] == 3
    caplog.clear()
    d._oom_log_t -= 61.0  # 61 s later
    with caplog.at_level(logging.INFO, logger=sc.logger.name):
        drop(4)
    errs = [r for r in caplog.records if r.levelno >= logging.ERROR]
    assert len(errs) == 1, [r.getMessage() for r in errs]
    msg = errs[0].getMessage()
    assert "FORMHP-SWAP OOM drops: 3 in the last" in msg and "oom_drop=4" in msg and "job=4" in msg
    # pending drops with no further OOM are summed by the tick's flush once 60 s passed
    caplog.clear()
    drop(5)
    d._oom_log_flush()
    assert not [r for r in caplog.records if r.levelno >= logging.ERROR]
    d._oom_log_t -= 61.0
    with caplog.at_level(logging.INFO, logger=sc.logger.name):
        d._oom_log_flush()
        d._oom_log_flush()
    errs = [r for r in caplog.records if r.levelno >= logging.ERROR]
    assert len(errs) == 1 and "FORMHP-SWAP OOM drops: 1 in the last" in errs[0].getMessage()
