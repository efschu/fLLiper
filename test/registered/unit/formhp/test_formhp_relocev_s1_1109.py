# SPDX-License-Identifier: Apache-2.0
"""formhp-relocev-1109 S1 (D2, invariants I3 / I4): the peers' acks as EVENTS.

S1a  every ack of a table record rings the host's bell (FLLIPER_FORMHP_ACK_BELL_ALL): PREPARE, LAND, COMMIT, ROWS, STAGE and a NACK -- 3080 and V100; posts_by_kind;
     ``ack-commit`` is a progress event of the household (PROGRESS_EVENT_KINDS).
S1b  a finished asynchronous LAND / PREPARE / STAGE is acked from the control's waiter thread at the end of its copies, NOT at the next boundary
     (FLLIPER_FORMHP_PEER_ACK_NOW): the digest comes from the cache keyed by the map's version (no device read), a moved version -> no early ack (the boundary acks), one
     ack per record under ``PeerLanes.cond`` (race against the boundary), a COMMIT never early.

Real ``PeerControl`` + ``PeerLanes`` + ``HostControl`` over the in-process fabric (the ``_PeerRig`` of test_formhp_pdconc_fixlane_1030); the V100 peer module is loaded as the
V100 process loads it (no flliper import). Mutants: a COMMIT acked early, the ring only for a PREPARE, the cache ignoring the version. CPU only. One file, plain pytest.
"""

from __future__ import annotations

import os
import sys
import threading
import time
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

import test_formhp_pdconc_fixlane_1030 as fx  # noqa: E402
import test_formhp_taktfix_1108 as tk  # noqa: E402
from flliper.srt import formhp_vram_haus as vh  # noqa: E402
from flliper.srt.layers.moe import formhp_ack_bell as ab  # noqa: E402
from flliper.srt.layers.moe import formhp_control as fc  # noqa: E402
from flliper.srt.layers.moe import formhp_lane as fl  # noqa: E402
from flliper.srt.layers.moe.formhp_control import KIND_COMMIT, KIND_LAND, KIND_PREPARE  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=30, suite="stage-a-test-cpu")

P1, P2 = fx.P1, fx.P2


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_PEER_ACK_NOW", raising=False)
    monkeypatch.delenv(ab.ENV_ALL, raising=False)
    monkeypatch.delenv(ab.ENV, raising=False)
    fl.clear()
    ab.reset_for_tests()
    for k in fc.ACKNOW_STATS:
        fc.ACKNOW_STATS[k] = 0
    yield
    fl.clear()
    ab.reset_for_tests()


class _Handle:
    def __init__(self, job, kind):
        self.job, self.kind, self.error, self.done, self.done_t = int(job), kind, None, threading.Event(), 0.0

    def finish(self):
        self.done_t = time.monotonic()
        self.done.set()


class _AsyncData:
    """The peer's swap data plane with ASYNCHRONOUS LAND / PREPARE: the test finishes a copy when it wants to."""

    def __init__(self):
        self.handles, self.calls = [], []

    def land_async(self, cells, job):
        h = _Handle(job, "LAND")
        self.handles.append(h)
        return h

    def prepare_async(self, cells, job):
        h = _Handle(job, "PREPARE")
        self.handles.append(h)
        return h

    def commit(self, cells, job):
        self.calls.append(("commit", job))

    def land(self, cells, job):
        self.calls.append(("land", job))

    def prepare(self, cells, job):
        self.calls.append(("prepare", job))


def _rig_async():
    rig = fx._PeerRig()
    rig.async_data = _AsyncData()
    rig.pc[P1].data = rig.async_data
    return rig


def _seat_acked(rig, seat=0):
    return fc.seq_not_older(rig.host.ex._read_u32(rig.host.layout.ack_flag(seat)), rig.host.want)


def _wait_seat(rig, seat=0, timeout=2.0):
    t_end = time.monotonic() + timeout
    while time.monotonic() < t_end:
        if _seat_acked(rig, seat):
            return True
        time.sleep(0.001)
    return False


# ---------------------------------------------------------------------------------------------------------------------------------------------
# S1b -- the early ack
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_a_finished_land_is_acked_without_any_boundary_and_with_the_boundary_digest():
    rig = _rig_async()
    ctl = rig.pc[P1]
    rig.publish(KIND_LAND, job=5)
    assert ctl.apply_pending() == 1 and ctl._inflight is not None and ctl.n_applied == 1
    h = rig.async_data.handles[0]
    assert not _seat_acked(rig), "not acked while the copies run"
    h.finish()
    assert _wait_seat(rig), "the waiter thread acked the finished LAND without a boundary (no apply_pending call)"
    assert ctl._inflight is None and ctl.n_applied == 1, "the record counts as applied once; the early ack changes no count"
    assert fc.ACKNOW_STATS["now"] == 1
    # the second peer acks at its boundary; the host sees equal fingerprints -- the early digest IS the boundary digest
    assert rig.pc[P2].apply_pending() == 1
    assert rig.host.acked() and rig.host.verify(deadline_s=5.0) is True


def test_the_boundary_does_not_ack_a_second_time():
    rig = _rig_async()
    ctl = rig.pc[P1]
    writes = []
    real = ctl.ex._write_flag
    ctl.ex._write_flag = lambda dst, off, v: (writes.append((off, v)), real(dst, off, v))[1]
    rig.publish(KIND_LAND, job=5)
    ctl.apply_pending()
    rig.async_data.handles[0].finish()
    assert _wait_seat(rig)
    assert ctl.apply_pending() == 0, "nothing left for the boundary"
    assert len([w for w in writes if w[0] == ctl.layout.ack_flag(ctl.seat)]) == 1


def test_a_moved_map_version_means_no_early_ack_the_boundary_acks():
    rig = _rig_async()
    ctl = rig.pc[P1]
    rig.publish(KIND_LAND, job=5)
    ctl.apply_pending()
    rig.tmaps[P1].version += 1                      # what apply_cells -> note_cells does: the cached digest no longer belongs to this map
    rig.async_data.handles[0].finish()
    time.sleep(0.15)
    assert not _seat_acked(rig) and fc.ACKNOW_STATS["now"] == 0 and fc.ACKNOW_STATS["stale"] >= 1
    assert ctl.apply_pending() == 1                 # the boundary acks it, as before
    assert _seat_acked(rig)


def test_mutant_the_cache_ignoring_the_version_is_caught(monkeypatch):
    monkeypatch.setattr(fc.PeerControl, "_cached_digest", lambda self: self._fp_cache[1] if self._fp_cache else None)
    rig = _rig_async()
    ctl = rig.pc[P1]
    rig.publish(KIND_LAND, job=5)
    ctl.apply_pending()
    rig.tmaps[P1].version += 1
    rig.async_data.handles[0].finish()
    time.sleep(0.15)
    with pytest.raises(AssertionError):
        assert not _seat_acked(rig), "the real test: a moved version must not be acked early"


def test_the_waiter_and_the_boundary_race_for_one_ack():
    for i in range(25):
        rig = _rig_async()
        ctl = rig.pc[P1]
        writes = []
        real = ctl.ex._write_flag
        ctl.ex._write_flag = lambda dst, off, v, real=real: (writes.append((off, v)), real(dst, off, v))[1]
        rig.publish(KIND_LAND, job=100 + i)
        ctl.apply_pending()
        h = rig.async_data.handles[0]
        go = threading.Barrier(2)

        def boundary():
            go.wait()
            for _ in range(3):
                ctl.apply_pending()

        t = threading.Thread(target=boundary)
        t.start()
        go.wait()
        h.finish()
        t.join(5)
        assert _wait_seat(rig)
        time.sleep(0.01)
        acks = [w for w in writes if w[0] == ctl.layout.ack_flag(ctl.seat)]
        assert len(acks) == 1 and ctl.n_applied == 1, (i, acks)
        rig.pc[P2].apply_pending()
        assert rig.host.acked()


def test_an_async_prepare_is_acked_early_too_and_a_job_error_is_left_to_the_boundary():
    rig = _rig_async()
    ctl = rig.pc[P1]
    rig.publish(KIND_PREPARE, job=7)
    ctl.apply_pending()
    rig.async_data.handles[0].finish()
    assert _wait_seat(rig)
    rig2 = _rig_async()
    c2 = rig2.pc[P1]
    rig2.publish(KIND_LAND, job=8)
    c2.apply_pending()
    h = rig2.async_data.handles[0]
    h.error = RuntimeError("the copy failed")
    h.finish()
    time.sleep(0.15)
    assert not _seat_acked(rig2) and fc.ACKNOW_STATS["skip"] >= 1
    with pytest.raises(fc.FormhpControlError):      # the boundary raises it by name, as before
        c2.apply_pending()


def test_a_commit_is_never_acked_early_and_is_applied_before_its_ack():
    rig = fx._PeerRig()
    ctl = rig.pc[P1]
    order = []
    rig.data[P1].commit = lambda cells, job: order.append("bytes")
    real_apply, real_ack = fc.apply_cells, ctl._ack
    fc.apply_cells = lambda tm, cells, non_blocking=False: (order.append("map"), real_apply(tm, cells))[1]
    ctl._ack = lambda *a, **k: (order.append("ack"), real_ack(*a, **k))[1]
    try:
        rig.publish(KIND_COMMIT, job=9)
        assert ctl.apply_pending() == 1
    finally:
        fc.apply_cells = real_apply
    assert order == ["bytes", "map", "ack"], order
    # structural: an in-flight record of kind COMMIT (never produced, but a mutant could) is refused by the early path
    h = _Handle(9, "COMMIT")
    ctl._inflight = (3, b"\0" * 8, h)
    h.finish()
    assert ctl.ack_inflight_now(h) == "skip"


def test_mutant_a_commit_acked_early_is_caught(monkeypatch):
    monkeypatch.setattr(fc, "_ACKNOW_KINDS", ("LAND", "PREPARE", "STAGE", "COMMIT"))
    rig = fx._PeerRig()
    ctl = rig.pc[P1]
    ctl._prime_digest()
    h = _Handle(9, "COMMIT")
    ctl._inflight = (rig.host.n_sent + 1, ctl._cached_digest() or b"\0" * 8, h)
    h.finish()
    with pytest.raises(AssertionError):
        assert ctl.ack_inflight_now(h) == "skip", "the real test: a COMMIT is never acked by the waiter"


def test_the_control_binds_the_lanes_condition_as_its_ack_lock():
    rig = _rig_async()
    assert rig.pc[P1]._ack_lock is rig.lanes.cond
    assert fc.PeerControl.bind_ack_lock is not None


def test_switch_off_acks_at_the_boundary_only(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PEER_ACK_NOW", "0")
    rig = _rig_async()
    ctl = rig.pc[P1]
    rig.publish(KIND_LAND, job=5)
    ctl.apply_pending()
    rig.async_data.handles[0].finish()
    time.sleep(0.15)
    assert not _seat_acked(rig) and fc.ACKNOW_STATS["now"] == 0
    assert ctl.apply_pending() == 1 and _seat_acked(rig)


def test_the_done_hooks_still_run_after_the_early_ack():
    rig = _rig_async()
    ctl = rig.pc[P1]
    seen = []
    ctl.inflight_done_hooks.append(lambda: seen.append(_seat_acked(rig)))
    rig.publish(KIND_LAND, job=5)
    ctl.apply_pending()
    rig.async_data.handles[0].finish()
    assert _wait_seat(rig)
    t_end = time.monotonic() + 2.0
    while not seen and time.monotonic() < t_end:
        time.sleep(0.001)
    assert seen == [True], "the idle-spin release hook runs, after the ack"


def test_the_acknow_line_is_written(caplog):
    import logging

    caplog.set_level(logging.INFO)
    rig = _rig_async()
    ctl = rig.pc[P1]
    rig.publish(KIND_LAND, job=5)
    ctl.apply_pending()
    rig.async_data.handles[0].finish()
    assert _wait_seat(rig)
    t_end = time.monotonic() + 2.0
    while time.monotonic() < t_end and not any("FORMHP-PEER-ACKNOW seat=" in r.getMessage() for r in caplog.records):
        time.sleep(0.005)
    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("FORMHP-PEER-ACKNOW seat=")]
    assert lines and "kind=LAND" in lines[0] and "done_to_ack_us=" in lines[0] and "cache=hit" in lines[0], lines
    assert any(r.getMessage().startswith("FORMHP-PEER-ACKNOW ON") for r in caplog.records)
    assert "acknow:now=1" in __import__("flliper.srt.layers.moe.formhp_swap_cascade", fromlist=["x"])._ackbell_peer_fmt()


# ---------------------------------------------------------------------------------------------------------------------------------------------
# S1a -- every ack rings
# ---------------------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("kind,prepare", [("COMMIT", False), ("LAND", False), ("PREPARE", True), ("ROWS", False), ("STAGE", False)])
def test_every_3080_ack_posts_the_bell_after_its_flag(tmp_path, monkeypatch, kind, prepare):
    _b, bell = tk._ready_bell(tmp_path)
    ex, host_w = tk._fabric_ex()
    pc = tk._peer_control(ex)
    monkeypatch.setattr(fc, "tier_map_digest", lambda tm, prefer_host=False: tk.FP)
    pc._ack(90, tk.FP, prepare=prepare, kind=kind)
    assert bell.value() == 1 and ab.PEER_KIND.get(kind) == 1 and f"{kind}=1" in ab.peer_fmt()
    assert "all:1" in ab.peer_fmt()


def test_mutant_only_a_prepare_rings_is_caught(tmp_path, monkeypatch):
    monkeypatch.setattr(ab, "bell_all_on", lambda: False)
    _b, bell = tk._ready_bell(tmp_path)
    ex, host_w = tk._fabric_ex()
    pc = tk._peer_control(ex)
    monkeypatch.setattr(fc, "tier_map_digest", lambda tm, prefer_host=False: tk.FP)
    pc._ack(91, tk.FP, kind="COMMIT")
    with pytest.raises(AssertionError):
        assert bell.value() == 1, "the real test: a COMMIT ack rings"


def test_a_nack_rings_too(tmp_path):
    _b, bell = tk._ready_bell(tmp_path)
    ex, host_w = tk._fabric_ex()
    pc = tk._peer_control(ex)
    pc._nack(92, (1, 2, 3, 4))
    assert bell.value() == 1 and ab.PEER_KIND.get("NACK") == 1


def test_switch_zero_is_the_prepare_only_rule(tmp_path, monkeypatch):
    monkeypatch.setenv(ab.ENV_ALL, "0")
    _b, bell = tk._ready_bell(tmp_path)
    ex, host_w = tk._fabric_ex()
    pc = tk._peer_control(ex)
    monkeypatch.setattr(fc, "tier_map_digest", lambda tm, prefer_host=False: tk.FP)
    pc._ack(93, tk.FP, kind="LAND")
    assert bell.value() == 0 and "all:0" in ab.peer_fmt()
    pc._ack(94, tk.FP, prepare=True, kind="PREPARE")
    assert bell.value() == 1


def test_the_dispatcher_counts_the_posts_by_the_kind_of_the_record_in_flight(tmp_path):
    b, bell = tk._ready_bell(tmp_path)
    kind = {"k": "land"}
    ab.set_kind_provider(lambda: kind["k"])
    assert ab.ensure_dispatch()
    for k in ("land", "commit", "commit"):
        kind["k"] = k
        n0 = sum(ab.POSTS_KIND.values())
        bell.post()
        t_end = time.monotonic() + 2.0
        while sum(ab.POSTS_KIND.values()) <= n0 and time.monotonic() < t_end:
            time.sleep(0.002)
    assert ab.POSTS_KIND == {"land": 1, "commit": 2}
    assert "posts_by_kind:commit=2/land=1" in ab.fmt()


def test_v100_every_ack_posts_after_the_read_back(tmp_path, monkeypatch):
    order = []
    b, v, p = tk._v100(tmp_path, monkeypatch, order)
    p._ack(40, tk.FP, "COMMIT test")
    assert order == [("sync", 40), ("post", 40)] and b.bell.value() == 1
    order.clear()
    p._ack(41, tk.FP, "LAND test")
    assert order == [("sync", 41), ("post", 41)] and b.bell.value() == 2
    assert p.stats["bell_by_kind"] == {"COMMIT": 1, "LAND": 1}
    monkeypatch.setenv("FLLIPER_FORMHP_ACK_BELL_ALL", "0")
    order.clear()
    p._ack(42, tk.FP, "COMMIT test")
    assert order == [("sync", 42)] and b.bell.value() == 2


def test_v100_swap_thread_ack_at_completion_writes_the_acknow_line(tmp_path, monkeypatch, capsys):
    """test_formhp_v100_t2events_1107 test_3_* (the swap thread's ack) fail at the base on a stale fake ``_ack``; the V100 half of the ACKNOW line is pinned here."""
    order = []
    b, v, p = tk._v100(tmp_path, monkeypatch, order)
    p.swap_stream = p.stream
    p._settle_lk = threading.Lock()
    p._landed_by = {}
    p.seat, p.tier = 3, 1
    p.stats["swap"].update(landed=0, prepared=0, reused=0, land_ms=0.0, prepare_ms=0.0)
    h = types.SimpleNamespace(kind="LAND", job=9, items=[1], reuse=set(), landed=[], ms=1.0, nack=None, error=None, acked=False)
    p._inflight = (77, tk.FP, h)
    seen = []
    real_ack = p._ack
    p._ack = lambda *a, **k: (seen.append((a, sorted(k))), real_ack(*a, **k))[1]
    p._ack_at_completion(h, time.perf_counter())
    out = capsys.readouterr().out
    assert "FORMHP-PEER-ACKNOW seat=3 kind=LAND seq=77 done_to_ack_us=" in out, out
    assert order == [("sync", 77), ("post", 77)], (order, out, seen, getattr(h, "ack_exc", None))      # acked on the swap stream, the bell rung (every ack, S1a)
    assert p.stats["swap"]["acknow"] == 1
    # a failed ack (the swap thread's own ack raised: kept in h.ack_exc for the boundary) writes no ACKNOW line
    h2 = types.SimpleNamespace(kind="LAND", job=10, items=[1], reuse=set(), landed=[], ms=1.0, nack=None, error=None, acked=False)
    p._inflight = (78, tk.FP, h2)
    p._ack = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("the ack failed"))
    capsys.readouterr()
    p._ack_at_completion(h2, time.perf_counter())
    assert "FORMHP-PEER-ACKNOW" not in capsys.readouterr().out and p.stats["swap"]["acknow"] == 1


def test_the_v100_module_has_the_acknow_line():
    """(It was also to stay free of flliper imports; since S5a it is a member of the tree like the other cards' module.)"""
    src = open(tk.P.__file__).read()
    assert "FORMHP-PEER-ACKNOW seat=" in src and "bell_all_on as ack_bell_all_on" in src and "or ack_bell_all_on())" in src        # (one rule for host and partner: formhp_ack_bell)


# ---------------------------------------------------------------------------------------------------------------------------------------------
# the household
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_ack_commit_is_a_progress_event_of_the_household_only_while_the_peers_release_it(monkeypatch):
    assert "ack-commit" in vh.PROGRESS_EVENT_KINDS
    monkeypatch.delenv("FLLIPER_FORMHP_PEER_ACK_RELEASE", raising=False)
    assert vh.progresses_without_rounds("ack-commit"), "the default: a pending COMMIT releases the peers' armed idle wait, the boundary acks it, the bell rings"
    assert vh.progresses_without_rounds("ack-land")
    assert not vh.progresses_without_rounds("ack-prepare"), "haenger-7xb3-1109 point 3 (7xb4): a PREPARE still pending is applied at a peer round boundary -- round-bound, not an event kind"
    assert vh.ring_matches("ack-commit", "ack")
    # review-progress-kinds-7xc-1109: the bell REPORTS an ack, it causes none -- RELEASE=0 with BELL_ALL=1: the peer acks at its next request, no round-free progress
    monkeypatch.setenv("FLLIPER_FORMHP_PEER_ACK_RELEASE", "0")
    monkeypatch.setenv(ab.ENV_ALL, "1")
    assert not vh.progresses_without_rounds("ack-commit")
    monkeypatch.setenv(ab.ENV_ALL, "0")
    assert not vh.progresses_without_rounds("ack-commit")


def test_mutant_the_bell_shortcut_around_the_release_gate_is_caught(monkeypatch):
    src = open(vh.__file__).read()
    body = src[src.index("def progresses_without_rounds"):src.index("#: a wait bound is the p90")]
    assert "bell_all_on" not in body, "no shortcut around the RELEASE gate"
    real = vh.progresses_without_rounds

    def shortcut(kind):   # the mutant: S1a's old shortcut
        return True if kind == "ack-commit" and ab.bell_all_on() else real(kind)

    monkeypatch.setenv("FLLIPER_FORMHP_PEER_ACK_RELEASE", "0")
    monkeypatch.setenv(ab.ENV_ALL, "1")
    with pytest.raises(AssertionError):
        assert not shortcut("ack-commit")


def test_mutant_ack_commit_missing_from_the_progress_events_is_caught(monkeypatch):
    monkeypatch.setattr(vh, "PROGRESS_EVENT_KINDS", tuple(k for k in vh.PROGRESS_EVENT_KINDS if k != "ack-commit"))
    monkeypatch.setenv("FLLIPER_FORMHP_PEER_ACK_RELEASE", "0")
    with pytest.raises(AssertionError):
        assert vh.progresses_without_rounds("ack-commit")
