# SPDX-License-Identifier: Apache-2.0
"""formhp-hbtail-1028: FORMHP-ROOM-HANDBACK closes the tick its last fill landed -- and the fill does not wait a round for an
ack it does not need.

Evidence: formb129 (b23e310d57, 6 qwen agents), boot_weg2_dkrnfnvfp4bbar1sw310280337_b23e310d57_1028_033746.D.log: 103
FORMHP-ROOM-HANDBACK lines, 29 with ms > 1000.
* ms=7752 lent_rows=0 fill_wall_ms=706 fill_waits=0 owed_mib=190: the fill landed, then a short
  prompt prefilled in 64-row chunks -- ``handback_tick`` returned at ``chunked_req is not None`` before ``handback_check``, so
  the closed work stayed open 7 s (and no "still open" line came: the check never ran). (ms=5462) and
  (ms=3804) the same behind a 75k prompt's 128-row chunks.
* ms=5317: 947 lent rows back in one fill, then "restorable=4" for 4 s and three refills of hotter
  others -- the four were experts the staging swap job moves itself (kvprotect: the fill plans around them).
* fill_waits on "the last table record is not acked by both peers yet": a COMMIT is acked at the peers' next round start; the
  fill's START waited for it though its copies touch no map and no record. "wait=... not acked ... fill_in_flight=
  41/63" named an ack wait that had ended before the copying job started (stale text).

Pinned here (each red on b23e310d5):
* a landed fill closes the hand-back at the next round tick also while a request is chunked (owed rest named as before);
* the async fill starts its copies while the last record waits for its ack; the flip + record still wait for the ack; with
  FLLIPER_FORMHP_HANDBACK_FILL_BEFORE_ACK off the start waits as before;
* a lent expert the staging swap job owns is not restorable: the line closes, protected=N named;
* the "still open" line names an ended wait as last_wait=, a current one as wait=; the closing line carries back_ms /
  fill_wait_ms;
* rg B1: an OOM's halved fill batch cap comes back after FLLIPER_FORMHP_FILL_OOM_REGROW_JOBS landed jobs; rg B2: a fill
  thread's error found by a stop is named.
"""

from __future__ import annotations

import importlib.util
import logging
import os
import types
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.srt import formhp_scheduler_hooks as hooks  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

H = ke.TIER_HOST
MIB = 1 << 20
NOT_ACKED = "the last table record is not acked by both peers yet"


def _sibling(name):
    spec = importlib.util.spec_from_file_location(f"_hbtail_{name}", Path(__file__).with_name(f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


PK = _sibling("test_formhp_pkgg_1027")  # the real-dtype store, the card mover on CPU tensors, the held fill lane
HB = _sibling("test_formhp_handback_1027")  # the scheduler stub of handback_tick


@pytest.fixture(autouse=True)
def _reset():
    ke.set_boot_tokens(None)
    ke.install(None)
    yield
    ke.set_boot_tokens(None)
    ke.install(None)


def _host_count(w):
    return [int((w.live.tier_of[l] == H).sum()) for l in range(w.L)]


def _lent(w):
    w.ex.set_transient(600)  # the chunk room lends 3 rows per layer (experts 1, 3, 5 -> the CPU tier)
    assert w.ex.k == 3 and all(w.ex.lent[l] == {1: 4, 3: 6, 5: 8} for l in range(w.L))


def _hb_lines(caplog):
    return [r.getMessage() for r in caplog.records if ke.HANDBACK_MARK in r.getMessage()]


# ---------------------------------------------------------------------------------------------------------------------------
# class 1: the record outlives its work while a request is chunked
# ---------------------------------------------------------------------------------------------------------------------------
def test_repro_formb129_a_landed_fill_closes_the_line_during_a_chunked_prefill(monkeypatch, caplog):
    monkeypatch.setattr(ke, "_FillLane", PK._HeldLane)
    monkeypatch.setattr(ke, "room_hold_s", lambda: 0.0)
    w = PK._real_world()
    _lent(w)
    w.ex.handback_start("prefill-done")
    w.ex.handback_mark_end()
    w.ex.set_transient(400)  # the card pays one row per layer now; the rest is owed (chunk_fit: room_owed)
    w.ex.room_owed = True
    job = w.ex._fill_job
    assert job is not None and w.ex.handback_check() is None  # the fill's copies run: open
    s, calls = HB._sched()
    s.chunked_req = object()  # A short prompt prefills in 64-row chunks
    PK._HeldLane.last.done = True
    assert w.ex.fill_free() is not None and w.ex._fill_job is None  # scheduler_tick: the fill lands
    with caplog.at_level(logging.INFO, logger=ke.logger.name):
        assert hooks.handback_tick(s, w.ex) is None  # no give-back while chunked ...
    assert calls == []
    hb = w.ex.last_handback
    assert w.ex._handback is None and hb is not None  # ... but the line closes at this tick
    assert hb["owed_mib"] == 400 / MIB and hb["lent_back"] == 2 and not hb["interrupted"]
    line = _hb_lines(caplog)[-1]
    assert "INTERRUPTED" not in line and "back_ms=" in line and "fill_wait_ms=" in line and "protected=0" in line


def test_the_old_switch_leaves_the_chunked_tick_unchecked(monkeypatch):
    monkeypatch.setattr(ke, "handback_tick_check_on", lambda: False)
    w = PK._real_world()
    _lent(w)
    w.ex.handback_start("prefill-done")
    w.ex.handback_mark_end()
    w.state["busy"] = "a round is in flight"
    w.ex.set_transient(0)  # rows mapped back, the fill waits
    w.state["busy"] = None
    s, _calls = HB._sched()
    s.chunked_req = object()
    assert hooks.handback_tick(s, w.ex) is None and w.ex._handback is not None and w.ex._fill_job is None


def test_a_chunked_tick_without_an_open_line_does_nothing():
    s, calls = HB._sched()
    s.chunked_req = object()
    ex = HB._Ex()
    ex.handback_check = lambda: (_ for _ in ()).throw(AssertionError("checked"))
    assert hooks.handback_tick(s, ex) is None and calls == [] and ex.started == []


# ---------------------------------------------------------------------------------------------------------------------------
# class 2: the fill's start waited a round for the peers' ack
# ---------------------------------------------------------------------------------------------------------------------------
def test_repro_formb129_the_fill_copies_while_the_last_record_waits_for_its_ack(monkeypatch):
    ref = PK._real_world()
    ref.ex.grow(7000)
    ref.ex.shrink(1000)  # the reference fill (channel free, lands at once)
    monkeypatch.setattr(ke, "_FillLane", PK._HeldLane)
    w = PK._real_world()
    w.ex.grow(7000)
    n_pub = len(w.pub)
    w.ex.ready_fill = lambda: None  # build_for_host: ready without the ack
    w.state["busy"] = NOT_ACKED  # the last record (a COMMIT) is acked at the peers' next round start
    w.ex.shrink(1000)
    job = w.ex._fill_job
    assert job is not None and job["issued"]  # the copies are out while the ack is still missing
    assert _host_count(w) == [3, 3] and len(w.pub) == n_pub
    PK._HeldLane.last.done = True
    assert w.ex.fill_free() is None and job["land_waits"] == 1  # the bytes landed; the flip waits for the ack
    assert _host_count(w) == [3, 3] and len(w.pub) == n_pub and w.holds[-1] is True
    w.state["busy"] = None  # the peers acked at their round start
    ch = w.ex.fill_free()
    assert ch is not None and ch.promoted == 6 and _host_count(w) == [6, 6] and len(w.pub) == n_pub + 1
    PK._same_state(PK._state(ref), PK._state(w))


def test_the_fill_start_waits_for_the_ack_with_the_switch_off(monkeypatch):
    monkeypatch.setattr(ke, "_FillLane", PK._HeldLane)
    monkeypatch.setattr(ke, "fill_before_ack_on", lambda: False)
    w = PK._real_world()
    w.ex.grow(7000)
    w.ex.ready_fill = lambda: None
    w.state["busy"] = NOT_ACKED
    w.ex.shrink(1000)
    assert w.ex._fill_job is None and w.ex._want_fill and w.ex.counters.get("fill_wait", 0) >= 1


def test_the_synchronous_fill_never_starts_before_the_ack(monkeypatch):
    monkeypatch.setattr(ke, "handback_async_on", lambda: False)  # it flips in the same call: the full ready
    w = PK._real_world()
    w.ex.grow(7000)
    w.ex.ready_fill = lambda: None
    w.state["busy"] = NOT_ACKED
    n_pub = len(w.pub)
    w.ex.shrink(1000)
    assert _host_count(w) == [3, 3] and len(w.pub) == n_pub and w.ex._want_fill


def test_a_still_open_line_names_an_ended_wait_as_last_wait(monkeypatch, caplog):
    monkeypatch.setattr(ke, "_FillLane", PK._HeldLane)
    w = PK._real_world()
    _lent(w)
    w.ex.handback_start("prefill-done")
    w.ex.handback_mark_end()
    gate = {"why": "the swap cascade is staging_down"}
    w.ex.ready_fill = lambda: gate["why"]
    w.ex.set_transient(0)  # the fill waits for the cascade
    assert w.ex._fill_job is None and w.ex._handback["fill_waits"] == 1
    gate["why"] = None
    w.ex.fill_free()  # the wait ends: the copies run
    assert w.ex._fill_job is not None
    t0 = w.ex._handback["t0"]
    with caplog.at_level(logging.WARNING, logger=ke.logger.name):
        assert w.ex.handback_check(now=t0 + ke.HANDBACK_LATE_S + 0.1) is None
    line = _hb_lines(caplog)[-1]
    assert "still open" in line and "last_wait=the swap cascade" in line and " wait=" not in line
    assert "fill_in_flight=" in line and w.ex._handback["fill_wait_ms"] >= 0.0 and w.ex._handback["wait_t"] is None


# ---------------------------------------------------------------------------------------------------------------------------
# class 3: lent experts the staging swap job owns held the line
# ---------------------------------------------------------------------------------------------------------------------------
def test_repro_formb129_a_lent_row_the_swap_job_owns_does_not_hold_the_line(caplog):
    w = PK._real_world()
    _lent(w)
    # the staging job moves expert 1 (lent) and lands into host slot 5 -- the fill plans around both
    w.ex.protect = lambda: {l: (frozenset({1}), frozenset({5}), frozenset()) for l in range(w.L)}
    w.ex.handback_start("prefill-done")
    w.ex.handback_mark_end()
    with caplog.at_level(logging.INFO, logger=ke.logger.name):
        w.ex.set_transient(0)
        hb = w.ex.handback_check()
    assert hb is not None and hb["lent_back"] == 4 and hb["displaced"] == 2  # 1 per layer: the job's
    for l in range(w.L):
        assert int(w.live.tier_of[l][1]) == ke.TIER_CPU and 5 not in {int(w.live.slot_of[l][e]) for e in
                                                                       np.nonzero(w.live.tier_of[l].numpy() == H)[0]}
    assert "protected=2" in _hb_lines(caplog)[-1]


def test_the_protected_rest_switch_off_keeps_the_line_open(monkeypatch):
    monkeypatch.setattr(ke, "handback_protected_rest_on", lambda: False)
    w = PK._real_world()
    _lent(w)
    w.ex.protect = lambda: {l: (frozenset({1}), frozenset({5}), frozenset()) for l in range(w.L)}
    w.ex.handback_start("prefill-done")
    w.ex.handback_mark_end()
    w.ex.set_transient(0)
    assert w.ex.handback_check() is None and w.ex._handback is not None


# ---------------------------------------------------------------------------------------------------------------------------
# rg B1 / B2 (review of 87c7239b8)
# ---------------------------------------------------------------------------------------------------------------------------
def test_rg_b1_an_oom_halved_fill_batch_comes_back_after_landed_jobs(monkeypatch, caplog):
    monkeypatch.setattr(ke, "fill_oom_regrow_jobs", lambda: 1)
    w = PK._real_world()
    w.ex.fill_batch = 2
    w.ex.grow(7000)
    orig = w.store.mover.cpu_to_marlin_stacked
    state = {"oom": True}

    def oom(rows):
        if state["oom"]:
            state["oom"] = False
            raise RuntimeError("CUDA out of memory. Tried to allocate 84.00 MiB (test)")
        return orig(rows)

    w.store.mover.cpu_to_marlin_stacked = oom
    w.ex.shrink(1000)
    assert w.ex._fill_oom_batch == 1
    with caplog.at_level(logging.INFO, logger=ke.logger.name):
        ch = w.ex.fill_free()
    assert ch.promoted == 6 and "batch=1" in ch.note
    assert w.ex._fill_oom_batch is None and w.ex.counters["fill_oom_regrow"] == 1  # 1 -> the planned 2
    assert "fill batch cap 1 -> off" in caplog.text
    w.ex.grow(7000)
    ch = w.ex.shrink(1000) and w.ex.changes[-1]
    assert ch.direction == "fill" and "batch=2" in ch.note


def test_rg_b1_a_cut_batch_is_no_proof_and_the_switch_off_keeps_the_cap(monkeypatch):
    w = PK._real_world()
    w.ex._fill_oom_batch = 2
    job = {"batch": 1, "batch_planned": 2, "batch_full": 8}
    monkeypatch.setattr(ke, "fill_oom_regrow_jobs", lambda: 1)
    w.ex._fill_regrow(job, 0)  # cut by the free VRAM: not counted
    assert w.ex._fill_oom_batch == 2 and w.ex._fill_ok_jobs == 0
    w.ex._fill_regrow({"batch": 2, "batch_planned": 2, "batch_full": 8, "batches": [(0, [1, 2])]}, 0)
    assert w.ex._fill_oom_batch == 4  # doubled, not yet the planned 8
    monkeypatch.setattr(ke, "fill_oom_regrow_jobs", lambda: 0)
    w.ex._fill_regrow({"batch": 4, "batch_planned": 4, "batch_full": 8, "batches": [(0, [1, 2, 3, 4])]}, 0)
    assert w.ex._fill_oom_batch == 4


def test_h2_a_job_none_of_whose_batches_reached_the_cap_is_no_proof(monkeypatch):
    """Review formb130 H2: 3 items under a cap of 8 prove nothing -- else OOM -> halve -> regrow -> OOM pendulums."""
    monkeypatch.setattr(ke, "fill_oom_regrow_jobs", lambda: 1)
    w = PK._real_world()
    w.ex._fill_oom_batch = 8
    w.ex._fill_regrow({"batch": 8, "batch_planned": 8, "batch_full": 16, "batches": [(0, [1, 2, 3]), (1, [4, 5])]}, 0)
    assert w.ex._fill_oom_batch == 8 and w.ex._fill_ok_jobs == 0
    w.ex._fill_regrow({"batch": 8, "batch_planned": 8, "batch_full": 16, "batches": [(0, list(range(8))), (1, [9])]}, 0)
    assert w.ex._fill_oom_batch is None  # 8 * 2 = the planned 16: the cap is gone


def test_h3_a_failing_chunked_check_is_named_once_then_counted(monkeypatch, caplog):
    monkeypatch.setattr(hooks, "_CHUNKED_CHECK_FAILS", 0)
    s, _calls = HB._sched()
    s.chunked_req = object()
    ex = HB._Ex()
    ex._handback = {"t_end": None}

    def boom():
        raise RuntimeError("check failed (test)")

    ex.handback_check = boom
    with caplog.at_level(logging.WARNING, logger=hooks.logger.name):
        for _ in range(3):
            assert hooks.handback_tick(s, ex) is None
    msgs = [r.getMessage() for r in caplog.records if "check during a chunked prefill failed" in r.getMessage()]
    assert len(msgs) == 1 and hooks.chunked_check_fails() == 3


def test_rg_b2_a_fill_error_found_by_a_stop_is_named(monkeypatch, caplog):
    monkeypatch.setattr(ke, "_FillLane", PK._HeldLane)
    monkeypatch.setattr(ke, "handback_slice_ms", lambda: 1e-9)
    w = PK._real_world()
    w.ex.fill_batch = 2
    w.ex.grow(7000)
    w.ex.decode_live_hint = True
    w.ex.shrink(1000)
    job = w.ex._fill_job
    assert job is not None
    job["error"] = RuntimeError("cudaErrorIllegalAddress (test)")  # what a fill thread hands over
    with caplog.at_level(logging.INFO, logger=ke.logger.name):
        w.ex.grow(7000)  # the next lend stops the job
    assert w.ex._fill_job is None and w.ex.counters["fill_error_on_stop"] == 1
    assert "fill thread failed before a grow stopped its job: RuntimeError: cudaErrorIllegalAddress" in caplog.text
    assert _host_count(w) == [3, 3] and w.ex._want_fill
