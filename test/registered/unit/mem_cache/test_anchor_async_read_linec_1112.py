# SPDX-License-Identifier: Apache-2.0
"""formhp-linec-1112 B2: the anchor blob read runs on a read thread, the request is HELD (``check_prefetch_progress`` False, the drain's group ballot holds every rank) until it landed, the scheduler thread never waits.

Rides the harness of test_anchor_l3_resume_1101 (the REAL UnifiedRadixCache over stub nodes, the real e1 flow ``pdflip_anchor_only_read`` + the fallback) with a store that BLOCKS on an event and records the thread it was read on."""
import logging
import threading
import time

import pytest
import torch

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(__file__)

from flliper.srt.environ import envs
from flliper.srt.mem_cache import anchor_async_read as aar
from flliper.srt.mem_cache.hicache_storage import PoolName
from flliper.srt.mem_cache.unified_cache_components.tree_component import ComponentType

import test_anchor_l3_resume_1101 as R


class _GateStore:
    """L3: holds the given last-page hashes; every read BLOCKS until its gate is opened, and records the thread."""

    def __init__(self, held):
        self.held, self.threads, self.gate = set(held), [], threading.Event()

    def batch_get_v2(self, transfers):
        self.threads.append(threading.current_thread().name)
        self.gate.wait(10)
        t = transfers[0]
        ok = t.keys[0] in self.held
        if ok:
            t.host_indices[0] = 2
        return {PoolName.MAMBA: [ok]}


def _wait_done(req, depth=None, timeout=5.0):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        jobs = req.__dict__.get("_aor_jobs") or {}
        if jobs and all(j.done for j in jobs.values()):
            return True
        time.sleep(0.01)
    return False


def _pass(t, req):
    """One drain pass for this request, as the scheduler does it: the holds of the last pass are void, the prestart runs, the verdict follows. Returns (what the prestart attached, held)."""
    t.pdflip_aor_begin_pass()
    got = t.pdflip_aor_prestart(req)
    return got, (t.check_prefetch_progress(req.rid) is False)


def _world(monkeypatch, held=("p3", "p2")):
    monkeypatch.setattr(aar, "_HUNG", [False])
    store = _GateStore(held)
    t, nodes = R._tree(monkeypatch, store, [(1, False), (2, False), (3, False), (4, False), (5, False)])
    n1, n2, n3, n4, n5 = nodes
    for n in (n3, n4):
        n.pdflip_anchor_secured = True
    t.ongoing_prefetch = {}
    t.__dict__["_aor_async_armed"] = True          # what the scheduler sets at init: a bare tree keeps the synchronous read
    t._pdflip_mamba_pool = lambda: type("P", (), {"anchor_held": lambda s, h: True})()
    monkeypatch.setattr(aar, "STATS", {"submitted": 0, "ok": 0, "miss": 0, "abandoned": 0, "ms_sum": 0.0, "ms_max": 0.0})
    return store, t, nodes


def test_the_read_runs_on_the_read_thread_the_request_is_held_and_the_flow_resumes_to_the_attach(monkeypatch, caplog):
    store, t, (n1, n2, n3, n4, n5) = _world(monkeypatch)
    req = R._req(5 * R.PAGE, sad=0, rid="b357b26c")
    with caplog.at_level(logging.INFO), envs.FLLIPER_PDFLIP_ANCHOR_ONLY_READ.override(True):
        assert t.pdflip_anchor_only_read(req) == 0, "pending: nothing attached, the scheduler thread did not wait"
        assert _pass(t, req) == (0, True), "HELD: the verdict the drain feeds the group ballot (a merker of the prestart of this pass)"
        store.gate.set()
        assert _wait_done(req)
        # the flow resumes: the exact read (n5) landed as a miss, the fallback starts the next candidate (n4) -- again on the thread
        got, held = _pass(t, req)
        assert (got, held) == (0, True)
        assert _wait_done(req)
        got, held = _pass(t, req)
        assert not held
    assert got == 4 * R.PAGE, got
    assert n4.component_data[ComponentType.MAMBA].host_value is not None
    assert store.threads and all(name == "anchor-async-read" for name in store.threads), store.threads
    assert "_aor_flow" not in req.__dict__ and "_aor_jobs" not in req.__dict__ and not t.__dict__.get("_aor_pending"), "the flow ended, nothing stays held, no job stays on the request"
    assert any("ANCHOR-ASYNC read" in r.getMessage() for r in caplog.records)


def test_a_missed_depth_is_not_asked_again_in_the_flow_and_a_total_miss_ends_the_flow(monkeypatch):
    store, t, (n1, n2, n3, n4, n5) = _world(monkeypatch, held=())
    req = R._req(5 * R.PAGE, sad=0, rid="r-miss")
    store.gate.set()
    with envs.FLLIPER_PDFLIP_ANCHOR_ONLY_READ.override(True):
        results = []
        for _ in range(12):
            results.append(t.pdflip_anchor_only_read(req))
            if "_aor_flow" not in req.__dict__:
                break
            assert _wait_done(req)
    assert results[-1] == 0 and "_aor_flow" not in req.__dict__ and "_aor_jobs" not in req.__dict__
    assert len(store.threads) <= 3, "exact + the two secured candidates, each read once"
    assert t.check_prefetch_progress("r-miss") is True


def test_switch_off_or_a_follower_site_reads_synchronously_on_the_calling_thread(monkeypatch):
    store, t, (n1, n2, n3, n4, n5) = _world(monkeypatch)
    store.gate.set()
    monkeypatch.setenv("FLLIPER_PDFLIP_ANCHOR_READ_ASYNC", "0")                # MUTANT: the old synchronous read
    req = R._req(5 * R.PAGE, sad=0, rid="r-sync")
    with envs.FLLIPER_PDFLIP_ANCHOR_ONLY_READ.override(True):
        got = t.pdflip_anchor_only_read(req)
    assert got == 4 * R.PAGE and set(store.threads) == {threading.current_thread().name}, "synchronous: on the scheduler thread"
    assert aar.site_async("tf_floor") is False and aar.site_async("match") is False                 # switch off
    monkeypatch.delenv("FLLIPER_PDFLIP_ANCHOR_READ_ASYNC")
    assert aar.site_async("tf_floor") is False and aar.site_async("match") is True and aar.site_async("match-shallower") is True


def test_a_read_that_never_lands_is_abandoned_after_the_timeout_and_the_request_goes_on(monkeypatch):
    store, t, (n1, n2, n3, n4, n5) = _world(monkeypatch)
    req = R._req(5 * R.PAGE, sad=0, rid="r-hang")
    with envs.FLLIPER_PDFLIP_ANCHOR_ONLY_READ.override(True):
        assert t.pdflip_anchor_only_read(req) == 0 and _pass(t, req) == (0, True)
        for _ in range(300):                                                     # the read thread has taken the read (it blocks on the gate)
            if store.threads:
                break
            time.sleep(0.01)
        monkeypatch.setattr(aar, "timeout_s", lambda env=None: 0.0)
        assert _pass(t, req) == (0, False), "past the timeout the hold is released (the group ballot is not held for ever) and the flow ends WITHOUT fallback reads (review B2-4)"
    store.gate.set()
    assert aar.STATS["abandoned"] >= 1 and len(store.threads) == 1, "one read only: after the timeout no new read is started"
    assert "_aor_flow" not in req.__dict__ and "_aor_jobs" not in req.__dict__
    store.gate.set()                                                            # the thread returns later: its row is reaped, not leaked
    time.sleep(0.2)
    assert not aar.hung(), "the worker answered: reads may start again"
    freed = []
    monkeypatch.setattr(type(t), "_s90b_free_rows", staticmethod(lambda mp, idx: freed.append(1)), raising=False)
    assert t.pdflip_aor_reap(set()) >= 1 and freed


def test_the_drain_prestart_starts_the_read_before_the_verdicts_and_the_reap_frees_rows_of_gone_requests(monkeypatch):
    store, t, (n1, n2, n3, n4, n5) = _world(monkeypatch)
    req = R._req(5 * R.PAGE, sad=0, rid="r-drain")
    with envs.FLLIPER_PDFLIP_ANCHOR_ONLY_READ.override(True):
        assert _pass(t, req) == (0, True), "started in the drain: the verdict that follows already holds"
        store.gate.set()
        assert _wait_done(req)
        freed = []
        monkeypatch.setattr(type(t), "_s90b_free_rows", staticmethod(lambda mp, idx: freed.append(1)), raising=False)
        assert t.pdflip_aor_reap(set()) >= 1 and freed, "the request left the queue: the landed row is given back"


def test_a_bare_tree_that_the_scheduler_did_not_arm_keeps_the_synchronous_read(monkeypatch):
    store, t, (n1, n2, n3, n4, n5) = _world(monkeypatch)
    t.__dict__.pop("_aor_async_armed")
    store.gate.set()
    req = R._req(5 * R.PAGE, sad=0, rid="r-bare")
    with envs.FLLIPER_PDFLIP_ANCHOR_ONLY_READ.override(True):
        assert t.pdflip_anchor_only_read(req) == 4 * R.PAGE
    assert set(store.threads) == {threading.current_thread().name}


def test_review_b2_1_a_reaped_job_is_never_found_again_by_a_request_that_comes_back(monkeypatch):
    store, t, (n1, n2, n3, n4, n5) = _world(monkeypatch)
    store.gate.set()
    req = R._req(5 * R.PAGE, sad=0, rid="r-back")
    freed = []
    monkeypatch.setattr(type(t), "_s90b_free_rows", staticmethod(lambda mp, idx: freed.append(1)), raising=False)
    with envs.FLLIPER_PDFLIP_ANCHOR_ONLY_READ.override(True):
        assert _pass(t, req) == (0, True)
        assert _wait_done(req)
        old = list(req.__dict__["_aor_jobs"].values())
        assert t.pdflip_aor_reap(set()) >= 1 and len(freed) == 1, "the request left the queue: row freed once"
        assert all(j.reaped for j in old)
        assert "_aor_jobs" not in req.__dict__ and "_aor_flow" not in req.__dict__ and "_aor_missed" not in req.__dict__, "the request starts clean when it returns"
        t.pdflip_aor_reap(set())
        assert len(freed) == 1, "never freed twice"
        # a stale job that is still on the request (reaped by someone else) is no job
        stale = old[0]
        req.__dict__["_aor_jobs"] = {stale.depth: stale}
        req.__dict__["_aor_flow"] = (stale.depth, 0)
        assert _pass(t, req)[1] is True, "a fresh read is started, the reaped job is not consumed"
        assert stale not in req.__dict__["_aor_jobs"].values()


def test_review_b2_3_b2_5_more_than_one_rank_or_pipeline_stages_read_synchronously(monkeypatch):
    for attr in ("tp_world_size", "pp_size"):
        store, t, (n1, n2, n3, n4, n5) = _world(monkeypatch)
        store.gate.set()
        t.__dict__[attr] = 2
        req = R._req(5 * R.PAGE, sad=0, rid="r-" + attr)
        with envs.FLLIPER_PDFLIP_ANCHOR_ONLY_READ.override(True):
            got = t.pdflip_anchor_only_read(req)
        assert got == 4 * R.PAGE and set(store.threads) == {threading.current_thread().name}, attr
        assert not t.__dict__.get("_aor_pending")


def test_review_b2_4_a_hung_worker_starts_no_new_read_and_no_fallback_read(monkeypatch):
    store, t, (n1, n2, n3, n4, n5) = _world(monkeypatch)
    aar.mark_hung()
    req = R._req(5 * R.PAGE, sad=0, rid="r-hung")
    with envs.FLLIPER_PDFLIP_ANCHOR_ONLY_READ.override(True):
        assert _pass(t, req) == (0, False)
    assert store.threads == [] and aar.STATS["submitted"] == 0
    assert "_aor_jobs" not in req.__dict__ and "_aor_flow" not in req.__dict__


def test_review_b2_1_the_hold_is_the_prestarts_merker_of_this_pass_not_a_new_evaluation(monkeypatch):
    store, t, (n1, n2, n3, n4, n5) = _world(monkeypatch)
    req = R._req(5 * R.PAGE, sad=0, rid="r-merker")
    with envs.FLLIPER_PDFLIP_ANCHOR_ONLY_READ.override(True):
        assert _pass(t, req) == (0, True)
        store.gate.set()
        assert _wait_done(req)
        assert t.check_prefetch_progress("r-merker") is False, "same pass: the merker still stands, whatever the clock / done say"
        t.pdflip_aor_begin_pass()
        assert t.check_prefetch_progress("r-merker") is True, "a new pass without a prestart: no hold"


def test_review_r2_a_reaped_read_clears_the_one_read_per_depth_memo_so_a_returning_request_reads_again(monkeypatch):
    store, t, (n1, n2, n3, n4, n5) = _world(monkeypatch)
    store.gate.set()
    req = R._req(5 * R.PAGE, sad=0, rid="r-memo")
    monkeypatch.setattr(type(t), "_s90b_free_rows", staticmethod(lambda mp, idx: None), raising=False)
    with envs.FLLIPER_PDFLIP_ANCHOR_ONLY_READ.override(True):
        assert _pass(t, req) == (0, True)
        assert _wait_done(req)
        assert 5 * R.PAGE in getattr(req, "_pdflip_aor_tried", {}), "the flow's first read is memoed"
        assert t.pdflip_aor_reap(set()) >= 1
        assert 5 * R.PAGE not in getattr(req, "_pdflip_aor_tried", {}), "reaped: the memo of that depth is void"
        n_before = len(store.threads)
        assert _pass(t, req) == (0, True)
        assert _wait_done(req) and len(store.threads) == n_before + 1, "the returning request reads again"


def test_review_r1_the_hold_follows_the_flow_state(monkeypatch):
    store, t, (n1, n2, n3, n4, n5) = _world(monkeypatch)
    req = R._req(5 * R.PAGE, sad=0, rid="r-flowhold")
    with envs.FLLIPER_PDFLIP_ANCHOR_ONLY_READ.override(True):
        _, held = _pass(t, req)
        assert held is (req.__dict__.get("_aor_flow") is not None) is True
        store.gate.set()
        assert _wait_done(req)
        monkeypatch.setattr(aar, "timeout_s", lambda env=None: 0.0)   # clock says "timed out", done says "landed": the flow state alone decides within the pass
        _, held = _pass(t, req)
        assert held is (req.__dict__.get("_aor_flow") is not None)
