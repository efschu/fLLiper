# SPDX-License-Identifier: Apache-2.0
"""formhp-admitready-1110 FORMHP-PRELOAD: a waiting request is admitted only when its prefix is resident; the decode never waits for the load-back.

The rule of 10.11. (formhp_preload.py). Pinned, CPU only, plain pytest, never -n:

* (a) an arrival whose prefix is not resident does NOT end the running decode (``drv.asked`` stays 0 while the load is in flight, the rounds go on);
* (b) no seat ask -> no pass -> no admission -> no bs rise before the ack; the ask goes out exactly once when the load landed;
* (c) the admission after the event needs no new match: ONE peek per rid (``init_next_round_input``), polls reap the ack with ``loading_check`` only;
* (d) the node a load is running into stays locked until the ack (a locked node survives ``evict``, an unlocked one does not) and the step never unlocks it;
* a request that no longer fits after the preload holds nothing: no ongoing load, no lock, no mamba slot -- it waits without a leak;
* off switch (``FLLIPER_FORMHP_PRELOAD=0``), an error, a timeout and a load that does not fit all end in the old path (the pass loads);
* MUTANTS: the preload step always "ready" (the arrival asks at once) is caught by (a); a step that never reaps (loading_check removed) is caught by (b).
"""

from __future__ import annotations

import importlib.util
import os
import sys
import types
from array import array

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(__file__))

import pytest  # noqa: E402

import test_formhp_seatbundle_1108 as SB  # noqa: E402  (its RUN world: _world / _Drv / the clock fixture)
from flliper.srt import formhp_preload as FP  # noqa: E402
from flliper.srt.mem_cache.base_prefix_cache import DecLockRefParams, InsertParams, MatchPrefixParams  # noqa: E402
from flliper.srt.mem_cache.radix_cache import RadixKey  # noqa: E402
from flliper.srt.speculative import formhp_round_run_sched as rs  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

_env = SB._env       # the seat-bundle fixture (clock, env scrub) for every test of this file
_BUILDER = os.path.join(os.path.dirname(__file__), "..", "mem_cache", "_hybrid_tree_builder.py")


# ------------------------------------------------------------------------------------------------ doubles
class _Head:
    """A waiting request as the preload reads it after ``init_next_round_input``."""

    def __init__(self, rid, host_hit=4096, mamba_hit=1, node=None):
        self.rid = rid
        self.origin_input_ids = []
        self._hit = (host_hit, mamba_hit)
        self.node = node or types.SimpleNamespace(id=77, evicted=True)
        self.peeks = 0
        self.mamba_pool_idx = None
        self.host_hit_length = self.mamba_host_hit_length = 0
        self.best_match_node = None

    def init_next_round_input(self, tree, cow_mamba=None):
        assert cow_mamba is False, "the peek takes no mamba slot"
        self.peeks += 1
        self.host_hit_length, self.mamba_host_hit_length = self._hit
        self.best_match_node = self.node


class _Tree:
    """The surface the preload touches: load_back / ready_to_load_host_cache / loading_check / ongoing_load_back / the allocator."""

    def __init__(self, avail=1_000_000, load_ok=True):
        self.cache_controller = object()
        self.ongoing_load_back = {}
        self.token_to_kv_pool_allocator = types.SimpleNamespace(available_size=lambda: avail)
        self.load_ok, self.calls, self.landed = load_ok, [], False

    def load_back(self, node, mem_quota=None, req=None):
        self.calls.append(("load_back", node.id, mem_quota, req))
        if self.load_ok:
            self.ongoing_load_back[node.id] = object()       # the lock stays until the ack
        return self.load_ok

    def ready_to_load_host_cache(self):
        self.calls.append(("start_loading",))
        return 0

    def loading_check(self):
        self.calls.append(("loading_check",))
        if self.landed:
            self.ongoing_load_back.clear()


def _sched(head, tree):
    s = types.SimpleNamespace(waiting_queue=[head], tree_cache=tree, _formhp_solo=True)
    s.published = []
    s._publish_rank_alone_evict_floor = lambda avail: s.published.append(avail)
    return s


# ------------------------------------------------------------------------------------------------ the state machine
def test_pending_until_the_ack_then_ready_with_one_peek_and_no_new_match():
    head, tree = _Head("w0"), _Tree()
    s = _sched(head, tree)
    assert FP.step(s) == FP.PENDING                                  # peek + load_back(req=None) + start_loading
    assert [c[0] for c in tree.calls] == ["load_back", "start_loading"]
    assert tree.calls[0][3] is None and tree.calls[0][2] == 1_000_000 - 8192     # node based; quota = free minus the decode reservation margin
    assert s.published == [1_000_000]                                # the (solo) host publishes its floor for load_back's room decision
    for _ in range(5):
        assert FP.step(s) == FP.PENDING                              # the RUN goes on; polls only reap
    assert head.peeks == 1 and sum(1 for c in tree.calls if c[0] == "load_back") == 1
    tree.landed = True
    assert FP.step(s) == FP.READY and not tree.ongoing_load_back     # (c) landed: the lock is gone
    for _ in range(3):
        assert FP.step(s) == FP.READY
    assert head.peeks == 1, "the admission after the event needs no new match from the preload"
    assert sum(1 for c in tree.calls if c[0] == "load_back") == 1


def test_no_hit_and_no_fit_and_refused_hand_the_head_to_the_pass_unchanged():
    h, t = _Head("a", host_hit=0, mamba_hit=0, node=types.SimpleNamespace(id=1, evicted=False)), _Tree()
    assert FP.step(_sched(h, t)) == FP.READY and not t.calls          # nothing in L2/L3: the pass admits as before
    h, t = _Head("b", host_hit=500_000), _Tree(avail=100_000)
    assert FP.step(_sched(h, t)) == FP.READY and not t.calls          # does not fit beside the decode reservation: the pass decides
    h, t = _Head("c"), _Tree(load_ok=False)
    s = _sched(h, t)
    assert FP.step(s) == FP.READY and s.__dict__["_fp_books"]["flight"] is None and not t.ongoing_load_back


def test_a_request_that_does_not_fit_after_the_preload_holds_nothing():
    head, tree = _Head("w1"), _Tree()
    s = _sched(head, tree)
    FP.step(s)
    tree.landed = True
    assert FP.step(s) == FP.READY
    # the pass now cannot admit it (no room for its rest): the preload left no ongoing load, no flight, no mamba slot, no per-request lock to give back
    assert tree.ongoing_load_back == {} and s.__dict__["_fp_books"]["flight"] is None and head.mamba_pool_idx is None
    FP.forget(s, "w1")
    assert "w1" not in s.__dict__["_fp_books"]["state"]


def test_off_error_and_timeout_end_in_the_old_path(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PRELOAD", "0")
    head, tree = _Head("w2"), _Tree()
    s = _sched(head, tree)
    assert FP.step(s) is None and head.peeks == 0 and not tree.calls
    monkeypatch.delenv("FLLIPER_FORMHP_PRELOAD")
    s.tree_cache.load_back = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom"))
    assert FP.step(s) is None and s.__dict__["_fp_books"]["n"]["errors"] == 1 and s.__dict__["_fp_books"]["flight"] is None
    # timeout: the head goes back to the pass
    head, tree = _Head("w3"), _Tree()
    s = _sched(head, tree)
    assert FP.step(s, now=100.0) == FP.PENDING
    assert FP.step(s, now=100.0 + 31.0) == FP.READY and s.__dict__["_fp_books"]["n"]["timeouts"] == 1
    s2 = types.SimpleNamespace(waiting_queue=[head], tree_cache=tree, _formhp_solo=False)
    assert FP.step(s2) is None                                       # not the Form B host


def test_a_second_head_is_not_held_by_the_first_ones_load():
    h0, h1, tree = _Head("w4"), _Head("w5", node=types.SimpleNamespace(id=78, evicted=True)), _Tree()
    s = _sched(h0, tree)
    assert FP.step(s) == FP.PENDING
    s.waiting_queue = [h1, h0]                                       # the order changed: another request is the head now
    assert FP.step(s) == FP.READY                                    # one load at a time; this head goes to the pass as before
    assert sum(1 for c in tree.calls if c[0] == "load_back") == 1


# ------------------------------------------------------------------------------------------------ (d) the lock a load runs under
def test_d_a_locked_node_survives_evict_until_the_ack_releases_it():
    spec = importlib.util.spec_from_file_location("_t_build_preload1110", _BUILDER)
    T = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(T)
    cache, pool, kalloc = T._build()
    toks = list(range(5000, 5000 + 128))
    slot = pool.mamba_allocator.alloc(1)
    cache.insert(InsertParams(key=RadixKey(array("q", toks)), value=kalloc.alloc(128), mamba_value=slot.reshape(1)))
    node = cache.match_prefix(MatchPrefixParams(key=RadixKey(array("q", toks)))).last_device_node
    lock = cache.inc_lock_ref(node)                                  # what load_back leaves behind in ongoing_load_back until the ack
    from flliper.srt.mem_cache.base_prefix_cache import EvictParams

    cache.evict(EvictParams(num_tokens=10 ** 6))
    assert len(cache.match_prefix(MatchPrefixParams(key=RadixKey(array("q", toks)))).device_indices) == 128, "a locked (loading) prefix is not evicted"
    cache.dec_lock_ref(node, lock.to_dec_params())                   # the ack
    cache.evict(EvictParams(num_tokens=10 ** 6))
    assert len(cache.match_prefix(MatchPrefixParams(key=RadixKey(array("q", toks)))).device_indices) < 128


def test_d_the_step_never_unlocks_or_evicts():
    head, tree = _Head("w6"), _Tree()
    s = _sched(head, tree)
    FP.step(s)
    for _ in range(4):
        FP.step(s)
    assert tree.ongoing_load_back and all(c[0] in ("load_back", "start_loading", "loading_check") for c in tree.calls)


# ------------------------------------------------------------------------------------------------ the RUN: (a) and (b)
def _arrival_world(preload):
    st, sched, drv, b3 = SB._world(n_run=3)            # 3 of 6 seats: a free seat
    st.seat_ev = None
    sched.waiting_queue = []
    sched._formhp_preload_step = preload
    for _ in range(9):
        assert rs.loop_step(sched)
    sched.waiting_queue.append(types.SimpleNamespace(rid="new", origin_input_ids=[]))
    return st, sched, drv, b3


class _Script:
    """A preload that answers pending for ``n`` polls, then ready."""

    def __init__(self, n):
        self.n, self.calls = n, 0

    def __call__(self):
        self.calls += 1
        return "pending" if self.calls <= self.n else "ready"


def _run_arrival(preload, rounds=30):
    st, sched, drv, b3 = _arrival_world(preload)
    done0 = drv.done
    asked_at, n = [], 0
    for i in range(rounds * 3):
        if not rs.loop_step(sched, recv_n=1 if i == 0 else 0):
            break
        if drv.asked and not asked_at:
            asked_at.append(drv.done - done0)
    return st, drv, done0, asked_at


def test_a_b_the_arrival_does_not_end_the_run_until_the_prefix_landed():
    pre = _Script(12)                                                # 12 scheduler iterations pending = 4 consumed rounds (3 iterations per round here)
    st, drv, done0, asked_at = _run_arrival(pre)
    assert st.preload_holds == 1 and st.seat_asks == 1 and drv.asked == 1
    assert asked_at and asked_at[0] >= 4, f"the decode ran on for {asked_at} rounds before the ask (the load was in flight for 4 rounds)"
    assert st.seat_events == {"arrival": 1}                          # the arrival was the one event; the ask came from the ack, not from a second event
    assert pre.calls == 13                                           # 12 pending polls + the ready that frees the ask


def test_b_no_ask_while_pending_however_many_rounds_pass():
    st, drv, done0, asked_at = _run_arrival(_Script(10 ** 6), rounds=25)
    assert drv.asked == 0 and drv.done - done0 >= 20 and st.preload_wait is True      # the decode went on for 20+ rounds, nobody was asked for


def test_the_old_path_without_a_preload_asks_at_the_arrival():
    st, drv, done0, asked_at = _run_arrival(lambda: None)
    assert drv.asked == 1 and asked_at and asked_at[0] <= 1


def test_mutant_always_ready_asks_at_once_and_is_caught_by_the_pending_test():
    st, drv, done0, asked_at = _run_arrival(lambda: "ready")
    assert asked_at and asked_at[0] <= 1                             # the (a) assertion ``>= 4`` would fail on this: red against the fix


def test_mutant_a_step_that_never_reaps_never_frees_the_ask():
    head, tree = _Head("w7"), _Tree()
    tree.loading_check = lambda: None                                # the ack is never reaped
    s = _sched(head, tree)
    FP.step(s)
    tree.landed = True
    t0 = s.__dict__["_fp_books"]["flight"]["t0"]
    assert FP.step(s, now=t0 + 1.0) == FP.PENDING                    # still held ...
    assert FP.step(s, now=t0 + 1000.0) == FP.READY                   # ... and only the timeout hands the head back (counted)
    assert s.__dict__["_fp_books"]["n"]["timeouts"] == 1


def test_the_full_seat_held_round_starts_the_preload_while_the_head_waits_for_a_seat():
    from flliper.srt.managers.scheduler import Scheduler

    head, tree = _Head("w8"), _Tree()
    s = _sched(head, tree)
    s.enable_hicache_storage = False
    s._drain_prefetch_progress = lambda: {}
    s._hicache_iteration_service = lambda: None
    assert Scheduler._formhp_run_full_pass(s, types.SimpleNamespace(reqs=[])) is True
    assert [c[0] for c in tree.calls] == ["load_back", "start_loading"]         # every seat taken: the prefix comes back in the waiting time
    assert Scheduler._formhp_preload_step(s) == FP.PENDING


def test_boot_proof_one_line_per_landed_load_and_one_stats_line_per_minute(caplog):
    import logging

    head, tree = _Head("w9", host_hit=4096, mamba_hit=1), _Tree()
    s = _sched(head, tree)
    with caplog.at_level(logging.INFO, logger=FP.logger.name):
        assert FP.step(s, now=1000.0) == FP.PENDING
        tree.landed = True
        assert FP.step(s, now=1000.0 + 2.5) == FP.READY
        landed = [r.getMessage() for r in caplog.records if " landed rid=" in r.getMessage()]
        assert len(landed) == 1 and "rid=w9" in landed[0] and "tokens=4096" in landed[0] and "mamba_host_hit=1" in landed[0] and "ms=2500" in landed[0], landed
        assert not [r for r in caplog.records if "peeks=" in r.getMessage()], "no stats line inside the first minute"
        FP.step(s, now=1000.0 + 61.0)
        stats = [r.getMessage() for r in caplog.records if "peeks=" in r.getMessage()]
        assert len(stats) == 1 and "started=1" in stats[0] and "landed=1" in stats[0] and "load_ms_avg=2500" in stats[0], stats
        FP.step(s, now=1000.0 + 62.0)
        assert len([r for r in caplog.records if "peeks=" in r.getMessage()]) == 1, "one line per minute, not per call"


def test_a_preloaded_request_is_draft_cold_although_the_pass_sees_a_device_hit(monkeypatch):
    """7xc4e: the preload brings the prefix back BEFORE the pass, so ``needs_host_load_back`` is False there -- but the restored pages carry no draft KV.
    The mark the preload sets makes ``_prefix_came_through_host`` (and with it draft_cold_reason / the seed round) see the request as cold."""
    from flliper.srt.managers import phase_flip_draft_bootstrap as B

    head, tree = _Head("w10"), _Tree()
    s = _sched(head, tree)
    assert FP.step(s) == FP.PENDING and head.formhp_preloaded is True
    tree.landed = True
    assert FP.step(s) == FP.READY
    head.host_hit_length = head.mamba_host_hit_length = 0           # the pass: the prefix is a device hit now
    head.needs_host_load_back = lambda: False
    assert B._prefix_came_through_host(head) is True                 # cold by the mark
    warm = types.SimpleNamespace(rid="x", needs_host_load_back=lambda: False)
    assert B._prefix_came_through_host(warm) is False                # an ordinary device hit stays warm
    no_hit = _Head("w11", host_hit=0, mamba_hit=0, node=types.SimpleNamespace(id=1, evicted=False))
    FP.step(_sched(no_hit, _Tree()))
    assert not getattr(no_hit, "formhp_preloaded", False)            # nothing was loaded: no mark
