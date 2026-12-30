# SPDX-License-Identifier: Apache-2.0
"""formhp-qmadmit-zulassung-1111 (review to c6064e26b8): the loading_match hold gets a deadline, the
RUN start only sets preload_wait with a free seat, and ``nospace`` / ``hold_t0`` stay bounded.

THE HOLE (review): both loading_match holds in formhp_preload.step() had NO deadline. An expired load keeps
its node in ``ongoing_load_back`` / ``_formhp_preload_nodes`` (the timeout branch of _poll_flight clears the
flight but never the node marks), so loading_match held EVERY head matching that node -- forever.

Pinned here (CPU, plain pytest, never -n):
* (a) a head held by a FOREIGN flight is held at most ``FLLIPER_FORMHP_PRELOAD_MAX_S`` from the FIRST hold
  (hold_t0); after that: READY with state ``timeout`` (counted) and NOT held again; before the deadline the
  hold stands (PENDING) -- even after the flight itself already expired (the node mark outlives the flight);
* (b) try_start: preload_wait True with a free seat and a loading head, False when every seat of the
  composition is taken (the §69 full branch holds the head anyway);
* (c) nospace/hold_t0 are trimmed like state (last 256 above 512) and dropped by forget(rid); _judge drops a
  stale nospace entry when it re-judges the head.

Mutants: Frist (a) removed -> the deadline test stays red on the old always-PENDING; preload_wait without
the seat condition -> the full-seat case goes red; nospace trim removed -> the trim test goes red.
"""
from __future__ import annotations

import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(__file__))

import pytest  # noqa: E402

import test_formhp_seatbundle_1108 as SB  # noqa: E402  (its RUN world: _world / _Drv / the clock fixture)
from flliper.srt import formhp_preload as FP  # noqa: E402
from flliper.srt.speculative import formhp_round_run_sched as rs  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=8, suite="base-a-test-cpu")

_env = SB._env       # the seat-bundle fixture (clock, env scrub)


@pytest.fixture(autouse=True)
def _run_on(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_PRELOAD", raising=False)      # preload default AN
    yield


# --------------------------------------------------------------------------- doubles (same surface as the coherence file)
class _Node:
    def __init__(self, nid, parent=None, evicted=True):
        self.id = nid
        self.parent = parent
        self.evicted = evicted


class _Tree:
    def __init__(self, avail=1_000_000):
        self.cache_controller = object()
        self.ongoing_load_back = {}
        self.root_node = _Node(0, evicted=False)
        self.token_to_kv_pool_allocator = types.SimpleNamespace(available_size=lambda: avail)
        self.calls = []
        self.landed = False

    def load_back(self, node, mem_quota=None, req=None):
        self.calls.append(("load_back", node.id))
        self.ongoing_load_back[node.id] = object()
        return True

    def ready_to_load_host_cache(self):
        self.calls.append(("start_loading",))
        return 0

    def loading_check(self):
        self.calls.append(("loading_check",))
        if self.landed:
            self.ongoing_load_back.clear()


class _Head:
    def __init__(self, rid, node, host_hit=4096, mamba_hit=1):
        self.rid = rid
        self.node = node
        self._hit = (host_hit, mamba_hit)
        self.host_hit_length = self.mamba_host_hit_length = 0
        self.best_match_node = None
        self.origin_input_ids = []

    def init_next_round_input(self, tree, cow_mamba=None):
        self.host_hit_length, self.mamba_host_hit_length = self._hit
        self.best_match_node = self.node


def _sched(head, tree):
    s = types.SimpleNamespace(tree_cache=tree, waiting_queue=[head], _formhp_solo=True)
    s._publish_rank_alone_evict_floor = lambda avail: None
    return s


# --------------------------------------------------------------------------- (a) the hold deadline
def test_foreign_flight_hold_expires_at_max_s_then_the_head_is_free_and_not_held_again(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PRELOAD_MAX_S", "9")
    tree = _Tree()
    head_a = _Head("hA", _Node(77))
    s = _sched(head_a, tree)
    assert FP.step(s, now=1000.0) == FP.PENDING                      # flight starts for hA (node 77 loading)
    head_b = _Head("hB", _Node(77))                                  # shares the loading node
    s.waiting_queue = [head_b]
    assert FP.step(s, now=1005.0) == FP.PENDING                      # held through the foreign flight (episode starts)
    b = FP.books(s)
    assert b["hold_t0"]["hB"] == [1005.0, 1005.0]                    # episode list [t0, last]: the deadline starts at the FIRST hold of the episode
    assert FP.step(s, now=1009.5) == FP.PENDING                      # the FLIGHT is already expired (t0 1000 + 9 s), the hold is not: gap 4.5 s (< EPISODE_GAP_S) keeps ONE episode
    assert b["n"]["timeouts"] == 1                                   # the flight's own timeout was counted there
    assert b["hold_t0"]["hB"] == [1005.0, 1009.5]                    # one episode: the first stamp stands, the last moved
    assert FP.step(s, now=1014.5) == FP.READY                        # 9.5 s inside the episode (> MAX_S 9): back to the pass
    assert b["state"]["hB"] == "timeout" and b["n"]["timeouts"] == 2
    assert "hB" not in b["hold_t0"]                                  # the expired hold is cleaned up
    assert FP.step(s, now=1015.0) == FP.READY                        # NOT held again despite the stale node mark
    assert b["n"]["timeouts"] == 2                                   # counted once, not per round


def test_hold_within_the_deadline_is_unaffected_and_a_second_head_gets_its_own_timer():
    tree = _Tree()
    head_a = _Head("hA", _Node(77))
    s = _sched(head_a, tree)
    assert FP.step(s, now=1000.0) == FP.PENDING
    head_b = _Head("hB", _Node(77))
    s.waiting_queue = [head_b]
    now = 1000.5
    while now < 1025.0:
        assert FP.step(s, now=now) == FP.PENDING                     # rounds in cadence (gap 3 s < EPISODE_GAP_S): ONE episode
        now += 3.0
    assert FP.step(s, now=1025.0) == FP.PENDING                      # 24.5 s into the episode (< MAX_S 30): still held
    b = FP.books(s)
    assert b["hold_t0"]["hB"] == [1000.5, 1025.0]                    # one episode: the timer keeps the FIRST stamp, the last moved
    assert b["n"]["timeouts"] == 0


def test_landing_and_forget_drop_the_hold_timer():
    tree = _Tree()
    head_a = _Head("hA", _Node(77))
    s = _sched(head_a, tree)
    FP.step(s, now=1000.0)
    head_b = _Head("hB", _Node(77))
    s.waiting_queue = [head_b]
    assert FP.step(s, now=1001.0) == FP.PENDING
    assert "hB" in FP.books(s)["hold_t0"]
    FP.forget(s, "hB")
    assert "hB" not in FP.books(s)["hold_t0"]                        # forget cleans the hold timer with the head
    # landing cleans the flight rid's timer
    s.waiting_queue = [head_a]
    head_a2 = _Head("hC", _Node(88))
    s.waiting_queue = [head_a2]
    FP.books(s)["hold_t0"]["hC"] = 999.0
    tree.landed = True
    assert FP.step(s, now=1002.0) == FP.PENDING                      # hC judged on its own node 88 -> load starts
    assert FP.books(s)["flight"]["rid"] == "hC"
    tree.landed = True
    assert FP.step(s, now=1003.0) == FP.READY                        # hC's load lands
    assert "hC" not in FP.books(s)["hold_t0"]


# --------------------------------------------------------------------------- (c) bounded books
def test_trim_bounds_nospace_and_hold_t0_like_state():
    s = types.SimpleNamespace(_formhp_solo=True)
    b = FP.books(s)
    for d in ("state", "nospace", "hold_t0"):
        book = b.setdefault(d, {})
        for i in range(600):
            book[f"r{i}"] = i
    FP._trim(b)
    for d in ("state", "nospace", "hold_t0"):
        assert len(b[d]) == 256, d
        assert "r0" not in b[d] and "r343" not in b[d]               # the oldest 344 are gone
        assert "r344" in b[d] and "r599" in b[d]                     # the newest 256 stand


def test_forget_drops_the_nospace_entry_and_a_rejudge_replaces_it():
    tree = _Tree(avail=200_000)
    head = _Head("h1", _Node(77))
    s = _sched(head, tree)
    b = FP.books(s)
    b["state"]["h1"] = "no_space"
    b["nospace"] = {"h1": 50_000}
    FP.forget(s, "h1")
    assert "h1" not in b["state"] and "h1" not in b["nospace"]       # forget clears both with the head
    b["state"]["h1"] = "no_space"
    b["nospace"] = {"h1": 50_000}
    assert FP._judge(s, tree, b, head, "h1", 1000.0) == FP.PENDING   # a fresh judgement runs
    assert b["nospace"] == {}                                        # the stale room verdict is gone with it


# --------------------------------------------------------------------------- (b) preload_wait only with a free seat
def _start_run(n_run, seats):
    """One try_start over the seat-bundle world: n_run rows on ``seats`` seats, the head's load in flight."""
    drv = types.SimpleNamespace(fallbacks={}, start=lambda *a, **k: True)
    worker = types.SimpleNamespace(cxxrun_offer=lambda batch: (drv, 1, 0, 64),
                                   cxxrun_end=lambda batch, end: None)
    st, sched, _sb, _b6 = SB._world(n_run=n_run, seats=seats)
    st.worker = worker
    st.batch = None                                                  # the RUN is not started yet (active() False)
    st.driver = None
    sched.__dict__["_fp_books"] = {"state": {}, "flight": {"rid": "w0"}}   # the head w0's load is in flight
    batch = types.SimpleNamespace(reqs=[types.SimpleNamespace(rid=f"r{i}", origin_input_ids=[]) for i in range(n_run)],
                                  forward_mode=types.SimpleNamespace(is_decode=lambda: True))
    assert rs.try_start(sched, batch) is True
    return st


def test_preload_wait_set_only_with_a_free_seat():
    st = _start_run(n_run=3, seats=6)                                # a free seat, loading head -> the ask waits for the ack
    assert st.preload_wait is True
    st = _start_run(n_run=6, seats=6)                                # every seat of the composition taken: the §69 full branch holds anyway
    assert st.preload_wait is False


def test_preload_wait_not_set_without_a_loading_head():
    drv = types.SimpleNamespace(fallbacks={}, start=lambda *a, **k: True)
    worker = types.SimpleNamespace(cxxrun_offer=lambda batch: (drv, 1, 0, 64),
                                   cxxrun_end=lambda batch, end: None)
    st, sched, _sb, _b6 = SB._world(n_run=3, seats=6)
    st.worker = worker
    st.batch = None
    st.driver = None                                                 # no _fp_books: nothing loads
    batch = types.SimpleNamespace(reqs=[types.SimpleNamespace(rid=f"r{i}", origin_input_ids=[]) for i in range(3)],
                                  forward_mode=types.SimpleNamespace(is_decode=lambda: True))
    assert rs.try_start(sched, batch) is True
    assert st.preload_wait is False


if __name__ == "__main__":
    import unittest

    unittest.main()
