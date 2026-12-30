# SPDX-License-Identifier: Apache-2.0
"""formhp-qmadmit-zulassung-1111 A1 (review 1111): the hold deadline counts per EPISODE.

THE HOLE (review A1): hold_t0 was a setdefault scalar per rid and popped only for the FLIGHT's rid at the landing.
A head held because of a FOREIGN flight kept its t0 after that flight landed; a later, NEW hold of the same head
expired at once (MAX_S already gone since the old t0). FIX pinned here: hold_t0[rid] = [t0, last]; a gap
now - last > EPISODE_GAP_S starts a NEW episode (t0 = now); the MAX_S deadline runs only INSIDE one episode; every
spot where the hold no longer greps (step: loading_match false / head back at the pass; landing in _poll_flight:
hold_t0 cleared for ALL heads that held on the landed node) drops the entry at once.

Pinned here (CPU, plain pytest, never -n):
* (1) episode 1 at t=0, a NEW episode at t=100 -> PENDING both times (the probe form, cf.
      test/registered/unit/pdflip/test_review_probe_qmadmit_1111.py::test_probe_preload_hold_deadline_is_per_episode);
* (2) inside ONE episode (rounds well inside EPISODE_GAP_S) the old Frist stands: up to MAX_S PENDING, right after
      it READY with state "timeout" -- counted once, entry cleaned, never held again;
* (3) after a landing hold_t0 is EMPTY (_poll_flight landing site; the helper doubles come from
      test_formhp_preload_deadline_1111.py);
* (4) loading_match turns false WITHOUT a landing -> hold_t0[rid] is gone at once and the head goes back to the
      pass without a forced "timeout" state.

Mutants: EPISODE_GAP check removed (always the same episode) -> (1) red; the clear at the landing removed -> (3) red.
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(__file__))

import pytest  # noqa: E402

import test_formhp_preload_deadline_1111 as DL  # noqa: E402  (helper doubles: _Node / _Tree / _Head / _sched, _env)
from flliper.srt import formhp_preload as FP  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=6, suite="base-a-test-cpu")

_env = DL._env       # the seat-bundle fixture (clock, env scrub)


@pytest.fixture(autouse=True)
def _run_on(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_PRELOAD", raising=False)        # preload default AN
    monkeypatch.delenv("FLLIPER_FORMHP_PRELOAD_MAX_S", raising=False)  # deadline default 30 s
    yield


def _books():
    return {"state": {}, "n": {k: 0 for k in FP._COUNTS}}


# --------------------------------------------------------------------------- (1) episodes
def test_hold_after_a_long_gap_starts_a_new_episode():
    """(1) probe form: episode 1 at t=0 PENDING; at t=100 (gap > EPISODE_GAP_S) a NEW episode: PENDING again."""
    b = _books()
    assert FP._hold_with_deadline(b, "head", 0.0) == FP.PENDING          # episode 1 (held for another flight)
    assert b["hold_t0"]["head"] == [0.0, 0.0]
    assert FP._hold_with_deadline(b, "head", 100.0) == FP.PENDING, "episode 2 expired at its first round"
    assert b["hold_t0"]["head"] == [100.0, 100.0]                         # t0 moved to the episode start, no stale stamp
    assert b["state"].get("head") is None and b["n"]["timeouts"] == 0


# --------------------------------------------------------------------------- (2) the Frist inside one episode
def test_hold_expires_inside_one_episode_after_max_s():
    """(2) rounds in cadence (0.5 s grid, far inside EPISODE_GAP_S): PENDING up to MAX_S (default 30), READY with
    state timeout right after it -- the existing Frist semantics stand inside one episode."""
    b = _books()
    t = 0.0
    while t <= 30.0:                                                      # one continuous episode
        assert FP._hold_with_deadline(b, "head", t) == FP.PENDING, t
        t += 0.5
    assert FP._hold_with_deadline(b, "head", t) == FP.READY               # 30.5 s inside the episode: back to the pass
    assert b["state"]["head"] == "timeout" and b["n"]["timeouts"] == 1
    assert "head" not in b["hold_t0"]
    assert FP._hold_with_deadline(b, "head", t + 0.5) == FP.READY         # never held again despite the node mark
    assert b["n"]["timeouts"] == 1                                        # counted once, not per round


# --------------------------------------------------------------------------- (3) clearing at the landing
def test_landing_empties_hold_t0_for_every_held_head():
    """(3) _poll_flight landing site: ANY landing clears hold_t0 COMPLETELY -- the holds of all heads that held on
    the landed node are over; each starts a fresh episode at its next hold."""
    tree = DL._Tree()
    head_a = DL._Head("hA", DL._Node(77))
    s = DL._sched(head_a, tree)
    assert FP.step(s, now=1000.0) == FP.PENDING                           # hA's own load starts on node 77
    head_b = DL._Head("hB", DL._Node(77))
    s.waiting_queue = [head_b]
    assert FP.step(s, now=1001.0) == FP.PENDING                           # hB held through the foreign flight
    b = FP.books(s)
    assert b["hold_t0"] == {"hB": [1001.0, 1001.0]}
    b["hold_t0"]["hZ"] = [500.0, 500.0]                                   # another head that held on this node
    tree.landed = True
    FP.step(s, now=1002.0)                                                # the ack lands
    assert b["hold_t0"] == {}                                             # every holder of the node starts fresh


# --------------------------------------------------------------------------- (4) loading_match false: drop at once
def test_loading_match_turning_false_drops_the_head_hold_timer():
    """(4) loading_match stops applying WITHOUT a landing (the node mark is gone): step drops hold_t0[rid] right
    there and hands the head back -- READY, no forced "timeout" state."""
    tree = DL._Tree()
    head_a = DL._Head("hA", DL._Node(77))
    s = DL._sched(head_a, tree)
    assert FP.step(s, now=1000.0) == FP.PENDING
    head_b = DL._Head("hB", DL._Node(77), host_hit=0, mamba_hit=0)        # judged without a load: READY
    s.waiting_queue = [head_b]
    assert FP.step(s, now=1001.0) == FP.PENDING
    b = FP.books(s)
    assert b["hold_t0"].get("hB") == [1001.0, 1001.0]
    getattr(tree, FP._NODES_ATTR).discard(77)                             # the mark is gone -> loading_match False
    assert FP.step(s, now=1001.5) == FP.READY
    assert b["hold_t0"] == {}                                             # the episode timer is dropped with the hold
    assert b["state"].get("hB") is None                                   # handed back WITHOUT a timeout verdict


if __name__ == "__main__":
    import unittest

    unittest.main()
