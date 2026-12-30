# SPDX-License-Identifier: Apache-2.0
"""formhp-kvfree-1112: the REAL ``_evict_device_leaf`` under the free-room keeper's walk never asks for a claim that would have to make arena room.

hf6w FORMHP-KVFREE walk_ms_avg 28.9 / p99 147 / max 186 at a 5 ms budget: the keeper's first leaf runs whatever it costs, and a leaf of 482k-692k tokens costs a
whole-KV claim, a W3 spill walk (37 ms p50, 243 of 306 fruitless) and ARENA-DROP stages -- on the scheduler thread, beside the decode. Rides the REAL peel pieces of
test_ud_last_arenafull_1021 (the fake tree borrows the real ``_evict_device_leaf``): under a keeper walk the leaf is held (UD-LAST pass 1) and ``write_backup`` is NEVER called;
the admission pass's own walk (or no budget) is unchanged.
"""
import os
import sys
import time
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(__file__))

import pytest  # noqa: E402

import test_ud_last_arenafull_1021 as UL  # noqa: E402
from flliper.srt.mem_cache import lb_evict_budget as P  # noqa: E402
from flliper.srt.pdflip import ud_last as UDL  # noqa: E402


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.setattr(P, "eligible", lambda tree: True)
    P.reset_for_tests()
    yield


def _giant_tree(needs_room=True):
    t, root = UL._fake_tree(True)
    n = UL._Node(1, root, 600, prio=1.0)
    n.hash_value = ["g%d" % i for i in range(600)]
    n.l3_present = False
    t.evictable_device_leaves = {n}
    pool = types.SimpleNamespace(claim_needs_room=lambda hashes: needs_room)
    t._pdflip_direct_pool = lambda: pool
    t._pdflip_l3_drop = lambda node, tracker: False
    return t, n


def _keeper_walk(t):
    t._p0e_lb_pass = P._Pass(5.0)
    return P.keeper_walk_begin(t, 5.0)


def test_under_the_keeper_the_giant_leaf_is_held_and_no_claim_is_ever_made():
    t, n = _giant_tree(True)
    t._ud_last_hold = []
    w = _keeper_walk(t)
    tr = {UL.FULL: 0}
    t._evict_device_leaf(n, tr)
    assert t.backup_tries == [], "no write_backup: no claim, no spill, no ARENA-DROP"
    assert t.dropped == [] and t.demoted == [] and tr[UL.FULL] == 0, "nothing dropped, nothing freed"
    assert t._ud_last_hold == [n] and w.room_held and P.stopped(t)
    assert P.K["room_holds"] == 1


def test_under_the_keeper_a_leaf_whose_claim_needs_no_room_is_evicted_as_before():
    t, n = _giant_tree(False)
    t._ud_last_hold = []
    _keeper_walk(t)
    t._evict_device_leaf(n, {UL.FULL: 0})
    assert t.backup_tries == [1], "the claim is asked for as before (here refused by the fake arena)"
    assert P.K["room_holds"] == 0


def test_the_admission_passs_walk_and_a_plain_peel_still_make_the_room():
    t, n = _giant_tree(True)
    t._ud_last_hold = []
    t._p0e_lb_pass = P._Pass(20.0)
    t._p0e_walk = P._Walk(t._p0e_lb_pass, time.perf_counter(), 0)     # the load-back's walk: not the keeper
    t._evict_device_leaf(n, {UL.FULL: 0})
    assert t.backup_tries == [1], "the admission pass has the head waiting and the right to spend"
    t2, n2 = _giant_tree(True)
    t2._evict_device_leaf(n2, {UL.FULL: 0})                           # no walk at all
    assert t2.backup_tries == [1]


def test_mutant_without_the_hold_the_keeper_pays_the_claim():
    """MUTANT: the old keeper (switch off) asks for the giant claim at its first leaf."""
    os.environ["FLLIPER_FORMHP_KVFREE_ROOM_HOLD"] = "0"
    try:
        t, n = _giant_tree(True)
        t._ud_last_hold = []
        _keeper_walk(t)
        t._evict_device_leaf(n, {UL.FULL: 0})
        assert t.backup_tries == [1]
    finally:
        os.environ.pop("FLLIPER_FORMHP_KVFREE_ROOM_HOLD", None)
