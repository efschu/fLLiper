# SPDX-License-Identifier: Apache-2.0
"""formhp-kvfree-1110 FORMHP-KVFREE: the KV pool keeps FREE room for the next admission / preload, made beside the decode in small budgeted steps.

The rule of 10.11. (formhp_kvfree.py). Pinned with REAL behaviour (review F6), CPU only, plain pytest, never -n:

* the keeper does nothing while the room is there (one compare), and at most one step per EVERY_MS;
* the budgeted walk STOPS at its deadline (a fake peel that consults the real ``lb_evict_budget.expired`` / ``note_leaf``: ~2 ms per leaf, 5 ms budget);
* the TARGET is reached over SEVERAL steps, and the budget context ``tree._p0e_lb_pass`` / ``_p0e_walk`` is restored after every walk;
* not the budgeted form (``eligible`` False) = NO eviction at all; nothing evictable = ``short``, no walk; off / not the Form B host = None;
* the target is chunked_prefill_size + margin, or what a waiting head's preload asked for (``_fp_kv_need``);
* inside a RUN (``formhp_round_run_sched.loop_step``): the free rows rise to the target while the decode runs on and NOBODY is asked for;
* the 64-round grant cap while requests wait is OFF by default (``FLLIPER_FORMHP_STOCK_FLOOR_WAITING``).
"""

from __future__ import annotations

import os
import sys
import time
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(__file__))

import pytest  # noqa: E402

import test_formhp_seatbundle_1108 as SB  # noqa: E402
from flliper.srt import formhp_kvfree as KF  # noqa: E402
from flliper.srt.mem_cache import lb_evict_budget as P  # noqa: E402
from flliper.srt.speculative import formhp_df_run as DFR  # noqa: E402
from flliper.srt.speculative import formhp_round_run_sched as rs  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=20, suite="base-a-test-cpu")
_env = SB._env


class _Tree:
    """A pool of ``free`` rows and ``leaves`` evictable leaves; ``evict`` is the LRU peel with the real budget stops (deadline, first leaf always)."""

    def __init__(self, free, leaves=(), leaf_ms=2.0):
        self.free, self.leaves, self.leaf_ms = free, list(leaves), leaf_ms
        self.evicts = []
        self.token_to_kv_pool_allocator = types.SimpleNamespace(available_size=lambda: self.free)

    def evictable_size(self):
        return sum(self.leaves)

    def evict(self, params):
        want = int(params.num_tokens)
        self.evicts.append(want)
        seen_ctx = getattr(self, "_p0e_lb_pass", None)
        assert seen_ctx is not None, "the walk must run inside the budget context"
        freed = 0
        while freed < want and self.leaves:
            if P.expired(self):
                break
            time.sleep(self.leaf_ms / 1000.0)
            n = self.leaves.pop(0)
            self.free += n
            freed += n
            P.note_leaf(self)
        return types.SimpleNamespace(num_tokens_evicted=freed)


def _sched(tree, cps=16384, solo=True):
    return types.SimpleNamespace(_formhp_solo=solo, tree_cache=tree, server_args=types.SimpleNamespace(chunked_prefill_size=cps))


@pytest.fixture(autouse=True)
def _budgeted(monkeypatch):
    monkeypatch.setattr(P, "eligible", lambda tree: True)      # the Form B solo form (formhp_detach / local PP floor are not built in a CPU test)
    P.reset_for_tests()
    yield


TARGET = 16384 + 8192


def test_nothing_to_do_while_the_room_is_there_and_one_step_per_interval():
    t = _Tree(free=TARGET + 1, leaves=[1000] * 10)
    s = _sched(t)
    assert KF.step(s, now=100.0) == "ok" and not t.evicts
    assert KF.step(s, now=100.001) is None                      # inside the 50 ms interval: nothing, not even the compare
    t.free = 10
    assert KF.step(s, now=100.2) == "walk" and t.evicts


def test_the_walk_stops_at_the_deadline_the_target_comes_in_several_steps(monkeypatch):
    t = _Tree(free=0, leaves=[1000] * 100, leaf_ms=2.0)        # 100 leaves x 1000 rows, 2 ms each: the 5 ms budget cuts after ~3-4 leaves
    s = _sched(t)
    r = KF.step(s, now=100.0)
    assert r == "walk"
    assert 1 <= len(t.leaves) < 100 and t.free < TARGET, "one step must not free the whole target"
    assert 1000 <= t.free <= 6000, t.free                      # first leaf always, then the deadline
    n = KF.books(s)["n"]
    assert n["stopped"] == 1 and n["walks"] == 1 and KF.books(s)["walk_ms"] < 40.0
    now, steps = 100.0, 1
    while t.free < TARGET and steps < 40:
        now += 0.06                                            # past the 50 ms interval
        KF.step(s, now=now)
        steps += 1
    assert t.free >= TARGET and 3 <= steps < 40, (t.free, steps)   # reached over SEVERAL steps
    now += 0.06
    assert KF.step(s, now=now) == "ok" and len(t.evicts) == steps       # then it is quiet again


def test_the_budget_context_is_restored_after_every_walk():
    t = _Tree(free=0, leaves=[1000] * 5)
    t._p0e_lb_pass = "outer-pass"
    t._p0e_lb_ran = True
    KF.step(_sched(t), now=100.0)
    assert t._p0e_lb_pass == "outer-pass" and t._p0e_lb_ran is True and getattr(t, "_p0e_walk", None) is None


def test_not_the_budgeted_form_evicts_nothing(monkeypatch):
    monkeypatch.setattr(P, "eligible", lambda tree: False)
    t = _Tree(free=0, leaves=[1000] * 5)
    s = _sched(t)
    assert KF.step(s, now=100.0) == "ineligible" and not t.evicts and KF.books(s)["n"]["ineligible"] == 1


def test_nothing_evictable_is_short_without_a_walk_and_off_or_foreign_host_is_none(monkeypatch):
    t = _Tree(free=0, leaves=[])
    s = _sched(t)
    assert KF.step(s, now=100.0) == "short" and not t.evicts
    assert KF.step(_sched(_Tree(0, [1000]), solo=False), now=100.0) is None
    monkeypatch.setenv("FLLIPER_FORMHP_KVFREE", "0")
    assert KF.step(_sched(_Tree(0, [1000])), now=100.0) is None


def test_target_is_chunk_plus_margin_or_the_preloads_need():
    s = _sched(_Tree(0), cps=16384)
    # keeper-owners-1111 (review): the keeper checks its owners against the waiting queue -- a real scheduler always has one;
    # the head here carries the rid the gate-owner below uses ("gate:x"), so both asks live. Setup only, semantics unchanged.
    s.waiting_queue = [types.SimpleNamespace(rid="x")]
    assert KF.target_tokens(s) == 16384 + 8192
    s.tree_cache = _Tree(0, [100_000, 100_000, 100_000])    # reachable: free 0 + evictable 300k
    s.tree_cache.token_to_kv_pool_allocator = types.SimpleNamespace(available_size=lambda: 0)
    s.token_to_kv_pool_allocator = s.tree_cache.token_to_kv_pool_allocator
    assert KF.need_set(s, "preload", 200_000) == 200_000
    assert KF.target_tokens(s) == 200_000
    KF.need_set(s, "gate:x", 100_000)                                   # Bedarf je Besitzer: the keeper reads the maximum
    assert KF.target_tokens(s) == 200_000
    KF.need_drop(s, "preload")
    assert KF.target_tokens(s) == 100_000                               # only the other owner stands
    KF.need_drop(s, "gate:x")
    assert KF.target_tokens(s) == 16384 + 8192
    assert KF.target_tokens(_sched(_Tree(0), cps=0)) == 8192            # chunking off: the margin alone (nothing else to size by)


def test_inside_a_run_the_free_rows_rise_and_the_decode_runs_on():
    st, sched, drv, b3 = SB._world(n_run=3)
    t = _Tree(free=0, leaves=[2000] * 40, leaf_ms=0.5)
    sched.tree_cache, sched.server_args = t, types.SimpleNamespace(chunked_prefill_size=16384)
    sched.waiting_queue = []
    st.seat_ev = None
    for i in range(120):
        assert rs.loop_step(sched)
        time.sleep(0.003)                                      # the loop's iterations are ms apart; the keeper's own interval is 50 ms
    assert drv.asked == 0 and drv.done >= 30                    # the decode ran on, nobody was asked for
    assert t.free > 0 and t.evicts, "the keeper topped the room up in the idle iterations"


# ------------------------------------------------------------------------------------------------ review kvfree-a HOCH: the keeper never drains
class _DrainTree(_Tree):
    """The first leaf is un-backed: the real peel calls ``stop_instead_of_drain`` before it would block on every in-flight write (xsn184)."""

    def __init__(self, free, leaves):
        super().__init__(free, leaves, leaf_ms=0.0)
        self.drained = 0
        self.ongoing_write_through = {1: object()}

    def evict(self, params):
        assert getattr(self, "_p0e_lb_pass", None) is not None
        if P.stop_instead_of_drain(self):
            return types.SimpleNamespace(num_tokens_evicted=0)      # the leaf stays as it is, no drain
        self.drained += 1                                           # what writing_check(write_back=True) would have cost: ~120 ms to seconds
        n = self.leaves.pop(0)
        self.free += n
        P.note_leaf(self)
        return types.SimpleNamespace(num_tokens_evicted=n)


def test_the_keeper_stops_at_a_drain_even_at_its_first_leaf_and_counts_it_apart():
    t = _DrainTree(free=0, leaves=[1000] * 5)
    s = _sched(t)
    n0 = dict(P.N)
    assert KF.step(s, now=100.0) == "short" and t.drained == 0 and t.free == 0     # nothing evicted, NOTHING drained
    assert P.K["first_leaf_drain_stops"] == 1 and P.K["stopped_drain"] == 1
    assert dict(P.N) == n0, "the keeper's walk must not touch the p0e_lb_budget counters"
    assert KF.books(s)["n"]["short"] == 1 and KF.books(s)["n"]["walks"] == 1


def test_the_load_backs_own_walk_still_drains_at_its_first_leaf():
    """The review's mirror: the P0E load-back walk (progress guaranteed) is unchanged -- ``stop_instead_of_drain`` answers False at leaves == 0 for it."""
    t = _DrainTree(free=0, leaves=[1000] * 5)
    rec = P._Pass(20.0)
    t._p0e_lb_pass = rec
    w = P._Walk(rec, time.perf_counter(), 0)                    # an ordinary (non keeper) walk
    t._p0e_walk = w
    assert P.stop_instead_of_drain(t) is False and P.N.get("first_leaf_drains", 0) >= 1
    P.note_leaf(t)
    assert P.stop_instead_of_drain(t) is True and w.stopped == "drain"       # the second leaf stops, as before


def test_the_minute_line_names_the_walk_ms_and_the_drain_stops(caplog):
    import logging

    t = _DrainTree(free=0, leaves=[1000] * 5)
    s = _sched(t)
    with caplog.at_level(logging.INFO, logger=KF.logger.name):
        KF.step(s, now=100.0)
        KF.step(s, now=100.0 + 61.0)
    lines = [r.getMessage() for r in caplog.records if "FORMHP-KVFREE" in r.getMessage() and "walk_ms_p99" in r.getMessage()]
    assert len(lines) == 1 and "first_leaf_drain_stops=1" in lines[0] and "walk_ms_max=" in lines[0] and "short = a COUNTER" in lines[0], lines


# ------------------------------------------------------------------------------------------------ the 64-round cap
def _lens(grant=4096):
    import torch

    run = DFR.DfRun.__new__(DFR.DfRun)
    run.grant = grant
    run.reserve_fn = lambda block: block * 2
    run.w = types.SimpleNamespace(model_runner=types.SimpleNamespace(req_to_token_pool=types.SimpleNamespace(req_to_token=torch.zeros(8, 600_000, dtype=torch.int32, device="meta"))))
    batch = types.SimpleNamespace(reqs=[], token_to_kv_pool_allocator=types.SimpleNamespace(page_size=1))
    return run._lengths(batch, 0, 8, 1, ("k", False, 0))


def test_the_grant_is_not_capped_at_64_rounds_while_requests_wait_unless_switched_on(monkeypatch):
    from flliper.srt.speculative import formhp_decodeown as dod

    monkeypatch.delenv("FLLIPER_FORMHP_STOCK_FLOOR_WAITING", raising=False)
    dod.set_demand(True)                                        # requests wait
    try:
        assert DFR._stock_floor_waiting_on() is False
        assert _lens(4096)[0] == 4096, "no 64-round cap: the RUN ends per event, not on a round count"
        monkeypatch.setenv("FLLIPER_FORMHP_STOCK_FLOOR_WAITING", "1")
        assert _lens(4096)[0] == DFR.STOCK_FLOOR                # the former rule, on request
        dod.set_demand(False)
        assert _lens(4096)[0] == 4096                           # nobody waits: never capped
    finally:
        dod.set_demand(False)


# ------------------------------------------------------------------------------------------------ formhp-kvfree-1112: the keeper never makes arena room
class _Pool:
    def __init__(self, needs):
        self.needs = needs
        self.asked = []

    def claim_needs_room(self, hashes):
        self.asked.append(list(hashes))
        return self.needs


def _leaf(n_pages=4, parent=None, backed=False, l3=False, nid=1):
    return types.SimpleNamespace(id=nid, hash_value=["h%d_%d" % (nid, i) for i in range(n_pages)], parent=parent, backuped=backed, l3_present=l3)


class _HoldTree(_Tree):
    """A keeper peel with UD-LAST's pass-1 hold list: an expensive leaf (its claim needs room) is held, the walk goes on with the cheap ones."""

    def __init__(self, free, leaves, pool):
        super().__init__(free, [n for n, _ in leaves], leaf_ms=0.0)
        self.items = list(leaves)             # [(tokens, node)]
        self.root_node = types.SimpleNamespace()
        self.pool = pool
        self.paid_expensive = 0
        self._ud_last_hold = []

    def _pdflip_direct_pool(self):
        return self.pool

    def evict(self, params):
        assert getattr(self, "_p0e_lb_pass", None) is not None
        want, freed = int(params.num_tokens), 0
        for tokens, node in list(self.items):
            if freed >= want or P.expired(self):
                break
            if node.hash_value and P.keeper_room_hold(self, node):
                continue                       # held: untouched, the next leaf
            self.items.remove((tokens, node))
            self.free += tokens
            freed += tokens
            P.note_leaf(self)
        return types.SimpleNamespace(num_tokens_evicted=freed)


def test_kvfree_1112_the_keeper_holds_a_leaf_whose_backup_must_make_arena_room_and_pays_from_the_cheap_ones(monkeypatch):
    root_pool = _Pool(needs=True)
    big, cheap = _leaf(10824, nid=1), _leaf(8, nid=2)
    t = _HoldTree(0, [(692736, big), (512, cheap)], root_pool)
    # the cheap leaf's claim needs no room: answer per call from the hashes' owner
    root_pool.claim_needs_room = lambda hashes: hashes[0].startswith("h1_")
    s = _sched(t)
    assert KF.step(s, now=100.0) == "walk"
    assert t.free == 512 and len(t.items) == 1 and t.items[0][1] is big, "the expensive leaf was left alone, the cheap one paid"
    assert P.K["room_holds"] == 1 and P.K["room_hold_pages"] == 10824
    assert t._ud_last_hold == [big], "parked in UD-LAST's pass-1 list (the walk's fallback pass is stopped, below)"


def test_kvfree_1112_a_held_keeper_walk_runs_no_fallback_pass_and_a_load_backs_walk_is_unaffected():
    t = _HoldTree(0, [(1000, _leaf(1000, nid=3))], _Pool(needs=True))
    rec = P._Pass(5.0)
    t._p0e_lb_pass = rec
    w = P.keeper_walk_begin(t, 5.0)
    assert w is not None and w.keeper
    assert P.stopped(t) is False
    assert P.keeper_room_hold(t, t.items[0][1]) is True
    assert P.stopped(t) is True, "UD-LAST's pass 2 would take the held leaf again with the expensive claim: the fallback passes do not run"
    P.walk_end(t, w)
    # the load-back's own walk: never held, the claim is made as before
    rec2 = P._Pass(20.0)
    t._p0e_lb_pass = rec2
    w2 = P._Walk(rec2, time.perf_counter(), 0)
    t._p0e_walk = w2
    assert P.keeper_room_hold(t, t.items[0][1]) is False and not w2.room_held


def test_kvfree_1112_the_whole_claim_is_asked_unbacked_ancestors_included_and_no_room_needed_means_no_hold():
    parent = _leaf(6, nid=10)
    child = _leaf(4, parent=parent, nid=11)
    pool = _Pool(needs=False)
    t = _HoldTree(0, [(100, child)], pool)
    rec = P._Pass(5.0)
    t._p0e_lb_pass = rec
    w = P.keeper_walk_begin(t, 5.0)
    assert P.keeper_room_hold(t, child) is False
    assert pool.asked[0] == parent.hash_value + child.hash_value, "write_backup claims the top un-backed ancestor's chain first (the parent rule)"
    P.walk_end(t, w)


def test_kvfree_1112_without_a_first_pass_open_the_keeper_walk_ends_cheaply_and_the_switch_off_is_the_old_keeper(monkeypatch):
    t = _HoldTree(0, [(1000, _leaf(50, nid=4))], _Pool(needs=True))
    t._ud_last_hold = None                       # no UD-LAST pass 1 open (the switch off)
    rec = P._Pass(5.0)
    t._p0e_lb_pass = rec
    w = P.keeper_walk_begin(t, 5.0)
    assert P.keeper_room_hold(t, t.items[0][1]) is True and w.stopped == "room"
    P.walk_end(t, w)
    monkeypatch.setenv("FLLIPER_FORMHP_KVFREE_ROOM_HOLD", "0")
    t2 = _HoldTree(0, [(1000, _leaf(50, nid=5))], _Pool(needs=True))
    t2._p0e_lb_pass = P._Pass(5.0)
    w2 = P.keeper_walk_begin(t2, 5.0)
    assert P.keeper_room_hold(t2, t2.items[0][1]) is False
    P.walk_end(t2, w2)


def test_kvfree_1112_mutant_the_old_keeper_pays_the_first_leaf_whatever_it_costs(monkeypatch):
    """MUTANT (hold switched off): the expensive leaf is the first to be taken -- the walk the review measured at 28.9 ms average / 186 ms max."""
    monkeypatch.setenv("FLLIPER_FORMHP_KVFREE_ROOM_HOLD", "0")
    pool = _Pool(needs=True)
    pool.claim_needs_room = lambda hashes: hashes[0].startswith("h1_")
    big, cheap = _leaf(10824, nid=1), _leaf(8, nid=2)
    t = _HoldTree(0, [(692736, big), (512, cheap)], pool)
    assert KF.step(_sched(t), now=100.0) == "walk"
    assert t.free == 692736 and len(t.items) == 1 and t.items[0][1] is cheap, "no hold: the giant leaf went first (the claim it needs is the cost)"


class _Arena:
    def __init__(self, slots, complete, claimed):
        self._st = {"slots": slots, "complete": complete, "claimed": claimed}

    def stats(self):
        return dict(self._st)


def test_kvfree_1112_room_shortcut_claim_fits_the_free_slots_means_no_slot_state_read():
    pool = _Pool(needs=True)                      # would say "needs room" -- must not even be asked
    pool.arena = _Arena(slots=100, complete=40, claimed=10)      # 50 free
    leaf = _leaf(50, nid=20)
    t = _HoldTree(0, [(100, leaf)], pool)
    t._p0e_lb_pass = P._Pass(5.0)
    w = P.keeper_walk_begin(t, 5.0)
    s0, c0 = P.K["room_shortcuts"], P.K["room_checks"]
    assert P.keeper_room_hold(t, leaf) is False and pool.asked == []
    assert P.K["room_shortcuts"] == s0 + 1 and P.K["room_checks"] == c0
    P.walk_end(t, w)
    # one page more than free: the question is asked, its duration lands in the K counters
    big = _leaf(51, nid=21)
    t2 = _HoldTree(0, [(100, big)], pool)
    t2._p0e_lb_pass = P._Pass(5.0)
    w2 = P.keeper_walk_begin(t2, 5.0)
    n0 = P.K["room_checks"]
    assert P.keeper_room_hold(t2, big) is True and len(pool.asked) == 1
    assert P.K["room_checks"] == n0 + 1 and P.K["room_ms_sum"] >= 0.0 and P.K["room_ms_max"] >= 0.0
    P.walk_end(t2, w2)


def test_kvfree_1112_mutant_without_the_shortcut_the_pool_is_asked_even_when_the_claim_fits(monkeypatch):
    """MUTANT: arena stats unreadable (== shortcut absent) -> claim_needs_room is asked."""
    pool = _Pool(needs=False)
    pool.arena = None                              # stats() raises -> no shortcut
    leaf = _leaf(5, nid=22)
    t = _HoldTree(0, [(100, leaf)], pool)
    t._p0e_lb_pass = P._Pass(5.0)
    w = P.keeper_walk_begin(t, 5.0)
    assert P.keeper_room_hold(t, leaf) is False and len(pool.asked) == 1
    P.walk_end(t, w)
