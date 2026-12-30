# SPDX-License-Identifier: Apache-2.0
"""branchanchor-1104: the tree's branch points are booked as forks in the L3 anchor book.

230bl (e927864c9, ..._1104_120613.D.log) rid 2d0ff90c: ``S109R ... depth=20800 how=branch_point_never_anchored`` -> ``CLAIM-SHORT ... kv=1728 claimed=0
lost=1728 by=mamba`` -> ``REFUSING resume ... next_state_point=NONE-ON-THIS-PATH`` -> ``FORMHP-REPREFILL ... matched=0 computed=120652``: L3 held 1728 KV pages of
the path and no anchor on it. The book knew forks only from its own lineage, so the shared head's anchors were inner single-child records -- the path cap's and the
share plan's first victims. DANGER DIRECTION (mutant): a fork-booked anchor is taken by the path cap. CPU only."""

from __future__ import annotations

import logging
import os
import types
from unittest import mock

import pytest

from flliper.srt import feature_effect as fe
from flliper.srt.mem_cache import l3_anchor_policy as ap
from flliper.srt.mem_cache import unified_radix_cache as urc
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


@pytest.fixture
def book(monkeypatch):
    b = ap.AnchorBook(clock=lambda: 1000.0)
    monkeypatch.setattr(ap, "BOOK", b)
    monkeypatch.delenv(ap.FORK_BOOK_ENV, raising=False)
    monkeypatch.setattr(fe, "on", lambda: True)
    fe.reset_for_tests()
    yield b
    fe.reset_for_tests()


def _chain(b, n, fork_at=None, t0=1.0):
    """root-ward chain h0 (shallowest) .. h{n-1} (leaf), each with a stem; ``fork_at`` = index noted with the tree's fork mark."""
    prev = None
    for i in range(n):
        b.note("h%d" % i, 6144 * (i + 1), prev, now=t0 + i, fork=(i == fork_at))
        b.bind_stem("h%d" % i, "s%d" % i)
        prev = "h%d" % i


def test_230bl_the_shared_head_is_never_taken_by_the_path_cap(book):
    _chain(book, 7, fork_at=0)                                  # h0 = the anchor at the branch point: a single child in the book's lineage
    victims = book.excess_plan(lambda st: True, cap=4)
    assert "s0" not in victims, victims                         # RED before: the shallowest single-child record went first
    assert victims == ["s1", "s2"] and book.fork_kept == 1         # a fork occupies no cap slot (v2): 6 other anchors, cap 4 -> two go, the 4 deepest stay


def test_without_the_mark_the_shallowest_goes_first_as_before(book):
    _chain(book, 7)
    assert book.excess_plan(lambda st: True, cap=4) == ["s0", "s1", "s2"]


def test_a_fork_booked_anchor_is_soft_protected_and_the_share_plans_last_resort(book):
    _chain(book, 3, fork_at=0)
    assert book.protected("h0") and not book.protected("h1")
    plan = book.share_plan(lambda st: True, lambda st: 100, over_bytes=150)
    assert "s0" not in [st for st, _ig in plan]
    plan_all = book.share_plan(lambda st: True, lambda st: 100, over_bytes=10_000)
    assert [st for st, _ig in plan_all][-1] == "s0"                                   # behind the unmarked ones: the mark is a bounded preference (FORK_BONUS_S), still taken when the invariant needs it


def test_mark_fork_marks_once_and_the_switch_turns_it_off(book, monkeypatch):
    _chain(book, 3)
    assert book.mark_fork("h0") is True and book.mark_fork("h0") is False and book._recs["h0"].fork_mark
    monkeypatch.setenv(ap.FORK_BOOK_ENV, "0")
    assert book.mark_fork("h1") is False
    book.note("hx", 100, None, fork=True)
    assert not book._recs["hx"].fork_mark


def test_the_fork_mark_survives_the_restart_and_a_forget_clears_it(tmp_path):
    b = ap.AnchorBook(clock=lambda: 1000.0)
    b.attach_store(str(tmp_path), {})
    b.note("hA", 20800, None, now=5.0, fork=True)
    b.note("hB", 26944, "hA", now=6.0)
    b.note("hC", 33088, None, now=7.0)
    b.mark_fork("hC")
    b.forget("hC")
    b2 = ap.AnchorBook(clock=lambda: 1000.0)
    b2.attach_store(str(tmp_path), {"hA": "sA", "hB": "sB", "hC": "sC"})
    assert b2._recs["hA"].fork_mark and not b2._recs["hB"].fork_mark
    assert "hC" not in b2._recs or not b2._recs["hC"].fork_mark          # forgotten (re-adopted without a mark)


class _N(types.SimpleNamespace):
    pass


def _tree(book):
    """root -> A (registered anchor at 18432) -> S (branch point 20800: two children) -> L1 (leaf, anchor) ; S -> L2."""
    root = _N(key=(), hash_value=None, parent=None, children={})
    a = _N(key=tuple(range(18432)), hash_value=["pA"], parent=root, children={})
    s = _N(key=tuple(range(2368)), hash_value=["pS"], parent=a, children={})
    l1 = _N(key=tuple(range(1000)), hash_value=["pL1"], parent=s, children={})
    l2 = _N(key=tuple(range(500)), hash_value=["pL2"], parent=s, children={})
    root.children = {1: a}
    a.children = {1: s}
    s.children = {1: l1, 2: l2}
    book.note("pA", 18432, None, now=1.0)
    t = types.SimpleNamespace(root_node=root)
    return t, a, s, l1


def test_the_nearest_anchor_above_a_branch_point_is_booked_as_the_shared_heads_fork(book):
    t, a, s, l1 = _tree(book)
    urc.UnifiedRadixCache._l3anchor_note(t, l1)
    assert book._recs["pL1"].prev == "pA" and book._recs["pA"].fork_mark and not book._recs["pL1"].fork_mark
    assert fe._FEATURES[ap.FORK_FE].counters.get("head_marked") == 1


def test_an_anchor_at_the_branch_point_itself_is_booked_as_a_fork(book):
    t, a, s, l1 = _tree(book)
    urc.UnifiedRadixCache._l3anchor_note(t, s)                  # the branching track wrote S's state; the claim notes it
    assert book._recs["pS"].fork_mark and book._recs["pS"].depth == 20800
    assert fe._FEATURES[ap.FORK_FE].counters.get("booked") == 1


def test_a_straight_path_marks_nothing(book):
    t, a, s, l1 = _tree(book)
    s.children = {1: l1}
    urc.UnifiedRadixCache._l3anchor_note(t, l1)
    assert not book._recs["pA"].fork_mark and not book._recs["pL1"].fork_mark


def test_feature_effect_counts_the_refusal_and_the_fork_hit(book):
    urc.UnifiedRadixCache._s109r_note(types.SimpleNamespace(), types.SimpleNamespace(rid="2d0ff90c"), 20800, "branch_point_never_anchored")
    _chain(book, 2, fork_at=0)
    book.touch("h0")
    c = fe._FEATURES[ap.FORK_FE].counters
    assert c["never_anchored"] == 1 and c["depth_upper"] == 20800 and c["fork_hits"] == 1 and c["saved_tokens"] == 6144
    verdict = fe._FEATURES[ap.FORK_FE].verdict_fn(fe._FEATURES[ap.FORK_FE], 3600.0)
    assert verdict[0] == "IMPL_GAP" and "saved_tokens_per_h=6144" in verdict[2]


# ----------------------------------------------------------------------------- v2 (review branchanchor_1104)
def _timed_book(now):
    return ap.AnchorBook(clock=lambda: now)


def _bound_chain(b, n, now, t_of=lambda i: 0.0):
    prev = None
    for i in range(n):
        k = "a%d" % i
        b.note(k, 16384 * (i + 1), prev, now=now + t_of(i))
        b.bind_stem(k, k + ".mamba_s")
        prev = k


def test_v2_marks_do_not_push_the_cap_onto_the_deeper_fresh_anchors():
    """Review probe 1: v1 counted the marked anchors in ``len(chain)`` and skipped them without lowering ``excess``: with a0..a2 marked the cap took a3..a5 -- the freshly
    copied ones (the immediate evictions of p0g). A fork occupies no cap slot."""
    now = 1_000_000.0
    b = _timed_book(now)
    _bound_chain(b, 7, now, lambda i: -1000 + i)
    assert sorted(b.excess_plan(lambda s: True, 4)) == ["a0.mamba_s", "a1.mamba_s", "a2.mamba_s"]
    for i in range(3):
        b.mark_fork("a%d" % i)
    assert b.excess_plan(lambda s: True, 4) == []                       # 3 forks take no slot: 4 other anchors, cap 4
    b.note("a7", 16384 * 8, "a6", now=now - 990)
    b.bind_stem("a7", "a7.mamba_s")
    assert b.excess_plan(lambda s: True, 4) == ["a3.mamba_s"]           # one more anchor: the shallowest NON-fork one goes, not a deeper one


def test_v2_a_lineage_fork_and_a_hard_anchor_take_no_slot_either():
    now = 1_000_000.0
    b = _timed_book(now)
    _bound_chain(b, 7, now, lambda i: -1000 + i)
    b.note("side", 16384 * 3 + 1, "a2", now=now - 995)                   # a2 gets a second child: a lineage fork
    b.bind_stem("side", "side.mamba_s")
    # chain a0..a6: a2 is a fork (no slot) -> 6 slots - 4 = 2 taken: a0, a1; (the side leaf has the chain a0 a1 a2 side: 3 slots, nothing)
    assert sorted(b.excess_plan(lambda s: True, 4)) == ["a0.mamba_s", "a1.mamba_s"]
    b.pin_live("rid", "a1")                                              # a running request's anchor: no slot, never taken
    assert sorted(b.excess_plan(lambda s: True, 4)) == ["a0.mamba_s"]    # 5 slots -> 1 taken


def test_v2_kept_counts_each_marked_anchor_once_across_plan_renewals():
    now = 1_000_000.0
    b = _timed_book(now)
    _bound_chain(b, 7, now, lambda i: -1000 + i)
    b.mark_fork("a0")
    for _ in range(5):
        b.excess_plan(lambda s: True, 4)
    assert b.fork_kept == 1                                              # v1 counted it at every renewal (5)


def test_v2_the_share_plan_prefers_a_stale_mark_to_a_returning_leaf_but_not_a_fresh_one():
    """Review probe 2: the sticky mark put every marked anchor behind ALL unmarked ones, whatever their age: a returning conversation lost its resume anchor before a mark
    nobody had read for 10 h. Ordered as if touched FORK_BONUS_S later now."""
    now = 1_000_000.0
    b = _timed_book(now)
    b.note("old_head", 20800, None, now=now - 36000)                     # 10 h untouched, fork-marked
    b.bind_stem("old_head", "old_head.mamba_s")
    b.mark_fork("old_head")
    b.note("leaf", 180000, None, now=now - 900)                          # a conversation's resume anchor, 15 min untouched (past the 600 s grace)
    b.bind_stem("leaf", "leaf.mamba_s")
    assert b.share_plan(lambda s: True, lambda s: 100, 100, now=now)[0][0] == "old_head.mamba_s"      # the stale mark goes first
    b2 = _timed_book(now)
    b2.note("head", 20800, None, now=now - 900)                          # a mark read 15 min ago: still ahead of the leaf
    b2.bind_stem("head", "head.mamba_s")
    b2.mark_fork("head")
    b2.note("leaf", 180000, None, now=now - 900)
    b2.bind_stem("leaf", "leaf.mamba_s")
    assert b2.share_plan(lambda s: True, lambda s: 100, 100, now=now)[0][0] == "leaf.mamba_s"          # the leaf goes first, the head stays
    assert b2.protected("head", now=now) and not b.protected("old_head", now=now)                     # soft protection only within the bonus


def test_v2_the_bonus_is_bounded_and_configurable(monkeypatch):
    now = 1_000_000.0
    monkeypatch.setenv(ap.FORK_BONUS_ENV, "100")
    b = _timed_book(now)
    b.note("head", 20800, None, now=now - 500)
    b.bind_stem("head", "head.mamba_s")
    b.mark_fork("head")
    b.note("leaf", 180000, None, now=now - 900)
    b.bind_stem("leaf", "leaf.mamba_s")
    assert b.share_plan(lambda s: True, lambda s: 100, 100, now=now)[0][0] == "leaf.mamba_s"          # head key now-400 vs leaf now-900: the leaf is older
    monkeypatch.setenv(ap.FORK_BONUS_ENV, "0")
    assert b.share_plan(lambda s: True, lambda s: 100, 100, now=now)[0][0] == "leaf.mamba_s"          # without a bonus the head (touched later) is behind it as well
    b3 = _timed_book(now)                                                 # a head untouched for 5000 s: with the 100 s bonus it is ordered before the 900 s old leaf,
    b3.note("head", 20800, None, now=now - 5000)                          # with the default 6 h bonus behind it -- the env must decide
    b3.bind_stem("head", "head.mamba_s")
    b3.mark_fork("head")
    b3.note("leaf", 180000, None, now=now - 900)
    b3.bind_stem("leaf", "leaf.mamba_s")
    monkeypatch.setenv(ap.FORK_BONUS_ENV, "100")
    assert b3.share_plan(lambda s: True, lambda s: 100, 100, now=now)[0][0] == "head.mamba_s"
    monkeypatch.delenv(ap.FORK_BONUS_ENV)
    assert b3.share_plan(lambda s: True, lambda s: 100, 100, now=now)[0][0] == "leaf.mamba_s"
    assert ap.fork_bonus_s({}) == ap.DEFAULT_FORK_BONUS_S == 21600.0


def test_v2_the_census_prices_the_marks():
    now = 1_000_000.0
    b = _timed_book(now)
    _bound_chain(b, 4, now, lambda i: -1000 + i)
    b.mark_fork("a0")
    b.mark_fork("a2")
    c = b.census(lambda st: 115_458_048, now=now)
    assert c["fork_marked_n"] == 2 and c["fork_marked_b"] == 2 * 115_458_048


def test_v2_the_marks_are_counted_apart_for_heads_and_turn_boundaries(book):
    ap.branch_fe("booked", 20800)
    ap.branch_fe("booked", 262144)
    ap.branch_fe("booked", 300000)
    ap.branch_fe("head_marked", 18432)
    c = fe._FEATURES[ap.FORK_FE].counters
    assert (c["booked"], c["booked_head"], c["booked_turn"], c["head_marked"], c["head_marked_head"]) == (3, 1, 2, 1, 1)
    fe._STATE["t0"] = fe._clock() - 1e6
    line = [x for x in fe.tick() if "name=branch-anchor" in x][0]
    assert "booked=3 (head=1 turn=2) head_marked=1 (head=1 turn=0)" in line, line


from test_anchorshare_1104 import _Base, _h, _legacy_store  # noqa: E402


class TestHealthLine(_Base):
    def setUp(self):
        super().setUp()
        e = mock.patch.dict(os.environ, {ap.DEAD_ENV: "0"})
        e.start()
        self.addCleanup(e.stop)

    def test_v2_the_health_line_carries_the_marks_and_what_they_cost(self):
        ev = _legacy_store(self)
        ap.BOOK.mark_fork(_h(1))
        with self.assertLogs("flliper.srt.mem_cache.storage.file.lru_file_evictor", level=logging.INFO) as cm:
            ev._anchor_alive_l2 = lambda stems: [True] * len(stems)
            ev.dead_judge_now("seed")
        self.assertRegex("\n".join(cm.output), r"L3-HEALTH seed .*fork_marked=1 fork_gb=\d+\.\d\d fork_kept=\d+")
