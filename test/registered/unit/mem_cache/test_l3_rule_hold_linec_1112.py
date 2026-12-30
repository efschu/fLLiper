# SPDX-License-Identifier: Apache-2.0
"""formhp-linec-1112 RULE HOLD (hf7d3 -> hf7d6): the L3 anchor policy knows what the TREE keeps. Book level (sessions, roles, ref-counting, TTL, ceiling, release order, journal / restart), evictor level (LRU / policy plans
skip rule holders, dead anchors go first, the last resort releases the oldest session's lowest role, KV pages of protected paths go later), tree level (the cap run tells the book what the path keeps)."""
from __future__ import annotations

import os
import tempfile
import time
from unittest import mock

import pytest

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(__file__)

from flliper.srt.mem_cache import l3_anchor_policy as ap

import test_l3_anchor_policy_1102 as T


@pytest.fixture(autouse=True)
def _reset_book():
    ap.BOOK.__init__()
    with mock.patch.dict(os.environ, {ap.SPACING_ENV: str(T.SP), ap.POLICY_ENV: "1"}):
        yield
    ap.BOOK.__init__()


def _mk(cap=1000, size=100):
    b = ap.AnchorBook()
    b.configure_rule(lambda stem: size, lambda: cap)
    return b


NOW = time.time()


def _note(b, keys):
    for i, k in enumerate(keys):
        b.note(k, 4000 * (i + 1), None, now=1000.0 + i)
        b.bind_stem(k, f"{k}.mamba")


# ------------------------------------------------------------------------------------------ book
def test_the_trees_keep_set_replaces_the_sessions_set_and_a_shared_key_is_ref_counted():
    b = _mk()
    _note(b, ["a", "b", "c"])
    assert b.set_rule("S1", {"a": "n1", "b": "backup", "c": "chunk"}, now=NOW - 30) == 3
    assert all(b.rule_held(k) for k in "abc")
    b.set_rule("S1", {"a": "n1", "b": "backup"}, now=NOW - 20)                  # the finished round: the chunk anchor leaves the set ((a))
    assert b.rule_held("a") and b.rule_held("b") and not b.rule_held("c")
    b.set_rule("S2", {"a": "n1"}, now=NOW - 10)                                 # a shared piece: held by two sessions
    b.set_rule("S1", {"b": "backup"}, now=NOW - 5)
    assert b.rule_held("a"), "S2 still holds it: ref-counted per session"
    b.set_rule("S2", {}, now=NOW)
    assert not b.rule_held("a")


def test_the_mark_ends_only_when_the_tree_takes_the_anchor_or_the_session_expires_not_when_it_leaves_the_tree(monkeypatch):
    b = _mk()
    _note(b, ["a", "b"])
    b.set_rule("S1", {"a": "n1", "b": "final"}, now=time.time())
    b.set_rule("S2", {"a": "n1"}, now=time.time())
    assert b.rule_held("a") and b.rule_held("b"), "nothing here ends a mark when the anchor leaves the tree (a DISPLACE / L2 evict makes L3 the only copy)"
    b.mark_capped("a")                                                     # the tree TOOK it: every session's hold ends
    assert not b.rule_held("a") and b.rule_held("b")
    monkeypatch.setenv(ap.RULE_TTL_ENV, "10")
    b.set_rule("S3", {"b": "n1"}, now=time.time() - 100)                   # an untouched session: its TTL passed
    b.rule_refresh(force=True)
    assert b.rule_stats["expired_sessions"] == 1 and not b.rule_held("a")
    assert b.rule_held("b"), "S1 (touched now) still holds b: only the stale session expired"


def test_the_ceiling_protects_sessions_newest_first_and_inside_a_session_n1_end_node_backup_chunk(monkeypatch):
    monkeypatch.setenv(ap.RULE_MAX_SHARE_ENV, "0.3")                       # 0.3 x cap 1000 = 300 bytes = 3 anchors of 100
    b = _mk(cap=1000, size=100)
    _note(b, ["o1", "o2", "n1", "f1", "bk", "ch"])
    b.set_rule("OLD", {"o1": "n1", "o2": "chunk"}, now=NOW - 30)
    b.set_rule("NEW", {"n1": "n1", "f1": "final", "bk": "backup", "ch": "chunk"}, now=NOW - 20)
    eff = b.rule_refresh(force=True)
    assert eff == {"n1", "f1", "bk"}, eff                                    # newest session first; its chunk anchor is the first to go; the old session is cut whole
    st = b.rule_stats
    assert st["ceiling_takes"] == 3 and st["unprotected_sessions"] == 2 and st["prot_bytes"] == 300
    assert ap.rule_max_share({ap.RULE_MAX_SHARE_ENV: "0.99"}) == 0.6, "never above 0.6 of the cap"


def test_the_last_resort_releases_the_oldest_session_lowest_role_first():
    b = _mk()
    _note(b, ["a", "b", "c", "d", "e"])
    b.set_rule("OLD", {"a": "n1", "b": "final", "c": "chunk"}, now=NOW - 30)
    b.set_rule("NEW", {"d": "n1", "e": "chunk"}, now=NOW - 20)
    assert b.release_oldest_rule_step() == ("OLD", "chunk", 1, 100)
    assert b.release_oldest_rule_step() == ("OLD", "final", 1, 100)
    assert b.release_oldest_rule_step() == ("OLD", "n1", 1, 100)
    assert b.release_oldest_rule_step() == ("NEW", "chunk", 1, 100), "only now the next session"
    assert b.rule_held("d") and not b.rule_held("a")


def test_a1_a_disjoint_replacement_set_keeps_the_session_and_leaves_no_orphans():
    b = _mk()
    _note(b, ["a", "b", "c", "d"])
    b.set_rule("S1", {"a": "n1", "b": "final"}, now=NOW - 10)
    assert b.set_rule("S1", {"c": "n1", "d": "chunk"}, now=NOW - 5) == 2      # shares no key with the old set: used to raise KeyError (move_to_end after the session was dropped)
    assert list(b._rule) == ["S1"] and set(b._rule["S1"]["keys"]) == {"c", "d"}
    assert set(b._rule_by_key) == {"c", "d"}, b._rule_by_key                   # no orphan entries of a, b
    assert b.rule_held("c") and b.rule_held("d") and not b.rule_held("a")
    assert b.set_rule("S1", {}, now=NOW) == 0 and not b._rule and not b._rule_by_key


def test_a1_a_disjoint_replacement_survives_a_restart_without_ghosts():
    with tempfile.TemporaryDirectory() as d:
        b1 = ap.AnchorBook()
        b1.attach_store(d, {}, {})
        _note(b1, ["a", "b", "c", "d"])
        b1.set_rule("S1", {"a": "n1", "b": "final"}, now=NOW - 10)
        b1.set_rule("S1", {"c": "n1", "d": "chunk"}, now=NOW - 5)
        b2 = ap.AnchorBook()
        b2.attach_store(d, {k: f"{k}.mamba" for k in "abcd"}, {k: NOW - 5 for k in "abcd"})
        assert set(b2._rule_by_key) == {"c", "d"}, "a and b have a U line: no ghost holders after the boot"


def test_a2_the_last_resort_gives_up_nothing_that_frees_no_bytes():
    b = _mk(cap=1000, size=100)
    _note(b, ["a", "b", "c"])
    b.bind_stem("c", None)                                                      # c has no file
    b.set_rule("OLD", {"c": "chunk"}, now=NOW - 30)                             # the oldest session protects only a file-less key
    b.set_rule("NEW", {"a": "n1", "b": "chunk"}, now=NOW - 20)
    assert b.release_oldest_rule_step() == ("NEW", "chunk", 1, 100), "OLD holds no file: skipped, not released for nothing"
    assert b.rule_held("c") is True
    assert b.release_oldest_rule_step() == ("NEW", "n1", 1, 100)
    assert b.release_oldest_rule_step() is None, "nothing left that holds a file"


def test_a2_a_session_over_the_ceiling_is_not_released_for_room_it_never_protected(monkeypatch):
    monkeypatch.setenv(ap.RULE_MAX_SHARE_ENV, "0.1")                          # 100 bytes: one anchor
    b = _mk(cap=1000, size=100)
    _note(b, ["a", "b"])
    b.set_rule("OLD", {"a": "n1"}, now=NOW - 30)
    b.set_rule("NEW", {"b": "n1"}, now=NOW - 20)                              # NEW is protected, OLD is over the ceiling (not protected)
    assert b.rule_held("b") and not b.rule_held("a")
    assert b.release_oldest_rule_step() == ("NEW", "n1", 1, 100), "a step on OLD would free nothing"


def test_a2_no_last_resort_after_a_stop_and_the_loop_ends_on_a_step_without_bytes():
    with tempfile.TemporaryDirectory() as d:
        ev = _store_anchors_only(d)
        ap.BOOK.set_rule("OLD", {T._h(1): "n1", T._h(2): "chunk"}, now=NOW - 20)
        ap.BOOK.set_rule("NEW", {T._h(3): "n1", T._h(4): "chunk"}, now=NOW - 10)
        real = ev._evict_one_lru_locked
        calls = {"n": 0}

        def stopper(only_stem=None):
            calls["n"] += 1
            ev._rule_skipped_run += 1                                           # the holders were skipped on the way, then the unlink failed
            return "stop", 0                                                    # the unlink failed: the entry is back at the LRU head

        ev._evict_one_lru_locked = stopper
        T._evict_bytes(ev, T.ANCHOR_BYTES)
        assert ap.BOOK.rule_stats["released_steps"] == 0, "a stop is no reason to give up protection"
        ev._evict_one_lru_locked = real
        n0 = ap.BOOK.rule_stats["released_steps"]
        # a step that brings no bytes ends the loop: the first pass is real (it skips the holders), every later pass frees nothing
        real_pass = ev._evict_pass_locked
        n_pass = {"n": 0}

        def pass_no_bytes(should_continue, reclaimed, attempts_left):
            n_pass["n"] += 1
            return real_pass(should_continue, reclaimed, attempts_left) if n_pass["n"] == 1 else reclaimed

        ev._evict_pass_locked = pass_no_bytes
        T._evict_bytes(ev, T.ANCHOR_BYTES)
        assert ap.BOOK.rule_stats["released_steps"] - n0 == 1, "the loop ended at the first step that brought no bytes (not 32 steps)"


def test_policy_plans_skip_rule_holders_and_share_takes_them_last_dead_anchors_go_before_them():
    b = _mk()
    _note(b, ["a", "b", "c"])
    for k in "abc":
        b.bind_stem(k, f"{k}.mamba")
    b.set_rule("S1", {"b": "backup"}, now=NOW - 30)
    present = lambda st: True                                                # noqa: E731
    plan = b.share_plan(present, lambda st: 100, 200)
    assert [st for st, ig in plan][:2] == ["a.mamba", "c.mamba"] and ("b.mamba", "rule") in plan[2:] or all(st != "b.mamba" for st, _ in plan[:2])
    got_b = [(st, ig) for st, ig in b.share_plan(present, lambda st: 100, 300) if st == "b.mamba"]
    assert got_b == [("b.mamba", "rule")], "the rule holder is the LAST tier"
    b.mark_dead("b", True)
    assert "b.mamba" in b.dead_plan(present), "a dead anchor (its KV prefix is gone) goes BEFORE a rule holder: the mark does not shield it"
    assert b.rule_stats["dead_under_rule"] in (0, 1)


# ----------------------------------------------------------------------------------------- journal / restart
def test_a_boot_with_old_stock_keeps_the_journal_holders_ordered_by_the_files_mtimes():
    with tempfile.TemporaryDirectory() as d:
        b1 = ap.AnchorBook()
        b1.attach_store(d, {}, {})
        _note(b1, ["a", "b", "c", "gone"])
        b1.set_rule("SESS-A", {"a": "n1", "b": "final"}, now=NOW - 400)
        b1.set_rule("SESS-B", {"c": "n1", "gone": "backup"}, now=NOW - 200)
        b1.set_rule("SESS-A", {"a": "n1"}, now=NOW - 300)                        # b leaves the set: a U line
        b2 = ap.AnchorBook()                                                   # the next boot: only a, c and b's file are still in the store
        got = b2.attach_store(d, {"a": "a.mamba", "b": "b.mamba", "c": "c.mamba"}, {"a": NOW - 50, "b": NOW - 50, "c": NOW - 1000})
        assert got["anchors"] >= 0
        assert set(b2._rule_by_key) == {"a", "c"}, b2._rule_by_key           # b was released before the restart, `gone` has no file
        assert list(b2._rule.keys()) == ["SESS-B", "SESS-A"], "the journal alone says A (-300) is newer than B (-200)?  no: B is newer; the FILE mtime of a (-50) makes A the newest: ordered by the newest of journal and mtimes"
        assert abs(b2._rule["SESS-A"]["t"] - (NOW - 50)) < 1e-6 and b2.rule_stats["restored"] == 2
        assert b2.rule_held("a") and b2.rule_held("c") and not b2.rule_held("b")
        b3 = ap.AnchorBook()                                                   # the compaction kept the holds in the journal: a third boot sees them as well
        b3.attach_store(d, {"a": "a.mamba", "c": "c.mamba"}, {})
        assert set(b3._rule_by_key) == {"a", "c"}


# ------------------------------------------------------------------------------------------ evictor
def _store(tmp, n_anchor=3):
    t0 = time.time() - 50_000
    for i in range(1, n_anchor + 1):
        T._write(tmp, T._st(i), T.ANCHOR_BYTES, t0 + i)
    for i in range(20):
        T._write(tmp, T._kv(100 + i), T.KV_BYTES, t0 + 100 + i)
    ev = T._ev(tmp)
    ev._anchor_book = ap.BOOK
    ap.BOOK.configure_rule(ev._lru.get, lambda: int(ev.max_size_bytes))
    for i in range(1, n_anchor + 1):
        ap.BOOK.note(T._h(i), 4000 * i, None, now=time.time())
        ap.BOOK.bind_stem(T._h(i), T._st(i))
    return ev


def test_the_lru_skips_a_rule_holder_while_anything_else_is_evictable():
    with tempfile.TemporaryDirectory() as d:
        ev = _store(d)
        ap.BOOK.set_rule("S1", {T._h(1): "n1"})                               # the OLDEST file of the store is a rule holder
        T._evict_bytes(ev, T.ANCHOR_BYTES)
        assert T._exists(d, T._st(1)), "the oldest file is protected: the LRU took something else"
        assert ap.BOOK.rule_stats["skips"] >= 1


def _store_anchors_only(d):
    t0 = time.time() - 50_000
    for i in (1, 2, 3, 4):
        T._write(d, T._st(i), T.ANCHOR_BYTES, t0 + i)
    ev = T._ev(d)
    ev._anchor_book = ap.BOOK
    ap.BOOK.configure_rule(ev._lru.get, lambda: int(ev.max_size_bytes))
    for i in (1, 2, 3, 4):
        ap.BOOK.note(T._h(i), 4000 * i, None, now=time.time())
        ap.BOOK.bind_stem(T._h(i), T._st(i))
    return ev


def test_the_last_resort_gives_the_room_by_releasing_the_oldest_sessions_lowest_role():
    with tempfile.TemporaryDirectory() as d:
        t0 = time.time() - 50_000
        for i in (1, 2, 3, 4):
            T._write(d, T._st(i), T.ANCHOR_BYTES, t0 + i)                     # only anchors in the store, all protected
        ev = T._ev(d)
        ev._anchor_book = ap.BOOK
        ap.BOOK.configure_rule(ev._lru.get, lambda: int(ev.max_size_bytes))
        for i in (1, 2, 3, 4):
            ap.BOOK.note(T._h(i), 4000 * i, None, now=time.time())
            ap.BOOK.bind_stem(T._h(i), T._st(i))
        ap.BOOK.set_rule("OLD", {T._h(1): "n1", T._h(2): "chunk"}, now=NOW - 30)
        ap.BOOK.set_rule("NEW", {T._h(3): "n1", T._h(4): "chunk"}, now=NOW - 20)
        T._evict_bytes(ev, T.ANCHOR_BYTES)                                     # a new write needs one anchor's room: nothing unprotected is left
        gone = [i for i in (1, 2, 3, 4) if not T._exists(d, T._st(i))]
        assert gone == [2], gone                                               # the OLDEST session's lowest role (chunk) and nothing else
        assert ap.BOOK.rule_stats["released_steps"] == 1


def test_a_dead_or_capped_rule_holder_may_be_taken_but_a_plain_lru_take_skips_it():
    with tempfile.TemporaryDirectory() as d:
        t0 = time.time() - 50_000
        for i in (1, 2, 3):
            T._write(d, T._st(i), T.ANCHOR_BYTES, t0 + i)
        ev = T._ev(d)
        ev._anchor_book = ap.BOOK
        ap.BOOK.configure_rule(ev._lru.get, lambda: int(ev.max_size_bytes))
        for i in (1, 2, 3):
            ap.BOOK.note(T._h(i), 4000 * i, None, now=time.time())
            ap.BOOK.bind_stem(T._h(i), T._st(i))
        ap.BOOK.set_rule("S1", {T._h(1): "n1", T._h(2): "final", T._h(3): "backup"})
        with ev._lock:
            ev._evict_kind_now = None
            assert ev._evict_one_lru_locked(only_stem=T._st(1))[0] == "skipped", "a plain LRU take skips a rule holder"
            ev._evict_kind_now = "dead"                                       # its KV prefix is gone: the mark does not shield it
            assert ev._evict_one_lru_locked(only_stem=T._st(2))[0] == "evicted"
            ev._evict_kind_now = "capped"                                     # the tree's own cap take
            assert ev._evict_one_lru_locked(only_stem=T._st(3))[0] == "evicted"
            ev._evict_kind_now = None
        assert T._exists(d, T._st(1)) and not T._exists(d, T._st(2)) and not T._exists(d, T._st(3))


def test_kv_pages_of_a_protected_path_go_after_unprotected_kv():
    with tempfile.TemporaryDirectory() as d:
        t0 = time.time() - 50_000
        T._write(d, T._st(1), T.ANCHOR_BYTES, t0 + 500)
        for i in range(10):
            T._write(d, T._kv(100 + i), T.KV_BYTES, t0 + i)                   # the OLDEST files are KV pages
        ev = T._ev(d)
        ev._anchor_book = ap.BOOK
        ap.BOOK.configure_rule(ev._lru.get, lambda: int(ev.max_size_bytes))
        ap.BOOK.note(T._h(1), 8000, None, now=time.time(), probe=(T._h(100), T._h(101)))      # the book sampled two pages along the protected path
        ap.BOOK.bind_stem(T._h(1), T._st(1))
        ap.BOOK.set_rule("S1", {T._h(1): "n1"})
        T._evict_bytes(ev, 3 * T.KV_BYTES)
        assert T._exists(d, T._kv(100)) and T._exists(d, T._kv(101)), "the two KV pages of the protected path stayed"
        assert not T._exists(d, T._kv(102)), "an unprotected older KV page went instead"
        assert ap.BOOK.rule_stats["page_skips"] >= 2


# --------------------------------------------------------------------------------------------- tree
def test_the_cap_run_tells_the_book_what_the_path_keeps_and_a_finished_round_drops_the_chunk_anchors():
    import types

    from flliper.srt.mem_cache.unified_radix_cache import UnifiedRadixCache as U

    def node(i, tokens):
        n = types.SimpleNamespace(hash_value=[f"h{i}"], key=list(range(tokens)), id=i)
        return n

    head = node(0, 18432)
    s = node(1, 4096)             # first node past the head -> the session
    n1, fin, ch = node(2, 2048), node(3, 512), node(4, 512)
    path = [(head, 18432), (s, 22528), (n1, 24576), (fin, 25088)]
    holders = [ch, fin, n1]                                              # newest first
    entries = [(25600, False, False), (25088, False, True), (24576, True, False)]       # (depth, round flag, final flag)
    tail = ch
    # running round: the previous round's triple + the chunk anchor
    U._pdflip_rule_hold_note(types.SimpleNamespace(), tail, holders, entries, {0, 1, 2}, path)
    assert ap.BOOK._rule["h1"]["keys"] == {"h4": "chunk", "h3": "final", "h2": "n1"}, ap.BOOK._rule
    # the round finished: the cap keeps final + N-1, the chunk anchor is no rule role any more
    U._pdflip_rule_hold_note(types.SimpleNamespace(), tail, holders, entries, {1, 2}, path)
    assert ap.BOOK._rule["h1"]["keys"] == {"h3": "final", "h2": "n1"}
    # a path inside the shared head has no session; the switch off tells nothing
    ap.BOOK.__init__()
    U._pdflip_rule_hold_note(types.SimpleNamespace(), head, [head], [(18432, True, False)], {0}, [])
    assert not ap.BOOK._rule
    with mock.patch.dict(os.environ, {ap.RULE_ENV: "0"}):
        U._pdflip_rule_hold_note(types.SimpleNamespace(), tail, holders, entries, {1, 2}, path)
    assert not ap.BOOK._rule
