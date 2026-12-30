# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1222 (CPU only): KV-FREE-TRAIL names the free() that returned a K/V slot twice.

a9024c2749: from one request's finish on, every idle pass of the invariant checker disagreed (the O(1) ledger's surplus = ids twice in
the free lists, 70-144 ms of row census per pass on the scheduler thread); which free path doubled them was not in the log."""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import types

import torch

from flliper.srt.mem_cache.allocator import free_trail as FT
from flliper.srt.mem_cache.allocator.token import TokenToKVPoolAllocator


def _first_free(alloc, ids):
    alloc.free(ids)


def _second_free(alloc, ids):
    alloc.free(ids)                                                    # the double free under test


def test_the_trail_names_both_free_calls_of_a_slot_returned_twice(monkeypatch):
    FT.reset_for_tests()
    monkeypatch.setenv(FT.ENV, "64")
    a = TokenToKVPoolAllocator(64, torch.float16, "cpu", None, False)
    assert isinstance(getattr(a, "_free_trail", None), FT.FreeTrail)
    got = a.alloc(10)
    _first_free(a, got[:5])
    assert FT.diagnose(a) is None                                      # nothing twice yet
    _second_free(a, got[2:3])                                          # slot got[2] goes back a second time
    line = FT.diagnose(a)
    assert line is not None and "1 slot id(s) sit in the free lists TWICE" in line and f"[{int(got[2])}]" in line
    assert "_first_free" in line and "_second_free" in line             # both calls named, with their stacks


def test_without_the_trail_no_free_call_is_named(monkeypatch):
    """MUTANT (no trail: FLLIPER_KV_FREE_TRAIL=0): the duplicated id is still found, but no free() call is named -- and none is ruled out."""
    FT.reset_for_tests()
    monkeypatch.setenv(FT.ENV, "0")
    a = TokenToKVPoolAllocator(64, torch.float16, "cpu", None, False)
    assert getattr(a, "_free_trail", None) is None
    got = a.alloc(4)
    a.free(got)
    a.free_pages = torch.cat((a.free_pages, got[:1]))                  # a list written directly: the path that is not free()
    line = FT.diagnose(a)
    assert line is not None and "no free() call is on record here" in line and "not free()" not in line and "_second_free" not in line


def test_a_list_written_directly_is_told_from_a_free(monkeypatch):
    FT.reset_for_tests()
    monkeypatch.setenv(FT.ENV, "64")
    a = TokenToKVPoolAllocator(64, torch.float16, "cpu", None, False)
    got = a.alloc(4)
    a.free(got)
    a.free_pages = torch.cat((a.free_pages, got[:1]))
    assert "fewer than two free() calls hold them: the second entry came by a path that is not free()" in FT.diagnose(a)


def test_the_diagnosis_leaves_every_duplicated_slot_free_exactly_once(monkeypatch):
    """Damage limitation until the cause is fixed -- a slot in the free lists twice could go to two requests. MUTANT (the
    diagnosis that only names them): the slot stays twice and two allocations get it."""
    FT.reset_for_tests()
    monkeypatch.setenv(FT.ENV, "64")
    a = TokenToKVPoolAllocator(64, torch.float16, "cpu", None, False)
    got = a.alloc(6)
    a.free(got)
    a.free(got[1:3])                                                   # two slots twice
    before = a.available_size()
    line = FT.diagnose(a)
    assert line is not None and "REMOVED 2 duplicate" in line
    assert a.available_size() == before - 2 and FT.duplicated_ids(a).numel() == 0
    ids = a.alloc(a.available_size())
    assert ids.numel() == torch.unique(ids).numel()                    # no slot handed out twice
    # the mutant: the same double free, the duplicates left in place -> two allocations share a slot
    b = TokenToKVPoolAllocator(64, torch.float16, "cpu", None, False)
    g2 = b.alloc(6)
    b.free(g2)
    b.free(g2[1:3])
    ids2 = b.alloc(b.available_size())
    assert ids2.numel() > torch.unique(ids2).numel()


def test_findings_after_the_line_limit_are_still_removed(monkeypatch):
    FT.reset_for_tests()
    monkeypatch.setenv(FT.ENV, "64")
    a = TokenToKVPoolAllocator(64, torch.float16, "cpu", None, False)
    for _ in range(5):                                                 # more findings than the three lines
        got = a.alloc(2)
        a.free(got)
        a.free(got)
        FT.diagnose(a)
        assert FT.duplicated_ids(a).numel() == 0


# ------------------------------------------------------------------------------------------------------------- rows the tree holds AND free
def _tree_of(*values, evicted=()):
    """A radix tree's shape as the walk reads it: root -> one child per value (``evicted`` marks a child whose rows are not its own)."""
    kids = {i: types.SimpleNamespace(children={}, value=v, evicted=(i in evicted)) for i, v in enumerate(values)}
    return types.SimpleNamespace(root_node=types.SimpleNamespace(children=kids))


def _frees_the_trees_rows(alloc, ids):
    alloc.free(ids)                                                    # the 52709 shape: a free of rows the tree keeps


def test_rows_the_tree_holds_leave_the_free_lists_by_name(monkeypatch):
    """nemochonk-1222: 52709 rows in the tree AND in the free list (no id twice in the lists). The net names the free() call and takes them out
    of the free lists; the tree keeps them, an evicted node's rows are not the tree's."""
    FT.reset_for_tests()
    monkeypatch.setenv(FT.ENV, "64")
    a = TokenToKVPoolAllocator(64, torch.float16, "cpu", None, False)
    got = a.alloc(10)
    tree = _tree_of(got[:6], got[6:8], evicted=(1,))
    _frees_the_trees_rows(a, got[:8])                                  # 6 rows the tree holds + 2 of an evicted node (free is right for them)
    before = a.available_size()
    assert FT.duplicated_ids(a).numel() == 0
    line = FT.diagnose(a, tree=tree)
    assert line is not None and "6 row id(s) the TREE holds sit in the free lists too" in line and "REMOVED 6 entr" in line, line
    assert "_frees_the_trees_rows" in line                             # the free() call named, with its stack
    assert a.available_size() == before - 6 and FT.tree_owned_free(a, tree).numel() == 0
    assert bool(torch.isin(got[6:8], a.free_pages).all())              # the evicted node's rows stay free
    ids = a.alloc(a.available_size())
    assert not bool(torch.isin(ids, got[:6]).any())                    # no allocation hands out a row the tree holds


def test_mutant_without_the_tree_the_net_is_blind_to_the_trees_rows(monkeypatch):
    """MUTANT (81e3e0fb1a's net, the free lists only): the 52709 population is not found, the rows stay free while the tree holds them."""
    FT.reset_for_tests()
    monkeypatch.setenv(FT.ENV, "64")
    a = TokenToKVPoolAllocator(64, torch.float16, "cpu", None, False)
    got = a.alloc(10)
    tree = _tree_of(got[:6])
    _frees_the_trees_rows(a, got[:6])
    assert FT.diagnose(a) is None
    assert FT.tree_owned_free(a, tree).numel() == 6


# ------------------------------------------------------------------------------------------------------------- the trail's own price
def test_note_reads_no_source_line_and_keeps_the_callers(monkeypatch):
    """(00e125ffc5 0.8 ms slower a bs8 round, the trail under suspicion): note() on every free() must not read a
    source line or stat a file (traceback.extract_stack does both: linecache) -- the raw frames only, formatted at a disagreement."""
    import linecache

    FT.reset_for_tests()
    monkeypatch.setenv(FT.ENV, "64")
    a = TokenToKVPoolAllocator(64, torch.float16, "cpu", None, False)

    def boom(*_a, **_k):
        raise AssertionError("note() read a source line")

    for name in ("checkcache", "getline", "updatecache", "getlines"):
        monkeypatch.setattr(linecache, name, boom)
    got = a.alloc(4)
    _first_free(a, got)
    ((_idx, frames, _t, _n),) = list(a._free_trail.entries)
    assert frames and all(len(f) == 3 for f in frames) and frames[-1][2] == "_first_free"   # innermost = free()'s caller


def test_note_costs_a_fraction_of_a_traceback_extract():
    """MUTANT (the trail's first form, traceback.extract_stack(limit=18): 26 us a call on the device's CPython, the frame walk 2.2 us):
    measured side by side at a depth like the scheduler's, the walk costs less than a third of it."""
    import timeit
    import traceback

    tr = FT.FreeTrail(64)
    x = torch.arange(4)

    def deep(k):
        if k:
            return deep(k - 1)
        walk = min(timeit.repeat(lambda: tr.note(x), number=2000, repeat=3))
        tb = min(timeit.repeat(lambda: traceback.extract_stack(limit=18), number=2000, repeat=3))
        return walk, tb

    walk, tb = deep(24)
    assert walk * 3 < tb, (walk, tb)
