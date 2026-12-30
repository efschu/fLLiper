"""P0D Fix 3 (230az): the plain W3 arena spill of the Form B solo host is memoised, with the L3 generation among the terms.

THE METAL. The first node of every KV-DOWN pass paid ``_pdflip_full_arena_refuses`` -> ``_w3_arena_spill``: 40-126 ms (median 52), answer released=0 (no
page has an L3 copy), once per pass because the 0.5 s empty backoff is shorter than KV-DOWN's 1 s tick; SPILL-MEMO ran only on PP > 1. The budget of
19.9 ms was gone after node 1 (walked=1), the rotation needed one pass per chain (STARVED, starve_max_passes=27).

THE FIX. The plain walk is memoised per claimer (the walk skips the claimer's own chain) on the solo host too; ``spill_memo.state`` carries the L3
generation (``l3_secured.publish`` / ``mark`` / ``invalidate_stems`` / ``void_all`` raise it).

DANGER DIRECTION: the memo must never skip a spill that would free room NOW. Tests on the real arena harness of test_w3_arena_spill_0929: a copy
that appears (generation) ends the memo and the next spill releases; an arena / tree change ends it; the claimer's chain is a separate entry. Mutants:
no L3 generation term (the spill that could release is skipped), memo shared across claimers, the memo kept after a state change.
"""
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(__file__)

#: keep the scheduler forms of l3_secured: a spill only QUEUES the copy (the write-behind publishes it)
L3_ASYNC_REAL = True

import os
import re

import numpy as np
import pytest
import torch

from flliper.srt import feature_effect as fe
from flliper.srt.mem_cache import l3_secured as l3s
from flliper.srt.mem_cache.unified_radix_cache import UnifiedTreeNode
from flliper.srt.pdflip import spill_memo as sm

from test_w3_arena_spill_0929 import FULL, _claimer, _full_tree, pytestmark  # noqa: E402,F401


def _prep(tmp_path, slots=8):
    p, arena, root, t, nodes = _full_tree(tmp_path, slots=slots)
    t.component_evictable_size_ = {}
    t.component_protected_size_ = {}
    t.evictable_device_leaves = set()
    return p, arena, root, t, nodes


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    fe.reset_for_tests()
    monkeypatch.setattr(l3s, "request", lambda arena, slots: len(slots))
    monkeypatch.setattr(sm, "on", lambda env=None: True)
    from flliper.srt.mem_cache import unified_radix_cache as urc

    urc._P0D_SPILL_SAID.clear()
    yield
    fe.reset_for_tests()


def _spill(t, p, claimer=None, need=2):
    t._w3_spill_quiet_until = 0.0     # the 0.5 s empty backoff is not under test
    return t._w3_arena_spill(p, need, claimer=claimer)


def _calls(t):
    return sm.counters(t)[:2]


def test_the_second_spill_at_the_same_state_does_not_walk(tmp_path):
    p, arena, root, t, nodes = _prep(tmp_path)
    m = _claimer(t)
    assert _spill(t, p, m) == 0            # no page has an L3 copy: released 0 (queued for the write-behind)
    c0, s0 = _calls(t)
    assert (c0, s0) == (1, 0)
    assert _spill(t, p, m) == 0
    c1, s1 = _calls(t)
    assert (c1, s1) == (1, 1), "the second spill at the same state is skipped without the walk"


def test_a_published_l3_copy_ends_the_memo_and_the_next_spill_releases(tmp_path):
    """DATA-LOSS / STARVATION DIRECTION: the write-behind copies the pages (``l3_secured.publish``, generation +1); no arena / tree term moved.
    The next spill must walk and release (before the generation term the memo would have answered 0 forever)."""
    p, arena, root, t, nodes = _prep(tmp_path)
    m = _claimer(t)
    assert _spill(t, p, m) == 0
    assert _spill(t, p, m) == 0 and _calls(t)[1] == 1
    stems = [n.hash_value[0] + "_sfx" for n in nodes]
    slots = np.asarray([int(s) for s, _st in arena.find_slots(stems)], dtype=np.int64)
    gens = np.asarray(arena.slot_gens_np(slots), dtype=np.int64)
    # the copies exist on disk, the record says so (what the write-behind does)
    for st in stems:
        (root / (st + ".bin")).write_bytes(b"\x00" * 64)
    p._backend.l3_listed = lambda stems: [True for _ in stems]    # the #1459 index lists the copies
    g0 = l3s.generation()
    l3s.publish(arena, slots, gens)
    assert l3s.generation() == g0 + 1
    released = _spill(t, p, m)
    assert released > 0, "a spill that CAN release was skipped by a stale memo"
    assert _calls(t)[1] == 1, "no further skip: it walked"


def test_an_arena_or_tree_change_ends_the_memo(tmp_path):
    p, arena, root, t, nodes = _prep(tmp_path)
    m = _claimer(t)
    _spill(t, p, m)
    _spill(t, p, m)
    assert _calls(t) == (1, 1)
    t.component_evictable_size_[FULL] = 64        # the tree changed (a node inserted)
    _spill(t, p, m)
    assert _calls(t) == (2, 1), "a tree change must walk again"
    _spill(t, p, m)
    assert _calls(t) == (2, 2)
    arena.ref_slots([int(arena.find_slots([nodes[0].hash_value[0] + "_sfx"])[0][0])], -1)   # an arena reference left
    _spill(t, p, m)
    assert _calls(t) == (3, 2), "an arena change must walk again"


def test_the_walk_of_one_claimer_does_not_answer_for_another_whose_chain_it_skipped(tmp_path):
    """The walk skips the claimer's OWN chain: a zero for claimer A (whose chain holds host copies) says nothing about A's chain for claimer B."""
    p, arena, root, t, nodes = _prep(tmp_path)
    a = UnifiedTreeNode((FULL,))
    a.parent = nodes[3]
    nodes[3].children[("a",)] = a
    a.hash_value = ["a_c0", "a_c1"]
    a.component_data[FULL].value = torch.arange(2, dtype=torch.int64)
    b = _claimer(t)
    assert _spill(t, p, a) == 0
    assert _spill(t, p, a) == 0 and _calls(t) == (1, 1), "the same claimer at the same state: skipped"
    assert _spill(t, p, b) == 0
    assert _calls(t)[0] == 2, "another claimer walks (its chain differs): the memo of A does not answer for B"


def test_457_the_turn_ends_device_only_walk_does_not_answer_for_the_full_spill(tmp_path):
    """formhp-idlepump-1201 (457), METAL Z1E85 01.12.: "S108 TURN-END-PASSAGE n=1 ... released_pages=0", "P0D-SPILL ON ... kind=walk
    ... released=0 ... universal=1", "S83 VICTIM-CENSUS site=spill ... tree_device=0 tree_host_only=2582 ... spill_why=host_only:205/2582" --
    the turn end's form walks the device round only; its zero was noted as the UNIVERSAL memo and the idle sweep's full spills (whose host-leaf
    round would have released 2582 copied pages) skipped their walk for six minutes ("PDFLIP-D-IDLE-PUMP begin unbacked=127 refused=127").
    DANGER DIRECTION as above: a memo must never skip a spill that could free room now."""
    p, arena, root, t, nodes = _prep(tmp_path)
    t._w3_spill_quiet_until = 0.0
    assert t._w3_arena_spill(p, 2, turn_end_room=True) == 0
    c0, s0 = _calls(t)
    if c0 == 0:
        pytest.skip("this harness pool has no batch form: the turn end's walk is not entered")
    assert (c0, s0) == (1, 0)
    assert sm._get(t, None) is None, "the turn end's device-only zero was written as the universal memo: the metal"
    assert sm._get(t, t.W3_MEMO_TURN_END) is not None, "the turn end's own memo is missing: its walk repeats per turn end"
    assert _spill(t, p, None) == 0                      # the full form: it WALKS (here nothing has a copy, so it releases nothing either)
    assert _calls(t) == (2, 0), "the full spill skipped its walk on the turn end's answer"
    t._w3_spill_quiet_until = 0.0                       # the 0.5 s empty backoff is not under test
    assert t._w3_arena_spill(p, 2, turn_end_room=True) == 0
    assert _calls(t) == (2, 1), "the turn end's form at the same state: skipped by its own memo"
    # and the other way round: the full form's universal zero does not stand in for the turn end's form
    sm._put(t, t.W3_MEMO_TURN_END, None)
    t._w3_spill_quiet_until = 0.0
    assert t._w3_arena_spill(p, 2, turn_end_room=True) == 0 and _calls(t)[0] == 3


def test_457_the_idle_passage_takes_the_device_round_first_and_the_full_spill_when_that_freed_nothing():
    """``pdflip_idle_passage`` on a bare object: the order of its two steps, the backoff it clears, what it answers."""
    import types

    from flliper.srt.mem_cache.unified_radix_cache import UnifiedRadixCache as URC

    calls = []
    made = []
    pool = types.SimpleNamespace(arena=types.SimpleNamespace(slots=2647), make_secured_room=lambda want: made.append(want) or 1800)
    t = types.SimpleNamespace(_pdflip_direct_pool=lambda: pool, W3_SPILL_MIN_PAGES=64, _w3_spill_quiet_until=9e18)
    state = {"passage": 0, "spill": 1875}
    saved = (URC._s108_l2_passage, URC._w3_arena_spill)
    URC._s108_l2_passage = lambda self, pl, mk, short: calls.append(("passage", short)) or state["passage"]
    URC._w3_arena_spill = lambda self, pl, need, **kw: calls.append(("spill", need, self._w3_spill_quiet_until, kw)) or state["spill"]
    try:
        # the metal: nothing on the card holds an L2 copy, 2582 pages of host-only nodes have their L3 copy
        assert URC.pdflip_idle_passage(t, 0) == 1875
        assert calls == [("passage", 64), ("spill", 330, 0.0, {})], calls     # 2647 // 8 slots asked; no claimer, the backoff cleared
        assert made == [330]
        # copies of nodes still on the card: the device round alone, the tree keeps every node
        calls.clear()
        state["passage"] = 376
        assert URC.pdflip_idle_passage(t, 0) == 376 and calls == [("passage", 64)]
        # nothing has its copy yet: 0 -- the pump waits for the writer's cycle
        calls.clear()
        state.update(passage=0, spill=0)
        assert URC.pdflip_idle_passage(t, 0) == 0 and [c[0] for c in calls] == ["passage", "spill"]
        # no direct pool / a raising step: 0, never an exception into the idle loop
        assert URC.pdflip_idle_passage(types.SimpleNamespace(_pdflip_direct_pool=lambda: None, W3_SPILL_MIN_PAGES=64), 0) == 0
        URC._s108_l2_passage = lambda self, pl, mk, short: (_ for _ in ()).throw(RuntimeError("boom"))
        assert URC.pdflip_idle_passage(t, 0) == 0
    finally:
        URC._s108_l2_passage, URC._w3_arena_spill = saved


def test_without_the_switch_every_spill_walks(tmp_path, monkeypatch):
    monkeypatch.setattr(sm, "on", lambda env=None: False)
    p, arena, root, t, nodes = _prep(tmp_path)
    m = _claimer(t)
    for _ in range(3):
        _spill(t, p, m)
    assert _calls(t) == (0, 0) or _calls(t)[1] == 0


def test_the_generation_rises_with_every_change_of_the_copy_record(tmp_path):
    p, arena, root, t, nodes = _prep(tmp_path)
    stems = [n.hash_value[0] + "_sfx" for n in nodes[:2]]
    slots = np.asarray([int(s) for s, _st in arena.find_slots(stems)], dtype=np.int64)
    gens = np.asarray(arena.slot_gens_np(slots), dtype=np.int64)
    g = l3s.generation()
    l3s.mark(arena, slots)
    assert l3s.generation() > g
    g = l3s.generation()
    l3s.publish(arena, slots, gens)
    assert l3s.generation() > g
    g = l3s.generation()
    l3s.void_all(arena)
    assert l3s.generation() > g


def test_the_feature_effect_line_and_the_on_line(tmp_path, caplog):
    import logging

    p, arena, root, t, nodes = _prep(tmp_path)
    m = _claimer(t)
    with caplog.at_level(logging.INFO):
        for _ in range(4):
            _spill(t, p, m)
        fe._STATE["t0"] = fe._clock() - 1e6
        line = [x for x in fe.tick() if "name=p0d-spill" in x][0]
    f = dict(re.findall(r"(\w+)=(\S+)", line))
    assert f["calls"] == "4" and f["skips"] == "3" and f["walks"] == "1"
    assert "P0D-SPILL ON fn=_w3_arena_spill" in caplog.text
    print("LIVE-LINE", line[:380])
