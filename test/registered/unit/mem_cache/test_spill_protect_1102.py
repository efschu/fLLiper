"""formhp-spillprotect-1101 (NF 230t, rids 81c6a95d / 2f8ddd1e / 6db7b32f): the turn-end spill took the anchor two waiting requests had just re-read
(``DISPLACE why=turn_end_spill node=442 depth=367104 copy=L3``) -> ~374k tokens re-prefilled; and 3351 ``FLUSH-SPILL victim=none`` with 63 of 63 anchors L3-secured and
unshared left the turn ends' own anchors deferred (6db7b32f: 98k tokens of its session recomputed). Pinned: the resume node of a recent match is protected and goes last, the
lane rule is a preference for turn-end claims, every filter is counted, the park chain stays hard, the old order holds with nothing protected / the switch off."""
from __future__ import annotations

import logging
import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest

from flliper.srt.environ import envs
from flliper.srt.mem_cache import l3_secured as l3s
from flliper.srt.mem_cache import unified_radix_cache as urc
from flliper.srt.pdflip import mamba_arena_displace as mad


def _oa(nid, depth, end=False, lane=0):
    n = types.SimpleNamespace(id=nid, _pdflip_end_anchor=end, pdflip_lane=lane)
    return mad.OwnedAnchor(node=n, depth=depth, rid="", slots=(nid * 10,))


# ----------------------------------------------------------------------------------------------------------------- the picker
def test_unprotected_first_protected_only_when_all_are_protected_and_the_census_names_every_filter():
    a = [_oa(1, 100), _oa(2, 200), _oa(3, 300), _oa(4, 400, end=True)]
    prot = {id(a[0].node), id(a[1].node)}                                   # the shallowest two are the resume nodes of waiting requests
    census = {}
    v = mad.pick_last_resort_victim(a, chain_ids=set(), protected=prot, census=census)
    assert v.node.id == 3                                                   # an unprotected intermediate first (END_LAST would have it before the END anchor anyway)
    assert census["protected"] == 2 and census["pool_slots"] == 4 and census["park_out"] == 0
    v = mad.pick_last_resort_victim(a, chain_ids=set(), protected={id(x.node) for x in a})
    assert v.node.id == 1                                                   # everything protected: the old choice (shallowest, END last)
    assert mad.pick_last_resort_victim(a, chain_ids=set()).node.id == 1     # nothing protected: byte for byte as before


def test_the_lane_rule_is_a_preference_for_a_turn_end_claim_hard_otherwise_and_the_park_chain_stays_hard():
    a = [_oa(1, 100, lane=3), _oa(2, 200, lane=3), _oa(3, 300, lane=2)]
    census = {}
    assert mad.pick_last_resort_victim(a, chain_ids=set(), claimer_lane=0) is None            # hard (K15 / park callers): nobody may take a higher lane's anchor
    v = mad.pick_last_resort_victim(a, chain_ids=set(), claimer_lane=0, lane_soft=True, census=census)
    assert v is not None and v.node.id == 3 and census["lane_out"] == 3                       # soft: the lowest lane's anchor, the lane filter counted
    b = [_oa(1, 100, lane=0), _oa(2, 200, lane=3)]
    assert mad.pick_last_resort_victim(b, chain_ids=set(), claimer_lane=0, lane_soft=True).node.id == 1   # within the lane rule first
    assert mad.pick_last_resort_victim(a, chain_ids={id(x.node) for x in a}, claimer_lane=3, lane_soft=True) is None   # the park chain stays HARD (TURNEND-1022 R1-R4)
    park = {id(a[0].node), id(a[1].node)}
    census2 = {}
    assert mad.pick_last_resort_victim(a, chain_ids=park, claimer_lane=3, lane_soft=True, census=census2).node.id == 3   # off the park chain
    assert census2["park_out"] == 2 and census2["pinned"] == 0                                                          # the filters are counted
    pinned = [mad.OwnedAnchor(node=a[0].node, depth=1, rid="", slots=None)]
    assert mad.pick_last_resort_victim(pinned, chain_ids=set(), lane_soft=True) is None       # a pinned slot (slots None) is never a victim


# ----------------------------------------------------------------------------------------------------------------- the marks
def _tree():
    t = object.__new__(urc.UnifiedRadixCache)
    t.root_node = types.SimpleNamespace(parent=None, children={})
    return t


def _res(node, depth=100000):
    return types.SimpleNamespace(best_match_node=node, state_anchor_depth=depth)


def test_a_match_marks_its_resume_node_for_a_while_deep_matches_only_bounded_and_with_a_notaus():
    t = _tree()
    n1 = types.SimpleNamespace(id=1, parent=t.root_node)
    n2 = types.SimpleNamespace(id=2, parent=t.root_node)
    t._anchor_protect_note(_res(n1))
    t._anchor_protect_note(_res(n2, depth=100))                              # a shallow match (< 4096) marks nothing
    t._anchor_protect_note(_res(t.root_node))
    t._anchor_protect_note(_res(None))
    assert t._anchor_protected_ids() == {id(n1)}
    n1.parent = None                                                         # the node left the tree: the mark goes
    assert t._anchor_protected_ids() == set()
    with envs.FLLIPER_PDFLIP_ANCHOR_PROTECT_S.override(0.0):
        n3 = types.SimpleNamespace(id=3, parent=t.root_node)
        t._anchor_protect_note(_res(n3))
        assert t._anchor_protected_ids() == set()                            # expired at once
    ns = [types.SimpleNamespace(id=i, parent=t.root_node) for i in range(100, 200)]
    for n in ns:
        t._anchor_protect_note(_res(n))
    assert len(t._anchor_prot) <= urc.UnifiedRadixCache.ANCHOR_PROTECT_MAX
    t2 = _tree()
    with envs.FLLIPER_PDFLIP_ANCHOR_PROTECT.override(False):
        t2._anchor_protect_note(_res(types.SimpleNamespace(id=9, parent=t2.root_node)))
    assert not t2.__dict__.get("_anchor_prot") and urc._anchor_protect_set(t2) == set()


# ----------------------------------------------------------------------------------------------------------------- the spill
def _spill_tree(monkeypatch, n_anchors=6, all_secured=True):
    """The turn end's spill over a stub tree: a chain of anchors (ids 1..n, depth 64 each), the claimer node 99, the release recorded."""
    t = object.__new__(urc.UnifiedRadixCache)
    root = types.SimpleNamespace(children={}, parent=None)
    t.root_node = root
    parent, nodes = root, {}
    for i in range(1, n_anchors + 1):
        n = types.SimpleNamespace(id=i, key=list(range(64)), children={}, parent=parent, pdflip_anchor_rid=None, _pdflip_end_anchor=False, pdflip_lane=3)
        parent.children[i] = n
        nodes[i] = n
        parent = n
    claimer = types.SimpleNamespace(id=99, key=list(range(64)), children={}, parent=parent, pdflip_anchor_rid=None, _pdflip_end_anchor=True, pdflip_lane=0)
    t._pdflip_anchor_of = lambda n, mp, allow_end=False: ((n.id <= n_anchors), (n.id * 10,))
    t._shared_slot_spill_skipped = lambda node, site: False
    t._pdflip_claim_lane = lambda node, park=False: 0
    rec = []
    t._pdflip_release_anchor = lambda victim, mp, st, why, for_rid: (rec.append(victim), 1)[1]
    t._pdflip_anchor_ledger = types.SimpleNamespace(of=lambda rid: None)
    mp = types.SimpleNamespace(arena=object(), _backend=object())
    monkeypatch.setattr(l3s, "secured", lambda arena, slots, backend=None, evicting_ok=False: np.array([all_secured] * len(list(slots))))
    monkeypatch.setattr(l3s, "check", lambda arena, slots, backend=None, writer="x": np.array([True] * len(list(slots))))
    return t, mp, nodes, claimer, rec


def test_the_turn_end_spill_takes_an_unprotected_anchor_first_and_the_old_one_when_all_are_protected(monkeypatch, caplog):
    t, mp, nodes, claimer, rec = _spill_tree(monkeypatch)
    info = {}
    t._anchor_protect_note(_res(nodes[1]))
    t._anchor_protect_note(_res(nodes[2]))                                   # two waiting requests resume from the two shallowest anchors
    assert t._pdflip_flush_spill_room(claimer, mp, why="turn_end_spill", info=info) is True
    assert rec[-1].node.id == 3                                              # not 1 / 2 (the shallowest-first choice of before)
    assert info["protected"] == 2 and info["lane_out"] >= 0
    for i in (3, 4, 5, 6):
        t._anchor_protect_note(_res(nodes[i]))
    assert t._pdflip_flush_spill_room(claimer, mp, why="turn_end_spill", info={}) is True
    assert rec[-1].node.id == 1                                              # all protected: the old choice stands (the retry of the read is the net)
    with envs.FLLIPER_PDFLIP_ANCHOR_PROTECT.override(False):                 # Notaus
        t._pdflip_flush_spill_room(claimer, mp, why="turn_end_spill", info={})
    assert rec[-1].node.id == 1


def test_a_turn_end_whose_lane_is_below_every_anchor_still_gets_a_victim_with_the_filters_named(monkeypatch, caplog):
    """The 3351 ``victim=none`` of 230t: every tree anchor L3-secured and unshared, the claimer's lane below all of them."""
    t, mp, nodes, claimer, rec = _spill_tree(monkeypatch, n_anchors=4)
    info = {}
    assert t._pdflip_flush_spill_room(claimer, mp, why="turn_end_spill", info=info) is True and rec
    assert info["lane_out"] == 4 and info["pool_slots"] == 4                 # the lane rule excluded all four before; now only a preference
    t2, mp2, nodes2, claimer2, rec2 = _spill_tree(monkeypatch, n_anchors=3)
    t2._pdflip_park_chain = lambda: {id(n) for n in nodes2.values()}          # a park chain over all of them: the hard exclusion, named in the warning
    with caplog.at_level(logging.WARNING):
        info2 = {}
        assert t2._pdflip_flush_spill_room(claimer2, mp2, why="turn_end_spill", info=info2) is False
    assert info2["park_out"] == 3 and any("victim=none" in r.getMessage() and "park_out" in r.getMessage() for r in caplog.records)
    assert not rec2


def test_the_turn_end_spill_line_carries_the_new_counts():
    import inspect

    src = inspect.getsource(urc.UnifiedRadixCache._s108_anchor_spill)
    assert "protected=%s park_out=%s lane_out=%s" in src


def test_the_new_switches_default_on():
    assert bool(envs.FLLIPER_PDFLIP_ANCHOR_PROTECT.get()) and bool(envs.FLLIPER_PDFLIP_ANCHOR_PROTECT_FLUSH.get())
    assert float(envs.FLLIPER_PDFLIP_ANCHOR_PROTECT_S.get()) == 90.0
