"""formhp-l2passage-1129: L2 is a PASSAGE to L3 -- a turn end whose stage-(i) room did not pay hands the L3-secured L2 copies of
device-resident nodes back and claims again.

THE METAL (boot ..._e57d83bbba_1129_122356.D.log, KV arena 2 GiB = 2647 slots, 8 agent sessions). ``ARENA-REF-HOLDERS pool=FULL
tree=2605 ... arena_pinned=2605 arena_complete=2605``: every slot was this tree's host copy of a node whose KV was still on the card, every
page had its L3 copy (``L3-REUSE WRITE-BEHIND ... pending=0``). The turn end's room takes unreferenced slots only (KVLEITER-1022 stage (i)) and
the spill that hands such copies back was shut out of every turn end (S108): ONE ``W3-ARENA SPILL`` in five minutes, 132 x ``#1421
BACKUP-REFUSED``, ``S108 TURN-END-L2 ... deferred_open=166..174``, 65792 known tokens computed again (``kvdown_l2:17216`` ...).

THE RULE. ``_s108_make_room`` (once per turn end, kind kv): stage (i) first; what it did not pay is asked of the spill's DEVICE round in its
write-free batch form (``_w3_arena_spill(turn_end_room=True)``): only nodes still on the card, only when EVERY page has its L3 copy by the
write-behind's record -- the node stays in the tree and on the card (``l3_present``), its host rows go, stage (i) takes the slots.

DANGER DIRECTIONS tested: nothing without an L3 copy leaves L2; nothing is written or queued twice in this thread; no node leaves the tree
(no host-leaf round); the switch restores the old deferral. Real C arena (harness of test_w3_arena_spill_0929)."""
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(__file__)

#: keep the scheduler forms of l3_secured: a spill only reads the write-behind's record
L3_ASYNC_REAL = True

import logging
import os

import numpy as np
import pytest

from flliper.srt import feature_effect as fe
from flliper.srt.mem_cache import l3_secured as l3s
from flliper.srt.mem_cache import unified_radix_cache as urc
from flliper.srt.mem_cache.pool_host import arena_pool as ap
from flliper.srt.pdflip import host_only_spill as hos
from flliper.srt.pdflip import spill_memo as sm

from test_w3_arena_spill_0929 import FULL, _full_tree, pytestmark  # noqa: E402,F401

U = urc.UnifiedRadixCache


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    fe.reset_for_tests()
    monkeypatch.setattr(l3s, "request", lambda arena, slots: len(slots))
    monkeypatch.setattr(sm, "on", lambda env=None: True)
    monkeypatch.delenv("FLLIPER_PDFLIP_TURNEND_L2_PASSAGE", raising=False)
    urc._P0D_SPILL_SAID.clear()
    yield
    fe.reset_for_tests()


def _prep(tmp_path, slots=8):
    p, arena, root, t, nodes = _full_tree(tmp_path, slots=slots)
    t.component_evictable_size_ = {}
    t.component_protected_size_ = {}
    t.evictable_device_leaves = set()
    return p, arena, root, t, nodes


def _secure(p, arena, root, nodes):
    """What the write-behind does: the copies exist on disk and its record says so."""
    stems = [n.hash_value[0] + "_sfx" for n in nodes]
    slots = np.asarray([int(s) for s, _st in arena.find_slots(stems)], dtype=np.int64)
    gens = np.asarray(arena.slot_gens_np(slots), dtype=np.int64)
    for st in stems:
        (root / (st + ".bin")).write_bytes(b"\x00" * 64)
    p._backend.l3_listed = lambda stems_: [True for _ in stems_]
    l3s.publish(arena, slots, gens)


def _turn_end(t, need=2):
    t._s108_turn_end_active = True
    t._s108_room_tried = set()
    t._s108_room_need = {"kv": need, "mamba": 0}
    t._w3_spill_quiet_until = 0.0
    return t


def _host_held(nodes):
    return [n for n in nodes if n.component_data[FULL].host_value is not None]


def test_metal_a_full_arena_of_secured_device_copies_gives_the_turn_end_its_room(tmp_path, caplog):
    """The metal's shape on the real arena: 8 of 8 slots held by the tree, every node on the card, every page on L3. Stage (i) alone frees
    nothing (the old turn end deferred); the passage releases the copies and the turn end has its room."""
    p, arena, root, t, nodes = _prep(tmp_path)
    _secure(p, arena, root, nodes)
    assert ap._arena_free_slots(arena) == 0
    assert p.make_secured_room(2) == 0, "stage (i) takes unreferenced slots only: this is the wall of the metal"
    _turn_end(t, need=2)
    with caplog.at_level(logging.INFO):
        assert U._s108_make_room(t, p, 2, "kv") is True
    assert ap._arena_free_slots(arena) >= 2
    gone = [n for n in nodes if n.component_data[FULL].host_value is None]
    assert len(gone) >= 2
    for n in nodes:
        assert n.component_data[FULL].value is not None, "a node left the card: the passage releases the L2 copy only"
        assert n.parent is not None and n in n.parent.children.values(), "a node left the tree at a turn end"
    assert all(n.l3_present for n in gone), "the released node is store-backed"
    assert any("S108 TURN-END-PASSAGE n=1 short=2" in r.message for r in caplog.records), [r.message for r in caplog.records][-4:]
    st = t._s108_passage_stats
    assert st["n"] == 1 and st["released"] >= 2 and st["freed"] >= 2


def test_nothing_without_an_l3_copy_leaves_l2(tmp_path):
    """DATA-LOSS DIRECTION: no page has its copy yet (the write-behind has not run). The passage releases nothing, writes nothing here, the
    turn end defers by name as before -- and every node keeps its host copy."""
    p, arena, root, t, nodes = _prep(tmp_path)
    asked = []
    import flliper.srt.mem_cache.l3_secured as _l

    _turn_end(t, need=2)
    before = sorted(os.listdir(root))
    _l.request = lambda arena_, slots: asked.append(len(slots)) or len(slots)   # the fixture restores it
    assert U._s108_make_room(t, p, 2, "kv") is False
    assert ap._arena_free_slots(arena) == 0
    assert len(_host_held(nodes)) == len(nodes), "a host copy without an L3 copy was released"
    assert sorted(os.listdir(root)) == before, "the scheduler thread wrote to the store at a turn end"
    assert t._s108_passage_stats["released"] == 0 and t._s108_passage_stats["freed"] == 0


def test_only_the_secured_copies_go(tmp_path):
    """Half of the nodes are secured: exactly those may go, the others keep their host copy."""
    p, arena, root, t, nodes = _prep(tmp_path)
    _secure(p, arena, root, nodes[:4])
    _turn_end(t, need=8)
    assert U._s108_make_room(t, p, 8, "kv") is True
    for n in nodes[4:]:
        assert n.component_data[FULL].host_value is not None, "an unsecured copy left L2"
    assert 1 <= ap._arena_free_slots(arena) <= 4


def test_one_walk_frees_a_share_of_the_arena_not_only_the_demand(tmp_path):
    """Amortised: the turn end asks for 1 page; the walk hands back at least slots / L2_PASSAGE_SHARE so the next turn ends find free room
    (the released slots are unreferenced: the next stage (i) takes them without a walk)."""
    p, arena, root, t, nodes = _prep(tmp_path, slots=32)
    _secure(p, arena, root, nodes)
    _turn_end(t, need=1)
    assert U._s108_make_room(t, p, 1, "kv") is True
    released = len([n for n in nodes if n.component_data[FULL].host_value is None])
    assert released >= 32 // U.L2_PASSAGE_SHARE, released
    # the next turn end: stage (i) alone pays (no further walk)
    n0 = t._s108_passage_stats["n"]
    _turn_end(t, need=1)
    assert U._s108_make_room(t, p, 1, "kv") is True or ap._arena_free_slots(arena) >= 1
    assert t._s108_passage_stats["n"] == n0, "a second walk although the first one left unreferenced slots"


def test_the_turn_end_form_never_enters_the_host_leaf_round(tmp_path, monkeypatch):
    """No node leaves the tree at a turn end: the rounds behind the device round are not entered (the plain claim's spill still enters them)."""
    p, arena, root, t, nodes = _prep(tmp_path)
    entered = []
    monkeypatch.setattr(hos, "armed", lambda cache: True)
    monkeypatch.setattr(hos, "spill_host_only",
                        lambda *a, **k: entered.append(1) or {"released": 0, "ready": 0, "skipped": 0})
    _turn_end(t)
    assert t._w3_arena_spill(p, 2, turn_end_room=True) == 0 and entered == []
    # the control, on a fresh world (no memo of the walk above): the plain claim's spill does reach the round
    (tmp_path / "b").mkdir()
    p2, _arena2, _root2, t2, _nodes2 = _prep(tmp_path / "b")
    t2._w3_spill_quiet_until = 0.0
    assert t2._w3_arena_spill(p2, 2, claimer=None) == 0
    assert entered, "the gate under test is real: the plain spill reaches the host-leaf round on this harness"


def test_a_turn_end_without_the_form_still_never_spills(tmp_path):
    """S108 unchanged for every other caller inside a turn end: only ``turn_end_room`` passes the guard."""
    p, arena, root, t, nodes = _prep(tmp_path)
    _secure(p, arena, root, nodes)
    _turn_end(t)
    assert t._w3_arena_spill(p, 2) == 0 and t._s108_spill_skipped == 1
    assert len(_host_held(nodes)) == len(nodes)


def test_a_pool_without_the_batch_form_releases_nothing_at_a_turn_end(tmp_path):
    """The per-node ``secure_rows_to_l3`` may WRITE in this thread: a pool whose batch form is not the production one (unit seams, spies)
    releases nothing through the turn end's form."""
    p, arena, root, t, nodes = _prep(tmp_path)
    _secure(p, arena, root, nodes)
    p.secure_rows_to_l3 = lambda hv: (_ for _ in ()).throw(AssertionError("the writing per-node form ran at a turn end"))
    assert ap.batch_secure_fn(p) is None
    _turn_end(t)
    assert t._w3_arena_spill(p, 2, turn_end_room=True) == 0
    assert len(_host_held(nodes)) == len(nodes)


def test_the_switch_restores_the_old_deferral(tmp_path, monkeypatch):
    p, arena, root, t, nodes = _prep(tmp_path)
    _secure(p, arena, root, nodes)
    monkeypatch.setenv("FLLIPER_PDFLIP_TURNEND_L2_PASSAGE", "0")
    _turn_end(t, need=2)
    assert U._s108_make_room(t, p, 2, "kv") is False
    assert len(_host_held(nodes)) == len(nodes) and ap._arena_free_slots(arena) == 0


def test_the_anchor_kind_is_untouched(tmp_path):
    """The mamba arena has its own turn-end displacement (``turn_end_spill``): the KV passage never runs for ``kind='mamba'``."""
    p, arena, root, t, nodes = _prep(tmp_path)
    _secure(p, arena, root, nodes)
    _turn_end(t, need=2)
    t._s108_room_need = {"kv": 0, "mamba": 2}
    assert U._s108_make_room(t, p, 2, "mamba") is False
    assert len(_host_held(nodes)) == len(nodes) and "_s108_passage_stats" not in t.__dict__
