# SPDX-License-Identifier: Apache-2.0
"""formhp-sitze2z-1111 (hf6p pin_why evidence: SEATCOMPACT REFUSED reason=anchor_pinned always for the tree state on id 30 with 'lock:1', twice 'lock:1+write_through'
-> ONE lock_ref of a RUNNING request holds the anchor; the node is eviction-protected, its state sits in a high pair that keeps 704 MiB mapped while the request
decodes on its own low seat). Re-hang: an anchor whose ONLY pin is the lock may move like an unpinned one -- the compaction copies the state down (idle device),
compares bytes, re-points the node value, frees the old id; the reader of the locked node finds the state on the new id. Hard sources keep refusing: an in-flight
write-through / load-back or a multi-slot value keeps reading the OLD id. Safety: a running request whose open COW copies FROM the anchor's id still refuses the
whole move (the cow_src guard covers the tree anchors' ids too -- moved_ids holds them). Inventory of host-held node ids (3b, read-only finding): the ONLY request field
that carries a matched node's state id is ``req.mamba_cow_src_index`` -- declared schedule_batch.py:1494, set by hi_mamba_radix_cache.py:1574 / mamba_radix_cache.py:2011
/ unified_cache_components/mamba_component.py:957, read and emptied by ScheduleBatch.prepare_for_extend (schedule_batch.py:4486-4523), consulted for provenance at
memory_pool.py:773 / :2683; the load-back paths draw a fresh own id (hi_mamba_radix_cache.py:1565-1571, mamba_component.py:2165-2171), they never adopt the node's id.
So the cow_src guard covers the whole window; no extra id-holder class is needed -- test_e pins these markers."""

from __future__ import annotations

import logging
import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import formhp_seat_compact as SC  # noqa: E402
from flliper.srt.pdflip import d_seat_compact as C  # noqa: E402
from test_formhp_seat_compact_1110 import World, _clean  # noqa: E402,F401  (the autouse fixture comes along with it)
from test_formhp_sitze2v_1111 import _node  # noqa: E402  (the miniature mamba node: id / mamba_value / mamba_lock_ref)

KW = dict(seats=4, doomed=[(6, 9), (18, 33)], hot_limit=9)


def _lv(pos, row, slot, pp=(), cow=None):
    return SC.Live(req=f"r{pos}", pos=pos, row=row, slot=slot, pp=tuple(pp), cow_src=cow)


def _tree(w, nodes):
    """A mamba-kind tree the TreeView reads (root + leaves), bound to the world's pool so the bytes pool resolves to FakeMamba."""
    root = _node("root", [0])
    all_nodes = [root] + list(nodes)
    w.sched.tree_cache = types_ns(root, all_nodes, w)


def types_ns(root, all_nodes, w):
    import types

    return types.SimpleNamespace(root_node=root, _collect_all_nodes=lambda: list(all_nodes),
                                 ongoing_write_through={}, ongoing_load_back={}, req_to_token_pool=w.pool)


def _anchor_of(w, node):
    return C.TreeView(w.sched.tree_cache).anchors()[0]


# ---------------------------------------------------------------------------------------------------------------------------------------------
# (a) a lock-only anchor moves: state copied down, node re-pointed, old id back free, DONE
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_a_a_lock_only_anchor_rehangs_into_the_low_pair(caplog):
    w = World()
    assert w.alloc.claim_free_slots(torch.tensor([7], dtype=torch.int64))      # tree state on hot id 7 -- pair 1 of the doomed pairs, held by nobody in the batch
    n7 = _node("n7", [7], lock=1)                                              # ONE lock_ref of a running request; no write-through, no load-back, single slot
    _tree(w, [n7])
    mc = w.pool.mamba_pool.mamba_cache
    src_bytes = mc.temporal[:, 7].clone()
    w.rt.note_request_end()
    with caplog.at_level(logging.INFO, logger=SC.logger.name):
        res = SC.attempt(w.sched, w.rt, 1)
    assert res is not None, "the lock-only pin no longer refuses the whole compaction"
    new = int(n7.mamba_value.reshape(-1)[0])
    assert new != 7 and w.rt.stats["compact_moves"] >= 1
    assert bool(torch.equal(mc.temporal[:, new], src_bytes)), "the state bytes sit on the destination (copy on the idle device)"
    assert 7 in [int(x) for x in w.alloc.free_slots.tolist()], "the old id went back to the allocator"
    assert w.reqs[0].req_pool_idx == 3 and "SEATCOMPACT DONE" in "\n".join(r.getMessage() for r in caplog.records)
    assert int(n7.mamba_lock_ref) == 1, "the lock itself is untouched -- only the id it names moved"


# ---------------------------------------------------------------------------------------------------------------------------------------------
# (b)/(c) the HARD sources still refuse, named behind the kept text start
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_b_a_lock_plus_write_through_still_refuses_and_names_write_through():
    w = World()
    n7 = _node("n7", [7], lock=1)
    _tree(w, [n7])
    w.sched.tree_cache.ongoing_write_through["n7"] = object()                  # the D2H copy reads the old id while it runs -> hard
    a = _anchor_of(w, n7)
    assert a.pin_why == "lock:1+write_through" and a.hard_pin == "write_through"
    with pytest.raises(SC.Refused) as e:
        SC.plan_moves([_lv(0, 1, 1)], doomed_used=[7], free_rows=[2], free_ids=[14], anchors={7: a}, **KW)
    assert e.value.reason == "anchor_pinned"
    assert e.value.detail.startswith("tree state on id 7 is pinned (") and "(write_through;" in e.value.detail, e.value.detail


def test_c_multi_slot_and_load_back_stay_refused_and_name_themselves():
    w = World()
    n_multi = _node("nm", [6, 7])                                              # two states ride on one node value
    _tree(w, [n_multi])
    a = _anchor_of(w, n_multi)
    assert a.hard_pin == "multi_slot" and "lock" not in a.pin_why
    with pytest.raises(SC.Refused) as e:
        SC.plan_moves([_lv(0, 1, 1)], doomed_used=[6, 7], free_rows=[2], free_ids=[14, 15], anchors={6: a, 7: a}, **KW)
    assert e.value.reason == "anchor_pinned" and "(multi_slot;" in e.value.detail, e.value.detail
    w2 = World()
    n_lb = _node("nl", [7])
    _tree(w2, [n_lb])
    w2.sched.tree_cache.ongoing_load_back["nl"] = object()                     # the H2D copy writes the old id while it runs
    a2 = _anchor_of(w2, n_lb)
    assert a2.hard_pin == "load_back"
    with pytest.raises(SC.Refused) as e2:
        SC.plan_moves([_lv(0, 1, 1)], doomed_used=[7], free_rows=[2], free_ids=[14], anchors={7: a2}, **KW)
    assert "(load_back;" in e2.value.detail, e2.value.detail


# ---------------------------------------------------------------------------------------------------------------------------------------------
# (d) the cow_src guard covers the tree anchors' ids: an open COW from the anchor's id refuses the move
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_d_a_request_that_copies_from_the_anchors_id_still_refuses_the_whole_move(caplog):
    w = World(rows=(3, 1, 2), slots=(3, 1, 2), pps=((4, 5), (10, 11), (12, 13)))   # nobody above the target by row: only the anchor would move
    assert w.alloc.claim_free_slots(torch.tensor([7], dtype=torch.int64))
    n7 = _node("n7", [7], lock=1)
    _tree(w, [n7])
    w.reqs[0].mamba_cow_src_index = torch.tensor([7], dtype=torch.int64)       # A's first forward still copies FROM the anchor's slot
    w.rt.note_request_end()
    with caplog.at_level(logging.INFO, logger=SC.logger.name):
        assert SC.attempt(w.sched, w.rt, 1) is None
    text = "\n".join(r.getMessage() for r in caplog.records)
    assert "REFUSED reason=open_cow_or_clear" in text and "copies from id 7" in text.replace(",", " "), text   # the moved_ids guard, not the row check
    assert int(n7.mamba_value.reshape(-1)[0]) == 7 and int(w.reqs[0].mamba_pool_idx) == 3, "nothing moved: the anchor kept its id beside the request"
    assert w.rt.stats["compact_refused_by"] == {"open_cow_or_clear": 1}


# ---------------------------------------------------------------------------------------------------------------------------------------------
# (e) the inventory as a pinned marker check: the node id lives ONLY in mamba_cow_src_index, and prepare_for_extend empties it
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_e_the_only_host_side_node_id_holder_is_the_cow_source_field():
    sb = open(os.path.join(os.path.dirname(SC.__file__), "managers", "schedule_batch.py")).read()
    hm = open(os.path.join(os.path.dirname(SC.__file__), "mem_cache", "hi_mamba_radix_cache.py")).read()
    assert "self.mamba_cow_src_index: Optional[torch.Tensor] = None" in sb, "the field declaration moved -- re-read the inventory"
    assert "req.mamba_cow_src_index = None" in sb, "prepare_for_extend still empties the field right after the COW copy"
    assert "req.mamba_cow_src_index = mamba_node.mamba_value" in hm, "the load-back side names the matched node's value into the same single field"


# ---------------------------------------------------------------------------------------------------------------------------------------------
# (f) rollback: a failing tree copy refuses BEFORE any node moved; a corrupt request copy keeps the named copy_failed
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_f_a_failing_tree_copy_rolls_back_without_repointing(caplog):
    w = World(rows=(3, 1, 2), slots=(3, 1, 2), pps=((4, 5), (10, 11), (12, 13)))   # no request rows above the target: only the anchor moves
    assert w.alloc.claim_free_slots(torch.tensor([8], dtype=torch.int64))          # tree state on hot id 8 (pair 2 of the doomed pairs)
    n8 = _node("n8", [8], lock=1)
    _tree(w, [n8])

    def boom(src, dst):
        raise RuntimeError("cuMemcpyAsync rc=-999")

    w.pool.mamba_pool.copy_from = boom
    w.rt.note_request_end()
    with caplog.at_level(logging.INFO, logger=SC.logger.name):
        with pytest.raises(C.CompactRefused):
            SC.attempt(w.sched, w.rt, 1)
    assert int(n8.mamba_value.reshape(-1)[0]) == 8, "nothing re-pointed: the copy died before the commit of the tree part"
    assert 8 not in [int(x) for x in w.alloc.free_slots.tolist()], "the old id stays held"


def test_f_a_corrupt_request_copy_still_names_the_gdn_piece(caplog):
    w = World()
    assert w.alloc.claim_free_slots(torch.tensor([7], dtype=torch.int64))
    _tree(w, [_node("n7", [7], lock=1)])
    mamba = w.pool.mamba_pool
    orig = mamba.copy_from

    def corrupt(src, dst):                                                     # the copy lands, then the destination drifts -- only on the REQUEST's active-slot
        orig(src, dst)                                                          # destination (hot id 3), so the tree compare of the anchor (sitze2aa review 1)
        for j in range(int(dst.numel())):                                       # stays clean and the copy_failed below comes from the GDN piece check
            di = int(dst[j])
            if di == 3:
                mamba.mamba_cache.temporal[:, di] += 1

    mamba.copy_from = corrupt
    w.rt.note_request_end()
    with caplog.at_level(logging.INFO, logger=SC.logger.name):
        assert SC.attempt(w.sched, w.rt, 1) is None
    text = "\n".join(r.getMessage() for r in caplog.records)
    assert "REFUSED reason=copy_failed" in text and "byte compare of the GDN state id" in text.replace(",", " "), text   # the line's detail is comma-ed by the logger call
    assert w.rt.stats["compact_refused_by"] == {"copy_failed": 1} and w.rt.stats["compact_moves"] == 0
    assert w.reqs[0].req_pool_idx == 7, "the request references were not touched (rollback precedes the commit)"
