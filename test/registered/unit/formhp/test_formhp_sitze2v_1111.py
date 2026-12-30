# SPDX-License-Identifier: Apache-2.0
"""formhp-sitze2v-1111 (hf6k log: 18x REFUSED reason=anchor_pinned, always the same id 33, STRANDED stays at 704 MiB -- the line named FOUR possible pins
(lock_ref > 0, ongoing_write_through, ongoing_load_back, a node with more than one state) but never WHICH one). Diagnosis only: the Anchor learns a
``pin_why`` ('lock:<n>' / 'write_through' / 'load_back' / 'multi_slot', several joined by '+', empty = not pinned), set in TreeView.anchors from EXACTLY
the conditions ``pinned`` already checks (``pinned`` stays bool(pin_why) -- nothing moves differently). The refusal's detail carries the why behind the kept
text start, and the seat runtime counts it: stats['compact_pinned_by'][why], summed as ``compact_pinned_total`` in the FEATURE-EFFECT ``seat-compact``
path. Tests: (a)-(e) the why per condition on a fake mamba tree through the real TreeView.anchors; (f) an unpinned anchor still moves through the real
plan_moves; (g) the count + the REFUSED line + the effect sum end to end on the compaction world."""

from __future__ import annotations

import logging
import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import formhp_seat_compact as SC  # noqa: E402
from flliper.srt.pdflip import d_seat_compact as C  # noqa: E402
from test_formhp_seat_compact_1110 import World, _clean  # noqa: E402,F401  (the autouse fixture comes along with it)

KW = dict(seats=4, doomed=[(6, 9), (18, 33)], hot_limit=9)


def _lv(pos, row, slot, pp=()):
    return SC.Live(req=f"r{pos}", pos=pos, row=row, slot=slot, pp=tuple(pp))


def _node(nid, slots, lock=0, host=None):
    return types.SimpleNamespace(id=nid, mamba_value=torch.tensor(slots, dtype=torch.int64),
                                 mamba_lock_ref=lock, mamba_host_value=host)


def _cache(nodes, wt=(), lb=()):
    """The MambaRadixCache shape TreeView reads: a root plus one leaf per state, the in-flight dicts keyed by the node id."""
    root = types.SimpleNamespace(id="root", mamba_value=None, mamba_lock_ref=0, mamba_host_value=None)
    all_nodes = [root] + list(nodes)
    return types.SimpleNamespace(root_node=root, _collect_all_nodes=lambda: list(all_nodes),
                                 ongoing_write_through={n.id: object() for n in nodes if n.id in wt},
                                 ongoing_load_back={n.id: object() for n in nodes if n.id in lb})


def _anchor(node, **kw):
    return C.TreeView(_cache([node], **kw)).anchors()[0]


# ---------------------------------------------------------------------------------------------------------------------------------------------
# (a)-(e) TreeView.anchors names the pinning condition (the same four the old bare bool came from)
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_a_a_locked_anchor_names_the_lock_with_its_count():
    a = _anchor(_node("n1", [7], lock=2))
    assert a.pinned and a.pin_why == "lock:2", a


def test_b_a_write_through_anchor_names_write_through_and_stays_unbacked():
    host = torch.tensor([7], dtype=torch.int64)
    a = _anchor(_node("n1", [7], host=host), wt=("n1",))
    assert a.pinned and a.pin_why == "write_through", a
    assert not a.backed, "a landing D2H copy is not a landed host copy (unchanged rule)"


def test_c_a_load_back_anchor_names_load_back():
    a = _anchor(_node("n1", [7]), lb=("n1",))
    assert a.pinned and a.pin_why == "load_back", a


def test_d_several_pins_join_with_a_plus_lock_first():
    a = _anchor(_node("n1", [7], lock=1), wt=("n1",))
    assert a.pin_why == "lock:1+write_through", a


def test_e_a_node_with_more_than_one_state_names_multi_slot_on_every_slot():
    aa = C.TreeView(_cache([_node("n1", [7, 8])])).anchors()
    assert [x.slot for x in aa] == [7, 8] and all(x.pinned and x.pin_why == "multi_slot" for x in aa)


def test_an_unpinned_anchor_stays_unnamed_and_unpinned():
    a = _anchor(_node("n1", [7]))
    assert not a.pinned and a.pin_why == ""


# ---------------------------------------------------------------------------------------------------------------------------------------------
# (f) the diagnosis changes the move of nothing: an unpinned anchor moves through plan_moves exactly as before
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_f_an_unpinned_anchor_still_moves_into_the_host_ids():
    a = _anchor(_node("n1", [7]))
    plan = SC.plan_moves([_lv(0, 1, 1)], doomed_used=[7], free_rows=[2], free_ids=[12], anchors={7: a}, **KW)
    assert [(x.slot, d) for x, d in plan.tree] == [(7, 12)], "the VRAM anchor goes to a host id as always"


def test_f_a_pinned_anchor_refuses_behind_the_kept_text_start_and_names_the_condition():
    # formhp-sitze2z-1111: a LOCK-only anchor now MOVES (see sitze2z test_a); the refusal case is the hard part -- here a running write-through beside the lock
    a = _anchor(_node("n1", [33], lock=3), wt=("n1",))
    with pytest.raises(SC.Refused) as e:
        SC.plan_moves([_lv(0, 1, 1)], doomed_used=[33], free_rows=[2], free_ids=[12], anchors={33: a}, **KW)
    assert e.value.reason == "anchor_pinned"
    assert e.value.detail.startswith("tree state on id 33 is pinned (") and "write_through;" in e.value.detail, e.value.detail


# ---------------------------------------------------------------------------------------------------------------------------------------------
# (g) end to end on the compaction world: the REFUSED line names the condition, the counts and the effect sum follow it
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_g_the_refusal_counts_the_condition_per_pin_and_the_effect_sums_it(caplog):
    # formhp-sitze2z-1111: the refusing pin is the HARD part (write_through beside the lock); a lock-only anchor would move now -- sitze2z test_a pins that.
    w = World()
    assert w.alloc.claim_free_slots(torch.tensor([7], dtype=torch.int64))     # a tree state on hot id 7 (pair 1 of the doomed pairs), held by nobody in the batch
    w.sched.tree_cache = _cache([_node("n7", [7], lock=2)], wt=("n7",))
    w.rt.note_request_end()
    with caplog.at_level(logging.INFO, logger=SC.logger.name):
        assert SC.attempt(w.sched, w.rt, 1) is None                           # 28 / 20 / 8 would move, but the hard-pinned anchor on 7 refuses the whole plan
    text = "\n".join(r.getMessage() for r in caplog.records)     # the line's detail has its spaces comma-ed by the logger call -- "(write_through;" survives that intact
    assert "REFUSED reason=anchor_pinned" in text and "(write_through;" in text, text
    assert w.rt.stats["compact_refused_by"] == {"anchor_pinned": 1}
    assert w.rt.stats["compact_pinned_by"] == {"write_through": 1}, w.rt.stats
    assert w.rt.effect()["compact_pinned_total"] == 1.0
    assert w.reqs[0].req_pool_idx == 7, "a refused compaction moves nothing (unchanged)"
