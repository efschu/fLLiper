# SPDX-License-Identifier: Apache-2.0
"""formhp-sitze2aa-1111: the review of 15be8aedce + 60518118aa, six follow-ups, all measured here.
(1) The tree copy in pdflip/d_seat_compact.execute was the one copy without a byte check -- it now runs the SAME bit-exact bundled compare after the pool's
_sync_device and BEFORE the first repoint; a deviation gives the claimed destinations back and names the piece ('byte compare of the tree state id s -> d failed').
(2) _bundled_equal compares BIT-exact through an equal-width int view (fp32->int32, bf16/fp16->int16, fp8/int8->int8, the pattern dual_d_compact.py:462 uses):
matching NaN bit patterns are equal, -0.0 vs 0.0 is NOT; the isnan-lenient branch is gone. (3) The compare walks each piece in blocks of at most the mamba COW
copy's own chunk (formhp_plan.cow_chunk_mib -- the block size IS the booking, nothing new is booked at the Hauptverteiler): one bool temporary per block instead
of up to four whole-piece ones; exactly ONE item() per compaction stays. (4) Blocks combine on ONE device via `.to(acc_device)` -- conv and temporal may sit on
different GPUs; no torch.stack across devices. (5) A REFUSED after the tree part moved says so ('tree=<n> already re-hung: the tree part moved (<n>), the request
part did not'); without a tree part the old tail stands byte-equal. (6) write_through_pending_id (unified_radix_cache.py:499/:6636/:1876) is a hard source:
pin_why/hard_pin gain 'write_through_pending', pinned follows."""

from __future__ import annotations

import inspect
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
from test_formhp_sitze2y_1111 import _mk, _mamba_cache  # noqa: E402  (plain nodes + the real LRUList world)

KW = dict(seats=4, doomed=[(6, 9), (18, 33)], hot_limit=9)


def _lv(pos, row, slot, pp=(), cow=None):
    return SC.Live(req=f"r{pos}", pos=pos, row=row, slot=slot, pp=tuple(pp), cow_src=cow)


def _tree_on(w, nodes):
    """A mamba tree WITHOUT its own lru list (the named walk fallback -- see sitze2y for the list path), bound to the world's pool."""
    root = _mk("root", [0], 0)
    all_nodes = [root] + list(nodes)
    w.sched.tree_cache = types.SimpleNamespace(
        root_node=root, _collect_all_nodes=lambda: list(all_nodes),
        ongoing_write_through={}, ongoing_load_back={}, req_to_token_pool=w.pool)


# ---------------------------------------------------------------------------------------------------------------------------------------------
# (1) the tree copy is compared bit-exactly before ANY repoint; good copies still re-hang
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_1_a_corrupt_tree_copy_refuses_by_name_and_rehangs_nothing(caplog):
    w = World()
    assert w.alloc.claim_free_slots(torch.tensor([7], dtype=torch.int64))
    n7 = _mk("n7", [7], 1)                                              # lock-only: the move itself would run (sitze2z test_a)
    _tree_on(w, [n7])
    mamba = w.pool.mamba_pool
    orig = mamba.copy_from

    def corrupt(src_idx, dst_idx):                                      # every destination drifts by one: the tree compare must catch it
        orig(src_idx, dst_idx)
        mamba.mamba_cache.temporal[:, dst_idx] += 1

    mamba.copy_from = corrupt
    free_before = sorted(int(x) for x in w.alloc.free_slots.tolist())
    w.rt.note_request_end()
    with caplog.at_level(logging.INFO, logger=C.logger.name):
        with pytest.raises(C.CompactRefused) as e:
            SC.attempt(w.sched, w.rt, 1)
    assert "byte compare of the tree state id" in str(e.value), e.value
    assert int(n7.mamba_value.reshape(-1)[0]) == 7, "nothing re-pointed: the compare runs before the first repoint"
    assert sorted(int(x) for x in w.alloc.free_slots.tolist()) == free_before, "the claimed destinations went back with allocator.free, the sources stayed held"
    assert w.rt.stats.get("compact_moves", 0) == 0


def test_1_a_good_tree_copy_still_rehangs(caplog):
    w = World()
    assert w.alloc.claim_free_slots(torch.tensor([7], dtype=torch.int64))
    n7 = _mk("n7", [7], 1)
    _tree_on(w, [n7])
    w.rt.note_request_end()
    with caplog.at_level(logging.INFO, logger=SC.logger.name):
        res = SC.attempt(w.sched, w.rt, 1)
    assert res is not None and int(n7.mamba_value.reshape(-1)[0]) != 7
    assert "SEATCOMPACT DONE" in "\n".join(r.getMessage() for r in caplog.records)


# ---------------------------------------------------------------------------------------------------------------------------------------------
# (2) bit-exact through the int view: matching NaN bits equal, -0.0 vs 0.0 NOT equal
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_2_the_compare_is_bit_exact_not_nan_lenient():
    nan_a = torch.tensor([float("nan"), 1.5], dtype=torch.float32)
    nan_b = nan_a.clone()
    assert SC._bundled_equal([(nan_a, nan_b)]), "equal bit patterns -- NaN included -- are equal"
    assert SC._bundled_equal([(nan_a, nan_a)])
    z = torch.tensor([0.0], dtype=torch.float32)
    mz = torch.tensor([-0.0], dtype=torch.float32)
    assert not SC._bundled_equal([(mz, z)]), "-0.0 and 0.0: same value, DIFFERENT bits -- torch.equal says equal too, the int view is the bit-exact form"
    h = torch.tensor([1.0, -2.0], dtype=torch.bfloat16)
    assert SC._bundled_equal([(h, h.clone())]) and not SC._bundled_equal([(h, torch.tensor([1.0, 2.0], dtype=torch.bfloat16))])


# ---------------------------------------------------------------------------------------------------------------------------------------------
# (3) the block temps stay within the COW chunk, and the host reads per compaction stay ONE
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_3_blocks_are_cow_chunk_sized_and_the_host_read_stays_one(monkeypatch):
    budget = SC._cow_budget_bytes()
    assert budget > 0
    SC._LAST["block_items"] = 0
    counts = {"item": 0}
    real_item = torch.Tensor.item

    def item(self):
        counts["item"] += 1
        return real_item(self)

    monkeypatch.setattr(torch.Tensor, "item", item)
    big = torch.randn(4_000_000)
    assert SC._bundled_equal([(big, big.clone()), (big[:1000], big[:1000].clone())])
    assert counts["item"] == 1, counts                                    # MANY blocks, still ONE read for the stage
    assert SC._LAST["block_items"] * big.element_size() <= budget, (SC._LAST["block_items"], budget)


# ---------------------------------------------------------------------------------------------------------------------------------------------
# (4) everything combines on ONE device (.to(acc_device)) -- no stack across devices
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_4_the_accumulator_combines_on_one_device(monkeypatch):
    src = inspect.getsource(SC._bundled_equal)
    assert ".to(acc_device)" in src, "every block byte is brought to the accumulator's device before it combines"
    counts = {"to": 0}
    real_to = torch.Tensor.to

    def to(self, *a, **kw):
        counts["to"] += 1
        return real_to(self, *a, **kw)

    monkeypatch.setattr(torch.Tensor, "to", to)
    a = torch.randn(5000)
    assert SC._bundled_equal([(a, a.clone()), (a[:10], a[:10].clone())])
    assert counts["to"] >= 2, counts                                      # at least the block verdicts of both pieces crossed into the accumulator


# ---------------------------------------------------------------------------------------------------------------------------------------------
# (5) REFUSED after a moved tree part names it; without a tree part the old tail stands byte-equal
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_5_the_refused_line_names_the_tree_part_that_already_moved(caplog):
    w = World()
    assert w.alloc.claim_free_slots(torch.tensor([7], dtype=torch.int64))
    _tree_on(w, [_mk("n7", [7], 1)])
    mamba = w.pool.mamba_pool
    orig = mamba.copy_from

    def corrupt(src_idx, dst_idx):                                        # only the REQUEST's active-slot destination (the lowest hot id) drifts
        orig(src_idx, dst_idx)
        for j in range(int(dst_idx.numel())):
            di = int(dst_idx[j])
            if di == 3:
                mamba.mamba_cache.temporal[:, di] += 1

    mamba.copy_from = corrupt
    w.rt.note_request_end()
    with caplog.at_level(logging.INFO, logger=SC.logger.name):
        assert SC.attempt(w.sched, w.rt, 1) is None
    text = "\n".join(r.getMessage() for r in caplog.records)
    assert "REFUSED reason=copy_failed" in text, text
    assert "tree=1 already re-hung" in text and "the tree part moved (1), the request part did not" in text, text
    assert "nothing moved" not in text


def test_5_without_a_tree_part_the_refused_tail_is_byte_equal_to_the_old_one(caplog):
    w = World()                                                          # no tree_cache at all
    mamba = w.pool.mamba_pool
    orig = mamba.copy_from

    def corrupt(src_idx, dst_idx):
        orig(src_idx, dst_idx)
        mamba.mamba_cache.temporal[:, dst_idx] += 1

    mamba.copy_from = corrupt
    w.rt.note_request_end()
    with caplog.at_level(logging.INFO, logger=SC.logger.name):
        assert SC.attempt(w.sched, w.rt, 1) is None
    text = "\n".join(r.getMessage() for r in caplog.records)
    assert "nothing moved, the seats stay mapped until it is asked again at_ms=" in text, text
    assert "already re-hung" not in text


# ---------------------------------------------------------------------------------------------------------------------------------------------
# (6) write_through_pending_id is a HARD source: named in pin_why/hard_pin, refuses the move
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_6_a_pending_host_write_refuses_and_names_write_through_pending():
    n = _mk("n7", [9], 0)
    n.write_through_pending_id = "n7"                                    # the node's id is taken for a host write that has not landed (urc:6636/:1876)
    cache, counter, _lst = _mamba_cache([n])
    a = C.TreeView(cache).anchors()[0]
    assert counter[0] == 0
    assert a.pin_why == "write_through_pending" and a.hard_pin == "write_through_pending" and bool(a.pinned)
    with pytest.raises(SC.Refused) as e:
        SC.plan_moves([_lv(0, 1, 1)], doomed_used=[9], free_rows=[2], free_ids=[14], anchors={9: a}, **KW)
    assert e.value.reason == "anchor_pinned" and "(write_through_pending;" in e.value.detail, e.value.detail


# ---------------------------------------------------------------------------------------------------------------------------------------------
# (7) the accumulator must not wrap: OR of the block bytes, not an int8 sum (review 2)
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_7_exactly_256_differing_blocks_are_still_unequal():
    def blocks(n):
        return [(torch.zeros(1), torch.ones(1)) for _ in range(n)]

    assert SC._bundled_equal([(torch.zeros(1), torch.zeros(1))])
    for n in (255, 256, 257):
        assert not SC._bundled_equal(blocks(n)), n      # an int8 SUM would fold 256 ones back to 0 and say 'equal' -- silent wrong move


# ---------------------------------------------------------------------------------------------------------------------------------------------
# (8) the pieces are STRIDED slices (t[:, slot] of a [layers, slots, ...] tensor): the compare must not copy them (review 1)
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_8_strided_pieces_compare_without_a_copy(monkeypatch):
    counts = {"reshape": 0, "ne_max": 0}
    real_reshape, real_ne = torch.Tensor.reshape, torch.Tensor.__ne__

    def reshape(self, *a, **kw):
        counts["reshape"] += 1
        return real_reshape(self, *a, **kw)

    def ne(self, other):
        out = real_ne(self, other)
        if int(out.numel()) > counts["ne_max"]:
            counts["ne_max"] = int(out.numel())          # the ONE bool temporary per block: its size IS the transient of the stage
        return out

    monkeypatch.setattr(torch.Tensor, "reshape", reshape)
    monkeypatch.setattr(torch.Tensor, "__ne__", ne)
    t = torch.randn(36, 6, 8, 16)
    x = t[:, 1]                                            # the shape a real piece has: layers x state, strided along dim 0's stride
    y = x.clone()                                          # the same bytes in a contiguous copy -- what the move's dst looks like after the copy
    assert SC._bundled_equal([(x, y)]), "equal bytes on two strided pieces"
    assert counts["reshape"] == 0, counts                  # the old form reshaped each piece to 1-D -- that copies the whole strided slice (~2 x 108 MiB)
    y[0, 0, 0] += 1.0
    assert not SC._bundled_equal([(x, y)])
    assert counts["ne_max"] * x.element_size() <= max(SC._cow_budget_bytes(), int(x[0].numel()) * x.element_size())
