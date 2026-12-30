# SPDX-License-Identifier: Apache-2.0
"""formhp-kvfree-1112 (review A2, V2/V3): only giants are evictable, their anchor unsecured, a plain peel (the alloc path) -- the room arrives through the deferred join, not as an OOM.

V3 holds an anchored store-backed leaf in peel pass 1 and, in pass 2, parks K15's own anchor write (the walk's no-wait list) instead of waiting for it: the parked leaf is a locked
node, off the device-leaf set, so no pass of THAT peel takes it. The first peel therefore delivers nothing -- and drops nothing (no anchor lost). The alloc path's confiscation rung
(common._evict_past_confiscation) peels again after the scheduler's ack poll; by then the anchor copy is secured and the second peel delivers the giant. Rides the REAL
``FullComponent._peel`` + ``_evict_device_leaf`` + ``_pdflip_l3_drop`` (the UD-LAST harness of test_ud_last_arenafull_1021, the solo-host route of test_formhp_chash_1103).
"""
import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
here = os.path.dirname(__file__)
sys.path.insert(0, here)
sys.path.insert(0, os.path.join(here, "..", "pdflip"))

import pytest  # noqa: E402
import torch  # noqa: E402

import test_ud_last_arenafull_1021 as UL  # noqa: E402
from test_formhp_chash_1103 import form_a_plan  # noqa: E402,F401
from flliper.srt.mem_cache import unified_radix_cache as U  # noqa: E402
from flliper.srt.mem_cache.unified_cache_components import ComponentType  # noqa: E402
from flliper.srt.pdflip import pp_slot_fidelity as SF  # noqa: E402
from flliper.srt.pdflip import ud_last as UDL  # noqa: E402

URC = U.UnifiedRadixCache
MAMBA = int(ComponentType.MAMBA)


def _giant_world(monkeypatch, form_a_plan):
    from flliper.srt import formhp_detach as fd

    form_a_plan(rank=0)
    monkeypatch.setattr(fd, "_HOST_DETACHED", True)
    monkeypatch.setenv(SF.ENV, "1")
    t, root = UL._fake_tree(True)
    giant = UL._Node(1, root, 6000, prio=1.0)
    n = len(ComponentType)
    giant.component_data = [types.SimpleNamespace(value=None, host_value=None) for _ in range(n)]
    giant.component_data[MAMBA].value = torch.tensor([5])           # the device anchor
    giant.l3_present = True                                          # the KV is in the store
    giant.write_through_pending_id = None
    t.evictable_device_leaves = {giant}
    monkeypatch.setattr(URC, "_pdflip_l3_drop_under_pressure", staticmethod(lambda self, nd: True))     # the arena cannot take the node's claim
    monkeypatch.setattr(URC, "_pdflip_l3_drop_forma", staticmethod(lambda self, nd, tr: False))
    monkeypatch.setattr(SF, "unbacked_drop_allowed", lambda tr, nd: True)
    t.ongoing_write_through = {}
    t._ud_clear_host_children = lambda nd: True
    t._record_remove_event = lambda nd, medium=None: None
    saves = []

    def fake_save(self, nd):
        saves.append(nd.id)
        if nd.component_data[MAMBA].host_value is not None:
            return True
        # K15's anchor-only save of a store-backed node, its write PARKED in the walk's no-wait list (pass 2) -- the node is locked until the ack
        setattr(self, UDL.NW_LAST, nd)
        nd.write_through_pending_id = nd.id
        t.evictable_device_leaves.discard(nd)                        # the write-through lock: no longer a device leaf for this or any pass
        return False
    monkeypatch.setattr(URC, "pdflip_save_anchor_before_tombstone", staticmethod(fake_save))
    return t, giant, saves


def test_first_peel_parks_the_giant_and_delivers_nothing_without_losing_the_anchor_then_the_retry_after_the_ack_delivers_it(monkeypatch, form_a_plan):
    t, giant, saves = _giant_world(monkeypatch, form_a_plan)
    request = 4000
    got1 = UL._peel(t, request)
    assert got1 == 0 and t.dropped == [], "nothing delivered, nothing dropped: the anchor is not lost"
    assert saves == [1], "pass 2 saved (parked) once; pass 1 only held"
    assert giant.component_data[MAMBA].value is not None, "the device anchor is still there while its copy is in flight"
    # the scheduler's ordinary ack poll: the copy completes, the lock goes, the node is a device leaf again with a readable copy
    giant.component_data[MAMBA].host_value = torch.tensor([9])
    giant.write_through_pending_id = None
    t.evictable_device_leaves.add(giant)
    got2 = UL._peel(t, request)                                      # the confiscation rung's retry
    assert got2 >= request and t.dropped == [1], "the retry delivers: the giant leaves WITH its anchor secured (no OutOfPages, no loss)"
    assert saves == [1], "the secured anchor needed no second save"


def test_a_backed_leaf_beside_the_giant_pays_without_touching_the_giant(monkeypatch, form_a_plan):
    t, giant, saves = _giant_world(monkeypatch, form_a_plan)
    backed = UL._Node(2, t.root_node, 5000, backuped=True, prio=5.0)
    t.evictable_device_leaves.add(backed)
    got = UL._peel(t, 4000)
    assert got >= 4000 and t.demoted == [2] and t.dropped == [] and saves == [], "pass 1 pays from the backed leaf; the giant is only held"


def test_mutant_the_old_route_would_have_dropped_the_giant_with_its_anchor_in_the_first_peel(monkeypatch, form_a_plan):
    """MUTANT: the anchor save switched off (the protected route of V0) -> claim refused -> the UD drop delivers at once, WITH the anchor lost (the hf6w loss)."""
    monkeypatch.setenv("FLLIPER_PDFLIP_L3_DROP_ANCHOR_SAVE", "0")
    t, giant, saves = _giant_world(monkeypatch, form_a_plan)
    got = UL._peel(t, 4000)
    assert got >= 4000 and t.dropped == [1] and saves == [], "delivered at once -- with an unsecured anchor dropped (what V3 prevents)"
