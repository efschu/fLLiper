# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1220 (k29b): a tree without the second-track insert gives a pending turn / branch plan's slot back -- the turn anchor stays armed.

Device 20.12. (candidate ce6d617135, now the operation; the Mistral Large 5 start runs ``Tree cache initialized:
source=default impl=MambaRadixCache``): 8 x ``PDFLIP D-FORK-ANCHOR PLAN ... kind=turn ... state=slot``, 0 x ``D-FORK-ANCHOR SET``, and the
pool's accounted state slots (available + evictable + held-by-running of the MAMBA-SLOT EVICT lines) fell 142 -> 134: every plan drew a
slot (``turn_anchor._draw_slot``) that only ``UnifiedRadixCache._pdflip_turn_insert`` consumes. Main 20.12.: close the leak, do not switch
the feature off. MambaRadixCache.cache_unfinished_req / cache_finished_req now hand the slot back first thing (the point the unified tree
inserts or frees it)."""

from __future__ import annotations

import os
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from flliper.srt.mem_cache import mamba_radix_cache as mrc
from flliper.srt.pdflip import turn_anchor as ta
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="stage-a-test-cpu")


class _Alloc:
    """A mamba allocator double: a free list of slot ids."""

    def __init__(self, n):
        self.free_ids = list(range(1, n + 1))

    def alloc(self, k):
        if len(self.free_ids) < k:
            return None
        got, self.free_ids = self.free_ids[:k], self.free_ids[k:]
        return torch.tensor(got)

    def free(self, slot):
        self.free_ids.extend(int(x) for x in slot.reshape(-1).tolist())

    def available_size(self):
        return len(self.free_ids)


def _pool(n=40):
    return SimpleNamespace(mamba_allocator=_Alloc(n), req_to_token=torch.zeros(4, 64, dtype=torch.int64),
                           free_mamba_cache=lambda req: None)


def _plan(pool, req, t=59057):
    """What note_step does for one turn: draw a slot, record the plan on the request."""
    batch = SimpleNamespace(req_to_token_pool=pool, reqs=[req])
    slot = ta._alloc_slot(batch)
    assert slot is not None
    with mock.patch.object(ta, "slot_state_kinds", lambda p: ()):
        ta._put_plan(batch, None, req, 0, ta.PENDING_ATTR, t, slot, t - 64, t + 99)
    return slot


def _tree(pool):
    return SimpleNamespace(req_to_token_pool=pool, disable=True, enable_mamba_extra_buffer=True,
                           token_to_kv_pool_allocator=SimpleNamespace(free=lambda idx: None))


def _req(rid):
    return SimpleNamespace(rid=rid, req_pool_idx=0, extend_range=SimpleNamespace(end=8), pop_committed_kv_cache=lambda: 8,
                           get_fill_ids=lambda: [1] * 8, mamba_last_track_seqlen=None)


class TestTheSlotComesBack(unittest.TestCase):
    def test_n_turns_leave_the_pool_whole(self):
        pool = _pool(40)
        tree = _tree(pool)
        for i in range(12):
            req = _req(f"turn-{i}")
            _plan(pool, req)
            self.assertTrue(ta.has_pending(req))
            mrc.MambaRadixCache.cache_finished_req(tree, req)             # the finished request on the plain tree
            self.assertFalse(ta.has_pending(req))
        self.assertEqual(pool.mamba_allocator.available_size(), 40)       # 12 turns, not one slot missing

    def test_the_unfinished_chunk_hands_it_back_too(self):
        pool = _pool(8)
        req = _req("chunked")
        _plan(pool, req)
        self.assertEqual(pool.mamba_allocator.available_size(), 7)
        mrc.MambaRadixCache.cache_unfinished_req(_tree(pool), req)
        self.assertEqual(pool.mamba_allocator.available_size(), 8)

    def test_a_split_only_plan_holds_nothing_to_free(self):
        pool = _pool(4)
        req = _req("split")
        setattr(req, ta.PENDING_ATTR, (59057, None, None, 58993, 59156))
        self.assertEqual(ta.release_unconsumed(req, pool, "MambaRadixCache"), 0)
        self.assertFalse(ta.has_pending(req))
        self.assertEqual(pool.mamba_allocator.available_size(), 4)

    def test_mutant_without_the_release_every_turn_keeps_its_slot(self):
        """The tree before k29b: the plan's slot is never handed back -- 12 turns, 12 slots gone (the device's 142 -> 134)."""
        pool = _pool(40)
        tree = _tree(pool)
        with mock.patch.object(mrc, "_pdflip_turn_release", lambda tree, req: None):
            for i in range(12):
                req = _req(f"turn-{i}")
                _plan(pool, req)
                mrc.MambaRadixCache.cache_finished_req(tree, req)
        self.assertEqual(pool.mamba_allocator.available_size(), 40 - 12)

    def test_the_turn_anchor_stays_armed(self):
        saved = dict(ta._MODEL)
        try:
            ta.set_model_token(3, "inst", "test")
            sa = SimpleNamespace(enable_mamba_extra_buffer=lambda: True, mamba_checkpoint_interval=None, disable_overlap_schedule=False)
            with mock.patch.dict(os.environ, {"FLLIPER_FORMHP": "1"}, clear=True):
                self.assertEqual(ta.armed(sa), 3)                            # no switch off: the plan runs, the plain tree releases it
        finally:
            ta._MODEL.clear()
            ta._MODEL.update(saved)


if __name__ == "__main__":
    unittest.main()
