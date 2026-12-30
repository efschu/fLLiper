"""L3SPILL (formb149 2927c84cc, 28.10.): a waiting request's landed L3 read is neither spilled first nor lost unnoticed.

Metal (D TP0, boot ..._2927c84ccc_1028_143312.D.log), rid a62ded91:
  ``PDFLIP-LOAD-DEVICE tokens=195584`` -> ``prefix=214528``; the admission popped the read (pin gone),
           the adder refused it 19x (``gate=lifetime``)
  ``W3-HOST-LEAF SPILL released_pages=3056 leaves=1`` (another waiting request's read wanted room)
  ``prefix=18944``; 0 ``L2-LOST REREAD`` lines in the whole boot (D runs ``schedule_policy='fcfs'``:
           ``num_matched_prefix_tokens`` is never written there) -> 181056 tokens recomputed.
Red on f5ac20a35 (reach_of reads the dead field; the spill takes the landed leaf first), green after.
"""

import importlib.util
import inspect
import os
import types
import unittest
from pathlib import Path
from unittest import mock

import torch

from flliper.srt.pdflip import host_only_spill as HOS
from flliper.srt.pdflip import l2_lost_reread as l2l
from flliper.srt.pdflip import landed_hold as LH

_S109 = Path(__file__).resolve().parents[1] / "mem_cache" / "test_s109_backup_wall_aux_leaves_1020.py"
_spec = importlib.util.spec_from_file_location("_s109_fixture_l3spill", _S109)
FX = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(FX)

RID_A = "a62ded91cf9a4c39984d5b200a34de25"
RID_B = "201ddd15046146569195d2fd3cce92bf"


def _fcfs_req(reach, rid=RID_A):
    """A D request under FCFS: ``num_matched_prefix_tokens`` stays at its init 0 (schedule_batch), the match
    writes ``prefix_indices`` + ``host_hit_length`` (Req.init_next_round_input)."""
    return types.SimpleNamespace(rid=rid, num_matched_prefix_tokens=0, prefetch_deferred=None,
                                 prefix_indices=torch.arange(reach, dtype=torch.int64), host_hit_length=0)


def _sched(queue):
    calls = []
    tree = types.SimpleNamespace(ongoing_prefetch={}, _attn_reduce_world=lambda: 1)

    def _prefetch(req):
        calls.append(req.rid)
        tree.ongoing_prefetch[req.rid] = object()
        return "issued"

    s = types.SimpleNamespace(
        enable_hicache_storage=True, waiting_queue=queue, chunked_req=None, tree_cache=tree,
        ps=types.SimpleNamespace(pp_size=1), _prefetch_kvcache=_prefetch,
        _apply_prefetch_deferral=lambda req, verdict, site: None)
    return s, tree, calls


class _Env(unittest.TestCase):
    def setUp(self):
        p = mock.patch.dict(os.environ, {l2l.ENV: "1", l2l.MIN_TOKENS_ENV: "2048", l2l.MAX_ENV: "4",
                                         LH.ENV: "180"})
        p.start()
        self.addCleanup(p.stop)
        r = mock.patch.object(FX.R12, "role", return_value=None)
        r.start()
        self.addCleanup(r.stop)


class TestReachUnderFcfs(_Env):
    def test_reach_reads_the_fields_every_match_writes(self):
        r = _fcfs_req(214528)
        self.assertEqual(l2l.reach_of(r), 214528)
        r.host_hit_length = 4096
        self.assertEqual(l2l.reach_of(r), 214528 + 4096)

    def test_metal_a62ded91_loss_is_seen_and_reread(self):
        r = _fcfs_req(214528)
        s, tree, calls = _sched([r])
        self.assertEqual(l2l.scan(s), frozenset())              # Whole prefix reachable
        r.prefix_indices = torch.arange(18944, dtype=torch.int64)  # Spill -> match
        self.assertEqual(l2l.observe(r), 214528 - 18944)          # the loss: 195584 tokens
        self.assertEqual(l2l.scan(s), frozenset({RID_A}))       # read back from L3 before the admission
        self.assertEqual(calls, [RID_A])

    def test_a_request_without_match_fields_keeps_the_old_field(self):
        r = types.SimpleNamespace(rid=RID_A, num_matched_prefix_tokens=173824)
        self.assertEqual(l2l.reach_of(r), 173824)


def _two_waiting():
    """Two host-only leaves: A = the chain request A's read landed (lower node id: the old order's first victim),
    B = an older cold chain. The second request's read wants room for 8 pages."""
    t = FX._Tree(FX._MambaPool())
    a = FX._Node(t.root_node, 8, start=100)
    b = FX._Node(t.root_node, 8, start=200)
    return t, a, b


class TestLandedHoldOrder(_Env):
    def test_the_landed_leaf_of_a_waiting_request_is_not_the_first_victim(self):
        t, a, b = _two_waiting()
        LH.note_landed(t, RID_A, [a])
        res = HOS.spill_host_only(t, FX._KvPool(), 8, FX.P, set())
        self.assertEqual(t.evicted_order, [b.id])                # the read of request B took the cold leaf
        self.assertEqual(res["held_candidates"], 1)
        self.assertEqual(res["held_taken"], 0)

    def test_without_the_hold_the_old_order_took_it_first(self):
        t, a, b = _two_waiting()
        HOS.spill_host_only(t, FX._KvPool(), 8, FX.P, set())
        self.assertEqual(t.evicted_order, [a.id])                # the metal shape

    def test_no_hang_a_held_leaf_still_falls_when_nothing_else_frees(self):
        t, a, b = _two_waiting()
        LH.note_landed(t, RID_A, [a])
        res = HOS.spill_host_only(t, FX._KvPool(), 16, FX.P, set())
        self.assertEqual(t.evicted_order, [b.id, a.id])
        self.assertEqual(res["released"], 16)
        self.assertEqual(res["held_taken"], 1)

    def test_the_hold_ends_at_the_deadline(self):
        t, a, b = _two_waiting()
        LH.note_landed(t, RID_A, [a], now=0.0)
        self.assertEqual(LH.held_ids(t, now=179.0), frozenset({id(a)}))
        self.assertEqual(LH.held_ids(t, now=181.0), frozenset())
        with mock.patch.object(LH.time, "monotonic", return_value=1000.0):
            HOS.spill_host_only(t, FX._KvPool(), 8, FX.P, set())
        self.assertEqual(t.evicted_order, [a.id])

    def test_the_hold_ends_at_the_seat_and_at_the_abort(self):
        t, a, b = _two_waiting()
        LH.note_landed(t, RID_A, [a])
        LH.release(t, RID_A)
        self.assertEqual(LH.held_ids(t), frozenset())

    def test_zero_switches_the_hold_off(self):
        t, a, b = _two_waiting()
        with mock.patch.dict(os.environ, {LH.ENV: "0"}):
            self.assertEqual(LH.note_landed(t, RID_A, [a]), 0)
            HOS.spill_host_only(t, FX._KvPool(), 8, FX.P, set())
        self.assertEqual(t.evicted_order, [a.id])

    def test_default_is_on(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop(LH.ENV, None)
            self.assertEqual(LH.hold_s(), LH.DEFAULT_S)
            self.assertGreater(LH.DEFAULT_S, 83.6)               # the longest lifetime-gate wait on formb149


class TestWiring(_Env):
    def test_pop_notes_the_pinned_span_before_releasing_it(self):
        from flliper.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

        n1, n2 = object(), object()
        released = []
        fake = types.SimpleNamespace(
            _prefetch_span_pins={RID_A: [(n1, None), (n2, None)]},
            _unpin_prefetched_span=lambda rid: released.append(rid),
            prefetch_loaded_tokens_by_reqid={RID_A: 195584})
        got = UnifiedRadixCache.pop_prefetch_loaded_tokens(fake, RID_A)
        self.assertEqual(got, 195584)
        self.assertEqual(released, [RID_A])
        self.assertEqual(LH.held_ids(fake), frozenset({id(n1), id(n2)}))

    def test_seat_and_abort_release_the_hold(self):
        from flliper.srt.managers import scheduler as S
        from flliper.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

        src = inspect.getsource(S.Scheduler)
        i = src.index("self.waiting_queue = [x for x in self.waiting_queue if x not in can_run_set]")
        self.assertIn("_pdflip_landed_hold.release(self.tree_cache", src[i:i + 600])
        self.assertIn("_landed_hold.release(self, rid)", inspect.getsource(UnifiedRadixCache.release_aborted_request))


if __name__ == "__main__":
    unittest.main()
