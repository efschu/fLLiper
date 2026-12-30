"""formhp-srest-1028: the scheduler round between two forwards (s_rest) made cheaper -- Stufe 1.

* CopyDoneRing: an event is handed out again only after its synchronize() returned (the overlap pipeline's last waiter);
  a slot whose event is still held unsynchronized gets a FRESH event (never re-recorded under its waiter).
* copy_done_ring(sched): switch off / not torch.cuda -> None (= ``device_module.Event()`` per round, the old path).
* probe_997d_on: the #997d probe only under pipeline parallelism; switch off = always (old); no args = old, uncached.
* pp_ring_note: no #997d line when the probe is off on a real scheduler (seen=0 would read "the append never ran").
* round_tick: the bound path makes the same calls in the same order as the per-round-import path; switch off = old path.
"""

import collections
import os
import types
import unittest
from unittest import mock

import torch

from flliper.srt.managers import srest_fastpath as S


class FakeEvent:
    """Records the stream-order position of its last record; synchronize returns the position it waited for."""

    clock = [0]

    def __init__(self):
        self.recorded_at = None
        self.records = 0

    def record(self, stream=None):
        FakeEvent.clock[0] += 1
        self.recorded_at = FakeEvent.clock[0]
        self.records += 1

    def synchronize(self):
        return self.recorded_at


class TestCopyDoneRing(unittest.TestCase):
    def test_reuse_only_after_synchronize(self):
        ring = S.CopyDoneRing(FakeEvent, depth=2)
        a = ring.acquire()
        b = ring.acquire()
        self.assertIsNot(a, b)
        a.record()
        a.synchronize()
        # slot 0 is free again -> the same object, re-recorded
        self.assertIs(ring.acquire(), a)
        self.assertEqual((ring.reused, ring.created, ring.fresh_unconsumed), (1, 2, 0))

    def test_unsynchronized_slot_gets_fresh_event(self):
        ring = S.CopyDoneRing(FakeEvent, depth=2)
        a = ring.acquire()
        ring.acquire()
        a.record()  # recorded, never synchronized (a dropped result pair)
        c = ring.acquire()
        self.assertIsNot(c, a)
        self.assertEqual(ring.fresh_unconsumed, 1)
        # the held event is untouched: its waiter still waits exactly for its own record
        self.assertEqual(a.records, 1)

    def test_overlap_pipeline_never_rerecords_under_a_waiter(self):
        """event_loop_overlap: run_batch(N) acquires+records, then result N-1 is popped and synchronized; a deeper
        holder (lag 3 rounds) too. Every waiter must see exactly ITS record, never a later one."""
        for lag in (1, 2, 3, 6):
            ring = S.CopyDoneRing(FakeEvent, depth=S.COPY_DONE_RING_DEPTH)
            q = collections.deque()
            for n in range(40):
                ev = ring.acquire()
                ev.record()
                q.append((n, ev, ev.recorded_at))
                while len(q) > lag:
                    _, e, mine = q.popleft()
                    self.assertEqual(e.synchronize(), mine, f"lag={lag}: waiter saw a later record")
            if lag + 1 <= ring.depth:
                self.assertEqual(ring.fresh_unconsumed, 0, f"lag={lag}")
                self.assertEqual(ring.created, ring.depth)

    def test_synchronize_marks_free_after_the_wait(self):
        order = []

        class Ev(FakeEvent):
            def synchronize(self):
                order.append(("wait", getattr(self, "_srest_free", None)))
                return super().synchronize()

        cls = S.ring_event_class(Ev)
        e = cls()
        e._srest_free = False
        e.synchronize()
        self.assertEqual(order, [("wait", False)])
        self.assertTrue(e._srest_free)

    def test_ring_class_of_torch_event_is_a_torch_event(self):
        cls = S.ring_event_class(torch.cuda.Event)
        e = cls()  # lazy: no CUDA call before record
        self.assertIsInstance(e, torch.cuda.Event)
        self.assertFalse(e._srest_free)


class TestCopyDoneRingResolve(unittest.TestCase):
    def _sched(self, dm):
        return types.SimpleNamespace(device_module=dm)

    def test_switch_off_is_old_path(self):
        with mock.patch.dict(os.environ, {"FLLIPER_SREST_COPY_DONE_RING": "0"}):
            s = self._sched(torch.cuda)
            self.assertIsNone(S.copy_done_ring(s))
            self.assertIsNone(S.copy_done_ring(s))  # resolved once

    def test_non_cuda_module_is_old_path(self):
        with mock.patch.dict(os.environ, {"FLLIPER_SREST_COPY_DONE_RING": "1"}):
            self.assertIsNone(S.copy_done_ring(self._sched(types.SimpleNamespace(Event=FakeEvent))))

    def test_default_on_for_cuda(self):
        os.environ.pop("FLLIPER_SREST_COPY_DONE_RING", None)
        s = self._sched(torch.cuda)
        ring = S.copy_done_ring(s)
        self.assertIsInstance(ring, S.CopyDoneRing)
        self.assertIs(S.copy_done_ring(s), ring)
        self.assertIsInstance(ring.acquire(), torch.cuda.Event)


class TestProbe997d(unittest.TestCase):
    def setUp(self):
        S._reset_for_tests()

    tearDown = setUp

    def test_pp1_off_pp2_on(self):
        os.environ.pop("FLLIPER_SREST_997D_PP_ONLY", None)
        self.assertFalse(S.probe_997d_on(types.SimpleNamespace(pp_size=1)))
        S._reset_for_tests()
        self.assertTrue(S.probe_997d_on(types.SimpleNamespace(pp_size=2)))

    def test_switch_off_always_on(self):
        with mock.patch.dict(os.environ, {"FLLIPER_SREST_997D_PP_ONLY": "0"}):
            self.assertTrue(S.probe_997d_on(types.SimpleNamespace(pp_size=1)))

    def test_no_args_old_and_uncached(self):
        self.assertTrue(S.probe_997d_on(None))
        self.assertFalse(S.probe_997d_on(types.SimpleNamespace(pp_size=1)))

    def test_pp_ring_note_997d_line_only_with_probe(self):
        from flliper.srt.managers import scheduler_pp_mixin as M

        def lines(sa):
            h = types.SimpleNamespace(ps=types.SimpleNamespace(pp_rank=0))
            if sa is not None:
                h.server_args = sa
            out = []
            with mock.patch.dict(os.environ, {"FLLIPER_947_RING_EVERY": "1"}), \
                 mock.patch.object(M.logger, "warning", side_effect=lambda *a: out.append(a[0] % a[1:])):
                M.pp_ring_note(h, "admit", False)
            return [l for l in out if l.startswith("#997d")]

        os.environ.pop("FLLIPER_SREST_997D_PP_ONLY", None)
        self.assertEqual(lines(types.SimpleNamespace(pp_size=1)), [])
        S._reset_for_tests()
        self.assertEqual(len(lines(types.SimpleNamespace(pp_size=3))), 1)
        S._reset_for_tests()
        self.assertEqual(len(lines(None)), 1)  # stand-in holder: the old line
        S._reset_for_tests()
        with mock.patch.dict(os.environ, {"FLLIPER_SREST_997D_PP_ONLY": "0"}):
            self.assertEqual(len(lines(types.SimpleNamespace(pp_size=1))), 1)


class TestRoundTickBind(unittest.TestCase):
    def _run(self, env_val):
        from flliper.srt import formhp_hostmem as _fhm
        from flliper.srt import formhp_kv_elastic as _fke
        from flliper.srt import formhp_pin_cache as _fpc
        from flliper.srt import formhp_scheduler_hooks as H
        from flliper.srt.layers.moe import formhp_swap_cascade as _fsc
        from flliper.srt.layers.moe import formhp_zc as _fzc

        calls = []

        H._TICK_MODS = None
        H._TICK_BIND.clear()
        sched = types.SimpleNamespace(tp_rank=0, _formhp_chunk_fit=None)
        with mock.patch.dict(os.environ, {"FLLIPER_SREST_ROUND_TICK_BIND": env_val}), \
             mock.patch.object(_fke, "scheduler_tick", side_effect=lambda s: calls.append(("kv", s is sched))), \
             mock.patch.object(_fke, "installed", side_effect=lambda: calls.append(("installed",))), \
             mock.patch.object(_fpc, "scheduler_tick", side_effect=lambda: calls.append(("pin",))), \
             mock.patch.object(_fhm, "scheduler_tick", side_effect=lambda r: calls.append(("hostmem", r))), \
             mock.patch.object(_fzc, "scheduler_tick", side_effect=lambda s: calls.append(("zc", s is sched))), \
             mock.patch.object(_fsc, "scheduler_idle_tick", side_effect=lambda s: calls.append(("swap", s is sched))), \
             mock.patch.object(H, "live_decode", side_effect=lambda s: 7):
            for _ in range(3):
                H.round_tick(sched)
        bound = H._TICK_MODS is not None
        H._TICK_MODS = None
        H._TICK_BIND.clear()
        return calls, bound

    def test_bound_equals_per_round_imports(self):
        on, bound_on = self._run("1")
        off, bound_off = self._run("0")
        self.assertTrue(bound_on)
        self.assertFalse(bound_off)
        self.assertEqual(on, off)
        # formhp-leasecut-1109: the lease-less round_tick -- no ("lease", live) entry between installed and swap (M0 b8d8db10d form)
        self.assertEqual(on[:6], [("kv", True), ("pin",), ("hostmem", "TP0"), ("zc", True), ("installed",), ("swap", True)])


if __name__ == "__main__":
    unittest.main()
