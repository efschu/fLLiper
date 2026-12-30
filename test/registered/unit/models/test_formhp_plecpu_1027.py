"""formhp-plecpu-1027 PLE-CPU: the PLE decode-pread workers stop wasting CPU.

1. The 8 workers each hashed EVERY window of a round in pure Python and dropped the positions of the other workers
   (``r % P != p``). ``own_row_ids`` hashes only the tokens that own a position of this worker; the tests hold its pairs
   byte-equal to the old route (``row_ids`` + the filter) and to the model's own ``ple_verify_row_ids``.
2. PLE-WAKE hung its host function on the COMPUTE stream (the stream stood until the driver callback had written the
   8 pipe messages). The host function now rides a side stream behind an event recorded on the compute stream.
3. The read-ahead thread no longer polls its condition (1.0 s idle wake, 0.5 s in a gather's wait); every writer of the
   predicate notifies, and the gather's wait stays bounded by PLE_AHEAD_WAIT_MAX_S.
"""

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import contextlib
import importlib.util as _ilu
import random
import tempfile
import threading
import time
import types
import unittest
from unittest import mock

import torch

from flliper.srt.environ import envs
from flliper.srt.models import qwen4_exp_ple_ahead as ah
from flliper.srt.models import qwen4_exp_ple_decode_pread as dp
from flliper.srt.models import qwen4_exp_ple_prefetch as pf
from flliper.srt.models import qwen4_exp_ple_pread_worker as wk
from flliper.srt.models import qwen4_exp_ple_table as pt
from flliper.test.ci.ci_register import register_cpu_ci
from flliper.test.test_utils import CustomTestCase

_H32 = os.path.join(os.path.dirname(__file__), "test_qwen4_exp_ple_prefetch_h32.py")
_spec = _ilu.spec_from_file_location("_h32_helpers_plecpu", _H32)
h32 = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(h32)

register_cpu_ci(est_time=20, suite="base-a-test-cpu")


def _old_pairs(vals, bs, cols, mult, sizes, offsets, hpn, n, eos, p, P, cap, width=None):
    """The route before formhp-plecpu-1027, as ``AutoStage.round`` had it: every window hashed, then filtered."""
    ids = wk.row_ids([vals[i * cols : (i + 1) * cols] for i in range(bs)], mult, sizes, offsets, hpn, n, eos)
    H = (n - 1) * hpn
    if width is None:
        pos_ids = enumerate(ids)
    else:
        pos_ids = (((i * width) * H + h, ids[i * H + h]) for i in range(bs) for h in range(H))
    pairs = [(r, g) for r, g in pos_ids if not (r % P != p or r >= cap)]
    return (len(ids) if width is None else 0), pairs


class TestOwnRowIds(CustomTestCase):
    def _case(self, rng, n, hpn, bs, cols, eos_rate, hi):
        H = (n - 1) * hpn
        mult = [rng.randrange(-(1 << 63), 1 << 63) for _ in range(n)]
        sizes = [rng.randrange(5, 1 << 30) for _ in range(H)]
        offsets = [rng.randrange(0, 1 << 40) for _ in range(H)]
        eos = 7
        vals = [eos if rng.random() < eos_rate else rng.randrange(0, hi) for _ in range(bs * cols)]
        return vals, mult, sizes, offsets, eos

    def test_byte_equal_to_the_hash_everything_then_filter_route(self):
        rng = random.Random(1027)
        cases = 0
        for n, hpn in ((3, 8), (3, 3), (2, 5), (4, 2), (3, 1)):
            for bs, cols in ((1, n), (3, n), (4, n + 3), (7, n + 1), (64, n + 3), (2, n + 20)):
                vals, mult, sizes, offsets, eos = self._case(rng, n, hpn, bs, cols, 0.15, 200000)
                for P in (1, 2, 3, 8):
                    for cap in (1 << 30, 4096, 37, 1):
                        for p in range(P):
                            old = _old_pairs(vals, bs, cols, mult, sizes, offsets, hpn, n, eos, p, P, cap)
                            new = wk.own_row_ids(vals, bs, cols, mult, sizes, offsets, hpn, n, eos, p, P, cap)
                            self.assertEqual(new, old, (n, hpn, bs, cols, P, cap, p))
                            cases += 1
                            for width in (1, 4, cols):
                                oldb = _old_pairs(vals, bs, cols, mult, sizes, offsets, hpn, n, eos, p, P, cap, width)
                                newb = wk.own_row_ids(vals, bs, cols, mult, sizes, offsets, hpn, n, eos, p, P, cap,
                                                      width=width)
                                self.assertEqual(newb, oldb, ("bonus", n, hpn, bs, cols, P, cap, p, width))
                                cases += 1
        self.assertGreater(cases, 1000)

    def test_the_union_of_the_workers_is_the_models_ids(self):
        """All P workers together = ``ple_verify_row_ids`` (the model's host mirror), position for position."""
        rng = random.Random(5)
        n, hpn, bs, cols, P = 3, 8, 6, 6, 8
        vals, mult, sizes, offsets, eos = self._case(rng, n, hpn, bs, cols, 0.2, 5000)
        py = dp.PleHashParamsPy(tuple(mult), tuple(sizes), tuple(offsets), hpn, n, eos)
        want = dp.ple_verify_row_ids([vals[i * cols : (i + 1) * cols] for i in range(bs)], py)
        got = {}
        total = 0
        for p in range(P):
            total, pairs = wk.own_row_ids(vals, bs, cols, mult, sizes, offsets, hpn, n, eos, p, P, 1 << 30)
            for r, g in pairs:
                self.assertEqual(r % P, p)
                self.assertNotIn(r, got)
                got[r] = g
        self.assertEqual(total, len(want))
        self.assertEqual([got[r] for r in range(len(want))], want)

    def test_only_own_tokens_are_hashed(self):
        """The saving: with 8 workers a worker hashes about an eighth of the round's tokens (heads 16 per token)."""
        rng = random.Random(9)
        n, hpn, bs, cols, P = 3, 8, 64, 6, 8
        vals, mult, sizes, offsets, eos = self._case(rng, n, hpn, bs, cols, 0.1, 5000)
        calls = []
        real = wk._token_mixes
        with mock.patch.object(wk, "_token_mixes", side_effect=lambda *a: (calls.append(1), real(*a))[1]):
            wk.own_row_ids(vals, bs, cols, mult, sizes, offsets, hpn, n, eos, 3, P, 1 << 30)
        tokens = bs * (cols - n + 1)
        self.assertEqual(len(calls), tokens)  # H = 16 heads per token, P = 8: every token owns 2 positions of a worker
        # H = 4 heads per token (hpn 2): half of the tokens own none of worker 5's positions
        calls.clear()
        vals, mult, sizes, offsets, eos = self._case(rng, n, 2, bs, cols, 0.1, 5000)
        with mock.patch.object(wk, "_token_mixes", side_effect=lambda *a: (calls.append(1), real(*a))[1]):
            wk.own_row_ids(vals, bs, cols, mult, sizes, offsets, 2, n, eos, 5, P, 1 << 30)
        self.assertEqual(len(calls), tokens // 2)


class _FakeCuda:
    """Records the stream calls PLE-WAKE's side stream makes (torch.cuda swapped for it)."""

    def __init__(self):
        self.log = []
        outer = self

        class Stream:
            def __init__(self, device=None):
                self.cuda_stream = 0x5100
                outer.log.append(("side", device))

            def wait_event(self, ev):
                outer.log.append(("wait", ev.id))

        class Event:
            def __init__(self):
                self.id = len(outer.log)

            def record(self, stream):
                outer.log.append(("record", stream.handle))

        class ExternalStream:
            def __init__(self, handle, device=None):
                self.handle = handle
                outer.log.append(("ext", handle))

        self.Stream, self.Event, self.ExternalStream = Stream, Event, ExternalStream

    def patch(self):
        stack = contextlib.ExitStack()
        c = torch.cuda
        stack.enter_context(mock.patch.object(c, "is_available", lambda: True))
        stack.enter_context(mock.patch.object(c, "current_device", lambda: 0))
        stack.enter_context(mock.patch.object(c, "device", lambda i: contextlib.nullcontext()))
        stack.enter_context(mock.patch.object(c, "Stream", self.Stream))
        stack.enter_context(mock.patch.object(c, "Event", self.Event))
        stack.enter_context(mock.patch.object(c, "ExternalStream", self.ExternalStream))
        return stack


class TestWakeSideStream(CustomTestCase):
    class _Lib:
        def __init__(self, rc=0):
            self.rc, self.calls = rc, []

        def ple_dr_post_note(self, stream, fds, nfds, msg, n):
            self.calls.append(stream.value)
            return self.rc

    def _procs(self):
        p = pf.PlePreadProcs.__new__(pf.PlePreadProcs)
        p._procs = [types.SimpleNamespace(stdin=types.SimpleNamespace(fileno=lambda i=i: 40 + i)) for i in range(2)]
        return p

    def setUp(self):
        self._old_side = dict(pf._WAKE_SIDE)
        pf._WAKE_SIDE.clear()
        self._old_lib = list(pf._NOTE_LIB)

    def tearDown(self):
        pf._WAKE_SIDE.clear()
        pf._WAKE_SIDE.update(self._old_side)
        pf._NOTE_LIB[:] = self._old_lib

    def test_the_note_rides_a_side_stream_behind_an_event_of_the_compute_stream(self):
        lib = self._Lib()
        pf._NOTE_LIB[:] = [lib]
        fake = _FakeCuda()
        with fake.patch():
            p = self._procs()
            self.assertTrue(p.ping_on_stream(0xABC, 0, 1, 5, 2, 4, 3, torch.device("cuda", 0)))
            self.assertTrue(p.ping_on_stream(0xABC, 0, 0, 6, 2, 4, 3, torch.device("cuda", 0)))
        self.assertEqual(lib.calls, [0x5100, 0x5100])  # never the compute stream's handle
        kinds = [k for k, _ in fake.log]
        # the side stream, the compute stream's wrapper and the event are made ONCE per process; each round records the
        # event on the compute stream and makes the side stream wait for it, in that order
        self.assertEqual(kinds, ["side", "ext", "record", "wait", "record", "wait"])
        self.assertEqual(fake.log[1], ("ext", 0xABC))
        self.assertEqual(fake.log[2], ("record", 0xABC))

    def test_switch_off_or_no_cuda_keeps_the_compute_stream(self):
        lib = self._Lib()
        pf._NOTE_LIB[:] = [lib]
        p = self._procs()
        self.assertTrue(p.ping_on_stream(0xABC, 0, 1, 5, 2, 4, 3))  # CPU torch: no side stream possible
        fake = _FakeCuda()
        with fake.patch(), envs.FLLIPER_QWEN4_PLE_WAKE_SIDE_STREAM.override(False):
            self.assertTrue(p.ping_on_stream(0xABC, 0, 1, 6, 2, 4, 3, torch.device("cuda", 0)))
        self.assertEqual(lib.calls, [0xABC, 0xABC])
        self.assertEqual(fake.log, [])

    def test_a_failing_side_stream_falls_back_to_the_compute_stream_named_once(self):
        lib = self._Lib()
        pf._NOTE_LIB[:] = [lib]
        fake = _FakeCuda()

        def boom(*a, **k):
            raise RuntimeError("no stream")

        pf._WAKE_SIDE_WARNED[0] = False
        with fake.patch(), mock.patch.object(torch.cuda, "Stream", boom), self.assertLogs(pf.logger, "WARNING") as cm:
            p = self._procs()
            self.assertTrue(p.ping_on_stream(0xABC, 0, 1, 5, 2, 4, 3, torch.device("cuda", 0)))
            self.assertTrue(p.ping_on_stream(0xABC, 0, 1, 6, 2, 4, 3, torch.device("cuda", 0)))
        self.assertEqual(lib.calls, [0xABC, 0xABC])
        self.assertEqual(len(cm.records), 1)

    def test_the_switch_is_on_by_default(self):
        self.assertTrue(envs.FLLIPER_QWEN4_PLE_WAKE_SIDE_STREAM.get())

    def test_the_stager_hands_its_device_to_the_note(self):
        import inspect

        src = inspect.getsource(dp.PleDecodeStager.post)
        self.assertIn("ping_on_stream(stream, 0, part, int(seq), bs, cols, int(width), ctx.device)", src)


class TestAheadNoPoll(CustomTestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.table = h32._table(self.tmp.name)
        self.g = ah.PleAheadGather(pt.PleCheckpointPreadGather(self.table, min_rows=16, workers=4), self.table,
                                   h32._identity_hasher, procs=2, threads=2)

    def tearDown(self):
        self.g.close()
        self.tmp.cleanup()

    def _spy(self):
        cv = self.g._cv
        waits = []
        real = type(cv).wait

        def wait(timeout=None):
            waits.append((threading.current_thread().name, timeout))
            return real(cv, timeout)

        cv.wait = wait
        return waits

    def test_the_idle_thread_waits_without_a_timeout_and_a_post_and_a_stop_wake_it(self):
        waits = self._spy()
        self.g.prewarm(vocab_start=0, vocab_end=None)  # starts the thread
        t = self.g._thread
        deadline = time.monotonic() + 5
        while not any(n == "ple-ahead" for n, _ in waits) and time.monotonic() < deadline:
            time.sleep(0.01)
        mine = [to for n, to in waits if n == "ple-ahead"]
        self.assertTrue(mine and all(to is None for to in mine), waits)
        n0 = len(waits)
        time.sleep(1.3)  # the old 1.0 s poll would have woken it
        self.assertEqual(len(waits), n0)
        self.g._disable()  # stop + notify_all must end the thread
        self.assertFalse(t.is_alive())

    def test_a_post_wakes_the_idle_thread(self):
        self.g.prewarm(vocab_start=0, vocab_end=None)
        g = self.g
        g._rows_per_token()
        time.sleep(0.2)  # the thread sits in its untimed wait
        ids = torch.arange(300) % 256
        g._cap_tokens = 120
        g._ensure_ring()
        with g._cv:
            g._retire(None)
        v = g._post("cur", "r1", 0, 100, ids[:100], 0, 0)
        self.assertEqual(v, "posted")
        sp = g._spans[0]
        deadline = time.monotonic() + 10
        while sp.done < sp.rows and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertEqual(sp.done, sp.rows)  # read without any timer to rescue a missed wake-up

    def test_a_gather_waiting_on_a_span_wakes_when_the_span_is_retired(self):
        g = self.g
        waits = self._spy()
        sp = ah._Span("r1", 0, 100, torch.zeros(100, dtype=torch.int64), 0, "next", 1, 0, 0)
        sp.rows = 100
        with g._cv:
            g._spans.append(sp)
        out = {}

        def waiter():
            t = time.monotonic()
            out["r"] = g._wait_rows(sp, 50)
            out["t"] = time.monotonic() - t

        th = threading.Thread(target=waiter, name="waiter")
        th.start()
        deadline = time.monotonic() + 5
        while not any(n == "waiter" for n, _ in waits) and time.monotonic() < deadline:
            time.sleep(0.005)
        time.sleep(0.1)
        with g._cv:
            g._retire((("r1", 100, 200),))  # the forward moved past the span: it dies
        th.join(5)
        self.assertFalse(th.is_alive())
        _w, ready, instant = out["r"]
        self.assertFalse(ready)
        self.assertLess(out["t"], 0.4)  # the old 0.5 s poll is gone; the retire's notify woke it
        first = [to for n, to in waits if n == "waiter"][0]
        self.assertIsNotNone(first)
        self.assertGreater(first, 19.0)  # bounded by the remaining PLE_AHEAD_WAIT_MAX_S, not by a poll tick

    def test_a_stuck_read_is_still_dropped_after_the_bound(self):
        g = self.g
        sp = ah._Span("r1", 0, 100, torch.zeros(100, dtype=torch.int64), 0, "next", 1, 0, 0)
        sp.rows = 100
        with g._cv:
            g._spans.append(sp)
        with mock.patch.object(ah, "PLE_AHEAD_WAIT_MAX_S", 0.3), self.assertLogs(ah.logger, "ERROR"):
            t = time.monotonic()
            _w, ready, _i = g._wait_rows(sp, 50)
        self.assertFalse(ready)
        self.assertTrue(sp.dead)
        self.assertLess(time.monotonic() - t, 1.5)


if __name__ == "__main__":
    unittest.main()
