"""formhp-pfregress-1027: the PLE prefetch under the Form B wavefront (one chunk = TWO PLE gathers, range A then range B).

Measured (formb98 d04fcaf411, every chunk >= 8000 rows): range A ``PLE-PREFETCH chunk=N rows=65536
ready=none wait_ms~50``, range B ``rows=76800 ready=no wait_ms 169-272 hit_rows 264-448`` -- B joined the NEXT chunk's
read (262144 rows, the scheduler's chunk size) and compared its own rows with it, A of the next chunk found nothing
queued. f8e2ad38e6 (``--ple-offload-backend pinned``) paid none of it. These tests drive the gather as the wavefront
does: publish once per forward, then gather A, then gather B.
"""

import logging
import tempfile
import time
import types
import unittest
from array import array

import torch

from flliper.srt.models import qwen4_exp_ple_prefetch as pf
from flliper.srt.models import qwen4_exp_ple_table as pt
from flliper.test.ci.ci_register import register_cpu_ci
from flliper.test.test_utils import CustomTestCase

import importlib.util as _ilu
import os as _os

_H32 = _os.path.join(_os.path.dirname(__file__), "test_qwen4_exp_ple_prefetch_h32.py")
_spec = _ilu.spec_from_file_location("_h32_helpers", _H32)
h32 = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(h32)

register_cpu_ci(est_time=20, suite="base-a-test-cpu")


class _Wave:
    """A chunked request whose every chunk is served in two gathers (range A of ``a`` rows, then range B)."""

    def __init__(self, table, ids, published, width, a, *, delay_s=0.0):
        self.table, self.ids, self.published, self.width, self.a = table, ids, published, width, a
        self.req = types.SimpleNamespace(extend_range=None, full_untruncated_fill_ids=array("q", ids.tolist()))
        self.g = pf.PlePrefetchGather(
            pt.PleCheckpointPreadGather(table, min_rows=16, workers=4), table, h32._identity_hasher,
            procs=2, threads=4, delay_s=delay_s,
        )

    def step(self, c, b_actual=None):
        n = len(self.req.full_untruncated_fill_ids)
        start, end = c * self.width, min((c + 1) * self.width, n)
        self.req.extend_range = h32.Range(start, end)
        pf.publish_ple_next_chunk([self.req], self.published)
        outs = []
        for lo, hi, actual in ((start, start + self.a, None), (start + self.a, end, b_actual)):
            ids = self.ids[lo:hi] if actual is None else actual
            out = torch.empty((ids.numel(), h32.DIM), dtype=torch.bfloat16)
            self.g.gather_into(ids, out)
            outs.append((ids, out))
        return outs

    def close(self):
        self.g.close()


class TestPleWavefrontTwoRanges(CustomTestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.table = h32._table(self.tmp.name)
        g = torch.Generator().manual_seed(7)
        self.ids = torch.randint(0, 300, (1200,), generator=g)

    def tearDown(self):
        self.tmp.cleanup()

    def test_both_ranges_hit_from_chunk_one_on_and_bytes_match_serial(self):
        # the scheduler publishes 200 (its chunk size), the chunk fit runs 120-row chunks: A = 50, B = 70
        run = _Wave(self.table, self.ids, 200, 120, 50)
        try:
            with self.assertLogs(h32.LOGGER, logging.INFO) as cm:
                for c in range(6):
                    for ids, out in run.step(c):
                        self.assertTrue(h32._same(out, h32._serial(self.table, ids)), f"chunk {c}")
            lines = h32._parse(cm.records)
            self.assertEqual(len(lines), 12)
            for c in range(1, 6):
                a, b = lines[2 * c], lines[2 * c + 1]
                self.assertEqual((a["hit"], a["read"]), (50, 0), f"range A of chunk {c}: {a}")
                self.assertEqual((b["hit"], b["read"]), (70, 0), f"range B of chunk {c}: {b}")
        finally:
            run.close()

    def test_range_b_never_waits_for_the_next_chunks_read(self):
        run = _Wave(self.table, self.ids, 200, 120, 50, delay_s=0.4)
        try:
            with self.assertLogs(h32.LOGGER, logging.INFO) as cm:
                run.step(0)
                time.sleep(0.6)  # the forward of chunk 0: chunk 1's read completes behind it
                run.step(1)
            lines = h32._parse(cm.records)
            b1 = lines[3]
            self.assertEqual((b1["hit"], b1["read"]), (70, 0))
            # range B of chunk 1 is served from the rows queued for chunk 1; the read queued for chunk 2 is
            # still in flight (delay 0.4 s) and B must not join it
            self.assertLess(b1["wait_ms"], 100.0, b1)
            self.assertIsNotNone(run.g._pending)  # chunk 2's read stays queued for chunk 2's range A
        finally:
            run.close()

    def test_a_miss_in_range_b_is_read_and_the_next_chunk_still_hits(self):
        run = _Wave(self.table, self.ids, 200, 120, 50)
        try:
            with self.assertLogs(h32.LOGGER, logging.INFO) as cm:
                run.step(0)
                b_actual = self.ids[170:240].clone()
                b_actual[::9] = (b_actual[::9] + 1) % 300  # 8 rows differ from the prediction
                (_, _), (ids_b, out_b) = run.step(1, b_actual=b_actual)
                self.assertTrue(h32._same(out_b, h32._serial(self.table, ids_b)))
                for ids, out in run.step(2):
                    self.assertTrue(h32._same(out, h32._serial(self.table, ids)))
            lines = h32._parse(cm.records)
            self.assertEqual((lines[3]["hit"], lines[3]["read"]), (70 - 8, 8))
            self.assertEqual((lines[4]["hit"], lines[4]["read"]), (50, 0))
            self.assertEqual((lines[5]["hit"], lines[5]["read"]), (70, 0))
        finally:
            run.close()

    def test_a_new_forward_drops_the_previous_chunks_rest(self):
        # the next forward's range A must come from the read queued for it, never from the last chunk's rest
        run = _Wave(self.table, self.ids, 200, 120, 50)
        try:
            run.step(0)
            run.step(1)
            self.assertIsNotNone(run.g._rest)  # chunk 1's rows past B (the 200-row prediction is longer)
            run.req.extend_range = h32.Range(240, 360)
            pf.publish_ple_next_chunk([run.req], 200)
            ids = self.ids[240:290]
            out = torch.empty((50, h32.DIM), dtype=torch.bfloat16)
            run.g.gather_into(ids, out)
            self.assertTrue(h32._same(out, h32._serial(self.table, ids)))
            self.assertEqual(int(run.g._rest.ids.numel()), 150)  # this forward's prediction, past range A
        finally:
            run.close()


class TestPleWavefrontHeldRead(CustomTestCase):
    """formb101 ed66dd754: range A without a prediction ('chunk=0 rows=65536 ready=none ... next=queued:43632
    src=none') read into slot 0 and queued the next chunk into slot 1; range B (no rest) kept that read for the next forward,
    took slot 0 and grew it past its 32768-row capacity -> 'RuntimeError: PLE prefetch: slot remap with a gather in flight'."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.table = h32._table(self.tmp.name)
        g = torch.Generator().manual_seed(11)
        self.ids = torch.randint(0, 300, (200000,), generator=g)

    def tearDown(self):
        self.tmp.cleanup()

    def test_range_b_grows_a_slot_while_the_next_chunks_read_is_in_flight(self):
        # chunk 0: A = 1000 rows (slot 0, capacity 32768), next chunk queued into slot 1 and still reading (delay 0.4 s);
        # B = 40000 rows > slot 0's capacity
        run = _Wave(self.table, self.ids, 60000, 41000, 1000, delay_s=0.4)
        try:
            (ids_a, out_a), (ids_b, out_b) = run.step(0)
            self.assertTrue(h32._same(out_a, h32._serial(self.table, ids_a)))
            self.assertTrue(h32._same(out_b, h32._serial(self.table, ids_b)))
            for ids, out in run.step(1):  # the held read still serves chunk 1
                self.assertTrue(h32._same(out, h32._serial(self.table, ids)))
        finally:
            run.close()

    def test_range_b_without_a_rest_never_writes_into_the_held_reads_slot(self):
        ids = self.ids[:1200].clone()
        run = _Wave(self.table, ids, 200, 120, 50)
        try:
            run.step(0)
            with self.assertLogs(h32.LOGGER, logging.INFO) as cm:
                # chunk 1: range A differs from the prediction (no rest) -> served from slot 1, queues chunk 2 into slot 0;
                # range B (no rest) must not take slot 0
                a_actual = (ids[120:170] + 1) % 300
                n = len(run.req.full_untruncated_fill_ids)
                run.req.extend_range = h32.Range(120, 240)
                pf.publish_ple_next_chunk([run.req], 200)
                for actual in (a_actual, ids[170:240]):
                    out = torch.empty((actual.numel(), h32.DIM), dtype=torch.bfloat16)
                    run.g.gather_into(actual, out)
                    self.assertTrue(h32._same(out, h32._serial(self.table, actual)))
                for i2, out in run.step(2):
                    self.assertTrue(h32._same(out, h32._serial(self.table, i2)), "chunk 2 served from a clobbered slot")
            lines = h32._parse(cm.records)
            self.assertEqual((lines[2]["hit"], lines[2]["read"]), (50, 0))  # chunk 2 A still hits the held read
        finally:
            run.close()


if __name__ == "__main__":
    unittest.main()
