"""formhp-pleahead-1027 PLE-AHEAD: the PLE rows of a Form B prefill chunk are read on a background thread before its
gathers (this forward's chunk from its publish, the next chunks, the intake's first chunk), and FORMHP-PLE-WAIT names
what a gather still waited.

Measured (formb101 ed66dd754, --ple-offload-backend checkpoint, group D = no H43 admission): a first chunk's range A
``rows=65536 ready=none wait_ms=480-540``, its range B ``rows=63488 ready=none 522 ms``; H32 queued the next chunk at the
static 16384 tokens (262144 rows) for 8.5-12.6k-token chunks. The tests drive the gather as the wavefront does: publish
once per forward (effective width + static cap), then range A, then range B; a worker delay stands in for a cold read.
"""

import importlib.util as _ilu
import logging
import os as _os
import re
import tempfile
import time
import types
import unittest
from array import array

import torch

from flliper.srt.environ import envs
from flliper.srt.models import qwen4_exp_ple_admit as adm
from flliper.srt.models import qwen4_exp_ple_ahead as ah
from flliper.srt.models import qwen4_exp_ple_prefetch as pf
from flliper.srt.models import qwen4_exp_ple_table as pt
from flliper.test.ci.ci_register import register_cpu_ci
from flliper.test.test_utils import CustomTestCase

_H32 = _os.path.join(_os.path.dirname(__file__), "test_qwen4_exp_ple_prefetch_h32.py")
_spec = _ilu.spec_from_file_location("_h32_helpers_ahead", _H32)
h32 = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(h32)

register_cpu_ci(est_time=40, suite="base-a-test-cpu")

LOGGERS = "flliper.srt.models"
_WAIT = re.compile(r"FORMHP-PLE-WAIT chunk=(\d+) part=(\d+) rows=(\d+) wait_ms=([\d.]+) span_wait_ms=([\d.]+) "
                   r"spot_ms=([\d.]+) lock_ms=([\d.]+) hit_rows=(\d+) spot_rows=(\d+) uncovered_rows=(\d+) src=(\S+) "
                   r"ready=(\w+) lead_ms=(-?[\d.]+) chunk_wait_ms=([\d.]+)")


def _waits(records):
    out = []
    for r in records:
        m = _WAIT.search(r.getMessage())
        if m:
            out.append(dict(chunk=int(m[1]), part=int(m[2]), rows=int(m[3]), wait_ms=float(m[4]),
                            span_wait_ms=float(m[5]), hit=int(m[8]), spot=int(m[9]), uncovered=int(m[10]),
                            src=m[11], ready=m[12], lead_ms=float(m[13]), chunk_wait_ms=float(m[14])))
    return out


def _gather(table, delay_s=0.0):
    return ah.PleAheadGather(
        pt.PleCheckpointPreadGather(table, min_rows=16, workers=4), table, h32._identity_hasher,
        procs=2, threads=4, delay_s=delay_s,
    )


class _Wave:
    """A chunked request served like Form B: publish (effective width, static cap), then range A, then range B."""

    def __init__(self, g, ids, width, a, cap=200, rid="r1"):
        self.g, self.ids, self.width, self.a, self.cap = g, ids, width, a, cap
        self.req = types.SimpleNamespace(rid=rid, extend_range=None,
                                         full_untruncated_fill_ids=array("q", ids.tolist()))

    def publish(self, c):
        n = len(self.req.full_untruncated_fill_ids)
        start, end = c * self.width, min((c + 1) * self.width, n)
        self.req.extend_range = h32.Range(start, end)
        return pf.publish_ple_next_chunk([self.req], self.width, cap=self.cap), start, end

    def gathers(self, start, end, b_actual=None):
        outs = []
        for lo, hi, actual in ((start, start + self.a, None), (start + self.a, end, b_actual)):
            ids = self.ids[lo:hi] if actual is None else actual
            out = torch.empty((ids.numel(), h32.DIM), dtype=torch.bfloat16)
            self.g.gather_into(ids, out)
            outs.append((ids, out))
        return outs

    def step(self, c, b_actual=None):
        _h, start, end = self.publish(c)
        return self.gathers(start, end, b_actual)


class _Base(CustomTestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.table = h32._table(self.tmp.name)
        g = torch.Generator().manual_seed(11)
        self.ids = torch.randint(0, 300, (1500,), generator=g)  # 256 table rows: some ids are zero rows
        self.gs = []
        # production: a 'cur' read from 128 tokens (2048 rows at 16 rows per token = the pread range); the tests run
        # one row per token and 120-token chunks
        self._min_tokens = pf.PLE_AHEAD_MIN_TOKENS
        pf.PLE_AHEAD_MIN_TOKENS = 16

    def tearDown(self):
        pf.PLE_AHEAD_MIN_TOKENS = self._min_tokens
        for g in self.gs:
            g.close()
        self.tmp.cleanup()
        self.assertFalse(any(isinstance(s, ah.PleAheadGather) for s in pf._AHEAD_SINKS))
        self.assertFalse(any(isinstance(s, ah.PleAheadGather) for s in adm._SINKS))

    def make(self, delay_s=0.0):
        g = _gather(self.table, delay_s)
        self.gs.append(g)
        return g


class TestPublishAhead(_Base):
    def test_effective_width_layout_and_ahead_reads(self):
        g = self.make()
        seen = []
        g.on_publish = seen.append  # the hint as the sink receives it
        run = _Wave(g, self.ids, 120, 50, cap=200)
        h, start, end = run.publish(1)
        self.assertIs(seen[0], h)
        self.assertEqual((h.chunk_size, h.cap, h.rid), (120, 200, "r1"))
        # H32's next chunk at the EFFECTIVE width (formb98: the static 16384 doubled the read)
        self.assertEqual(int(h.next_tokens.numel()), pf.PLE_PREFETCH_LEAD_TOKENS + 120)
        self.assertEqual(h.layout, (("r1", 120, 240),))
        kinds = [(k, s, e, p) for k, _r, s, e, _t, _l, p in h.ahead]
        self.assertEqual(kinds, [("cur", 120, 240, 0), ("next", 240, 360, 1), ("next", 360, 480, 2)])
        for _k, _r, s, e, tok, lead, _p in h.ahead:
            self.assertTrue(torch.equal(tok[lead:], self.ids[s:e]))
            self.assertTrue(torch.equal(tok[:lead], self.ids[s - lead : s]))

    def test_no_ahead_sink_keeps_the_h32_hint(self):
        pf.register_ple_prefetch_consumer()
        try:
            req = types.SimpleNamespace(rid="x", extend_range=h32.Range(0, 120),
                                        full_untruncated_fill_ids=array("q", self.ids.tolist()))
            h = pf.publish_ple_next_chunk([req], 120)
            self.assertIsNone(h.layout)
            self.assertIsNone(h.ahead)
        finally:
            pf.unregister_ple_prefetch_consumer()


class TestAheadGather(_Base):
    def test_both_ranges_hit_from_chunk_one_on_and_bytes_match_serial(self):
        g = self.make()
        run = _Wave(g, self.ids, 120, 50)
        with self.assertLogs(LOGGERS, logging.INFO) as cm:
            for c in range(8):
                for ids, out in run.step(c):
                    self.assertTrue(h32._same(out, h32._serial(self.table, ids)), f"chunk {c}")
        w = _waits(cm.records)
        self.assertEqual(len(w), 16)
        self.assertEqual(len(h32._parse(cm.records)), 16)  # H32's line beside it, same parser
        self.assertEqual(w[0]["uncovered"], 50)  # the very first gather: nothing known yet
        for c in range(1, 8):
            a, b = w[2 * c], w[2 * c + 1]
            self.assertEqual((a["hit"], a["spot"], a["uncovered"]), (50, 0, 0), f"range A of chunk {c}: {a}")
            self.assertEqual((b["hit"], b["spot"], b["uncovered"]), (70, 0, 0), f"range B of chunk {c}: {b}")
            self.assertEqual((a["part"], b["part"]), (0, 1))

    def test_the_read_runs_behind_the_forward_two_chunks_deep(self):
        # every worker read takes 0.15 s (a cold read); the "forward" of a chunk 0.5 s
        g = self.make(delay_s=0.15)
        run = _Wave(g, self.ids, 120, 50)
        with self.assertLogs(LOGGERS, logging.INFO) as cm:
            run.step(0)
            run.step(1)  # posts chunk 1 (cur) + chunks 2, 3 (next)
            time.sleep(0.8)  # chunk 1's forward: chunks 2 and 3 are read behind it
            for ids, out in run.step(2):
                self.assertTrue(h32._same(out, h32._serial(self.table, ids)))
            for ids, out in run.step(3):  # no forward time at all: read two chunks deep
                self.assertTrue(h32._same(out, h32._serial(self.table, ids)))
        w = [x for x in _waits(cm.records) if x["chunk"] in (2, 3)]
        self.assertEqual(len(w), 4)
        for x in w:
            self.assertEqual((x["spot"], x["uncovered"]), (0, 0), x)
            self.assertLess(x["wait_ms"], 60.0, x)
            self.assertEqual(x["ready"], "yes", x)
        self.assertLess(w[-1]["chunk_wait_ms"], 100.0)

    def test_range_a_waits_only_for_its_own_rows(self):
        # pieces of 64 rows: range A (50 rows) is in the first piece, B's rows come later
        g = self.make(delay_s=0.0)
        g._piece = 64
        run = _Wave(g, self.ids, 120, 50)
        run.step(0)
        _h, start, end = run.publish(1)
        with self.assertLogs(LOGGERS, logging.INFO) as cm:
            for ids, out in run.gathers(start, end):
                self.assertTrue(h32._same(out, h32._serial(self.table, ids)))
        w = _waits(cm.records)
        self.assertEqual([x["hit"] for x in w], [50, 70])
        self.assertGreaterEqual(g.stats["ahead_pieces"], 2)

    def test_a_mispredicted_row_is_read_and_the_slot_stays_true(self):
        g = self.make()
        run = _Wave(g, self.ids, 120, 50)
        run.step(0)
        b_actual = self.ids[170:240].clone()
        b_actual[::9] = (b_actual[::9] + 1) % 300  # 8 rows differ from the prediction
        with self.assertLogs(LOGGERS, logging.INFO) as cm:
            (_, _), (ids_b, out_b) = run.step(1, b_actual=b_actual)
            self.assertTrue(h32._same(out_b, h32._serial(self.table, ids_b)))
            # the same chunk again (a retried chunk): the slot rows the spot read replaced are compared with what
            # the slot really holds, never with the stale prediction
            _h, start, end = run.publish(1)
            for ids, out in run.gathers(start, end, b_actual=b_actual):
                self.assertTrue(h32._same(out, h32._serial(self.table, ids)))
        w = _waits(cm.records)
        self.assertEqual((w[1]["hit"], w[1]["spot"]), (70 - 8, 8))
        self.assertEqual((w[3]["hit"], w[3]["spot"]), (70, 0), w[3])

    def test_intake_admission_reads_the_first_chunk_before_its_forward(self):
        g = self.make(delay_s=0.1)
        _Wave(g, self.ids, 120, 50).step(0)  # the process' first gather: vocab range + ring
        ids2 = torch.randint(0, 300, (900,), generator=torch.Generator().manual_seed(5))
        with envs.FLLIPER_QWEN4_PLE_AHEAD_ADMIT.override(True):
            self.assertTrue(ah.ple_ahead_armed())
        verdict = adm.admit_ple_request(
            types.SimpleNamespace(rid="r2", origin_input_ids=ids2.tolist()), 120, start=600, source="intake")
        self.assertEqual(verdict, "ahead:posted")
        time.sleep(0.5)  # the request waits behind a running one; its first chunk is read meanwhile
        run2 = _Wave(g, ids2, 120, 50, rid="r2")
        run2.req.extend_range = h32.Range(600, 720)
        pf.publish_ple_next_chunk([run2.req], 120, cap=200)
        with self.assertLogs(LOGGERS, logging.INFO) as cm:
            for ids, out in run2.gathers(600, 720):
                self.assertTrue(h32._same(out, h32._serial(self.table, ids)))
        w = _waits(cm.records)
        self.assertEqual([(x["hit"], x["uncovered"], x["ready"]) for x in w], [(50, 0, "yes"), (70, 0, "yes")])
        self.assertIn("admit", w[0]["src"])
        # the admission span and the two next-chunk spans are still live: an abort drops them all
        self.assertEqual(adm.drop_ple_admission("r2"), 3)
        self.assertGreaterEqual(g.stats["admits"], 1)

    def test_a_vocab_slice_reads_zero_rows_like_the_serial_gather(self):
        g = self.make()
        run = _Wave(g, self.ids, 120, 50)
        for c in range(3):
            _h, start, end = run.publish(c)
            for lo, hi in ((start, start + 50), (start + 50, end)):
                ids = self.ids[lo:hi]
                out = torch.empty((ids.numel(), h32.DIM), dtype=torch.bfloat16)
                g.gather_into(ids, out, vocab_start=64, vocab_end=192)
                self.assertTrue(h32._same(out, h32._serial(self.table, ids, vocab=(64, 192))))

    def test_decode_sized_gathers_after_a_chunk_never_take_span_rows(self):
        g = self.make()
        run = _Wave(g, self.ids, 120, 50)
        run.step(0)
        run.step(1)
        # no publish (a decode / verify forward): its gather lies past the layout, read for itself
        ids = self.ids[240:280]
        out = torch.empty((40, h32.DIM), dtype=torch.bfloat16)
        with self.assertLogs(LOGGERS, logging.INFO) as cm:
            g.gather_into(ids, out)
        self.assertTrue(h32._same(out, h32._serial(self.table, ids)))
        self.assertEqual(_waits(cm.records)[0]["uncovered"], 40)

    def test_single_chunk_requests_never_starve_the_ring(self):
        # an agent load: one request per prefill, each a single chunk; a served span of a request that left must free
        # its slot at the next publish (else after ring-size requests every chunk is read on the spot again)
        g = self.make()
        _Wave(g, self.ids, 120, 50).step(0)  # vocab range + ring
        with self.assertLogs(LOGGERS, logging.INFO) as cm:
            for r in range(3 * g._n_ring):
                ids_r = torch.randint(0, 300, (150,), generator=torch.Generator().manual_seed(100 + r))
                run = _Wave(g, ids_r, 150, 60, rid=f"q{r}")
                for ids, out in run.step(0):
                    self.assertTrue(h32._same(out, h32._serial(self.table, ids)), r)
        w = _waits(cm.records)
        self.assertEqual(len(w), 2 * 3 * g._n_ring)
        for x in w:
            self.assertEqual(x["uncovered"], 0, x)
            self.assertIn("cur", x["src"], x)
        with g._cv:
            self.assertLessEqual(sum(1 for sp in g._spans if not sp.dead), 1)

    def test_close_stops_the_thread_and_unregisters(self):
        g = _gather(self.table)
        _Wave(g, self.ids, 120, 50).step(0)
        t = g._thread
        self.assertTrue(t.is_alive())
        g.close()
        self.assertFalse(t.is_alive())
        self.assertNotIn(g, pf._AHEAD_SINKS)
        self.assertNotIn(g, adm._SINKS)


class TestFactoryAndWorkers(_Base):
    def test_group_d_gets_the_ahead_gather_the_flip_p_keeps_h43(self):
        from flliper.srt.managers import pdflip_memory_saver as ms

        base = pt.PleCheckpointPreadGather(self.table, min_rows=16, workers=4)
        old_env, old_cache = _os.environ.get(ms.PDFLIP_GROUP_ENV), ms._PDFLIP_GROUP_NAME
        try:
            for group, cls in (("D", ah.PleAheadGather), ("P", adm.PleAdmitPrefetchGather)):
                _os.environ[ms.PDFLIP_GROUP_ENV] = group
                ms._PDFLIP_GROUP_NAME = None
                g = pf.make_ple_prefetch_gather(base, self.table, h32._identity_hasher)
                self.assertIs(type(g), cls, group)
                g._disable()
            _os.environ[ms.PDFLIP_GROUP_ENV] = "D"
            ms._PDFLIP_GROUP_NAME = None
            with envs.FLLIPER_QWEN4_PLE_AHEAD.override(False):
                g = pf.make_ple_prefetch_gather(base, self.table, h32._identity_hasher)
                self.assertIs(type(g), pf.PlePrefetchGather)
                g._disable()
        finally:
            if old_env is None:
                _os.environ.pop(ms.PDFLIP_GROUP_ENV, None)
            else:
                _os.environ[ms.PDFLIP_GROUP_ENV] = old_env
            ms._PDFLIP_GROUP_NAME = old_cache

    def test_willneed_and_fadv_random_read_the_same_bytes(self):
        n = 200  # >= WILLNEED_MIN_ROWS per task
        ids = torch.randint(0, 256, (n,), generator=torch.Generator().manual_seed(3))
        outs = []
        for on in (False, True):
            with envs.FLLIPER_QWEN4_PLE_PREAD_WILLNEED.override(on), \
                    envs.FLLIPER_QWEN4_PLE_PREAD_FADV_RANDOM.override(on):
                g = pf.PlePrefetchGather(pt.PleCheckpointPreadGather(self.table, min_rows=16, workers=4),
                                         self.table, h32._identity_hasher, procs=2, threads=2)
                try:
                    out = torch.empty((n, h32.DIM), dtype=torch.bfloat16)
                    g.gather_into(ids, out)
                    outs.append(out)
                finally:
                    g.close()
        self.assertTrue(h32._same(outs[0], outs[1]))
        self.assertTrue(h32._same(outs[1], h32._serial(self.table, ids)))

    def test_willneed_announces_each_page_once(self):
        from flliper.srt.models import qwen4_exp_ple_pread_worker as wk

        calls = []
        real = _os.posix_fadvise
        try:
            _os.posix_fadvise = lambda fd, off, ln, adv: calls.append((fd, off, ln))
            rb = 320
            keys = array("q", [(0 << 48) | (j * rb) for j in range(100)] + [-1])
            wk._willneed(rb, [7], keys, 0, len(keys))
        finally:
            _os.posix_fadvise = real
        pages = set()
        for _fd, off, ln in calls:
            self.assertEqual(off % wk._PAGE, 0)
            for p in range(off, off + ln, wk._PAGE):
                self.assertNotIn(p, pages)
                pages.add(p)
        self.assertEqual(pages, {p * wk._PAGE for p in range((100 * rb - 1) // wk._PAGE + 1)})


if __name__ == "__main__":
    unittest.main()
