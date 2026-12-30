# SPDX-License-Identifier: Apache-2.0
"""qwen-1224 (FORMHP-PLE-INTAKE): what a prompt's first pass asks of the PLE table is read from the prompt's intake on, whatever came before it.

Start 16e (5184b5a4d5), 24.12.2026: 11 of 21 long prompts stood at the table in their first pass, 237 ms the median, 657 the longest. Two reasons, both a short question's: its width was taken for the
long prompt's (896 of 196 309 tokens read), and its own span kept a slot of the ring for 300 s (325 of 557 intakes "skipped:no_slot").

The real gather with its real worker processes and files, the real scheduler methods that call it; the card's staged kernel is the emulation of the small path's own test."""
import ctypes
import importlib.util as _ilu
import logging
import os as _os
import time
import types
import unittest
from array import array
from unittest import mock

_os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import torch

from flliper.srt.managers.scheduler import Scheduler
from flliper.srt.models import qwen4_exp_ple_admit as adm
from flliper.srt.models import qwen4_exp_ple_ahead as ah
from flliper.srt.models import qwen4_exp_ple_prefetch as pf
from flliper.test.ci.ci_register import register_cpu_ci


def _load(name):
    spec = _ilu.spec_from_file_location("_ple_intake_" + name, _os.path.join(_os.path.dirname(__file__), name + ".py"))
    m = _ilu.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


A = _load("test_formhp_pleahead_1027")
S = _load("test_nf_ple_small_gather_1020")
h32 = A.h32

register_cpu_ci(est_time=40, suite="base-a-test-cpu")
CAP = 200                                                                     # the scheduler's static chunk


class _Server:
    """The scheduler's side: an intake, then passes. ``width`` is what the pass before ran at, as ``Scheduler._ple_chunk_width`` holds it."""

    chunked_prefill_size, page_size, tree_cache = CAP, 1, None
    _ple_admit_on_intake, _ple_first_width = Scheduler._ple_admit_on_intake, Scheduler._ple_first_width

    def __init__(self, g, table):
        self.g, self.table, self._ple_chunk_width, self.verdicts = g, table, CAP, []
        self.emu = S._StagedEmu(table)

    def intake(self, rid, ids):
        req = types.SimpleNamespace(rid=rid, origin_input_ids=array("q", ids.tolist()), extend_range=None, full_untruncated_fill_ids=array("q", ids.tolist()), ids=ids, output_ids=[])
        with mock.patch.object(ah, "ple_ahead_intake_start", lambda *a: 0), mock.patch.object(ah, "ple_ahead_armed", lambda: True), \
                mock.patch.object(adm, "admit_ple_request", lambda *a, **k: self.verdicts.append(real(*a, **k)) or self.verdicts[-1]):
            self._ple_admit_on_intake(req)
        return req

    def run(self, req, start, end, cuts=()):
        """One pass over [start, end) in the ranges ``cuts`` part it into; every gather's rows are the serial gather's."""
        self._ple_chunk_width = end - start
        req.extend_range = h32.Range(start, end)
        pf.publish_ple_next_chunk([req], self._ple_chunk_width, cap=self.chunked_prefill_size)
        at = [start, *cuts, end]
        for lo, hi in zip(at, at[1:]):
            ids, out = req.ids[lo:hi], torch.empty((hi - lo, h32.DIM), dtype=torch.bfloat16)
            if self.g.wants(ids):
                self.g.gather_into(ids, out)
            else:
                assert self.g.wants_small(ids) and self.g.gather_small(ids.as_subclass(S._NoReadback), out, launch=self.emu)
            assert h32._same(out, h32._serial(self.table, ids)), (req.rid, lo, hi)


real = adm.admit_ple_request


class _Base(A._Base):
    def setUp(self):
        super().setUp()
        self._p = [mock.patch.object(pf, "_small_device", lambda t: True), mock.patch.object(pf, "_small_needs_pin", lambda t: False), mock.patch.object(pf, "_capturing", lambda t: False),
                   mock.patch.object(pf, "PLE_SMALL_CUR_TOKENS", 64)]
        for p in self._p:
            p.start()
        _os.environ.pop(ah.INTAKE_ENV, None)

    def tearDown(self):
        _os.environ.pop(ah.INTAKE_ENV, None)
        for p in self._p:
            p.stop()
        super().tearDown()

    def server(self, delay_s=0.0):
        s = _Server(self.make(delay_s), self.table)
        first = s.intake("warm", self.ids[:120])                              # the process' first gather: vocabulary and ring
        s.run(first, 0, 120, (50,))
        return s

    def text(self, n, seed):
        return torch.randint(0, 300, (n,), generator=torch.Generator().manual_seed(seed))


class TestFirstPass(_Base):
    def _first_pass(self, off=False):
        s = self.server(delay_s=0.15)
        s.g._piece = 50                                                       # a cold table: every 50 rows 0.15 s
        short = s.intake("short", self.text(12, 1))
        s.run(short, 0, 12)
        if off:
            _os.environ[ah.INTAKE_ENV] = "0"
        long = s.intake("long", self.text(900, 2))
        time.sleep(1.0)                                                       # what lies between an intake and its first pass
        with self.assertLogs(A.LOGGERS, logging.INFO) as cm:
            s.run(long, 0, CAP, (60, 130))
        return s, A._waits(cm.records)

    def test_it_is_there_behind_a_short_question(self):
        s, w = self._first_pass()
        self.assertEqual([(x["hit"], x["spot"], x["uncovered"], x["ready"]) for x in w], [(60, 0, 0, "yes"), (70, 0, 0, "yes"), (70, 0, 0, "yes")])
        self.assertLess(w[-1]["chunk_wait_ms"], 60.0)
        self.assertEqual({x["src"] for x in w}, {"admit"})

    def test_mutant_the_width_of_the_pass_before(self):
        s, w = self._first_pass(off=True)
        self.assertGreater(w[-1]["chunk_wait_ms"], 100.0)

    def test_what_a_narrower_first_pass_leaves_is_the_next_ones(self):
        s = self.server()
        long = s.intake("long", self.text(900, 3))
        time.sleep(0.3)
        posted = s.g.stats["ahead_posted"]
        with self.assertLogs(A.LOGGERS, logging.INFO) as cm:
            s.run(long, 0, 120, (50,))
            s.run(long, 120, 240, (170,))
        w = A._waits(cm.records)
        self.assertEqual([x["uncovered"] for x in w], [0, 0, 0, 0])
        self.assertIn("admit", w[2]["src"])                                   # rows 120 .. 170 were read at the intake
        self.assertGreater(s.g.stats["ahead_posted"], posted)

    def test_the_first_width(self):
        s = types.SimpleNamespace(chunked_prefill_size=16384, _ple_chunk_width=896)
        for rest, want, asked in ((196309, 16384, None), (700, 700, None), (16384, 16384, "32768"), (196309, 32768, "32768"), (20000, 20000, "32768")):
            if asked is not None and want > 16384 and _ilu.find_spec("flliper.srt.formhp_piece") is None:
                want = 16384                                                  # a line without the wide pieces (FORMHP-PIECE)
            with mock.patch.dict(_os.environ, {} if asked is None else {"FLLIPER_FORMHP_PROMPT_ROWS": asked}):
                self.assertEqual(Scheduler._ple_first_width(s, rest), want, (rest, asked))
        with mock.patch.dict(_os.environ, {ah.INTAKE_ENV: "0"}):
            self.assertEqual(Scheduler._ple_first_width(s, 196309), 896)


    def test_how_far_the_table_is_read_for_a_prompt(self):
        """What the width of a wide pass is told by (formhp_piece.cap)."""
        s = self.server(delay_s=0.1)
        s.g._piece = 50
        self.assertEqual(ah.table_read("long", 0), 0)
        s.intake("long", self.text(900, 5))                                   # 200 tokens in four pieces
        seen = [ah.table_read("long", 0)]
        for _ in range(60):
            time.sleep(0.02)
            seen.append(ah.table_read("long", 0))
        self.assertEqual((sorted(seen), seen[-1]), (seen, CAP))
        self.assertTrue({50, 100, 150} & set(seen))
        self.assertEqual([ah.table_read("long", t) for t in (120, 199, 200, 300)], [80, 1, 0, 0])
        self.assertEqual(ah.table_read("other", 0), 0)

    def test_the_schedulers_word_for_it(self):
        from flliper.srt import formhp_scheduler_hooks as H

        if not hasattr(H, "pass_table_read"):
            self.skipTest("a line without the wide pieces (FORMHP-PIECE)")
        s = self.server()
        long = s.intake("long", self.text(900, 6))
        time.sleep(0.3)
        long.prefix_indices, wait = [], types.SimpleNamespace(rid="none", origin_input_ids=[1] * 10, prefix_indices=[], host_hit_length=0)
        self.assertEqual(H.pass_table_read(types.SimpleNamespace(chunked_req=long, waiting_queue=[wait])), CAP)
        long.prefix_indices = [0] * 150
        self.assertEqual(H.pass_table_read(types.SimpleNamespace(chunked_req=long, waiting_queue=[])), 50)
        self.assertIsNone(H.pass_table_read(types.SimpleNamespace(chunked_req=None, waiting_queue=[])))
        with mock.patch.object(pf, "_AHEAD_SINKS", []):
            self.assertIsNone(H.pass_table_read(types.SimpleNamespace(chunked_req=long, waiting_queue=[])))      # another model: no limit


class TestRing(_Base):
    def _questions(self, n):
        s = self.server()
        for i in range(n):
            s.run(s.intake(f"q{i}", self.text(12, 10 + i)), 0, 12)            # below the pread range: its rows come by the small path, no gather asks for the span
        return s.verdicts[1:]

    def test_a_question_that_was_answered_holds_no_slot(self):
        self.assertEqual(set(self._questions(12)), {"ahead:posted"})

    def test_mutant_it_holds_one_for_the_ttl(self):
        _os.environ[ah.INTAKE_ENV] = "0"
        self.assertEqual(self._questions(12)[4:], ["ahead:skipped:no_slot"] * 8)

    def test_a_pass_whose_rows_come_without_a_gather_holds_none_from_the_next_pass_on(self):
        s = self.server()
        for i in range(12):
            r = s.intake(f"q{i}", self.text(12, 10 + i))
            r.extend_range = h32.Range(0, 12)
            pf.publish_ple_next_chunk([r], 12, cap=CAP)                       # (the pass runs in a recorded graph: nobody gathers here)
        self.assertEqual(set(s.verdicts[1:]), {"ahead:posted"})

    def test_a_slot_whose_copy_still_runs_is_nobodys(self):
        s = self.server()
        for i in range(s.g._n_ring):
            s.run(s.intake(f"q{i}", self.text(12, 10 + i)), 0, 12)
        with mock.patch.object(pf, "_slot_free", lambda slot: False):
            s.intake("late", self.text(12, 40))
        self.assertEqual(s.verdicts[-1], "ahead:skipped:no_slot")

    def test_one_that_waits_for_its_pass_keeps_its_slot(self):
        s = self.server()
        time.sleep(0.05)
        waiting = [s.intake(f"w{i}", self.text(150, 50 + i)) for i in range(s.g._n_ring)]
        s.intake("late", self.text(150, 60))
        self.assertEqual(s.verdicts[1:], ["ahead:posted"] * s.g._n_ring + ["ahead:skipped:no_slot"])
        time.sleep(0.3)
        with self.assertLogs(A.LOGGERS, logging.INFO) as cm:
            for r in waiting:
                s.run(r, 0, 150, (60,))
        self.assertEqual({(x["uncovered"], x["src"]) for x in A._waits(cm.records)}, {(0, "admit")})


class TestWidePass(_Base):
    """FORMHP-PIECE: a pass of twice the scheduler's size takes two slots; the ring's memory stays what the start booked."""

    def _wide(self):
        self._p.append(mock.patch.object(pf, "PLE_SLOT_MIN_ROWS", 1))         # slots as small as the scheduler's chunk is here
        self._p[-1].start()
        s = self.server()
        ids = self.text(1500, 7)
        req = types.SimpleNamespace(rid="wide", extend_range=None, full_untruncated_fill_ids=array("q", ids.tolist()), ids=ids, output_ids=[])
        with self.assertLogs(A.LOGGERS, logging.INFO) as cm:
            for a in range(0, 1200, 400):
                s.run(req, a, a + 400, (a + 90, a + 190, a + 290))
                time.sleep(0.2)
        return s, A._waits(cm.records)

    def test_every_row_of_it_is_read_ahead(self):
        s, w = self._wide()
        self.assertEqual([x["uncovered"] for x in w], [0] * 12)
        self.assertEqual({s.g._slots[s.g._ring_k(i)].rows for i in range(s.g._n_ring)}, {CAP})

    def test_mutant_one_slot_a_pass(self):
        _os.environ[ah.INTAKE_ENV] = "0"
        s, w = self._wide()
        self.assertTrue(sum(x["uncovered"] for x in w) > 0 or max(s.g._slots[s.g._ring_k(i)].rows for i in range(s.g._n_ring)) > CAP)


if __name__ == "__main__":
    unittest.main()
