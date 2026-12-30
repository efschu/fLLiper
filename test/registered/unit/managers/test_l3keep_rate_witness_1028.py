"""L3KEEP-1028: a RATE-arm deferral waits while the shared prefetch budget drains -- monotonically, and bounded.

Metal (formb139, D TP0, boot ..._c0f947cf77_1028_093131.D.log): four agent requests (spans 169830..212992) met
``#915 PREFETCH REFUSED reason=rate_limited occupied=378432 limit=314553``, and all four
were ``#1317k PREFETCH DEFER STALLED ... no_progress_passes=64 -- admitted with reason=rate_stalled``: 734,889 tokens
re-prefilled although their prefix sat in L3 -- while in the same 8 s four other reads LANDED from L3. The rate arm's
witness held only the request's own terms, none of which can move before a read is registered.

Review f1e921b0a: the first cut put the raw occupancy / in-flight count into the witness, and any CHANGE reset the
pass count and the wall clock -- an A->B->A swing, or neighbours taking turns, held the request for ever. Now:
  * the rate term is MONOTONE: neighbour reads seen LEAVING ``ongoing_prefetch`` since the mark;
  * a swinging occupancy with no read leaving trips the pass bound;
  * reads that keep landing and refilling are capped by an ABSOLUTE bound from ``prefetch_defer_since``
    (``_pdflip_prefetch_stall_s``), then admitted with rate_stalled as before;
  * a store-short mark is NOT kept alive by the neighbour's reads.
"""

import importlib.util
import os
import pathlib
import time
import types
import unittest
from unittest import mock

from flliper.srt.managers.scheduler import _DEFER_REASON_RATE, Scheduler

BOUND = 4


def _stand_in():
    cc = types.SimpleNamespace(prefetch_tokens_occupied=378432)
    tc = types.SimpleNamespace(cache_controller=cc, ongoing_prefetch={"a": 1, "b": 1})
    s = types.SimpleNamespace(tree_cache=tc, pdflip_dormant=False)
    s._pdflip_prefetch_progress_terms = types.MethodType(Scheduler._pdflip_prefetch_progress_terms, s)
    s._pdflip_note_prefetch_progress = types.MethodType(Scheduler._pdflip_note_prefetch_progress, s)
    s._pdflip_prefetch_stall_passes = types.MethodType(Scheduler._pdflip_prefetch_stall_passes, s)
    return s, tc


def _req(mark):
    return types.SimpleNamespace(rid="bcce634a", prefix_indices=None, host_hit_length=0, prefetch_deferred=mark)


class _Env(unittest.TestCase):
    def setUp(self):
        p = mock.patch.dict(os.environ, {"FLLIPER_PDFLIP_PREFETCH_STALL_PASSES": str(BOUND),
                                         "FLLIPER_PDFLIP_PREFETCH_STALL_S": "30",
                                         "FLLIPER_PDFLIP_PREFETCH_RATE_STALL_MIN_S": "0"})   # these tests pin the PASS bound alone; the wall floor has its own tests below
        p.start()
        self.addCleanup(p.stop)


class TestTheWitness(_Env):
    def test_landing_reads_are_progress_past_the_pass_bound(self):
        s, tc = _stand_in()
        r = _req(_DEFER_REASON_RATE)
        verdicts = []
        for i in range(3 * BOUND):
            # every pass one neighbour read lands and the next registers
            tc.ongoing_prefetch = {f"n{i}": 1, f"n{i + 1}": 1}
            verdicts.append(s._pdflip_note_prefetch_progress(r))
        self.assertNotIn("terminal", verdicts, verdicts)

    def test_a_swinging_occupancy_without_a_landing_trips_the_pass_bound(self):
        s, tc = _stand_in()
        r = _req(_DEFER_REASON_RATE)
        verdicts = []
        for i in range(BOUND + 1):
            tc.cache_controller.prefetch_tokens_occupied = 378432 + (i % 2) * 59712   # A -> B -> A
            verdicts.append(s._pdflip_note_prefetch_progress(r))
        self.assertEqual(verdicts[-1], "terminal", verdicts)

    def test_standing_budget_still_trips_the_bound(self):
        s, _tc = _stand_in()
        r = _req(_DEFER_REASON_RATE)
        verdicts = [s._pdflip_note_prefetch_progress(r) for _ in range(BOUND + 1)]
        self.assertEqual(verdicts[0], "progress")
        self.assertEqual(verdicts[-1], "terminal", verdicts)

    def test_store_short_mark_is_not_kept_alive_by_the_neighbour(self):
        s, tc = _stand_in()
        r = _req("store_prefix_short")
        verdicts = []
        for i in range(BOUND + 1):
            tc.ongoing_prefetch = {f"n{i}": 1}
            verdicts.append(s._pdflip_note_prefetch_progress(r))
        self.assertEqual(verdicts[-1], "terminal", verdicts)

    def test_rate_term_is_monotone_and_delivered_stays_last(self):
        s, tc = _stand_in()
        r = _req(_DEFER_REASON_RATE)
        r._pdflip_store_delivered = 777
        seq = [{"a": 1, "b": 1}, {"a": 1}, {"a": 1, "b": 1}, {"c": 1}]
        landed = []
        for ids in seq:
            tc.ongoing_prefetch = ids
            t = s._pdflip_prefetch_progress_terms(r)
            landed.append(t[0])
            self.assertEqual(t[-1], 777)
        self.assertEqual(landed, [0, 1, 1, 3])     # b left; b came back (no count); a and b left
        r.prefetch_deferred = "store_prefix_short"
        self.assertEqual(len(s._pdflip_prefetch_progress_terms(r)), len(t) - 1)


def _harness():
    path = pathlib.Path(__file__).with_name("test_prefetch_deferral_1068.py")
    spec = importlib.util.spec_from_file_location("_l3keep_1068_harness", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestTheAbsoluteBound(_Env):
    def _intake(self):
        h = _harness()
        h.PREFETCH_GATE_COUNTS.clear()
        s = h._Intake(lambda req: "declined:rate_limited")
        for name in ("_pdflip_prefetch_stall_passes", "_pdflip_note_prefetch_progress",
                     "_pdflip_prefetch_progress_terms"):
            setattr(s, name, types.MethodType(getattr(Scheduler, name), s))
        s.pdflip_dormant = False
        return h, s

    def test_neighbours_taking_turns_end_at_the_absolute_bound(self):
        h, s = self._intake()
        r = h._Req("held", seq=1)
        s._add_request_to_queue(r)
        self.assertEqual(r.prefetch_deferred, "rate_limited")
        for i in range(3 * BOUND):
            s.tree_cache.ongoing_prefetch = {f"n{i}": 1, f"n{i + 1}": 1}
            s._retry_deferred_prefetches()
            self.assertEqual(r.prefetch_deferred, "rate_limited", "landing reads: still waiting")
        r.prefetch_defer_since = time.monotonic() - 31.0
        s.tree_cache.ongoing_prefetch = {"z1": 1, "z2": 1}
        with self.assertLogs(h.LOG, level="WARNING") as caught:
            s._retry_deferred_prefetches()
        self.assertIsNone(r.prefetch_deferred)
        lines = [ln for ln in caught.output if "#1317k PREFETCH DEFER STALLED" in ln]
        self.assertEqual(len(lines), 1, caught.output)
        self.assertIn("reason=rate_stalled", lines[0])
        self.assertIn("bound_s=30", lines[0])
        self.assertEqual(h.PREFETCH_GATE_COUNTS.get("defer_expired", 0), 1)

    def test_a_young_mark_with_landing_reads_keeps_waiting(self):
        h, s = self._intake()
        r = h._Req("young", seq=1)
        s._add_request_to_queue(r)
        for i in range(3 * BOUND):
            s.tree_cache.ongoing_prefetch = {f"n{i}": 1}
            s._retry_deferred_prefetches()
        self.assertEqual(r.prefetch_deferred, "rate_limited")
        self.assertEqual(h.PREFETCH_GATE_COUNTS.get("defer_expired", 0), 0)


if __name__ == "__main__":
    unittest.main()



class TestTheRateArmsWallFloor(unittest.TestCase):
    """formhp-treemiss-1113 (B4 rid daa75f5c, 123 223 tokens, lost 122 880 = 63 % of the boot): 64 passes of an idling loop were 0.2 s and the request was admitted ``rate_stalled`` while the neighbours' reads
    that held the budget landed seconds later. The rate arm's stall verdict needs the passes AND ``FLLIPER_PDFLIP_PREFETCH_RATE_STALL_MIN_S`` (default 20 s) since the last progress."""

    def setUp(self):
        p = mock.patch.dict(os.environ, {"FLLIPER_PDFLIP_PREFETCH_STALL_PASSES": str(BOUND), "FLLIPER_PDFLIP_PREFETCH_STALL_S": "30"})
        p.start()
        os.environ.pop("FLLIPER_PDFLIP_PREFETCH_RATE_STALL_MIN_S", None)
        self.addCleanup(p.stop)

    def _run(self, mark, passes, clock):
        s, _tc = _stand_in()
        r = _req(mark)
        out = []
        with mock.patch("flliper.srt.managers.scheduler.time.perf_counter", side_effect=lambda: clock[0]):
            for _ in range(passes):
                out.append(s._pdflip_note_prefetch_progress(r))
                clock[0] += 0.003            # the idling loop: ~3 ms per pass (B4: 64 passes = 0.2 s)
        return out

    def test_an_idling_loop_does_not_declare_the_rate_arm_dead_after_the_pass_bound(self):
        out = self._run(_DEFER_REASON_RATE, 20 * BOUND, [100.0])
        self.assertNotIn("terminal", out, out)

    def test_the_stall_is_declared_once_passes_and_seconds_agree(self):
        clock = [100.0]
        s, _tc = _stand_in()
        r = _req(_DEFER_REASON_RATE)
        with mock.patch("flliper.srt.managers.scheduler.time.perf_counter", side_effect=lambda: clock[0]):
            for _ in range(BOUND + 2):
                s._pdflip_note_prefetch_progress(r)
            self.assertEqual(s._pdflip_note_prefetch_progress(r), "stalled")
            clock[0] += 21.0                  # 21 s without a neighbour read leaving the budget
            self.assertEqual(s._pdflip_note_prefetch_progress(r), "terminal")

    def test_the_floor_is_off_at_zero_and_never_touches_a_store_short_mark(self):
        os.environ["FLLIPER_PDFLIP_PREFETCH_RATE_STALL_MIN_S"] = "0"
        out = self._run(_DEFER_REASON_RATE, BOUND + 2, [100.0])
        self.assertEqual(out[-1], "terminal", out)
        os.environ.pop("FLLIPER_PDFLIP_PREFETCH_RATE_STALL_MIN_S")
        out = self._run("store_short", BOUND + 2, [100.0])
        self.assertEqual(out[-1], "terminal", out)          # another arm keeps its pass bound

    def test_the_floor_reads_its_env_and_defaults_to_twenty_seconds(self):
        from flliper.srt.managers.scheduler import _pdflip_prefetch_rate_stall_min_s

        self.assertEqual(_pdflip_prefetch_rate_stall_min_s(), 20.0)
        os.environ["FLLIPER_PDFLIP_PREFETCH_RATE_STALL_MIN_S"] = "7.5"
        self.assertEqual(_pdflip_prefetch_rate_stall_min_s(), 7.5)
        os.environ["FLLIPER_PDFLIP_PREFETCH_RATE_STALL_MIN_S"] = "x"
        self.assertEqual(_pdflip_prefetch_rate_stall_min_s(), 20.0)
