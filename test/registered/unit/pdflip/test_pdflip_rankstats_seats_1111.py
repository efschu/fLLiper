"""SITZE-DREIERLEI (11.11.): the rankstats cap block separates the three seat numbers.

The cap (``max_running_requests``) is a ceiling, not the occupancy; the display must
tell apart seats that REALLY compute (decode or their own prefill chunk), seats the
SeatRuntime has mapped, and seats waiting. Pinned here:
  * cap.seats / cap.kv_tokens keep their old meaning (compatibility);
  * seats_running counts like ``formhp_seats._live_count`` -- running batch rows,
    the extend batch joining this iteration, plus the chunked prefill row -- and it
    is NOT the waiting queue length (that would be the mutant "running := waiting");
  * seats_mapped comes from the engaged SeatRuntime's granted seats, null without one.

Same rules as the base file test_pdflip_rankstats_0929.py: host ints only, the timer
reads, never the round path, an unreadable field is absent, never an exception.
"""
from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest import mock

from flliper.srt import formhp_seats
from flliper.srt.pdflip import rankstats
from flliper.test.ci.ci_register import register_cpu_ci
from flliper.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _sched():
    mr = SimpleNamespace(prefill_tokens_total=0, gen_tokens_total=0,
                         spec_total_num_accept_tokens=0, spec_total_num_forward_ct=0)
    return SimpleNamespace(forward_ct=0, metrics_reporter=mr, waiting_queue=[1],
                           running_batch=SimpleNamespace(reqs=["a", "b"]), chunked_req="c",
                           last_batch=None, max_running_requests=8, max_total_num_tokens=1000)


class TestSeatSplit(CustomTestCase):
    def test_cap_keeps_the_old_keys_and_adds_the_three_numbers(self):
        cap = rankstats.scheduler_counters(_sched())["cap"]
        # unchanged compatibility pair
        self.assertEqual((cap["kv_tokens"], cap["seats"]), (1000, 8))
        # running batch rows + chunked prefill row (same count as _live_count); the
        # waiting queue is 1 -- an equal number here would be the mutant reading the
        # waiting length into seats_running
        self.assertEqual(cap["seats_running"], 3)
        self.assertEqual(cap["seats_waiting"], 1)
        # no SeatRuntime engaged: mapped is null, never guessed from the cap
        self.assertIsNone(cap["seats_mapped"])

    def test_extend_batch_that_joins_counts_like_the_seat_book(self):
        """The rebuild must match formhp_seats._live_count on an extend join with no
        chunk (last_batch rows join this iteration)."""
        s = _sched()
        s.chunked_req = None
        fm = SimpleNamespace(is_extend=lambda: True)
        s.last_batch = SimpleNamespace(reqs=["x", "y", "z"], forward_mode=fm)
        cap = rankstats.scheduler_counters(s)["cap"]
        self.assertEqual(cap["seats_running"], 5)  # 2 running + 3 joining, chunk absent
        self.assertEqual(cap["seats_running"], formhp_seats._live_count(s))

    def test_seats_mapped_follows_the_engaged_seat_runtime(self):
        with mock.patch.object(formhp_seats, "_RT", SimpleNamespace(engaged=True, granted=5)):
            cap = rankstats.scheduler_counters(_sched())["cap"]
        self.assertEqual(cap["seats_mapped"], 5)
        self.assertEqual(cap["seats_running"], 3)  # unaffected by the seat book
        with mock.patch.object(formhp_seats, "_RT", SimpleNamespace(engaged=False, granted=5)):
            self.assertIsNone(rankstats.scheduler_counters(_sched())["cap"]["seats_mapped"])

    def test_mutant_running_equal_to_waiting_is_red(self):
        """Distinct numbers on purpose: waiting 1 vs running 3 -- a build that fills
        seats_running from the waiting queue fails this exact equality."""
        cap = rankstats.scheduler_counters(_sched())["cap"]
        self.assertNotEqual(cap["seats_running"], cap["seats_waiting"])
        self.assertEqual((cap["seats_running"], cap["seats_waiting"]), (3, 1))


if __name__ == "__main__":
    unittest.main()
