# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1220 (dflash b10): the resident K/V ring of Mistral Large 5 is sized by the rows of ONE resolve
call (the model resolves per request) plus the seats' measured working sets -- not by seats x draft rows (the form of a backend that
resolves the whole pass, Qwen / Basalt, which stays as it was). The plan (formhp_construct, sparse_mqa_kv_pool.ring_slots) and the pool
build (model_runner_kv_cache_mixin) read the one function."""

import inspect
import unittest

from flliper.srt import formhp_kvstream as ks
from flliper.srt.mem_cache import sparse_mqa_kv_pool as smqa
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

TOPK = 2048           # Mistral Large 5 index_topk: one row = ceil(8192 / 4) + 2 = 2050 pages
ROW = 2050


class TestRingScope(unittest.TestCase):
    def test_mistral_ring_by_one_call_and_measured_seats(self):
        self.assertEqual(smqa.stream_cap(TOPK), 8192)
        self.assertEqual(smqa.ring_slots(8, 4, TOPK), 8 * 2 * ROW)      # MTP / d4, 8 seats: 32 800 (was 65 600: 1.0 GiB back to the experts)
        self.assertEqual(smqa.ring_slots(8, 8, TOPK), 8 * 4 * ROW)      # d8: 65 600 (was 131 200)
        self.assertEqual(smqa.ring_slots(8, 16, TOPK), 8 * 4 * ROW)     # d16: 65 600 (was 262 400 -- did not fit the 5090)
        self.assertEqual(smqa.ring_slots(1, 4, TOPK), 4 * ROW)          # one seat: the exact floor of one call (4 rows)
        self.assertEqual(smqa.ring_slots(2, 16, TOPK), 16 * ROW)        # the floor wins: one call of 16 rows needs 32 800 pages
        self.assertEqual(smqa.ring_slots(8, 1, TOPK), 8 * ROW)          # no drafter: as before
        for seats in (1, 2, 4, 8):
            for rows in (1, 2, 4, 8, 16):
                # exact: a call (one request's rows) always fits -- an overflow would mask rows
                self.assertGreaterEqual(smqa.ring_slots(seats, rows, TOPK), ks.safe_slots(rows, smqa.stream_cap(TOPK)))
        # MUTANT (the rule before): seats x draft rows
        self.assertNotEqual(smqa.ring_slots(8, 4, TOPK), ks.safe_slots(8 * 4, smqa.stream_cap(TOPK)))

    def test_qwen_form_unchanged(self):
        self.assertEqual(ks.n_q_max_of(8, 4), 32)
        self.assertEqual(ks.n_q_max_of(None, None), ks.DEFAULT_SEATS * ks.DEFAULT_DRAFT_ROWS)
        self.assertEqual(ks.safe_slots(48, 2051), 48 * (513 + 2))      # the 6 x 8 Qwen ring of the docstring: 24 720

    def test_the_pool_build_reads_the_same_rule(self):
        from flliper.srt.model_executor import model_runner_kv_cache_mixin as mix

        src = inspect.getsource(mix)
        self.assertIn("_smqa_ring(\n                            _seats_kvs, _rows_kvs, int(config.index_topk))", src)
        # nemochonk-1220 (k36): the same rule, the call now also hands the int8 rows' geometry (272-B packed rows) to the stream
        self.assertIn("configure(_rows_kvs, _smqa_cap(int(config.index_topk)), n_slots=_slots_kvs,\n"
                      "                                                               int8_geometry=None if _kvi8 is None else _kvi8.geometry)", src)

    def test_on_line_names_the_call_floor(self):
        plan = ks.StreamPlan(smqa.ring_slots(8, 4, TOPK), 4, smqa.stream_cap(TOPK))
        line = ks.on_line(plan, 8, 512, 2_097_153, "torch.bfloat16")
        self.assertIn("resident ring of 32800 pages", line)
        self.assertIn("the rows of ONE resolve call", line)
        self.assertIn("the exact floor 8200 pages", line)
        qwen = ks.StreamPlan(ks.safe_slots(48, 2051), 48, 2051)
        self.assertNotIn("ONE resolve call", ks.on_line(qwen, 12, 512, 1_048_577, "fp8"))


if __name__ == "__main__":
    unittest.main()
