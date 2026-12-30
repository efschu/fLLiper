# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1220 (k36): the host ledger of a checkpoint without a per-layer embedding table prices none.

A start of Mistral Large 5 said: "FORMHP-PLAN host RAM ledger: ple_table_gib=47.68, ... -> total 106.51
GiB of 125.7" -- formhp_plan.host_ram_ledger fell back to Qwen4-Exp's table (PLE_TABLE_GIB) for a checkpoint whose table it had not read;
the host account of the same boot held 33.0 GiB (kv_host 16, form_ring 10, swap_mailbox 4, gdn_statecache 3). The L2 of the hierarchy
candidate is sized from the host's posts: the ledger must not carry a table the model does not have."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nc_ref as R  # noqa: E402

from flliper.srt import formhp_construct as C  # noqa: E402
from flliper.srt import formhp_plan as P  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=1, suite="stage-a-test-cpu")


class TestNoPleForMistral(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        with open(os.path.join(self._tmp.name, "params.json"), "w") as fh:
            json.dump(R.small_params(), fh)

    def tearDown(self):
        self._tmp.cleanup()

    def test_a_mistral_checkpoint_declares_no_table(self):
        self.assertTrue(C._checkpoint_has_no_ple(self._tmp.name))
        with tempfile.TemporaryDirectory() as d:                              # no params.json: unread -> the seed stays
            self.assertFalse(C._checkpoint_has_no_ple(d))
        self.assertFalse(C._checkpoint_has_no_ple(None))

    def test_the_ledger_prices_zero_from_the_plans_bytes(self):
        plan = SimpleNamespace(ledger_bytes=(("ple_table", 0),))
        self.assertEqual(P._plan_ledger_bytes(plan, "ple_table"), 0)
        tb = P._plan_ledger_bytes(plan, "ple_table")
        table_gib = P.PLE_TABLE_GIB if tb is None else tb / 2**30
        self.assertEqual(P.ple_resident_gib("pinned", table_gib), 0.0)

    def test_mutant_without_the_entry_the_qwen_table_is_priced(self):
        plan = SimpleNamespace(ledger_bytes=())
        tb = P._plan_ledger_bytes(plan, "ple_table")
        table_gib = P.PLE_TABLE_GIB if tb is None else tb / 2**30
        self.assertAlmostEqual(P.ple_resident_gib("pinned", table_gib), 47.68, places=2)   # the boot's line


if __name__ == "__main__":
    unittest.main()
