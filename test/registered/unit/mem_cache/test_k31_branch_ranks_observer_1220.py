# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1220 (k31): ``MATCH-BRANCH-RANKS`` -- the same deep match on EVERY rank, the evidence the branch track needs before it may
ride on page 1 (way (b)).

``turn_anchor.d_branch_rides`` rides only where ``page % chunk == 0`` (the branching point is then the KV match end itself). The Mistral
boot runs page_size=1: the branching point lies below the match end, the second track would insert a node there, uniform only if every
Form B rank computes the same branching point. ``MATCH-CENSUS-DEEP`` / ``MATCH-BRANCH-DIVERGE`` speak on TP0 only; this line speaks on
every rank so a window compares (reached, accepted, branching, prefix) per rid on TP0/TP1/TP2. Log text only."""

from __future__ import annotations

import logging
import unittest
from types import SimpleNamespace
from unittest import mock

from flliper.srt.mem_cache.unified_cache_components import mamba_component as mc
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="stage-a-test-cpu")


class TestBranchRanks(unittest.TestCase):
    def setUp(self):
        self._n = list(mc._BRANCH_RANKS_N)
        mc._BRANCH_RANKS_N[0] = 0

    def tearDown(self):
        mc._BRANCH_RANKS_N[:] = self._n

    def _lines(self, rank, calls):
        req = SimpleNamespace(rid="9bbd29d3")
        with mock.patch.object(mc, "_obs_rank", lambda: rank), self.assertLogs(mc.logger.name, logging.INFO) as cm:
            mc.logger.info("start")
            for c in calls:
                mc._obs_branch_ranks(req, *c, page_size=1)
        return [r for r in cm.output if "MATCH-BRANCH-RANKS" in r]

    def test_a_peer_rank_speaks_with_the_same_fields(self):
        got = self._lines(1, [(901101, 0, 901056, 0)])
        self.assertEqual(len(got), 1)
        self.assertIn("rank=1 rid=9bbd29d3 reached=901101 accepted=0 branching=901056 prefix=0 page=1", got[0])

    def test_once_per_signature_and_only_deep_branching_matches(self):
        got = self._lines(2, [(901101, 0, 901056, 0), (901101, 0, 901056, 0),     # the same signature: once
                              (901101, 901086, None, 901086),                        # KV beyond the state, no branching point
                              (900000, 900000, None, 900000),                        # all backed, no branching: silent
                              (500, 0, 448, 0)])                                     # shallow: silent
        self.assertEqual(len(got), 2)
        self.assertIn("branching=- prefix=901086", got[1])

    def test_mutant_the_tp0_gate_silences_the_peers(self):
        """The census rule (``_obs_is_tp0``) on this observer: a peer says nothing -- the comparison the window needs is gone."""
        req = SimpleNamespace(rid="9bbd29d3")
        orig = mc._obs_branch_ranks

        def tp0_only(*a, **k):
            if mc._obs_rank() != 0:
                return
            orig(*a, **k)

        with mock.patch.object(mc, "_obs_rank", lambda: 1), self.assertLogs(mc.logger.name, logging.INFO) as cm:
            mc.logger.info("start")
            tp0_only(req, 901101, 0, 901056, 0, page_size=1)
        self.assertFalse([r for r in cm.output if "MATCH-BRANCH-RANKS" in r])


if __name__ == "__main__":
    unittest.main()
