# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1221 (k48 (i) c, CPU only): a partial give-back must never decommit a granule a kept row still lives in.

9f22f5027f and a8a55e3a10: GROW 0 -> 10 / 12 lent levels, a partial give-back kept 8 / 9 of them, and the very next forward (a 64-row
prefill window) routed garbage on all three ranks ("TierMapError: 2470 / 4380 router ids outside 0..511"); 30 decode rounds on the full levels had been
clean, the driver's tables named no expert above the cut. The ledger (formhp_arena_vmm.VmmFields._claim_u / _release_many_u) counts CLAIMS per 2-MiB
granule: +1 for every granule a span overlaps, -1 on release, 0 = decommitted onto the 0xFF replacement page. The grow claimed ONE span over all new
levels; the partial give-back released its upper part -- the granule the cut runs through dropped from 1 to 0 while the last kept level's row still lay
in it: an expert's weights read 0xFF (e8m0 scale 0xFF = NaN). Basalt's shrink keeps every segment that holds a kept byte (basalt-v010
src/core/expert_cache.cpp:291-292: ``while (keep < segs && off[keep] < keep_bytes) ++keep``); here every level is its own claim.
"""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

import pytest
import torch

from flliper.srt import formhp_kv_index_vmm as KI
from flliper.srt import formhp_lend_vmm as LV


class _GranVF:
    """The ledger's counting (formhp_arena_vmm._claim_u / _release_many_u) over granules of ``g`` bytes: a claim counts +1 on every granule its span
    overlaps, a release -1, a granule at 0 is decommitted."""

    def __init__(self, g):
        self.g, self.ref = int(g), {}

    def _gr(self, f, lo, hi):
        return [(f, c) for c in range(lo // self.g, -(-hi // self.g))] if hi > lo else []

    def claim(self, f, lo, hi):
        for k in self._gr(f, lo, hi):
            self.ref[k] = self.ref.get(k, 0) + 1
        return hi - lo

    def release_many(self, spans, fence=None):
        for f, lo, hi in spans:
            for k in self._gr(f, lo, hi):
                assert self.ref.get(k, 0) > 0, f"double release of {k}"
                self.ref[k] -= 1
                if not self.ref[k]:
                    del self.ref[k]
        return 0

    def backed(self, f, lo, hi):
        return all(k in self.ref for k in self._gr(f, lo, hi))

    def committed_bytes(self):
        return len(self.ref) * self.g

    def experts_bytes(self):
        return 0


def _lend(vf, boot=10, h=20, row=3):
    # one layer, one field of ``row``-byte rows (not granule-aligned: the cut runs THROUGH a granule), the boot rows claimed as the boot claims them
    a = LV.VmmLendArena(vf, [0], {0: boot}, {0: h}, {"w13": row}, {"w13": {0: 0}}, ptrs={"w13": {0: 0}})
    vf.claim("w13", 0, boot * row)
    return a


def test_a_partial_give_back_keeps_the_granule_the_cut_runs_through():
    vf = _GranVF(8)
    a = _lend(vf)
    assert a.set_rows(22) == 0                                       # GROW 0 -> 12 levels: rows 10..21
    assert a.set_rows(19) == 0                                       # the partial give-back keeps 9 levels: rows 10..18
    assert vf.backed("w13", 0, 19 * 3)                               # every kept row's bytes, the last one (bytes 54..57, granule 6..) included
    assert a.set_rows(10) == 0 and vf.backed("w13", 0, 30) and not vf.backed("w13", 32, 66)   # the full give-back: the boot rows stay


def test_mutant_one_claim_over_the_grow_decommits_the_kept_rows_granule():
    """MUTANT (the grow before k48 (i) c): one span over all new levels, its upper part released by the partial give-back."""
    vf = _GranVF(8)
    vf.claim("w13", 0, 30)                                           # the boot rows 0..9
    vf.claim("w13", 30, 66)                                          # GROW 0 -> 12 as ONE claim (rows 10..21)
    vf.release_many([("w13", 57, 66)])                               # the partial give-back releases rows 19..21
    assert not vf.backed("w13", 0, 57)                               # granule 7 (bytes 56..63) held row 18's last byte: gone under the kept row


def test_the_index_arena_gives_back_whole_chunks_only(monkeypatch):
    vf = _GranVF(64)
    a = KI.IndexArena(vf, 2, 100, 3, chunk_rows=10)
    a.set_mapped(100)
    assert a.set_mapped(35) == 40                                    # row 34 lives in the chunk [30, 40): it stays whole
    assert vf.backed("ik", 0, 40 * 3) and vf.backed("ik", 300, 300 + 40 * 3)
    assert a.set_mapped(0) == 0 and not vf.ref
