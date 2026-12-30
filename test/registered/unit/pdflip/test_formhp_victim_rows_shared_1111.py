# SPDX-License-Identifier: Apache-2.0
"""formhp-qmadmit-1111 (B4-2 rest, review 1111): a displaced victim gives back its OWN rows only.

``_displace_fit`` sized every victim with ``_req_kv_tokens`` -- origin + output, WHOLE. That counts the
tree prefix the victim matched in, and that prefix stays in the tree when the victim leaves: the head
and the other running requests hold its rows (the same reading the KVPLATZ census calls ``shared``,
formhp_kv_elastic.census: "a prompt prefix another request holds in tree pages is counted once").
Three victims behind one 100k prefix were counted as 3 x 100k free -> ``victims_needed`` answered a k
too small -> the head was never admitted (the NO_TOKEN loop of the qmadmit finding).

Fix: ``_victims_own_rows`` sizes each victim by footprint minus ``prefix_indices`` (the matched tree
rows, no new tree walk). The prefix never counts as freed -- even when all holders leave together
(simplification; a too-large k at worst, never a too-small one). Cases:

(1) 3 victims, one shared prefix of 100000 rows, each 20000 OWN rows, head needs 50000:
    OLD sizes [120000, 120000, 120000] -> k=1; NEW sizes [20000, 20000, 20000] -> k=3.
(2) a victim WITHOUT a prefix keeps its whole-footprint size (regression, byte-for-byte).
(3) under the backup wall every victim size stays 0 as before (only the decode reserve comes free).

Mutant readings this file pins: m1 (own rows back to the full footprint) turns (1) red -- k=1 again;
m2 (wall falls back to _req_kv_tokens) turns (3) red -- the wall case counts KV rows again.
"""
from __future__ import annotations

import os
import types
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt.pdflip import d_park_runtime as DPR  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _req(rid, span, prefix=0, out=0):
    return SimpleNamespace(rid=rid, origin_input_ids=[0] * span, output_ids=[0] * out,
                           prefix_indices=[0] * prefix)


def _sched(running, waiting, avail=0, tree=None):
    sched = SimpleNamespace(
        waiting_queue=list(waiting),
        server_args=SimpleNamespace(max_running_requests=8),
        tree_cache=tree if tree is not None else SimpleNamespace(page_size=64),
        token_to_kv_pool_allocator=SimpleNamespace(available_size=lambda: avail))
    sched._add_request_to_queue = lambda req, is_retracted=False: sched.waiting_queue.append(req)
    return sched


def _fit(sched, older, running):
    """(k, basis) of the displacement fit, legacy reading (no adder view)."""
    k, young, basis, need, avail = DPR._displace_fit(sched, str(older.rid), running)
    return k, basis, young, need, avail


# ---------------------------------------------------------------------------
# (1) shared prefix: counted once, never as free -- the head needs ALL three victims, not one
# ---------------------------------------------------------------------------
def test_shared_prefix_counted_once_head_needs_all_three():
    # head: 50000 uncached rows (age 14); three younger victims share one 100000-row prefix and hold
    # 20000 own rows each. OLD: sizes [120000]*3 -> k=1. NEW: sizes [20000]*3 -> k=3 (60000 >= 50000).
    head = _req("pdflip-4-14", span=50000)
    victims = [_req("pdflip-4-%d" % n, span=120000, prefix=100000) for n in (15, 16, 17)]
    sched = _sched(victims, [head], avail=0)
    k, basis, young, need, avail = _fit(sched, head, victims)
    assert basis == "legacy" and avail == 0 and need == 50000
    assert k == 3, "own rows only: the shared 100000-row prefix must not pay for k=1"
    assert [str(r.rid) for r in young] == ["pdflip-4-17", "pdflip-4-16", "pdflip-4-15"]
    # the same numbers through victims_needed, directly (the fit's own arithmetic):
    assert DPR.victims_needed(50000, 0, DPR._victims_own_rows(victims)) == 3
    assert DPR._victims_own_rows(victims) == [20000, 20000, 20000]


def test_own_rows_helper_matches_full_footprint_without_a_prefix():
    r = _req("pdflip-4-20", span=30000, out=400)
    assert DPR._victims_own_rows([r]) == [30400]          # no prefix: the whole footprint, as before


# ---------------------------------------------------------------------------
# (2) regression: victims WITHOUT a prefix keep their old sizes (fit unchanged for them)
# ---------------------------------------------------------------------------
def test_victims_without_prefix_are_sized_as_before():
    head = _req("pdflip-4-14", span=50000)
    victims = [_req("pdflip-4-%d" % n, span=30000) for n in (15, 16, 17)]
    sched = _sched(victims, [head], avail=0)
    k, basis, _young, need, avail = _fit(sched, head, victims)
    assert basis == "legacy" and need == 50000
    # sizes [30000]*3: cum 30000, 60000 -> k=2 -- exactly what the OLD full-footprint sizes gave here
    assert k == 2


# ---------------------------------------------------------------------------
# (3) backup wall: sizes stay 0 (only the decode reserve comes free), as before
# ---------------------------------------------------------------------------
class _WallTree:
    """reported 64, payable 8 -> backup_wall_up True; deliverable falls back to reported (no class fn)."""

    def evictable_size(self):
        return 64

    def payable_evictable_size(self):
        return 8


def test_backup_wall_sizes_stay_zero():
    head = _req("pdflip-4-14", span=300)                 # need 300 > avail 64: victims ARE consulted
    victims = [_req("pdflip-4-%d" % n, span=300, prefix=100) for n in (15, 16, 17)]
    sched = _sched(victims, [head], avail=0, tree=_WallTree())
    k, basis, _young, need, avail = _fit(sched, head, victims)
    assert basis == "legacy+wall" and need == 300 and avail == 64
    # sizes [0,0,0] -> the wall never lifts over need: nobody suffices. With m2 (footprint under the
    # wall) this reads sizes [300,...] -> the first victim alone would "pay" -> k=1. The wall says NO.
    assert k is None


def test_without_the_wall_the_same_world_disposes_normally():
    # the plain stub tree carries no evictable reading -> avail 0; sizes [200]*3 -> cum 200, 400 >= 300 -> k=2
    head = _req("pdflip-4-14", span=300)
    victims = [_req("pdflip-4-%d" % n, span=300, prefix=100) for n in (15, 16, 17)]
    sched = _sched(victims, [head], avail=0)
    k, basis, _young, need, avail = _fit(sched, head, victims)
    assert basis == "legacy" and avail == 0 and need == 300
    assert k == 2


if __name__ == "__main__":
    import unittest

    unittest.main()
