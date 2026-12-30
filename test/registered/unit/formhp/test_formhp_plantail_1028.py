# SPDX-License-Identifier: Apache-2.0
"""formhp-plantail-1028: the 3080 step of the swap plan counts its cap rejects in one numpy pass. CPU only.

formb156 (72410cec5) FORMHP-SWAP-DIR plan_ms p50 24.1 / p90 52.2 / max 161.4 ms (n=1577) on the scheduler thread (PREWAIT, in the
decode round's length wait: what outlasts the card's wait lengthens the round). bench_formhp_schedcpu_1028 (48 x 512, the real
size): plan_programs 11.4 ms, of it the take loop ~2/3 (cProfile); the 3080 step ranked 2441 candidates, took 192 (96 per 3080)
and walked the other ~2250 as one ``take_raw`` call each, all of them a ``cap`` reject.

Pinned:
  * repro: the plan makes far fewer per-candidate calls (before: one per ranked candidate of the 3080 step);
  * exact: the same programs, the same deferred count, the same gate counters as the per-candidate path (switch off);
  * a taken expert in the tail is no count (the per-candidate rule), a candidate without a capped destination is decided per
    candidate.
"""

from __future__ import annotations

import copy
import os
import sys
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))

import bench_formhp_schedcpu_1028 as B  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as sc  # noqa: E402

pytest.importorskip("flliper.srt.layers.moe.formhp_plan_cpp")


def _plan(monkeypatch, tail: bool, ladder: bool):
    monkeypatch.setenv("FLLIPER_FORMHP_PLAN_PEER_TAIL", "1" if tail else "0")
    ex0, vic = B.world()
    ex = copy.deepcopy(ex0)
    ex.kv_ahead = (lambda: vic) if ladder else None
    ex._busy_layers = lambda *a: (np.ones(B.L, bool), np.ones(B.L, bool))
    r = ex.plan_programs()
    return ex, r


def _sig(r):
    chosen = r[0]
    progs = [(p.layer, tuple(sorted(map(tuple, getattr(p, "moves", []) or []))) if hasattr(p, "moves") else repr(p))
             for p in chosen]
    return progs, r[1:]


@pytest.mark.parametrize("ladder", [False, True])
def test_repro_bench_the_3080_step_walks_no_cap_reject_one_by_one(monkeypatch, ladder):
    ex, _r = _plan(monkeypatch, tail=True, ladder=ladder)
    assert ex.peer_ranked > 2000
    assert ex.peer_tail > 1500, ex.peer_tail
    assert ex.take_calls < ex.host_ranked + 600, (ex.take_calls, ex.host_ranked, ex.peer_ranked)


@pytest.mark.parametrize("ladder", [False, True])
def test_exact_same_programs_deferred_and_gates_as_per_candidate(monkeypatch, ladder):
    ex_a, r_a = _plan(monkeypatch, tail=True, ladder=ladder)
    ex_b, r_b = _plan(monkeypatch, tail=False, ladder=ladder)
    assert ex_b.peer_tail == 0 and ex_b.take_calls > ex_a.take_calls
    assert [repr(p) for p in r_a[0]] == [repr(p) for p in r_b[0]]
    assert r_a[1:] == r_b[1:]
    assert dict(ex_a.gated) == dict(ex_b.gated)


def _batch(rows):
    a = np.array(rows, dtype=[("kind", "i4"), ("c", "i4"), ("v", "i4"), ("w", "i4"), ("vf", "i4")])
    return SimpleNamespace(_arr=a)


@pytest.fixture(autouse=True)
def _no_noise_margin(monkeypatch):
    # formhp-lfunoise-1028: this file counts the 3080 step's ranked candidates on synthetic heat; the noise margin would rank
    # fewer of them (that is its purpose, pinned in test_formhp_lfunoise_1028) -- the walk is tested on the plain pair test
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_LFU_NOISE_Z", "0")


def test_tail_counts_only_untaken_and_defers_to_per_candidate_without_a_capped_destination():
    tabs = SimpleNamespace(tier_of=np.zeros((4, 16), dtype=np.int8))
    into = {sc.TIER_HOST: 0, sc.TIER_PEER1: 0, sc.TIER_PEER2: 0}
    b = _batch([(0, 1, 2, -1, sc.TIER_PEER1), (0, 3, 4, -1, sc.TIER_PEER2), (0, 5, 6, -1, sc.TIER_PEER1)])
    assert sc._capped_tail(b, [0, 1, 1], [0, 1, 2], 0, {1: {6}}, into, tabs) == 2  # (1, 5/6): 6 taken -> no count
    assert sc._capped_tail(b, [0, 1, 1], [0, 1, 2], 1, {}, into, tabs) == 2
    cpu_dest = _batch([(0, 1, 2, -1, sc.TIER_CPU)])
    assert sc._capped_tail(cpu_dest, [0], [0], 0, {}, into, tabs) is None
