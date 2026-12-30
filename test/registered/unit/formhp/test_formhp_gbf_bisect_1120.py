# SPDX-License-Identifier: Apache-2.0
"""formhp-gbf-1120: ``HostKvElastic.give_back_fit`` finds its level by bisection.

P2B93 (1a8532fc66), 8 sessions: the hand-back gate's ``room-phase2`` -- the scheduler thread's stretch of ``room()``'s second phase,
ahead of the decode's wait -- took a median of 552 ms (p90 610) 41 times in 195 s; the slow-iteration dumps stand in
``give_back_fit -> alias_returning_bytes``. The search walked down level by level (up to 24 levels, 67 -> 91 rows) and asked
``alias_returning_bytes`` (every allocation's plan against its hold, in Python) at each of them.

Pinned: the bisection returns exactly what the walk returns -- over every budget, with and without an alias hold, for uneven level costs --
and asks about log2(levels) levels instead of all of them."""

import math
import os
import random

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

MIB = 1 << 20
LEVEL = int(48 * 2.6367 * MIB)
BOOT = 175


class _Arena:
    """Uneven level costs (a level maps between 0.4 and 1.6 of the mean) and, with ``alias``, a hold that covers part of every level."""

    slots_boot = BOOT
    rows_on = BOOT

    def __init__(self, seed, alias):
        rnd = random.Random(seed)
        self.cost = [int(LEVEL * rnd.uniform(0.4, 1.6)) for _ in range(BOOT + 1)]
        self.hold = [int(c * rnd.uniform(0.0, 0.9)) if alias else 0 for c in self.cost]
        self.pre = [0]
        self.hpre = [0]
        for c, h in zip(self.cost, self.hold):
            self.pre.append(self.pre[-1] + c)
            self.hpre.append(self.hpre[-1] + h)
        self.alias = alias
        self.alias_calls = 0
        self.k_now = 0

    def mapped(self, k):
        return self.pre[int(k)]

    def freed(self, k):
        return (BOOT - int(k)) * LEVEL

    def alias_held_bytes(self):
        return (self.hpre[BOOT] - self.hpre[self.k_now]) if self.alias else 0

    def alias_returning_bytes(self, k):
        self.alias_calls += 1
        return self.hpre[int(k)] - self.hpre[self.k_now]      # the hold's bytes the plan of level k covers again


class _Kv:
    def __init__(self, need):
        self._need = need

    def need(self, tokens, boot):
        return self._need


def _ex(seed, alias, kv_need_mib=900, transient_mib=3000):
    ex = ke.HostKvElastic.__new__(ke.HostKvElastic)
    ex.arena, ex.kv, ex.gdn = _Arena(seed, alias), _Kv(kv_need_mib * MIB), None
    ex.tokens, ex.boot_tokens, ex._k_cache = 131072, 59776, {}
    ex.transient = transient_mib * MIB
    ex.k = ke.slots_for_stage(kv_need_mib * MIB + transient_mib * MIB, ex.arena.freed, ex.arena.slots_boot)
    ex.arena.k_now = int(ex.k)
    ex.counters = {}
    return ex


def _ask(ex, want, budget, monkeypatch, bisect):
    monkeypatch.setenv("FLLIPER_FORMHP_GBF_BSEARCH", "1" if bisect else "0")
    ex.__dict__.pop("_gbf_memo", None)
    ex.arena.alias_calls = 0
    return ex.give_back_fit(want, budget), ex.arena.alias_calls


@pytest.mark.parametrize("alias", [False, True])
def test_the_bisection_returns_the_walks_level_over_every_budget(monkeypatch, alias):
    monkeypatch.setattr(ke, "roomalias_on", lambda: True)
    n = 0
    for seed in range(6):
        ex = _ex(seed, alias)
        levels = BOOT - int(ex.k)                              # ~23 levels between the rows of now and the boot rows
        assert levels >= 16
        for want_mib in (0, 300, 1100, 2900):
            for budget_mib in list(range(-300, 5200, 41)) + [10 ** 6]:
                walk, _n = _ask(ex, want_mib * MIB, budget_mib * MIB, monkeypatch, bisect=False)
                bis, _m = _ask(ex, want_mib * MIB, budget_mib * MIB, monkeypatch, bisect=True)
                assert walk == bis, (seed, alias, want_mib, budget_mib, walk, bis)
                n += 1
    assert n > 3000


def test_the_bisection_asks_about_log2_of_the_levels_not_all_of_them(monkeypatch):
    monkeypatch.setattr(ke, "roomalias_on", lambda: True)
    ex = _ex(seed=1, alias=True)
    levels = BOOT - int(ex.k)
    budget = 2 * LEVEL                                         # only the two lowest levels fit: the walk comes down through all the others
    walk, n_walk = _ask(ex, 0, budget, monkeypatch, bisect=False)
    bis, n_bis = _ask(ex, 0, budget, monkeypatch, bisect=True)
    assert walk == bis and walk < ex.transient                 # a level was found, the same one
    assert n_bis <= math.ceil(math.log2(levels)) + 2, (n_bis, levels)
    assert n_walk >= 3 * n_bis and n_walk >= levels // 2, (n_walk, n_bis, levels)   # the walk asked ``alias_returning_bytes`` at (nearly) every level on its way down
    st = ex.__dict__["gbf_stats"]
    assert st["n"] == 2 and 16 <= st["levels"] // 2 <= levels and st["probes"] >= n_bis + n_walk     # the search clocks itself (both ways): levels in range, levels asked


def test_a_give_back_that_fits_nothing_is_still_remembered(monkeypatch):
    monkeypatch.setattr(ke, "roomalias_on", lambda: True)
    ex = _ex(seed=2, alias=False)
    monkeypatch.setenv("FLLIPER_FORMHP_GBF_BSEARCH", "1")
    assert ex.give_back_fit(0, 1 * MIB) == ex.transient        # no level costs so little
    assert ex.__dict__.get("_gbf_memo") is not None and ex.gbf_walks_refused == 1
    assert ex.give_back_fit(0, 1 * MIB) == ex.transient and ex.gbf_memo_hits == 1
