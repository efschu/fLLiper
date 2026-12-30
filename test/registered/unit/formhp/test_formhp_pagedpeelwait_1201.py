# SPDX-License-Identifier: Apache-2.0
"""formhp-pagedpeelwait-1201 (452): a failed paged extend peels again for a bounded time before the KV elastic's relief grows the pinned KV.

Z1E77 01.12., a 1 008 559-token prefill behind a 786k session: "peeling further delivered 4800 tokens and the retry did not help",
"FORMHP-KVELASTIC RELIEF 1114112->1376256", "FORMHP-KV-HOSTSTAGE REFUSED need 2928.0 MiB ... cuMemCreate(host NUMA 2 MiB) failed", "Prefill
out of memory", the pass deferred -- and the next pass, the same second: "peeling further delivered 159360 tokens and the retry SUCCEEDED"."""

import types

import pytest

from flliper.srt.mem_cache import common as C


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.delenv(C.PAGED_PEEL_WAIT_ENV, raising=False)
    C.PAGED_PEEL_STATS.update(waits=0, rounds=0, delivered=0, saved_reliefs=0)


class World:
    """A pool whose evictions land later: ``lands`` = tokens that become payable at each peel round."""

    def __init__(self, monkeypatch, lands, need, alone=True):
        self.lands, self.payable, self.need, self.rounds, self.t, self.sleeps = list(lands), 0, int(need), 0, 0.0, []
        monkeypatch.setattr(C, "confiscation_peel_rank_alone", lambda tree: alone)
        monkeypatch.setattr(C, "payable_size", lambda allocator: self.payable)
        monkeypatch.setattr(C, "_flush_deferred_frees", lambda allocator: 0)
        monkeypatch.setattr(C, "_evict_past_confiscation", self.peel)

    def peel(self, tree, allocator, short, rank_alone_ok=False):
        assert rank_alone_ok is True and short == max(1, self.need - self.payable)
        g = self.lands[self.rounds] if self.rounds < len(self.lands) else 0
        self.rounds += 1
        self.payable += g
        return g

    def attempt(self):
        return "rows" if self.payable >= self.need else None

    def sleep(self, s):
        self.sleeps.append(s)
        self.t += s

    def run(self, **kw):
        return C.peel_while_evictions_land("tree", "alloc", self.need, self.attempt, sleep=self.sleep, clock=lambda: self.t, **kw)


def test_452_the_measured_case_the_cache_is_payable_a_few_ms_later(monkeypatch):
    w = World(monkeypatch, [0, 0, 4800, 0, 159360, 90000], need=245760)
    out, got, rounds = w.run()
    assert out == "rows" and got == 4800 + 159360 + 90000 and rounds == 6       # no relief: nothing grows
    assert w.sleeps == [C.PAGED_PEEL_STEP_S] * 6
    assert C.PAGED_PEEL_STATS == {"waits": 1, "rounds": 6, "delivered": 254160, "saved_reliefs": 1}


def test_452_nothing_lands_in_time_and_the_relief_decides_as_before(monkeypatch):
    w = World(monkeypatch, [0] * 100, need=245760)
    out, got, rounds = w.run()
    assert out is None and got == 0 and rounds == 30                            # 300 ms in steps of 10 ms, then the old way
    assert C.PAGED_PEEL_STATS["saved_reliefs"] == 0
    w2 = World(monkeypatch, [1000] * 100, need=245760)                          # it delivers, but never enough in the time
    out, got, rounds = w2.run()
    assert out is None and got == 30000 and rounds == 30


def test_452_the_switch_and_a_tree_with_replicas_wait_for_nothing(monkeypatch):
    w = World(monkeypatch, [245760], need=245760)
    monkeypatch.setenv(C.PAGED_PEEL_WAIT_ENV, "0")
    assert w.run() == (None, 0, 0) and w.rounds == 0
    monkeypatch.delenv(C.PAGED_PEEL_WAIT_ENV)
    w3 = World(monkeypatch, [245760], need=245760, alone=False)                  # not this rank's own tree: a rank-local wait splits replicas
    assert w3.run() == (None, 0, 0) and w3.rounds == 0
    assert C.PAGED_PEEL_STATS["waits"] == 0


def test_452_a_peel_that_raises_ends_the_wait(monkeypatch):
    w = World(monkeypatch, [0], need=100)

    def boom(*a, **k):
        raise RuntimeError("tree busy")

    monkeypatch.setattr(C, "_evict_past_confiscation", boom)
    assert w.run() == (None, 0, 1)


def test_452_the_time_follows_its_switch(monkeypatch):
    assert C.paged_peel_wait_s() == 0.3
    monkeypatch.setenv(C.PAGED_PEEL_WAIT_ENV, "50")
    assert C.paged_peel_wait_s() == 0.05
    monkeypatch.setenv(C.PAGED_PEEL_WAIT_ENV, "lang")
    assert C.paged_peel_wait_s() == 0.3
    monkeypatch.setenv(C.PAGED_PEEL_WAIT_ENV, "60000")
    assert C.paged_peel_wait_s() == 5.0


def test_452_the_paged_extend_asks_it_between_its_own_peel_and_the_relief():
    import inspect

    src = inspect.getsource(C.alloc_paged_token_slots_extend)
    a, b, c = src.index("_evict_past_confiscation(tree_cache, allocator, short, rank_alone_ok=True)"), src.index("peel_while_evictions_land("), src.index("_attempt_extend_relief(")
    assert a < b < c
