# SPDX-License-Identifier: Apache-2.0
"""§45 FORMHP-HOSTIDLE from the card's own stamps: every RUN round carries a begin stamp (first stream op) and an end stamp + its copy into
the round's slot (before the seq word); card = end - begin, idle = begin(r) - end(r-1), classified (switch / pause / bp / rest). HostSim:
the card idles when the host consumes slower than the card works, and does not when the host keeps up."""

from __future__ import annotations

import time
import types

import pytest

torch = pytest.importorskip("torch")

from flliper.srt.speculative import formhp_round_loop as rl  # noqa: E402
from flliper.srt.speculative import formhp_round_run as rr  # noqa: E402

ROWS, BLOCK = 2, 8


@pytest.fixture(scope="module")
def L():
    return rl.lib()


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_CXXRUN_CARDSTAMP", raising=False)
    rr._STAMPS.clear()
    rr._LAST_END["ns"] = None
    yield
    rr._STAMPS.clear()


class _Card:
    """A sim card: one round = ``gpu_s`` of work, then the ring copies + the seq word (formhp_cxx_tail.ResultRing)."""

    def __init__(self, L, gpu_s):
        from flliper.srt.speculative import formhp_cxx_tail as ct

        self.ring = ct.ResultRing(block=BLOCK, ring=8, backend="mmap")
        self.drv = rl.HostSimDriver()
        self.eng = rl.Engine(self.drv, ring=8, L=L, spin_timeout_ns=int(10e9))
        self.out = torch.zeros(ROWS * BLOCK, dtype=torch.int64)
        self.commit = torch.ones(ROWS, dtype=torch.int32)
        self.bonus = torch.zeros(ROWS, dtype=torch.int32)
        self.nsl = torch.zeros(ROWS, dtype=torch.int64)
        self.gpu_s = gpu_s
        ex = self.drv.register(lambda: time.sleep(self.gpu_s))
        self.body = [rl.Op(rl.OP_GRAPH, a=ex, name="round")] + self.ring.ops(self.out, self.commit, self.bonus, self.nsl, ROWS)

    def close(self):
        self.eng.close()
        self.ring.close()


def _run(L, monkeypatch, gpu_s, host_s, rounds=24):
    got = []
    monkeypatch.setattr(rr.HOSTIDLE, "exact", lambda bs, card, idle, kind: got.append((card, idle, kind)))
    c = _Card(L, gpu_s)
    try:
        drv = rr.RunDriver(c.eng, c.ring, rows=ROWS, block=BLOCK, on_round=lambda o: time.sleep(host_s), L=L, lag=2)
        assert drv.stamps is not None and [op.name for op in drv.stamps.ops_start] == ["run.stamp.begin"]
        p = drv.install(0, c.body)
        names = [op.name for op in p.ops]
        assert names.index("run.stamp.begin") < names.index("round") < names.index("run.stamp.end") < names.index("run.stamp.copy")
        assert p.ops[-1].kind == rl.OP_WRITE64                       # the seq word stays last
        assert drv.start(0, 10, grant=rounds)
        drv.finish()
    finally:
        c.close()
    return got


def test_a_fast_host_leaves_the_card_busy(L, monkeypatch):
    got = _run(L, monkeypatch, gpu_s=0.006, host_s=0.0)
    idles = [i for _c, i, _k in got if i is not None]
    assert len(got) >= 20 and len(idles) >= 19
    cards = sorted(c for c, _i, _k in got)
    assert 5.0 <= cards[len(cards) // 2] <= 20.0                      # card = the round's work (6 ms sim; median: a shared CPU host jitters)
    assert sorted(idles)[len(idles) // 2] < 1.0                       # the host kept the queue full (median per round)


def test_a_slow_host_makes_the_card_idle_by_back_pressure(L, monkeypatch):
    got = _run(L, monkeypatch, gpu_s=0.004, host_s=0.014)
    idles = [(i, k) for _c, i, k in got if i is not None]
    tail = idles[len(idles) // 2:]                                     # after the ring filled
    assert sorted(i for i, _k in tail)[len(tail) // 2] > 5.0          # ~10 ms per round: the consumer is 10 ms slower than the card
    assert sum(1 for _i, k in tail if k == "bp") >= len(tail) // 2


def test_the_exact_line_and_the_bp_formula():
    h = rr.HostIdle()
    ln = None
    for i in range(rr.HostIdle.EVERY):
        h.exact(6, 48.0 + (i % 3), 0.5 if i % 4 else None, "bp" if i % 2 else "rest")
        ln = h.round(6, 50.0, None, 0.0, 0.0)
    assert "card_src=stamps" in ln and "card_ms=49.00" in ln
    t = types.SimpleNamespace(tag_ns=[0, 1_000_000, 4_000_000] + [0] * 13, spin_ns=5_000_000)
    assert rr.bp_wait_ms(t) == pytest.approx(2.0)                       # spin 5 ms - lag spin (4 - 1) ms


def test_the_switch_is_off(L, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_CXXRUN_CARDSTAMP", "0")
    c = _Card(L, 0.0)
    try:
        assert rr.card_stamps_for(c.eng) is None
    finally:
        c.close()
