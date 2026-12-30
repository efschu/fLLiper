# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1224 (FORMHP-PFEXPERTS in a short pass): from 65 to 255 rows a tier's experts go through the prompt's kernel where it wins a race of such calls at the start.

16m, 24.12.2026: 26 to 30 ms of the host thread for the 5090's own experts in a pass of 65 to 300 rows, 14 to 16 in one of 301 to 1 000. The kernels' text runs on the host (test_formhp_qwen_pfexperts_1223);
how long a call takes is this test's."""
from __future__ import annotations

import itertools
import os
import re

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch

from test_formhp_qwen_pfexperts_1223 import Problem, build, err, marlin_of, px  # noqa: F401 -- fixtures

from flliper.srt import formhp_pf2b_switches as S
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")
MANY = [70, 0, 17, 1, 40, 48, 33, 5, 16, 9]


@pytest.fixture
def short(px, monkeypatch):
    PX, run = px
    monkeypatch.setattr(PX, "MIN_ROWS", 65)
    monkeypatch.setattr(PX, "WIDE_ROWS", 256)
    monkeypatch.delenv(PX.ENV_MIN, raising=False)
    return PX, run


@pytest.mark.parametrize("rows", [65, 96, 166, 255])
def test_the_kernel_computes_a_short_pass(short, rows):
    PX, _run = short
    p = Problem([min(n, rows) for n in MANY], rows=rows)
    got = PX.compute(p.x, p.arena, p.ids, p.weight, torch.empty(rows, p.K, dtype=torch.float32))
    assert err(got, p)[1] < 1.1 * err(marlin_of(p)(p.x, p.ids, p.weight), p)[1]


def test_who_computes_which_width(short, monkeypatch):
    PX, _run = short
    st = PX.PromptState
    assert not any(PX.takes(n) for n in (64, 65, 166, 255, 256, 2048))                                                  # nobody looked at the kernel
    st.ok = True
    assert [PX.takes(n) for n in (64, 65, 166, 255, 256, 2048)] == [False] * 4 + [True] * 2                             # no race of a short pass's calls: Marlin there
    st.narrow = [PX.Cell(96, 500.0, 600.0), PX.Cell(192, 620.0, 260.0)]
    assert [PX.takes(n) for n in (64, 65, 100, 135)] == [False] * 4 and all(PX.takes(n) for n in (137, 166, 255, 256))  # each width by the nearer one
    monkeypatch.setenv(PX.ENV_MIN, "256")
    assert PX.min_rows() == 256 and not PX.takes(255) and PX.takes(256)                                                 # as before
    monkeypatch.setenv(PX.ENV_MIN, "8")
    assert PX.min_rows() == 65                                                                                          # a decode window never
    monkeypatch.setenv(PX.ENV, "1")
    assert PX.takes(100) and not PX.takes(64)
    st.narrow = []
    assert not PX.takes(100) and PX.takes(2048)
    monkeypatch.setenv(PX.ENV, "0")
    assert not PX.takes(166) and not PX.takes(2048)
    assert PX.ENV_MIN in S.NAMES


def test_a_block_beside_stays_with_the_wide_passes(short):
    PX, _run = short
    st = PX.PromptState
    st.ok = st.two = True
    st.narrow, st.two_us = [PX.Cell(192, 620.0, 260.0)], (900.0, 500.0)
    assert PX.takes(200) and not PX.takes_beside(200) and PX.takes_beside(300)


def _tier(monkeypatch, p):
    from flliper.srt import formhp_construct as fc
    from flliper.srt.layers.moe import formhp_marlin_grouped as mg

    asked = []
    monkeypatch.setattr(mg, "_old_chain", lambda h, a, i, w, plan, *x: asked.append(plan.tokens) or marlin_of(p)(h, i, torch.where(i >= 0, w, torch.zeros(()))))
    return fc.MarlinTierExperts(fc.MarlinArenas({0: p.arena})), asked


def _race(monkeypatch, us):
    """The race's clock: every way runs once, in turn, then the figures."""
    from flliper.srt.layers import formhp_card_timer as T

    monkeypatch.setattr(T, "TorchCard", lambda device: None)
    alone = itertools.cycle([900.0, 400.0])                                                                             # a wide pass's race: Marlin, the new kernel
    monkeypatch.setattr(T, "launch_us", lambda fn, card, reps=0, warmup=0: next(alone))
    seq = iter(us)

    def sustained(ways, card, *, burst_s, settle_s):
        assert (burst_s, settle_s) == (0.12, 0.04)
        for w in ways:
            w()
        return next(seq)

    monkeypatch.setattr(T, "sustained_us", sustained)


def test_the_start_races_the_window_s_own_calls_and_a_short_pass_follows(short, monkeypatch, caplog):
    PX, run = short
    caplog.set_level("INFO")
    p = Problem([4] * 12, rows=60)
    tier, asked = _tier(monkeypatch, p)
    _race(monkeypatch, [(610.0, 290.0), (640.0, 300.0)])
    shares, real = [], PX.rows_as_in_operation
    monkeypatch.setattr(PX, "rows_as_in_operation", lambda n, slots, topk, hidden, share, device, seed: shares.append((n, share)) or real(n, slots, topk, hidden, share, device, seed))
    assert PX.at_construction(tier, topk=4, share=PX.HOST_SHARE, max_rows=2048, streams=True) is True
    assert re.search(r"FORMHP-PFEXPERTS a short pass's call without a pause, the thread's time or the card's: rows=96 pairs=\d+ Marlin 610 us new 290 -> NEW; rows=192 pairs=\d+ Marlin 640 us new 300 -> NEW", caplog.text)
    assert (100, 0.4) in shares and [s for s in shares if s[0] in PX.NARROW_ROWS] == [(96, 0.6), (192, 0.6)]
    assert [n for n in asked if n in PX.NARROW_ROWS] == [96, 192] and [n for n, _k in run.calls if n in PX.NARROW_ROWS] == [96, 192]          # each way once: Marlin through the old chain, the kernel through its own
    assert PX._FORCED is None
    asked.clear(), run.calls.clear()
    q = Problem([min(n, 166) for n in MANY], rows=166)
    tier, asked = _tier(monkeypatch, q)
    got = tier(0, q.x, q.ids, q.weight)
    assert run.calls == [(166, 4)] and asked == [] and got.dtype == torch.float32 and err(got, q)[1] < 0.05
    tier(0, q.x[:64], q.ids[:64], q.weight[:64])
    monkeypatch.setenv(PX.ENV_MIN, "256")
    tier(0, q.x, q.ids, q.weight)
    assert asked == [64, 166] and len(run.calls) == 1


def test_a_partner_card_is_asked_with_its_own_share(short, monkeypatch):
    PX, _run = short
    p = Problem([4] * 12, rows=60)
    tier, _asked = _tier(monkeypatch, p)
    _race(monkeypatch, [(300.0, 610.0), (640.0, 300.0)])
    shares, real = [], PX.rows_as_in_operation
    monkeypatch.setattr(PX, "rows_as_in_operation", lambda n, slots, topk, hidden, share, device, seed: shares.append((n, share)) or real(n, slots, topk, hidden, share, device, seed))
    PX.at_construction(tier, topk=4, share=PX.PEER_SHARE, max_rows=2048)
    assert [s for s in shares if s[0] in PX.NARROW_ROWS] == [(96, 0.16), (192, 0.16)] and not PX.takes(100) and PX.takes(200)


@pytest.mark.parametrize("what", ["the self-test", "the race", "no figure"])
def test_a_look_that_fails_leaves_the_short_pass_to_marlin(short, monkeypatch, caplog, what):
    PX, run = short
    caplog.set_level("INFO", logger=PX.logger.name)
    p = Problem([4] * 12, rows=60)
    tier, _asked = _tier(monkeypatch, p)
    _race(monkeypatch, [(None, 300.0), (None, None)] if what == "no figure" else [(610.0, 290.0)] * 2)
    if what == "the self-test":
        real = PX.selftest
        monkeypatch.setattr(PX, "selftest", lambda *a: (False, "a planted fault") if a[-1] == PX.NARROW_TEST_ROWS else real(*a))
    if what == "the race":
        monkeypatch.setattr(PX, "race_narrow", lambda *a, **k: 1 / 0)
    assert PX.at_construction(tier, topk=4, share=PX.HOST_SHARE, max_rows=2048, streams=True) is True
    assert not PX.takes(166) and PX.takes(2048) and PX._FORCED is None and "-> Marlin" in caplog.text


def test_a_way_that_raises_leaves_nothing_forced(short, monkeypatch):
    PX, _run = short
    with pytest.raises(ZeroDivisionError):
        with PX._only(True):
            assert PX.takes(65) and not PX.takes(64)
            1 / 0
    assert PX._FORCED is None and not PX.takes(65)
