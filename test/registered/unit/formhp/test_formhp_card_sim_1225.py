# SPDX-License-Identifier: Apache-2.0
"""The card for tests (``formhp_card_sim``) knows the driver's order rules: what is in order passes, and each kind of missing order is named."""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch

import formhp_card_sim as cs
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")


def test_the_values_are_the_cpus_and_the_tensors_say_cuda(monkeypatch):
    with cs.card(monkeypatch) as c:
        a = torch.arange(6.0, device="cuda").view(2, 3)
        b = torch.full((2, 3), 2.0, device=torch.device("cuda", 0))
        s = (a * b + 1)[:, 1:].sum(0)
        assert a.is_cuda and s.is_cuda and s.device.type == "cuda" and s.cpu().tolist() == [12.0, 16.0] and s.tolist() == [12.0, 16.0]
        assert float(s[0]) == 12.0 and int((a > 2).sum()) == 3
        a[0, 0] = 9.0
        assert a.cpu()[0, 0] == 9.0 and not a.cpu().is_cuda
        c.check()


def _side(ready: bool, joined: bool, held: str = "", chained: bool = True):
    """A block made on the compute stream, filled on a side stream, read on the compute stream."""
    cur, side = torch.cuda.current_stream(), torch.cuda.Stream()
    src = torch.ones(8).pin_memory()
    buf = torch.zeros(8, device="cuda")
    if ready:
        side.wait_stream(cur)
    with torch.cuda.stream(side):
        buf.copy_(src, non_blocking=True)
        ev = torch.cuda.Event()
        ev.record()
    if joined:
        cur.wait_event(ev)
    out = buf + 1 if chained else None
    if held == "record":
        buf.record_stream(side)
    return out


@pytest.mark.parametrize("ready, joined, want", [(True, True, ""), (False, True, "write of bytes [0, 32)"), (True, False, "read of bytes [0, 32)")])
def test_a_copy_on_a_side_stream_needs_both_edges(monkeypatch, ready, joined, want):
    with cs.card(monkeypatch) as c:
        assert _side(ready, joined).tolist() == [2.0] * 8
        assert bool(c.races) == bool(want) and (not want or any(want in r for r in c.races)), c.races


@pytest.mark.parametrize("held", ["", "record"])
def test_a_block_that_goes_back_while_another_stream_has_it_in_hand(monkeypatch, held):
    with cs.card(monkeypatch) as c:
        _side(True, False, held, chained=False)
        assert bool(c.races) == (not held) and (held or "is freed while" in c.races[0]), c.races


def test_the_host_may_not_write_what_a_copy_still_reads(monkeypatch):
    for wait in (True, False):
        with cs.card(monkeypatch) as c:
            src = torch.ones(8).pin_memory()
            src.to("cuda", non_blocking=True)
            if wait:
                torch.cuda.current_stream().synchronize()
            src.fill_(3.0)
            assert bool(c.races) == (not wait), c.races


def test_an_event_that_answered_yes_is_a_wait_and_one_that_said_no_is_none(monkeypatch):
    for lag, n in ((0, 0), (3, 1)):
        with cs.card(monkeypatch, lag=lag) as c:
            src = torch.ones(4).pin_memory()
            src.to("cuda", non_blocking=True)
            ev = torch.cuda.Event()
            ev.record()
            assert ev.query() == (lag == 0)
            src.fill_(0.0)
            assert len(c.races) == n, c.races


def test_two_parts_of_one_block_do_not_touch(monkeypatch):
    with cs.card(monkeypatch) as c:
        side, src = torch.cuda.Stream(), torch.ones(4).pin_memory()
        buf = torch.zeros(8, device="cuda")
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            buf[:4].copy_(src, non_blocking=True)
        buf[4:].add_(1)
        assert not c.races
        buf[3:].add_(1)
        assert len(c.races) == 1 and "write of bytes [12, 32)" in c.races[0], c.races
        torch.cuda.current_stream().wait_stream(side)
