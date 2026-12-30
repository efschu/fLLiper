# SPDX-License-Identifier: Apache-2.0
"""§43: the round-boundary pause's WAIT (the rounds in flight before it + the boundary work; the card's loss is FORMHP-SWAP-RUNCAD card_ms,
p50 ~0) is no SLOWOP and no HOSTIDLE pause term -- 230dr from 07:30: 38 of 41 SLOWOPs were ``run.pause`` with op_ms = host_ms 101-217, each
line twice."""

import inspect
import logging
import types

import pytest

from flliper.srt.speculative import formhp_round_loop as rl
from flliper.srt.speculative import formhp_round_run as rr


def _drv(ops):
    d = rr.RunDriver.__new__(rr.RunDriver)
    d.rank = 0
    d.programs = {7: types.SimpleNamespace(ops=[types.SimpleNamespace(name=n) for n in ops])}
    return d


@pytest.fixture(autouse=True)
def _thr(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_CXXRUN_SLOWOP_MS", raising=False)
    rr._SLOWOP_MS.clear()
    yield
    rr._SLOWOP_MS.clear()


def test_a_pure_pause_wait_is_counted_but_no_slowop(caplog):
    caplog.set_level(logging.INFO)
    d = _drv([rr.PAUSE_OP, "verify.seg3"])
    t = types.SimpleNamespace(program=7, slow_op=0, slow_kind=rl.OP_HOST, slow_ns=178_700_000)
    d._slowop(3981, t, 178.7)
    assert not [m for m in caplog.messages if "SLOWOP" in m]
    assert d.slow_ops == {rr.PAUSE_OP + "(wait)": [1, pytest.approx(178.7)]}


def test_what_the_other_ops_took_past_the_line_is_still_named(caplog):
    caplog.set_level(logging.INFO)
    d = _drv([rr.PAUSE_OP])
    t = types.SimpleNamespace(program=7, slow_op=0, slow_kind=rl.OP_HOST, slow_ns=100_000_000)
    d._slowop(5, t, 130.0)                                   # 30 ms of other ops beside the 100-ms wait
    msg = [m for m in caplog.messages if "SLOWOP" in m]
    assert msg and "host_ms=30.0 op=-1 kind=- name=run.pause(wait excluded)" in msg[0]


def test_each_round_is_named_once(caplog):
    caplog.set_level(logging.INFO)
    d = _drv(["verify.seg3"])
    t = types.SimpleNamespace(program=7, slow_op=0, slow_kind=rl.OP_GRAPH, slow_ns=40_000_000)
    d._slowop(9, t, 41.0)
    d._slowop(9, t, 41.0)                                    # the run end's trace of the same round
    assert sum(1 for m in caplog.messages if "SLOWOP" in m) == 1 and d.slow_ops["verify.seg3"][0] == 1


def test_hostidle_takes_the_pauses_card_loss_not_the_wait():
    h = rr.HostIdle()
    h.pause_loss(6, 32.0)                                    # the card lost 32 ms over the pause cluster
    out = None
    for _ in range(rr.HostIdle.EVERY):
        out = h.round(6, 50.5, 50.0, 0.0, 0.0)
    assert "pause_ms=0.50" in out and "rest_ms=0.00" in out
    src = inspect.getsource(rr.RunDriver)
    assert "HOSTIDLE.round(self.rows, _iss, period, _bp_ms, 0.0)" in src
    assert "HOSTIDLE.pause_loss(int(getattr(self, \"rows\", 0) or 0), max(0.0, share) * len(cl))" in src
