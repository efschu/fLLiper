# SPDX-License-Identifier: Apache-2.0
"""formhp-prio-entkoppeln-1104: the decode graphs' high-priority capture stream hangs only on FLLIPER_FORMHP_PDCONC_PRIO, not
on the pdconc kill switch FLLIPER_FORMHP_PDCONC.

Finding (D3 builder, d3dense_1104_tools/dc_eval.py on 230bq vs 230bs, same image): with PDCONC=0 the DENSECLOCK segment hc_comb
(no kernel: qwen4_exp.py dense_mark("hc_comb") on the HcPending path) went from 0.4-1.1 us to 26.6 us per layer -- the FORMHP-L2PF
fork at each window's end (formhp_l2pf.after_window, a default-priority side stream inside the captured verify graph) then sat
in front of the next layer: 230bq logs "decode graphs captured on a HIGH-priority stream priority=-3", 230bs none.

(1) prio_on() is True under PDCONC=0 (mutant "prio bound to PDCONC again" -> red); PRIO=0 still switches it off.
(2) capture_stream(0) inside the decode runner's scope returns the priority stream (since 23.12.2026 one below the greatest, which its branches have) under PDCONC=0; outside the scope
    (prefill graphs) and on a peer rank it stays None; the green decode partition is never used without the gate.
(3) DANGER DIRECTION (prefill-first must not soften): PDCONC=0 + PRIO=1 -> the decode_turn gate is not active -- the chunks of a
    long read with seats decoding run back to back, decode_turn never holds, deadline / side / green / routed stay off.
CPU only, CUDA_VISIBLE_DEVICES= (torch.cuda.Stream replaced by a stand-in)."""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import formhp_pdconc as P  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import test_formhp_pdconc_1029 as T0  # noqa: E402  (the stand-in scheduler drive + deterministic seats)


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for k in list(os.environ):
        if k.startswith("FLLIPER_FORMHP_PDCONC"):
            monkeypatch.delenv(k, raising=False)
    P.reset_for_tests()
    P._prio_named[0] = False
    yield
    P.reset_for_tests()
    P._prio_named[0] = False


class _FakeStream:
    made: list = []

    @staticmethod
    def priority_range():
        return (0, -3)  # the 5090's range (230bq: least=0 greatest=-3)

    def __init__(self, priority=0):
        _FakeStream.made.append(priority)
        self.priority = priority


@pytest.fixture
def fake_stream(monkeypatch):
    _FakeStream.made = []
    monkeypatch.setattr(torch.cuda, "Stream", _FakeStream)
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    return _FakeStream


def test_prio_on_does_not_hang_on_pdconc(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PDCONC", "0")
    assert not P.on()
    assert P.prio_on()  # mutant "prio bound to PDCONC again" -> False here
    monkeypatch.setenv("FLLIPER_FORMHP_PDCONC_PRIO", "0")
    assert not P.prio_on()  # its own switch still works
    monkeypatch.setenv("FLLIPER_FORMHP_PDCONC", "1")
    assert not P.prio_on()
    monkeypatch.delenv("FLLIPER_FORMHP_PDCONC_PRIO")
    assert P.prio_on()


def test_decode_capture_takes_the_priority_stream_with_pdconc_off(monkeypatch, fake_stream):
    monkeypatch.setenv("FLLIPER_FORMHP_PDCONC", "0")
    assert P.capture_stream(0) is None and fake_stream.made == []  # prefill / other capture on rank 0: the stock stream
    with P.decode_capture_scope():
        s = P.capture_stream(0)
        assert isinstance(s, _FakeStream) and s.priority == -2 and fake_stream.made == [-2]  # one below the round's branches (qwen-v100-1223)
        assert P.capture_stream(1) is None  # a peer keeps the stock stream
    assert not P.in_decode_capture()


def test_no_green_partition_without_the_gate(monkeypatch, fake_stream):
    """GREEN_DECODE=1 would capture the decode graphs in a partition -- only while the pdconc side path is up (on()); with
    PDCONC=0 the decode graph is on the whole card, priority stream."""
    monkeypatch.setenv("FLLIPER_FORMHP_PDCONC", "0")
    monkeypatch.setenv("FLLIPER_FORMHP_PDCONC_GREEN_DECODE", "1")
    P.set_side_ready(lambda: (True, "stand-in"))
    try:
        assert not P.green_decode_on() and not P.side_ready()[0]
        with P.decode_capture_scope():
            s = P.capture_stream(0)
        assert isinstance(s, _FakeStream) and s.priority == -2
    finally:
        P.set_side_ready(lambda: (False, "stage 1b (lane + thread safety + side thread) not wired"))


def test_prio_line_names_the_gate_state(monkeypatch, fake_stream, caplog):
    monkeypatch.setenv("FLLIPER_FORMHP_PDCONC", "0")
    caplog.set_level("INFO", logger=P.logger.name)
    with P.decode_capture_scope():
        P.capture_stream(0)
    msg = " ".join(r.getMessage() for r in caplog.records)
    assert "decode graphs captured on a HIGH-priority stream priority=-2" in msg and "pdconc gate=off" in msg


def test_danger_direction_no_decode_turn_gate_with_pdconc_off_and_prio_on(monkeypatch):
    """Prefill-first stays prefill-first: PDCONC=0 + PRIO=1, a 3-chunk read (beside rule: 3 x 16384 > kReadAlone) with two
    seats decoding -> the chunks run back to back, decode_turn never holds, no deadline / side / green / routed path."""
    monkeypatch.setenv("FLLIPER_FORMHP_PDCONC", "0")
    monkeypatch.setenv("FLLIPER_FORMHP_PDCONC_PRIO", "1")
    assert P.prio_on() and not P.on()
    assert not P.deadline_on() and not P.side_on() and not P.green_on() and not P.routed_on() and not P.side_ready()[0]
    held = []
    real = P.decode_turn

    def spy(sched, rb, lb=None):
        r = real(sched, rb, lb)
        held.append(r)
        return r

    monkeypatch.setattr(P, "decode_turn", spy)
    kinds, _, _ = T0.drive(total=3 * 16384, width=16384, seats=[T0.Seat(1), T0.Seat(2)])
    assert kinds.startswith("PPP"), kinds  # no decode round between the chunks
    assert held and not any(held)  # the gate was asked every pass and held none
    # the reference: the same drive with the gate on interleaves decode turns (Basalt) -- the spy sees holds there
    monkeypatch.delenv("FLLIPER_FORMHP_PDCONC")
    held.clear()
    P.reset_for_tests()
    kinds_on, _, _ = T0.drive(total=3 * 16384, width=16384, seats=[T0.Seat(1), T0.Seat(2)])
    assert "PD" in kinds_on and any(held)
