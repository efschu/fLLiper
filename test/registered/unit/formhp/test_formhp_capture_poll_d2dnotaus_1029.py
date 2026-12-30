# SPDX-License-Identifier: Apache-2.0
"""formhp-d2dnotaus-1029: the boot self-test captures never meet the barlink watchdog's status copy. CPU only.

formb198 (4c40b0591, boot_..._1029_232207 / _232511 / _232813): with FLLIPER_FORMHP_PEER_ORDER=0 (alone, or with the other d2d
Notaus switches) TP0 died in construct_rank:
  TP0 Bar1AbortPollDisarmed: W113 the status copy raised AcceleratorError: CUDA error: operation not permitted when
           stream is capturing
  TP0 FORMHP-EXPREC role=host card=5090 phase=prefill arith=w4a4 selftest=FAILED(AcceleratorError: CUDA error: operation
           failed due to a previous error during capture) -> ExprecSelftestFailed
Root: ``formhp_exprec.selftest`` captured its replay with ``torch.cuda.graph(graph, stream=stream)`` -- torch's default
``capture_error_mode="global"`` -- and outside ``barlink_abort_gate.pause_polling()``. Under a global capture CUDA forbids the
watchdog thread's copy (10 ms cadence) and invalidates the capture. The default boot survives only because the PEER-ORDER probe's
gather A (``run_boot_probe``, right after ``attach_card``) holds the peers until TP0's self-test is done; PEER_ORDER=0 (and
KERNEL_NO_READBACK=0, status SKIPPED) skip every gather, the peers run ahead into their own self-tests and captures, and TP0's
capture window meets the watchdog's tick. ``formhp_fp8_autotune.graph_time_us`` (load time, every boot) had the same shape.

The fake below is CUDA's rule at API level: while a capture is open in mode "global", a CUDA call from ANY other thread raises
"operation not permitted when stream is capturing" and invalidates the capture, whose end then raises "operation failed due to a
previous error during capture"; mode "thread_local" restricts only the capturing thread. One watchdog pass fires inside every
capture (the formb198 timing, made deterministic).
"""

from __future__ import annotations

import contextlib
import dataclasses
import os
import threading
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt.distributed.device_communicators import barlink_abort_gate as gate  # noqa: E402
from flliper.srt.layers.moe import formhp_exprec as xp  # noqa: E402
from flliper.srt.layers.moe import formhp_marlin_grouped as mg  # noqa: E402  (imported before the fixture patches torch.cuda)
from flliper.srt.layers.quantization import formhp_fp8_autotune as at  # noqa: E402

NOT_PERMITTED = "CUDA error: operation not permitted when stream is capturing"
PREVIOUS = "CUDA error: operation failed due to a previous error during capture"


class _CaptureRule:
    """One process's CUDA capture state + the watchdog's status copy as a registered barlink transport."""

    def __init__(self):
        self.open = None  # {"mode", "thread", "invalid"}
        self.captures = []  # one record per capture: mode, whether the poll was paused at capture begin
        self.polls = 0

    # the watchdog's status copy (barlink_bar1.poll_status_word's copy_ + event wait)
    def poll_status_word(self):
        self.polls += 1
        cap = self.open
        if cap is not None and cap["mode"] == "global" and cap["thread"] != threading.get_ident():
            cap["invalid"] = True
            raise RuntimeError(NOT_PERMITTED)
        return False

    @contextlib.contextmanager
    def graph(self, g, pool=None, stream=None, capture_error_mode="global"):
        self.captures.append({"mode": capture_error_mode, "paused": gate.polling_paused()})
        self.open = {"mode": capture_error_mode, "thread": threading.get_ident(), "invalid": False}
        try:
            t = threading.Thread(target=gate.poll_status_words, name="barlink-peer-watchdog")
            t.start()
            t.join(5.0)
            yield
        finally:
            cap, self.open = self.open, None
        if cap["invalid"]:
            raise RuntimeError(PREVIOUS)


class _Event:
    def __init__(self, *a, **k):
        pass

    def record(self, *a, **k):
        pass

    def synchronize(self):
        pass

    def elapsed_time(self, other):
        return 1.0


@pytest.fixture
def rule(monkeypatch):
    gate.reset_for_test()
    gate.rearm_gate()
    monkeypatch.delenv(gate.ENV_ENABLE, raising=False)
    r = _CaptureRule()
    gate.register(r)
    stream = types.SimpleNamespace(wait_stream=lambda s: None)
    monkeypatch.setattr(torch.cuda, "graph", r.graph)
    monkeypatch.setattr(torch.cuda, "CUDAGraph", lambda: types.SimpleNamespace(replay=lambda: None))
    monkeypatch.setattr(torch.cuda, "Stream", lambda *a, **k: stream)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a, **k: stream)
    monkeypatch.setattr(torch.cuda, "stream", lambda s: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
    monkeypatch.setattr(torch.cuda, "Event", _Event)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    yield r
    gate.reset_for_test()
    gate.rearm_gate()


# ---------------------------------------------------------------------------------------------------------------------
# the fake is not vacuous: it reproduces formb198 TP0 line for line
# ---------------------------------------------------------------------------------------------------------------------
def test_the_rule_reproduces_the_formb198_pair(rule):
    with pytest.raises(RuntimeError, match="previous error during capture"):
        with torch.cuda.graph(torch.cuda.CUDAGraph(), stream=torch.cuda.Stream()):
            pass
    assert rule.polls == 1
    assert gate.gate_disarmed() is not None and NOT_PERMITTED in gate.gate_disarmed()


def test_the_rule_lets_a_thread_local_capture_and_a_paused_poll_through(rule):
    with torch.cuda.graph(torch.cuda.CUDAGraph(), capture_error_mode="thread_local"):
        pass
    with gate.pause_polling():
        with torch.cuda.graph(torch.cuda.CUDAGraph()):
            pass
    assert gate.gate_disarmed() is None


# ---------------------------------------------------------------------------------------------------------------------
# formhp_exprec: the boot's exact failing call
# ---------------------------------------------------------------------------------------------------------------------
def _t():
    return torch.zeros(2)


@dataclasses.dataclass
class _Sub:
    num_experts: int = 6
    hidden: int = 16
    w13: torch.Tensor = dataclasses.field(default_factory=_t)
    s13: torch.Tensor = dataclasses.field(default_factory=_t)
    w2: torch.Tensor = dataclasses.field(default_factory=_t)
    s2: torch.Tensor = dataclasses.field(default_factory=_t)
    gs13: torch.Tensor = dataclasses.field(default_factory=_t)
    gs2: torch.Tensor = dataclasses.field(default_factory=_t)
    gs13_f32: object = None
    gs2_f32: object = None


def _chain(x, sub, slots, w, arith=None, **_k):
    return x.float() * 2.0 + 1.0


@pytest.fixture
def exprec_cpu(monkeypatch, rule):
    sub = _Sub()
    monkeypatch.setattr(xp, "_sample_block", lambda block, n: (sub, list(range(n))))
    monkeypatch.setattr(xp, "run_chain", _chain)
    monkeypatch.setattr(xp, "_check_block", lambda block, device: (sub.num_experts, sub.hidden, 64))        # (what the real run_chain asks of a block first, and the start before it)
    monkeypatch.setattr(xp, "sim_run", _chain)
    monkeypatch.setattr(xp, "reference", _chain)
    monkeypatch.setattr(mg, "marlin_masked_moe", lambda x, sub, slots, w, **k: _chain(x, sub, slots, w))
    monkeypatch.setenv(xp.PF_FP4_ENV, "0")
    return rule


def test_exprec_selftest_capture_survives_the_watchdog_tick(exprec_cpu):
    """RED before the fix: RuntimeError(previous error during capture) out of the capture, the gate disarmed by W113."""
    ok, why, nums = xp.selftest(object(), torch.device("cpu"), xp.W4A4, T=8)
    assert (ok, why) == (True, "ok")
    assert nums["graph_bit_equal"] == 1.0
    assert gate.gate_disarmed() is None, gate.gate_disarmed()


def test_exprec_capture_is_thread_local_and_inside_the_exclusion(exprec_cpu):
    """Mutant guard (danger direction: the capture global again / outside pause_polling). Both pinned: thread_local keeps ANY other
    thread's CUDA call (the CPU-PLACE / PFCPP background threads too) from invalidating it, the exclusion keeps the watchdog's read
    out and waits for a pass already in flight."""
    xp.selftest(object(), torch.device("cpu"), xp.W4A4, T=8)
    assert exprec_cpu.captures == [{"mode": "thread_local", "paused": True}]


def test_attach_card_does_not_stop_the_boot(exprec_cpu, monkeypatch):
    """construct_rank -> attach_card(host, 5090): prefill w4a4 self-tested, decode Marlin -- no ExprecSelftestFailed."""
    # formhp-prec12-1030: the 5090 arena is w4a16 by default (nothing to self-test); "follow" = the w4a4 chain this test is about
    monkeypatch.setenv(xp.ARENA_5090_PREFILL_ENV, "follow")
    # 3fc356a83 (the rule experts W4A16): the card's own prefill default is w4a16 too, so "follow" needs w4a4 asked for
    monkeypatch.setenv(xp.ENV[(xp.CARD_5090, xp.PREFILL)], "w4a4")
    monkeypatch.setattr(xp, "card_of", lambda dev: xp.CARD_5090)
    monkeypatch.setattr(xp, "_dev_index", lambda dev: 0)
    monkeypatch.setattr(xp, "lib", lambda: types.SimpleNamespace(formhp_exprec_device_supported=lambda i: 1))
    arenas = types.SimpleNamespace(blocks={0: object()})
    lines = []
    res = xp.attach_card(arenas, torch.device("cpu"), "host", emit=lines.append)
    assert res == {xp.DECODE: xp.W4A16, xp.PREFILL: xp.W4A4}
    assert any("selftest=PASSED" in s for s in lines), lines


# ---------------------------------------------------------------------------------------------------------------------
# formhp_fp8_autotune.graph_time_us: same shape, load time of every boot
# ---------------------------------------------------------------------------------------------------------------------
def test_fp8_autotune_graph_timer_survives_the_watchdog_tick(rule):
    us = at.graph_time_us(lambda: None, reps=2, iters=4)
    assert us == pytest.approx(1000.0 / 8)
    assert rule.captures == [{"mode": "thread_local", "paused": True}]
    assert gate.gate_disarmed() is None, gate.gate_disarmed()


# ---------------------------------------------------------------------------------------------------------------------
# FORMHP-ZC-FOLD with its switch off is OFF, not a failed self-test
# ---------------------------------------------------------------------------------------------------------------------
def test_zc_fold_off_is_named_off_not_failed():
    from flliper.srt.formhp_peer_graph import zc_fold_line

    lvl, text = zc_fold_line(False, "off (FLLIPER_FORMHP_ZC_FOLD=0)", 2, 1, enabled=False)
    assert lvl == "info" and text.startswith("FORMHP-ZC-FOLD OFF rank 2 seat 1") and "FAILED" not in text
    lvl, text = zc_fold_line(False, "bit 3 differs", 1, 0, enabled=True)
    assert lvl == "warning" and "self-test FAILED -> zero_ + combine + add_" in text
    lvl, text = zc_fold_line(True, "4 cases bit-identical", 1, 0, enabled=True)
    assert lvl == "info" and "self-test PASSED" in text
