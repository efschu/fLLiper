# SPDX-License-Identifier: Apache-2.0
"""formhp-gatheroob-1107: boot 230v6b (gpucore.823) died in a device assert of at::gather (8-byte elements, int64 index, a 3-element source
broadcast over 160960 lanes, loaded index 517). The guard queues a DEVICE range check before each gather (no host sync, never beside a capture) that writes
the caller id and the offending values into a pinned host row; a plain host read names the site. Pinned (CPU; ``DEVICE_TYPES`` is widened to cpu so the
torch twin of the row runs without a card, the Triton kernel runs under TRITON_INTERPRET): a valid gather is untouched, the violating call is named with its
caller file:line / shapes / values, the kernel writes the same row as the twin, a gather is never blocked or altered, nothing is queued while a capture
holds the gate, the caller id is assigned once per call site, the reader thread logs, install / uninstall / switch."""
from __future__ import annotations

import logging
import os
import sys
import time

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from flliper.srt import formhp_gather_guard as gg
from flliper.srt.environ import envs


@pytest.fixture()
def guard(monkeypatch):
    gg.uninstall()
    monkeypatch.setattr(gg, "DEVICE_TYPES", ("cuda", "cpu"))
    monkeypatch.setenv("FLLIPER_FORMHP_GATHER_GUARD_MIN_LANES", "1")
    assert gg.install() is True
    yield gg
    gg.uninstall()


def _bad_gather():
    src = torch.zeros(3, dtype=torch.float64)                  # the core: a 3-element 8-byte source ...
    idx = torch.zeros(160, dtype=torch.int64)                  # ... gathered by lanes ...
    idx[53], idx[114] = 517, (1 << 32) | 1                     # ... two of which are far outside
    return src.gather(0, idx)                                  # (the CPU gather itself raises; the guard has already written its row)


def test_valid_gather_is_untouched_and_checked(guard):
    src = torch.arange(12, dtype=torch.int64).view(3, 4)
    idx = torch.tensor([[0, 3], [1, 1], [2, 0]])
    want = guard._STATE["orig"]["torch.gather"](src, 1, idx)
    assert torch.equal(torch.gather(src, 1, idx), want) and torch.equal(src.gather(1, idx), want)
    s = guard.stats()
    assert s["checked"] == 2 and s["violations"] == 0 and guard.poll() == []


def _viol(caplog):
    return [r.getMessage() for r in caplog.records if "FORMHP-GATHERGUARD VIOLATION" in r.getMessage()]


def test_violation_row_names_caller_values_and_shapes(guard, caplog):
    with caplog.at_level(logging.ERROR), pytest.raises(RuntimeError):      # the CPU kernel's own error; on a card the device assert
        _bad_gather()
    msgs = _viol(caplog)                                                     # the CPU twin writes the row inline, the call's own check reports it
    assert len(msgs) == 1, msgs
    m = msgs[0]
    assert "index outside [0, 3)" in m and "first offending flat position 53" in m
    assert "min offending value 517" in m and f"max offending value {(1 << 32) | 1}" in m and "2 offending lanes" in m
    assert "test_formhp_gatherguard_1107.py" in m and "in _bad_gather" in m      # the CALLER (file:line, function), not the wrapper
    assert "float64[3]" in m and "int64[160]" in m
    assert guard.poll() == [] and guard.stats()["violations"] == 1           # once per (site, call)


def test_caller_id_is_assigned_once_per_call_site(guard):
    idx = torch.zeros(4, dtype=torch.int64)
    src = torch.arange(3)
    for _ in range(5):
        torch.gather(src, 0, idx)                                              # one call site, five calls
    torch.gather(src, 0, idx)                                                  # a second call site
    names = guard._STATE["site_names"]
    assert len(names) == 2 and all("test_formhp_gatherguard_1107.py:" in n for n in names)
    assert guard._STATE["seq"][0] == 5 and guard._STATE["seq"][1] == 1


def test_broadcast_source_negative_index_and_take_along_dim(guard, caplog):
    base = torch.tensor([10, 20, 30], dtype=torch.int64)
    src = base.unsqueeze(0).expand(16, 3)                                      # stride 0 on dim 0: the core's coalesced shape
    idx = torch.randint(0, 3, (16, 10), dtype=torch.int64)
    assert torch.gather(src, 1, idx).shape == (16, 10) and _viol(caplog) == []
    idx[4, 9] = -1
    with caplog.at_level(logging.ERROR):
        with pytest.raises(RuntimeError):
            torch.gather(src, 1, idx)
        assert "min offending value -1" in _viol(caplog)[-1] and "stride=[0, 1]" in _viol(caplog)[-1]
        a = torch.arange(6).view(2, 3)
        try:                                                                   # the CPU op may or may not raise itself; the guard's row is the point
            torch.take_along_dim(a, torch.tensor([[0], [3]]), 1)
        except RuntimeError:
            pass
        assert "outside [0, 3)" in _viol(caplog)[-1]
        with pytest.raises(RuntimeError):
            a.take_along_dim(torch.tensor([6]))                                # dim=None: a flat source of 6
        assert "outside [0, 6)" in _viol(caplog)[-1]


def test_triton_kernel_writes_the_same_row_as_the_twin(guard):
    k = gg._kernel()
    if k is None:
        pytest.skip("no triton")
    idx = torch.zeros(3000, dtype=torch.int64)
    idx[7], idx[2500] = 517, -4
    err = torch.zeros(gg.N_SITES * gg.ROW, dtype=torch.int64)
    k[((3000 + gg.BLOCK - 1) // gg.BLOCK,)](idx, err, 3000, 3, 9, 5, 5, BLOCK=gg.BLOCK, ADDR=False)
    row = err[5 * gg.ROW:6 * gg.ROW].tolist()
    assert row[0] == 9 and row[5] == 3 and row[6] == 5
    assert row[1] in (7, 2500) and row[2] in (517, -4) and row[3] in (517, -4) and row[4] == 1           # per block: the fields of one violating block
    clean = torch.zeros(gg.N_SITES * gg.ROW, dtype=torch.int64)
    k[(1,)](torch.tensor([0, 1, 2], dtype=torch.int64), clean, 3, 3, 1, 0, 0, BLOCK=gg.BLOCK, ADDR=False)
    assert int(clean.abs().sum()) == 0                                         # a clean index writes NOTHING


def test_nothing_is_queued_while_a_capture_may_run(guard, monkeypatch):
    monkeypatch.setattr(gg, "_blocked", lambda index: True)
    idx = torch.zeros(8, dtype=torch.int64)
    idx[1] = 99
    with pytest.raises(RuntimeError):
        torch.zeros(3).gather(0, idx)
    s = guard.stats()
    assert s["checked"] == 0 and s["capture_skips"] == 1 and guard.poll() == []


def test_blocked_follows_the_process_wide_capture_gate(monkeypatch):
    from flliper.srt.formhp_capture_gate import CAPTURE_GATE

    class _Cuda:
        class device:
            type = "cuda"

    assert gg._blocked(torch.zeros(1)) is False                                # a CPU index is never blocked
    monkeypatch.setattr(CAPTURE_GATE, "capture_active", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    assert gg._blocked(_Cuda()) is True                                        # another thread's capture holds the gate -> blocked although this stream is not capturing
    monkeypatch.setattr(CAPTURE_GATE, "capture_active", lambda: False)
    assert gg._blocked(_Cuda()) is False


def test_census_names_the_busiest_sites_once_per_change(guard):
    idx = torch.zeros(4, dtype=torch.int64)
    src = torch.arange(3)
    for _ in range(3):
        torch.gather(src, 0, idx)
    c = guard.census()
    assert "calls=3 checked=3" in c and "3x test_formhp_gatherguard_1107.py:" in c
    assert guard.census() is None                                              # nothing ran since


def test_small_indices_are_not_checked(monkeypatch):
    gg.uninstall()
    monkeypatch.setattr(gg, "DEVICE_TYPES", ("cuda", "cpu"))
    monkeypatch.setenv("FLLIPER_FORMHP_GATHER_GUARD_MIN_LANES", "256")
    assert gg.install()
    try:
        torch.gather(torch.arange(3), 0, torch.zeros(255, dtype=torch.int64))
        assert gg.stats()["checked"] == 0
        torch.gather(torch.arange(3), 0, torch.zeros(256, dtype=torch.int64))
        assert gg.stats()["checked"] == 1
    finally:
        gg.uninstall()


def test_reader_thread_logs_without_a_call(guard, caplog):
    with caplog.at_level(logging.ERROR):
        with pytest.raises(RuntimeError):
            _bad_gather()
        t0 = time.time()
        while time.time() - t0 < 3 and not any("VIOLATION" in r.getMessage() for r in caplog.records):
            time.sleep(0.05)
    assert any("VIOLATION" in r.getMessage() and "_bad_gather" in r.getMessage() for r in caplog.records)
    assert guard._STATE["thread"].name == "formhp-gatherguard" and guard._STATE["thread"].daemon


def test_install_is_idempotent_uninstall_restores_and_the_switch():
    gg.uninstall()
    g0, t0, k0 = torch.gather, torch.Tensor.gather, torch.take_along_dim
    assert gg.on() is True                                                     # new features default ON
    assert gg.install() is True and gg.install() is False
    assert torch.gather is not g0 and torch.gather.__wrapped__ is g0
    gg.uninstall()
    assert torch.gather is g0 and torch.Tensor.gather is t0 and torch.take_along_dim is k0
    with envs.FLLIPER_FORMHP_GATHER_GUARD.override(False):
        assert gg.on() is False and gg.install() is False and torch.gather is g0
