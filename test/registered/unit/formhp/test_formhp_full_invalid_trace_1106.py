# SPDX-License-Identifier: Apache-2.0
"""§101 (Fix 9): 3 of 7 boots (230ei/230ej/230v5h) lost the FIRST stage=full recording of a batch width to "previous error during capture", the retry
always passed and nothing named the invalidating call. The read log + InvalidTrace of the tail recorder now run beside the stage=full recording too (boot / warm-up only, once per
key) and the RECORD INVALID line (and the kill reason) carries ``INVALIDATING-CALL <site>``. Instrument only: the retry logic is unchanged.

Pinned (CPU only, plain pytest, never -n, fake recorder / engine of the §15b tests): the INVALID line names the site of the read log; a recording that passes logs nothing new;
the switch FLLIPER_FORMHP_CXXLOOP_INVALID_TRACE=0 runs no read log.
"""

from __future__ import annotations

import logging
import os
import sys
import types

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import test_formhp_cxxrun_s15b_1105 as S  # noqa: E402
from flliper.srt.speculative import formhp_round_loop as rl  # noqa: E402

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=20, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass


class FakeReadLog:
    made = []

    def __init__(self, names, seg_of, probe=None, peek=None, trace=None):
        FakeReadLog.made.append(self)
        self.trace = trace
        self.entered = False

    def __enter__(self):
        self.entered = True
        return self

    def __exit__(self, *e):
        return False

    def invalid_site(self):
        return "capture first seen INVALIDATED after aten op #136 slice (seg=0)"


def _world(monkeypatch):
    from flliper.srt.speculative import formhp_record_reads as rrd

    S._cpu_world(monkeypatch)
    FakeReadLog.made = []
    monkeypatch.setattr(rrd, "ReadLog", FakeReadLog)
    monkeypatch.setattr(rrd, "InvalidTrace", lambda: "trace")


def _after_verify(fail):
    from flliper.srt.speculative import formhp_df_full as dff

    drv = rl.HostSimDriver()
    eng = rl.Engine(drv, ring=8, L=rl.lib(), spin_timeout_ns=int(5e9))
    st = dff.DfFull(types.SimpleNamespace(), lambda: eng)
    st.warmup = 0
    batch = types.SimpleNamespace(seq_lens=torch.arange(2, dtype=torch.int64), req_pool_indices=torch.arange(2, dtype=torch.int64))

    def record_fn():
        if fail:
            raise RuntimeError("CUDA error: operation failed due to a previous error during capture")

    key = (2, 8, "ShapeKey(size=2, stream_idx=None, variant_label=None)")
    st.after_verify(key, batch, types.SimpleNamespace(), record_fn, 0)
    return st, eng, key


def test_the_invalid_line_names_the_invalidating_call(monkeypatch, caplog):
    _world(monkeypatch)
    with caplog.at_level(logging.WARNING):
        st, eng, key = _after_verify(True)
    try:
        lines = [m for m in caplog.messages if "RECORD INVALID" in m]
        assert len(lines) == 1 and "INVALIDATING-CALL capture first seen INVALIDATED after aten op #136 slice" in lines[0]
        assert FakeReadLog.made and FakeReadLog.made[0].entered and FakeReadLog.made[0].trace == "trace"
    finally:
        eng.close() if hasattr(eng, "close") else None


def test_a_passing_recording_adds_no_invalid_line(monkeypatch, caplog):
    _world(monkeypatch)
    with caplog.at_level(logging.WARNING):
        try:
            _after_verify(False)
        except Exception:  # noqa: BLE001 -- the fake program has no nested graph: the key dies by name AFTER the recording, not by the capture
            pass
    assert not [m for m in caplog.messages if "INVALIDATING-CALL" in m]
    assert FakeReadLog.made and FakeReadLog.made[0].entered


def test_the_switch_runs_no_read_log(monkeypatch, caplog):
    _world(monkeypatch)
    monkeypatch.setenv("FLLIPER_FORMHP_CXXLOOP_INVALID_TRACE", "0")
    with caplog.at_level(logging.WARNING):
        _after_verify(True)
    assert FakeReadLog.made == []
    assert [m for m in caplog.messages if "RECORD INVALID" in m] and not [m for m in caplog.messages if "INVALIDATING-CALL" in m]
