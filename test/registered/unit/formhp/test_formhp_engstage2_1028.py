# SPDX-License-Identifier: Apache-2.0
"""formhp-engstage2-1028: a non-blocking swap-engine job is ONE ctypes call. CPU only (CPU build of the engine + a call-counting
stand-in for the CUDA library).

FORMHP-SWAPCPP on formb155: 36.9 engine jobs/s on TP0 under load (65536 -> 81920 jobs). Each non-blocking
job was three ctypes calls -- submit, stream_after, release -- three GIL releases and re-takes on the staging thread beside the
scheduler. FORMHP_SWAP_F_AFTER (ABI 3) folds the caller stream's wait and the release into the submit.

Pinned:
  * the C++ engine: submit with F_STREAM | F_AFTER leaves no ticket behind (released), without F_AFTER it stays as before;
  * repro: a non-blocking CUDA job is one library call (before: three); a failure after the hand-over still reads its error by
    the ticket, releases it and reports the job failed (the Python path re-runs);
  * switch FLLIPER_FORMHP_SWAP_ENGINE_FOLD=0: three calls (A/B).
"""

from __future__ import annotations

import ctypes
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from flliper.srt.layers.moe import formhp_swap_engine as se  # noqa: E402

KEY = ("cpu", -1)


@pytest.fixture(autouse=True)
def _engine():
    se.prepare(["cpu"], wait=True)
    assert KEY in se._ENGINES, se._FAILED
    yield


def _ops():
    src = np.arange(256, dtype=np.uint8)
    dst = np.zeros(256, dtype=np.uint8)
    ops = se._new_ops(1)
    ops[0] = (dst.ctypes.data, src.ctypes.data, 256, 1, 0, 0, se.COPY, 0)
    return ops, src, dst


def test_abi_and_submit_after_releases_the_ticket():
    L, h = se._LIBS["cpu"], se._ENGINES[KEY]
    out = (ctypes.c_uint64 * 5)()
    assert L.formhp_swap_abi(out, 5) == 5 and out[0] == se.ABI_VERSION  # formhp-coldstart-1029: 4 (COPY_SM); the F_AFTER fold is ABI 3 and stays
    ops, src, dst = _ops()
    t = ctypes.c_int64(0)
    assert L.formhp_swap_submit(h, ops.ctypes.data, 1, 0, se.F_STREAM | se.F_AFTER, ctypes.byref(t)) == 1
    assert t.value > 0
    assert L.formhp_swap_query(h, t.value) == -1002  # released inside the submit
    t2 = ctypes.c_int64(0)
    assert L.formhp_swap_submit(h, ops.ctypes.data, 1, 0, se.F_STREAM, ctypes.byref(t2)) == 1
    assert L.formhp_swap_wait(h, t2.value, 0) == 1 and L.formhp_swap_query(h, t2.value) == 1  # without F_AFTER: as before
    assert L.formhp_swap_release(h, t2.value) == 1


class _FakeLib:
    """The CUDA library's call surface; counts every call. ``after_rc`` = the submit's result with F_AFTER (a failure after the
    hand-over returns the stream_after code with the ticket set)."""

    def __init__(self, after_rc=1):
        self.calls = []
        self.after_rc = after_rc

    def formhp_swap_submit(self, h, ptr, n, stream, flags, tref):
        self.calls.append(("submit", flags))
        tref._obj.value = 7
        return self.after_rc if flags & se.F_AFTER else 1

    def formhp_swap_stream_after(self, h, t, stream):
        self.calls.append(("stream_after", t))
        return 1

    def formhp_swap_release(self, h, t):
        self.calls.append(("release", t))
        return 1

    def formhp_swap_error(self, h, t, buf, n):
        self.calls.append(("error", t))
        buf.value = b"boom"
        return 1


def _run_cuda(monkeypatch, lib):
    key = ("cuda", 0)
    monkeypatch.setitem(se._LIBS, "cuda", lib)
    monkeypatch.setattr(se, "_engine", lambda k: 1)
    failed = []
    monkeypatch.setattr(se, "_job_failed", lambda k, what, code, why: failed.append((code, why)))
    import torch

    class _S:
        cuda_stream = 0

    monkeypatch.setattr(torch.cuda, "current_stream", lambda dev=None: _S())
    ops, _s, _d = _ops()
    ok = se._run(key, ops, None, blocking=False, what="pack")
    return ok, failed


def test_repro_a_non_blocking_cuda_job_is_one_call(monkeypatch):
    lib = _FakeLib()
    ok, failed = _run_cuda(monkeypatch, lib)
    assert ok and not failed
    assert [c[0] for c in lib.calls] == ["submit"], lib.calls  # before: submit, stream_after, release
    assert lib.calls[0][1] & se.F_AFTER and lib.calls[0][1] & se.F_STREAM


def test_a_failure_after_the_hand_over_is_named_and_released(monkeypatch):
    lib = _FakeLib(after_rc=se.ECUDA)
    ok, failed = _run_cuda(monkeypatch, lib)
    assert ok is False
    assert [c[0] for c in lib.calls] == ["submit", "error", "release"], lib.calls
    assert failed and failed[0][1] == "boom"


def test_switch_off_three_calls(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_ENGINE_FOLD", "0")
    lib = _FakeLib()
    ok, _f = _run_cuda(monkeypatch, lib)
    assert ok and [c[0] for c in lib.calls] == ["submit", "stream_after", "release"]
