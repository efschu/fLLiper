# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1222 (v100): a prefill window's per-peer request-put stream is a driver stream of its OWN, never a torch pool stream.

The 5090's profiles kalt0026 / kalt0131 / kalt0225 (cold 59k, wavefront) show the trace's stream 21 carrying all 23816 kernels AND one peer's
1740 request copies (918 MiB, 34.2 ms per 3 passes, during which no kernel ran anywhere). The other peer's copies sit on stream 25.
``torch.cuda.Stream()`` hands out torch's 32 pool streams round robin, so the put stream of one peer WAS the forward stream: the puts queued
in the compute stream, which formhp-prefill2-1026 / pfbal-1026 exist to prevent. ``FormhpHostRuntime._new_put_stream`` now takes
``formhp_devorder.own_stream`` (the se5-fix-1108 helper, cuStreamCreateWithPriority as torch.cuda.ExternalStream);
``FLLIPER_FORMHP_PUT_OWN_STREAM=0`` = a pool stream as before. Runs without a card: the streams are recorders."""
from __future__ import annotations

import logging
import types

import torch

from flliper.srt import formhp_devorder as DO
from flliper.srt import formhp_worker_forward as FW


class ExternalStream:            # the type name the line reads ("own")
    def __init__(self, handle):
        self.cuda_stream = handle


class PoolStream:
    def __init__(self, handle):
        self.cuda_stream = handle


class CudaRows:
    is_cuda = True
    device = torch.device("cuda", 0)


def _host():
    h = types.SimpleNamespace(prefill_put_stream=True)
    h._new_put_stream = types.MethodType(FW.FormhpHostRuntime._new_put_stream, h)
    h._put_stream_for = types.MethodType(FW.FormhpHostRuntime._put_stream_for, h)
    return h


def test_the_put_streams_are_own_streams_one_per_peer_and_the_line_names_both_handles(monkeypatch, caplog):
    made = []
    monkeypatch.setattr(DO, "own_stream", lambda device, priority="default": made.append(device) or ExternalStream(0x100 + len(made)))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: PoolStream(0x21))
    monkeypatch.setattr(torch.cuda, "Stream", lambda device=None: (_ for _ in ()).throw(AssertionError("a pool stream was taken")))
    monkeypatch.delenv("FLLIPER_FORMHP_PUT_OWN_STREAM", raising=False)
    host = _host()
    with caplog.at_level(logging.INFO):
        a, b = host._put_stream_for(CudaRows(), 1), host._put_stream_for(CudaRows(), 2)
        assert host._put_stream_for(CudaRows(), 1) is a                     # cached: one stream per peer for the process
    assert a is not b and len(made) == 2
    lines = [r.getMessage() for r in caplog.records if "FORMHP-PUTSTREAM" in r.getMessage()]
    assert len(lines) == 2 and "peer 1: own stream 0x101, the compute stream 0x21" in lines[0], lines
    assert "THE SAME STREAM" not in "".join(lines)


def test_the_switch_takes_the_pool_and_an_aliased_pool_stream_is_named(monkeypatch, caplog):
    """MUTANT of the fix: the old pool stream. When it IS the compute stream (the profiles' case), the line says so by name."""
    monkeypatch.setenv("FLLIPER_FORMHP_PUT_OWN_STREAM", "0")
    monkeypatch.setattr(DO, "own_stream", lambda device, priority="default": (_ for _ in ()).throw(AssertionError("own stream with the switch 0")))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: PoolStream(0x21))
    monkeypatch.setattr(torch.cuda, "Stream", lambda device=None: PoolStream(0x21))
    host = _host()
    with caplog.at_level(logging.INFO):
        st = host._put_stream_for(CudaRows(), 1)
    assert isinstance(st, PoolStream)
    line = [r.getMessage() for r in caplog.records if "FORMHP-PUTSTREAM" in r.getMessage()][0]
    assert "peer 1: POOL stream 0x21, the compute stream 0x21 -- THE SAME STREAM: the puts queue in the compute stream" in line, line


def test_cpu_rows_keep_the_in_stream_puts():
    host = _host()
    assert host._put_stream_for(torch.zeros(2, 2), 1) is None
