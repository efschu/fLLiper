# SPDX-License-Identifier: Apache-2.0
"""formhp-l2pf-privstream-1105 (review prio-p0-1104 a3, rule formhp-capstream-1102): the FORMHP-L2PF side stream and the shared-side
streams of the graph windows are PRIVATE streams (formhp_commit_graph.private_capture_stream), never torch's round-robin pool.

Why: torch hands out 32 pooled streams per device and priority round robin. The L2PF stream, the 48 ``_shared_stream`` (one per window)
and the stock capture ``Stream()`` (GroupCoordinator.graph_capture, priority 0 whenever the decode capture has no priority stream:
PDCONC=0 in 230br / 230bs) all came from the priority-0 pool. A side stream that IS the capture stream makes ``wait_stream`` a no-op
and its work runs on the main chain -- the suspected cause of DENSECLOCK hc_comb 26.6 us per layer.

(1) ``_make_stream`` returns the private stream (red before: a pooled ``torch.cuda.Stream``).
(2) a side stream whose ``cuda_stream`` equals the current stream's is never forked onto (no prefetch on the main chain), counted and
    named once (red before: the fork ran).
(3) the first fork inside a capture names both ``cuda_stream`` handles (the boot's evidence line), once.
(4) ``FormhpGraphWindow._shared_stream`` takes the private stream (red before: pooled).
CPU only (fake streams, no card)."""

from __future__ import annotations

import inspect
import logging
import types

import pytest
import torch

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import test_formhp_l2pf_1031 as T0  # noqa: E402  (the fake-stream / fake-kernel fork harness)


@pytest.fixture
def P(monkeypatch):
    from flliper.srt import formhp_l2pf as p

    for k in ("FLLIPER_FORMHP_L2PF", "FLLIPER_FORMHP_L2PF_MIB", "FLLIPER_FORMHP_L2PF_CTAS", "FLLIPER_FORMHP_L2PF_MIN_KIB",
              "FLLIPER_FORMHP_CAPTURE_PRIVATE_STREAM", "FLLIPER_FORMHP_SHARED_SIDE"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("FLLIPER_FORMHP_L2PF_AT_TAIL", "0")   # nemochonk-1221 (k49): the stream discipline of the fork after the window (the AT_TAIL=0 path)
    p.reset_for_tests()
    yield p
    p.reset_for_tests()


class _Pooled:
    def __init__(self, device=None, priority=0):
        self.device = device


def test_l2pf_stream_is_private_not_pooled(P, monkeypatch):
    from flliper.srt.layers.attention import formhp_commit_graph as cg

    private = object()
    monkeypatch.setattr(torch.cuda, "Stream", _Pooled)
    monkeypatch.setattr(cg, "private_capture_stream", lambda dev: private)
    assert P._make_stream(torch.device("cuda", 0)) is private
    assert "torch.cuda.Stream(" not in inspect.getsource(P._make_stream).split('"""')[-1]  # the code, not the docstring


def test_a_side_stream_that_is_the_capture_stream_is_never_forked_onto(P, monkeypatch, caplog):
    f = T0._Fake(P, monkeypatch)
    f.main.cuda_stream = 0x7F00  # the pool collision: the "side" stream is the very cudaStream_t of the main chain
    f.side.cuda_stream = 0x7F00
    with caplog.at_level(logging.ERROR):
        f.round(P)
        f.round(P)
    assert [e for e in f.log if e[0] == "pf"] == []  # no prefetch kernel on the main chain
    assert ("wait", "side", "main") not in f.log and not P._S.open and P._S.forks == 0
    assert P._S.same == 8 and "same_stream=8" in P.state_line()
    assert len([r for r in caplog.records if "IS the current stream: no fork" in r.getMessage()]) == 1


def test_distinct_streams_fork_and_the_capture_names_both_handles_once(P, monkeypatch, caplog):
    f = T0._Fake(P, monkeypatch)
    f.main.cuda_stream, f.side.cuda_stream = 0x7F00, 0x9A00
    P.after_window(f.n, 0, f.h)  # an eager window prepares the stage (no line outside a capture)
    monkeypatch.setattr(P, "_capturing", lambda: True)
    f.log.clear()
    with caplog.at_level(logging.INFO):
        f.round(P)
        f.round(P)
    assert len([e for e in f.log if e[0] == "pf"]) == 8 and P._S.same == 0
    lines = [r.getMessage() for r in caplog.records if "FORMHP-L2PF streams:" in r.getMessage()]
    assert len(lines) == 1
    assert "l2pf cuda_stream=0x9a00 capture cuda_stream=0x7f00 same=false" in lines[0]


def test_shared_side_stream_of_the_window_is_private(monkeypatch):
    from flliper.srt import formhp_graph_window as gw
    from flliper.srt.layers.attention import formhp_commit_graph as cg

    private = object()
    monkeypatch.setattr(torch.cuda, "Stream", _Pooled)
    monkeypatch.setattr(cg, "private_capture_stream", lambda dev: private)
    monkeypatch.delenv("FLLIPER_FORMHP_SHARED_SIDE", raising=False)
    w = types.SimpleNamespace(_side=None)
    h = types.SimpleNamespace(is_cuda=True, device=torch.device("cuda", 0))
    assert gw.FormhpGraphWindow._shared_stream(w, h) is private
    assert gw.FormhpGraphWindow._shared_stream(w, h) is private  # made once, kept
    assert "torch.cuda.Stream(" not in inspect.getsource(gw.FormhpGraphWindow._shared_stream).split('"""')[-1]
