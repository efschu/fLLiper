# SPDX-License-Identifier: Apache-2.0
"""formhp-pinsites-1108: the two pinned allocations the static coverage scan (test_formhp_capgate_pinsites_1103) found un-gated on the integration head --
``formhp_denseclock.DenseClock._init_stamp`` (04f5bd6e1, P0) and ``formhp_v100_peer.V100Peer._ack_stage`` (b4d2ed372, t2events) -- now go through the capture gate.

BEHAVIOUR, not only the scan: while another thread HOLDS the gate (a graph capture), the pinned constructor of each site must not run; it runs once the capture is released.
The constructor is a recorder (no real cudaHostAlloc); CPU only, the real CaptureGate."""
from __future__ import annotations

import threading
import time
import types

import pytest
import torch

from flliper.srt import formhp_capture_gate as cg
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.delenv(cg.ENV, raising=False)
    monkeypatch.setenv(cg.READER_ENV, "5")
    cg.reset_for_tests()
    yield
    cg.reset_for_tests()


class _Capture:
    def __init__(self):
        self.up, self.rel = threading.Event(), threading.Event()
        self.t = threading.Thread(target=self._run, name="decode-capture", daemon=True)

    def _run(self):
        with cg.CAPTURE_GATE.capture():
            self.up.set()
            self.rel.wait(10)

    def __enter__(self):
        self.t.start()
        assert self.up.wait(5)
        return self

    def __exit__(self, *a):
        self.rel.set()
        self.t.join(5)


def _recording_zeros(monkeypatch):
    calls = []
    real = torch.zeros

    def zeros(*a, **kw):
        if kw.get("pin_memory"):
            calls.append((threading.current_thread().name, time.monotonic()))
            kw = dict(kw, pin_memory=False)            # no real cudaHostAlloc on the CPU box
        if kw.get("device") == "cuda":
            kw = dict(kw, device="cpu")
        return real(*a, **kw)

    monkeypatch.setattr(torch, "zeros", zeros)
    return calls


def _held_then_released(fn, calls):
    with _Capture():
        th = threading.Thread(target=fn, name="prefill-side", daemon=True)
        th.start()
        time.sleep(0.3)
        n_during = len(calls)                          # the pinned allocation must NOT have run beside the capture
        waited = cg.CAPTURE_GATE.counters["waited_readers"]
    th.join(5)
    return n_during, waited


def test_denseclock_init_stamp_pins_behind_the_capture_gate(monkeypatch):
    from flliper.srt import formhp_denseclock as dc
    from flliper.srt.layers.moe import formhp_hostsplit as hs

    calls = _recording_zeros(monkeypatch)
    monkeypatch.setattr(hs, "_HAS_TRITON", True)
    monkeypatch.setattr(hs, "launch_stamp", lambda table, slot: None)
    stub = types.SimpleNamespace(_stamp_fn=None, stamp=True, mode="stamp")
    n_during, waited = _held_then_released(lambda: dc.DenseClock._init_stamp(stub), calls)
    assert n_during == 0 and waited == 1                 # held back by the capture, counted as a waited reader
    assert len(calls) == 1 and calls[0][0] == "prefill-side" and stub.host is not None       # and it ran after the release


def test_v100_peer_ack_stage_takes_no_gate_import():
    """formhp-pinsites-1108b / einecode S2: the V100 peer is its own process; its `_ack_stage` pins the host halves directly (named in capgate_pinsites_1103: own process,
    built before its first armed round) and imports NOTHING -- in particular not flliper's capture gate. The peer's tree imports are the one list
    (test_formhp_nocpu_1108.PEER_TREE_MODULES), checked there."""
    import ast
    import inspect
    import textwrap

    from flliper.srt.layers.moe import formhp_v100_peer as vp

    tree = ast.parse(textwrap.dedent(inspect.getsource(vp.V100Peer._ack_stage)))
    assert not [n for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom))], "the peer's _ack_stage imports something (the capture gate?)"


def test_v100_peer_ack_stage_pins_both_host_halves_directly(monkeypatch):
    from flliper.srt.layers.moe import formhp_v100_peer as vp

    calls = _recording_zeros(monkeypatch)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    stub = types.SimpleNamespace(dev=torch.device("cpu"))
    vp.V100Peer._ack_stage(stub)
    assert len(stub._ackbuf) == 4 and len(calls) == 2      # the two pinned host halves, no gate in the peer process


def test_v100_peer_ack_stage_without_a_card_takes_no_gate(monkeypatch):
    from flliper.srt.layers.moe import formhp_v100_peer as vp

    calls = _recording_zeros(monkeypatch)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    stub = types.SimpleNamespace(dev=torch.device("cpu"))
    with _Capture():
        vp.V100Peer._ack_stage(stub)                      # no pin: the plain call, no lock, no wait beside a capture
    assert calls == [] and cg.CAPTURE_GATE.counters["waited_readers"] == 0
