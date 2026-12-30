"""formhp-hang1135-1030: FORMHP-DEADLINE-DUMP -- a peer deadline first dumps the silent rank, then raises.

formb206: both peers raised FormhpPeerDeadline on rank 0 after 10 s and the boot died without a word on
what TP0 did (it was a device exception in the Marlin MoE decode while the driver wrote gpucore.715). Pinned here, no CUDA,
no second process:

  * the deadline branch of ``FormhpExchangeV2._spin`` calls the dump hook BEFORE it raises, with the counterpart, kind,
    expectation (mutant: hook call removed -> red);
  * ``dump_counterparty`` names the counterpart's GPU coredump (``gpu_core=WRITING``), sends the faulthandler signal and runs
    ``py-spy dump --native --pid``; once per counterpart pid across processes (O_EXCL claim);
  * Notaus ``FLLIPER_FORMHP_DEADLINE_DUMP=0`` -> nothing; a failing step never masks the deadline.
"""

from __future__ import annotations

import logging
import types

import pytest

from flliper.srt.layers.moe import formhp_deadline_dump as dd
from flliper.srt.layers.moe import formhp_exchange as fx


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_DEADLINE_DUMP", raising=False)
    dd._dumped.clear()
    yield
    dd._dumped.clear()


def _fake_ex(pid_of):
    ex = types.SimpleNamespace(clock=lambda: 100.0, liveness=None, liveness_every_s=0.002, idle=None,
                               stats={"aborts": 0, "waits": 0, "waited_s": 0.0, "stale": 0}, counterparty_pid=pid_of, rank=1)
    ex._deadline_dump = fx.FormhpExchangeV2._deadline_dump.__get__(ex)
    ex._call_idle = lambda idle: None
    ex._dc_release_all = lambda why: 0   # formhp-xwincredit-1109 A1: the spin releases pending device waits before the raise (none on a stub)
    return ex


def test_spin_deadline_dumps_before_raise(monkeypatch):
    seen = []

    def fake_dump(counterparty, kind, expectation, waited_s, *, pid_of, me=None, **kw):
        seen.append((counterparty, kind, expectation, me, pid_of(counterparty)))
        return ["gpu_core"]

    monkeypatch.setattr(dd, "dump_counterparty", fake_dump)
    ex = _fake_ex(lambda r: 4242)
    with pytest.raises(fx.FormhpPeerDeadline) as ei:
        fx.FormhpExchangeV2._spin(ex, lambda: False, counterparty=0, kind="arrival",
                                  expectation="request of seq 203235 (layer 3 of round 4234)", deadline_s=0.0)
    assert ei.value.counterparty == 0
    assert seen == [(0, "arrival", "request of seq 203235 (layer 3 of round 4234)", 1, 4242)]
    assert ex.stats["aborts"] == 1


def test_spin_deadline_raises_even_if_dump_raises(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("py-spy exploded")

    monkeypatch.setattr(dd, "dump_counterparty", boom)
    ex = _fake_ex(lambda r: 4242)
    with pytest.raises(fx.FormhpPeerDeadline):
        fx.FormhpExchangeV2._spin(ex, lambda: False, counterparty=0, kind="arrival", expectation="x", deadline_s=0.0)


def test_dump_names_gpu_core_signals_and_pyspy(tmp_path, caplog):
    core = tmp_path / "gpucore.715"
    core.write_bytes(b"\0" * 128)
    kills, runs = [], []

    def run(argv, **kw):
        runs.append((argv, kw.get("timeout")))
        return types.SimpleNamespace(returncode=0, stdout="Thread 715 (active): MainThread\n  synchronize (torch/cuda/streams.py:254)\n",
                                     stderr="")

    with caplog.at_level(logging.ERROR, logger=dd.__name__):
        steps = dd.dump_counterparty(0, "arrival", "layer 3 of round 4234", 10.0, pid_of=lambda r: 715, me=1,
                                     kill=lambda pid, sig: kills.append((pid, sig)), run=run, pyspy=lambda: "/opt/venv/bin/py-spy",
                                     marker_dir=str(tmp_path), core_template=str(tmp_path / "gpucore.%p"))
    assert steps == ["gpu_core", "faulthandler", "pyspy"]
    assert kills == [(715, dd.dump_signal())]
    assert runs and runs[0][0] == ["/opt/venv/bin/py-spy", "dump", "--native", "--pid", "715"] and runs[0][1] >= 1.0
    text = caplog.text
    assert "gpu_core=WRITING" in text and "DEVICE EXCEPTION" in text and "counterparty=0 pid=715" in text
    assert "synchronize (torch/cuda/streams.py:254)" in text


def test_dump_without_core_says_none(tmp_path, caplog):
    with caplog.at_level(logging.ERROR, logger=dd.__name__):
        dd.dump_counterparty(0, "arrival", "x", 10.0, pid_of=lambda r: 716, kill=lambda p, s: None,
                             run=lambda argv, **kw: types.SimpleNamespace(returncode=1, stdout="", stderr="ptrace refused"),
                             pyspy=lambda: "py-spy", marker_dir=str(tmp_path), core_template=str(tmp_path / "gpucore.%p"))
    assert "gpu_core=none" in caplog.text and "ptrace refused" in caplog.text


def test_once_per_pid_across_processes(tmp_path):
    kw = dict(pid_of=lambda r: 717, kill=lambda p, s: None, pyspy=lambda: None, marker_dir=str(tmp_path),
              core_template=str(tmp_path / "gpucore.%p"))
    assert dd.dump_counterparty(0, "arrival", "x", 10.0, **kw) == ["gpu_core", "faulthandler"]
    dd._dumped.clear()  # a second process (the other peer): only the O_EXCL claim file is shared
    assert dd.dump_counterparty(0, "arrival", "x", 10.0, **kw) == ["claimed_elsewhere"]


def test_notaus(monkeypatch, tmp_path):
    monkeypatch.setenv("FLLIPER_FORMHP_DEADLINE_DUMP", "0")
    called = []
    assert dd.dump_counterparty(0, "arrival", "x", 10.0, pid_of=lambda r: 718, kill=lambda p, s: called.append(p),
                                marker_dir=str(tmp_path)) == ["off"]
    assert not called


def test_failing_kill_and_pyspy_never_raise(tmp_path):
    def bad_kill(pid, sig):
        raise PermissionError("no")

    def bad_run(argv, **kw):
        raise TimeoutError("py-spy hung")

    steps = dd.dump_counterparty(0, "arrival", "x", 10.0, pid_of=lambda r: 719, kill=bad_kill, run=bad_run,
                                 pyspy=lambda: "py-spy", marker_dir=str(tmp_path), core_template=None)
    assert steps == ["gpu_core"]


def test_no_resolver_named():
    assert dd.dump_counterparty(0, "arrival", "x", 10.0, pid_of=None) == ["no_pid_resolver"]


def test_wire_sets_resolver_and_arms(monkeypatch):
    from flliper.srt import formhp_detach as fd

    armed = []
    monkeypatch.setattr(dd, "arm_self", lambda: armed.append(1))
    board = types.SimpleNamespace(pid=lambda r: 1000 + r)
    ex = types.SimpleNamespace(counterparty_pid=None)
    fd._wire_deadline_dump(ex, board)
    assert armed == [1] and ex.counterparty_pid(0) == 1000
