# SPDX-License-Identifier: Apache-2.0
"""formhp-decbrake-1027: the corridor sampler's sample without an NVML enumeration.

formb104b (494b64068) FORMHP-DSTEP thr=corridor-trace: 3-8 ms of CPU per bs1 round, 18-21 ms per bs6 round -- every 100 ms
sample asked current_device_uuid (an enumeration of every card), memory_info_for_uuid and process_bytes_on_uuid (an
enumeration each) and torch.cuda.memory_stats (a dict of hundreds of keys), on a Python thread beside the scheduler's. The
fast path resolves the card's handle once; a sample is one nvmlDeviceGetMemoryInfo + two allocator counters, the process
list every PROC_EVERY samples.

CPU only, one file, plain pytest (never -n).
"""

from __future__ import annotations

import os
import types

from flliper.srt.mem_ledger import corridor_trace as ct
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class _FakeNvml:
    def __init__(self):
        self.calls = {"handle": 0, "mem": 0, "procs": 0}

    def nvmlDeviceGetHandleByUUID(self, uuid):
        self.calls["handle"] += 1
        return ("h", uuid)

    def nvmlDeviceGetMemoryInfo(self, h):
        self.calls["mem"] += 1
        return types.SimpleNamespace(free=5 << 30, used=1 << 30, total=6 << 30)

    def nvmlDeviceGetComputeRunningProcesses(self, h):
        self.calls["procs"] += 1
        return [types.SimpleNamespace(pid=os.getpid(), usedGpuMemory=123 << 20),
                types.SimpleNamespace(pid=1, usedGpuMemory=7 << 20)]


def _wire(monkeypatch, nv, uuid_calls):
    from flliper.srt.mem_ledger import flight_recorder as fr
    from flliper.srt.registry import nvml as registry_nvml

    monkeypatch.setattr(registry_nvml, "_pynvml", lambda: nv)
    monkeypatch.setattr(registry_nvml, "current_device_uuid", lambda: uuid_calls.append(1) or "GPU-test")
    monkeypatch.setattr(fr, "cuda_initialized", lambda: False)

    def slow(*a, **k):
        raise AssertionError("the slow path ran")

    monkeypatch.setattr(fr, "_nvml_view", slow)


def test_fast_sample_resolves_the_card_once_and_reads_the_process_list_every_nth(monkeypatch):
    nv = _FakeNvml()
    uuid_calls = []
    _wire(monkeypatch, nv, uuid_calls)
    tr = ct.CorridorTrace(period_ms=100)
    samples = [tr._read() for _ in range(25)]
    assert all(s is not None for s in samples)
    assert len(uuid_calls) == 1 and nv.calls["handle"] == 1  # no enumeration per sample
    assert nv.calls["mem"] == 25
    assert nv.calls["procs"] == 3  # samples 0, 10, 20
    assert samples[-1].nvml_free_bytes == 5 << 30 and samples[-1].nvml_self_bytes == 123 << 20
    assert tr.card_uuid == "GPU-test"


def test_fast_path_unresolvable_falls_back_to_the_slow_path(monkeypatch):
    from flliper.srt.mem_ledger import flight_recorder as fr
    from flliper.srt.registry import nvml as registry_nvml

    def no_nvml():
        raise RuntimeError("no NVML here")

    monkeypatch.setattr(registry_nvml, "_pynvml", no_nvml)
    monkeypatch.setattr(fr, "_nvml_view", lambda: {"nvml_free_bytes": 3 << 30, "nvml_self_bytes": 1, "card_uuid": "GPU-x"})
    monkeypatch.setattr(fr, "_torch_view", lambda d: {"reserved_bytes": 2, "allocated_bytes": 1})
    tr = ct.CorridorTrace(period_ms=100)
    s = tr._read()
    assert s is not None and s.nvml_free_bytes == 3 << 30 and s.torch_reserved_bytes == 2
    assert tr.__dict__.get("_fast") is False  # resolved once as unreachable, not retried per sample
