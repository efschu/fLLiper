"""formb12 26.10.: the host died in warm_sampling_backend's TP barrier ('group barrier (tp:0)
made no progress for 120s') because under Form B the peers build their runtime before capture and then
wait for the host's detach -- they never reach the barrier. Under FLLIPER_FORMHP the barrier is skipped;
without it the barrier still runs."""

from types import SimpleNamespace

import pytest

from flliper.srt.managers import scheduler as sched


class _Group:
    def __init__(self):
        self.calls = 0

    def barrier(self):
        self.calls += 1


def _run(monkeypatch, formhp):
    group = _Group()
    seen = {}
    monkeypatch.setattr(sched, "get_tp_group", lambda: group)
    monkeypatch.setenv("FLLIPER_FORMHP", "1" if formhp else "0")
    import flliper.srt.layers.sampler_warmup as sw

    def fake_warm(backend, device, tp_group=None):
        seen["tp_group"] = tp_group
        if tp_group is not None:
            tp_group.barrier()
        return "ok"

    monkeypatch.setattr(sw, "warm_sampling_backend_kernels", fake_warm)
    fake = SimpleNamespace(server_args=SimpleNamespace(sampling_backend="flashinfer"),
                           tp_worker=SimpleNamespace(device="cpu"))
    sched.Scheduler.warm_sampling_backend(fake)
    return group, seen


def test_formhp_skips_the_tp_barrier(monkeypatch):
    group, seen = _run(monkeypatch, formhp=True)
    assert seen["tp_group"] is None and group.calls == 0


def test_without_formhp_the_barrier_still_runs(monkeypatch):
    group, seen = _run(monkeypatch, formhp=False)
    assert seen["tp_group"] is group and group.calls == 1
