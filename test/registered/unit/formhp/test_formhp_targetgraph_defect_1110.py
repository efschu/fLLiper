"""formhp-bootfix-1110 (3): the Form B host's TARGET decode/verify capture never ends silently EAGER after an OOM (CPU tests, plain pytest, never -n).

boot ...090623 (d15fc67a69): "FORMHP-SEATS CAPTURE-MAP failed after 1 pair(s): StateCacheError: cuMemCreate(device 6 MiB) failed: CUDA_ERROR_OUT_OF_MEMORY" -> "FORMHP-GRAPH
FALLBACK eager" (0.40 GB free at the capture's begin). Now: the OOM releases the place, waits (bounded) for live free >= failed allocation + near-OOM line, captures again (named); a capture
that stays lost is a named TargetGraphCaptureDefect (no eager runner); non-OOM failures keep the old named fallback; FLLIPER_FORMHP_GRAPH_EAGER_OK=1 is the user's switch (default off).
"""

import logging
from types import SimpleNamespace

import pytest

from flliper.srt import formhp_capture_place as cp
from flliper.srt import formhp_worker_forward as fw

OOM_CHAIN = RuntimeError("Capture cuda graph failed: FORMHP-STATECACHE: cuMemCreate(device 6 MiB) failed: CUresult 2 CUDA_ERROR_OUT_OF_MEMORY")


class _Stub:
    def __init__(self, fail_n, exc=OOM_CHAIN):
        self.formhp_host_graph = True
        self.spec_solo_rank_local_graphs = True
        self.eager_runner = object()
        self.decode_cuda_graph_runner = None
        self.graph_mem_usage = 7.0
        self.device, self.gpu_id = "cuda", 0
        self.fail_n, self.exc, self.calls = fail_n, exc, 0

    def init_decode_cuda_graph(self):
        self.calls += 1
        if self.calls <= self.fail_n:
            raise self.exc
        self.decode_cuda_graph_runner = "graph-runner"


@pytest.fixture
def host_rt(monkeypatch):
    state = SimpleNamespace(clear_dry=lambda: None)
    rt = SimpleNamespace(graph=SimpleNamespace(dry_depth=2, state=state, capture_failed=None))
    monkeypatch.setattr(fw, "_HOST_RT", rt)
    needs = []
    monkeypatch.setattr(cp, "place_wait", lambda device, gpu, need: needs.append(need) or 9.0)   # no sleeping, no empty_cache
    return rt, needs


def _guarded(stub):
    from flliper.srt.model_executor.model_runner import ModelRunner

    return ModelRunner._init_decode_cuda_graph_formhp_guarded(stub)


def test_an_oom_releases_the_place_and_the_capture_runs_again(host_rt, caplog):
    rt, needs = host_rt
    stub = _Stub(1)
    with caplog.at_level(logging.INFO):
        _guarded(stub)
    assert stub.calls == 2 and stub.decode_cuda_graph_runner == "graph-runner"
    assert stub.formhp_host_graph is True and rt.graph.capture_failed is None and rt.graph.dry_depth == 0, "no fallback state is left behind"
    assert needs == [pytest.approx((6.0 + 400.0) / 1024.0)], "the wait covers the failed allocation (cuMemCreate 6 MiB) + the near-OOM line"
    msgs = " ".join(r.getMessage() for r in caplog.records)
    assert "FORMHP-GRAPH OOM attempt 1/3" in msgs and "CAPTURED after 2 attempt(s)" in msgs and "FALLBACK eager" not in msgs


def test_an_oom_that_stays_ends_the_boot_named_and_the_runner_is_not_eager(host_rt):
    stub = _Stub(99)
    with pytest.raises(cp.TargetGraphCaptureDefect) as ei:
        _guarded(stub)
    assert stub.calls == 3 and "never left eager" in str(ei.value) and "3 attempt(s)" in str(ei.value)
    assert stub.decode_cuda_graph_runner is None and stub.formhp_host_graph is True and stub.graph_mem_usage == 7.0, "the eager runner was NOT installed"


def test_a_non_oom_failure_keeps_the_old_named_fallback(host_rt, caplog):
    stub = _Stub(99, exc=RuntimeError("CUDA error: operation not permitted when stream is capturing"))
    with caplog.at_level(logging.ERROR):
        _guarded(stub)
    assert stub.calls == 1 and stub.decode_cuda_graph_runner is stub.eager_runner and stub.formhp_host_graph is False
    assert any("FORMHP-GRAPH FALLBACK eager" in r.getMessage() for r in caplog.records)


def test_the_user_switch_keeps_the_old_fallback_for_an_oom(host_rt, monkeypatch, caplog):
    monkeypatch.setenv("FLLIPER_FORMHP_GRAPH_EAGER_OK", "1")
    stub = _Stub(99)
    with caplog.at_level(logging.ERROR):
        _guarded(stub)
    assert stub.calls == 1 and stub.decode_cuda_graph_runner is stub.eager_runner
    assert any("FORMHP-GRAPH FALLBACK eager" in r.getMessage() for r in caplog.records)


def test_the_oom_is_found_in_the_cause_chain():
    try:
        try:
            raise RuntimeError("cuMemCreate(device 6 MiB) failed: CUresult 2 CUDA_ERROR_OUT_OF_MEMORY")
        except RuntimeError as inner:
            raise Exception("Capture cuda graph failed") from inner
    except Exception as outer:
        assert cp.is_oom(outer) and cp.failed_alloc_mib(outer) == 6.0
    assert not cp.is_oom(RuntimeError("boom")) and cp.failed_alloc_mib(RuntimeError("Tried to allocate 1.50 GiB")) == 1536.0


def test_mutant_the_silent_fallback_is_caught(host_rt, monkeypatch):
    """MUTANT = no retry / no defect (the old behaviour: every capture failure -> eager). The 'stays lost' test is red against it."""
    monkeypatch.setattr(cp, "retry_after_oom", lambda runner, exc, run, prepare=None: exc)
    stub = _Stub(99)
    _guarded(stub)                              # swallowed: eager installed
    with pytest.raises(AssertionError):
        assert stub.decode_cuda_graph_runner is None
