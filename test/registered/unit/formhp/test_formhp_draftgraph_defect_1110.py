"""formhp-bootfix-1110 (2): the Form B solo host's draft decode capture never ends silently EAGER (never eager).

boot ...090623 (d15fc67a69): "FORMHP-DRAFT-GRAPH FALLBACK EAGER: ... OutOfMemoryError ... Tried to allocate 256.00 MiB ... 155.81 MiB is free", then Xid 13. The 5090
had 0.40 GB free at the capture's begin (the first boot of the same image: 4.94 GB); 4.8 GiB of the card sat in no process of this boot. Before: every capture exception -> eager drafter,
the boot went on. Now (CPU tests, plain pytest, never -n):
  * an OOM in the capture releases the place (``empty_cache``), waits for the free bytes to cover the failed allocation + the near-OOM line (bounded), and captures again (named);
  * a capture that still fails, and the gate below the near-OOM line after the same wait, end the boot with a NAMED ``DraftGraphCaptureDefect`` -- no eager runner is installed;
  * ``FLLIPER_FORMHP_DRAFT_GRAPH_EAGER_OK=1`` is the explicit user switch for the old named fallback.
"""

import pytest

from flliper.srt.speculative import dflash_worker_v2 as dw

from test_formhp_draft_graph_heads_1026 import _worker

OOM = RuntimeError("CUDA out of memory. Tried to allocate 256.00 MiB. GPU 0 has a total capacity of 31.36 GiB of which 155.81 MiB is free.")


def _free(monkeypatch, *values):
    import flliper.srt.utils as fu

    seq = list(values)
    monkeypatch.setattr(fu, "get_available_gpu_memory", lambda *a, **k: seq.pop(0) if len(seq) > 1 else seq[0])
    monkeypatch.setattr(dw, "is_cuda", lambda: True)
    monkeypatch.setattr(dw, "_draft_place_wait", lambda w, need: values[-1], raising=False)   # no real sleeping / empty_cache


def _flaky_worker(fail_n, exc=OOM):
    w, calls, installed = _worker()
    state = {"n": 0}

    def init(capture_decode_cuda_graph=True):
        calls.append(capture_decode_cuda_graph)
        if capture_decode_cuda_graph:
            state["n"] += 1
            if state["n"] <= fail_n:
                raise exc

    w._draft_worker.init_cuda_graphs = init
    return w, calls, installed


def test_an_oom_in_the_capture_is_retried_after_the_place_is_released(monkeypatch, caplog):
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    caplog.set_level("INFO")
    _free(monkeypatch, 0.5)
    w, calls, installed = _flaky_worker(1)
    dw.DFlashWorkerV2.init_cuda_graphs(w)
    assert calls == [True, True] and installed == [], "captured on the second attempt, no eager runner"
    msgs = [r.getMessage() for r in caplog.records]
    assert any("FORMHP-DRAFT-GRAPH OOM attempt 1/3" in m and "256" in m for m in msgs)
    assert any("CAPTURED after 2 attempt(s)" in m for m in msgs)


def test_a_capture_that_never_fits_ends_the_boot_named_not_eager(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    _free(monkeypatch, 0.5)
    w, calls, installed = _flaky_worker(99)
    with pytest.raises(dw.DraftGraphCaptureDefect) as ei:
        dw.DFlashWorkerV2.init_cuda_graphs(w)
    assert installed == [], "no eager runner was installed"
    assert "never eager" in str(ei.value) and "3 attempt(s)" in str(ei.value) and "OutOfMemory" in str(ei.value) or "out of memory" in str(ei.value)
    assert len(calls) == 3


def test_a_non_oom_capture_error_is_a_defect_too_without_retries(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    _free(monkeypatch, 2.0)
    w, calls, installed = _flaky_worker(99, exc=ValueError("num_qo_heads 32 should be divisible by num_kv_heads 6"))
    with pytest.raises(dw.DraftGraphCaptureDefect):
        dw.DFlashWorkerV2.init_cuda_graphs(w)
    assert calls == [True] and installed == []


def test_the_gate_below_the_near_oom_line_is_a_defect_after_the_wait(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    _free(monkeypatch, 0.38)
    w, calls, installed = _worker()
    with pytest.raises(dw.DraftGraphCaptureDefect) as ei:
        dw.DFlashWorkerV2.init_cuda_graphs(w)
    assert calls == [] and installed == [] and "0.38" in str(ei.value)


def test_the_user_switch_keeps_the_old_named_eager_fallback(monkeypatch, caplog):
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_DRAFT_GRAPH_EAGER_OK", "1")
    _free(monkeypatch, 0.5)
    w, calls, installed = _flaky_worker(99)
    dw.DFlashWorkerV2.init_cuda_graphs(w)
    assert len(installed) == 1 and any("FORMHP-DRAFT-GRAPH FALLBACK EAGER" in r.getMessage() for r in caplog.records)


def test_mutant_the_silent_eager_fallback_is_caught(monkeypatch):
    """MUTANT = the old ``_formhp_draft_eager_fallback`` (install the eager runner, return). The 'never fits' test is red against it."""
    monkeypatch.setattr(dw, "_draft_capture_defect", lambda w, exc, n: w._formhp_draft_eager_fallback(exc), raising=False)
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    _free(monkeypatch, 0.5)
    w, calls, installed = _flaky_worker(99)
    dw.DFlashWorkerV2.init_cuda_graphs(w)       # no raise: the mutant swallowed it
    with pytest.raises(AssertionError):
        assert installed == []
