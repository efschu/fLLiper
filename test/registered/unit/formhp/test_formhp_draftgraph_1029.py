"""formhp-draftgraph-1029: the Form B solo host gates the draft decode capture at the near-OOM line, not at 1.0 GB.

formb177B/178nl/179/179h1 left 0.28-0.99 GB free after the target backend; upstream's ``available_mem < 1.0`` gate -- the ~1 GB
corridor line enforced at run time, against the rule of 24.10. -- skipped the capture, the drafter ran eager and the chained
draft launch (DSTEP x_chain) grew from 1.7 to ~9 ms of host launches: bs1 18.1-18.8 ms per round against 16.3-16.9 in the boots
that happened to keep >= 1.0 GB (177A, 178d). The hard line is near-OOM (400 MiB); a capture that still does not fit raises
into the named eager fallback.
"""

import types

import pytest

from flliper.srt.speculative import dflash_worker_v2 as dw

from test_formhp_draft_graph_heads_1026 import _worker


def _free(monkeypatch, *values):
    import flliper.srt.utils as fu

    seq = list(values)
    monkeypatch.setattr(fu, "get_available_gpu_memory", lambda *a, **k: seq.pop(0) if len(seq) > 1 else seq[0])
    monkeypatch.setattr(dw, "is_cuda", lambda: True)


@pytest.mark.parametrize("free_gb", [0.99, 0.79, 0.41])
def test_solo_host_captures_below_one_gb(monkeypatch, caplog, free_gb):
    """formb179 had 0.99 GB, formb178nl 0.79: the capture runs (the corridor line is a plan target)."""
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    monkeypatch.delenv("FLLIPER_FORMHP_DRAFT_GRAPH_FLOOR", raising=False)
    caplog.set_level("INFO")
    _free(monkeypatch, free_gb, free_gb - 0.24)
    w, calls, installed = _worker()
    dw.DFlashWorkerV2.init_cuda_graphs(w)
    assert calls == [True] and installed == []
    msgs = [r.getMessage() for r in caplog.records]
    assert not any("Disable DFLASH draft cuda graph" in m for m in msgs)
    cap = [m for m in msgs if "FORMHP-DRAFT-GRAPH DFLASH draft decode cuda graph CAPTURED" in m]
    assert len(cap) == 1 and f"free before {free_gb:.2f} GB" in cap[0] and "the capture took 0.24 GB" in cap[0]


def test_below_near_oom_still_skips(monkeypatch, caplog):
    """The one hard line: under 400 MiB free the capture is not attempted (formhp-bootfix-1110: only with the user switch, else a named defect)."""
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_DRAFT_GRAPH_EAGER_OK", "1")
    _free(monkeypatch, 0.38)
    w, calls, installed = _worker()
    dw.DFlashWorkerV2.init_cuda_graphs(w)
    assert calls == [False]
    assert any(
        "Disable DFLASH draft cuda graph because only 0.38 GB" in r.getMessage() and "gate 0.39 GB" in r.getMessage()
        for r in caplog.records
    )


def test_capture_oom_falls_back_eager(monkeypatch, caplog):  # formhp-bootfix-1110: with the user switch only
    """A capture that does not fit at 0.5 GB raises into the named eager fallback, not a dead boot (formhp-bootfix-1110: only with the user switch)."""
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_DRAFT_GRAPH_EAGER_OK", "1")
    _free(monkeypatch, 0.5)
    w, calls, installed = _worker(capture_raises=RuntimeError("CUDA out of memory. Tried to allocate 512.00 MiB"))
    dw.DFlashWorkerV2.init_cuda_graphs(w)
    assert calls == [True] * 3   # formhp-bootfix-1110: two named retries after the place release come first
    assert len(installed) == 1
    assert any("FORMHP-DRAFT-GRAPH FALLBACK EAGER" in r.getMessage() for r in caplog.records)


def test_switch_off_keeps_the_one_gb_gate(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_DRAFT_GRAPH_FLOOR", "0")
    _free(monkeypatch, 0.99)
    w, calls, installed = _worker()
    dw.DFlashWorkerV2.init_cuda_graphs(w)
    assert calls == [False]


@pytest.mark.parametrize("formhp,solo_host", [(False, True), (True, False)])
def test_gate_stays_one_gb_off_the_form_b_solo_host(monkeypatch, formhp, solo_host):
    if formhp:
        monkeypatch.setenv("FLLIPER_FORMHP", "1")
    else:
        monkeypatch.delenv("FLLIPER_FORMHP", raising=False)
    w = types.SimpleNamespace(_spec_solo_is_host=solo_host)
    assert dw.DFlashWorkerV2._draft_graph_min_free_gb(w) == 1.0


def test_gate_is_the_near_oom_line(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    w = types.SimpleNamespace(_spec_solo_is_host=True)
    assert dw.DFlashWorkerV2._draft_graph_min_free_gb(w) == pytest.approx(400 / 1024)
