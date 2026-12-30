"""formhp-majflt-1102 (+ review 84): FEATURE-EFFECT cold_stream_major_faults -- the major faults of each scheduler iteration booked to the
PREVIOUS pass (event_loop_overlap: pass N's forward finishes in iteration N+1), idle iterations to nothing, NO_DATA without a prefill."""
from __future__ import annotations

import os
import re
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import feature_effect as fe  # noqa: E402
from flliper.srt import formhp_majflt_effect as mf  # noqa: E402


def _batch(extend, rows=0):
    return types.SimpleNamespace(forward_mode=types.SimpleNamespace(is_extend=lambda: extend), extend_num_tokens=rows)


def _line(t):
    t[0] += 61.0
    lines = [x for x in fe.tick() if "name=cold_stream_major_faults" in x]
    return dict(re.findall(r"(\w+)=(\S+)", lines[0])) if lines else None


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    fe.reset_for_tests()
    mf._S.update(flt=None, t=None, cur=None, prev=None)
    mf._TH.clear()
    yield
    fe.reset_for_tests()


def test_faults_of_an_iteration_go_to_the_previous_pass(monkeypatch):
    t = [100.0]
    monkeypatch.setattr(fe, "_clock", lambda: t[0])
    mf.on_begin(now=0.0, flt=1000); mf.note_batch(_batch(True, 10000))   # iteration 1 launches the 10k prefill
    mf.on_begin(now=0.5, flt=1001); mf.note_batch(_batch(False))         # iteration 2: the prefill's forward finishes here
    mf.on_begin(now=10.5, flt=6001); mf.note_batch(None)                 # iteration 2 closes: 5000 faults -> the PREFILL (pass 1)
    mf.on_begin(now=10.6, flt=6004)                                      # iteration 3 (idle) closes: 3 faults -> the decode pass 2
    mf.on_begin(now=11.0, flt=6100)                                      # iteration 4 closes after an IDLE pass: booked to nothing
    f = _line(t)
    assert f["verdict"] == "IMPL_GAP" and f["p90"].startswith("5000") and f["prefill_passes"] == "1", f
    assert f["faults_per_krow_p50"] == "500.0" and f["pass_ms_p50"] == "10000", f
    assert f["decode_faults"] == "3" and f["decode_passes"] == "1", f   # the idle iteration's 96 faults are nobody's


def test_a_decode_only_window_is_no_data_never_ok(monkeypatch):
    t = [100.0]
    monkeypatch.setattr(fe, "_clock", lambda: t[0])
    mf.on_begin(now=0.0, flt=0); mf.note_batch(_batch(False))
    mf.on_begin(now=1.0, flt=10); mf.note_batch(_batch(False))
    mf.on_begin(now=2.0, flt=50000)
    f = _line(t)
    assert f["verdict"] == "NO_DATA" and f["decode_faults"] == "49990" and f["prefill_passes"] == "0", f


def test_no_fault_in_a_prefill_pass_is_ok(monkeypatch):
    t = [100.0]
    monkeypatch.setattr(fe, "_clock", lambda: t[0])
    mf.on_begin(now=0.0, flt=7); mf.note_batch(_batch(True, 4096))
    mf.on_begin(now=1.0, flt=7); mf.note_batch(None)
    mf.on_begin(now=2.0, flt=7)
    assert _line(t)["verdict"] == "OK"
    assert mf._majflt() >= 0


def test_who_and_where_the_faults_are(monkeypatch):
    """formhp-majfltwho-1103: the line names the threads that took the faults and the swap / file split of this process."""
    import threading

    mf.thread_faults()  # baseline
    got = mf.thread_faults()
    assert got == "-" or ":" in got
    ru = mf.rollup_mib()
    assert {"Swap", "Pss_Anon", "Pss_File", "Pss_Shmem"} <= set(ru) and all(v >= 0 for v in ru.values())
    t = [100.0]
    monkeypatch.setattr(fe, "_clock", lambda: t[0])
    mf.on_begin(now=0.0, flt=7); mf.note_batch(_batch(True, 4096))
    mf.on_begin(now=1.0, flt=9); mf.note_batch(None)
    mf.on_begin(now=2.0, flt=9)
    f = _line(t)
    for k in ("top_threads", "swap_mib", "pss_anon_mib", "pss_file_mib", "pss_shmem_mib"):
        assert k in f, k
