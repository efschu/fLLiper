# SPDX-License-Identifier: Apache-2.0
"""formhp-pfcppenv-1105: no environment reads on the per-slice / per-round paths. CPU only, plain pytest, never -n.

230cq timeline: 647 ms a minute in ``os.environ`` (``encode <frozen os>:765``) on the scheduler / lane threads -- the prefill pass's
flag spin asked ``formhp_pfcpp.enabled()`` (a raw ``os.environ.get``) on every slice; every decode round paid the FORMHP-PFGAP switch
(registry read) in ``emit`` and the pause-line switch in ``formhp_prefill_first.note_iteration`` although both only act on extend
passes.

Pinned here:
* ``enabled()`` reads the environment ONCE per process (mutant "env read per call" -> red), also across many C++ flag-spin slices;
* a pure decode iteration runs no prefill-only part of FORMHP-PFGAP (switch, span copy, line, plan feed) and neither instrument reads
  the environment in it;
* what IS per iteration stays per iteration (danger direction "decode rounds skipped -> other numbers"): the majflt booking of decode
  passes, the FEATURE-EFFECT window clock and the prefill-first pause stamped at the last DECODE round before the prefill.
"""

from __future__ import annotations

import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import feature_effect as FE  # noqa: E402
from flliper.srt import formhp_majflt_effect as MF  # noqa: E402
from flliper.srt import formhp_pfgap as G  # noqa: E402
from flliper.srt import formhp_prefill_first as PF  # noqa: E402
from flliper.srt.layers.moe import formhp_pfcpp as PC  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class _CountEnv(os._Environ):
    """``os.environ`` with a read counter (``os.environ.get`` and ``os.getenv`` both end in ``__getitem__``)."""

    n = 0

    def __getitem__(self, k):
        type(self).n += 1
        return super().__getitem__(k)


def _counting_environ(monkeypatch):
    e = os.environ
    monkeypatch.setattr(os, "environ", _CountEnv(e._data, e.encodekey, e.decodekey, e.encodevalue, e.decodevalue))
    _CountEnv.n = 0
    return _CountEnv


def _batch(kind, rows=0, reqs=()):
    fm = types.SimpleNamespace(is_extend=lambda: kind == "extend", is_decode=lambda: kind == "decode")
    return types.SimpleNamespace(forward_mode=fm, reqs=list(reqs), extend_num_tokens=rows)


def _sched(seats=1):
    rb = types.SimpleNamespace(reqs=list(range(seats)), is_empty=lambda: seats == 0)
    return types.SimpleNamespace(running_batch=rb, chunked_req=None)


@pytest.fixture(autouse=True)
def _fresh():
    PF.reset_for_tests()
    FE.reset_for_tests()
    saved = dict(MF._S)
    for k in MF._S:
        MF._S[k] = None
    yield
    PF.reset_for_tests()
    FE.reset_for_tests()
    MF._S.update(saved)


# --------------------------------------------------------------------------------------------------------------------------------
# 1. formhp_pfcpp.enabled(): once per process
# --------------------------------------------------------------------------------------------------------------------------------
def test_enabled_reads_the_environment_once_per_process(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_PF_CPP", raising=False)
    PC.reset_for_tests()
    C = _counting_environ(monkeypatch)
    assert all(PC.enabled() for _ in range(1000))
    assert C.n == 1, f"enabled() read the environment {C.n}x for 1000 calls (once per process wanted)"


def test_the_switch_off_is_decided_once_and_reset_reads_again(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PF_CPP", "0")
    PC.reset_for_tests()
    assert not PC.enabled()
    assert PC.lib("cpu") is None and PC.wait_u32(torch.zeros(8, dtype=torch.uint8), 0, 0, 0.0) is None  # off = the Python path
    monkeypatch.setenv("FLLIPER_FORMHP_PF_CPP", "1")
    assert not PC.enabled()  # a boot switch: not re-read behind the process' back
    PC.reset_for_tests()
    assert PC.enabled()


def test_flag_spin_slices_read_no_environment(monkeypatch):
    """The prefill pass's spin (formhp_exchange._spin_flag -> wait_u32 -> _wait -> lib -> enabled) once per slice."""
    monkeypatch.delenv("FLLIPER_FORMHP_PF_CPP", raising=False)
    PC.reset_for_tests()
    PC.prepare(("cpu",), wait=True)
    assert PC.lib("cpu") is not None, "the CPU build of libformhp_pf did not load"
    win = torch.zeros(16, dtype=torch.uint8)
    win[4:8].view(torch.uint32)[0] = 7
    C = _counting_environ(monkeypatch)
    for _ in range(200):
        got = PC.wait_u32(win, 4, 7, 0.0)
        assert got is not None and got[0] and got[1] == 7
        hdr = PC.wait_u32_hdr(win, 4, 7, 0.0, 0)
        assert hdr is not None and hdr[0]
    assert C.n == 0, f"{C.n} environment reads in 400 flag-spin slices"


# --------------------------------------------------------------------------------------------------------------------------------
# 2. a pure decode iteration: no prefill-only work, no environment read in FORMHP-PFGAP emit / FORMHP-PREFILL-FIRST
# --------------------------------------------------------------------------------------------------------------------------------
def test_pure_decode_iteration_runs_no_prefill_part_and_reads_no_environment(monkeypatch):
    calls = {"on": 0, "plan": 0}
    real_on = G.on

    def counting_on():
        calls["on"] += 1
        return real_on()

    monkeypatch.setattr(G, "on", counting_on)
    monkeypatch.setattr(FE, "observe_plan", lambda *a, **k: calls.__setitem__("plan", calls["plan"] + 1))
    s, dec = _sched(), _batch("decode")
    G.begin()
    G.emit(s, dec, 0.1)
    PF.note_iteration(s, dec)  # the first call names the ON line and decides the pause-line switch
    lines = []
    monkeypatch.setattr(G.logger, "info", lambda msg, *a, **k: lines.append(msg))
    C = _counting_environ(monkeypatch)
    for _ in range(100):
        G.begin()
        n0 = C.n  # begin's own reads (FEATURE-EFFECT window clock) are not this test's subject
        assert G.emit(s, dec, 0.1) is None
        assert PF.note_iteration(s, dec) is None
        assert C.n == n0, "FORMHP-PFGAP emit / FORMHP-PREFILL-FIRST read the environment in a decode iteration"
    assert calls == {"on": 0, "plan": 0} and not lines
    # the same pass as an extend: the switch, the line and the plan feed run (the prefill part itself is unchanged)
    G.begin()
    G.add("fit", 2.0)
    line = G.emit(s, _batch("extend", rows=1024, reqs=[types.SimpleNamespace(rid="r1")]), 5.0)
    assert line is not None and "rows=1024" in line and "fit_ms=2.0" in line and "other_ms=3.0" in line
    assert calls == {"on": 1, "plan": 1}


# --------------------------------------------------------------------------------------------------------------------------------
# 3. danger direction: what is per iteration stays per iteration (same numbers as before)
# --------------------------------------------------------------------------------------------------------------------------------
def test_decode_iterations_still_book_majflt_and_tick_the_feature_effect_window(monkeypatch):
    monkeypatch.delenv("FLLIPER_FEATURE_EFFECT", raising=False)
    ticks = []
    real_tick = FE.tick
    monkeypatch.setattr(FE, "tick", lambda *a, **k: (ticks.append(1), real_tick(*a, **k))[1])
    s, dec = _sched(), _batch("decode")
    for _ in range(5):
        G.begin()
        G.emit(s, dec, 0.1)
    G.begin()
    assert len(ticks) == 6, "the FEATURE-EFFECT window clock must tick on every iteration (decode-only windows close there)"
    f = FE._FEATURES.get(MF.NAME)
    # the overlap shift (review 84 (3a)): pass N owns iteration N+1 and is booked when THAT closes -- passes 1..4 of the 5 are booked
    assert f is not None and f.counters.get("decode_passes") == 4.0, "majflt books every decode pass (decode_passes)"
    G.emit(s, dec, 0.1)
    G.begin()
    assert f.counters.get("decode_passes") == 5.0


def test_the_pause_starts_at_the_last_decode_round_before_the_prefill():
    s = _sched(seats=1)
    assert PF.note_iteration(s, _batch("decode"), now=1.0) is None
    assert PF.note_iteration(s, _batch("decode"), now=2.0) is None  # the last decode round before the prefill
    assert PF.note_iteration(s, _batch("extend", rows=4096), now=3.0) is None
    line = PF.note_iteration(s, _batch("decode"), now=5.0)
    assert line is not None and "pauses=1" in line and "max_pause_ms=3000.0" in line and "first_pf_to_decode_ms=2000.0" in line
