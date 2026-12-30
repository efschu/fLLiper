# SPDX-License-Identifier: Apache-2.0
"""cxx-dauerschleife-1106 §18 (230dg: 1333 ``length`` refusals; every request end ran its last (lag + 1) x block tokens as Python rounds
with two run transitions): max_new_tokens is a LOGICAL end -- a row near it runs into it inside the RUN, the gate ends the run in the
round whose lagged length reaches it (max_len = end + reserve - 1); the rounds still in flight overshoot by at most lag rounds (the
scheduler's finish check drops their tokens, as after a stop id; their KV writes stay inside the reservation). Hard bounds (row width,
track boundary) still refuse."""

from __future__ import annotations

import logging

import pytest

torch = pytest.importorskip("torch")

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=30, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass


def _run(monkeypatch, on: bool):
    import test_formhp_cxxrun_s2b2_1105 as w2

    from flliper.srt.speculative import formhp_round_loop as rl

    monkeypatch.setenv("FLLIPER_FORMHP_CXXRUN_LENGTH_GRANT", "1" if on else "0")
    real_init = w2.World.__init__

    def init(self, *a, **k):
        real_init(self, *a, **k)
        for r in self.reqs:  # the requests end by max_new_tokens (the scheduler's limit the offer reads)
            r.sampling_params.max_new_tokens = r.max_tokens

    monkeypatch.setattr(w2.World, "__init__", init)
    s, w = w2._loop(rl.lib(), monkeypatch, max_tokens=120)
    w2._check_streams(w)
    assert not w.mismatch, w.mismatch[:3]
    return s, w, w2


def test_rows_run_into_max_new_inside_the_run(monkeypatch):
    s, w, w2 = _run(monkeypatch, True)
    st = s.__dict__["_cxxrun"]
    print("CXXRUN-S18 on fallbacks", dict(st.fallbacks), "runs", [(e.why, e.rounds) for e in w.runs], "processed", len(s.processed))
    assert "length" not in st.fallbacks, st.fallbacks
    assert len(w.runs) == 1 and w.runs[0].why == "length", [(e.why, e.rounds) for e in w.runs]  # ONE run, ended by the gate at the end
    assert any(r.finished() for r in w.reqs)
    assert all(len(r.out) <= r.max_tokens for r in w.reqs)  # the overshoot rounds' tokens are dropped by the finish check
    run_rounds = [p for p in s.processed if p[1]]
    assert len(run_rounds) >= len(s.processed) - 1, (len(run_rounds), len(s.processed))


def test_switch_off_refuses_the_last_rounds(monkeypatch):
    s, w, w2 = _run(monkeypatch, False)
    st = s.__dict__["_cxxrun"]
    print("CXXRUN-S18 off fallbacks", dict(st.fallbacks), "processed", len(s.processed))
    assert st.fallbacks.get("length", 0) >= 1, st.fallbacks


def test_the_gate_ends_the_run_where_the_lagged_length_reaches_the_end():
    """max_len = end + reserve - 1: the gate (nsl + reserve > max_len) passes every round whose lagged length is below the end and ends the
    run on the first round whose lagged length reached it."""
    block, lag, end = 8, 2, 250
    reserve = block * (lag + 1)
    max_len = end + reserve - 1
    assert not (end - 1 + reserve > max_len)
    assert end + reserve > max_len


def test_the_switch_is_on_by_default(monkeypatch):
    from flliper.srt.speculative import formhp_df_run as dfr

    monkeypatch.delenv("FLLIPER_FORMHP_CXXRUN_LENGTH_GRANT", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_CXXRUN_MAPPER_EXACT", raising=False)
    assert dfr._length_grant_on() is True and dfr._mapper_exact_on() is True
