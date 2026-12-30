# SPDX-License-Identifier: Apache-2.0
"""cxx-dauerschleife-1106 §17 (230df bs6 23:13-23:15: 112 RUNs ended ``why=mapper`` after ~13 rounds -- the host bound of the
draft-window mapper falls by 2 x bs x block per round while the exact free count stays high, "bound 37 -> exact 3627"; each restart cost
~32 ms of card time at bs6, 2.97 ms per round): the RUN's start reads the exact count whenever the bound does not cover the FULL grant,
and inside the RUN a low bound asks for a pause at the next round boundary, reads the exact count there and rebases the gate's bound --
no run end. One pause serves every asker (swap commit + mapper refresh in the same window: never a second ``request_pause`` over a round
already waiting at its pause)."""

from __future__ import annotations

import logging
import types

import pytest

torch = pytest.importorskip("torch")

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=40, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass


def _w2():
    import test_formhp_cxxrun_s2b2_1105 as w2

    return w2


def test_a_low_bound_refreshes_inside_the_run_instead_of_ending_it(monkeypatch, caplog):
    w2 = _w2()
    from flliper.srt.speculative import formhp_round_loop as rl

    caplog.set_level(logging.INFO)
    monkeypatch.delenv("FLLIPER_FORMHP_CXXRUN_MAPPER_EXACT", raising=False)
    s, w = w2._loop(rl.lib(), monkeypatch, max_tokens=160, mapper_slots=2 * w2.ROWS * w2.BLOCK * 6 + 1, snapshot_lag=True)
    w2._check_streams(w)
    assert not w.mismatch, w.mismatch[:3]
    st = s.__dict__["_cxxrun"]
    ends = [(e.why, e.rounds) for e in w.runs]
    print("CXXRUN-S17 runs", ends, "refresh", w.run.counts.get("mapper_refresh"), "exacts", w.m.exacts)
    # the bound ends no run any more; on a busy machine the first RUN's pause may land behind the gate's own limit (6 rounds here), once in twenty runs
    assert all(why != "mapper" for why, _n in ends[1:]), ends
    assert w.run.counts.get("mapper_refresh", 0) >= 3, w.run.counts
    assert st.boundaries >= 3 and "mapper_bound" not in st.fallbacks
    assert any("stage=run boundary mapper_refresh n=1 " in m for m in caplog.messages)
    run_rounds = [p for p in s.processed if p[1]]
    assert len(run_rounds) >= 0.8 * len(s.processed), (len(run_rounds), len(s.processed))


def test_switch_off_keeps_the_old_short_runs(monkeypatch):
    w2 = _w2()
    from flliper.srt.speculative import formhp_round_loop as rl

    monkeypatch.setenv("FLLIPER_FORMHP_CXXRUN_MAPPER_EXACT", "0")
    s, w = w2._loop(rl.lib(), monkeypatch, max_tokens=160, mapper_slots=2 * w2.ROWS * w2.BLOCK * 6 + 1, snapshot_lag=True)
    w2._check_streams(w)
    assert sum(1 for e in w.runs if e.why == "mapper") >= 3
    assert not w.run.counts.get("mapper_refresh")


def test_swap_commit_and_mapper_refresh_share_one_pause(monkeypatch, caplog):
    """Both askers in the same RUN (swap every 5 rounds, a low mapper bound): every pause is seen and resumed (first build: the second
    asker re-armed a pause the engine already waited at -> ``at`` reset, 30 s pause timeout, RUN off),
    the streams equal the reference, commits and refreshes happen inside the runs."""
    w2 = _w2()
    from flliper.srt.speculative import formhp_round_loop as rl

    caplog.set_level(logging.INFO)
    monkeypatch.delenv("FLLIPER_FORMHP_CXXRUN_MAPPER_EXACT", raising=False)
    s, w = w2._loop(rl.lib(), monkeypatch, max_tokens=160, swap_every=5, mapper_slots=2 * w2.ROWS * w2.BLOCK * 6 + 1, snapshot_lag=True)
    try:
        w2._check_streams(w)
        assert not w.mismatch, w.mismatch[:3]
        print("CXXRUN-S17-BOTH runs", [(e.why, e.rounds, e.events) for e in w.runs], w.run.counts, "commits", w.g.swap.commits,
              "processed", len(s.processed))
        assert w.run.counts.get("run_boundary_commits", 0) >= 2, w.run.counts
        assert w.run.counts.get("mapper_refresh", 0) >= 2, w.run.counts
        # a 193-slot mapper (6 rounds of bound): the first RUN's pause may land behind the gate's own limit once
        assert sum(1 for e in w.runs if e.why == "mapper") <= 1, [(e.why, e.rounds) for e in w.runs]
        run_rounds = [p for p in s.processed if p[1]]
        assert len(run_rounds) >= 0.8 * len(s.processed), (len(run_rounds), len(s.processed))
    finally:
        import os as _os

        _os.close(w.pipe_r)
        w.pipe_w.close()


def test_ask_pause_never_rearms_a_pending_pause():
    from flliper.srt.speculative import formhp_df_run as dfr

    calls = []
    p = types.SimpleNamespace(req=0, resume=0, at=0)
    drv = types.SimpleNamespace(pause=p, request_pause=lambda: (calls.append(1), setattr(p, "req", 7), setattr(p, "resume", 0)))
    dfr._ask_pause(drv)
    assert calls == [1]
    dfr._ask_pause(drv)  # armed, not reached yet: not asked again
    assert calls == [1]
    p.req, p.at = 0, 8  # the engine arrived: it cleared req and set at = round + 1 (formhp_rl_host_pause)
    dfr._ask_pause(drv)  # a second asker: nothing re-armed (at stays, the scheduler sees the paused round)
    assert calls == [1] and p.at == 8
    p.resume = 8  # resumed: the next ask arms a new pause
    dfr._ask_pause(drv)
    assert calls == [1, 1]


def test_the_refresh_rebases_the_gate_to_the_exact_count():
    """mapper_lb = exact + (r - first_round) x per_round: the gate (mapper_lb - (done + 1) x per) sees exactly the exact count at round r."""
    from flliper.srt.speculative import formhp_df_run as dfr

    st = dfr.DfRun.__new__(dfr.DfRun)
    st.lag, st.counts, st._said = 2, {}, set()
    m = types.SimpleNamespace(_host_free_lb=40)

    def boundary(mm, need, reclaim=True):
        assert reclaim is False  # review M3: inside an open run the refresh never reclaims
        mm._host_free_lb = 3627
        return ""

    st._mapper_boundary = boundary
    gate = types.SimpleNamespace(first_round=100, mapper_lb=500, mapper_per_round=96)
    cur = types.SimpleNamespace(m=m, ent=types.SimpleNamespace(driver=types.SimpleNamespace(gate=gate)), per_round=96, first=100)
    st._mapper_refresh(cur, 113)
    assert gate.mapper_lb == 3627 + 13 * 96
    done = 113 - gate.first_round
    assert gate.mapper_lb - (done + 1) * 96 == 3627 - 96  # round 113 may run: it books its own 96
    assert st.counts["mapper_refresh"] == 1
    st._mapper_boundary = lambda mm, need, reclaim=True: "exact free 10 < need 288 after the reclaim"
    st._mapper_refresh(cur, 120)
    assert gate.mapper_lb == 3627 + 13 * 96 and st.counts["mapper_refresh_short"] == 1  # short: the gate ends the run as before


@pytest.mark.parametrize("on", [True, False])
def test_the_offer_reads_the_exact_count_for_the_full_grant(monkeypatch, on):
    """Review T1 (06.11.): the offer RUNS -- a bound between the minimum (lag + 1 rounds) and the full grant: with §17 one exact read and
    the gate starts on the exact count; off: no read, the gate takes the stale bound (and cuts the grant to it)."""
    w2 = _w2()
    from flliper.srt.speculative import formhp_round_loop as rl

    monkeypatch.setenv("FLLIPER_FORMHP_CXXRUN_MAPPER_EXACT", "1" if on else "0")
    w = w2.World(rl.lib(), snapshot_lag=True)
    try:
        w2._armed(w)
        per = 2 * w2.ROWS * w2.BLOCK
        lag = int(w.run.lag)
        need, full = per * (lag + 1), per * (int(w.run.grant) + lag + 1)
        stale = need + per  # covers the start, not the full grant
        assert need <= stale < full
        w.m._host_free_lb = stale
        x0 = w.m.exacts
        offer = w.run.offer(w.batch)
        assert not isinstance(offer, str), offer
        drv = offer[0]
        if on:
            assert w.m.exacts == x0 + 1 and int(drv.gate.mapper_lb) == int(w.m._free_count) > full
        else:
            assert w.m.exacts == x0 and int(drv.gate.mapper_lb) == stale
        w.run.cancel(w.batch)
    finally:
        w.close()
