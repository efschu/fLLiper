# SPDX-License-Identifier: Apache-2.0
"""formhp-tiercost-gate-1109 (side job ``formhp-tier-cost-lk``): the Tobit line fit only runs when the window's data really changed.

Befund (boot 696afd444): every tick refitted up to 3 classes, 11-26 ms of CPU holding the GIL per tick, 13 ticks a minute; the
"< 10 % new lines -> take the last fit" gate sat on the upper-bound branch only. Pinned here:
  * the gate on the line-fit branch (no new line = no fit; fewer than LK_REFIT_FRAC of the window = the last result with current counts; more = a fit),
    on the None result and on the bound branch, a changed fit configuration never gets the old result;
  * results=0 / applies=0 of FORMHP-ROUND-SIDE for this job is BY DESIGN (the tick swaps its own cache and publishes on the side thread, nothing is
    handed over): the real worker runs the job, the fits land in the recorder's cache (the consumers read it), and the count line names the job's
    effect (fits_run / fits_skipped, tick ms p90 / max, ticks that met a decode round);
  * the start / end ns ring of the ticks (<= LK_RING, no log line per tick) and the inline fallback (no side worker) is counted. CPU only."""

from __future__ import annotations

import logging
import os
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from flliper.srt import formhp_round_side as rs  # noqa: E402
from flliper.srt import formhp_roundgap as rg  # noqa: E402
from flliper.srt import formhp_tier_cost as tc  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

from test_formhp_classcost_lookup_1107 import M, X4, X16, _censored_world, _drive_lk  # noqa: E402
from test_formhp_p1_cascade_1107 import _recorder  # noqa: E402

register_cpu_ci(est_time=20, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setattr(tc, "LK_STRIDE", 1)
    rs.reset_for_tests()
    rg.reset_for_tests()
    tc._RG_HIGH[0] = 0                                                         # the round source is monotone; the test's own reset of roundgap restarts it
    yield
    rs.reset_for_tests()
    rg.reset_for_tests()


def _line_window(lines=16, n=100, share=0.5, seed=0):
    """A window of ``lines`` lines whose class has a point estimate (state fit)."""
    p, x, y, c = _censored_world(share, n=lines * n, seed=seed)
    w = tc.LkWindow()
    for k in range(lines):
        sl = slice(k * n, (k + 1) * n)
        w.add(p[sl], x[sl], y[sl], c[sl], 8.0)
    return w, (p, x, y, c)


def _count(monkeypatch, name):
    calls = []
    orig = getattr(tc, name)
    monkeypatch.setattr(tc, name, lambda *a, **k: calls.append(1) or orig(*a, **k))
    return calls


def _more(w, data, n=100, k=0):
    p, x, y, c = data
    sl = slice(k * n, (k + 1) * n)
    w.add(p[sl], x[sl], y[sl], c[sl], 8.0)


# --- 1) the gate ---------------------------------------------------------------------------------------------------------------------------

def test_no_new_line_no_fit_and_fewer_than_ten_percent_new_lines_take_the_last_result(monkeypatch):
    w, data = _line_window()
    calls = _count(monkeypatch, "tobit_line")
    f0 = w.fit()
    assert f0["state"] == "fit" and len(calls) == 1 and (w.fits_run, w.fits_skipped) == (1, 0)
    for _ in range(3):                                                        # no new data: not one more Newton iteration
        f = w.fit()
        assert f["per_lookup_us"] == f0["per_lookup_us"] and f["state"] == "fit"
    assert len(calls) == 1 and (w.fits_run, w.fits_skipped) == (1, 3)
    _more(w, data, k=1)                                                       # ONE new line of 16: 1 < 0.1 x 16 = 1.6 -> still the last result
    f = w.fit()
    assert len(calls) == 1 and f["per_lookup_us"] == f0["per_lookup_us"] and f["lines"] == 16.0 and w.fits_skipped == 4
    _more(w, data, k=2)                                                       # the second new line: 2 >= 1.6 -> a fit
    f = w.fit()
    assert len(calls) == 2 and (w.fits_run, w.fits_skipped) == (2, 4) and f["state"] == "fit"
    f2 = w.fit()                                                              # and the next call is gated again
    assert len(calls) == 2 and f2["per_lookup_us"] == f["per_lookup_us"]


def test_a_reused_result_is_the_fit_a_fresh_window_gives_and_a_copy_the_caller_may_change(monkeypatch):
    w, data = _line_window(seed=3)
    a = w.fit()
    a["per_lookup_us"] = -1.0                                                 # a consumer scribbling on its result never reaches the cache
    b = w.fit()
    fresh, _ = _line_window(seed=3)
    assert b["per_lookup_us"] > 0 and abs(b["per_lookup_us"] - fresh.fit()["per_lookup_us"]) < 1e-12
    assert b is not w.fit()


def test_a_small_window_refits_on_every_new_line(monkeypatch):
    w, data = _line_window(lines=3)
    calls = _count(monkeypatch, "tobit_line")
    w.fit()
    w.fit()
    assert len(calls) == 1
    _more(w, data, k=1)                                                       # 1 new of 4 lines: 1 >= 0.4 -> fit
    w.fit()
    assert len(calls) == 2


def test_a_none_result_is_gated_too_and_a_changed_configuration_never_gets_the_old_result(monkeypatch):
    p, x, y, c = _censored_world(0.5, n=1600)
    w = tc.LkWindow()
    for k in range(16):
        sl = slice(k * 100, (k + 1) * 100)
        w.add(p[sl], np.full(100, 3.0), y[sl], c[sl])                         # no spread of the lookups: no slope, tobit_line gives None
    calls = _count(monkeypatch, "tobit_line")
    assert w.fit() is None and w.fit() is None and w.fit() is None
    assert len(calls) == 1 and (w.fits_run, w.fits_skipped) == (1, 2)
    w2, _ = _line_window()
    assert w2.fit()["state"] == "fit"
    monkeypatch.setattr(tc, "NEWTON_ITERS", 1)
    monkeypatch.setattr(tc, "NEWTON_TOL", 1e-30)
    assert w2.fit()["state"] == "young"                                       # the configuration is part of the cache key


def test_the_bound_branch_uses_the_same_rule_and_a_not_identified_bound_is_gated(monkeypatch):
    rng = np.random.default_rng(1)
    n = 100
    w = tc.LkWindow()
    xs, ys, cs = [], [], []
    for _ in range(16):
        x = rng.integers(1, 25, n).astype(float)
        lat = 30.0 + 2.0 * x + rng.normal(0, 10, n)
        c = np.full(n, np.quantile(lat, 0.97))
        w.add(np.ones(n), x, np.maximum(lat, c), c, 8.0)
        xs.append(x), ys.append(np.maximum(lat, c)), cs.append(c)
    calls = _count(monkeypatch, "tobit_upper")
    f0 = w.fit()
    assert f0["state"] == "upper" and f0["method"] == "profile" and len(calls) == 1
    w.fit()
    w.add(np.ones(n), xs[0], ys[0], cs[0], 8.0)                               # 1 new line of 16: the bound stands
    w.fit()
    assert len(calls) == 1 and w.fits_skipped == 2
    w.add(np.ones(n), xs[1], ys[1], cs[1], 8.0)                               # 2 new lines: recomputed
    w.fit()
    assert len(calls) == 2 and w.fits_run == 2
    monkeypatch.setattr(tc, "tobit_upper", lambda *a, **k: calls.append(1))  # None = not identified
    w.add(np.ones(n), xs[2], ys[2], cs[2], 8.0)
    w.add(np.ones(n), xs[3], ys[3], cs[3], 8.0)
    n0 = len(calls)
    assert w.fit() is None and w.fit() is None and len(calls) == n0 + 1


def test_the_quantile_bound_is_reused_while_the_noise_hint_is_the_same(monkeypatch):
    rng = np.random.default_rng(1)
    n = 100
    w = tc.LkWindow()
    for _ in range(16):
        x = rng.integers(1, 25, n).astype(float)
        w.add(np.ones(n), x, np.maximum(30.0 + 2.0 * x + rng.normal(0, 3, n), 105.0), np.full(n, 105.0), 8.0)   # not ONE leg after the wait start
    calls = _count(monkeypatch, "tobit_upper")
    f0 = w.fit(3.0)
    assert f0["state"] == "upper" and f0["method"] == "quantile" and len(calls) == 1
    assert w.fit(3.0)["per_lookup_us"] == f0["per_lookup_us"] and len(calls) == 1
    w.fit(5.0)                                                                # another noise level of the fitted classes: a new quantile
    assert len(calls) == 2


# --- 2) the recorder's counters and the job -------------------------------------------------------------------------------------------------

def _side_recorder(monkeypatch):
    jobs = {}
    monkeypatch.setattr(rs, "register", lambda name, tick, apply, period_s=None, **kw: jobs.__setitem__(name, (tick, apply, kw)) or True)
    monkeypatch.setattr(rs, "kick", lambda name=None, after_s=None: None)
    rec = _recorder()
    assert rec.attach_side()
    return rec, jobs[rec._lk_side]


def test_a_tick_without_new_data_runs_no_fit_and_the_counters_add_up(monkeypatch):
    rec, (tick, apply, kw) = _side_recorder(monkeypatch)
    assert kw.get("info_fn") == rec.lk_effect                                  # the effect line is wired at registration
    _drive_lk(rec, np.random.default_rng(3), lines=6)
    assert tick(None) is None
    assert rec.lk_fits_run > 0 and rec._lk_cache
    assert tick(None) is None                                                  # (the noise hint of the quantile bound settles on this one: the first tick had no fit yet)
    run1, skip1 = rec.lk_fits_run, rec.lk_fits_skipped
    assert tick(None) is None and tick(None) is None                           # nothing was drained: every class is gated
    assert rec.lk_fits_run == run1 and rec.lk_fits_skipped > skip1
    assert rec.lk_fits_run == sum(w.fits_run for w in rec.lk.values()) and rec.lk_fits_skipped == sum(w.fits_skipped for w in rec.lk.values())
    assert rec.lk_fit_fail == 0 and rec.lk_ticks == 4


def test_a_fit_that_raises_is_counted_not_swallowed_silently(monkeypatch):
    rec, (tick, _a, _k) = _side_recorder(monkeypatch)
    _drive_lk(rec, np.random.default_rng(3), lines=3)

    def boom(self, *a, **k):
        raise ValueError("x")

    monkeypatch.setattr(tc.LkWindow, "fit", boom)
    tick(None)
    assert rec.lk_fit_fail == len(rec.class_order)


# --- 3) results=0 / applies=0: by design, and the job's own effect in the count line -------------------------------------------------------

def _until(cond, t=5.0):
    t0 = time.time()
    while time.time() - t0 < t:
        if cond():
            return True
        time.sleep(0.005)
    return False


def test_results_and_applies_stay_zero_by_design_while_the_job_works_and_the_count_line_names_its_effect(caplog):
    rec = _recorder()
    assert rec.attach_side()
    _drive_lk(rec, np.random.default_rng(3), lines=6)
    assert _until(lambda: rs.stats().get(rec._lk_side, {}).get("ticks", 0) >= 1 and rec._lk_cache and rec.lk[X4].lines == 6)
    st = rs.stats(info=True)[rec._lk_side]
    assert st["results"] == 0 and st["applies"] == 0 and st["fails"] == 0 and st["disabled"] is None   # the box is never used: nothing to hand over
    assert set(rec._lk_cache) == {M, X16, X4} and rec.lk[X4].lines == 6        # the work is done: the consumers read the recorder's cache
    assert rec.lookup_costs()[X16]["state"] in ("fit", "young", "upper")
    assert "fits_run=" in st["info"] and "rounds_src=" in st["info"]
    with caplog.at_level(logging.INFO):
        line = rs.worker().line()
    part = [p for p in line.split("jobs=")[1].split(";") if p.startswith(rec._lk_side)][0]
    for key in ("results=0", "applies=0", "fails=0", "fits_run=", "fits_skipped=", "tick_ms_p90=", "tick_ms_max=", "in_round=", "inline=0"):
        assert key in part, (key, part)


def test_a_job_without_info_fn_keeps_its_count_line_unchanged():
    rs.register("plain", lambda s: None, lambda r: None, period_s=None, state_fn=lambda s: None)
    assert _until(lambda: rs.stats()["plain"]["ticks"] >= 1)
    part = rs.worker().line().split("jobs=")[1]
    assert part.startswith("plain:ticks=") and "fits_run" not in part and "info" not in rs.stats()["plain"]


# --- 4) the tick ring, p90 / max, the round meeting -------------------------------------------------------------------------------------

def test_the_ring_holds_start_and_end_ns_of_the_last_ticks_without_a_log_line(monkeypatch, caplog):
    rec, (tick, _a, _k) = _side_recorder(monkeypatch)
    _drive_lk(rec, np.random.default_rng(3), lines=2)
    with caplog.at_level(logging.DEBUG):
        for _ in range(tc.LK_RING + 40):
            tick(None)
    ring = rec.lk_tick_ring()
    assert len(ring) == tc.LK_RING and rec.lk_ticks == tc.LK_RING + 40
    assert all(t1 >= t0 > 0 for t0, t1, _h in ring) and all(ring[i][0] <= ring[i + 1][0] for i in range(len(ring) - 1))
    assert not [r for r in caplog.records if "lk" in r.getMessage() and "tick" in r.getMessage().lower() and r.levelno >= logging.INFO]


def test_tick_ms_p90_max_and_the_ticks_that_met_a_decode_round(monkeypatch):
    rec, (tick, _a, _k) = _side_recorder(monkeypatch)
    n = [0]
    monkeypatch.setattr(tc, "_rounds_seen", lambda: n[0])                      # the round-gap instrument's counter
    hit_next = [False]
    real = rec.lk_refresh

    def refresh():
        if hit_next[0]:
            n[0] += 1                                                          # a round launched during this tick
        return real()

    monkeypatch.setattr(rec, "lk_refresh", refresh)
    for i in range(10):
        hit_next[0] = i in (2, 5, 7)
        tick(None)
    s = rec.lk_effect(reset=False)
    assert "in_round=3/10" in s and "rounds_src=roundgap" in s
    assert rec.lk_ticks_in_round == 3
    vals = dict(kv.split("=") for kv in rec.lk_effect(reset=True).split(","))
    assert float(vals["tick_ms_max"]) >= float(vals["tick_ms_p90"]) > 0.0
    assert rec.lk_effect(reset=True).count("in_round=0/0") == 1                # the window was closed
    monkeypatch.setattr(tc, "_rounds_seen", lambda: None)
    assert "rounds_src=off" in rec.lk_effect()


def test_the_round_source_is_the_roundgap_state_and_off_when_that_instrument_is_off(monkeypatch):
    monkeypatch.setenv(rg.ENV, "1")
    rg.reset_for_tests()
    a = tc._rounds_seen()
    assert a is not None
    rg._S["gaps"].append(0.1)
    assert tc._rounds_seen() == a + 1
    rg._S["run_gaps"].append(0.1)
    assert tc._rounds_seen() == a + 2
    monkeypatch.setenv(rg.ENV, "0")
    rg.reset_for_tests()
    assert tc._rounds_seen() is None


def test_a_decode_result_taken_during_the_tick_counts_as_meeting_a_round(monkeypatch):
    rec, (tick, _a, _k) = _side_recorder(monkeypatch)
    monkeypatch.setenv(rg.ENV, "1")
    rg.reset_for_tests()
    real = rec.lk_refresh

    def with_result():
        rg._S["t_res"], rg._S["res_decode"] = time.perf_counter(), True        # round_gap.result_done() ran on the scheduler thread meanwhile
        return real()

    monkeypatch.setattr(rec, "lk_refresh", with_result)
    tick(None)
    assert rec.lk_ticks_in_round == 1
    rg._S["t_res"] = time.perf_counter() - 100.0                               # an old open gap (idle): not a meeting
    monkeypatch.setattr(rec, "lk_refresh", real)
    tick(None)
    assert rec.lk_ticks_in_round == 1


# --- 5) the inline fallback ------------------------------------------------------------------------------------------------------------------

def test_the_inline_fallback_is_counted_and_a_failing_kick_says_so(monkeypatch, caplog):
    monkeypatch.setenv(rs.ENV, "0")
    rs.reset_for_tests()
    rec = _recorder()
    assert rec.attach_side() is False and rec._lk_side is None                 # FLLIPER_FORMHP_ROUND_SIDE=0: no worker
    _drive_lk(rec, np.random.default_rng(3), lines=3)
    assert rec.lk_inline == 3 and rec._lk_cache and rec.lk_ticks == 0          # fits in the clock path, not as a job tick
    monkeypatch.setenv(rs.ENV, "1")
    rs.reset_for_tests()
    rec2 = _recorder()
    assert rec2.attach_side()
    monkeypatch.setattr(rs, "kick", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no worker")))
    with caplog.at_level(logging.WARNING):
        rec2.on_clock([[1e3] * 6], [[5e2] * 6], [4e6] * 6)
    assert rec2._lk_side is None and rec2.lk_inline == 1
    assert any("INLINE" in r.getMessage() for r in caplog.records)


# --- 6) review 1109 (A1-A5) --------------------------------------------------------------------------------------------------------------------

def test_stats_calls_a_jobs_info_fn_only_on_request():
    """A1: ``stats()`` is read on the scheduler thread (handback gate): no job line building there unless asked."""
    n = []
    rs.register("j", lambda s: None, lambda r: None, period_s=None, state_fn=lambda s: None, info_fn=lambda reset: n.append(reset) or "k=1")
    assert _until(lambda: rs.stats()["j"]["ticks"] >= 1)
    assert "info" not in rs.stats()["j"] and rs.stats().get("j") and n == []
    assert rs.stats(info=True)["j"]["info"] == "k=1" and n == [False]          # asked: called once, the window is not closed
    rs.worker().line()
    assert n == [False, True]                                                  # the count line closes the window


def test_a_reused_fit_has_current_counts_df_and_lines_and_a_df_crossing_one_forces_a_refit(monkeypatch):
    """A2: in the reuse path n / n_unc / cens_share / lines / df are the window's of now."""
    w, data = _line_window(lines=12)
    calls = _count(monkeypatch, "tobit_line")
    f0 = w.fit()
    assert f0["lines"] == 12.0 and f0["n"] == 1200.0
    _more(w, data, k=1)                                                       # 1 new of 13 lines: 1 < 1.3 -> reused
    f = w.fit()
    assert len(calls) == 1 and f["lines"] == 13.0 and f["n"] == 1300.0 and f["df"] == f0["df"] + 1.0
    assert f["n_unc"] == float(sum(int((~tc._cens_mask(k[2], k[3], tc.censor_tol_us())).sum()) for k in w.chunks))
    assert abs(f["cens_share"] - tc._cens_mask(np.concatenate([k[2] for k in w.chunks]), np.concatenate([k[3] for k in w.chunks]),
                                               tc.censor_tol_us()).mean()) < 1e-12
    assert f["per_lookup_us"] == f0["per_lookup_us"]                           # the estimate is the last fit's
    w2, d2 = _line_window(lines=3)
    w2.chunks, w2.reps = w2.chunks[:2], w2.reps[:2]                            # a window of 2 lines (df 0), the third line of the same world comes below
    g0 = w2.fit()
    assert g0["df"] == 0.0 and np.isnan(g0["se_us"])
    n0 = len(calls)
    _more(w2, d2, k=2)
    monkeypatch.setattr(tc, "LK_REFIT_FRAC", 5.0)                              # a gate that would reuse: only the df crossing 1 forces the refit
    g1 = w2.fit()
    assert len(calls) == n0 + 1 and g1["df"] == 1.0 and np.isfinite(g1["se_us"])


def test_the_effect_window_stops_growing_at_its_cap(monkeypatch):
    """A3."""
    rec, (tick, _a, _k) = _side_recorder(monkeypatch)
    monkeypatch.setattr(tc, "LK_WIN_MAX", 5)
    for _ in range(12):
        tick(None)
    assert len(rec._lk_win) == 5 and rec.lk_ticks == 12


def test_the_round_counter_never_goes_back_when_roundgap_resets_its_window():
    """A4: roundgap empties ``gaps`` before it bumps ``lines``: a read in between must not be 64 short."""
    rg.reset_for_tests()
    tc._RG_HIGH[0] = 0
    rg._S["gaps"].extend([0.1] * 10)
    v = tc._rounds_seen()
    rg._S["gaps"] = []                                                         # the moment between the two statements of roundgap._line
    assert tc._rounds_seen() == v
    rg._S["lines"] += 1                                                        # the bump: 64 rounds now counted
    assert tc._rounds_seen() == 64 and tc._rounds_seen() >= v


def _old_tobit_line_best(p, x, y, c, tol):
    """The first version's loop (all four active-set runs, the best feasible log-likelihood), for the comparison."""
    cens = tc._cens_mask(y, c, tol)
    cs = np.where(np.isfinite(c), c, y)
    best = None
    for keep in ((0, 1), (1,), (0,), ()):
        r = tc._tobit_newton(np.column_stack([p, x])[:, list(keep)], y, cs, cens)
        if r is None:
            continue
        beta = np.zeros(2)
        beta[list(keep)] = r["beta"]
        if beta.min() < -1e-9:
            continue
        r["full"] = beta
        r["keep"] = keep
        if best is None or r["ll"] > best["ll"]:
            best = r
    return best


@pytest.mark.parametrize("a,b,share,seed", [(60.0, 9.0, 0.5, 0), (60.0, 9.0, 0.8, 1), (20.0, 4.0, 0.3, 2), (-40.0, 9.0, 0.5, 3),
                                              (60.0, -2.0, 0.5, 4), (0.0, 9.0, 0.6, 5)])
def test_a_feasible_converged_free_solution_ends_the_active_set_search_with_the_same_optimum(monkeypatch, a, b, share, seed):
    """A5: the free (a, b) is the optimum of the concave problem where it is feasible; the restricted runs are not run. Same optimum within the fit's
    tolerance, same active-set choice; fewer Newton runs where the free solution is feasible, all four where it is not."""
    rng = np.random.default_rng(seed)
    n = 2000
    x = rng.integers(1, 60, n).astype(float)
    p = rng.uniform(0.2, 1.0, n)
    lat = a * p + b * x + 60.0 + rng.normal(0, 6, n)
    c = np.full(n, np.quantile(lat, share))
    y = np.maximum(lat, c)
    tol = tc.censor_tol_us()
    ref = _old_tobit_line_best(p, x, y, c, tol)
    runs = []
    orig = tc._tobit_newton
    monkeypatch.setattr(tc, "_tobit_newton", lambda *aa, **k: runs.append(1) or orig(*aa, **k))
    new = tc.tobit_line(p, x, y, c, 8.0, 12.0, tol)
    assert (new is None) == (ref is None)
    if ref is None:
        return
    assert abs(new["ll"] - ref["ll"]) <= 1e-6 * max(1.0, abs(ref["ll"]))        # the same optimum (NEWTON_TOL scale)
    assert abs(new["fixed_us"] - max(ref["full"][0], 0.0)) < 1e-3 * max(1.0, abs(ref["full"][0])) + 1e-3
    assert abs(new["per_lookup_us"] - max(ref["full"][1], 0.0)) < 1e-3 * max(1.0, abs(ref["full"][1])) + 1e-3
    if ref["keep"] == (0, 1) and ref["converged"]:
        assert len(runs) == 1                                                  # the three restricted runs are gone
    else:
        assert len(runs) >= 2                                                  # an active constraint: the search goes on as before
