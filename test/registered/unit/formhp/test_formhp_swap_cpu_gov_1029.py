"""formhp-transhost-1029: the swap CPU budget (formhp_swap_cpu_gov) -- token bucket semantics, live-round gating, bounded wait."""
import time

import pytest

from flliper.srt import formhp_round_gate as RG
from flliper.srt import formhp_swap_cpu_gov as G


@pytest.fixture(autouse=True)
def _reset():
    G.reset_for_tests(on=True, duty=0.5, burst_ms=10.0)
    yield
    G.reset_for_tests()


def test_no_live_round_no_budget():
    G.charge(1.0)
    assert G.wait(0.05) == 0.0  # idle push / prefill-only: nothing waits, nothing is charged
    assert G.stats()["charged_s"] == 0.0


def test_over_budget_waits_bounded():
    G.mark_round()
    G.charge(0.2)  # 200 ms of CPU against a 10 ms burst at 0.5 cores: deficit ~190 ms of tokens
    t0 = time.monotonic()
    w = G.wait(0.03)
    assert 0.02 <= w <= 0.08 and time.monotonic() - t0 < 0.1  # capped at max_s, never a gate
    assert G.stats()["timeouts"] == 1


def test_within_budget_no_wait_and_refill():
    G.mark_round()
    G.charge(0.004)  # inside the 10 ms burst
    assert G.wait(0.05) == 0.0
    G.charge(0.02)  # now ~ -14 ms: 28 ms to refill at 0.5 cores
    w = G.wait(0.2)
    assert 0.02 <= w <= 0.06
    assert G.wait(0.2) == 0.0  # refilled by the wait itself


def test_switch_off_is_noop():
    G.reset_for_tests(on=False)
    G.mark_round()
    G.charge(1.0)
    assert not G.enabled() and G.wait(0.05) == 0.0


def test_round_gate_enter_marks_round():
    G.reset_for_tests(on=True)
    assert not G.live()
    RG.enter()
    try:
        assert G.live()
    finally:
        RG.leave()


def test_sustained_rate_matches_duty():
    # simulated unit loop: 3 ms CPU per unit; at duty 0.5 the wall per unit must approach 6 ms
    G.mark_round()
    t0 = time.monotonic()
    for _ in range(12):
        G.mark_round()
        G.wait(0.05)
        G.charge(0.003)
    wall = time.monotonic() - t0
    assert wall >= (12 * 0.003 - 0.010 - 0.003) / 0.5 - 0.006  # burst credit 10 ms, the last unit is not waited for


# ---------------------------------------------------------------------------------------------------------------------------
# formhp-govfix-1029: the cap is an AVERAGE over a window, not per unit; urgent jobs are free
# ---------------------------------------------------------------------------------------------------------------------------
def test_repro_formb187_unit_cost_above_a_12ms_bucket_waited_at_a_sub_duty_average():
    # formb187: swap threads 0.28-0.32 cores on average (duty 0.35), units of 10-30 ms thread CPU, bucket 12 ms
    G.reset_for_tests(on=True, duty=0.35, burst_ms=12.0, window_ms=0.0)
    G.mark_round()
    G.charge(0.028)  # ONE staging unit
    assert G.wait(0.02) > 0.0  # before the fix: a wait for a unit that is far below the average budget
    assert G.stats()["waits"] == 1


def test_window_bucket_absorbs_a_unit_below_the_average_budget():
    G.reset_for_tests(on=True, duty=0.35, burst_ms=12.0, window_ms=200.0)  # cap = 70 ms
    G.mark_round()
    for _ in range(2):
        G.charge(0.028)  # two 28 ms units back to back = 56 ms of the 70 ms the window holds
        assert G.wait(0.02) == 0.0
    assert G.stats()["waits"] == 0


def test_window_bucket_still_caps_a_sustained_overload():
    G.reset_for_tests(on=True, duty=0.35, burst_ms=12.0, window_ms=200.0)
    G.mark_round()
    for _ in range(4):
        G.charge(0.028)  # 112 ms against a 70 ms bucket: past it the staging waits
    assert G.wait(0.02) > 0.0 and G.stats()["timeouts"] + G.stats()["waits"] >= 1


def test_urgent_job_neither_waits_nor_charges():
    G.reset_for_tests(on=True, duty=0.35, burst_ms=12.0, window_ms=200.0)
    G.mark_round()
    G.charge(0.5)  # a normal overload
    assert G.wait(0.02, free=True) == 0.0  # urgent: never delayed
    before = G.stats()["charged_s"]
    G.charge(0.5, free=True)
    s = G.stats()
    assert s["charged_s"] == before and s["free_s"] == 0.5  # and its CPU is not billed to the units after it


# ---------------------------------------------------------------------------------------------------------------------------
# formhp-restore-1030: the code default is the governor ON with the 1000 ms window (features on); under a formb187-shaped
# load replay (virtual clock, no sleeping) that window waits 0, the govfix-1029 200 ms window still ~3 % of the wall
# ---------------------------------------------------------------------------------------------------------------------------
def test_the_code_default_is_on_with_the_1000ms_window():
    from flliper.srt.environ import envs

    assert envs.FLLIPER_FORMHP_SWAP_CPU_GOV.get() is True
    assert float(envs.FLLIPER_FORMHP_SWAP_CPU_WINDOW_MS.get()) == 1000.0


def test_notaus_gov_0_is_no_budget(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_CPU_GOV", "0")
    G._cfg.clear()
    try:
        G.mark_round()
        G.charge(1.0)
        assert not G.enabled() and G.wait(0.05) == 0.0
    finally:
        G._cfg.clear()


def _replay(window_ms, seed=1029, secs=60.0, use=0.30, max_s=0.02):
    """One staging thread: units of 10-30 ms thread CPU, Poisson arrivals offered at ``use`` cores (0.285 cores served -- the
    formb187 swap threads' 0.28-0.32), decode rounds live throughout; a
    unit that finds the bucket in deficit waits min(max_s, deficit / duty) of VIRTUAL time (what :func:`G.wait` would sleep)."""
    import random

    G.reset_for_tests(on=True, duty=0.35, burst_ms=12.0, window_ms=window_ms)
    rng = random.Random(seed)
    t = nxt = waited = 0.0
    waits = 0
    while t < secs:
        c = rng.uniform(0.010, 0.030)
        nxt += rng.expovariate(use / 0.020)
        t = max(t, nxt)
        G.mark_round(t)
        with G._lock:
            G._refill(t)
            deficit = -G._state["tokens"]
        if deficit > 0.0:
            d = min(max_s, deficit / 0.35)
            t += d
            waited += d
            waits += 1
        t += c
        G.mark_round(t)
        G.charge(c, now=t)
    return waits, waited, t


def test_replay_formb187_shape_the_default_window_never_waits():
    from flliper.srt.environ import envs

    w_old, s_old, _ = _replay(0.0)      # the 12 ms bucket of formb187
    w_200, s_200, wall = _replay(200.0)  # the govfix-1029 window
    assert w_old > 400 and s_old > 8.0
    assert w_200 < w_old / 4 and s_200 < s_old / 4
    assert w_200 > 0 and s_200 / wall > 0.01  # 200 ms still waits ~3 % of the wall
    w_def, s_def, _ = _replay(float(envs.FLLIPER_FORMHP_SWAP_CPU_WINDOW_MS.get()))
    assert w_def == 0 and s_def == 0.0  # the default window (1000 ms) under the formb187 load: no wait
