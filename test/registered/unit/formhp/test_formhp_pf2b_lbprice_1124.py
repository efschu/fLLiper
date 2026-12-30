# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-lbprice-1124 (134): the layer-bound episode's price from this boot's measured episodes -- the fixed part around the passes, the
rate of its passes, today's rate, and the rest from which it pays. Pinned on the numbers of 24.11. (Z1C42: episodes of 53 248 tokens in
12.3-13.7 s, preparation 1.95 s, end 1.6 s; today's path 72 064 tokens in 20.1-21.3 s)."""
from __future__ import annotations

import os
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import formhp_pf2b_exec as EX  # noqa: E402
from flliper.srt import formhp_pf2b_lbprice as LP  # noqa: E402


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv(LP.ENV, raising=False)
    LP.reset_for_tests()
    yield
    LP.reset_for_tests()


def test_the_break_even_rest_is_the_fixed_part_over_the_difference_of_the_two_rates():
    assert LP.measured() is None and LP.price(57600, 4100.0) is None
    # Z1C42: 53 248 tokens in 13 215 ms (4029 tok/s), preparation 1946 ms, end 1656 ms; today's passes 4100 tok/s
    line = LP.note_episode(episode=8, tokens=53248, wall_ms=13215.0, prep_ms=1946.0, end_ms=1656.0, v_today=4100.0, today_src="near-idle")
    assert "tokens=53248" in line and "fix_ms=3602" in line and "4029 tok/s" in line
    assert "NEVER (the stage passes are not faster than today's)" in line, "4029 tok/s in the passes against 4100 today: no length pays"
    assert "stage 16817 ms vs today 12987 ms = -22.8 %" in line
    v, fix, n = LP.measured()
    assert round(v) == 4029 and fix == 3602.0 and n == 1 and LP.breakeven(v, fix, 4100.0) is None
    # passes at 6000 tok/s with 3.0 s fixed against 4100 today: 3.0 / (1/4100 - 1/6000) = 38 842 tokens
    assert round(LP.breakeven(6000.0, 3000.0, 4100.0)) == 38842
    LP.reset_for_tests()
    for w in (9000.0, 8900.0, 9100.0):
        LP.note_episode(episode=1, tokens=53248, wall_ms=w, prep_ms=1400.0, end_ms=1600.0, v_today=4100.0)
    p = LP.price(57600, 4100.0)
    assert p["n"] == 3 and round(p["v_stage"]) == 5916 and p["fix_ms"] == 3000.0
    assert round(p["breakeven"]) == round(3.0 / (1 / 4100.0 - 1 / p["v_stage"]))
    assert p["today_ms"] == pytest.approx(57600 / 4.1) and p["stage_ms"] == pytest.approx(3000.0 + 57600 / p["v_stage"] * 1e3)
    assert p["gain"] == pytest.approx(p["today_ms"] / p["stage_ms"] - 1.0) and p["gain"] > 0.0
    assert LP.price(20000, 4100.0)["gain"] < 0.0, "below the break-even the episode loses"


def test_only_episodes_that_ran_to_the_end_and_carry_a_piece_are_kept(monkeypatch):
    assert "[not kept]" in LP.note_episode(episode=1, tokens=4096, wall_ms=2700.0, prep_ms=2000.0, end_ms=1600.0, v_today=4100.0)
    assert "[not kept]" in LP.note_episode(episode=2, tokens=53248, wall_ms=9000.0, prep_ms=2000.0, end_ms=90000.0, v_today=4100.0, counted=False)
    assert LP.measured() is None
    assert "today unmeasured" in LP.note_episode(episode=3, tokens=53248, wall_ms=9000.0, prep_ms=2000.0, end_ms=1600.0, v_today=0.0)
    assert LP.measured()[2] == 1 and LP.price(57600, 0.0) is None
    for i in range(LP.KEEP + 5):
        LP.note_episode(episode=i, tokens=53248, wall_ms=9000.0 + i, prep_ms=2000.0, end_ms=1600.0, v_today=4100.0)
    assert LP.measured()[2] == LP.KEEP
    monkeypatch.setenv(LP.ENV, "0")
    LP.reset_for_tests()
    assert LP.note_episode(episode=9, tokens=53248, wall_ms=9000.0, prep_ms=2000.0, end_ms=1600.0, v_today=4100.0) == "" and LP.measured() is None


def test_the_executor_feeds_the_blocking_phases_and_the_put_back(caplog):
    import logging

    # (116)'s phase log: lendopen rides on today's pass and is no fixed cost; lendwait .. go block; the READY ends the preparation
    log = [("plan", 0.0), ("book", 0.002), ("swap", 0.005), ("lend", 0.033), ("lendopen", 0.034), ("lendwait", 3.358), ("mapwait", 3.383),
           ("arm", 3.393), ("armwait", 4.570), ("go", 5.187), ("ready", 5.248), ("ended", 20.0)]
    run = SimpleNamespace(_phase_log=log, swap=SimpleNamespace(place=1, clock={"back_ms": 1584.2}), episode=9, reason="completed: 2 stage pass(es)")
    assert EX.prep_blocking_ms(run) == pytest.approx(25 + 10 + 1177 + 617 + 61, abs=1e-6)
    gain = SimpleNamespace(predict_today_ms=lambda n: (16384 / 4.1, "near-idle"))
    with caplog.at_level(logging.INFO):
        EX._lb_price_note(run, gain, {"tokens": 53248, "wall_ms": 12278.0})
    (line,) = [r.getMessage() for r in caplog.records if LP.MARK in r.getMessage()]
    assert "episode=9 tokens=53248" in line and "preparation 1890 + end 1584" in line and "today_tok_s=4100 (near-idle)" in line
    assert LP.measured()[2] == 1
    # an aborted episode is said and not kept; another form (no layer-bound swap) is not this module's
    run2 = SimpleNamespace(_phase_log=log, swap=SimpleNamespace(place=1, clock={"back_ms": 180000.0}), episode=10, reason="abort: OutOfMemoryError")
    EX._lb_price_note(run2, gain, {"tokens": 53248, "wall_ms": 12278.0})
    EX._lb_price_note(SimpleNamespace(_phase_log=log, swap=SimpleNamespace(clock={}), episode=11, reason="completed"), gain, {"tokens": 53248, "wall_ms": 1.0})
    assert LP.measured()[2] == 1


def test_134b_the_plan_gets_a_shadow_verdict_from_the_measured_episodes(monkeypatch, caplog):
    import logging

    from flliper.srt import formhp_pf2b_gain as G

    assert LP.plan_shadow(57600) == "", "nothing measured: no line"
    for w in (9000.0, 8900.0, 9100.0):                         # 53 248 tokens in ~9 s = 5916 tok/s, 3.0 s around the passes
        LP.note_episode(episode=1, tokens=53248, wall_ms=w, prep_ms=1400.0, end_ms=1600.0, v_today=4100.0)
    monkeypatch.setattr(G, "predict_today_ms", lambda n: (n / 4.1, "near-idle"))
    with caplog.at_level(logging.INFO):
        long_ = LP.plan_shadow(110000, forced=7)
        short = LP.plan_shadow(30000)
    assert "rest=110000 tokens" in long_ and "SHADOW verdict=stages" in long_ and "forced=7" in long_ and "4100 tok/s, near-idle" in long_
    assert "SHADOW verdict=today" in short and "forced=-" in short, "below the break-even rest the measured price says today's path"
    be = round(3.0 / (1 / 4100.0 - 1 / LP.measured()[0]))
    assert f"break-even rest {be} tokens" in long_
    monkeypatch.setattr(G, "predict_today_ms", lambda n: (None, "-"))
    assert LP.plan_shadow(110000) == "", "today unmeasured: no verdict is invented"
    monkeypatch.setenv(LP.ENV, "0")
    assert LP.plan_shadow(110000) == ""


def test_187_the_natural_verdict_reads_the_measured_layer_bound_price(monkeypatch):
    """Z1C86 boot a (b6301997a1): episodes of 49 152 tokens in 10.2-11.3 s and of 98 304 in 17.1-18.4 s -- one line through
    them: ~7000 tok/s once the pipeline is full, ~3.7 s of fill and drain; with 3.07 s around the passes and today's 4800 tok/s the
    break-even is ~103 000 tokens (72k ran 21.3-23.4 s against 17.9-19.0 today's way; 206k 46.7-51.7 against 52.2-53.4). The planner
    said "natural=stages: gain +42.4 %" for the 72k request. A natural stages verdict is checked against the measured line."""
    from flliper.srt import formhp_pf2b_gain as G
    from flliper.srt import formhp_pf2b_gate as GT
    from flliper.srt import formhp_pf2b_lbpool as LBP

    monkeypatch.delenv(LP.ENV, raising=False)
    monkeypatch.delenv(LP.GATE_ENV, raising=False)
    monkeypatch.setenv(LP.SEED_ENV, "0")                      # (188) the seed has its own test below: here the boot's own measure alone
    LP.reset_for_tests()
    assert LP.fit() is None and LP.plan_verdict(206478, 4800.0) is None, "nothing measured: the planner's verdict stands"
    for tokens, wall in ((49152, 10700.0), (49152, 11256.0)):
        LP.note_episode(episode=1, tokens=tokens, wall_ms=wall, prep_ms=1352.0, end_ms=1658.0, v_today=4800.0)
    assert LP.plan_verdict(206478, 4800.0) is None, "two episodes: not yet (GATE_MIN_EPISODES)"
    LP.note_episode(episode=3, tokens=49152, wall_ms=10403.0, prep_ms=1517.0, end_ms=1654.0, v_today=4800.0)
    assert LP.fit() is None, "one length: no line"
    v = LP.plan_verdict(72064, 4800.0)                        # the median model: 55 680 rows at ~4594 tok/s + 3.01 s against 11.6 s
    assert v["verdict"] == "today" and v["gain"] < 0.0 and "median" in v["text"]
    for tokens, wall in ((98304, 17058.0), (98304, 18400.0)):
        LP.note_episode(episode=5, tokens=tokens, wall_ms=wall, prep_ms=1352.0, end_ms=1658.0, v_today=4800.0)
    v_inf, ramp, n = LP.fit()
    assert n == 5 and 6500.0 < v_inf < 7500.0 and 3300.0 < ramp < 4200.0, (v_inf, ramp)
    v72, v125, v206 = LP.plan_verdict(72064, 4800.0), LP.plan_verdict(124801, 4800.0), LP.plan_verdict(206478, 4800.0)
    assert v72["verdict"] == "today" and v72["gain"] < -0.05                                   # 72k: slower, as measured
    assert v125["verdict"] == "today" and -0.05 < v125["gain"] < LP.MIN_GAIN                   # 125k: about level -- not the 10 % a stage plan needs
    assert v206["verdict"] == "stages" and v206["gain"] >= LP.MIN_GAIN and "fill/drain" in v206["text"]
    assert LP.plan_verdict(12000, 4800.0) is None and LP.plan_verdict(206478, 0.0) is None    # below the first pass / today unmeasured
    # the gate: only a natural "stages" verdict of the layer-bound form is touched
    monkeypatch.setattr(LBP, "on", lambda: True)
    monkeypatch.setattr(G, "today_rate_high", lambda n: 4800.0)
    p = SimpleNamespace(verdict="stages", reason="gain +42.4 %")
    assert GT._lb_measured_verdict(p, [14464, 49152, 8448]) == "pf2a" and p.verdict == "pf2a"
    assert "layer-bound, measured this boot" in p.reason and "gain +42.4 %" in p.reason
    p = SimpleNamespace(verdict="stages", reason="gain +47.1 %")
    assert GT._lb_measured_verdict(p, [16384] * 12 + [9870]) == "stages" and "measured this boot" in p.reason
    p = SimpleNamespace(verdict="pf2a", reason="gain +3 % below 10 %")
    assert GT._lb_measured_verdict(p, [16384] * 12) == "pf2a" and p.reason == "gain +3 % below 10 %"
    monkeypatch.setenv(LP.GATE_ENV, "0")
    p = SimpleNamespace(verdict="stages", reason="gain +42.4 %")
    assert GT._lb_measured_verdict(p, [14464, 49152, 8448]) == "stages" and p.reason == "gain +42.4 %"
    monkeypatch.delenv(LP.GATE_ENV)
    monkeypatch.setattr(LBP, "on", lambda: False)             # not the layer-bound form: the planner's verdict
    assert GT._lb_measured_verdict(p, [14464, 49152, 8448]) == "stages"
    # today's rate for the verdict is the FASTER reading (idle rounds read 3455, all rounds 4791 in the same boot)
    G._ST["rounds"][:] = [(16384, 16384 * 1000.0 / 3455.0, "idle")] * 4 + [(16384, 16384 * 1000.0 / 4791.0, "busy")] * 12
    monkeypatch.undo()
    assert 4700.0 < G.today_rate_high(16384) < 4900.0 and G.today_rate_high(0) == 0.0
    G._ST["rounds"][:] = []
    LP.reset_for_tests()


def test_188_a_boot_without_its_own_episodes_is_judged_by_the_seed_line(monkeypatch):
    """(187) alone judged from the fourth long request of a boot on: the first three ran as episodes whatever their length (72k: 3 s slower
    than today's path each). The seed is the line measured on this rig (Z1C86 boot a, 13 episodes): 7000 tok/s, 3.7 s fill + drain, 3.07 s
    around the passes, today's 4800 tok/s in a pass -- until the boot has GATE_MIN_EPISODES of its own."""
    monkeypatch.delenv(LP.ENV, raising=False)
    monkeypatch.delenv(LP.GATE_ENV, raising=False)
    monkeypatch.delenv(LP.SEED_ENV, raising=False)
    LP.reset_for_tests()
    v72, v125, v206 = LP.plan_verdict(72064, 0.0), LP.plan_verdict(124801, 0.0), LP.plan_verdict(206478, 0.0)   # today's rate unmeasured too
    assert v72["verdict"] == "today" and -0.10 < v72["gain"] < 0.0 and "SEED" in v72["text"] and "0 of 3 episodes" in v72["text"]
    # (297) the seed of today's rate is what two boots measured (4014 / 4040 tok/s), not the 4800 of a short-prefix pass: the boot's FIRST
    # 125k request is a stage episode ("vs today 26833 ms (4040 tok/s) = +20.6 %"), not 35 s today's way
    assert v125["verdict"] == "stages" and 0.19 < v125["gain"] < 0.23 and "(4030 tok/s)" in v125["text"]
    assert v206["verdict"] == "stages" and 0.35 < v206["gain"] < 0.42             # 33.9 s against 47.2 s
    monkeypatch.setitem(LP.SEED, "v_today", LP.SEED_V_TODAY_BEFORE)               # the figure before (297): Z1D72 / Z1D74
    old = LP.plan_verdict(124801, 0.0)
    assert old["verdict"] == "today" and "22587 ms (4800 tok/s) = +1.5 %" in old["text"] and "stage 22258 ms" in old["text"]
    monkeypatch.setitem(LP.SEED, "v_today", 4030.0)
    assert LP.plan_verdict(206478, 6500.0)["verdict"] == "today", "a measured today's rate is the one that counts"
    # the boot's own measure takes over at GATE_MIN_EPISODES (here: episodes far slower than the seed says)
    for _ in range(LP.GATE_MIN_EPISODES):
        LP.note_episode(episode=1, tokens=49152, wall_ms=16000.0, prep_ms=1400.0, end_ms=1700.0, v_today=4800.0)
    v = LP.plan_verdict(206478, 4800.0)
    assert v["verdict"] == "today" and "SEED" not in v["text"] and "median" in v["text"]
    LP.reset_for_tests()
    monkeypatch.setenv(LP.SEED_ENV, "0")
    assert LP.plan_verdict(206478, 4800.0) is None and LP.plan_verdict(206478, 0.0) is None


def test_262_one_slow_episode_does_not_bend_the_measured_line(monkeypatch):
    """Z1D57 (dfac25ee9e): the boot's first episode ran 63 872 tokens in 28 639 ms (the V100 stages load their weights), the next four
    63 744 / 120 640 / 198 272 / 202 368 tokens in 12 347 / 20 845 / 33 451 / 34 261 ms. Least squares through all five gave "fix 5075 + fill/drain
    12862 ms + rows at 9947 tok/s (line through 5 episode(s))"; the unforced 125k request read "stage 28880 ms ... vs today 27483 ms (3945 tok/s) =
    -4.8 % (needs +10 %)" -> "episode=8 refused: planner verdict pf2a"."""
    monkeypatch.delenv(LP.ENV, raising=False)
    monkeypatch.delenv(LP.GATE_ENV, raising=False)
    monkeypatch.setenv(LP.SEED_ENV, "0")
    LP.reset_for_tests()
    eps = ((63872, 28639.0), (63744, 12347.0), (120640, 20845.0), (198272, 33451.0), (202368, 34261.0))
    for i, (tokens, wall) in enumerate(eps):
        LP.note_episode(episode=i + 1, tokens=tokens, wall_ms=wall, prep_ms=4000.0, end_ms=1075.0, v_today=3945.0)
    v_inf, ramp, n = LP.fit()
    assert n == 5 and 6000.0 < v_inf < 6800.0 and 1800.0 < ramp < 3500.0, (v_inf, ramp)      # the warm episodes' line (least squares: 9947 tok/s + 12.9 s)
    for tokens, wall in eps[1:]:
        assert abs(ramp + tokens / v_inf * 1e3 - wall) < 0.06 * wall, "every warm episode lies on the line"
    v206 = LP.plan_verdict(206478, 3924.0)
    assert v206["verdict"] == "stages" and v206["gain"] > 0.25
    # the warm episodes alone give nearly the same line (6325 tok/s + 2.2 s against 6531 + 3.1): the slow one moves it by a few percent
    LP.reset_for_tests()
    for i, (tokens, wall) in enumerate(eps[1:]):
        LP.note_episode(episode=i + 2, tokens=tokens, wall_ms=wall, prep_ms=4000.0, end_ms=1075.0, v_today=3945.0)
    v2, r2, _n = LP.fit()
    assert abs(v2 - v_inf) < 0.05 * v_inf and abs(r2 - ramp) < 1000.0, (v2, r2, v_inf, ramp)      # least squares moved the ramp by 10.5 s
    # two lengths that are nearly one (4 % apart) carry no slope of their own
    LP.reset_for_tests()
    for i, (tokens, wall) in enumerate(((198272, 33451.0), (202368, 34261.0), (300000, 50000.0), (310000, 51700.0))):
        LP.note_episode(episode=i + 1, tokens=tokens, wall_ms=wall, prep_ms=4000.0, end_ms=1075.0, v_today=3945.0)
    v3, _r3, _n = LP.fit()
    assert 5500.0 < v3 < 6800.0, v3          # from the four pairs with the two long episodes ((282): ONE long episode would stand in every pair
    #                                          and be the slope -- no line); the 4096-token pair (5057 tok/s) is not asked


def test_282_one_slow_long_episode_does_not_lock_the_long_requests_out(monkeypatch):
    """Z1D68 (8f144153df): seven episodes -- the boot's first (63 808 rows in 31 720 ms), five warm ones of 63 808-69 376 rows in
    13.5-14.2 s and ONE of 122 112 rows in 26 960 ms (a slow one: the 5090 landed 295 ms a block instead of 170). The line through them read
    "fix 3058 + fill/drain 0 ms + rows at 4391 tok/s (line through 7 episode(s))": 125k "-6.0 % (needs +10 %)", 206k "-1.8 %" -- twelve plans
    "pf2a", no episode in the unforced series (125k 32.6-33.3 s, 206k 54.8-57.4 s; forced the boot before: 26.6 s and 41.2 s), and a verdict
    "today" measures no further long episode."""
    monkeypatch.delenv(LP.ENV, raising=False)
    monkeypatch.delenv(LP.GATE_ENV, raising=False)
    monkeypatch.delenv(LP.SEED_ENV, raising=False)
    LP.reset_for_tests()
    eps = ((63808, 31720.0), (63808, 14068.0), (69376, 14220.0), (65216, 13830.0), (69376, 14105.0), (65280, 13529.0), (122112, 26960.0))
    for i, (tokens, wall) in enumerate(eps):
        LP.note_episode(episode=i + 1, tokens=tokens, wall_ms=wall, prep_ms=1500.0, end_ms=1558.0, v_today=4155.0)
    assert LP.fit() is None, "ONE long episode stands in every pair: no line"
    v72, v125, v206 = LP.plan_verdict(72064, 4135.0), LP.plan_verdict(124801, 4155.0), LP.plan_verdict(206478, 4175.0)
    assert v72["verdict"] == "today" and v72["gain"] < -0.05                       # at the episodes' own length: their median wall, as measured
    assert v125["verdict"] == "stages" and v125["gain"] >= LP.MIN_GAIN, v125["text"]
    assert v206["verdict"] == "stages" and v206["gain"] > 0.20, v206["text"]
    assert "carried to this length at 7000 tok/s" in v125["text"] and "median of 7 episode(s)" in v125["text"] and "SEED" not in v125["text"]
    # the carried wall: at an episode's own length it is the median wall; never below the rows at the carrying rate alone
    assert abs(LP.carried(65216, 7000.0) - 14068.0) < 400.0 and LP.carried(4096, 7000.0) >= 4096 / 7000.0 * 1e3
    assert LP.carried(65216, 0.0) is None
    # two more long episodes at the pipeline's rate: the boot has its own line, and the ONE slow long episode does not bend it
    for tokens, wall in ((120640, 20234.0), (122112, 20763.0)):
        LP.note_episode(episode=9, tokens=tokens, wall_ms=wall, prep_ms=1500.0, end_ms=1558.0, v_today=4155.0)
    v_inf, ramp, n = LP.fit()
    assert n == 9 and 7500.0 < v_inf < 10500.0 and 5000.0 < ramp < 8000.0, (v_inf, ramp)
    v125 = LP.plan_verdict(124801, 4155.0)
    assert v125["verdict"] == "stages" and v125["gain"] > 0.12 and "line through 9 episode(s)" in v125["text"], v125["text"]
    # a boot whose long episodes ARE slow (three of three) says so: the measure stands
    LP.reset_for_tests()
    for i, (tokens, wall) in enumerate(eps[1:6] + ((122112, 26960.0), (120640, 27100.0), (122112, 26500.0))):
        LP.note_episode(episode=i + 1, tokens=tokens, wall_ms=wall, prep_ms=1500.0, end_ms=1558.0, v_today=4155.0)
    assert LP.fit() is not None and LP.plan_verdict(124801, 4155.0)["verdict"] == "today"
    # the seed off: the episodes' own median rate carries (the form of before at their own length)
    LP.reset_for_tests()
    monkeypatch.setenv(LP.SEED_ENV, "0")
    for i, (tokens, wall) in enumerate(eps[1:6]):
        LP.note_episode(episode=i + 1, tokens=tokens, wall_ms=wall, prep_ms=1500.0, end_ms=1558.0, v_today=4155.0)
    v = LP.plan_verdict(72064, 4135.0)
    assert v["verdict"] == "today" and "their median rate" in v["text"]
    LP.reset_for_tests()
