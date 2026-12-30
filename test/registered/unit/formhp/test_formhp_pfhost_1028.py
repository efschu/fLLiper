"""formhp-pfhost-1028 -- the host thread of a Form B prefill chunk (formb135: TP0 is the long pole, the 3080s wait 78-84 %).

F2 (formhp_pf_overlap.RangePolicy): a wavefront chunk runs as 2 token ranges; K + 1 only while this boot's FORMHP-PFOVERLAP
rounds show the extra hand-off costs less than the host + peer idle it saves. formb135 measured the opposite (each range beyond 2:
~225 ms more handoff per 11k chunk, nothing saved) -- the danger direction is MORE ranges without a measured gain; the mutants
(the old auto rule, the inverted comparison) take it and fail here.
"""

from __future__ import annotations

import os
os.environ.setdefault("FLLIPER_FORMHP_PFHYB_WAIT_MEASURED", "0")  # formhp-latte-1029: these tests price the drop rule itself

import pytest

from flliper.srt import formhp_pf_overlap as pfo
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="stage-a-test-cpu")


# ---------------------------------------------------------------------------------------------------------------------
# F2: the range rule
# ---------------------------------------------------------------------------------------------------------------------
def _feed(pol, k, n, tokens, handoff, idle):
    for _ in range(n):
        pol.observe(k, tokens, handoff, idle, 0.0)


#: formb135 per 11k chunk: 2 ranges handoff 436 / uncovered 561 ms; 4 ranges handoff 886 / 1024 ms (3 ~ halfway)
FORMB135 = {2: (436.0, 561.0), 3: (661.0, 790.0), 4: (886.0, 1024.0)}


def _scenario(policy_cls, monkeypatch):
    """(K without measurements, K after formb135's rounds, K when one more range pays) for an 11k chunk (6 sub-chunks)."""
    monkeypatch.delenv("FLLIPER_FORMHP_PF_OVERLAP_RANGES", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_PF_RANGES_ADAPT", raising=False)
    pol = policy_cls(probe_every=0)
    monkeypatch.setattr(pfo, "_RANGE_POLICY", pol)
    first = len(pfo.range_chunks(6, 2))
    for k, (h, i) in FORMB135.items():
        _feed(pol, k, 4, 11264, h, i)
    measured = len(pfo.range_chunks(6, 2))
    _feed(pol, 3, 8, 11264, 480.0, 300.0)  # +44 ms handoff, -261 ms idle: one more range pays
    pays = len(pfo.range_chunks(6, 2))
    return first, measured, pays


def test_two_ranges_until_one_more_range_is_measured_to_pay(monkeypatch):
    assert _scenario(pfo.RangePolicy, monkeypatch) == (2, 2, 3)


class _OldAuto(pfo.RangePolicy):
    def choose(self, ceiling):  # mutant: the formhp-pfpipe-1027 auto rule (3 ranges for 6 sub-chunks), measurements ignored
        return int(ceiling)


class _Inverted(pfo.RangePolicy):
    def gain(self, k):  # mutant: the comparison inverted (more hand-off read as a gain)
        g = super().gain(k)
        return None if g is None else (g[1], g[0])


@pytest.mark.parametrize("mutant", [_OldAuto, _Inverted])
def test_the_mutants_take_more_ranges_without_a_measured_gain(monkeypatch, mutant):
    assert _scenario(mutant, monkeypatch) != (2, 2, 3)


def test_a_probe_runs_k_plus_one_once_per_probe_every_and_the_cut_is_stable_between_rounds(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_PF_OVERLAP_RANGES", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_PF_RANGES_ADAPT", raising=False)
    pol = pfo.reset_range_policy(probe_every=3)
    ks = []
    for _ in range(9):
        k = len(pfo.range_chunks(6, 2))
        assert len(pfo.range_chunks(6, 2)) == k  # a second call for the same chunk agrees (no state moved)
        ks.append(k)
        pol.observe(k, 11264, *FORMB135[k][:1], FORMB135[k][1], 0.0)
    assert ks == [2, 2, 2, 3, 2, 2, 2, 3, 2]
    assert pol.chosen == 2  # the probes measured worse: K stays 2


def test_the_ceiling_is_the_old_auto_rule_and_short_chunks_stay_two(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_PF_OVERLAP_RANGES", raising=False)
    pol = pfo.reset_range_policy(probe_every=0)
    for k in (2, 3, 4, 5):
        _feed(pol, k, 4, 10000, 100.0 * k, 2000.0 - 400.0 * k)  # every extra range pays
    assert len(pfo.range_chunks(3, 2)) == 2   # < 4 sub-chunks: ceiling 2
    assert len(pfo.range_chunks(6, 2)) == 3   # ceiling 3
    assert len(pfo.range_chunks(12, 2)) == 4  # ceiling 4, never 5


def test_the_round_line_feeds_the_rule_and_names_it(monkeypatch):
    pol = pfo.reset_range_policy(probe_every=0)
    clk = pfo.OverlapClock(0, emit=lambda s: None)
    clk.begin(1, 11264, mode="wavefront", m=4096)
    clk.ranges = [4096, 7168]
    clk.note_handoff(436.0)
    line = clk.end(48)
    assert "ranges_rule=" in line and len(pol.hist[2]) == 1
    clk.begin(2, 11264, mode="sequential")
    clk.end(48)
    assert len(pol.hist[2]) == 1  # a sequential round says nothing about K


def _round(clk, n, ranges, handoff, idle, tokens=16000):
    clk.begin(n, tokens, mode="wavefront", m=ranges[0])
    clk.ranges = list(ranges)
    clk.note_handoff(handoff)
    clk.host_idle_ms += idle
    return clk.end(48)


def test_a_number_set_by_hand_does_not_stay_behind(monkeypatch):
    """Start 17, 24.12.2026: one prompt with three ranges set in the running server, and every pass behind it ran with three: they had waited less, not run faster."""
    monkeypatch.delenv("FLLIPER_FORMHP_PF_OVERLAP_RANGES", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_PF_RANGES_ADAPT", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_PF_RANGES_PROBE_EVERY", raising=False)
    pol, clk = pfo.reset_range_policy(), pfo.OverlapClock(0, emit=lambda s: None)
    lines = [_round(clk, n, [6144, 9856], 400.0, 700.0) for n in range(4)]
    monkeypatch.setenv("FLLIPER_FORMHP_PF_OVERLAP_RANGES", "3")
    assert len(pfo.range_chunks(8, 4)) == 3
    lines += [_round(clk, 4 + n, [4096, 6144, 5760], 450.0, 100.0) for n in range(12)]
    monkeypatch.delenv("FLLIPER_FORMHP_PF_OVERLAP_RANGES")
    assert len(pfo.range_chunks(8, 4)) == 2 and pol.chosen == 2 and set(pol.hist) == {2}
    assert ["set" if "ranges_rule=set" in x else "rule" for x in lines] == ["rule"] * 4 + ["set"] * 12


def test_a_pass_on_its_way_when_the_number_was_taken_back_is_not_the_rule_s(monkeypatch):
    """qwen-1226, bea1fae7ff: two passes of somebody else's prompt had been cut in three while a measurement asked for three, and ended behind it: the rule went to three and stayed there."""
    monkeypatch.delenv("FLLIPER_FORMHP_PF_RANGES_ADAPT", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_PF_RANGES_PROBE_EVERY", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_PF_OVERLAP_RANGES", raising=False)
    pol, clk = pfo.reset_range_policy(), pfo.OverlapClock(0, emit=lambda s: None)
    for n in range(4):
        _round(clk, n, [8192, 7808], 400.0, 700.0)
    for n in range(4, 8):
        monkeypatch.setenv("FLLIPER_FORMHP_PF_OVERLAP_RANGES", "3")
        clk.begin(n, 16000, mode="wavefront", m=4096)
        clk.ranges = [4096, 6144, 5760]
        monkeypatch.delenv("FLLIPER_FORMHP_PF_OVERLAP_RANGES")                          # ... while the pass runs
        clk.host_idle_ms += 100.0
        assert "ranges_rule=set" in clk.end(48)
    assert len(pfo.range_chunks(8, 4)) == 2 and pol.chosen == 2 and set(pol.hist) == {2}


def test_a_narrow_pass_does_not_unlearn_and_says_nothing(monkeypatch, caplog):
    """Four sub-chunks allow three ranges, two do not: with every change of width the rule had said that it went to two, and back to three."""
    monkeypatch.delenv("FLLIPER_FORMHP_PF_OVERLAP_RANGES", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_PF_RANGES_PROBE_EVERY", raising=False)
    pol = pfo.reset_range_policy()
    for _ in range(3):
        pol.observe(2, 16000, 400.0, 700.0, 0.0), pol.observe(3, 16000, 450.0, 100.0, 0.0)
    with caplog.at_level("INFO", logger=pfo.logger.name):
        got = [pol.choose(c) for c in (3, 2, 3, 2, 4, 2)]
    assert got == [3, 2, 3, 2, 3, 2] and pol.chosen == 3 and pol.changes == 1
    assert len([r for r in caplog.records if "RANGES K" in r.getMessage()]) == 1
    for _ in range(8):
        pol.observe(3, 16000, 900.0, 700.0, 0.0)
    assert pol.choose(3) == 2 == pol.chosen and pol.changes == 2                          # ... what was measured moves it as before


def test_nobody_probes_unless_told_to(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_PF_OVERLAP_RANGES", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_PF_RANGES_ADAPT", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_PF_RANGES_PROBE_EVERY", raising=False)
    clk = pfo.OverlapClock(0, emit=lambda s: None)
    for every, want in ((None, {2}), ("5", {2, 3})):
        if every is not None:
            monkeypatch.setenv("FLLIPER_FORMHP_PF_RANGES_PROBE_EVERY", every)
        pfo.reset_range_policy()
        ks = []
        for n in range(80):
            ks.append(len(pfo.range_chunks(8, 4)))
            _round(clk, n, [16000 // ks[-1]] * ks[-1], 100.0 * ks[-1], 100.0)
        assert set(ks) == want, (every, ks)


# ---------------------------------------------------------------------------------------------------------------------
# F4a: the CPU price scale follows an under-prediction at once (the host waits for every ms of it)
# ---------------------------------------------------------------------------------------------------------------------
def _scale_after(monkeypatch, ratios, pred_ms=10.0):
    import torch

    from flliper.srt.layers.moe import formhp_prefill_cpu_split as cs

    clock = {"t": 0.0, "next": 0.0}

    class _T:
        @staticmethod
        def perf_counter():
            return clock["t"]

    monkeypatch.setattr(cs, "time", _T)

    def engine(layer, h, slots, w):
        clock["t"] += clock["next"] / 1000.0
        return torch.zeros(h.shape[0], 4)

    sp = cs.PrefillCpuSplit(engine)
    out = []
    for r in ratios:
        clock["next"] = sp.scale * r * pred_ms  # the CPU's true cost = r x the unscaled price; the prediction carries the live scale
        sp.run(0, torch.zeros(2, 4), torch.zeros(2, 2, dtype=torch.int32), torch.zeros(2, 2), 3, 6, sp.scale * pred_ms)
        out.append(sp.scale)
    return out


def test_an_under_prediction_sets_the_scale_at_once_and_an_over_prediction_decays(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_CPU_SCALE_FAST_UP", raising=False)
    s = _scale_after(monkeypatch, [1.49, 1.0, 1.0])
    assert abs(s[0] - 1.49) < 1e-9  # formb135: measured 1.49x the price -> 1.49 after ONE window
    assert abs(s[2] - 1.49) < 1e-9  # priced right from then on: no compounding
    d = _scale_after(monkeypatch, [0.5])
    assert abs(d[0] - (0.7 + 0.3 * 0.5)) < 1e-9  # downwards the EWMA (0.85, not 0.5)


def test_the_ewma_mutant_leaves_the_host_waiting(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_CPU_SCALE_FAST_UP", "0")  # mutant = the old rule: the EWMA in both directions
    s = _scale_after(monkeypatch, [1.49])
    assert not abs(s[0] - 1.49) < 1e-9 and s[0] < 1.2


def test_a_tiny_prediction_never_jumps_the_scale(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_CPU_SCALE_FAST_UP", raising=False)
    s = _scale_after(monkeypatch, [40.0], pred_ms=0.05)  # the engine call's overhead against a 0.05 ms price
    assert s[0] < 40.0 * 0.5


# ---------------------------------------------------------------------------------------------------------------------
# F4b: the PFHYB CPU part of a window stops at the cards' measured time of that window
# ---------------------------------------------------------------------------------------------------------------------
def _hy():
    import test_formhp_pfhyb_1027 as hyt

    return hyt, hyt._hyb()


def test_the_cpu_part_stops_at_the_cards_measured_window_time():
    hyt, hy = _hy()
    hy.freeze(256, 0.106)
    _k, drop0, pred0 = hy.select(0, list(range(hyt.R)), 256)
    assert drop0 and pred0 > 0
    cap = pred0 * 0.4  # the cards needed only 40 % of that CPU part last round
    hy.note_card_ms(0, 128, cap / 2.0)  # measured at T = 128: per row, scaled to the round's T = 256
    hy.freeze(256, 0.106)
    _k, drop, pred = hy.select(0, list(range(hyt.R)), 256)
    assert pred <= cap + 1e-9 and len(drop) < len(drop0)
    assert hy.select(1, list(range(hyt.R)), 256)[1] == hy.select(1, list(range(hyt.R)), 256)[1]  # layer 1 unmeasured: uncapped
    hy.note_window(hyt.R, hyt.R - len(drop), len(drop), pred)
    line = hy.end_round(7, 256)
    assert "card_capped=1" in line
    # within a round the cap is frozen (a pure function of (layer, T)): a new measurement moves the NEXT round only
    hy.freeze(256, 0.106)
    before = hy.select(0, list(range(hyt.R)), 256)
    hy.note_card_ms(0, 256, 1e6)
    assert hy.select(0, list(range(hyt.R)), 256) == before


def test_the_uncapped_mutant_lets_the_host_wait():
    hyt, hy = _hy()
    hy.card_cap_on = False  # mutant / switch 0: the CPU part ignores the cards' time
    hy.freeze(256, 0.106)
    _k, _d, pred0 = hy.select(0, list(range(hyt.R)), 256)
    hy.note_card_ms(0, 256, pred0 * 0.4)
    hy.freeze(256, 0.106)
    assert hy.select(0, list(range(hyt.R)), 256)[2] > pred0 * 0.4  # the CPU part outlasts the cards: the host waits


def test_the_card_time_excludes_a_cpu_wait_inside_the_collect_loop():
    from flliper.srt.layers.moe.formhp_pfhyb import window_card_ms

    assert window_card_ms(1.0, 1.030, 0.0) == pytest.approx(30.0)
    # the host already waited 12 ms for the CPU part at a range hand-off: the cards did not compute those 12 ms longer
    assert window_card_ms(1.0, 1.030, 12.0) == pytest.approx(18.0)
    assert window_card_ms(1.0, 1.005, 12.0) == 0.0


# ---------------------------------------------------------------------------------------------------------------------
# F4c: an expert the PFHYB dropped and the window then routed heavily (a miss) is not dropped again for a few rounds
# ---------------------------------------------------------------------------------------------------------------------
def _miss_rounds(hold_rounds, n_rounds):
    """Round 0 drops rows and misses the hottest dropped one; returns whether that row is dropped in rounds 1..n_rounds."""
    hyt, hy = _hy()
    hy.miss_hold_rounds = hold_rounds
    rows = list(range(hyt.R))
    hy.freeze(256, 0.106)
    _k, drop, pred = hy.select(0, rows, 256)
    missed = max(drop)
    hy.note_window(len(rows), len(rows) - len(drop), len(drop), pred)
    hy.note_residual(len(drop), 40, 2.0, 1.0, {r: (40 if r == missed else 1) for r in drop}, len(drop), 30, layer=0)
    line = hy.end_round(0, 256)
    assert "misses=1" in line
    out = []
    for n in range(1, n_rounds + 1):
        hy.freeze(256, 0.106)
        out.append(missed in hy.select(0, rows, 256)[1])
        assert hy.select(0, rows, 256) == hy.select(0, rows, 256)  # pure within the round
        hy.note_window(len(rows), 0, 0, 0.0)
        hy.end_round(n, 256)
    return out


def test_a_missed_expert_streams_for_the_hold_and_may_drop_again_after_it():
    assert _miss_rounds(3, 4) == [False, False, False, True]


def test_the_mutant_without_a_hold_drops_the_missed_expert_again():
    assert _miss_rounds(0, 1) == [True]  # mutant / switch 0: the next round drops it again and the host waits for it again


def test_only_heavy_lookups_are_misses_and_other_layers_are_untouched():
    hyt, hy = _hy()
    hy.miss_hold_rounds = 8
    hy.freeze(256, 0.106)
    _k, drop, _p = hy.select(0, list(range(hyt.R)), 256)
    hy.note_residual(len(drop), 9, 1.0, 1.0, {r: 15 for r in drop}, len(drop), 9, layer=0)  # 15 < HEAVY_ROWS: no miss
    hy.note_residual(1, 16, 1.0, 1.0, {drop[0]: 16}, 1, 16, layer=1)  # a miss on layer 1 only
    hy.note_window(hyt.R, 0, 0, 0.0)
    hy.end_round(0, 256)
    hy.freeze(256, 0.106)
    assert hy.select(0, list(range(hyt.R)), 256)[1] == drop
    assert drop[0] not in hy.select(1, list(range(hyt.R)), 256)[1]


# ---------------------------------------------------------------------------------------------------------------------
# instrument: FORMHP-BG-PIN thread=scheduler-main cpus=<affinity> psr=<cpu> (+ WARN on a CPU-tier / BG-PIN cpu)
# ---------------------------------------------------------------------------------------------------------------------
def _stat(comm, psr):
    # fields 3..52 after the command name; field 39 = processor
    rest = ["S"] + [str(i) for i in range(4, 53)]
    rest[39 - 3] = str(psr)
    return f"4242 ({comm}) " + " ".join(rest)


def test_the_psr_is_field_39_counted_after_the_last_parenthesis():
    from flliper.srt import formhp_bg_pin as bp

    assert bp.psr_of_stat(_stat("python3", 17)) == 17
    assert bp.psr_of_stat(_stat("a) (b c", 5)) == 5  # a thread name with spaces and ')' does not shift the fields
    assert bp.psr_of_stat("garbage") is None
    import threading

    me = threading.get_native_id()
    import os

    assert bp.thread_psr(me) in os.sched_getaffinity(0)


def test_the_off_by_one_mutant_reads_the_wrong_field():
    def mutant(raw):  # field 38 (exit_signal) instead of 39, or counted from the first ')'
        return int(raw.split(")", 1)[1].split()[38 - 3])

    assert mutant(_stat("a) (b c", 5)) != 5


@pytest.fixture
def reserved():
    from flliper.srt import formhp_bg_pin as bp

    held = []

    def take(cpus):
        bp.reserve_cpus(cpus)
        held.extend(cpus)

    yield take
    bp.release_cpus(held)


def test_a_main_thread_on_a_cpu_tier_or_bg_pin_cpu_is_warned(monkeypatch, reserved):
    import os

    from flliper.srt import formhp_bg_pin as bp

    allowed = sorted(os.sched_getaffinity(0))
    if len(allowed) < 2:
        pytest.skip("needs two allowed cpus")
    tier, bg = allowed[0], allowed[-1]
    monkeypatch.setattr(bp, "thread_psr", lambda tid, pid=None: tier)
    monkeypatch.setattr(bp.os, "sched_getaffinity", lambda tid: set(allowed))
    line, warn = bp.main_thread_lines(1234)
    assert warn is None and f"psr={tier}" in line  # nothing reserved: no CPU tier, no BG set -> no warning
    reserved([tier])
    line, warn = bp.main_thread_lines(1234)
    assert line.startswith(f"FORMHP-BG-PIN thread=scheduler-main tid=1234 cpus={allowed} psr={tier}")
    assert warn and "CPU-tier cpu" in warn
    monkeypatch.setattr(bp, "thread_psr", lambda tid, pid=None: bg)
    _line, warn = bp.main_thread_lines(1234)
    assert warn and "BG-PIN cpu" in warn


def test_the_watch_logs_at_start_once_per_process(monkeypatch, caplog):
    import logging

    from flliper.srt import formhp_bg_pin as bp

    monkeypatch.setattr(bp, "_WATCH", None)
    with caplog.at_level(logging.INFO, logger=bp.logger.name):
        t = bp.start_main_thread_watch("scheduler-main", interval_s=3600.0)
        assert t is not None and bp.start_main_thread_watch("scheduler-main", interval_s=3600.0) is t
    t.stop.set()
    t.join(5.0)
    assert sum("FORMHP-BG-PIN thread=scheduler-main" in r.getMessage() for r in caplog.records) == 1
    monkeypatch.setattr(bp, "_WATCH", None)
    monkeypatch.setenv("FLLIPER_FORMHP_BG_PIN_WATCH", "0")
    assert bp.start_main_thread_watch() is None
