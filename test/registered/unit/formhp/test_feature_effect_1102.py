# SPDX-License-Identifier: Apache-2.0
"""formhp-feffect-1102: the FEATURE-EFFECT framework (CPU, no GPU) and its first line, the scheduler thread's planning time per prefill pass.

Measured 02.11. (FORMHP-PFGAP, boot 145213 = 26a8d41081): pass 1004 sched_ms=105.7 tick 18.9 fit 1.9 room 55.5 grow 0.0 refit 0.0
prep 1.2 other 28.4; the hypothesis (02.11.): <= 10 ms a pass, pure CPU bookkeeping, every component > 1 ms an IMPL_GAP.
"""

from __future__ import annotations

import re
import time
import types

import pytest

from flliper.srt import feature_effect as fe

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=5, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass


CLOCK = {"t": 0.0}


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv("FLLIPER_FEATURE_EFFECT", raising=False)
    monkeypatch.setenv("FLLIPER_FEATURE_EFFECT_WINDOW_S", "60")
    CLOCK["t"] = 0.0
    monkeypatch.setattr(fe, "_clock", lambda: CLOCK["t"])   # the window clock of observe / count / tick
    fe.reset_for_tests()
    yield
    fe.reset_for_tests()


def _fields(line):
    return dict(re.findall(r"(\w+)=(\S+)", line))


def test_one_line_per_feature_and_window_with_percentiles_and_the_hypothesis():
    fe.register("demo", "load_ms", target=5.0, physics=2.0, cost="1_kernel")
    assert fe.tick(now=0.0) == []                       # the window starts
    for v in range(1, 11):
        fe.observe("demo", float(v))
    assert fe.tick(now=30.0) == []                      # not due
    lines = fe.tick(now=60.0)
    assert len(lines) == 1
    f = _fields(lines[0])
    assert lines[0].startswith("FEATURE-EFFECT name=demo ")
    assert f["metric"] == "load_ms" and f["n"] == "10" and f["p50"] == "5.50" and f["p90"] == "9.10" and f["max"] == "10.0"
    assert f["target"] == "5.00" and f["physics"] == "2.00" and f["cost"] == "1_kernel" and f["window_s"] == "60"
    assert f["verdict"] == "IMPL_GAP"
    assert fe.tick(now=120.0) == []                     # cleared: a window without data has no line


@pytest.mark.parametrize("vals,verdict", [([1.0, 2.0, 3.0], "OK"), ([6.0] * 5, "AT_PHYSICS"), ([20.0] * 5, "IMPL_GAP")])
def test_default_verdicts_lower_is_better(vals, verdict):
    # target 4 below the physics 5.5: a value at the physics is AT_PHYSICS, far above it an IMPL_GAP
    fe.register("lb", "ms", target=4.0, physics=5.5)
    fe.tick(now=0.0)
    for v in vals:
        fe.observe("lb", v)
    assert _fields(fe.tick(now=61.0)[0])["verdict"] == verdict


@pytest.mark.parametrize("vals,verdict", [([10.0] * 3, "OK"), ([7.0] * 3, "AT_PHYSICS"), ([2.0] * 3, "IMPL_GAP")])
def test_default_verdicts_higher_is_better(vals, verdict):
    fe.register("hb", "gbps", target=9.0, physics=8.0, lower_is_better=False)
    fe.tick(now=0.0)
    for v in vals:
        fe.observe("hb", v)
    assert _fields(fe.tick(now=61.0)[0])["verdict"] == verdict


def test_switch_off_writes_nothing(monkeypatch):
    monkeypatch.setenv("FLLIPER_FEATURE_EFFECT", "0")
    fe.register("off", "ms", 1.0, 1.0)
    fe.observe("off", 5.0)
    assert fe.tick(now=0.0) == [] and fe.tick(now=100.0) == []


def test_observe_is_cheap_on_the_scheduler_thread():
    fe.register("cheap", "ms", 1.0, 1.0)
    fe.tick()
    n = 20000
    t0 = time.perf_counter()
    for i in range(n):
        fe.observe("cheap", float(i))
    per_us = (time.perf_counter() - t0) / n * 1e6
    assert per_us < 25.0, f"{per_us:.1f} us per observe"
    assert len(fe._FEATURES["cheap"].samples["metric"]) <= fe.MAX_SAMPLES


def test_sched_plan_line_names_every_component_above_one_ms_as_the_gap():
    """Boot 145213 pass 1004: sched 105.7 = tick 18.9 + fit 1.9 + room 55.5 + prep 1.2 + other 28.4 (+ 0 grow/refit)."""
    fe.tick(now=0.0)
    for _ in range(12):
        fe.observe_plan({"tick": 18.9, "fit": 1.9, "room": 55.5, "grow": 0.0, "refit": 0.0, "prep": 1.2}, 105.7, 28.4)
    line = fe.tick(now=60.0)[0]
    f = _fields(line)
    assert f["name"] == "sched-plan" and f["verdict"] == "IMPL_GAP" and f["target"] == "10.0" and f["p90"] == "106"
    assert f["physics"] == "unknown" and f["physics_src"].startswith("unknown(")     # review 65: no chosen number
    assert f["over_1ms_p90"] == "tick:18.9,fit:1.90,room:55.5,prep:1.20,other:28.4"
    assert "room=55.5/55.5/55.5" in f["components_ms"]
    assert float(f["plan_share"]) == pytest.approx(12 * 105.7 / 60000.0, abs=1e-3)


def test_sched_plan_ok_when_every_pass_is_bookkeeping_only():
    fe.tick(now=0.0)
    for _ in range(30):
        fe.observe_plan({"tick": 0.3, "fit": 0.2, "room": 0.4, "grow": 0.0, "refit": 0.0, "prep": 0.5}, 2.0, 0.6)
    f = _fields(fe.tick(now=60.0)[0])
    assert f["verdict"] == "OK" and f["over_1ms_p90"] == "-"


def test_the_pfgap_pass_feeds_the_plan_line_and_its_begin_closes_the_window(monkeypatch):
    from flliper.srt import formhp_pfgap as pg

    monkeypatch.delenv("FLLIPER_FORMHP_PFGAP", raising=False)
    clock = CLOCK
    clock["t"] = 1000.0
    pg.begin()                                           # the window starts at the first pass
    pg.add("room", 55.5)
    pg.add("tick", 18.9)
    batch = types.SimpleNamespace(forward_mode=types.SimpleNamespace(is_extend=lambda: True), reqs=[], extend_num_tokens=16128)
    assert pg.emit(types.SimpleNamespace(chunked_req=None), batch, 105.7) is not None
    assert fe._FEATURES["sched-plan"].samples["room"] == [55.5]
    clock["t"] += 61.0
    lines = []
    monkeypatch.setattr(fe.logger, "info", lambda msg, *a: lines.append(msg % a if a else msg))
    pg.begin()                                           # the next pass: the window is due
    assert any(ln.startswith("FEATURE-EFFECT name=sched-plan ") and "verdict=IMPL_GAP" in ln for ln in lines), lines


class _G:
    def __init__(self):
        self.vals = {}

    def labels(self, *lb):
        g = self

        class _L:
            def set(self_, v):
                g.vals[lb] = v
        return _L()


def test_the_window_sets_the_victoriametrics_gauges(monkeypatch):
    """The same path as the weg2_* series: prometheus gauges on the server's /metrics, scraped into VictoriaMetrics."""
    gs = {k: _G() for k in ("p50", "p90", "max", "target", "physics", "verdict", "comp")}
    monkeypatch.setitem(fe._PROM, "g", gs)
    fe.set_rank("tp0")
    fe.tick(now=0.0)
    for _ in range(5):
        fe.observe_plan({"tick": 18.9, "fit": 1.9, "room": 55.5, "grow": 0.0, "refit": 0.0, "prep": 1.2}, 105.7, 28.4)
    fe.tick(now=60.0)
    assert gs["p90"].vals[("sched-plan", "tp0")] == pytest.approx(105.7) and gs["target"].vals[("sched-plan", "tp0")] == 10.0
    assert gs["verdict"].vals[("sched-plan", "tp0")] == fe.VERDICT_CODE["IMPL_GAP"]
    assert gs["comp"].vals[("sched-plan", "tp0", "room")] == pytest.approx(55.5)
    assert ("sched-plan", "tp0") not in gs["physics"].vals                          # unknown physics: no series


def test_without_a_metrics_dir_nothing_is_exported(monkeypatch):
    monkeypatch.delenv("PROMETHEUS_MULTIPROC_DIR", raising=False)
    monkeypatch.setitem(fe._PROM, "g", None)
    monkeypatch.setitem(fe._PROM, "off", False)
    assert fe._prom() is None


def test_cxxloop_tail_without_an_engine_round_is_no_effect_with_the_python_reasons():
    from flliper.srt.speculative import formhp_cxx_tail as ct

    fe.tick(now=0.0)
    for _ in range(700):
        ct._fe_count("dead")
    for _ in range(250):
        ct._fe_count("chain_not_armed")
    f = _fields(fe.tick(now=60.0)[0])
    assert f["name"] == "cxxloop-tail" and f["verdict"] == "NO_EFFECT"
    assert f["engine_rounds"] == "0" and f["python_rounds"] == "950" and f["python_by"] == "dead:700,chain_not_armed:250"


def test_cxxloop_tail_armed_rounds_at_target_are_ok_and_mostly_python_is_a_gap():
    from flliper.srt.speculative import formhp_cxx_tail as ct

    fe.tick(now=0.0)
    for _ in range(90):
        ct._fe_engine(0.4)
    for _ in range(10):
        ct._fe_count("plan_sig")
    f = _fields(fe.tick(now=60.0)[0])
    assert f["verdict"] == "OK" and f["engine_share"] == "0.90"
    for _ in range(10):
        ct._fe_engine(0.4)
    for _ in range(90):
        ct._fe_count("plan_sig")
    assert _fields(fe.tick(now=120.0)[0])["verdict"] == "IMPL_GAP"


def test_short_first_reports_the_queue_wait_and_the_long_prompts_kept_speed():
    from flliper.srt import formhp_short_first as sf

    st = sf.State()
    st.ms_per_row = 0.256
    fe.tick(now=0.0)
    picks = {"a": {"rows": 2000.0, "pred": 1800.0, "q0": 100.0}, "b": {"rows": 2000.0, "pred": 1800.0, "q0": 101.0}}
    sf._fe_account(picks, ["a", "b"], 106.0, st, 14000, 14000 * 0.256 + 1200.0)
    f = _fields(fe.tick(now=60.0)[0])
    assert f["name"] == "short-first" and f["admitted"] == "2" and f["p90"] == "5.90" and f["verdict"] == "OK"
    assert float(f["long_keep"]) == pytest.approx(14000 * 0.256 / (14000 * 0.256 + 1200.0), abs=0.01)
    # the long prompt paid more than 1/(1+decode_share) allows: HARM
    sf._fe_account(picks, ["a", "b"], 106.0, st, 2000, 2000 * 0.256 + 20000.0)
    assert _fields(fe.tick(now=120.0)[0])["verdict"] == "HARM"


def test_a_decode_only_feature_flushes_on_its_own_values_and_stays_bounded(monkeypatch):
    """Review 65: no prefill pass, no tick -- the window still closes when a value arrives after it, and a list never passes MAX_SAMPLES."""
    from flliper.srt.speculative import formhp_cxx_tail as ct

    lines = []
    monkeypatch.setattr(fe.logger, "info", lambda msg, *a: lines.append(msg % a if a else msg))
    ct._fe_engine(0.3)                                    # the first value starts the window (no tick anywhere)
    for _ in range(3 * fe.MAX_SAMPLES):
        ct._fe_engine(0.3)
    assert len(fe._FEATURES["cxxloop-tail"].samples["metric"]) <= fe.MAX_SAMPLES
    CLOCK["t"] = 61.0
    ct._fe_engine(0.3)                                    # due: this value closes the window
    assert any(ln.startswith("FEATURE-EFFECT name=cxxloop-tail ") and "physics=unknown" in ln for ln in lines), lines


def test_short_first_physics_is_derived_from_the_measured_cycle():
    from flliper.srt import formhp_short_first as sf

    st = sf.State()
    st.ms_per_row = 0.256
    fe.tick(now=0.0)
    picks = {"a": {"rows": 2000.0, "pred": 1800.0, "q0": 100.0}}
    for dt in (4100.0, 4200.0, 4300.0):
        sf._fe_account(picks, ["a"], 106.0, st, 14000, dt)
    f = _fields(fe.tick(now=60.0)[0])
    assert f["physics"] == "4.20" and f["physics_src"] == "one_long_prompt_cycle_p50_measured_this_window"
