# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-pf5b-1113 (PF5b): the planner's stage price learns from the boot's MEASURED stage episodes (formhp_pf2b_calib).

  C1  R = (1+measured gain)/(1+planned gain) per measured episode, shrunk toward 1 while few, clipped, geometric mean; 1.0 without a sample / switch off
  C2  only a MEASURED baseline counts (near-*, coverage >= 0.5, both gains finite) -- never the planner's own figure standing in for today's
  C3  the planner's VERDICT reads (1+gain)*R-1 against MIN_GAIN (the raw StagePlan.gain stays raw): R<1 turns a stages plan into pf2a, R>1 the other way; the reason names it
  C4  the executor's PIPE line feeds it (one sample per episode that ran with a measured baseline)
  C5  the prefilter memo's signature carries the factor (a verdict that moved with R is never answered from an old bracket)

MUTANTS: the verdict reads the raw gain, the executor does not feed the sample, a planner-source baseline counts."""

from __future__ import annotations

import importlib.util
import pathlib
import sys

import pytest

from flliper.srt import formhp_pf2b_calib as C
from flliper.srt import formhp_pf2b_gain as G
from flliper.srt import formhp_pf2b_prefilter as PF
from flliper.srt import formhp_pf2b_stages as S
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

pytestmark = pytest.mark.usefixtures("v100_measured")

HERE = pathlib.Path(__file__).parent
SRT = pathlib.Path(C.__file__).parent
CAUGHT = (AssertionError, pytest.fail.Exception, AttributeError)
_N = [0]


def _mutant(path: pathlib.Path, old: str, new: str):
    src = path.read_text()
    assert src.count(old) == 1, (path.name, old, src.count(old))
    _N[0] += 1
    name = f"_mutant_pf5b_{path.stem}_{_N[0]}"
    spec = importlib.util.spec_from_loader(name, loader=None)
    m = importlib.util.module_from_spec(spec)
    m.__file__ = str(path)
    sys.modules[name] = m
    exec(compile(src.replace(old, new), str(path), "exec"), m.__dict__)
    return m


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for k in (S.ENV, S.RUNNER_ENV, S.ORDER_ENV, C.ENV, G.ENV):
        monkeypatch.delenv(k, raising=False)
    S.reset_for_tests()
    C.reset_for_tests()
    G.reset_for_tests()
    yield
    S.reset_for_tests()
    C.reset_for_tests()
    G.reset_for_tests()


def _fig(gm, gp, src="near-idle", cover=1.0):
    return {"gain": gm, "gain_planned": gp, "src": src, "cover": cover}


def test_c1_the_factor_is_the_shrunk_geometric_mean_of_the_measured_ratios():
    assert C.factor() == 1.0 and C.describe() == "-"
    assert C.note(_fig(-0.2, 0.0), 1) == ""
    assert C.factor() == pytest.approx(0.8 ** (1 / 3), rel=1e-9)        # n=1: weight 1/3
    for i in range(3):
        C.note(_fig(-0.2, 0.0), i + 2)
    assert C.factor() == pytest.approx(0.8 ** (4 / 6), rel=1e-9)        # n=4: weight 4/6
    C.reset_for_tests()
    for i in range(10):
        C.note(_fig(2.0, 0.0), i)                                       # ratio 3.0 each: clipped to 1.5 at the end
    assert C.factor() == 1.5
    C.reset_for_tests()
    for i in range(10):
        C.note(_fig(-0.9, 0.0), i)
    assert C.factor() == 0.5


def test_c1_the_ratio_is_a_ratio_of_ratios_a_common_error_cancels():
    # the seeds are too optimistic for PF2a AND for the stages: planned +10 %, measured +10 % -> R = 1, not a correction of the seed
    for i in range(4):
        C.note(_fig(0.10, 0.10), i)
    assert C.factor() == pytest.approx(1.0, abs=1e-9)


def test_c1_the_switch_off_is_one(monkeypatch):
    C.note(_fig(-0.5, 0.0), 1)
    monkeypatch.setenv(C.ENV, "0")
    assert C.factor() == 1.0 and C.note(_fig(-0.5, 0.0), 2) == "switch off"


def scenario_only_measured_counts(c=C):
    c.reset_for_tests()
    assert c.note(_fig(0.1, 0.0, src="planner", cover=1.0), 1)           # the planner's own figure standing in for today's
    assert c.note(_fig(0.1, 0.0, src="near-idle", cover=0.2), 2)
    assert c.note(_fig(float("nan"), 0.0), 3)
    assert c.note(_fig(0.1, float("nan")), 4)
    assert c.note(_fig(-1.0, 0.0), 5)
    assert c.samples() == 0 and c.factor() == 1.0, (c.samples(), c.factor())
    assert c.note(_fig(0.1, 0.0, src="near-all", cover=0.5), 6) == "" and c.samples() == 1


def test_c2_only_a_measured_baseline_counts():
    scenario_only_measured_counts()


def test_mutant_c2_a_planner_source_baseline_counts_is_caught():
    mut = _mutant(SRT / "formhp_pf2b_calib.py", '        elif not src.startswith("near"):', "        elif False:")
    with pytest.raises(CAUGHT):
        scenario_only_measured_counts(mut)


def scenario_verdict_follows_the_calibration(S_=S, C_=C):
    rows = [13440] * 5
    p0 = S_.plan(rows, 32768)
    assert p0.verdict == "stages" and p0.calib == 1.0, p0.reason
    g = p0.gain
    line = g + 0.05                                                      # the line just above the raw gain: today pf2a
    assert S_.plan(rows, 32768, min_gain=line).verdict == "pf2a"
    for i in range(6):                                                   # the stages measured 50 % better than priced
        C_.note(_fig(0.5, 0.0), i)
    up = S_.plan(rows, 32768, min_gain=line)
    assert up.verdict == "stages" and up.calib > 1.0 and "measured stage episode" in up.reason and up.gain == pytest.approx(g), (up.verdict, up.reason)
    C_.reset_for_tests()
    for i in range(6):                                                   # ... and 40 % worse than priced
        C_.note(_fig(-0.4, 0.0), i)
    down = S_.plan(rows, 32768)
    assert down.verdict == "pf2a" and down.calib < 1.0 and down.reason.startswith("gain ") and "below 10 %" in down.reason, (down.verdict, down.reason)
    assert down.gain == pytest.approx(g)                                 # the raw price is untouched


def test_c3_the_verdict_reads_the_calibrated_gain_the_raw_price_stays_raw():
    scenario_verdict_follows_the_calibration()


def test_control_c3_an_unchanged_reload_of_the_planner_passes_the_scenario():
    same = "        eff = (1.0 + best.gain) * R - 1.0\n"
    mut = _mutant(SRT / "formhp_pf2b_stages.py", same, same)
    mut.reset_for_tests()
    scenario_verdict_follows_the_calibration(mut, C)


def test_mutant_c3_the_verdict_reads_the_raw_gain_is_caught():
    mut = _mutant(SRT / "formhp_pf2b_stages.py", "        eff = (1.0 + best.gain) * R - 1.0\n", "        eff = best.gain\n")
    mut.reset_for_tests()
    with pytest.raises(CAUGHT):
        scenario_verdict_follows_the_calibration(mut, C)


def test_c3_a_forced_plan_is_never_refused_by_the_calibration():
    for i in range(10):
        C.note(_fig(-0.9, 0.0), i)
    p = S.plan([13440] * 5, 32768, min_gain=-1.0e9)
    assert p.verdict == "stages"


def test_c5_the_prefilter_signature_carries_the_factor():
    rs = S.rates()
    a = PF.signature(rs, S, v100_qsa=None, requests=1)
    assert PF.signature(rs, S, v100_qsa=None, requests=1) == a
    for i in range(6):
        C.note(_fig(-0.4, 0.0), i)
    assert PF.signature(rs, S, v100_qsa=None, requests=1) != a


# ---------------------------------------------------------------------------------------------------------------------------------------------- C4 the executor feeds it
def _load(fname, tag):
    spec = importlib.util.spec_from_file_location(tag, str(HERE / fname))
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    return m


GN = _load("test_formhp_pf2b_gain_1113.py", "gain_helpers_pf5b")


@pytest.fixture
def _exec_env(monkeypatch):
    """The executor harness of test_formhp_pf2b_exec_1109 / the gain tests (their autouse fixture, repeated here)."""
    from flliper.srt import formhp_pf2b_book as B
    from flliper.srt import formhp_pf2b_boot as BT
    from flliper.srt import formhp_pf2b_exec as X
    from flliper.srt import formhp_pf2b_regions as RG
    from flliper.srt.layers.moe import formhp_control as FC
    import types

    X.reset_for_tests()
    B._HOST_EXTRA["mib"] = 0.0
    monkeypatch.setattr(FC, "tier_map_digest", lambda m, prefer_host=False: b"fp000000")
    monkeypatch.setattr(RG, "plan_regions", lambda ms, segs, ho, **kw: types.SimpleNamespace(routes=GN.E._all_routes(segs), regions={}))
    monkeypatch.setattr(BT, "fits", lambda rp, specs: None)
    yield
    X.reset_for_tests()


@pytest.mark.usefixtures("_exec_env")
def test_c4_an_episode_that_ran_with_a_measured_baseline_teaches_the_planner(monkeypatch):
    C.reset_for_tests()
    GN._drive()
    assert C.samples() == 1


@pytest.mark.usefixtures("_exec_env")
def test_c4_without_a_measured_baseline_nothing_is_learned(monkeypatch):
    C.reset_for_tests()
    GN._drive(rounds=False)
    assert C.samples() == 0


@pytest.mark.usefixtures("_exec_env")
def test_mutant_c4_the_executor_does_not_feed_the_sample_is_caught(monkeypatch):
    mut = _mutant(SRT / "formhp_pf2b_exec.py", "            _cal.note(figs, episode=getattr(run, \"episode\", \"?\"))\n", "            pass\n")
    C.reset_for_tests()
    GN._drive(mut)
    with pytest.raises(CAUGHT):
        assert C.samples() == 1


def test_c6_the_planners_reset_clears_the_measured_gain_state_too():
    """pf5l3-1113: the calibration moves the planner's VERDICT, so a test that fed it must not leave the next planner test with another one (vortest PF5L2: test_formhp_pf2brun_b5_1113::test_r2b ``stages == pf2a`` after
    the gain / calib / track tests of the same session): ``formhp_pf2b_stages.reset_for_tests`` clears formhp_pf2b_calib and formhp_pf2b_gain as well."""
    C.note(_fig(-0.4, 0.0), 1)
    G.note_round(8000, 2000.0)
    assert C.samples() == 1 and G.stats()["taken"] == 1
    S.reset_for_tests()
    assert C.samples() == 0 and C.factor() == 1.0 and G.stats()["taken"] == 0
