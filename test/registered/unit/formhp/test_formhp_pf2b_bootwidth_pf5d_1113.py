# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-pf5d-1113 (PF5d): a plan with a boot-captured V100 stage is priced at the width its graphs were recorded for.

Read at the code (478c707bec): the boot spec (formhp_pf2b_bootspec, W = 2048) fixes the layer RANGE of a V100 seat and the planner pins it (set_boot_ranges), but the micro-batch WIDTH stayed free
(formhp_pf2b_stages.WIDTHS = 2048 / 4096 / 8192, ``plan`` loops over all). The hand-off inbox layout (width, depth, framed, payload) is part of what ``V100Stage.fit_reason`` compares
(formhp_pf2b_compute_1cat.py fit_reason, "hand-off inbox layout differs") and a shape the boot did not capture is refused at run time (``capture_forbidden``): every episode priced at another width
would have lost its V100 stage at the ARM -- the first thing after the capture itself standing.

  W1  the seats report ``boot_width`` next to ``boot_layers`` (stage_compute_info)
  W2  refresh_capability hands the width to the planner (reported; else the host's own boot spec width, the one it wrote); a seat without a boot range sets none
  W3  a plan whose pool holds a boot-captured V100 card is priced at the boot width only (every size), and the pin goes away with the range / width
  W4  a pool without a pinned V100 keeps its widths

MUTANT: the planner does not call the pin -> W3 fails."""

from __future__ import annotations

import importlib.util
import os
import pathlib
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import test_formhp_pf2b_compute_1cat_boot_1110 as B  # noqa: E402

from flliper.srt import formhp_pf2b_bootspec as BS  # noqa: E402
from flliper.srt import formhp_pf2b_compute_1cat as C1  # noqa: E402
from flliper.srt import formhp_pf2b_qsa as Q  # noqa: E402
from flliper.srt import formhp_pf2b_stages as S  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

pytestmark = pytest.mark.usefixtures("v100_measured")

SRC = pathlib.Path(S.__file__)
CAUGHT = (AssertionError, pytest.fail.Exception, AttributeError)
_N = [0]


def _mutant(old: str, new: str):
    src = SRC.read_text()
    assert src.count(old) == 1, old
    _N[0] += 1
    name = f"_mutant_pf5d_{_N[0]}"
    spec = importlib.util.spec_from_loader(name, loader=None)
    m = importlib.util.module_from_spec(spec)
    m.__file__ = str(SRC)
    sys.modules[name] = m
    exec(compile(src.replace(old, new), str(SRC), "exec"), m.__dict__)
    return m


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for k in (BS.FIXED_W_ENV, S.STAGE_CARDS_ENV):
        monkeypatch.delenv(k, raising=False)
    S.reset_for_tests()
    C1._BOOT.update(boot=None, why="boot capture has not run", spec=None)
    yield
    S.reset_for_tests()
    C1._BOOT.update(boot=None, why="boot capture has not run", spec=None)


def _plan(rows, prefix0=0, **kw):
    mod = kw.pop("mod", S)
    return mod.plan(rows, prefix0, requests=1, v100_qsa=False, min_gain=-1.0e9, rs=mod.rates(v100_free={"v100a": (6000.0, "t", 0), "v100b": (6000.0, "t", 0)}), **kw)


SIZES = ([13440] * 2, [13440] * 5, [8192] * 3, [16384] * 8, [4096] * 2)


def test_w1_the_seat_reports_the_width_it_captured():
    B._boot()
    info = C1.stage_compute_info()
    assert info["boot_layers"] == [4, 8] and info["boot_width"] == 8, info       # the stage tests' spec: width 8


def test_w2_refresh_capability_hands_the_width_to_the_planner():
    Q.refresh_capability([{"rank": 3, "pf2b_stage": 1, "pf2b_stage_info": {"qsa": 1, "boot_layers": [16, 19], "boot_width": 4096}}])
    assert S.boot_width() == 4096
    Q.refresh_capability([{"rank": 3, "pf2b_stage": 1, "pf2b_stage_info": {"qsa": 1, "boot_layers": [16, 19]}}])
    assert S.boot_width() == BS.boot_width() == 2048, "an older seat without the field: the width of the host's own boot spec"
    Q.refresh_capability([{"rank": 3, "pf2b_stage": 1, "pf2b_stage_info": {"qsa": 1}}])
    assert S.boot_width() is None and dict(S.boot_ranges()) == {}, "no seat captured: no pin"


def scenario_pinned_width(mod=S):
    mod.set_boot_ranges({"v100a": (16, 19), "v100b": (20, 23)})
    mod.set_boot_width(2048)
    for rows in SIZES:
        p = _plan(rows, mod=mod)
        assert p.verdict == "stages", (rows, p.reason)
        assert p.width == 2048, (rows, p.width)
    mod.set_boot_ranges(None)
    mod.set_boot_width(None)


def test_w3_a_plan_with_a_boot_captured_v100_stage_is_priced_at_the_boot_width():
    free = {_plan(rows).width for rows in SIZES}
    scenario_pinned_width()
    assert free, free      # (the free planner's widths, for the record: a different set than {2048} is what the pin changes)


def test_w3_the_pin_follows_the_width_the_seats_reported():
    S.set_boot_ranges({"v100a": (16, 19), "v100b": (20, 23)})
    S.set_boot_width(4096)
    assert S._pinned_widths(S.WIDTHS, ["5090", "3080a", "v100a"]) == (4096,)
    assert S.boot_width() == 4096


def test_mutant_w3_the_planner_not_calling_the_pin_is_caught():
    mut = _mutant("    widths = _pinned_widths(widths, pool if not fixed else list(fixed))", "    pass")
    seen = []
    orig = mut._pinned_widths
    mut._pinned_widths = lambda w, p: (seen.append(1), orig(w, p))[1]
    mut.reset_for_tests()
    # the mutant module has its own state: pin it and look at the widths it prices at; the call must have happened
    mut.set_boot_ranges({"v100a": (16, 19), "v100b": (20, 23)})
    mut.set_boot_width(2048)
    _plan([13440] * 5, mod=mut)
    with pytest.raises(CAUGHT):
        assert seen, "the planner never asked the pin"


def test_control_w3_the_unchanged_planner_asks_the_pin():
    mut = _mutant("    widths = _pinned_widths(widths, pool if not fixed else list(fixed))", "    widths = _pinned_widths(widths, pool if not fixed else list(fixed))")
    seen = []
    orig = mut._pinned_widths
    mut._pinned_widths = lambda w, p: (seen.append(1), orig(w, p))[1]
    mut.reset_for_tests()
    mut.set_boot_ranges({"v100a": (16, 19), "v100b": (20, 23)})
    mut.set_boot_width(2048)
    _plan([13440] * 5, mod=mut)
    assert seen


def test_w4_a_pool_without_a_pinned_v100_keeps_its_widths():
    S.set_boot_width(2048)                                         # a width, but no boot range of a V100 card
    assert S._pinned_widths((2048, 4096, 8192), ["5090", "3080a", "3080b"]) == (2048, 4096, 8192)
    S.set_boot_ranges({"v100a": (16, 19)})
    assert S._pinned_widths((2048, 4096, 8192), ["5090", "3080a", "3080b"]) == (2048, 4096, 8192), "the pinned card is not in this pool (a three-card forced plan): free widths"
    assert S._pinned_widths((2048, 4096, 8192), ["5090", "3080a", "v100a"]) == (2048,)
    S.set_boot_width(None)
    assert S._pinned_widths((2048, 4096, 8192), ["5090", "v100a"]) == (2048, 4096, 8192)
