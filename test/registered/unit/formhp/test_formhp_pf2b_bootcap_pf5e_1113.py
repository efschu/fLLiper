# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-pf5e-1113 (PF5e): the planner knows the pools a boot-captured V100 stage was sized for and leaves the card out of an episode that does not fit.

Read at the code (a87a88fac7): the boot spec sizes the V100 pools for ``bootspec.DEFAULT_REQS`` = 2 requests and prefix ``DEFAULT_PREFIX`` 131072 + ``NOMINAL_MBS`` micro-batches; ``V100Stage.fit_reason``
(formhp_pf2b_compute_1cat.py) refuses an episode with more requests ("the episode needs nslots=...") or a longer end position (ppr), and nothing can be allocated or captured at run time. The planner did not
look: a V100 stage planned for a 3-request or 150k-token episode was refused at the ARM, AFTER the booking.

  E1  boot_cap_short names a short episode (request count, end position), None when it fits / the card has no boot capture
  E2  stage_pool leaves a PINNED card with too small pools out (named in ``dropped``); a card without a boot range is not asked
  E3  refresh_capability hands the pools to the planner (reported ``boot_cap``; else the host's own boot spec capacity); no boot range = none
  E4  the seat reports ``boot_cap`` (request slots, tokens per request) next to boot_layers / boot_width
  E5  a plan of an episode that fits keeps the card

MUTANT: the pool does not ask the capacity -> E2 fails."""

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
FREE = {"v100a": (6000.0, "t", 0), "v100b": (6000.0, "t", 0)}


def _mutant(old: str, new: str):
    src = SRC.read_text()
    assert src.count(old) == 1, old
    _N[0] += 1
    name = f"_mutant_pf5e_{_N[0]}"
    spec = importlib.util.spec_from_loader(name, loader=None)
    m = importlib.util.module_from_spec(spec)
    m.__file__ = str(SRC)
    sys.modules[name] = m
    exec(compile(src.replace(old, new), str(SRC), "exec"), m.__dict__)
    return m


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for k in (BS.FIXED_W_ENV, BS.FIXED_REQS_ENV, BS.FIXED_PREFIX_ENV, S.STAGE_CARDS_ENV):
        monkeypatch.delenv(k, raising=False)
    S.reset_for_tests()
    C1._BOOT.update(boot=None, why="boot capture has not run", spec=None)
    yield
    S.reset_for_tests()
    C1._BOOT.update(boot=None, why="boot capture has not run", spec=None)


def test_e1_the_short_episode_is_named():
    S.set_boot_caps({"v100a": (2, 139264)})
    assert S.boot_cap_short("v100a", 2, 139264) is None
    assert "3 requests" in S.boot_cap_short("v100a", 3, 1000) and "hold 2" in S.boot_cap_short("v100a", 3, 1000)
    assert "139265 tokens" in S.boot_cap_short("v100a", 1, 139265)
    assert S.boot_cap_short("v100b", 99, 10 ** 9) is None, "a card without a boot capture is not asked"


def test_e1_junk_and_the_host_are_left_out():
    S.set_boot_caps({"v100a": {"nslots": 2, "tokens": 4096}, "5090": (1, 1), "v100b": (0, 5), "3080a": "x", "3080b": (2,)})
    assert dict(S.boot_caps()) == {"v100a": (2, 4096)}


def scenario_pool_leaves_a_short_card_out(mod=S):
    mod.set_boot_ranges({"v100a": (16, 19), "v100b": (20, 23)})
    mod.set_boot_caps({"v100a": (2, 139264), "v100b": (4, 262144)})
    rs = mod.rates(v100_free=FREE)
    fam = mod.families()
    pool, dropped = mod.stage_pool(rs, width=2048, prefix_end=100000, requests=3, episode_tokens=60000, fam=fam)
    assert "v100a" not in pool and "3 requests" in dropped["v100a"] and "v100b" in pool, (pool, dropped)
    pool, dropped = mod.stage_pool(rs, width=2048, prefix_end=200000, requests=1, episode_tokens=60000, fam=fam)
    assert "v100a" not in pool and "v100b" in pool and "tokens" in dropped["v100a"], (pool, dropped)
    pool, dropped = mod.stage_pool(rs, width=2048, prefix_end=300000, requests=1, episode_tokens=60000, fam=fam)
    assert "v100a" not in pool and "v100b" not in pool
    pool, dropped = mod.stage_pool(rs, width=2048, prefix_end=100000, requests=2, episode_tokens=60000, fam=fam)
    assert {"v100a", "v100b"} <= set(pool) and not dropped, (pool, dropped)


def test_e2_a_pinned_card_with_pools_too_small_sits_the_episode_out():
    scenario_pool_leaves_a_short_card_out()


def test_e2_a_card_without_a_boot_range_is_not_asked():
    S.set_boot_caps({"v100a": (2, 139264)})              # a capacity but no pin (a seat that reports no range)
    pool, dropped = S.stage_pool(S.rates(v100_free=FREE), width=2048, prefix_end=10 ** 6, requests=9, episode_tokens=10 ** 6, fam=S.families())
    assert "v100a" in pool and "v100a" not in dropped


def test_mutant_e2_the_pool_not_asking_the_capacity_is_caught():
    mut = _mutant("        short = boot_cap_short(c, requests, prefix_end) if pin is not None else None", "        short = None")
    mut.reset_for_tests()
    with pytest.raises(CAUGHT):
        scenario_pool_leaves_a_short_card_out(mut)


def test_control_e2_an_unchanged_reload_passes_the_scenario():
    same = "        short = boot_cap_short(c, requests, prefix_end) if pin is not None else None"
    mut = _mutant(same, same)
    mut.reset_for_tests()
    scenario_pool_leaves_a_short_card_out(mut)


def test_e3_refresh_capability_hands_the_pools_to_the_planner():
    Q.refresh_capability([{"rank": 3, "pf2b_stage": 1, "pf2b_stage_info": {"qsa": 1, "boot_layers": [16, 19], "boot_cap": {"nslots": 4, "tokens": 65536}}}])
    assert dict(S.boot_caps()) == {"v100a": (4, 65536)}
    Q.refresh_capability([{"rank": 3, "pf2b_stage": 1, "pf2b_stage_info": {"qsa": 1, "boot_layers": [16, 19]}}])
    assert dict(S.boot_caps()) == {"v100a": BS.boot_capacity()} and BS.boot_capacity()[1] == 131072 + 2048 * 4 and BS.boot_capacity()[0] >= 2, "an older seat: the capacity of the host's own boot spec (pf5l3h: the request slots are derived from the V100's free VRAM, >= 2)"
    Q.refresh_capability([{"rank": 3, "pf2b_stage": 1, "pf2b_stage_info": {"qsa": 1}}])
    assert dict(S.boot_caps()) == {}


def test_e4_the_seat_reports_the_pools_it_was_sized_for():
    B._boot()
    info = C1.stage_compute_info()
    cap = info["boot_cap"]
    assert cap["nslots"] == 2 and cap["tokens"] >= 64 and cap["tokens"] % 64 == 0, info


def test_e5_a_plan_of_an_episode_that_fits_keeps_the_card_and_one_that_does_not_plans_without_it():
    S.set_boot_ranges({"v100a": (16, 19), "v100b": (20, 23)})
    S.set_boot_caps({"v100a": (2, 139264), "v100b": (2, 139264)})
    rs = S.rates(v100_free=FREE)
    fits = S.plan([13440, 13440], 0, requests=1, v100_qsa=False, min_gain=-1.0e9, rs=rs)
    assert fits.verdict == "stages" and {"v100a", "v100b"} <= {st.card for st in fits.stages if st.layers > 0} and not fits.dropped, (fits.verdict, fits.dropped)
    many = S.plan([13440, 13440], 0, requests=3, v100_qsa=False, min_gain=-1.0e9, rs=rs)
    assert many.verdict == "stages" and not ({"v100a", "v100b"} & {st.card for st in many.stages if st.layers > 0}), many.stages
    assert "3 requests" in many.dropped["v100a"] and "3 requests" in many.dropped["v100b"], many.dropped
