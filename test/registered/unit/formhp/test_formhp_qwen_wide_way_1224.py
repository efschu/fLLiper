# SPDX-License-Identifier: Apache-2.0
"""FORMHP-KVS-WIDE-WAY: which way a wide pass gets the keys and values of the passes before it.

In three starts 40 of 78 wide passes that chose their way took the slow one, every other one: the factor that told the way was taught by hundreds of short questions, and each slow
pass raised it just enough for one quick one."""
from __future__ import annotations

import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest

from flliper.srt import formhp_kvstream as ks
from flliper.test.ci.ci_register import register_cpu_ci
from test_formhp_qwen_rolling_prefix_1223 import _clean  # noqa: F401 -- a fixture: what one test has measured says nothing to the next

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


@pytest.fixture()
def roll(monkeypatch):
    ks._reset_for_tests()
    monkeypatch.setattr(ks, "ROLL_WIDE_ROWS", 4096)
    ks.note_geometry(528, 12)
    ks.note_arena_backend(True, roll=True)
    yield
    ks._reset_for_tests()


def _an_hour_of_short_questions():
    """Eight conversations of 10 000 to 17 000 tokens, 250 to 930 new rows a turn, as measured."""
    for i in range(60):
        ks.WAY_COSTS.note_picks(300 + 10 * i, 10_000 + 110 * i, 0.55 * (10_000 + 110 * i), 0.8, 0.7)


# ---- the way ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def test_short_questions_say_nothing_about_a_wide_pass(roll, monkeypatch):
    _an_hour_of_short_questions()
    assert ks.WAY_COSTS.v["picks"] < 0.5
    for p in (16_384, 114_688, 196_309, 510_000, 1_030_000):
        assert ks.roll_why_not(p, 16_384) == "" and ks.arena_short_turn(p, 50_000, 16_384) == ""
    assert "names a part" in ks.roll_why_not(70_720, 365)                          # a short question still takes its picks
    monkeypatch.setenv("FLLIPER_FORMHP_KVS_WIDE_WAY", "0")                         # MUTANT: the rule before
    assert ks.roll_why_not(114_688, 16_384) != ""


@pytest.mark.parametrize("on", [True, False])
def test_a_prompt_does_not_go_to_and_fro(roll, monkeypatch, on):
    """As measured: passes of 16 384 rows in three ranges, each range's picks name 86 % of the cells."""
    if not on:
        monkeypatch.setenv("FLLIPER_FORMHP_KVS_WIDE_WAY", "0")
    _an_hour_of_short_questions()
    whole = []
    for p in range(16_384, 196_309, 16_384):
        whole.append(ks.roll_why_not(p, 16_384) == "")
        n = p + 16_384
        if whole[-1]:
            ks.WIDE_WAYS.note("whole", n, 16_384, n / 1500.0)
        else:
            ks.WAY_COSTS.note_picks(16_384 / 3, p + 10_922, 0.86 * (p + 10_922), 8.0, 3.0)
            ks.WIDE_WAYS.note("picks", n, 16_384, n / 460.0)
    turns = sum(a != b for a, b in zip(whole, whole[1:]))
    assert (all(whole) if on else turns >= 4), whole


def test_where_both_ways_are_known_the_quicker_one_is_taken(roll):
    w, n = ks.WIDE_WAYS, 200_000
    for _ in range(2):
        w.note("whole", n, 16_384, 120.0, now=0.0)
        w.note("picks", n, 16_384, 60.0, now=0.0)
    assert "have waited 60 ms for their picks and 120 for the whole prefix" in w.why_picks(n, 16_384) or w.ms("picks", n, 16_384, now=1.0) == 60.0
    assert w.ms("whole", n, 16_384, now=1.0) == 120.0
    assert w.ms("picks", n, 16_384, now=w.OLD_S + 1.0) is None                     # what is a quarter of an hour old says nothing any more
    w.t.clear()
    w.note("whole", n, 16_384, 120.0)
    w.note("whole", n, 16_384, 120.0)
    assert ks.roll_why_not(n - 16_384, 16_384) == ""                               # one way known: the whole prefix
    w.note("picks", n, 16_384, 60.0)
    assert ks.roll_why_not(n - 16_384, 16_384) == ""                               # one pass is no measure
    w.note("picks", n, 16_384, 60.0)
    assert "have waited 60 ms for their picks" in ks.roll_why_not(n - 16_384, 16_384)
    assert ks.roll_why_not(40_000, 16_384) == "" == ks.roll_why_not(n - 32_768, 32_768)      # another depth, another width
    for _ in range(4):
        w.note("picks", n, 16_384, 300.0)
    assert ks.roll_why_not(n - 16_384, 16_384) == ""


def test_what_is_no_wide_pass_teaches_none(roll, monkeypatch):
    """The classes of width are coarse: a pass just too narrow to be a wide one lies in the class of one just wide enough."""
    monkeypatch.setattr(ks, "ROLL_WIDE_ROWS", 8192)
    w, n = ks.WIDE_WAYS, 200_000
    assert w._class(n, 5_000) == w._class(n, 9_000)
    for _ in range(3):
        w.note("picks", n, 5_000, 10.0)
        w.note("whole", n, 9_000, 120.0)
    assert w.ms("picks", n, 9_000) is None and w.ms("whole", n, 9_000) == 120.0 and ks.roll_why_not(n - 9_000, 9_000) == ""


class _Ev:
    def __init__(self, t, through=True):
        self.t, self.through = t, through

    def query(self):
        return self.through

    def elapsed_time(self, other):
        return other.t - self.t


def _pass(way, rows=16_384, n=130_000, ms=8.0, ranges=3, L=12, open_=0):
    calls = ranges * L
    ks._ATT.update(calls=calls, cmp_calls={"picks": calls, "whole": 0, "both": L, "own": 0}[way], m_sum=rows * L, n_sum=n * calls, n_max=n, stage_h=1.0,
                   ld_calls=L if way == "whole" else 0, ld_cells=L * n, ld_h=1.0, ld_ev=[],
                   ev=[(_Ev(0.0), _Ev(ms, i >= open_), _Ev(ms + 3.0, i >= open_)) for i in range(calls)])
    return ks.take_attn_stage()


def test_a_pass_says_itself_what_its_way_has_cost(roll):
    ks.set_pass_requests([(113_616, 60_000)])
    ks._STAGE["arena_layers"] = 12
    got = lambda way, rows=16_384: ks.WIDE_WAYS.ms(way, 130_000, rows)
    for way in ("picks", "whole"):
        _pass(way)
        _pass(way, ms=9.0)
    assert got("picks") == got("whole") == pytest.approx(36 * 8.5)
    ks.WIDE_WAYS.t.clear()
    for kw in (dict(way="both"), dict(way="own"), dict(way="picks", rows=900), dict(way="whole", open_=1)):      # both ways, the prompt's first pass, a short question, an event still open
        _pass(**kw)
        _pass(**kw)
    ks.set_pass_requests([(113_616, 60_000), (0, 40)])                             # another request in the same pass
    _pass("picks")
    _pass("picks")
    assert not ks.WIDE_WAYS.t


def test_the_switches_reach_the_running_server():
    from flliper.srt import formhp_pf2b_switches as S

    assert {"FLLIPER_FORMHP_KVS_WIDE_WAY", "FLLIPER_FORMHP_PLE_INTAKE", "FLLIPER_FORMHP_PROMPT_ROWS"} <= set(S.NAMES)
