# SPDX-License-Identifier: Apache-2.0
"""FORMHP-RELIEF-SHARE: whether the card behind the slowest link sits a prompt's pass out goes by what it would have to compute, the pass's rows times its part of the lookups.

A pass of 3 000 rows took 482 ms with that card at 3 % of the lookups and 829 ms at 21.5 %, 505 to 517 without it whatever its part (39cf3cfaa7, e1d660cac9). The limit by the rows alone, 4 097, kept it in all of them.

  * what a pass counts as, and the rows the log names for it;
  * the part as it is reckoned: from what the last two passes routed and where the experts lie now;
  * the limit is found by the passes of the run, on passes drawn from the measured lines, also where the link or the loading costs something else;
  * the pass itself: real host, partner threads, relief and exchange, the counts out of the host's own round end; the sum is the one without a relief either way;
  * counter-checks: a limit that learns by the rows, a part that is not reckoned with where the experts lie now."""
from __future__ import annotations

import math
import os
import random
import re
import statistics

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest

import test_formhp_pfovl_1026 as ovl
import test_formhp_qwen_relief_wavefront_1223 as q9
import test_formhp_qwen_sit_out_part_1223 as q19
from flliper.srt import formhp_worker_forward as fw
from flliper.srt.layers.formhp_tolerance import tol_pair
from flliper.srt.layers.moe import formhp_pf_relief as pr
from flliper.srt.layers.moe import formhp_relief_price as P
from flliper.test.ci.ci_register import register_cpu_ci
from test_formhp_qwen_sit_out_part_1223 import FAST, SLOW, T_FAST, T_SLOW, E, L, rigs  # noqa: F401  (rigs: the fixture)

register_cpu_ci(est_time=60, suite="stage-a-test-cpu")

START = 4097


# ---- what a pass counts as --------------------------------------------------------------------------------------------------------------------------------------------------------------
def test_a_pass_counts_as_the_rows_that_load_the_slow_card_as_much():
    assert [P.loaded(3000, s, START) for s in (None, 0.0264, 0.0132, 0.072, 0.215, 0.0)] == [3000, 3000, 1500, 8181, 24431, 1]
    assert [P.loaded(r, 0.01, START) for r in (4096, 4097, 9000)] == [1551, 4097, 9000], "from the start value on the width alone is enough"
    assert P.loaded(5000, 0.215, START) == 40719, "... and what is more counts, too"


@pytest.mark.parametrize("limit", [1500, 4097, 6000])
@pytest.mark.parametrize("share", [0.012, 0.03, 0.0361, 0.072, 0.215])
def test_the_log_names_the_rows_from_which_on_such_a_pass_reaches_the_limit(limit, share):
    n = P.rows_at(limit, share, START)
    assert P.loaded(n, share, START) >= limit and P.loaded(n - 1, share, START) < limit, n
    assert P.rows_at(limit, None, START) == limit and P.rows_at(limit, 0.0, START) == limit


# ---- the part ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def _counts(layers=3, experts=8, rows=600):
    c = np.zeros((layers, experts), np.int64)
    c[:, 0], c[:, 1], c[:, 2] = 7 * rows, 2 * rows, rows                              # ten lookups a row
    return c


def test_the_part_follows_the_experts_not_only_the_passes():
    s, tiers = P.SlowShare(), np.full((3, 8), 1)
    assert s.of(tiers, [5]) is None
    tiers[:, 2] = 5
    assert s.note(7, _counts()) and s.of(tiers, [5]) == pytest.approx(0.1)
    tiers[0, 1] = 5                                                                   # an expert that came back onto the slow card since that pass
    assert s.of(tiers, [5]) == pytest.approx(0.1 + 0.2 / 3)
    tiers[:, 0] = 4
    assert s.of(tiers, [5, 4]) == pytest.approx(0.8 + 0.2 / 3)                        # (more than one card goes home)
    assert s.of(np.full((3, 9), 5), [5]) is None, "another table's shape"


def test_the_mean_of_the_last_two_passes_and_a_short_one_says_nothing():
    s, tiers = P.SlowShare(), np.full((3, 8), 1)
    tiers[:, 2] = 5
    other = _counts()
    other[:, [0, 2]] = other[:, [2, 0]]                                               # a text whose experts lie on the slow card: 70 %
    s.note(1, other), s.note(2, _counts())
    assert s.of(tiers, [5]) == pytest.approx(0.4) and s.of(tiers, [5], 1) == pytest.approx(0.7) and s.of(tiers, [5], 2) == pytest.approx(0.1) and s.of(tiers, [5], 3) is None
    assert not s.note(3, _counts(rows=255)) and s.note(4, _counts(rows=256)) and s.of(tiers, [5]) == pytest.approx(0.1), "the first of the three is forgotten"
    assert not s.note(5, np.zeros((3, 8))) and not s.note(5, np.ones(8) * 1e6) and len(s.passes) == P.LAST == 2


# ---- the limit --------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def _took(way, rows, share, row_ms=P.ROW_MS, loads=65.5):
    """The device's lines: 297 + 47 a thousand rows, what the slow card computes in proportion to rows and part, 65 ms for loading its experts instead."""
    return 297 + 0.047 * rows + (loads if way == P.SLOWEST else row_ms * rows * share / P.AT_SHARE)


def _run(seed, n=300, by="load", start=START, **costs):
    """-> (what the passes took above the least they could, ms a pass; the limit at the end)."""
    rnd, lim, was, over, drift = random.Random(seed), P.SitLimit(start, P.EVERYONE, P.SLOWEST), None, 0.0, 0.0
    share = 0.03
    for i in range(n):
        if rnd.random() < 0.08:
            share = math.exp(rnd.uniform(math.log(0.01), math.log(0.22)))             # another text, or the experts lie elsewhere
        rows, now = rnd.randint(2049, 4096), share * math.exp(rnd.gauss(0, 0.1))
        way, _once = lim.way(P.loaded(rows, was, start) if by != "rows" else rows)
        drift = 0.9 * drift + rnd.gauss(0, 0.01)
        ms = _took(way, rows, now, **costs) * math.exp(drift + rnd.gauss(0, 0.02)) * (rnd.uniform(1.1, 1.6) if rnd.random() < 0.05 else 1.0)
        lim.note(way, rows, 0, ms, 0, *((P.loaded(rows, now, start),) if by == "load" else ()))
        over += _took(way, rows, now, **costs) - min(_took(w, rows, now, **costs) for w in (P.EVERYONE, P.SLOWEST))
        was = now
    return over / n, lim.rows


def test_where_the_start_value_is_right_it_stands_and_costs_little():
    got = [_run(s) for s in range(20)]
    rows = [_run(s, by="rows") for s in range(20)]
    assert statistics.mean(g[0] for g in got) < 15 and all(2900 < g[1] < 5800 for g in got), got
    assert statistics.mean(g[0] for g in rows) > 4 * statistics.mean(g[0] for g in got), "by the rows alone, as it was"


@pytest.mark.parametrize("costs, right", [(dict(row_ms=2 * P.ROW_MS), 2047), (dict(loads=16.0), 1000), (dict(loads=200.0), 12500)], ids=["a link half as fast", "loading is cheap", "loading is dear"])
def test_where_it_is_wrong_the_passes_of_the_run_move_it(costs, right):
    got, stood = [_run(s, **costs) for s in range(20)], statistics.mean(_run(s, by="nobody learns", **costs)[0] for s in range(20))
    end = statistics.median(g[1] for g in got)
    assert (end < 0.8 * START and end > right / 1.5) if right < START else (end > 1.3 * START and end < 1.5 * right), (end, got)
    assert stood >= 0


def test_a_comparison_says_at_which_load_both_ways_would_have_taken_the_same_time():
    lim = P.SitLimit(START, P.EVERYONE, P.SLOWEST)
    for i, share in enumerate((0.215, 0.215, 0.072, 0.072, 0.02, 0.02)):
        for way in (P.EVERYONE, P.SLOWEST):
            lim.note(way, 3000, 0, _took(way, 3000, share), 0, P.loaded(3000, share, START))
    places = [2.0 ** x for x in lim.places()]
    assert places and all(abs(x / (65.5 / P.ROW_MS) - 1) < 0.02 for x in places), places          # whatever the load it was seen at


# ---- the pass itself --------------------------------------------------------------------------------------------------------------------------------------------------------------------
T, CUTS = 40, [16]


class _Heat:
    """The exchange's observer as the host has it: the round end hands it every layer's routed counts."""

    num_experts = E

    def __init__(self):
        self.seen = []

    def counts(self, layer, counts):
        self.prefill_counts(layer, counts)

    def prefill_counts(self, layer, counts):
        self.seen.append((int(layer), np.array(counts)))


def _rig(rigs, monkeypatch, at_share=None):
    monkeypatch.setenv(pr.ENV_FROM_ROWS, "48")
    monkeypatch.setattr(P, "LEAST", 1)
    if at_share is not None:
        monkeypatch.setattr(P, "AT_SHARE", at_share)
    r = rigs(slots=8)
    r.host.observe = _Heat()
    return r


def _go(r, toy, x, want, wave=False):
    r.host.observe.seen.clear()
    ok, why, _w = tol_pair(want, q9._wave(r, toy, x, CUTS) if wave else ovl.sequential(r, toy, x, [0])[0])
    assert ok and not r.errors, (why, r.errors)
    return r.rl.promised(r.rl._promise[0]), r.lines[-1]


def _true(r, tier=T_SLOW):
    """The slow card's part of the pass that just ran, from the observer's counts and the tier map -- not from the relief."""
    tiers, n = r.tmap.host_tables()[0].numpy(), 0
    for layer, c in r.host.observe.seen:
        n += int(c[tiers[layer] == tier].sum())
    return n / sum(int(c.sum()) for _l, c in r.host.observe.seen)


@pytest.mark.parametrize("wave", [False, True], ids=["one part", "overlapped"])
def test_a_narrow_pass_goes_without_the_slow_card_where_it_would_have_much_to_compute(rigs, monkeypatch, wave):   # noqa: F811
    toy, x, want = q19._reference(rigs, T)
    monkeypatch.setenv(pr.ENV_ALL_ROWS, "60")                                         # (all of them from 60 rows on: that limit goes by the rows, whatever the slow card gets)
    r = _rig(rigs, monkeypatch, at_share=0.05)
    got, line = _go(r, toy, x, want, wave)
    share = _true(r)
    assert got == () and " sit_why=narrow sit_limit=48/60 " in line and "sit_share" not in line, "nothing is known yet: by its rows"
    assert len(r.host.observe.seen) == L and 0.075 < share < 0.4, share
    got, line = _go(r, toy, x, want, wave)
    m = re.search(r" sit_out=(\S+) sit_why=(\S+) sit_share=([\d.]+)%/([\d.]+)% sit_limit=(\d+)/60 sit_ms=", line)
    assert got == (SLOW,) and m and m[1] == str(SLOW) and m[2] == "loaded" and float(m[3]) == float(m[4]) == pytest.approx(100 * share, abs=0.06), line
    assert int(m[5]) == math.ceil(48 * 0.05 / share) <= T and r.looked[SLOW] and r.rl.sit_not["loaded(part)"] == 1
    lim = r.rl.limits[wave][0]
    assert [(p[1], p[2], p[5]) for p in lim.seen] == [(P.SLOWEST, T, P.loaded(T, share, 48))] and lim.by_load, "the limits begin anew when the first counts are there"
    before = len(r.looked[SLOW])
    _go(r, toy, x, want, wave)
    assert len(r.looked[SLOW]) == before, "it was not asked at all"


def test_where_it_has_little_to_compute_it_stays(rigs, monkeypatch):   # noqa: F811
    toy, x, want = q19._reference(rigs, T)
    r = _rig(rigs, monkeypatch, at_share=0.9)
    _go(r, toy, x, want)
    monkeypatch.setenv(pr.ENV_FROM_ROWS, "41")                                        # (by its rows it is near the limit, by its load far below: no pass runs the other way for a comparison)
    for _ in range(12):
        got, line = _go(r, toy, x, want)
        assert got == () and " sit_why=narrow sit_share=" in line and " sit_limit=41 " in line, line
    assert r.rl.sit_not["narrow"] == 13


def test_what_came_onto_the_slow_card_since_the_last_pass_counts_at_once(rigs, monkeypatch):   # noqa: F811
    """Nothing is read but the map: the experts of the fast card are said to lie on the slow one, and back."""
    toy, x, want = q19._reference(rigs, T)
    r = _rig(rigs, monkeypatch, at_share=0.05)
    _go(r, toy, x, want)
    one, both = _true(r), _true(r) + _true(r, T_FAST)
    assert r.rl._slow_share() == pytest.approx(one) and both > 1.5 * one
    real = r.tmap.host_tables()
    moved = real[0].clone()
    moved[moved == T_FAST] = T_SLOW
    monkeypatch.setattr(r.rl.tm, "host_tables", lambda: (moved, *real[1:]))
    assert r.rl._slow_share() == pytest.approx(both)


def test_the_switch_and_the_start_values_alone(rigs, monkeypatch):   # noqa: F811
    toy, x, want = q19._reference(rigs, T)
    r = _rig(rigs, monkeypatch, at_share=0.05)
    _go(r, toy, x, want)
    assert _go(r, toy, x, want)[0] == (FAST, SLOW), "no upper limit here: all of them"
    monkeypatch.setenv(pr.ENV_PRICE, "0")
    got, line = _go(r, toy, x, want)
    assert got == (FAST, SLOW) and " sit_why=wide sit_share=" in line
    monkeypatch.setenv(pr.ENV_BY_SHARE, "0")
    for price in ("0", "1"):
        monkeypatch.setenv(pr.ENV_PRICE, price)
        got, line = _go(r, toy, x, want)
        assert got == () and " sit_why=narrow sit_limit=48 " in line, "by the rows alone, as before"
    assert not r.rl.limits[False][0].by_load and [p[5] for p in r.rl.limits[False][0].seen] == [T, T]
    monkeypatch.setenv(pr.ENV_BY_SHARE, "1")
    assert _go(r, toy, x, want)[0] == (FAST, SLOW)


@pytest.mark.parametrize("why", ["no lower limit", "no observer", "one link"])
def test_where_there_is_nothing_to_choose_or_to_reckon_from(rigs, monkeypatch, why):   # noqa: F811
    toy, x, want = q19._reference(rigs, T)
    r = _rig(rigs, monkeypatch, at_share=0.05)
    if why == "no lower limit":
        monkeypatch.setenv(pr.ENV_FROM_ROWS, "0")
        monkeypatch.setenv(pr.ENV_ALL_ROWS, "30")
    elif why == "one link":
        r.rl.link_of = {FAST: 3.3, SLOW: 3.3}
    else:
        keep = r.host.observe
        r.host.observe = None
    for _ in range(3):
        if why == "no observer":
            ok, bad, _w = tol_pair(want, ovl.sequential(r, toy, x, [0])[0])
            assert ok, bad
            assert not r.rl.shares.passes and keep.seen == []
        else:
            _go(r, toy, x, want)
        assert "sit_share" not in r.lines[-1], r.lines[-1]
    assert r.rl.promised(r.rl._promise[0]) == ((FAST, SLOW) if why == "no lower limit" else ())


def test_a_round_that_does_not_know_all_its_layers_counts_for_nothing(rigs, monkeypatch):   # noqa: F811
    r = _rig(rigs, monkeypatch)
    c = [np.full(E, 5000)] * L
    r.rl.note_counts(3, list(range(L - 1)), c[1:])
    r.rl.note_counts(3, [0] * L, c)
    assert not r.rl.shares.passes
    r.rl.note_counts(4, list(reversed(range(L))), [np.full(E, 5000 + i) for i in range(L)])
    assert [int(v) for v in r.rl.shares.passes[0][1][:, 0]] == [5000 + L - 1 - i for i in range(L)], "every layer in its own row"


def test_the_defaults(monkeypatch):
    from flliper.srt import formhp_model_switches as MS
    from flliper.srt import formhp_pf2b_switches as sw
    from flliper.srt.environ import envs

    monkeypatch.delenv(pr.ENV_BY_SHARE, raising=False)
    assert pr.by_share_on() and envs.FLLIPER_FORMHP_PF_RELIEF_BY_SHARE.get() and pr.ENV_BY_SHARE in sw.NAMES and not pr.by_share_on({pr.ENV_BY_SHARE: "0"})
    assert [bool(pr.from_rows(MS.DEFAULTS[m])) for m in (MS.QWEN, MS.ML5, MS.ML5_EXL3)] == [True, False, False], "the only model with a lower limit is the only one it changes"
    assert fw.FormhpHostRuntime._flush_prefill_round
