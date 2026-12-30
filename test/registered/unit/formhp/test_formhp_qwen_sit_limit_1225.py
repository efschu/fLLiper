# SPDX-License-Identifier: Apache-2.0
"""qwen-1225 (FORMHP-RELIEF-PRICE): how wide a prompt's pass must be for ALL relieved cards to sit it out; in a narrower one the card with the fast link computes its own experts, in a still narrower one the
card behind the slow link does, too.

Overlapped passes of thirteen starts, 24 and 25 December 2026: at 5 900 rows both V100s sitting out took 918 ms where the slow one alone took 781, at 15 700 rows 7 % less than it. Here the limit itself, on
passes drawn from these lines with their noise, and the pass that runs by it: the real runtime, exchange, relief and peers (the rig of the slow card that sits out alone)."""
from __future__ import annotations

import math
import os
import random
import statistics
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest

import test_formhp_pfovl_1026 as ovl
import test_formhp_qwen_relief_wavefront_1223 as q9
import test_formhp_qwen_sit_out_part_1223 as q19
from flliper.srt.layers.formhp_tolerance import tol_pair
from flliper.srt.layers.moe import formhp_pf_relief as pr
from flliper.srt.layers.moe import formhp_relief_price as P
from flliper.test.ci.ci_register import register_cpu_ci
from test_formhp_qwen_sit_out_part_1223 import FAST, SLOW, L, rigs  # noqa: F401  (rigs: the fixture)

register_cpu_ci(est_time=90, suite="stage-a-test-cpu")


# ---- the limit ----------------------------------------------------------------------------------------------------------------------------------------------------------------------
def _took(way, rows, depth=0, same_at=12000):
    """The device's lines, ms: 323 + 82.5 a thousand rows with the slowest alone out, a floor above it and 57 a thousand with all of them out; 10 % for 100 000 tokens in front."""
    slow = 323 + 0.0825 * rows
    return (slow if way == P.SLOWEST else 323 + 0.0255 * same_at + 0.057 * rows) * (1 + 1e-6 * depth)


def _passes(rnd, n):
    """Prompts of 18 000 to 220 000 tokens in wide pieces with whatever is left as the last one, and follow-up questions."""
    out = []
    while len(out) < n:
        if rnd.random() < 0.35:
            d, rest, w = rnd.choice([0, 0, rnd.randint(0, 100000)]), rnd.randint(18000, 220000), rnd.randint(14000, 16384)
            while rest > 4096:
                r = min(rest, w)
                out.append((r, d))
                d, rest = d + r, rest - r
        else:
            r = int(math.exp(rnd.uniform(math.log(2000), math.log(14000))))
            if r > 4096:
                out.append((r, rnd.randint(8000, 200000)))
    return out[:n]


def _run(seed, same_at, n=400, follow=True):
    """-> (what the passes took above the least they could, %; the limit at the end; how often it moved; comparison passes)."""
    rnd, lim, drift, step = random.Random(seed), P.SitLimit(12000), 0.0, 0.0
    spent = least = 0.0
    once = 0
    for i, (r, d) in enumerate(_passes(rnd, n)):
        if i % 90 == 45:
            step = rnd.gauss(0, 0.07)                                                # the experts lie elsewhere from here on
        way, o = lim.way(r) if follow else (P.ALL if r >= 12000 else P.SLOWEST, False)
        once += o
        drift = 0.9 * drift + rnd.gauss(0, 0.0175)
        slow = 0.25 * math.exp(-i / 12) + step + drift + rnd.gauss(0, 0.06)          # the first passes of a start are slow, others vary by some per cent, one in twelve is held up
        lim.note(way, r, d, _took(way, r, d, same_at) * math.exp(slow) * (rnd.uniform(1.1, 1.6) if rnd.random() < 0.08 else 1.0), 0)
        spent, least = spent + _took(way, r, d, same_at), least + min(_took(w, r, d, same_at) for w in (P.SLOWEST, P.ALL))
    return 100 * (spent / least - 1), lim.rows, lim.moves, once


def test_where_the_start_value_is_right_the_limit_costs_next_to_nothing_and_stands_still():
    got = [_run(s, 12000) for s in range(20)]
    assert statistics.mean(g[0] for g in got) < 0.3 and statistics.mean(g[2] for g in got) < 3, got
    assert all(7500 < g[1] < 19000 for g in got) and sum(9500 < g[1] < 15500 for g in got) >= 15 and max(g[3] for g in got) <= 25, got


@pytest.mark.parametrize("same_at, back", [(24000, 0.6), (3000, 0.25)])
def test_where_it_is_wrong_the_passes_of_the_run_move_it(same_at, back):
    """The cards of another machine: loading so slow that all of them sitting out never pays, or so fast that it always does."""
    got, stood = [_run(s, same_at) for s in range(20)], statistics.mean(_run(s, same_at, follow=False)[0] for s in range(20))
    assert statistics.mean(g[0] for g in got) < (1 - back) * stood, (statistics.mean(g[0] for g in got), stood)
    assert statistics.median(g[1] for g in got) > 15000 if same_at > 12000 else statistics.median(g[1] for g in got) < 10000, got


def _noted(passes, start=12000):
    lim = P.SitLimit(start)
    for way, rows, depth, ms, cold in passes:
        lim.note(way, rows, depth, ms, cold)
    return lim


def test_three_comparisons_and_the_weight_of_the_start_value():
    alone = [(P.SLOWEST, 14000, 0, 1400.0, 0)] * 4
    for n, moved in ((1, False), (2, False), (3, True)):
        lim = _noted(alone + [(P.ALL, 14000, 0, 1800.0, 0)] * n)
        assert (lim.rows > 12000, lim.moves) == (moved, int(moved)) and len(lim.places()) == n, (n, lim.rows)
    assert lim.rows == 18200, "not beyond 1.3 times the widest pass seen, or nothing would be compared any more"
    assert lim.way(18199)[0] == P.SLOWEST and lim.way(18200)[0] == P.ALL and 2 ** P.STEP < P.ABOVE < P.REACH
    near = _noted(alone + [(P.ALL, 14000, 0, 1440.0, 0)] * 6)                        # 3 % dearer where the start value says 4 % cheaper: too little to move it
    assert near.places() and near.rows == 12000 and near.moves == 0


def test_one_pass_that_was_held_up_moves_nothing():
    passes = [(w, r, 0, _took(w, r), 0) for r in (9000, 11000, 12500, 13500, 15000, 16000) for w in (P.SLOWEST, P.ALL, P.SLOWEST, P.ALL)]
    assert _noted(passes).rows == 12000
    for i in range(0, len(passes), 5):
        held = list(passes)
        held[i] = held[i][:3] + (3 * held[i][3],) + held[i][4:]
        assert _noted(held).rows == 12000, i


@pytest.mark.parametrize("deeper", [True, False])
def test_the_depth_of_the_prompt_is_no_difference_between_the_ways(monkeypatch, deeper):
    """The last pieces of a long prompt ran one way, the first of the next the other: 18 % for 180 000 tokens."""
    if not deeper:
        monkeypatch.setattr(P, "DEEPER", 0.0)                                        # MUTANT
    p = [(P.SLOWEST, 12000, d, _took(P.SLOWEST, 12000, d), 0) for d in range(160000, 220000, 12000)] + [(P.ALL, 12000, d, _took(P.ALL, 12000, d), 0) for d in range(0, 60000, 12000)]
    assert (_noted(p).rows == 12000) == deeper


def test_passes_far_from_each_other_say_nothing_about_each_other():
    s = [(P.SLOWEST, 12000, 0, 1000.0, 0)] * 4
    assert _noted(s + [(P.ALL, 12000, 0, 2000.0, 0)] * 4).places()
    assert not _noted(s + [(P.ALL, 16400, 0, 2000.0, 0)] * 4).places(), "too much wider"
    assert not _noted(s + [(P.ALL, 12000, 0, 2000.0, 700)] * 4).places(), "the host card loads 700 experts itself"
    assert not _noted(s + [(P.SLOWEST, 6000, 0, 700.0, 0)] * P.BESIDE + [(P.ALL, 12000, 0, 2000.0, 0)] * 4).places(), "too long ago"


def test_the_limit_below_which_nobody_sits_out_is_found_the_same_way():
    """Another two ways, another width: every card computing is 6 % dearer at 3 300 rows, not at 4 097 as the start value has it."""
    lim = P.SitLimit(4097, P.EVERYONE, P.SLOWEST)
    assert lim.way(4096) == (P.EVERYONE, False) and lim.way(4097) == (P.SLOWEST, False)
    once = 0
    for i in range(120):
        rows = 2300 + (i * 397) % 1790
        way, o = lim.way(rows)
        once += o
        lim.note(way, rows, 0, (160 + 0.115 * rows) * (1.0 if way == P.SLOWEST else 1 + 0.17 * math.log2(rows / 2600)), 0)
    assert 2400 < lim.rows < 3500 and lim.moves >= 1 and once <= 12, (lim.rows, once)
    seen = len(lim.seen)
    lim.note(P.ALL, 3000, 0, 400.0, 0)
    assert len(lim.seen) == seen, "all of them sitting out is neither of its two ways"


def test_the_other_way_runs_now_and_then_near_the_limit_only():
    lim, once = P.SitLimit(12000), []
    for i in range(200):
        way, o = lim.way(13000)
        assert way == (P.SLOWEST if o else P.ALL)
        if o:
            once.append(i)
        lim.note(way, 13000, 0, 1300.0 if way == P.ALL else 1290.0, 0)
    assert once[:3] == [8, 16, 24] and all(b - a >= P.EVERY for a, b in zip(once, once[1:])) and 6 <= len(once) <= 11 and lim.moves == 0, once
    assert not any(P.SitLimit(12000).way(r)[1] or _noted([(P.SLOWEST, 5000, 0, 700.0, 0)] * 40).way(r)[1] for r in (4500, 8000, 17000, 30000)), "a width where one way is clearly the better one"


# ---- the pass itself -----------------------------------------------------------------------------------------------------------------------------------------------------------------
T, CUTS = 40, [16]


def _runs(r, toy, x, want, wave=True):
    ok, why, _w = tol_pair(want, q9._wave(r, toy, x, CUTS) if wave else ovl.sequential(r, toy, x, [0])[0])
    assert ok and not r.errors, (why, r.errors)
    return r.rl.promised(r.rl._promise[0]), r.lines[-1]


@pytest.mark.parametrize("rows, sat, word", [("41", (SLOW,), f"sit_out={SLOW} sit_why=middle sit_limit=41 sit_ms=slowest:"), ("40", (FAST, SLOW), f"sit_out={FAST},{SLOW} sit_why=wide sit_limit=40 sit_ms=slowest:?(0),all:"),
                                             ("0", (FAST, SLOW), f"sit_out={FAST},{SLOW} n=")])
def test_a_narrow_pass_keeps_the_card_with_the_fast_link(rigs, monkeypatch, rows, sat, word):   # noqa: F811
    toy, x, want = q19._reference(rigs, T)
    monkeypatch.setenv(pr.ENV_ALL_ROWS, rows)
    r = rigs(slots=8)                                                                # every expert of both cards has a place: the rule of before sends both home
    got, line = _runs(r, toy, x, want)
    assert got == sat and word in line and r.rl._leases == {}, line
    assert (not r.looked[FAST], not r.looked[SLOW]) == (FAST in sat, SLOW in sat)
    assert r.rl.stats["sat_out"] == 1 and dict(r.rl.sit_not) == ({"middle(part)": 1} if len(sat) == 1 else {})
    assert [len(lim.seen) for lim in r.rl.limits[True] + r.rl.limits[False]] == [0, int(rows != "0"), 0, 0], "no lower limit is set here"


@pytest.mark.parametrize("from_, all_, sat, why", [("41", "48", (), "narrow"), ("41", "0", (), "narrow"), ("40", "48", (SLOW,), "middle"), ("40", "40", (FAST, SLOW), "wide"), ("40", "0", (FAST, SLOW), "wide")])
def test_in_a_still_narrower_pass_every_card_computes_what_it_holds(rigs, monkeypatch, from_, all_, sat, why):   # noqa: F811
    toy, x, want = q19._reference(rigs, T)
    monkeypatch.setenv(pr.ENV_FROM_ROWS, from_)
    monkeypatch.setenv(pr.ENV_ALL_ROWS, all_)
    r = rigs(slots=8)
    got, line = _runs(r, toy, x, want)
    assert got == sat and f" sit_why={why} sit_limit={from_}{'' if all_ == '0' else '/' + all_} sit_ms=everyone:" in line, line
    assert (not r.looked[FAST], not r.looked[SLOW]) == (FAST in sat, SLOW in sat)
    n = r.rl.stats
    assert (n["windows"], f" relief={0 if not sat else L}/{0 if not sat else L} relief_not=- " in line) == (0 if not sat else L, True), "not one window of it is relieved"
    assert dict(r.rl.sit_not) == {(): {"narrow": 1}, (SLOW,): {"middle(part)": 1}}.get(sat, {}) and r.rl._leases == {}
    few, many = r.rl.limits[True]
    assert [p[1] for p in few.seen] == {(): [P.EVERYONE], (SLOW,): [P.SLOWEST]}.get(sat, []) and [p[1] for p in many.seen] == ([] if not sat or all_ == "0" else [P.SLOWEST if len(sat) == 1 else P.ALL])


def test_the_limit_follows_the_passes_and_the_switch_holds_it_at_its_start(rigs, monkeypatch):   # noqa: F811
    toy, x, want = q19._reference(rigs, T)
    monkeypatch.setenv(pr.ENV_ALL_ROWS, "48")
    r = rigs(slots=8)
    assert _runs(r, toy, x, want)[0] == (SLOW,)
    lim = r.rl.limits[True][1]
    for way, ms in ((P.SLOWEST, 900.0), (P.ALL, 600.0)) * 4:                         # this machine: all of them out is a third faster at that width
        lim.note(way, T, 0, ms, 2 * L)
    assert lim.rows < T and lim.moves
    lim.seen.clear()                                                                 # (what the passes here take is another matter)
    got, line = _runs(r, toy, x, want)
    assert got == (FAST, SLOW) and f"sit_why=wide sit_limit={lim.rows} " in line
    monkeypatch.setenv(pr.ENV_PRICE, "0")
    got, line = _runs(r, toy, x, want)
    assert got == (SLOW,) and "sit_why=middle sit_limit=48 " in line and lim.rows < T, "the start value stands, what was learnt is kept for when it is turned on again"
    monkeypatch.setenv(pr.ENV_PRICE, "1")
    assert _runs(r, toy, x, want)[0] == (FAST, SLOW)
    monkeypatch.setenv(pr.ENV_ALL_ROWS, "50")
    assert _runs(r, toy, x, want)[0] == (SLOW,) and r.rl.limits[True][1] is not lim, "another start value: from the beginning"


def test_the_lower_limit_follows_the_passes_too(rigs, monkeypatch):   # noqa: F811
    toy, x, want = q19._reference(rigs, T)
    monkeypatch.setenv(pr.ENV_FROM_ROWS, "48")
    r = rigs(slots=8)
    assert _runs(r, toy, x, want)[0] == ()
    lim = r.rl.limits[True][0]
    for way, ms in ((P.EVERYONE, 900.0), (P.SLOWEST, 600.0)) * 4:                    # this machine: the slow link holds such a pass up
        lim.note(way, T, 0, ms, 2 * L)
    lim.seen.clear()
    got, line = _runs(r, toy, x, want)
    assert lim.rows < T and got == (FAST, SLOW) and f"sit_why=wide sit_limit={lim.rows} " in line, "no upper limit here: all"
    monkeypatch.setenv(pr.ENV_PRICE, "0")
    got, line = _runs(r, toy, x, want)
    assert got == () and "sit_why=narrow sit_limit=48 " in line


def test_a_pass_in_one_part_has_a_limit_of_its_own(rigs, monkeypatch):   # noqa: F811
    toy, x, want = q19._reference(rigs, T)
    monkeypatch.setenv(pr.ENV_ALL_ROWS, "48")
    r = rigs(slots=8)
    r.rl.limits[True][1].rows = 10
    assert _runs(r, toy, x, want, wave=False)[0] == (SLOW,) and _runs(r, toy, x, want)[0] == (FAST, SLOW)
    assert [[p[1] for p in r.rl.limits[w][1].seen] for w in (False, True)] == [[P.SLOWEST], [P.ALL]]


def test_the_comparison_runs_the_other_way_and_says_so(rigs, monkeypatch):   # noqa: F811
    toy, x, want = q19._reference(rigs, T)
    monkeypatch.setenv(pr.ENV_ALL_ROWS, "48")
    r = rigs(slots=8)
    monkeypatch.setattr(P.SitLimit, "way", lambda self, rows: (self.above, True))
    got, line = _runs(r, toy, x, want)
    assert got == (FAST, SLOW) and "sit_why=compared sit_limit=48 " in line
    monkeypatch.setenv(pr.ENV_FROM_ROWS, "44")
    got, line = _runs(r, toy, x, want)
    assert got == (SLOW,) and "sit_why=compared sit_limit=44/48 " in line, "one comparison a pass: the lower one was due"
    monkeypatch.setattr(P.SitLimit, "way", lambda self, rows: (self.below, True))
    got, line = _runs(r, toy, x, want)
    assert got == () and "sit_out=- sit_why=compared sit_limit=44/48 " in line
    monkeypatch.setattr(P.SitLimit, "way", lambda self, rows: (self.above, True))
    monkeypatch.delenv(pr.ENV_FROM_ROWS)
    r = rigs(slots=4)                                                                # ... unless they cannot: the slow one alone, for the reason of before
    got, line = _runs(r, toy, x, want)
    assert got == (SLOW,) and "sit_why=no_slot sit_limit=48 " in line and dict(r.rl.sit_not) == {"no_slot(part)": 1}


def test_every_pass_leaves_its_time_its_width_and_its_depth_with_the_way_it_ran(rigs, monkeypatch):   # noqa: F811
    import sys

    toy, x, want = q19._reference(rigs, T)
    monkeypatch.setenv(pr.ENV_ALL_ROWS, "48")
    r = rigs(slots=8)
    now, seen = [100.0], []
    monkeypatch.setattr(pr.time, "perf_counter", lambda: now.__setitem__(0, now[0] + 0.001) or now[0])
    monkeypatch.setattr(P.SitLimit, "note", lambda self, *a: seen.append(a))
    last = types.SimpleNamespace(LAST_ROUND={"tokens": T, "depth": 9000 + T})
    monkeypatch.setitem(sys.modules, "flliper.srt.formhp_pdconc", last)
    _runs(r, toy, x, want)
    monkeypatch.setenv(pr.ENV_ALL_ROWS, "30")
    last.LAST_ROUND = {"tokens": T + 1, "depth": 9000 + T}                           # another pass's: the depth is not known
    _runs(r, toy, x, want)
    monkeypatch.setenv(pr.ENV_MIN_CHUNKS, "9")                                       # a pass too narrow to be relieved whatever the limits say, and one nobody can sit out: no way at all
    _runs(r, toy, x, want)
    monkeypatch.delenv(pr.ENV_MIN_CHUNKS)
    monkeypatch.setenv(pr.ENV, "off")
    _runs(r, toy, x, want)
    monkeypatch.delenv(pr.ENV)
    monkeypatch.setenv(pr.ENV_FROM_ROWS, "41")
    monkeypatch.setenv(pr.ENV_ALL_ROWS, "0")
    _runs(r, toy, x, want)
    assert [(w, rows, d, cold) for w, rows, d, _ms, cold in seen] == [(P.SLOWEST, T, 9000, 2 * L), (P.ALL, T, 0, 2 * L), (P.EVERYONE, T, 0, 2 * L)]
    assert all(0 < s[3] < 1e3 * (now[0] - 100.0) for s in seen)


@pytest.mark.parametrize("links, part", [(None, "1"), ({FAST: 3.3, SLOW: 3.3}, "1"), (q19.LINKS, "0")])
def test_without_a_slowest_link_all_or_nobody_as_before(rigs, monkeypatch, links, part):   # noqa: F811
    toy, x, want = q19._reference(rigs, T)
    monkeypatch.setenv(pr.ENV_ALL_ROWS, "48")
    monkeypatch.setenv(pr.ENV_SIT_OUT_PART, part)                                    # (switched off: nobody shall sit out alone)
    r = rigs(slots=8, links=links)
    got, line = _runs(r, toy, x, want)
    assert got == (FAST, SLOW) and f"sit_out={FAST},{SLOW} n=" in line and not r.rl.limits[True][1].seen
    monkeypatch.setenv(pr.ENV_FROM_ROWS, "41")                                       # the lower limit stands all the same, where it starts
    assert _runs(r, toy, x, want)[0] == () and r.looked[FAST] and r.looked[SLOW] and not r.rl.limits[True][0].seen
    monkeypatch.setenv(pr.ENV_FROM_ROWS, "40")
    assert _runs(r, toy, x, want)[0] == (FAST, SLOW)


def test_where_the_slow_one_alone_is_not_covered_nobody_sits_out(rigs, monkeypatch):   # noqa: F811
    toy, x, want = q19._reference(rigs, T)
    monkeypatch.setenv(pr.ENV_ALL_ROWS, "48")
    r = rigs(slots=1)
    got, line = _runs(r, toy, x, want)
    assert got == () and "sit_out=-:no_slot sit_why=- sit_limit=48 " in line and r.rl.seats == r.rl.asked and not r.rl.limits[True][1].seen


def test_the_defaults(monkeypatch):
    from flliper.srt.environ import envs

    from flliper.srt import formhp_model_switches as MS

    for k in (pr.ENV_ALL_ROWS, pr.ENV_FROM_ROWS, pr.ENV_PRICE):
        monkeypatch.delenv(k, raising=False)
    assert pr.all_rows() == pr.ALL_ROWS_DEFAULT == envs.FLLIPER_FORMHP_PF_RELIEF_ALL_ROWS.get() == 12000 and pr.price_on() and envs.FLLIPER_FORMHP_PF_RELIEF_PRICE.get()
    assert [pr.all_rows({pr.ENV_ALL_ROWS: v}) for v in ("", "x", "-5", "9000")] == [12000, 12000, 0, 9000]
    assert pr.from_rows() == pr.FROM_ROWS_DEFAULT == envs.FLLIPER_FORMHP_PF_RELIEF_FROM_ROWS.get() == 0 and pr.from_rows(MS.DEFAULTS[MS.QWEN]) == 4097 and pr.min_chunks(MS.DEFAULTS[MS.QWEN]) == 2
