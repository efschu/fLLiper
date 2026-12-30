# SPDX-License-Identifier: Apache-2.0
"""formhp-shadow-fe-1111 (T1.7): the FEATURE-EFFECT ``swap-shadow`` beside the FORMHP-SWAP-SHADOW line.
``formhp_shadow.register_fe`` registers the hypothesis (main quantity ``flip_moves`` -- every shadow flip is ONE COMMIT record, one RUN pause;
``lower_is_better=False``; physics_src carries the assumption), ``window_effect`` runs on the
SAME summary tick that speaks ``window_line`` (one line beside it in the cascade, inside the same instrument try/except) and counts per-window
DELTAS against ``ShadowState.fe_prev``: fills / fill_moves / flips / flip_moves, shadow_dropped_at_launch, shadow_discard_owed, every
``shadow_refused_<grund>`` as ``refused:<grund>`` and every ``shadow_flip_refused_<grund>`` as ``flip_refused:<grund>``, the pending book's new /
repeat / dropped and the take loop's ``no_spare`` (source named: ``skips['no_spare']`` -- the counter the cascade keeps anyway); observations:
shadows / ready / konto_mib (the Hauptverteiler's accounts summed when the module stands) plus flip_moves as the head metric. The verdict (INFO,
the tier-inv reading style) carries ``treffer_pct`` = flip_moves / (flip_moves + no_spare refusals of the window); an empty denominator answers
"treffer n/a", never a division. Shadow switch off -> completely silent. CPU only.
"""

from __future__ import annotations

import os
import types

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt.layers.moe import formhp_shadow as sh  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as sc  # noqa: E402


@pytest.fixture
def _fe(monkeypatch):
    from flliper.srt import feature_effect as fe

    monkeypatch.setenv("FLLIPER_FEATURE_EFFECT", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_SHADOW", "1")
    t = {"now": 1000.0}
    monkeypatch.setattr(fe, "_clock", lambda: t["now"])
    fe.reset_for_tests()
    fe.tick()
    yield fe, t
    fe.reset_for_tests()


def _line(fe, t):
    t["now"] += fe.window_s() + 1.0
    lines = [ln for ln in fe.tick() if f"name={sh.FE_NAME} " in ln]
    assert len(lines) == 1, lines
    return lines[0]


# --------------------------------------------------------------------------------- registration + per-window deltas
def test_the_window_counts_deltas_against_the_prev_snapshot_and_the_hit_rate_shows(_fe):
    fe, t = _fe
    ex = types.SimpleNamespace()
    st = sh.book_of(ex)
    st.fills_done, st.fill_moves = 1, 3
    st.flips_done, st.flip_moves = 2, 4
    st.pending.add(3, 7, 1)
    st.pending.add(3, 7, 1)                                          # one new pair, one repeat
    skips = {"shadow_refused_busy": 2, "shadow_flip_refused_not_ready": 1, "shadow_dropped_at_launch": 3,
             "shadow_discard_owed": 1, "no_spare": 6}
    sh.window_effect(ex, 60.0, skips)
    ln = _line(fe, t)
    assert "metric=flip_moves" in ln and "verdict=INFO" in ln, ln     # registered head: flips beat copying
    assert "fills=1" in ln and "fill_moves=3" in ln and "flips=2" in ln and "flip_moves=4" in ln, ln
    assert "dropped_at_launch=3" in ln and "discard_owed=1" in ln, ln
    assert "treffer_pct=40%" in ln, ln                                # 4 / (4 + 6) -- the shadow answered 4 of 10 refusals
    # second window: DELTAS, not the new totals (fe_prev) -- and a no_spare-less window hits 100 %
    st.fills_done, st.fill_moves = 3, 5
    st.flips_done, st.flip_moves = 3, 6
    skips = {"shadow_refused_busy": 5, "shadow_flip_refused_not_ready": 1, "shadow_dropped_at_launch": 4,
             "shadow_discard_owed": 1, "no_spare": 6}
    sh.window_effect(ex, 60.0, skips)
    ln2 = _line(fe, t)
    assert "fills=2" in ln2 and "flip_moves=2" in ln2 and ln2 != ln, ln2      # counted what the FIRST window did not already show
    assert "treffer_pct=100%" in ln2, ln2                                     # one flip, no fresh no_spare refusal in THIS window


# --------------------------------------------------------------------------------- the verdict's denominator rule
def test_the_verdict_reads_both_sides_of_the_denominator_without_dividing_by_zero():
    lvl, why, extra = sh._verdict(types.SimpleNamespace(counters={"flip_moves": 4, "no_spare": 6}, samples={}), 60.0)
    assert lvl == "INFO" and "treffer_pct=40%" in extra and "skips['no_spare']" not in extra and "flip_moves" in why
    _lvl2, _why2, extra2 = sh._verdict(types.SimpleNamespace(counters={}, samples={}), 60.0)
    assert "treffer n/a" in extra2                                      # denominator 0: named, never a ZeroDivisionError


# --------------------------------------------------------------------------------- silence under the switch
def test_the_off_switch_leaves_the_feature_untouched(_fe, monkeypatch):
    fe, t = _fe
    ex = types.SimpleNamespace()
    st = sh.book_of(ex)
    st.fills_done, st.flip_moves = 1, 1
    sh.window_effect(ex, 60.0, {"shadow_refused_busy": 1})
    _line(fe, t)                                                        # window one closes with the first counts
    feat = fe._FEATURES.get(sh.FE_NAME)
    assert feat is not None
    c0 = dict(feat.counters)
    monkeypatch.setenv("FLLIPER_FORMHP_SHADOW", "0")
    st.fills_done, st.flip_moves = 9, 9                                 # more events would come ...
    sh.window_effect(ex, 60.0, {"shadow_refused_busy": 4})              # ... the instrument stays silent under the switch
    assert dict(feat.counters) == c0


# --------------------------------------------------------------------------------- the source pins
def test_the_effect_rides_the_same_summary_tick_as_the_line():
    cas = open(sc.__file__, encoding="utf-8").read()
    assert cas.count("_shadow.window_line(self.executor, dt, self.skips)") == 1
    assert cas.count("_shadow.window_effect(self.executor, dt, self.skips)") == 1     # one line beside the line, same instrument
    src = open(sh.__file__, encoding="utf-8").read()
    assert src.count('FE_NAME = "swap-shadow"') == 1
    assert src.count("def register_fe(fe: Any) -> None:") == 1
    assert src.count("def window_effect(ex: Any, dt: float, skipped: Optional[Mapping[str, int]] = None) -> None:") == 1
