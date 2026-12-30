# SPDX-License-Identifier: Apache-2.0
"""formhp-shadow-1110 S2 (swap T1): every refused ``no_spare`` pair of the take loop is PREBOOKED once in the
``PendingBook`` of the executor's ``ShadowState`` instead of being counted afresh in every plan -- beside the existing counters, which stay EXACTLY as
they are (``gated["mailbox"]``, ``skips["no_spare"]``, the tier-inv refused book, the cold-ts sets): nothing is skipped, nothing plans differently.
Booking happens at the same refusal site as the tier-inv / cold-ts bookings (the take loop's ``tinv_ref``, plan thread), the FORMHP-SWAP-SHADOW window
line speaks next to the tier-inv FEATURE-EFFECT at the summary. CPU only.

Pinned: on a world with no_spare refusals, new_total + repeat_total == the tier-inv book's no_spare refusals, distinct == new_total <= refusals and
``mailbox == refused_total`` unchanged; the SAME plan again on the SAME executor keeps new_total, raises repeat_total, keeps distinct (dedupe) while the
old counters keep growing; ``FLLIPER_FORMHP_SHADOW=0`` books nothing and leaves the old counters identical; ``drain_new`` hands every distinct pair exactly
once; the FORMHP-SWAP-SHADOW line with pending/new/repeat and the per-window deltas (+0 / +n), silent under the switch; a raising ``PendingBook.add`` does
not disturb the plan; the three call sites in ``formhp_swap_cascade`` stay in the source (a revert turns red).
"""

from __future__ import annotations

import logging
import os

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np

from flliper.srt.layers.moe import formhp_swap_cascade as sc
from flliper.srt.layers.moe import formhp_shadow as sh
from flliper.srt.layers.moe import formhp_tier_inv as ti

from test_formhp_v100_bpfix_1106 import _driver, _world  # noqa: E402  (the harness of the bpfix worlds, as in test_formhp_cold_ts_1110.py)


def _ns_count(ex) -> int:
    """The tier-inv book's refusals with why == "no_spare" (the counter the shadow booking must match)."""
    return sum(int(n) for (_pf, _df, why), n in list(ti.book_of(ex).refused.items()) if why == "no_spare")


def _plan_ns():
    """One plan on a world WITH no_spare refusals: the flip world first (its three spares per layer overrun -> 26 no_spare refusals; the probe of
    11.11. read them off), the plain worlds after it; if none refuses, the executor's ``_spare_counts`` go to zero (the instruction's fallback) so the
    spare admission refuses. Returns ``(res, ex, d)`` like the bpfix harness' ``_plan``."""
    for name in ("small_flip", "full_v100_hot", "small_cpu_tier_big", "small_lanes_ladder_hold",
                 "v2_three_cards", "static_v100", "full_v100_gamma"):
        ex = _world(name)
        d = _driver(name, ex)
        res = sc.CascadeSwapDriver._plan_compute(d, False)
        if _ns_count(ex) > 0:
            return res, ex, d
    ex = _world("full_v100_hot")
    d = _driver("full_v100_hot", ex)
    l_count = int(ex.heat.shape[0])
    ex._spare_counts = lambda tier, cap=None, l=l_count: np.zeros(l, np.int64)
    res = sc.CascadeSwapDriver._plan_compute(d, False)
    return res, ex, d


# -------------------------------------------------------------------------------------------------------- booking at the take loop
def test_every_no_spare_refusal_is_prebooked_and_the_old_counters_stay_exact():
    res, ex, d = _plan_ns()
    bk = ti.book_of(ex)
    st = sh.book_of(ex)
    ns = _ns_count(ex)
    assert ns > 0                                                       # the world really refuses with no_spare
    p = st.pending
    assert p.new_total + p.repeat_total == ns                           # every refusal booked once, repeats only counted up
    assert p.distinct() == p.new_total <= ns                            # dedupe: one entry per distinct pair
    assert ex.gated["mailbox"] == bk.refused_total()                    # the old counters stand exactly as before


def test_the_same_plan_again_only_raises_the_repeat_count_and_the_old_counters_keep_growing():
    _res, ex, d = _plan_ns()
    st = sh.book_of(ex)
    bk = ti.book_of(ex)
    p = st.pending
    ns1, mail1, rep1, new1, dist1 = _ns_count(ex), ex.gated["mailbox"], p.repeat_total, p.new_total, p.distinct()
    assert ns1 > 0                                                      # the world really refuses
    res2 = sc.CascadeSwapDriver._plan_compute(d, False)                 # same world, same executor: the plan again
    assert ex.gated["mailbox"] > mail1                                  # the old mailbox counter grew on the second plan too
    assert ex.gated["mailbox"] == bk.refused_total()                    # the old pair of counters still stands together exactly
    assert p.new_total == new1                                          # no new pairs: the same refusals are the same pairs
    assert p.repeat_total > rep1                                        # the repeats only counted up
    assert p.distinct() == dist1                                        # the book stayed deduped
    assert p.new_total + p.repeat_total == _ns_count(ex)                # cumulative match over BOTH plans
    assert res2 is not None


def test_the_switch_off_books_nothing_and_leaves_the_old_counters_identical(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SHADOW", "0")
    assert sh.enabled() is False
    res, ex, d = _plan_ns()
    bk = ti.book_of(ex)
    st = sh.book_of(ex)
    assert bk.refused_total() > 0 and ex.gated["mailbox"] == bk.refused_total()   # the old counters still count
    assert st.pending.new_total == st.pending.repeat_total == st.pending.dropped == 0
    assert len(st.pending) == 0


def test_drain_new_hands_every_distinct_pair_out_exactly_once():
    res, ex, d = _plan_ns()
    st = sh.book_of(ex)
    p = st.pending
    distinct = p.distinct()
    assert distinct > 0
    out = p.drain_new(10 ** 6)
    assert len(out) == len(set(out)) == distinct                        # each pair exactly once, no duplicates
    assert all(p.contains(l, e, t) for (l, e, t) in out)                # drained pairs stay prebooked
    assert p.drain_new(10 ** 6) == []                                   # the window was empty after the drain


# -------------------------------------------------------------------------------------------------------- the window line
def test_the_window_line_counts_and_deltas_and_stays_silent_under_the_switch(caplog, monkeypatch):
    ex = type("Ex", (), {})()
    caplog.set_level(logging.INFO, logger=sh.logger.name)
    sh.book_pending(ex, 3, 7, 1, "no_spare", now=100.0)                 # pair A: new
    sh.book_pending(ex, 3, 7, 1, "no_spare", now=101.0)                 # pair A again: repeat
    sh.book_pending(ex, 4, 8, 2, "lane", now=101.0)                     # a lane refusal is NOT prebooked
    lines = lambda: [r.getMessage() for r in caplog.records if "FORMHP-SWAP-SHADOW window" in r.getMessage()]  # noqa: E731
    assert sh.book_of(ex).pending.distinct() == 1
    sh.window_line(ex, 60.0)
    ls = lines()
    assert len(ls) == 1
    ln = ls[0]
    assert "FORMHP-SWAP-SHADOW window_s=60 pending=1 new=1(+1) repeat=1(+1) dropped=0(+0) shadows=0 ready=0" in ln
    sh.book_pending(ex, 4, 8, 2, "no_spare", now=130.0)                 # pair B joins, A stays
    sh.window_line(ex, 120.0)
    ls = lines()
    assert len(ls) == 2
    assert "pending=2 new=2(+1) repeat=1(+0) dropped=0(+0)" in ls[1]    # deltas since the last line
    monkeypatch.setenv("FLLIPER_FORMHP_SHADOW", "0")
    sh.window_line(ex, 180.0)
    assert len(lines()) == 2                                            # off: no further line


def test_a_raising_pending_add_does_not_disturb_the_plan(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("pending book broke")

    monkeypatch.setattr(sh.PendingBook, "add", boom)
    ex = type("Ex", (), {})()
    sh.book_pending(ex, 1, 2, 3, "no_spare", now=1.0)                   # must not raise into the caller
    res, ex2, d = _plan_ns()                                            # the plan itself still runs with the broken book
    assert res is not None and ti.book_of(ex2).refused_total() > 0


# -------------------------------------------------------------------------------------------------------- the source pins
def test_the_three_call_sites_stand_in_the_cascade_source():
    with open(sc.__file__, encoding="utf-8") as fh:
        src = fh.read()
    assert src.count("_shadow_on = _shadow.enabled()") == 1             # the switch read once per plan
    assert src.count("_shadow.book_pending(self, l, e, df, _tinv_why[0] if _tinv_why else None)") == 1
    assert src.count("_shadow.window_line(self.executor, dt, self.skips)") == 1   # the window line beside the tier-inv effect (the skips book rides along)
