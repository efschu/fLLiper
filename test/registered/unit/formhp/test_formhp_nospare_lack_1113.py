# SPDX-License-Identifier: Apache-2.0
"""formhp-nospare-1113 (CPU only, INSTRUMENT): the no_spare refusals name the tier whose layer had no spare home.

BS2 ``boot_weg2_dkrnfnvfp4bbar1sw311130802_97598b310f_1113_080255.D.log`` 08:07-08:39: ``tier_inv`` ref{no_spare:16643,...} per boundary, and no line said WHICH card of the exchange lacked the
spare (``admit``: ``in_n + n > spare_n`` per (layer, destination tier); ``book_refusal`` books the two SOURCE tiers only). ``admit.why_t`` carries the first lacking destination tier, the take loop
books it beside the refusal (``TierInv.lack``, merged from the hand-over view at the take), FORMHP-SWAP-SUMMARY gets `` no_spare_lack={t<k>:n,..}`` and the tier-inversions window line
``no_spare_lack={..}``. Nothing is changed in what is refused, booked in ``refused``, shadowed or counted as cold.
"""

from __future__ import annotations

import logging
import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(__file__))

import pytest  # noqa: E402

import test_formhp_tier_inv_1110 as TI  # noqa: E402,F401  (fixtures _fe and helpers)
from test_formhp_tier_inv_1110 import (  # noqa: E402,F401
    B, HEAT, T4, T5, TC4, TIERS, _driver, _fe, _line, _stub_admit, _world, sc, ti)
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=20, suite="base-a-test-cpu")


def test_the_book_counts_lack_beside_refused_and_prints_it():
    bk = ti.TierInv()
    bk.merge_refused({(T4, 0, "no_spare"): 5})
    bk.merge_lack({T4: 3, 1: 2})
    bk.merge_lack({T4: 1})
    assert bk.lack == {T4: 4, 1: 2} and bk.refused == {(T4, 0, "no_spare"): 5}   # refused untouched
    assert bk.lack_text() == "{t1:2,t4:4}" and ti.TierInv().lack_text() == "{}"


def test_the_real_admission_books_the_lacking_tier_one_to_one_with_its_no_spare_counter():
    name = "full_v100_hot"
    ex = _world(name)
    d = _driver(name, ex)
    d._caps = {k: 0 for k in d._caps}   # no free local slot of a V100 tier in any layer
    sc.CascadeSwapDriver._plan_compute(d, False)
    bk = ti.book_of(ex)
    assert d.skips.get("no_spare", 0) > 0
    assert sum(bk.lack.values()) == d.skips["no_spare"]            # every no_spare refusal names exactly one lacking tier
    assert bk.lack and set(bk.lack) <= {T4, T5}                    # the V100 tiers had no home in this world
    assert sum(n for (_a, _b, why), n in bk.refused.items() if why == "no_spare") == d.skips["no_spare"]   # refused unchanged


def test_under_a_handover_view_the_lack_waits_in_the_view_until_the_take_merges_it():
    ex = _world("full_v100_hot")
    admit = _stub_admit(lambda pf, df: T4 in (pf, df), lambda pf, df: "no_spare")
    admit.why_t = [T4]
    view = ex.plan_prologue(urgent=False, peers_only=False, unbounded=False)
    sc._PLAN_TL.view = view
    try:
        ex.plan_programs(admit)
    finally:
        sc._PLAN_TL.view = None
    bk = ti.book_of(ex)
    assert view["tinv_lack"] and not bk.lack
    assert sum(view["tinv_lack"].values()) == sum(view["tinv_ref"].values())
    ex.plan_merge(view)
    assert bk.lack == view["tinv_lack"]


def test_only_a_no_spare_refusal_books_a_lack_and_an_admission_without_the_box_books_none():
    ex = _world("full_v100_hot")
    admit = _stub_admit(lambda pf, df: T4 in (pf, df), lambda pf, df: "lane")
    admit.why_t = [T4]
    ex.plan_programs(admit)
    assert ti.book_of(ex).refused and not ti.book_of(ex).lack      # a lane refusal never counts as a lack
    ex2 = _world("full_v100_hot")
    admit2 = _stub_admit(lambda pf, df: T4 in (pf, df), lambda pf, df: "no_spare")   # no why_t box (a stub of an older contract)
    ex2.plan_programs(admit2)
    assert ti.book_of(ex2).refused and not ti.book_of(ex2).lack


def test_the_window_line_and_the_summary_carry_it(_fe, caplog):
    fe, t = _fe
    ti.register_fe(fe)
    ex = type("Ex", (), {})()
    bk = ti.book_of(ex)
    bk.merge_refused({(T4, 0, "no_spare"): 5})
    bk.merge_lack({T4: 3, 1: 2})
    ti.count_plan(ex, HEAT, TIERS, TC4, None)
    ti.window_effect(ex, 60.0)
    ln = _line(fe, t)
    assert "no_spare_lack={t1:2,t4:3}" in ln and "refused[5090|3080]={no_spare:5}" in ln, ln
    bk.merge_lack({T4: 4})
    ti.count_plan(ex, HEAT, TIERS, TC4, None)
    ti.window_effect(ex, 60.0)
    assert "no_spare_lack={t4:4}" in _line(fe, t)                   # the window, not the boot
    from test_formhp_swaprounds_1108 import _driver as bare_driver

    caplog.set_level(logging.INFO, logger=sc.logger.name)
    d = bare_driver()
    b2 = ti.book_of(d.executor)
    b2.merge_lack({T4: 7})
    b2.now = {b: (1, 0) for b in B}
    d.tick()
    last = [r.getMessage() for r in caplog.records if "FORMHP-SWAP-SUMMARY" in r.getMessage()][-1]
    assert " no_spare_lack={t4:7}" in last, last


def test_source_pins():
    import inspect

    src = inspect.getsource(sc)
    assert "_why_t[0] = int(key[1])" in src and "admit.why_t = _why_t" in src
    assert "book_lack(_tinv_lack_sink" in src and "merge_lack(tl)" in src and "no_spare_lack=" in src
    assert "def lack_text" in inspect.getsource(ti) and "no_spare_lack=" in inspect.getsource(ti)
