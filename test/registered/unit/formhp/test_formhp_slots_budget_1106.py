# SPDX-License-Identifier: Apache-2.0
"""§88 FORMHP-SLOTS (L1: 92 expert slots per layer in the run against a plan of 104; 230ei = faeee3930): the standing budget of the gap.

Pinned here (CPU only, plain pytest, never -n):

  * the pool census names the pools that are NEW since its first sample (id, reserved / allocated / free, age, the creating streams) and the growth of the old
    ones -- the 230ei +1.07 GiB of private-pool free bytes (seven new ~150 MiB pools, allocated flat) shows up as ``pool_growth``;
  * ``formhp_slots_budget``: plan (boot) - slots now (KV-elastic change line) per census sample -> FEATURE-EFFECT ``slots-vs-plan``; the FORMHP-SLOTS line
    carries plan / now / gap in slots and MiB, the measured items and the unlisted rest; the verdict names the largest measured item (a finding label);
    gap <= 0 is OK;
  * mutants: no line / no growth / a missing hook site turns the check red; section 3c: the module reads no device;
  * the old census behaviour (rows, text, OOM census) is unchanged.
"""

from __future__ import annotations

import os
import re

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest

from flliper.srt import formhp_pool_census as PCS
from flliper.srt import formhp_slots_budget as SB
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

MIB = 1 << 20


@pytest.fixture(autouse=True)
def fresh():
    PCS.reset_for_tests()
    SB.reset_for_tests()
    yield
    PCS.reset_for_tests()
    SB.reset_for_tests()


def _seg(pool, total_mib, active_mib, stream=1, dev=0):
    return {"device": dev, "total_size": total_mib * MIB, "active_size": active_mib * MIB, "allocated_size": active_mib * MIB, "stream": stream,
            "segment_pool_id": pool, "blocks": [{"state": "active_allocated", "size": active_mib * MIB}, {"state": "inactive", "size": (total_mib - active_mib) * MIB}]}


BASE = [_seg((0, 0), 4500, 3200), _seg((0, 1), 1552, 1513, stream=7), _seg((0, 3), 1392, 1370, stream=7)]


def _grown():
    return BASE + [_seg((0, 31 + i), 151, 1, stream=100 + i) for i in range(7)]


def test_new_pools_since_the_first_census_are_named_with_their_streams():
    rows0 = PCS.pool_rows(BASE, 0, ())
    assert PCS.growth_since_first(rows0, 10.0) is None            # the first sample is the baseline
    g = PCS.growth_since_first(PCS.pool_rows(_grown(), 0, ()), 100.0)
    assert g["pools"] == 7 and g["reserved_mib"] == pytest.approx(7 * 151) and g["free_mib"] == pytest.approx(7 * 150) and g["alloc_mib"] == pytest.approx(7)
    assert g["grown_existing_mib"] == 0 and all(e["streams"] for e in g["new"])
    txt = PCS.growth_text(g)
    assert "7 NEW private pool(s) reserved 1057 MiB free 1050 MiB" in txt and "graph[0.31]=151/1 free 150" in txt and "st:" in txt
    # an old pool growing is named apart
    more = [dict(s) for s in _grown()]
    more[1]["total_size"] += 100 * MIB
    g2 = PCS.growth_since_first(PCS.pool_rows(more, 0, ()), 200.0)
    assert g2["grown_existing_mib"] == pytest.approx(100.0) and g2["new"][0]["age_s"] == pytest.approx(200.0 - 100.0)   # first seen at 100 s


def test_census_line_carries_the_growth_and_feeds_the_budget(caplog):
    import logging

    SB.set_plan([104, 133, 133], 2320, 1920)
    SB.note_slots(92, 1048576)
    with caplog.at_level(logging.INFO):
        assert PCS.sample(BASE, 0, (), now=1000.0) is not None
        assert PCS.sample(_grown(), 0, (), now=1100.0) is not None
    lines = [m for m in caplog.messages if m.startswith("FORMHP-POOLS ")]
    assert "baseline taken" in lines[0] and "7 NEW private pool(s)" in lines[1]
    assert SB.STATE["growth"]["pools"] == 7 and SB.items_now()["pool_growth"] == pytest.approx(7 * 150)


def test_slots_line_and_the_fe_feature(caplog):
    from flliper.srt import feature_effect as fe

    fe.reset_for_tests()
    SB.set_plan([104, 133, 133], 2320, 1920)
    SB.note_slots(92, 1048576)
    out = []
    growth = {"pools": 7, "reserved_mib": 1057.0, "free_mib": 1050.0, "alloc_mib": 7.0, "grown_existing_mib": 0.0, "new": []}
    SB.sample(growth, 1336.0, emit=out.append)
    assert len(out) == 1 and "plan=104 now=92 gap=+12 slots (1522 MiB)" in out[0] and "pool_growth=1050MiB" in out[0] and "general_over_cache=292MiB" in out[0]
    assert "oom_step_mib=1920" in out[0] and "unlisted=" in out[0]
    SB.sample(growth, 1336.0, emit=out.append)             # within LINE_EVERY_S: no second line, the FE sample still booked
    assert len(out) == 1
    f = fe._FEATURES.get(SB.FE_NAME)
    assert f is not None
    with fe._LOCK:
        fe._merge_locked()
    assert f.samples["metric"] == [12.0, 12.0]
    label, why, extra = SB._verdict(f, 60.0)
    assert label == "SLOTS_GAP" and "largest measured item: pool_growth" in why and "pool_growth_mib=1050" in extra and "plan=104 now=92" in extra
    SB.note_slots(105)
    SB.STATE["last_line_t"] = -1e18
    fe.reset_for_tests()
    SB.sample(growth, 900.0, emit=out.append)
    f = fe._FEATURES[SB.FE_NAME]
    with fe._LOCK:
        fe._merge_locked()
    assert SB._verdict(f, 60.0)[0] == "OK"
    fe.reset_for_tests()


def test_the_widest_layer_is_not_the_mean():
    """The Qwen, 24.12.2026: 131 rows in the widest layer read as 20 above the plan; 5 229 experts on 48 layers are 2.9 below it."""
    out = []
    SB.set_plan([111, 138, 138], 400, 0)
    SB.note_slots(134, 262144, 5367, 48)                   # the boot: the plan's whole number is 111, its count 111.8 a layer
    SB.note_slots(131, 262144, 5229, 48)
    SB.sample(None, 0.0, emit=out.append)
    assert "plan=111.8 now=108.9 gap=+2.9 slots (365 MiB) a layer in the mean, the widest layer 131;" in out[0] and "over_plan" not in out[0]
    SB.note_slots(149, 262144, 5511, 48)
    SB.STATE["last_line_t"] = -1e18
    SB.sample(None, 0.0, emit=out.append)
    assert "now=114.8 gap=-3 slots (-380 MiB)" in out[1] and "over_plan=380MiB(3 slots" in out[1]


def test_no_plan_or_no_slots_books_nothing():
    out = []
    SB.sample(None, None, emit=out.append)
    SB.set_plan([104])
    SB.sample(None, None, emit=out.append)
    assert out == [] and SB.STATE["samples"] == 2


# ---- mutants and sites --------------------------------------------------------------------------------------------------------------
def _closed(out):
    return bool(out) and "gap=+12" in out[-1] and "pool_growth=" in out[-1]


def _run(out):
    SB.set_plan([104])
    SB.note_slots(92)
    SB.sample({"pools": 3, "reserved_mib": 450.0, "free_mib": 440.0, "alloc_mib": 3.0, "grown_existing_mib": 0.0, "new": []}, 1100.0, emit=out.append)


def test_the_line_is_written():
    out = []
    _run(out)
    assert _closed(out)


def test_mutant_line_missing_is_red(monkeypatch):
    monkeypatch.setattr(SB, "LINE_EVERY_S", 1e18)
    SB.STATE["last_line_t"] = 0.0   # a very recent line: the interval never elapses
    import time
    SB.STATE["last_line_t"] = time.monotonic()
    out = []
    _run(out)
    assert not _closed(out)


def test_mutant_growth_dropped_is_red(monkeypatch):
    monkeypatch.setattr(SB, "items_now", lambda: {})
    out = []
    _run(out)
    assert not _closed(out)


SRT = os.path.dirname(SB.__file__)
SITES = {"formhp_kv_elastic.py": ("_sb88.note_slots(int(ch.k_to), int(ch.tokens_to), self.host_slots(), self.L)", "_sb88.note_slots(int(ex.k), int(ex.tokens), ex.host_slots(), ex.L)"),
         "formhp_construct.py": ("_sb88.set_plan(slots, vram_led.cards[0].floor_mib, vram_led.cards[0].oom_step_mib)",),
         "formhp_pool_census.py": ("_sb.sample(g, tot[\"general_free\"] / MIB)", "growth_since_first(rows, t)")}


def _missing(src_of):
    return [(f, s) for f, ss in SITES.items() for s in ss if s not in src_of(f)]


def test_hook_sites_present_and_a_removed_one_is_named():
    def src(f):
        return open(os.path.join(SRT, f)).read()

    assert _missing(src) == []
    for f, ss in SITES.items():
        for s in ss:
            assert _missing(lambda g, f=f, s=s: src(g).replace(s, "# gone") if g == f else src(g)) == [(f, s)]


def test_module_reads_no_device_section_3c():
    code = "\n".join(l for l in open(SB.__file__).read().splitlines() if not l.lstrip().startswith("#")).split('"""', 2)[-1]
    for bad in ("import torch", "synchronize", ".item(", ".cpu(", "cuda."):
        assert bad not in code, bad


def test_88_1_the_kept_pass_pool_is_apart_from_the_new_graph_pools():
    rows0 = PCS.pool_rows(BASE, 0, ())
    PCS.growth_since_first(rows0, 10.0)
    segs = _grown() + [_seg((0, 99), 3636, 450, stream=5)]
    g = PCS.growth_since_first(PCS.pool_rows(segs, 0, [(0, 99)]), 100.0)
    assert g["pools"] == 7 and all(e["id"] != "0.99" for e in g["new"])          # the lend's pool is not a leaked graph pool
    assert g["kept_pools"] == 1 and g["kept_reserved_mib"] == pytest.approx(3636)
    assert "kept pass pool(s) apart: 1 reserved 3636 MiB" in PCS.growth_text(g)


def test_88_1_mutant_kept_pool_counted_as_new_is_red(monkeypatch):
    PCS.growth_since_first(PCS.pool_rows(BASE, 0, ()), 10.0)
    rows = PCS.pool_rows(_grown() + [_seg((0, 99), 3636, 450)], 0, [(0, 99)])
    for r in rows:
        if r["label"] == "kept":
            r["label"] = "graph"           # the mutant: no label distinction
    g = PCS.growth_since_first(rows, 100.0)
    assert g["pools"] == 8                 # the dilution the test above forbids
