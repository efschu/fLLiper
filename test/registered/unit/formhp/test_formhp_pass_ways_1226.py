# SPDX-License-Identifier: Apache-2.0
"""FORMHP-PASS-WAYS (qwen-1226, formhp_pass_ways.py): no prompt pass is priced by what one took another way.

The case: 5ef74690f2, FLLIPER_FORMHP_GDN_PROMPT=0 and eight more in the switch file; the next pass of 15 936 rows was priced at the 3 938 MiB the prompt kernels had taken, 4 877 MiB were there, and the chain of before asked
for more. CPU only: the real ChunkFit over the fake card of test_formhp_paketr_1103 and the pass log of test_formhp_chunk_need_1223."""

from __future__ import annotations

import importlib
import inspect
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest

import test_formhp_chunk_need_1223 as need
import test_formhp_paketr_1103 as PR
from flliper.srt import formhp_boot_measure as BM
from flliper.srt import formhp_chunk_fit as CF
from flliper.srt import formhp_model_switches as ms
from flliper.srt import formhp_pass_ways as W
from flliper.srt import formhp_pf2b_switches as sw
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

for _name in ("formhp_kv_elastic", "formhp_pfpool", "formhp_layerpf", "formhp_pf_overlap", "formhp_kvstream", "layers.moe.formhp_cold_stream", "formhp_worker_forward"):
    importlib.import_module("flliper.srt." + _name)               # a decision loads them late: before the fake torch of ``card`` stands in the way

M = 1 << 20
fit, card = need.fit, PR.card
GDN, LEAD = "FLLIPER_FORMHP_GDN_PROMPT", "FLLIPER_FORMHP_COLLECT_LEAD"


@pytest.fixture(autouse=True)
def _own(monkeypatch):
    """The start's ways are the code's, and the module's tables are this test's."""
    for n in W.WAYS:
        monkeypatch.delenv(n, raising=False)
    kept = dict(CF.TOOK), dict(CF.TOOK_SEED), list(CF.SHORT_TOOK), dict(CF.SMALL_MEASURED), dict(CF.WAYS_AWAY)
    CF.TOOK.clear(), CF.TOOK_SEED.clear(), CF.SHORT_TOOK.clear()
    CF.WAYS_AWAY["away"] = 0
    yield
    for d, k in zip((CF.TOOK, CF.TOOK_SEED, CF.SMALL_MEASURED, CF.WAYS_AWAY), (kept[0], kept[1], kept[3], kept[4])):
        d.clear(), d.update(k)
    CF.SHORT_TOOK.clear(), CF.SHORT_TOOK.extend(kept[2])


def _price(f, rows=15936):
    return CF.need_bytes(rows, f.sample) / M


# ---- which ways hold more ------------------------------------------------------------------------------------------------------------------
def test_the_ways_that_hold_more():
    assert W.heavier({}) == () and W.heavier({GDN: "auto", "FLLIPER_FORMHP_QSA_PROMPT": "1", LEAD: "1", "FLLIPER_FORMHP_PF_OVERLAP_RANGES": "0", "FLLIPER_FORMHP_COLLECT_WINDOW": "4096"}) == ()
    assert W.heavier({GDN: "0", LEAD: " 2 ", "FLLIPER_FORMHP_PF_OVERLAP": "False"}) == ("COLLECT_LEAD=2", "GDN_PROMPT=0", "PF_OVERLAP=False")
    for v, more in (("0", False), ("1", True), ("4096", False), ("16384", True), ("off", False)):
        assert bool(W.heavier({"FLLIPER_FORMHP_COLLECT_WINDOW": v})) == more, v
    assert set(W.WAYS) <= set(sw.NAMES), "a way of the table can be turned in the running server"
    assert W.DEAR >= 1.25 * 1.2, "the pass that ended the server needed 1.25 times its price or more"


def test_a_start_with_other_ways_keeps_its_figures_under_a_name_of_its_own(monkeypatch):
    monkeypatch.setattr(ms, "family_of", lambda d: d)
    assert W.suffix(ms.QWEN, {}) == W.suffix(None, {}) == ""
    assert W.suffix(ms.QWEN, {GDN: "0", LEAD: "2"}) == "/ways:COLLECT_LEAD=2,GDN_PROMPT=0"
    own = dict(ms.DEFAULTS[ms.ML5_EXL3])
    assert W.heavier(own) and W.suffix(ms.ML5_EXL3, own) == "", "what the model's own table says is no other way: its figures stay where they are"
    assert W.suffix(ms.ML5_EXL3, {**own, GDN: "0"}) == "/ways:GDN_PROMPT=0"
    monkeypatch.setattr(ms, "family_of", lambda d: 1 / 0)
    assert W.suffix("x", {GDN: "0"}) == ""
    with open(os.path.join(os.path.dirname(CF.__file__), "formhp_construct.py"), encoding="utf-8") as fh:      # (read, not imported: the fake card below takes another way once it is loaded)
        src = fh.read()
    assert src.count("_fbm.key_of(") == 1 and "int(seats)) + _ways.suffix(inputs.model_dir)" in src


# ---- wide passes ---------------------------------------------------------------------------------------------------------------------------
def test_a_turn_makes_the_next_pass_dearer_until_one_has_said_what_it_takes(fit, monkeypatch, caplog):
    caplog.set_level("INFO")
    for _ in range(4):
        fit.ran(15936, 3938, 90, True)
    before, mem = fit.sample, fit.need_mem
    assert _price(fit) == pytest.approx(3938, abs=1) and fit._soft_rows() > 0 and fit._ways_told is None
    monkeypatch.setenv(GDN, "0")
    fit._need_begin()
    assert _price(fit) == pytest.approx(W.DEAR * 3938, abs=2) and _price(fit) > 4877, "4 877 MiB were there: the pass is not issued at this width"
    assert fit._soft_rows() == 0 and "turned in the running server: GDN_PROMPT=0 (before: the start's own)" in caplog.text
    fit._need_begin()
    assert _price(fit) == pytest.approx(W.DEAR * 3938, abs=2), "once a turn, not once a decision"
    fit.ran(15936, 5200, 90, True)
    assert _price(fit) == pytest.approx(5200 * need.CN.ALONE, abs=2)
    monkeypatch.delenv(GDN)
    fit._need_begin()
    assert fit.sample == before and _price(fit) == pytest.approx(3938, abs=1) and list(fit.need_mem.points) == list(mem.points) and fit._ways_told is None and fit._soft_rows() > 0
    monkeypatch.setenv(GDN, "0")
    fit._need_begin()
    assert _price(fit) == pytest.approx(5200 * need.CN.ALONE, abs=2) and "by what passes took these ways before" in caplog.text


def test_fewer_of_the_dearer_ways_are_priced_by_the_more_of_before(fit, monkeypatch):
    monkeypatch.setenv(GDN, "0")
    monkeypatch.setenv(LEAD, "2")
    for _ in range(3):
        fit.ran(15936, 5200, 90, True)
    at = fit.sample
    monkeypatch.delenv(LEAD)
    fit._need_begin()
    assert fit.sample == at and fit._ways == ("GDN_PROMPT=0",) and fit._ways_told is None
    monkeypatch.setenv(LEAD, "3")
    monkeypatch.delenv(GDN)
    fit._need_begin()
    assert fit.sample[1] == pytest.approx(W.DEAR * at[1], rel=1e-6), "another way: nobody ran it"


def test_nothing_changes_while_no_way_is_turned(fit, monkeypatch):
    for _ in range(3):
        fit.ran(15936, 3938, 90, True)
    CF.note_took(1000, 300 * M, 100 * M)
    kept = fit.sample, fit.need_mem, dict(CF.TOOK)
    for env in ({}, {"FLLIPER_FORMHP_L3_OWN_RIDS": "x"}, {GDN: "1"}, {GDN: "auto"}, {"FLLIPER_FORMHP_COLLECT_WINDOW": "4096"}):
        for k, v in env.items():
            monkeypatch.setenv(k, v)
        fit._need_begin()
        assert (fit.sample, fit.need_mem, dict(CF.TOOK)) == kept and fit.need_mem is kept[1] and fit._ways_kept == {} and CF.WAYS_AWAY["away"] == 0


def test_a_look_that_fails_leaves_the_prices(fit, monkeypatch):
    fit.ran(15936, 3938, 90, True)
    kept = fit.sample
    monkeypatch.setattr(W, "heavier", lambda: 1 / 0)
    fit._need_begin()
    assert fit.sample == kept


# ---- narrow and short ones, and the next start -----------------------------------------------------------------------------------------------
def test_narrow_and_short_passes_are_priced_as_by_a_new_server(fit, monkeypatch):
    fit._need_begin()
    wrote = []
    monkeypatch.setattr(BM, "note_took", lambda t: wrote.append(dict(t)))
    for _ in range(3):
        CF.note_took(1000, 300 * M, 100 * M)
        CF.note_short_pass(46, 10 * M)
    CF.TOOK_SEED[2048] = [9, 400 * M, 400 * M, 50 * M, 450 * M]
    old = 1500 * M
    assert CF.took_price_bytes(1000, old) < 600 * M and CF.short_pass_bytes(46) and wrote
    n, light = len(wrote), CF.took_price_bytes(1000, old)
    monkeypatch.setenv(GDN, "0")
    fit._need_begin()
    assert CF.took_price_bytes(1000, old) == old and CF.took_price_bytes(1900, old) == old and CF.short_pass_bytes(46) is None and CF.WAYS_AWAY["away"] == 1
    for _ in range(3):
        CF.note_took(1000, 500 * M, 100 * M)
    heavy = CF.took_price_bytes(1000, old)
    assert light < heavy < old and len(wrote) == n, "nothing of it is written down for the next start"
    monkeypatch.delenv(GDN)
    fit._need_begin()
    assert CF.took_price_bytes(1000, old) == light and CF.short_pass_bytes(46) and CF.TOOK_SEED and CF.WAYS_AWAY["away"] == 0
    monkeypatch.setenv(GDN, "0")
    fit._need_begin()
    assert CF.took_price_bytes(1000, old) == heavy


def test_a_turned_ways_price_is_not_the_next_starts(fit, monkeypatch):
    saved = []
    monkeypatch.setattr(need.CN, "save", lambda key, p, **k: saved.append(p.took // M))
    for _ in range(4):
        fit.ran(15936, 3938, 90, True)
    n = len(saved)
    assert n
    monkeypatch.setenv(GDN, "0")
    for _ in range(6):
        fit.ran(15936, 5200, 90, True)
    assert len(saved) == n
    monkeypatch.delenv(GDN)
    fit.ran(15936, 4100, 90, True)
    assert len(saved) == n + 1 and saved[-1] >= 4100


# ---- the decision itself ---------------------------------------------------------------------------------------------------------------------
def test_the_width_that_fits(card, monkeypatch):
    """The search a decision makes: with room for the last pass's width a narrower one goes behind a turn; measured, the width follows what it took; turned back, it is the one of before."""
    f = CF.ChunkFit(16384, 64)
    PR._one_pass(f, 12000, 13000, 12000, 12288, 5400, 5400)

    def width(avail_mib):
        hull = f.demand_fit()
        return int(CF.fit_rows(f.cap_max, avail_mib * M, f.page, f.sample, mib_per_row=f.demand_mib_per_row, fit=hull, need=f._need_fn(hull)))

    before, f._good = width(7500), (12288, 7500 * M)
    assert before > 12288
    monkeypatch.setenv(GDN, "0")
    f._need_begin()
    turned = width(7500)
    assert 4096 < turned < 0.7 * before and f._good is None and f._ways_told == 0 and f._soft_rows() == 0
    PR._one_pass(f, 12000, 13000, 12000, 12288, 6000, 6000, ct=40)
    assert f._ways_told == 12288 == f._soft_rows() and turned == width(7500), "a pass that began no pool of its own does not say its whole need"
    f.need_mem.note(12288, 6000 * M, 0, True)
    f.sample = f.need_mem.price()
    assert turned < width(7500) < before
    monkeypatch.delenv(GDN)
    f._need_begin()
    assert width(7500) == before and f._ways_told is None and f._good == (12288, 7500 * M)


def test_what_is_put_away_is_all_a_price_stands_on():
    """The fields of the chunk fit that a measured pass writes (:meth:`ChunkFit._collect` and what it calls)."""
    src = inspect.getsource(CF.ChunkFit)
    for name in CF.ChunkFit._WAYS_FIELDS:
        assert f"self.{name}" in src, name
    f = CF.ChunkFit(16384, 64)
    f.sample, f.demand_points, f.demand_mib_per_row, f.wf_sample, f._wf_trow, f._good = (8192, 3000 * M), [(4096, 900 * M)], 0.25, (8192, 2, 4096, 7), 0.3, (8192, 5)
    f._ways_look()
    kept = f._ways_take()
    f._ways_put(None)
    assert f.sample == (8192, int(3000 * M * W.DEAR)) and f.demand_points == [(4096, int(900 * M * W.DEAR))] and f.demand_mib_per_row == 0.25 * W.DEAR
    assert (f.wf_sample, f._wf_trow, f._good, f._ways_told) == (None, None, None, 0)
    f._ways_put(kept)
    assert (f.sample, f.demand_points, f.demand_mib_per_row, f.wf_sample, f._wf_trow, f._good, f._ways_told) == ((8192, 3000 * M), [(4096, 900 * M)], 0.25, (8192, 2, 4096, 7), 0.3, (8192, 5), None)
