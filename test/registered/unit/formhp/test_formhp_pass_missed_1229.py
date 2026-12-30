# SPDX-License-Identifier: Apache-2.0
"""FORMHP-VRAM-REST for a model whose passes are priced kind by kind (plan profile ``pass_missed``; DeepSeek-V4.1's GGUF kernels so far): what stays free beside a pass is the hard line and never moves; what such passes took
beyond their price is an item of the price of just that kind, by its name in the card's book; one that takes more than was booked for the rows that RAN is said by kind, width and owner, and is what the next one of its kind costs
at the least. Every model without the table keeps what it had, to the byte: held against the functions as they were.

The figures are those of five starts: 11 of 126 passes that began a new pool above 4 096 rows went over what was booked for them, the dearest by 491 MiB (10 387 rows: booked 3 173, took 3 664), and none of the 187 others.
CPU only, plain pytest."""
import logging
import os
import sys
from types import SimpleNamespace as NS

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402
import test_formhp_lend_rest_1224 as LT  # noqa: E402
import test_formhp_paketr_1103 as PR  # noqa: E402

from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
from flliper.srt import formhp_construct as FC  # noqa: E402
from flliper.srt import formhp_lend_rows as LR  # noqa: E402
from flliper.srt import formhp_pfpool as pp  # noqa: E402
from flliper.srt import formhp_plan as P  # noqa: E402
from flliper.srt import formhp_vram_ledger as L  # noqa: E402
from flliper.srt import formhp_vram_rest as rest  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=12, suite="base-a-test-cpu")

MIB = 1 << 20
TABLE = FC.DS41_GGUF_PASS_MISSED
FROM, ITEM = TABLE["from_rows"], TABLE["mib"]
card, lent = PR.card, LT.card


@pytest.fixture(autouse=True)
def _profile():
    was = P.model_profile()
    rest.reset_for_tests()
    yield
    P.set_model_profile(was or None)
    rest.reset_for_tests()


def _model(table=TABLE):
    P.set_model_profile({"pass_missed": table} if table else {"pass_over_mib": 60.0})


# -------------------------------------------------------------------------------------------------------------------------------------------------- what stays free
def test_what_stays_free_beside_a_pass_is_the_hard_line_whatever_a_pass_took():
    _model()
    assert rest.NEAR_OOM_MIB == cf.NEAR_OOM_MIB == 400
    assert rest.pass_rest_mib() == 400.0
    for rows, new in ((10387, True), (3000, True), (12000, False)):
        rest.note_missed(rows, new, 1000.0, 2500.0, 2500.0, "-")
        rest.note_missed(rows, new, 9000.0, 100.0, 100.0, "-")
    assert rest.pass_rest_mib() == 400.0 and rest._PASS["more"] == 3 and rest._PASS["worst"] == 1500.0
    assert "400 MiB, it never moves (this run: 1500 over a booking at the most in 6 passes)" in rest.text()


def test_the_other_models_keep_the_measured_figure_and_the_table_is_none_of_theirs():
    _model(None)
    assert rest.missed() is None and rest.pass_over_mib() == 60.0 and rest.pass_rest_mib() == rest.no_second_try_mib() + 60.0
    rest.note_missed(9000, True, 100.0, 900.0, 900.0, "-")
    assert rest._PASS["n"] == 0 and rest.took_mib(16384, True) == rest.missed_mib(16384, True) == 0.0
    rest.note_pass(8192, 1000.0, 1100.0)
    assert rest.pass_rest_mib() == rest.no_second_try_mib() + 100.0 and "+ 100 over a booking" in rest.text()
    P.set_model_profile(None)
    assert rest.missed() is None


def test_only_the_kernels_the_passes_were_seen_with_have_the_table():
    assert FC.ds41_pass_missed(FC.DS41_GGUF_PASSES_SEEN) == {"pass_missed": TABLE} and FC.ds41_pass_missed(FC.DS41_PASSES_SEEN) == {"passes_took": FC.DS41_EXL3_TOOK} and {} == FC.ds41_pass_missed(tuple(FC.DS41_GGUF_PASSES_SEEN) + ((1, 1.0),))


# -------------------------------------------------------------------------------------------------------------------------------------------------- the price
def _net_before(price, rows, price_of, credit):
    """``formhp_chunk_fit._net_of_pool`` as it was."""
    def inside(p, r):
        cr = int(credit(r))
        return max(0, p - (min(cr, max(0, p - cf._outside_bytes(r))) if cr > 0 else 0))

    rows, kept = int(rows), cf._kept_rows()
    if kept <= 0 or rows <= kept:
        return inside(int(price), rows)
    return max(0, int(price) - max(0, int(credit(rows))), inside(int(price_of(kept)), kept))


PRICE = lambda r: int((900.0 + 0.219 * r) * MIB)  # noqa: E731 -- (3 173 MiB for 10 387 rows, as was booked)
WIDTHS = (1, 64, 1024, 4095, 4096, 4097, 6000, 8192, 10387, 16384)


@pytest.mark.parametrize("kept", [0, 4096, 8152])
@pytest.mark.parametrize("credit", [0, 700, 6000])
def test_the_price_of_a_new_pool_above_4096_rows_has_the_item_and_no_other_price_moves(monkeypatch, kept, credit):
    monkeypatch.setattr(cf, "_kept_rows", lambda: kept)
    monkeypatch.setattr(cf, "_outside_bytes", lambda r: 300 * MIB)
    cr = lambda r: credit * MIB if kept else 0  # noqa: E731
    was = {r: _net_before(PRICE(r), r, PRICE, cr) for r in WIDTHS}
    for table in (None, {}):
        _model(table)
        assert {r: cf._net_of_pool(PRICE(r), r, PRICE, cr) for r in WIDTHS} == was, "to the byte"
    _model()
    now = {r: cf._net_of_pool(PRICE(r), r, PRICE, cr) for r in WIDTHS}
    for r in WIDTHS:
        if r <= kept or r < FROM:
            assert now[r] == was[r], r
        elif not kept:
            assert now[r] == was[r] + int(ITEM * MIB), r
        else:                                                       # (behind a kept pool that is dropped: its bytes pay for the item, too; and the pass may still end inside it)
            assert now[r] == max(0, PRICE(r) + int(ITEM * MIB) - cr(r), _net_before(PRICE(kept), kept, PRICE, cr)), r
    assert kept or sorted(now.values()) == [now[r] for r in WIDTHS], "a wider pass is never cheaper: the search for the width halves its way through"


def test_what_went_over_is_what_the_next_one_of_its_kind_costs_at_the_least(monkeypatch):
    """.. up to the bytes it took, not that much more on top: its price may have learned of it, too. MUTANT (the excess is added): twice."""
    _model()
    kept = [0]
    monkeypatch.setattr(cf, "_kept_rows", lambda: kept[0])
    net = lambda r: cf._net_of_pool(PRICE(r), r, PRICE, lambda _r: 0) / MIB  # noqa: E731
    before = {r: net(r) for r in WIDTHS}
    rest.note_missed(8192, True, 3185.0, 4000.0, 4000.0, "-")
    assert net(8192) == net(8300) == 4000.0 and net(16384) == pytest.approx(before[16384]) and net(16384) > 4000 and net(6000) == before[6000] and net(4096) == before[4096]
    rest.note_missed(9000, True, 3185.0, 3900.0, 3900.0, "-")
    assert len(rest._OVER[(True, True)]) == 1, "a wider one that took less says nothing new"
    kept[0] = 12000
    inside = net(8192)
    rest.note_missed(7000, False, 100.0, inside + 50.0, inside + 50.0, "-")
    assert net(8192) == inside + 50.0 and net(6999) == pytest.approx(PRICE(6999) / MIB)
    rest.note_missed(3000, True, 1500.0, 1800.0, 1800.0, "-")
    kept[0] = 0
    assert net(4096) == max(before[4096], 1800.0) and net(2999) == pytest.approx(PRICE(2999) / MIB) and net(8192) == 4000.0


def test_the_search_for_the_width_and_the_booking_ask_the_same_price(card, monkeypatch):
    _model()
    monkeypatch.setattr(cf, "_kept_rows", lambda: 0)
    PR._set(12000, 13000, 12000)
    fit = cf.ChunkFit(16384, 64)
    fit.sample = (8152, 3000 * MIB)
    need = fit._need_fn(None)
    for r in (2048, 4096, 4160, 8192, 16384):
        bare = need.raw(r) + cf._kv_staging(r)
        assert need(r) == bare + (int(ITEM * MIB) if r >= FROM else 0) and need(r) == cf.effective_need_bytes(r, fit.sample, mib_per_row=fit.demand_mib_per_row)
        assert fit._missed_now(r) == need(r) - bare


@pytest.mark.parametrize("kept, credit", [(0, 0), (8152, 2500)], ids=["no pool is kept", "a narrower one is, and goes"])
def test_the_household_is_asked_for_what_is_booked(card, monkeypatch, kept, credit):
    """The room asked of whoever lends is the need less what the dropped pool brings: the bytes that are booked. MUTANT (the need it is given is the bare price): 491 MiB short."""
    _model()
    monkeypatch.setattr(cf, "_kept_rows", lambda: kept)
    monkeypatch.setattr(cf, "_outside_bytes", lambda r: 300 * MIB)
    monkeypatch.setattr(cf, "_pool_credit", lambda r: credit * MIB)
    monkeypatch.setattr(cf, "plan_need_bytes", cf._PLAN_DEFAULT)             # (one plan for whoever asks, as in the server: the card's fixture puts another one under the name, and the default arguments keep the first)
    PR._set(12000, 13000, 12000)
    fit = cf.ChunkFit(16384, 64)
    fit.sample, fit._avail = (8152, 3000 * MIB), 12000 * MIB
    asked = {}
    haus = NS(measure=lambda **k: asked.update(k), pass_start=lambda ask: ask)
    need = fit._haus_need_bytes(12000)
    fit._haus_ask(haus, NS(arena=NS(mapped=lambda n: 0), k=1), 0, need, 12000)
    pool = asked["pool_free_mib"]
    booked = cf.effective_need_bytes(12000, fit.sample, mib_per_row=fit.demand_mib_per_row, fit=fit.demand_fit())
    assert need - int(pool * MIB) == booked and need == fit._need_fn(None).raw(12000) + int(ITEM * MIB)


# -------------------------------------------------------------------------------------------------------------------------------------------------- the book
def test_the_item_stands_in_the_cards_book_by_its_name_and_no_sum_knows_it(tmp_path):
    from test_formhp_pd_card_1228 import books

    a, b = books(L, tmp_path / "a.json"), books(L, tmp_path / "b.json")
    for led in (a, b):
        led.hold(cf.CHUNK_HOLD_NAME, 3664.0, lent=True)
    a.name_parts(cf.CHUNK_HOLD_NAME, {rest.missed_name() or TABLE["name"]: 491.0, "nothing": 0.0})
    assert "3664 (of it 491 a new pool above 4 096 rows, who takes it is open)" in a._scopes_txt() and "nothing" not in a._scopes_txt()
    assert "of it" not in b._scopes_txt() and a.scopes == b.scopes and a.lent == b.lent and a.booked_mib("serve") == b.booked_mib("serve")
    a.hold(cf.CHUNK_HOLD_NAME, 900.0, lent=True)
    assert "of it" not in a._scopes_txt(), "the next pass is another figure"
    a.name_parts(cf.CHUNK_HOLD_NAME, {"x": 5.0})
    a.hold(cf.CHUNK_HOLD_NAME, 0)
    assert "of it" not in a._scopes_txt()


def test_a_card_without_a_book_or_one_that_has_no_names_is_no_matter(monkeypatch):
    for led in (None, NS()):
        monkeypatch.setitem(L._CARD, "ledger", led)
        L.name_parts("x", {"y": 1.0})


# -------------------------------------------------------------------------------------------------------------------------------------------------- the lent rows
def test_beside_a_new_pool_the_lent_rows_leave_the_item_and_not_another_models_growth(lent, monkeypatch):
    """The need has the item. MUTANT (the 768 MiB that a kept pool of the 422B grew by stay on top): some levels less than fit."""
    monkeypatch.setattr(LR, "FRESH_WIDE_MIB", 20.0)
    monkeypatch.setattr(LR, "POOL_GROWTH_MIB", 8.0)
    monkeypatch.setattr(rest, "NEAR_OOM_MIB", 6.0)
    c = lent(post=200.0)
    P.set_model_profile({"pass_over_mib": 3.0})
    assert c.z.keep_levels(30.0) == int((80 - 30 - 8 - 4 - 2) // 2)
    _model()
    assert c.z.keep_levels(30.0) == (80 - 30 - 6 - 2) // 2


# -------------------------------------------------------------------------------------------------------------------------------------------------- a server's passes
class Server:
    """Passes one behind the other in pools of their own: decided at a width, booked, launched with the rows that run, and taken down by the decision of the next. The allocator is made up, the decision is the real one."""

    def __init__(self, monkeypatch):
        self.lp = dict(pp.last_pass(), id=0, res_start=0, pool_start=0, pool_after=0, rows=0, own_peak=0, emptied=0, returned=0)
        monkeypatch.setattr(pp, "last_pass", lambda: dict(self.lp))
        monkeypatch.setattr(pp, "note_outside", lambda *a, **k: None)
        monkeypatch.setattr(pp, "beside_names", lambda n: "the exchange in general 380 MiB")
        monkeypatch.setattr(cf, "_stage_pass_now", lambda: False)
        self.fit, self.ct = cf.ChunkFit(16384, 64), 0
        self.decide()

    def decide(self):
        PR._set(12000, 13000, 12000)
        self.fit.decide(forward_ct=self.ct)

    def one(self, rows, took, booked, width=16384, start=0, back=0):
        """``booked``: the hold of the rows that run, MiB, below the one of the ``width`` that was decided. ``back`` = a kept pool that went to the driver in front of it."""
        f = self.fit
        f._booked_as, f._side_booked = (f._booked_as[0], width, 9000 * MIB, width, 9000 * MIB), 0
        f._held_ran = int(booked * MIB)
        self.ct += 1
        PR._touch(12000 + took - back, 13000 + took - back)
        f.note_forward(self.ct, rows)
        f._held_ran = int(booked * MIB)
        self.lp.update(id=self.lp["id"] + 1, rows=rows, res_start=(13000 - back) * MIB, pool_start=start * MIB, pool_after=(start or took) * MIB, own_peak=(13000 - back + took) * MIB)
        self.decide()


def test_a_pass_is_held_against_what_was_booked_for_the_rows_that_ran(card, monkeypatch, caplog):
    """10 387 rows of a decided 16 384. MUTANT (the decided width's price, as the figure for the other models is taken): 9 000 MiB were booked, and nobody hears of the 491."""
    _model()
    s = Server(monkeypatch)
    with caplog.at_level(logging.WARNING):
        s.one(10387, 3664, 3173)
    said = [m.getMessage() for m in caplog.records if "FORMHP-VRAM-REST" in m.getMessage()]
    assert len(said) == 1 and "a pass of 10387 rows (a new pool, from 4097 rows) took 3664 MiB, 491 over what was booked for it. Beside its pool: the exchange in general 380 MiB." in said[0] and "400 MiB stay free beside a pass as before" in said[0]
    assert rest._OVER == {(True, True): [(10387, 3664.0)]}
    s.one(9000, 200, 150, start=3000)
    assert rest._OVER[(False, True)] == [(9000, 200.0)] and rest._PASS["n"] == 2
    s.one(3000, 1700, 1800)
    assert (True, False) not in rest._OVER and rest._PASS["n"] == 3 and rest.pass_rest_mib() == 400.0


def test_a_pass_that_drops_the_kept_pool_is_held_against_its_whole_price(card, monkeypatch):
    """A decision to give the kept pool back books a new one whole. MUTANT (by how much the card has less than at the decision): the 2 978 MiB that came back hide whatever it takes beyond."""
    _model()
    s = Server(monkeypatch)
    s.one(7000, 3300, 3000, back=2978)
    assert rest._OVER == {} and rest._PASS["n"] == 1 and rest._PASS["worst"] < 0
    s.fit._decided_drop = True
    s.one(7000, 3300, 3000, back=2978)
    assert rest._OVER == {(True, True): [(7000, 3300.0)]} and rest._PASS["worst"] == 300.0


def test_another_models_passes_are_held_against_the_decided_width_as_before(card, monkeypatch):
    _model(None)
    s = Server(monkeypatch)
    s.fit._booked_mib = 3000.0
    s.one(10387, 3664, 3173)
    assert rest.pass_over_mib() == 664.0 and rest._OVER == {} and rest._PASS["n"] == 1


def test_a_launch_with_fewer_rows_is_what_counts_as_booked_and_the_next_decision_starts_anew(card, monkeypatch, tmp_path):
    from test_formhp_pd_card_1228 import books

    _model()
    monkeypatch.setitem(L._CARD, "ledger", books(L, tmp_path / "books.json"))
    monkeypatch.setattr(cf.ChunkFit, "_pass_post_mib", staticmethod(lambda: 0.0))
    PR._set(12000, 13000, 12000)
    fit = cf.ChunkFit(16384, 64)
    fit.sample = (8152, 3000 * MIB)
    rows = fit.decide(forward_ct=0)
    assert rows > 6000 and fit._held_ran is None
    led = L._CARD["ledger"]
    assert f"(of it {int(ITEM)} {TABLE['name']})" in led._scopes_txt()
    fit.note_forward(1, 5000)
    price = cf.effective_need_bytes(5000, fit.sample, mib_per_row=fit.demand_mib_per_row, fit=fit.demand_fit())
    assert fit._held_ran == price == int(led.scopes[cf.CHUNK_HOLD_NAME] * MIB) and f"(of it {int(ITEM)} " in led._scopes_txt()
    PR._set(12000, 13000, 12000)
    fit.decide(forward_ct=1)
    assert fit._held_ran is None
