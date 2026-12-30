# SPDX-License-Identifier: Apache-2.0
"""FORMHP-SHORT-REST: a pass that reads a few rows goes without working out its width, and a wide pass is measured while nobody waits.

Real are the hook of a pass (``chunk_fit_width``), the tree and the matcher that say how much is left to read, the table of what passes took, the reading of the card's room and the sizing object's own bookkeeping; the
decision itself writes down that it was asked. The card is a figure."""
from __future__ import annotations

import ast
import importlib.util
import inspect
import os
import pathlib
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest

from flliper.srt import formhp_chunk_fit as cf
from flliper.srt import formhp_construct as FC
from flliper.srt import formhp_kv_elastic as ke
from flliper.srt import formhp_kvstream as kvs
from flliper.srt import formhp_pdconc as pdc
from flliper.srt import formhp_pf2b_exec as pf2b
from flliper.srt import formhp_pfgap as pfgap
from flliper.srt import formhp_pfpool as pool
from flliper.srt import formhp_scheduler_hooks as H
from flliper.srt import formhp_vram_ledger as led
from flliper.srt import formhp_vram_rest as rest
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

_spec = importlib.util.spec_from_file_location("_again_for_short_rest", pathlib.Path(__file__).with_name("test_formhp_match_again_1224.py"))
AG = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = AG
_spec.loader.exec_module(AG)

MIB = 1 << 20
BIG = AG.SHARED


class Fit(AG.Fit):
    """The sizing object: its bookkeeping is the real one, what it is asked is written down."""

    measure_open, short_rest, _book_way, _streams_from = cf.ChunkFit.measure_open, cf.ChunkFit.short_rest, cf.ChunkFit._book_way, None

    def __init__(self):
        super().__init__()
        self._last = self._ran = self._watch = self._vw = None
        self.last_width, self.measured, self.peers, self.peers_asked = 0, [], 1 << 20, []

    def _peer_cap(self, rows):
        self.peers_asked.append(rows)
        return min(rows, self.peers), ""

    def measure_now(self, forward_ct):
        self.measured.append(forward_ct)
        self._last = None
        return True

    def ran(self, rows, ct=6):
        """A decision and its pass."""
        self._last, self._ran = (rows, 0, ct - 1), (ct, rows)


class Server(AG.Server):
    def __init__(self, *rows, seats=4):
        """Waiting: one request for each figure, with so many tokens behind the common beginning."""
        super().__init__(seats=seats)
        self.fit = self.s._formhp_chunk_fit = Fit()
        self.reads(AG.Req(AG.text(BIG + 1, 900_000)))
        for i, n in enumerate(rows):
            self.comes(AG.Req(AG.text(BIG + n, 500_000 + 10_000 * i), f"r{i}"))

    def width(self, chunk=16384):
        return H.chunk_fit_width(self.s, chunk)

    @property
    def decided(self):
        return len(self.fit.firsts)


@pytest.fixture(autouse=True)
def card(monkeypatch):
    """A card with 2 000 MiB free and nothing on its way to it; passes of up to 128 rows have been measured."""
    c = types.SimpleNamespace(free=2000, floor=400, mapup=0, seats=0, owed=0, fill=0, side=(0, 0), transient=0, handback=None, prefix=[], staged=[])
    monkeypatch.delenv(H.SHORT_REST_ENV, raising=False)
    monkeypatch.setattr(H, "SHORT_REST", {"n": 0, "long_way": {}, "t": 0.0, "wide": 0})
    monkeypatch.setattr(cf, "_driver_free", lambda torch: (c.free * MIB, 32000 * MIB))
    monkeypatch.setattr(led, "card_floor_mib", lambda default: c.floor)
    for name, what in (("ceiling_mapup_pending_bytes", "mapup"), ("seat_map_pending_bytes", "seats"), ("_return_owed_bytes", "owed"), ("fill_transient_bytes", "fill")):
        monkeypatch.setattr(cf, name, lambda what=what: getattr(c, what) * MIB)
    monkeypatch.setattr(cf, "side_transient_bytes", lambda: tuple(x * MIB for x in c.side))
    monkeypatch.setattr(ke, "installed", lambda: types.SimpleNamespace(transient=c.transient, _handback=c.handback))
    monkeypatch.setattr(cf, "SHORT_TOOK", cf.collections.deque([40 * MIB, 50 * MIB, 30 * MIB], maxlen=8))
    monkeypatch.setattr(cf, "TOOK", {128: [3, 300 * MIB, 0, 100 * MIB, 350 * MIB], 256: [3, 300 * MIB, 0, 100 * MIB, 350 * MIB]})
    monkeypatch.setattr(cf, "TOOK_SEED", {})
    monkeypatch.setattr(pool, "set_pass_prefix", c.prefix.append)
    monkeypatch.setattr(kvs, "set_pass_requests", c.staged.append)
    return c


# ---- a few rows ------------------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("rows", [(1,), (50,), (64,), (65,), (128,), (40, 40), (64, 64)])
def test_a_few_rows_go_without_a_decision(card, rows):
    srv = Server(*rows)
    assert srv.width() == 128 and srv.decided == 0 and srv.fit.rooms == []
    assert srv.fit.pass_rest == sum(rows) and srv.fit.last_width == 128 and srv.fit._pend is None
    assert card.prefix == [BIG] and [r for _p, r in card.staged[0]] == list(rows), "the pass knows its context and what it stages"


def test_the_width_is_those_rows_not_the_schedulers(card):
    """Whose beginning turns out to be gone reads 128 rows of it in this pass; the rest is sized."""
    srv = Server(50)
    assert srv.width(16384) == 128 and srv.width(64) == 64


@pytest.mark.parametrize("why", ["129 rows", "129 rows in two", "a prompt is half read", "pictures", "embeddings", "expert rows are lent", "they are on their way back", "a wide pass was not measured", "too few measured",
                                 "too few measured, up to 64", "beside the seats", "an episode is prepared", "the switch", "it cannot be told"])
def test_the_long_way(monkeypatch, card, why):
    srv = Server(*{"129 rows": (129,), "129 rows in two": (64, 65), "too few measured": (100,)}.get(why, (50,)))
    r = srv.s.waiting_queue[0]
    if why == "a prompt is half read":
        srv.s.chunked_req = AG.Req(AG.text(BIG + 60, 700_000))
        srv.s.chunked_req.prefix_indices = range(BIG)
    elif why == "pictures":
        r.multimodal_inputs = object()
    elif why == "embeddings":
        r.input_embeds = object()
    elif why == "expert rows are lent":
        card.transient = 1
    elif why == "they are on their way back":
        card.handback = object()
    elif why == "a wide pass was not measured":
        srv.fit.ran(129)
    elif why == "too few measured":
        cf.TOOK[128][0], cf.TOOK[256][0] = 1, 1
    elif why == "too few measured, up to 64":
        cf.SHORT_TOOK.popleft()
    elif why == "beside the seats":
        monkeypatch.setattr(pdc, "side_read_active", lambda: True)
    elif why == "an episode is prepared":
        monkeypatch.setattr(pf2b, "attempt_in_prep", lambda: True)
    elif why == "the switch":
        monkeypatch.setenv(H.SHORT_REST_ENV, "0")
    elif why == "it cannot be told":
        monkeypatch.setattr(cf, "short_rest_room", lambda: 1 / 0)
    assert srv.width() == 640 and srv.decided == 1, "sized as ever"
    assert sum(H.SHORT_REST["long_way"].values()) == (0 if why == "the switch" else 1)


def test_who_gets_no_seat_does_not_count(card):
    assert Server(50, 5000, seats=1).width() == 128
    srv = Server(50, 5000, seats=2)
    assert srv.width() == 640 and srv.decided == 1


@pytest.mark.parametrize("rows,need", [(50, 2 * 50 + 64), (100, 300 + 100 + 64)])
@pytest.mark.parametrize("taken", ["free", "floor", "mapup", "seats", "owed", "fill", "ahead", "stage"])
def test_it_fits_to_the_byte(card, rows, need, taken):
    """What such a pass takes lies free over the hard line, everything on its way to the card taken off."""
    for spare, quick in ((0, True), (1, False)):
        card.free, card.floor, card.mapup, card.seats, card.owed, card.fill, card.side = 400 + need, 400, 0, 0, 0, 0, (0, 0)
        if taken == "free":
            card.free -= spare
        else:
            card.free += 200
            now = 200 + spare
            card.side = (now, 0) if taken == "ahead" else (0, now) if taken == "stage" else (0, 0)
            if taken not in ("ahead", "stage"):
                setattr(card, taken, now + (400 if taken == "floor" else 0))
        srv = Server(rows)
        assert (srv.width() == 128) is quick, (taken, spare)


@pytest.mark.parametrize("bound,need", [("1", 234), ("0", 74)])
def test_cheap_passes_let_none_in_that_a_decision_would_not(monkeypatch, card, bound, need):
    """FORMHP-PRICE-LEAST, the Qwen's table: the passes of this run took 10 MiB, one of up to 128 rows took 550 in the starts before, and 316 stay free beside a pass for what it takes beyond its price. RED before: 74 MiB over
    the hard line let it in."""
    monkeypatch.setattr(rest, "_LEAST", dict(FC.QWEN_PASSES_LEAST))
    monkeypatch.setattr(rest, "carried_mib", lambda: 316.0)
    monkeypatch.setenv(cf.LEAST_ENV, bound)
    for upto in (128, 256):
        cf.TOOK[upto] = [3, 10 * MIB, 0, 0, 10 * MIB]
    for free, quick in ((400 + need, True), (400 + need - 1, False)):
        card.free = free
        assert (Server(100).width() == 128) is quick, free
    card.free = 400 + 2 * 50 + 64
    assert Server(50).width() == 128, "a pass in the decode window has its own price"


def test_the_most_a_pass_took_is_under_no_price(card):
    cf.TOOK[128] = [3, 100 * MIB, 0, 50 * MIB, 500 * MIB]
    assert cf.short_rest_bytes(100) == (500 + 64) * MIB


def test_short_ones_in_a_row_close_the_measurement_they_do_not_need(monkeypatch, card):
    closed = []
    monkeypatch.setattr(cf.PW, "close", closed.append)
    srv = Server(50)
    srv.fit.ran(100)
    srv.fit._watch = watch = object()
    assert srv.width() == 128 and closed == [watch] and srv.fit._last is None and srv.fit._watch is None
    srv.fit._last, srv.fit._watch = (640, 0, 6), watch                          # a decision whose pass did not come: it is still the next one's
    assert srv.width() == 128 and closed == [watch] and srv.fit._last == (640, 0, 6)


def test_the_line_says_how_often_and_who_went_the_long_way(card, caplog):
    caplog.set_level("INFO")
    srv = Server(50)
    card.transient = 1
    srv.width()
    card.transient = 0
    srv.width()
    line, = [r.getMessage() for r in caplog.records if "FORMHP-SHORT-REST n=1:" in r.getMessage()]
    assert "a pass of 50 rows takes 164 MiB at the most, the card has 1600 over its hard line" in line and "expert rows are lent 1" in line


def test_the_time_is_still_written_down(monkeypatch, card):
    said = []
    monkeypatch.setattr(pfgap, "span", lambda name, t0: said.append(name))
    Server(50).width()
    assert said == ["fit"]


# ---- more rows, where no pass is recorded ------------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def unrecorded(monkeypatch, card):
    from flliper.srt import formhp_pfgraph, formhp_short_room

    monkeypatch.setattr(formhp_pfgraph, "pfgraph_off_why", lambda: "this model's passes are not recorded")
    monkeypatch.setitem(cf.TOOK, 512, [3, 400 * MIB, 0, 100 * MIB, 450 * MIB])
    card.asked, card.warm = [], None

    def ask(rows, need):
        card.asked.append((rows, need))
        return None if card.warm is None else formhp_short_room.Ask(rows, need, *card.warm, 400.0)

    monkeypatch.setattr(formhp_short_room, "ask", ask), monkeypatch.setitem(formhp_short_room._OVER, "mib", 0.0)
    monkeypatch.setattr(H, "_lent_and_free_mib", lambda: card.free + card.lent)
    card.lent = 1000
    return card


@pytest.mark.parametrize("rows,width", [((50,), 128), ((128,), 128), ((129,), 256), ((178,), 256), ((100, 100), 256), ((256,), 256), ((257,), 512), ((178, 178, 150), 512), ((513,), None), ((400, 200), None)])
def test_where_no_pass_is_recorded_more_rows_do(unrecorded, rows, width):
    """A question of 178 tokens waited 21 ms for a width that was all of it in the end. RED before: more than 128 were sized as ever."""
    srv = Server(*rows)
    assert srv.width() == (width or 640) and srv.decided == (width is None)
    if width:
        assert srv.fit.pass_rest == sum(rows) and srv.fit.last_width == width


def test_where_passes_are_recorded_the_narrowest_widths_stay(monkeypatch, card):
    from flliper.srt import formhp_pfgraph

    monkeypatch.setattr(formhp_pfgraph, "pfgraph_off_why", lambda: None)
    assert Server(129).width() == 640 and Server(128).width() == 128


@pytest.mark.parametrize("free,warm,lent,quick", [(400 + 464, None, 0, True), (400 + 463, None, 999, False), (400 + 70, (70.0, 400.0), 394, True), (400 + 70, (70.0, 400.0), 393, False), (400 + 69, (70.0, 400.0), 999, False),
                                                  (400 + 100, (70.0, 0.0), 999, False)])
def test_what_lies_in_the_cache_counts(unrecorded, free, warm, lent, quick):
    """(464 MiB for up to 256 rows.) The card is full of experts beside an answer; the passes before left what this one takes in torch's cache, and the driver has to give the rest of it. Nothing there: all of it. ``lent``: if somebody
    takes the cache before the pass is launched, lent rows have to give what is missing then (test_formhp_short_room_1225 plays that)."""
    unrecorded.free, unrecorded.warm, unrecorded.lent = free, warm, lent
    srv = Server(178)
    assert (srv.width() == 256) is quick and unrecorded.asked == ([] if free == 400 + 464 else [(178, 464.0)])
    unrecorded.free, unrecorded.warm, before = 400, (0.0, 400.0), len(unrecorded.asked)
    assert Server(100).width() == 640 and len(unrecorded.asked) == before                          # (up to 128 rows: as before)


def test_what_such_passes_took_beyond_their_price_is_on_top(unrecorded, monkeypatch):
    """The look at the launch has it on top: here, too, whether the driver gives all of it or lent rows would have to. RED before: 463 + 400 MiB were enough for a pass that was going to be asked 30 more."""
    from flliper.srt import formhp_short_room

    monkeypatch.setitem(formhp_short_room._OVER, "mib", 30.0)
    for free, warm, lent, quick in ((400 + 494, None, 0, True), (400 + 493, None, 0, False), (400 + 100, (100.0, 400.0), 394, True), (400 + 100, (100.0, 400.0), 393, False)):
        unrecorded.free, unrecorded.warm, unrecorded.lent = free, warm, lent
        assert (Server(178).width() == 256) is quick, (free, lent)


@pytest.mark.parametrize("rows,peers,width", [(178, 178, 256), (178, 177, 640), (300, 256, 640), (100, 64, 128)])
def test_a_partner_card_that_carries_fewer_is_asked(unrecorded, rows, peers, width):
    """The long way asks every partner card what it carries, so whoever reads more than 128 rows without it does as well. RED before: only this card was asked."""
    srv = Server(rows)
    srv.fit.peers = peers
    assert srv.width() == width and srv.fit.peers_asked == ([rows] if rows > 128 else [])


def test_every_so_often_one_is_measured(unrecorded):
    """The price of the others comes from it. It is taken down in front of the next question, which goes without a decision all the same. RED without that: every pass behind it was sized because the last one was."""
    decided = []
    srv = Server(178)
    for i in range(1, 2 * H.SHORT_REST_ANEW + 3):
        was = srv.decided
        srv.width()
        if srv.decided > was:
            decided.append(i)
            srv.fit.ran(178)
    assert decided == [H.SHORT_REST_ANEW, 2 * H.SHORT_REST_ANEW] and len(srv.fit.measured) == 2
    srv.fit.ran(178)
    srv.fit.measure_now = lambda ct: False                                                         # (its pass has not run)
    assert srv.width() == 640


# ---- the wide pass before ------------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("state,beside,measured", [("nobody", False, True), ("the C++ rounds", True, True), ("the first round behind the pass", False, False), ("somebody decodes", False, False), ("somebody waits", True, False),
                                                   ("a prompt is half read", True, False), ("a narrow pass", False, False), ("measured already", False, False), ("the switch", False, False)])
def test_a_wide_pass_is_measured_while_nobody_waits(monkeypatch, card, state, beside, measured):
    srv = Server(*((50,) if state == "somebody waits" else ()))
    srv.s.running_batch, srv.s.last_batch = types.SimpleNamespace(reqs=[object()] if state in ("the C++ rounds", "somebody decodes") else []), None
    srv.fit.ran(128 if state == "a narrow pass" else 129)
    if state == "the first round behind the pass":
        srv.s.last_batch = object()
    elif state == "a prompt is half read":
        srv.s.chunked_req = object()
    elif state == "measured already":
        srv.fit._last = None
    elif state == "the switch":
        monkeypatch.setenv(H.SHORT_REST_ENV, "0")
    assert H.measure_ahead(srv.s, beside_run=beside) is measured and srv.fit.measured == ([srv.s.forward_ct] if measured else [])
    assert H.measure_ahead(srv.s, beside_run=beside) is False, "once"


def test_then_the_next_question_goes_without_a_decision(card):
    srv = Server()
    srv.s.running_batch = types.SimpleNamespace(reqs=[object()])
    srv.fit.ran(4096)
    H.measure_ahead(srv.s, beside_run=True)
    srv.comes(AG.Req(AG.text(BIG + 50, 500_000)))
    assert srv.width() == 128 and srv.decided == 0


def _learnt(monkeypatch, ahead):
    """The real sizing object behind a pass of 4 096 rows that took 1 500 MiB, measured ahead or by the next decision's own first step; then that step once more. -> all it knows"""
    import torch

    peaks = {"alloc": 1900 * MIB, "res": 2500 * MIB}
    monkeypatch.setattr(cf.ChunkFit, "_peaks", staticmethod(lambda t, w: (peaks["alloc"], peaks["res"])))
    fit = cf.ChunkFit(16384, 64)
    fit._last, fit._ran, fit._ran_reqs = (4096, 1000 * MIB, 5), (6, 4096), 1
    fit._res0 = fit._watch_res0 = 1000 * MIB
    srv = types.SimpleNamespace(_formhp_chunk_fit=fit, waiting_queue=[], chunked_req=None, last_batch=None, running_batch=None, forward_ct=6)
    if ahead:
        assert H.measure_ahead(srv) is True and fit._last is None
        peaks.update(alloc=9000 * MIB, res=9000 * MIB)                            # whatever runs until the next question: it is not that pass's any more
    assert fit._collect(torch, 9) is not False
    return {k: v for k, v in vars(fit).items() if k != "clock"}


def test_measured_ahead_it_teaches_the_same(monkeypatch):
    ahead, then = _learnt(monkeypatch, True), _learnt(monkeypatch, False)
    assert ahead["sample"] == (4096, 1500 * MIB) and ahead["_good"][0] == 4096
    assert {k: (ahead[k], then[k]) for k in then if ahead[k] != then[k]} == {}


def test_a_measurement_that_fails_is_the_next_sizings(monkeypatch, card, caplog):
    srv = Server()
    srv.s.running_batch = None
    srv.fit.ran(4096)
    monkeypatch.setattr(srv.fit, "measure_now", lambda ct: 1 / 0)
    assert H.measure_ahead(srv.s) is False and H.measure_ahead(srv.s) is False and srv.fit._last is not None
    assert len([r for r in caplog.records if "could not measure the last pass ahead" in r.getMessage()]) == 1


def test_no_server_without_a_sizing_object_is_asked():
    assert H.measure_ahead(types.SimpleNamespace()) is False


def test_where_it_is_asked():
    """Beside the C++ rounds between a turn of them and the sleep; at rest in both forms of the round tick."""
    from flliper.srt.managers import scheduler as sch

    loop = inspect.getsource(sch.Scheduler.event_loop_overlap)
    assert loop.index("_cxxrun_sched.loop_step(self") < loop.index("_formhp_hooks.measure_ahead(self, beside_run=True)") < loop.index("_cxxrun_sched.park(self)")
    for fn in (H.round_tick, H._round_tick_bound):
        calls = [n for n in ast.walk(ast.parse(inspect.getsource(fn))) if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "measure_ahead"]
        assert len(calls) == 1 and not calls[0].keywords
