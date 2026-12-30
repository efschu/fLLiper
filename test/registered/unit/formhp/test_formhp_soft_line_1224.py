# SPDX-License-Identifier: Apache-2.0
"""qwen-1224 (pd-v100, FORMHP-SOFT-LINE): the ~1 GB of the plan line is where the card stands at rest, never a gate beside a pass whose price is known. Start 16 (74b8a40c1e), 24.12.2026,
one conversation, 17 questions of 71 to 851 new tokens in four arms (the room of the next small pass kept free / not / not / kept):

    arm 1  kept      127 levels   1 705 MiB at the planning    7 of 17 questions had the 5090 lend expert rows first (all from 438 rows on), 200 ms each on the scheduler's thread
    arm 2  not kept  135 levels     769 MiB                   17 of 17
    arm 3  not kept  126 levels   1 848 MiB                    0 of 17
    arm 4  kept      129 levels   1 510 MiB                   17 of 17

Arms 1 and 4 had the bytes (609 to 1 066 needed); the search kept the gigabyte beside the pass. Here: the REAL width decision, room decision, household and ceiling over a card that is a sum."""
from __future__ import annotations

import inspect
import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest
import torch

import test_formhp_kv_elastic_1026 as KT
from flliper.srt import formhp_chunk_fit as CF
from flliper.srt import formhp_kv_elastic as KE
from flliper.srt import formhp_pdconc as PDC
from flliper.srt import formhp_pfpool as PP
from flliper.srt import formhp_plan as FP
from flliper.srt import formhp_vram_haus as VH
from flliper.srt.pdflip import d_seat_vram as V
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")
MIB, LV, PLAN, TOP = 1 << 20, 126, 101, 160                       # MiB a level (two layers of 63), the plan's levels, the virtual rows' end
SLOT = 766                                                        # MiB: what the first row of every layer maps -- the step the household lends in
QUESTIONS = (79, 283, 815, 143, 443, 487, 824, 322, 99, 306, 145, 442, 832, 850, 113, 314, 478)       # arm 2's


def price(rows):
    """The planner's price of the start: 473 MiB for 88 rows, 735 for 716, 1 044 for 1 024 (the item); up to 64 rows run in the decode's window."""
    return 84.0 if int(rows) <= 64 else 420.0 + 0.61 * int(rows)


class Card:
    """The 5090 as a sum: what stands beside the experts' rows, the rows, the pass that runs."""

    def __init__(self, levels, at_planning):
        self.level = levels
        self.beside = 0.0
        self.beside = self.free() - at_planning                   # everything else, booked or taken

    def free(self):
        return 32111.0 - self.level * LV - self.beside


class Arena(KE.ArenaRows):
    def mapped(self, k):
        return SLOT * MIB if int(k) == 1 else super().mapped(k)


class Elastic:
    """The arena's arithmetic, the loan and the ceiling are the real ones; pages move at once."""

    k_for, k_at, keep_lent = KE.HostKvElastic.k_for, KE.HostKvElastic.k_at, KE.HostKvElastic.keep_lent
    level_mib, room_rows_mib = KE.HostKvElastic.level_mib, KE.HostKvElastic.room_rows_mib

    def __init__(self, card):
        g = 2 * MIB
        self.arena = Arena([KE._RowTensor(l, "w13", 0x10000000000 * (l + 1), V.RowTensorGeom(f"L{l}.w13", PLAN, TOP, LV // 2 * MIB, TOP * LV // 2 * MIB), True) for l in range(2)], PLAN, g, KT.FakeSpans())
        self.card, self.transient, self.kv, self.gdn, self.tokens, self.boot_tokens, self._k_cache = card, 0, None, None, 0, 0, {}
        self.surplus = {"shrinks": 0, "given_mib": 0.0, "grows": 0, "grown_mib": 0.0, "refused": 0}
        self.room_owed, self.room_wait, self._handback, self.loans, self.away = False, None, None, [], 0
        self.arena.set_k_cap(card.level)
        self.k = card.level
        self.arena.rows_on = card.level

    def refresh_ladder(self):
        pass

    def mapup_busy(self):
        return None

    def levels_without_a_place(self):
        return 0

    def ceiling_room_mib(self):
        return (self.arena.k_max - self.arena.k_cap) * LV

    def _stand(self):
        self.k = self.card.level = self.arena.rows_on = self.k_for(self.tokens)

    def set_transient(self, n):
        if int(n) > self.transient:
            self.loans.append(int(n) // MIB)
        self.transient = int(n)
        self._stand()
        return types.SimpleNamespace(ms=0.0, note="")

    def give_back_fit(self, want, budget):
        return int(want) if budget >= self.transient - int(want) else self.transient

    def grow_ceiling(self, mib):
        n = min(int(mib // LV), self.arena.k_max - self.arena.k_cap)
        if n <= 0:
            return 0.0, "under one level"
        self.arena.set_k_cap(self.arena.k_cap + n)
        self._k_cache.clear()
        self._stand()
        return float(n * LV), f"+{n}"

    def shrink_ceiling(self, mib):
        n = min(int(-(-mib // LV)), self.arena.k_cap - PLAN)
        self.arena.set_k_cap(self.arena.k_cap - n)
        self._k_cache.clear()
        self._stand()
        return float(n * LV), f"-{n}"


class Like(types.ModuleType):
    """A module with some names of our own; every other one is the real module's (what the planner loads on its way loads as ever)."""

    def __init__(self, real, **own):
        super().__init__(real.__name__)
        self.__dict__.update(own, _real=real)

    def __getattr__(self, name):
        return getattr(self.__dict__["_real"], name)


class World:
    def __init__(self, monkeypatch, levels, at_planning, price_of=price, cache=0.0):
        """``cache`` = what of the bytes at the planning torch holds (a pass takes them, the driver does not count them as free)."""
        self.card, self.price_of, self.cache = Card(levels, at_planning - cache), price_of, cache
        self.ex = Elastic(self.card)
        cuda = Like(torch.cuda, is_available=lambda: True, synchronize=lambda *a: None, empty_cache=lambda: None, mem_get_info=lambda *a, **k: (int(self.card.free() * MIB), 32111 * MIB),
                    memory_reserved=lambda *a, **k: int(cache * MIB), memory_allocated=lambda *a, **k: 0, max_memory_allocated=lambda *a, **k: 0, max_memory_reserved=lambda *a, **k: 0,
                    reset_peak_memory_stats=lambda *a, **k: None, memory_stats=lambda *a, **k: {}, memory_snapshot=lambda *a, **k: [], current_device=lambda: 0,
                    current_stream=lambda *a: types.SimpleNamespace(cuda_stream=0))
        monkeypatch.setitem(sys.modules, "torch", Like(torch, cuda=cuda))
        VH.reset_for_tests()
        VH.arm(0, 32607.0, plan_line_mib=1024.0, hard_floor_mib=400.0)
        VH.BOSS.surplus_exec = self.ex
        monkeypatch.setattr(KE, "installed", lambda: self.ex)
        for name, value in dict(_effective_raw=lambda r, *a, **k: int(price_of(r) * MIB), _kv_staging=lambda r: 0, _pool_credit=lambda r: 0, fill_transient_bytes=lambda: 0, side_transient_bytes=lambda: (0, 0),
                                user_reserve_bytes=lambda: 0, lend_keep_oom_step_mib=lambda: 0, cache_trim_line_bytes=lambda: 0, graph_private_free_bytes=lambda: 0, _host_general_cache=lambda: 0,
                                room_min_saved_chunks=lambda: 1,                          # (measured at the device: one pass by itself costs more than a loan)
                                resident_cache_free_bytes=lambda *a, **k: 0, _drvroom_line_bytes=lambda: 400 * MIB, room_linger_s=lambda: 0.0, _segments_snapshot=lambda: ([], "fast"),
                                handback_keep_bytes=lambda gc: (400 * MIB, 400 * MIB, 0)).items():
            monkeypatch.setattr(CF, name, value)
        for name in ("tier_transient_excess_bytes", "cold_group_batch_bytes"):
            monkeypatch.setattr(FP, name, lambda rows: 0)                                 # (terms of the plan's price: they import what a card would have loaded, again and again)
        monkeypatch.setattr(CF, "need_bytes", lambda r, *a, **k: int(price_of(r) * MIB))
        monkeypatch.setattr(CF.PW, "open_watch", lambda *a, **k: None, raising=False)
        monkeypatch.setattr(PDC, "room_cap_bytes", lambda *a, **k: None)
        monkeypatch.setattr(PP, "on", lambda: False)
        monkeypatch.setattr(PP, "pinned_general_bytes", lambda *a, **k: 0)
        self.fit = CF.ChunkFit(16384, 64)
        self.fit.sample = (14784, int(price_of(14784) * MIB))
        CF._ACTIVE_FIT[:] = [self.fit]
        self.lowest, self.n = 1e9, 0

    def ask(self, *rows):
        """One question (or several at once) as ``chunk_fit_width`` takes them: width, room, the width again where a loan came, the pass, everything back, the household's event. -> (widths, MiB lent in front)"""
        f, rest, widths, before = self.fit, list(rows), [], len(self.ex.loans)
        while rest:
            self.n += 1
            whole = sum(-(-r // 64) * 64 for r in rest)
            f.pass_rest = whole if len(rest) > 1 else rest[0]
            w = f.decide(self.n, first_rem=rest[0], more_waiting=len(rest) > 1)
            f.room(w, f.pass_rest, decode_live=False, long_queued=False, first_rem=rest[0])
            if f.last_room_grow:
                w = f.decide(self.n, first_rem=rest[0], more_waiting=len(rest) > 1)
            widths.append(w)
            left, took = w, 0
            while rest and left > 0:
                n = min(rest[0], left)
                rest[0] -= n
                left -= -(-n // 64) * 64
                took += n
                if rest[0] == 0:
                    rest.pop(0)
            self.lowest = min(self.lowest, self.card.free() + self.cache - self.price_of(took))
            f._pend = None
        f.room(f.cap, 0, decode_live=False, long_queued=False)
        if len(self.ex.loans) > before:
            VH.BOSS.surplus_event("handback-closed")
        assert self.ex.transient == 0 and self.lowest >= 400.0 - 1e-6                    # whatever is asked: the loan is back, the pass stayed over the hard line
        return widths, self.ex.loans[before:]


@pytest.fixture(autouse=True)
def _as_the_operation(monkeypatch):
    for k in (CF.SMALL_PASS_ROOM_ENV, CF.SOFT_LINE_ENV, "FLLIPER_FORMHP_CHUNK_PLAN_LINE_MIB", "FLLIPER_FORMHP_LEND_KEEP_OOM_STEP_MIB"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMHAUS", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_REFILL_HARD_LINE", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMLEDGER", "0")
    monkeypatch.setenv("FLLIPER_FORMHP_CHUNK_WHOLE_REST", "0")             # (this model's row in formhp_model_switches; the 422B takes a rest whole beside the plan line)
    CF.PASS_LESS.update(n=0, low_mib=None)
    yield
    CF._ACTIVE_FIT[:] = []
    VH.reset_for_tests()


def _arm(monkeypatch, levels, free, item, soft="1", cache=0.0, questions=QUESTIONS):
    monkeypatch.setenv(CF.SMALL_PASS_ROOM_ENV, item)
    monkeypatch.setenv(CF.SOFT_LINE_ENV, soft)
    w = World(monkeypatch, levels, free, cache=cache)
    got = [w.ask(q) for q in questions]
    return w, [q for q, (_w, loans) in zip(questions, got) if loans], [q for q, (widths, _l) in zip(questions, got) if len(widths) == 1]


@pytest.mark.parametrize("levels,free,cache,measured", [(127, 1705.0, 240.0, [q for q in QUESTIONS if q > 384]), (129, 1510.0, 100.0, list(QUESTIONS))])
def test_arms_1_and_4_the_bytes_are_there_nobody_lends_for_the_gigabyte(monkeypatch, levels, free, cache, measured):
    with monkeypatch.context() as m:
        m.setattr(VH.Hauptverteiler, "room_back_keeps", lambda self, ex: 0.0)
        _w, lent, _one = _arm(m, levels, free, "auto", soft="0", cache=cache)
    assert lent == measured                                                               # as start 16 did it: from 438 rows on, and everybody
    w, lent, one = _arm(monkeypatch, levels, free, "auto", cache=cache)
    assert lent == [] and tuple(one) == QUESTIONS and w.card.level == levels              # one pass each, no expert leaves the 5090
    assert CF.PASS_LESS["n"] >= len(measured) and 400.0 <= w.lowest < 1024.0              # .. and the pass goes under the plan line, never under the hard one


def test_arm_2_the_experts_stand_too_high_the_first_loan_leaves_the_room_there(monkeypatch):
    w, lent, _one = _arm(monkeypatch, 135, 769.0, "0")
    assert tuple(lent) == QUESTIONS and w.card.level == 137                                # no room kept: every question lends, and they stand as high as before again
    w, lent, one = _arm(monkeypatch, 135, 769.0, "auto")
    over, item = w.card.free() - 400.0, CF.small_pass_room_mib()
    assert lent == [79] and tuple(one) == QUESTIONS                                        # with the item: the first one leaves it there, everybody behind it finds it
    assert item <= over < item + LV and w.card.level == 135 - 6
    for _ in range(3):
        VH.BOSS.surplus_event("pass_end")
    assert w.card.level == 135 - 6                                                         # and the household's event does not undo it


def test_arm_3_a_card_with_room(monkeypatch):
    w, lent, one = _arm(monkeypatch, 126, 1848.0, "auto")
    assert lent == [] and tuple(one) == QUESTIONS and 126 <= w.card.level <= 129 and w.card.free() - 400.0 >= CF.small_pass_room_mib()      # the experts take what is over the item, no more


def test_the_line_named_the_room_that_stayed(monkeypatch):
    VH._LOG.keep_lines = 300
    w, _lent, _one = _arm(monkeypatch, 135, 769.0, "auto")
    text = "\n".join(VH._LOG.lines)
    assert "quelle=room-back entscheidung=bleibt frei" in text and f"k_cap={w.ex.arena.k_cap}" in text


@pytest.mark.parametrize("why", ["a seat waits", "a seat is being mapped", "a map-up runs", "off", "no home on a partner card"])
def test_the_whole_loan_goes_back_where_somebody_else_comes_first(monkeypatch, why):
    monkeypatch.setenv(CF.SMALL_PASS_ROOM_ENV, "0" if why == "off" else "auto")
    w = World(monkeypatch, 135, 769.0)
    if why == "a seat waits": monkeypatch.setattr(VH.BOSS, "seat_waiting", lambda: True)
    if why == "a seat is being mapped": monkeypatch.setattr(VH.BOSS, "seat_serving", lambda: True)
    if why == "a map-up runs": w.ex.mapup_busy = lambda: "a map-up runs"
    if why == "no home on a partner card": w.ex.levels_without_a_place = lambda: 40
    w.ask(602)
    assert w.ex.arena.k_cap >= 135


def test_what_a_loan_keeps_moves_no_page_and_something_always_goes_back(monkeypatch):
    w = World(monkeypatch, 135, 769.0)
    ex = w.ex
    ex.set_transient(5 * LV * MIB)
    k = ex.k
    mapped = ex.arena.mapped(k)
    assert k == 130 and ex.keep_lent(3) == pytest.approx(3 * LV, abs=3) and ex.arena.k_cap == 132 and ex.k == k == ex.k_for(0) and ex.arena.mapped(ex.k) == mapped
    assert ex.keep_lent(9) == pytest.approx(LV, abs=3) and 0 < ex.transient <= (LV + 3) * MIB                          # the last level goes back: its end closes the hand-back
    ex.set_transient(0)
    assert ex.k == 131 == ex.arena.k_cap
    ex.set_transient(4 * LV * MIB)
    monkeypatch.setattr(ex.arena, "alias_held_bytes", lambda: 3 * LV * MIB)                # the loan's lowest levels are the pass pool's: the driver does not have them
    assert ex.keep_lent(3) == 0.0 and ex.arena.k_cap == 131
    ex.arena.set_k_cap(PLAN)
    assert ex.keep_lent(3) == 0.0                                                          # never under the plan


# ---- long prompts, several at once ------------------------------------------------------------------------------------------------------------------------------------------------------------------
def test_a_long_prompt_takes_the_width_that_saves_a_pass_and_no_more(monkeypatch):
    line = lambda r: 300.0 + 0.25 * r                                                      # noqa: E731
    w = World(monkeypatch, 130, 300 + 0.25 * 11264 + 1024, price_of=line)                 # 11 264 rows over the plan line, 13 760 over the hard one
    f, avail = w.fit, int(w.card.free() * MIB)
    f._avail, f._hard_b, hull = avail, avail - 400 * MIB, f.demand_fit()
    assert f._pass_less(11264, 60000, avail, hull)[0] == 12032                             # five passes instead of six: a fifth of the rest each, not the widest
    assert f._pass_less(11264, 56000, avail, hull) == (11264, "")                          # five either way: the gigabyte stays
    assert f._pass_less(11264, 11000, avail, hull) == (11264, "")                          # it fits already
    f.sample, f.demand_points = (8192, 1), []
    assert f._pass_less(11264, 60000, avail, hull)[0] == 12032                             # nobody measured a pass that wide: what a price ever missed stays free (main-1224, test_formhp_soft_line_rest_1224)
    monkeypatch.setenv(CF.SOFT_REST_ENV, "0")
    assert f._pass_less(11264, 60000, avail, hull) == (11264, "")                          # .. without that the line stays
    f.demand_points = [(12288, 1)]
    assert f._pass_less(11264, 60000, avail, hull)[0] == 12032
    monkeypatch.setenv(CF.SOFT_LINE_ENV, "0")
    assert f._pass_less(11264, 60000, avail, hull) == (11264, "")


def test_several_questions_go_in_one_pass_at_the_dearer_price(monkeypatch):
    w = World(monkeypatch, 127, 1705.0)
    widths, loans = w.ask(120, 60, 200, 90)                                                # 576 rows in pages
    assert widths == [576] and loans == []
    f, avail = w.fit, int(w.card.free() * MIB)
    f._avail, f._hard_b, hull = avail, int(1.1 * price(576) * MIB), f.demand_fit()
    f.pass_rest = 576
    assert f._pass_less(448, 120, avail, hull) == (448, "")                                # 1.1 x the price of one request's rows does not carry four of them ..
    f.pass_rest = 0
    assert f._pass_less(448, 570, avail, hull)[0] == 576                                   # .. one request's it does


@pytest.mark.parametrize("what", ["the card", "the caller's budget"])
def test_never_past_the_hard_line(monkeypatch, what):
    w = World(monkeypatch, 127, 1705.0)
    f, need = w.fit, price(960)
    avail = int((400 + need + (-1 if what == "the card" else 500)) * MIB)
    f._avail, f._hard_b = avail, int((need - 1) * MIB) if what != "the card" else 1 << 60
    assert f._pass_less(512, 902, avail, f.demand_fit()) == (512, "")                      # (two passes it is, whatever the width)
    f._hard_b, avail = 1 << 60, int((401 + need) * MIB)
    assert f._pass_less(512, 902, avail, f.demand_fit())[0] == 960


def test_no_price_no_width(monkeypatch):
    w = World(monkeypatch, 127, 1705.0)
    monkeypatch.setattr(w.fit, "_need_fn", lambda *a, **k: 1 / 0)
    assert w.fit._pass_less(448, 902, 1 << 40, None) == (448, "")


# ---- the other three places -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def test_a_loan_asks_for_what_is_missing_at_the_hard_line(monkeypatch):
    """Place 3: what is lent in front of a pass."""
    lent = {}
    for soft in ("0", "1"):
        monkeypatch.setenv(CF.SOFT_LINE_ENV, soft)
        _widths, loans = World(monkeypatch, 135, 1000.0).ask(914)
        lent[soft] = loans[0]
    assert lent == {"0": 2 * SLOT, "1": SLOT}                                             # 1 006 needed, 1 000 there: 406 are missing over the hard line, 1 030 with the gigabyte


def test_a_short_request_joins_down_to_the_hard_line(monkeypatch):
    """Place 2: a request joins another one's pass where the pass of both fits the hard line."""
    from flliper.srt import formhp_scheduler_hooks as H

    w = World(monkeypatch, 127, 1705.0)
    f = w.fit
    f.decide(1, first_rem=300, more_waiting=True)
    f._avail, f._hard_b = int(1300 * MIB), int(900 * MIB)
    f._pf_used = {512: (1, "replay")}
    f._pf_ctx = types.SimpleNamespace(graph=lambda r: (1 * MIB, "replay"))
    src = inspect.getsource(H._join_breaks_graph_price)
    assert "fit._over_hard() if _CF.soft_line_on()" in src
    assert f._over_hard() == 900 * MIB and price(512) * MIB <= f._over_hard()              # (against the plan line it would be 276 MiB: it waited)


def test_the_kept_pool_does_not_go_for_the_plan_line():
    """Place 4."""
    src = inspect.getsource(CF.ChunkFit._drop_option)
    assert "keep_fits = int(self._need_fn(hull)(int(rows))) <= (self._over_hard(avail) if self._soft_line(int(rows))" in src


def test_the_decision_asks_behind_the_streams_reach_and_knows_what_waits():
    from flliper.srt import formhp_scheduler_hooks as H

    src = inspect.getsource(CF.ChunkFit.decide)
    i = src.index("rows, c1_note = self._pass_less(int(rows), first_rem, int(avail), hull, c1_note)")
    assert src.rindex("self._avail = avail", 0, i) < src.index("self._hard_b = int(hard_b)") < i < src.index("priced_rows = int(rows)", i) < src.index("self._price_guard(rows, priced_rows, avail, hull)", i)
    src = inspect.getsource(H.chunk_fit_width)
    assert src.index("_rem = room_rest_sum(self, _rem, _rem_sum)") < src.index("fit.pass_rest = int(_rem)") < src.index("chunked_prefill_size = fit.decide(")


def test_the_lowest_is_said_once_and_only_under_the_plan_line(monkeypatch, caplog):
    f = CF.ChunkFit(16384, 64)
    f._free0 = 2000 * MIB
    with caplog.at_level("INFO"):
        f._note_low(512, 900 * MIB)
        assert CF.PASS_LESS["low_mib"] is None
        f._note_low(512, 1400 * MIB)
        f._note_low(512, 1390 * MIB)
        f._note_low(512, 1405 * MIB)
        f._note_low(960, 1500 * MIB)
    said = [r.getMessage() for r in caplog.records if "FORMHP-SOFT-LINE" in r.getMessage()]
    assert len(said) == 2 and "600 MiB free inside a pass of 512 rows" in said[0] and "500 MiB free inside a pass of 960 rows" in said[1] and CF.PASS_LESS["low_mib"] == 500


def test_the_switch(monkeypatch):
    from flliper.srt.environ import envs
    from flliper.srt.formhp_pf2b_switches import NAMES

    assert CF.SOFT_LINE_ENV in NAMES and envs.FLLIPER_FORMHP_SOFT_LINE.get() is True and CF.soft_line_on()
    monkeypatch.setenv(CF.SOFT_LINE_ENV, "0")
    assert CF.soft_rest_on() and not CF.soft_line_on() and CF.ChunkFit(16384, 64)._soft_rows() == 0
