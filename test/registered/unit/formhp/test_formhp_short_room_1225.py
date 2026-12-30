# SPDX-License-Identifier: Apache-2.0
"""nemochonk-422b-1225 FORMHP-SHORT-ROOM: lent expert rows go back in front of a short prompt pass only for what the card lacks for it.

Device (422B, short questions of several sessions): 218 ms of give-back in the mean in front of 10 of 29 short passes, 6 of them for passes that then took nothing of the driver. CPU only, plain pytest.
"""

from __future__ import annotations

import collections
import os
import random
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest

sys.path.insert(0, os.path.dirname(__file__))

from flliper.srt import formhp_chunk_fit as CF
from flliper.srt import formhp_lend_rows as LR
from flliper.srt import formhp_pfpool as PP
from flliper.srt import formhp_scheduler_hooks as SH
from flliper.srt import formhp_short_room as SR
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

HOST, PEER, MIB = 0, 1, 1 << 20
LEVEL, POST, STAGE = 285, 3160, 78                      # MiB: a level of the 422B (36 layers x one expert), the post a decode's room was measured at, one layer's K/V of a 130 000 token prefix


class _Arena:
    """One layer, 20 boot rows, 11 lent levels at most."""

    def __init__(self):
        self.elastic, self.slots_boot, self.k_max, self.rows_on, self.plan_gen, self.layer_va = True, 20, 31, 20, 0, {0: 11}
        self.tensors = [types.SimpleNamespace(elastic=True, layer=0, geom=types.SimpleNamespace(row_bytes=LEVEL * MIB))]

    def rows_of(self, _l, k):
        return max(20, min(int(k), 31))

    def mapped_rows(self, _l):
        return self.rows_on

    def set_k_cap(self, _k):
        return 0

    def set_rows(self, k):
        self.rows_on = int(k)
        return 0


class World:
    """A card, torch's cache on it, the installed lend, an exchange that commits when it is advanced. MiB everywhere; the prices are the test's."""

    def __init__(self, monkeypatch, tmp_path, *, card=5000.0, levels=11):
        self.card, self.reserved, self.live, self.freed, self.in_cache, self.low, self.back = card, 780.0, 0.0, 0.0, 0.0, 1e9, 0
        self.job, self.state, self.IDLE, self.executor, self._n, self._e = None, "idle", "idle", None, 7, 100
        self.reading, self.now = {"id": 0}, 1000.0
        LR.reset_for_tests()
        SR.reset_for_tests()
        monkeypatch.delenv(SR.ENV, raising=False)
        monkeypatch.setenv(LR.HOLD_ENV, str(tmp_path / "no.hold"))
        monkeypatch.setenv(LR.REST_ENV, "0")            # as the 422B starts (formhp_model_switches)
        monkeypatch.setattr(LR, "_mono", lambda: self.now)
        monkeypatch.setattr(LR, "_kept_pool_mib", lambda: 0.0)
        monkeypatch.setattr(LR, "_kv_index_idle_mib", lambda: 0.0)
        monkeypatch.setattr(LR, "_running_pass_mib", lambda: 0.0)
        monkeypatch.setattr(LR, "driver_free_mib", self.free)
        monkeypatch.setattr(CF, "lend_keep_oom_step_mib", lambda: 0)
        monkeypatch.setattr(CF, "side_transient_bytes", lambda: (0, 256 * MIB))
        monkeypatch.setattr(CF, "_kv_staging", lambda rows: STAGE * MIB)
        monkeypatch.setattr(PP, "small_pass_reading", lambda: dict(self.reading) if self.reading["id"] else None)
        monkeypatch.setattr(PP, "pool_pass_rows", lambda rows: int(rows) >= 1024)
        monkeypatch.setattr(SR, "cache_stats", lambda: (int(self.reserved * MIB), int(self.live * MIB), int(self.freed * MIB)))
        monkeypatch.setattr(SH, "_armed_exchange_driver", lambda: self)
        self.z = LR.LendRows(_Arena(), pass_post_mib=float(POST))
        LR._INSTALLED["lend"] = self.z
        self.grow(levels)

    def free(self):
        return self.card - self.reserved - self.z.lent_levels() * LEVEL

    def grow(self, levels):
        assert self.z.grow(levels) == 0 and self.z.lent_levels() == levels
        self.fill()

    def fill(self):
        taken = set(self.z.lent_row.get(0, {}).values())
        for row in range(20, 20 + self.z.lent_levels()):
            if row not in taken:
                self._e += 1
                self.z.note_moves([(0, self._e, PEER, 1000 + self._e, HOST, row)])

    # the exchange's face
    def bufswap_flip(self, mv):
        self._flip, self._n = list(mv), self._n + 1
        self.job = types.SimpleNamespace(id=self._n)
        return True

    def idle_tick(self, **_k):
        if self.job is not None:
            self.z.note_moves([(l, e, HOST, self.z.lent_row.get(l, {}).get(e, -1), tr, row) for l, e, _h, _r, tr, row in self._flip])
            self.job = None

    # one prompt pass: the queue's tick prices it, the decision holds it, the hook makes room, it runs
    def run(self, rows, price, holds, *, swell=0.0):
        """``price`` = the chunk fit's (with the staging), ``holds`` = what the pass holds at its highest point, ``swell`` = what the allocator takes beyond it."""
        self.now += 5.0
        before = self.z.lent_levels()
        LR.tick(self, prefill_waits=True, need_mib=price, **SH._short(rows, price))
        self.idle_tick()
        SR.note_decided(rows, price)
        short = SH._short(None, price)
        LR.note_extend(price, **short)
        LR.before_prefill(self, poll=self.idle_tick, need_mib=price, **short)
        self.back += before - self.z.lent_levels()
        took = max(0.0, holds + swell - self.in_cache)
        res0 = self.reserved
        self.reserved += took
        self.in_cache = max(self.in_cache, holds + swell)
        self.low = min(self.low, self.free())
        self.reading = {"id": self.reading["id"] + 1, "rows": rows, "peak_alloc": int((self.live + holds) * MIB), "base_alloc": int(self.live * MIB), "peak_res": int(self.reserved * MIB),
                        "base_res": int(res0 * MIB), "staged": STAGE * MIB, "freed": int(self.freed * MIB), "live": int(self.live * MIB)}
        self.fill()
        return before - self.z.lent_levels(), took

    def give_the_cache_back(self):
        self.reserved, self.freed, self.in_cache = self.reserved - self.in_cache, self.freed + self.in_cache, 0.0


@pytest.fixture
def world(monkeypatch, tmp_path):
    made = []

    def make(**kw):
        made.append(World(monkeypatch, tmp_path, **kw))
        return made[-1]

    yield make
    LR.reset_for_tests()
    SR.reset_for_tests()


#: 422B: (new rows, MiB the pass held at its highest point, MiB the driver gave for it, memory had gone back to the driver since the pass before)
SEEN = [(588, 1114, 1248, 1), (425, 996, 1106, 1), (792, 1705, 1872, 1), (98, 994, 1010, 1), (926, 1679, 198, 0), (428, 1626, -80, 0), (319, 1614, -154, 0), (156, 1301, 0, 0), (216, 1187, 2, 0),
        (689, 873, 864, 1), (168, 1544, 1570, 1), (151, 1054, 1070, 1), (209, 971, 2, 0), (336, 1024, 0, 0), (274, 413, 0, 0), (67, 137, 4, 0), (850, 970, 60, 0), (135, 837, 0, 0),
        (805, 1723, 656, 0), (648, 1217, 1346, 1), (561, 1048, 1168, 1)]


def test_what_lies_in_the_cache_is_what_the_driver_did_not_have_to_give(monkeypatch):
    """The count against the card: behind a pass of the kind the driver gave no more than the rest and one misfit."""
    SR.reset_for_tests()
    state = {"rd": {"id": 0}, "freed": 0, "idle": 0}
    monkeypatch.setattr(PP, "small_pass_reading", lambda: dict(state["rd"]) if state["rd"]["id"] else None)
    monkeypatch.setattr(SR, "cache_stats", lambda: ((800 + state["idle"]) * MIB, 0, state["freed"] * MIB))
    for i, (rows, held, gave, gone) in enumerate(SEEN):
        if gone:
            state["freed"], state["idle"] = state["freed"] + state["idle"] + 1, 0
        warm = SR.warm_bytes() / MIB
        assert (warm < 800) if gone else (warm > 900), (rows, warm)
        if not gone:
            assert gave <= max(0.0, held - warm) + SR.MISFIT_MIB, (rows, held, warm, gave)
        state["idle"] = max(state["idle"], held)
        state["rd"] = {"id": i + 1, "rows": rows, "peak_alloc": held * MIB, "base_alloc": 0, "peak_res": 0, "base_res": 0, "staged": 0, "freed": state["freed"] * MIB}


def test_the_question():
    SR.reset_for_tests()
    warm = [0]
    keep = (SR.warm_bytes, CF._kv_staging, CF.side_transient_bytes, CF.user_reserve_bytes, CF.lend_keep_oom_step_mib, PP.pool_pass_rows)
    try:
        SR.warm_bytes, CF._kv_staging, CF.side_transient_bytes = lambda: warm[0] * MIB, lambda rows: STAGE * MIB, lambda: (32 * MIB, 256 * MIB)
        CF.user_reserve_bytes, CF.lend_keep_oom_step_mib, PP.pool_pass_rows = lambda: 100 * MIB, lambda: 0, lambda rows: rows >= 1024
        a = SR.ask(209, 836.0)
        assert (a.rows, a.need_mib, a.net_mib, a.warm_mib) == (209, 836.0, 836.0, 0.0) and a.rest_mib == CF.NEAR_OOM_MIB + 100 + 32       # the user's reserve and the copy-down's bytes stay free too
        warm[0] = 300
        assert SR.ask(209, 836.0).net_mib == 836.0 - 300 + SR.MISFIT_MIB
        warm[0] = 5000
        assert SR.ask(209, 836.0).net_mib == STAGE + SR.MISFIT_MIB                      # the copy of the conversation is longer than the last one's: never out of the cache
        warm[0] = 10
        assert SR.ask(209, 836.0).net_mib == 836.0                                      # never dearer than the price
        assert SR.ask(1024, 836.0) is None and SR.ask(0, 836.0) is None and SR.ask(209, None) is None and SR.ask(None, 1.0) is None
        SR.note_decided(209, 836.0)
        assert SR.decided(836.0).rows == 209 and SR.decided(900.0) is None and SR.decided(None) is None      # another pass's hold
        PP.pool_pass_rows = lambda rows: True                                            # a kept pass pool: its credit is in the price already
        assert SR.ask(209, 836.0) is None
        PP.pool_pass_rows = lambda rows: False                                           # no pool at all: a wide pass leaves no reading behind
        assert SR.ask(2000, 836.0) is None and SR.ask(1023, 836.0) is not None
    finally:
        SR.warm_bytes, CF._kv_staging, CF.side_transient_bytes, CF.user_reserve_bytes, CF.lend_keep_oom_step_mib, PP.pool_pass_rows = keep


def test_the_209_rows_of_11_25_41_leave_every_level_where_it_is(world, monkeypatch):
    """1 359 MiB free, 8 levels, the pass before had left 1 054 in the cache: 3 levels and then a fourth went back (269 ms); the driver gave 2 MiB."""
    w = world(card=5000.0 + 1054, levels=8)
    w.run(151, 700.0, 1054.0)
    w.card = 1359.0 + w.reserved + w.z.lent_levels() * LEVEL
    assert w.z.lent_levels() == 8 and w.free() == 1359.0
    line = w.z.keep_levels(1186.0, 0.0)
    assert w.run(209, 1186.0, 971.0) == (0, 0.0) and line < 8
    monkeypatch.setenv(SR.ENV, "0")
    assert SH._short(209, 1186.0) == {} and w.run(336, 1186.0, 971.0)[0] == 8 - line          # switched off: as before


def test_a_pass_the_card_has_no_room_for_still_gets_its_levels(world):
    w = world(levels=11)
    w.card = 1241.0 + w.reserved + 11 * LEVEL
    gone, _took = w.run(648, 1855.0, 1217.0, swell=129.0)
    assert gone == 4 and w.low >= CF.NEAR_OOM_MIB                                       # 1 241 + 4 x 285 - 1 855 = 526; three levels would leave 241


@pytest.mark.parametrize("whose", ["_seats_coming_mib", "_keys_coming_mib"], ids=["a seat's pages", "a conversation's keys"])
@pytest.mark.parametrize("coming, gone", [(0.0, 0), (640.0, 2)])
def test_the_pages_of_a_seat_that_are_on_their_way_are_no_room_for_lent_rows(world, monkeypatch, coming, gone, whose):
    """The 422B's 205 MiB: 720 free, a short pass that needs 68 of the driver, and 640 MiB of pages two requests wait for, laid behind it. MUTANT: the driver's word alone (every level stays, 20 MiB are left here)."""
    monkeypatch.setattr(LR, whose, lambda: coming)
    w = world(levels=11)
    w.card = 720.0 + w.reserved + 11 * LEVEL
    levels, _took = w.run(64, 68.0, 60.0)
    assert levels == gone and w.free() - coming >= CF.NEAR_OOM_MIB


def test_an_open_gigabyte_is_no_reason_to_grow_beside_a_waiting_pass(world, monkeypatch):
    monkeypatch.setenv(LR.HEIGHT_STAND_ENV, "0")
    w = world(levels=4)
    w.card = 1100.0 + w.reserved + 4 * LEVEL                                             # the card would carry two more beside a pass of 100 MiB, the plan line none
    a = SH._short(90, 100.0)
    assert w.z.keep_levels(100.0, 0.0, a["short"]) > w.z.keep_levels(100.0, 0.0) == 3
    assert LR.tick(w, prefill_waits=True, need_mib=100.0, **a) is None and w.z.lent_levels() == 4


def test_a_day_of_short_passes_never_meets_the_physical_line(world, monkeypatch):
    """Passes that hold up to their price, a cache that goes back now and then: fewer levels move than by the plan line, and the card's last 400 MiB are never touched."""
    backs = {}
    for on in ("1", "0"):
        rng, w = random.Random(7), world(levels=11)
        monkeypatch.setenv(SR.ENV, on)
        w.card = 1100.0 + w.reserved + 11 * LEVEL
        for _ in range(400):
            rows = rng.choice([70, 98, 151, 220, 336, 425, 588, 792, 926])
            holds = rng.uniform(150.0, 300.0 + 0.4 * rows)
            w.run(rows, 330.0 + 0.45 * rows + STAGE, holds)
            if rng.random() < 0.1:
                w.give_the_cache_back()
            LR.tick(w, prefill_waits=False)                                              # the decode between two questions grows what the plan line leaves
            w.idle_tick()
            w.now += 30.0
            LR.tick(w, prefill_waits=False)
            w.fill()
        assert w.low >= CF.NEAR_OOM_MIB, (on, w.low)
        backs[on] = w.back
    assert backs["1"] <= 0.35 * backs["0"], backs


def test_a_pass_that_takes_more_than_was_asked_for_it_makes_the_next_one_ask_for_more(world, caplog):
    w = world(levels=11)
    with caplog.at_level("INFO"):
        before = SR.ask(300, 500.0)
        w.run(300, 500.0, 480.0, swell=170.0)
        w.give_the_cache_back()
        a = SR.ask(300, 500.0)
        assert a.net_mib == before.net_mib + 150 and a.rest_mib == before.rest_mib == CF.NEAR_OOM_MIB       # the price was short: no reserve grows
        w.run(300, 500.0, 480.0)
        w.give_the_cache_back()
        assert SR.ask(300, 500.0).net_mib == a.net_mib                                  # not counted twice, and a tame pass takes nothing back
    assert caplog.text.count("were asked for it") == 1 and "rows=300 priced=500 MiB in_cache=0 driver=500" in caplog.text and "last_pass_took=650 of 500" in caplog.text


def test_the_scheduler_asks_for_the_waiting_pass_and_for_the_decided_one(world, monkeypatch):
    w = world(levels=8)
    seen = []
    monkeypatch.setattr(LR, "tick", lambda drv, **k: seen.append(("tick", k)))
    monkeypatch.setattr(LR, "note_extend", lambda need, **k: seen.append(("extend", need, k)))
    monkeypatch.setattr(LR, "before_prefill", lambda drv, **k: seen.append(("before", k)))
    monkeypatch.setattr(SH, "head_match_ahead", lambda s: None)
    monkeypatch.setattr(SH, "match_again", lambda s: None)
    monkeypatch.setattr(CF, "effective_need_bytes", lambda rows, sample, mib_per_row=None, fit=None: (300 + rows) * MIB)
    monkeypatch.setattr(CF, "uncached_rows", lambda r: int(r.rows))
    fit = types.SimpleNamespace(page=1, cap=4096, sample=None, demand_mib_per_row=None, demand_fit=lambda: None, run_need=lambda rows, need, first, hull: (need, ""))
    sched = types.SimpleNamespace(_formhp_chunk_fit=fit, chunked_req=None, waiting_queue=[types.SimpleNamespace(rows=220)], max_running_requests=2, running_batch=types.SimpleNamespace(reqs=[]))
    SH._lend_tick(True, sched)
    assert seen[-1][1]["need_mib"] == 520.0 and seen[-1][1]["short"].rows == 220
    sched.waiting_queue[0].rows = 3000
    SH._lend_tick(True, sched)
    assert "short" not in seen[-1][1]                                                    # a wide pass: the rule of before
    SH._lend_tick(False, sched)
    assert "short" not in seen[-1][1] and seen[-1][1]["need_mib"] is None
    from flliper.srt import formhp_vram_ledger as VL

    monkeypatch.setattr(VL, "held_mib", lambda name: 520.0)
    SR.note_decided(220, 520.0)
    del seen[:]
    SH._lend_before_prefill()
    assert [s[0] for s in seen] == ["extend", "before"] and seen[0][2]["short"].rows == 220 and seen[1][1]["short"].need_mib == 520.0
    SR.note_decided(220, 100.0)                                                          # the hold is another pass's
    SH._lend_before_prefill()
    assert "short" not in seen[-1][1]
    assert w.z.lent_levels() == 8


def test_a_pass_that_goes_without_a_decision_keeps_the_levels_too(world, monkeypatch):
    """DeepSeek-V4.1 27.12.: FORMHP-SHORT-REST let 36 rows of 123 MiB go, nothing was held for them, "TRIM .. before a pass of ? MiB (0 may stay)" and 280 experts left the 5090."""
    from flliper.srt import formhp_vram_ledger as VL

    w = world(levels=8)
    monkeypatch.setattr(VL, "held_mib", lambda name: None)
    seen = []
    monkeypatch.setattr(LR, "note_extend", lambda need, **k: seen.append((need, k)))
    monkeypatch.setattr(LR, "before_prefill", lambda drv, **k: seen.append((k["need_mib"], {x: v for x, v in k.items() if x == "short"})))
    monkeypatch.setattr(SH, "_short_rest", lambda self, fit: (None, 36, 123 * MIB, 536 * MIB))
    monkeypatch.setattr(SH, "pass_prefix_forecast", lambda self: 0)
    monkeypatch.setattr(SH, "pass_staging_forecast", lambda self: ())
    told = []
    assert SH.short_rest_width(types.SimpleNamespace(), types.SimpleNamespace(short_rest=lambda rows, width: told.append((rows, width)))) == SH.SHORT_REST_ROWS and told
    SH._lend_before_prefill()
    assert [n for n, _k in seen] == [123.0, 123.0] and all(k["short"].rows == 36 for _n, k in seen)
    a = seen[-1][1]["short"]
    w.card = a.net_mib + a.rest_mib + w.reserved + 8 * LEVEL + 1.0                       # what the pass takes is free beside all the levels
    assert w.z.keep_levels(123.0, 0.0, a) == 8 and w.z.keep_levels(None, 0.0) < 8
    del seen[:]
    SH._lend_before_prefill()                                                            # said for one launch, not for the next
    assert seen and all(n is None and not k for n, k in seen)
    SR.note_rest(36, 123.0)
    SR.note_decided(3000, 900.0)                                                         # a decision behind it: that one counts
    del seen[:]
    SH._lend_before_prefill()
    assert all(n is None and not k for n, k in seen)


@pytest.mark.parametrize("taken", [0.0, 200.0, 1000.0])
def test_somebody_takes_the_cache_between_the_two_looks(world, monkeypatch, taken):
    """A question of 178 rows goes without a decision because what it takes lies in torch's cache from the ones before it; until its pass is launched ``taken`` MiB of that go to somebody else, who holds them (all of it at the most). The
    look at the launch sees it: levels go back for what is missing, and the pass finds its price over the hard line. MUTANT (the first look's answer is kept): the driver is asked for what is not there."""
    from flliper.srt import formhp_pfgraph
    from flliper.srt import formhp_vram_ledger as VL

    w = world(levels=6)
    w.run(200, 700.0, 640.0)                                                              # (what it held lies in the cache now)
    price, room = 700.0, lambda: max(0, int((w.free() - CF.NEAR_OOM_MIB) * MIB))
    for name, f in (("uncached_rows", lambda r: 178), ("short_rest_bytes", lambda rows: int((price - STAGE) * MIB)), ("short_rest_room", room)):
        monkeypatch.setattr(CF, name, f)
    monkeypatch.setattr(VL, "held_mib", lambda name: None)
    monkeypatch.setattr(formhp_pfgraph, "pfgraph_off_why", lambda: "not recorded")
    for name in ("pass_prefix_forecast", "pass_staging_forecast"):
        monkeypatch.setattr(SH, name, lambda self: 0 if name == "pass_prefix_forecast" else ())
    monkeypatch.setattr(SH, "room_seats", lambda self: 4)
    asked = SR.ask(178, price)
    w.card -= w.free() - asked.rest_mib - asked.net_mib - 1.0                             # full of experts: a MiB more than the driver has to give
    assert asked.warm_mib > 500 and asked.net_mib == price - asked.warm_mib + SR.MISFIT_MIB == 202.0 and room() < price * MIB
    fit = types.SimpleNamespace(short_rest=lambda rows, width: None, measure_open=lambda rows: False, _peer_cap=lambda rows: (rows, ""))
    sched = types.SimpleNamespace(chunked_req=None, waiting_queue=[types.SimpleNamespace()], forward_ct=9)
    assert SH.short_rest_width(sched, fit) == 256, SH.SHORT_REST
    before, rest = w.z.lent_levels(), SR._REST["pass"]
    w.live += min(taken, w.in_cache)                                                      # in use by somebody else now
    launch = LR.before_prefill
    monkeypatch.setattr(LR, "before_prefill", lambda drv, **k: launch(drv, poll=w.idle_tick, **{x: v for x, v in k.items() if x != "poll"}))
    SH._lend_before_prefill()
    back, idle = before - w.z.lent_levels(), w.reserved - w.live
    assert rest == (178, price) and (back == 0) == (taken == 0.0) and back <= 3, (back, before)
    assert w.free() + min(idle, w.in_cache) >= price + CF.NEAR_OOM_MIB, "the pass finds what it takes, and the hard line stays free"


def test_without_lent_rows_the_cache_is_nobody_s_word(world, monkeypatch):
    """... then nothing could give back what is gone by the launch: the width is worked out, and the pass's room is held."""
    w = world(levels=2)
    assert SH._lent_and_free_mib() == pytest.approx(w.free() + 2 * LEVEL)
    monkeypatch.setattr(w.z, "lent_levels", lambda: 0)
    assert SH._lent_and_free_mib() == 0.0
    LR._INSTALLED["lend"] = None
    assert SH._lent_and_free_mib() == 0.0


def test_the_books_net_what_the_short_pass_really_takes_back(world, monkeypatch):
    w, net = world(levels=8), []
    monkeypatch.setattr(LR, "_ledger_net", lambda mib: net.append(float(mib)))
    w.card = 1359.0 + w.reserved + 8 * LEVEL
    SR.note_decided(209, 700.0)
    CF._lend_net_for_hold(700.0)
    assert net[-1] == 0.0 and w.z.net_short is not None                                  # nothing goes back for it
    w.z._book()
    assert net[-1] == 0.0                                                                # .. nor when the books are read again
    SR.note_decided(2100, 700.0)
    CF._lend_net_for_hold(700.0)
    assert net[-1] > 0.0 and w.z.net_short is None                                       # a wide pass of that price: by the plan line
    LR.pass_net_off()
    assert net[-1] == 0.0 and w.z.net_need is None


def test_the_reading_of_a_short_pass_says_what_it_left(monkeypatch):
    from flliper.srt import formhp_kvstream as KS

    monkeypatch.setattr(SR, "cache_stats", lambda: (5 * MIB, 2 * MIB, 77 * MIB))
    monkeypatch.setattr(KS, "peek_staged_peak", lambda: 9 * MIB)
    monkeypatch.setitem(LR._INSTALLED, "lend", None)
    assert PP._small_left() == {"staged": 0, "freed": -1, "live": 0}                     # nothing is lent, nobody asks: the allocator is not read behind every short pass
    monkeypatch.setitem(LR._INSTALLED, "lend", object())
    assert PP._small_left() == {"staged": 9 * MIB, "freed": 77 * MIB, "live": 2 * MIB}
    monkeypatch.setattr(SR, "cache_stats", lambda: None)
    assert PP._small_left() == {"staged": 9 * MIB, "freed": -1, "live": 0}
    SR.reset_for_tests()
    monkeypatch.setattr(PP, "small_pass_reading", lambda: {"id": 1, "rows": 9, "peak_alloc": 500 * MIB, "base_alloc": 0, "peak_res": 0, "base_res": 0, "staged": 0, "freed": -1})
    monkeypatch.setattr(SR, "cache_stats", lambda: (900 * MIB, 0, 0))
    assert SR.warm_bytes() == 0                                                          # unknown: nothing is counted
    now = [900 * MIB, 10 * MIB, 5 * MIB]
    monkeypatch.setattr(PP, "small_pass_reading", lambda: {"id": 2, "rows": 9, "peak_alloc": 510 * MIB, "base_alloc": 10 * MIB, "peak_res": 0, "base_res": 0, "staged": 100 * MIB, "freed": 5 * MIB,
                                                          "live": 10 * MIB})
    monkeypatch.setattr(SR, "cache_stats", lambda: tuple(now))
    assert SR.warm_bytes() == 400 * MIB                                                  # what it held, its staging apart
    now[1] = 60 * MIB
    assert SR.warm_bytes() == 350 * MIB                                                  # 50 came into use since
    now[2] = 105 * MIB
    assert SR.warm_bytes() == 250 * MIB                                                  # 100 went back to the driver since
    now[0] = 200 * MIB
    assert SR.warm_bytes() == 140 * MIB                                                  # never more than lies there
    SR.reset_for_tests()


def test_the_switch_is_in_the_switch_file():
    from flliper.srt import formhp_pf2b_switches as SW

    assert SR.ENV in SW.NAMES


@pytest.mark.parametrize("why", ("the switch is off", "none has run yet"))
def test_where_the_price_has_the_experts_of_host_ram_in_it_a_pass_over_it_was_priced_short(world, monkeypatch, why):
    """The formula's price has the ring in it: a model with CHUNK_SHORT off, and the first passes of every run. 60 MiB beyond it with a ring of 336 are a price that was short. MUTANT (the ring comes off whatever the price knew):
    nothing is learned up to the size of the ring, and the next pass is as short of memory. Which price it was is kept from the launch: the third pass of a run is priced by the formula and looked at when three have run."""
    w = world()
    ran = collections.deque([10 * MIB] * (CF.SHORT_SURE if why == "the switch is off" else CF.SHORT_SURE - 1), maxlen=CF.SHORT_KEEP)
    monkeypatch.setattr(CF, "SHORT_TOOK", ran)
    monkeypatch.setenv("FLLIPER_FORMHP_CHUNK_SHORT", "0" if why == "the switch is off" else "1")
    SR.launch(SR.Ask(64, 700.0, 700.0, 0.0, 400.0), 8, 8, 8)
    ran.append(10 * MIB)
    w.reading = {"id": 1, "rows": 64, "peak_alloc": 1700 * MIB, "base_alloc": 1000 * MIB, "peak_res": 1760 * MIB, "base_res": 1000 * MIB, "ring": 336 * MIB, "ring_drawn": 336 * MIB, "staged": 0, "freed": 0, "live": 1000 * MIB}
    SR._learn()
    assert SR._OVER["mib"] == 60.0 and SR._LAUNCHED["took"] == (760.0, 700.0)


def test_experts_of_host_ram_are_no_price_that_was_short_and_the_line_counts_them(world, monkeypatch, caplog):
    """A pass of 64 rows whose ring took 60 MiB of what was over (``formhp_chunk_fit.short_stage``): what it took beside them is held against its price, and nothing else. The line says how many short passes had such a ring, and
    how many levels went back in front of short passes. MUTANT (the ring counted): every later one is asked 60 MiB more."""
    w = world()
    monkeypatch.setattr(CF, "SHORT_STAGES", {"passes": 12, "ring": 3, "ring_most": 66 * MIB, "calls": 1, "calls_most": 15 * MIB})
    monkeypatch.setattr(CF, "SHORT_TOOK", collections.deque([10 * MIB] * 3, maxlen=CF.SHORT_KEEP))
    monkeypatch.delenv("FLLIPER_FORMHP_CHUNK_SHORT", raising=False)
    SR.launch(SR.Ask(64, 100.0, 100.0, 0.0, 400.0), 8, 7, 11)
    w.reading = {"id": 1, "rows": 64, "peak_alloc": 1090 * MIB, "base_alloc": 1000 * MIB, "peak_res": 1160 * MIB, "base_res": 1000 * MIB, "ring": 60 * MIB, "ring_drawn": 60 * MIB, "staged": 0, "freed": 0, "live": 1000 * MIB}
    SR._learn()
    assert SR._OVER["mib"] == 0.0 and SR._LAUNCHED["took"] == (100.0, 100.0) and SR._WARM["take"] == 30 * MIB
    SR.launch(SR.Ask(64, 100.0, 100.0, 0.0, 400.0), 11, 11, 11)
    w.reading = {**w.reading, "id": 2, "ring_drawn": 0}                         # (a ring out of torch's cache: the 160 MiB the driver gave were the pass's own)
    SR._learn()
    assert SR._OVER["mib"] == 60.0 and SR._LAUNCHED["took"] == (160.0, 100.0)
    with caplog.at_level("INFO", logger=SR.logger.name):
        SR.launch(SR.Ask(64, 100.0, 100.0, 0.0, 400.0), 11, 11, 11)
    assert "so far 12 short passes: experts of host RAM in the ring in 3 (at most 66 MiB), in buffers a call in 1 (at most 15 MiB); 3 levels (a row a layer each) went back in front of 1 passes" in caplog.text
