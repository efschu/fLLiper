# SPDX-License-Identifier: Apache-2.0
"""qwen-1227: a seat that fits only with torch's cache counted in gives that cache back first, and what the driver has then decides.

The count is an estimate. ``empty_cache`` gives whole free segments back and, of a segment that grows, whole pieces of 20 MiB; a free block beside a live one stays, and torch's split figure does not name those of a
growing segment. The start of 26.12. with the third pair of seats: 1036 MiB free, 201 counted, 702 for the pair, 400 + 135 have to stay -- "fits", to the MiB. Nothing came back, 322 MiB were left, and a decode that goes
to eight seats takes 222 to 244 more. The pair's pages are laid without a line check, so nobody noticed.

The world is the real seat runtime, Hauptverteiler and arena (test_formhp_qwen_seat_room_1223); the card's cache is a box of whole segments (they come back) and split ones (they stay, whatever the count says)."""
from __future__ import annotations

import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402
import torch  # noqa: E402

import test_formhp_qwen_seat_room_1223 as RM  # noqa: E402
from flliper.srt import formhp_pfpool as PP  # noqa: E402
from flliper.srt import formhp_seats as FS  # noqa: E402
from flliper.srt import formhp_vram_haus as VH  # noqa: E402
from flliper.srt import formhp_vram_ledger as VL  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=20, suite="base-a-test-cpu")
_clean = RM._clean
MIB, PAIR, FLOOR, PAGE = RM.MIB, RM.PAIR, RM.FLOOR, 135.0
FREE, COUNTED = 1036.0, 201.0                                                   # the moment itself: 1036 + 201 - 702 = 535 = 400 + 135


class Card(RM._World):
    """.. with torch's cache on it. ``whole`` MiB come back with an ``empty_cache``, ``split`` MiB are counted as returnable all the same."""

    def __init__(self, monkeypatch, free=FREE, whole=0.0, split=COUNTED, page=PAGE, grown=0, **kw):
        super().__init__(monkeypatch, over=free - FLOOR, grown=grown, **kw)
        self.whole, self.split, self.told, self.refuse = whole, split, [], None
        monkeypatch.setattr(FS.SeatRuntime, "_next_page_mib", staticmethod(lambda: page))
        monkeypatch.setattr(FS.SeatRuntime, "_experts_on_the_way_mib", staticmethod(lambda: 0.0))
        self.rt.torch_cache_returnable = lambda: self.whole + self.split
        monkeypatch.setattr(torch.cuda, "empty_cache", self._empty)
        submit = self.rt.mapper.submit
        monkeypatch.setattr(self.rt.mapper, "submit", lambda job: (self.told.append((job.kind, tuple(job.pairs), self.free())), submit(job))[1])
        self.k0 = int(self.ex.k)
        assert self.free() == pytest.approx(free)

    def _empty(self):
        self.told.append(("empty_cache", self.free()))
        if self.refuse is not None:
            raise self.refuse
        self.rest, self.whole = self.rest + self.whole, 0.0

    @property
    def emptied(self):
        return sum(t[0] == "empty_cache" for t in self.told)

    @property
    def maps(self):
        return [t[1] for t in self.told if t[0] == "map"]

    def left(self):
        """What the last map left at the driver (behind it the experts take what is over their line)."""
        _, pairs, free = [t for t in self.told if t[0] == "map"][-1]
        return free - PAIR * len(pairs)

    def gave(self):
        """Levels the experts have given since the beginning."""
        return self.k0 - int(self.ex.k)


def _no_expert_leaves(w, monkeypatch):
    """Nobody can make room: a map-up of the experts runs, no pool is kept."""
    w.busy = "FORMHP-KVELASTIC: a map-up to 101 rows runs on the map thread (committed at the next round boundary)"


# ---------------------------------------------------------------------------------------------------------------------------------- the moment itself
def test_nothing_came_back_so_no_seat_stands_on_it(monkeypatch, caplog):
    w = Card(monkeypatch)
    _no_expert_leaves(w, monkeypatch)
    ok, why = w.rt._phys_fits(PAIR)
    assert ok and "returnable torch cache 201 MiB" in why and w.rt._cache_due, "the count makes the line, to the MiB: this is what let the pair through"
    booked = w.boss.seat_booked_mib(0)
    with caplog.at_level("INFO"):
        assert w.want() == 6
    assert not w.maps and w.free() == pytest.approx(FREE) and w.rt.inflight is None              # not one page was laid
    assert w.boss.seat_booked_mib(0) == pytest.approx(booked) and w.rt._blocked_n == 8           # .. the booking went back, the wish waits
    said = [r.getMessage() for r in caplog.records if "SEAT-CACHE short" in r.getMessage()]
    assert len(said) == 1 and "201 MiB of torch's cache were counted for a waiting seat, 0 came back (driver free 1036 -> 1036 MiB" in said[0]


def test_what_was_counted_came_back_so_the_pair_is_mapped_on_it(monkeypatch, caplog):
    w = Card(monkeypatch, whole=COUNTED, split=0.0)
    with caplog.at_level("INFO"):
        assert w.want() == 8
    assert w.told == [("empty_cache", pytest.approx(FREE)), ("map", (2,), pytest.approx(FREE + COUNTED))]      # home first, the pages after it
    assert w.free() == pytest.approx(FLOOR + PAGE) and w.gave() == 0 and "SEAT-CACHE short" not in caplog.text      # the line to the MiB, and no expert moved for it


def test_a_part_came_back_and_the_experts_give_the_rest(monkeypatch):
    """100 of 201 came: 101 MiB are missing, and the seat opens in the same answer all the same."""
    w = Card(monkeypatch, whole=100.0, split=101.0)
    assert w.want() == 8 and w.emptied == 1 and w.gave() >= 1 and w.left() >= FLOOR + PAGE


def test_where_the_drivers_own_bytes_pay_nothing_is_emptied(monkeypatch):
    w = Card(monkeypatch, free=FLOOR + PAGE + PAIR, whole=300.0, split=300.0)
    assert w.want() == 8 and w.emptied == 0 and w.free() == pytest.approx(FLOOR + PAGE)


def test_a_cache_that_cannot_be_given_back_is_no_room(monkeypatch, caplog):
    w = Card(monkeypatch, whole=COUNTED, split=0.0)
    w.refuse = RuntimeError("no context")
    with caplog.at_level("WARNING"):
        assert w.want() == 8                                                    # the experts pay
    assert w.gave() >= 1 and w.left() >= FLOOR + PAGE and "SEAT-CACHE not given back" in caplog.text


# --------------------------------------------------------------------------------------------------------------- short: first the pool, then the experts
def _pool(w, monkeypatch, mib):
    """The last prompt's pass pool, kept for the next one."""
    box = {"mib": float(mib)}
    monkeypatch.setattr(PP, "kept_bytes", lambda: int(box["mib"] * MIB))
    monkeypatch.setattr(PP, "active", lambda: False)
    monkeypatch.setattr(w.rt, "_pass_decided", lambda: False)

    def release(who):
        assert who == "seat"
        w.told.append(("pool", w.free()))
        w.whole, box["mib"] = w.whole + box["mib"], 0.0                          # (its segments are whole now: the next empty_cache brings them)
        return 1

    monkeypatch.setattr(PP, "release", release)
    return box


def test_short_and_the_pool_of_the_last_prompt_pays(monkeypatch):
    w = Card(monkeypatch)
    _pool(w, monkeypatch, 578.0)
    assert w.want() == 8 and [t[0] for t in w.told] == ["empty_cache", "pool", "empty_cache", "map"]
    assert w.left() == pytest.approx(FREE + 578.0 - PAIR) and w.gave() <= 0      # nobody moved for it (what is over goes to the experts behind it)


def test_short_and_the_pool_is_not_enough_the_experts_come_behind_it(monkeypatch):
    w = Card(monkeypatch)
    _pool(w, monkeypatch, 50.0)
    assert w.want() == 8 and [t[0] for t in w.told] == ["empty_cache", "pool", "empty_cache", "map"]
    assert w.gave() >= 1 and w.left() >= FLOOR + PAGE


def test_short_and_the_card_pays_fewer_pairs_those_are_mapped(monkeypatch):
    """Three pairs are wanted, the count pays for all of them, the driver for two."""
    w = Card(monkeypatch)
    w.rt.mapped_pairs = w.rt._cap_pairs = 0
    w.rest += FLOOR + PAGE + 2 * PAIR + 10.0 - w.free()
    w.split = PAIR
    _no_expert_leaves(w, monkeypatch)
    w.rt.live = 2
    w.rt.want(8)
    assert w.maps == [(0, 1)] and w.emptied == 1
    w.rt.tick(2, need=8)
    assert w.rt.granted == 6 and w.free() == pytest.approx(FLOOR + PAGE + 10.0)
    assert w.boss.seat_booked_mib(0) == pytest.approx(2 * PAIR)


# --------------------------------------------------------------------------------------------------------- never once a round, and no wait without an end
def test_a_waiting_seat_does_not_empty_the_cache_round_by_round(monkeypatch):
    """A decode stands beside it and takes its cache anew after every return; the seat is asked for at every round and at every event for a minute."""
    w = Card(monkeypatch, free=FREE - 60.0, whole=60.0, split=COUNTED)           # 60 of the 261 counted come back: 141 are missing
    _no_expert_leaves(w, monkeypatch)
    rounds, dt = 3000, 0.02
    for _ in range(rounds):
        w.rt.event("test: something ended")
        assert w.want() == 6
        back = 60.0 - w.whole
        w.rest, w.whole, w.t = w.rest - back, 60.0, w.t + dt                     # the decode has its cache again
    assert not w.maps and 1 <= w.emptied <= rounds * dt / FS.CACHE_AGAIN_S + 1   # 13 in 3000 rounds
    assert w.rt.stats["cache_short"] == w.emptied


def test_nothing_is_emptied_for_a_seat_the_distributor_refuses(monkeypatch):
    w = Card(monkeypatch, whole=COUNTED, split=0.0)
    monkeypatch.setattr(w.boss, "seat_book", lambda ask: VH.SeatGrant(False, 8, PAIR, 0.0, 0.0, "test: no", "warten"))
    for _ in range(50):
        w.rt.event("test")
        assert w.want() == 6
    assert w.emptied == 0 and not w.maps


def test_the_seat_opens_as_soon_as_the_experts_can_leave(monkeypatch):
    w = Card(monkeypatch)
    _no_expert_leaves(w, monkeypatch)
    assert w.want() == 6
    w.busy = None                                                                # the map-up is done; nobody rings
    w.t += FS.reask_s() + 0.01
    assert w.want() == 8 and w.emptied == 1 and w.left() >= FLOOR + PAGE and w.rt._blocked_n == 0


def test_what_became_whole_in_the_meantime_is_found_again(monkeypatch):
    """The live blocks beside it went away, no expert can leave: what stayed at the first return is worth a second look after a while."""
    w = Card(monkeypatch)
    _no_expert_leaves(w, monkeypatch)
    assert w.want() == 6 and w.emptied == 1
    w.whole, w.split = COUNTED, 0.0
    seen = []
    while w.rt.granted < 8 and w.t < 200.0:
        w.t += 0.25
        seen.append((round(w.t, 2), w.want()))
    assert w.rt.granted == 8 and w.emptied == 2 and w.gave() == 0
    assert FS.CACHE_AGAIN_S <= seen[-1][0] - 100.0 <= FS.CACHE_AGAIN_S + FS.reask_s() + 0.5


def test_more_cache_than_what_stayed_counts_at_once(monkeypatch):
    """Whole segments that came to lie in it since the last look: the difference is counted without waiting for the next one."""
    w = Card(monkeypatch)
    _no_expert_leaves(w, monkeypatch)
    assert w.want() == 6 and w.emptied == 1
    w.whole, w.t = COUNTED, w.t + 0.5
    w.rt.event("test")
    assert w.want() == 8 and w.emptied == 2 and w.free() == pytest.approx(FLOOR + PAGE)


# ------------------------------------------------------------------------------------------------------------------------------------ the room, the line
def test_behind_the_room_the_driver_decides_as_well(monkeypatch):
    """A pair that does not fit even with the count gets room from the experts, 340 MiB. With the count that makes the line, 1040 + 201 - 702 = 539 over 535; at the driver it is 338."""
    w = Card(monkeypatch, free=700.0)

    def room(sizes, total, why):
        w.rest += 340.0
        return VH.GraphGrant(True, total, 0.0, 340.0, "test: 340 MiB")

    monkeypatch.setattr(w.rt, "_graph_room", room)
    assert w.want() == 6 and w.emptied == 1 and not w.maps and w.boss.seat_booked_mib(0) == pytest.approx(0.0) and w.rt._blocked_n == 8


def test_where_the_room_pays_by_itself_the_cache_stays_where_it_is(monkeypatch):
    w = Card(monkeypatch, free=700.0, whole=100.0, split=101.0)
    assert w.want() == 8 and w.gave() >= 1 and w.emptied == 0 and w.left() >= FLOOR + PAGE


def test_fewer_pairs_behind_the_room_are_judged_by_the_driver_as_well(monkeypatch):
    """Three pairs are wanted and the room pays for one and a half: with the count that is two of them, 1800 + 201 - 1404 = 597 over 535, at the driver 396."""
    w = Card(monkeypatch, free=1000.0)
    w.rt.mapped_pairs = w.rt._cap_pairs = 0
    w.rest += 1000.0 - w.free()

    def room(sizes, total, why):
        w.rest += 1800.0 - w.free()
        return VH.GraphGrant(True, total, 0.0, 800.0, "test: 800 MiB")

    monkeypatch.setattr(w.rt, "_graph_room", room)
    w.rt.live = 2
    w.rt.want(8)
    assert w.maps == [(0,)] and w.emptied == 1 and w.boss.seat_booked_mib(0) == pytest.approx(PAIR)


def test_a_count_that_rises_with_every_look_ends_in_a_wait_as_well(monkeypatch):
    """Whatever torch says: one ask looks behind the count once, asks once more with the truth and waits then."""
    w = Card(monkeypatch, split=0.0)
    _no_expert_leaves(w, monkeypatch)
    looks = []
    w.rt.torch_cache_returnable = lambda: (looks.append(1), COUNTED * len(looks))[1]
    assert w.want() == 6 and 1 <= w.emptied <= 3 and not w.maps and w.boss.seat_booked_mib(0) == pytest.approx(0.0)


def test_a_short_return_is_said_with_both_figures_and_not_every_time(monkeypatch, caplog):
    w = Card(monkeypatch, free=FREE - 60.0, whole=60.0, split=COUNTED)
    _no_expert_leaves(w, monkeypatch)
    with caplog.at_level("WARNING"):
        for _ in range(4 * int(FS.CACHE_SAID_S)):
            w.rt.event("test")
            w.want()
            w.rest, w.whole, w.t = w.rest - (60.0 - w.whole), 60.0, w.t + 1.0
    said = [r.getMessage() for r in caplog.records if "SEAT-CACHE short" in r.getMessage()]
    assert 3 <= len(said) <= 5 and all("261 MiB of torch's cache were counted" in s and "60 came back" in s for s in said) and w.emptied > 2 * len(said)


def test_a_room_that_stands_mapped_gives_its_levels_in_the_same_answer(monkeypatch):
    """FORMHP-ROOM-VA: a prompt is read, its room keeps its rows. The cache came short, the room is asked behind it -- once each."""
    w = Card(monkeypatch, free=FREE + 100.0, split=COUNTED + 100.0)
    asked = []

    def ex(name, *a):
        if name == "room_yield_for":
            asked.append(a)
            w.rest += 250.0
            return 250.0
        return 100.0 if name == "room_pass_share_mib" else None

    monkeypatch.setattr(FS, "_room_ex", ex)
    monkeypatch.setattr(VL, "open_need_in_room_mib", lambda: 300.0)              # .. of which the pass takes 100 from the driver
    ok, why = w.rt._phys_fits(PAIR)
    assert ok and w.rt._cache_due and not asked and w.emptied == 0              # 1136 + 301 - 702 = 735 >= 400 + 100 + 35: the count pays, nothing is asked for yet
    ok, why = w.rt._phys_fits(PAIR, settle=True)
    assert ok and not w.rt._cache_due and asked == [(PAIR, "seat")] and w.emptied == 1 and "(0 of the 301 MiB counted in torch's cache came back for it)" in why
