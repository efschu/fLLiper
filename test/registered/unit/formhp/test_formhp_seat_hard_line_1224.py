# SPDX-License-Identifier: Apache-2.0
"""qwen-1224 (pd-v100): a seat pair makes its room first or waits where less than the hard line would be left -- the smallest prompt pass behind it counted, for it runs whatever the card has.

Start 15c (667a93d5be), 24.12.2026: 924 MiB free, a pair of 702 asked, mapped on torch's own free segments as well; the pass's own room was refused (a published flip), 60 rows were read all the same: 221 MiB
free at the peak. The REAL seat runtime at the REAL household; the card is a sum, the arena's arithmetic is the real one (test_formhp_soft_line_1224)."""
from __future__ import annotations

import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest

import test_formhp_soft_line_1224 as SL
from flliper.srt import formhp_chunk_fit as CF
from flliper.srt import formhp_kv_elastic as KE
from flliper.srt import formhp_seats as FS
from flliper.srt import formhp_vram_haus as VH
from flliper.srt import formhp_vram_ledger as VL
from flliper.test.ci.ci_register import register_cpu_ci
from test_formhp_seats_dyn_1109 import FakeOps, Fence, SyncExecutor, _alloc, _zp

register_cpu_ci(est_time=15, suite="base-a-test-cpu")
PAIR, LINE, LV = 702.0, 400.0, SL.LV
_as_the_operation = SL._as_the_operation
PAGE = 460.0                                                                               # what the operation prices a page of rows at (need=460 MiB, start 15d)


def price(rows):
    return PAGE if int(rows) <= 64 else 420.0 + 0.61 * int(rows)


class Arena(SL.Elastic):
    """.. with the seats' place in it: whole levels leave the experts for it."""

    set_seat_hold_real = KE.HostKvElastic.set_seat_hold
    refuse = ""

    def __init__(self, card):
        super().__init__(card)
        self.seat_hold, self.counters = 0, {}

    def grow(self, tokens, **_k):
        if self.refuse:
            raise KE.ElasticRefused(self.refuse)
        self._stand()
        return types.SimpleNamespace(ms=0.0, note="")

    shrink = grow
    set_seat_hold = set_seat_hold_real

    def shrink_ceiling(self, mib):
        return (0.0, f"ElasticRefused: {self.refuse}") if self.refuse else super().shrink_ceiling(mib)


def _world(monkeypatch, free, levels=135, reserve=0.0, seats=2, open_need=0.0, returnable=0.0, in_room=0.0):
    monkeypatch.setattr(SL, "Elastic", Arena)
    w = SL.World(monkeypatch, levels, free, price_of=price)
    monkeypatch.setattr(CF, "user_reserve_bytes", lambda: int(reserve * SL.MIB))
    monkeypatch.setattr(VL, "card_floor_mib", lambda default: LINE + reserve)              # near-OOM + the user's reserve, as the ledger says it
    monkeypatch.setattr(VL, "open_need_beyond_room_mib", lambda: open_need)
    monkeypatch.setattr(VL, "open_need_in_room_mib", lambda: in_room)
    monkeypatch.setattr(VH.Hauptverteiler, "live_cap_mib", lambda self, card=0: max(0.0, w.card.free() - LINE))
    zp, log = _zp(cap=8), []
    a = _alloc(size=40, hot=zp.a_cap)
    ops = FakeOps(log)
    ops.alloc, ops.zp = a, zp
    thread = SyncExecutor()
    rt = FS.SeatRuntime(zp, a, FS.SeatMapper(ops, lambda: thread, notify=lambda k: None), per_pair_mib={0: PAIR}, boss=VH.BOSS, fence=lambda: Fence(log))
    rt.hold_ex, rt.driver_free, rt.torch_cache_returnable = w.ex, w.card.free, lambda: returnable
    FS.install(rt)
    rt.engage(0)
    rt.tick(0)
    rt.mapped_pairs = rt._cap_pairs = (seats - 2) // 2
    w.ex.arena.set_k_cap(levels)                                                           # (the seats' start is an event at which the experts take what is over: back to the state asked for)
    w.ex._k_cache.clear()
    w.ex._stand()
    w.card.beside += w.card.free() - free
    w.rt = rt
    return w


@pytest.fixture(autouse=True)
def _seats():
    yield
    FS.install(None)


def _mapped(w):
    """The pair's pages are the card's from here on."""
    assert w.rt.inflight is not None and w.rt.inflight.kind == "map"
    w.card.beside += PAIR * len(w.rt.inflight.pairs)
    return w.card.free()


def test_924_free_702_asked_the_experts_leave_first_and_the_smallest_pass_still_fits(monkeypatch):
    w = _world(monkeypatch, 924.0)
    w.rt.want(4)
    left = _mapped(w)
    assert left - price(64) >= LINE and w.card.level < 135 and left - price(64) < LINE + 2 * LV      # the room came out of the experts' rows, whole levels, no more than it takes


def test_and_a_short_question_down_to_the_hard_line_beside_it(monkeypatch):
    """The width decision reads a pair that is on its way: it is taken off before a page is laid."""
    w = _world(monkeypatch, 924.0)
    w.rt.want(4)
    monkeypatch.setattr(CF, "seat_map_pending_bytes", lambda: int(PAIR * SL.MIB))          # (posted, not one page laid yet)
    f = w.fit
    f.pass_rest = 600
    rows = f.decide(1, first_rem=600)
    room = w.card.free() - PAIR - LINE
    assert price(rows) <= room + 1e-6 and f._over_hard() <= int(room * SL.MIB) + 1           # whatever width it is, pair and pass together stay over the line
    monkeypatch.setattr(CF, "seat_map_pending_bytes", lambda: 0)
    left = _mapped(w)
    assert left - price(rows) >= LINE - 1e-6


@pytest.mark.parametrize("why", ["the last table record is not acked by both peers yet", "the buffer-swap switch is published for a round head", "a map-up to 149 rows runs"])
def test_where_the_experts_cannot_leave_now_the_seat_waits_and_nothing_is_mapped(monkeypatch, why, caplog):
    w = _world(monkeypatch, 924.0)
    w.ex.refuse = why
    with caplog.at_level("INFO"):
        assert w.rt.want(4) == 2
    assert w.rt.inflight is None and w.card.free() == 924.0 and w.rt._blocked_n == 4 and "SEAT-PHYS wait" in caplog.text
    w.ex.refuse = ""                                                                       # it ends by itself: asked again, the room comes, the pair is mapped
    w.rt.event("test")
    w.rt.want(4)
    assert _mapped(w) - price(64) >= LINE


def test_torch_s_free_segments_count_for_the_pair_and_not_a_second_time_for_the_pass(monkeypatch):
    """The start's own figures: 924 + 187 returnable - 702 = 409 stood over the line -- and the pass behind it took 190 of them again."""
    w = _world(monkeypatch, 924.0, returnable=187.0)
    ok, why = w.rt._phys_fits(PAIR)
    assert not ok and "+ 460 MiB the smallest prompt pass takes behind it" in why
    monkeypatch.setattr(FS.SeatRuntime, "_next_page_mib", staticmethod(lambda: 0.0))      # as it was
    assert w.rt._phys_fits(PAIR)[0] is True


@pytest.mark.parametrize("reserve", [0.0, 300.0, 1000.0])
def test_the_users_reserve_stands_in_the_same_sum(monkeypatch, reserve):
    line = LINE + reserve + PAGE + PAIR
    assert _world(monkeypatch, line + 1, reserve=reserve).rt._phys_fits(PAIR)[0] is True
    w = _world(monkeypatch, line - 1, reserve=reserve)
    assert w.rt._phys_fits(PAIR)[0] is False
    w.rt.want(4)
    assert _mapped(w) - price(64) >= LINE + reserve                                        # .. and in the room the experts make


def test_a_pass_that_is_open_counts_once(monkeypatch):
    """An open pass down to the hard line: the pair waits for its bytes; its page is not asked for a second time behind it."""
    w = _world(monkeypatch, 2000.0, open_need=900.0)
    assert w.rt._phys_fits(PAIR)[0] is False
    w = _world(monkeypatch, LINE + 900.0 + PAIR + 1, open_need=900.0)
    ok, why = w.rt._phys_fits(PAIR)
    assert ok and "behind it" not in why


@pytest.mark.parametrize("beyond, in_room", [(0.0, 905.0), (300.0, 605.0), (0.0, 200.0)])
def test_the_room_lent_to_an_open_pass_counts_once_as_well(monkeypatch, beyond, in_room):
    """The open pass takes its bytes out of the room lent to it and gives them back at its end: the pass behind the pair has them then. Only what the smallest pass takes MORE than the open one is asked for on top."""
    need = LINE + PAIR + max(beyond + in_room, PAGE)
    ok, why = _world(monkeypatch, need + 1, open_need=beyond, in_room=in_room).rt._phys_fits(PAIR)
    assert ok, why
    ok, why = _world(monkeypatch, need - 1, open_need=beyond, in_room=in_room).rt._phys_fits(PAIR)
    assert not ok and ("(the pass's end rings the seat)" in why) and (("behind it" in why) is (beyond + in_room < PAGE))      # it waits for the open pass alone: its end asks again


def test_a_room_whose_rows_stay_mapped_gives_the_next_pass_its_share_by_itself(monkeypatch):
    """FORMHP-ROOM-VA: in front of every pass such a room hands the driver what the pass takes beside its pool, so nobody else leaves it that."""
    w = _world(monkeypatch, LINE + PAIR + 1)
    assert w.rt._phys_fits(PAIR)[0] is False
    monkeypatch.setattr(Arena, "room_pass_share_mib", lambda self: 502.0, raising=False)
    assert FS.SeatRuntime._next_page_mib() == 0.0 and w.rt._phys_fits(PAIR)[0] is True


def test_a_card_that_has_it_maps_at_once(monkeypatch):
    w = _world(monkeypatch, 2600.0)
    w.rt.want(4)
    assert _mapped(w) >= LINE + PAGE and w.card.level == 135                               # nobody leaves


def test_without_a_planner_the_hard_line_alone_as_before(monkeypatch):
    w = _world(monkeypatch, LINE + PAIR + 1)
    CF._ACTIVE_FIT[:] = []
    assert CF.page_pass_mib() == 0.0 and w.rt._phys_fits(PAIR)[0] is True
    CF._ACTIVE_FIT[:] = [types.SimpleNamespace(_need_fn=lambda *a, **k: 1 / 0, demand_fit=lambda: None, page=64)]
    assert CF.page_pass_mib() == 0.0
