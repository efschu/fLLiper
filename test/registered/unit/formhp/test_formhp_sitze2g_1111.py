# SPDX-License-Identifier: Apache-2.0
"""formhp-sitze2g-1111 (A5 review, M7 of the stand 70cbba7efd, ``SeatRuntime._want_ask`` ~:1572): the release after a REFUSED seat_book covers the PURE seat map too -- the
line is ``if gg is not None or g_sizes:`` and the refused map that never posted must STILL give the arena's room back (a pure seat map carries no rungs, so ``g_sizes``
alone would keep the lent place held on stock). The world is the one of test_formhp_sitze2a_1111: the arena MAKES room (RoomEx grows the card's free with ``set_seat_hold``),
RoomBoss grants the room on his floor and refuses the seat book (``boss.ok = False``). Since formhp-sitze2-1111 A2 the seat book answers FIRST, so the refused book waits WITHOUT
making any room; the released-after-the-room case is the room-that-does-not-come-after-a-granted-book (pinned in test_formhp_sitze2i_1111.py). The second pair of tests pins the OTHER A3 lines of the same method -- the graph
plan's ``g_mib``: the rung MiB the Hauptverteiler names are added to the card-0 budget BEFORE the physical check AND before the book (one decision, one book), so the
booking order at ``seat_book`` and the SEAT-PHYS line both carry pairs + rungs; with ``g_mib = 0`` the same card maps instead of waiting."""

from __future__ import annotations

import types

import pytest

from flliper.srt import formhp_seats as FS
from test_formhp_sitze2a_1111 import _world                          # the making-room world of sitze2a (FreeCard/RoomEx/RoomBoss behind it)
from test_formhp_seats_dyn_1109 import FakeBoss, FakeOps, Fence, SyncExecutor, _alloc, _clean, _rt, _zp  # noqa: F401


# ------------------------------------------------------------------------------------------------------------------------------------------
# M7 (70cbba7efd :1572): pure seat map + room GRANTED + seat_book refuses -> the place goes back although the map carries no rungs
# ------------------------------------------------------------------------------------------------------------------------------------------
def test_g_m7_refused_seat_book_leaves_the_pure_maps_place_where_it_stands(monkeypatch):
    rt, card, log, boss = _world(841.0, monkeypatch=monkeypatch)     # the boot's short card: the pairs alone do NOT fit
    boss.ok = False                                                  # his seat_book refuses
    free0 = card.free
    # formhp-sitze2-1111 A2: the Verteiler is asked BEFORE the room, so a refused book needs no give-back at all -- the arena never moved. Old expectation (HEAD 0e5f2fd13d):
    # boss.books non-empty with the release line running after the refusal. The give-back case of the new order (granted book, room fails) is pinned in
    # test_formhp_sitze2i_1111.py::test_c (booking goes back) and test_formhp_sitze2f_1111 (the made room goes back). M7's property -- no lent place stays on stock -- stands.
    assert rt.want(9) == 4
    assert len(boss.asks) == 1, "the Hauptverteiler decided first; his refusal IS the wait"
    assert boss.books == [], "no room was booked: the refusal came before any arena movement"
    assert rt.inflight is None and rt._blocked_n == 8 and rt.stats["waits"] == 1
    assert rt.stats.get("phys_waits", 0) == 0, "the wait is the refused BOOK, not the physical line"
    assert rt.hold_ex.calls == [] and rt._hold_mib == 0.0, "the arena never moved: nothing was lent, nothing to give back"
    assert card.free == pytest.approx(free0), "the experts kept their place throughout"


# ------------------------------------------------------------------------------------------------------------------------------------------
# the A3 ``g_mib`` lines of the same method: rungs' MiB on the booking AND on the physical check
# ------------------------------------------------------------------------------------------------------------------------------------------
def test_g_a_rungs_mib_sits_on_top_of_the_pairs_in_the_booking_of_the_ask(monkeypatch):
    rt, card, log, boss = _world(3000.0, monkeypatch=monkeypatch)    # a roomy card: the whole ask fits at once, no room needed
    boss.graph_plan_map = lambda n_seats, why="": ((16,), 250.0)     # the Hauptverteiler names rung 16 and its 250 MiB for 8 seats
    monkeypatch.setattr(FS, "big_pool", lambda: types.SimpleNamespace(rung=lambda sz: None))     # rung pools on: the plan is asked at all
    rt.want(9)
    assert boss.books == [], "the loaded ask still fits the roomy card: the booking goes straight to the Hauptverteiler"
    assert len(boss.asks) == 1 and boss.asks[0].mib == {0: pytest.approx(1658.0)}, \
        "SeatAsk.mib[0] = pairs 1408 + the rung's 250 MiB -- ``mib.get(0, 0.0) + g_mib`` books the rungs on the SAME ask"
    assert rt.inflight is not None and rt.inflight.kind == "map" and rt.inflight.graph_map == (16,)


def test_g_the_rungs_mib_loads_the_physical_check_the_ladder_steps_under_it(monkeypatch):
    # formhp-sitze2-1111 Abstufung: on this card the FULL loaded ask (pairs 1408 + rung 250 = 1658) leaves only 742 over the floor 912 -- old expectation (HEAD 0e5f2fd13d): the whole
    # ask waits. Now the ladder steps: the largest n' that pays the line WITH the rung's MiB on it is ONE pair + rung (704 + 250 = 954 leaves 1446) -- so the rung still LOADS every
    # candidate, and the step is what the loading costs this event. Without the rung on the candidates the pair-only ask would book 704 and no step-counter logic would ever see 250.
    rt, card, log, boss = _world(2400.0, monkeypatch=monkeypatch)
    boss.graph_plan_map = lambda n_seats, why="": ((16,), 250.0)
    monkeypatch.setattr(FS, "big_pool", lambda: types.SimpleNamespace(rung=lambda sz: None))
    assert rt.want(9) == 4
    assert rt.inflight is not None and rt.inflight.kind == "map" and len(rt.inflight.pairs) == 1, "the loaded step maps the pair that pays the line with the rung on it"
    assert len(boss.asks) == 1 and boss.asks[0].mib == {0: pytest.approx(954.0)}, \
        "the stepped SeatAsk carries pairs + rung -- the rung's MiB rides on every candidate (one decision, one book)"
    assert rt.inflight.graph_map == (16,) and rt.stats.get("ladder_steps", 0) == 1 and boss.books == [], \
        "the step already pays the line: no room ask; the rung plan still rides the job"
    rt2, card2, log2, boss2 = _world(2400.0, monkeypatch=monkeypatch)
    boss2.graph_plan_map = lambda n_seats, why="": ((16,), 0.0)      # the same rung plan without a MiB load
    monkeypatch.setattr(FS, "big_pool", lambda: types.SimpleNamespace(rung=lambda sz: None))
    rt2.want(9)
    assert rt2.inflight is not None and len(rt2.inflight.pairs) == 2 and rt2.stats.get("ladder_steps", 0) == 0, \
        "g_mib = 0 adds nothing: pairs-only the WHOLE card ask fits and the old path maps both pairs at once"
