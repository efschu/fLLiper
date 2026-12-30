# SPDX-License-Identifier: Apache-2.0
"""formhp-sitze2-1111 A2 (review, Block ``SeatRuntime._want_ask``): the HAUPTVERTEILER decides FIRST, the room comes SECOND.
Before A2 a short card got its room from the arena FIRST (the coldest experts dropped to their RAM copy -- a real cost) and the seat book decided AFTER that; a refused
book left the made room as dead cost and the experts pendled out and back. Now: refused book -> NO arena movement at all; granted book -> THEN the room, and the SAME
grant posts the map (one seat_book per event); room fails after a granted book -> the booking goes back with the SAME MiB (``seat_return(mib=...)`` undoes what
``seat_book`` added to ``_seat_mib``), the made room goes back with it, the wait is named as before. Card fits from the start -> unchanged path (book, post)."""

from __future__ import annotations

import logging

import pytest

from flliper.srt import formhp_seats as FS
from test_formhp_sitze2a_1111 import _world, RoomBoss, FreeCard, RoomEx  # noqa: F401  (the sitze2a world: the arena MAKES room, the boss books like the real one)


# ------------------------------------------------------------------------------------------------------------------------------------------
# (1) short card, the Verteiler REFUSES the seat: the arena was never touched -- no room, no expert movement, the wait is his refusal
# ------------------------------------------------------------------------------------------------------------------------------------------
def test_a_refused_seat_book_leaves_the_arena_where_it_stands(monkeypatch, caplog):
    boss = RoomBoss(FreeCard(841.0), ok=False)                                   # ok=False: seat_book answers "warten" like FakeBoss's refused grant
    rt, card, log, boss = _world(841.0, boss=boss, monkeypatch=monkeypatch)
    boss.card = card                                                             # the boss answers on the SAME card the runtime reads
    assert rt.granted == 4
    rets0 = len(boss.returns)                                                    # the engage's own give-back already stands; from here the refusal must not add one
    with caplog.at_level(logging.INFO, logger=FS.logger.name):
        assert rt.want(9) == 4
    assert rt.hold_ex.calls == [], "the refusal came BEFORE any room: the arena never moved (no set_seat_hold)"
    assert boss.books == [], "no room was booked -- the room comes only after the Verteiler said yes"
    assert len(boss.asks) == 1 and len(boss.returns) == rets0, "one ask, nothing to give back: the book itself refused BEFORE any room was made"
    assert rt.inflight is None and rt._blocked_n == 8, "the wait path: no MAP job, the ask waits for an event"
    assert rt.stats["waits"] == 1 and rt.stats.get("phys_waits", 0) == 0
    assert card.free == 841.0, "the card is exactly as it was: a refused book cost nothing"
    text = "\n".join(r.getMessage() for r in caplog.records)
    assert "before any room was made" in text, text                               # the INFO line names HIS refusal as the reason of the wait


# ------------------------------------------------------------------------------------------------------------------------------------------
# (2) short card, the Verteiler says YES: THEN the room is made, and the SAME grant posts the map -- seat_book runs exactly ONCE
# ------------------------------------------------------------------------------------------------------------------------------------------
def test_b_granted_book_then_room_and_the_same_grant_posts_the_map(monkeypatch):
    boss = RoomBoss(FreeCard(841.0))
    rt, card, log, boss = _world(841.0, boss=boss, monkeypatch=monkeypatch)
    boss.card = card
    assert rt.want(9) == 4
    assert len(boss.asks) == 1, "ONE seat_book for the event: the map posts with the SAME grant, never a second booking"
    assert boss.books and boss.books[0][0] == 0, "his yes came first; only then the pure seat map books its room (size 0)"
    assert rt.hold_ex.calls and rt.hold_ex.calls[-1] > 0 and card.free > 841.0, "the arena gave the place AFTER the granted book"
    assert rt.inflight is not None and rt.inflight.kind == "map" and rt.inflight.room_made
    assert rt.stats["books"] == 1 and rt._blocked_n == 0
    rt.tick(0)
    assert rt.granted == 8, "the map ran: 8 seats"


# ------------------------------------------------------------------------------------------------------------------------------------------
# (3) the Verteiler says YES but the ROOM fails: the booking goes back with the SAME MiB, the room with it, the wait names it
# ------------------------------------------------------------------------------------------------------------------------------------------
def test_c_a_granted_book_with_a_failed_room_returns_the_booking_and_waits(monkeypatch):
    boss = RoomBoss(FreeCard(841.0))
    rt, card, log, boss = _world(841.0, boss=boss, refuse=True, monkeypatch=monkeypatch)   # RoomEx refuses set_seat_hold: the room does not come
    boss.card = card
    rets0 = len(boss.returns)                                                    # the engage's own give-back stands before the ask; the room's failure adds exactly one
    assert rt.want(9) == 4
    assert len(boss.asks) == 1 and len(boss.returns) == rets0 + 1, "the grant stood but the room did not come: the booking goes back once"
    n_after, why, mib = boss.returns[-1]
    assert mib == boss.asks[-1].mib == {0: pytest.approx(1408.0)}, "the return names exactly the MiB the book counted for this ask (his _seat_mib closes one to one)"
    assert why.startswith("room after the seat grant did not come")
    assert rt.inflight is None and rt._blocked_n == 8, "the wait path: no MAP job after a room that did not come"
    assert rt.stats["waits"] == 1 and rt.stats["phys_waits"] == 1


# ------------------------------------------------------------------------------------------------------------------------------------------
# (4) the card fits from the start: the path is what it was (one seat_book, the map posts, no room book anywhere)
# ------------------------------------------------------------------------------------------------------------------------------------------
# ------------------------------------------------------------------------------------------------------------------------------------------
# (5) the guard `if gg is not None:` in the WAIT path: when no room was booked at all, a hold that already stands stays as it is
# ------------------------------------------------------------------------------------------------------------------------------------------
def test_e_a_wait_without_a_room_book_leaves_a_standing_hold_alone(monkeypatch):
    import types

    from flliper.srt import formhp_vram_haus as H
    from test_formhp_seats_dyn_1109 import FakeBoss

    boss = FakeBoss()                                                              # no resume/room book on this boss ...
    monkeypatch.setattr(H, "GRAPH_ONLY", types.SimpleNamespace(graph_resume_book=lambda *a, **k: None))   # ... and none on the process's one either: gg stays None
    rt, card, log, boss = _world(3000.0, boss=boss, monkeypatch=monkeypatch)
    assert rt.make_graph_room(1800.0)[0] == 1800.0 and rt._hold_mib == 1800.0, "a hold stands from an earlier resume"
    calls0 = len(rt.hold_ex.calls)
    card.free = 841.0                                                              # the next ask is short on the card
    assert rt.want(9) == 4 and rt.inflight is None and rt.stats["phys_waits"] == 1
    assert rt._hold_mib == 1800.0 and len(rt.hold_ex.calls) == calls0, \
        "no room was made for this map (gg None): the wait must not shrink the place the boot already holds"


def test_d_a_card_that_fits_from_the_start_is_the_old_path(monkeypatch):
    boss = RoomBoss(FreeCard(3000.0))
    rt, card, log, boss = _world(3000.0, boss=boss, monkeypatch=monkeypatch)     # 3000 - 1408 >= the seat floor: fits without a room
    boss.card = card
    assert rt.want(9) == 4
    assert len(boss.asks) == 1 and boss.books == [], "no room book on a fitting card -- the room path stays the short card's"
    assert rt.hold_ex.calls == [], "the arena never moves when the card fits from the start"
    assert rt.inflight is not None and rt.inflight.kind == "map" and rt.stats["books"] == 1
    rt.tick(0)
    assert rt.granted == 8 and rt._blocked_n == 0
