# SPDX-License-Identifier: Apache-2.0
"""formhp-sitze2-1111 B-2 (review): ``surplus_notify("seat-served")`` fires ONCE on the SUCCESS path of ``SeatRuntime._map_done`` -- the seat is served, the surplus accounting
hears it. A refused book (no map at all) stays silent; a MAP FAILED keeps its own give-back (``seat_return`` + ``_hold_release_step``) and adds nothing. The world is the one of
test_formhp_sitze2a_1111: cap 8 seats, pair 704 MiB, floor seats 4 at boot; the executor is the arena executor with a ``surplus_notify`` recorder on top (the real KV-elastic one
carries it; ``hasattr`` guards the recorder for runtimes without an installed executor). Each test has a real-source mutant (drop the notify / let it fire on refusals too)."""

from __future__ import annotations

from flliper.srt import formhp_seats as FS   # noqa: F401  (the module under test)
from test_formhp_sitze2a_1111 import RoomBoss, FreeCard, RoomEx, _world  # noqa: F401


class NotifyEx(RoomEx):
    """The arena executor with the surplus ear of the real KV-elastic one: ``surplus_notify`` records its source."""

    def __init__(self, log, card, refuse=False):
        super().__init__(log, card, refuse=refuse)
        self.notes = []

    def surplus_notify(self, source):
        self.notes.append(str(source))


# ------------------------------------------------------------------------------------------------------------------------------------------
# (a) the served map notifies exactly once, with the source the KV tick's deliver reads
# ------------------------------------------------------------------------------------------------------------------------------------------
def test_a_a_served_map_notifies_seat_served_once(monkeypatch):
    rt, card, log, boss = _world(3000.0, monkeypatch=monkeypatch)          # the card fits from the start: one seat_book, the map posts
    ex = NotifyEx(log, card)
    rt.hold_ex = ex
    assert rt.want(9) == 4 and rt.inflight is not None
    assert ex.notes == [], "the booking itself does not notify -- the seat is not served yet"
    rt.tick(0)                                                             # the map job ends: 8 seats
    assert rt.granted == 8
    assert ex.notes == ["seat-served"], ex.notes


# ------------------------------------------------------------------------------------------------------------------------------------------
# (b) the refusals stay silent: no served seat, no notify -- neither a refused book nor a second ask on top of a standing one
# ------------------------------------------------------------------------------------------------------------------------------------------
def test_b_a_refused_book_notifies_nothing(monkeypatch):
    rt, card, log, boss = _world(3000.0, boss=RoomBoss(FreeCard(3000.0), ok=False), monkeypatch=monkeypatch)   # ok=False: the seat_book refuses
    ex = NotifyEx(log, card)
    rt.hold_ex = ex
    assert rt.want(9) == 4 and rt.inflight is None
    assert rt.want(9) == 4                                                 # the blocked ask re-reads the granted seats: still no notify
    assert ex.notes == [], ex.notes
    assert rt.stats["waits"] == 1 and rt.stats.get("books", 0) == 0
