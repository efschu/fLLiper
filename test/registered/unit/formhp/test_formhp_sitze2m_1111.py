# SPDX-License-Identifier: Apache-2.0
"""formhp-sitze2-1111 B-1 (review): ``want(n)`` with ``n <= granted`` ENDS the blocked ask on the spot. The blockage was noted for a BIGGER want; when a later, smaller demand is
covered by the seats already granted, a stale ``_blocked_n`` would keep ``tick``'s signature-check and ``_waiter``'s MiB answering for an ask nobody holds anymore. The clear is the
same one the granted book path runs after its MAP job posted. Everything else in ``want`` stays byte-equal: a demand covered WITHOUT a prior blockage answers from the granted seats
with nothing booked (old path), the not-engaged guard is untouched."""

from __future__ import annotations

import pytest

from flliper.srt import formhp_seats as FS   # noqa: F401  (the module under test)
from test_formhp_sitze2a_1111 import RoomBoss, FreeCard, _world  # noqa: F401


# ------------------------------------------------------------------------------------------------------------------------------------------
# (a) a refused bigger ask + a demand the granted seats cover -> the blockage is gone, the NEXT bigger ask books again without waiting for an event
# ------------------------------------------------------------------------------------------------------------------------------------------
def test_a_a_demand_the_granted_seats_cover_ends_the_blocked_ask_on_the_spot(monkeypatch):
    rt, card, log, boss = _world(3000.0, boss=RoomBoss(FreeCard(3000.0), ok=False), monkeypatch=monkeypatch)   # ok=False: the seat_book refuses -- the wait path
    assert rt.granted == 4
    assert rt.want(9) == 4
    assert rt._blocked_n == 8 and rt._blocked_mib == pytest.approx({0: 1408.0}), "the refused ask blocked with its MiB"
    assert boss.asks[-1].mib == pytest.approx(rt._blocked_mib), "the waiter's figure is exactly the refused ask's booking"
    assert rt._waiter(0) == pytest.approx(1408.0)
    assert rt.want(4) == 4                                                 # a demand the GRANTED seats cover -- the answer is the granted seats, and the blockage ends here
    assert rt._blocked_n == 0 and rt._blocked_mib == {}, "the stale blockage is cleared exactly as the granted book path clears it"
    assert rt._waiter(0) == 0.0, "with the blockage gone the redistribute step sees nobody waiting"
    assert rt.want(9) == 4                                                 # the bigger ask comes again at once: the clear re-opened it WITHOUT an event and without a clock
    assert len(boss.asks) == 2 and boss.asks[0].mib == pytest.approx(boss.asks[1].mib), "one fresh book per demand -- the same ask, booked again"
    assert rt._blocked_n == 8, "the second refusal blocked again as before"


# ------------------------------------------------------------------------------------------------------------------------------------------
# (b) a covered demand WITHOUT a prior blockage is the old early answer byte-equal: nothing booked, nothing counted
# ------------------------------------------------------------------------------------------------------------------------------------------
def test_b_a_covered_demand_without_a_blockage_stays_the_old_early_answer(monkeypatch):
    rt, card, log, boss = _world(3000.0, monkeypatch=monkeypatch)
    assert rt.granted == 4
    asks0, books0, rets0 = len(boss.asks), len(boss.books), len(boss.returns)   # the engage's own books stand before the ask -- the early answers must not add to them
    waits0, posted0 = rt.stats.get("waits", 0), rt.stats.get("books", 0)
    assert rt.want(4) == 4 and rt.want(3) == 4                             # n <= granted: the early answer, no ask at all
    assert len(boss.asks) == asks0 and len(boss.books) == books0 and len(boss.returns) == rets0
    assert rt.stats.get("waits", 0) == waits0 and rt.stats.get("books", 0) == posted0 and rt.inflight is None
    assert rt._blocked_n == 0 and rt._blocked_mib == {}
