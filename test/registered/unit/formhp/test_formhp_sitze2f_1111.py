# SPDX-License-Identifier: Apache-2.0
"""formhp-sitze2-1111 A3 (review, block): the pure seat map's ROOM ask at the Hauptverteiler carries ONLY the distance between the distributor's floor and the seat
floor -- the OPEN prefill chunk need beyond the room (``formhp_vram_ledger.open_need_beyond_room_mib``) is the PREFILL's need, not the seat's. Borrowing it into the
seat's room-hold held bytes on stock and contradicted. Since A3 the chunk need stays
in the map thread's check ``_phys_fits`` (floor + beyond, so no rc=-12 there); when the granted room still does not cover it, the seat takes the WAIT path: the made
room goes back at once (``_hold_release_step``), the SEAT-PHYS line names the open chunk, and the same ask comes again at the next event. beyond == 0 keeps the old
behavior byte-exact. Each test has a mutant (a red-first body asserted to fail through ``pytest.raises(AssertionError)``)."""

from __future__ import annotations

import logging

import pytest

from flliper.srt import formhp_seats as FS
from test_formhp_sitze2a_1111 import _world

# the world of sitze2a: cap 8 seats, one pair 704 MiB, 4 seats already granted, the arena's room follows ``set_seat_hold``; the seat floor is 912, the haus floor the
# registered one (near-OOM 400 when nothing is registered), the map's MiB 2 pairs x 704 = 1408


def _expected_book(rt) -> float:
    """1408 MiB of map + max(0, seat floor - haus floor); WITHOUT the open chunk need (that is the whole point of A3)."""
    return 1408.0 + max(0.0, rt._phys_floor_mib() - rt._haus_floor_mib())


# ------------------------------------------------------------------------------------------------------------------------------------------
# (1) an open chunk need 694 stays OUT of the room ask: the ask is the floor distance only, the map waits, the made room goes back, the wait names the chunk
# ------------------------------------------------------------------------------------------------------------------------------------------
def test_f_open_chunk_need_stays_out_of_the_ask_the_seat_waits_and_the_room_goes_back(monkeypatch, caplog):
    rt, card, log, boss = _world(841.0, open_need=1000.0, monkeypatch=monkeypatch)     # line = 912 + 1000 = 1912: beside it the room pays not even one pair (694: one, below)
    with caplog.at_level(logging.INFO, logger=FS.logger.name):
        assert rt.want(9) == 4
    assert boss.books and boss.books[0][1] == pytest.approx(_expected_book(rt)), \
        f"the room ask carries ONLY the floor distance -- old pinned 1408 + 694 + distance, A3 drops the beyond: {boss.books}"
    assert rt.inflight is None and rt._blocked_n == 8, "the chunk need still stands in the re-check's line (floor + beyond): the map waits, no map job"
    assert rt._hold_mib == 0, "the room the arena made for a map that waits goes back at once (nothing held on stock)"
    calls = rt.hold_ex.calls
    assert len(calls) >= 2 and calls[-1] <= calls[-2], "the last set_seat_hold is at or below the one the room-making did (the give-back)"
    assert card.free == 841.0, "the arena's place is back where it was before the ask"
    text = "\n".join(r.getMessage() for r in caplog.records)
    assert "SEAT-PHYS wait" in text and "waits for the open prefill chunk" in text, text
    assert "the open prefill chunk need beyond the room 1000 MiB" in text, "why_phys names the open need that blocks the re-check"


def test_f_the_pair_the_room_pays_beside_the_open_chunk_opens_and_the_rest_of_the_room_goes_back(monkeypatch):
    """qwen-sitzraum-1223: two pairs asked, the room made for both, and one of them fits beside the open chunk's 694 MiB (912 + 694 = 1606 <= 2320 - 704): it opens now; the other pair's place is
    not held on stock."""
    rt, card, log, boss = _world(841.0, open_need=694.0, monkeypatch=monkeypatch)
    rt.want(9)
    assert boss.books and boss.books[0][1] == pytest.approx(_expected_book(rt))         # the ask itself is unchanged: the chunk's need is not in it
    assert rt.inflight is not None and len(rt.inflight.pairs) == 1 and rt.stats.get("phys_waits", 0) == 0
    made = rt._hold_mib
    rt.tick(0)
    assert rt.granted == 6 and 0.0 < rt._hold_mib <= 704.0 < made                       # the mapped pair's place, no more


def test_f_mutant_beyond_back_in_the_ask_overbooks_the_room(monkeypatch):
    rt, card, log, boss = _world(841.0, open_need=694.0, monkeypatch=monkeypatch)
    orig = FS.SeatRuntime._graph_room

    def mutant(self, sizes, total_mib, why):                                            # the pre-A3 ask: the chunk need rides along in the room order
        extra = max(0.0, self._phys_floor_mib() + self._phys_beyond_mib() - self._haus_floor_mib()) if not sizes else 0.0
        dist = max(0.0, self._phys_floor_mib() - self._haus_floor_mib()) if not sizes else 0.0
        return orig(self, sizes, total_mib - dist + extra, why)

    monkeypatch.setattr(FS.SeatRuntime, "_graph_room", mutant)
    rt.want(9)
    with pytest.raises(AssertionError):
        assert boss.books and boss.books[0][1] == pytest.approx(_expected_book(rt)), "the mutant borrowed the prefill's need into the seat's room hold"


# ------------------------------------------------------------------------------------------------------------------------------------------
# (2) the chunk ends (open_need -> 0), the event rings: the SAME ask gets the room and maps
# ------------------------------------------------------------------------------------------------------------------------------------------
def test_f_after_the_chunk_end_the_same_ask_gets_room_and_maps(monkeypatch):
    rt, card, log, boss = _world(841.0, open_need=1000.0, monkeypatch=monkeypatch)
    rt.want(9)
    assert rt.inflight is None and rt.stats["phys_waits"] == 1
    from flliper.srt import formhp_vram_ledger as VL

    monkeypatch.setattr(VL, "open_need_beyond_room_mib", lambda: 0.0)                   # the chunk ended: its open need is paid
    rt.event("request_end")
    assert rt.want(9) == 4
    assert rt.inflight is not None and rt.inflight.kind == "map", "after the event the same request gets room and the map job runs"
    assert boss.books[-1][1] == pytest.approx(_expected_book(rt))
    rt.tick(0)
    assert rt.granted == 8 and rt._blocked_n == 0


# ------------------------------------------------------------------------------------------------------------------------------------------
# (3) beyond == 0: ask and result byte-equal to before the A3 edition
# ------------------------------------------------------------------------------------------------------------------------------------------
def test_f_no_open_need_ask_and_result_like_before(monkeypatch, caplog):
    rt, card, log, boss = _world(841.0, open_need=0.0, monkeypatch=monkeypatch)
    with caplog.at_level(logging.INFO, logger=FS.logger.name):
        rt.want(9)
    assert boss.books and boss.books[0][1] == pytest.approx(_expected_book(rt)), "distance-only extra IS the old total when beyond == 0 -- byte-equal"
    assert rt.inflight is not None and rt.inflight.kind == "map"
    rt.tick(0)
    assert rt.granted == 8 and rt._hold_mib > 0
    assert not [e for e in log if e[0] == "SEAT-PHYS"]
    text = "\n".join(r.getMessage() for r in caplog.records)
    assert "waits for the open prefill chunk" not in text, "without an open chunk the wait text stays byte-exact (the suffix is only for an open need)"
