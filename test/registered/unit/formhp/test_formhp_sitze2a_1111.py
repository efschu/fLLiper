# SPDX-License-Identifier: Apache-2.0
"""formhp-sitze2a-1111 (boot: ``FORMHP-SEATS SEAT-PHYS wait: 8 seats wanted, 4 granted -- driver free 841 MiB - 1408 MiB of this map < hard floor 912 MiB``,
9 requests waiting on 4 of 8 seats): the old ``if not fits and g_sizes:`` kept PURE seat maps (no graph rung) from the existing room path, so nobody ever asked the
Hauptverteiler beside such a map. Since sitze2a the pure map books on the SAME ``_graph_room`` -> ``graph_resume_book`` with size 0, the arena's seat place makes the
room, the booking follows. ONE line for both sides: the plan check counts the open prefill chunk need beyond the room exactly like the map thread (boot:
rc -12 beside a check that only saw the floor), and the extra MiB of the pure map's ask aligns the Hauptverteiler's own floor with that line. Maps WITH rungs keep
booking as always -- and a refused seat_book runs their release step byte-equal to the old ``if g_sizes:``. Each test has a mutant (a red-first body asserted to
fail through ``pytest.raises(AssertionError)``)."""

from __future__ import annotations

import logging
import types

import pytest

from flliper.srt import formhp_seats as FS
from flliper.srt import formhp_vram_haus as H
from test_formhp_seathold_1110 import FakeEx
from test_formhp_seats_dyn_1109 import FakeBoss, FakeOps, Fence, SyncExecutor, _alloc, _zp  # noqa: F401

MIB = 1 << 20


@pytest.fixture(autouse=True)
def _no_other_width(monkeypatch):
    """Another file's width decision would price the smallest pass behind a pair (formhp_seats._next_page_mib, qwen-1224)."""
    from flliper.srt import formhp_chunk_fit as cf

    monkeypatch.setattr(cf, "_ACTIVE_FIT", [])


# ------------------------------------------------------------------------------------------------------------------------------------------
# a world whose arena MAKES room when asked (the card's free follows ``set_seat_hold``), and a boss with the resume/room book
# ------------------------------------------------------------------------------------------------------------------------------------------
class FreeCard:
    """The driver's free MiB; the arena's seat hold gives place: free grows by the hold's increase."""

    def __init__(self, free_mib):
        self.free = float(free_mib)
        self.hold_mib = 0.0

    def __call__(self):
        return self.free


class RoomEx(FakeEx):
    def __init__(self, log, card, refuse=False):
        super().__init__(log, refuse=refuse)
        self.card = card

    def set_seat_hold(self, nbytes):
        super().set_seat_hold(nbytes)
        new = nbytes / MIB
        self.card.free += new - self.card.hold_mib
        self.card.hold_mib = new


class RoomBoss(FakeBoss):
    """The Hauptverteiler's ``graph_resume_book`` in miniature: live free less HIS floor covers the MiB, else ``room_fn`` makes the rest, the free is read again.
    Books the pure seat map the same way (size 0); every book lands in ``books`` as ``(size, mib, why)``."""

    def __init__(self, card, floor=656.0, **kw):
        super().__init__(**kw)
        self.card, self.books, self.FLOOR = card, [], float(floor)

    def graph_plan_map(self, n_seats, why=""):
        return (), 0.0

    def graph_plan_release(self, n_seats, why=""):
        return (), 0.0

    def graph_resume_book(self, size, mib, why="", room_fn=None):       # the real signature, miniature
        need, cap0 = float(mib), self.card.free - self.FLOOR
        self.books.append((int(size), need, why))
        if need <= cap0:
            return H.GraphGrant(True, need, cap0, 0.0, "fits")
        got = 0.0
        if room_fn is not None:
            r = room_fn(need - cap0)
            got = float(r[0] if isinstance(r, tuple) else r)
        cap1 = self.card.free - self.FLOOR
        return H.GraphGrant(need <= cap1, need, cap1, got, "after room" if need <= cap1 else "short")


def _world(free_mib, *, refuse=False, open_need=0.0, seat_floor=912.0, haus_floor=None, pairs0=1, boss=None, monkeypatch=None, cap=8):
    """The boot's geometry: cap 8 seats, one pair 704 MiB; the engage already ran (``pairs0`` pairs mapped -> 2 + 2*pairs0 seats granted)."""
    card = FreeCard(free_mib)
    zp = _zp(cap=cap)
    log = []
    a = _alloc(size=40 if cap <= 8 else 8 * cap, hot=zp.a_cap)
    ex_thread = SyncExecutor()
    ops = FakeOps(log)
    ops.alloc, ops.zp = a, zp
    mapper = FS.SeatMapper(ops, lambda: ex_thread, notify=lambda k: log.append(("wake", k)))
    if boss is None:
        boss = RoomBoss(card, floor=float(FS.SeatRuntime._haus_floor_mib()) if haus_floor is None else haus_floor)
    rt = FS.SeatRuntime(zp, a, mapper, per_pair_mib={0: 704.0}, boss=boss, fence=lambda: Fence(log))
    rt.hold_ex = RoomEx(log, card, refuse=refuse)
    rt.driver_free = card
    FS.install(rt)
    if monkeypatch is not None:
        monkeypatch.setattr(FS.SeatRuntime, "_phys_floor_mib", staticmethod(lambda: float(seat_floor)))
        from flliper.srt import formhp_vram_ledger as VL

        monkeypatch.setattr(VL, "open_need_beyond_room_mib", lambda: float(open_need))
    rt.engage(0)
    rt.tick(0)
    rt.mapped_pairs = rt._cap_pairs = int(pairs0)
    return rt, card, log, boss


# ------------------------------------------------------------------------------------------------------------------------------------------
# (1) the PURE seat ask (no graph rung) books its room on the existing path -- size 0 -- the arena makes it, the booking follows (boot)
# ------------------------------------------------------------------------------------------------------------------------------------------
def test_a_seat_ask_that_does_not_fit_books_its_room_at_the_hauptverteiler_and_maps(monkeypatch, caplog):
    rt, card, log, boss = _world(841.0, monkeypatch=monkeypatch)          # the boot's 841 MiB driver free
    assert rt.granted == 4                                                # the boot: 4 seats already granted
    rt.want(9)                                                            # 9 waiting requests clamp to the cap of 8 seats
    assert boss.books and boss.books[0][0] == 0, "the PURE seat map books with size 0 -- the rung-less case of the SAME book"
    assert boss.books[0][1] >= 1408.0, "two pairs of 704 MiB were booked as room at the Hauptverteiler"
    assert "admission n=8" in boss.books[0][2]
    assert card.free > 841.0 and rt.hold_ex.calls and rt.hold_ex.calls[-1] > 0, "the arena gave the place (set_seat_hold)"
    assert boss.asks, "after the room: the seat booking itself runs at the Hauptverteiler"
    assert rt.inflight is not None and rt.inflight.kind == "map"
    rt.tick(0)
    assert rt.granted == 8 and rt._blocked_n == 0 and rt._hold_mib > 0
    assert not [e for e in log if e[0] == "SEAT-PHYS"], "no wait line: the room came before the map"


def test_a_mutant_with_the_and_g_sizes_gate_the_pure_seat_map_never_starts(monkeypatch):
    rt, card, log, boss = _world(841.0, monkeypatch=monkeypatch)
    monkeypatch.setattr(FS.SeatRuntime, "_graph_room", lambda self, sizes, total_mib, why: None)   # old gate: only maps WITH rungs reached the room maker
    rt.want(9)
    with pytest.raises(AssertionError):
        assert rt.inflight is not None and boss.books, "no room was made: 9 requests sit on 4 seats while the arena still holds the place"


def test_a_refused_room_is_the_wait_as_before_named_and_asks_no_map(monkeypatch, caplog):
    rt, card, log, boss = _world(841.0, refuse=True, monkeypatch=monkeypatch)
    with caplog.at_level(logging.INFO, logger=FS.logger.name):
        assert rt.want(9) == 4
    assert rt.granted == 4 and rt.inflight is None and rt._blocked_n == 8
    assert rt.stats["waits"] == 1 and rt.stats["phys_waits"] == 1
    assert card.free == 841.0, "a refused give-back keeps the place exactly as it was"
    text = "\n".join(r.getMessage() for r in caplog.records)
    assert "SEAT-PHYS wait" in text and "room for the seats refused" in text, text
    # formhp-sitze2-1111 A2: the Verteiler is asked FIRST now (his decision before any arena movement), so a room that later fails still ran exactly one seat_book.
    # Old expectation: `assert not boss.asks` ("the seat booking runs only after the room") -- the pendeling this Auflage removes. Everything else in this test stands.
    assert len(boss.asks) == 1, "the Hauptverteiler decided before the room was made"


def test_a_no_room_answer_anywhere_is_the_wait_as_before(monkeypatch, caplog):
    rt, card, log, boss = _world(841.0, boss=FakeBoss(), monkeypatch=monkeypatch)     # the double answers plans and the seat book, but has no resume book
    monkeypatch.setattr(H, "GRAPH_ONLY", types.SimpleNamespace(graph_resume_book=lambda size, mib, why="", room_fn=None: None))   # and neither has the process's one
    with caplog.at_level(logging.INFO, logger=FS.logger.name):
        rt.want(9)
    assert rt.granted == 4 and rt.inflight is None and rt._blocked_n == 8 and rt.stats["phys_waits"] == 1
    assert "no room book at the Hauptverteiler" in "\n".join(r.getMessage() for r in caplog.records)


def test_a_the_room_falls_back_to_the_process_hauptverteiler_when_the_boss_lacks_the_book(monkeypatch):
    rt, card, log, boss = _world(841.0, boss=FakeBoss(), monkeypatch=monkeypatch)     # ``book_boss``: a double without ``graph_resume_book`` still books at GRAPH_ONLY
    seen = []

    def graph_resume_book(size, mib, why="", room_fn=None):                           # the real signature, miniature: his room_fn makes the place (RoomEx grows the card)
        seen.append((int(size), float(mib), why))
        got = float(room_fn(float(mib))[0]) if room_fn is not None else 0.0
        return H.GraphGrant(True, float(mib), card.free, got, "after room")

    monkeypatch.setattr(H, "GRAPH_ONLY", types.SimpleNamespace(graph_resume_book=graph_resume_book))
    rt.want(9)
    assert seen and seen[0][0] == 0 and seen[0][1] >= 1408.0, "the pure seat map booked its room at the process's Hauptverteiler"
    assert rt.inflight is not None and rt.inflight.kind == "map"


# ------------------------------------------------------------------------------------------------------------------------------------------
# (2) ONE line: the plan check counts the open chunk need beyond the room like the map thread; the extra of the pure map's ask aligns the two floors
# ------------------------------------------------------------------------------------------------------------------------------------------
def test_b_the_plan_check_is_the_map_threads_line_down_to_the_text(monkeypatch):
    rt, card, log, boss = _world(3529.0, open_need=350.0, monkeypatch=monkeypatch)     # the boot
    ok, why = rt._phys_fits(2284.0)
    assert why == ("driver free 3529 MiB - 2284 MiB of this map < hard floor 912 MiB "
                   "+ the open prefill chunk need beyond the room 350 MiB = 1262 MiB"), why
    assert not ok, "1245 MiB left beside the line 912 + 350: the map thread answers rc -12, so must the plan check"
    from flliper.srt import formhp_vram_ledger as VL

    monkeypatch.setattr(VL, "open_need_beyond_room_mib", lambda: 0.0)
    ok, why = rt._phys_fits(2284.0)
    assert why == "driver free 3529 MiB - 2284 MiB of this map >= hard floor 912 MiB", why
    assert ok                                                         # no open chunk: the floor alone, as before


def test_b_mutant_the_floor_only_line_passes_what_the_map_thread_refuses(monkeypatch):
    rt, card, log, boss = _world(3529.0, open_need=350.0, monkeypatch=monkeypatch)
    old = lambda self, need: (self._phys_free_mib() - need >= self._phys_floor_mib(), "old")   # noqa: E731
    monkeypatch.setattr(FS.SeatRuntime, "_phys_fits", old)
    with pytest.raises(AssertionError):
        assert not rt._phys_fits(2284.0)[0], "the mutant says it fits, the map thread says rc -12"


def test_b_the_room_ask_carries_the_open_chunk_need_too(monkeypatch):
    rt, card, log, boss = _world(841.0, open_need=694.0, monkeypatch=monkeypatch)      # line = 912 + 694 = 1606
    rt.want(9)
    fh = rt._haus_floor_mib()
    # formhp-sitze2-1111 A3: the pure map's ask carries ONLY the DISTANCE from his floor to the seat floor -- the open prefill chunk need (here 694) is the PREFILL's
    # need, not the seat's, so it stays out of the room ask (prefill room back after every pass, nothing held on stock). Old expectation: total >= 1408 + 694 +
    # max(0, 912 - fh); new precise value: total == 1408 + max(0, seat floor - haus floor), beyond NOT contained. With the chunk still open the map then WAITS (sitze2f).
    assert boss.books and boss.books[0][1] == pytest.approx(1408.0 + max(0.0, rt._phys_floor_mib() - fh)), boss.books


def test_b_the_extra_makes_his_line_equal_the_seats_line_on_a_low_card(monkeypatch):
    # formhp-sitze2-1111 A3: the open chunk need is no longer part of the ask, so this alignment test runs WITHOUT one (open_need 350 -> 0); the distance-extra alone
    # still lifts his weaker floor to the seats' floor and the map goes through. With an open chunk the seat WAITs instead -- pinned in test_formhp_sitze2f_1111.py.
    rt, card, log, boss = _world(1100.0, open_need=0.0, monkeypatch=monkeypatch)       # haus floor 400 < seat floor 912
    rt.want(9)
    assert rt.inflight is not None and rt.inflight.kind == "map", \
        "with the extra the room comes JUST to the seats' floor; without it the re-check would still wait"


def test_b_mutant_extra_dropped_leaves_the_recheck_short(monkeypatch):
    rt, card, log, boss = _world(1100.0, open_need=0.0, monkeypatch=monkeypatch)       # formhp-sitze2-1111 A3: beyond == 0, the byte-exact case of the ask
    orig = FS.SeatRuntime._graph_room

    def mutant(self, sizes, total_mib, why):                                            # the ask without the alignment: the map's MiB alone
        extra = max(0.0, self._phys_floor_mib() + self._phys_beyond_mib() - self._haus_floor_mib()) if not sizes else 0.0
        return orig(self, sizes, total_mib - extra, why)

    monkeypatch.setattr(FS.SeatRuntime, "_graph_room", mutant)
    rt.want(9)
    with pytest.raises(AssertionError):
        assert rt.inflight is not None and len(rt.inflight.pairs) == 2, "the room stopped at HIS floor 400: both pairs do not fit (one does: qwen-sitzraum-1223)"


# ------------------------------------------------------------------------------------------------------------------------------------------
# (c) maps WITH rungs keep the OLD release behavior byte-equal: a refused seat_book runs ``_hold_release_step`` even when the card fit WITHOUT a room ask
# ------------------------------------------------------------------------------------------------------------------------------------------
def test_c_a_rung_map_that_fits_without_a_room_book_still_runs_the_release_when_the_book_refuses(monkeypatch):
    rt, card, log, boss = _world(3000.0, boss=RoomBoss(FreeCard(3000.0), floor=400.0, ok=False), monkeypatch=monkeypatch)     # ok=False: the seat_book refuses
    boss.graph_plan_map = lambda n_seats, why="": ((16,), 0.0)                                                                  # the plan names rung 16 -> g_sizes non-empty
    monkeypatch.setattr(FS, "big_pool", lambda: types.SimpleNamespace())                                                        # rung pools on: the plan is asked at all
    calls = []
    orig = FS.SeatRuntime._hold_release_step

    def spy(self, why):
        calls.append(why)
        return orig(self, why)

    monkeypatch.setattr(FS.SeatRuntime, "_hold_release_step", spy)
    assert rt.want(9) == 4                                                      # fits=True (no room ask: boss.books stays empty), THEN the book refuses
    assert boss.books == [] and len(boss.asks) == 1
    assert calls == ["graph room unused"], calls                                # byte-equal to the old `if g_sizes:`: the release runs although no room was made
    assert rt.inflight is None and rt.stats["waits"] == 1 and rt._blocked_n == 8


def test_c_mutant_gg_only_skips_the_release_for_a_rung_map_that_fits(monkeypatch):
    rt, card, log, boss = _world(3000.0, boss=RoomBoss(FreeCard(3000.0), floor=400.0, ok=False), monkeypatch=monkeypatch)
    boss.graph_plan_map = lambda n_seats, why="": ((16,), 0.0)
    monkeypatch.setattr(FS, "big_pool", lambda: types.SimpleNamespace())
    calls = []

    def mutant(self, why):                         # the mutant's CALL-SITE rule: release only AFTER a room book (`gg is not None`; here gg is None, seen at boss.books)
        if self.boss.books:
            calls.append(why)

    monkeypatch.setattr(FS.SeatRuntime, "_hold_release_step", mutant)
    rt.want(9)
    assert not calls, "the mutant skipped the release: the held place of the refused rung map stays held"
    with pytest.raises(AssertionError):
        assert calls == ["graph room unused"], "the good rule runs the release for maps WITH rungs even without a room ask"


def test_b_the_room_goes_back_with_the_unmap(monkeypatch):
    rt, card, log, boss = _world(841.0, monkeypatch=monkeypatch)
    rt.want(9)
    rt.tick(0)
    held = rt._hold_mib
    assert held > 0
    free_held = card.free
    rt.live = 0
    rt._shrink_to(0, "request_end")
    rt.tick(0)
    assert rt._hold_mib < held, "``_hold_release_step`` follows the unmap: the place goes back to the experts"
    assert card.free < free_held
