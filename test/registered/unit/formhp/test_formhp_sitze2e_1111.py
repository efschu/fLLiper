# SPDX-License-Identifier: Apache-2.0
"""formhp-sitze2e-1111 (review, block): a PURE seat map (no graph rung) whose card was short got its room from the arena as a seat hold
(``make_graph_room`` -> ``set_seat_hold``; since sitze2a the pure map books on the same room path with size 0). When the map job then FAILS, the
old failure branch of ``_map_done`` ran ``_hold_release_step`` only for jobs that carried rungs (``if job.graph_map:``) -- a PURE map leaves the
lent place as stock at the arena (never hold VRAM on stock, give it back at once). FIX: the job carries a ``room_made`` marker (set
in ``_want_ask`` when the room grant was ok) and the failure branch releases on ``job.graph_map or job.room_made``. The success path is unchanged
(the place stays held while the pages stay mapped; ``_unmap_done`` gives it back). Each check pairs the good rule with its mutant read."""

from __future__ import annotations

from flliper.srt import formhp_seats as FS
from test_formhp_sitze2a_1111 import FreeCard, RoomBoss, RoomEx, _world  # noqa: F401  (the pattern's world: arena, card, boss)
from test_formhp_seats_dyn_1109 import FakeBoss, FakeOps, Fence, SyncExecutor, _alloc, _zp  # noqa: F401

MIB = 1 << 20


def _boom(p):
    raise RuntimeError("cuMemCreate 739 MiB for pair %d: rc=-12" % p)


# ------------------------------------------------------------------------------------------------------------------------------------------
# (a) PURE seat map: room made, the map fails -> the failure branch of ``_map_done`` gives the arena's place back (marker ``room_made``)
# ------------------------------------------------------------------------------------------------------------------------------------------
def test_a_pure_seat_map_that_fails_after_the_room_returns_the_place_to_the_card(monkeypatch):
    rt, card, log, boss = _world(1083.0, monkeypatch=monkeypatch)              # the tight card: free 1083, the Hauptverteiler's floor 656
    rt.mapper.ops.map_pair = _boom                                             # the map job fails: cuMemCreate rc=-12
    held_before = rt._hold_mib
    rt.want(9)                                                                 # the pure seat ask: room at the Hauptverteiler, the MAP job posted (and run through SyncExecutor)
    job = rt.inflight
    assert job is not None and job.kind == "map"
    assert boss.books and boss.books[0][0] == 0, "the pure map booked its room with size 0 -- the arena made the place"
    assert rt.hold_ex.calls and rt.hold_ex.calls[-1] > held_before * MIB, "the arena lent the seat place (set_seat_hold grew)"
    assert job.room_made is True, "the job carries the marker: this map's ask got a room grant"
    held_map = rt._hold_mib
    free_held = card.free
    calls_held = len(rt.hold_ex.calls)
    assert job.ok is False, "the map thread recorded the failure"
    rt.tick(0)                                                                 # reads the mailbox: the FAILED branch of ``_map_done`` runs
    assert rt.stats["map_failed"] == 1
    assert len(rt.hold_ex.calls) > calls_held and rt.hold_ex.calls[-1] < held_map * MIB, \
        "the failed pure map gave the room back: set_seat_hold was called with a SMALLER value"
    assert rt._hold_mib < held_map, "the hold shrank with the failed map (never stock at the arena)"
    assert card.free < free_held, "the card got the room's bytes back"


def test_a_mutant_without_the_room_marker_keeps_the_place_as_stock(monkeypatch):
    # the REAL mutant reads here: with ``if job.graph_map:`` alone a PURE map (graph_map empty) never runs the release on a map failure.
    # The mutant is played on the source (the one condition); this body states what the good rule must show.
    rt, card, log, boss = _world(1083.0, monkeypatch=monkeypatch)
    rt.mapper.ops.map_pair = _boom
    rt.want(9)
    held_map = rt._hold_mib
    free_held = card.free
    rt.tick(0)
    assert rt._hold_mib < held_map, "the good rule gives the place back; the mutant keeps it held although the map failed"
    assert card.free < free_held


# ------------------------------------------------------------------------------------------------------------------------------------------
# (b) NEGATIVE: a failure WITHOUT a made room does not run the release (the 8-seat path stays byte-identical)
# ------------------------------------------------------------------------------------------------------------------------------------------
def test_b_a_failure_without_a_made_room_runs_no_release(monkeypatch):
    rt, card, log, boss = _world(3000.0, monkeypatch=monkeypatch)              # the card fits without a room ask: gg stays None
    calls = []
    orig = FS.SeatRuntime._hold_release_step

    def spy(self, why):
        calls.append(why)
        return orig(self, why)

    monkeypatch.setattr(FS.SeatRuntime, "_hold_release_step", spy)
    rt.mapper.ops.map_pair = _boom
    held_before = rt._hold_mib
    rt.want(9)
    assert boss.books == [] and rt.inflight.room_made is False, "no room was made: no marker"
    rt.tick(0)
    assert calls == [], "no room, no release step: the failed pure map changed nothing about the hold"
    assert rt._hold_mib == held_before and rt.stats["map_failed"] == 1
