# SPDX-License-Identifier: Apache-2.0
"""formhp-sitze2c-1111 (stage 2c, boot): the STRANDED line of an unmap job NAMES its holders -- the zone and the ids a live state held at the end
fence ("hot ids [4, 5], track ids [...]"). The holder is read ONLY on the map thread after in_use said True (the rare STRANDED case; a normal unmap pays nothing),
from the fence's snapshot the shrink already enqueued -- no second device read, no read on the scheduler thread. The naming caps at the first 8 ids per zone plus
the count beyond them; the existing STRANDED cadence stays (the naming decorates the existing line, it never adds one). Every behavioral claim is pinned by a real mutation of python/flliper/srt/formhp_seats.py (the ``if job.stranded:`` guard at ``SeatMapper._run``, the zone split in
``Ops.held_ids``, the ``ids[:8]`` cap in ``_held_names``, the ``stats["stranded_ids"]`` write in ``SeatRuntime._stranded``); the red/green evidence of each mutant run
lives in the A5 report, not in these bodies."""

from __future__ import annotations

import logging

from flliper.srt import formhp_seats as FS
from test_formhp_seats_dyn_1109 import (FakeBoss, FakeOps, Fence, SyncExecutor, _alloc, _clean, _rt, _zp)  # noqa: F401


def _strand_after_five_hot_draws(caplog=None):
    """The boot's shape: 5 seats live, hot ids 1..5 drawn (ids 4, 5 sit in pair 0), then the shrink to 0 pairs strands on those two ids."""
    rt, a, log, ex, boss = _rt()
    rt.want(5)
    rt.tick(4)
    [int(a.alloc_hot(1)) for _ in range(5)]          # hot ids 1..5: ids 4 and 5 are pair 0's window, ids 1..3 are the fixed range below it
    rt.live = 0
    return rt, a, log


def _stranded_text(caplog):
    return "\n".join(r.getMessage() for r in caplog.records if "STRANDED" in r.getMessage())


# ------------------------------------------------------------------------------------------------------------------------------------------
# (c) STRANDED names its holder: zone and ids
# ------------------------------------------------------------------------------------------------------------------------------------------
def test_c_a_stranded_unmap_names_the_holding_zone_and_the_ids(caplog):
    rt, a, log = _strand_after_five_hot_draws()
    with caplog.at_level(logging.INFO, logger=FS.logger.name):
        rt._shrink_to(0, "request_end")
        rt.tick(0)                                   # the mailbox: STRANDED -> the naming goes into the line and the stats
    assert rt.stats["stranded"] == 1
    held = rt.stats["stranded_ids"]
    assert sorted(held["hot"]) == [4, 5] and held["track"] == []   # the pair window is ids 4..7: ids 1..3 (fixed range) are not the pair's holders
    assert sorted(rt.stats["stranded_ids"]["hot"]) == [4, 5]       # the last seen holder view stays in the stats
    text = _stranded_text(caplog)
    assert "hot ids [4, 5]" in text, text
    assert "track ids []" in text, text


def test_c_a_held_track_id_is_named_in_the_track_zone(caplog):
    rt, a, log, ex, boss = _rt()
    rt.want(5)
    rt.tick(4)
    a.slot_used[10] = True                           # a track id of pair 0's window (8..15) held by a live state
    a.slot_used[17] = True                           # and one of pair 1's (16..23)
    rt.live = 0
    with caplog.at_level(logging.INFO, logger=FS.logger.name):
        rt._shrink_to(0, "request_end")
        rt.tick(0)
    held = rt.stats["stranded_ids"]
    assert held["hot"] == [] and sorted(held["track"]) == [10, 17]
    text = _stranded_text(caplog)
    assert "hot ids [], track ids [10, 17]" in text, text


def test_c_many_held_ids_are_capped_at_eight_per_zone_plus_the_count(caplog):
    rt, a, log, ex, boss = _rt()
    rt.want(5)
    rt.tick(4)
    a.slot_used[8:24] = True                         # all 16 track ids of both pairs held
    rt.live = 0
    with caplog.at_level(logging.INFO, logger=FS.logger.name):
        rt._shrink_to(0, "request_end")
        rt.tick(0)
    held = rt.stats["stranded_ids"]
    assert len(held["track"]) == 16, "the stats keep the full holder view"
    text = _stranded_text(caplog)
    assert "track ids [8, 9, 10, 11, 12, 13, 14, 15] +8 more" in text, text


def test_c_a_clean_unmap_names_nothing_and_pays_nothing():
    calls = []
    rt, a, log, ex, boss = _rt()
    orig = FS.Ops.held_ids

    def counting(self, pairs, snap=None):
        calls.append(1)
        return orig(self, pairs, snap)

    FS.Ops.held_ids = counting                       # before any job runs: every held_ids call is counted
    try:
        rt.want(5)
        rt.tick(4)                                   # the map jobs: no STRANDED, no naming read
        rt.live = 0
        rt._shrink_to(0, "request_end")              # nothing holds an id of pairs 0..1 -> the unmap runs clean
        rt.tick(0)
    finally:
        FS.Ops.held_ids = orig
    assert rt.stats["stranded"] == 0 and rt.mapped_pairs == 0
    assert calls == [], "the holder naming is the rare STRANDED case only: a clean unmap reads no ids"
