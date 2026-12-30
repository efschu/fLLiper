# SPDX-License-Identifier: Apache-2.0
"""formhp-mambaneg-1110 (7xc5 died: ``alloc_req_slots runs out of memory ... mamba_available=-7844, mamba_total=105``).

THE CHAIN (boot_weg2_dkrnfnvfp4bbar1sw311100817_9165f2a639, lines 4088-5140 and 49193-49293):
  * the warm hold did not come (``HOLD warmup NOT held``), so the seats follow the demand: ``admission_cap -> SeatRuntime.want``;
  * ``want`` books through ``BOSS.seat_book``; the household's surplus probe (``default_surplus_probe -> measure_event_avail ->
    prefill_startable_now``, formhp-surplus3 A1 / surplus5 A5-K) asks the scheduler's ``prefill_can_start``, and that calls
    ``get_num_allocatable_reqs`` -- which is ``admission_cap -> want`` AGAIN, before the first ``want`` set ``inflight`` (it sets it after the book);
  * 331 nested asks (the recursion limit ends the nesting) = 331 seat books and 331 MAP jobs of the same pairs [0, 1, 2];
    ``_map_done`` adds ``len(job.pairs)`` per job: ``mapped_pairs`` 3 -> 993 for a zone of 3 pairs;
  * the next request end shrinks 993 -> 3: ``zone_pend`` arms 990 pairs of ids, ``available_size = len(free) - pend_n`` = 76 - 7920 = -7844.

The tests: (a) the nested ask is no ask (one book, one job), (b) a MAP job that does not start at the admission cap is a named duplicate, (c) the
allocator names an impossible zone shrink at the ARMING (stack at the cause) and a counter below zero from an impossible pend at the read."""

from __future__ import annotations

import logging
import types

import pytest
import torch

from flliper.srt import formhp_chunk_fit as CF
from flliper.srt import formhp_scheduler_hooks as HK
from flliper.srt import formhp_seats as FS
from flliper.srt import formhp_statecache as S
from flliper.srt import formhp_vram_haus as H
from flliper.srt.mem_cache.allocator import mamba as M
from flliper.srt.mem_cache.allocator.mamba import MambaSlotAllocator
from test_formhp_seats_dyn_1109 import FakeBoss, _alloc, _boss, _rt, _zp


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for k in (FS.ENV, FS.ENV_BASE, S.ENV, S.ENV_SPARE):
        monkeypatch.delenv(k, raising=False)
    S._STATE.clear()
    S._DETACHED.clear()
    S._DECLARED.clear()
    FS._RING.update(streams=[], arenas=[])
    FS.reset_for_tests()
    FS._ENGAGE.update(tried=False, why="")
    H.reset_for_tests()
    CF.set_prefill_startable(None)
    yield
    CF.set_prefill_startable(None)
    S._STATE.clear()
    S._DETACHED.clear()
    FS.reset_for_tests()
    H.reset_for_tests()


class _Sched:
    """The scheduler's face the production chain touches: a waiting queue (the CXXWARM rows) and the seat count, which IS ``admission_cap``."""

    def __init__(self):
        self.waiting_queue = [object()] * 4
        self.chunked_req = None
        self.running_batch = types.SimpleNamespace(reqs=[])
        self.last_batch = None
        self.depth = 0
        self.max_depth = 0

    def get_num_allocatable_reqs(self, bs):
        self.depth += 1
        self.max_depth = max(self.max_depth, self.depth)
        try:
            got = FS.admission_cap(self, int(bs))
            return 0 if got is None else got
        finally:
            self.depth -= 1


def _production_chain(monkeypatch, free_mib=3000.0):
    """The REAL Hauptverteiler (``seat_book`` with its surplus probe), the REAL ``prefill_can_start`` registered as the startable fact; the probe is the
    one call ``measure_event_avail`` makes (``prefill_startable_now``) -- the CUDA free read around it is not the point."""
    boss, _h = _boss(free_mib=free_mib)
    sched = _Sched()
    CF.set_prefill_startable(lambda: HK.prefill_can_start(sched))

    def probe():
        CF.prefill_startable_now()
        return {"avail_mib": 3000.0, "line_mib": 0.0, "note": "test"}

    boss.surplus_probe = probe
    asks = []
    orig = boss.seat_book

    def counting(ask):
        asks.append(ask)
        return orig(ask)

    boss.seat_book = counting
    return boss, sched, asks


# ------------------------------------------------------------------------------------------------------------------------
# (a) the cause: a nested ask inside the book is the same event, not a second ask
# ------------------------------------------------------------------------------------------------------------------------
def test_a_nested_admission_inside_the_seat_book_is_no_second_ask_one_book_one_job(monkeypatch):
    boss, sched, asks = _production_chain(monkeypatch)
    rt, a, log, ex, _ = _rt(boss=boss, hold=True)
    ex.release()
    rt.tick(0)
    ex.hold = False
    asks.clear()
    log.clear()
    FS.admission_cap(sched, 0)
    assert len(asks) == 1, f"{len(asks)} seat books for ONE admission event (nested ask through prefill_can_start -> get_num_allocatable_reqs -> want)"
    maps = [e for e in log if e[0] == "map"]
    assert len(maps) == rt.zp.pairs_for(min(4, rt.zp.cap_seats)), "one MAP job: each pair of the grow mapped once"
    rt.drain()
    assert rt.mapped_pairs == rt._cap_pairs == rt.zp.pairs_for(min(4, rt.zp.cap_seats)) <= rt.zp.pairs
    assert sched.max_depth <= 2, "the nested question must be answered without descending again"


def test_the_nested_question_still_answers_with_the_granted_seats_a_read_not_a_book(monkeypatch):
    boss, sched, asks = _production_chain(monkeypatch)
    rt, a, log, ex, _ = _rt(boss=boss, hold=True)
    ex.release()
    rt.tick(0)
    rt._asking = True                    # inside an ask in progress
    try:
        assert FS.admission_cap(sched, 0) == rt.granted and not asks and rt.inflight is None
    finally:
        rt._asking = False


def test_the_flag_is_released_when_the_ask_raises(monkeypatch):
    rt, a, log, ex, boss = _rt(hold=True)
    ex.release()
    rt.tick(0)
    boom = RuntimeError("book exploded")
    boss.seat_book = lambda ask: (_ for _ in ()).throw(boom)
    with pytest.raises(RuntimeError, match="book exploded"):
        rt.want(4)
    assert rt._asking is False, "a raised ask left the re-entrancy flag set: no seat would ever be asked again"


def test_mutant_without_the_guard_the_chain_books_many_times_and_inflates_the_pairs(monkeypatch):
    """The danger direction: with the guard taken out (the flag never holds, both layers: ``want`` and ``admission_cap``) the same chain nests until the recursion
    limit -- this is the 7xc5 boot. The test above is red then."""
    monkeypatch.setattr(FS.SeatRuntime, "_asking", property(lambda s: False, lambda s, v: None), raising=False)
    boss, sched, asks = _production_chain(monkeypatch)
    rt, a, log, ex, _ = _rt(boss=boss, hold=True)
    ex.release()
    rt.tick(0)
    ex.hold = False
    asks.clear()
    FS.admission_cap(sched, 0)
    assert len(asks) > 1, "the mutant must reproduce the nesting (else this test pins nothing)"
    rt.drain()
    # the second wall holds: the duplicates are named (MAP DUPLICATE) and the counters stay inside the zone -- the pair counter alone would have run to ~3 x the asks
    assert rt.mapped_pairs <= rt.zp.pairs and rt.stats.get("map_duplicates", 0) >= 1


# ------------------------------------------------------------------------------------------------------------------------
# (b) a MAP job that does not start at the admission cap is a named duplicate: it never moves the pair counters
# ------------------------------------------------------------------------------------------------------------------------
def test_a_duplicate_map_job_is_named_and_does_not_move_the_pair_counters(caplog):
    rt, a, log, ex, boss = _rt(hold=True)
    ex.release()
    rt.tick(0)
    ex.hold = False
    rt.want(4)
    rt.drain()
    pairs, cap = rt.mapped_pairs, rt._cap_pairs
    returns = len(boss.returns)
    dup = FS.Job("map", [0], 2, cause="admission n=4")
    dup.ok = True
    with caplog.at_level(logging.ERROR, logger="flliper.srt.formhp_seats"):
        rt.mapper.mb.put(dup)
        rt.drain()
    assert (rt.mapped_pairs, rt._cap_pairs) == (pairs, cap) and rt.mapped_pairs <= rt.zp.pairs
    assert any("MAP DUPLICATE" in r.getMessage() for r in caplog.records)
    assert len(boss.returns) == returns + 1, "the duplicate's booking goes back to the Hauptverteiler (a double book would stay on the ledger)"
    assert rt.inflight is None


def test_mutant_map_done_without_the_duplicate_check_inflates_the_pairs(monkeypatch):
    """The danger direction of (b): the check taken out, the duplicate's pairs are added again."""
    src_check = FS.SeatRuntime._map_done

    def no_check(self, job, defer_ring=False):
        job.pairs = tuple(range(int(self._cap_pairs), int(self._cap_pairs) + len(job.pairs)))   # as if the job had been planned at the cap: the check passes
        return src_check(self, job, defer_ring)

    rt, a, log, ex, boss = _rt(hold=True)
    ex.release()
    rt.tick(0)
    ex.hold = False
    rt.want(4)
    rt.drain()
    base = rt._cap_pairs
    monkeypatch.setattr(FS.SeatRuntime, "_map_done", no_check)
    dup = FS.Job("map", [0], 2, cause="admission n=4")
    dup.ok = True
    rt.mapper.mb.put(dup)
    rt.drain()
    assert rt._cap_pairs == base + 1, "without the check the duplicate's pair is added again"


# ------------------------------------------------------------------------------------------------------------------------
# (c) the allocator: an impossible zone shrink is named at the ARMING; a counter below zero from an impossible pend at the read
# ------------------------------------------------------------------------------------------------------------------------
def _zone_alloc(size=105):
    zp = _zp(cap=8)
    a = MambaSlotAllocator(size, "cpu")
    a.set_hot_limit(zp.a_cap)
    a.set_seat_lowest(True)
    return zp, a


def test_zone_pend_with_ids_beyond_the_zone_cap_is_a_named_error_with_the_numbers():
    zp, a = _zone_alloc()
    tw = zp.step * zp.track_per_seat
    # the 7xc5 arming (``SeatRuntime._shrink_to`` with ``mapped_pairs`` = 993): the hot range is clamped by ``hot_for_pairs``, the TRACK range is not --
    # (a_cap + 3*tw, a_cap + 993*tw] = 990 pairs x 8 ids = 7920 pending ids above the zone's cap
    bad = {"hot": (zp.hot_for_pairs(3), zp.hot_for_pairs(993), zp.a_cap), "track": (zp.a_cap + 3 * tw, zp.a_cap + 993 * tw, zp.a_cap + zp.track_ids)}
    with pytest.raises(M.MambaZonePendInvalid, match=r"track.*cap"):
        a.zone_pend(bad)
    assert a.zone_pend_ranges() == {} and a.available_size() == len(a.free_slots), "a refused arming changes nothing"


def test_zone_pend_with_a_cap_above_the_pool_is_a_named_error():
    zp, a = _zone_alloc(size=20)
    with pytest.raises(M.MambaZonePendInvalid, match="pool"):
        a.zone_pend({"track": (zp.a_cap, zp.a_cap + 5, 40)})


def test_a_valid_shrink_still_arms_and_the_counter_is_len_free_minus_pending():
    zp, a = _zone_alloc()
    a.set_zone_limit(None, zp.a_cap, "hot")
    a.set_zone_limit(None, zp.a_cap + zp.track_ids, "track")
    n0 = len(a.free_slots)
    a.zone_pend({"hot": (zp.hot_for_pairs(1), zp.hot_for_pairs(3), zp.a_cap)})
    pend = zp.hot_for_pairs(3) - zp.hot_for_pairs(1)
    assert a.available_size() == n0 - pend and a.available_size() >= 0
    a.zone_unpend()
    assert a.available_size() == n0


def test_a_counter_below_zero_from_a_pend_larger_than_the_pool_is_named_at_the_read():
    zp, a = _zone_alloc()
    a._zone_pend = {"hot": (3, 3 + 7920, zp.a_cap)}      # written around zone_pend (the 7xc5 state): 7920 pending ids in a pool of 105
    with pytest.raises(M.MambaCounterNegative, match=r"pending.*7920"):
        a.available_size()


def test_a_pending_shrink_that_holds_ids_in_use_is_not_an_error_the_map_thread_decides_stranded():
    zp, a = _zone_alloc(size=30)
    a.set_zone_limit(None, zp.a_cap, "hot")
    a.set_zone_limit(None, zp.a_cap + zp.track_ids, "track")
    got = [int(a.alloc_hot(1)) for _ in range(5)]
    assert got == [1, 2, 3, 4, 5]
    a.zone_pend({"hot": (zp.hot_for_pairs(0), zp.hot_for_pairs(2), zp.a_cap)})   # ids 4..7: 4, 5 in use
    assert isinstance(a.available_size(), int)                                  # may be small, may be negative -- STRANDED unpends it; no raise
    a.zone_unpend()


def test_the_double_free_of_a_mamba_slot_is_still_a_named_error():
    a = MambaSlotAllocator(10, "cpu")
    x = a.alloc(1)
    a.free(x)
    with pytest.raises(M.MambaSlotDoubleFree):
        a.free(x)
        a.alloc(1)           # the deferred check is read at the next allocator call
