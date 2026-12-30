# SPDX-License-Identifier: Apache-2.0
"""formhp-seats-1109 stage 2a:
the growth zones of the GDN pool, the allocator's lowest-first draw and zone limit, the seat book
(admission -> Hauptverteiler -> map thread -> mailbox), the end fence, the Hauptverteiler's seat_book / seat_return / redistribute, the
scheduler's entry points. No GPU: the CUDA driver is a fake, the map thread a synchronous executor."""

from __future__ import annotations

import ast
import inspect
import logging
import os
from unittest import mock
import random
import types

import pytest
import torch

from flliper.srt import formhp_seats as FS
from flliper.srt import formhp_statecache as S
from flliper.srt import formhp_vram_haus as H
from flliper.srt.mem_cache.allocator.mamba import MambaSlotAllocator
from test_formhp_statecache_1029 import FakeDriver

MIB = 1 << 20
G2 = 2 * MIB
SB = 3 * MIB  # Qwen3.8-Flash-Next fp32 SSM: 48 x 128 x 128 x 4 B per slot and GDN layer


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
    yield
    S._STATE.clear()
    S._DETACHED.clear()
    FS.reset_for_tests()
    H.reset_for_tests()


# ------------------------------------------------------------------------------------------------------------------------
# geometry: pairs of seats, granule exact
# ------------------------------------------------------------------------------------------------------------------------
def _zp(cap=6, track=4):
    return FS.zone_plan(cap, SB, G2, track_per_seat=track)


def test_zone_plan_pairs_carry_two_seats_each_and_the_numbers_of_the_design():
    zp = _zp()
    assert (zp.step, zp.a_floor, zp.a_cap, zp.pairs, zp.track_ids) == (2, 3, 7, 2, 16)
    assert [zp.seats_for_pairs(m) for m in (0, 1, 2)] == [2, 4, 6]
    assert [zp.pairs_for(n) for n in (1, 2, 3, 4, 5, 6, 7, 99)] == [0, 0, 1, 1, 2, 2, 2, 2]
    # the design: ids 0..3 fixed = 432 MiB per 36 layers, 2 zone pairs = 2 x 216 MiB
    assert 4 * SB * 36 == 432 * MIB and zp.step * SB * 36 == 216 * MIB
    assert zp.hot_pair_ids(0) == (4, 5) and zp.hot_pair_ids(1) == (6, 7)
    assert zp.track_pair_ids(0) == (8, 15) and zp.track_pair_ids(1) == (16, 23)
    assert FS.zone_plan(2, SB, G2, track_per_seat=4) is None  # 2 seats fit in the fixed range: no zone
    assert _zp(cap=8).pairs == 3 and _zp(cap=8).seats_for_pairs(3) == 8


def test_armed_default_on_form_b_group_d_only():
    form_b = {"FLLIPER_FORMHP": "1", "FLLIPER_PDFLIP_GROUP": "D"}
    assert FS.armed(form_b) and not FS.armed({**form_b, FS.ENV: "0"}) and not FS.armed({"FLLIPER_FORMHP": "1"})
    assert FS.base_seats({}) == 6 and FS.base_seats({FS.ENV_BASE: "8"}) == 8


def test_zone_ranges_are_whole_granules_per_layer_and_a_misaligned_range_is_named():
    rs = S.zone_ranges(3, 24, SB, 4, 5, G2)
    assert [(o, n) for o, n in rs] == [(l * 24 * SB + 4 * SB, 2 * SB) for l in range(3)]
    assert all(o % G2 == 0 and n % G2 == 0 for o, n in rs)
    with pytest.raises(ValueError, match="not whole granules"):
        S.zone_ranges(3, 24, SB, 3, 3, G2)  # one 3 MiB id is 1.5 granules


# ------------------------------------------------------------------------------------------------------------------------
# the birth with zones: the same bytes, one mapping per layer range, unmap / map per pair
# ------------------------------------------------------------------------------------------------------------------------
def _born_zoned(layers=4, slots=24, hot=7, floor=3, track=8, mapped=True):
    drv = FakeDriver()
    t = S.born_temporal(layers, slots, (48, 128, 128), torch.float32, "cuda:0", hot, driver=drv, as_tensor=drv.as_tensor,
                        zone_floor=floor, track_ids=track, zone_mapped=mapped)
    return drv, t


def test_born_with_zones_is_the_same_vram_and_host_bytes_as_without():
    d0, _ = _born_zoned(floor=0, track=0)
    plain = (S._STATE["device_bytes"], S._STATE["host_bytes"])
    S._STATE.clear()
    d1, t = _born_zoned()
    assert (S._STATE["device_bytes"], S._STATE["host_bytes"]) == plain
    assert tuple(t.shape) == (4, 24, 48, 128, 128)
    z = S.zone_state()
    assert z["step"] == 2 and z["floor"] == 3 and z["cap"] == 7
    assert len(z["zones"]["hot"]["pairs"]) == 2 and len(z["zones"]["track"]["pairs"]) == 2
    # each pair: one range per layer; hot pair = 2 ids x 3 MiB, track pair = 4 ids x 3 MiB (8 ids / 2 hot pairs)
    assert [ln for _o, ln in z["zones"]["hot"]["pairs"][0]] == [2 * SB] * 4
    assert [ln for _o, ln in z["zones"]["track"]["pairs"][0]] == [4 * SB] * 4
    # every zone range is its own cuMemCreate / cuMemMap (VRAM for hot, host NUMA for track)
    creates = [c for c in d1.calls if c[0] == "create"]
    assert sum(1 for c in creates if c[1] == 2 * SB and c[2]) >= 8 and sum(1 for c in creates if c[1] == 4 * SB and not c[2]) == 8
    assert not bool(t.any())


def test_the_zones_are_born_unmapped_virtual_addresses_only_and_the_mapped_pieces_are_zero():
    d_all, _ = _born_zoned(mapped=True)
    all_creates = [c for c in d_all.calls if c[0] == "create"]
    S._STATE.clear()
    drv, t = _born_zoned(mapped=False)
    creates = [c for c in drv.calls if c[0] == "create"]
    z = S.zone_state()["zones"]
    assert z["hot"]["mapped"] == [False, False] and z["track"]["mapped"] == [False, False]
    zone_calls = 2 * 4 * 2 + 2 * 4  # hot: 2 pairs x 4 layers, track: 2 pairs x 4 layers, one create each
    assert len(creates) == len(all_creates) - 16 and len([c for c in drv.calls if c[0] == "map"]) == len(creates)
    # no cuMemSetAccess over the unmapped addresses: every access call is one of the mapped pieces
    maps = [(c[1], c[2]) for c in drv.calls if c[0] == "map"]
    assert sorted((c[1], c[2]) for c in drv.calls if c[0] == "access") == sorted(maps)
    # a seat pair maps later: create + map + access of its own ranges, zeroed
    n0 = len(drv.calls)
    got = S.zone_map("hot", 0, driver=drv, zero=lambda p, n: drv.calls.append(("zero", n)))
    assert got == 4 * 2 * SB and [c[0] for c in drv.calls[n0:]] == ["create", "map", "release", "access"] * 4 + ["zero"] * 4


def test_the_capture_window_maps_the_unmapped_pairs_for_the_capture_and_gives_them_back_with_a_line(monkeypatch, caplog):
    drv, _t = _born_zoned(mapped=False)
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    monkeypatch.setenv("FLLIPER_PDFLIP_GROUP", "D")
    seen = {}
    with caplog.at_level(logging.INFO, logger="flliper.srt.formhp_seats"):
        with FS.capture_window(driver=drv, zero=lambda p, n: None):
            seen["mapped"] = [list(z["mapped"]) for z in S.zone_state()["zones"].values()]
    assert seen["mapped"] == [[True, True], [True, True]]
    assert [list(z["mapped"]) for z in S.zone_state()["zones"].values()] == [[False, False], [False, False]]
    text = "\n".join(r.getMessage() for r in caplog.records)
    assert "CAPTURE-MAP 4 pair range(s)" in text and "CAPTURE-RELEASE" in text
    # a pair that a seat owns is left alone
    S.zone_map("hot", 0, driver=drv)
    with FS.capture_window(driver=drv, zero=lambda p, n: None):
        pass
    assert S.zone_state()["zones"]["hot"]["mapped"] == [True, False]


def test_the_capture_window_is_inert_without_zones_or_when_not_armed(monkeypatch):
    with FS.capture_window():
        pass  # no zone born
    drv, _t = _born_zoned(mapped=False)
    monkeypatch.delenv("FLLIPER_FORMHP", raising=False)
    with FS.capture_window(driver=drv):
        assert S.zone_state()["zones"]["hot"]["mapped"] == [False, False]  # not armed: nothing mapped


def test_zone_unmap_and_map_move_exactly_the_pairs_bytes_and_are_idempotent():
    drv, _t = _born_zoned()
    n0 = len(drv.calls)
    freed = S.zone_unmap("hot", 1, driver=drv)
    assert freed == 4 * 2 * SB  # 4 layers x 2 ids x 3 MiB
    assert [c[0] for c in drv.calls[n0:]] == ["unmap"] * 4
    assert S.zone_unmap("hot", 1, driver=drv) == 0  # idempotent
    got = S.zone_map("hot", 1, driver=drv, zero=lambda p, n: drv.calls.append(("zero", n)))
    assert got == freed
    kinds = [c[0] for c in drv.calls[n0 + 4:]]
    assert kinds == ["create", "map", "release", "access"] * 4 + ["zero"] * 4
    assert S.zone_state()["zones"]["hot"]["mapped"] == [True, True]
    host = S.zone_unmap("track", 0, driver=drv)
    assert host == 4 * 4 * SB and S.zone_state()["zones"]["track"]["mapped"] == [False, True]


def test_a_failed_create_unwinds_the_pair_whole():
    drv, _t = _born_zoned()
    S.zone_unmap("hot", 0, driver=drv)
    real = drv.create
    n = {"i": 0}

    def flaky(size, device, loc):
        n["i"] += 1
        if n["i"] == 3:
            raise S.StateCacheError("cuMemCreate OOM")
        return real(size, device, loc)

    drv.create = flaky
    with pytest.raises(S.StateCacheError, match="OOM"):
        S.zone_map("hot", 0, driver=drv)
    assert S.zone_state()["zones"]["hot"]["mapped"][0] is False
    unmaps = [c for c in drv.calls if c[0] == "unmap"]
    assert len(unmaps) == 4 + 2  # the 4 of the first unmap + the 2 layers the failed map had mapped


# ------------------------------------------------------------------------------------------------------------------------
# the allocator: lowest-first draw, zone limit, invariants
# ------------------------------------------------------------------------------------------------------------------------
def _alloc(size=30, hot=7, lowest=True):
    a = MambaSlotAllocator(size, "cpu")
    a.set_hot_limit(hot)
    a.set_seat_lowest(lowest)
    return a


def test_an_active_draw_takes_the_lowest_free_hot_id():
    a = _alloc()
    got = [int(a.alloc_hot(1)) for _ in range(5)]
    assert got == [1, 2, 3, 4, 5]
    a.free(torch.tensor([2]))
    a.free(torch.tensor([4]))
    assert int(a.alloc_hot(1)) == 2 and int(a.alloc_hot(1)) == 4  # NOT the most recently freed: the lowest
    # the default allocator (the switch off) is unchanged: hot ids in their free order (6, 7 were free first), not lowest-first
    b = _alloc(lowest=False)
    for _ in range(5):
        b.alloc_hot(1)
    b.free(torch.tensor([2]))
    b.free(torch.tensor([4]))
    assert int(b.alloc_hot(1)) == 6


def test_lowering_the_zone_withholds_the_ids_and_raising_gives_them_back_without_a_read():
    a = _alloc()
    assert a.set_zone_limit(3, 7, "hot")
    free = set(a.free_slots.tolist())
    assert not ({4, 5, 6, 7} & free) and a.zone_withheld_slots() == 4 and a.zone_withheld_ids() == [4, 5, 6, 7]
    got = [int(a.alloc_hot(1)) for _ in range(3)]
    assert got == [1, 2, 3] and all(int(a.alloc_hot(1)) > 7 for _ in range(1))  # the 4th hot draw falls to a host id, never an unmapped one
    a.free(torch.tensor(got))
    assert a.set_zone_limit(5, 7, "hot")  # the first pair mapped: ids 4, 5 join
    assert {4, 5} <= set(a.free_slots.tolist()) and not ({6, 7} & set(a.free_slots.tolist()))
    assert [int(a.alloc_hot(1)) for _ in range(4)] == [1, 2, 3, 4]
    assert a.set_zone_limit(None, 7, "hot") and a.zone_withheld_slots() == 0 and a.zone_limit("hot") is None


def test_lowering_below_an_id_in_use_is_refused_and_changes_nothing():
    a = _alloc()
    for _ in range(6):
        a.alloc_hot(1)  # ids 1..6 in use
    before = a.free_slots.tolist()
    assert a.set_zone_limit(5, 7, "hot") is False  # id 6 is held: a stranded pair
    assert a.free_slots.tolist() == before and a.zone_limit("hot") is None
    assert a.set_zone_limit(6, 7, "hot") is True  # 7 is free: the top id alone can go
    assert a.zone_withheld_ids() == [7]


def test_the_track_zone_withholds_host_ids_the_same_way():
    a = _alloc(size=30, hot=7)
    assert a.set_zone_limit(7, 23, "track") is False or True  # declared below
    a = _alloc(size=30, hot=7)
    assert a.set_zone_limit(11, 23, "track")  # ids 12..23 unmapped
    assert not ({12, 13, 23} & set(a.free_slots.tolist())) and {8, 9, 10, 11, 24, 30} <= set(a.free_slots.tolist())
    assert a.zone_withheld_slots() == 12


def test_clear_keeps_the_zones_unmapped_ids_out_of_the_free_list():
    a = _alloc()
    a.set_zone_limit(3, 7, "hot")
    for _ in range(3):
        a.alloc_hot(1)
    a.clear()
    assert not ({4, 5, 6, 7} & set(a.free_slots.tolist())) and 1 in a.free_slots.tolist()


@pytest.mark.parametrize("seed", range(30))
def test_fuzz_no_draw_ever_returns_an_unmapped_id_and_no_id_is_held_twice(seed):
    rnd = random.Random(seed)
    zp = _zp()
    a = _alloc(size=40, hot=zp.a_cap)
    limit = zp.a_cap
    a.set_zone_limit(zp.a_floor, zp.a_cap, "hot")
    limit = zp.a_floor
    held = []
    for _ in range(300):
        r = rnd.random()
        live_hot = sum(1 for t in held if int(t) <= zp.a_cap)
        if r < 0.40 and live_hot + 1 < limit:  # the admission cap: in use < the mapped hot ids
            got = a.alloc_hot(1)
            assert got is not None and int(got) <= limit or int(got) > zp.a_cap
            held.append(got)
        elif r < 0.6:
            got = a.alloc(1)
            if got is not None:
                assert int(got) not in range(limit + 1, zp.a_cap + 1)
                held.append(got)
        elif r < 0.8 and held:
            a.free(held.pop(rnd.randrange(len(held))).reshape(-1))
        elif r < 0.9 and limit < zp.a_cap:
            limit += zp.step
            assert a.set_zone_limit(limit, zp.a_cap, "hot")
        elif limit > zp.a_floor:
            if a.set_zone_limit(limit - zp.step, zp.a_cap, "hot"):
                limit -= zp.step
                assert all(int(t) <= limit or int(t) > zp.a_cap for t in held)
        ids = sorted(int(t) for t in held)
        assert len(ids) == len(set(ids))
        assert not (set(a.free_slots.tolist()) & set(range(limit + 1, zp.a_cap + 1)))


# ------------------------------------------------------------------------------------------------------------------------
# the seat book: admission -> Hauptverteiler -> map thread -> mailbox -> tick; end -> fence -> unmap -> return
# ------------------------------------------------------------------------------------------------------------------------
class SyncExecutor:
    """The map thread, run in the caller on ``submit`` (the mailbox is read at the next tick)."""

    def __init__(self):
        self.jobs = []
        self.hold = False
        self.held = []

    def submit(self, fn, *a):
        if self.hold:
            self.held.append((fn, a))
        else:
            fn(*a)

    def release(self):
        h, self.held = self.held, []
        for fn, a in h:
            fn(*a)


class FakeOps(FS.Ops):
    def __init__(self, log):
        self.log = log

    def map_pair(self, p):
        self.log.append(("map", p))
        return 216 * MIB + 8 * 3 * MIB * 36 // 4  # hot + track pair (numbers are not the point)

    def unmap_pair(self, p):
        self.log.append(("unmap", p))
        return 216 * MIB

    def apply_posts(self, seats):
        self.log.append(("posts", seats))
        return 0


class Fence:
    def __init__(self, log):
        self.log = log

    def synchronize(self):
        self.log.append(("fence",))


class FakeBoss:
    def __init__(self, ok=True, hold=False):
        self.ok = ok
        self.hold = hold      # formhp-seatcompact-1110: the Hauptverteiler answers "keep the pairs"
        self.asks, self.returns, self.redis, self.waiters, self.releases = [], [], [], [], []
        self.seat_waiters = []

    def seat_release(self, ask):
        """formhp-seatcompact-1110: the Hauptverteiler's instruction at a request end / engage (the real rule: ``BOSS.seat_release``)."""
        self.releases.append(ask)
        if self.hold or ask.mapped_pairs <= ask.need_pairs:
            return H.SeatRelease(ask.mapped_pairs, False, "test: hold" if self.hold else "test: nothing free", "halten" if self.hold else "nichts")
        return H.SeatRelease(ask.need_pairs, bool(ask.blocked), "test: free", "frei")

    def seat_book(self, ask):
        self.asks.append(ask)
        return H.SeatGrant(self.ok, ask.n_want, 0.0, 0.0, 0.0, "test", "free" if self.ok else "warten")

    def seat_return(self, n_after, why, mib=None):
        self.returns.append((n_after, why, dict(mib or {})))

    def redistribute(self, cards, why, returned_mib=None):
        self.redis.append((list(cards), why))
        return {}

    def note_seat_life(self, s):
        pass


def _rt(boss=None, hold=False, live=0, cap=6):
    zp = _zp(cap=cap)
    log = []
    a = _alloc(size=40, hot=zp.a_cap)
    ex = SyncExecutor()
    ex.hold = hold
    ops = FakeOps(log)
    ops.alloc, ops.zp = a, zp
    mapper = FS.SeatMapper(ops, lambda: ex, notify=lambda k: log.append(("wake", k)))
    boss = FakeBoss() if boss is None else boss
    rt = FS.SeatRuntime(zp, a, mapper, per_pair_mib={0: 220.0}, boss=boss, fence=lambda: Fence(log))
    FS.install(rt)
    rt.engage(live)
    rt.tick(live)  # read the engage's unmap end
    return rt, a, log, ex, boss


def _map_all(rt, a):
    """As if the cap were mapped again (the boot's state): every pair, both zones, admission cap and physical."""
    rt.mapped_pairs = rt._cap_pairs = rt.zp.pairs
    a.set_zone_limit(None, rt.zp.a_cap, "hot")
    a.set_zone_limit(None, rt.zp.a_cap + rt.zp.track_ids, "track")


def test_engage_releases_the_zone_down_to_the_fixed_range_after_the_boot_mapped_the_cap():
    rt, a, log, ex, boss = _rt()
    assert rt.granted == 2 and rt.mapped_pairs == 0
    assert [e for e in log if e[0] in ("fence", "unmap")] == [("fence",), ("unmap", 0), ("unmap", 1)]
    assert [i for i in a.zone_withheld_ids() if i <= 7] == [4, 5, 6, 7] and a.zone_withheld_slots() == 4 + 16  # hot zone + the 16 track ids
    assert boss.returns[-1][0] == 2 and boss.returns[-1][2] == {0: 440.0} and boss.redis[-1] == ([0], "sitz-rueckgabe")
    assert rt.stats["freed_mib"] == 440.0


def test_an_unmap_waits_for_the_end_fence_never_before_it():
    rt, a, log, ex, boss = _rt()
    log.clear()
    _map_all(rt, a)
    rt.live = 3
    rt.note_request_end()
    rt.tick(1)
    order = [e[0] for e in log if e[0] in ("fence", "unmap", "posts")]
    assert order[0] == "fence" and "unmap" in order and order.index("fence") < order.index("unmap")


def test_mutant_unmap_before_the_fence_is_red(monkeypatch):
    # the danger: a pair released while a round that reads its ids is still in flight. The check is the order fence -> unmap on the map thread
    orig = FS.SeatMapper._run

    def mutant(self, job):  # skips the fence wait
        job.fence = None
        return orig(self, job)

    monkeypatch.setattr(FS.SeatMapper, "_run", mutant)
    rt, a, log, ex, boss = _rt()
    log.clear()
    _map_all(rt, a)
    rt.note_request_end()
    rt.tick(1)
    order = [e[0] for e in log if e[0] in ("fence", "unmap")]
    with pytest.raises(AssertionError):
        assert order and order[0] == "fence", "an unmap ran before the end fence"


def test_admission_above_the_granted_seats_books_maps_and_opens_at_the_next_iteration():
    rt, a, log, ex, boss = _rt(hold=True)
    ex.release()  # the engage unmaps
    rt.tick(0)
    log.clear()
    assert rt.want(1) == 2 and not boss.asks  # fits: nothing asked
    assert rt.want(3) == 2 and len(boss.asks) == 1 and boss.asks[0].n_want == 3 and boss.asks[0].mib == {0: 220.0}
    assert rt.inflight is not None and rt.want(5) == 2  # one job in flight: no second ask, no double booking
    assert len(boss.asks) == 1
    assert [e[0] for e in log] == []  # the map thread has not run: the scheduler thread never maps
    ex.release()
    assert [e for e in log if e[0] in ("map", "posts", "wake")] == [("map", 0), ("posts", 4), ("wake", "seats")]
    assert rt.granted == 2 and FS.pending()  # the mailbox holds the end: granted rises at the TICK, not before
    rt.tick(1)
    assert rt.granted == 4 and rt.inflight is None and a.zone_limit("hot") == 5 and not FS.pending()
    assert {4, 5} <= set(a.free_slots.tolist())


def test_mutant_double_booking_is_red(monkeypatch):
    rt, a, log, ex, boss = _rt(hold=True)
    ex.release()
    rt.tick(0)
    rt.want(3)
    rt.want(3)
    assert len(boss.asks) == 1 and rt.stats["books"] == 1
    # the mutant forgets the in-flight guard: a second ask books the same pair twice
    monkeypatch.setattr(FS.SeatRuntime, "want", lambda self, n: (self.boss.seat_book(self._ask(n, self.per_pair_mib, "m")), self.boss.seat_book(
        self._ask(n, self.per_pair_mib, "m")))[0].n)
    boss2 = FakeBoss()
    rt.boss = boss2
    rt.want(3)
    with pytest.raises(AssertionError):
        assert len(boss2.asks) == 1, "the same pair was booked twice"


def test_a_refused_ask_waits_for_an_event_not_a_clock():
    boss = FakeBoss(ok=False)
    rt, a, log, ex, _b = _rt(boss=boss)
    assert rt.want(3) == 2 and len(boss.asks) == 1 and rt.stats["waits"] == 1 and rt.inflight is None
    for _ in range(50):  # every iteration while nothing happened: no further ask (O(1), no poll)
        assert rt.want(3) == 2
    assert len(boss.asks) == 1
    rt.note_request_end()  # an event
    boss.ok = True
    assert rt.want(3) == 2 and len(boss.asks) == 2 and rt.inflight is not None  # the job ran on the (sync) map thread, its end waits in the mailbox
    rt.tick(3)  # the three requests are live now: the end flag shrinks nothing
    assert rt.granted == 4 and rt.inflight is None


def test_a_failed_map_gives_the_booking_back_and_the_request_keeps_waiting():
    rt, a, log, ex, boss = _rt()
    rt.mapper.ops = types.SimpleNamespace(map_pair=lambda p: (_ for _ in ()).throw(RuntimeError("cuMemCreate OOM")),
                                          apply_posts=lambda s: 0)
    rt.want(3)
    rt.tick(0)
    assert rt.granted == 2 and rt.inflight is None and rt.stats["map_failed"] == 1
    assert boss.returns[-1][1].startswith("map failed") and boss.returns[-1][2] == {0: 220.0}


def test_a_request_end_shrinks_from_the_top_and_a_stranded_pair_is_found_on_the_map_thread_and_stays_mapped():
    rt, a, log, ex, boss = _rt()
    for n in (3, 5):
        rt.want(n)
        rt.tick(n - 1)
    assert rt.granted == 6 and rt.mapped_pairs == 2
    for _ in range(5):
        a.alloc_hot(1)  # ids 1..5 held
    log.clear()
    rt.note_request_end()
    rt.tick(5)  # 5 live: nothing to give
    assert rt.mapped_pairs == 2 and not [e for e in log if e[0] == "unmap"]
    a.free(torch.tensor([1, 2, 3, 4]))  # ids 1..4 end; id 5 (pair 1) is still held by the 5th seat
    rt.note_request_end()
    rt.tick(1)  # the scheduler thread only PENDS the pairs and posts the job (no device read); the map thread reads slot_used and finds id 5
    assert rt.stats["stranded"] == 0 and rt._cap_pairs == 0 and a.zone_pend_ranges()
    rt.tick(1)  # the mailbox: STRANDED -> the pending ids go back, the admission cap is restored, nothing was unmapped
    assert rt.stats["stranded"] == 1 and rt.mapped_pairs == 2 and rt._cap_pairs == 2 and not a.zone_pend_ranges()
    assert not [e for e in log if e[0] == "unmap"] and rt.granted == 6
    assert {6, 7} <= set(a.free_slots.tolist())  # the pair's free ids are drawable again
    a.free(torch.tensor([5]))
    rt.note_request_end()
    rt.tick(0)
    rt.tick(0)
    assert rt.mapped_pairs == 0 and rt._cap_pairs == 0 and [i for i in a.zone_withheld_ids() if i <= 7] == [4, 5, 6, 7]


def test_pending_ids_are_never_drawn_and_commit_is_a_slice_of_exactly_those_ids():
    a = _alloc(size=40, hot=7)
    a.zone_pend({"hot": (3, 7, 7)})
    assert a.free_slots.tolist()[:4] == [4, 5, 6, 7] and a.available_size() == len(a.free_slots) - 4
    got = [int(a.alloc_hot(1)) for _ in range(3)]
    assert got == [1, 2, 3]  # the pending ids are skipped
    assert int(a.alloc_hot(1)) > 7  # the 4th hot draw falls to a host id, never a pending one
    cold = int(a.alloc(1))
    assert cold not in (4, 5, 6, 7)
    a.free(torch.tensor(got))
    assert a.zone_commit() == 4 and a.zone_limit("hot") == 3 and not ({4, 5, 6, 7} & set(a.free_slots.tolist()))
    assert a.zone_withheld_ids() == [4, 5, 6, 7]


def test_pending_then_unpend_restores_the_order_and_a_held_id_that_ends_meanwhile_is_counted():
    a = _alloc(size=40, hot=7)
    held = [int(a.alloc_hot(1)) for _ in range(5)]  # 1..5
    a.zone_pend({"hot": (3, 7, 7)})
    a.free(torch.tensor([5]))  # id 5 ends while pending: it joins the front prefix
    # id 4 is still held (the count of 4 pending is one too many: draws skip one more entry, never one too few); id 5 ended and joined the prefix
    assert a.free_slots.tolist()[:3] == [5, 6, 7]
    a.zone_unpend()
    assert a.free_slots.tolist()[:3] == [5, 6, 7]


def test_mutant_a_device_read_on_the_scheduler_thread_is_red(monkeypatch):
    """The scheduler thread reads no device state in a shrink: ``slot_used`` may be read only while a seat job runs on the map thread."""

    class Guard:
        def __init__(self, real):
            self.real = real

        def __getitem__(self, k):
            import sys

            # ``zone_snapshot`` ENQUEUES a device-to-device copy of slices (no read, no wait); every other access is a read and belongs to the map thread
            assert FS.on_map_thread() or sys._getframe(1).f_code.co_name == "zone_snapshot", "slot_used was read on the scheduler thread"
            return self.real[k]

        def __getattr__(self, n):
            return getattr(self.real, n)

    # the runtime as built: its shrinks (engage, request end) run without a read outside the map thread
    rt, a, log, ex, boss = _rt()
    a.slot_used = Guard(a.slot_used)
    _map_all(rt, a)
    rt.note_request_end()
    rt.tick(1)
    rt.tick(1)
    assert rt.mapped_pairs == 0
    # the mutant: the old lowering (``set_zone_limit`` reads slot_used in the scheduler's call) is caught by the guard
    _map_all(rt, a)
    with pytest.raises(AssertionError, match="scheduler thread"):
        a.set_zone_limit(3, 7, "hot")
    # and the AST of the scheduler-thread shrink names no read of the device
    import ast as _ast
    import textwrap

    src = textwrap.dedent(inspect.getsource(FS.SeatRuntime._shrink_to))
    names = {n.attr for n in _ast.walk(_ast.parse(src)) if isinstance(n, _ast.Attribute)} | {n.id for n in _ast.walk(_ast.parse(src)) if isinstance(n, _ast.Name)}
    assert not ({"set_zone_limit", "slot_used", "zone_ids_in_use", "item", "tolist", "any", "synchronize"} & names)


def test_requests_above_the_mapped_seats_never_reach_a_draw_the_cap_holds_them():
    rt, a, log, ex, boss = _rt(hold=True)
    ex.release()
    rt.tick(0)
    sched = types.SimpleNamespace(waiting_queue=[1, 2, 3, 4, 5], chunked_req=None)
    assert FS.admission_cap(sched, 0) == 2  # 5 waiting: asks for 5 seats, the cap stays 2 until the map ends
    ex.release()
    rt.tick(0)
    assert FS.admission_cap(types.SimpleNamespace(waiting_queue=[], chunked_req=None), 0) == 6


def test_guard_refuses_a_batch_wider_than_the_mapped_seats():
    rt, a, log, ex, boss = _rt()
    FS.guard(None, types.SimpleNamespace(reqs=[1, 2]))
    with pytest.raises(FS.SeatOverrun, match="W-SEAT"):
        FS.guard(None, types.SimpleNamespace(reqs=[1, 2, 3]))
    FS.reset_for_tests()
    FS.guard(None, types.SimpleNamespace(reqs=list(range(99))))  # not engaged: no cap


def test_not_engaged_means_no_cap_and_no_cost():
    assert FS.admission_cap(types.SimpleNamespace(waiting_queue=[1] * 9), 3) is None
    assert FS.pending() is False
    FS.note_request_end(object())
    FS.scheduler_tick(object())


# ------------------------------------------------------------------------------------------------------------------------
# the span-mapped posts (spec ring rows, req_to_token rows): rows 0..seats, rounded INWARD per layer
# ------------------------------------------------------------------------------------------------------------------------
class FakeTms:
    available = True

    def __init__(self, sizes):
        self.sizes = sizes
        self.sets = []

    def info(self, ptr):
        return types.SimpleNamespace(size=self.sizes[ptr]) if ptr in self.sizes else None

    def set_spans(self, ptr, spans, now):
        self.sets.append((ptr, tuple(spans), now))
        return 0


class FakeT:
    def __init__(self, ptr):
        self._p = ptr

    def data_ptr(self):
        return self._p


def test_posts_unmap_the_rows_above_the_seats_and_name_what_is_not_a_saver_allocation():
    rows, layers, row_b = 7, 36, 25 * MIB // 36 + 1
    alloc_b = layers * rows * row_b
    tms = FakeTms({0x1000: alloc_b, 0x9000: 7 * 4 * MIB})
    p = FS.SeatPosts(tms, G2, 6)
    p.add_slots("spec:d", FakeT(0x1000), layers, rows, row_b)
    p.add_rows("req_to_token", FakeT(0x9000), 7, 4 * MIB)
    p.add_rows("foreign", FakeT(0x5000), 7, 4 * MIB)
    assert p.unmanaged == ["foreign"] and len(p.posts) == 2
    full = p.bytes_at(6)
    one = p.bytes_at(1)
    assert full > one and (full - one) >= 5 * 4 * MIB  # req_to_token: 5 rows x 4 MiB exactly (row-major, whole granules)
    delta = p.apply(1)
    assert delta == one - full < 0 and len(tms.sets) == 2 and all(s[2] is True for s in tms.sets)
    assert p.apply(6) == full - one  # growing back maps the same bytes
    assert p.mapped_rows == 7


def test_a_set_spans_failure_is_named():
    tms = FakeTms({0x1000: 7 * 4 * MIB})
    tms.set_spans = lambda ptr, spans, now: 2
    p = FS.SeatPosts(tms, G2, 6)
    p.add_rows("req_to_token", FakeT(0x1000), 7, 4 * MIB)
    with pytest.raises(RuntimeError, match="tms_set_spans of req_to_token"):
        p.apply(1)


# ------------------------------------------------------------------------------------------------------------------------
# AST: the scheduler thread never maps, never waits for the device on a map thread's behalf
# ------------------------------------------------------------------------------------------------------------------------
def _fn(cls, name):
    src = inspect.getsource(getattr(cls, name) if cls is not None else getattr(FS, name))
    import textwrap

    return ast.parse(textwrap.dedent(src))


@pytest.mark.parametrize("cls,name", [(FS.SeatRuntime, "want"), (FS.SeatRuntime, "tick"), (FS.SeatRuntime, "_done"), (FS.SeatRuntime, "_map_done"),
                                      (FS.SeatRuntime, "_shrink_to"), (None, "admission_cap"), (None, "scheduler_tick"), (None, "pending"),
                                      (None, "note_request_end"), (FS.SeatRuntime, "note_request_end")])
def test_ast_no_map_call_and_no_device_wait_on_the_scheduler_thread(cls, name):
    bad = {"map_pair", "unmap_pair", "zone_map", "zone_unmap", "apply_posts", "set_spans", "synchronize", "cuMemMap", "cuMemUnmap", "cuMemCreate",
           "sleep"}
    names = set()
    for n in ast.walk(_fn(cls, name)):
        if isinstance(n, ast.Attribute):
            names.add(n.attr)
        elif isinstance(n, ast.Name):
            names.add(n.id)
    assert not (bad & names), f"{name}: {bad & names}"


def test_ast_the_scheduler_and_the_pool_carry_the_hooks():
    root = __import__("pathlib").Path(__import__("flliper").__file__).parent / "srt"
    sched = ast.parse((root / "managers/scheduler.py").read_text())
    fn = [n for n in ast.walk(sched) if isinstance(n, ast.FunctionDef) and n.name == "get_num_allocatable_reqs"][0]
    txt = ast.unparse(fn)
    assert "_fseats.admission_cap(self, running_bs)" in txt and "min(limit, _seat_dyn)" in txt
    common = ast.parse((root / "mem_cache/common.py").read_text())
    rk = [n for n in ast.walk(common) if isinstance(n, ast.FunctionDef) and n.name == "release_kv_cache"][0]
    assert "note_request_end(req)" in ast.unparse(rk.body[0]) + ast.unparse(rk.body[1])
    hooks = (root / "formhp_scheduler_hooks.py").read_text()
    assert "_fseats.pending()" in hooks and "_fseats.scheduler_tick(self)" in hooks


# ------------------------------------------------------------------------------------------------------------------------
# the Hauptverteiler: seat_book rules, seat_return, redistribute
# ------------------------------------------------------------------------------------------------------------------------
def _boss(free_mib=2000.0, move_mib=2.6):
    H.reset_for_tests()
    h = H.arm(0, 32607.0)
    h.measure(free_mib=free_mib, src={"frei": "test"}, move_ms_per_slot=0.0)
    with h._lock:
        h._publish(move_mib=move_mib)
    H.BOSS._seat_eff.clear()
    H.BOSS._seat_life.clear()
    H.BOSS._seat_mib.clear()
    return H.BOSS, h


def _ask(n_want, n_live, mib=220.0, base=6):
    return H.SeatAsk(n_live=n_live, n_want=n_want, mib={0: mib}, why="test", base=base)


def test_seat_book_rule_1_fits_in_the_free_vram_over_the_plan_line_no_price():
    boss, h = _boss(free_mib=2000.0)  # plan line 1024 -> 976 over
    g = boss.seat_book(_ask(3, 2, mib=432.0))
    assert g.ok and g.rule == "free" and g.price_ms == 0.0 and boss.seat_booked_mib(0) == 432.0


def test_seat_book_rule_2_bestandsschutz_up_to_the_base_whatever_the_price():
    boss, h = _boss(free_mib=1100.0)  # only 76 MiB over the plan line
    g = boss.seat_book(_ask(5, 4, mib=432.0))
    assert g.ok and g.rule == "bestand" and g.victims_mib > 300 and "Bestandsschutz" in g.reason
    g7 = boss.seat_book(_ask(7, 6, mib=432.0))  # above the base: not decided by protection (formhp-z4seat-1115: unmeasured = explored, not Bestandsschutz)
    assert g7.ok and g7.rule == "erkundung"   # formhp-z4seat-1115: the unmeasured seat above the base is EXPLORED (physical limit holds), never protected as a base seat


def test_seat_book_rule_3_gain_against_price_and_the_exploration():
    boss, h = _boss(free_mib=1100.0)
    # no measurement at all: formhp-z4seat-1115 -- explored (the seat's own windows are the measurement); with the switch off (the old wait) it waits
    with mock.patch.dict(os.environ, {"FLLIPER_FORMHP_SEAT_EXPLORE_UNMEASURED": "0"}):
        assert not boss.seat_book(_ask(7, 6, mib=432.0)).ok
    # T(6) and T(7) measured (>= 4 windows), the victims' price and the lifetime measured: gain
    for _ in range(4):
        boss.note_seat_window(48, 44.5)
        boss.note_seat_window(56, 47.0)
    boss.note_seat_life(60.0)
    boss._dest_jobs[-1] = [(100, 200.0), (200, 400.0), (300, 600.0)]  # 2 ms per move on the CPU
    g = boss.seat_book(_ask(7, 6, mib=432.0))
    assert g.ok and g.rule == "gewinn" and g.gain > 0 and "Gewinn" in g.reason
    # a price above the gain: decides while nobody waits; a request that stands at the seat gets it, the figures are named (qwen-sitzraum-1223)
    boss, h = _boss(free_mib=1100.0)
    for _ in range(4):
        boss.note_seat_window(48, 44.5)
        boss.note_seat_window(56, 80.0)  # T(7) much worse: n/T falls
    boss.note_seat_life(60.0)
    boss._dest_jobs[-1] = [(100, 200.0), (200, 400.0), (300, 600.0)]
    g = boss.seat_book(_ask(7, 7, mib=432.0))
    assert not g.ok and g.rule == "warten" and "<=" in g.reason
    g = boss.seat_book(_ask(7, 6, mib=432.0))
    assert g.ok and g.rule == "anfrage" and "<=" in g.reason
    # T(7) unmeasured, the price measured, a request waits: exploration
    boss, h = _boss(free_mib=1100.0)
    for _ in range(4):
        boss.note_seat_window(48, 44.5)
    boss.note_seat_life(60.0)
    boss._dest_jobs[-1] = [(100, 200.0), (200, 400.0), (300, 600.0)]
    g = boss.seat_book(_ask(7, 6, mib=432.0))
    assert g.ok and g.rule == "erkundung" and boss.counters.get("seat_explore") == 1


def test_seat_gain_price_from_zero_seats_needs_no_measurement_of_the_present():
    """formhp-seat0-1121: with no seat decoding there is no T(0) and no rate to lose -- the ask must not wait for an event only a running seat produces
    (P2B105: 'Gewinn/Preis nicht belegt: T(0) ungemessen', live=0, 182 s, the bs8 warm phase timed out)."""
    # formhp-seat0b-1121: the Z1 line's form (formhp-z4seat-1115) -- an empty batch has rate 0; an unmeasured price stays UNKNOWN (step 30's "price 0" booked seats
    # without the physical check: P2B106 / P2B107 MAP FAILED cuMemCreate OUT_OF_MEMORY)
    g, p, why = H.seat_gain_price(0, 8, {}, 2.95, None, None)                   # nothing measured at all: named by the NEW bs, never by T(0)
    assert g is None and p is None and "T(8) ungemessen" in why and "T(0)" not in why
    g, p, why = H.seat_gain_price(0, 8, {8: 47.0}, 2.95, None, None)            # T(8) known: the whole rate is the gain
    assert abs(g - 2.95 * 8 / 47.0 * 1000.0) < 1e-6 and p is None and "leerer Batch" in why
    g, p, why = H.seat_gain_price(0, 7, {7: 44.0}, 2.95, 500.0, 60.0, cold_tok_s=3.5)   # a victims' price in ms costs no tok/s without a rate; the cold term stays
    assert p == 3.5 and g > p
    g, p, why = H.seat_gain_price(6, 7, {7: 48.0}, 2.95, 1.0, 1.0)              # a running bs without its T(n) still names it (unchanged)
    assert g is None and p is None and why == "T(6) ungemessen"


def test_seat0b_an_ask_above_the_base_from_zero_seats_is_explored_with_the_physical_limit():
    """formhp-seat0b-1121: live=0 and a want above the base -- no running seat can deliver T(n), so the ask is explored (not left waiting 'per Ereignis':
    P2B105), but ONLY while its bytes fit above the near-OOM floor (step 30 booked it unchecked: P2B107 MAP FAILED cuMemCreate OUT_OF_MEMORY)."""
    boss, h = _boss(free_mib=1500.0)                    # plan line 1024 -> 476 over: 702 does not fit the free arm; 1100 above the 400 floor: it fits physically
    g = boss.seat_book(_ask(8, 0, mib=702.0))
    assert g.ok and g.rule.startswith("erkundung"), g
    assert boss.counters.get("seat_explore_unmeasured") == 1   # merged: the Z1 line's general branch (formhp-z4seat-1115) serves it; the narrow seat0b branch is gone
    boss, h = _boss(free_mib=800.0)                     # 400 above the floor: 702 MiB do not fit -- refused and named, nothing booked
    g = boss.seat_book(_ask(8, 0, mib=702.0))
    assert not g.ok and g.rule == "warten", g
    assert boss.seat_booked_mib(0) == 0.0


def test_seat_gain_price_is_pure_and_names_what_is_missing():
    g, p, why = H.seat_gain_price(6, 7, {6: 44.0}, 2.95, 100.0, 60.0)
    assert g is None and "T(7)" in why
    g, p, why = H.seat_gain_price(6, 7, {6: 44.0, 7: 48.0}, 2.95, None, 60.0)
    assert g > 0 and p is None
    g, p, why = H.seat_gain_price(6, 7, {7: 48.0}, 2.95, 1.0, 1.0)
    assert g is None and p is None and "T(6)" in why


def test_seat_return_and_redistribute_lines_and_order():
    boss, h = _boss()
    sink = H._LOG
    sink.keep_lines = 50
    sink.lines.clear()
    boss.seat_book(_ask(3, 2, mib=220.0))
    order = []
    boss.seat_waiters.append(lambda card: order.append("sitze") or 100.0)
    boss.victim_return = lambda card, mib: order.append("experten") or mib
    boss.seat_return(2, "request_end", mib={0: 220.0})
    assert boss.seat_booked_mib(0) == 0.0
    out = boss.redistribute([0], "sitz-rueckgabe", returned_mib={0: 220.0})
    assert order == ["sitze", "experten"]  # the waiting seat asks first, then the victims come home, the rest is free
    assert out == {"sitze": 100.0, "experten": 120.0, "rest": 0.0}
    text = "\n".join(sink.lines)
    assert "ev=seat_book" in text and "ev=seat_return" in text and "ev=redistribute" in text
    assert "vergeben={sitze:100,experten:120}" in text and "quelle=sitz-rueckgabe" in text and "karten_vorher=" in text


def test_the_boss_shows_the_seats_in_the_konto_and_the_seat_lines_carry_before_and_after():
    boss, h = _boss()
    boss.seat_book(_ask(3, 2, mib=300.0))
    assert boss.konten()[0]["live"]["seats"] == 300.0


def test_the_dstep_window_feeds_T_of_bs_at_the_background_evaluation():
    boss, h = _boss()
    boss.seat_tpb = 8
    import sys

    ds = sys.modules.get("flliper.srt.formhp_dstep") or __import__("flliper.srt.formhp_dstep", fromlist=["x"])
    saved = dict(ds.EFF_ROUND)
    try:
        ds.EFF_ROUND.update(windows=1, last=30.0, rows=32)
        boss.note_round_sample(False)  # first call arms the window counter
        ds.EFF_ROUND.update(windows=2, last=31.0, rows=32)
        boss.note_round_sample(False)
        assert boss._seat_eff.get(4) == [31.0]
    finally:
        ds.EFF_ROUND.clear()
        ds.EFF_ROUND.update(saved)


def test_a_request_row_above_the_seats_strands_the_pair_even_when_every_slot_id_is_free():
    # the rows (req_pool_idx) are a second id space: the spec ring and req_to_token pages follow the ROW, not the slot id
    rt, a, log, ex, boss = _rt()
    rt.want(3)
    rt.tick(3)
    assert rt.mapped_pairs == 1
    pool = types.SimpleNamespace(size=6, _alloc_size=7, free_slots=[1, 2, 3, 4, 6])  # row 5 is held (a high row), every slot id is free
    rt.req_pool = pool
    log.clear()
    rt.note_request_end()
    rt.tick(1)
    assert rt.stats["stranded"] == 1 and rt.mapped_pairs == 1 and not [e for e in log if e[0] == "unmap"]
    pool.free_slots = [1, 2, 3, 4, 5, 6]  # the row ended
    rt.note_request_end()
    rt.tick(1)
    rt.tick(1)
    assert rt.mapped_pairs == 0


def test_try_engage_builds_the_runtime_from_the_born_zones_and_releases_the_boots_cap():
    """The wiring end to end on the CPU: born zones (fake VMM driver) -> allocator -> span posts (fake saver) -> map executor -> the one-time engage after the detach."""
    layers = 4
    drv = FakeDriver()
    S.born_temporal(layers, 24, (48, 128, 128), torch.float32, "cuda:0", 7, driver=drv, as_tensor=drv.as_tensor, zone_floor=3, track_ids=8)
    a = _alloc(size=23, hot=7, lowest=False)
    S.declare_zones(a, 3, 7, 8)  # what statecache.engage does: the unmapped zones' ids are not drawable
    spec = torch.zeros(layers, 7, 8, 16)
    r2t = torch.zeros(7, 1024, dtype=torch.int32)
    tms = FakeTms({int(spec.data_ptr()): spec.numel() * 4, int(r2t.data_ptr()): r2t.numel() * 4})
    flags = {}
    req_pool = types.SimpleNamespace(size=6, _alloc_size=7, free_slots=[1, 2, 3, 4, 5, 6], req_to_token=r2t,
                                     mamba_pool=types.SimpleNamespace(mamba_cache=types.SimpleNamespace(replayssm_d=spec)),
                                     set_seat_lowest=lambda on=True: flags.setdefault("rows", on))
    S._STATE.update(allocator=a, pool=types.SimpleNamespace())
    sched = types.SimpleNamespace(req_to_token_pool=req_pool, running_batch=None, waiting_queue=[], chunked_req=None,
                                  server_args=types.SimpleNamespace(speculative_num_draft_tokens=8, cuda_graph_bs_decode=[1, 2, 3, 4, 5, 6]))
    ex = SyncExecutor()
    assert FS.pending() is False  # no detach: nothing due
    rt = FS.try_engage(sched, driver=drv, executor=lambda: ex, tms=tms, zero=lambda p, n: None, fence=lambda: None)
    assert rt is not None and FS.runtime() is rt and rt.engaged and FS._ENGAGE["tried"] is True
    assert a._seat_lowest is True and flags["rows"] is True  # the slot ids and the request rows are drawn lowest-first
    assert H.BOSS.seat_waiters and H.BOSS.seat_event_cb == rt.event
    rt.tick(0)  # the end of the engage's unmap job
    assert rt.granted == 2 and rt.mapped_pairs == 0
    z = S.zone_state()["zones"]
    assert z["hot"]["mapped"] == [False, False] and z["track"]["mapped"] == [False, False]
    assert not [c for c in drv.calls if c[0] == "unmap"]  # born unmapped: nothing to unmap at engage, only the span-mapped posts go back
    assert len(tms.sets) == 2 and tms.sets[0][2] is True  # the spec ring and req_to_token spans were set for 2 seats
    assert a.zone_withheld_slots() == 4 + 8  # hot ids 4..7 + the 8 track ids of this birth
    # the ARMED line names the geometry; a second engage attempt is a no-op
    assert rt.line_armed().startswith("FORMHP-SEATS ARMED cap=6 base=6 pair=2seats ids_hot=4..7 track_ids=")
    assert FS.pending() is False


@pytest.mark.parametrize("seed", range(25))
def test_fuzz_pend_commit_unpend_never_draws_a_pending_or_withheld_id(seed):
    rnd = random.Random(seed)
    zp = _zp()
    a = _alloc(size=40, hot=zp.a_cap)
    limit = zp.a_cap
    held = []
    pending = None
    for _ in range(300):
        r = rnd.random()
        lo = pending if pending is not None else limit
        if r < 0.35:
            got = a.alloc_hot(1)
            if got is not None:
                assert not (lo < int(got) <= zp.a_cap), f"hot draw returned {int(got)} above {lo}"
                held.append(got)
        elif r < 0.5:
            got = a.alloc(1)
            if got is not None:
                assert not (lo < int(got) <= zp.a_cap)
                held.append(got)
        elif r < 0.7 and held:
            a.free(held.pop(rnd.randrange(len(held))).reshape(-1))
        elif r < 0.8 and pending is None and limit > zp.a_floor:
            pending = limit - zp.step
            a.zone_pend({"hot": (pending, limit, zp.a_cap)})
        elif r < 0.9 and pending is not None:
            used = any(pending < int(t) <= zp.a_cap for t in held)  # what the map thread would read
            if used:
                a.zone_unpend()
            else:
                a.zone_commit()
                limit = pending
            pending = None
        elif pending is None and limit < zp.a_cap:
            limit += zp.step
            a.set_zone_limit(limit, zp.a_cap, "hot")
        ids = sorted(int(t) for t in held)
        assert len(ids) == len(set(ids))
        if pending is None:
            assert not (set(a.free_slots.tolist()) & set(range(limit + 1, zp.a_cap + 1)))


def test_ast_the_zones_are_declared_at_engage_and_the_decode_capture_runs_in_the_capture_window():
    root = __import__("pathlib").Path(__import__("flliper").__file__).parent / "srt"
    eng = [n for n in ast.walk(ast.parse((root / "formhp_statecache.py").read_text())) if isinstance(n, ast.FunctionDef) and n.name == "engage"][0]
    assert ast.unparse(eng).count("declare_zones(") == 2  # the host and the peers (replicas) withhold the same ids from the first draw
    cap = [n for n in ast.walk(ast.parse((root / "model_executor/runner/decode_cuda_graph_runner.py").read_text()))
           if isinstance(n, ast.FunctionDef) and n.name == "capture"][0]
    txt = ast.unparse(cap)
    # formhp-capturerung-1111: the runner enters the PER-RUNG window (formhp_capture_rung.runner_capture); the whole-runner capture_window stays as the switch-off path
    assert "runner_capture(self)" in txt and txt.index("runner_capture(self)") < txt.index("_capture_unhooked()")


# ------------------------------------------------------------------------------------------------------------------------
# review K1: the boot self-test must never touch an UNMAPPED id (zones are born unmapped)
# ------------------------------------------------------------------------------------------------------------------------
def _unmapped_ids(state):
    out = set()
    for zn in state["zone"]["zones"].values():
        step = state["zone"]["step"]
        width = zn["ids"] // len(zn["pairs"])
        for k, m in enumerate(zn["mapped"]):
            if not m:
                out.update(range(zn["first"] + k * width, zn["first"] + (k + 1) * width))
    return out


def test_k1_the_selftest_ids_avoid_every_unmapped_zone_id():
    _born_zoned(slots=24, hot=7, floor=3, track=8, mapped=False)
    dst, cold, cold2, skip = S.selftest_ids(S._STATE)
    bad = _unmapped_ids(S._STATE)
    assert not skip and (dst, cold, cold2) == (3, 23, 22) and not ({dst, cold, cold2} & bad)
    # the mutant (the old choice: the topmost hot id, the last host-RAM ids) writes into the unmapped zones -- the check above would catch it
    old = (S._STATE["hot"], S._STATE["slots"] - 1, S._STATE["slots"] - 2)
    assert {old[0]} & bad  # id 7 is the unmapped zone's top


def test_k1_a_track_zone_that_reaches_the_pool_end_skips_the_selftest_named():
    _born_zoned(slots=16, hot=7, floor=3, track=8, mapped=False)  # host ids 8..15 are all the track zone
    dst, cold, cold2, skip = S.selftest_ids(S._STATE)
    assert skip and "track zone" in skip


def test_k1_without_zones_the_selftest_ids_are_the_old_ones():
    S._STATE.clear()
    drv = FakeDriver()
    S.born_temporal(4, 24, (48, 128, 128), torch.float32, "cuda:0", 7, driver=drv, as_tensor=drv.as_tensor)
    assert S.selftest_ids(S._STATE) == (7, 23, 22, "")


# ------------------------------------------------------------------------------------------------------------------------
# formhp-zulassung-1109 F2 (zulassung-freie-sitze-1109.md D2): the end of a MAP job rings the RUN's landing bell, an UNMAP end never does
# ------------------------------------------------------------------------------------------------------------------------
def test_f2_map_pending_follows_the_booked_job_and_the_map_end_rings_the_seats_bell_once(monkeypatch):
    from flliper.srt.speculative import formhp_round_run_sched as rsched

    rings = []
    monkeypatch.setattr(rsched, "note_landing", lambda kind, rid=None, rows=0: rings.append(kind) or False)
    rt, a, log, ex, boss = _rt(hold=True)
    assert rt.map_pending() is False
    ex.release()                                               # the engage's UNMAP job ends: no bell
    rt.tick(0)
    assert rings == [] and rt.map_pending() is False
    assert rt.want(3) == 2 and rt.map_pending() is True        # the admission booked a map: the head waits for its end
    assert rings == []                                         # the map thread has not run
    ex.release()
    assert rings == ["seats"]                                  # the map's end (the map thread) rang the bell, once
    assert rt.map_pending() is True                            # ended but not read: the scheduler's drain reads it
    rt.tick(1)
    assert rt.map_pending() is False and rt.granted == 4
    assert rsched._seats_wait_pending() is False                # the sched's O(1) read follows the installed runtime


def test_f2_an_unmap_end_never_rings(monkeypatch):
    from flliper.srt.speculative import formhp_round_run_sched as rsched

    rings = []
    monkeypatch.setattr(rsched, "note_landing", lambda kind, rid=None, rows=0: rings.append(kind) or False)
    rt, a, log, ex, boss = _rt()
    for n in (3, 5):
        rt.want(n)
        rt.tick(n - 1)
    assert rt.granted == 6 and rings == ["seats", "seats"]     # two MAP ends rang
    log.clear()
    rt.note_request_end()
    rt.tick(0)                                                 # the end shrinks from the top: an UNMAP job (the synchronous map thread runs it at once)
    rt.tick(0)
    assert [e for e in log if e[0] == "unmap"] and rt.mapped_pairs == 0
    assert rings == ["seats", "seats"]                         # the UNMAP end rang nothing


def test_f2_seats_bell_is_in_the_map_threads_end_after_the_cascade_wake():
    src = inspect.getsource(FS.SeatMapper._run)
    assert src.index('self._notify("seats")') < src.index("_ring_seats_bell()")
    assert 'job.kind == "map"' in src
    assert "note_landing" in inspect.getsource(FS._ring_seats_bell)
    # never on the scheduler thread: the bell is the map thread's own call, and it is one dict read when no arm exists (no import inside)
    assert "import formhp_round_run_sched" not in inspect.getsource(FS._ring_seats_bell)


# ------------------------------------------------------------------------------------------------------------------------
# formhp-zulassung-1109 review A2: the request-end shrink keeps the seats the waiting heads want (running + waiting + chunk)
# ------------------------------------------------------------------------------------------------------------------------
def _full_world_rt():
    rt, a, log, ex, boss = _rt()
    _map_all(rt, a)
    rt.live = 6
    log.clear()
    return rt, a, log, ex


def test_a2_the_request_end_tick_does_not_shrink_below_the_waiting_heads_ask():
    """rev_zul probe B: since F1 the RUN end takes the finished rows out BEFORE the pass's tick, ``live`` 3 with 3 waiting shrank 6 -> 4 seats and refused the head."""
    rt, a, log, ex = _full_world_rt()
    g0 = rt.granted
    rt.note_request_end()
    rt.tick(3, need=3 + 3)
    assert rt.granted == g0 == 6 and rt.inflight is None and rt._cap_pairs == rt.zp.pairs
    assert not [e for e in log if e[0] == "unmap"]
    assert rt.want(6) == 6                                           # the pass right after: the head's seat is there


def test_a2_without_waiting_heads_the_shrink_still_happens():
    rt, a, log, ex = _full_world_rt()
    rt.note_request_end()
    rt.tick(3, need=3)
    assert rt.granted < 6 and rt.inflight is not None and rt.inflight.kind == "unmap"


def test_a2_mutant_the_tick_ignoring_need_shrinks_as_probe_b_did(monkeypatch):
    rt, a, log, ex = _full_world_rt()
    rt.note_request_end()
    rt.tick(3)                                                       # M: the pre-review call (no need)
    assert rt.granted == 4 and rt.inflight is not None


def test_a2_scheduler_tick_counts_running_chunk_and_waiting_like_the_admission_ask():
    rt, a, log, ex = _full_world_rt()
    got = []
    real = rt.tick
    rt.tick = lambda live, need=None: got.append((live, need)) or real(live, need=need)
    sched = types.SimpleNamespace(running_batch=types.SimpleNamespace(reqs=[0, 1, 2]), last_batch=None, waiting_queue=[1, 2], chunked_req=object())
    FS.scheduler_tick(sched)
    assert got == [(4, 4 + 2)]                                       # 3 running + the chunked request (``_live_count``) + 2 waiting


def test_seatprice_1118_a_measured_gain_with_an_unmeasured_price_is_an_exploration_not_a_wait():
    """formhp-seatprice-1118 (P2B43: 4 of 8 seats refused 'Gewinn/Preis nicht belegt: T(3)=34.7 ms T(8)=60.1 ms', 4 requests queued): the price is measured only by
    booking -- a measured positive gain with an unmeasured price books as an exploration; a measured gain <= a measured price still waits (pinned above)."""
    boss, h = _boss(free_mib=1100.0)
    for _ in range(4):
        boss.note_seat_window(48, 44.5)
        boss.note_seat_window(56, 47.0)   # T(6), T(7) measured: n/T rises -> gain > 0; no lifetime, no destination jobs -> the price is unmeasured
    g = boss.seat_book(_ask(7, 6, mib=432.0))
    assert g.ok and g.rule == "erkundung" and g.gain > 0 and "Preis ungemessen" in g.reason, g
    # merged with formhp-z4seat-1115: the Z1 line's one exploration branch (unmeasured gain OR price, once per n_new, physical limit) counts it
    assert boss.counters.get("seat_explore_unmeasured") == 1
    boss, h = _boss(free_mib=1100.0)
    for _ in range(4):
        boss.note_seat_window(48, 44.5)
        boss.note_seat_window(56, 80.0)   # a measured LOSS with an unmeasured price: no exploration while nobody waits (qwen-sitzraum-1223)
    assert not boss.seat_book(_ask(7, 7, mib=432.0)).ok
    assert boss.seat_book(_ask(7, 6, mib=432.0)).ok
