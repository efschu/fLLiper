# SPDX-License-Identifier: Apache-2.0
"""formhp-seatmap-1113 (13.11., decision: FORMHP-SEATS STRANDED + 'tms_set_spans rc=-12 -> FORMHP-SEATS MAP FAILED'; image K1F = formb-BASIS-5 0952ba6f47).

Evidence (K1F boot_weg2_dkrnfnvfp4bbar1sw311131444_0952ba6f47_1113_144518.D.log, counted by hand):
  * 29 x ``FORMHP-SEATS STRANDED`` -- 26 of them 'hot ids [], track ids [...]' (only host-RAM track ids held), 3 by a request row; the PR3B3 log 6fa7b0410b: 24, 22 by track ids.
    Cause: a pair that was just mapped adds its track ids to the BACK of the allocator's free list and snapshot / anchor / ping-pong draws take from the back, so the first
    long-lived states (tree anchors) sat in the pair's track range and held its VRAM at the next shrink.
  * 184 lines = 92 x ``FORMHP-SEATS MAP FAILED ... tms_set_spans of req_to_token ... (rc=-12)``: 54 ``FORMHP-DRVROOM REFUSED`` of an 8-127 MiB seat post, every one beside
    'open prefill chunk need beyond the room 462 MiB' (floor 912 + 462 = 1374 against 1183 driver-free AFTER the pair had taken its room), none with beyond = 0.
CPU only, plain pytest, never -n."""
from __future__ import annotations

import inspect
import os
import random

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import formhp_chunk_fit as CF  # noqa: E402
from flliper.srt import formhp_seats as FS  # noqa: E402
from flliper.srt import formhp_statecache as S  # noqa: E402
from flliper.srt import formhp_vram_haus as H  # noqa: E402
from flliper.srt import formhp_vram_ledger as vl  # noqa: E402
from flliper.srt.mem_cache.allocator import mamba as MM  # noqa: E402
from flliper.srt.pdflip import d_seat_vram as V  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

from test_formhp_seats_dyn_1109 import FakeOps, SyncExecutor, _alloc, _rt, _zp  # noqa: E402
from test_formhp_vramledger_1029 import FakeMem, _booking  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

MIB = 1 << 20
ENV_ORDER = "FLLIPER_FORMHP_SEAT_ZONE_ORDER"
ENV_BOOKED = "FLLIPER_FORMHP_SEAT_POSTS_BOOKED"


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for k in (FS.ENV, FS.ENV_BASE, S.ENV, S.ENV_SPARE, ENV_ORDER, ENV_BOOKED):
        monkeypatch.delenv(k, raising=False)
    S._STATE.clear()
    S._DETACHED.clear()
    S._DECLARED.clear()
    FS._RING.update(streams=[], arenas=[])
    FS.reset_for_tests()
    FS._ENGAGE.update(tried=False, why="")
    H.reset_for_tests()
    del CF._ACTIVE_FIT[:]
    vl._CARD["ledger"] = None
    V.BOOKED_WAIVE.update(n=0, post_mib=0.0, min_left_over_floor_mib=-1.0)
    yield
    S._STATE.clear()
    S._DETACHED.clear()
    FS.reset_for_tests()
    H.reset_for_tests()
    del CF._ACTIVE_FIT[:]
    vl._CARD["ledger"] = None


# ------------------------------------------------------------------------------------------------------------------------
# (1) STRANDED: the allocator draws the host ids OUTSIDE the track zone first
# ------------------------------------------------------------------------------------------------------------------------
HOT, CAP, SIZE = 7, 15, 40     # hot ids 1..7, track zone = host ids 8..15, permanent host ids 16..40


def _zoned():
    a = _alloc(size=SIZE, hot=HOT)
    assert a.set_zone_limit(HOT, CAP, "track")        # declared like statecache.declare_zones: every track id withheld
    assert a.set_zone_limit(11, CAP, "track")         # the first pair mapped: ids 8..11 join the free list (at its back, before the fix)
    return a


def _cold_draws(a, n):
    return [int(a.alloc(1)) for _ in range(n)]


def test_a_freshly_mapped_pairs_track_ids_are_drawn_after_every_other_host_id():
    a = _zoned()
    got = _cold_draws(a, 10)
    assert not (set(got) & {8, 9, 10, 11}), got            # 10 anchors / ping-pong ids: none lands in the pair's track range
    assert all(i > CAP for i in got)


def test_the_zone_ids_are_drawn_only_when_every_back_host_id_is_taken_and_the_lowest_first():
    a = _zoned()
    n_back = SIZE - CAP - MM._ZONE_OVERFLOW_FRONT                 # permanent ids 16..40 minus the 4 kept at the front (16..19) = 20..40
    got = _cold_draws(a, n_back)
    assert sorted(got) == list(range(CAP + 1 + MM._ZONE_OVERFLOW_FRONT, SIZE + 1))
    assert _cold_draws(a, 4) == [8, 9, 10, 11]                    # then the zone, the lowest pair's ids first: the higher pairs stay free for the shrink
    assert _cold_draws(a, 4) == [19, 18, 17, 16]                  # the front group last


def test_hot_draws_stay_lowest_first_and_are_not_touched():
    a = _zoned()
    assert [int(a.alloc_hot(1)) for _ in range(5)] == [1, 2, 3, 4, 5]
    a.free(torch.tensor([2]))
    assert int(a.alloc_hot(1)) == 2


def test_mutant_switch_off_the_old_order_draws_the_new_pairs_ids_first(monkeypatch):
    monkeypatch.setenv(ENV_ORDER, "0")
    a = _zoned()
    got = _cold_draws(a, 4)
    assert got == [11, 10, 9, 8], got                      # the defect the K1F boot showed: the first draws are the zone's own ids


def test_a_pool_without_a_track_zone_keeps_its_exact_order(monkeypatch):
    seqs = []
    for off in ("0", None):
        if off is None:
            monkeypatch.delenv(ENV_ORDER, raising=False)
        else:
            monkeypatch.setenv(ENV_ORDER, off)
        a = _alloc(size=30, hot=7)
        a.set_zone_limit(3, 7, "hot")
        seqs.append([int(a.alloc(1)) for _ in range(6)] + [int(a.alloc_hot(1)) for _ in range(3)])
    assert seqs[0] == seqs[1]


def test_the_zone_is_remembered_when_it_is_first_lowered_by_a_commit():
    a = _alloc(size=SIZE, hot=HOT)
    a._zones_map()["track"] = (11, CAP)                    # the zone stands at 11 without a declaring set_zone_limit call (a pool that was lowered by the seats' own shrink)
    assert "_track_zone_cap" not in a.__dict__
    a.zone_pend({"track": (HOT, 11, CAP)})
    a.zone_commit()
    assert a._track_zone_cap == CAP and a.zone_limit("track") == HOT


@pytest.mark.parametrize("seed", range(20))
def test_fuzz_the_order_never_draws_a_withheld_or_pending_id_and_never_holds_an_id_twice(seed):
    rnd = random.Random(seed)
    a = _alloc(size=SIZE, hot=HOT)
    a.set_zone_limit(HOT, CAP, "track")
    limit, pending, held = HOT, None, []
    for _ in range(400):
        r = rnd.random()
        lo = pending if pending is not None else limit
        if r < 0.40:
            got = a.alloc(1)
            if got is not None:
                assert not (lo < int(got) <= CAP), f"a draw returned {int(got)} above the track limit {lo}"
                held.append(got)
        elif r < 0.62 and held:
            a.free(held.pop(rnd.randrange(len(held))).reshape(-1))
        elif r < 0.72 and pending is None and limit > HOT:
            pending = max(HOT, limit - 4)
            a.zone_pend({"track": (pending, limit, CAP)})
        elif r < 0.84 and pending is not None:
            if any(pending < int(t) <= CAP for t in held):   # what the map thread reads: a track id of the pair is held -> STRANDED -> unpend
                a.zone_unpend()
            else:
                a.zone_commit()
                limit = pending
            pending = None
        elif pending is None and limit < CAP:
            limit = min(CAP, limit + 4)
            a.set_zone_limit(limit, CAP, "track")
        ids = sorted(int(t) for t in held)
        assert len(ids) == len(set(ids))
        if pending is None:
            assert not (set(a.free_slots.tolist()) & set(range(limit + 1, CAP + 1)))
        assert len(set(a.free_slots.tolist())) == len(a.free_slots)


def _two_pairs_one_mapped(monkeypatch=None):
    rt, a, log, ex, boss = _rt()
    rt.want(3)
    rt.tick(2)
    assert rt.granted == 4 and rt.mapped_pairs == 1 and a.zone_limit("track") == 7 + 8      # pair 0: track ids 8..15
    return rt, a, log, ex, boss


def _anchors_then_request_end(rt, a, n=5):
    for _ in range(n):
        a.alloc(1)               # tree anchors / ping-pong snapshots: host-id draws (nothing live holds a hot id)
    rt.note_request_end()
    rt.tick(0)                   # the scheduler pends the pair and posts the job; the synchronous map thread reads slot_used on the fence's snapshot
    rt.tick(0)                   # the mailbox: STRANDED, or the unmap end


def test_k1f_the_pair_is_unmapped_at_the_request_end_when_the_anchors_sit_outside_its_track_range():
    rt, a, log, ex, boss = _two_pairs_one_mapped()
    _anchors_then_request_end(rt, a)
    assert rt.stats["stranded"] == 0 and rt.mapped_pairs == 0 and rt._cap_pairs == 0
    assert [e for e in log if e[0] == "unmap"][-1] == ("unmap", 0)


def test_mutant_k1f_with_the_old_order_the_same_anchors_hold_the_pair_stranded_by_track_ids(monkeypatch, caplog):
    monkeypatch.setenv(ENV_ORDER, "0")
    rt, a, log, ex, boss = _two_pairs_one_mapped()
    with caplog.at_level("INFO"):
        _anchors_then_request_end(rt, a)
    assert rt.stats["stranded"] >= 1 and rt.mapped_pairs == 1
    assert rt.stats["stranded_by_track"] >= 1 and rt.stats.get("stranded_by_hot", 0) == 0
    assert any("STRANDED" in r.getMessage() and "hot ids []" in r.getMessage() and "track ids [" in r.getMessage() for r in caplog.records)


def test_a_track_id_in_the_zone_still_strands_honestly_when_every_other_host_id_is_in_use():
    rt, a, log, ex, boss = _two_pairs_one_mapped()
    _anchors_then_request_end(rt, a, n=(SIZE - (HOT + 16)) + 2)   # the permanent host ids (24..40 of this harness) are gone: the zone's lowest ids (8, 9) are drawn
    assert rt.stats["stranded_by_track"] >= 1 and rt.mapped_pairs == 1


def test_v2_a1_an_active_draw_that_runs_out_of_hot_ids_takes_a_permanent_host_id_not_the_zones_highest():
    a = _zoned()
    got = [int(a.alloc_hot(1)) for _ in range(HOT)]
    assert got == [1, 2, 3, 4, 5, 6, 7]
    over = int(a.alloc_hot(1))                                    # the 8th active state: no hot id left -> the FRONT of the host section
    assert over == 16 and not (8 <= over <= CAP), over            # a permanent id (the old order took 16 as well); v1 took 11 = the next shrink pair's id


def test_v2_a1_mutant_without_the_front_group_the_overflow_lands_in_the_zone(monkeypatch):
    monkeypatch.setattr(MM, "_ZONE_OVERFLOW_FRONT", 0)
    a = _zoned()
    for _ in range(HOT):
        a.alloc_hot(1)
    assert int(a.alloc_hot(1)) == 11                              # the finding: the highest MAPPED track id (alloc_hot.mamba.py:425 took the list front)


def test_v2_a1_the_overflow_is_counted_from_the_lagged_probes():
    S._STATE.update(hot=HOT, counters={"hot_alloc": 0, "cold_active": 0, "probed": 0}, probes=[(None, torch.tensor([9, 12, 3, 40]))],
                    zone={"zones": {"track": {"first": HOT + 1, "ids": 8}}})
    S._drain_probes()
    c = S._STATE["counters"]
    assert (c["probed"], c["cold_active"], c["hot_overflow_into_zone"]) == (4, 3, 2)      # 9 and 12 are in 8..15, 40 is permanent, 3 is hot
    e = FS._seatmap_extra_effect()
    assert e["hot_overflow_into_zone"] == 2.0 and e["hot_overflow_probed"] == 4.0


def test_v2_a1_the_extra_effect_never_touches_an_unborn_statecache():
    assert not S._STATE
    FS._seatmap_extra_effect()
    assert not S._STATE                                           # ``_drain_probes`` would have written ``probes`` into it (wants_pool asks ``if _STATE``)


def test_v2_a4_a_pool_with_a_track_zone_and_seat_lowest_off_draws_the_same_with_the_switch_on_and_off(monkeypatch):
    seqs = []
    for val in ("0", "1"):
        monkeypatch.setenv(ENV_ORDER, val)
        a = _alloc(size=SIZE, hot=HOT, lowest=False)
        a.set_zone_limit(HOT, CAP, "track")
        a.set_zone_limit(11, CAP, "track")
        seqs.append([int(a.alloc(1)) for _ in range(8)] + [int(a.alloc_hot(1)) for _ in range(4)])
    assert seqs[0] == seqs[1]


def test_v2_a4_the_switch_is_read_once_at_set_seat_lowest_and_not_at_every_free(monkeypatch):
    a = _alloc(size=SIZE, hot=HOT)                                # switch ON (default) at set_seat_lowest
    monkeypatch.setenv(ENV_ORDER, "0")                            # flipped afterwards: this allocator keeps its order
    a.set_zone_limit(HOT, CAP, "track")
    a.set_zone_limit(11, CAP, "track")
    assert not ({8, 9, 10, 11} & set(_cold_draws(a, 10)))
    src = inspect.getsource(MM.MambaSlotAllocator._order_free) + inspect.getsource(MM.MambaSlotAllocator._track_zone_for_order)
    assert "envs" not in src and "environ" not in src            # nothing per free() but host ints and one attribute


def test_v2_a2_k1f_14_51_56_the_chunk_need_opens_after_the_plan_check_and_the_waiver_is_counted_and_named(caplog):
    rt, a, log, ex, boss = _rt()
    _ledger(0.0, step=512)                                        # floor 912, no open chunk need at the PLAN check
    rt.driver_free = lambda: 1887.0
    rt.torch_cache_returnable = lambda: 0.0
    ok, _why = rt._phys_fits(704.0)
    assert ok                                                     # 1887 - 704 = 1183 >= 912: the seat is granted
    led = vl._CARD["ledger"]
    with led._lock:
        led.scopes[CF.CHUNK_HOLD_NAME] = 462.0                    # CHUNK-FIT decides need=462 right after the plan check (K1F)
    assert not rt._phys_fits(704.0)[0]                            # the plan check would refuse NOW: the premise 'beyond was counted' is false for this sequence
    sp = _sp()
    assert sp._room_verdict(8 * MIB, 1183 * MIB) is not None      # the map thread, unbooked: refused (1175 < 1374) -> MAP FAILED rc=-12 with the pair mapped
    with caplog.at_level("INFO"):
        with V.booked_room():
            assert sp._room_verdict(8 * MIB, 1183 * MIB) is None
    assert V.BOOKED_WAIVE["n"] == 1 and V.BOOKED_WAIVE["post_mib"] == pytest.approx(8.0) and V.BOOKED_WAIVE["min_left_over_floor_mib"] == pytest.approx(1175 - 912)
    lines = [r.getMessage() for r in caplog.records if "BOOKED-WAIVER" in r.getMessage()]
    assert len(lines) == 1 and "8.0 MiB" in lines[0] and "1183 MiB driver-free" in lines[0] and "hard floor 912 MiB" in lines[0] and "462 MiB" in lines[0]
    e = FS._seatmap_extra_effect()
    assert e["booked_beyond_waived"] == 1.0 and e["booked_waived_post_mib"] == pytest.approx(8.0)


def test_v2_a2_a_booked_mapping_that_fits_with_beyond_is_not_counted_as_waived():
    _ledger(462.0, step=512)
    sp = _sp()
    with V.booked_room():
        assert sp._room_verdict(8 * MIB, 3000 * MIB) is None      # 2992 >= 1374: the waiver changed nothing
    assert V.BOOKED_WAIVE["n"] == 0


# ------------------------------------------------------------------------------------------------------------------------
# (2) MAP FAILED rc=-12: the posts of a seat MAP are a booked mapping (hard floor, not floor + the open chunk need)
# ------------------------------------------------------------------------------------------------------------------------
def _ledger(hold_mib, step=512):
    led = vl.CardLedger(card=0, role="host", rank=0, nvml_total_mib=32607, booking=_booking(reserve=0, step=step), key="k", boot="t", mem=FakeMem(total_mib=32111))
    with led._lock:
        led.scopes[CF.CHUNK_HOLD_NAME] = float(hold_mib)
    vl._CARD["ledger"] = led
    return led


def _sp():
    return V.TmsSpans(symbol=lambda name: None)


def test_k1f_14_51_56_the_8_mib_post_beside_1183_free_is_refused_only_by_the_open_chunk_need():
    _ledger(462.0)
    sp = _sp()
    line, floor, beyond = sp._room_line_bytes()
    assert (floor, int(beyond), line // MIB) == (912, 462, 1374)
    assert sp._room_verdict(8 * MIB, 1183 * MIB) is not None          # the log's refusal, unbooked
    with V.booked_room():
        line_b, floor_b, beyond_b = sp._room_line_bytes()
        assert (floor_b, beyond_b, line_b // MIB) == (912, 0.0, 912)
        assert sp._room_verdict(8 * MIB, 1183 * MIB) is None            # a booked post maps: 1175 >= 912
    assert sp._room_line_bytes()[0] // MIB == 1374                      # the scope ends with the block (nothing leaks into the next mapping)


def test_the_booked_posts_never_cross_the_hard_floor():
    _ledger(462.0)
    sp = _sp()
    with V.booked_room():
        assert sp._room_verdict(8 * MIB, 920 * MIB) is None            # 912 left: the floor itself is met
        why = sp._room_verdict(8 * MIB, 919 * MIB)                     # 911 left: under the floor (user reserve + near-OOM + OOM step)
    assert why is not None and "floor 912 MiB" in why and "beyond the room 0 MiB" in why


def test_the_booked_scope_is_per_thread_and_reentrant():
    import threading

    _ledger(462.0)
    sp = _sp()
    seen = {}
    with V.booked_room():
        with V.booked_room():
            pass
        assert sp._room_line_bytes()[0] // MIB == 912                   # still booked after the inner block
        t = threading.Thread(target=lambda: seen.update(line=sp._room_line_bytes()[0] // MIB))
        t.start()
        t.join()
    assert seen["line"] == 1374                                         # another thread's mapping (the KV elastic map-up, a chunk) keeps floor + the chunk need


def test_mutant_switch_off_the_booked_post_is_judged_on_the_old_line(monkeypatch):
    monkeypatch.setenv(ENV_BOOKED, "0")
    _ledger(462.0)
    sp = _sp()
    with V.booked_room():
        assert sp._room_line_bytes()[0] // MIB == 1374
        assert sp._room_verdict(8 * MIB, 1183 * MIB) is not None


def test_a_seat_map_job_runs_its_posts_booked_and_an_unmap_job_does_not():
    seen = []

    class Ops(FakeOps):
        def apply_posts(self, seats):
            seen.append(getattr(V._ROOM_TLS, "booked", 0))
            return 0

    rt, a, log, ex, boss = _rt()
    rt.mapper.ops = Ops(log)
    rt.mapper.ops.alloc, rt.mapper.ops.zp = a, rt.zp
    seen.clear()
    rt.want(3)
    rt.tick(2)                                          # the MAP job
    assert seen == [1]
    rt.note_request_end()
    rt.tick(0)
    rt.tick(0)                                          # the UNMAP job
    assert seen == [1, 0] and getattr(V._ROOM_TLS, "booked", 0) == 0


def test_a_post_refused_with_rc_minus_12_is_counted_as_a_room_failure_and_the_request_keeps_waiting():
    class Ops(FakeOps):
        def apply_posts(self, seats):
            raise RuntimeError("FORMHP-SEATS: tms_set_spans of req_to_token for 4 seats failed (rc=-12)")

    rt, a, log, ex, boss = _rt()
    rt.mapper.ops = Ops(log)
    rt.mapper.ops.alloc, rt.mapper.ops.zp = a, rt.zp
    rt.want(3)
    rt.tick(2)
    assert rt.granted == 2 and rt.stats["map_failed"] == 1 and rt.stats["map_failed_room"] == 1
    e = rt.effect()
    assert e["map_failed_room"] == 1.0 and e["stranded_by_track"] == 0.0


def test_the_seat_job_source_wraps_only_the_posts_in_the_booked_scope():
    import ast
    import textwrap

    tree = ast.parse(textwrap.dedent(inspect.getsource(FS.SeatMapper._run)))
    booked = [n for n in ast.walk(tree) if isinstance(n, ast.With) and any(isinstance(i.context_expr, ast.Call) and getattr(i.context_expr.func, "id", "") == "_booked_posts_ctx" for i in n.items)]
    assert len(booked) == 1
    names = {getattr(c.func, "attr", "") for b in booked[0].body for c in ast.walk(b) if isinstance(c, ast.Call)}
    assert "apply_posts" in names and "apply_ring" not in names and "apply_big" not in names    # the ring arenas / the big pool are NOT part of the exemption
    assert "booked_room" in inspect.getsource(FS._booked_posts_ctx)


def test_the_effect_carries_the_stranded_causes_for_the_feature_effect_line():
    rt, a, log, ex, boss = _rt()
    e = rt.effect()
    for k in ("stranded_by_hot", "stranded_by_track", "stranded_by_row", "stranded_by_seats", "stranded_by_unnamed", "map_failed_room", "hot_overflow_into_zone", "booked_beyond_waived"):
        assert e[k] == 0.0, k
    FS._fe_fold(rt)
    from flliper.srt import feature_effect as fe

    assert "seat-zone-order" in fe._FEATURES


def test_both_switches_are_registered_default_on(monkeypatch):
    from flliper.srt.environ import envs

    for name in ("FLLIPER_FORMHP_SEAT_ZONE_ORDER", "FLLIPER_FORMHP_SEAT_POSTS_BOOKED"):
        monkeypatch.delenv(name, raising=False)
        assert getattr(envs, name).get() is True
        monkeypatch.setenv(name, "0")
        assert getattr(envs, name).get() is False
