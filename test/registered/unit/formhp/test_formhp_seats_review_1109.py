# SPDX-License-Identifier: Apache-2.0
"""formhp-seats-1109, fixes of the review: K2 end-fence snapshot, K3 zone-aware reset, K4 truthful fallback that maps the zones, K5 gapped ladders
refused, M1 permanent waiters, M2 a failed map is a blocked ask, M7 partial unmap never un-pends, N1/N2. K1 lives in test_formhp_seats_dyn_1109 (k1). Each K point has a mutant."""

from __future__ import annotations

import logging
import types

import pytest
import torch

from flliper.srt import formhp_seats as FS
from flliper.srt import formhp_statecache as S
from flliper.srt import formhp_vram_haus as H
from test_formhp_seats_dyn_1109 import (FakeBoss, FakeDriver, FakeOps, Fence, SyncExecutor, _alloc, _born_zoned, _clean, _map_all, _rt, _zp)  # noqa: F401

MIB = 1 << 20


# ------------------------------------------------------------------------------------------------ K2
def _held_runtime(hold=True):
    """A runtime with 2 pairs mapped and the 5 first hot ids held; the map thread HELD (the job runs when the test lets it)."""
    rt, a, log, ex, boss = _rt()
    rt.want(5)
    rt.tick(4)
    ex.hold = hold
    return rt, a, log, ex, boss


def test_k2_a_release_between_the_fence_and_the_read_cannot_unstrand_an_id():
    rt, a, log, ex, boss = _rt()
    rt.want(5)
    rt.tick(4)
    assert rt.mapped_pairs == 2
    log.clear()
    held = [int(a.alloc_hot(1)) for _ in range(5)]  # ids 1..5 held; id 5 sits in pair 1
    ex.hold = True  # the map thread has not read yet
    rt.live = 4
    rt._shrink_to(1, "request_end")  # pair 1 (ids 6, 7) is free at the fence; pair 0 (ids 4, 5) stays
    assert rt.inflight is not None and rt.inflight.pairs == (1,) and not bool(rt.inflight.snap.any())
    a.free(torch.tensor(held))  # releases AFTER the fence, BEFORE the map thread reads
    ex.release()
    rt.tick(0)
    assert rt.stats["stranded"] == 0 and rt.mapped_pairs == 1  # nothing was held in pair 1 at the fence: the unmap stands


def test_k2_an_id_held_at_the_fence_strands_even_if_it_is_released_before_the_read():
    rt, a, log, ex, boss = _rt()
    rt.want(5)
    rt.tick(4)
    # hold ids so that pair 1 (hot ids 6, 7) is in use at the fence: draw 7 hot ids
    held = [int(a.alloc_hot(1)) for _ in range(7)]
    assert max(held) == 7
    log.clear()
    ex.hold = True
    rt.live = 0
    rt._shrink_to(0, "request_end")
    assert rt.inflight is not None and rt.inflight.snap is not None and bool(rt.inflight.snap.any())
    a.free(torch.tensor(held))  # every request ends AFTER the fence, before the map thread reads
    ex.release()
    rt.tick(0)
    assert rt.stats["stranded"] == 1 and rt.mapped_pairs == 2 and not [e for e in log if e[0] == "unmap"]  # strands: its round may still have been running


def test_k2_mutant_deciding_on_the_live_read_unmaps_under_a_running_round(monkeypatch):
    rt, a, log, ex, boss = _rt()
    rt.want(5)
    rt.tick(4)
    held = [int(a.alloc_hot(1)) for _ in range(7)]
    log.clear()
    ex.hold = True
    rt.live = 0
    monkeypatch.setattr(type(a), "zone_snapshot", lambda self, ranges: None)  # the mutant: no snapshot -> the old live read
    rt._shrink_to(0, "request_end")
    a.free(torch.tensor(held))
    ex.release()
    rt.tick(0)
    with pytest.raises(AssertionError):
        assert rt.stats["stranded"] == 1, "unmapped a pair whose id was held at the fence (the review K2 race)"


def test_k2_the_fence_covers_the_forward_stream_too(monkeypatch):
    rec = []

    class Ev:
        def __init__(self):
            self.s = None

        def record(self, stream=None):
            rec.append(stream)

        def synchronize(self):
            rec.append("sync")

    monkeypatch.setattr(FS, "_cuda", lambda: types.SimpleNamespace(Event=Ev))
    f = FS._stream_fence(types.SimpleNamespace(forward_stream="fwd"))
    assert rec == [None, "fwd"] and isinstance(f, FS._MultiFence)
    f.synchronize()
    assert rec[-2:] == ["sync", "sync"]


# ------------------------------------------------------------------------------------------------ K3
def test_k3_reset_zeroes_only_mapped_ids_and_a_whole_zero_would_not():
    drv, t = _born_zoned(slots=24, hot=7, floor=3, track=8, mapped=False)
    t.fill_(7.0)
    bad = set()
    for zn in S.zone_state()["zones"].values():
        width = zn["ids"] // len(zn["pairs"])
        for k, m in enumerate(zn["mapped"]):
            if not m:
                bad.update(range(zn["first"] + k * width, zn["first"] + (k + 1) * width))
    assert S.zero_temporal_mapped(t, 0)
    for sid in range(24):
        assert bool((t[:, sid] == 7.0).all()) == (sid in bad), sid  # unmapped ids untouched, every mapped id zeroed
    t.fill_(7.0)
    S.zone_map("hot", 0, driver=drv)  # a mapped pair is zeroed again
    S.zero_temporal_mapped(t, 0)
    assert bool((t[:, 4:6] == 0).all()) and bool((t[:, 6:8] == 7.0).all())
    # the mutant: a whole zero_() writes the unmapped ids too
    t.fill_(7.0)
    t.zero_()
    assert bad & {sid for sid in range(24) if bool((t[:, sid] == 0).all())}


def test_k3_keep_rows_are_respected_and_a_foreign_tensor_is_not_ours():
    drv, t = _born_zoned(slots=24, hot=7, floor=3, track=8, mapped=True)
    t.fill_(5.0)
    assert S.zero_temporal_mapped(t, 2) and bool((t[:, :2] == 5.0).all()) and bool((t[:, 2:] == 0).all())
    assert S.zero_temporal_mapped(torch.zeros(2, 24, 3), 0) is False


def test_k3_the_posts_rows_above_the_granted_seats_are_not_zeroed():
    rt, a, log, ex, boss = _rt()
    ops = rt.mapper.ops
    ops.posts = types.SimpleNamespace(mapped_rows=3)
    assert FS.mapped_post_rows() == 3
    ops.posts = None
    assert FS.mapped_post_rows() is None
    FS.reset_for_tests()
    assert FS.mapped_post_rows() is None


def test_k3_a_flush_waits_for_a_map_job_in_flight():
    rt, a, log, ex, boss = _rt()
    ex.hold = True
    rt.want(3)
    assert rt.inflight is not None
    import threading

    threading.Timer(0.05, ex.release).start()
    rt.flush_barrier(5.0)
    assert rt.inflight is None and rt.mapped_pairs == 1  # the result is read before the zero


# ------------------------------------------------------------------------------------------------ K4 / K5
def _engaged_world(monkeypatch, ladder):
    drv = FakeDriver()
    S._STATE.clear()
    S.born_temporal(4, 24, (48, 128, 128), torch.float32, "cuda:0", 7, driver=drv, as_tensor=drv.as_tensor, zone_floor=3, track_ids=8, zone_mapped=False)
    a = _alloc(size=23, hot=7, lowest=False)
    S.declare_zones(a, 3, 7, 8)
    S._STATE.update(allocator=a, pool=types.SimpleNamespace())
    req_pool = types.SimpleNamespace(size=6, _alloc_size=7, free_slots=[1, 2, 3, 4, 5, 6], mamba_pool=types.SimpleNamespace(mamba_cache=types.SimpleNamespace()),
                                     set_seat_lowest=lambda on=True: None)
    sched = types.SimpleNamespace(req_to_token_pool=req_pool, running_batch=None, waiting_queue=[], chunked_req=None,
                                  server_args=types.SimpleNamespace(speculative_num_draft_tokens=8, cuda_graph_bs_decode=ladder, max_running_requests=6))
    monkeypatch.setattr(FS, "_zero_range", lambda p, n: None)
    return drv, a, sched


def test_k4_a_refused_ladder_maps_every_zone_pair_and_every_id_is_drawable_and_the_line_tells_the_truth(monkeypatch, caplog):
    drv, a, sched = _engaged_world(monkeypatch, [1, 2, 3, 4])  # does not reach 6 seats
    assert a.zone_withheld_slots() == 4 + 8 and not S.zone_state()["zones"]["hot"]["mapped"][0]
    with caplog.at_level(logging.INFO, logger="flliper.srt.formhp_seats"):
        rt = FS.try_engage(sched, driver=drv, executor=lambda: SyncExecutor(), tms=None, zero=lambda p, n: None, fence=lambda: None)
    assert rt is None and FS.runtime() is None
    z = S.zone_state()["zones"]
    assert all(z["hot"]["mapped"]) and all(z["track"]["mapped"]) and a.zone_withheld_slots() == 0  # the OLD state: all mapped, all ids drawable
    assert {4, 5, 6, 7} <= set(a.free_slots.tolist())
    text = "\n".join(r.getMessage() for r in caplog.records)
    assert "FALLBACK" in text and "all growth-zone pairs mapped again" in text and "every seat stays mapped" not in text


def test_k4_mutant_a_fallback_that_maps_nothing_leaves_the_ids_withheld(monkeypatch):
    drv, a, sched = _engaged_world(monkeypatch, [1, 2, 3, 4])
    monkeypatch.setattr(FS, "map_all_zones", lambda why, driver=None: 0)  # the mutant: log "not engaged" and leave everything as born
    FS.try_engage(sched, driver=drv, executor=lambda: SyncExecutor(), tms=None, zero=lambda p, n: None, fence=lambda: None)
    assert a.zone_withheld_slots() > 0 and not any(S.zone_state()["zones"]["hot"]["mapped"])  # exactly the review's silent breakdown


def test_k4_an_engage_that_raises_also_maps_everything(monkeypatch):
    drv, a, sched = _engaged_world(monkeypatch, [1, 2, 3, 4, 5, 6])
    monkeypatch.setattr(FS, "build_host", lambda *a_, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    assert FS.try_engage(sched, driver=drv) is None
    assert a.zone_withheld_slots() == 0 and all(S.zone_state()["zones"]["hot"]["mapped"])


def test_k4_a_zone_that_cannot_be_mapped_is_a_hard_named_stop(monkeypatch, caplog):
    drv, a, sched = _engaged_world(monkeypatch, [1, 2, 3, 4])

    def fail(size, device, loc):
        raise S.StateCacheError("cuMemCreate OOM")

    drv.create = fail
    with caplog.at_level(logging.ERROR, logger="flliper.srt.formhp_seats"):
        with pytest.raises(FS.SeatsFallbackFailed, match="restoring the old state FAILED"):
            FS.map_all_zones("test", drv)
    assert "FALLBACK (test): restoring the old state FAILED" in "\n".join(r.getMessage() for r in caplog.records)


def test_k4_the_plan_does_not_birth_zones_for_a_ladder_the_engage_would_refuse(monkeypatch):
    from flliper.srt import formhp_gdn_state as G
    from test_formhp_gdn_state_1026 import QWEN38_FLASH_NEXT, _sa

    for k, v in {"FLLIPER_FORMHP": "1", "FLLIPER_PDFLIP_GROUP": "D"}.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setenv("FLLIPER_MAMBA_SSM_DTYPE", "float32")
    ok = G.post_from_server_args(_sa(max_running_requests=6, cuda_graph_bs_decode=[1, 2, 3, 4, 5, 6]), "", 524288, QWEN38_FLASH_NEXT, statecache=True)
    bad = G.post_from_server_args(_sa(max_running_requests=6, cuda_graph_bs_decode=[1, 2, 3, 4]), "", 524288, QWEN38_FLASH_NEXT, statecache=True)
    assert getattr(ok.statecache, "zone_floor", 0) > 0 and getattr(bad.statecache, "zone_floor", 0) == 0


def test_k5_a_ladder_with_gaps_is_accepted_only_with_the_mask_wired(monkeypatch):
    lad = FS.default_ladder(16)
    assert FS.MASK_WIRED is True  # formhp-padmask-1109: the router mask is wired (test_formhp_padmask_1109) and the host prep reads -1 as "no expert"
    assert FS.buckets_ok(list(range(1, 17)), 16)[0]  # gapless: never needs the mask
    monkeypatch.setattr(FS, "padding_mask_on", lambda: True)  # the boot's ladder has gaps -> the graph buffers carry num_token_non_padded
    assert FS.buckets_ok(lad, 16)[0]
    monkeypatch.setattr(FS, "MASK_WIRED", False)  # the review's mutant: the mask is not wired -> the gapped ladder is refused again
    ok, why = FS.buckets_ok(lad, 16)
    assert not ok and "nothing masks them" in why
    monkeypatch.undo()
    monkeypatch.setattr(FS, "MASK_WIRED", False)
    FS._MASK["on"] = None
    assert FS.padding_mask_on() is False  # unwired: the graph buffers never carry the count
    ok, why = FS.plan_allows(types.SimpleNamespace(cuda_graph_bs_decode=list(lad), cuda_graph_bs=None), 16)
    assert not ok
    FS._MASK["on"] = None


# ------------------------------------------------------------------------------------------------ M1 / M2 / M7 / N1 / N2
def test_m1_the_waiter_is_permanent_and_asked_at_every_redistribute_for_card_0_only():
    H.reset_for_tests()
    asked = []
    boss = H.BOSS
    boss.seat_waiters.append(lambda card: asked.append(card) or 0.0)
    H.arm(0, 32607.0)
    boss.redistribute([0], "a", returned_mib={0: 10.0})
    boss.redistribute([0], "b", returned_mib={0: 10.0})
    boss.redistribute([1], "c", returned_mib={1: 10.0})
    assert asked == [0, 0] and len(boss.seat_waiters) == 1
    H.reset_for_tests()


def test_m2_a_failed_map_blocks_the_ask_until_an_event():
    rt, a, log, ex, boss = _rt()
    rt.mapper.ops = types.SimpleNamespace(map_pair=lambda p: (_ for _ in ()).throw(RuntimeError("cuMemCreate OOM")), apply_posts=lambda s: 0, apply_ring=lambda s, g: 0,
                                          apply_big=lambda s: 0)
    rt.want(3)
    rt.tick(0)
    n = len(boss.asks)
    assert rt.stats["map_failed"] == 1 and rt._blocked_n == 4  # the seats of the failed job (1 pair = 4 seats)
    for _ in range(40):
        rt.want(3)
    assert len(boss.asks) == n  # no new booking, no new job: not a clock at loop speed
    rt.note_request_end()
    rt.want(3)
    assert len(boss.asks) == n + 1


def test_m7_a_partly_failed_unmap_never_gives_the_ids_back_and_the_statecache_remembers_the_missing_pages():
    drv, t = _born_zoned(slots=24, hot=7, floor=3, track=8, mapped=True)
    real = drv.unmap
    n = {"i": 0}

    def flaky(ptr, size):
        n["i"] += 1
        if n["i"] == 3:
            raise RuntimeError("cuMemUnmap failed")
        return real(ptr, size)

    drv.unmap = flaky
    with pytest.raises(RuntimeError):
        S.zone_unmap("hot", 0, driver=drv)
    zn = S.zone_state()["zones"]["hot"]
    assert zn["mapped"][0] is False and zn["part"][0] == [False, False, True, True]  # two ranges gone, two still mapped
    drv.unmap = real
    S.zone_map("hot", 0, driver=drv)
    assert zn["mapped"][0] is True and 0 not in zn["part"]
    maps = [c for c in drv.calls if c[0] == "map"]
    assert len(maps) >= 2  # only the two missing ranges were created again


def test_m7_the_runtime_commits_a_partial_unmap_instead_of_unpending():
    rt, a, log, ex, boss = _rt()
    rt.want(3)
    rt.tick(3)
    assert rt.mapped_pairs == 1

    def partial(p):
        raise RuntimeError("cuMemUnmap failed half way")

    rt.mapper.ops.unmap_pair = partial
    rt.live = 0
    r0 = rt.stats["returns"]
    rt._shrink_to(0, "request_end")
    rt.tick(0)
    assert rt.stats["returns"] == r0 + 1 and rt.mapped_pairs == 0 and rt._cap_pairs == 0
    assert {4, 5} <= set(a.zone_withheld_ids()) and not ({4, 5} & set(a.free_slots.tolist()))  # NOT drawable again


def test_m7_mutant_unpend_after_a_partial_unmap_would_hand_out_ids_without_pages():
    rt, a, log, ex, boss = _rt()
    rt.want(3)
    rt.tick(3)
    a.zone_pend({"hot": (3, 5, 7)})
    a.zone_unpend()
    assert {4, 5} <= set(a.free_slots.tolist())  # what the old code did after a partial failure: the ids are drawable while their pages are gone


def test_n2_the_cap_is_the_launches_not_the_roundings(monkeypatch):
    drv, a, sched = _engaged_world(monkeypatch, [1, 2, 3, 4, 5, 6])
    sched.server_args.max_running_requests = 4
    rt = FS.build_host(sched, driver=drv, executor=lambda: SyncExecutor(), tms=None, zero=lambda p, n: None, fence=lambda: None)
    assert rt.zp.cap_seats == 4


def test_n1_a_failed_capture_map_releases_what_it_mapped_and_stops_the_capture(monkeypatch):
    drv, t = _born_zoned(mapped=False)
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    monkeypatch.setenv("FLLIPER_PDFLIP_GROUP", "D")
    real = drv.create
    n = {"i": 0}

    def flaky(size, device, loc):
        n["i"] += 1
        if n["i"] == 6:
            raise S.StateCacheError("cuMemCreate OOM")
        return real(size, device, loc)

    drv.create = flaky
    with pytest.raises(S.StateCacheError):
        with FS.capture_window(driver=drv, zero=lambda p, n_: None):
            pytest.fail("the capture must not run on unmapped ids")
    assert not any(any(zn["mapped"]) for zn in S.zone_state()["zones"].values())


# ------------------------------------------------------------------------------------------------ delta review A1 .. A4
class _St:
    def __init__(self, n_slots=131840, live=1000):
        self.n_slots, self.live = n_slots, live

    def set_live_slots(self, n):
        self.live = n or self.n_slots


def _ring_world(monkeypatch, ladder=(1, 2, 3, 4)):
    drv, a, sched = _engaged_world(monkeypatch, list(ladder))
    from flliper.srt.formhp_seats import PrefixArena

    arenas = [PrefixArena(64, 1024, "cuda:0", chunk_rows=16, driver=drv, as_tensor=drv.as_tensor, granule=1 << 14, map_rows=20) for _ in range(2)]
    streams = [_St()]
    FS._RING.update(arenas=arenas, streams=streams)
    return drv, a, sched, arenas, streams


def test_a1_the_fallback_restores_the_kv_ring_whole_and_the_live_word(monkeypatch, caplog):
    drv, a, sched, arenas, streams = _ring_world(monkeypatch)
    assert all(ar.mapped == [True, True, False, False] for ar in arenas) and streams[0].live == 1000
    with caplog.at_level(logging.INFO, logger="flliper.srt.formhp_seats"):
        assert FS.try_engage(sched, driver=drv) is None
    assert all(all(ar.mapped) for ar in arenas) and streams[0].live == streams[0].n_slots  # the old state: the whole ring, the whole live size
    assert "KV ring arenas whole" in "\n".join(r.getMessage() for r in caplog.records)


def test_a1_mutant_a_fallback_without_the_ring_runs_six_seats_on_a_two_seat_ring(monkeypatch):
    drv, a, sched, arenas, streams = _ring_world(monkeypatch)
    orig = FS.map_all_zones

    def no_ring(why, driver=None):
        saved = (list(FS._RING["arenas"]), list(FS._RING["streams"]))
        FS._RING.update(arenas=[], streams=[])
        try:
            return orig(why, driver)
        finally:
            FS._RING.update(arenas=saved[0], streams=saved[1])

    monkeypatch.setattr(FS, "map_all_zones", no_ring)
    FS.try_engage(sched, driver=drv)
    assert a.zone_withheld_slots() == 0 and streams[0].live == 1000  # ids released but the ring stays at the floor: masked KV, wrong tokens (review D1)
    assert not all(all(ar.mapped) for ar in arenas)


def test_a2_a_refused_detach_gives_every_rank_its_old_state_host_and_peer(monkeypatch, caplog):
    drv, a, sched, arenas, streams = _ring_world(monkeypatch)
    peer = _alloc(size=23, hot=7, lowest=False)
    S.declare_zones(peer, 3, 7, 8)  # a peer rank's replica allocator
    assert peer.zone_withheld_slots() == 12
    with caplog.at_level(logging.INFO, logger="flliper.srt.formhp_seats"):
        FS.map_all_zones("no detach: the agreement refused", drv)
    assert peer.zone_withheld_slots() == 0 and a.zone_withheld_slots() == 0 and FS._ENGAGE["tried"] is True
    assert all(all(ar.mapped) for ar in arenas) and "no detach" in "\n".join(r.getMessage() for r in caplog.records)
    assert S._DECLARED == []


def test_a2_the_detach_module_calls_the_fallback_on_the_refused_branch():
    import inspect

    from flliper.srt import formhp_detach as D

    src = inspect.getsource(D.detach_after_scheduler_init)
    i = src.index("if not verdict.detach:\n        logger.info(\"FORMHP-DETACH off")
    assert "map_all_zones(" in src[i:i + 1600] and src[i:].index("return None") > src[i:].index("map_all_zones(")


def test_a2_the_fallback_is_silent_when_the_seats_were_never_planned(caplog):
    with caplog.at_level(logging.INFO, logger="flliper.srt.formhp_seats"):
        assert FS.map_all_zones("no detach: x") == 0
    assert not [r for r in caplog.records if "FALLBACK" in r.getMessage()]


def test_a2_the_plan_plans_no_zones_without_a_requested_detach(monkeypatch):
    import flliper.srt.formhp_detach as D

    monkeypatch.setattr(D, "detach_requested", lambda: False)
    ok, why = FS.plan_allows(types.SimpleNamespace(cuda_graph_bs_decode=[1, 2, 3, 4, 5, 6], cuda_graph_bs=None), 6)
    assert not ok and "detach" in why
    monkeypatch.setattr(D, "detach_requested", lambda: True)
    assert FS.plan_allows(types.SimpleNamespace(cuda_graph_bs_decode=[1, 2, 3, 4, 5, 6], cuda_graph_bs=None), 6)[0]


def _ring_runtime():
    class Ring:
        def __init__(self):
            self.calls = []

        def set_live(self, seats):
            self.calls.append(("set_live", seats, FS.IN_RUN[0]))
            return seats

    rt, a, log, ex, boss = _rt()
    rt.ring = Ring()
    ex.hold = True
    return rt, a, log, ex, boss


def test_a3_inside_a_run_a_finished_map_opens_the_seat_but_the_ring_word_waits_for_the_next_call_outside():
    rt, a, log, ex, boss = _ring_runtime()
    rt.want(3)
    ex.release()
    FS.IN_RUN[0] = True
    try:
        rt.drain(in_run=True)
    finally:
        FS.IN_RUN[0] = False
    assert rt.granted == 4 and rt.ring.calls == [] and rt._ring_pending == 4  # the seat is open, no kernel was enqueued beside the RUN's resolves
    assert FS.pending()  # the pending ring word is an event for the next tick
    rt.drain()  # outside a RUN
    assert rt.ring.calls == [("set_live", 4, False)] and rt._ring_pending is None


def test_a3_inside_a_run_an_unmap_waits_for_the_round_tick_no_redistribute():
    rt, a, log, ex, boss = _ring_runtime()
    rt.want(3)
    ex.release()
    rt.tick(3)
    n_red = len(boss.redis)
    ex.hold = True
    rt.live = 0
    rt._shrink_to(0, "request_end")
    ex.release()
    rt.drain(in_run=True)
    assert len(boss.redis) == n_red and rt.mapped_pairs == 1 and bool(rt.mapper.mb)  # still in the mailbox: neither the free list nor the Hauptverteiler moved
    rt.tick(0)
    assert rt.mapped_pairs == 0 and len(boss.redis) == n_red + 1


def test_a3_mutant_draining_everything_in_a_run_sets_the_ring_word_beside_the_resolves():
    rt, a, log, ex, boss = _ring_runtime()
    rt.want(3)
    ex.release()
    FS.IN_RUN[0] = True
    try:
        rt.drain(in_run=False)  # the old M3 behaviour
    finally:
        FS.IN_RUN[0] = False
    assert rt.ring.calls == [("set_live", 4, True)]  # the kernel was enqueued while the RUN's question was being asked


def test_a3_admission_cap_passes_the_run_flag():
    import inspect

    src = inspect.getsource(FS.admission_cap)
    assert "in_run=bool(IN_RUN[0])" in src
    from flliper.srt.speculative import formhp_round_run_sched as R

    s2 = inspect.getsource(R._seat_free_at)
    assert "IN_RUN[0] = True" in s2 and "IN_RUN[0] = False" in s2


def test_a4_a_map_that_fails_after_a_pair_stays_mapped_returns_only_the_unmapped_part():
    drv, t = _born_zoned(slots=24, hot=7, floor=3, track=8, mapped=False)
    rt, a, log, ex, boss = _rt()
    S.zone_map("hot", 0, driver=drv)
    S.zone_map("track", 0, driver=drv)  # pair 0 stays mapped (the failing job mapped it before pair 1 failed)
    job = FS.Job("map", [0, 1], 6, cause="admission n=5")
    job.ok, job.exc = False, RuntimeError("cuMemCreate OOM")
    rt._map_done(job)
    assert boss.returns[-1][2] == {0: 220.0}  # one pair back (pair 1), not two
    # the retry books only what is unmapped
    boss.asks.clear()
    rt._blocked_n, rt._event_since_block = 0, True
    rt.want(5)
    assert boss.asks and boss.asks[-1].mib == {0: 220.0}


def test_a4_mutant_returning_the_whole_booking_double_counts_the_mapped_pair():
    drv, t = _born_zoned(slots=24, hot=7, floor=3, track=8, mapped=False)
    rt, a, log, ex, boss = _rt()
    S.zone_map("hot", 0, driver=drv)
    S.zone_map("track", 0, driver=drv)
    job = FS.Job("map", [0, 1], 6)
    job.ok, job.exc = False, RuntimeError("OOM")
    rt._map_done(job)
    with pytest.raises(AssertionError):
        assert boss.returns[-1][2] == {0: 440.0}, "the whole booking came back although pair 0 is still mapped"


# ------------------------------------------------------------------------------------------------ R1 / R2 / D5 / D6 (review a1a4)
def test_r1_a_failed_zone_pair_releases_NOTHING_and_stops_hard(monkeypatch):
    drv, a, sched = _engaged_world(monkeypatch, [1, 2, 3, 4])
    withheld = a.zone_withheld_slots()
    assert withheld > 0
    real = drv.create
    n = {"i": 0}

    def flaky(size, device, loc):
        n["i"] += 1
        if n["i"] == 3:
            raise S.StateCacheError("cuMemCreate OOM")
        return real(size, device, loc)

    drv.create = flaky
    with pytest.raises(FS.SeatsFallbackFailed):
        FS.map_all_zones("x", drv)
    assert a.zone_withheld_slots() == withheld and S._DECLARED  # the ids stay withheld: no draw can land on an unmapped page
    assert not {4, 5, 6, 7} & set(a.free_slots.tolist())


def test_r1_mutant_an_unconditional_undeclare_makes_unmapped_ids_drawable(monkeypatch):
    drv, a, sched = _engaged_world(monkeypatch, [1, 2, 3, 4])
    drv.create = lambda *x: (_ for _ in ()).throw(S.StateCacheError("OOM"))
    with pytest.raises(FS.SeatsFallbackFailed):
        FS.map_all_zones("x", drv)
    S.undeclare_zones()  # what the old code did before it looked at the failures
    assert {4, 5, 6, 7} <= set(a.free_slots.tolist()) and not any(S.zone_state()["zones"]["hot"]["mapped"])  # drawable ids, no pages: the Xid


def test_r1_a_failed_arena_chunk_keeps_the_ring_word_at_the_floor_and_stops_hard(monkeypatch):
    drv, a, sched, arenas, streams = _ring_world(monkeypatch)
    real = drv.create
    n = {"i": 0}
    S_zones = S.zone_state()

    def flaky(size, device, loc):
        n["i"] += 1
        if n["i"] > 8:  # the zone pairs map first (8 ranges + 8), the arena chunks fail
            raise S.StateCacheError("cuMemCreate OOM")
        return real(size, device, loc)

    drv.create = flaky
    arenas[0].drv = drv
    with pytest.raises(FS.SeatsFallbackFailed, match="ring arena"):
        FS.map_all_zones("x", drv)
    assert streams[0].live == 1000  # still the floor: nothing was released, the process stops
    assert S._DECLARED  # and the allocator ids stay withheld


def test_r1_try_engage_lets_the_hard_stop_through_on_every_exit(monkeypatch):
    drv, a, sched = _engaged_world(monkeypatch, [1, 2, 3, 4])
    monkeypatch.setattr(FS, "map_all_zones", lambda why, driver=None: (_ for _ in ()).throw(FS.SeatsFallbackFailed("x")))
    with pytest.raises(FS.SeatsFallbackFailed):  # the refused-ladder exit
        FS.try_engage(sched, driver=drv)
    drv2, a2, sched2 = _engaged_world(monkeypatch, [1, 2, 3, 4, 5, 6])
    monkeypatch.setattr(FS, "build_host", lambda *a_, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    with pytest.raises(FS.SeatsFallbackFailed):  # the engage-exception exit
        FS.try_engage(sched2, driver=drv2)


def test_r1_the_detach_branch_and_the_scheduler_tick_do_not_swallow_it():
    import inspect

    from flliper.srt import formhp_detach as D
    from flliper.srt import formhp_scheduler_hooks as SH

    d = inspect.getsource(D.detach_after_scheduler_init)
    i = d.index("map_all_zones(")
    assert "SeatsFallbackFailed" in d[i:i + 900] and "raise" in d[i:i + 900]
    t = inspect.getsource(SH.round_tick)
    j = t.index("_fseats.scheduler_tick(self)")
    assert "SeatsFallbackFailed" in t[j:j + 700] and "raise" in t[j:j + 700]


def test_r2_a_map_job_that_does_not_end_is_a_failure_not_a_go_ahead(monkeypatch):
    rt, a, log, ex, boss = _rt()
    ex.hold = True
    rt.want(3)
    assert rt.inflight is not None
    monkeypatch.setattr(rt.inflight.done_ev, "wait", lambda t=None: False)
    with pytest.raises(FS.SeatsFallbackFailed, match="did not end"):
        FS.map_all_zones("engage failed")


def test_d6_the_capture_window_resets_every_ring_stream_after_the_capture(monkeypatch):
    drv, t = _born_zoned(mapped=False)
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    monkeypatch.setenv("FLLIPER_PDFLIP_GROUP", "D")
    seen = []

    class St:
        def reset(self, force=False):
            seen.append(force)

    FS._RING.update(streams=[St(), St()], arenas=[])
    with FS.capture_window(driver=drv, zero=lambda p, n: None):
        assert seen == []
    assert seen == [True, True]


def test_d5_the_fence_covers_the_hicache_write_load_and_spill_streams(monkeypatch):
    rec = []

    class Ev:
        def record(self, stream=None):
            rec.append(stream)

        def synchronize(self):
            pass

    monkeypatch.setattr(FS, "_cuda", lambda: types.SimpleNamespace(Event=Ev))
    cc = types.SimpleNamespace(write_stream="hw", load_stream="hl")
    sched = types.SimpleNamespace(forward_stream="fwd", spill_stream="spill", tree_cache=types.SimpleNamespace(cache_controller=cc))
    f = FS._stream_fence(sched)
    assert rec == [None, "fwd", "spill", "hw", "hl"] and len(f.events) == 5
    rec.clear()
    FS._stream_fence(types.SimpleNamespace(forward_stream="fwd", spill_stream="fwd"))
    assert rec == [None, "fwd"]  # one event per distinct stream
