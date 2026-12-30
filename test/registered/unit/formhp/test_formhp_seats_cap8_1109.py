# SPDX-License-Identifier: Apache-2.0
"""formhp-seats-1109 stage 3 (design sitze-dynamisch-1109.md 3.3 rule 3 and 3.4, stage 3): upper bound 8 seats (<= 64 rows, no kernel cap), seats 7 and 8 booked
only when the measured gain (DSTEP eff per bs) exceeds the measured price (S4 out + back + cold), else the request WAITS and is asked again per EVENT; the graph
buckets 1..8 are gapless so a batch never pads into unmapped seats. Stages 4 / 5 (more than 64 rows, V100 caps, 16 / 32) are NOT built and not tested here."""

from __future__ import annotations

import types

import pytest

from flliper.srt import formhp_rows as FR
from flliper.srt import formhp_seats as FS
from flliper.srt import formhp_vram_haus as H
from test_formhp_seats_dyn_1109 import FakeOps, Fence, SyncExecutor, _alloc, _clean, _zp  # noqa: F401  (the fixture)


def test_cap_8_is_three_pairs_ids_up_to_9_and_the_design_numbers():
    zp = _zp(cap=8)
    assert (zp.pairs, zp.a_floor, zp.a_cap, zp.track_ids) == (3, 3, 9, 24)
    assert [zp.seats_for_pairs(m) for m in range(4)] == [2, 4, 6, 8]
    assert [zp.pairs_for(n) for n in (6, 7, 8)] == [2, 3, 3]
    assert zp.hot_pair_ids(2) == (8, 9)


def _sa(seats, tpb=8):
    return types.SimpleNamespace(max_running_requests=seats, speculative_algorithm="DFLASH", speculative_num_draft_tokens=tpb, cuda_graph_bs_decode=None)


def test_8_seats_fit_the_64_rows_of_the_door_and_the_v100_so_no_graph_runs_eager():
    sa = _sa(8)
    rows = FR.decode_rows(sa)
    assert rows == 64 == FR.V100_LEGACY_MAX_ROWS  # 8 seats x 8 rows: exactly what the V100 experts carry
    assert FR.decode_buckets(sa, rows) == (8, 16, 24, 32, 40, 48, 56, 64)  # the peers' graph buckets 1..8 seats (incl. 56 and 64 rows)
    assert "eager" not in FR.rows_line(sa, rows, FR.decode_buckets(sa, rows))
    # 9 seats = 72 rows: under the adapter's 256 now (stage 4), no eager window; the V100 seat reports its own cap (formhp-v100bs32-1109), the line says nothing of it
    assert "eager" not in FR.rows_line(_sa(9), FR.decode_rows(_sa(9)), FR.decode_buckets(_sa(9))) and "V100" not in FR.rows_line(_sa(9), 72, FR.decode_buckets(_sa(9)))
    assert "eager" in FR.rows_line(_sa(33), FR.decode_rows(_sa(33)), FR.decode_buckets(_sa(33)))  # 33 seats = 264 rows: over the adapter's 256


def test_the_graph_buckets_are_gapless_up_to_the_cap_or_the_feature_names_it_and_stays_off():
    assert FS.buckets_ok(list(range(1, 9)), 8) == (True, "gapless buckets 1..8")
    ok, why = FS.buckets_ok([1, 2, 4, 8], 8, mask_ok=False)
    assert not ok and "[3, 5, 6, 7]" in why and "nothing masks them" in why
    assert FS.buckets_ok([1, 2, 4, 8], 8, mask_ok=True)[0]  # with the padded-row mask (stage 4) a ladder is fine
    assert FS.padded_bucket(3, [1, 2, 4, 8]) == 4 and FS.padded_bucket(9, [1, 2, 4, 8]) is None


def test_padded_rows_of_a_larger_bucket_need_no_seat_pages_only_real_requests_are_guarded():
    rt = _runtime(FS_cap=6, boss=_RealBoss(free=2000.0))
    rt.mapped_pairs = rt._cap_pairs = 1  # 4 seats mapped
    rt.alloc.set_zone_limit(5, 7, "hot")
    FS.install_buckets([1, 2, 3, 5, 6])  # bs 4 replays bucket 5: its padded row is the pad row / PAD_SLOT_ID, no seat page
    FS.guard(None, types.SimpleNamespace(reqs=[1, 2, 3, 4]))
    with pytest.raises(FS.SeatOverrun, match="W-SEAT"):
        FS.guard(None, types.SimpleNamespace(reqs=[1, 2, 3, 4, 5]))  # a real 5th request has no mapped seat


class _RealBoss:
    """The real Hauptverteiler with a card-0 account whose free VRAM sits just over the plan line (so a seat's bytes displace expert victims)."""

    def __init__(self, free):
        H.reset_for_tests()
        h = H.arm(0, 32607.0)
        h.measure(free_mib=free, src={"frei": "test"})
        with h._lock:
            h._publish(move_mib=2.6)
        self.boss, self.h = H.BOSS, h


def _runtime(FS_cap=8, boss=None):
    zp = _zp(cap=FS_cap)
    log = []
    a = _alloc(size=max(60, zp.a_cap + zp.track_ids + 4), hot=zp.a_cap)   # formhp-mambaneg-1110: the pool holds every id of the zones (a cap above the pool is impossible; zone_pend names it)
    ex = SyncExecutor()
    ops = FakeOps(log)
    ops.alloc, ops.zp = a, zp
    mapper = FS.SeatMapper(ops, lambda: ex, notify=lambda k: None)
    real = boss.boss if boss is not None else H.BOSS
    rt = FS.SeatRuntime(zp, a, mapper, per_pair_mib={0: 432.0}, boss=real, fence=lambda: Fence(log))
    real.seat_event_cb = rt.event
    FS.install(rt)
    rt.engage(0)
    rt.tick(0)
    rt.log = log
    return rt


def _grow(rt, n):
    rt.want(n)
    rt.tick(n)


def test_seats_up_to_the_base_are_booked_by_protection_seats_above_wait_for_gain_over_price_per_event(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SEAT_EXPLORE_UNMEASURED", "0")   # formhp-z4seat-1115: this test pins the old wait-for-the-measurement event path (the exploration is its own test)
    rb = _RealBoss(free=1100.0)  # 76 MiB over the plan line: every pair displaces victims
    boss = rb.boss
    sink = H._LOG
    sink.keep_lines = 200
    sink.lines.clear()
    rt = _runtime(8, rb)
    _grow(rt, 6)
    assert rt.granted == 6 and boss.counters["seat_book_ok"] == 1  # pairs 1 and 2 in ONE booking: Bestandsschutz (seats <= 6)
    asks_before = boss.counters["seat_book"]
    assert rt.want(7) == 6 and rt.stats["waits"] == 1 and rt.inflight is None  # seat 7: gain/price not measured -> the request WAITS
    for _ in range(100):  # and asks nothing again while no event happened: never a clock, never a poll
        assert rt.want(7) == 6
    assert boss.counters["seat_book"] == asks_before + 1
    text = "\n".join(sink.lines)
    assert "regel=warten" in text and "entscheidung=wartet" in text and "nicht belegt" in text  # named, never a silent stop
    # the measurement arrives (T(6), T(7) from 4 DSTEP windows each, the victims' price from relocation jobs, a lifetime): THE EVENT wakes the ask
    for _ in range(4):
        boss.note_seat_window(48, 44.5)
    boss.note_seat_life(60.0)
    boss._dest_jobs[-1] = [(100, 200.0), (200, 400.0), (300, 600.0)]
    for _ in range(4):
        boss.note_seat_window(56, 47.0)  # the 4th window of bs 7 fires seat_event_cb
    assert rt.want(7) == 6 and rt.inflight is not None and boss.counters.get("seat_book_ok") == 2
    rt.tick(7)
    assert rt.granted == 8 and rt.mapped_pairs == 3 and "regel=gewinn" in "\n".join(sink.lines)


def test_a_price_above_the_gain_keeps_the_request_waiting_and_the_wait_is_counted(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SEAT_EXPLORE_UNMEASURED", "0")   # the old rule; ON (the default) the price holds nobody back (qwen-sitzraum-1223)
    rb = _RealBoss(free=1100.0)
    boss = rb.boss
    rt = _runtime(8, rb)
    _grow(rt, 6)
    for _ in range(4):
        boss.note_seat_window(48, 44.5)
    for _ in range(3):
        boss.note_seat_window(56, 90.0)  # T(7) far worse: 7 / 90 < 6 / 44.5
    boss.note_seat_life(60.0)
    boss._dest_jobs[-1] = [(100, 200.0), (200, 400.0), (300, 600.0)]
    boss.note_seat_window(56, 90.0)  # the measurement completes -> the event
    assert rt.want(7) == 6 and rt.inflight is None and rt.stats["waits"] == 1 and boss.counters.get("seat_wait") == 1
    assert rt.effect()["waits"] == 1.0


def test_bestandsschutz_up_to_the_base_never_waits_even_with_every_byte_a_victim():
    rb = _RealBoss(free=1100.0)
    rt = _runtime(8, rb)
    _grow(rt, 4)
    _grow(rt, 6)
    assert rt.granted == 6 and rt.stats["waits"] == 0


def test_the_seat_churn_the_freed_mib_and_the_host_ram_are_in_the_effect_numbers():
    rb = _RealBoss(free=1100.0)
    rt = _runtime(8, rb)
    e0 = rt.effect()
    assert e0["freed_mib"] == 3 * 432.0 and e0["granted"] == 2.0 and e0["seat_churn_ms"] >= 0.0
    _grow(rt, 6)
    rt.note_request_end()
    rt.tick(1)
    rt.tick(1)
    e = rt.effect()
    assert e["freed_mib"] > e0["freed_mib"] and e["returns"] >= 2 and "map_ms_p99" in e and "unmap_ms_p99" in e and e["mean_live"] >= 0.0


# ---- formhp-z4seat-1115 (review of 5992667dc8, A4): the switch is ON (default) -- seats 7/8 are explored and mapped, a refusal names what fits and steps down ----
def test_with_the_switch_on_seat_7_is_explored_and_mapped_without_a_measurement():
    rb = _RealBoss(free=1100.0)
    boss = rb.boss
    rt = _runtime(8, rb)
    _grow(rt, 6)
    assert rt.granted == 6
    assert rt.want(7) == 6 and rt.inflight is not None, "seat 7: unmeasured gain/price -> explored, the map is in flight (not a wait for a measurement)"
    assert boss.counters.get("seat_explore_unmeasured") == 1 and rt.stats["waits"] == 0
    rt.tick(7)
    assert rt.granted == 8 and rt.mapped_pairs == 3


def test_a_refused_big_ask_names_what_fits_and_the_runtime_steps_down_to_fewer_pairs_and_books():
    rb = _RealBoss(free=1100.0)       # 700 MiB over the near-OOM floor: three pairs (1296 MiB) do not fit, one pair (432 MiB) does
    boss = rb.boss
    rt = _runtime(8, rb)
    assert rt.granted == 2
    rt.want(7)                        # 3 pairs wanted at once from 2 granted seats, live 0 (the Z4W2 picture)
    assert rt.granted >= 4 or rt.inflight is not None, "the refusal's fit_mib must let the ladder step down and book, not leave the request at 2 granted"
    assert boss.counters.get("seat_book", 0) >= 2, "a second ask with fewer pairs followed the refusal"
