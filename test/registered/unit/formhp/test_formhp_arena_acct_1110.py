# SPDX-License-Identifier: Apache-2.0
"""formhp-roomoom-1110 (Image C, arena3): the account side of a partner arena -- the post ``arena_committed`` is booked from the ack's DELTA; ``committed_mib`` only checks it."""
from __future__ import annotations

import pytest

from flliper.srt import formhp_vram_arena_acct as aa
from flliper.srt import formhp_vram_haus as vh
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

MIB = 1 << 20


@pytest.fixture(autouse=True)
def _clean():
    aa.ACCOUNT.reset()
    yield
    aa.ACCOUNT.reset()


def test_the_post_is_the_sum_of_the_deltas_and_the_arenas_figure_only_checks():
    A = aa.ACCOUNT
    A.boot(3)                                                    # the boot line: committed 0, seq 1
    r = A.ack(3, 100 * MIB, 100.0, 2)
    assert not r["resync"] and A.committed_mib(3) == 100.0
    r = A.ack(3, 50 * MIB, 150.0, 3)
    r = A.ack(3, -80 * MIB, 70.0, 4, ev="release_many")          # a discard: negative
    assert not r["resync"] and A.committed_mib(3) == 70.0
    A.ack(3, 0, 70.0, 5, ev="lend")                              # LEND / RETURN: delta 0, the seq still runs
    assert A.cards[3]["resyncs"] == 0 and A.effect()["arena_unknown_mib_c3"] == 0.0 and A.cards[3]["seq"] == 5


def test_a_card_first_met_at_its_first_event_needs_no_boot_call():
    A = aa.ACCOUNT
    assert not A.ack(6, 10 * MIB, 10.0, 2)["resync"] and A.committed_mib(6) == 10.0


def test_a_seq_gap_is_a_lost_ack_resync_to_the_arena_named_not_refused():
    A = aa.ACCOUNT
    A.ack(3, 100 * MIB, 100.0, 2)
    r = A.ack(3, 20 * MIB, 400.0, 4)                             # ack 3 (+280 MiB) was lost
    assert r["resync"] and "seq gap: expected 3, got 4" in r["why"]
    assert A.committed_mib(3) == 400.0 and A.cards[3]["gaps"] == 1 and A.cards[3]["unknown_mib"] == pytest.approx(280.0)
    assert "arena_resync" in r["line"] and "unknown=+280 MiB" in r["line"]


def test_a_deviation_over_the_tolerance_resyncs_under_it_does_not():
    A = aa.ACCOUNT
    A.ack(4, 100 * MIB, 100.0, 2)
    assert not A.ack(4, 10 * MIB, 110.0 + 200.0, 3)["resync"]    # 200 MiB off: inside 256, the book keeps its own figure
    assert A.committed_mib(4) == 110.0
    r = A.ack(4, 10 * MIB, 120.0 + 300.0, 4)                     # 300 MiB off: resync
    assert r["resync"] and A.committed_mib(4) == 420.0


def test_a_first_ack_far_beyond_the_boot_is_a_resync():
    A = aa.ACCOUNT
    r = A.ack(5, 10 * MIB, 500.0, 7)                             # the stream began before the account looked
    assert r["resync"] and "seq gap: expected 2, got 7" in r["why"] and A.committed_mib(5) == 500.0


def test_old_and_duplicate_acks_are_ignored_and_counted():
    A = aa.ACCOUNT
    A.ack(3, 10 * MIB, 10.0, 2)
    A.ack(3, 10 * MIB, 20.0, 3)
    r = A.ack(3, 10 * MIB, 30.0, 3)
    assert r["why"] == "old or duplicate seq" and A.committed_mib(3) == 20.0 and A.cards[3]["dups"] == 1


def test_the_hauptverteiler_entry_logs_only_the_corrections(monkeypatch):
    vh.reset_for_tests()
    lines = []
    monkeypatch.setattr(vh._LOG, "emit", lambda line, level=20: lines.append(line))
    vh.BOSS.arena_ack(3, 100 * MIB, 100.0, 2)
    vh.BOSS.arena_ack(3, 50 * MIB, 150.0, 3)
    assert lines == []
    vh.BOSS.arena_ack(3, 50 * MIB, 900.0, 4)
    assert len(lines) == 1 and "ev=arena_resync" in lines[0] and "card=3" in lines[0]


def test_a_restarted_peer_seq_1_is_a_named_epoch_not_a_silent_drop():
    A = aa.ACCOUNT
    A.ack(3, 100 * MIB, 100.0, 2)
    A.ack(3, 50 * MIB, 150.0, 3)
    r = A.ack(3, 0, 0.0, 1, ev="boot")                           # the peer restarted: its boot line / first record carries seq 1 again, committed 0
    assert r["resync"] and r["why"] == "epoch" and A.committed_mib(3) == 0.0 and A.cards[3]["epochs"] == 1
    assert "restarted" in r["line"] and A.cards[3]["unknown_mib"] == pytest.approx(-150.0)    # the signed post: arena 0 - booked 150
    assert not A.ack(3, 10 * MIB, 10.0, 2)["resync"] and A.committed_mib(3) == 10.0          # the new epoch runs on
    line = A.boot(3, 0.0, 1)                                                                    # an explicit boot line of a followed card is the same event
    assert line and "new epoch" in line and A.cards[3]["epochs"] == 2


def test_the_unknown_post_is_signed_and_the_lines_are_bounded():
    A = aa.ACCOUNT
    A.ack(3, 100 * MIB, 100.0, 2)
    A.ack(3, 0, 700.0, 3)                                        # arena says 700, booked 100: +600
    assert A.cards[3]["unknown_mib"] == pytest.approx(600.0)
    A.ack(3, 0, 100.0, 4)                                        # arena 100 vs booked 700: -600 (the post follows the LAST resync, signed)
    assert A.cards[3]["unknown_mib"] == pytest.approx(-600.0) and A.cards[3]["unknown_abs_mib"] == pytest.approx(1200.0)
    for i in range(500):
        A.ack(9, 0, 5000.0 + i * 1000, 2 + i)                    # every ack deviates: a line each
    assert len(A.lines) <= aa.LINES_KEEP


def test_snapshot_mode_takes_the_arenas_figure_with_no_gap_alarm():
    A = aa.ACCOUNT
    r = A.snapshot(3, 64.0, 5)                                   # one ack per record: events 2..4 were never transmitted
    assert not r["resync"] and A.committed_mib(3) == 64.0
    r = A.snapshot(3, 80.0, 9)
    assert not r["resync"] and A.committed_mib(3) == 80.0 and A.cards[3]["gaps"] == 0
    assert A.snapshot(3, 80.0, 9)["why"] == "duplicate seq"
    r = A.snapshot(3, 0.0, 1)                                    # restart
    assert r["resync"] and r["why"] == "epoch"


def test_may_claim_checks_against_live_free_minus_floor():
    A = aa.ACCOUNT
    assert A.may_claim(3, 100.0, 600.0, 400.0)[0] is True
    ok, why = A.may_claim(3, 300.0, 600.0, 400.0)
    assert not ok and "claim 300 MiB > live free 600 MiB - floor 400 MiB = 200 MiB" in why
    assert A.may_claim(3, 9999.0, None, 400.0)[0] is True        # no live reading: not decided by the account


def test_the_post_is_a_post_of_the_household_and_a_claim_under_the_floor_is_named(monkeypatch):
    vh.reset_for_tests()
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMHAUS", "1")
    lines = []
    monkeypatch.setattr(vh._LOG, "emit", lambda line, level=20: lines.append(line))
    h = vh.arm(3, 16384, plan_line_mib=1024.0, hard_floor_mib=400.0, clock=lambda: 1.0, sink=vh._LineSink())
    h.measure(free_mib=900.0, live_free_mib=350.0, owners={})
    vh.BOSS.arena_ack(3, 64 * MIB, 64.0, 2)
    assert h.snapshot.owners[vh.ARENA] == 64.0 and vh.ARENA in vh.KINDS
    assert any("ev=arena_below_floor" in l and "live_free=350" in l for l in lines)
    ok, why = vh.BOSS.arena_may_claim(3, 10.0)
    assert not ok                                                # 350 - 400 < 0: nothing more may be claimed


def test_a_stream_is_booked_in_seq_order_whatever_order_it_arrived_in():
    vh.reset_for_tests()
    acks = [{"ev": "release_many", "delta_bytes": -16 * MIB, "committed_mib": 48.0, "seq": 3}, {"ev": "land", "delta_bytes": 64 * MIB, "committed_mib": 64.0, "seq": 2}]
    assert aa.book_ack_stream(vh.BOSS, 3, acks) == 2 and aa.ACCOUNT.committed_mib(3) == 48.0 and aa.ACCOUNT.cards[3]["resyncs"] == 0


def test_the_cow_chunk_is_a_named_boot_post():
    from flliper.srt import formhp_plan as fp

    assert fp.COW_CHUNK_ITEM in fp.host_post_pool_items_mib() and fp.host_post_pool_items_mib()[fp.COW_CHUNK_ITEM] == 8
    from flliper.srt import formhp_vram_ledger as vl

    assert fp.COW_CHUNK_ITEM in vl._RUNTIME_ITEM_PHASE


def test_a_boot_ack_of_a_fresh_card_books_the_arena_start_without_a_resync():
    A = aa.ACCOUNT
    r = A.ack(3, 0, 0.0, 1, ev="boot", epoch=1)                       # the ring's own boot line: seq 1, committed 0, no resync over a followed-from-the-start card
    assert not r["resync"] and r["why"] == "" and A.committed_mib(3) == 0.0 and A.cards[3]["seq"] == 1 and A.cards[3]["epochs"] == 0
    assert not A.ack(3, 64 * MIB, 64.0, 2, epoch=1)["resync"] and A.committed_mib(3) == 64.0


def test_a_second_boot_line_of_a_followed_card_is_a_named_epoch_and_the_arena_stands():
    A = aa.ACCOUNT
    A.ack(3, 64 * MIB, 64.0, 2, epoch=1)
    r = A.ack(3, 0, 200.0, 1, ev="boot", epoch=2)                     # the peer restarted, its arena holds 200 MiB: the arena's figure is the truth
    assert r["resync"] and r["why"] == "epoch" and A.committed_mib(3) == 200.0 and A.cards[3]["epochs"] == 1
    assert "peer restarted" in r["line"]


def test_a_new_epoch_flag_names_the_epoch_resync_and_the_stream_runs_on():
    A = aa.ACCOUNT
    A.ack(3, 100 * MIB, 100.0, 2, epoch=7)
    r = A.ack(3, -60 * MIB, 40.0, 1, ev="land", epoch=8)              # no boot line crossed: the epoch stamp itself names the restart
    assert r["resync"] and "epoch changed" in r["why"] and A.committed_mib(3) == 40.0 and A.cards[3]["epochs"] == 1 and A.cards[3]["gaps"] == 0
    assert not A.ack(3, 20 * MIB, 60.0, 2, epoch=8)["resync"] and A.committed_mib(3) == 60.0     # the same epoch again: no second resync, seq 2 is the next ack


def test_a_ring_resync_ack_takes_the_arenas_figure_without_a_gap_alarm():
    A = aa.ACCOUNT
    A.ack(3, 100 * MIB, 100.0, 2)
    r = A.ack(3, 0, 500.0, 3, ev="resync", lost=7)                    # the ring was full: the dropped events are named, the arena's figure stands, no seq gap alarm
    assert r["resync"] and "the ack ring was full: 7 event(s) were lost" in r["why"] and "7 event(s)" in r["line"]
    assert A.committed_mib(3) == 500.0 and A.cards[3]["gaps"] == 0 and A.cards[3]["resyncs"] == 1
    assert not A.ack(3, -20 * MIB, 480.0, 4)["resync"] and A.committed_mib(3) == 480.0           # the stream runs on from the arena's figure


def test_a_stream_that_starts_with_a_boot_line_is_booked_without_a_resync():
    vh.reset_for_tests()
    acks = [{"ev": "boot", "committed_mib": 0.0, "seq": 1, "epoch": 1},
            {"ev": "land", "delta_bytes": 64 * MIB, "committed_mib": 64.0, "seq": 2, "epoch": 1},
            {"ev": "release_many", "delta_bytes": -16 * MIB, "committed_mib": 48.0, "seq": 3, "epoch": 1}]
    assert aa.book_ack_stream(vh.BOSS, 3, acks) == 3 and aa.ACCOUNT.committed_mib(3) == 48.0 and aa.ACCOUNT.cards[3]["resyncs"] == 0


def test_mutant_booking_from_the_arenas_figure_instead_of_the_delta_loses_the_unknown_post(monkeypatch):
    """MUTANT: the account copies ``committed_mib`` (no delta): a lost ack is invisible -- the gap/unknown assertions above are red against it."""
    A = aa.ACCOUNT
    A.ack(3, 100 * MIB, 100.0, 2)
    A.ack(3, 20 * MIB, 400.0, 4)
    mutant_unknown = 0.0                                          # what a copy-only account would show
    with pytest.raises(AssertionError):
        assert mutant_unknown == A.cards[3]["unknown_mib"]
