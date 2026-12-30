# SPDX-License-Identifier: Apache-2.0
"""formhp-roomoom-1110 (S3): the HOST side of a partner arena's ack RING -- the reader of ``formhp_arena_ackring`` is drained at the control step (``host_result``) and at the
planning event (``_peer_refresh`` / ``_v100_refresh``), and its acks land in the Hauptverteiler's account. Ring, account and household are exercised on real mmap'ed files."""
from __future__ import annotations

import logging

import pytest

from flliper.srt import formhp_arena_ackring as ar
from flliper.srt import formhp_peer_rows as pr
from flliper.srt import formhp_peer_vram as pv
from flliper.srt import formhp_vram_arena_acct as aa
from flliper.srt import formhp_vram_haus as vh
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=4, suite="base-a-test-cpu")

MIB = 1 << 20


@pytest.fixture(autouse=True)
def _clean():
    vh.reset_for_tests()          # clears the accounts AND the ring readers (``aa.reset_rings()``)
    yield
    vh.reset_for_tests()


def _land(seq, mib, committed):
    return {"ev": "land", "seq": seq, "layer": 1, "slots": 1, "delta_bytes": int(mib * MIB), "committed_bytes": int(committed * MIB)}


def test_the_ring_of_a_card_is_booked_once_and_the_next_drain_is_empty(tmp_path):
    p = ar.ring_path(str(tmp_path), 3)
    w = ar.AckRingWriter(p, epoch=11, capacity=16, boot_ack={"ev": "boot", "committed_bytes": 0})
    aa.register_ring(3, p)
    w.push(_land(2, 64, 64))
    w.push({"ev": "release_many", "seq": 3, "layer": 1, "slots": 4, "delta_bytes": -(16 * MIB), "committed_bytes": 48 * MIB})
    assert aa.drain_arena_acks(vh.BOSS, 3) == 3                                   # boot + land + release_many, in seq order
    assert aa.ACCOUNT.committed_mib(3) == 48.0 and aa.ACCOUNT.cards[3]["resyncs"] == 0
    assert aa.drain_arena_acks(vh.BOSS, 3) == 0                                    # nothing to read: the cheap pending() look, no second booking


def test_a_restart_of_the_writer_is_one_named_epoch_resync_to_the_boot_stand(tmp_path):
    p = ar.ring_path(str(tmp_path), 3)
    w = ar.AckRingWriter(p, epoch=11, capacity=16, boot_ack={"ev": "boot", "committed_bytes": 0})
    aa.register_ring(3, p)
    w.push(_land(2, 64, 64))
    assert aa.drain_arena_acks(vh.BOSS, 3) == 2 and aa.ACCOUNT.committed_mib(3) == 64.0
    ar.AckRingWriter(p, epoch=12, capacity=16, boot_ack={"ev": "boot", "committed_bytes": 0})   # the same file, a new epoch, head = tail = 0
    assert aa.drain_arena_acks(vh.BOSS, 3) == 1
    assert aa.ACCOUNT.committed_mib(3) == 0.0 and aa.ACCOUNT.cards[3]["epochs"] == 1            # named restart, the arena's stand (0) is the truth
    assert aa.ACCOUNT.cards[3]["resyncs"] == 1 and aa.ACCOUNT.lines


def test_a_full_ring_continues_with_a_named_resync_the_account_takes(tmp_path):
    p = ar.ring_path(str(tmp_path), 3)
    w = ar.AckRingWriter(p, epoch=31, capacity=4, boot_ack={"ev": "boot", "committed_bytes": 0})
    aa.register_ring(3, p)
    assert w.push(_land(2, 100, 100)) and w.push(_land(3, 40, 140)) and w.push(_land(4, 20, 160))          # boot + 3 entries fill the ring of 4
    assert not w.push(_land(5, 20, 180))                                                    # full: the event is COUNTED lost, never overwritten
    assert aa.drain_arena_acks(vh.BOSS, 3) == 4 and aa.ACCOUNT.committed_mib(3) == 160.0    # the four entries the ring kept
    assert w.push(_land(6, 40, 200))                                                        # room again: THIS entry carries the resync of the lost one
    assert aa.drain_arena_acks(vh.BOSS, 3) == 1 and aa.ACCOUNT.committed_mib(3) == 200.0    # the arena's stand, named -- no gap alarm over the dropped event
    assert aa.ACCOUNT.cards[3]["resyncs"] >= 1 and aa.ACCOUNT.cards[3]["gaps"] == 0


def test_host_result_reads_the_ring_and_names_no_missing_transport(tmp_path, caplog):
    p = ar.ring_path(str(tmp_path), 3)
    w = ar.AckRingWriter(p, epoch=41, capacity=16, boot_ack={"ev": "boot", "committed_bytes": 0})
    aa.register_ring(3, p)
    w.push(_land(2, 32, 32))

    class Ctl:                                  # a control WITHOUT any ack transport: the ring is the transport of this card
        def verify(self, block=False):
            return True

        def take_nacks(self, job):
            return []

    with caplog.at_level(logging.INFO, logger=pr.logger.name):
        assert pr.host_result(Ctl(), 1, 4, pr.OP_LEND, card=3) is True
    assert aa.ACCOUNT.committed_mib(3) == 32.0                                                  # booked from the ring at this control step
    assert not any("offers neither" in r.getMessage() for r in caplog.records)


def test_the_planning_event_of_a_peer_card_drains_its_ring(monkeypatch, tmp_path):
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMHAUS", "1")
    monkeypatch.setattr(pv, "view", lambda c: {"free": 1125.0, "ret": 0.0, "pub_t": 0.0, "rounds": 10.0})
    monkeypatch.setattr(pv, "nvml_free_mib", lambda c: 900.0)
    vh.arm(1, 20480, plan_line_mib=1024.0, hard_floor_mib=400.0, clock=lambda: 1.0, sink=vh._LineSink())
    p = ar.ring_path(str(tmp_path), 1)
    w = ar.AckRingWriter(p, epoch=51, capacity=16, boot_ack={"ev": "boot", "committed_bytes": 0})
    aa.register_ring(1, p)
    w.push(_land(2, 24, 24))
    assert vh._peer_refresh(1) is not None                              # the planning event is the read point of this card's ring
    assert aa.ACCOUNT.committed_mib(1) == 24.0 and aa.ACCOUNT.cards[1]["resyncs"] == 0
