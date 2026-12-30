# SPDX-License-Identifier: Apache-2.0
"""formhp-roomoom-1110 (Image C, arena3): the WIRE from a peer arena's ack (C's format, desk/formhp-arena3-1110 a1dc5f5833) to the Hauptverteiler's account, on a fake ack."""
from __future__ import annotations

import pytest

from flliper.srt import formhp_peer_rows as pr
from flliper.srt import formhp_vram_arena_acct as aa
from flliper.srt import formhp_vram_haus as vh
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

MIB = 1 << 20


@pytest.fixture(autouse=True)
def _clean():
    vh.reset_for_tests()
    yield
    vh.reset_for_tests()


def _ack(ev, delta, committed, seq, layer=0, slots=1, **kw):
    return {"ev": ev, "layer": layer, "slots": slots, "delta_bytes": delta, "committed_bytes": int(committed * MIB), "committed_mib": committed, "experts_mib": committed, "seq": seq, **kw}


def test_book_ack_dict_maps_C_s_format_to_the_account(monkeypatch):
    vh.reset_for_tests()
    assert aa.book_ack_dict(vh.BOSS, 3, _ack("land", 64 * MIB, 64.0, 2))["booked_mib"] == 64.0
    assert aa.book_ack_dict(vh.BOSS, 3, _ack("release_many", -16 * MIB, 48.0, 3, slots=4))["booked_mib"] == 48.0
    assert aa.book_ack_dict(vh.BOSS, 3, _ack("lend_nack", 0, 48.0, 4, nack="BUSY"))["resync"] is False       # a NACK takes a seq, delta 0
    assert aa.ACCOUNT.cards[3]["seq"] == 4 and aa.ACCOUNT.committed_mib(3) == 48.0


def test_a_malformed_ack_is_skipped_not_raised():
    vh.reset_for_tests()
    assert aa.book_ack_dict(vh.BOSS, 3, {"ev": "land"}) is None        # no delta_bytes / seq
    assert aa.book_ack_dict(vh.BOSS, 3, None) is None


class _Ctl:
    def __init__(self, acks):
        self.acks = acks

    def verify(self, block=False):
        return True

    def take_nacks(self, job):
        return []

    def take_arena_ack(self, job):
        return self.acks.pop(int(job), None)


def test_host_result_books_the_records_one_ack_as_a_snapshot_no_gap_alarm():
    """Today's transport: ONE ROWS ack per job while the arena counts every event -- the seq jumps; that is no lost ack (review 7dfdf95a9f)."""
    vh.reset_for_tests()
    ctl = _Ctl({7: _ack("lend", 0, 0.0, 2), 8: _ack("land", 32 * MIB, 32.0, 9)})
    assert pr.host_result(ctl, 7, 4, pr.OP_LEND, card=3) is True
    assert pr.host_result(ctl, 8, 4, pr.OP_LEND, card=3) is True
    assert aa.ACCOUNT.committed_mib(3) == 32.0 and aa.ACCOUNT.cards[3]["seq"] == 9 and aa.ACCOUNT.cards[3]["gaps"] == 0 and aa.ACCOUNT.cards[3]["resyncs"] == 0


class _StreamCtl(_Ctl):
    take_arena_ack = None

    def take_arena_acks(self, job):
        return self.acks.pop(int(job), None)


def test_host_result_books_a_stream_in_seq_order():
    vh.reset_for_tests()
    ctl = _StreamCtl({1: [_ack("release_many", -16 * MIB, 48.0, 3), _ack("land", 64 * MIB, 64.0, 2)]})
    assert pr.host_result(ctl, 1, 4, pr.OP_LEND, card=3) is True
    assert aa.ACCOUNT.committed_mib(3) == 48.0 and aa.ACCOUNT.cards[3]["resyncs"] == 0 and aa.ACCOUNT.cards[3]["seq"] == 3


def test_a_control_without_any_arena_transport_is_named_once(caplog):
    import logging

    aa._WARNED.clear()

    class Plain:
        def verify(self, block=False):
            return True

        def take_nacks(self, job):
            return []

    with caplog.at_level(logging.INFO, logger=pr.logger.name):
        pr.host_result(Plain(), 1, 4, pr.OP_LEND, card=3)
        pr.host_result(Plain(), 2, 4, pr.OP_LEND, card=3)
    assert len([r for r in caplog.records if "offers neither take_arena_acks" in r.getMessage()]) == 1


def test_a_control_without_arena_acks_is_the_old_host_result():
    class Plain(_Ctl):
        take_arena_ack = None
    assert pr.host_result(Plain({}), 1, 4, pr.OP_LEND, card=3) is True


def test_mutant_wire_not_connected_books_nothing(monkeypatch):
    vh.reset_for_tests()
    monkeypatch.setattr(aa, "book_ack_dict", lambda *a, **k: None)
    pr.host_result(_Ctl({7: _ack("land", 32 * MIB, 32.0, 2)}), 7, 4, pr.OP_LEND, card=3)
    with pytest.raises(AssertionError):
        assert aa.ACCOUNT.committed_mib(3) == 32.0
