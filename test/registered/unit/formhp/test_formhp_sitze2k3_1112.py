"""formhp-bs32-hf7d5-1112 (review K1 of 3c1194c480): a warm-hold candidate that fails ONLY on the open prefill chunk's share of the shared line leaves the question OPEN.

``free - total >= hard floor`` but ``< floor + open chunk need beyond the room``: the chunk ends (an event, ``transient`` is part of ``_hold_sig_now``) -- a passing state. ``_warm_hold_fail``
would make it the permanent loss of the hold (the hf6b situation: warm phases above the held seats never run). A gap under the HARD floor stays the final 'NOT held'."""
from __future__ import annotations

import logging
import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

import test_formhp_sitze2k_1111 as K  # noqa: E402
from flliper.srt import formhp_seats as FS  # noqa: E402
from flliper.srt import formhp_vram_ledger as VL  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def _clean():
    FS._WARM.update(pending=False, over=False, peak=0)
    yield
    FS._WARM.update(pending=False, over=False, peak=0)
    FS.install(None)


def test_1_a_gap_only_in_the_chunks_share_keeps_the_question_open_and_the_arena_place_goes_back(monkeypatch, caplog):
    with caplog.at_level(logging.INFO, logger=FS.logger.name):
        rt, log, boss = K._world(3112.0, monkeypatch=monkeypatch)      # 3112 - 2112 = 1000: >= floor 912, < line 1212
    assert rt._hold_ask is True and FS.warm_pending() is True, "OPEN, not lost"
    assert rt.hold_ex.seat_hold == 0 and rt.hold_ex.calls[-1] == 0, "the arena's place is given back meanwhile"
    assert not [e for e in log if e[0] == "map"] and not boss.asks
    text = "\n".join(r.getMessage() for r in caplog.records)
    assert "HOLD warmup OPEN" in text and "open prefill chunk's share" in text and "NOT held" not in text, text


def test_2_the_chunks_end_is_an_event_and_the_hold_then_succeeds(monkeypatch):
    rt, log, boss = K._world(3112.0, monkeypatch=monkeypatch)
    assert rt._hold_ask is True
    monkeypatch.setattr(VL, "open_need_beyond_room_mib", lambda: 0.0)       # the chunk ended
    rt.hold_sig = lambda: ("the chunk's room went home",)                    # the event: the signature moved
    rt.tick(0)
    assert rt._hold_mib == pytest.approx(2112.0) and rt.granted == rt.zp.cap_seats, "asked again at the event: held"
    assert [e for e in log if e[0] == "map"]


def test_3_a_gap_under_the_hard_floor_alone_is_still_the_final_not_held(monkeypatch, caplog):
    with caplog.at_level(logging.INFO, logger=FS.logger.name):
        rt, log, boss = K._world(2900.0, monkeypatch=monkeypatch)      # 2900 - 2112 = 788 < floor 912: the chunk is not the reason
    assert rt._hold_ask is False and FS.warm_pending() is False
    text = "\n".join(r.getMessage() for r in caplog.records)
    assert "NOT held" in text and "hard floor 1212 MiB" in text, text


def test_4_without_an_open_chunk_share_nothing_changes(monkeypatch):
    rt, log, boss = K._world(3112.0, beyond=0.0, monkeypatch=monkeypatch)  # line = floor alone: 1000 >= 912 passes at once
    assert rt._hold_mib == pytest.approx(2112.0) and rt._hold_ask is False


def test_5_mutant_the_chunk_only_gap_as_a_final_failure_is_caught(monkeypatch):
    """MUTANT: the old behaviour (``_warm_hold_fail``). Test 1's two asserts (open question, warm_pending) are red against it."""
    rt, log, boss = K._world(3112.0, monkeypatch=monkeypatch)
    rt._warm_hold_fail("mutant")
    assert rt._hold_ask is False and FS.warm_pending() is False
