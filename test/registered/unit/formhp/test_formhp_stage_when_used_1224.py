# SPDX-License-Identifier: Apache-2.0
"""FORMHP-STAGE-WHEN-USED: nothing is kept free on the host card for packets of the expert exchange before the first one lies there.

The books kept 256 MiB for them beside every pass and while anybody waited, and the hand-back stopped at the exchange's own line of 512 MiB instead of near-OOM's 400. The buffer exchange lays none: seven starts of the
Qwen and of the 95B, swap_traced_mib=0 and stage_uncapped_mib=0 to the end. Real are the exchange's own functions, the chunk fit's books, the hand-back's keep and the floor of the room; the driver is a stand-in."""
from __future__ import annotations

import logging
import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest

from flliper.srt import formhp_chunk_fit as cf
from flliper.srt import formhp_pfpool as pp
from flliper.srt.layers.moe import formhp_swap_cascade as SC
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")
MIB = 1 << 20


@pytest.fixture(autouse=True)
def driver(monkeypatch):
    for k in (SC.WHEN_USED_ENV, "FLLIPER_FORMHP_SWAP_STAGE_BOOK_MIB", "FLLIPER_FORMHP_STAGE_DYNAMIC", "FLLIPER_FORMHP_HANDBACK_KEEP_STAGE", "FLLIPER_FORMHP_CHUNK_FIT_SIDE_BOOK"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setitem(SC._STAGE_USE, "t_first", None)
    monkeypatch.setitem(SC._STAGE_USE, "unused_said", False)
    d = types.SimpleNamespace(state="job", backlog=3, _plan_fut=None, _urgent_until=0.0, _stage_start_t=0.0, _stage_done_t=0.0, _bufswap=object())      # a job runs and more are planned: every sign there is
    monkeypatch.setattr(SC, "_INSTALLED", d)
    monkeypatch.setattr(SC, "_corridor_floor_bytes", lambda: 0)
    monkeypatch.setattr(cf, "user_reserve_bytes", lambda: 0)
    monkeypatch.setattr(cf, "LEND_KEEP_OOM_STEP_MIB", 0)
    monkeypatch.setattr(cf, "decode_verify_bytes", lambda: 0)
    monkeypatch.setattr(cf, "state_check_bytes", lambda: 0)
    cf.stage_reset()
    cf.note_stage_prefill_waiting(True) if hasattr(cf, "note_stage_prefill_waiting") else cf._STAGE.update(pf_wait=True)
    yield d
    cf.stage_reset()


def books():
    """(beside a pass, in the hand-back's keep, the keep's line, the floor's line and packets) in MiB."""
    hard, packets = cf.ChunkFit._floor_parts()
    return cf.side_transient_bytes()[1] // MIB, cf.handback_stage_bytes() // MIB, cf.give_back_keep_bytes(None)[1] // MIB, hard, packets // MIB


NONE, KEPT = (0, 0, 400, 400, 0), (256, 256, 768, 512, 256)


def test_before_the_first_packet_nothing_is_kept_and_from_it_on_everything(caplog):
    with caplog.at_level(logging.INFO, logger=SC.logger.name):
        assert books() == NONE == books()
        SC._note_stage_bytes(9 * MIB)
        assert books() == KEPT
        SC._note_stage_bytes(9 * MIB)
    said = [r.getMessage() for r in caplog.records if "FORMHP-STAGE-ROOM" in r.getMessage()]
    assert len(said) == 2 and "not booked" in said[0] and "booked from here on: a step lays its packet of 9.0 MiB" in said[1]


def test_an_exchange_without_the_buffer_swap_keeps_its_room_from_the_start(driver, monkeypatch):
    driver._bufswap = None
    assert books() == KEPT
    monkeypatch.setattr(SC, "_INSTALLED", None)                                 # (no exchange at all: the hand-back's old unconditional booking, nothing beside a pass)
    assert books() == (0,) + KEPT[1:]


def test_switched_off_it_is_as_before(monkeypatch):
    monkeypatch.setenv(SC.WHEN_USED_ENV, "0")
    assert books() == KEPT and SC._STAGE_USE["unused_said"] is False


def test_a_room_that_was_set_to_nothing_keeps_the_line_it_had(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_STAGE_BOOK_MIB", "0")
    assert books() == (0, 0, 512, 512, 0)


def test_the_trace_of_a_pass_is_a_witness_too(monkeypatch):
    """A place that lays a packet without saying so: the allocator's trace of the pass has its bytes."""
    assert books() == NONE
    SC.note_stage_seen(0, "nothing")
    assert books() == NONE
    SC.note_stage_seen(40 * MIB, "the trace of a pass")
    assert books() == KEPT


def test_the_first_step_beside_a_pass_takes_no_more_than_the_pass_booked(monkeypatch):
    """Nothing was booked for it: the smallest step, not the 256 MiB nobody kept."""
    monkeypatch.setattr(pp, "active", lambda: True)
    monkeypatch.setitem(SC._PASS_STAGE_BOOK, "bytes", cf.side_transient_bytes()[1])
    assert SC.pass_stage_cap_bytes() == 0


def test_the_line_says_released_and_why(caplog):
    with caplog.at_level(logging.INFO, logger=cf.logger.name):
        cf._stage_commit(0, 400)
    line, = [r.getMessage() for r in caplog.records if "FORMHP-STAGE-ROOM RELEASED" in r.getMessage()]
    assert "368 MiB to the expert slots (booked staging 256 + hard line 512 -> 400); why: the exchange has laid no packet on this card" in line
    assert cf.stage_use_note() == "never used, not booked"
