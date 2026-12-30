# SPDX-License-Identifier: Apache-2.0
"""formhp-seathold-1112 (13.11., decision): the decode start releases the chunk hold of a pass that is not running.

rc -12 is d_seat_vram.ROOM_REFUSED_RC (the DRVROOM floor refusal), NOT ENOMEM: boots E4b / V1 (13.11.) 'FORMHP-DRVROOM REFUSED a 8 MiB mapping beside 925 MiB driver-free would leave 917 MiB, under the floor
656 MiB + the open prefill chunk need beyond the room 462 MiB = 1118 MiB'. The 462 is the chunk fit's hold ('prefill chunk (FORMHP-CHUNK-FIT need) 463' stands in the ledger's open scopes through the decode):
``decide`` holds it until the NEXT decide, nothing released it at a pass's end. CPU only, plain pytest, never -n."""
from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import formhp_chunk_fit as CF  # noqa: E402
from flliper.srt import formhp_vram_ledger as vl  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

from test_formhp_vramledger_1029 import FakeMem, _booking  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

MIB = 1 << 20


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_PEND_EXPIRY", raising=False)
    del CF._ACTIVE_FIT[:]
    CF.DECODE_SEQ[0] = 0
    vl._CARD["ledger"] = None
    yield
    del CF._ACTIVE_FIT[:]
    vl._CARD["ledger"] = None


def _ledger(hold_mib):
    led = vl.CardLedger(card=0, role="host", rank=0, nvml_total_mib=32607, booking=_booking(reserve=0, step=256), key="k", boot="t", mem=FakeMem(total_mib=32111))
    with led._lock:
        led.scopes[CF.CHUNK_HOLD_NAME] = float(hold_mib)
    vl._CARD["ledger"] = led
    return led


def _fit(rows=1400):
    f = CF.ChunkFit(16384, 64)
    f.sample = (1088, int(0.66 * 1088) * MIB)
    f._pend = rows
    f._pend_dseq = CF.DECODE_SEQ[0]
    return f


def test_the_hold_goes_at_a_decode_start_whether_or_not_the_decision_still_stands():
    _ledger(1607.0)
    f = _fit()
    assert vl.open_need_beyond_room_mib() == pytest.approx(1607.0)
    CF.note_decode_start("decode batch at the gate")                     # an unrun decision
    assert vl.open_need_beyond_room_mib() == 0.0 and f._pend is None
    vl._CARD["ledger"].scopes[CF.CHUNK_HOLD_NAME] = 463.0                # the hold of a pass that ran and ended: the hooks clear _pend BEFORE the decode start (the real order)
    f._pend = None
    assert vl.open_need_beyond_room_mib() == pytest.approx(463.0)
    CF.note_decode_start("no extend batch")
    assert vl.open_need_beyond_room_mib() == 0.0


def test_e4b_06_31_28_the_8_mib_seat_map_beside_925_free_is_no_longer_refused_by_a_stale_chunk_need():
    _ledger(462.0)
    f = _fit()
    f._pend = None
    assert CF._drvroom_line_bytes() == (656 + 462) * MIB                 # the refusal's line: 1118 -- the map thread keeps the same ledger figure
    assert 925 * MIB - 8 * MIB < CF._drvroom_line_bytes()                # 917 < 1118: refused, as in the log
    CF.note_decode_start("decode batch at the gate")
    assert CF._drvroom_line_bytes() == 656 * MIB
    assert 925 * MIB - 8 * MIB >= CF._drvroom_line_bytes()               # 917 >= 656: the 8 MiB seat page maps


def test_the_floor_itself_is_never_lowered_a_card_below_it_stays_refused():
    _ledger(462.0)
    _fit()
    CF.note_decode_start("decode batch at the gate")
    assert 640 * MIB - 8 * MIB < CF._drvroom_line_bytes()                # free 640 < floor 656: still refused (the hard line is the physical one)


def test_a_running_decision_keeps_its_price_until_a_decode_starts():
    f = _fit()
    assert f._pend_price_floor() > 0
    CF.DECODE_SEQ[0] += 1                                                # a decode started after this decision
    assert f._pend_price_floor() == 0 and f._pend_price_floor(raw=True) > 0
    f._pend_dseq = CF.DECODE_SEQ[0]                                      # a newer decision is live again
    assert f._pend_price_floor() > 0


def test_switch_off_the_hold_stands_until_the_next_decide(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PEND_EXPIRY", "0")
    _ledger(462.0)
    f = _fit()
    CF.note_decode_start("decode batch at the gate")
    assert f._pend == 1400 and vl.open_need_beyond_room_mib() == pytest.approx(462.0)


def test_the_three_decode_starts_call_it():
    from flliper.srt import formhp_scheduler_hooks as hooks
    from flliper.srt.speculative import formhp_round_run_sched as rrs

    hsrc = open(hooks.__file__, encoding="utf-8").read()
    rsrc = open(rrs.__file__, encoding="utf-8").read()
    assert '_note_decode_start("decode batch at the gate")' in hsrc and '_note_decode_start("no extend batch")' in hsrc
    assert '_cf_rs.note_decode_start("C++ RUN start")' in rsrc


# ---- condition A1 (Q1 review): a side read in flight (PREFILL_FIRST=0) keeps everything ------------------------------------------------------------------------------------
def test_a1_a_side_read_in_flight_releases_nothing_and_keeps_the_sequence(monkeypatch):
    from flliper.srt import formhp_pdconc as pdc

    monkeypatch.setattr(pdc, "side_read_active", lambda: True)
    CF.DECODE_START_SIDE_READ[0] = 0
    _ledger(1607.0)
    f = _fit()
    CF.note_decode_start("decode batch beside a side read")
    assert vl.open_need_beyond_room_mib() == pytest.approx(1607.0)       # the hold of the running pass stays
    assert f._pend is not None and CF.DECODE_SEQ[0] == 0                  # the decision stays, the sequence is not bumped
    assert CF.DECODE_START_SIDE_READ[0] == 1


def test_a1_without_a_side_read_the_release_is_unchanged(monkeypatch):
    from flliper.srt import formhp_pdconc as pdc

    monkeypatch.setattr(pdc, "side_read_active", lambda: False)
    _ledger(1607.0)
    f = _fit()
    CF.note_decode_start("decode batch at the gate")
    assert vl.open_need_beyond_room_mib() == 0.0 and f._pend is None and CF.DECODE_SEQ[0] == 1


def test_a1_an_unreadable_side_read_state_falls_back_to_the_plain_rule(monkeypatch):
    from flliper.srt import formhp_pdconc as pdc

    def boom():
        raise RuntimeError("no side state")

    monkeypatch.setattr(pdc, "side_read_active", boom)
    _ledger(463.0)
    f = _fit()
    CF.note_decode_start("decode batch")
    assert vl.open_need_beyond_room_mib() == 0.0 and f._pend is None and CF.DECODE_SEQ[0] == 1   # unreadable = no pass known in flight = the plain release
