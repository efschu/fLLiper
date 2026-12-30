# SPDX-License-Identifier: Apache-2.0
"""formhp-overbook-1109 (CPU only): the finished pass's priced need leaves the ledger BEFORE the room's hold shrinks.

Evidence: 7xb2 rev 357242430 ``boot_weg2_dkrnfnvfp4bbar1sw311091838_357242430f_1109_183844.D.log``, 14 x ``FORMHP-VRAMLEDGER OVERBOOKED card=0 role=host: booked 32679..37571 MiB > NVML
total 32607``. Reconstructed from the scopes of the 14 lines (booked = entries + unlent scopes + lent uses - room): the ENTRIES are 30068-30069 MiB in all 14, 2538 MiB under the
card -- the plan never books more than the card has (no KV-top / PF2b double count in the ledger: they show as FREE VRAM, not as over-booking). What crosses the card is
``lent uses - room`` (+ the allocator-cache rest). Seven of the 14 are the room's give-back with a need still standing: "pass_end ... zurück 10514 MiB", then
"CHUNK-ROOM give 86 MiB (was 10514) for a 0-row chunk (fits 16384, remaining 0) ... cause=prefill-done" while the pass's CHUNK-FIT need 7049 MiB stood booked: the room's hold
dropped 10514 -> 86 under it, 30068 + 7049 - 86 = 37031 (same shape: / :06 / :19 with room 786 / 86 / 664).
Pinned: a give-back with no chunk to run (no rows left, no batch in hand, no decision pending, no pass in flight) releases the pass's need hold first -- never
OVERBOOKED at that event; with a chunk still to run (rows left / a batch in hand / a pending decision / a pass in flight) the hold STAYS (it is the price of a pass).
"""
from __future__ import annotations

import importlib.util
import logging
import os
import sys
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
from flliper.srt import formhp_pfpool as pp  # noqa: E402
from flliper.srt import formhp_vram_ledger as vl  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

MIB = 1 << 20
TOTAL = 32607


def _sibling(name):
    spec = importlib.util.spec_from_file_location(f"_ob9_{name}", Path(__file__).with_name(f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


RF = _sibling("test_formhp_roomflap_1028")
VT = _sibling("test_formhp_vramledger_1029")
_store = VT._store


@pytest.fixture
def led(_store):
    mem = VT.FakeMem(total_mib=32111)
    led = vl.CardLedger(card=0, role="host", rank=0, nvml_total_mib=TOTAL, booking=VT._booking(), key="k", boot="t1", mem=mem)
    led.book("experts", 30068, "load")                   # the entries of all 14 lines: 30068-30069 MiB
    old = vl._CARD["ledger"]
    vl._CARD["ledger"] = led
    yield led
    vl._CARD["ledger"] = old


def _scene(monkeypatch, remaining_pass=False, drvline=False):
    """10514 MiB lent, the pass done, its need 7049 MiB still booked; the give-back pays all but 86 MiB (card free 11324, keeps 896).
    7xc: the numbers are those of the 7xb2 line, i.e. WITHOUT the give-back cap at the driver-room line of desk/formhp-7xb5-1109 (g) -- ``drvline=False`` pins
    FLLIPER_FORMHP_GIVEBACK_DRVLINE=0; the invariants WITH the cap are pinned in ``test_with_the_drvline_cap_...`` below."""
    monkeypatch.setenv("FLLIPER_FORMHP_GIVEBACK_DRVLINE", "1" if drvline else "0")
    monkeypatch.setattr(cf, "user_reserve_bytes", lambda: 0)
    monkeypatch.setattr(cf, "LEND_KEEP_OOM_STEP_MIB", 0)
    card = RF._Card(free_mib=10514 - 86 + 896)
    ex = RF._Ex(transient_mib=10514)
    f = RF._fit(monkeypatch, card, ex)
    monkeypatch.setattr(cf, "handback_keep_bytes", lambda gc: (896 * MIB, 400 * MIB, 0))
    monkeypatch.setattr(cf, "effective_need_bytes", lambda rows, *a, **k: 0)
    f._lend_avail0 = 1100 * MIB
    vl.hold("chunk room lent (held)", 10514, lent=True)
    vl.hold(cf.CHUNK_HOLD_NAME, 7049, lent=True)
    return f, ex, card


def _overbooked(led):
    return int(getattr(led, "overbooked", 0))


def test_the_give_back_after_the_pass_does_not_book_the_card_over_its_total(led, monkeypatch):
    f, ex, card = _scene(monkeypatch)
    assert led.booked_mib("serve") < TOTAL and _overbooked(led) == 0
    f.room(16384, 0, decode_live=False, long_queued=False)
    left = ex.transient // MIB                                            # 7xb2: "give 86 MiB (was 10514)"; with the 7xb5 (g) driver-line cap the give-back keeps more rows lent (230 here)
    assert 0 < left < 10514, left
    assert vl.held_mib(cf.CHUNK_HOLD_NAME) is None, "the finished pass's need still stands under the shrunken room"
    assert vl.held_mib("chunk room lent (held)") == left
    assert led.booked_mib("serve") <= TOTAL and _overbooked(led) == 0
    assert f.done_holds_released == 1


def test_without_the_release_the_same_event_books_37031_over_the_card_the_7xb2_line(led, monkeypatch):
    monkeypatch.setattr(cf.ChunkFit, "_release_done_hold", lambda self, remaining, cause: None)
    f, ex, card = _scene(monkeypatch)
    f.room(16384, 0, decode_live=False, long_queued=False)
    left = ex.transient // MIB
    assert led.booked_mib("serve") == pytest.approx(30068 + 7049 - left, abs=2) and _overbooked(led) == 1     # 7xb2: 30068 + 7049 - 86 = 37031


def test_with_the_drvline_cap_the_give_back_is_not_over_the_card_either(led, monkeypatch):
    """7xc: (g) caps the give-back at the driver-room line (it leaves MORE room standing than the 7xb2 line's 86 MiB) -- the invariant of this file holds all the same:
    the finished pass's need is released first, nothing is booked over the card."""
    f, ex, card = _scene(monkeypatch, drvline=True)
    assert led.booked_mib("serve") < TOTAL and _overbooked(led) == 0
    f.room(16384, 0, decode_live=False, long_queued=False)
    assert ex.transient // MIB >= 86
    assert vl.held_mib(cf.CHUNK_HOLD_NAME) is None, "the finished pass's need still stands under the shrunken room"
    assert led.booked_mib("serve") <= TOTAL and _overbooked(led) == 0
    assert f.done_holds_released == 1


@pytest.mark.parametrize("keeps", ["rows_left", "batch_in_hand", "decision_pending", "pass_in_flight"])
def test_a_chunk_still_to_run_keeps_its_hold(led, monkeypatch, keeps):
    f, ex, card = _scene(monkeypatch)
    if keeps == "batch_in_hand":
        f._launch_rows = 199
    elif keeps == "decision_pending":
        f._pend = 6848
    elif keeps == "pass_in_flight":
        monkeypatch.setitem(pp._PASS, "active", True)
    remaining = 4000 if keeps == "rows_left" else 0
    f._release_done_hold(remaining, "prefill-done")
    assert vl.held_mib(cf.CHUNK_HOLD_NAME) == 7049
    assert not getattr(f, "done_holds_released", 0)


def test_the_switch_off_keeps_the_hold(led, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_GIVEBACK_PASS_NEED", "0")
    f, ex, card = _scene(monkeypatch)
    f._release_done_hold(0, "prefill-done")
    assert vl.held_mib(cf.CHUNK_HOLD_NAME) == 7049


def test_the_entries_alone_are_never_over_the_card_the_booking_is_not_double_counted(led):
    """The ledger's entries (every post of the plan) of the 14 lines: 30068 MiB of 32607 -- the plan books what it has; only open lent uses beyond the room cross it."""
    assert led.booked_mib("serve", with_scopes=False) <= TOTAL - 2000
