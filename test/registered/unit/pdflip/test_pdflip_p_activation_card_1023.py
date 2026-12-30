# SPDX-License-Identifier: Apache-2.0
"""NF-KORRIDOR 1023: P_ACTIVATION_MIB in CARD currency, measured and booked in one unit.

THE BEFUND (NF rc36p, boot ..._1023_214811, P.log; fixture
``fixtures/p_activation_card_1023/1023_214811.P.lines`` = its PDFLIP-VRAM-PEAK and
#969 EXTENT lines of the one awake P phase). The record stood at
5984/2952/2944 MiB, measured as ``peak_allocated - allocated after the chunk`` --
and the boot measures exactly that again (PP1 2941). The card pays in ``reserved``:
PP1 13314 at the flip resume -> 18668 peak_reserved = 5354 MiB, free card at the
chunk peak 40 MiB (corridor 858, alloc_retries=1). The gap is the in-phase
allocated drift plus the allocator overhang; neither is in an allocated record.

THE DANGER DIRECTION, pinned here: a record in allocated currency must be
recognised as TOO SMALL -- by the validator on the windows of the same boot, and
by the launcher, which refuses it by value (``P-ACT-ALLOC-CURRENCY``).

Hermetic: no GPU, no torch device.
"""

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest

from flliper.srt.planner import p_card_chunk as pc
from flliper.srt.pdflip import form, profile_records
from flliper.srt.pdflip import launcher as lc

NF, B27 = "nextflash", "qwen27b"
FIX = os.path.join(os.path.dirname(__file__), "fixtures", "p_activation_card_1023", "1023_214811.P.lines")


def _text():
    with open(FIX) as fh:
        return fh.read()


# -- the producer ---------------------------------------------------------------


def test_the_phase_is_measured_in_card_currency():
    ph = pc.p_activation_phases(_text(), 16384)
    got = {s: (p.base_reserved_mib, p.peak_reserved_mib, p.card_mib, p.alloc_mib, p.depth, p.full_chunks)
           for s, lst in ph.items() for p in lst}
    assert got == {
        0: (20964.0, 28000.0, 7036.0, 4491.0, 74677, 11),
        1: (13314.0, 18668.0, 5354.0, 2941.0, 74677, 11),
        2: (13314.0, 17934.0, 4620.0, 2941.0, 74677, 11),
    }
    # card transient without the drift (the P-KARTE's T): 18668 - 14440
    assert ph[1][0].card_transient_mib == 4237.0
    # the free card at the PP1 chunk peak (alloc_retries=1)
    assert ph[1][0].free_at_peak_mib == 40.0


def test_the_record_is_the_rounded_maximum_and_names_its_coverage():
    rec = pc.p_activation_card_record([("1023_214811", _text())], chunk=16384, n_stages=3)
    assert rec.value == (7040, 5360, 4624)
    assert rec.alloc_value == (4496, 2944, 2944)
    assert rec.pcard_value == (6248, 4240, 4096)  # peak_reserved - allocated after: 6241/4237/4091
    assert rec.max_depth == (74677, 74677, 74677)
    assert rec.currency == pc.ACTIVATION_CURRENCY_CARD == profile_records.CURRENCY_CARD
    assert dict(rec.by_depth) == {131072: (7040, 5360, 4624)}


def test_a_missing_stage_refuses_instead_of_reading_zero():
    only_pp1 = "\n".join(l for l in _text().splitlines() if " PP1] " in l)
    with pytest.raises(ValueError, match=r"stage\(s\) \[0, 2\]"):
        pc.p_activation_card_record([("x", only_pp1)], chunk=16384, n_stages=3)


def test_a_phase_without_a_full_chunk_measures_nothing():
    # the 164/183-row tails of the same phase alone are not the 16384 width
    import re

    small = "\n".join(l for l in _text().splitlines() if not re.search(r"rows=16\d{3} ", l))
    assert "phase=chunk rows=164 " in small
    assert pc.p_activation_phases(small, 16384) == {}


# -- the danger direction -----------------------------------------------------


def test_an_allocated_currency_record_is_recognised_as_too_small():
    ph = pc.p_activation_phases(_text(), 16384)
    old = (5984, 2952, 2944)  # the former row, verbatim
    lines = pc.activation_record_shortfall(old, "", ph)
    assert lines[0].startswith("P_ACTIVATION_MIB currency '' is not 'card_reserved'")
    assert any(l.startswith("PP1 ") and "card 5354 MiB" in l and "> record 2952" in l for l in lines)
    assert any(l.startswith("PP0 ") and "card 7036 MiB" in l for l in lines)
    # even the SAME windows' allocated maximum, labelled honestly, is too small on every stage
    alloc = pc.p_activation_card_record([("b", _text())], chunk=16384, n_stages=3).alloc_value
    lines = pc.activation_record_shortfall(alloc, profile_records.CURRENCY_ALLOCATED, ph)
    assert len([l for l in lines if l.startswith("PP")]) == 3


def test_the_card_record_carries_every_phase_it_was_made_from():
    ph = pc.p_activation_phases(_text(), 16384)
    rec = pc.p_activation_card_record([("b", _text())], chunk=16384, n_stages=3)
    assert pc.activation_record_shortfall(rec.value, rec.currency, ph) == []


def test_the_shipped_record_is_card_currency_and_carries_the_fixture():
    assert lc.p_activation_record_currency(NF) == profile_records.CURRENCY_CARD
    vals, boots = lc.p_activation_record(NF)
    assert vals == (7672.0, 5360.0, 5112.0)
    assert "dkrnfint4h6ablxcw3spmlrhlvwfl3kartenbar1sw310232147" in boots
    assert pc.activation_record_shortfall(vals, profile_records.CURRENCY_CARD,
                                          pc.p_activation_phases(_text(), 16384)) == []


def test_the_launcher_refuses_an_allocated_record_by_value(monkeypatch):
    real = form.PROFILES[NF].constants[lc.P_ACTIVATION_RECORD]
    legacy = form.Measured(value=(5984, 2952, 2944), provenance="#242 allocated", measured_on=NF,
                           boots=real.boots, kind="memory", currency="")
    monkeypatch.setitem(form.PROFILES[NF].constants, lc.P_ACTIVATION_RECORD, legacy)
    with pytest.raises(lc.PdFlipLaunchRefused, match="carries currency 'none', not 'card_reserved'"):
        lc.p_activation_record(NF)
    with pytest.raises(lc.PdFlipLaunchRefused, match="too small|never books"):
        lc.p_prefill_transient_vector_mib(16384, NF)


def test_the_currency_is_read_from_the_row_the_value_comes_from(monkeypatch):
    # profile None -> the published form's profile, as profile_constant resolves it
    monkeypatch.setattr(lc.pdflip_form, "current_form",
                        lambda environ=None: type("F", (), {"profile": NF})())
    assert lc._p_activation_profile(None) == NF
    assert lc.p_activation_record_currency(None) == profile_records.CURRENCY_CARD


def test_the_27b_profile_is_untouched():
    assert lc.p_activation_record(B27) == (None, "")
    assert lc.p_activation_pcard_record(B27) == (None, "")


def test_unknown_currency_is_a_record_error():
    with pytest.raises(profile_records.RecordError, match="currency"):
        profile_records.parse_record(NF, {"name": "X", "value": 1, "provenance": "p", "currency": "mib"})


# -- the two consumers ----------------------------------------------------------


def test_runtime_post_and_pool_book_the_card_record():
    assert lc.p_prefill_transient_vector_mib(16384, NF) == (7672.0, 5360.0, 5112.0)
    assert lc.p_prefill_activation_reserve_by_stage_mib(None, 16384, NF) == (7672.0, 5360.0, 5112.0)


def test_the_p_card_books_the_card_transient_without_the_drift():
    # the card books the drift as its own growth term: T = peak_reserved - allocated after
    card = {p.chunk: p.mib for p in lc.p_transient_support(NF, card=True).points}
    assert card[16384] == (6960.0, 4576.0, 4656.0)
    assert lc.p_activation_pcard_record(NF)[0] == (6960.0, 4576.0, 4656.0)
    row = form.PROFILES[NF].constants[lc.P_ACTIVATION_PCARD_RECORD]
    assert row.currency == profile_records.CURRENCY_CARD
    # never below the drift-free measurement of the fixture, never the drift-included one
    rec = pc.p_activation_card_record([("b", _text())], chunk=16384, n_stages=3)
    assert all(c >= v for c, v in zip(card[16384], rec.pcard_value))
    assert all(c < v for c, v in zip(card[16384], lc.p_activation_record(NF)[0]))


# -- PCARD-GUARD-1024 (review Fix A, RISK 3): the P-KARTE's record is read with its currency and its existence ------


@pytest.fixture
def _unforced():
    from flliper.srt.pdflip import refusals

    refusals.arm(False)
    os.environ.pop(refusals.ENV_FORCED_BOOT, None)
    yield refusals
    refusals.arm(False)
    os.environ.pop(refusals.ENV_FORCED_BOOT, None)


def _pcard_as(monkeypatch, currency):
    real = form.PROFILES[NF].constants[lc.P_ACTIVATION_PCARD_RECORD]
    row = form.Measured(value=real.value, provenance="test", measured_on=NF, boots=real.boots, kind="memory",
                        currency=currency)
    monkeypatch.setitem(form.PROFILES[NF].constants, lc.P_ACTIVATION_PCARD_RECORD, row)


def test_pcard_in_a_foreign_currency_is_refused_by_value(monkeypatch, _unforced):
    """A P_ACTIVATION_PCARD_MIB not in card currency is too small for the card (no allocator overhang): refused by name,
    never booked silently (review Fix A RISK 3: ``p_activation_pcard_record`` checked no currency)."""
    _pcard_as(monkeypatch, "")
    with pytest.raises(lc.PdFlipLaunchRefused, match="P_ACTIVATION_PCARD_MIB .*carries currency 'none', not 'card_reserved'"):
        lc.p_activation_pcard_record(NF)
    with pytest.raises(lc.PdFlipLaunchRefused, match="P_ACTIVATION_PCARD_MIB"):
        lc.p_transient_support(NF, card=True)
    _pcard_as(monkeypatch, profile_records.CURRENCY_ALLOCATED)
    with pytest.raises(lc.PdFlipLaunchRefused, match="carries currency 'allocated'"):
        lc.p_activation_pcard_record(NF)


def test_pcard_missing_beside_a_card_activation_record_is_refused_not_the_builtin(monkeypatch, _unforced):
    """A profile that books P_ACTIVATION_MIB in card currency but carries no PCARD fell SILENTLY back to the builtin
    allocated-currency support point on the P-KARTE (drift and overhang missing on the card). Now: refused by name."""
    monkeypatch.delitem(form.PROFILES[NF].constants, lc.P_ACTIVATION_PCARD_RECORD)
    with pytest.raises(lc.PdFlipLaunchRefused, match="carries no P_ACTIVATION_PCARD_MIB: the P-KARTE"):
        lc.p_activation_pcard_record(NF)
    with pytest.raises(lc.PdFlipLaunchRefused, match="no P_ACTIVATION_PCARD_MIB"):
        lc.p_transient_support(NF, card=True)
    # the runtime post / pool model (P_ACTIVATION_MIB) are not touched by the PCARD guard
    assert lc.p_prefill_transient_vector_mib(16384, NF) == (7672.0, 5360.0, 5112.0)


def test_pcard_missing_forced_falls_back_loudly_to_the_card_activation_record(monkeypatch, _unforced):
    """--force: the missing PCARD is passed as FORCED-PAST P-ACT-PCARD-MISSING and the P-KARTE books the NAMED fallback
    P_ACTIVATION_MIB (card currency, drift included -> the drift is booked twice: the safe, capacity direction), never
    the builtin allocated point."""
    refusals = _unforced
    monkeypatch.delitem(form.PROFILES[NF].constants, lc.P_ACTIVATION_PCARD_RECORD)
    refusals.arm(True)
    vals, boots = lc.p_activation_pcard_record(NF)
    assert vals == (7672.0, 5360.0, 5112.0)
    assert "FALLBACK" in boots and lc.P_ACTIVATION_RECORD in boots
    assert [d["code"] for d in refusals.forced_list()] == [lc.P_ACTIVATION_PCARD_MISSING_CODE]
    card = {p.chunk: p for p in lc.p_transient_support(NF, card=True).points}
    assert card[16384].mib == (7672.0, 5360.0, 5112.0) and "FALLBACK" in card[16384].source


def test_pcard_and_activation_refusals_are_forcebar_value_codes():
    """The three P-activation refusals are value refusals in the register -- else ``refuse_value`` raises even under
    --force (P-ACT-ALLOC-CURRENCY was raised by constant and so never seen by the wiring scan)."""
    from flliper.srt.pdflip import refusals

    for code in (lc.P_ACTIVATION_CURRENCY_CODE, lc.P_ACTIVATION_PCARD_CURRENCY_CODE, lc.P_ACTIVATION_PCARD_MISSING_CODE):
        r = refusals.by_code(code)
        assert r is not None and r.forcebar, code


def test_pcard_guard_leaves_profiles_without_activation_records_alone(_unforced):
    """27B (no P_ACTIVATION record at all): nothing refused, the builtin support as before (review point 4)."""
    assert lc.p_activation_pcard_record(B27) == (None, "")
    assert lc.p_activation_pcard_record(NF)[0] == (6960.0, 4576.0, 4656.0)


def test_pcard_foreign_currency_forced_books_the_larger_of_pcard_and_the_card_activation(monkeypatch, _unforced):
    """Review recommendation: --force past P-ACT-PCARD-CURRENCY books max(PCARD, P_ACTIVATION_MIB in card currency) per
    stage (capacity direction, named FALLBACK), consistent with P-ACT-PCARD-MISSING -- never the too-small value alone."""
    refusals = _unforced
    real = form.PROFILES[NF].constants[lc.P_ACTIVATION_PCARD_RECORD]
    small = form.Measured(value=(5984, 5500, 2944), provenance="test", measured_on=NF, boots=real.boots, kind="memory",
                          currency=profile_records.CURRENCY_ALLOCATED)
    monkeypatch.setitem(form.PROFILES[NF].constants, lc.P_ACTIVATION_PCARD_RECORD, small)
    refusals.arm(True)
    vals, boots = lc.p_activation_pcard_record(NF)
    assert vals == (7672.0, 5500.0, 5112.0)                      # per stage the larger one
    assert boots.startswith("FALLBACK max(") and "allocated" in boots
    assert [d["code"] for d in refusals.forced_list()] == [lc.P_ACTIVATION_PCARD_CURRENCY_CODE]
    card = {p.chunk: p for p in lc.p_transient_support(NF, card=True).points}
    assert card[16384].mib == (7672.0, 5500.0, 5112.0) and "FALLBACK" in card[16384].source
