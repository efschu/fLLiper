# SPDX-License-Identifier: Apache-2.0
"""formhp-outclean-1102: a pass inside the kept pool is priced with the outside of passes WITHOUT an empty before them.

formb230x (boot_..._1102_062706): 18 measured pool passes -- 14 with emptied=0 took 0-60 MiB outside their pool, the 4 with
emptied=1 took 712-996 MiB (the decode beside re-took its general-cache working set by cudaMalloc after the empty). The 996 became
the boot max, the unmeasured 64-row form inherited it, and 1859 of 1883 passes ran at 64 rows with avail 280-755 MiB.
"""
import pytest

from flliper.srt import formhp_pfpool as pp

MIB = 1 << 20


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    saved = (dict(pp._OUT_FORM), dict(pp._OUT_FORM_CLEAN), list(pp._OUTSIDE))
    pp._OUT_FORM.clear()
    pp._OUT_FORM_CLEAN.clear()
    pp._OUTSIDE[:] = []
    monkeypatch.setattr(pp, "planned_form", lambda rows: (1, int(rows)))
    monkeypatch.delenv("FLLIPER_FORMHP_PFPOOL_OUTSIDE_CLEAN", raising=False)
    yield
    pp._OUT_FORM.clear()
    pp._OUT_FORM.update(saved[0])
    pp._OUT_FORM_CLEAN.clear()
    pp._OUT_FORM_CLEAN.update(saved[1])
    pp._OUTSIDE[:] = saved[2]


def _record_230x():
    # the measured 230x passes at 1041-1408 rows: emptied ones 984 / 712 / 256 / 996 MiB, the clean ones 0
    pp.note_outside_form(1055, 984 * MIB, emptied=True)
    pp.note_outside_form(1280, 712 * MIB, emptied=True)
    pp.note_outside_form(1408, 256 * MIB, emptied=True)
    pp.note_outside_form(1408, 996 * MIB, emptied=True)
    pp.note_outside_form(1041, 0, emptied=False)
    for _ in range(13):
        pp.note_outside_form(1408, 0, emptied=False)


def test_repro_230x_in_pool_64_rows_no_longer_inherits_the_emptied_996():
    _record_230x()
    # before the fix every 64-row decision was priced 996 MiB outside (inherited from the wider forms' all-pass max)
    assert pp.outside_price_bytes(64) == 996 * MIB
    # inside the kept pool (no empty before it) the clean passes decide: 0
    assert pp.outside_price_bytes(64, fresh=False) == 0
    assert pp.outside_price_bytes(1408, fresh=False) == 0


def test_a_fresh_pool_pass_keeps_the_all_pass_price():
    _record_230x()
    assert pp.outside_price_bytes(64, fresh=True) == 996 * MIB
    assert pp.outside_price_bytes(1408, fresh=True) == 996 * MIB


def test_notaus_restores_the_all_pass_price(monkeypatch):
    _record_230x()
    monkeypatch.setenv("FLLIPER_FORMHP_PFPOOL_OUTSIDE_CLEAN", "0")
    assert pp.outside_price_bytes(64, fresh=False) == 996 * MIB


def test_no_clean_measurement_yet_falls_back_to_the_all_pass_price():
    pp.note_outside_form(1408, 996 * MIB, emptied=True)
    assert pp.outside_price_bytes(64, fresh=False) == 996 * MIB


def test_a_clean_pass_with_a_real_outside_is_priced_by_it():
    pp.note_outside_form(1408, 300 * MIB, emptied=False)
    pp.note_outside_form(1408, 996 * MIB, emptied=True)
    assert pp.outside_price_bytes(64, fresh=False) == 300 * MIB
    assert pp.outside_price_bytes(1408, fresh=False) == 300 * MIB


def test_note_outside_hands_the_emptied_flag_of_the_last_pass(monkeypatch):
    seen = []
    monkeypatch.setattr(pp, "note_outside_form", lambda rows, out, emptied=False, net=False: seen.append((rows, out, emptied)))
    monkeypatch.setattr(pp, "outside_trace_finish", lambda out, analysis=None: None)
    saved = dict(pp._LASTPASS)
    try:
        pp._LASTPASS.update(id=7, res_start=1000 * MIB, pool_start=1050 * MIB, pool_after=1050 * MIB, rows=1408, emptied=1,
                            cache_start=0, creep=0, ctx_end=0)
        pp.note_outside(2252 * MIB, 256 * MIB)
        assert seen and seen[-1][2] is True
        pp._LASTPASS.update(id=8, emptied=0)
        pp.note_outside(1060 * MIB, 256 * MIB)
        assert seen[-1][2] is False
    finally:
        pp._LASTPASS.clear()
        pp._LASTPASS.update(saved)


def test_price_parts_prices_an_in_pool_pass_with_the_clean_outside(monkeypatch):
    _record_230x()
    monkeypatch.setattr(pp, "on", lambda: True)
    monkeypatch.setattr(pp, "_eligible_rows", lambda r: int(r) > 0)
    monkeypatch.setattr(pp, "fmt_fixed_bytes", lambda r: 0)
    monkeypatch.setattr(pp, "context_term_bytes", lambda r: 0)
    monkeypatch.setattr(pp, "widen_mib_per_row", lambda: None)
    monkeypatch.setattr(pp, "fresh_pool_pass", lambda r: False)
    assert pp.price_parts(64)["outside"] == 0
    monkeypatch.setattr(pp, "fresh_pool_pass", lambda r: True)
    monkeypatch.setattr(pp, "fresh_floor_mib", lambda r: 0.0)
    assert pp.price_parts(64)["outside"] == 996 * MIB
