# formhp-harmfloor-1104 -- 230bq (boot_weg2_dkrnfnvfp4bbar1sw311041630_3b28d66798_1104_163041.D.log): FEATURE-EFFECT chunk-width verdict=HARM
# "a_fresh_pass_took_1.08_x_its_floor" and "1.19_x". The live numbers:
#   PASS id=3 decided 12416 rows (pool=9754 MiB, kv staging 413), ran 11226 rows: reserved peak - start 9772, side books 348,
#              staged_mib=211 -> WIDEN-PEAK net 9423; the bare WIDEN floor at 11226 rows = 0.7787 x 11226 = 8741 -> 1.08.
#   PASS id=53 decided = ran 1152 rows, fresh: "[pool terms: ratio 965 + ctx term 64 MiB + outside 0 (form k=1 rmax=1152, learned per
#              form; boot max 430)]", kv staging 326; reserved peak - start 1520, side books 356, staged_mib=59, outside_mib=247 -> net 1163 against
#              the bare floor 0.8496 x 1152 = 979 -> 1.19.
# Both passes stayed under what was BOOKED for them (id=3 9212 of 9754 at the decided rows; id=53 1104 + staging 59 of 1029 + 326); the pool side of
# id=53 alone was 75 MiB over its price -- its outside (247 MiB measured) was priced 0 from the nearest wider form while the boot had measured 430.
from __future__ import annotations

import copy

import pytest

from flliper.srt import formhp_chunkwidth_effect as cw
from flliper.srt import formhp_pfpool as pp
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

MIB = 2**20


@pytest.fixture(autouse=True)
def _pool_state():
    """note_widen_peak / the outside tables are module state: every list / dict of the module is restored after each test."""
    saved = {k: copy.deepcopy(v) for k, v in vars(pp).items() if isinstance(v, (list, dict)) and not k.startswith("__")}
    yield
    for k, v in saved.items():
        cur = getattr(pp, k)
        if isinstance(cur, list):
            cur[:] = v
        else:
            cur.clear()
            cur.update(v)


def _id53_tables(monkeypatch):
    k, rmax = 1, 1152
    monkeypatch.setattr(pp, "planned_form", lambda rows: (k, rmax))
    key = pp._form_key(k, rmax)
    pp._OUT_FORM.clear()
    pp._OUT_FORM[(1, key[1] + 4)] = 0           # the nearest wider k=1 form that ran read 0
    pp._OUTSIDE[:] = [430 * MIB]                # "boot max 430"
    return key


def test_repro_230bq_id53_a_form_not_yet_run_is_priced_at_the_boots_measured_outside(monkeypatch):
    key = _id53_tables(monkeypatch)
    assert key not in pp._OUT_FORM
    out = pp.outside_price_bytes(1152, fresh=True)
    assert out == 430 * MIB, out // MIB
    # the pool side the decision books now covers what the pass took beside its staging: 965 + 64 + 430 >= 1163 - 59
    assert (965 + 64) * MIB + out >= (1163 - 59) * MIB


def test_repro_230bq_id53_old_rule_priced_the_outside_0(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PFPOOL_OUTSIDE_NEW_FORM_BOOT_MAX", "0")
    _id53_tables(monkeypatch)
    out = pp.outside_price_bytes(1152, fresh=True)
    assert out == 0
    assert (965 + 64) * MIB + out < (1163 - 59) * MIB  # 1029 < 1104: the pool side was 75 MiB over its price


def test_a_wider_form_with_an_outside_still_bounds_the_narrower_one(monkeypatch):
    """formhp-w64g-1103 stands: the nearest wider form that MEASURED an outside (> 0) prices a narrower form not yet run -- not the boot max."""
    key = _id53_tables(monkeypatch)
    pp._OUT_FORM[(1, key[1] + 4)] = 120 * MIB
    assert pp.outside_price_bytes(1152, fresh=True) == 120 * MIB


def test_a_form_with_its_own_reading_keeps_it(monkeypatch):
    key = _id53_tables(monkeypatch)
    pp._OUT_FORM[key] = 120 * MIB
    assert pp.outside_price_bytes(1152, fresh=True) == 120 * MIB  # measured for this form: its own price, not the boot max


def _harm_ratio(monkeypatch, *, decided_rows, decided_raw_mib, rows, gross_mib, side_mib, staged_mib, ratio_mib):
    seen = []
    monkeypatch.setattr(cw, "note_peak", lambda m, f: seen.append((m, f)))
    monkeypatch.setattr(pp, "widen_mib_per_row", lambda: ratio_mib)
    monkeypatch.setattr(pp, "widen_floor_mib", lambda r: ratio_mib * int(r))
    pp.note_decided(decided_rows, int(decided_raw_mib * MIB))
    pp.note_widen_peak(rows, int(gross_mib * MIB), int(side_mib * MIB), staged=int(staged_mib * MIB))
    m, f = seen[-1]
    return m / f, m, f


def test_repro_230bq_id3_the_pass_is_held_against_what_its_decision_booked(monkeypatch):
    r, m, f = _harm_ratio(monkeypatch, decided_rows=12416, decided_raw_mib=9754, rows=11226, gross_mib=9772, side_mib=348, staged_mib=211,
                          ratio_mib=0.7787)
    assert f == pytest.approx(9754) and m == pytest.approx(9772 - 348 - 211)
    assert r < 1.0, r  # 0.94: no HARM -- the pass ran 11226 of the 12416 rows it was booked for


def test_repro_230bq_id3_old_reading_said_harm(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_CHUNKWIDTH_HARM_BOOKED", "0")
    r, _m, _f = _harm_ratio(monkeypatch, decided_rows=12416, decided_raw_mib=9754, rows=11226, gross_mib=9772, side_mib=348, staged_mib=211,
                            ratio_mib=0.7787)
    assert r == pytest.approx(9424 / (0.7787 * 11226), rel=1e-3) and r > 1.07  # the live "1.08"


def test_repro_230bq_id53_a_real_pool_side_gap_still_reads_harm(monkeypatch):
    """The instrument stays an OOM detector: with the OLD outside price (decision raw 1029 MiB) the pool side (1104) is over it -> HARM (1.07)."""
    r, _m, _f = _harm_ratio(monkeypatch, decided_rows=1152, decided_raw_mib=1029, rows=1152, gross_mib=1520, side_mib=356, staged_mib=59,
                            ratio_mib=0.8496)
    assert r > 1.0 and r == pytest.approx(1105 / 1029, rel=2e-3)
    r2, _m, _f = _harm_ratio(monkeypatch, decided_rows=1152, decided_raw_mib=1029 + 430, rows=1152, gross_mib=1520, side_mib=356, staged_mib=59,
                             ratio_mib=0.8496)
    assert r2 < 1.0  # with the outside priced at the boot's max: covered


def test_danger_a_pass_wider_than_its_decision_is_held_against_the_floor_alone(monkeypatch):
    """A booking for fewer rows never excuses a wider pass: the floor at the rows that ran stands."""
    r, _m, f = _harm_ratio(monkeypatch, decided_rows=4096, decided_raw_mib=20000, rows=11226, gross_mib=9772, side_mib=348, staged_mib=211,
                           ratio_mib=0.7787)
    assert f == pytest.approx(0.7787 * 11226) and r > 1.0
