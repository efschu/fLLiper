# SPDX-License-Identifier: Apache-2.0
"""formhp-w64g-1103 (risk 2 of w64): the per-form outside price is the max of the form's last OUT_FORM_KEEP readings, and a form not yet run
inherits from the NEAREST wider form of its K that ran.

230at (desk/formhp-b230-1101 @ 5d5ab8d59, boot_weg2_dkrnfnvfp4bbar1sw311030415_5d5ab8d59e_1103_041522.D.log): one wrong reading (PASS id=125,
outside_mib=8049, the dropped pool) stood as the boot-wide max of form (k=1, 2560 rows) and, through "the max of all wider forms of the same K", as
the price of every narrower k=1 form -- 232 decisions ``outside 8049 (form k=1 rmax=64 ...)``; the 64-row widths ran by graph replay (FORMHP-PFGRAPH
bucket=64), outside the pool, so their own form never got a reading. w64 removed that reading's cause; this keeps the next wrong reading of any
cause from standing for the boot. The real outside of 230at that must NOT decay: PASS id=76 / OUTTRACE id=76 -- the swap streams +732 MiB beside the
pool (formhp-swap-stage / lane), a recurring mode, not a one-off.

CPU only, plain pytest, never -n.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import formhp_pfpool as pp  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

MIB = 1 << 20
N = 8  # the window the review asked for (formhp_pfpool.OUT_FORM_KEEP)


def _wins():
    return [getattr(pp, n) for n in ("_OUT_FORM_WIN", "_OUT_FORM_CLEAN_WIN") if hasattr(pp, n)]


@pytest.fixture(autouse=True)
def _state(monkeypatch):
    saved = (dict(pp._OUT_FORM), dict(pp._OUT_FORM_CLEAN), list(pp._OUTSIDE))
    for d in [pp._OUT_FORM, pp._OUT_FORM_CLEAN] + _wins():
        d.clear()
    pp._OUTSIDE[:] = []
    monkeypatch.setattr(pp, "planned_form", lambda rows: (1, int(rows)))
    from flliper.srt import formhp_layerpf as lpf

    monkeypatch.setattr(lpf, "last_pass", lambda: {"rows": 0, "k": 0})
    monkeypatch.delenv("FLLIPER_FORMHP_PFPOOL_OUTSIDE_CLEAN", raising=False)
    yield
    for d in [pp._OUT_FORM, pp._OUT_FORM_CLEAN] + _wins():
        d.clear()
    pp._OUT_FORM.update(saved[0])
    pp._OUT_FORM_CLEAN.update(saved[1])
    pp._OUTSIDE[:] = saved[2]


def _price(rows, fresh=False):
    return pp.outside_price_bytes(rows, fresh=fresh) >> 20


def test_the_window_is_eight_passes_of_the_form():
    assert pp.OUT_FORM_KEEP == N


def test_mutant_a_recurring_real_outside_is_never_forgotten():
    """The swap streams' outside (230at id=76: +732 MiB) in every 3rd pass of the form, the passes between 20 MiB: the price never drops below it,
    for any number of passes (a mutant that prices by the last reading, by time, or with a window shorter than 3 passes turns this red)."""
    for i in range(60):
        pp.note_outside_form(2560, (732 if i % 3 == 0 else 20) * MIB)
        assert _price(2560) == 732 and _price(2560, fresh=True) == 732, i
        assert _price(64) == 732  # the narrower k=1 form inherits it as well (nearest wider form that ran)


def test_repro_230at_a_one_off_leaves_after_n_passes_of_its_form():
    for _ in range(3):
        pp.note_outside_form(2560, 183 * MIB)  # PASS id=124-like readings of the form
    pp.note_outside_form(2560, 8049 * MIB)    # the one wrong reading (PASS id=125)
    assert _price(2560) == 8049 and _price(64) == 8049
    for i in range(N - 1):
        pp.note_outside_form(2560, 183 * MIB)
        assert _price(2560) == 8049, i  # still inside the last N readings of the form
    pp.note_outside_form(2560, 183 * MIB)
    # RED on bae665070 + w64f: the boot-wide max kept 8049 for the rest of the boot
    assert _price(2560) == 183 and _price(2560, fresh=True) == 183 and _price(64) == 183


def test_a_one_off_of_another_form_does_not_age_out_this_form():
    """Counted in passes OF THE FORM: passes of other forms (other buckets / K) leave this form's window as it is."""
    pp.note_outside_form(2560, 8049 * MIB)
    for _ in range(3 * N):
        pp.note_outside_form(832, 50 * MIB)       # another k=1 bucket
    assert pp._OUT_FORM[pp._form_key(1, 2560)] == 8049 * MIB


def test_repro_230at_inheritance_takes_the_nearest_wider_form_that_ran():
    """An outlier of the widest k=1 form does not spread over every narrower one once a nearer form measured."""
    pp.note_outside_form(2560, 8049 * MIB)  # the widest k=1 form ran with the outlier
    assert _price(64) == 8049               # nothing nearer ran: the widest form is the only bound
    pp.note_outside_form(832, 300 * MIB)    # the 832-row form (230at) measured its own
    # RED on bae665070 + w64f: max of all wider forms = 8049
    assert _price(64) == 300 and _price(64, fresh=True) == 300
    assert _price(1408) == 8049             # a form between 832 and 2560 is bounded by its nearest wider one, 2560
    assert _price(832) == 300 and _price(2560) == 8049


def test_other_k_and_no_wider_form_keep_their_fallbacks():
    pp.note_outside_form(2560, 500 * MIB)
    pp._OUT_FORM[(2, 9)] = 900 * MIB        # a k=2 form
    assert _price(64) == 500                # k=1 never inherits from k=2
    assert pp.outside_price_bytes(8192) >> 20 == 900  # no wider k=1 form: the table max as before


def test_the_clean_table_follows_the_same_window_and_an_emptied_reading_ages_only_with_emptied_passes():
    """formhp-outclean-1102 keeps an emptied gross reading out of the clean table; the all-pass table (a fresh-pool pass's price, the pass that
    meets the empty) keeps it until N further EMPTIED passes of the form -- clean passes in between never age it out (230x: 4 emptied of 18)."""
    key = pp._form_key(1, 2560)
    pp.note_outside_form(2560, 996 * MIB, emptied=True)
    for _ in range(3 * N):
        pp.note_outside_form(2560, 40 * MIB)
    assert pp._OUT_FORM_CLEAN[key] == 40 * MIB
    assert pp._OUT_FORM[key] == 996 * MIB and _price(2560, fresh=True) == 996
    for _ in range(N - 1):
        pp.note_outside_form(2560, 30 * MIB, emptied=True)
    assert pp._OUT_FORM[key] == 996 * MIB
    pp.note_outside_form(2560, 30 * MIB, emptied=True)
    assert pp._OUT_FORM[key] == 40 * MIB  # the emptied class's window has aged; the plain class's 40 remains


def test_a_price_restored_without_readings_is_one_reading():
    """The table is the authority (tests and any restore write it directly): a window that does not match it starts from the table's value."""
    key = pp._form_key(1, 2560)
    pp._OUT_FORM[key] = 600 * MIB
    pp.note_outside_form(2560, 10 * MIB)
    assert pp._OUT_FORM[key] == 600 * MIB
    for _ in range(N - 1):
        pp.note_outside_form(2560, 10 * MIB)
    assert pp._OUT_FORM[key] == 10 * MIB
