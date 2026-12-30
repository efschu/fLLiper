"""Reviewer repros for roomsmall v4 (RS-4 / RS-5), danger direction UNDER-booking, taken over as
committed regression: red on v4, green with roomsmall v5 (RV-1 side subtraction struck, RV-2 width pairing)."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import test_formhp_paketr_1103 as PR  # noqa: E402

from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")
import test_formhp_roomsmall_1104 as RS  # noqa: E402

from flliper.srt import formhp_chunk_fit as cf  # noqa: E402

MIB = 1 << 20
card = PR.card
_fresh = RS._fresh


def _pass(fit, rows, tens_mib, grown_mib, ct, side_next_mib=0, a0=20000, res0=23000, free0=3000):
    """One SERIAL small pass (no decode round beside it): decide (this pass: side 0), the forward under the pass-only window, then the
    scheduler hook books the NEXT pass's side round (side_next_mib) and the next decide collects THIS pass."""
    from flliper.srt import formhp_pfpool as pp

    PR._set(a0, res0, free0)
    c = PR._Alloc.cuda
    c.peak_alloc, c.peak_res = c.alloc, c.reserved
    fit.side_book_bytes = 0
    fit.decide(forward_ct=ct)
    opened = pp._small_window_open(rows)
    assert opened is not None
    PR._touch(a0 + tens_mib, res0 + grown_mib)
    pp._small_window_end(opened, rows)
    PR._set(a0, res0 + grown_mib, max(0, free0 - grown_mib))
    fit.note_forward(ct + 1, rows)
    fit.side_book_bytes = int(side_next_mib) * MIB  # formhp_scheduler_hooks.chunk_fit_width sets it BEFORE fit.decide -> _collect
    fit.decide(forward_ct=ct + 2)


def test_rv1_the_next_pass_side_booking_never_lowers_this_pass_point(card):
    """RV-1: side_book_bytes is set by chunk_fit_width for the pass ABOUT TO BE DECIDED, before decide() runs _collect -> _note_small_pass.
    A serial pass (no round in its window) followed by a side-thread decision loses the next pass's round p90 from its point."""
    fit = cf.ChunkFit(16384, 64)
    ct = 1
    for rows, tens, grown in RS._rs4_points():
        _pass(fit, rows, tens, grown, ct, side_next_mib=700)
        ct += 4
    for rows, tens, grown in RS._rs4_points():
        assert any(int(r) == rows and int(g) >= grown * MIB for r, g in fit.small_points), (rows, grown, [(r, g // MIB) for r, g in fit.small_points])


def test_rv2_a_reading_of_another_width_is_not_this_pass_point(card):
    """RV-2: the reading is the LAST small pass since the decision; the point's width is ``ran[1]`` (the last forward). A forward without a
    reading (no outer scope / pfgraph) after a small one with a reading pairs the 960-row width with the 64-row pass's growth."""
    from flliper.srt import formhp_pfpool as pp

    fit = cf.ChunkFit(16384, 64)
    PR._set(20000, 23000, 3000)
    c = PR._Alloc.cuda
    c.peak_alloc, c.peak_res = c.alloc, c.reserved
    fit.decide(forward_ct=1)
    opened = pp._small_window_open(64)
    PR._touch(20000 + 19, 23000 + 227)
    pp._small_window_end(opened, 64)
    PR._touch(20000 + 500, 23000 + 900)  # the 960-row forward, no pass-only reading
    PR._set(20000, 23900, 2100)
    fit.note_forward(3, 960)
    fit.decide(forward_ct=4)
    pts = [(int(r), int(g) // MIB) for r, g in fit.small_points]
    assert all(g >= 900 for r, g in pts if r == 960), pts
