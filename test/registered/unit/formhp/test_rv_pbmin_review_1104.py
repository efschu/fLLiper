# Reviewer repros (review pb_min 04.11.) -- red = the defect is present.
from __future__ import annotations

import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

from test_formhp_layerpf2_1031 import MIB, _reset, fit  # noqa: E402,F401
from test_formhp_pbmin_1104 import _ran_window  # noqa: E402
from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
from flliper.srt import formhp_layerpf as LP  # noqa: E402


def test_rv1_in_pool_reserved_growth_beyond_the_net_price_is_learned(fit, monkeypatch):
    """Window inside the kept pool (credit 4370): tensors 4000 MiB inside the pool, and the pool had to GROW by 1500 MiB (pending frees /
    fragmentation) while the net price was 200 MiB. The card took 1500 MiB of new reserved against 200 priced: an overshoot of 1300 MiB that
    the margin must learn (not only the near-OOM trip)."""
    seen = _ran_window(fit, monkeypatch, alloc_mib=4000, res_mib=1500, credit_mib=4370, pred_mib=200)
    pred, meas, into = seen[-1]
    assert meas - pred >= 1300 * MIB, ((meas - pred) // MIB, meas // MIB, pred // MIB)


def test_rv2_the_basis_is_the_pass_that_ran_not_the_planned_window(fit, monkeypatch):
    """230bl: window planned 6144 rows (K=3 range 2048), the pass RAN 5517 rows (PDFLIP-VRAM-PEAK rows=5517 transient 1548). The
    measured bytes belong to 5517 rows -- the basis must not attribute them to 6144 rows / the planned largest range."""
    LP.note_pass(5517, 2, 3520)
    monkeypatch.setattr(LP, "learn", lambda *a, **k: "")
    monkeypatch.setattr(cf, "_staged_ran", lambda: 0)
    a0 = 27268 * MIB
    fit._last = (6144, a0, 7)
    fit._ran = (8, 5517)
    fit._watch_res0 = 34640 * MIB
    fit._free0 = 3457 * MIB
    fit._vw = {"rows": 6144, "k": 2, "rmax": 4096, "pred": 3242 * MIB, "avail": 4668 * MIB, "credit": 4370 * MIB, "margin": 0}
    monkeypatch.setattr(fit, "_peaks", lambda torch, watch: (a0 + 1548 * MIB, fit._watch_res0 + 48 * MIB))
    assert fit._collect(object(), 8) is True
    assert fit.wf_sample is not None
    assert fit.wf_sample[0] == 5517 and fit.wf_sample[2] == 3520, fit.wf_sample


def test_rv3_a_lower_later_window_does_not_lower_the_basis(fit, monkeypatch):
    """The basis is the last window only: a window at a short prefix (or a lost watch) measured 300 MiB replaces 1548 MiB at the same geometry --
    the next price drops by ~80 % (under-booking direction)."""
    _ran_window(fit, monkeypatch, alloc_mib=1548, res_mib=48)
    first = fit.wf_sample
    _ran_window(fit, monkeypatch, alloc_mib=300, res_mib=0)
    assert fit.wf_sample[3] >= first[3], (first, fit.wf_sample)
