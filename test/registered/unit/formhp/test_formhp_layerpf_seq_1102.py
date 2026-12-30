# SPDX-License-Identifier: Apache-2.0
"""formhp-layerpf-seq-1102 v2: the bootstrap price runs for a sequential sample, learn() compares like with like and the margin decays. CPU only.

230w (card 0 OOM, side read): "FORMHP-LAYERPF plan use=1 window_rows=8192 ranges=4 range_rows=2048 peak_mib=731 ... avail=2267 MiB
sample=5087 MiB at 3479 rows", measured "pred=443 MiB peak=7165 MiB ratio=16.18". Review (v1 rejected): the sample was a SEQUENTIAL pass,
``sample_ref = (3479, 1)`` -- not None -- so neither the doubled bootstrap transient nor the one-window guard ran. Pinned:
  * ``sample_ref = (rows, 1)`` is a bootstrap basis (plan line "basis=sequential-sample", one window in flight), the 230w numbers plan no window;
  * a measured wavefront base (k >= 2) keeps its range credit;
  * learn(): the window's measured tensor demand and its price are compared on one basis (the kept pool's credit cancels), not the reserved
    peak with the whole start cache; the margin falls by one 256 MiB step per window measured under its price and per 64 idle decisions;
  * FLLIPER_FORMHP_LAYERPF_LEARN_BASIS=0 / _MARGIN_DECAY=0 = the old rules.
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

from test_formhp_layerpf2_1031 import MIB, _reset, fit  # noqa: E402,F401 -- fixtures
from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
from flliper.srt import formhp_layerpf as LP  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def _old_bootstrap_basis(monkeypatch):
    """formhp-pbmin-1104: this file pins the doubled sequential bootstrap basis (the measured-tensor basis: test_formhp_pbmin_1104)."""
    monkeypatch.setenv("FLLIPER_FORMHP_LAYERPF_GROSS_PEAK", "0")
    monkeypatch.setenv("FLLIPER_FORMHP_LAYERPF_RANGE_FLOOR", "0")  # and the window-wide fresh floor (the range floor: test_formhp_pbmin_1104)
    # (397) ... in a boot whose wavefront HAS run: a boot without one wavefront pass plans a bootstrap window only when it also fits as ONE
    # range (test_formhp_layerpf2_1031.py::test_397_*)
    from flliper.srt import formhp_pf_overlap as _pfo397

    monkeypatch.setattr(_pfo397, "wave_ok_count", lambda: 1)


def _raw_230w(r: int) -> int:
    """the sample's own price line: pool price 3236 MiB at 3479 rows."""
    return int((300.0 + 0.845 * r) * MIB)


def _w230(fit, monkeypatch, ref=(3479, 1)):
    monkeypatch.setattr(cf.ChunkFit, "_need_fn", lambda self, hull: _raw_230w)
    monkeypatch.setattr(cf, "_pool_credit", lambda rows: 2436 * MIB)  # the WIDEN's wholly free bytes
    fit.sample = (3479, _raw_230w(3479))
    fit.sample_ref = ref  # note_pass(T, 1, T) + _collect: a sequential pass reports (rows, 1), not None
    fit._avail = 2267 * MIB
    fit._last = (3584, 0, 7)
    LP.reset_for_tests()
    return fit


def test_repro_230w_a_one_range_sample_ref_planned_an_8192_row_window_for_2267_mib(fit, monkeypatch):
    """RED on the old gate (``sample_ref is None``): with (3479, 1) the range price (x1.1, no doubling, no guard) planned a window."""
    f = _w230(fit, monkeypatch)
    monkeypatch.setattr(LP, "sequential_sample", lambda ref: ref is None, raising=False)  # the old gate
    w = f.virtual_window(3584, 183323, False)
    assert w >= 6144 and f._vw is not None


def test_230w_a_sequential_sample_ref_is_the_bootstrap_basis_and_the_8192_window_is_refused(fit, monkeypatch, caplog):
    """Review: the doubled bootstrap price makes 8192 rows cost 4311 MiB gross against the 3679 MiB the card affords (avail 2267 - line + the
    2436 MiB credit): refused. A smaller window the doubled price affords may still be planned (one in flight, measured by learn)."""
    import logging

    f = _w230(fit, monkeypatch)
    with caplog.at_level(logging.INFO):
        w = f.virtual_window(3584, 183323, False)
    assert w < 8192
    if f._vw is not None:
        assert LP.boot_pending() and any("basis=sequential-sample" in r.getMessage() for r in caplog.records)


def test_a_one_range_sample_ref_gets_the_doubled_price_and_one_window_in_flight(fit, monkeypatch, caplog):
    import logging

    f = _w230(fit, monkeypatch)
    f._avail = 14000 * MIB
    with caplog.at_level(logging.INFO):
        w = f.virtual_window(3584, 183323, False)
    assert w > 3584 and LP.boot_pending()
    assert any("basis=sequential-sample" in r.getMessage() for r in caplog.records)  # the 230w plan line had no such suffix
    f._vw = None
    assert f.virtual_window(3584, 183323, False) == 3584  # the first window is not measured yet: no second plan


def test_the_one_range_basis_prices_above_the_measured_wavefront_base_at_the_same_room(fit, monkeypatch):
    """Over a sweep of room the measured base never plans a smaller window than the one-range basis, and plans a bigger one somewhere."""
    bigger = 0
    for avail in range(2000, 6001, 250):
        f = _w230(fit, monkeypatch, ref=(2048, 4))
        f._avail = avail * MIB
        w_ref = f.virtual_window(3584, 183323, False)
        f2 = _w230(fit, monkeypatch, ref=(3479, 1))
        f2._avail = avail * MIB
        w_seq = f2.virtual_window(3584, 183323, False)
        assert w_ref >= w_seq, avail
        bigger += int(w_ref > w_seq)
    assert bigger > 0


def test_the_none_sample_ref_and_the_switch_off_keep_their_old_meaning(fit, monkeypatch):
    assert LP.sequential_sample(None) and LP.sequential_sample((3479, 1)) and not LP.sequential_sample((2048, 2))
    f = _w230(fit, monkeypatch)
    monkeypatch.setenv("FLLIPER_FORMHP_LAYERPF_BOOTSTRAP", "0")
    assert f.virtual_window(3584, 183323, False) == 3584  # bootstrap off: a one-range sample plans nothing, as None did


# ---------------------------------------------------------------------------------------------------------- learn: one basis, a margin that falls
def test_learn_margin_steps_down_under_the_price_and_per_idle_decisions(monkeypatch):
    LP.reset_for_tests()
    LP._LEARN["margin_bytes"] = 1024 * MIB
    LP.learn(2000 * MIB, 1500 * MIB, 4800 * MIB, 400 * MIB)  # measured under the price
    assert LP._LEARN["margin_bytes"] == 768 * MIB
    for _ in range(LP.MARGIN_DECAY_PASSES):
        LP.pass_done()
    assert LP._LEARN["margin_bytes"] == 512 * MIB
    LP._LEARN["trip"] = 5
    for _ in range(LP.MARGIN_DECAY_PASSES + 5):
        LP.pass_done()  # a trip holds the margin until it is over
    assert LP._LEARN["margin_bytes"] in (512 * MIB, 256 * MIB)
    monkeypatch.setenv("FLLIPER_FORMHP_LAYERPF_MARGIN_DECAY", "0")
    LP._LEARN["margin_bytes"] = 1024 * MIB
    LP.learn(2000 * MIB, 1500 * MIB, 4800 * MIB, 400 * MIB)
    for _ in range(LP.MARGIN_DECAY_PASSES * 2):
        LP.pass_done()
    assert LP._LEARN["margin_bytes"] == 1024 * MIB  # Notaus: it never falls
    LP.reset_for_tests()


def test_repro_230w_the_learned_margin_on_the_old_pair_never_decayed_and_the_new_basis_is_the_overshoot(fit, monkeypatch):
    """The old pair: peak_res - a0 (7165 incl. the 4292 MiB start cache) against the net price 443 -> margin 6722+256 forever. The window's
    tensor demand 5900 MiB less the 2436 MiB credit against the same net price: the real overshoot, and it decays."""
    f = _w230(fit, monkeypatch)
    f._avail = 14000 * MIB
    assert f.virtual_window(3584, 183323, False) > 3584
    vw = dict(f._vw)
    assert vw["credit"] == 2436 * MIB
    gross_pred = vw["pred"] + vw["credit"]
    LP.reset_for_tests()
    measured_alloc = gross_pred + 300 * MIB  # the pass held 300 MiB more tensors than the gross price
    LP.learn(vw["pred"], measured_alloc - vw["credit"], vw["avail"], 400 * MIB)
    assert LP._LEARN["margin_bytes"] == 300 * MIB  # the overshoot, on one basis (not the start cache)


class _Torch2:
    """separate allocated / reserved peaks, as the real allocator: reserved carries the start cache the pass never took."""

    class cuda:
        alloc_peak = res_peak = 0

        @staticmethod
        def max_memory_reserved():
            return _Torch2.cuda.res_peak

        @staticmethod
        def max_memory_allocated():
            return _Torch2.cuda.alloc_peak


@pytest.mark.parametrize("basis_on", [True, False])
def test_collect_learns_the_overshoot_on_one_basis_not_the_start_cache(fit, monkeypatch, basis_on):
    f = _w230(fit, monkeypatch)
    f._avail = 14000 * MIB
    monkeypatch.setenv("FLLIPER_FORMHP_LAYERPF_LEARN_BASIS", "1" if basis_on else "0")
    w = f.virtual_window(3584, 183323, False)
    assert w > 3584
    vw = dict(f._vw)
    a0 = 30000 * MIB
    f.note_forward(8, w)
    f._watch = None
    f._last = (w, a0, 7)
    _Torch2.cuda.alloc_peak = a0 + vw["pred"] + vw["credit"] + 100 * MIB  # the tensors held 100 MiB more than the gross price
    _Torch2.cuda.res_peak = _Torch2.cuda.alloc_peak + 4292 * MIB  # and the allocator holds the 4292 MiB start cache on top
    LP.reset_for_tests()
    assert f._collect(_Torch2, 8) is True
    margin = LP.learn_state()["margin_bytes"]
    if basis_on:
        assert margin == 100 * MIB  # the overshoot of the price, nothing of the start cache
    else:
        assert margin > 4000 * MIB  # the old pair: 4292 MiB of start cache in the margin forever


# ---------------------------------------------------------------------------------------------------- v3 (review 5)
def test_fresh_pool_floor_is_the_measured_fresh_pool_peak_per_row_and_zero_inside_the_kept_pool(monkeypatch):
    from flliper.srt import formhp_pfpool as pp

    monkeypatch.setattr(pp, "on", lambda: True)
    monkeypatch.setattr(pp, "min_rows", lambda: 1024)
    monkeypatch.setattr(pp, "widen_mib_per_row", lambda: 0.9169)
    monkeypatch.setattr(pp, "widen_price_on", lambda: True)
    monkeypatch.setattr(pp, "fresh_floor_mib", lambda rows: 0.0)
    monkeypatch.setattr(pp, "_KEPT", {})
    assert abs(pp.fresh_pool_floor_bytes(6144) - int(0.9169 * 6144 * MIB)) < MIB  # 230w: 5633 MiB
    monkeypatch.setattr(pp, "_KEPT", {"pass": object()})
    monkeypatch.setitem(pp._LEND, "rows_max", 8192)
    assert pp.fresh_pool_floor_bytes(6144) == 0  # a pass inside the kept pool: not fresh
    assert pp.fresh_pool_floor_bytes(9000) > 0  # wider than the lend's widest: WIDEN, fresh again
    assert pp.fresh_pool_floor_bytes(512) == 0  # not pool-eligible


def test_repro_230w_a_window_that_starts_a_fresh_pool_is_priced_at_the_fresh_floor(fit, monkeypatch):
    """The doubled range price put a 6144-row window at 3320 MiB gross (230w numbers); the pool measured 0.9169 MiB/row = 5633 MiB. RED without the floor."""
    from flliper.srt import formhp_pfpool as pp

    monkeypatch.setattr(pp, "fresh_pool_floor_bytes", lambda t: int(0.9169 * t * MIB))
    f = _w230(fit, monkeypatch)
    f._avail = 3300 * MIB  # budget 3300 - 1024 + the 2436 credit = 4712 MiB
    monkeypatch.setenv("FLLIPER_FORMHP_LAYERPF_FRESH_FLOOR", "0")
    w_off = f.virtual_window(3584, 183323, False)
    monkeypatch.delenv("FLLIPER_FORMHP_LAYERPF_FRESH_FLOOR", raising=False)
    f = _w230(fit, monkeypatch)
    f._avail = 3300 * MIB
    w_on = f.virtual_window(3584, 183323, False)
    assert w_off >= 6144  # the old price planned it
    assert w_on < w_off and ((0.9169 * w_on * MIB - 2436 * MIB) <= (3300 - 1024) * MIB or w_on <= 3584)  # only a window the pool measure affords


def test_the_into_line_trip_is_a_card_test_reserved_growth_against_the_free_bytes(fit, monkeypatch):
    """Allocated basis for the margin, CARD basis for the trip: a pass whose tensors fit its price but whose reserved set grew past
    free - near-OOM trips the windows; one whose reserved growth stays inside does not even when its tensor demand is above avail."""
    for growth_over in (True, False):
        f = _w230(fit, monkeypatch)
        f._avail = 14000 * MIB
        w = f.virtual_window(3584, 183323, False)
        vw = dict(f._vw)
        a0 = 30000 * MIB
        f.note_forward(8, w)
        f._watch = None
        f._last = (w, a0, 7)
        f._res0, f._free0 = a0 + 4292 * MIB, 3000 * MIB
        _Torch2.cuda.alloc_peak = a0 + vw["pred"] + vw["credit"]  # exactly the price: within it
        _Torch2.cuda.res_peak = f._res0 + (3000 - 400 + (200 if growth_over else -200)) * MIB
        LP.reset_for_tests()
        assert f._collect(_Torch2, 8) is True
        assert (LP.learn_state()["trip"] > 0) is growth_over


def test_the_idle_decay_stops_at_the_last_measured_overshoot_and_only_a_window_within_its_price_goes_below():
    LP.reset_for_tests()
    LP.learn(1000 * MIB, 1300 * MIB, 9000 * MIB, 400 * MIB)  # overshoot 300 MiB -> margin 300, floor 300
    assert LP._LEARN["margin_bytes"] == 300 * MIB
    LP._LEARN["margin_bytes"] = 812 * MIB  # raised (e.g. an INTO step on top)
    for _ in range(LP.MARGIN_DECAY_PASSES * 6):
        LP.pass_done()
    assert LP._LEARN["margin_bytes"] == 300 * MIB  # decayed to the floor, not through it
    LP.learn(5000 * MIB, 3000 * MIB, 9000 * MIB, 400 * MIB)  # a window measured within its price: it may step below
    assert LP._LEARN["margin_bytes"] == 44 * MIB
    for _ in range(LP.MARGIN_DECAY_PASSES * 3):
        LP.pass_done()
    assert LP._LEARN["margin_bytes"] == 44 * MIB  # the floor followed it down: nothing else lowers it
    LP.reset_for_tests()


# ---------------------------------------------------------------------------------------------------- v3 / review 7
def test_review7_pred_holds_the_margin_in_force_so_an_overshoot_needed_margin_plus_over():
    """Review 7: margin 1000 MiB in force at plan time, the window overshot its price by 200 MiB: it needed 1200 -- the margin and the idle-decay floor
    are 1200, not 200 (the old reading would have let the idle decay fall to 200 and plan the same overshoot again)."""
    LP.reset_for_tests()
    LP._LEARN["margin_bytes"] = 1000 * MIB
    LP.learn(3000 * MIB, 3200 * MIB, 9000 * MIB, 400 * MIB, margin_at_plan=1000 * MIB)
    assert LP._LEARN["margin_bytes"] == 1200 * MIB and LP._LEARN["over_floor"] == 1200 * MIB
    for _ in range(LP.MARGIN_DECAY_PASSES * 4):
        LP.pass_done()
    assert LP._LEARN["margin_bytes"] == 1200 * MIB  # the idle decay stops at the need
    LP.reset_for_tests()
    LP.learn(3000 * MIB, 3200 * MIB, 9000 * MIB, 400 * MIB)  # no margin_at_plan: the old reading (over alone)
    assert LP._LEARN["margin_bytes"] == 200 * MIB


def test_review7_the_window_records_the_margin_it_was_priced_with_and_collect_learns_margin_plus_over(fit, monkeypatch):
    f = _w230(fit, monkeypatch)
    f._avail = 14000 * MIB
    LP._LEARN["margin_bytes"] = 1000 * MIB
    w = f.virtual_window(3584, 183323, False)
    assert w > 3584 and f._vw["margin"] == 1000 * MIB
    vw = dict(f._vw)
    a0 = 30000 * MIB
    f.note_forward(8, w)
    f._watch = None
    f._last = (w, a0, 7)
    f._res0, f._free0 = a0 + 4292 * MIB, 3000 * MIB  # the card test: the reserved set grew by 100 MiB against 3000 MiB free -- no INTO step on top
    _Torch2.cuda.alloc_peak = a0 + vw["pred"] + vw["credit"] + 200 * MIB  # 200 MiB over a price that already held the 1000 MiB margin
    _Torch2.cuda.res_peak = f._res0 + 100 * MIB
    assert f._collect(_Torch2, 8) is True
    assert LP.learn_state()["margin_bytes"] == 1200 * MIB and LP._LEARN["over_floor"] == 1200 * MIB
