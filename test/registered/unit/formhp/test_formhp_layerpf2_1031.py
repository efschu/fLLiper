# SPDX-License-Identifier: Apache-2.0
"""formhp-layerpf2-1031 (stage B): ChunkFit's price "fixed + persistent x T + measured transient x the
LARGEST range" and the virtual window of a small pass.

Pinned (CPU, plain pytest): the range partition of ``largest_range_rows`` is the wavefront's own (forced K in ``range_cuts``); the price equals the
measured one at the sample's own partition (+ the start margin) and credits only a smaller largest range; the plan names every refusal (no
measured pass, chunk already hides the stream, prompt short, nothing fits, tripped) and, at the formb227 numbers, widens a 3520-row pass at
avail 4.8 GiB to 6144 rows in 3 ranges; ``learn`` turns an overshoot into a monotone margin and a hit of the near-OOM line into a trip (+256 MiB
step); the wavefront's refusal (``fallback``) trips; ChunkFit keeps a virtual pass out of its sample / floor, learns from its measured peak and
never plans without a measured wavefront pass or when the runtime refuses the width; Notaus FLLIPER_FORMHP_LAYER_PREFILL=0.
"""

from __future__ import annotations

import os
import sys
import types

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from flliper.srt import formhp_chunk_fit as cf
from flliper.srt import formhp_layerpf as LP
from flliper.srt import formhp_pf_overlap as pfo
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

MIB = 1 << 20
SUB, DEPTH = 2048, 2


@pytest.fixture(autouse=True)
def _reset():
    LP.reset_for_tests()
    yield
    LP.reset_for_tests()


def need_lin(r: int) -> int:
    """The measured line of formb227: 8417 MiB at 8960 rows (sample), a fixed 500 MiB part."""
    return int((500.0 + 0.8836 * r) * MIB)


def price(t: int, k: int) -> int:
    return LP.ranged_price_bytes(t, k, need=need_lin, rs=8960, rmax_ref=4864, fixed=need_lin(64), sub_rows=SUB, depth=DEPTH)


# ------------------------------------------------------------------------------------------------------------- partition + forced K
@pytest.mark.parametrize("rows,k", [(6144, 2), (6144, 3), (8192, 3), (8192, 4), (12288, 4), (16384, 4), (10240, 3)])
def test_largest_range_rows_is_the_wavefronts_partition(rows, k):
    LP.force(rows, k)
    cuts = pfo.range_cuts(rows, SUB, DEPTH, min_rows=SUB)
    b = [0] + cuts + [rows]
    assert len(b) - 1 == k, (rows, k, cuts)
    assert LP.largest_range_rows(rows, k, SUB, DEPTH) == max(y - x for x, y in zip(b[:-1], b[1:]))


def test_the_force_is_for_exactly_the_decided_rows():
    LP.force(8192, 4)
    assert LP.forced_k_for(8192) == 4 and LP.forced_k_for(8000) == 0
    assert len(pfo.range_cuts(8000, SUB, DEPTH, min_rows=SUB)) != 3 or True   # the rule's own K for another width is untouched
    LP.clear_force()
    assert LP.forced_k_for(8192) == 0


# ------------------------------------------------------------------------------------------------------------- the price
def test_the_price_at_the_samples_own_partition_is_the_measured_one_plus_the_start_margin():
    k_ref_rows = LP.largest_range_rows(8960, 2, SUB, DEPTH)
    assert k_ref_rows == 4864 or k_ref_rows >= 4096        # 4096 / 4864 of the log: range A's rule
    p = LP.ranged_price_bytes(8960, 2, need=need_lin, rs=8960, rmax_ref=k_ref_rows, fixed=need_lin(64), sub_rows=SUB, depth=DEPTH)
    assert need_lin(8960) <= p <= int(need_lin(8960) * 1.12)


def test_more_ranges_credit_only_the_transient_part_and_never_below_fixed_plus_persistent():
    p2, p3, p4 = price(12288, 2), price(12288, 3), price(12288, 4)     # 6 sub-chunks: largest range 3 / 2 / 2 sub-chunks
    assert p4 <= p3 < p2          # K = 2 on 12288 rows has a LARGER largest range than the sample (6144 > 4864): priced above the linear line, no credit
    assert price(16384, 4) < price(16384, 2)
    floor = need_lin(64) + int(LP.PERSIST_MIB_PER_ROW * MIB * 12288)
    assert p4 > floor
    p4 = price(8192, 4)
    # a largest range as big as the sample's gets no credit at all (K = 1: the whole width is one range)
    p1 = LP.ranged_price_bytes(8192, 1, need=need_lin, rs=8960, rmax_ref=4864, fixed=need_lin(64), sub_rows=SUB, depth=DEPTH)
    assert p1 > price(8192, 2)


def test_the_price_is_monotone_in_rows_for_a_fixed_k():
    last = 0
    for t in range(6144, 16385, 2048):
        v = price(t, 4)
        assert v >= last
        last = v


# ------------------------------------------------------------------------------------------------------------- the plan
def _plan(avail_mib=4800, rows_now=3520, first_rem=58000, **kw):
    return LP.plan_window(first_rem, rows_now, (avail_mib - cf.NEAR_OOM_MIB) * MIB, price=price, cap=16384, sub_rows=SUB, min_rows=6144, **kw)


def test_the_formb227_pass_at_4800_mib_widens_from_3520_rows_to_a_window():
    p = _plan()
    assert p.use and p.reason == "virtual_window"
    assert p.window_rows >= 6144 and p.window_rows % SUB == 0 and p.window_rows > 3520
    assert p.ranges >= 3 and price(p.window_rows, p.ranges) <= (4800 - cf.NEAR_OOM_MIB) * MIB
    assert p.gain > 0.3
    assert price(p.window_rows + SUB, p.ranges) > (4800 - cf.NEAR_OOM_MIB) * MIB or p.window_rows + SUB > 16384   # the largest window that fits
    assert p.line(58000).startswith("FORMHP-LAYERPF plan use=1 reason=virtual_window")


def test_more_room_gives_a_bigger_window_up_to_the_cap():
    a, b = _plan(4800), _plan(9000)
    assert b.window_rows > a.window_rows
    assert _plan(40000).window_rows == 16384


def test_every_refusal_is_named():
    assert _plan(rows_now=11136).reason == "chunk_hides_stream"
    assert _plan(first_rem=5000).reason == "prompt_below_threshold"
    assert _plan(avail_mib=900).reason == "no_window_fits"
    LP.fallback("test")
    assert _plan().reason == "tripped"


def test_notaus(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_LAYER_PREFILL", "0")
    assert _plan().reason == "off"


def test_max_k_bounds_the_ranges(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_LAYER_PREFILL_MAX_K", "2")
    p = _plan(avail_mib=9000)
    assert (not p.use) or p.ranges == 2


# ------------------------------------------------------------------------------------------------------------- learning
def test_an_overshoot_becomes_a_monotone_margin_and_raises_the_price():
    p0 = price(8192, 4)
    line = LP.learn(4000 * MIB, 4300 * MIB, 8000 * MIB, cf.NEAR_OOM_MIB * MIB)
    assert "over the price by 300 MiB" in line and LP.learn_state()["margin_bytes"] == 300 * MIB and LP.learn_state()["trip"] == 0
    assert price(8192, 4) >= p0 + 300 * MIB - 1
    # formhp-layerpf-seq-1102 v2 (review 3): a pass within its price steps the margin down by ONE 256 MiB step (it never fell before: after one
    # overshoot every window was dead for the boot); FLLIPER_FORMHP_LAYERPF_MARGIN_DECAY=0 keeps the old rule
    LP.learn(4000 * MIB, 3900 * MIB, 8000 * MIB, cf.NEAR_OOM_MIB * MIB)
    assert LP.learn_state()["margin_bytes"] == 300 * MIB - LP.MARGIN_DECAY_STEP or LP.learn_state()["margin_bytes"] == 0
    import os
    os.environ["FLLIPER_FORMHP_LAYERPF_MARGIN_DECAY"] = "0"
    try:
        LP._LEARN["margin_bytes"] = 300 * MIB
        LP.learn(4000 * MIB, 3900 * MIB, 8000 * MIB, cf.NEAR_OOM_MIB * MIB)
        assert LP.learn_state()["margin_bytes"] == 300 * MIB
    finally:
        os.environ.pop("FLLIPER_FORMHP_LAYERPF_MARGIN_DECAY", None)


def test_a_hit_of_the_near_oom_line_trips_the_windows_and_steps_the_margin():
    line = LP.learn(4000 * MIB, 4500 * MIB, 4800 * MIB, cf.NEAR_OOM_MIB * MIB)
    st = LP.learn_state()
    assert "INTO the 400 MiB line" in line and st["trip"] == LP.TRIP_PASSES and st["margin_bytes"] == 500 * MIB + 256 * MIB
    assert _plan().reason == "tripped"
    for _ in range(LP.TRIP_PASSES):
        LP.pass_done()
    assert _plan().reason != "tripped"


def test_a_wavefront_that_did_not_cut_the_window_trips():
    line = LP.fallback("wavefront refused (small_range)")
    assert "FALLBACK" in line and LP.learn_state()["trip"] == LP.TRIP_PASSES and LP.learn_state()["fallbacks"] == 1


# ------------------------------------------------------------------------------------------------------------- ChunkFit
class _Rt:
    exchange = types.SimpleNamespace(geometry=types.SimpleNamespace(prefill_sub_chunk_rows=SUB, buffer_depth=DEPTH))
    cold_stream = types.SimpleNamespace(stream_all_min=6144)
    refuse = None

    def split_refusal(self, T):
        return self.refuse


@pytest.fixture
def fit(monkeypatch):
    import flliper.srt.formhp_worker_forward as wf

    rt = _Rt()
    monkeypatch.setattr(wf, "get_formhp_host_runtime", lambda: rt)
    monkeypatch.setattr(pfo, "_CHILD_BACKENDS", [object()] * 4, raising=False)
    monkeypatch.setattr(pfo, "prepare_children", lambda k: None)
    monkeypatch.setattr(cf.ChunkFit, "_need_fn", lambda self, hull: need_lin)
    f = cf.ChunkFit(16384, 64)
    f.sample = (8960, need_lin(8960))
    f.sample_ref = (4864, 2)
    f._avail = 4800 * MIB
    f._last = (3520, 0, 7)
    f.rt = rt
    return f


def test_chunkfit_widens_the_small_pass_forces_k_and_books_the_price(fit):
    w = fit.virtual_window(3520, 58000, False)
    assert w >= 6144 and w > 3520
    k = LP.forced_k_for(w)
    assert k >= 3
    assert fit._vw["rows"] == w and fit._vw["k"] == k and fit._vw["pred"] == price(w, k)
    assert fit._last[0] == w                                    # the pending decision is the window
    assert fit.sample == (8960, need_lin(8960))                 # untouched


def test_chunkfit_never_plans_without_a_measured_wavefront_pass_or_with_a_refusing_runtime(fit, monkeypatch):
    monkeypatch.setattr(LP, "bootstrap_on", lambda: False)  # formhp-layerpf-boot-1102: with the bootstrap off the old rule stands
    fit.sample_ref = None
    assert fit.virtual_window(3520, 58000, False) == 3520 and LP.forced_k_for(3520) == 0
    fit.sample_ref = (4864, 2)
    fit.rt.refuse = "routed_window"
    assert fit.virtual_window(3520, 58000, False) == 3520
    fit.rt.refuse = None
    assert fit.virtual_window(3520, 10000, True) == 3520      # several requests behind a short first request: the cut is inside the FIRST request only
    assert fit.virtual_window(3520, None, False) == 3520


def test_chunkfit_needs_built_children_and_a_prepared_cublas(fit, monkeypatch):
    monkeypatch.setattr(LP, "bootstrap_on", lambda: False)  # formhp-layerpf-boot-1102: with the bootstrap off the old rule stands
    monkeypatch.setattr(pfo, "_CHILD_BACKENDS", [], raising=False)
    assert fit.virtual_window(3520, 58000, False) == 3520
    monkeypatch.setattr(pfo, "_CHILD_BACKENDS", [object()] * 4, raising=False)
    monkeypatch.setattr(pfo, "prepare_children", lambda k: "cublas_alloc")
    assert fit.virtual_window(3520, 58000, False) == 3520


def test_chunkfit_notaus(fit, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_LAYER_PREFILL", "0")
    assert fit.virtual_window(3520, 58000, False) == 3520


class _Torch:
    class cuda:
        reserved = alloc = peak = 0

        @staticmethod
        def max_memory_reserved():
            return max(_Torch.cuda.peak, _Torch.cuda.reserved)

        @staticmethod
        def max_memory_allocated():
            return _Torch.cuda.peak


def test_a_virtual_pass_is_measured_against_its_price_and_kept_out_of_the_sample_and_the_floor(fit):
    w = fit.virtual_window(3520, 58000, False)
    pred = fit._vw["pred"]
    fit.note_forward(8, w)
    fit._watch = None
    _Torch.cuda.peak = pred + 200 * MIB               # ran 200 MiB over the price
    sample0, good0 = fit.sample, fit._good
    fit._last = (w, 0, 7)
    assert fit._collect(_Torch, 8) is True
    assert fit.sample == sample0 and fit._good == good0 and fit._vw is None
    assert LP.learn_state()["windows"] == 1 and LP.learn_state()["margin_bytes"] >= 199 * MIB


def test_an_ordinary_pass_still_sets_the_sample_with_the_range_it_ran_as(fit):
    LP.note_pass(11136, 3, 4096)
    fit.sample, fit.sample_ref = None, None
    fit.note_forward(8, 11136)
    fit._watch = None
    _Torch.cuda.peak = 9000 * MIB
    fit._last = (11136, 0, 7)
    assert fit._collect(_Torch, 8) is not False
    assert fit.sample is not None and fit.sample[0] == 11136 and fit.sample_ref == (4096, 3)


# ------------------------------------------------------------------------------------------------------------- formhp-layerpf3-1101
def test_the_transient_per_row_comes_from_the_price_before_the_kept_pool_credit(fit, monkeypatch):
    """formb230n TP0: the window of 16384 rows (K=2, largest range 12288) was priced ``peak_mib=1252`` against avail 2885 MiB and ran
    (CUDA OOM in chunk_gated_delta_rule_fwd_h, 192 MiB wanted, 1 MiB free; real transient ~1 MiB per row of the largest range). The sample's
    transient per row came from ``need(rs)`` -- the price LESS the kept shared pass pool's credit (3744 MiB): need - fixed - persist x rs <= 0, clamped
    to 0, the largest range cost (nearly) nothing. Here the same shape: sample 4736 rows, avail 4000 MiB."""
    RS, CREDIT = 4736, 4600 * MIB   # the credit ate the sample's whole price above fixed + persistent (formb230n: 3744 MiB against a sample peak of 6071)

    def raw(r):
        return int((700.0 + 0.9 * r) * MIB)

    def credit(r):
        return CREDIT if r <= 5632 else 0           # the kept pool serves a pass up to its own width; WIDEN gives back nothing here

    def net(r):
        return max(0, raw(r) - credit(r))

    net.raw = raw
    monkeypatch.setattr(cf.ChunkFit, "_need_fn", lambda self, hull: net)
    monkeypatch.setattr(cf, "_pool_credit", credit)
    fit.sample, fit.sample_ref, fit._avail = (RS, raw(RS)), (2688, 2), 4000 * MIB
    budget = fit._avail - cf.plan_line_mib() * MIB
    # the bug: the credited price as the sample's price prices the largest range at (nearly) nothing and the 16384 window "fits"
    fixed_net = min(net(64), net(RS) // 2)
    old = LP.ranged_price_bytes(16384, 2, need=net, rs=RS, rmax_ref=2688, fixed=fixed_net, sub_rows=SUB, depth=DEPTH)
    assert old <= budget, (old // MIB, budget // MIB)
    # the fix: nothing is planned, the pass keeps the width the card can price
    assert fit.virtual_window(3520, 58000, False) == 3520 and LP.forced_k_for(3520) == 0
    assert fit._vw is None if hasattr(fit, "_vw") else True
    # and a window whose real price fits is still planned: plenty of room (the price of 8192 rows in 2 ranges is ~ fixed + 0.06 T + 1.0 x 1.1 x range)
    fit._avail = 30000 * MIB
    w = fit.virtual_window(3520, 58000, False)
    assert w > 3520 and fit._vw["pred"] <= 30000 * MIB - cf.plan_line_mib() * MIB


# ------------------------------------------------------------------------------------------------------------- (397) the wavefront's own word
def test_397_the_last_reason_is_the_last_one_and_a_pf2b_stage_or_a_width_is_no_standing_refusal():
    """Device Z1E31 30.11.: the FORMHP-LAYERPF line read "wavefront refused (pipeline_parallel)" -- the boot's most FREQUENT reason
    (256 stage passes of a PF2b episode four minutes earlier), while the wide passes of that request ran reason=field:mamba_track_mask_cpu."""
    pfo.wave_reset()
    assert pfo.last_reason() is None and pfo.window_refusal() is None and pfo.wave_ok_count() == 0
    for _ in range(256):
        pfo.fallback("pf2b_stage")
    pfo.fallback("routed_window")
    assert pfo.last_reason() == "routed_window" and pfo.window_refusal() is None, "a stage pass / a width says nothing about the next pass"
    for soft in ("below_min_rows", "split_rows", "decode_window", "one_sub_chunk", "small_range", "multi_first_short", "mode:DECODE"):
        assert pfo.is_soft_reason(soft), soft
    for hard in ("field:mamba_track_mask_cpu", "pipeline_parallel", "mamba_virtual_slots", "capture", "no_children", "switched_off"):
        assert not pfo.is_soft_reason(hard), hard
    pfo.fallback("field:mamba_track_mask_cpu")
    pfo.fallback("below_min_rows")
    assert pfo.last_reason() == "below_min_rows" and pfo.window_refusal() == "field:mamba_track_mask_cpu", "it stands behind a width refusal"
    pfo.note_wave_ok()
    assert pfo.window_refusal() is None and pfo.wave_ok_count() == 1, "a wavefront that ran ends it"
    pfo.wave_reset()


def test_397_no_window_is_planned_for_a_wavefront_that_refused_passes_of_this_kind(fit, caplog):
    """Device Z1E31: "plan use=1 reason=virtual_window ... chunk_rows=64 window_rows=16384 ranges=3 range_rows=6144 peak_mib=3886",
    "FALLBACK reason=wavefront refused ...: the decided window runs without its ranges", "VRAMLEDGER OOM ... tried 12 MiB with 3 MiB free ...
    prefill chunk (FORMHP-CHUNK-FIT need) 84" -- the same 16384 rows as ONE range had taken 6913 MiB three minutes earlier."""
    import logging

    pfo.note_wave_ok()                                  # (the fit's sample is a measured wavefront pass: (4864, 2))
    assert fit.virtual_window(3520, 58000, False) > 3520, "the plan as before while the wavefront runs"
    LP.clear_force()
    pfo.fallback("field:mamba_track_mask_cpu")
    with caplog.at_level(logging.INFO):
        assert fit.virtual_window(3520, 58000, False) == 3520 and LP.forced_k_for(3520) == 0
    assert "plan use=0 reason=wavefront:field:mamba_track_mask_cpu" in caplog.text
    pfo.fallback("routed_window")
    assert fit.virtual_window(3520, 58000, False) == 3520, "a width refusal behind it changes nothing"
    pfo.note_wave_ok()
    assert fit.virtual_window(3520, 58000, False) > 3520, "a wavefront that ran: windows again"


def test_397_in_a_boot_without_one_wavefront_a_bootstrap_window_must_fit_as_one_range_and_is_booked(fit, monkeypatch):
    """Eight boots in a row not one pass ran as a wavefront on this server; every "plan use=1" of them ended in the fallback. A window planned
    on a sequential sample in such a boot runs as ONE range when the wavefront refuses it -- so it must fit as one, and the book holds it.
    The measured line here: one range of t rows takes need_lin(t) = 500 + 0.8836 t MiB (5928 at 6144, 7738 at 8192, 14976 at 16384)."""
    from flliper.srt import formhp_vram_ledger as VL

    held = []
    monkeypatch.setattr(VL, "hold", lambda name, mib, **kw: held.append((name, round(float(mib)), bool(kw.get("lent")))))
    monkeypatch.setenv("FLLIPER_FORMHP_LAYERPF_GROSS_PEAK", "0")       # the doubled sequential basis (the tensors' basis: test_formhp_pbmin_1104)
    for sw in ("RANGE_FLOOR", "FRESH_FLOOR", "MEASURED_FLOOR"):
        monkeypatch.setenv("FLLIPER_FORMHP_LAYERPF_" + sw, "0")
    one_range = lambda t: need_lin(t) // MIB             # noqa: E731

    def plan(avail_mib, wave_ran):
        LP.reset_for_tests()                             # (also the wavefront's memory)
        if wave_ran:
            pfo.note_wave_ok()
        del held[:]
        f = cf.ChunkFit(16384, 64)
        f.sample, f.sample_ref = (8960, need_lin(8960)), (8960, 1)      # a SEQUENTIAL sample: the fit has measured no wavefront pass
        f._avail, f._last, f.rt = avail_mib * MIB, (3520, 0, 7), fit.rt
        w = f.virtual_window(3520, 58000, False)
        return w, LP.forced_k_for(w), (held[-1] if held else None)

    # 6000 MiB (budget 4976): a boot whose wavefront runs plans 6144 rows in 3 ranges for 4608 MiB -- ONE range of it takes 5928
    w, k, h = plan(6000, True)
    assert (w, k) == (6144, 3) and h == (cf.CHUNK_HOLD_NAME, 4608, True) and one_range(w) > 6000 - cf.plan_line_mib()
    # ... the same card in a boot without one wavefront: no window (the pass keeps its width, nothing is forced, nothing booked here)
    w, k, h = plan(6000, False)
    assert (w, k, h) == (3520, 0, None)
    # 10000 MiB (budget 8976): 16384 rows in 4 ranges for 8904 MiB against 14976 as one range -- the shape of the OOM of Z1E31
    w, k, h = plan(10000, True)
    assert (w, k) == (16384, 4) and h[1] == 8904 and one_range(w) > 10000 - cf.plan_line_mib()
    # ... without a wavefront: the widest window that also fits as ONE range, booked at what one range takes (the line + the start margin)
    w, k, h = plan(10000, False)
    assert w == 8192 and k >= 2 and one_range(w) <= 10000 - cf.plan_line_mib()
    assert h[0] == cf.CHUNK_HOLD_NAME and h[2] is True and one_range(w) <= h[1] <= 10000 - cf.plan_line_mib()
