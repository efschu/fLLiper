# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2-1107 PF2a: the prefill as a micro-batch pipeline WITHOUT a VRAM lease -- CPU only, plain pytest.

Pinned: the cost model prices the lease (stream it causes, refill, regrow, cold decode) and the pipeline decision is asked BEFORE the lease; a
chosen pipeline caps the room to the FIXED give (2 GiB) in ``ChunkFit.room``; the scheduler hook asks in that order and falls back to the lease when
the wavefront finds no window; the x4 V100 takes compact prefill rows; FEATURE-EFFECT pf2-prefill (ON line, tok/s per size class vs the Soll, HARM on
a fallback); the standard instruments (PREFILLCLOCK / PFPY) still write on the new path (mutant: the PF2 hook gone -> red).
"""
from __future__ import annotations

import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest

from flliper.srt import formhp_chunk_fit as cf
from flliper.srt import formhp_layerpf as LP
from flliper.srt import formhp_topology as topo
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

MIB = 1 << 20


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    for k in ("FLLIPER_FORMHP_PF1_RING", "FLLIPER_FORMHP_PF2", "FLLIPER_FORMHP_PF2_GIVE_MIB", "FLLIPER_FORMHP_LAYER_PREFILL", "FLLIPER_FORMHP_PF2_X4_PREFILL"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(LP, "learned_model", lambda: None)
    LP._LEARN["trip"] = 0
    yield
    LP._LEARN["trip"] = 0


# ---------------------------------------------------------------------------------------------------------------------- the cost model
def test_the_lease_price_comes_from_the_planned_lease_and_the_measured_uplink():
    base = LP.lease_price_ms()                      # no planned size: the 230v5k lease itself
    assert base > 389.0 + 150.0 + 500.0             # refill + regrow + the 12.8 GiB stream at ~24 GB/s (~570 ms)
    assert LP.lease_price_ms(decode_live=True) == pytest.approx(base + LP.DEFAULT_LEASE_COLD_DECODE_MS)
    # A3: derived from the lease the room would take -- a small lease (the 3-card form) is priced small, the reference lease as the constants
    ref = LP.lease_price_ms(lease_bytes=int(LP.LEASE_REF_GIB * LP.GIB))
    assert ref == pytest.approx(base, rel=1e-6)
    small = LP.lease_price_ms(lease_bytes=1 << 30)
    assert small == pytest.approx(base / LP.LEASE_REF_GIB, rel=1e-6) and small < 0.1 * base
    slow = LP.lease_price_ms(LP.CostModel(uplink_gbps=12.0), lease_bytes=int(4 * LP.GIB))
    fast = LP.lease_price_ms(LP.CostModel(uplink_gbps=24.0), lease_bytes=int(4 * LP.GIB))
    assert slow > fast                              # the measured uplink prices the stream the lease causes


def test_a_small_lease_does_not_tip_the_form_onto_the_pipeline():
    v = LP.pipeline_decide(16000, 2300, 16000, window_cap=16384, lease_bytes=300 * MIB)
    assert not v.use and v.reason == "gain_below_min"      # 3-card form: a 300 MiB lease is cheaper than a stream-all pipeline
    big = LP.pipeline_decide(16000, 2300, 16000, window_cap=16384, lease_bytes=11959 * MIB)
    assert big.use and big.lease_gib == pytest.approx(11959 / 1024, rel=1e-6)


def test_a_gain_predicted_from_this_boots_own_rounds_counts_from_zero_on():
    """qwen-uebertrag-1223: on another boot's constants the prediction may be off by the guess; fitted to this one's rounds nothing is asked beyond a gain."""
    const, fit = LP.CostModel(), LP.CostModel(knee_rows=LP.CostModel().threshold_rows())
    assert (LP.gain_needed(const, LP.MIN_GAIN), LP.gain_needed(fit, LP.MIN_GAIN)) == (LP.MIN_GAIN, 0.0)
    lo, hi = 300, 11959                                                                                        # the lease in MiB at which the pipeline breaks even
    while hi - lo > 1:
        mid = (lo + hi) // 2
        v = LP.pipeline_decide(16000, 2300, 16000, window_cap=16384, lease_bytes=mid * MIB, model=const)
        lo, hi = (lo, mid) if v.gain > 0 else (mid, hi)
    kw = dict(window_cap=16384, lease_bytes=(hi + 40) * MIB)
    a, b = LP.pipeline_decide(16000, 2300, 16000, model=const, **kw), LP.pipeline_decide(16000, 2300, 16000, model=fit, **kw)
    assert 0 < a.gain < LP.PIPE_MIN_GAIN and not a.use and a.reason == "gain_below_min"
    assert 0 < b.gain < LP.PIPE_MIN_GAIN and b.use and b.reason == "pipeline_beats_lease"
    c = LP.pipeline_decide(16000, 2300, 16000, window_cap=16384, lease_bytes=(lo - 40) * MIB, model=fit)
    assert c.gain < 0 and not c.use


def test_the_virtual_window_counts_any_gain_on_a_fitted_model():
    const = LP.CostModel(per_row_ms=0.2, fixed_ms=78.0)
    ts = const.threshold_rows()
    fit = LP.CostModel(per_row_ms=0.2, fixed_ms=78.0, knee_rows=ts)
    small = 0
    for rem in range(ts, 6 * ts, 448):
        for rows in range(ts - 64, 3000, -192):
            a, b = (LP.plan_window(rem, rows, int((ts + 600) * MIB), price=lambda t, k: t * MIB, cap=16384, sub_rows=64, min_rows=ts, model=m, kmax=2) for m in (const, fit))
            assert abs(a.gain - b.gain) < 1e-3 and b.use is (b.gain > 0)
            if 0 < b.gain < LP.MIN_GAIN:
                small += 1
                assert not a.use and a.reason == "gain_below_min"
    assert small > 3


def test_the_pipeline_is_priced_with_its_stream_floor_and_names_the_streamed_bytes():
    """A2 review: a window is >= stream_all_min rows = a STREAM-ALL pass; the CPU-tier experts stream to the 5090 once per window."""
    m = LP.CostModel()
    assert LP.pipeline_prompt_ms(m, 16384, 8192) == pytest.approx(m.prompt_ms(16384, 8192))
    assert LP.pipeline_prompt_ms(m, 3000, 4096) == pytest.approx(m.wall_ms(3000))  # the floor stays
    v = LP.pipeline_decide(16384, 2300, 16384, window_cap=16384, stream_min=6144, stream_gib_window=1.9, lease_bytes=11959 * MIB)
    assert v.use and v.window_rows >= 6144 and v.windows == -(-16384 // v.window_rows)
    assert v.stream_gib == pytest.approx(v.windows * 1.9)
    assert "STREAM-ALL" in v.line(16384) and "GiB of CPU-tier experts streamed" in v.line(16384)
    # the wavefront refuses a window under stream_all_min (routed_window): a cap below it is no pipeline
    assert LP.pipeline_decide(16384, 2300, 4096, window_cap=4096, stream_min=6144, lease_bytes=11959 * MIB).reason == "window_cap_below_stream_min"


def test_pf1_gate_binds_the_pipeline_to_the_ring(monkeypatch):
    from flliper.srt.layers.moe import formhp_v100_host as vh

    st = dict(vh.PF1_STATS)
    try:
        vh.PF1_STATS.update(routes=0, ring_flags=0, fallback_flags=0)
        LP._PF1_SEEN["fallback_flags"] = 0
        assert LP.pf1_gate() is None                       # no V100 route (3-card form)
        vh.PF1_STATS.update(routes=1, ring_flags=500, fallback_flags=0)
        assert LP.pf1_gate() is None and LP.pipeline_decide(16000, 2300, 16000, window_cap=16384, lease_bytes=11959 * MIB).use
        vh.PF1_STATS.update(fallback_flags=3)              # host-synchronous flags since the last look
        v = LP.pipeline_decide(16000, 2300, 16000, window_cap=16384, lease_bytes=11959 * MIB)
        assert not v.use and v.reason == "pf1_ring_fallback"
        assert LP.pf1_gate() is None                       # no new fallback since: an early one does not taint the boot
        vh.PF1_STATS.update(ring_flags=0)
        assert LP.pf1_gate() == "pf1_ring_never_carried"
        vh.PF1_STATS.update(ring_flags=10, fallback_flags=3)
        monkeypatch.setenv("FLLIPER_FORMHP_PF1_RING", "0")
        assert LP.pf1_gate() == "pf1_ring_off"
    finally:
        vh.PF1_STATS.update(st)
        LP._PF1_SEEN["fallback_flags"] = 0


def test_a_long_prompt_that_fits_only_a_small_chunk_without_the_lease_takes_the_pipeline():
    v = LP.pipeline_decide(16000, 2300, 16000, window_cap=16384, lease_bytes=11959 * MIB)
    assert v.use and v.reason == "pipeline_beats_lease" and v.gain >= LP.PIPE_MIN_GAIN
    assert v.give_mib == 2048 and v.lease_ms > v.pipe_ms
    assert "FORMHP-PF2 plan use=1" in v.line(16000) and "give_mib=2048" in v.line(16000)


@pytest.mark.parametrize("rest,nolease,why", [
    (16000, 9000, "fits_without_lease"),            # the chunk already hides the stream (rows >= T*)
    (5000, 1500, "prompt_below_threshold"),         # a short prompt: no pipeline
    (7000, 1500, "prompt_below_threshold"),         # a short prompt: no pipeline
])
def test_pipeline_refusals_are_named(rest, nolease, why):
    v = LP.pipeline_decide(rest, nolease, min(rest, 16384), window_cap=16384)
    assert not v.use and v.reason == why


def test_switch_off_tripped_and_no_fixed_room(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PF2", "0")
    assert LP.pipeline_decide(16000, 2300, 16000, window_cap=16384).reason == "off"
    monkeypatch.delenv("FLLIPER_FORMHP_PF2")
    LP._LEARN["trip"] = 3
    assert LP.pipeline_decide(16000, 2300, 16000, window_cap=16384).reason == "tripped"
    LP._LEARN["trip"] = 0
    monkeypatch.setenv("FLLIPER_FORMHP_PF2_GIVE_MIB", "0")
    assert LP.pipeline_decide(16000, 2300, 16000, window_cap=16384).reason == "no_fixed_room"


# ---------------------------------------------------------------------------------------------------------------------- ChunkFit
def _lend(cap_bytes):
    from flliper.srt import formhp_kv_elastic as KE

    calls = []

    class Ex:
        transient = 0
        k = 124
        arena = types.SimpleNamespace(mapped=lambda k: 40000 * MIB, slots_boot=132)

        def set_transient(self, n):
            calls.append(n // MIB)
            self.transient = n

    ex = Ex()
    old = KE.installed
    KE.installed = lambda: ex
    try:
        fit = cf.ChunkFit(16384, 64)
        fit.pipeline_cap_bytes = cap_bytes
        fit._avail = 3000 * MIB
        fit.room(64, 90000)
    finally:
        KE.installed = old
    return fit, calls


def test_the_room_is_capped_to_the_fixed_give_when_a_pipeline_was_decided(monkeypatch):
    from flliper.srt import formhp_chunk_fit as cf2

    monkeypatch.setattr(cf2, "plan_need_bytes", lambda rows: int((1000 + 0.36 * rows) * MIB))
    _f0, free_calls = _lend(None)
    assert free_calls and free_calls[-1] > 2048  # the lease as before: far beyond 2 GiB
    f1, calls = _lend(2048 * MIB)
    assert calls and calls[-1] <= 2048 and f1.pipeline_capped >= 1


def test_pipeline_decide_sets_and_clears_the_cap_and_logs_once(caplog):
    import logging

    fit = cf.ChunkFit(16384, 64)
    with caplog.at_level(logging.INFO):
        v = fit.pipeline_decide(2300, 16000, False, False)
        fit.pipeline_decide(2300, 16000, False, False)
    assert v.use and fit.pipeline_cap_bytes == 2048 * MIB
    assert len([r for r in caplog.records if "FORMHP-PF2 plan" in r.getMessage()]) == 1
    v2 = fit.pipeline_decide(9000, 16000, False, False)  # fits without the lease: the cap is gone again
    assert not v2.use and fit.pipeline_cap_bytes is None
    assert fit.pipeline_decide(2300, 16000, True, False).reason == "several_requests" and fit.pipeline_cap_bytes is None
    assert fit.pipeline_decide(2300, None, False, False) is None


# ---------------------------------------------------------------------------------------------------------------------- the hook order
def test_the_scheduler_hook_asks_before_the_room_and_falls_back_to_the_lease():
    import inspect

    from flliper.srt import formhp_scheduler_hooks as hooks

    src = inspect.getsource(hooks)
    i_dec, i_room = src.index("_pf2d(chunked_prefill_size, _first_rem, _more"), src.index("fit.room(chunked_prefill_size, _rem, decoding=_dec")
    assert i_dec < i_room  # the pipeline decision BEFORE the lease
    assert "FORMHP-PF2 FALLBACK reason=no_window_in_fixed_room" in src and "fit.pipeline_cap_bytes = None" in src


# ---------------------------------------------------------------------------------------------------------------------- the x4 V100
def test_the_x4_card_takes_compact_prefill_rows_by_default(monkeypatch):
    s = ("name=3080a,link=20,prefill=1;name=3080b,link=20,prefill=1;name=v100a,kernel=sm70_nvfp4_fp16,dtype=fp16,link=11.1,prefill=1,bdf=0000:14:00.0;"
         "name=v100b,kernel=sm70_nvfp4_fp16,dtype=fp16,link=3.3,prefill=0,bdf=0000:11:00.0")
    monkeypatch.setenv(topo.PEER_CARDS_ENV, s)
    cards = topo.peer_cards_from_env(4)
    assert [c.prefill for c in cards] == [True, True, True, True] and cards[3].prefill_rows == "compact" and not cards[3].pull
    assert cards[2].prefill_rows == "" and topo.prefill_mirrors(cards) == {}  # nothing is mirrored any more
    monkeypatch.setenv("FLLIPER_FORMHP_PF2_X4_PREFILL", "0")
    assert [c.prefill for c in topo.peer_cards_from_env(4)] == [True, True, True, False]  # the card string as written
    assert topo.parse_peer_cards(s, 4)[3].prefill is False  # the parser itself is unchanged


# ---------------------------------------------------------------------------------------------------------------------- FEATURE-EFFECT
@pytest.fixture
def _fe(monkeypatch):
    from flliper.srt import feature_effect as fe
    from flliper.srt import formhp_pf2_effect as fx

    monkeypatch.setenv(fx.ENV, "1")
    monkeypatch.setenv("FLLIPER_FEATURE_EFFECT", "1")
    t = {"now": 1000.0}
    monkeypatch.setattr(fe, "_clock", lambda: t["now"])
    fe.reset_for_tests()
    fx.reset_for_tests()
    fe.tick()
    yield fe, fx, t
    fe.reset_for_tests()


def _line(fe, fx, t):
    t["now"] += fe.window_s() + 1.0
    return [x for x in fe.tick() if f"name={fx.NAME} " in x]


def test_effect_judges_tok_s_per_size_class_against_the_soll(_fe, caplog):
    import logging

    fe, fx, t = _fe
    with caplog.at_level(logging.INFO):
        fx.note_decision(LP.PipelineVerdict(True, "pipeline_beats_lease", give_mib=2048))
    assert [r for r in caplog.records if r.getMessage().startswith("FORMHP-PF2 ON")]
    fx.note_pass_plan(4096, True)
    fx.note_round(role="host", tokens=11456, wall_ms=1900.0)  # 6029 tok/s in 8k-12k: above 5000
    fx.note_round(role="host", tokens=16384, wall_ms=1700.0)  # 9638 in 12k+: above 9000
    (ln,) = _line(fe, fx, t)
    assert "OK" in ln.upper() and "8k-12k[n=1" in ln and "12k+[n=1" in ln and "pipelined_passes=1" in ln and "leased_passes=1" in ln
    fx.note_pass_plan(4096, True)                              # fefix-1109: HARM needs a pipelined pass in the window (else NO_EFFECT)
    fx.note_round(role="host", tokens=16384, wall_ms=3756.0)  # the old 4.4k tok/s at 16k
    (ln,) = _line(fe, fx, t)
    assert "HARM" in ln.upper() and "12k+" in ln
    fx.note_pass_plan(4096, True)
    fx.note_round(role="host", tokens=16384, wall_ms=1700.0)   # a pipelined pass at 9.6k ...
    fx.note_fallback("no_window_in_fixed_room")                # ... and a fallback beside it
    (ln,) = _line(fe, fx, t)
    assert "HARM" in ln.upper() and "fallbacks=1" in ln


def test_effect_ignores_small_passes_and_non_host(_fe):
    fe, fx, t = _fe
    fx.note_round(role="host", tokens=2000, wall_ms=500.0)
    fx.note_round(role="peer", tokens=16000, wall_ms=100.0)
    assert not _line(fe, fx, t)


def test_pfpy_writes_the_effect_and_the_standard_line_still_comes(_fe):
    """The standard instrument runs on the new path: FORMHP-PFPY ends a round and feeds pf2-prefill; mutant 'hook gone' -> no line."""
    import inspect

    from flliper.srt import formhp_pfpy

    src = inspect.getsource(formhp_pfpy.PfPyClock.end)
    assert "formhp_pf2_effect" in src and "self.emit(line)" in src


# ---------------------------------------------------------------------------------------------------------------------- measured streamed bytes
def test_the_measured_streamed_gib_of_a_pipelined_pass_is_the_proof_line_and_judged(caplog):
    import logging

    from flliper.srt import feature_effect as fe2
    from flliper.srt import formhp_pf2_effect as fx2

    fe2.reset_for_tests()
    fe2._FEATURES.pop(fx2.NAME, None)
    fx2.reset_for_tests()
    try:
        with caplog.at_level(logging.INFO):
            fx2.note_pass_plan(8192, True)
            fx2.note_streamed(tokens=16384, cold_bytes=0, cold_experts=0)
            fx2.note_pass_plan(8192, False)               # a leased pass: not booked as pipelined
            fx2.note_streamed(tokens=16384, cold_bytes=5 << 30, cold_experts=900)
        lines = [m for m in caplog.messages if "FORMHP-PF2 pass" in m]
        assert len(lines) == 1 and "streamed_gib=0.00" in lines[0] and "MEASURED" in lines[0]
        with fe2._LOCK:
            fe2._merge_locked()
        status, why, extra = fx2._verdict(fe2._FEATURES[fx2.NAME], 60.0)
        assert "streamed_gib_measured[n=1" in extra and status != "HARM"
        fx2.note_pass_plan(8192, True)
        fx2.note_streamed(tokens=16384, cold_bytes=int(1.9 * (1 << 30)), cold_experts=690)   # the fixed room's displaced experts streamed
        fx2.note_pass_plan(8192, True)
        fx2.note_streamed(tokens=16384, cold_bytes=int(1.9 * (1 << 30)), cold_experts=690)
        with fe2._LOCK:
            fe2._merge_locked()
        status, why, extra = fx2._verdict(fe2._FEATURES[fx2.NAME], 60.0)
        assert status == "HARM" and "streamed experts" in why
    finally:
        fe2.reset_for_tests()
        fe2._FEATURES.pop(fx2.NAME, None)
        fx2.reset_for_tests()


def test_the_prefill_clock_hands_its_measured_cold_bytes_to_the_effect():
    import pathlib

    src = pathlib.Path(__import__("flliper.srt.layers.moe.formhp_cold_stream", fromlist=["x"]).__file__).read_text()
    # 7xc: f2gil-1109 (H4 order) put its own ``if self.rank == 0 and self._f2:`` block between the emit and the pf2 block -- anchor on the emit and the pf2 import instead
    i = src.index("self.emit(line)\n        if self.rank == 0")
    j = src.index("from flliper.srt import formhp_pf2_effect as _pf2fx", i)
    assert j - i < 700 and "note_streamed(tokens=int(self.tokens), cold_bytes=int(self.cold_bytes)" in src[j: j + 300]
