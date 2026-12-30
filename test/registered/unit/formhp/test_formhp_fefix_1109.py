# SPDX-License-Identifier: Apache-2.0
"""formhp-fefix-1109: three defects of the FEATURE-EFFECT framework (CPU, no GPU), found by the 09.11. instrument reviews V81 / V74.

1. The window gate of ``feature_effect.evaluate`` looked at ``samples['metric']`` and the counters only: v100-events books under ``ms:*`` /
   ``hold_age_s`` / ``withheld_total`` and never printed on the host.
2. ``active`` and the head's percentiles read ``metric`` only: pf2-prefill (``tok_s:*``) and v100-lane (``*_gbps:*``) showed active=0 p50=0.00 while working.
3. pf2-prefill (no pipelined pass) and control-shadow (no divergence) judged HARM although the triggering event did not occur: NO_EFFECT now.

Every test books through the instrument's own public hooks and reads the printed window line; the *_old_* tests replay the old behaviour (mutants) and
prove the fix is what makes the new assertions hold.
"""
from __future__ import annotations

import os
import re

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest

from flliper.srt import feature_effect as fe
from flliper.srt import formhp_pf2_effect as pf2
from flliper.srt import formhp_v100_events_effect as vev
from flliper.srt import formhp_v100_lane_effect as lane
from flliper.srt.layers.moe import formhp_control_shadow as cs
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

T = {"now": 1000.0}


@pytest.fixture(autouse=True)
def _fe(monkeypatch):
    monkeypatch.setenv("FLLIPER_FEATURE_EFFECT", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_PF2_EFFECT", "1")
    monkeypatch.delenv("FLLIPER_FORMHP_CONTROL_SHADOW", raising=False)
    T["now"] = 1000.0
    monkeypatch.setattr(fe, "_clock", lambda: T["now"])
    fe.reset_for_tests()
    pf2.reset_for_tests()
    fe.tick()
    yield
    fe.reset_for_tests()
    pf2.reset_for_tests()


def _line(name):
    T["now"] += fe.window_s() + 1.0
    out = [x for x in fe.tick() if f"name={name} " in x]
    assert len(out) <= 1
    return out[0] if out else None


def _f(line):
    """The line's fields; the FIRST occurrence of a key wins (the head's p50= / n= before the extras' own ``[n=.. p50=..]``)."""
    out = {}
    for k, v in re.findall(r"(\w+)=(\S+)", line):
        out.setdefault(k, v)
    return out


def _old_gate(monkeypatch):
    """The mutant: the framework's window gate as it was (only ``metric`` and the counters count as data)."""
    orig = fe.evaluate

    def old(f, win_s):
        if not f.samples.get("metric", []) and not f.counters:
            return None
        return orig(f, win_s)

    monkeypatch.setattr(fe, "evaluate", old)


def _old_head(monkeypatch):
    """The mutant: the head reads ``samples['metric']`` only (no named, no derived main key)."""
    monkeypatch.setattr(fe, "main_of", lambda f: (["metric"] if f.samples.get("metric") else [], f.samples.get("metric", []),
                                                  f.seen.get("metric", 0)))


# ------------------------------------------------------------------------------------------------------------------------------ 1. the gate
def test_v100_events_with_only_ms_samples_prints_a_line():
    for ms in (1.0, 2.0, 3.0):
        vev.note("host-reply", ms)
    for w in (2, 3, 2, 2):                                       # MORE bookings than the latencies: a derived main key would pick this one
        vev.withheld(w)
    ln = _line(vev.NAME)
    assert ln is not None, "a window with samples under ms:* only must print"
    f = _f(ln)
    assert f["active"] == "3" and f["n"] == "3" and f["p50"] == "2.00" and f["max"] == "3.00"   # the head = the ms:* latencies, not withheld_total
    assert "host-reply[n=3" in ln and f["verdict"] == "OK" and "nack_withheld_now=2" in ln and "nack_withheld_max=3" in ln


def test_v100_events_hold_age_only_window_prints():
    vev.hold_age(12.0)
    ln = _line(vev.NAME)
    assert ln is not None and "hold_age_p50_s=12.0" in ln
    assert _f(ln)["n"] == "1"   # derived main key: the only booked key


def test_old_gate_mutant_v100_events_is_silent(monkeypatch):
    _old_gate(monkeypatch)
    vev.note("host-reply", 2.0)
    assert _line(vev.NAME) is None


def test_a_window_without_any_data_still_prints_nothing():
    vev._reg()
    assert _line(vev.NAME) is None


# ------------------------------------------------------------------------------------------------------------------------------ 2. the head
def test_pf2_head_shows_the_real_tok_s_and_active():
    pf2.note_pass_plan(4096, True)
    pf2.note_round(role="host", tokens=11456, wall_ms=1900.0)     # 6029 tok/s, class 8k-12k
    pf2.note_pass_plan(4096, True)
    pf2.note_round(role="host", tokens=6000, wall_ms=1000.0)      # 6000 tok/s, class 4k-8k
    f = _f(_line(pf2.NAME))
    assert f["active"] == "2" and f["n"] == "2"
    assert f["p50"] == "6015" and f["max"] == "6029"              # both classes pooled under tok_s:*
    assert f["verdict"] == "OK"


def test_old_head_mutant_pf2_shows_zeros(monkeypatch):
    _old_head(monkeypatch)
    pf2.note_pass_plan(4096, True)
    pf2.note_round(role="host", tokens=11456, wall_ms=1900.0)
    f = _f(_line(pf2.NAME))
    assert f["active"] == "0" and f["p50"] == "0.00"              # the defect this fix removes


def test_v100_lane_head_shows_the_real_rate_and_active():
    lane.note_down(2, "x16", 4, 10_000_000, 0.010)               # 1.0 GB/s
    lane.note_down(2, "x16", 4, 30_000_000, 0.010)               # 3.0 GB/s
    lane.note_up(3, "x4", 4, 20_000_000, 0.010)                  # 2.0 GB/s
    ln = _line(lane.NAME)
    f = _f(ln)
    assert f["active"] == "3" and f["n"] == "3" and f["p50"] == "2.00" and f["max"] == "3.00"
    assert f["verdict"] == "HARM" and "seat2[" in ln and "seat3[" in ln          # the verdict is unchanged (a rate under 80 % of the link)


def test_old_head_mutant_v100_lane_shows_zeros(monkeypatch):
    _old_head(monkeypatch)
    lane.note_down(2, "x16", 4, 10_000_000, 0.010)
    f = _f(_line(lane.NAME))
    assert f["active"] == "0" and f["p50"] == "0.00"


def test_the_instrument_names_the_main_key_and_unnamed_ones_are_derived():
    fe.register("named", "m", 1.0, None, main_key="ms:*")
    fe.register("derived", "m", 1.0, None)
    fe.register("plain", "m", 1.0, None)
    fe.observe("named", 4.0, key="ms:a")
    fe.observe("named", 6.0, key="ms:b")
    fe.observe("named", 99.0, key="other")
    for v in (1.0, 2.0, 3.0):
        fe.observe("derived", v, key="x")
    fe.observe("derived", 50.0, key="y")                        # the key with the most observations is the main one
    fe.observe("plain", 7.0)
    fe.observe("plain", 1.0, key="comp")                        # 'metric' wins when it has data
    T["now"] += fe.window_s() + 1.0
    lines = fe.tick()                                           # ONE close: it takes every feature's window
    n, d, p = (_f(next(x for x in lines if f"name={k} " in x)) for k in ("named", "derived", "plain"))
    assert n["n"] == "2" and n["p50"] == "5.00" and n["max"] == "6.00"
    assert d["n"] == "3" and d["p50"] == "2.00"
    assert p["n"] == "1" and p["p50"] == "7.00"


def test_the_default_verdict_judges_the_main_quantity_of_a_non_metric_booker():
    fe.register("dv", "ms", target=5.0, physics=None, main_key="k:*")
    for v in (20.0, 30.0):
        fe.observe("dv", v, key="k:a")
    assert _f(_line("dv"))["verdict"] == "IMPL_GAP"            # p90 of k:* against the target, not an empty 'metric' (p90 0 -> OK)


# ------------------------------------------------------------------------------------------------------------------------------ 3. no event
def test_pf2_without_a_pipelined_pass_is_no_effect_with_leased_passes_and_fallbacks():
    pf2.note_round(role="host", tokens=11456, wall_ms=2800.0)     # 4091 tok/s: under the Soll of 5000, but the lease path's speed
    pf2.note_round(role="host", tokens=6000, wall_ms=1500.0)
    pf2.note_fallback("no_window_in_fixed_room")
    ln = _line(pf2.NAME)
    f = _f(ln)
    assert f["verdict"] == "NO_EFFECT" and "pipelined_passes=0" in ln and "leased_passes=2" in ln and "fallbacks=1" in ln
    assert f["active"] == "2" and f["p50"] != "0.00"            # the tok/s stay visible beside the verdict


def test_pf2_with_a_pipelined_pass_keeps_ok_and_harm():
    pf2.note_pass_plan(4096, True)
    pf2.note_round(role="host", tokens=11456, wall_ms=2800.0)     # pipelined and under the Soll
    assert _f(_line(pf2.NAME))["verdict"] == "HARM"
    pf2.note_pass_plan(4096, True)
    pf2.note_round(role="host", tokens=11456, wall_ms=1900.0)
    assert _f(_line(pf2.NAME))["verdict"] == "OK"
    pf2.note_pass_plan(4096, True)
    pf2.note_round(role="host", tokens=11456, wall_ms=1900.0)
    pf2.note_fallback("x")
    assert _f(_line(pf2.NAME))["verdict"] == "HARM"             # a fallback WITH a pipelined pass in the window


def test_pf2_measured_streaming_of_a_pipelined_pass_is_an_event_too():
    pf2.note_pass_plan(8192, True)
    pf2.note_streamed(tokens=16384, cold_bytes=int(1.9 * (1 << 30)), cold_experts=690)     # booked as streamed_gib, no note_round in the window
    assert _f(_line(pf2.NAME))["verdict"] == "HARM"


def test_pf2_decisions_only_window_is_no_effect_not_ok():
    class V:
        use, reason, give_mib = False, "prompt_below_threshold", 2048
    pf2.note_decision(V())
    ln = _line(pf2.NAME)
    assert _f(ln)["verdict"] == "NO_EFFECT" and "prompt_below_threshold:1" in ln


class _Map:
    """A stand-in tier map: host tables [L, E] of (tier, slot, row), the device tables the same arrays."""

    def __init__(self):
        self.tier_of = np.zeros((2, 4), np.int64)
        self.slot_of = np.zeros((2, 4), np.int64)
        self.cpu_row = np.zeros((2, 4), np.int64)

    def host_tables(self):
        return self.tier_of, self.slot_of, self.cpu_row


def _record(a, m, seq, cells=()):
    cells = np.asarray(cells, np.int64).reshape(-1, 5)
    for l, e, t, s, r in cells:                                   # the host edit that the record announces
        m.tier_of[l, e], m.slot_of[l, e], m.cpu_row[l, e] = t, s, r
    a.on_send(seq, 0, 1, cells, b"\x01\x02")


def test_control_shadow_an_unannounced_record_stays_harm_without_a_divergence():
    m = _Map()
    a = cs.AnnouncedMap(m)
    _record(a, m, 1, [(0, 1, 1, 3, 0)])                           # announced
    m.tier_of[1, 2] = 2                                           # an edit nobody announced
    _record(a, m, 2)
    f = _f(_line(cs.NAME))
    assert f["verdict"] == "HARM" and f["unannounced_records"] == "1" and f["divergences"] == "0" and f["records"] == "2"
    assert f["active"] == "2"                                      # the head still counts the records


def test_control_shadow_all_announced_is_ok():
    m = _Map()
    a = cs.AnnouncedMap(m)
    _record(a, m, 1, [(0, 1, 1, 3, 0)])
    _record(a, m, 2, [(1, 1, 2, 0, 5)])
    f = _f(_line(cs.NAME))
    assert f["verdict"] == "OK" and f["unannounced_records"] == "0" and f["records"] == "2"


def test_control_shadow_a_peer_divergence_is_harm():
    m = _Map()
    a = cs.AnnouncedMap(m)
    _record(a, m, 1, [(0, 1, 1, 3, 0)])
    a.on_divergence(1, 3, b"\xaa", b"\xbb")
    ln = _line(cs.NAME)
    assert _f(ln)["verdict"] == "HARM" and "divergences=1" in ln


def test_control_shadow_divergence_after_an_unannounced_edit_names_both():
    m = _Map()
    a = cs.AnnouncedMap(m)
    m.tier_of[1, 2] = 2
    _record(a, m, 1)
    a.on_divergence(1, 3, b"\xaa", b"\xbb")
    f = _f(_line(cs.NAME))
    assert f["verdict"] == "HARM" and f["unannounced_records"] == "1" and f["divergences"] == "1"


def test_control_shadow_verdict_without_any_record_is_no_effect():
    fe.register("cs-direct", "m", 0.0, 0.0, verdict_fn=cs._verdict)
    fe.count("cs-direct", "other")
    assert _f(_line("cs-direct"))["verdict"] == "NO_EFFECT"


def test_a_verdict_fn_that_writes_the_metric_itself_still_heads_the_line():
    """solo-e1 overwrites samples['metric'] with the window total INSIDE its verdict_fn: the head must read the main quantity after the verdict."""
    def vf(f, win_s):
        f.samples["metric"] = [5.0]
        f.seen["metric"] = 1
        return "OK", "x", ""

    fe.register("selfmetric", "pages", 0.0, None, verdict_fn=vf)
    fe.count("selfmetric", "c")
    fe.observe("selfmetric", 1.0, key="other")
    f = _f(_line("selfmetric"))
    assert f["p50"] == "5.00" and f["n"] == "1" and f["active"] == "1"
