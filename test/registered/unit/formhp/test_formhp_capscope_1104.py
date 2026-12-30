# SPDX-License-Identifier: Apache-2.0
"""formhp-capscope-1104 (D1): a capture sample taken while the chunk fit's prefill hold or the chunk room's lent
scope is open is no post-capture reading -- not learned, named -- also when the prefill pass ran outside the kept pass pool (pool counter 0).

Evidence (card 0, FORMHP-PLAN note lines 03.11.-04.11.): every raise of the host remainder came from such a sample -- capture +410 MiB with
"open scopes {prefill chunk (FORMHP-CHUNK-FIT need) 797}" (boot auto-1104_142007, 1408 -> 1856 MiB), +444 [457], +259 [617, room 344],
+685 [1624, room 2034], +808 [1471, room 2678]. CPU only, plain pytest.
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

import test_formhp_vramledger_1029 as T  # noqa: E402,F401 -- fixtures
from test_formhp_vramledger_1029 import Clock, FakeMem, _booking  # noqa: E402
from flliper.srt import formhp_vram_ledger as vl  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=3, suite="base-a-test-cpu")
pytestmark = pytest.mark.usefixtures("card_free")


def _led(boot="t1"):
    mem, clk = FakeMem(total_mib=32111, free_mib=1200, alloc_mib=35000, reserved_mib=38000), Clock()
    led = vl.CardLedger(card=0, role="host", rank=0, nvml_total_mib=32607, booking=_booking(rem=1408, reserve=0), key="k", boot=boot, mem=mem, clock=clk)
    led.book("experts", 29000, "load")
    led.book("ledger remainder", 1408, "serve")
    return led


@pytest.fixture(autouse=True)
def _no_pool_pass(monkeypatch):
    from flliper.srt import formhp_pfpool as pp

    monkeypatch.setattr(pp, "STATS", dict(pp.STATS, passes=0))
    monkeypatch.setitem(pp._PASS, "active", False)


@pytest.mark.parametrize("name,lent", [("prefill chunk (FORMHP-CHUNK-FIT need)", False), (vl.ROOM_SCOPE_PREFIX + " (held)", True)])
def test_an_open_prefill_scope_makes_the_capture_sample_not_idle(name, lent):
    led = _led()
    led.hold(name, 797.0, lent=lent)
    line = led.selftest("capture")
    assert led.capture_idle is False and "capture" not in led.worst
    assert "NOT learned" in line and "open prefill scope(s)" in line and name in line
    rec = led.boot_record()
    assert rec["capture_idle"] is False and "first forward was a prefill pass" in rec["worst_cause"]["capture"]


def test_a_dropped_hold_leaves_the_capture_idle_and_learned():
    led = _led()
    led.hold("prefill chunk (FORMHP-CHUNK-FIT need)", 797.0)
    led.hold("prefill chunk (FORMHP-CHUNK-FIT need)", 0.0)  # the decode watch / the next decision drops it
    led.selftest("capture")
    assert led.capture_idle is True and "capture" in led.worst


def test_an_unrelated_scope_does_not_count():
    led = _led()
    led.hold("kv-ahead pool", 64.0)
    led.selftest("capture")
    assert led.capture_idle is True and "capture" in led.worst


def test_notaus_restores_the_pool_counter_alone(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMLEDGER_CAPTURE_SCOPE", "0")
    led = _led()
    led.hold("prefill chunk (FORMHP-CHUNK-FIT need)", 797.0)
    led.selftest("capture")
    assert led.capture_idle is True and "capture" in led.worst


def test_the_recorded_raise_would_not_have_happened():
    # boot auto-1104_142007 as the plan read it: booked 1408, capture +410 (polluted) -> 1856. Without the polluted capture sample the record
    # carries no learn phase for capture; the plan keeps the booking instead of raising it.
    arm = "CUDA_COREDUMP_FILE=/x"
    polluted = {"boot": "auto-1104_142007", "arm": arm, "worst": {"capture": 410.0, "prefill": 2621.0}, "booked_remainder_mib": 1408,
                "oom_step_mib": 1152, "serve_s": 1500.0, "busy_s": 900.0, "min_margin_mib": -100.0, "oom": False}
    clean = dict(polluted, worst={"prefill": 2621.0}, capture_idle=False)
    mib_old, _ = vl.remainder_for_plan({"boots": [polluted]}, "host", 0, (32607, 20480, 20480), boot="next", arm=arm)
    mib_new, why = vl.remainder_for_plan({"boots": [clean]}, "host", 0, (32607, 20480, 20480), boot="next", arm=arm)
    assert mib_old == 1856 and mib_new == 1408 and "no learn phase" in why


def test_a_capture_not_learned_still_raises_from_decode_and_serve():
    """review d1capscope-1104 MUSS (mutant DM4): ``capture_idle: False`` drops ONLY the capture phase -- the decode / serve deviations of the same
    boot still raise the remainder at once. The fix makes ``capture_idle: False`` frequent (every capture beside an open room / chunk hold); the
    decode and serve learning is what carries the OOM safety then."""
    arm = "CUDA_COREDUMP_FILE=/x"
    base = {"boot": "auto-cap", "arm": arm, "booked_remainder_mib": 1408, "oom_step_mib": 1152, "serve_s": 1500.0, "busy_s": 900.0,
            "min_margin_mib": 300.0, "oom": False, "capture_idle": False}
    for phase in ("decode", "serve"):
        rec = dict(base, worst={"capture": 410.0, phase: 300.0, "prefill": 2621.0})
        mib, why = vl.remainder_for_plan({"boots": [rec]}, "host", 0, (32607, 20480, 20480), boot="next", arm=arm)
        assert mib == vl.ceil_step(1408 + 300) == 1728, (phase, mib, why)
        assert f"worst {phase} deviation +300" in why
    # the capture's own +410 is not what raised it: with decode alone at +100 the target is booked + 100, not booked + 410
    rec = dict(base, worst={"capture": 410.0, "decode": 100.0})
    assert vl.remainder_for_plan({"boots": [rec]}, "host", 0, (32607, 20480, 20480), boot="next", arm=arm)[0] == vl.ceil_step(1408 + 100)


def test_the_ledger_end_to_end_capture_dropped_decode_kept():
    """the same through a live CardLedger: an open chunk hold at the capture sample, then a decode deviation -> the boot record carries decode, not capture"""
    led = _led("e2e")
    led.hold("prefill chunk (FORMHP-CHUNK-FIT need)", 797.0)
    led.selftest("capture")
    led.hold("prefill chunk (FORMHP-CHUNK-FIT need)", 0.0)
    led._learn("decode", 300.0)
    rec = led.boot_record()
    assert rec["capture_idle"] is False and "capture" not in rec["worst"] and rec["worst"]["decode"] == 300.0


def test_every_prefill_scope_name_starts_with_a_named_prefix():
    """review SOLL: the prefixes live in ONE constant; the producers' names are pinned against it (a renamed prefill scope fails here, not silently)."""
    from flliper.srt import formhp_chunk_fit as cf
    from flliper.srt import formhp_pfpool as pp

    assert vl.PREFILL_SCOPE_PREFIXES == (vl.PREFILL_CHUNK_SCOPE_PREFIX, vl.ROOM_SCOPE_PREFIX)
    for name in (cf.CHUNK_HOLD_NAME, pp.LEDGER_CHUNK, "chunk room lent (held)"):
        assert name.startswith(vl.PREFILL_SCOPE_PREFIXES), name
    # the long-held buffers are NOT prefill state (review table): they never make a capture sample "not idle"
    for name in (pp.LEDGER_KEPT, "kv staging held (FORMHP-KVSTREAM)", "ca pool"):
        assert not name.startswith(vl.PREFILL_SCOPE_PREFIXES), name
