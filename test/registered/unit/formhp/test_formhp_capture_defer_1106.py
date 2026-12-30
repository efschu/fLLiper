# SPDX-License-Identifier: Apache-2.0
"""§99 (Fix 5): a capture sample that fell into a prefill pass ("NOT learned", formhp-ledgerratchet-1102 / capscope-1104) is taken again at the first
IDLE decode round -- no prefill scope open, no pool pass standing, no kept pass pool -- against the sample before the capture, learned as the capture phase and named by
allocated / allocator cache / outside-torch growth (230v5h: +1579 at capture, cache +968 outside +392, the plan started serve ~1.3 GiB short).

Pinned (CPU only, plain pytest, never -n): pending after a not-idle capture; still pending while the room scope / a pass / a kept pool is there; the idle decode round learns it
(capture_idle True, worst["capture"] set, CAPTURE-GROWTH line with the three growths, cause text); a serve watch does nothing; the switch off = not learned as before; an idle
capture sample is untouched by it.
"""

from __future__ import annotations

import logging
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

CHUNK = "prefill chunk (FORMHP-CHUNK-FIT need)"


def _led():
    mem, clk = FakeMem(total_mib=32111, free_mib=1200, alloc_mib=35000, reserved_mib=38000), Clock()
    led = vl.CardLedger(card=0, role="host", rank=0, nvml_total_mib=32607, booking=_booking(rem=1408, reserve=0), key="k", boot="t1", mem=mem, clock=clk)
    led.book("experts", 29000, "load")
    led.book("ledger remainder", 1408, "serve")
    led._mem = mem
    return led


@pytest.fixture(autouse=True)
def _no_pool_pass(monkeypatch):
    from flliper.srt import formhp_pfpool as pp

    monkeypatch.setattr(pp, "STATS", dict(pp.STATS, passes=0))
    monkeypatch.setitem(pp._PASS, "active", False)
    monkeypatch.setattr(pp, "kept_bytes", lambda: 0)


def _not_idle_capture(led):
    led.selftest("pools-draft")                     # the sample before the capture
    led.hold(CHUNK, 797.0)
    led.hold(vl.ROOM_SCOPE_PREFIX + " (held)", 500.0, lent=True)
    led.selftest("capture")
    assert led.capture_idle is False and "capture" not in led.worst


def test_a_not_idle_capture_is_pending_and_the_idle_decode_round_learns_it(caplog):
    led = _led()
    _not_idle_capture(led)
    assert led._cg_pending is not None
    led.watch("decode", force=True)                              # the decode forward ends the chunk scope, the lent ROOM scope is still open
    assert led._cg_pending is not None and led.capture_idle is False
    led.hold(vl.ROOM_SCOPE_PREFIX + " (held)", 0.0)
    with caplog.at_level(logging.INFO):
        led.watch("decode", force=True)
    assert led._cg_pending is None and led.capture_idle is True and "capture" in led.worst
    lines = [m for m in caplog.messages if "CAPTURE-GROWTH" in m]
    assert len(lines) == 1 and "allocated" in lines[0] and "allocator cache" in lines[0] and "outside-torch" in lines[0] and "§99" in lines[0]
    assert "capture growth" in led.cause["capture"] and led.boot_record()["capture_idle"] is True


def test_a_standing_pass_or_a_kept_pool_keeps_it_pending(monkeypatch):
    from flliper.srt import formhp_pfpool as pp

    led = _led()
    _not_idle_capture(led)
    led.hold(vl.ROOM_SCOPE_PREFIX + " (held)", 0.0)
    monkeypatch.setitem(pp._PASS, "active", True)
    led.watch("decode", force=True)
    assert led._cg_pending is not None
    monkeypatch.setitem(pp._PASS, "active", False)
    monkeypatch.setattr(pp, "kept_bytes", lambda: 64 << 20)
    led.watch("decode", force=True)
    assert led._cg_pending is not None and "capture" not in led.worst
    monkeypatch.setattr(pp, "kept_bytes", lambda: 0)
    led.watch("decode", force=True)
    assert led._cg_pending is None and "capture" in led.worst


def test_a_serve_watch_does_nothing():
    led = _led()
    _not_idle_capture(led)
    led.hold(vl.ROOM_SCOPE_PREFIX + " (held)", 0.0)
    led.watch("serve", force=True)
    assert led._cg_pending is not None and "capture" not in led.worst


def test_the_switch_off_is_not_learned_as_before(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMLEDGER_CAPTURE_DEFER", "0")
    led = _led()
    _not_idle_capture(led)
    assert led._cg_pending is None
    led.hold(vl.ROOM_SCOPE_PREFIX + " (held)", 0.0)
    led.watch("decode", force=True)
    assert led.capture_idle is False and "capture" not in led.worst


def test_an_idle_capture_sample_never_defers():
    led = _led()
    led.selftest("pools-draft")
    led.selftest("capture")
    assert led.capture_idle is True and led._cg_pending is None


def _behind_the_captures(monkeypatch, used_mib, passes, idle=True, pass_post=5953.0):
    """The self-test behind the captures: 28 000 MiB are booked by then, ``pass_post`` for a prompt's pass in the next phase. -> its line"""
    from flliper.srt import formhp_pfpool as pp

    monkeypatch.setattr(pp, "STATS", dict(pp.STATS, passes=passes))
    mem = FakeMem(total_mib=32111, free_mib=32111 - used_mib, alloc_mib=9000, reserved_mib=10000)
    led = vl.CardLedger(card=0, role="host", rank=0, nvml_total_mib=32111, booking=_booking(rem=0, reserve=0), key="k", boot="t1", mem=mem, clock=Clock())
    for name in list(led.entries):
        led.entries.pop(name)
    led.book("experts", 27000, "load"), led.book("graphs", 1000, "capture"), led.book(vl.PASS_POST_NAME, pass_post, "serve")
    return led.selftest("capture", idle=idle) or ""


def test_a_sample_behind_the_first_prompt_is_held_against_the_book_that_has_its_pass(monkeypatch):
    """A prompt waited at the start: its pass left 800 MiB in torch's cache. MUTANT (the captures' own book): "+200, DEVIATION unbooked", and somebody looks for a post that is not missing."""
    for passes, idle in ((1, True), (0, False)):
        line = _behind_the_captures(monkeypatch, 28200, passes, idle)
        assert "phase=capture (behind the first prompt pass: held against the book of phase serve, which has that pass's post) booked=33953" in line and "delta=-5753" in line
        assert "-> ok" in line and "DEVIATION" not in line and "booked at this phase: graphs 1000" in line
    line = _behind_the_captures(monkeypatch, 28200, 0)
    assert "phase=capture booked=28000" in line and "delta=+200" in line and "DEVIATION unbooked" in line, "no pass yet: whatever is too much there has no post"
    line = _behind_the_captures(monkeypatch, 28200, 1, pass_post=100.0)
    assert "delta=+100" in line and "DEVIATION unbooked" in line, "nor is there one for what that book does not hold either"
