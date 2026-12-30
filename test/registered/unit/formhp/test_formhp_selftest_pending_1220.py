"""nemochonk-1220 (v100): the VRAM ledger's self-test names the posts booked at their PEAK / before their FIRST USE apart and
calls a deviation over-booked only BEYOND them.

Every boot of 20.12. read a phantom over-booking at serve -- the serve self-test runs BEFORE the warm phases, when the peak posts are booked and
not on the card yet: MTP f2038eeb19 "serve booked= 32205 used= 28864 delta= -3341 DEVIATION over-booked" with "booked here: runtime: mamba
COW copy chunk (bounded intermediate) 8, runtime: decode capture pool (selacc / commit graphs) 192, allocator cache 1044, swap staging room 256,
sampling verify 136, prefill pass (fixed: no lender) 1529" (= 3165); DFlash d8 / d16 aec05df03f -3514 / -3983 with the selacc sweep's 568 / 860 on
top. Pinned: the line names them ("peak posts booked, peak not reached yet <= ...", the same accounting as BRACH's peak posts plus the first-use
posts) with the net deviation; d8 / d16 read ok, MTP reads the 176 MiB it is over-booked BEYOND them; unbooked and in-tolerance lines as before;
the posts of a later phase are not pending at an earlier self-test. MUTANT (no split, the verdict of before): d8 reads "DEVIATION over-booked"."""

from __future__ import annotations

import logging
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

from test_formhp_vramledger_1029 import FakeMem, _booking, _store  # noqa: E402,F401 -- with the fixture (_store autouse)
from flliper.srt import formhp_vram_ledger as vl  # noqa: E402

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=5, suite="stage-a-test-cpu")
except Exception:  # noqa: BLE001
    pass

TOTAL = 32607
SERVE_POSTS = ((vl.PASS_POST_NAME, 1529), ("allocator cache", 1044), ("swap staging room", 256), ("sampling verify", 136),
               ("runtime: decode capture pool (selacc / commit graphs)", 192), ("runtime: mamba COW copy chunk (bounded intermediate)", 8))


def _led(mem, sweep=0):
    led = vl.CardLedger(card=0, role="host", rank=0, nvml_total_mib=TOTAL, booking=_booking(rem=0), key="k", boot="pend1220", mem=mem)
    led.book("experts", 20000, "load")
    led.book("kv", 3000, "pools")
    led.book("runtime: draft verify graph", 359, "capture")
    for name, mib in SERVE_POSTS:
        led.book(name, mib, "serve")
    if sweep:
        led.book("selacc-sweep-graphs", sweep, "serve")
    return led


def _serve(led, mem, delta):
    mem.free = TOTAL - (led.booked_mib("serve") + delta)
    return led.selftest("serve")


@pytest.mark.parametrize("sweep, delta, pending, net, verdict", [
    (0, -3341, 3165, -176, "-> DEVIATION over-booked"),                              # MTP f2038eeb19: 176 MiB BEYOND the peak posts
    (568, -3514, 3733, +219, "-> ok (peak posts booked, peak not reached yet)"),      # d8 aec05df03f (dfplan 2's sweep post)
    (860, -3983, 4025, +42, "-> ok (peak posts booked, peak not reached yet)"),       # d16 aec05df03f
])
def test_the_device_serve_self_tests_read_their_pending_posts_apart(sweep, delta, pending, net, verdict, caplog):
    mem = FakeMem(total_mib=32111)
    led = _led(mem, sweep)
    with caplog.at_level(logging.INFO, logger=vl.logger.name):
        line = _serve(led, mem, delta)
    assert f"delta={delta:+d}" in line and verdict in line
    assert f"peak posts booked, peak not reached yet <= {pending} (" in line and f"-> net={net:+d}" in line
    for name, _m in SERVE_POSTS:
        assert name in line
    assert ("selacc-sweep-graphs" in line.split(" | ")[1]) == bool(sweep)
    rec = [r for r in caplog.records if "SELFTEST" in r.getMessage()][-1]
    assert rec.levelno == (logging.INFO if "-> ok" in verdict else logging.WARNING)


def test_unbooked_and_in_tolerance_read_as_before():
    mem = FakeMem(total_mib=32111)
    led = _led(mem)
    assert "-> DEVIATION unbooked" in _serve(led, mem, +500)
    line = _serve(led, mem, -30)
    assert "delta=-30" in line and "-> ok |" in line


def test_the_pending_posts_are_brachs_peak_posts_plus_the_first_use_posts_and_only_those_booked_by_the_phase():
    mem = FakeMem(total_mib=32111)
    led = _led(mem, 568)
    with led._lock:
        pend, names = led._pending_posts_locked("serve")
        brach = led._peak_posts_free_locked()
        early, early_names = led._pending_posts_locked("capture")
    assert pend == pytest.approx(brach + 192 + 8 + 568)      # the same accounting as BRACH, + the decode capture pool, the COW chunk, the sweep
    assert set(names) == {n for n, _m in SERVE_POSTS} | {"selacc-sweep-graphs"}
    assert early == 0.0 and early_names == []                # the serve posts are not booked at 'capture': nothing pending there


def test_mutant_without_the_split_every_boot_reads_the_phantom(monkeypatch):
    monkeypatch.setattr(vl.CardLedger, "_pending_posts_locked", lambda self, phase: (0.0, []))
    mem = FakeMem(total_mib=32111)
    led = _led(mem, 568)
    line = _serve(led, mem, -3514)
    assert "-> DEVIATION over-booked" in line and "peak not reached yet" not in line
