# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1220 (v100 v18): a Form B scheduler freezes its boot heap by default, and the continuous exchange names the
interpreter's collections inside a scan.

Device: candidate 11a2cb6806 (03cdc8f5e1 + v17) TP0 "FORMHP-BUFSWAP SLOW-SCAN ms=437.7 cpu_ms=437.0 inputs_ms=0.7 est_ms=1.2 launch_ms=433.0
(launch calls 4, launched 0) loop_ms=2.8 row_lists=24 more=1 slow_scans=1" -- in launches whose timed steps took 2 ms in that minute (xchg_ready_ms_sum
9.7 -> 9.9, host_land_ms_sum 75.7 -> 77.0, peer_lease_ms_sum 2.7 -> 2.8, xchg_post_ms_sum 26.3 -> 27.0; 532 launch calls before it in 171 ms), the
thread ON the CPU (cpu_ms = ms), every peer waiting ("wall_ms=.../436.37"): a pause holding the GIL that no phase can name -- the generation-2 pass over
the never-frozen boot heap (pdflip/gc_instrument: "three single-rank D-round stalls of ~0.5 s"); the boot ran without a freeze or a GC warning
("gc_warning_threshold_secs=0.0", no GC-FREEZE line). Pinned:
  * gc_instrument.freeze_requested: a Form B process (FLLIPER_FORMHP on) freezes with the switch UNSET; "0" keeps it off; elsewhere as before;
    arm_after_boot freezes such a scheduler and hooks the GC clock; MUTANT (the rule of before: only "1"): no freeze on Form B;
  * the GC clock times every collection, counts gen-2 passes and pauses above 50 ms;
  * a scan books the collections inside it: SLOW-SCAN "gc_ms= gc2=", the FORMHP-BUFSWAP line gc_n / gc2_n / gc_long / gc_frozen / ...;
    MUTANT (no books): the same scan names no collection.
"""

from __future__ import annotations

import gc
import logging
import os
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt.pdflip import gc_instrument as GI  # noqa: E402

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=20, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass


@pytest.fixture(autouse=True)
def _nothing_left_for_the_next_test(monkeypatch):
    """What a start in here sets up for the loops of a server (FORMHP-GC-QUIET) does not outlive its test."""
    monkeypatch.setattr(GI, "_QUIET", None)


# -- the freeze ------------------------------------------------------------------------------------------------------------------------------
def test_a_form_b_process_freezes_the_boot_heap_unless_told_0():
    assert GI.freeze_requested({"FLLIPER_FORMHP": "1"}) is True                       # the 11a2cb6806 launch: FLLIPER_FORMHP=1, the freeze unset
    assert GI.freeze_requested({"FLLIPER_FORMHP": "1", "FLLIPER_PDFLIP_GC_FREEZE": "0"}) is False   # only an explicit 0 keeps it off
    assert GI.freeze_requested({"FLLIPER_FORMHP": "1", "FLLIPER_PDFLIP_GC_FREEZE": "1"}) is True
    assert GI.freeze_requested({}) is False and GI.freeze_requested({"FLLIPER_FORMHP": "0"}) is False   # elsewhere: as before
    assert GI.freeze_requested({"FLLIPER_PDFLIP_GC_FREEZE": "1"}) is True


def test_arm_after_boot_freezes_a_form_b_scheduler(monkeypatch):
    calls = []
    monkeypatch.setattr(GI, "freeze_after_boot", lambda tp, pp=None: calls.append((tp, pp)) or True)
    sa = types.SimpleNamespace(gc_warning_threshold_secs=0.0)
    out = GI.arm_after_boot(sa, 0, env={"FLLIPER_FORMHP": "1"})
    assert out == {"warn": None, "freeze": True} and calls == [(0, None)]        # the pinned return shape (test_pdflip_gc_freeze_nf_1013)
    calls.clear()
    out = GI.arm_after_boot(sa, 0, env={"FLLIPER_FORMHP": "1", "FLLIPER_PDFLIP_GC_FREEZE": "0"})
    assert out["freeze"] is False and calls == []


def _fresh_callbacks():
    """The process as test_pdflip_d_reshard_seg_0926 meets it alone: no GC clock hooked yet (an earlier test of this process may have hooked it)."""
    had = GI._clock_cb in gc.callbacks
    while GI._clock_cb in gc.callbacks:
        gc.callbacks.remove(GI._clock_cb)
    return had


def test_arm_after_boot_hooks_no_callback_of_its_own_and_the_executor_hooks_the_clock(monkeypatch):
    """Alone and deterministic on bcca550e61: test_pdflip_d_reshard_seg_0926::TestGcInstrument::test_off_by_default
    "self.assertEqual(len(gc.callbacks), n) -- AssertionError: 1 != 0" -- v18 hooked the GC clock in arm_after_boot for EVERY process (the Qwen chain
    too). v18c (MUTANT = v18): arm_after_boot adds no callback (off: none; with the warning: exactly its one), the clock is the buffer-swap
    executor's (Form B host, at its construction)."""
    monkeypatch.setattr(GI, "freeze_after_boot", lambda tp, pp=None: True)
    had = _fresh_callbacks()
    try:
        n = len(gc.callbacks)
        assert GI.arm_after_boot(types.SimpleNamespace(gc_warning_threshold_secs=0.0), 0, env={}) == {"warn": None, "freeze": False}
        assert len(gc.callbacks) == n                                                   # off: none (the pinned count)
        assert GI.arm_after_boot(types.SimpleNamespace(gc_warning_threshold_secs=0.0), 0, env={"FLLIPER_FORMHP": "1"})["freeze"] is True
        assert len(gc.callbacks) == n and GI._clock_cb not in gc.callbacks             # Form B: the freeze, still no callback of its own
        from flliper.srt.layers.moe import formhp_bufswap_exec as BX

        BX._gc_clock_on()                                                               # the executor's construction hooks it
        assert GI._clock_cb in gc.callbacks and len(gc.callbacks) == n + 1
        _fresh_callbacks()
        real = GI.arm_after_boot

        def _v18(server_args, tp_rank, env=None, pp_rank=None):                         # MUTANT: v18 hooked the clock here, for every process
            GI.clock_on()
            return real(server_args, tp_rank, env=env, pp_rank=pp_rank)

        monkeypatch.setattr(GI, "arm_after_boot", _v18)
        GI.arm_after_boot(types.SimpleNamespace(gc_warning_threshold_secs=0.0), 0, env={})
        assert len(gc.callbacks) == n + 1                                               # the device test's "1 != 0"
    finally:
        _fresh_callbacks()
        if had:
            GI.clock_on()


def test_mutant_the_rule_of_before_leaves_a_form_b_heap_unfrozen(monkeypatch):
    monkeypatch.setattr(GI, "freeze_requested", lambda env=None: str((env or {}).get(GI.FREEZE_ENV, "") or "").strip() == "1")
    calls = []
    monkeypatch.setattr(GI, "freeze_after_boot", lambda tp, pp=None: calls.append(tp) or True)
    out = GI.arm_after_boot(types.SimpleNamespace(gc_warning_threshold_secs=0.0), 0, env={"FLLIPER_FORMHP": "1"})
    assert out["freeze"] is False and calls == []                                     # the 11a2cb6806 boot: no GC-FREEZE line


# -- the clock ------------------------------------------------------------------------------------------------------------------------------
def test_the_gc_clock_times_every_collection_and_counts_the_long_ones(monkeypatch):
    GI.clock_on()
    GI.clock_on()
    assert gc.callbacks.count(GI._clock_cb) == 1                                     # hooked once
    a = GI.clock_now()
    gc.collect(2)
    b = GI.clock_now()
    assert b["n"] >= a["n"] + 1 and b["n2"] >= a["n2"] + 1 and b["ms"] >= a["ms"]
    was = gc.isenabled()
    gc.disable()                                                                      # no real collection between the fake start / stop below
    try:
        ticks = iter([100.0, 100.437])                                                # the device's 437 ms
        with monkeypatch.context() as m:
            m.setattr(GI, "time", types.SimpleNamespace(perf_counter=lambda: next(ticks)))
            GI._clock_cb("start", {"generation": 2})
            GI._clock_cb("stop", {"generation": 2, "collected": 0, "uncollectable": 0})
    finally:
        if was:
            gc.enable()
    c = GI.clock_now()
    assert c["long"] == b["long"] + 1 and c["n2"] == b["n2"] + 1 and c["max2_ms"] >= 436.9


# -- the exchange's books -------------------------------------------------------------------------------------------------------------------
def _xchg_rig(monkeypatch):
    import test_formhp_bufswap_integration_1120 as BI

    BI.ke.set_boot_tokens(None)
    BI.ke.install(None)
    for key in list(BI.BX.STATS):
        BI.BX.STATS[key] = 0.0 if isinstance(BI.BX.STATS[key], float) else (0 if isinstance(BI.BX.STATS[key], int) else BI.BX.STATS[key])
    monkeypatch.setenv("FLLIPER_FORMHP_BUFSWAP_XCHG_LAZY", "1")
    rig = BI.Rig(monkeypatch, plan_thread=False, xchg=True)
    rig.settle()
    return BI, rig


def _scans_with_a_collection_inside(monkeypatch, caplog, rig, BX):
    monkeypatch.setattr(BX, "SLOW_SCAN_MS", 0.0)                                      # every scan is named here
    monkeypatch.setattr(BX, "SLOW_SCAN_LOG_S", 0.0)
    real = rig.bx._xchg_inputs

    def _inputs_with_a_collection():
        gc.collect(2)                                                                 # the device's pause: a generation-2 pass inside the scan
        return real()

    monkeypatch.setattr(rig.bx, "_xchg_inputs", _inputs_with_a_collection)
    caplog.clear()                                                                    # (a scan of the rig's own start may have been slow: it compiles the modules it loads first)
    with caplog.at_level(logging.WARNING):
        for _ in range(4):
            rig.heat += 1e-6                                                          # a new signature at every boundary: a scan each
            rig.boundary()
    return [r.getMessage() for r in caplog.records if "FORMHP-BUFSWAP SLOW-SCAN" in r.getMessage()]


def _field(line, name, cast):
    return cast(line.split(f" {name}=")[1].split()[0])


def test_a_scan_names_the_collection_inside_it(monkeypatch, caplog):
    BI, rig = _xchg_rig(monkeypatch)
    BX = BI.BX
    try:
        lines = _scans_with_a_collection_inside(monkeypatch, caplog, rig, BX)
        assert lines
        for ln in lines:
            assert _field(ln, "gc2", int) >= 1 and _field(ln, "gc_ms", float) > 0.0
            assert _field(ln, "books_ms", float) >= 0.0                                  # (v18d) the books named in the scan's own line
        line = rig.bx.line()
        for f in (" xchg_gc_ms_sum=", " gc_n=", " gc2_n=", " gc_long=", " gc_ms_sum=", " gc_max_ms=", " gc2_max_ms=", " gc2_last_ms=", " gc_frozen="):
            assert f in line, f
        assert BX.STATS["xchg_gc_ms_sum"] > 0.0 and BX.STATS["gc2_n"] >= len(lines)
        rig.finish()
    finally:
        BI.ke.install(None)


def test_mutant_without_the_books_the_scan_names_no_collection(monkeypatch, caplog):
    BI, rig = _xchg_rig(monkeypatch)
    BX = BI.BX
    try:
        monkeypatch.setattr(BX, "_gc_scan_books", lambda ph, g0: None)             # the code before: no GC books
        lines = _scans_with_a_collection_inside(monkeypatch, caplog, rig, BX)
        assert lines and all(_field(ln, "gc2", int) == 0 and _field(ln, "gc_ms", float) == 0.0 for ln in lines)
        rig.finish()
    finally:
        BI.ke.install(None)


# -- v18b: the clock counts from the freeze on ----------------------------------------------------------------------------------------------------
def test_the_freezes_own_collection_is_not_a_pause_of_the_frozen_process(monkeypatch):
    """Device 11a2cb6806 betrieb (freeze on): every rank's one long collection is the freeze's own -- TP0 "LONG GARBAGE COLLECTION DETECTED
    | Generation 2 | Duration: 0.4205s | # Objects: gen0=17, gen1=0, gen2=1226776", then "GC-FREEZE frozen=1227167 gen2_after=0", READY.
    The clock is hooked before it (the executor at construction, arm_after_boot first): without the reset every v18 boot read gc_long >= 1 and
    gc2_max_ms ~ 420 in its FORMHP-BUFSWAP line -- the hard check "gc_long=0, gc2_max_ms < 50" failed on the boot itself. MUTANT (no reset)."""
    GI.clock_on()
    was = gc.isenabled()
    gc.disable()
    try:
        ticks = iter([200.0, 200.4205])
        with monkeypatch.context() as m:
            m.setattr(GI, "time", types.SimpleNamespace(perf_counter=lambda: next(ticks)))
            GI._clock_cb("start", {"generation": 2})                                 # the freeze's own gc.collect(), as on TP0
            GI._clock_cb("stop", {"generation": 2, "collected": 0, "uncollectable": 0})
        assert GI.clock_now()["long"] >= 1 and GI.clock_now()["max2_ms"] >= 420.0
        with monkeypatch.context() as m:                                              # the freeze itself, without touching this test process's heap
            m.setattr(GI, "permanent_generation_populated", lambda: False)
            m.setattr(GI.gc, "collect", lambda *a: 0)
            m.setattr(GI.gc, "freeze", lambda: None)
            assert GI.freeze_after_boot(0) is True
        after = GI.clock_now()
        assert after["long"] == 0 and after["max2_ms"] == 0.0 and after["n"] == 0 and after["ms"] == 0.0
        assert after["frozen"] == gc.get_freeze_count()                              # (v18d) counted ONCE, at the freeze
        assert GI._clock_cb in gc.callbacks                                          # the hook stays: the frozen process's collections count
        GI._clock_cb("start", {"generation": 2})
        GI._clock_cb("stop", {"generation": 2})
        assert GI.clock_now()["n2"] == 1                                              # (a real perf_counter again: a short pass)
        GI.clock_reset()
        ticks = iter([300.0, 300.4205])
        with monkeypatch.context() as m:                                              # MUTANT: the freeze without the reset
            m.setattr(GI, "time", types.SimpleNamespace(perf_counter=lambda: next(ticks)))
            GI._clock_cb("start", {"generation": 2})
            GI._clock_cb("stop", {"generation": 2})
        with monkeypatch.context() as m:
            m.setattr(GI, "permanent_generation_populated", lambda: False)
            m.setattr(GI.gc, "collect", lambda *a: 0)
            m.setattr(GI.gc, "freeze", lambda: None)
            m.setattr(GI, "clock_reset", lambda: None)
            GI.freeze_after_boot(0)
        assert GI.clock_now()["long"] == 1 and GI.clock_now()["max2_ms"] >= 420.0   # the boot read as a 0.42 s pause
    finally:
        GI.clock_reset()
        if was:
            gc.enable()


# -- v18d: the books walk no heap ----------------------------------------------------------------------------------------------------------------
def test_the_scans_books_walk_no_heap_at_any_tick(monkeypatch, caplog):
    """K3' 33b6b8822f "v_tick Median 76,4 ms je Runde" (production 0.14 ms), decode 24.5 tok/s against 106.9; the BUFSWAP scan itself
    5.9 ms a tick. v18's books ran AFTER the scan's own clock: gc.get_freeze_count() at every scan -- CPython counts the permanent generation by walking
    its list (1 227 167 objects on TP0: "GC-FREEZE frozen=1227167"; build box: 13.7 ms for 1.2 M compact objects) -- and every 300 s
    permanent_generation_populated() + gc.get_objects(2). Now no reader of the scan touches the heap: every walker counted, zero calls over the scans.
    MUTANT (v18's books): the walkers run at every tick."""
    BI, rig = _xchg_rig(monkeypatch)
    BX = BI.BX
    walks = []
    try:
        monkeypatch.setattr(gc, "get_freeze_count", lambda: walks.append("get_freeze_count") or 0)
        monkeypatch.setattr(gc, "get_objects", lambda *a, **k: walks.append("get_objects") or [])
        monkeypatch.setattr(GI, "permanent_generation_populated", lambda: walks.append("populated") or True)
        n0 = BX.STATS["xchg_scans"]
        for _ in range(6):
            rig.heat += 1e-6
            rig.boundary()
        assert BX.STATS["xchg_scans"] - n0 >= 3 and walks == []
        assert " gc_frozen=" in rig.bx.line() and " gc2_last_ms=" in rig.bx.line()

        def _v18_books(ph, g0):                                                        # MUTANT: v18's books
            gc.get_freeze_count()
            GI.permanent_generation_populated()
            gc.get_objects(2)

        monkeypatch.setattr(BX, "_gc_scan_books", _v18_books)
        for _ in range(3):
            rig.heat += 1e-6
            rig.boundary()
        assert walks.count("get_freeze_count") >= 1 and walks.count("get_objects") >= 1
        rig.finish()
    finally:
        BI.ke.install(None)


def test_the_gc_clock_keeps_the_newest_gen2_pass_and_the_frozen_count(monkeypatch):
    was = gc.isenabled()
    gc.disable()
    try:
        GI.clock_reset()
        for t0, t1 in ((10.0, 10.012), (20.0, 20.031)):
            ticks = iter([t0, t1])
            with monkeypatch.context() as m:
                m.setattr(GI, "time", types.SimpleNamespace(perf_counter=lambda: next(ticks)))
                GI._clock_cb("start", {"generation": 2})
                GI._clock_cb("stop", {"generation": 2})
        c = GI.clock_now()
        assert abs(c["last2_ms"] - 31.0) < 1e-6 and abs(c["max2_ms"] - 31.0) < 1e-6 and c["n2"] == 2
        assert "frozen" in c                                                           # O(1): set by freeze_after_boot, never counted here
    finally:
        GI.clock_reset()
        if was:
            gc.enable()


_COST_PROBE = r"""
import gc, json, sys, time
from flliper.srt.layers.moe import formhp_bufswap_exec as BX
from flliper.srt.pdflip import gc_instrument as GI

n = int(sys.argv[1])
keep, junk = [], []
for i in range(n):                                   # tracked objects allocated between freed temporaries: a scattered heap like the server's
    keep.append([i])
    junk.append(bytearray(64 + (i * 37) % 1984))
    if len(junk) > 4000:
        junk = junk[2000:]
del junk
GI.clock_on()
gc.collect()
gc.freeze()
GI._CLOCK["frozen"] = gc.get_freeze_count()          # as freeze_after_boot records it, once
ph, g0 = {}, GI.clock_now()


def per_call_ms(fn, k=20):
    t = time.perf_counter()
    for _ in range(k):
        fn(ph, g0)
    return (time.perf_counter() - t) * 1e3 / k


def v18_books(ph_, g0_):                             # MUTANT: v18's per-scan read
    BX.STATS["gc_frozen"] = int(gc.get_freeze_count())


print(json.dumps({"frozen": GI._CLOCK["frozen"], "books_ms": per_call_ms(BX._gc_scan_books), "v18_ms": per_call_ms(v18_books, 5),
                  "gc_frozen_stat": BX.STATS.get("gc_frozen")}))
"""


def test_the_books_cost_per_tick_at_the_devices_heap_size():
    """A fresh
    process with the device's frozen boot heap (TP0 "GC-FREEZE frozen=1227167"): the books of one scan cost far below a millisecond, whatever the
    heap; MUTANT v18's read (gc.get_freeze_count at every scan) costs the walk -- build box 28.5 ms at 1.24 M objects, the device 76-84 ms a tick."""
    import json
    import subprocess

    r = subprocess.run([sys.executable, "-c", _COST_PROBE, "1227167"], capture_output=True, text=True, timeout=600, env=dict(os.environ))
    assert r.returncode == 0, r.stderr[-2000:]
    out = json.loads(r.stdout.strip().splitlines()[-1])
    print(f"GC-BOOKS-COST {out}")
    assert out["frozen"] >= 1_200_000 and out["gc_frozen_stat"] == out["frozen"]
    assert out["books_ms"] < 0.5, out                                                    # O(1): the heap's size plays no part
    assert out["v18_ms"] > 20 * max(out["books_ms"], 0.05), out                          # the walk v18 paid at every tick



def test_the_books_stand_inside_the_scans_clock(monkeypatch, caplog):
    """A slow book is
    part of the scan's ms (the scan becomes a SLOW-SCAN with books_ms) and of the books' own sum xchg_books_ms_sum. (v18's order -- ms taken before
    the books -- left such a book out of both: 76-84 ms a tick on K3' and "BUFSWAP-Scan 5,9 ms je Takt".)"""
    import time as _time

    BI, rig = _xchg_rig(monkeypatch)
    BX = BI.BX
    try:
        monkeypatch.setattr(BX, "SLOW_SCAN_MS", 50.0)
        monkeypatch.setattr(BX, "SLOW_SCAN_LOG_S", 0.0)
        real = BX._gc_scan_books

        def _slow_books(ph, g0):
            _time.sleep(0.06)                                                           # a book as slow as v18's walk on the device
            return real(ph, g0)

        monkeypatch.setattr(BX, "_gc_scan_books", _slow_books)
        with caplog.at_level(logging.WARNING):
            for _ in range(3):
                rig.heat += 1e-6
                rig.boundary()
        lines = [r.getMessage() for r in caplog.records if "FORMHP-BUFSWAP SLOW-SCAN" in r.getMessage()]
        assert lines and all(_field(ln, "books_ms", float) >= 55.0 and _field(ln, "ms", float) >= 55.0 for ln in lines)
        assert BX.STATS["xchg_books_ms_sum"] >= 55.0 * len(lines)
        rig.finish()
    finally:
        BI.ke.install(None)
