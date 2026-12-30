# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1220 (v20): a generation-2 pass above
REFREEZE_MS freezes its survivors at the next replay launch, at most REFREEZE_MAX times a boot, with a "GC-REFREEZE frozen=+n nach x ms" line.

Device 057e550b1c (20.12., the boot freeze in place: "gc_frozen=1227898"): the gen-2 passes after the freeze took 21-34.5 ms, one a 45 s
("gc2_n=24 gc_long=0 gc2_max_ms=34.5 gc2_last_ms=21.5") -- halts of the scheduler thread over what the process kept since the boot. Pinned:
  * the GC clock marks a gen-2 pass above REFREEZE_MS -- only where the boot froze; never a shorter one, never a younger generation;
  * refreeze_if_due freezes once (gc.freeze, O(1)), counts +n from the UNFROZEN heap (never gc.get_freeze_count), names it, adds n to the frozen
    count, at most REFREEZE_MAX times (then refreeze_capped);
  * CascadeSwapDriver.after_launch -- right after the replay launch -- runs it, also without a buffer-swap executor; the FORMHP-BUFSWAP line
    carries gc_refreezes;
  * at the device's heap size: after the refreeze a gen-2 pass walks only what came since, the refreeze itself costs far less than the pass.
MUTANT (no refreeze): a long pass leaves the survivors in the next pass.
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

    register_cpu_ci(est_time=30, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass


@pytest.fixture
def clock(monkeypatch):
    """The clock as after the boot freeze (1000 objects frozen), the interpreter's own collections held off, gc.freeze / gc.get_objects recorded
    (this test process's heap is never frozen)."""
    was = gc.isenabled()
    gc.disable()
    GI.clock_reset()
    GI._CLOCK["frozen"] = 1000
    monkeypatch.setattr(GI, "_QUIET", None)                                                  # the refreeze is the way without FORMHP-GC-QUIET
    calls = []
    monkeypatch.setattr(GI.gc, "freeze", lambda: calls.append("freeze"))
    monkeypatch.setattr(GI.gc, "get_objects", lambda *a, **k: [None] * 123)
    yield calls
    GI.clock_reset()
    GI._CLOCK["frozen"] = 0
    if was:
        gc.enable()


def _pass(monkeypatch, ms, gen=2):
    ticks = iter([100.0, 100.0 + ms / 1000.0])
    with monkeypatch.context() as m:
        m.setattr(GI, "time", types.SimpleNamespace(perf_counter=lambda: next(ticks)))
        GI._clock_cb("start", {"generation": gen})
        GI._clock_cb("stop", {"generation": gen, "collected": 0, "uncollectable": 0})


def test_a_long_gen2_pass_is_refrozen_once_with_its_line(monkeypatch, clock, caplog):
    _pass(monkeypatch, 25.0)                                                                 # the device's 21-34.5 ms passes
    assert abs(GI._CLOCK["refreeze_due_ms"] - 25.0) < 1e-6
    with caplog.at_level(logging.INFO, logger=GI.logger.name):
        assert GI.refreeze_if_due() == 123
    assert clock == ["freeze"] and GI._CLOCK["frozen"] == 1123 and GI._CLOCK["refreezes"] == 1 and GI._CLOCK["refreeze_due_ms"] == 0.0
    line = [r.getMessage() for r in caplog.records if "GC-REFREEZE" in r.getMessage()][-1]
    assert line.startswith("GC-REFREEZE frozen=+123 nach 25.0 ms") and "refreeze 1/" in line and "frozen now 1123" in line
    assert GI.refreeze_if_due() is None and clock == ["freeze"]                              # once per long pass
    assert GI.clock_now()["refreezes"] == 1 and GI.clock_now()["frozen"] == 1123


def test_short_passes_younger_passes_and_an_unfrozen_boot_never_refreeze(monkeypatch, clock):
    _pass(monkeypatch, 15.0)                                                                 # below REFREEZE_MS
    _pass(monkeypatch, 60.0, gen=1)                                                          # a younger generation
    assert GI._CLOCK["refreeze_due_ms"] == 0.0 and GI.refreeze_if_due() is None
    GI._CLOCK["frozen"] = 0                                                                  # FLLIPER_PDFLIP_GC_FREEZE=0: no boot freeze, no refreeze
    _pass(monkeypatch, 40.0)
    assert GI._CLOCK["refreeze_due_ms"] == 0.0 and GI.refreeze_if_due() is None and clock == []


def test_at_most_refreeze_max_a_boot(monkeypatch, clock):
    monkeypatch.setattr(GI, "REFREEZE_MAX", 2)
    for _ in range(3):
        _pass(monkeypatch, 30.0)
        GI.refreeze_if_due()
    assert clock == ["freeze", "freeze"] and GI._CLOCK["refreezes"] == 2 and GI._CLOCK["refreeze_capped"] == 1


def test_the_driver_refreezes_right_after_the_launch_and_the_line_names_it(monkeypatch, clock):
    from test_formhp_bufswap_after_launch_1220 import _rig, _replay_boundary

    BI, rig = _rig(monkeypatch)
    BX, SC = BI.BX, BI.SC
    try:
        _pass(monkeypatch, 25.0)
        SC.CascadeSwapDriver.after_launch(rig.d)                                             # right after the replay launch
        assert clock == ["freeze"] and GI._CLOCK["refreezes"] == 1
        rig.heat += 1e-6
        _replay_boundary(rig)
        SC.CascadeSwapDriver.after_launch(rig.d)                                             # a scan: its books read the clock
        assert " gc_refreezes=1" in rig.bx.line()
        saved = rig.d._bufswap
        rig.d._bufswap = None                                                                # a driver without the executor refreezes too
        try:
            _pass(monkeypatch, 25.0)
            SC.CascadeSwapDriver.after_launch(rig.d)
        finally:
            rig.d._bufswap = saved
        assert clock == ["freeze", "freeze"]
        rig.finish()
    finally:
        BI.ke.install(None)


def test_mutant_without_the_refreeze_the_survivors_stay_in_the_next_pass(monkeypatch, clock):
    monkeypatch.setattr(GI, "refreeze_if_due", lambda: None)                                 # MUTANT: the code before
    from flliper.srt.layers.moe import formhp_swap_cascade as SC

    _pass(monkeypatch, 25.0)
    d = types.SimpleNamespace(_bufswap=None, skips={})
    SC.CascadeSwapDriver.after_launch(d)
    assert clock == [] and GI._CLOCK["refreezes"] == 0


_HEAP_PROBE = r"""
import gc, json, sys, time
from flliper.srt.pdflip import gc_instrument as GI
keep, junk = [], []
for i in range(int(sys.argv[1])):                    # the boot heap (TP0: "GC-FREEZE frozen=1227898"), allocated between freed temporaries
    keep.append([i])
    junk.append(bytearray(64 + (i * 37) % 1984))
    if len(junk) > 4000:
        junk = junk[2000:]
del junk
GI.clock_on()
GI.freeze_after_boot(0)
after = []
for i in range(int(sys.argv[2])):                    # what the serving process keeps after the boot
    after.append({"k": [i]})
GI.REFREEZE_MS = 0.0                                 # every gen-2 pass marks a refreeze here (the box may be faster than the 5090 host)
t = time.perf_counter(); gc.collect(2); pass_before = (time.perf_counter() - t) * 1e3
due = GI._CLOCK["refreeze_due_ms"]
t = time.perf_counter(); n = GI.refreeze_if_due(); refreeze_ms = (time.perf_counter() - t) * 1e3
t = time.perf_counter(); gc.collect(2); pass_after = (time.perf_counter() - t) * 1e3
print(json.dumps({"frozen_boot": GI._CLOCK["frozen"] - (n or 0), "refrozen": n, "pass_before_ms": pass_before, "refreeze_ms": refreeze_ms,
                  "pass_after_ms": pass_after, "due_ms": due}))
"""


def test_at_the_devices_heap_size_the_refreeze_shortens_the_next_pass():
    """Costs at a realistic heap size. 1.23 M boot objects frozen, 400 k kept after the boot (lists in dicts: 800 k tracked): a gen-2
    pass walks the 800 k; after the refreeze the next pass walks almost nothing, and the refreeze (count + freeze) costs a fraction of the pass."""
    import json
    import subprocess

    r = subprocess.run([sys.executable, "-c", _HEAP_PROBE, "1227898", "400000"], capture_output=True, text=True, timeout=600, env=dict(os.environ))
    assert r.returncode == 0, r.stderr[-3000:]
    out = json.loads(r.stdout.strip().splitlines()[-1])
    print(f"V20-HEAP {out}")
    assert out["refrozen"] and out["refrozen"] >= 800_000, out
    assert out["pass_after_ms"] < 0.2 * out["pass_before_ms"], out                       # the next pass skips the survivors
    assert out["refreeze_ms"] < out["pass_before_ms"], out                               # the refreeze costs less than the pass it saves
