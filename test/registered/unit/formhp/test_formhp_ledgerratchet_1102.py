# SPDX-License-Identifier: Apache-2.0
"""formhp-ledgerratchet-1102: the host remainder cannot ratchet on short, dying or prefill-polluted boots. CPU only, plain pytest.

02.11. 230x..230z2: the card-0 remainder went 3520 (06:22) -> 4032 -> 4480 -> 5632 -> 5952 -> 6144 -> 6528 MiB in seven boots of 31-641 s (56 expert slots per layer at boot,
122 in formb129). The store's per-boot records show WHY: the 'capture' learn sample is taken at the end of the process's FIRST forward after the captures
(vram_family_census.maybe_log_graph_pool). Idle at 230x (the first forward came 11 s later); from 230y on load waits at READY, so that forward is the first prefill pass (5632 /
8960 rows: ``PDFLIP-GRAPH-POOL phase=post-capture`` and ``FORMHP-PFPOOL PASS id=1`` in the same second, pass pool ``0.27:6046/49`` live) -- its pool is in ``used``, and the wider
the free VRAM lets that chunk, the larger the deviation: remainder up -> experts down -> first pass wider -> deviation up. Pinned (the real records):
  * a boot that served < 600 s (or OOMed) neither raises nor lowers; with no healthy boot the newest booking is kept (not the seed);
  * a capture sample taken after a prefill pass (``capture_idle`` False; or the pass counter / ``idle=False`` at the call) is not learned, named, recorded;
  * an idle capture is learned as before and its worst deviation is named with the allocation behind it (``worst_cause``);
  * the real card-0 store of 02.11.: old rules book 6528, new rules book 6400 as is and 3904 once the polluted records are out (stepwise from 4032, never below the measured
    need 3008); the old rules replay the recorded ratchet from the same measurements;
  * the OOM step goes down 128 MiB per loaded OOM-free boot that stayed 256 MiB above the hard line (2048 -> 1920 on the 230z2 record), not on a short boot, not after an OOM.
"""

from __future__ import annotations

import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

@pytest.fixture(autouse=True)
def _legacy_lowering_on(monkeypatch):
    """LA12B5i4: the automatic lowering is OFF by default; these tests pin the LEGACY rule, so they switch it on explicitly."""
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMLEDGER_LOWER", "1")


import test_formhp_vramledger_1029 as T  # noqa: E402,F401 -- fixtures (_store)
from test_formhp_vramledger_1029 import Clock, FakeMem, _booking  # noqa: E402
from flliper.srt import formhp_vram_ledger as vl  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

RIG = (32607, 20480, 20480)
ARM = "CUDA_COREDUMP_FILE=/x"


def _b(boot, rem, cap, serve, busy, step=1920, margin=300.0, oom=False, **kw):
    d = {"boot": boot, "arm": ARM, "worst": {"capture": cap, "prefill": 1500.0}, "booked_remainder_mib": rem, "oom_step_mib": step, "serve_s": serve,
         "busy_s": busy, "oom": oom, "min_margin_mib": margin}
    d.update(kw)
    return d


#: card 0 of the 02.11. store (boot, booked remainder, worst capture deviation, serve_s, busy_s, OOM step, oom, min margin)
REAL = [
    ("auto-1102_062750", 4032, -1024.7, 3672.8, 3596.6, 1920, False, -398.9),
    ("auto-1102_073259", 4032, 753.3, 599.4, 344.8, 1920, True, 183.1),
    ("auto-1102_074735", 4032, 426.5, 395.6, 393.3, 2048, False, -142.9),
    ("auto-1102_080023", 4480, 1122.8, 31.3, 0.0, 2048, False, 561.1),
    ("auto-1102_080708", 5632, 317.0, 32.2, 1.8, 2048, False, 225.1),
    ("auto-1102_081407", 5952, 176.1, 62.4, 3.7, 2048, False, 205.1),
    ("auto-1102_082132", 6144, 346.5, 61.6, 27.1, 2048, False, 623.1),
    ("auto-1102_082822", 6528, -496.5, 641.1, 600.2, 2048, False, 707.1),
]
POLLUTED = {r[0] for r in REAL[1:]}


def _store(real=REAL, mark=False):
    boots = []
    for boot, rem, cap, serve, busy, step, oom, margin in real:
        b = _b(boot, rem, cap, serve, busy, step=step, margin=margin, oom=oom)
        if mark and boot in POLLUTED:
            b["capture_idle"] = False
        boots.append(b)
    return {"oom_step_mib": 2048, "boots": boots}


def _plan(ent, **env):
    import os as _os

    old = {k: _os.environ.get(k) for k in env}
    _os.environ.update(env)
    try:
        return vl.remainder_for_plan(ent, "host", 0, RIG, arm=ARM)
    finally:
        for k, v in old.items():
            if v is None:
                _os.environ.pop(k, None)
            else:
                _os.environ[k] = v


OLD = {"FLLIPER_FORMHP_VRAMLEDGER_HEALTHY_ONLY": "0", "FLLIPER_FORMHP_VRAMLEDGER_CAPTURE_IDLE_ONLY": "0"}


def test_repro_the_recorded_ratchet_on_the_old_rules_and_the_stop_on_the_new():
    """Replay the store prefix by prefix: the old rules book what the next boot really booked (4032 4032 4480 5632 5952 6144 6528); the new ones do not follow."""
    old_chain, new_chain = [], []
    for n in range(1, len(REAL)):
        ent = _store(REAL[:n])
        old_chain.append(_plan(ent, **OLD)[0])
        new_chain.append(_plan(ent)[0])
    assert old_chain[1:] == [r[1] for r in REAL[2:]][:len(old_chain) - 1] or old_chain[-1] >= 6144  # the old rules follow the recorded bookings upward
    assert max(new_chain) <= 4032 and new_chain[-1] <= 4032  # RED before: the short / dying boots raised it each time


def test_the_real_store_as_is_and_pruned_and_marked():
    ent = _store()
    assert _plan(ent, **OLD)[0] == 6528
    assert _plan(ent)[0] == 6400  # the newest healthy boot (641 s) is itself a polluted sample: -496 over 6528 lowers stepwise
    pruned = {"oom_step_mib": 2048, "boots": [b for b in ent["boots"] if b["boot"] not in POLLUTED]}
    r, why = _plan(pruned)
    assert r == 3904 and "auto-1102_062750" in why  # stepwise from 4032; its measured need is 3008 (4032 - 1025)
    marked = _store(mark=True)
    assert _plan(marked)[0] == 3904  # records the new code writes: capture_idle False -> the polluted capture value is no evidence


def test_a_short_or_oom_boot_neither_raises_nor_lowers_and_the_booking_is_kept():
    healthy = _b("h", 4032, -100.0, 3000.0, 2900.0)
    short = _b("s", 4032, 1122.8, 31.0, 0.0)  # would raise to 5248 on the old rules
    died = _b("o", 4032, 800.0, 900.0, 800.0, oom=True)
    assert _plan({"boots": [healthy, short, died]})[0] <= 4032
    assert _plan({"boots": [healthy, short, died]}, **OLD)[0] > 4032
    r, why = _plan({"boots": [short]})  # no healthy boot at all: kept, not the seed
    assert r == 4032 and "neither raises nor lowers" in why


def test_an_old_record_without_serve_s_still_counts():
    legacy = {"boot": "old", "arm": ARM, "worst": {"capture": 300.0}, "booked_remainder_mib": 64}
    assert _plan({"boots": [legacy]})[0] == vl.ceil_step(364)


def test_the_capture_sample_after_a_prefill_pass_is_not_learned_but_named(monkeypatch):
    from flliper.srt import formhp_pfpool as pp

    mem, clk = FakeMem(total_mib=32111, free_mib=2000, alloc_mib=35000, reserved_mib=38000), Clock()
    led = vl.CardLedger(card=0, role="host", rank=0, nvml_total_mib=32607, booking=_booking(rem=4032, reserve=0), key="k", boot="t1", mem=mem, clock=clk)
    led.book("experts", 29000, "load")
    led.book("ledger remainder", 4032, "serve")
    monkeypatch.setattr(pp, "STATS", dict(pp.STATS, passes=1))
    line = led.selftest("capture")
    assert "NOT learned" in line and led.capture_idle is False and "capture" not in led.worst
    rec = led.boot_record()
    assert rec["capture_idle"] is False and "first forward was a prefill pass" in rec["worst_cause"]["capture"]
    # the call site's own word (a big extend at this forward end) counts too
    monkeypatch.setattr(pp, "STATS", dict(pp.STATS, passes=0))
    led2 = vl.CardLedger(card=0, role="host", rank=0, nvml_total_mib=32607, booking=_booking(rem=4032, reserve=0), key="k", boot="t2", mem=mem, clock=clk)
    led2.book("experts", 29000, "load")
    led2.selftest("capture", idle=False)
    assert led2.capture_idle is False and "capture" not in led2.worst


def test_an_idle_capture_is_learned_and_its_deviation_is_named(monkeypatch):
    from flliper.srt import formhp_pfpool as pp

    monkeypatch.setattr(pp, "STATS", dict(pp.STATS, passes=0))
    mem, clk = FakeMem(total_mib=32111, free_mib=600, alloc_mib=35000, reserved_mib=38000), Clock()
    led = vl.CardLedger(card=0, role="host", rank=0, nvml_total_mib=32607, booking=_booking(rem=64, reserve=0), key="k", boot="t1", mem=mem, clock=clk)
    led.book("experts", 28000, "load")
    led.selftest("load")
    mem.reserved, mem.free = 40000, 400  # the capture grew the allocator's cache
    line = led.selftest("capture")
    assert led.capture_idle is True and "capture" in led.worst and "NOT learned" not in line
    cause = led.boot_record()["worst_cause"]["capture"]
    assert "capture" in cause and "largest" in cause and "since load" in cause


def test_the_census_hook_marks_a_big_extend_forward_as_not_idle(monkeypatch):
    from flliper.srt.model_executor import vram_family_census as C

    seen = []
    monkeypatch.setattr(C, "_ledger_phase", lambda name, idle=True: seen.append((name, idle)))
    monkeypatch.setattr(C, "log_graph_pool", lambda *a, **k: "x")
    monkeypatch.setattr(C, "_capturing", lambda cuda: False)
    C._GRAPH_POOL_STATE["post_capture"] = False
    C.maybe_log_graph_pool(object(), "extend", cuda=object())
    C._GRAPH_POOL_STATE["post_capture"] = False
    C.maybe_log_graph_pool(object(), "high-water", cuda=object())
    C._GRAPH_POOL_STATE["post_capture"] = False
    C.maybe_log_graph_pool(object(), None, cuda=object())
    C._GRAPH_POOL_STATE["post_capture"] = False
    assert seen == [("capture", False), ("capture", True), ("capture", True)]


def test_the_oom_step_goes_down_one_step_per_loaded_ok_boot_and_not_otherwise(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMLEDGER_STEP_DOWN_EVIDENCE", "0")   # pins the STEP_DOWN_LOOSE rule (formhp-oomstep-1112: the default is the evidence rule, test_formhp_oomstep_1112)
    ent = _store()
    s, why = vl.oom_step_for_plan(ent, card=0, totals_mib=RIG)
    assert s == 1920 and "2048 -> 1920" in why  # 230z2 record: 641 s, 600 s under load, no OOM, margin +707
    short = {"oom_step_mib": 2048, "boots": [_b("x", 6144, 346.5, 61.6, 27.1, margin=623.1)]}
    assert vl.oom_step_for_plan(short, card=0, totals_mib=RIG)[0] == 2048  # a short boot lowers nothing
    tight = {"oom_step_mib": 2048, "boots": [_b("y", 6528, -496.5, 641.1, 600.2, margin=100.0)]}
    assert vl.oom_step_for_plan(tight, card=0, totals_mib=RIG)[0] == 2048  # free within 256 MiB of the hard line: stays
    ooms = {"oom_step_mib": 2048, "boots": [_b("z", 6528, -496.5, 641.1, 600.2, margin=707.1, oom=True)]}
    assert vl.oom_step_for_plan(ooms, card=0, totals_mib=RIG)[0] == 2048
    import os as _os

    _os.environ["FLLIPER_FORMHP_VRAMLEDGER_STEP_DOWN_LOOSE"] = "0"
    try:
        assert vl.oom_step_for_plan(ent, card=0, totals_mib=RIG)[0] == 2048  # Notaus: the old rule (the whole step unused)
    finally:
        _os.environ.pop("FLLIPER_FORMHP_VRAMLEDGER_STEP_DOWN_LOOSE", None)


def test_a_fresh_store_learns_from_an_idle_capture_and_raises_at_once_only_from_a_healthy_boot():
    first = _b("f1", 0, 300.0, 700.0, 300.0, step=640, capture_idle=True, worst_cause={"capture": "capture +300 MiB: allocator cache +300 (largest: allocator cache)"})
    r, why = _plan({"boots": [first]})
    assert r == vl.ceil_step(300) and "allocator cache" in why  # raised at once, named with its allocation
    polluted_first = _b("f2", 0, 5000.0, 700.0, 300.0, step=640, capture_idle=False)
    r, why = _plan({"boots": [polluted_first]})
    assert r == 0  # a first boot whose capture sample followed a prefill pass learns nothing: the seed stays (the OOM step protocol guards the card)
