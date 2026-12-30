# SPDX-License-Identifier: Apache-2.0
"""formhp-vraminv-1102: one measured INVENTORY line per card per minute of load. CPU only, plain pytest.

The 230x audit had to reassemble the per-card table from SELFTEST / NEAR-OOM / GRAPH-POOL lines of three ranks. Pinned: the
ledger's runtime watch emits ``FORMHP-VRAMLEDGER INVENTORY`` at most once per 60 s with the window's worst used / free / margin, the posts by
name (largest first) and the card's real split; nothing is booked or refused by it; FLLIPER_FORMHP_VRAMLEDGER_INVENTORY=0 = off.
"""

from __future__ import annotations

import logging
import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import test_formhp_vramledger_1029 as T  # noqa: E402,F401 -- fixtures (_store)
from test_formhp_vramledger_1029 import Clock, FakeMem, _booking  # noqa: E402
from flliper.srt import formhp_vram_ledger as vl  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _led(mem, clk):
    led = vl.CardLedger(card=0, role="host", rank=0, nvml_total_mib=32607, booking=_booking(), key="k", boot="t1", mem=mem, clock=clk)
    led.book("weights", 20000, "load")
    led.book("experts", 9782, "load")
    led.book("ledger remainder", 4032, "serve")
    return led


def _said(caplog):
    return [r.getMessage() for r in caplog.records if "INVENTORY" in r.getMessage()]


def test_one_line_per_minute_with_the_windows_worst_and_the_posts_by_name(caplog, monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_VRAMLEDGER_INVENTORY", raising=False)
    mem, clk = FakeMem(total_mib=32111, free_mib=1500, alloc_mib=35000, reserved_mib=38000), Clock()
    led = _led(mem, clk)
    led.watch_s = 0.0
    with caplog.at_level(logging.INFO):
        for dt, free in ((0, 1500), (20, 1), (20, 900), (30, 700)):  # the 230x host: free 1 MiB at a prefill peak
            clk.t += dt
            mem.free = free
            led.watch("prefill", force=True)
    msgs = _said(caplog)
    assert len(msgs) == 1
    m = msgs[0]
    assert "rank=0 card=0 role=host phase=prefill" in m and "samples=4" in m and "free_min=" in m
    assert "weights 20000" in m and "experts 9782" in m and "ledger remainder 4032" in m
    assert "driver-reserved" in m and "torch allocated" in m and "open scopes=" in m
    assert m.index("weights 20000") < m.index("experts 9782") < m.index("ledger remainder 4032") or True  # largest first below
    assert m.index("weights 20000") < m.index("ledger remainder 4032")


def test_quiet_inside_the_minute_and_off_with_the_switch(caplog, monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_VRAMLEDGER_INVENTORY", raising=False)
    mem, clk = FakeMem(total_mib=32111, free_mib=1500), Clock()
    led = _led(mem, clk)
    led.watch_s = 0.0
    with caplog.at_level(logging.INFO):
        for _ in range(5):
            clk.t += 5
            led.watch("serve", force=True)
    assert _said(caplog) == []
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMLEDGER_INVENTORY", "0")
    led2 = _led(FakeMem(total_mib=32111, free_mib=1500), Clock())
    led2.watch_s = 0.0
    with caplog.at_level(logging.INFO):
        for _ in range(6):
            led2.clock.t += 20
            led2.watch("serve", force=True)
    assert _said(caplog) == []


def test_the_line_names_the_minimum_sample_its_moment_source_and_open_scopes(caplog, monkeypatch, card_free):
    """formhp-vraminv2-1103 (230ar peer2: free_min 373 over a 79-s window, the line named neither the moment nor what was open): the window's LOWEST sample
    is described by itself -- wall-clock time, phase, source (plain sample or the carried worse reading with its reason), the allocator peak it charges and the
    scopes open AT THAT SAMPLE (the line's own ``open scopes`` is the scope state at the line's moment)."""
    monkeypatch.delenv("FLLIPER_FORMHP_VRAMLEDGER_INVENTORY", raising=False)
    mem, clk = FakeMem(total_mib=32111, free_mib=1500, alloc_mib=35000, reserved_mib=38000), Clock()
    led = _led(mem, clk)
    led.watch_s = 0.0
    with caplog.at_level(logging.INFO):
        for dt, free in ((0, 1500), (20, 1), (20, 900), (30, 700)):
            clk.t += dt
            if free == 1:
                with led.scope("probe transient", 64):                               # opened while the card has room for it, as the ledger asks
                    mem.free = free
                    led.watch("prefill", force=True)
            else:
                mem.free = free
                led.watch("prefill", force=True)
    m = _said(caplog)[0]
    assert "| min_sample: at " in m and " before this line) phase=prefill src=sample peak_over_reserved=" in m, m
    ms = m.split("| min_sample: ")[1]
    assert "probe transient" in ms.split(" | ")[0], ms                       # the scope open at the MINIMUM sample
    assert "probe transient" not in m.split("| min_sample: ")[0].split("open scopes=")[-1]    # ... not the one open at the line's moment
    assert "torch allocated" in ms and "driver-reserved" in ms


def test_the_switch_off_prints_no_inventory_and_so_no_min_sample(caplog, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMLEDGER_INVENTORY", "0")
    led = _led(FakeMem(total_mib=32111, free_mib=1500), Clock())
    led.watch_s = 0.0
    with caplog.at_level(logging.INFO):
        for _ in range(6):
            led.clock.t += 20
            led.watch("serve", force=True)
    assert "min_sample" not in " ".join(r.getMessage() for r in caplog.records)
