# SPDX-License-Identifier: Apache-2.0
"""formhp-k4-overbook-1102: CHUNK-FIT never books a chunk over the physical card.

164649 (boot_weg2_dkrnfnvfp4bbar1sw311021646_26a8d41081_1102_164649.D.log, TP0, image 26a8d4108, PF_POOL=0, SIDE=0), the first wide prefill 7 s
after READY with a full queue:
  rows=2880  avail=3156 (free 163 + cache 3334 - graph-private 0), plan price; VRAMLEDGER OVERBOOKED 33428 > NVML 32607
  rows=5760  avail=4906 (free 1887 + cache 3359)  room lent 1786
  rows=10624 avail=6162 (free 3143 + cache 3359)  room lent 3044
  rows=15488 need=6386 avail=7414 (free 4395 + cache 3359) room lent 4861 -> CHUNK-EVEN 14912
  OOM tried 96 MiB with 1 MiB free, booked=32836 = entries 31310 + chunk 6387 - room 4861.
The plan priced ~0.41 MiB/row; the same image measured 0.55-0.74 MiB/row (PF_POOL=0 boot 14:52: 11959 MiB at 16256 rows).
CPU only, plain pytest, never -n.
"""

from __future__ import annotations

import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

from test_formhp_vramledger_1029 import FakeMem, _booking  # noqa: E402
from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
from flliper.srt import formhp_pfpool as pp  # noqa: E402
from flliper.srt import formhp_plan  # noqa: E402,F401 -- imported with the real torch (the tests stub torch afterwards)
from flliper.srt import formhp_vram_ledger as vl  # noqa: E402
from flliper.srt.planner import graph_pool_ledger as gpl  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

MIB = 1 << 20
ROOM = "chunk room lent (held)"
#: the four decisions of the first wide prefill: (free MiB, cache MiB, room lent MiB)
SEQ_164649 = ((163, 3334, 0), (1887, 3359, 1786), (3143, 3359, 3044), (4395, 3359, 4861))


@pytest.fixture(autouse=True)
def _env(tmp_path, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMLEDGER_FILE", str(tmp_path / "ledger.json"))
    for k in ("FLLIPER_FORMHP_CHUNK_FIT_LEDGER_CEILING", "FLLIPER_FORMHP_CHUNK_FIT_UNMEASURED_ANCHOR",
              "FLLIPER_FORMHP_CHUNK_FIT_LIVE_GRAPH_PRIVATE"):
        monkeypatch.delenv(k, raising=False)
    vl._CARD["ledger"] = None
    gpl._LAST_PRIVATE_FREE.update(bytes=None, excluded=0)
    yield
    vl._CARD["ledger"] = None
    gpl._LAST_PRIVATE_FREE.update(bytes=None, excluded=0)


def _ledger():
    led = vl.CardLedger(card=0, role="host", rank=0, nvml_total_mib=32607, booking=_booking(reserve=0), key="k", boot="164649",
                        mem=FakeMem(total_mib=32111))
    led.book("plan entries (weights, arena, KV, graph pools, decode allocator cache, ...)", 31310, "load")
    vl._CARD["ledger"] = led
    return led


def _card(monkeypatch, free, cache, allocated=28687):
    card = types.SimpleNamespace(
        cuda=types.SimpleNamespace(mem_get_info=lambda *a, **k: (int(free * MIB), 32607 * MIB),
                                   memory_reserved=lambda *a, **k: int((allocated + cache) * MIB),
                                   memory_allocated=lambda *a, **k: int(allocated * MIB),
                                   max_memory_allocated=lambda *a, **k: int(allocated * MIB), max_memory_reserved=lambda *a, **k: 0,
                                   reset_peak_memory_stats=lambda *a, **k: None, memory_stats=lambda: {},
                                   empty_cache=lambda: None, memory_snapshot=lambda *a, **k: []))
    monkeypatch.setitem(sys.modules, "torch", card)
    monkeypatch.setattr(cf.PW, "open_watch", lambda *a, **k: None, raising=False)
    monkeypatch.setattr(cf, "fill_transient_bytes", lambda: 84 * MIB)
    monkeypatch.setattr(cf, "side_transient_bytes", lambda: (0, 256 * MIB))
    monkeypatch.setattr(cf, "user_reserve_bytes", lambda: 0, raising=False)
    monkeypatch.setattr(cf, "_PLAN_DEFAULT", lambda rows: int(6386 * MIB * rows / 15488))  # the plan's price: 6386 MiB at 15488 rows
    monkeypatch.setattr(cf, "_kv_staging", lambda rows: 0)
    monkeypatch.setattr(cf, "cache_trim_line_bytes", lambda: 0)
    monkeypatch.setattr(pp, "on", lambda: False)  # PF_POOL=0 on 164649
    monkeypatch.setattr(pp, "pinned_general_bytes", lambda *a, **k: 0)
    monkeypatch.setattr(cf, "_segments_snapshot", lambda: ([], "fast"))  # no private pool free in the stand-in


def _need_mib(f, rows):
    return f._need_fn(f.demand_fit())(int(rows)) / MIB


def test_repro_164649_the_first_wide_prefill_stays_on_the_card(monkeypatch):
    led = _ledger()
    f = cf.ChunkFit(16384, 64)
    rows = 0
    for free, cache, room in SEQ_164649:
        led.hold(ROOM, room, lent=True) if room else None
        _card(monkeypatch, free, cache)
        f.cap = 16384  # the scheduler hook sets the cap every pass
        rows = f.decide(1, first_rem=312700)
    hard = 32607 - (31310 - 4861) - 400  # 5758 MiB physical room at the last decision
    assert rows <= 4096, rows  # unmeasured: the plan's price is a measurement only up to its anchor width
    assert _need_mib(f, rows) <= hard  # and the booking stays under the physical room
    assert led.booked_mib("serve") <= 32607  # the ledger never reads over the card (it read 32836 at the OOM)
    assert abs(led.hard_room_mib(cf.CHUNK_HOLD_NAME) - hard) < 1.0


def test_with_a_measured_sample_the_ledger_ceiling_holds_the_physical_limit(monkeypatch):
    """The image's measured 0.7357 MiB/row (11959 MiB at 16256 rows, PF_POOL=0 boot 14:52): at the card state CHUNK-FIT's own avail
    (7414 MiB) would take ~8.7k rows = ~6.4 GiB, over the 5758 MiB the card had unbooked."""
    led = _ledger()
    led.hold(ROOM, 4861, lent=True)
    _card(monkeypatch, 4395, 3359)
    f = cf.ChunkFit(16384, 64)
    f.sample = (16256, 11959 * MIB)
    rows = f.decide(1, first_rem=312700)
    hard = 32607 - (31310 - 4861) - 400
    assert _need_mib(f, rows) <= hard, (rows, _need_mib(f, rows), hard)
    assert f._avail // MIB <= int(hard) + cf.plan_line_mib()
    assert "ledger-ceiling" in f._said[1]


def test_no_ledger_no_ceiling(monkeypatch):
    _card(monkeypatch, 4395, 3359)
    f = cf.ChunkFit(16384, 64)
    f.sample = (16256, 11959 * MIB)
    f.decide(1, first_rem=312700)
    assert f._avail // MIB == 4395 + 3359 - 84 - 256  # the allocator's figure as before


def test_graph_private_free_is_measured_live_before_the_first_record(monkeypatch):
    """164649: no PDFLIP-GRAPH-POOL record before the first extend -> graph-private read 0 at every decision; the 14:44 boot of the same image
    subtracted 2052 MiB there. Now the first read takes the record from the allocator's segments."""
    _card(monkeypatch, 4395, 3359)
    segs = [{"segment_pool_id": (7, 0), "total_size": 4000 * MIB, "allocated_size": 1948 * MIB, "blocks": []},
            {"segment_pool_id": (0, 0), "total_size": 3000 * MIB, "allocated_size": 1000 * MIB, "blocks": []}]
    monkeypatch.setattr(cf, "_segments_snapshot", lambda: (segs, "fast"))
    assert gpl.last_private_free_or_none() is None
    assert cf.graph_private_free_bytes() == 2052 * MIB
    assert gpl.last_private_free_or_none() is not None  # the record now exists: no second snapshot


def test_the_unmeasured_anchor_lifts_with_the_first_sample(monkeypatch):
    led = _ledger()
    led.hold(ROOM, 4861, lent=True)
    _card(monkeypatch, 4395, 3359)
    f = cf.ChunkFit(16384, 64)
    f.decide(1, first_rem=312700)
    assert f.cap == 4096 and "unmeasured" in f._said[1]
    f.cap = 16384
    f.sample = (4096, int(0.62 * 4096) * MIB)  # this boot's first pass measured
    f.decide(1, first_rem=312700)
    assert f.cap == 16384  # measured from now on: the anchor no longer applies


def test_review56_a_pessimistic_ceiling_is_counted_and_names_the_largest_entries(monkeypatch, caplog):
    # formhp-ceiling-1112: the pessimistic ceiling is still counted and named; with the measured override ON the measured card decides above it (test_formhp_ceiling_measured_1112) --
    # this test pins the counting / naming of the book's own ceiling, the named fallback
    monkeypatch.setenv("FLLIPER_FORMHP_CHUNK_FIT_CEILING_MEASURED", "0")
    """Review 56: the ceiling binds while the allocator shows clearly more room (a booking the plan priced too high -- e.g. a capture double
    booking, review 44): ``ledger-ceiling-pessimistic n= gap_mib= top_entries=`` names it; the ceiling itself still holds."""
    import logging

    led = vl.CardLedger(card=0, role="host", rank=0, nvml_total_mib=32607, booking=_booking(reserve=0), key="k", boot="t",
                        mem=FakeMem(total_mib=32111))
    led.book("weights + arena", 25000, "load")
    led.book("graph pools", 2500, "load")
    led.book("graph pools (capture double booking)", 3000, "load")
    vl._CARD["ledger"] = led
    _card(monkeypatch, 4395, 3359)  # the allocator: avail 7414 MiB
    f = cf.ChunkFit(16384, 64)
    f.sample = (16256, 11959 * MIB)
    cp = getattr(cf, "CEILING_PESSIMISTIC", {"n": 0, "t": 0})
    n0 = cp["n"]
    cp["t"] = -1e18
    with caplog.at_level(logging.WARNING):
        f.decide(1, first_rem=312700)
    hard = 32607 - 30500 - 400  # 1707 MiB physical room by the ledger; ceiling 1707 + 1024 plan line = 2731 against avail 7414
    note = f._said[1]
    assert f"ledger-ceiling-pessimistic n={n0 + 1} gap_mib={7414 - (hard + cf.plan_line_mib())}" in note, note[-400:]
    assert "top_entries=weights + arena:25000,graph pools (capture double booking):3000,graph pools:2500" in note
    assert any("ledger-ceiling-pessimistic" in r.getMessage() for r in caplog.records)
    assert f._avail // MIB == hard + cf.plan_line_mib()  # the ceiling still holds


def test_review56_a_ceiling_within_512_mib_of_the_allocator_is_not_pessimistic(monkeypatch):
    led = _ledger()
    led.hold(ROOM, 4861, lent=True)
    ceiling = 5758 + cf.plan_line_mib()
    _card(monkeypatch, 4395, ceiling + 300 + 340 - 4395)  # avail = ceiling + 300 MiB (books 340): within the 512 MiB
    f = cf.ChunkFit(16384, 64)
    f.sample = (16256, 11959 * MIB)
    f.decide(1, first_rem=312700)
    assert "ledger-ceiling" in f._said[1] and "pessimistic" not in f._said[1]
