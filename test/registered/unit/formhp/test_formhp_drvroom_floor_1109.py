# SPDX-License-Identifier: Apache-2.0
"""formhp-drvroom-floor-1109 (CPU only): a mapping never takes the card below its floor beside an open prefill need.

Evidence: boot 7xb2 rev 357242430 ``boot_weg2_dkrnfnvfp4bbar1sw311091951_357242430f_1109_195146.D.log`` l.93400-93836, card 0 = RTX 5090, died of a torch OOM:
  CHUNK-FIT rows=7744 need=1264 MiB avail=4263 (free 2349 + cache 5960 - graph-private 1073), side-booked 1408;
  CHUNK-ROOM give 14 MiB (was 4089) for a 0-row chunk ... "card free 6901 MiB pays 4075 of 4089 MiB" (the budget read BEFORE the map-up was queued);
  FORMHP-DRVROOM "a 2429 MiB mapping beside 2701 MiB driver-free: torch's unused cache handed back first (now 2701 MiB free; trims=1; near-OOM line 400 MiB)" -- the
           mapping went ahead (the rule was "never a refusal"): 272 MiB free, UNDER the near-OOM line, with ``{chunk room lent 14, prefill chunk 1265}`` open;
  VRAMLEDGER OOM tried 48 MiB with 7 MiB free, booked=31444 -> scheduler exception in the prefill extend -> server dead.
The map-up ran on the map thread beside the rounds; the free bytes the give-back's budget saw (6901) were gone when it ran (2701). Pinned:
  (1) the driver-room rule after the trim: driver-free - mapping >= the card's floor + the open chunk need the room does not pay; a mapping that breaks it is REFUSED
      (rc -12, the saver is not called, nothing mapped, the line names it) -- the exact numbers above;
  (2) a mapping that fits maps as before; the near-OOM line alone (no open need, no ledger) is the old line;
  (3) the open need counts: 900 MiB left beside 1251 MiB of need the room does not pay is refused though it is above the near-OOM line;
  (4) a refused batch rolls back cleanly: the restore calls (no growth) still reach the saver, the arena stays at its rows;
  (5) the callers wait: ``HostKvElastic.shrink`` raises ElasticRefused (named), a map-up refused on the map thread leaves the rows lent and owed (no error line, counted);
  (6) the ledger's open need beyond the room / floor; the constant is one value in both modules.
"""
from __future__ import annotations

import concurrent.futures
import importlib.util
import logging
import os
import sys
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

import test_formhp_mapup_fast_1107 as mf  # noqa: E402
import test_formhp_roomprice_1103 as rp  # noqa: E402
from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.srt import formhp_vram_ledger as vl  # noqa: E402
from flliper.srt.pdflip import d_seat_vram as V  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

MIB = 1 << 20


def _sibling(name):
    spec = importlib.util.spec_from_file_location(f"_drv_{name}", Path(__file__).with_name(f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


VT = _sibling("test_formhp_vramledger_1029")   # FakeMem / _booking / _store


class Spans(mf.CountingSpans):
    """The real set_spans / room logic over a fake driver whose trim returns NOTHING (7xb2: "now 2701 MiB free")."""

    def __init__(self, free_mib=10_000):
        super().__init__(free_mib=free_mib)
        self.mapped = {}                  # allocation ptr -> physical bytes mapped now (what ``tms_alloc_info`` reports): a restore plan is smaller than it, a map-up's is larger
        inner = self._set

        self._growth = []                 # per native call: plan bytes - the allocation's mapped bytes before it (> 0 = the call grew the card's use)

        def native(ptr, n, lo, hi, now):
            plan = sum(int(hi[i]) - int(lo[i]) for i in range(int(n.value)))
            self._growth.append(plan - int(self.mapped.get(int(ptr.value), 0)))
            rc = inner(ptr, n, lo, hi, now)
            if rc == 0:
                self.mapped[int(ptr.value)] = plan
            return rc

        self._set = native

    def info(self, ptr):
        return V.AllocInfo(1 << 30, int(self.mapped.get(int(ptr), 0)), 0, True)

    def growth_calls(self):
        return list(self._growth)

    def _trim_cache(self):
        self.trims += 1


@pytest.fixture
def led(monkeypatch):
    mem = VT.FakeMem(total_mib=32111)
    led = vl.CardLedger(card=0, role="host", rank=0, nvml_total_mib=32607, booking=VT._booking(), key="k", boot="t1", mem=mem)
    led.book("experts", 29000, "load")
    old = vl._CARD["ledger"]
    vl._CARD["ledger"] = led
    yield led
    vl._CARD["ledger"] = old


_store = VT._store


def _need_open(room_mib=14, need_mib=1265):
    """The 7xb2 scopes at the OOM: ``{chunk room lent 14, prefill chunk 1265}``."""
    vl.hold("chunk room lent (held)", room_mib, lent=True)
    vl.hold("prefill chunk (FORMHP-CHUNK-FIT need)", need_mib, lent=True)


def _scene(free_after_mib, led_floor=None):
    """An arena two layers' worth below its boot rows and a spans object whose driver-free is ``growth + free_after``: the map-up to the boot rows leaves ``free_after`` MiB."""
    sp = Spans(free_mib=1)
    ar = rp._arena(L=6, seed=3)
    ar.spans = sp
    for b, size, ms in ar._allocs:
        sp.mapped[int(b)] = int(V.span_bytes(ar._plan(size, ms, ar.slots_boot)))
    low = max(ke.MIN_HOST_SLOTS, ar.slots_boot - 12)
    ar.rows_on = ar.slots_boot
    sp.free = 100_000 * MIB    # the set-up's own shrink (the fake ``info`` says nothing is mapped, so every call looks growing): a card with room
    assert ar.apply_plans(low) == 0
    ar.commit_rows(low)
    sp.calls.clear()
    growth = int(ar.mapped(ar.slots_boot) - ar.mapped(low))
    assert growth > 0
    sp.free = growth + int(free_after_mib * MIB)
    sp.before = dict(sp.mapped)      # the physical bytes of every allocation before the map-up under test
    return sp, ar, low, growth


# ---- (1) the 7xb2 scene ------------------------------------------------------------------------------------------------------------------
def test_the_7xb2_scene_the_mapping_that_left_272_mib_beside_an_open_need_is_refused(led, caplog):
    _need_open()
    sp, ar, low, growth = _scene(272)           # 2701 MiB free, a 2429 MiB mapping: 272 MiB left
    with caplog.at_level(logging.WARNING):
        rc = ar.apply_plans(ar.slots_boot)
    assert rc == V.ROOM_REFUSED_RC == -12
    assert sp.mapped == sp.before, "something was mapped beside the floor"   # (the roll-back re-applies the plan that stands: no growth)
    assert all(int(hi_lo) <= 0 for hi_lo in sp.growth_calls()), "a growing call reached the saver"
    assert ar.rows_on == low
    assert any("FORMHP-DRVROOM REFUSED" in r.getMessage() and "under the floor" in r.getMessage() and "open prefill chunk need beyond the room 1251" in r.getMessage()
               for r in caplog.records)
    assert sp.room_refusals == 1


def test_the_same_mapping_with_room_to_spare_maps_as_before(led):
    _need_open()
    sp, ar, low, growth = _scene(led.floor_mib() + 1251 + 5)
    assert ar.apply_plans(ar.slots_boot) == 0 and sp.calls


def test_without_an_open_need_and_a_ledger_the_near_OOM_line_alone_is_the_old_rule(monkeypatch):
    monkeypatch.setitem(vl._CARD, "ledger", None)
    sp, ar, low, growth = _scene(V.DRIVER_ROOM_MIB + 1)
    assert ar.apply_plans(ar.slots_boot) == 0
    sp2, ar2, low2, growth2 = _scene(V.DRIVER_ROOM_MIB - 130)
    assert ar2.apply_plans(ar2.slots_boot) == V.ROOM_REFUSED_RC and sp2.mapped == sp2.before


# ---- (3) the open need counts ---------------------------------------------------------------------------------------------------------------
def test_the_open_need_beyond_the_room_counts_above_the_near_OOM_line(led):
    _need_open()
    sp, ar, low, growth = _scene(led.floor_mib() + 300)   # 300 MiB over the card's floor, under floor + 1251
    assert ar.apply_plans(ar.slots_boot) == V.ROOM_REFUSED_RC and sp.mapped == sp.before
    vl.hold("chunk room lent (held)", 1265, lent=True)   # the room pays the whole need: nothing beyond it
    sp2, ar2, low2, growth2 = _scene(led.floor_mib() + 300)
    assert ar2.apply_plans(ar2.slots_boot) == 0


# ---- (4) a refused batch rolls back cleanly -------------------------------------------------------------------------------------------------
def test_a_refusal_in_the_middle_of_a_map_up_rolls_back_through_the_saver(led):
    sp, ar, low, growth = _scene(5000)

    def eat(i):
        if i == 10:
            sp.free = 100 * MIB     # a consumer grew beside the map-up: the 16th call's re-check finds the card under its floor

    sp.on_call = eat
    rc = ar.apply_plans(ar.slots_boot)
    assert rc == V.ROOM_REFUSED_RC and ar.rows_on == low
    n_before_refusal = 15
    assert len(sp.calls) > n_before_refusal, "the restore calls of the roll-back must reach the saver (no growth: never refused)"
    assert getattr(sp, "room_refusals", 0) >= 1


# ---- (5) the callers wait --------------------------------------------------------------------------------------------------------------------
def test_shrink_raises_a_named_elastic_refused_when_the_floor_refuses_the_map_up():
    import test_formhp_kv_elastic_1026 as kt

    w = kt._world()
    w.ex.grow(7000)
    w.spans.set_spans = lambda ptr, spans, now: V.ROOM_REFUSED_RC
    with pytest.raises(ke.ElasticRefused, match="driver-room floor"):
        w.ex.shrink(1000)


def test_a_map_up_refused_on_the_map_thread_leaves_the_rows_owed_without_an_error_line(caplog):
    import test_formhp_kv_elastic_1026 as kt

    w = kt._world()
    ex = w.ex
    ch = ke.Change("shrink", ex.tokens, ex.tokens, ex.k, ex.k)
    ch.arena_mib = 12.0
    fut = concurrent.futures.Future()
    fut.set_result((V.ROOM_REFUSED_RC, 1.0, 1.0))
    ex._mapup = {"k_to": ex.k + 1, "tokens_to": ex.tokens, "fut": fut, "t_submit": 0.0, "ch": ch, "a0": 0, "pipe": None}
    t0 = ex.transient
    ke.MAPUP_STATS.pop("floor_refused", None)
    with caplog.at_level(logging.WARNING):
        assert ex.mapup_finish() is None
    assert ex.room_owed is True and ex.transient == t0 + 12 * MIB
    assert ke.MAPUP_STATS["floor_refused"] == 1
    assert not any(r.levelno >= logging.ERROR for r in caplog.records)
    assert any("refused by the driver-room floor" in r.getMessage() for r in caplog.records)


# ---- (6) the ledger's figures ----------------------------------------------------------------------------------------------------------------
def test_the_ledger_names_the_open_need_beyond_the_room_and_the_floor(led):
    assert vl.open_need_beyond_room_mib() == 0.0
    _need_open(14, 1265)
    assert vl.open_need_beyond_room_mib() == 1251.0
    vl.hold("chunk room lent (held)", 2000, lent=True)
    assert vl.open_need_beyond_room_mib() == 0.0
    vl.hold("kept pass pool (FORMHP-PFPOOL)", 4000, lent=True)   # the kept pool's bytes are allocated already: not an open need
    assert vl.open_need_beyond_room_mib() == 0.0
    assert vl.card_floor_mib(400) == led.floor_mib() >= 400


def test_no_ledger_no_open_need(monkeypatch):
    monkeypatch.setitem(vl._CARD, "ledger", None)
    assert vl.open_need_beyond_room_mib() == 0.0 and vl.card_floor_mib(400) == 400


def test_the_return_code_is_one_value_in_both_modules():
    assert ke.ROOM_REFUSED_RC == V.ROOM_REFUSED_RC == -12
