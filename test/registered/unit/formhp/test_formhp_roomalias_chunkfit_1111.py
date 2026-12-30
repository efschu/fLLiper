# SPDX-License-Identifier: Apache-2.0
"""formhp-roomalias-1111 (ROOM_ALIAS): lent arena rows stay MAPPED, so lending does not raise the driver-free bytes --
yet the pass pool allocates straight into those cells. CHUNK-FIT's ``avail`` must count the registered alias bytes as
room the pass can take; every threshold line (near-OOM, CACHE-TRIM) keeps reading the REAL driver-free. CPU only,
plain pytest, never -n. Pinned:
  (a) both avail_bytes call sites (decide, measure_event_avail): a fake alias ledger with free_bytes() = 700 MiB lifts
      avail by exactly 700 MiB over the alias-off figure;
  (b) switch off or module absent: avail is identical to today's figure (the helper answers 0, no exception);
  (c) ceiling_mapup_pending_bytes: the pending map-up term is shortened by the arena's alias_returning_bytes(k_to),
      never below 0; without the method the term is the plain mapped(k_to) - a0;
  (d) the lines stay the real driver value: free = 300 MiB real + alias 700 MiB -> the CACHE-TRIM line compares 300,
      avail computes on 1000.
"""
from __future__ import annotations

import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

from test_formhp_k4_overbook_1102 import _card  # noqa: E402  the shared CHUNK-FIT stand-in (fake torch + fixed books)
from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=60, suite="stage-a-test-cpu")

MIB = 1 << 20


def _bind_alias(monkeypatch, mod):
    """Bind the stand-in BOTH ways: ``from flliper.srt import name`` reads the PACKAGE attribute first when an earlier test
    file of the same pytest call already imported the real module -- the sys.modules entry alone is then bypassed."""
    monkeypatch.setitem(sys.modules, "flliper.srt.formhp_room_alias", mod)
    pkg = sys.modules.get("flliper.srt")
    if pkg is None:
        import flliper.srt  # noqa: F401 -- brings the package into sys.modules for the attribute bind
        pkg = sys.modules.get("flliper.srt")
    if pkg is not None:
        monkeypatch.setattr(pkg, "formhp_room_alias", mod, raising=False)


def _calm_pools():
    """Keep the pfpool gate deterministic in a combined run: without this, pools kept by an earlier test file could flip
    active_pool_is_alias() here (the fixture pattern of the existing pfpool tests, minimal subset)."""
    from flliper.srt import formhp_pfpool as pp

    pp._KEPT.clear()
    pp._KIND.clear()
    pp._FENCE.clear()


def _alias_module(monkeypatch, *, enabled=True, free_mib=700):
    """The alias ledger as the other module answers: enabled() + free_bytes() (registered, not yet given)."""
    mod = types.ModuleType("flliper.srt.formhp_room_alias")
    mod.enabled = lambda: bool(enabled)
    mod.free_bytes = lambda: int(free_mib * MIB)
    _bind_alias(monkeypatch, mod)
    _calm_pools()  # no kept pool + fake without total_bytes -> the gate answers True (next pool rides the alias)


def _calm_books(monkeypatch):
    """Deterministic books for the surplus event: fixed fill/side/reserve, no pending map-up term."""
    monkeypatch.setattr(cf, "fill_transient_bytes", lambda: 84 * MIB)
    monkeypatch.setattr(cf, "side_transient_bytes", lambda: (0, 0))
    monkeypatch.setattr(cf, "user_reserve_bytes", lambda: 0, raising=False)
    monkeypatch.setattr(cf, "ceiling_mapup_pending_bytes", lambda: 0)


def _fake_torch(free_mib):
    return types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: True, mem_get_info=lambda *a, **k: (int(free_mib * MIB), 32607 * MIB)))


# ---- (a) both avail_bytes call sites carry the alias bytes -------------------------------------------------------------------
def test_surplus_event_avail_rises_by_the_alias_bytes(monkeypatch):
    _calm_books(monkeypatch)
    tc = _fake_torch(3000)
    _alias_module(monkeypatch, enabled=False)
    off = cf.measure_event_avail(tc)
    _alias_module(monkeypatch, enabled=True, free_mib=700)
    on = cf.measure_event_avail(tc)
    assert off is not None and on is not None
    assert abs(on["avail_mib"] - off["avail_mib"] - 700) < 0.01, (off["avail_mib"], on["avail_mib"])


def test_decide_avail_rises_by_the_alias_bytes(monkeypatch):
    for k in ("FLLIPER_FORMHP_CHUNK_FIT_LEDGER_CEILING", "FLLIPER_FORMHP_CHUNK_STREAMS_FIX"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(cf, "ceiling_mapup_pending_bytes", lambda: 0)
    _card(monkeypatch, free=8000, cache=1000)

    _alias_module(monkeypatch, enabled=False)
    f_off = cf.ChunkFit(16384, 64)
    f_off.decide(1, first_rem=448)
    off = int(f_off._avail)

    _alias_module(monkeypatch, enabled=True, free_mib=700)
    f_on = cf.ChunkFit(16384, 64)
    f_on.decide(1, first_rem=448)
    on = int(f_on._avail)
    assert (on - off) // MIB == 700, (off // MIB, on // MIB)


# ---- (b) off switch / missing module = today's figure ------------------------------------------------------------------------
def test_alias_off_or_missing_keeps_today_avail(monkeypatch):
    _calm_books(monkeypatch)
    tc = _fake_torch(3000)
    # missing module: None on sys.modules AND on the package attribute halts the lazy lookup -> helper answers 0
    _bind_alias(monkeypatch, None)
    missing = cf.measure_event_avail(tc)
    _alias_module(monkeypatch, enabled=False)
    off = cf.measure_event_avail(tc)
    _alias_module(monkeypatch, enabled=True, free_mib=700)
    on = cf.measure_event_avail(tc)
    assert missing["avail_mib"] == off["avail_mib"]  # both = driver-free - books, alias not counted
    assert abs(off["avail_mib"] - (3000 - 84)) < 0.01, off["avail_mib"]
    assert abs(on["avail_mib"] - off["avail_mib"] - 700) < 0.01


# ---- (c) the pending map-up term shortens by the returning alias cells ------------------------------------------------------
def _kv_elastic(monkeypatch, mapped_mib, returning_mib):
    arena = types.SimpleNamespace(mapped=lambda k: int(mapped_mib * MIB))
    if returning_mib is not None:
        arena.alias_returning_bytes = lambda k: int(returning_mib * MIB)
    ex = types.SimpleNamespace(_mapup={"a0": 200 * MIB, "k_to": 8}, arena=arena)
    ke = types.SimpleNamespace(installed=lambda: ex)
    monkeypatch.setitem(sys.modules, "flliper.srt.formhp_kv_elastic", ke)


def test_ceiling_mapup_pending_shortens_but_never_goes_negative(monkeypatch):
    _kv_elastic(monkeypatch, mapped_mib=1000, returning_mib=300)
    assert cf.ceiling_mapup_pending_bytes() == 500 * MIB  # mapped 1000 - a0 200 - returning 300
    _kv_elastic(monkeypatch, mapped_mib=1000, returning_mib=900)
    assert cf.ceiling_mapup_pending_bytes() == 0  # 800 - 900 -> clamped at 0, never negative
    _kv_elastic(monkeypatch, mapped_mib=1000, returning_mib=None)
    assert cf.ceiling_mapup_pending_bytes() == 800 * MIB  # no alias_returning_bytes method: the plain term
    monkeypatch.setitem(sys.modules, "flliper.srt.formhp_kv_elastic", types.SimpleNamespace(installed=lambda: None))
    assert cf.ceiling_mapup_pending_bytes() == 0


# ---- (d) the lines keep reading the real driver value ------------------------------------------------------------------------
def test_lines_read_the_real_driver_free_while_avail_counts_the_alias(monkeypatch):
    for k in ("FLLIPER_FORMHP_CHUNK_FIT_LEDGER_CEILING", "FLLIPER_FORMHP_CHUNK_STREAMS_FIX"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(cf, "ceiling_mapup_pending_bytes", lambda: 0)
    _card(monkeypatch, free=300, cache=0)  # near-OOM-shaped card: driver-free 300 MiB, no cache
    monkeypatch.setattr(cf, "cache_trim_line_bytes", lambda: 320 * MIB)  # above the real 300, below 300 + alias 700
    seen = []

    def _trim(torch_mod, free_in, cache_in, ret_in, **kw):
        seen.append(int(free_in))
        return free_in, cache_in

    monkeypatch.setattr(cf, "trim_general_cache", _trim)
    cf.CACHE_TRIM.update(n=0, mib=0, t=-1e9, skipped_side=0)
    _alias_module(monkeypatch, enabled=True, free_mib=700)
    f = cf.ChunkFit(16384, 64)
    f.decide(1, first_rem=448)
    # the CACHE-TRIM line compared the REAL driver-free (300), not the alias-boosted 1000: the trim ran
    assert seen and seen[0] == 300 * MIB, seen
    # avail counts the alias room: 300 real + 700 alias + cache 0 - books (fill 84 + stage 256) = 660 MiB
    assert f._avail // MIB == 660, f._avail // MIB


def test_surplus_event_free_mib_stays_the_real_driver_value(monkeypatch):
    _calm_books(monkeypatch)
    _alias_module(monkeypatch, enabled=True, free_mib=700)
    ev = cf.measure_event_avail(_fake_torch(300))
    assert ev is not None
    assert abs(ev["free_mib"] - 300) < 0.01  # the line/free figure: real driver-free
    assert abs(ev["avail_mib"] - (300 + 700 - 84)) < 0.01  # avail: alias counted as room the pass can take
