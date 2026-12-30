# SPDX-License-Identifier: Apache-2.0
"""formhp-pfroom-1113 (CPU only): the VRAM consumers beside the prefill room hold only what the chunk needs; the rest goes back BEFORE CHUNK-FIT reads the card.

BASIS-3 6429a75613 (boot_..._1113_085445): 'FORMHP-CHUNK-FIT rows=960 avail=2022 MiB' with open scopes {chunk room lent 3288, cold MCP convert pool 248, room-alias outside cut 405,
kept pass pool 1444}; 420 of 1313 CHUNK-FIT lines clamped by the ledger ceiling; 72 OVERBOOKED lines name the alias cut; the pass's real outside was 36 MiB on average (266 PASS lines)
against a priced 225 MiB. b11811fad1: the outside price was 128 MiB, the real outside allocations 168 / 172-204 MiB and an OOM killed the pass.

Postens: (1) room-alias outside cut booking ends at the CHUNK-FIT decision (the chunk's own need books its outside price), (2) cold MCP convert pool dropped when the budget no longer
pays it (before the chunk, not at the next wave), (3) kept pass pool surplus dropped before CHUNK-FIT when the rest of the queue cannot use it, (4) the outside price is never below the
outside allocation an OOM observed (measured). The lend / give-back mechanic is untouched (source check at the end).

MUTANTS (source): decide does not call the return; the pool trim ignores more_waiting; the OOM floor ignores served_by_pool."""
from __future__ import annotations

import os
import types

import pytest

from flliper.srt import formhp_chunk_fit as cf
from flliper.srt import formhp_kv_elastic as ke
from flliper.srt import formhp_pfpool as pp
from flliper.srt import formhp_vram_ledger as fvl
from flliper.srt.layers.moe import formhp_cold_stream as cs
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

MIB = 1 << 20
_SRC = os.path.dirname(cf.__file__)


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for n in ("FLLIPER_FORMHP_PFROOM_RETURN", "FLLIPER_FORMHP_PFPOOL_SURPLUS_TRIM", "FLLIPER_FORMHP_PFPOOL_OUTSIDE_OOM_FLOOR",
              "FLLIPER_FORMHP_ALIAS_OUTSIDE_BRIDGE_ONLY", "FLLIPER_FORMHP_COLD_MCP_TRIM"):
        monkeypatch.delenv(n, raising=False)
    saved_oom = list(pp._OUTSIDE_OOM)
    saved_active = bool(pp._PASS["active"])
    pp._OUTSIDE_OOM.clear()
    yield
    pp._OUTSIDE_OOM[:] = saved_oom
    pp._PASS["active"] = saved_active


# ---------------------------------------------------------------------------------------------------------------------------
# (4) the outside price covers what an OOM observed
# ---------------------------------------------------------------------------------------------------------------------------
def test_outside_oom_floor_is_noted_only_in_a_pass_and_unserved(monkeypatch):
    pp._PASS["active"] = False
    assert pp.note_outside_oom(168 * MIB) is False           # no pass in flight: not an outside of a pass
    pp._PASS["active"] = True
    assert pp.note_outside_oom(168 * MIB, served_by_pool=True) is False   # the kept pool is a candidate for it: not outside
    assert pp.oom_outside_bytes() == 0
    assert pp.note_outside_oom(168 * MIB) is True
    assert pp.note_outside_oom(204 * MIB) is True
    assert pp.note_outside_oom(172 * MIB) is True
    assert pp.oom_outside_bytes() == 204 * MIB                # the largest of the window: measured, not 128 flat
    assert pp.outside_bytes() >= 204 * MIB                    # the boot's outside max carries it (the price memo key reads outside_bytes last)


def test_outside_price_never_below_the_oom_observed_outside(monkeypatch):
    pp._PASS["active"] = True
    monkeypatch.setattr(pp, "_outside_price_learned", lambda rows, fresh=None: 0)       # 'learned per form; boot max 0' (b11811fad1)
    monkeypatch.setattr(pp, "ctx_outside_floor_bytes", lambda rows: 128 * MIB)          # the context buffer's class block: the flat 128
    assert pp.outside_price_bytes(10304) == 128 * MIB
    pp.note_outside_oom(204 * MIB)
    assert pp.outside_price_bytes(10304) == 204 * MIB


def test_outside_oom_window_keeps_the_last_four(monkeypatch):
    pp._PASS["active"] = True
    for mb in (900, 100, 120, 130, 140):
        pp.note_outside_oom(mb * MIB)
    assert pp.oom_outside_bytes() == 140 * MIB                # the 900 left the window of the last OUTSIDE_OOM_KEEP=4


def test_outside_oom_floor_switch_off(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PFPOOL_OUTSIDE_OOM_FLOOR", "0")
    pp._PASS["active"] = True
    assert pp.note_outside_oom(204 * MIB) is False
    assert pp.oom_outside_bytes() == 0


def test_ledger_observer_feeds_the_floor_with_the_census_verdict():
    import inspect

    src = inspect.getsource(fvl.CardLedger.install_oom_observer)
    assert "note_outside_oom" in src and 'served_by_pool=bool(_v and (_v.get("serves") or {}).get("kept"))' in src


# ---------------------------------------------------------------------------------------------------------------------------
# (3) the kept pass pool's surplus
# ---------------------------------------------------------------------------------------------------------------------------
def _pool_world(monkeypatch, whole_mib, pool_mib, widen_mib=0, active=False):
    monkeypatch.setattr(pp, "on", lambda: True)
    monkeypatch.setitem(pp._KEPT, "pass", object())
    monkeypatch.setattr(pp, "kept_whole_free_bytes", lambda: whole_mib * MIB)
    monkeypatch.setattr(pp, "price_parts", lambda rows: {"pool": pool_mib * MIB, "widen": widen_mib * MIB})
    pp._PASS["active"] = active


def test_kept_surplus_is_whole_free_over_a_fresh_pools_own_price_and_slack(monkeypatch):
    saved = dict(pp._KEPT)
    try:
        _pool_world(monkeypatch, whole_mib=2131, pool_mib=500, widen_mib=700)   # 09:xx CHUNK-FIT rows=384: pool-kept-free 2131
        assert pp.kept_surplus_bytes(384) == (2131 - 700 - pp.SURPLUS_SLACK_MIB) * MIB   # the LARGER of pool / widen price: a drop never prices the pass above
        _pool_world(monkeypatch, whole_mib=600, pool_mib=500)
        assert pp.kept_surplus_bytes(384) == 0                                    # 600 < 500 + 128: nothing to give back
    finally:
        pp._KEPT.clear()
        pp._KEPT.update(saved)


def test_surplus_trim_waits_for_a_measured_cheap_drop(monkeypatch):
    saved = dict(pp._KEPT)
    calls = []
    try:
        monkeypatch.setattr(pp, "release", lambda why="give-back": calls.append(why) or 1500 * MIB)
        _pool_world(monkeypatch, whole_mib=2000, pool_mib=500)
        monkeypatch.setattr(pp, "drop_cost_ms", lambda: None)                      # unmeasured: kept (review 47: no cost assumed)
        assert pp.surplus_trim(384) == 0 and calls == []
        monkeypatch.setattr(pp, "drop_cost_ms", lambda: 2150.0)                    # a costly drop stays under ChunkFit._drop_option's break-even
        assert pp.surplus_trim(384) == 0 and calls == []
        monkeypatch.setattr(pp, "drop_cost_ms", lambda: 20.0)                      # BASIS-3: empty 6.5 + regrow 13 ms
        assert pp.surplus_trim(384) == 1500 * MIB and calls == ["surplus"]
    finally:
        pp._KEPT.clear()
        pp._KEPT.update(saved)


def test_surplus_trim_drops_only_a_real_surplus_and_never_in_a_pass(monkeypatch):
    saved = dict(pp._KEPT)
    calls = []
    try:
        monkeypatch.setattr(pp, "drop_cost_ms", lambda: 20.0)
        monkeypatch.setattr(pp, "release", lambda why="give-back": calls.append(why) or 1500 * MIB)
        _pool_world(monkeypatch, whole_mib=2000, pool_mib=500)
        assert pp.surplus_trim(384) == 1500 * MIB and calls == ["surplus"]
        calls.clear()
        _pool_world(monkeypatch, whole_mib=700, pool_mib=500)                     # surplus 72 MiB < SURPLUS_MIN_MIB
        assert pp.surplus_trim(384) == 0 and calls == []
        _pool_world(monkeypatch, whole_mib=2000, pool_mib=500, active=True)       # a pass in flight: never
        assert pp.surplus_trim(384) == 0 and calls == []
        _pool_world(monkeypatch, whole_mib=2000, pool_mib=500)
        monkeypatch.setenv("FLLIPER_FORMHP_PFPOOL_SURPLUS_TRIM", "0")
        assert pp.surplus_trim(384) == 0 and calls == []
    finally:
        pp._KEPT.clear()
        pp._KEPT.update(saved)


# ---------------------------------------------------------------------------------------------------------------------------
# (1) the room-alias outside cut booking
# ---------------------------------------------------------------------------------------------------------------------------
def test_alias_outside_release_ends_the_booking(monkeypatch):
    holds = {}
    monkeypatch.setattr(fvl, "held_mib", lambda name: holds.get(name))
    monkeypatch.setattr(fvl, "hold", lambda name, mib, **kw: holds.__setitem__(name, float(mib)) if mib > 0 else holds.pop(name, None))
    ke._alias_outside_book(405.0)
    assert holds[ke._ALIAS_OUTSIDE_HOLD] == 405.0
    assert ke.alias_outside_release("chunk-fit") == 405.0                          # the inventory's 405 MiB
    assert ke._ALIAS_OUTSIDE_HOLD not in holds
    assert ke.alias_outside_release("chunk-fit") == 0.0                            # nothing left: no line, no call


def test_alias_outside_release_switch_off_keeps_the_booking(monkeypatch):
    holds = {}
    monkeypatch.setattr(fvl, "held_mib", lambda name: holds.get(name))
    monkeypatch.setattr(fvl, "hold", lambda name, mib, **kw: holds.__setitem__(name, float(mib)) if mib > 0 else holds.pop(name, None))
    ke._alias_outside_book(405.0)
    monkeypatch.setenv("FLLIPER_FORMHP_ALIAS_OUTSIDE_BRIDGE_ONLY", "0")
    assert ke.alias_outside_release("chunk-fit") == 0.0 and holds[ke._ALIAS_OUTSIDE_HOLD] == 405.0
    ke._alias_outside_book(0.0)


# ---------------------------------------------------------------------------------------------------------------------------
# (2) the cold MCP convert pool
# ---------------------------------------------------------------------------------------------------------------------------
def _stream(held_mib):
    st = object.__new__(cs.GpuStreamColdWave)
    st.stats = {}
    st.device = "cuda:0"
    st._mcp = {"k": object()}
    st._mcp_bytes = held_mib * MIB
    st._mcp_scr = None
    st._mcp_sig = None
    st._mcp_scr_bytes = 0
    return st


def test_mcp_pool_is_dropped_before_the_chunk_when_the_budget_is_gone(monkeypatch):
    booked = []
    monkeypatch.setattr(cs.GpuStreamColdWave, "_mcp_book", lambda self: booked.append(self._mcp_held_bytes()))
    st = _stream(248)                                                              # the inventory's 248 MiB
    monkeypatch.setattr(st, "_mcp_budget_mib", lambda now=None: 0, raising=False)
    cs._MCP_STREAMS.add(st)
    try:
        assert cs.mcp_trim_for_chunk("chunk-fit") == 248.0
        assert st._mcp is None and st._mcp_held_bytes() == 0 and booked and booked[-1] == 0   # ledger hold back to 0
        assert cs.mcp_trim_for_chunk("chunk-fit") == 0.0                           # nothing held now
    finally:
        cs._MCP_STREAMS.discard(st)


def test_mcp_pool_that_the_budget_still_pays_stays(monkeypatch):
    monkeypatch.setattr(cs.GpuStreamColdWave, "_mcp_book", lambda self: None)
    st = _stream(100)
    monkeypatch.setattr(st, "_mcp_budget_mib", lambda now=None: 256, raising=False)
    cs._MCP_STREAMS.add(st)
    try:
        assert cs.mcp_trim_for_chunk("chunk-fit") == 0.0 and st._mcp is not None
    finally:
        cs._MCP_STREAMS.discard(st)


def test_mcp_trim_switch_off(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_COLD_MCP_TRIM", "0")
    monkeypatch.setattr(cs.GpuStreamColdWave, "_mcp_book", lambda self: None)
    st = _stream(248)
    monkeypatch.setattr(st, "_mcp_budget_mib", lambda now=None: 0, raising=False)
    cs._MCP_STREAMS.add(st)
    try:
        assert cs.mcp_trim_for_chunk("chunk-fit") == 0.0 and st._mcp is not None
    finally:
        cs._MCP_STREAMS.discard(st)


# ---------------------------------------------------------------------------------------------------------------------------
# CHUNK-FIT: all three before the card is read
# ---------------------------------------------------------------------------------------------------------------------------
class _T:
    def __init__(self):
        self.empties = 0
        self.cuda = types.SimpleNamespace(empty_cache=self._empty)

    def _empty(self):
        self.empties += 1


def _fit_world(monkeypatch, pool_returns=1500 * MIB):
    log = []
    monkeypatch.setattr(ke, "alias_outside_release", lambda why="x": log.append("alias") or 405.0)
    monkeypatch.setattr(cs, "mcp_trim_for_chunk", lambda why="x": log.append("mcp") or 94.0)
    monkeypatch.setattr(pp, "on", lambda: True)
    monkeypatch.setattr(pp, "surplus_trim", lambda rows, why="x": log.append(("pool", rows)) or pool_returns)
    return log


def test_pre_chunk_returns_runs_all_three_and_empties_only_after_the_pool(monkeypatch):
    log = _fit_world(monkeypatch)
    t = _T()
    me = types.SimpleNamespace(_haus_even_rows=lambda rows, first_rem: rows, page=64, cap=16384)
    cf.ChunkFit._pre_chunk_returns(me, t, 900, False)
    assert log == ["alias", "mcp", ("pool", 960)]                                  # rows: the rest 900 rounded up to the page
    assert t.empties == 1


def test_pre_chunk_returns_leaves_the_pool_when_more_may_follow_or_the_rest_is_unknown(monkeypatch):
    log = _fit_world(monkeypatch)
    t = _T()
    me = types.SimpleNamespace(_haus_even_rows=lambda rows, first_rem: rows, page=64, cap=16384)
    cf.ChunkFit._pre_chunk_returns(me, t, 900, True)                               # another request can be seated behind it: the width is unknown
    cf.ChunkFit._pre_chunk_returns(me, t, None, False)
    assert [e for e in log if isinstance(e, tuple)] == [] and t.empties == 0
    assert log.count("alias") == 2 and log.count("mcp") == 2                       # the two other postens do not depend on the forecast


def test_pre_chunk_returns_width_is_capped_by_the_chunk_cap(monkeypatch):
    log = _fit_world(monkeypatch)
    me = types.SimpleNamespace(_haus_even_rows=lambda rows, first_rem: rows, page=64, cap=4096)
    cf.ChunkFit._pre_chunk_returns(me, _T(), 20000, False)
    assert ("pool", 4096) in log


def test_pre_chunk_returns_no_empty_cache_without_a_pool_drop(monkeypatch):
    log = _fit_world(monkeypatch, pool_returns=0)
    t = _T()
    cf.ChunkFit._pre_chunk_returns(types.SimpleNamespace(_haus_even_rows=lambda rows, first_rem: rows, page=64, cap=16384), t, 900, False)
    assert t.empties == 0


def test_pre_chunk_returns_master_switch(monkeypatch):
    log = _fit_world(monkeypatch)
    monkeypatch.setenv("FLLIPER_FORMHP_PFROOM_RETURN", "0")
    cf.ChunkFit._pre_chunk_returns(types.SimpleNamespace(_haus_even_rows=lambda rows, first_rem: rows, page=64, cap=16384), _T(), 900, False)
    assert log == []


def test_a_failing_posten_does_not_stop_the_others(monkeypatch):
    log = _fit_world(monkeypatch)

    def boom(why="x"):
        raise RuntimeError("no ledger")

    monkeypatch.setattr(ke, "alias_outside_release", boom)
    cf.ChunkFit._pre_chunk_returns(types.SimpleNamespace(_haus_even_rows=lambda rows, first_rem: rows, page=64, cap=16384), _T(), 900, False)
    assert "mcp" in log and ("pool", 960) in log


def test_decide_calls_the_return_before_it_reads_the_card():
    src = open(os.path.join(_SRC, "formhp_chunk_fit.py")).read()
    d = src[src.index("    def decide(self, forward_ct"):]
    assert d.index("self._pre_chunk_returns(torch, first_rem, more_waiting)") < d.index("free, _total = _driver_free(torch)")


# ---------------------------------------------------------------------------------------------------------------------------
# the lend / give-back mechanic is untouched
# ---------------------------------------------------------------------------------------------------------------------------
def test_the_lend_and_give_back_mechanic_is_not_edited():
    src = open(os.path.join(_SRC, "formhp_kv_elastic.py")).read()
    assert src.count("_alias_outside_book(0.0)") >= 4                              # the give-back start / grow-failure / room-back ends are still there
    assert "def _alias_budget_bytes" in src and "self.arena.alias_budget = self._alias_budget_bytes()" in src
