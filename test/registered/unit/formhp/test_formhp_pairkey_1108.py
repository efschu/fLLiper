# SPDX-License-Identifier: Apache-2.0
"""formhp-pairkey-1108: the pair plan's placement check without a crc over the whole mirror on the scheduler thread. CPU only.

``_tables_fp`` (exact crc of tier_of / slot_of / cpu_row, 168 KiB at 48 x 512) ran twice per pair-plan cycle on the scheduler thread
(hand-over + take, ~61k calls in boot f2579097c8). Now the hand-over passes ``(id(tables), gen)``; the plan thread copies the rows before it plans and returns
the movers' homes and the touched layers' rows; the take (``_pre_fp_ok``):
  1. checks every mover's home LIVE (O(movers), whatever the generation says) -- source moved / other tier / cpu row changed -> refused (pair_src_reject);
  2. takes the plan in O(1) while the generation stands (pair_recheck_skip);
  3. else compares only the touched layers' rows (pair_rows_reject); a writer in another layer no longer drops the plan.
Mutants (row compare off, mover check off, switch off) turn the cases red."""
from __future__ import annotations

import threading
import time
import zlib

import numpy as np
import pytest

import test_formhp_hostrunde_1027 as H
from flliper.srt.layers.moe import formhp_swap_cascade as sc


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PLAN_ASYNC", "1")
    monkeypatch.delenv("FLLIPER_FORMHP_PAIR_KEY_LOCAL", raising=False)


def _off(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PAIR_KEY_LOCAL", "0")


def _wait_done(d, timeout=10.0):
    t0 = time.monotonic()
    while getattr(d, "_plan_fut", None) is not None and not d._plan_fut.done() and time.monotonic() - t0 < timeout:
        time.sleep(0.002)


def _close(d):
    pool = getattr(d, "_plan_pool", None)
    if pool is not None:
        pool.shutdown(wait=True)


def _planned():
    """a real pair plan of the noisy world, computed on the plan thread and harvested (stored, not yet taken)"""
    d = H._bare_driver()
    assert d.prewait()
    _wait_done(d)
    d._plan_harvest()
    chosen = d._pre[2][0]
    assert chosen, "the noisy world plans work"
    d.ticks += 1
    return d, chosen


def _movers(chosen):
    return {(int(p.layer), int(p.swap.promote)) for p in chosen} | {(int(p.layer), int(p.swap.demote)) for p in chosen}


def _swap_homes(t, l, a, b, touch=True):
    """a foreign writer: experts a and b of layer l exchange their homes (tier, slot, cpu row)"""
    for arr in (t.tier_of, t.slot_of, t.cpu_row):
        arr[l, a], arr[l, b] = arr[l, b].copy(), arr[l, a].copy()
    if touch:
        t.touch()


def _two_non_movers(t, chosen, l):
    mv = _movers(chosen)
    row = np.asarray(t.tier_of[l])
    cand = [e for e in range(row.shape[0]) if (l, e) not in mv]
    for i, a in enumerate(cand):                       # two of different homes (a swap that changes the row)
        for b in cand[i + 1:]:
            if int(row[a]) != int(row[b]):
                return a, b
    raise AssertionError("no two non-movers on different tiers")


def _untouched_layer(d, chosen):
    L = int(np.asarray(d.executor.tables.tier_of).shape[0])
    used = {int(p.layer) for p in chosen}
    return next(l for l in range(L) if l not in used)


# ------------------------------------------------------------------------------------------------------------------------------------- no crc
def _main_crc_calls(monkeypatch):
    calls = []
    real = zlib.crc32
    monkeypatch.setattr(sc.zlib, "crc32", lambda *a: (calls.append(1) if threading.current_thread() is threading.main_thread() else None) or real(*a))
    return calls


def test_hand_over_and_take_run_no_crc_on_the_scheduler_thread(monkeypatch):
    calls = _main_crc_calls(monkeypatch)
    d, chosen = _planned()
    assert isinstance(d._pre[1], tuple)                                    # the hand-over passed (id, gen)
    assert d._take_pre(unbounded=False) is not None
    assert calls == []                                                     # (the plan thread's copy + audit crc are not counted: not this thread)
    assert d.prewait_stats.get("pair_recheck_skip") == 1 and d.prewait_stats["used"] == 1
    _close(d)


def test_mutant_switch_off_takes_the_crc_at_the_hand_over_and_the_take(monkeypatch):
    _off(monkeypatch)
    calls = _main_crc_calls(monkeypatch)
    d, chosen = _planned()
    assert d._take_pre(unbounded=False) is not None
    assert len(calls) >= 6                                                 # 2 x three arrays
    _close(d)


# ------------------------------------------------------------------------------------------------------------------------------------- touched layer / other layer
def test_an_edit_in_a_layer_the_plan_touches_drops_the_plan():
    d, chosen = _planned()
    t = d.executor.tables
    l = int(chosen[0].layer)
    a, b = _two_non_movers(t, chosen, l)                                   # not a mover: only the row compare sees it (the layer's need moved)
    _swap_homes(t, l, a, b)
    assert d._take_pre(unbounded=False) is None
    ps = d.prewait_stats
    assert ps.get("pair_rows_reject") == 1 and ps["stale"] == 1 and not ps.get("pair_src_reject")
    _close(d)


def test_mutant_row_compare_off_takes_a_plan_whose_layer_moved():
    d, chosen = _planned()
    d._aux_rows_changed = lambda rows: set()
    t = d.executor.tables
    l = int(chosen[0].layer)
    a, b = _two_non_movers(t, chosen, l)
    _swap_homes(t, l, a, b)
    assert d._take_pre(unbounded=False) is not None                        # red without the row compare
    _close(d)


def test_an_edit_in_another_layer_keeps_the_plan():
    d, chosen = _planned()
    t = d.executor.tables
    l = _untouched_layer(d, chosen)
    _swap_homes(t, l, 0, int(np.asarray(t.tier_of).shape[1]) - 1)
    assert d._take_pre(unbounded=False) is not None
    ps = d.prewait_stats
    assert ps["stale"] == 0 and not ps.get("pair_rows_reject") and not ps.get("pair_recheck_skip")   # compared (gen moved), nothing in its layers
    _close(d)


def test_mutant_switch_off_drops_the_plan_for_an_edit_in_another_layer(monkeypatch):
    _off(monkeypatch)
    d, chosen = _planned()
    t = d.executor.tables
    l = _untouched_layer(d, chosen)
    _swap_homes(t, l, 0, int(np.asarray(t.tier_of).shape[1]) - 1)
    assert d._take_pre(unbounded=False) is None and d.prewait_stats["stale"] == 1
    _close(d)


# ------------------------------------------------------------------------------------------------------------------------------------- movers (source / tier / cpu row)
def _a_mover_and_a_partner(t, chosen):
    p = chosen[0]
    l, e = int(p.layer), int(p.swap.promote)
    row = np.asarray(t.tier_of[l])
    mv = _movers(chosen)
    other = next(x for x in range(row.shape[0]) if (l, x) not in mv and int(row[x]) != int(row[e]))
    return l, e, other


def test_a_moved_mover_is_refused_by_the_live_check():
    d, chosen = _planned()
    t = d.executor.tables
    l, e, other = _a_mover_and_a_partner(t, chosen)
    _swap_homes(t, l, e, other)                                            # the planned expert is on another tier / slot / cpu row now
    assert d._take_pre(unbounded=False) is None
    assert d.prewait_stats.get("pair_src_reject") == 1
    _close(d)


def test_a_mover_moved_by_a_writer_without_touch_is_still_refused():
    """the O(1) skip trusts the generation; the movers' check does not -- a writer that forgot TierTables.touch cannot make a pair job act on a moved source"""
    d, chosen = _planned()
    t = d.executor.tables
    l, e, other = _a_mover_and_a_partner(t, chosen)
    _swap_homes(t, l, e, other, touch=False)
    assert d._take_pre(unbounded=False) is None and d.prewait_stats.get("pair_src_reject") == 1
    _close(d)


def test_the_check_does_not_depend_on_the_commit_form():
    """a flip-form plan (``_pair_take_check`` does not run for it) is refused for a moved mover just the same: the check sits in ``_take_pre``, before the form"""
    d, chosen = _planned()
    d._pre_flip = True
    t = d.executor.tables
    l, e, other = _a_mover_and_a_partner(t, chosen)
    _swap_homes(t, l, e, other)
    assert d._take_pre(unbounded=False) is None and d.prewait_stats.get("pair_src_reject") == 1
    _close(d)


def test_a_cpu_row_change_of_a_mover_is_refused():
    d, chosen = _planned()
    t = d.executor.tables
    mv = sorted(_movers(chosen))
    cpu = [(l, e) for l, e in mv if int(t.tier_of[l][e]) == sc.TIER_CPU]
    if not cpu:
        pytest.skip("no CPU mover in this plan")
    l, e = cpu[0]
    t.cpu_row[l, e] = int(t.cpu_row[l, e]) + 1000
    t.touch()
    assert d._take_pre(unbounded=False) is None and d.prewait_stats.get("pair_src_reject") == 1
    _close(d)


# ------------------------------------------------------------------------------------------------------------------------------------- audit + instrument
def test_the_plan_threads_copy_feeds_the_generation_audit():
    d = H._bare_driver()
    t = d.executor.tables
    g = t.gen
    for i in range(3):
        assert d.prewait()
        _wait_done(d)
        d._plan_harvest()
        d._pre = None
        if i == 0:
            t.tier_of[5, 0] = (int(t.tier_of[5, 0]) + 1) % 3               # a writer WITHOUT touch between the first and second plan
    assert d.prewait_stats.get("fp_gen_miss") == 1 and t.gen == g + 1      # suspected at the 2nd, confirmed at the 3rd plan
    _close(d)


def test_the_summary_names_the_pair_counters():
    d = H._bare_driver()
    d.prewait_stats.update(aux_n=1, pair_recheck_skip=7, pair_rows_reject=2, pair_src_reject=3)
    txt = d._prewait_fmt()
    assert "pairkey_local=on" in txt and "pair_recheck_skip=7" in txt and "pair_rows_reject=2" in txt and "pair_src_reject=3" in txt, txt


def test_the_take_cost_is_documented():
    """documented, not bounded hard: the take's placement check (skip / moved generation) against the crc it replaces, on the hostrunde world"""
    d, chosen = _planned()
    pre = d._pre
    t = d.executor.tables
    n = 300
    t0 = time.perf_counter()
    for _ in range(n):
        d._pre_fp_ok(pre[1], pre)
    us_skip = (time.perf_counter() - t0) / n * 1e6
    t.touch()
    t1 = time.perf_counter()
    for _ in range(n):
        d._pre_fp_ok(pre[1], pre)
    us_cmp = (time.perf_counter() - t1) / n * 1e6
    t2 = time.perf_counter()
    for _ in range(n):
        d._tables_fp()
    us_crc = (time.perf_counter() - t2) / n * 1e6
    print(f"PAIRKEY_US layers={len({int(p.layer) for p in chosen})} movers={len(_movers(chosen))} skip={us_skip:.1f} moved={us_cmp:.1f} crc={us_crc:.1f}")
    assert us_skip < 5000.0 and us_cmp < 5000.0
    _close(d)


def test_the_take_cost_on_the_model_size_is_documented():
    """the model's mirror (48 x 512, Befund: 168 KiB) with a typical job (~13.5 pairs: 27 movers in 4 layers): skip / moved generation / the crc it replaces"""
    from flliper.srt.layers.moe.formhp_swaps import TierTables

    d = H._bare_driver()
    t = TierTables.initial(48, 512, {sc.TIER_HOST: 128, 1: 128, 2: 128, sc.TIER_CPU: 128})
    d.executor.tables = t
    cp = tuple(np.array(a, copy=True) for a in (t.tier_of, t.slot_of, t.cpu_row))
    import types as _ty

    progs = [_ty.SimpleNamespace(layer=l, swap=_ty.SimpleNamespace(promote=i, demote=200 + i)) for l in (3, 9, 17, 30) for i in range(4)][:14]
    chk = d._pair_check_of((progs,), (cp, None, d._tables_gen_key()))
    pre = (0, d._tables_gen_key(), None, None, False, chk)
    n = 500

    def bench():
        t0 = time.perf_counter()
        for _ in range(n):
            assert d._pre_fp_ok(pre[1], pre)
        return (time.perf_counter() - t0) / n * 1e6

    us_skip = bench()
    t.touch()
    us_cmp = bench()
    t2 = time.perf_counter()
    for _ in range(n):
        d._tables_fp()
    us_crc = (time.perf_counter() - t2) / n * 1e6
    print(f"PAIRKEY_US_MODEL layers=4 movers={chk['flat'].size} skip={us_skip:.1f} moved={us_cmp:.1f} crc={us_crc:.1f}")
    assert us_skip < us_crc * 4 and us_cmp < 5000.0


# ------------------------------------------------------------------------------------------------------------------------------------- Befund A: the engine commit op
class _EngineCommit:
    """the DO2 engine commit op as the mirror sees it: writes tier_of / slot_of through raw addresses (no TierTables.touch) and bumps only its epoch word"""

    def __init__(self, t):
        self.t = t
        self.epoch = 0

    def write(self, l, a, b):
        _swap_homes(self.t, l, a, b, touch=False)
        self.epoch += 1


def test_engine_commit_rows_with_only_the_epoch_word_drop_a_pair_plan_on_that_layer():
    d, chosen = _planned()
    t = d.executor.tables
    op = _EngineCommit(t)
    d.attach_tables_epoch(lambda: op.epoch)
    d._pre = None
    assert d.prewait()                                                     # re-planned with the getter attached (the attach comes before the first RUN)
    _wait_done(d)
    d._plan_harvest()
    chosen = d._pre[2][0]
    d.ticks += 1
    l = int(chosen[0].layer)
    a, b = _two_non_movers(t, chosen, l)
    op.write(l, a, b)                                                      # gen stands, the epoch moves
    assert d._take_pre(unbounded=False) is None
    ps = d.prewait_stats
    assert ps.get("pair_rows_reject") == 1 and not ps.get("pair_recheck_skip")
    _close(d)


def test_mutant_without_the_epoch_the_engine_commit_is_waved_through():
    d, chosen = _planned()
    t = d.executor.tables
    op = _EngineCommit(t)                                                  # NOT attached: the generation alone
    l = int(chosen[0].layer)
    a, b = _two_non_movers(t, chosen, l)
    op.write(l, a, b)
    assert d._take_pre(unbounded=False) is not None                        # the danger of Befund A: skipped on pre-edit rows
    assert d.prewait_stats.get("pair_recheck_skip") == 1
    _close(d)


def test_the_epoch_is_part_of_the_aux_key_and_its_take_compares_after_an_engine_commit():
    import test_formhp_noinline_1107 as N

    d = N._aux_driver()
    t = d.executor.tables
    op = _EngineCommit(t)
    d.attach_tables_epoch(lambda: op.epoch)
    k = d._aux_key()
    op.write(4, 0, int(np.asarray(t.tier_of).shape[1]) - 1)
    assert d._aux_key() != k and d._aux_key()[0][1] == t.gen               # the key moved although TierTables.gen stood
    rows = {"gen": k[0], "idx": np.asarray([4]), "tier": np.zeros((1, 1)), "slot": np.zeros((1, 1)), "cpu": np.zeros((1, 1))}
    called = []
    d._aux_rows_changed = lambda r: called.append(1) or {4}
    d._aux_fx = ({"rows": rows, "ring_notes": []}, False)
    room = ([(4, 0, 0, 0, 1, 16)], "out")
    assert d._aux_recheck_rows(room, None) == (None, None) and called == [1]   # compared (not skipped) and refused
    N._close(d)


def test_a_failing_epoch_getter_is_detached_named_as_defect_and_falls_back_to_the_exact_crc(caplog):
    """review 62b3f48a8 (2): not a never-equal value (a snapshot + revalidation at every boundary) -- detached, one DEFECT, the exact crc form for the boot"""
    import logging

    import test_formhp_noinline_1107 as N

    d = N._aux_driver()
    t = d.executor.tables
    d.attach_tables_epoch(lambda: 1 // 0)
    with caplog.at_level(logging.ERROR, logger=sc.logger.name):
        k1 = d._aux_key()
        k2 = d._aux_key()
    assert k1 == k2 and isinstance(k1[0], int) and k1[0] == d._tables_fp()      # stable (no reval at every boundary), the exact crc
    assert d.tables_epoch_hook is None and sum("DEFECT tables-epoch-getter" in r.getMessage() for r in caplog.records) == 1
    assert isinstance(d._pair_fp(), int) and not d._aux_local() and not d._pair_local()
    t.tier_of[7, 0] = (int(t.tier_of[7, 0]) + 1) % 3                             # an engine-like write without touch: the exact crc sees it at once
    assert d._aux_key()[0] != k1[0]
    d.prewait_stats.update(aux_n=1)
    assert "tables_epoch=failed" in d._prewait_fmt()
    N._close(d)


def test_the_on_line_and_the_summary_name_the_epoch_getter():
    d = H._bare_driver()
    d.prewait_stats.update(aux_n=1)
    assert "tables_epoch=none" in d._prewait_fmt()
    d.attach_tables_epoch(lambda: 3)
    assert "tables_epoch=attached" in d._prewait_fmt()


# ------------------------------------------------------------------------------------------------------------------------------------- review 62b3f48a8 (1): LENT cells
import types as _types  # noqa: E402


def _lent_world(override=None):
    """layer 3: HOST expert 2 (5090 slot 2) is LENT by the engine commit op -- tier_of = lent code, its slot kept, cpu_row = its pinned row 20"""
    import test_formhp_noinline_1107 as N

    d = N._aux_driver()
    t = d.executor.tables
    L = int(np.asarray(t.tier_of).shape[0])
    d.store = _types.SimpleNamespace(cpu={l: [object()] * 24 for l in range(L)}, open_rows=lambda l: set(),
                                     host=_types.SimpleNamespace(blocks=[_types.SimpleNamespace(w13=np.zeros((18, 1)))] * L))
    d.slot_bound = None                                                            # no KV-elastic mapped prefix: the 5090 arena's 18 rows
    if override is not None:
        d.attach_lent_code(override)
    lent = d._lent_tier_code()
    e = 2
    assert int(t.tier_of[3, e]) == sc.TIER_HOST and int(t.slot_of[3, e]) == 2
    t.tier_of[3, e], t.cpu_row[3, e] = lent, 20
    t.touch()
    return d, t, e


def test_the_lent_code_is_lent_tier_of_the_partner_count():
    d, t, e = _lent_world()
    assert d._lent_tier_code() == 4                                                # the two-3080 pair: TIER_CPU + 1
    d.seat_of_tier = {1: 0, 2: 1, 4: 2, 5: 3}                                      # the five-card form (V100 seats 4 / 5)
    assert d._lent_tier_code() == 6
    d.attach_lent_code(9)
    assert d._lent_tier_code() == 9                                                # the wiring's ExpertTierMap.lent_code wins


def test_a_lent_cells_slot_and_row_are_no_spare():
    d, t, e = _lent_world()
    host = d._spares(3, sc.TIER_HOST)
    cpu = d._spares(3, sc.TIER_CPU)
    assert 2 not in host and host == [16, 17]                                      # the band slot is in use
    assert 20 not in cpu and 16 in cpu                                             # the pinned row is in use
    assert int(d._spare_counts(sc.TIER_HOST)[3]) == len(host) and int(d._spare_counts(sc.TIER_CPU)[3]) == len(cpu)


def test_mutant_a_wrong_lent_code_offers_the_lent_slot_and_row_as_destinations():
    d, t, e = _lent_world()
    d.attach_lent_code(99)                                                         # the cascade blind to the code: the danger of the review
    assert 2 in d._spares(3, sc.TIER_HOST) and 20 in d._spares(3, sc.TIER_CPU)


def test_check_flip_and_stale_moves_refuse_a_move_into_a_lent_cell():
    from flliper.srt.layers.moe.formhp_control import FormhpControlError

    d, t, e = _lent_world()
    src = int(np.nonzero(np.asarray(t.tier_of[3]) == 1)[0][0])                      # a 3080 expert of the layer
    into_slot = [(3, src, 1, int(t.slot_of[3][src]), sc.TIER_HOST, 2)]
    cpu_e = int(np.nonzero(np.asarray(t.tier_of[3]) == sc.TIER_HOST)[0][0])
    into_row = [(3, cpu_e, sc.TIER_HOST, int(t.slot_of[3][cpu_e]), sc.TIER_CPU, 20)]
    for mv in (into_slot, into_row):
        with pytest.raises(FormhpControlError, match="overwrite the live home"):
            d._check_flip(mv)
        assert any("is held by" in x for x in sc.stale_moves(t, mv, flip=True, lent=d._lent_tier_code()))
        assert not any("is held by" in x for x in sc.stale_moves(t, mv, flip=True))  # the old call without the code: blind


def test_a_ring_move_into_a_lent_row_is_refused_at_the_take():
    d, t, e = _lent_world()
    he = int(np.nonzero(np.asarray(t.tier_of[3]) == sc.TIER_HOST)[0][0])
    mv = [(3, he, sc.TIER_HOST, int(t.slot_of[3][he]), sc.TIER_CPU, 20)]
    assert "no free home" in (d._aux_check_moves(mv) or "")
    mv_ok = [(3, he, sc.TIER_HOST, int(t.slot_of[3][he]), sc.TIER_CPU, 16)]
    assert d._aux_check_moves(mv_ok) is None


def test_the_flip_remap_never_picks_the_lent_slot():
    d, t, e = _lent_world()
    assert 2 not in d._spares(3, sc.TIER_HOST)
    # _remap_flip, _cpu_row_for, _ring_moves and _pair_take_check all draw from _spares / _spare_counts: one rule (``_holds_home``) for every search
    import inspect

    for fn in (sc.CascadeSwapDriver._spares, sc.CascadeSwapDriver._spare_counts, sc.CascadeSwapDriver._check_flip, sc.stale_moves):
        assert "_holds_home" in inspect.getsource(fn), fn.__name__
