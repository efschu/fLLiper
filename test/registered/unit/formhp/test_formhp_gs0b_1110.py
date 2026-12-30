# SPDX-License-Identifier: Apache-2.0
"""formhp-gs0b-1110: the PRODUCER of the zero-globals slot, the deferred pack check, the rescue of a refused source.

Boot 7xc4d: ``FORMHP-KVELASTIC STANDBY-UNBACKED (grow) layer=47 rows=[(-1, 200)]`` -- a CPU-tier expert without a CPU row (``cpu_row ==
NO_ROW``) was planned by ``plan_layer_grow`` as ``(e, -1, s)``; the fill read ``store.cpu[l][-1]`` (the LAST reserve row, never written, scales 0),
converted it into host slot ``s`` (zero globals on the 5090, packed to every card afterwards) and booked ``holder[l][-1] = e``. The land check
``cpu_row_row[e] == r`` compared -1 with -1 and passed. Pinned (CPU only, plain pytest, never -n):

* the plans (``plan_layer_grow`` / ``plan_layer_restore``) never build an item for a CPU-tier expert without a row -- from the producer;
* the pack's card-side check is DEFERRED: the device flag is read at the sync (``drain_globals_flags``), not in the pack;
* the refused source slot is mapped to the expert living there and handed to the NaN response (``confirmed``): host-storage rescue,
  not a plain drop.
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.srt import formhp_quarantine as fq  # noqa: E402
from flliper.srt.layers.moe import formhp_globals_guard as gg  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as sc  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_engine as se  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

import test_formhp_nanscale_1029 as nz  # noqa: E402

register_cpu_ci(est_time=40, suite="base-a-test-cpu")

E = nz.E
TC, TH = ke.TIER_CPU, ke.TIER_HOST


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.delenv(gg.ENV, raising=False)
    monkeypatch.setattr(sc, "p2p_check_every", lambda: 0)
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_CPP_ENGINE", "1")
    se.prepare(["cpu"], wait=True)
    fq.QUARANTINE.clear()
    sc._GG_TL.q = []
    yield
    sc._GG_FORCE_DEFER[0] = False
    sc._GG_TL.q = []


# -- the producer -----------------------------------------------------------------------------------------------------------
def _rows_of(n=8, no_row=(2,)):
    """8 experts of one layer: all CPU-tier, cpu rows 10 + e, except ``no_row`` experts (cpu_row == -1: the 7xc4d expert 200)."""
    tier = np.full(n, TC, np.int64)
    slot = np.full(n, -1, np.int64)
    row = np.asarray([-1 if e in no_row else 10 + e for e in range(n)], np.int64)
    heat = np.asarray([float(n - e) for e in range(n)])   # expert 0 hottest
    return tier, slot, row, heat


def test_plan_layer_grow_builds_no_item_for_a_cpu_expert_without_a_row():
    tier, slot, row, heat = _rows_of(no_row=(0, 2))   # the HOTTEST expert has no row too
    plan = ke.plan_layer_grow(tier, slot, row, heat, 8)
    assert plan and all(r >= 0 for _e, r, _s in plan), plan
    assert {e for e, _r, _s in plan}.isdisjoint({0, 2}), plan
    assert {e for e, _r, _s in plan} == {1, 3, 4, 5, 6, 7}


def test_plan_layer_restore_builds_no_item_for_a_cpu_expert_without_a_row():
    tier, slot, row, heat = _rows_of(no_row=(2, 5))
    for lent in (None, {5: 15, 3: 13}):   # the lent set names an expert that lost its row: not restored from -1 either
        plan = ke.plan_layer_restore(tier, slot, row, heat, 8, lent)
        assert plan and all(r >= 0 for _e, r, _s in plan), (lent, plan)
        assert {e for e, _r, _s in plan}.isdisjoint({2, 5}), (lent, plan)


def test_no_item_without_a_row_holds_for_every_k():
    tier, slot, row, heat = _rows_of(no_row=(1, 4, 6))
    for k in range(1, 9):
        for e, r, s in ke.plan_layer_grow(tier, slot, row, heat, k):
            assert r >= 0 and row[e] == r and s < k


# -- the deferred pack check ------------------------------------------------------------------------------------------------
def _layer47():
    blk = nz._block(47)
    last = E - 1
    for f in sc.MARLIN_FIELDS:
        t = getattr(blk, f)
        (t[last] if t.dtype != torch.float8_e4m3fn else t[last].view(torch.uint8)).zero_()
    return blk


def _rows(codec, n):
    return torch.zeros((n, sc._align(sc._HDR_BYTES + codec.nbytes, sc._SLOT_ALIGN)), dtype=torch.uint8)


def test_card_form_defers_the_flag_read_to_the_sync():
    sc._GG_FORCE_DEFER[0] = True   # the card form on host tensors
    blk = _layer47()
    codec = sc.MarlinPayloadCodec.from_block(blk)
    rows = _rows(codec, 2)
    sc.pack_rows_multi(codec, [(blk, 0, 0), (blk, E - 1, 1)], rows)   # the zero slot: NO raise in the pack, no host read there
    assert len(sc._GG_TL.q) == 1
    with pytest.raises(sc.ZeroGlobalsError, match=rf"slot {E - 1}") as ei:   # ... it is read where the job synchronizes
        sc.drain_globals_flags(torch.device("cpu"))
    assert ei.value.bad_srcs == ((blk, E - 1),) and ei.value.bad_rows == (1,)
    assert sc._GG_TL.q == []   # drained: the next job starts clean
    sc.pack_rows_multi(codec, [(blk, 0, 0)], rows)   # a clean pack drains clean
    sc.drain_globals_flags(torch.device("cpu"))


def test_drain_of_another_device_leaves_the_flags_pending():
    sc._GG_FORCE_DEFER[0] = True
    blk = _layer47()
    codec = sc.MarlinPayloadCodec.from_block(blk)
    sc.pack_rows_multi(codec, [(blk, E - 1, 0)], _rows(codec, 1))
    sc.drain_globals_flags(torch.device("cuda", 3))   # not this device's sync
    assert len(sc._GG_TL.q) == 1
    with pytest.raises(sc.ZeroGlobalsError):
        sc.drain_globals_flags()


# -- the refused source goes to the rescue ----------------------------------------------------------------------------------
def test_refused_zero_source_is_confirmed_for_the_host_storage_rescue(monkeypatch):
    from types import SimpleNamespace

    from flliper.srt.layers.moe import formhp_nan_response as nr

    blk = _layer47()
    slot = E - 1
    tier_of = np.full((48, 16), TC, np.int64)
    slot_of = np.full((48, 16), -1, np.int64)
    tier_of[47, 200 % 16] = TH
    slot_of[47, 200 % 16] = slot   # expert (47, 8) lives in the zero slot NOW
    drv = SimpleNamespace(store=SimpleNamespace(host=SimpleNamespace(blocks={47: blk})),
                          executor=SimpleNamespace(tables=SimpleNamespace(tier_of=tier_of, slot_of=slot_of)),
                          job=SimpleNamespace(id=3))
    got = []
    monkeypatch.setattr(nr, "confirmed", lambda *a: got.append(a))
    monkeypatch.setattr(nr, "layer_words_line", lambda *a: "")
    exc = sc.ZeroGlobalsError("zero")
    exc.bad_srcs = ((blk, slot),)
    out = sc.CascadeSwapDriver._down_source_check(drv, exc)
    assert [(c[0], c[1], c[2], c[3]) for c in got] == [(47, 8, TH, slot)], got   # layer, expert, tier, slot -> NaN response -> host storage
    assert len(out) == 1


def test_sync_is_where_the_flag_is_read(monkeypatch):
    """The hook: ``_sync(dev)`` (the lane's / the staging's stream wait) reads the card's pending flags -- no extra sync of its own."""
    sc._GG_FORCE_DEFER[0] = True
    blk = _layer47()
    codec = sc.MarlinPayloadCodec.from_block(blk)
    sc.pack_rows_multi(codec, [(blk, E - 1, 0)], _rows(codec, 1))
    cuda0 = torch.device("cuda", 0)
    q = sc._GG_TL.q
    q[0] = (cuda0,) + tuple(q[0][1:])   # as if packed on card 0
    monkeypatch.setattr(sc._bs, "wait_stream", lambda *a, **k: None)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a, **k: None)
    with pytest.raises(sc.ZeroGlobalsError):
        sc._sync(cuda0)
    assert sc._GG_TL.q == []


# -- formhp-gs0c-1110: the invariant at the one door (apply_cells) ---------------------------------------------------------
def _small_map():
    from flliper.srt.layers.moe.formhp_tier_map import ExpertTierMap

    tier = torch.zeros((3, 8), dtype=torch.uint8)
    slot = torch.arange(8, dtype=torch.int16).repeat(3, 1)
    row = torch.full((3, 8), -1, dtype=torch.int32)
    return ExpertTierMap(tier, slot, row, device="cpu", n_peers=2)


def test_cpu_cell_without_a_row_is_counted_named_and_refused(caplog):
    from flliper.srt.layers.moe import formhp_control as fc

    m = _small_map()
    fc.CPU_ROW_STATS.update(cells_without_row=0, records=0, refused=0)
    before = [t.clone() for t in (m.tier_of, m.slot_of, m.cpu_row)]
    cells = np.asarray([(2, 1, fc._CPU_TIER, -1, 5), (2, 4, fc._CPU_TIER, -1, -1), (1, 0, 0, 3, -1)], np.int32)   # the middle one: TIER_CPU, NO_ROW
    with caplog.at_level("ERROR"), pytest.raises(fc.FormhpControlError, match="FORMHP-CPU-ROW"):
        fc.apply_cells(m, cells)
    assert fc.CPU_ROW_STATS == {"cells_without_row": 1, "records": 1, "refused": 1}
    assert any("TIER_CPU without cpu_row" in r.getMessage() and "L2/e4" in r.getMessage() for r in caplog.records)
    assert all(torch.equal(a, b) for a, b in zip(before, (m.tier_of, m.slot_of, m.cpu_row)))   # refused WHOLE: not even the valid cells landed
    ok = np.asarray([(2, 1, fc._CPU_TIER, -1, 5), (1, 0, 0, 3, -1)], np.int32)   # a HOST cell has no row (NO_ROW) and is fine
    fc.apply_cells(m, ok)
    assert int(m.tier_of[2, 1]) == fc._CPU_TIER and int(m.cpu_row[2, 1]) == 5


def test_cpu_row_guard_notaus_applies_but_still_names(monkeypatch):
    from flliper.srt.layers.moe import formhp_control as fc

    monkeypatch.setenv("FLLIPER_FORMHP_CPU_ROW_GUARD", "0")
    m = _small_map()
    fc.CPU_ROW_STATS.update(cells_without_row=0, records=0, refused=0)
    fc.apply_cells(m, np.asarray([(0, 3, fc._CPU_TIER, -1, -1)], np.int32))
    assert fc.CPU_ROW_STATS["cells_without_row"] == 1 and fc.CPU_ROW_STATS["refused"] == 0


def test_audit_scan_names_a_cpu_expert_without_a_row(caplog):
    from types import SimpleNamespace

    from flliper.srt.layers.moe import formhp_live_audit as la

    tier = np.zeros((3, 8), np.int64)
    row = np.full((3, 8), -1, np.int64)
    tier[2, 1], row[2, 1] = 3, 5      # a CPU expert with its row: fine
    tier[2, 4] = 3                     # (47, 200)'s state: CPU tier, NO_ROW
    with caplog.at_level("ERROR"):
        got = la.scan_cpu_without_row(SimpleNamespace(tier_of=tier, cpu_row=row))
    assert got == [(2, 4)] and any("TIER_CPU without cpu_row" in r.getMessage() for r in caplog.records)
    assert la.scan_cpu_without_row(SimpleNamespace(tier_of=tier * 0, cpu_row=row)) == []
