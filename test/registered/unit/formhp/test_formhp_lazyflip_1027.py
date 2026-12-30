"""formhp-int-1027 -- LAZY RESERVE x commit = flip: a flip onto a reserve row without bytes, red / green. CPU only.

The cpuswap line (5b9985c90, commit = flip) moves a 5090 expert onto "its standby CPU row" WITHOUT a copy when
``holder[layer][row] == expert``; FORMHP-KVELASTIC demotes the same way. LAZY RESERVE (cc1e3bfc7,
FLLIPER_FORMHP_KV_LAZY_RESERVE=1) builds those rows WITHOUT bytes (uncommitted anonymous pages, scales 0). A standby claim
on such a row routes the expert to zero weights. Pinned here:

* ``row_has_bytes``: a reserve row is backed only after a complete write (store write / row-copier batch / flip scales);
* KV-elastic: ``plan_layer_shrink(has_bytes=...)`` converts (copies down once) instead of flipping; ``drop_unbacked``
  names and removes the claim;
* the cascade end to end on the production wiring (real NVFP4 world, AVX2 CPU tier): with the guard OFF the ring job
  flips the 5090's coldest experts onto empty reserve rows (RED: the CPU rows the map references hold zeros), with the
  guard ON they are copied once into a spare row (GREEN: every referenced row holds its expert's bytes), named
  ``FORMHP-SWAP-FLIP standby-unbacked``;
* the commit's holder update: vacated rows first, then written rows (an exchange never leaves a false claim).
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

import logging
import sys
import types

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))

from flliper.srt import formhp_kv_elastic as ke
from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST, TIER_PEER1, TIER_PEER2
from flliper.srt.layers.moe import formhp_cpu_nvfp4_avx2 as k
from flliper.srt.layers.moe import formhp_swap_cascade as sc
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=120, suite="base-a-test-cpu")

pytest_avx2 = pytest.mark.skipif(not k.cpu_has_avx2(), reason="needs avx2/fma/f16c for the CPU tier engine")


@pytest.fixture(autouse=True)
def _pair_cascade(monkeypatch):
    """Every card of this world is full and every exchange has a partner: the PAIR cascade. The one distributor that plans since 18.11. lands an expert in a free row only
    (its own data plane: test_formhp_swap_lfu_1026, the world with ``spare_rows``); both go through the same movers. The idle loop drives the jobs here: since 12.11. a server
    without a decode moves no expert for its heat (test_formhp_ll4_idle_no_heat_plan_1114), so that rule is off."""
    for name in ("FLLIPER_FORMHP_CENTRAL_PLACE", "FLLIPER_FORMHP_IDLE_NO_HEAT_PLAN", "FLLIPER_FORMHP_IDLE_NO_RING_PARK"):
        monkeypatch.setenv(name, "0")


def _row(v=0, reserve=False, committed=False):
    e = k.ExpertGGML(torch.full((4, 1, 36), v, dtype=torch.uint8), torch.full((2, 1, 36), v, dtype=torch.uint8),
                     1.0, 1.0, 2.0)
    if reserve:
        e._reserve, e._filled = True, committed
    return e


# ---------------------------------------------------------------------------------------------------------------------
# the row fact
# ---------------------------------------------------------------------------------------------------------------------
def _bare_store():
    """A HostSwapStore without __init__. formhp-reservepin-1027 (newer than this test, 8e9e10561): ``write`` page-locks a
    RESERVE row the first time it holds bytes -- the bare store carries that state, with a pin that succeeds in place."""
    store = object.__new__(sc.HostSwapStore)
    store.pin_fn, store.pin_async, store._pin_q = (lambda addr, size: 0), False, None
    store.reserve_pin = {"rows": 0, "bytes": 0, "failed": 0, "covered": 0, "ms": 0.0, "error": ""}  # covered: 3fcf65266 (generic-1031)
    return store


def test_a_reserve_row_is_backed_only_after_a_complete_write():
    assert ke.row_has_bytes(_row(3))                       # a CPU tier row
    r = _row(0, reserve=True)
    assert not ke.row_has_bytes(r) and not sc._row_has_bytes(r)
    store = _bare_store()
    store.cpu, store.door_register = {0: [_row(1), r]}, None
    store.write(TIER_CPU, 0, 1, _row(7))
    assert ke.row_has_bytes(r) and sc._row_has_bytes(r) and int(r.gu[0, 0, 0]) == 7


def test_append_reserve_rows_starts_unbacked():
    t = np.array([TIER_HOST, TIER_HOST, TIER_CPU], np.int64)
    tables = types.SimpleNamespace(tier_of=np.stack([t]), slot_of=np.stack([np.array([0, 1, -1])]),
                                   cpu_row=np.stack([np.array([-1, -1, 0])]), num_layers=1)
    cpu = {0: [_row(5)]}
    holder = ke.append_reserve_rows(cpu, tables)
    assert holder == {0: {}}
    assert [ke.row_has_bytes(x) for x in cpu[0]] == [True, False, False]


# ---------------------------------------------------------------------------------------------------------------------
# KV-elastic: a standby claim without bytes is no standby
# ---------------------------------------------------------------------------------------------------------------------
def _shrink_case():
    # experts 0..3 on the 5090 (slots 0..3), expert 4 on the CPU (row 0); rows 1..2 reserve; k 4 -> 3 demotes the coldest
    tier = np.array([TIER_HOST] * 4 + [TIER_CPU], np.int64)
    slot = np.array([0, 1, 2, 3, -1], np.int64)
    crow = np.array([-1, -1, -1, -1, 0], np.int64)
    heat = np.array([5.0, 4.0, 3.0, 0.1, 1.0])
    return tier, slot, crow, heat


def test_red_without_the_fact_the_shrink_flips_onto_the_empty_reserve_row():
    tier, slot, crow, heat = _shrink_case()
    p = ke.plan_layer_shrink(tier, slot, crow, heat, 3, {1: 3}, 3, max_convert=8)
    assert p.demote == [(3, 3, 1)] and p.convert == []     # the old decision: a flip, no byte copied


def test_green_with_the_fact_the_victim_is_copied_down_once():
    tier, slot, crow, heat = _shrink_case()
    rows = [_row(9), _row(0, reserve=True), _row(0, reserve=True)]
    has = lambda r: ke.row_has_bytes(rows[r])  # noqa: E731
    p = ke.plan_layer_shrink(tier, slot, crow, heat, 3, {1: 3}, 3, max_convert=8, has_bytes=has)
    assert p.convert and p.convert[0][0] == 3 and p.demote[0][0] == 3   # converted = written into the row
    rows[1]._filled = True                              # a real standby copy (written) still flips
    p2 = ke.plan_layer_shrink(tier, slot, crow, heat, 3, {1: 3}, 3, max_convert=8, has_bytes=has)
    assert p2.demote == [(3, 3, 1)] and p2.convert == []


def test_drop_unbacked_names_and_removes_only_the_empty_claims(caplog):
    rows = [_row(9), _row(0, reserve=True), _row(0, reserve=True, committed=True)]
    hold = {0: 7, 1: 3, 2: 2}
    with caplog.at_level(logging.WARNING, logger=ke.logger.name):
        bad = ke.drop_unbacked(hold, rows, 5, who="grow")
    assert bad == [(1, 3)] and hold == {0: 7, 2: 2}
    assert "STANDBY-UNBACKED (grow) layer=5 dropped=1" in caplog.text


# ---------------------------------------------------------------------------------------------------------------------
# the cascade end to end: ring job of the 5090's coldest experts onto claimed reserve rows
# ---------------------------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def nv(tmp_path_factory):
    from flliper.srt import formhp_construct as fc
    from test_formhp_construct_nvfp4_wp11b import SyntheticNvfp4Source, make_boot

    tmp = tmp_path_factory.mktemp("lazyflip")
    boot = make_boot(tmp)
    src = SyntheticNvfp4Source()
    gpu = {t: fc.MarlinArenas(fc.build_marlin_arenas(src, boot.tables, t)) for t in (TIER_HOST, TIER_PEER1, TIER_PEER2)}
    cpu = fc.build_cpu_arenas(src, boot.tables)
    return boot, src, gpu, cpu


def _lazy_world(nv, tmp_path):
    """test_formhp_cpuswap_1026._flip_world with LAZY RESERVE rows instead of standby copies -- and the claim the cpuswap
    line assumed: every 5090 expert 'has its standby row' (holder names a reserve row per host expert, no byte behind it)."""
    import dataclasses

    import test_formhp_swap_cascade_1026 as base
    from flliper.srt import formhp_construct as fc
    from flliper.srt.formhp_construct import _layer_order
    from test_formhp_construct_nvfp4_wp11b import L as NL
    from test_formhp_construct_nvfp4_wp11b import _clone_marlin

    boot, src, gpu, cpu = nv
    gpu_priv = {t: fc.MarlinArenas({l: _clone_marlin(b) for l, b in a.blocks.items()}) for t, a in gpu.items()}
    cpu_priv = {l: [k.ExpertGGML(e.gu.clone(), e.down.clone(), e.sg, e.su, e.sd) for e in v] for l, v in cpu.items()}
    n_cold = {l: len(v) for l, v in cpu_priv.items()}
    holder = ke.append_reserve_rows(cpu_priv, boot.tables)
    assert all(not h for h in holder.values())
    for l in holder:  # the false claims
        for j, e in enumerate(_layer_order(boot.tables, l, TIER_HOST)):
            holder[l][n_cold[l] + j] = int(e)
    engine = fc.Avx2CpuEngine(cpu_priv, place=False)
    codec = sc.MarlinPayloadCodec.from_block(gpu_priv[TIER_HOST].blocks[0])
    slots = 4
    mailbox = sc.SwapMailbox(torch.zeros(sc.SwapMailbox.bytes_needed(codec, slots), dtype=torch.uint8), codec, slots)
    settings = sc.CascadeSettings(period_rounds=1, decay=0.5, hysteresis=0.1, min_gain=1.0, max_swaps_per_layer=3,
                                  min_observations=1, slots_per_peer=slots, heat_dump=str(tmp_path / "heat.json"),
                                  heat_dump_every_s=0.0, background=True, policy="decayed_lfu", seed_gap_host_cpu=1.0,
                                  seed_gap_peer_cpu=1.0, seed_gap_host_peer=3.0, tune_every_s=0.0, ring_slots=1)
    settings = dataclasses.replace(settings, gpu_convert=False)
    col = base.LineCollector(NL)
    world = fc.construct_in_process(
        boot, host_experts=fc.ReferenceMarlinExperts(gpu_priv[TIER_HOST]),
        peer_experts={1: fc.ReferenceMarlinExperts(gpu_priv[TIER_PEER1]), 2: fc.ReferenceMarlinExperts(gpu_priv[TIER_PEER2])},
        cpu_engine=engine, door_rows=8, sub_chunk_rows=8, max_decode_rows=8, deadline_s=30.0, collector=col,
        swap_mailbox=mailbox, cascade=settings, swap_source=src,
    )
    world.host.driver.holder = holder
    return world, engine, cpu_priv


def _referenced_rows_wrong(src, drv, cpu_priv):
    """(layer, row, expert) of every CPU row the map references whose bytes are not its expert's."""
    import test_formhp_cpuswap_1026 as cs

    t = drv.executor.tables
    bad = []
    for l, rows in cpu_priv.items():
        for e in range(t.tier_of.shape[1]):
            if int(t.tier_of[l][e]) != TIER_CPU:
                continue
            r = int(t.cpu_row[l][e])
            ref = cs._ref_ggml(src, l, e)
            if not (torch.equal(rows[r].gu, ref.gu) and torch.equal(rows[r].down, ref.down)):
                bad.append((l, r, e))
    return bad


@pytest_avx2
@pytest.mark.parametrize("guard", ["off_red", "on_green"])
def test_ring_flip_onto_a_claimed_reserve_row(nv, tmp_path, caplog, monkeypatch, guard):
    import test_formhp_cpuswap_1026 as cs

    _boot, src, _gpu, _cpu = nv
    if guard == "off_red":  # the cpuswap line before formhp-int-1027: a claim is trusted
        monkeypatch.setattr(sc.CascadeSwapDriver, "_row_backed", lambda self, l, r: True)
    world, engine, cpu_priv = _lazy_world(nv, tmp_path)
    world.start_peers()
    drv = world.host.driver
    caplog.set_level(logging.INFO, logger=sc.logger.name)
    assert drv._flip_ready()                               # the reserve rows are the spare CPU rows
    assert _referenced_rows_wrong(src, drv, cpu_priv) == []
    j0 = drv.jobs_done
    cs._drive_idle(drv, j0)
    assert drv.disabled is None, drv.disabled
    assert drv.jobs_done > j0 and drv.flip_totals["ring_jobs"] >= 1
    bad = _referenced_rows_wrong(src, drv, cpu_priv)
    if guard == "off_red":
        assert drv.flip_totals["zero_copy"] > 0
        assert bad, "a flip onto an unfilled reserve row must show as wrong bytes (the defect)"
        assert all(int(cpu_priv[l][r].gu.abs().sum()) == 0 for l, r, _e in bad)   # zero weights
    else:
        assert drv.flip_totals["zero_copy"] == 0
        assert bad == [], bad
        assert drv.skips.get("standby_unbacked", 0) > 0
        assert "FORMHP-SWAP-FLIP standby-unbacked" in caplog.text
        t = drv.executor.tables
        for l, rows in cpu_priv.items():            # every row the map references is backed now
            for e in range(t.tier_of.shape[1]):
                if int(t.tier_of[l][e]) == TIER_CPU:
                    assert ke.row_has_bytes(rows[int(t.cpu_row[l][e])])
    world.close()
    drv.close()
    assert not world.errors, world.errors
    engine.close()


def test_the_commit_names_the_written_row_last():
    src = open(sc.__file__).read()
    body = src[src.index("        if self.holder is not None:\n            # formhp-int-1027: vacated rows FIRST"):]
    body = body[: body.index("dt_ms = ")]
    assert body.index("int(st_) == TIER_CPU") < body.index("int(dt) == TIER_CPU")


def test_one_marker_two_readers_and_every_writer_sets_it_before_the_door_registration():
    """formhp-int-1027 x formb70 hardening: ``_filled`` is THE marker -- the flip guard (row_has_bytes) and the door's
    visibility (door_visible) read it, and each complete CPU-row write sets it BEFORE door_register (the door then
    registers the row with its bytes)."""
    for r in (_row(3), _row(0, reserve=True), _row(0, reserve=True, committed=True)):
        assert ke.door_visible(r) == ke.row_has_bytes(r) == sc._row_has_bytes(r)
    bare = _row(0)
    bare._reserve = True                                   # a reserve row without the marker counts as empty
    assert not ke.door_visible(bare) and not ke.row_has_bytes(bare)
    seen = []
    store = _bare_store()
    a, b = _row(0, reserve=True), _row(0, reserve=True)
    store.cpu = {0: [a, b]}
    store.door_register = lambda l, r, row: seen.append((r, ke.door_visible(row)))
    store.row_copier = None
    store.write(TIER_CPU, 0, 0, _row(4))
    store.check_cpu_row = lambda *a_: None                 # geometry check: not under test here
    store.write_cpu_rows([(0, 1, _row(6))])
    assert seen == [(0, True), (1, True)] and int(b.gu[0, 0, 0]) == 6
    src = open(sc.__file__).read()
    body = src[src.index("    def _commit_flip(self)"):]
    body = body[: body.index("\n    def ", 10)]
    assert body.index("_mark_row_written(row)") < body.index("st.door_register(l, r, row)")
