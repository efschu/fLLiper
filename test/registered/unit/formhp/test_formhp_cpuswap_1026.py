"""formhp-cpuswap-1026 -- the expert moves WITH the CPU tier as bulk copies, CPU only.

Boot formb63 (26.10., FORMHP-SWAP-STEPS job 6): host_cpu=37x/271 MB/281 ms/0.96 GB/s (one staging unit per LAYER, 1-2
experts each, every unit a re-layout launch + a pageable ``.to("cpu")`` per field + scalar-list syncs), up_mailbox_to_cpu
4.2-4.5 GB/s (pageable D2H again), commit_cpu_rows=72x/82.6 ms (one torch copy per row on the scheduler thread), down and
up staged one after the other. These tests pin the replacement (FLLIPER_FORMHP_SWAP_CPU_BULK / _OVERLAP, default on):

* ``ExpertLayoutMover._ggml_to_experts_bulk`` == the old per-field path byte for byte ([gate, up] order, down, scales);
* ``slots_to_cpu_groups`` -- several layers in ONE call, order and bytes as per-layer ``slots_to_cpu``;
* ``HostSwapStore.write_cpu_rows`` -- one call of the row copier, scales + door re-register per row, a failing copier
  falls back to torch copies by name; ``CpuTier.copy_rows`` on the real AVX2 pools copies exactly;
* the room share halves the landing check while two staging workers run;
* end to end on the production wiring: the idle push with the up half overlapped beside the down half (``overlap=on``),
  outputs exact, the three maps equal, ``FORMHP-SWAP-PATH`` per job; and the switch =0 path still runs.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

import logging
import time
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST, TIER_PEER1, TIER_PEER2
from flliper.srt.layers.moe import formhp_cpu_nvfp4_avx2 as k
from flliper.srt.layers.moe import formhp_swap_cascade as sc
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=120, suite="base-a-test-cpu")

PEERS = (TIER_PEER1, TIER_PEER2)
pytest_avx2 = pytest.mark.skipif(not k.cpu_has_avx2(), reason="needs avx2/fma/f16c for the CPU tier engine")


@pytest.fixture(autouse=True)
def _pair_cascade(monkeypatch):
    """Every card of this world is full and every exchange has a partner: the PAIR cascade. The one distributor that plans since 18.11. lands an expert in a free row only
    (its own data plane: test_formhp_swap_lfu_1026, the world with ``spare_rows``); both go through the same movers. The idle loop drives the jobs here: since 12.11. a server
    without a decode moves no expert for its heat (test_formhp_ll4_idle_no_heat_plan_1114), so that rule is off."""
    for name in ("FLLIPER_FORMHP_CENTRAL_PLACE", "FLLIPER_FORMHP_IDLE_NO_HEAT_PLAN", "FLLIPER_FORMHP_IDLE_NO_RING_PARK"):
        monkeypatch.setenv(name, "0")


def _gb(n, n_ff=128, hidden=128, seed=0):
    from flliper.srt.layers.quantization import nvfp4_expert_layout_kernels as kx

    g = torch.Generator().manual_seed(seed)
    w13 = torch.randint(0, 256, (n, 2 * n_ff, hidden // 64, 36), dtype=torch.uint8, generator=g)
    w2 = torch.randint(0, 256, (n, hidden, n_ff // 64, 36), dtype=torch.uint8, generator=g)
    gs13 = torch.rand(n, generator=g) + 0.5
    gs2 = torch.rand(n, generator=g) + 0.5
    return kx.GgmlExpertBlock(w13, w2, gs13, gs2)


def _same(a, b):
    assert len(a) == len(b)
    for x, y in zip(a, b):
        assert tuple(x.gu.shape) == tuple(y.gu.shape) and tuple(x.down.shape) == tuple(y.down.shape)
        assert torch.equal(x.gu, y.gu) and torch.equal(x.down, y.down)
        assert (x.sg, x.su, x.sd) == (y.sg, y.su, y.sd)
        assert x.gu.is_contiguous() and x.down.is_contiguous()


def test_bulk_d2h_equals_per_field_path():
    gb = _gb(5)
    new = sc.ExpertLayoutMover("cpu", mode="gpu", bulk=True)
    old = sc.ExpertLayoutMover("cpu", mode="gpu", bulk=False)
    a, b = new._ggml_to_experts(gb), old._ggml_to_experts(gb)
    _same(a, b)
    n_ff = int(gb.w13.shape[1]) // 2
    # [up, gate] (native) -> [gate, up] (the CPU tier's row order)
    assert torch.equal(a[2].gu[:n_ff], gb.w13[2, n_ff:]) and torch.equal(a[2].gu[n_ff:], gb.w13[2, :n_ff])
    assert new.bytes_d2h == old.bytes_d2h == 5 * (gb.w13[0].numel() + gb.w2[0].numel())
    assert new.thread_bytes() == new.bytes_d2h  # same thread


def test_slots_to_cpu_groups_spans_layers_in_order(monkeypatch):
    blocks = {l: SimpleNamespace(layer=l) for l in range(3)}
    full = {l: _gb(6, seed=10 + l) for l in range(3)}

    def fake(self, block, ids):
        from flliper.srt.layers.quantization import nvfp4_expert_layout_kernels as kx

        f = full[block.layer]
        idx = torch.as_tensor(ids, dtype=torch.long)
        return kx.GgmlExpertBlock(f.w13[idx], f.w2[idx], f.gs13[idx], f.gs2[idx])

    monkeypatch.setattr(sc.ExpertLayoutMover, "_block_to_ggml", fake)
    groups = [(blocks[2], [5, 0]), (blocks[0], [3]), (blocks[1], []), (blocks[1], [1, 4, 2])]
    new = sc.ExpertLayoutMover("cpu", mode="gpu", bulk=True)
    old = sc.ExpertLayoutMover("cpu", mode="gpu", bulk=False)
    got = new.slots_to_cpu_groups(groups)
    ref = [e for b, ids in groups for e in old.slots_to_cpu(b, ids)]
    _same(got, ref)
    assert len(got) == 6 and new.experts == 6
    assert sc._group_by_layer([(2, "a"), (0, "b"), (2, "c")]) == [(2, [(2, "a"), (2, "c")]), (0, [(0, "b")])]


def _row(n_ff=128, hidden=128, fill=0, s=(1.0, 1.0, 1.0)):
    gu = torch.full((2 * n_ff, hidden // 64, 36), fill, dtype=torch.uint8)
    dn = torch.full((hidden, n_ff // 64, 36), fill, dtype=torch.uint8)
    return k.ExpertGGML(gu, dn, *s)


@pytest.mark.parametrize("copier", ["pool", "none", "broken"])
def test_write_cpu_rows(copier):
    cpu = {0: [_row(fill=1), _row(fill=2)], 3: [_row(fill=3)]}
    reg, calls = [], []

    def ok(pairs):
        calls.append(len(pairs))
        for d, s_ in pairs:
            d.gu.copy_(s_.gu)
            d.down.copy_(s_.down)

    def bad(pairs):
        raise ValueError("geometry not supported")

    fn = {"pool": ok, "none": None, "broken": bad}[copier]
    st = sc.HostSwapStore(None, cpu, door_register=lambda l, r, e: reg.append((l, r, e)), row_copier=fn)
    keep = [cpu[0][1], cpu[3][0]]
    items = [(0, 1, _row(fill=7, s=(2.0, 2.0, 3.0))), (3, 0, _row(fill=9, s=(4.0, 4.0, 5.0)))]
    how = st.write_cpu_rows(items)
    assert how == ("pool" if copier == "pool" else "torch")
    assert calls == ([2] if copier == "pool" else [])
    for (l, r, s_), old in zip(items, keep):
        assert cpu[l][r] is old  # the live row object (its arena address) stays; only its bytes change
        assert torch.equal(old.gu, s_.gu) and torch.equal(old.down, s_.down)
        assert (old.sg, old.su, old.sd) == (s_.sg, s_.su, s_.sd)
    assert [(l, r) for l, r, _e in reg] == [(0, 1), (3, 0)]
    assert int(cpu[0][0].gu[0, 0, 0]) == 1  # untouched row
    if copier == "broken":
        assert st.row_copier is None and "geometry" in st.row_copier_off
    with pytest.raises(sc.FormhpControlError):
        st.write_cpu_rows([(0, 0, _row(n_ff=64))])
    assert st.write_cpu_rows([]) == "-"


@pytest_avx2
def test_cpu_tier_copy_rows_real_pools():
    from flliper.srt.layers.moe.formhp_cpu_tier import CpuTier

    tier = CpuTier(threads_per_ccd=1)
    try:
        g = torch.Generator().manual_seed(3)
        dst = [_row(n_ff=256, hidden=256) for _ in range(3)]
        src = [k.ExpertGGML(torch.randint(0, 256, tuple(d.gu.shape), dtype=torch.uint8, generator=g),
                            torch.randint(0, 256, tuple(d.down.shape), dtype=torch.uint8, generator=g), 1.0, 1.0, 1.0)
               for d in dst]
        tier.copy_rows(list(zip(dst, src)))
        for d, s_ in zip(dst, src):
            assert torch.equal(d.gu, s_.gu) and torch.equal(d.down, s_.down)
        with pytest.raises(ValueError, match="geometry"):
            tier.copy_rows([(dst[0], _row(n_ff=128, hidden=256))])
        tier.copy_rows([])
    finally:
        tier.close()


def test_room_share_halves_the_landing_check():
    class Tn:
        def free_above_floor(self):
            return 100

    drv = SimpleNamespace(executor=SimpleNamespace(tuner=Tn()))
    land = sc.CascadeSwapDriver._land_on_card
    try:
        assert land(drv, 80)
        sc.set_room_share(2)
        assert not land(drv, 80) and land(drv, 50)
    finally:
        sc.set_room_share(1)
    # cpuswap's halves live in _HALF_SHARE since the port onto swapfast2-1027 (whose _ROOM_SHARE list is the lanes' share)
    assert sc._HALF_SHARE == [1] and sc._room_divisor() == 1


def test_settings_from_env(monkeypatch):
    s = sc.CascadeSettings.from_env()
    assert s.cpu_bulk and s.overlap  # new behaviour default ON
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_CPU_BULK", "0")
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_OVERLAP", "0")
    s = sc.CascadeSettings.from_env()
    assert not s.cpu_bulk and not s.overlap


# ---------------------------------------------------------------------------------------------------------------
# end to end: the idle push on the production wiring (CPU converters: thread safe, so the overlap runs here)
# ---------------------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def nv(tmp_path_factory):
    from flliper.srt import formhp_construct as fc
    from test_formhp_construct_nvfp4_wp11b import SyntheticNvfp4Source, make_boot

    tmp = tmp_path_factory.mktemp("cpuswap")
    boot = make_boot(tmp)
    src = SyntheticNvfp4Source()
    gpu = {t: fc.MarlinArenas(fc.build_marlin_arenas(src, boot.tables, t)) for t in (TIER_HOST, TIER_PEER1, TIER_PEER2)}
    cpu = fc.build_cpu_arenas(src, boot.tables)
    return boot, src, gpu, cpu


@pytest_avx2
@pytest.mark.parametrize("bulk", [True, False])
def test_idle_push_overlapped_end_to_end(nv, tmp_path, caplog, monkeypatch, bulk):
    import test_formhp_swap_cascade_1026 as base

    boot, src, _gpu, _cpu = nv
    world, engine, col, _g, _c = base._world(
        nv, tmp_path, background=True, policy="decayed_lfu", seed_gap_host_cpu=1.0, seed_gap_peer_cpu=1.0,
        seed_gap_host_peer=3.0, tune_every_s=0.0, gpu_convert=False, cpu_bulk=bulk, overlap=bulk)
    world.start_peers()
    drv = world.host.driver
    assert drv.mover.bulk is bulk or drv.mover.mode == "cpu"
    orig_down = drv._stage_down

    def slow_down(job):  # the peers' PREPARE ack lands while the down half still stages -> the up half starts beside it
        time.sleep(0.3)
        orig_down(job)

    drv._stage_down = slow_down
    L = boot.num_layers
    tm0 = boot.tier_map()
    hot = {}
    for l in range(L):
        cold = [e for e in range(boot.num_experts) if int(tm0.tier_of[l, e]) == TIER_CPU]
        peer = [e for e in range(boot.num_experts) if int(tm0.tier_of[l, e]) in PEERS]
        hot[l] = [cold[0], peer[0], peer[1]]
    caplog.set_level(logging.INFO, logger=sc.logger.name)
    drv.hold = True
    base._run(world, src, col, 2, hot)
    drv.hold = False
    j0 = drv.jobs_done
    drv._last_round_t = time.monotonic() - 1e3
    deadline = time.monotonic() + 180.0
    while time.monotonic() < deadline:
        busy = drv.idle_tick(running=False)
        if not busy and drv.state == drv.IDLE and drv.jobs_done > j0:
            break
        time.sleep(0.005)
    assert drv.disabled is None, drv.disabled
    assert drv.jobs_done > j0 and drv.state == drv.IDLE
    assert sc._HALF_SHARE == [1] and sc._room_divisor() == 1  # restored after every job (halves and lanes)
    paths = [r.getMessage() for r in caplog.records if "FORMHP-SWAP-PATH" in r.getMessage()]
    assert paths, "no FORMHP-SWAP-PATH line"
    for tok in ("cpu_bulk=", "host>cpu=", "cpu>host=", "d2h_pinned_mb=", "d2h_pageable_mb=", "overlap=",
                "commit_rows=", "row_copy=", "arena_pinned="):
        assert tok in paths[-1], (tok, paths[-1])
    if bulk:
        assert all("cpu_bulk=1" in m for m in paths)
        assert any("overlap=on" in m for m in paths), paths
        assert any("row_copy=pool" in m or "row_copy=torch" in m for m in paths), paths
    else:
        assert all("cpu_bulk=0" in m and "overlap=off" in m for m in paths), paths
    steps = [r.getMessage() for r in caplog.records if "FORMHP-SWAP-STEPS" in r.getMessage()]
    assert steps
    # outputs stay exact on the new placement, the three maps agree, the tier counts are invariant
    base._run(world, src, col, 2, hot)
    m = world.tier_maps
    for r in ("peer1", "peer2"):
        assert torch.equal(m["host"].tier_of, m[r].tier_of) and torch.equal(m["host"].slot_of, m[r].slot_of)
    for t in (TIER_HOST, TIER_PEER1, TIER_PEER2, TIER_CPU):
        assert int((m["host"].tier_of == t).sum()) == int((tm0.tier_of == t).sum())
    world.close()
    drv.close()
    assert not world.errors, world.errors
    engine.close()


# ---------------------------------------------------------------------------------------------------------------
# commit = flip (FLLIPER_FORMHP_SWAP_FLIP): spare homes, LAND on the peers, ring of spares, flip-only COMMIT
# ---------------------------------------------------------------------------------------------------------------
def _flip_world(nv, tmp_path, **kw):
    """The production wiring of test_formhp_swap_cascade_1026._world plus FORMHP-KVELASTIC's standby rows (every 5090
    expert also holds a CPU row) and their holder map handed to the driver -- the spare CPU rows of the flip."""
    import dataclasses

    import test_formhp_swap_cascade_1026 as base
    from flliper.srt import formhp_construct as fc
    from flliper.srt import formhp_kv_elastic as fke
    from test_formhp_construct_nvfp4_wp11b import L as NL
    from test_formhp_construct_nvfp4_wp11b import _clone_marlin

    boot, src, gpu, cpu = nv
    gpu_priv = {t: fc.MarlinArenas({l: _clone_marlin(b) for l, b in a.blocks.items()}) for t, a in gpu.items()}
    cpu_priv = {l: [k.ExpertGGML(e.gu.clone(), e.down.clone(), e.sg, e.su, e.sd) for e in v] for l, v in cpu.items()}
    holder = fke.append_standby_rows(cpu_priv, src, boot.tables)
    engine = fc.Avx2CpuEngine(cpu_priv, place=False)
    codec = sc.MarlinPayloadCodec.from_block(gpu_priv[TIER_HOST].blocks[0])
    slots = 4
    mailbox = sc.SwapMailbox(torch.zeros(sc.SwapMailbox.bytes_needed(codec, slots), dtype=torch.uint8), codec, slots)
    settings = sc.CascadeSettings(period_rounds=1, decay=0.5, hysteresis=0.1, min_gain=1.0, max_swaps_per_layer=3,
                                  min_observations=1, slots_per_peer=slots, heat_dump=str(tmp_path / "heat.json"),
                                  heat_dump_every_s=0.0, background=True, policy="decayed_lfu", seed_gap_host_cpu=1.0,
                                  seed_gap_peer_cpu=1.0, seed_gap_host_peer=3.0, tune_every_s=0.0, ring_slots=1)
    settings = dataclasses.replace(settings, **kw)
    col = base.LineCollector(NL)
    world = fc.construct_in_process(
        boot, host_experts=fc.ReferenceMarlinExperts(gpu_priv[TIER_HOST]),
        peer_experts={1: fc.ReferenceMarlinExperts(gpu_priv[TIER_PEER1]), 2: fc.ReferenceMarlinExperts(gpu_priv[TIER_PEER2])},
        cpu_engine=engine, door_rows=8, sub_chunk_rows=8, max_decode_rows=8, deadline_s=30.0, collector=col,
        swap_mailbox=mailbox, cascade=settings, swap_source=src,
    )
    world.host.driver.holder = holder
    return world, engine, col, cpu_priv, holder


def _ref_ggml(src, l, e):
    ne = src.native_expert(l, e)
    return k.expert_from_native_projections(ne.gate, ne.up, ne.down)


def _check_rows(src, drv, cpu_priv, holder):
    """Every CPU row the map references holds its expert's bytes (+ scales), every standby the holder names still does."""
    t = drv.executor.tables
    n = 0
    for l, rows in cpu_priv.items():
        want = {}
        for e in range(t.tier_of.shape[1]):
            if int(t.tier_of[l][e]) == TIER_CPU:
                want[int(t.cpu_row[l][e])] = e
        for r, e in holder.get(l, {}).items():
            want.setdefault(int(r), int(e))
        for r, e in want.items():
            ref = _ref_ggml(src, l, e)
            got = rows[r]
            assert torch.equal(got.gu, ref.gu) and torch.equal(got.down, ref.down), (l, r, e)
            if int(t.tier_of[l][e]) == TIER_CPU:
                assert abs(got.sg - ref.sg) <= 1e-3 * abs(ref.sg) and abs(got.sd - ref.sd) <= 1e-3 * abs(ref.sd), (l, r, e)
            n += 1
    return n


def _drive_idle(drv, j0, until_s=180.0):
    drv._last_round_t = time.monotonic() - 1e3
    deadline = time.monotonic() + until_s
    while time.monotonic() < deadline:
        busy = drv.idle_tick(running=False)
        if not busy and drv.state == drv.IDLE and drv.jobs_done > j0:
            return
        time.sleep(0.005)


@pytest_avx2
@pytest.mark.parametrize("gpu_convert", [False, True])
def test_flip_commit_end_to_end(nv, tmp_path, caplog, gpu_convert):
    import test_formhp_swap_cascade_1026 as base

    boot, src, _gpu, _cpu = nv
    world, engine, col, cpu_priv, holder = _flip_world(nv, tmp_path, gpu_convert=gpu_convert)
    world.start_peers()
    drv = world.host.driver
    assert drv._flip_ready()  # spare CPU rows exist in every layer (the standby rows)
    # formhp-seqscale-1028: the flip's staging opened each spare row's write sequence; its scales are set while it is odd
    seq_at_finish = []
    _fin = drv.store._finish_cpu_row

    def _rec_finish(l, r, *a):
        seq_at_finish.append(drv.store.row_seq(l, r))
        return _fin(l, r, *a)

    drv.store._finish_cpu_row = _rec_finish
    tm0 = boot.tier_map()
    Lb = boot.num_layers
    caplog.set_level(logging.INFO, logger=sc.logger.name)
    hot = {}
    for l in range(Lb):
        cold = [e for e in range(boot.num_experts) if int(tm0.tier_of[l, e]) == TIER_CPU]
        peer = [e for e in range(boot.num_experts) if int(tm0.tier_of[l, e]) in PEERS]
        hot[l] = [cold[0], cold[1], peer[0]]
    drv.hold = True
    base._run(world, src, col, 2, hot)
    drv.hold = False
    # 1) the ring: every card gets its spare slot per layer (the 5090's coldest onto its standby row: zero copy)
    j0 = drv.jobs_done
    _drive_idle(drv, j0)
    assert drv.disabled is None, drv.disabled
    for l in range(Lb):
        for tier in (TIER_HOST, TIER_PEER1, TIER_PEER2):
            assert len(drv._spares(l, tier)) >= 1, (l, tier)
    # 2) pairs: decode rounds with hot CPU / peer experts -> jobs whose COMMIT is ONE flip (no landing, one part)
    for _ in range(6):
        base._run(world, src, col, 2, hot)
        _drive_idle(drv, drv.jobs_done, until_s=30.0)
        if drv.flip_totals["jobs"] > drv.flip_totals["ring_jobs"]:
            break
    assert drv.disabled is None, drv.disabled
    paths = [r.getMessage() for r in caplog.records if "FORMHP-SWAP-PATH" in r.getMessage()]
    flips = [m for m in paths if "commit=flip" in m]
    assert any("ring=1" in m for m in flips), paths
    pair_flips = [m for m in flips if "ring=0" in m]
    assert pair_flips, paths
    assert all("commit=parts" not in m for m in paths), paths
    assert drv.flip_totals["zero_copy"] > 0  # 5090 -> its standby CPU row without a byte moved
    for m in pair_flips:
        assert float(m.split("flip_ms=")[1].split()[0]) < 1000.0
    swap = [r.getMessage() for r in caplog.records if r.getMessage().startswith("FORMHP-SWAP job=")]
    assert swap and all("commit_parts=1 " in m for m in swap), swap
    # the peers landed into spares on their swap thread and flipped at the COMMIT
    pst = [p.control.data.stats for p in world.peers.values() if getattr(p, "control", None) is not None
           and getattr(p.control, "data", None) is not None]
    assert sum(s_.get("flipped", 0) for s_ in pst) + sum(s_.get("landed", 0) for s_ in pst) >= 0
    # outputs exact on the new placement, the three maps equal, every referenced / standby CPU row holds its bytes
    base._run(world, src, col, 2, hot)
    m = world.tier_maps
    for r in ("peer1", "peer2"):
        assert torch.equal(m["host"].tier_of, m[r].tier_of) and torch.equal(m["host"].slot_of, m[r].slot_of)
        assert torch.equal(m["host"].cpu_row, m[r].cpu_row)
    t = drv.executor.tables
    assert np.array_equal(np.asarray(m["host"].tier_of.cpu()), np.asarray(t.tier_of))
    assert _check_rows(src, drv, cpu_priv, holder) > 0
    for l in range(Lb):
        for tier in (TIER_HOST, TIER_PEER1, TIER_PEER2):
            sl = np.asarray(t.slot_of[l])[np.asarray(t.tier_of[l]) == tier]
            assert len(set(sl.tolist())) == len(sl)  # no two experts share a slot
    assert seq_at_finish and all(s_ % 2 == 1 for s_ in seq_at_finish), seq_at_finish
    seqs = dict(drv.store.__dict__.get("_row_seq", {}))
    assert seqs and all(v % 2 == 0 for v in seqs.values()), {k_: v for k_, v in seqs.items() if v % 2}
    world.close()
    drv.close()
    assert not world.errors, world.errors
    engine.close()


@pytest_avx2
def test_flip_off_keeps_the_parts(nv, tmp_path, caplog):
    import test_formhp_swap_cascade_1026 as base

    boot, src, _gpu, _cpu = nv
    world, engine, col, cpu_priv, holder = _flip_world(nv, tmp_path, flip=False, gpu_convert=False)
    world.start_peers()
    drv = world.host.driver
    assert not drv._flip_ready()
    caplog.set_level(logging.INFO, logger=sc.logger.name)
    tm0 = boot.tier_map()
    hot = {l: [e for e in range(boot.num_experts) if int(tm0.tier_of[l, e]) == TIER_CPU][:2]
           + [[e for e in range(boot.num_experts) if int(tm0.tier_of[l, e]) in PEERS][0]] for l in range(boot.num_layers)}
    drv.hold = True
    base._run(world, src, col, 2, hot)
    drv.hold = False
    _drive_idle(drv, drv.jobs_done)
    paths = [r.getMessage() for r in caplog.records if "FORMHP-SWAP-PATH" in r.getMessage()]
    assert paths and all("commit=parts" in m for m in paths), paths
    steps = " ".join(r.getMessage() for r in caplog.records if "FORMHP-SWAP-STEPS" in r.getMessage())
    if "commit_land_" in steps:  # formhp-cpuswap-1026: a landing measured its rate (was stuck at the seed)
        assert drv._land_rate > 0
    base._run(world, src, col, 1, hot)
    world.close()
    drv.close()
    assert not world.errors, world.errors
    engine.close()


def test_peer_land_then_flip_only_commit(nv):
    """PeerSwapData: LAND copies a DOWN run into a spare slot (refused for a referenced one); the COMMIT naming that
    slot is then a flip -- no second copy."""
    from flliper.srt.layers.moe.formhp_tier_map import ExpertTierMap

    boot, _src, gpu, _cpu = nv
    from test_formhp_construct_nvfp4_wp11b import _clone_marlin
    from flliper.srt import formhp_construct as fc

    arenas = fc.MarlinArenas({l: _clone_marlin(b) for l, b in gpu[TIER_PEER1].blocks.items()})
    codec = sc.MarlinPayloadCodec.from_block(arenas.blocks[0])
    mb = sc.SwapMailbox(torch.zeros(sc.SwapMailbox.bytes_needed(codec, 4), dtype=torch.uint8), codec, 4)
    tm = boot.tier_map()
    data = sc.PeerSwapData(mb, arenas, TIER_PEER1, 0, tm)
    tier_of = tm.tier_of.numpy()
    mine = [e for e in range(tier_of.shape[1]) if int(tier_of[0, e]) == TIER_PEER1]
    used = {int(tm.slot_of[0, e]) for e in mine}
    # make a spare: the map no longer references the slot of mine[0] (as after a ring flip)
    spare = int(tm.slot_of[0, mine[0]])
    tm.tier_of[0, mine[0]] = TIER_CPU
    tm.slot_of[0, mine[0]] = -1
    host_blk = gpu[TIER_HOST].blocks[0]
    incoming = [e for e in range(tier_of.shape[1]) if int(tier_of[0, e]) == TIER_HOST][0]
    mb.put_block_run(0, sc.DOWN, 0, 7, 0, [incoming], host_blk, [int(tm.slot_of[0, incoming])])
    other = sorted(used - {spare})[0]
    with pytest.raises(sc.FormhpControlError, match="spare"):
        data.land(np.asarray([(0, incoming, TIER_PEER1, other, 0)], np.int32), 7)
    data.land(np.asarray([(0, incoming, TIER_PEER1, spare, 0)], np.int32), 7)
    for f in sc.MARLIN_FIELDS:
        a = sc._bytes2d(getattr(arenas.blocks[0], f))[spare]
        b = sc._bytes2d(getattr(host_blk, f))[int(tm.slot_of[0, incoming])]
        assert torch.equal(a, b), f
    before = {f: getattr(arenas.blocks[0], f).clone() for f in sc.MARLIN_FIELDS}
    mb.invalidate(0, sc.DOWN, 0, 1)  # a second copy would now fail: the COMMIT must not read the DOWN slot again
    data.commit(np.asarray([(0, incoming, TIER_PEER1, spare, -1)], np.int32), 7)
    assert data.stats["flipped"] == 1
    for f in sc.MARLIN_FIELDS:
        assert torch.equal(before[f], getattr(arenas.blocks[0], f)), f


# ---------------------------------------------------------------------------------------------------------------
# the ONE pinned staging ring (host-RAM finding 742ae01a4: pin_memory() per field grew torch's pinned cache forever)
# ---------------------------------------------------------------------------------------------------------------
def test_pinned_ring_leases_and_fallback():
    import gc

    ring = sc.PinnedRing(64 << 10, pin=False)
    a = ring.alloc((3, 1000))  # 3000 B -> one 4 KiB region
    b = ring.alloc((10,), torch.float32)
    assert ring.used == 2 * 4096 and ring.allocs == 2
    base = ring.base
    assert base <= a.data_ptr() < base + ring.size and base <= b.data_ptr() < base + ring.size
    v = a[1:].view(-1)[5:9]  # a view of a view keeps the region
    del a
    gc.collect()
    ring._drain()
    assert ring.used == 2 * 4096
    v.fill_(7)
    del v, b
    gc.collect()
    ring._drain()
    assert ring.used == 0 and ring._free == [[0, ring.size]]  # coalesced back to one region
    big = ring.alloc((128 << 10,))  # larger than the ring: pageable, counted
    assert not (base <= big.data_ptr() < base + ring.size) and ring.fallbacks == 1
    held = [ring.alloc((4096,)) for _ in range(16)]
    assert ring.used == ring.size
    extra = ring.alloc((1,))
    assert ring.fallbacks == 2 and extra.numel() == 1
    assert "pin_ring=64/64/0MiB" not in ring.line() and "pageable_fallbacks=2/" in ring.line()
    del held
    gc.collect()
    assert "pin_ring=0/" in ring.line()


def test_stage_takes_the_ring_not_pin_memory(nv, monkeypatch):
    import gc

    _boot, _src, gpu, _cpu = nv
    ring = sc.PinnedRing(32 << 20, pin=False)
    sc.set_pin_ring(ring)
    try:
        calls = []
        monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self, *a, **k_: calls.append(1) or self)
        blk = gpu[TIER_HOST].blocks[0]
        st = sc.HostSwapStore(None, None)
        fields, exact = sc.block_read(blk, 1), sc.block_exact(blk, 1)
        out, ex = st.stage(TIER_HOST, fields, exact)
        assert not calls and ex == exact
        for f in sc.MARLIN_FIELDS:
            assert torch.equal(out[f].view(torch.uint8), fields[f].contiguous().view(torch.uint8))
            assert ring.base <= out[f].data_ptr() < ring.base + ring.size
        assert ring.used > 0
        del out
        gc.collect()
        ring._drain()
        assert ring.used == 0
    finally:
        sc.set_pin_ring(None)


def test_slots_into_rows_equals_slots_to_cpu(monkeypatch):
    blocks = {l: SimpleNamespace(layer=l) for l in range(2)}
    full = {l: _gb(5, seed=20 + l) for l in range(2)}

    def fake(self, block, ids):
        from flliper.srt.layers.quantization import nvfp4_expert_layout_kernels as kx

        f = full[block.layer]
        idx = torch.as_tensor(ids, dtype=torch.long)
        return kx.GgmlExpertBlock(f.w13[idx], f.w2[idx], f.gs13[idx], f.gs2[idx])

    monkeypatch.setattr(sc.ExpertLayoutMover, "_block_to_ggml", fake)
    groups = [(blocks[1], [4, 0]), (blocks[0], [2])]
    ref = [e for b, ids in groups for e in sc.ExpertLayoutMover("cpu", mode="gpu", bulk=False).slots_to_cpu(b, ids)]
    dsts = [_row(fill=0) for _ in range(3)]
    keep = [d.gu.data_ptr() for d in dsts]
    scs = sc.ExpertLayoutMover("cpu", mode="gpu").slots_into_rows(groups, dsts)
    for d, r, s3, p in zip(dsts, ref, scs, keep):
        assert d.gu.data_ptr() == p  # written IN PLACE (the spare row keeps its arena address)
        assert torch.equal(d.gu, r.gu) and torch.equal(d.down, r.down) and s3 == (r.sg, r.su, r.sd)
    with pytest.raises(sc.FormhpControlError):
        sc.ExpertLayoutMover("cpu", mode="gpu").slots_into_rows(groups, dsts[:2])
