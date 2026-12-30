# SPDX-License-Identifier: Apache-2.0
"""formhp-p2pdirect-1028 -- host <-> 3080 swap moves straight into the 3080's expert slots over BAR1. CPU only.

Before: 5090 -> 3080 went into a 32+32-slot region on the 3080 (169 MiB each) and the 3080 copied it into its
arena (LAND); 3080 -> 5090 was copied out by the 3080 first (PREPARE). Pinned here:

  * adoption: every Marlin parameter of a layer moves into ONE exportable allocation, bit-identical, the parameters become
    views of it, the old storage is freed; a parameter with another alias (it would keep routing to the old bytes) and an
    allocation the free VRAM does not pay are refused by name;
  * DOWN writes every field of the 5090 slot straight into the 3080's spare slot, then ONE fence per seat after the last write
    (MUTANT GUARD "fence weg": the LAND only follows a fenced write); UP reads every field straight out of the 3080 slot;
  * the sampled check (MUTANT GUARD "Prüfsumme weg"): a corrupted write is rewritten before anything is routed to it, the lanes
    fall back to the mailbox for new plans; persistent corruption raises, the 5090 block keeps its bytes on a bad read;
  * end to end on the real-NVFP4 world: every round's output exact against the dense reference, maps equal on all ranks, the
    3080s copy nothing (LAND direct=, PREPARE validates only), the 5090 wrote / read the expert slots;
  * the plan books no slot region and no 5090 UP zone on the direct path; FLLIPER_FORMHP_SWAP_P2P_DIRECT=0 = the old posts.
"""

from __future__ import annotations

import gc
import logging
import os
import types
import weakref

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import formhp_construct as fc  # noqa: E402
from flliper.srt import formhp_plan as fp  # noqa: E402
from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST, TIER_PEER1, TIER_PEER2  # noqa: E402
from flliper.srt.layers.moe import formhp_cpu_nvfp4_avx2 as k  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as sc  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_direct as sd  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=120, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def _strict_tier_order(monkeypatch):
    """formhp-coldstart-1029: host <-> 3080 exchanges are decided by the cost model by default (FLLIPER_FORMHP_PLACE_COST_ON); this file pins the strict
    5090 > 3080 > CPU order of the heat-ranked rule, i.e. the switch's OFF form (the A/B notaus)."""
    monkeypatch.setenv("FLLIPER_FORMHP_PLACE_COST_ON", "0")

from test_formhp_construct_nvfp4_wp11b import SyntheticNvfp4Source, _clone_marlin, make_boot  # noqa: E402

PEERS = (TIER_PEER1, TIER_PEER2)
pytest_avx2 = pytest.mark.skipif(not k.cpu_has_avx2(), reason="needs avx2/fma/f16c for the CPU tier engine")


@pytest.fixture(autouse=True)
def _pair_cascade(monkeypatch):
    """Every card of this world is full and every exchange has a partner: the PAIR cascade. The one distributor that plans since 18.11. lands an expert in a free row only
    (its own data plane: test_formhp_swap_lfu_1026, the world with ``spare_rows``); both go through the same movers. The idle loop drives the jobs here: since 12.11. a server
    without a decode moves no expert for its heat (test_formhp_ll4_idle_no_heat_plan_1114), so that rule is off."""
    for name in ("FLLIPER_FORMHP_CENTRAL_PLACE", "FLLIPER_FORMHP_IDLE_NO_HEAT_PLAN", "FLLIPER_FORMHP_IDLE_NO_RING_PARK"):
        monkeypatch.setenv(name, "0")


@pytest.fixture(scope="module")
def nv(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("p2pdirect")
    boot = make_boot(tmp)
    src = SyntheticNvfp4Source()
    gpu = {t: fc.MarlinArenas(fc.build_marlin_arenas(src, boot.tables, t)) for t in (TIER_HOST, TIER_PEER1, TIER_PEER2)}
    cpu = fc.build_cpu_arenas(src, boot.tables)
    return boot, src, gpu, cpu


@pytest.fixture(autouse=True)
def _every(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_P2P_CHECK", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_P2P_CHECK_EVERY", "1")
    monkeypatch.delenv("FLLIPER_FORMHP_SWAP_P2P_DIRECT", raising=False)


def _module(blk):
    """A MoE experts module as the loader leaves it: the Marlin form as Parameters (gs as [E])."""
    m = torch.nn.Module()
    for f, name in sd.FIELD_PARAMS:
        t = getattr(blk, f).detach().clone()
        if f in ("gs13", "gs2"):
            t = t.reshape(-1).clone()
        setattr(m, name, torch.nn.Parameter(t, requires_grad=False))
    return m


def _cpu_alloc(store):
    def alloc(size):
        buf = torch.zeros(int(size), dtype=torch.uint8)
        store.append(buf)
        return ("h", len(store) - 1, int(size)), buf

    return alloc


def _peer_lanes(gpu, python=False, **kw):
    blocks = {0: {l: _clone_marlin(b) for l, b in gpu[TIER_PEER1].blocks.items()},
              1: {l: _clone_marlin(b) for l, b in gpu[TIER_PEER2].blocks.items()}}
    lanes = sd.DirectLanes.in_process(blocks, **kw)
    if python:
        # formhp-directnative-1029: these tests observe / damage the moves through the Python hooks (``log``, ``corrupt``,
        # ``_read``), which the native engine job bypasses -> the Python path; the native path's equivalent coverage
        # (bytes, fence last, corruption after the engine job, persistent corruption) is test_formhp_directnative_1029.py
        lanes.ptr = None
    return lanes, blocks


def _bytes(b, slot):
    return torch.cat([sd.field_rows(getattr(b, f))[slot] for f in sd.FIELDS])


# ------------------------------------------------------------------------------------------------------------------------------
# 1. adoption
# ------------------------------------------------------------------------------------------------------------------------------
def test_adoption_moves_every_field_into_one_allocation_bit_identical(nv):
    _boot, _src, gpu, _cpu = nv
    mods = {l: _module(b) for l, b in gpu[TIER_PEER1].blocks.items()}
    want = {l: {name: getattr(m, name).detach().clone() for _f, name in sd.FIELD_PARAMS} for l, m in mods.items()}
    olds = [weakref.ref(getattr(m, name).data.untyped_storage()) for m in mods.values() for _f, name in sd.FIELD_PARAMS]
    store = []
    released = []
    ad = sd.adopt_layers(mods, _cpu_alloc(store), world=3, release=lambda: released.append(1), allow_move=True)
    assert ad.why == "" and ad.order == sorted(mods) and len(store) == len(mods) + 1 and len(released) == len(mods)
    for i, l in enumerate(ad.order):
        buf = store[i]
        lo, hi = buf.data_ptr(), buf.data_ptr() + buf.numel()
        lay = ad.layouts[l]
        for f, name in sd.FIELD_PARAMS:
            p = getattr(mods[l], name)
            assert torch.equal(p, want[l][name]), (l, name)
            assert lo <= p.data_ptr() < hi, (l, name)  # a view of the allocation
            off, per, n = lay.fields[f]
            assert p.data_ptr() == lo + off and per * n == p.numel() * p.element_size()
        assert lay.check_off + 3 * sd.CHECK_SLOT <= lay.size
    # formhp-p2pborn-1029: the self-test rows are an allocation of their own (after the layers), no layer carries a tail
    assert ad.selftest is not None and len(store) == len(mods) + 1 and all(ad.layouts[l].selftest_off < 0 for l in mods)
    gc.collect()
    assert all(w() is None for w in olds)  # the old storage is gone: nothing keeps routing to it


def test_adoption_refuses_a_parameter_with_another_alias(nv):
    _boot, _src, gpu, _cpu = nv
    mods = {l: _module(b) for l, b in gpu[TIER_PEER1].blocks.items()}
    l1 = sorted(mods)[1]
    alias = mods[l1].w2_weight.data.view(-1)  # e.g. a cached Marlin pointer
    store = []
    ad = sd.adopt_layers(mods, _cpu_alloc(store), world=3, allow_move=True)
    assert ad.order == [sorted(mods)[0]] and "w2_weight is not alone on its storage" in ad.why
    assert mods[l1].w2_weight.data_ptr() == alias.data_ptr()  # untouched


def test_adoption_stops_where_the_free_vram_does_not_pay(nv):
    _boot, _src, gpu, _cpu = nv
    mods = {l: _module(b) for l, b in gpu[TIER_PEER1].blocks.items()}
    ad = sd.adopt_layers(mods, _cpu_alloc([]), world=3, free_bytes=lambda: 100 << 20, margin=400 << 20, allow_move=True)
    assert ad.order == [] and "does not fit the free" in ad.why


# ------------------------------------------------------------------------------------------------------------------------------
# 2. the lanes
# ------------------------------------------------------------------------------------------------------------------------------
def test_down_writes_the_spare_slot_then_fences_once_per_seat(nv):
    _boot, _src, gpu, _cpu = nv
    log = []
    lanes, pb = _peer_lanes(gpu, python=True, log=log)
    host = gpu[TIER_HOST].blocks
    l0 = min(host)
    before = {s: _bytes(pb[1][l0], s).clone() for s in range(pb[1][l0].w13.shape[0])}
    assert pb[1][l0].w13.shape[0] >= 2 and host[l0].w13.shape[0] >= 2
    lanes.write_runs(1, 7, [(l0, 5, 0, 0), (l0, 6, 1, 1)], host)
    assert torch.equal(_bytes(pb[1][l0], 0), _bytes(host[l0], 0)) and torch.equal(_bytes(pb[1][l0], 1), _bytes(host[l0], 1))
    for s, b in before.items():
        if s not in (0, 1):
            assert torch.equal(_bytes(pb[1][l0], s), b), s  # nothing else on the 3080 changed
    writes = [i for i, e in enumerate(log) if e[0] == "write"]
    fences = [i for i, e in enumerate(log) if e[0] == "fence"]
    assert len([i for i in writes if log[i][3] in sd.FIELDS]) == len(sd.FIELDS)  # consecutive src AND dst: one per field
    for name in sd.SIDECARS:  # the exact sidecars by the slot path's rule (finite on the 5090 -> replaces the 3080's)
        hs, ps = getattr(host[l0], name), getattr(pb[1][l0], name)
        if hs is not None and ps is not None:
            assert torch.equal(ps[:2], hs[:2]), name
    assert len(fences) == 1 and fences[0] > writes[-1] and log[fences[0]] == ("fence", 1)
    assert lanes.xfer["down"] == 2 and lanes.check["down_checked"] == 2 and lanes.disabled == ""


def test_up_reads_the_expert_slot_into_the_5090_spare(nv):
    _boot, _src, gpu, _cpu = nv
    lanes, pb = _peer_lanes(gpu)
    l0 = min(pb[0])
    hb = _clone_marlin(gpu[TIER_HOST].blocks[l0])
    lanes.read_runs(0, 3, [(l0, 9, 1, hb, 0), (l0, 10, 0, hb, 1)])
    assert torch.equal(_bytes(hb, 0), _bytes(pb[0][l0], 1)) and torch.equal(_bytes(hb, 1), _bytes(pb[0][l0], 0))
    assert lanes.xfer["up"] == 2 and lanes.check["up_checked"] == 2


def _flaky(times):
    left = {"n": int(times)}

    def corrupt(seat, layer, f, slot0, rows):
        if left["n"] > 0 and f == "w13":
            left["n"] -= 1
            rows.view(-1)[7] ^= 0xFF

    return corrupt


def test_mutant_guard_a_corrupted_direct_write_is_rewritten_before_the_land(nv, caplog):
    _boot, _src, gpu, _cpu = nv
    lanes, pb = _peer_lanes(gpu, python=True, corrupt=_flaky(1))
    host = gpu[TIER_HOST].blocks
    l0 = min(host)
    with caplog.at_level(logging.ERROR):
        lanes.write_runs(0, 9, [(l0, 1, 0, 1)], host)
    assert torch.equal(_bytes(pb[0][l0], 1), _bytes(host[l0], 0))
    assert lanes.check["mismatch"] == 1 and lanes.check["retry_ok"] == 1 and lanes.disabled.startswith("DOWN seat 0 job 9")
    assert "FORMHP-SWAP-P2P-CHECKSUM MISMATCH down seat=0 job=9" in caplog.text
    assert sc._plan_bar(types.SimpleNamespace(bar=lanes)) is None  # new plans: the mailbox


def test_mutant_guard_persistent_corruption_raises(nv):
    _boot, _src, gpu, _cpu = nv
    lanes, _pb = _peer_lanes(gpu, python=True, corrupt=_flaky(10**6))
    host = gpu[TIER_HOST].blocks
    with pytest.raises(RuntimeError, match="rewrite over BAR1 mismatches too"):
        lanes.write_runs(0, 9, [(min(host), 1, 0, 1)], host)
    assert lanes.disabled


def test_mutant_guard_a_bad_up_read_is_reread(nv, monkeypatch):
    _boot, _src, gpu, _cpu = nv
    lanes, pb = _peer_lanes(gpu, python=True)
    l0 = min(pb[0])
    hb = _clone_marlin(gpu[TIER_HOST].blocks[l0])
    read0 = lanes._read
    left = {"n": 1}

    def bad_read(seat, layer, f, slot0, dst):
        read0(seat, layer, f, slot0, dst)
        if left["n"] > 0 and f == "s13":
            left["n"] -= 1
            dst.view(-1)[3] ^= 0x01  # the switch delivered one wrong byte into the 5090 slot

    lanes._read = bad_read
    lanes.read_runs(0, 4, [(l0, 9, 1, hb, 0)])
    assert torch.equal(_bytes(hb, 0), _bytes(pb[0][l0], 1))
    assert lanes.check["mismatch"] == 1 and lanes.check["retry_ok"] == 1 and lanes.disabled


def test_sampling_every_nth_and_off(nv, monkeypatch):
    # formhp-e1fix-1103 v5 (2): DOWN reads back EVERY expert by default; this test pins the sampling MECHANISM, so the DOWN rule is
    # lifted to the base sampling here
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_P2P_CHECK_DOWN_EVERY", "1000000")
    _boot, _src, gpu, _cpu = nv
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_P2P_CHECK_EVERY", "2")
    lanes, _pb = _peer_lanes(gpu)
    host = gpu[TIER_HOST].blocks
    l0 = min(host)
    n = min(host[l0].w13.shape[0], 2)
    lanes.write_runs(0, 1, [(l0, e, e, e) for e in range(n)] + [(l0, 9, 0, 0), (l0, 8, 1, 1)][:4 - n], host)
    assert lanes.check["down_checked"] == 2
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_P2P_CHECK", "0")
    off, _pb2 = _peer_lanes(gpu)
    off.write_runs(0, 1, [(l0, 0, 0, 0)], host)
    assert off.check["down_checked"] == 0


def test_verify_block_names_a_moved_arena(nv):
    _boot, _src, gpu, _cpu = nv
    lanes, pb = _peer_lanes(gpu)
    l0 = min(pb[0])
    lanes.peer_ptrs[(l0, "w13")] = pb[0][l0].w13.data_ptr()
    lanes.verify_block(l0, pb[0][l0])
    moved = _clone_marlin(pb[0][l0])
    with pytest.raises(RuntimeError, match="the arena moved"):
        lanes.verify_block(l0, moved)


# ------------------------------------------------------------------------------------------------------------------------------
# 3. end to end: the cascade with the direct lanes (real-NVFP4 world, outputs exact every round)
# ------------------------------------------------------------------------------------------------------------------------------
@pytest_avx2
def test_repro_host_peer_moves_go_straight_into_the_expert_slots_with_exact_outputs(nv, tmp_path, caplog, monkeypatch):
    """The production wiring with spare homes (FORMHP-KVELASTIC standby rows -> the flip): every host <-> 3080 move of a
    pair job goes straight into / out of the expert slots, the 3080s copy nothing, outputs exact every round, maps equal."""
    for name in ("FLLIPER_FORMHP_IDLE_NO_HEAT_PLAN", "FLLIPER_FORMHP_IDLE_NO_RING_PARK"):     # the rounds drive the jobs here, as in the server
        monkeypatch.delenv(name)
    import test_formhp_cpuswap_1026 as cs
    import test_formhp_swap_cascade_1026 as base

    boot, src, _gpu, _cpu = nv
    world, engine, col, cpu_priv, holder = cs._flip_world(nv, tmp_path)
    drv = world.host.driver
    mb = drv.mailbox
    datas = [p.control.data for p in world.peers.values() if getattr(getattr(p, "control", None), "data", None) is not None]
    assert len(datas) == 2
    log = []
    mb.bar = sd.DirectLanes.in_process({d.seat: d.arenas.blocks for d in datas}, log=log)
    # formhp-directnative-1029: the CPU engine up before the first job, so every direct unit runs the native path (one engine
    # job per write_runs / read_runs; ``log`` then sees no write / fence -- the fence-order check below is the Python path's)
    from flliper.srt.layers.moe import formhp_swap_engine as se

    se.prepare(["cpu"], wait=True)
    world.start_peers()
    assert drv._flip_ready()
    tm0 = boot.tier_map()
    Lb = boot.num_layers
    caplog.set_level(logging.INFO, logger=sc.logger.name)
    hot = {}
    for l in range(Lb):
        cold = [e for e in range(boot.num_experts) if int(tm0.tier_of[l, e]) == TIER_CPU]
        peer = [e for e in range(boot.num_experts) if int(tm0.tier_of[l, e]) in PEERS]
        hot[l] = [peer[0], peer[1], cold[0]]  # 3080 experts hammered: 3080 -> 5090, the 5090's coldest down
    drv.hold = True
    base._run(world, src, col, 2, hot)
    drv.hold = False
    cs._drive_idle(drv, drv.jobs_done)  # the ring of spares first
    for _ in range(10):
        base._run(world, src, col, 2, hot)  # every round's output against the dense reference
        cs._drive_idle(drv, drv.jobs_done, until_s=30.0)
        if mb.bar.xfer["down"] > 0 and mb.bar.xfer["up"] > 0:
            break
    base._run(world, src, col, 2, hot)
    assert drv.disabled is None, drv.disabled
    m = world.tier_maps
    for r in ("peer1", "peer2"):
        assert torch.equal(m["host"].tier_of, m[r].tier_of) and torch.equal(m["host"].slot_of, m[r].slot_of)
        assert torch.equal(m["host"].cpu_row, m[r].cpu_row)
    assert mb.bar.xfer["down"] > 0 and mb.bar.xfer["up"] > 0, mb.bar.xfer
    print(f"FORMHP-P2PDIRECT-E2E xfer={dict(mb.bar.xfer)}")
    if sc._peer_cpu_direct(mb.bar) and ("cpu", -1) in se._ENGINES:
        # formhp-coldstart-1029 stage 2c: the CPU <-> 3080 legs of this world went over the lanes (no host mailbox), outputs exact above
        assert mb.bar.xfer.get("cpu_down", 0) > 0 and mb.bar.xfer.get("cpu_up", 0) > 0, mb.bar.xfer
    if se.enabled() and ("cpu", -1) in se._ENGINES and sd.direct_native_on():
        assert mb.bar.xfer.get("native", 0) > 0, mb.bar.xfer  # the direct units ran as engine jobs, outputs exact
    assert mb.bar.check["mismatch"] == 0 and mb.bar.check["down_checked"] > 0 and mb.bar.check["up_checked"] > 0
    peer_lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("FORMHP-SWAP-PEER")]
    lands = [p for p in peer_lines if " land " in p]
    assert any(" direct=" in p and " direct=0 " not in p for p in lands), lands
    assert all(" bar1=0 " in p for p in lands), lands  # no slot-region copy on the 3080
    assert sum(d.stats.get("landed_direct", 0) for d in datas) > 0
    assert sum(d.stats.get("prepared_direct", 0) for d in datas) > 0  # PREPARE validated, copied nothing out
    steps = " ".join(r.getMessage() for r in caplog.records if r.getMessage().startswith("FORMHP-SWAP-STEPS"))
    assert "down_direct_seat" in steps and "up_direct_to_host_seat" in steps, steps
    if mb.bar.xfer.get("cpu_down", 0) and sc._env_flag("FLLIPER_FORMHP_SWAP_CPU_BUNDLE", True):
        assert "down_cpu_convert_py=" in steps, steps  # formhp-coldstart-1029 stage 2d (its bundles are a flip job's, and not every world gets one)
    # every 3080 write was fenced before its unit returned (the LAND follows the unit)
    for s in {e[1] for e in log if e[0] == "write"}:
        idx_w = [i for i, e in enumerate(log) if e[0] == "write" and e[1] == s]
        idx_f = [i for i, e in enumerate(log) if e[0] == "fence" and e[1] == s]
        assert idx_f and idx_f[-1] > idx_w[-1]
    world.close()
    drv.close()
    assert not world.errors, world.errors
    engine.close()


def test_plan_without_flip_moves_host_peer_through_the_mailbox():
    """Admission: the direct lanes write spare slots only -- without the flip a plan routes host <-> 3080 to the mailbox."""
    bar = types.SimpleNamespace(direct=True, slots=1 << 20, disabled="")
    assert sc._is_direct(bar) and not sc._is_direct(types.SimpleNamespace(slots=32)) and not sc._is_direct(None)


# ------------------------------------------------------------------------------------------------------------------------------
# 4. the plan's posts
# ------------------------------------------------------------------------------------------------------------------------------
def test_plan_books_no_slot_region_and_no_up_zone_on_the_direct_path(monkeypatch):
    direct = fp.swap_peer_post_bytes()
    assert fp.swap_host_zone_bytes() == 0
    assert direct == sd.direct_peer_post_bytes(48, fp.EXPERT_LAYER_BYTES)
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_P2P_DIRECT", "0")
    old = fp.swap_peer_post_bytes()
    assert old == fp.swap_bar1_peer_bytes(fp.swap_bar1_booked_slots()) and fp.swap_host_zone_bytes() == fp.SWAP_BAR1_HOST_BYTES
    assert direct < old  # the 3080 gets expert slots back; the 5090 its whole UP zone


def test_mutant_guard_the_arena_moves_before_any_capture_or_pointer_registration():
    """Danger direction (fork B, 28.10.): the peer graphs (PeerGraph._ptrs), the arm graphs, the ZC share, the cold ring and
    the C++ engine registers bake the arena's addresses -- the move must run BEFORE them, or they read freed memory. The
    construction opens the direct lanes (the move) before construct_rank, which builds the arena blocks, attaches the ZC
    share and captures the peer graphs."""
    import inspect

    src = inspect.getsource(fc.construct_for_model_runner)
    assert "open_swap_direct(" in src and "construct_rank(" in src
    assert src.index("open_swap_direct(") < src.index("construct_rank(")
    rank_src = inspect.getsource(fc.construct_rank)
    for late in ("MarlinArenas.from_model_layers", "attach_peer_zc", "attach_peer_graph"):
        assert late in rank_src, late


# ------------------------------------------------------------------------------------------------------------------------------
# 4. formhp-coldstart-1029 stage 2c (Q1 MUSS-3): the CPU <-> 3080 direct legs when they fail / are not taken
# ------------------------------------------------------------------------------------------------------------------------------
def _direct_flip_world(nv, tmp_path):
    import test_formhp_cpuswap_1026 as cs

    boot, src, _gpu, _cpu = nv
    world, _engine, col, _cpu_priv, _holder = cs._flip_world(nv, tmp_path)
    drv = world.host.driver
    mb = drv.mailbox
    datas = [p.control.data for p in world.peers.values() if getattr(getattr(p, "control", None), "data", None) is not None]
    mb.bar = sd.DirectLanes.in_process({d.seat: d.arenas.blocks for d in datas})
    from flliper.srt.layers.moe import formhp_swap_engine as se

    se.prepare(["cpu"], wait=True)
    world.start_peers()
    tm0 = boot.tier_map()
    hot = {}
    for l in range(boot.num_layers):
        cold = [e for e in range(boot.num_experts) if int(tm0.tier_of[l, e]) == TIER_CPU]
        peer = [e for e in range(boot.num_experts) if int(tm0.tier_of[l, e]) in PEERS]
        hot[l] = [peer[0], peer[1], cold[0]]
    return world, drv, mb, datas, src, col, hot


def _maps_equal(world):
    m = world.tier_maps
    for r in ("peer1", "peer2"):
        assert torch.equal(m["host"].tier_of, m[r].tier_of) and torch.equal(m["host"].slot_of, m[r].slot_of)
        assert torch.equal(m["host"].cpu_row, m[r].cpu_row)


@pytest_avx2
def test_a_throwing_direct_read_commits_nothing_and_leaves_the_rows_closed(nv, tmp_path, monkeypatch):
    """Q1 MUSS-3a: the 3080 -> CPU leg throws after the PREPARE told the 3080 to copy nothing -- the job commits nothing (the cascade
    stops by name, as for any staging error), the maps stay equal on every rank, the spare CPU rows of the failed run were never opened,
    and the rounds keep their exact outputs."""
    import test_formhp_cpuswap_1026 as cs
    import test_formhp_swap_cascade_1026 as base

    world, drv, mb, _datas, src, col, hot = _direct_flip_world(nv, tmp_path)
    tried = []

    def boom(self, seat, job, items, like, rec=None):
        keys = {(int(l), int(e)) for l, e, _s, _i in items}
        tried.extend((int(it[2]), int(it[7])) for it in drv.job.up if (int(it[2]), int(it[3])) in keys)  # (layer, spare CPU row)
        raise RuntimeError("injected BAR1 read failure")

    monkeypatch.setattr(sd.DirectLanes, "read_fields", boom)
    drv.hold = True
    base._run(world, src, col, 2, hot)
    drv.hold = False
    for _ in range(10):
        cs._drive_idle(drv, drv.jobs_done, until_s=30.0)
        base._run(world, src, col, 2, hot)  # outputs exact every round, before and after the failure
        if tried:
            break
    assert tried, "no 3080 -> CPU item in this world"
    assert drv.disabled and "injected BAR1 read failure" in drv.disabled
    _maps_equal(world)
    opened = getattr(drv.store, "_row_open", {}) or {}
    assert not [x for x in tried if x[1] in set(opened.get(x[0], ()) or ())], (tried, opened)  # M7-style: never opened, nothing torn
    m = world.tier_maps["host"]
    assert not any(bool(((m.tier_of[l] == TIER_CPU) & (m.cpu_row[l] == r)).any()) for l, r in tried)  # no commit routed to them
    j = drv.jobs_done
    base._run(world, src, col, 2, hot)
    assert drv.jobs_done == j  # stopped by name: no further flip
    world.close()
    drv.close()


@pytest_avx2
def test_a_cpu_write_the_lanes_do_not_take_goes_through_the_mailbox_without_direct_k0(nv, tmp_path, monkeypatch):
    """Q1 MUSS-3b (kills M5): write_fields not taken (the engine refuses ``direct_cpu_write``) -> those CPU -> 3080 items go through the
    host mailbox, their LAND cell carries NO DIRECT_K0 (the 3080 copies them), outputs exact every round, maps equal."""
    import numpy as np

    import test_formhp_cpuswap_1026 as cs
    import test_formhp_swap_cascade_1026 as base
    from flliper.srt.layers.moe import formhp_swap_engine as se
    from flliper.srt.layers.moe.formhp_control import KIND_COMMIT, KIND_LAND

    real = se.run_moves
    monkeypatch.setattr(se, "run_moves", lambda dev, host, f, m, **kw: None if kw.get("what") == "direct_cpu_write"
                        else real(dev, host, f, m, **kw))
    world, drv, mb, _datas, src, col, hot = _direct_flip_world(nv, tmp_path)
    lands = []
    real_send = drv._send_land

    def send_land():
        job = drv.job
        cpu_items = {(int(it[2]), int(it[3])) for it in getattr(job, "down", ()) if int(it[4]) == TIER_CPU} if job else set()
        sent = []
        orig = drv.control.send

        def rec(cells, fp, kind=KIND_COMMIT, job=0):
            if kind == KIND_LAND:
                sent.append(np.asarray(cells).reshape(-1, 5).copy())
            return orig(cells, fp, kind=kind, job=job)

        drv.control.send = rec
        try:
            return real_send()
        finally:
            drv.control.send = orig
            for cells in sent:
                for l, e, _t, _s, k in cells.tolist():
                    if (int(l), int(e)) in cpu_items:
                        lands.append(int(k))

    drv._send_land = send_land
    drv.hold = True
    base._run(world, src, col, 2, hot)
    drv.hold = False
    for _ in range(10):
        cs._drive_idle(drv, drv.jobs_done, until_s=30.0)
        base._run(world, src, col, 2, hot)  # every round exact against the dense reference
        if lands:
            break
    assert drv.disabled is None, drv.disabled
    assert lands, "no CPU -> 3080 item in this world"
    assert all(k < sd.DIRECT_K0 for k in lands), lands  # through the mailbox: the 3080 copies them
    assert mb.bar.xfer.get("cpu_down", 0) == 0
    _maps_equal(world)
    world.close()
    drv.close()
