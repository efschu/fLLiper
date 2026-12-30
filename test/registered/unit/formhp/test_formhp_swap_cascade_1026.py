"""formhp-swaps-1026 -- the online expert cascade 5090 > 3080s > CPU (``formhp_swap_cascade``), CPU only.

Boot formb11 ran ``swap_bytes=0`` on every round: the executor was built but never stepped and had no data plane. These
tests drive the PRODUCTION wiring (``construct_host(swap_mailbox=...)`` -> ``CascadeSwapDriver`` on
``FormhpHostRuntime.round_start``) on the tiny real-NVFP4 world of WP11b (real Marlin arenas, real ggml CPU tier, the
real AVX2 engine behind the door, three ranks on the exchange, peers in threads) and check that

* hot CPU experts are promoted to a 3080 (its coldest goes to the CPU) and a 3080 expert that out-heats the 5090's
  coldest is promoted to the 5090 -- the two ADJACENT hops, never CPU <-> 5090 directly;
* every round's output stays equal to the dense reference while experts move (the old slot stays valid until the
  flip, the flip is atomic per record), the three maps stay equal, and ``FORMHP-ROUND`` reports ``swap_bytes > 0``;
* the live heat dump is readable as the next boot's ``FLLIPER_FORMHP_HEAT_PRIOR``.
"""

from __future__ import annotations

import contextlib
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import threading

import numpy as np
import pytest
import torch

from flliper.srt import formhp_construct as fc
from flliper.srt.formhp_instruments import FormhpRoundCollector, parse_round_line
from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST, TIER_PEER1, TIER_PEER2, heat_from_ranking_json
from flliper.srt.layers.moe import formhp_cpu_nvfp4_avx2 as k
from flliper.srt.layers.moe import formhp_swap_cascade as sc
from flliper.srt.layers.moe.expert_heat_migration import plan_tiered_swaps
from flliper.srt.layers.moe.formhp_transport import ThreadRendezvous
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=120, suite="base-a-test-cpu")

pytestmark = pytest.mark.skipif(not k.cpu_has_avx2(), reason="needs avx2/fma/f16c for the CPU tier engine")

from test_formhp_construct_nvfp4_wp11b import (  # noqa: E402
    E,
    L,
    SyntheticNvfp4Source,
    _clone_marlin,
    _stream,
    dense_moe,
    make_boot,
    rel_err,
)

PEERS = (TIER_PEER1, TIER_PEER2)


class LineCollector(FormhpRoundCollector):
    def __init__(self, layers):
        super().__init__(layers)
        self.lines = []

    def finish_round(self):
        line = super().finish_round()
        self.lines.append(line)
        return line


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("cascade")
    boot = make_boot(tmp)
    src = SyntheticNvfp4Source()
    gpu = {t: fc.MarlinArenas(fc.build_marlin_arenas(src, boot.tables, t)) for t in (TIER_HOST, TIER_PEER1, TIER_PEER2)}
    cpu = fc.build_cpu_arenas(src, boot.tables)
    return boot, src, gpu, cpu


def _world(built, tmp_path, *, background, source=True, slots=4, corrupt_host_slot0=False, policy="gated", spare_rows=0, **kw):
    """``policy="gated"``: this file pins the formhp-swaps / cascadetune cascade (adjacent hops only); the decayed-LFU
    policy (default since formhp-swaplfu-1026) is driven by test_formhp_swap_lfu_1026.py through the same world.
    ``spare_rows``: unoccupied rows behind every card's residents, per layer (the one distributor lands an expert in a free row, never over another)."""
    boot, src, gpu, cpu = built
    gpu_priv = {t: fc.MarlinArenas({l: _clone_marlin(b) for l, b in a.blocks.items()}) for t, a in gpu.items()}
    cpu_priv = {l: [k.ExpertGGML(e.gu.clone(), e.down.clone(), e.sg, e.su, e.sd) for e in v] for l, v in cpu.items()}
    if corrupt_host_slot0:
        gpu_priv[TIER_HOST].blocks[0].w2[0].view(-1)[0] ^= 1
    if spare_rows:
        import dataclasses

        for a in gpu_priv.values():
            for l, b in list(a.blocks.items()):   # the payload fields AND the exact scales beside them
                t = {f.name: getattr(b, f.name) for f in dataclasses.fields(b) if isinstance(getattr(b, f.name), torch.Tensor)}
                a.blocks[l] = dataclasses.replace(b, **{k: torch.cat([v] + [torch.zeros_like(v[:1])] * spare_rows, 0) for k, v in t.items()})
    engine = fc.Avx2CpuEngine(cpu_priv, place=False)
    codec = sc.MarlinPayloadCodec.from_block(gpu_priv[TIER_HOST].blocks[0])
    mailbox = sc.SwapMailbox(torch.zeros(sc.SwapMailbox.bytes_needed(codec, slots), dtype=torch.uint8), codec, slots)
    settings = sc.CascadeSettings(period_rounds=1, decay=0.5, hysteresis=0.1, min_gain=1.0, max_swaps_per_layer=3,
                                  min_observations=1, slots_per_peer=slots, heat_dump=str(tmp_path / "heat.json"),
                                  heat_dump_every_s=0.0, background=background, policy=policy)
    if kw:
        import dataclasses

        settings = dataclasses.replace(settings, **kw)
    col = LineCollector(L)
    world = fc.construct_in_process(
        boot, host_experts=fc.ReferenceMarlinExperts(gpu_priv[TIER_HOST]),
        peer_experts={1: fc.ReferenceMarlinExperts(gpu_priv[TIER_PEER1]), 2: fc.ReferenceMarlinExperts(gpu_priv[TIER_PEER2])},
        cpu_engine=engine, door_rows=8, sub_chunk_rows=8, max_decode_rows=8, deadline_s=30.0, collector=col,
        swap_mailbox=mailbox, cascade=settings, swap_source=src if source else None,
    )
    if spare_rows:   # the driver counts a partner card's rows from its boot occupancy; the free ones are said to it, as a V100's reserve places are
        for t in PEERS:
            world.host.driver.add_spare_slots(t, [spare_rows] * L)
    return world, engine, col, gpu_priv, cpu_priv


@contextlib.contextmanager
def down(world, drv, engine):
    """The world goes down whatever a check says: a red test that left its two peer threads inside torch ended the whole process with rc 134."""
    try:
        yield
    finally:
        world.close()
        drv.close()
        engine.close()


def _hot_ids(tm, layer):
    """Two CPU experts and one peer expert of the BOOT placement, hammered every round."""
    cold = [e for e in range(E) if int(tm.tier_of[layer, e]) == TIER_CPU]
    peer = [e for e in range(E) if int(tm.tier_of[layer, e]) in PEERS]
    return [cold[0], cold[1], peer[0]]


def _run(world, src, col, rounds, hot, check=True):
    host = world.host.runtime
    for _ in range(rounds):
        rnd = host.round_no
        for layer in range(L):
            h, _ids, wt = _stream(src, rnd, layer, 6)
            ids = torch.tensor([hot[layer]] * 6)
            out = host.moe_forward(layer, h, ids, wt)
            if check:
                err = rel_err(out, dense_moe(src, layer, h, ids, wt))
                assert err < 0.04, (rnd, layer, err)


@pytest.fixture(autouse=True)
def _pair_cascade(monkeypatch):
    """This file is about the PAIR cascade (adjacent hops, every tier keeps its number of experts): the one distributor that plans since 18.11. lands an expert in a
    free row only, and every card of this world is full (its own data plane: test_formhp_swap_lfu_1026, the world with ``spare_rows``)."""
    monkeypatch.setenv("FLLIPER_FORMHP_CENTRAL_PLACE", "0")


@pytest.mark.parametrize("background", [False, True])
def test_cascade_promotes_cpu_to_peer_and_peer_to_host_with_exact_outputs(built, tmp_path, background):
    boot, src, gpu, cpu = built
    world, engine, col, _g, _c = _world(built, tmp_path, background=background)
    world.start_peers()
    parts = world.host
    drv = parts.driver
    with down(world, drv, engine):
        assert isinstance(drv, sc.CascadeSwapDriver)
        assert parts.executor.cfg.class_pairs == sc.ADJACENT_CLASS_PAIRS  # self-check passed
        tm0 = boot.tier_map()
        hot = {l: _hot_ids(tm0, l) for l in range(L)}
        for _ in range(40):
            _run(world, src, col, 1, hot)
            if drv.jobs_done >= 3 and drv.state == drv.IDLE:
                break
        _run(world, src, col, 2, hot)  # the last COMMIT is applied and acked by both peers
        assert drv.disabled is None, drv.disabled
        assert drv.jobs_done >= 2
        routes = parts.executor.stats.by_route
        # both hops of the cascade happened, and never CPU <-> host directly
        assert any(a == TIER_CPU and b in PEERS for a, b in routes), routes
        assert any(a in PEERS and b == TIER_HOST for a, b in routes), routes
        assert not any({a, b} == {TIER_CPU, TIER_HOST} for a, b in routes), routes
        m = world.tier_maps
        for r in ("peer1", "peer2"):
            assert torch.equal(m["host"].tier_of, m[r].tier_of) and torch.equal(m["host"].slot_of, m[r].slot_of)
            assert torch.equal(m["host"].cpu_row, m[r].cpu_row)
        for l in range(L):  # the hammered experts left the CPU: only the coldest stay there
            for e in hot[l][:2]:
                assert int(m["host"].tier_of[l, e]) != TIER_CPU, (l, e)
        sb = [parse_round_line(ln)["swap_bytes"] for ln in col.lines]
        assert sum(sb) > 0 and sum(sb) == parts.executor.stats.link_bytes
        # tier counts invariant (pairs only)
        for t in (TIER_HOST, TIER_PEER1, TIER_PEER2, TIER_CPU):
            assert int((m["host"].tier_of == t).sum()) == int((tm0.tier_of == t).sum())
    assert not world.errors, world.errors


def test_heat_dump_is_the_next_boots_prior(built, tmp_path):
    boot, src, gpu, cpu = built
    world, engine, col, _g, _c = _world(built, tmp_path, background=False)
    world.start_peers()
    tm0 = boot.tier_map()
    hot = {l: _hot_ids(tm0, l) for l in range(L)}
    _run(world, src, col, 3, hot, check=False)
    rec = world.host.recorder
    path = rec.dump()
    heat = heat_from_ranking_json(path)
    assert heat.shape == (L, E)
    for l in range(L):
        order = np.argsort(-heat[l], kind="stable")
        assert set(order[:3].tolist()) == set(hot[l]), (l, order[:5], hot[l])
    # a boot that takes this dump as its prior deals the hot experts onto the cards
    tables = fc.deal_placement(heat, boot.capacity, E, L, heat_source="live dump")
    for l in range(L):
        for e in hot[l]:
            assert int(tables.tier_of[l][e]) != TIER_CPU
    # formhp-heatcarry-1027: an earlier boot's counts never carry over -- the next recorder starts at zero (the prior only
    # breaks ties below one lookup)
    rec2 = sc.HeatRecorder(L, E, path="", prior_path=path)
    assert rec2.seeded == 0
    assert float(rec2.counts.sum()) == 0.0
    assert float(rec2.tie.max()) < 1.0
    world.close()
    world.host.driver.close()
    engine.close()


def test_failed_converter_selfcheck_keeps_cpu_moves_off_by_name(built, tmp_path):
    world, engine, col, _g, _c = _world(built, tmp_path, background=False, corrupt_host_slot0=True)
    assert world.host.executor.cfg.class_pairs == sc.HOST_PEER_ONLY_CLASS_PAIRS
    world.close()
    world.host.driver.close()
    engine.close()


def test_adjacent_class_pairs_restrict_the_planner():
    # classes 0 host, 1 peer, 2 cpu; expert 3 (cpu) is far hotter than the host's coldest (0)
    tier_of = [0, 0, 1, 3, 3]
    heat = {0: 1.0, 1: 50.0, 2: 10.0, 3: 100.0, 4: 0.0}
    every = plan_tiered_swaps(heat, tier_of, hysteresis=0.1, min_gain=1.0, max_swaps=1)
    assert (every[0].promote_from, every[0].demote_from) == (3, 0)  # unrestricted: CPU -> host in one hop
    adj = plan_tiered_swaps(heat, tier_of, hysteresis=0.1, min_gain=1.0, max_swaps=4,
                            class_pairs=sc.ADJACENT_CLASS_PAIRS)
    routes = {(s.promote_from, s.demote_from) for s in adj}
    assert (3, 1) in routes and all({a, b} != {3, 0} for a, b in routes)


def test_codec_round_trip_and_mailbox_header_check(built):
    boot, src, gpu, cpu = built
    blk = gpu[TIER_PEER1].blocks[1]
    codec = sc.MarlinPayloadCodec.from_block(blk)
    mb = sc.SwapMailbox(torch.zeros(sc.SwapMailbox.bytes_needed(codec, 2), dtype=torch.uint8), codec, 2)
    fields = sc.block_read(blk, 1)
    mb.put(1, sc.UP, 1, 7, 1, 5, fields, (0.25, float("nan")))
    got, exact = mb.get(1, sc.UP, 1, job=7, layer=1, expert=5)
    for f in sc.MARLIN_FIELDS:
        assert torch.equal(got[f].view(torch.uint8), fields[f].view(torch.uint8)), f
    assert exact[0] == 0.25 and np.isnan(exact[1])
    assert mb.find(1, sc.UP, job=7, layer=1, expert=5) == 1
    with pytest.raises(Exception, match="expected"):
        mb.get(1, sc.UP, 1, job=8, layer=1, expert=5)


def test_open_swap_mailbox_is_one_shared_mapping_across_ranks(built, tmp_path):
    boot, src, gpu, cpu = built
    codec = sc.MarlinPayloadCodec.from_block(gpu[TIER_HOST].blocks[0])
    rvs = ThreadRendezvous.make(3)
    out = [None] * 3

    def run(r):
        out[r] = sc.open_swap_mailbox(rvs[r], codec, 2, directory=str(tmp_path), use_cuda=False)

    th = [threading.Thread(target=run, args=(r,)) for r in range(3)]
    for t in th:
        t.start()
    for t in th:
        t.join(60)
    assert all(o is not None and o[0] is not None for o in out), out
    fields = sc.block_read(gpu[TIER_HOST].blocks[0], 0)
    out[0][0].put(0, sc.DOWN, 1, 3, 0, 2, fields, (1.0, 2.0))
    got, _ = out[2][0].get(0, sc.DOWN, 1, job=3, layer=0, expert=2)  # another rank's mapping sees the bytes
    assert torch.equal(got["w13"].view(torch.uint8), fields["w13"].view(torch.uint8))
    assert not os.listdir(tmp_path)  # unlinked after the mapping
