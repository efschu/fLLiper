"""formhp-p2p-1026 -- the cascade's host <-> peer moves card to card over barlink BAR1, CPU only.

formb49: barlink-BAR1 runs switch_direct on this rig (wire 20.45 GB/s measured), yet every host <-> 3080 expert went
through the pinned host mailbox, twice over the 5090's one uplink (0.26-2 GB/s per job). ``SwapBar1Lanes``: the host
writes its experts straight into the peer's BAR1 DOWN slots and reads the peer's UP slots straight into its own slots;
the mailbox stays for every move with the CPU tier in it. Here the peers' regions are tensors of this process
(``SwapBar1Lanes.in_process``) on the real-NVFP4 world of WP11b: outputs exact every round, maps equal, the lanes used.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

import logging

import numpy as np
import pytest
import torch

from flliper.srt import formhp_construct as fc
from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST, TIER_PEER1, TIER_PEER2
from flliper.srt.layers.moe import formhp_cpu_nvfp4_avx2 as k
from flliper.srt.layers.moe import formhp_swap_cascade as sc
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=120, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def _strict_tier_order(monkeypatch):
    """formhp-coldstart-1029: host <-> 3080 exchanges are decided by the cost model by default (FLLIPER_FORMHP_PLACE_COST_ON); this file pins the strict
    5090 > 3080 > CPU order of the heat-ranked rule, i.e. the switch's OFF form (the A/B notaus)."""
    monkeypatch.setenv("FLLIPER_FORMHP_PLACE_COST_ON", "0")

from test_formhp_construct_nvfp4_wp11b import (  # noqa: E402
    SyntheticNvfp4Source,
    _clone_marlin,
    make_boot,
)

PEERS = (TIER_PEER1, TIER_PEER2)
pytest_avx2 = pytest.mark.skipif(not k.cpu_has_avx2(), reason="needs avx2/fma/f16c for the CPU tier engine")


@pytest.fixture(autouse=True)
def _pair_cascade(monkeypatch):
    """Every card of this world is full and every exchange has a partner: the PAIR cascade. The one distributor that plans since 18.11. lands an expert in a free row only
    (its own data plane: test_formhp_swap_lfu_1026, the world with ``spare_rows``); both go through the same movers."""
    monkeypatch.setenv("FLLIPER_FORMHP_CENTRAL_PLACE", "0")


@pytest.fixture(scope="module")
def nv(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("swapp2p")
    boot = make_boot(tmp)
    src = SyntheticNvfp4Source()
    gpu = {t: fc.MarlinArenas(fc.build_marlin_arenas(src, boot.tables, t)) for t in (TIER_HOST, TIER_PEER1, TIER_PEER2)}
    cpu = fc.build_cpu_arenas(src, boot.tables)
    return boot, src, gpu, cpu


def test_lane_round_trip_is_byte_exact(nv):
    """host slots -> peer DOWN slots (put) -> peer slots (land); peer slots -> own UP slots -> host slots (read)."""
    _boot, _src, gpu, _cpu = nv
    blk = gpu[TIER_HOST].blocks[0]
    codec = sc.MarlinPayloadCodec.from_block(blk)
    lanes = sc.SwapBar1Lanes.in_process(codec, 4)
    lanes.put_block_run(1, 0, 9, 0, [10, 11, 12], blk, [3, 0, 2])
    idx = lanes.index(1, sc.DOWN, 9)
    assert idx == {(0, 10): 0, (0, 11): 1, (0, 12): 2}
    x, y = _clone_marlin(gpu[TIER_HOST].blocks[1]), _clone_marlin(gpu[TIER_HOST].blocks[1])
    sc.scatter_rows_to_block(codec, x, [1, 0, 3], lanes.rows(1, sc.DOWN, 0, 3))
    for a_src, a_dst in zip([3, 0, 2], [1, 0, 3]):
        sc.block_write(y, a_dst, sc.block_read(blk, a_src), sc.block_exact(blk, a_src))
    for f in sc.MARLIN_FIELDS + ("gs13_f32", "gs2_f32"):
        tx, ty = getattr(x, f, None), getattr(y, f, None)
        if tx is not None:
            assert torch.equal(tx.reshape(-1).view(torch.uint8), ty.reshape(-1).view(torch.uint8)), f
    # UP: the peer packs its own slots, the host reads them over the lane into its slots
    lanes.put_own_run(0, 2, 5, 0, [7, 8], blk, [1, 3])
    z, w = _clone_marlin(gpu[TIER_HOST].blocks[1]), _clone_marlin(gpu[TIER_HOST].blocks[1])
    nb = lanes.land_run(0, [2, 3], 5, 0, [7, 8], z, [0, 2])
    assert nb > 0 and lanes.xfer["up"] == 2
    for a_src, a_dst in zip([1, 3], [0, 2]):
        sc.block_write(w, a_dst, sc.block_read(blk, a_src), sc.block_exact(blk, a_src))
    for f in sc.MARLIN_FIELDS + ("gs13_f32", "gs2_f32"):
        tz, tw = getattr(z, f, None), getattr(w, f, None)
        if tz is not None:
            assert torch.equal(tz.reshape(-1).view(torch.uint8), tw.reshape(-1).view(torch.uint8)), f
    with pytest.raises(sc.FormhpControlError, match="did not land"):
        lanes.land_run(0, [2], 6, 0, [7], z, [0])  # wrong job in the header


@pytest_avx2
@pytest.mark.parametrize("push", [False, True])
def test_host_peer_moves_go_card_to_card_with_exact_outputs(nv, tmp_path, caplog, push, monkeypatch):
    """``push`` (formhp-push-1026, H1c): the 3080s write their outgoing experts into the 5090's UP landing zone at the
    PREPARE (one write per range, one fence, one sync); the 5090's COMMIT copies locally, reads nothing over BAR1.
    formhp-p2pcheck-1028: the sampled DOWN read-back is a BAR1 read by design -- off here, pinned in test_formhp_p2pcheck_1028."""
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_P2P_CHECK", "0")
    import test_formhp_swap_cascade_1026 as base

    boot, src, gpu, cpu = nv
    world, engine, col, _g, _c = base._world(nv, tmp_path, background=True, policy="decayed_lfu", tune_every_s=0.0)
    drv = world.host.driver
    mb = drv.mailbox
    mb.bar = sc.SwapBar1Lanes.in_process(mb.codec, 8)  # the peers share this process's mailbox object
    if push:
        mb.bar.in_process_up()
        gets = {"n": 0}
        get0 = mb.bar._get
        mb.bar._get = lambda *a: (gets.__setitem__("n", gets["n"] + 1), get0(*a))[1]
    world.start_peers()
    tm0 = boot.tier_map()
    L = boot.num_layers
    hot = {}
    for l in range(L):
        cold = [e for e in range(boot.num_experts) if int(tm0.tier_of[l, e]) == TIER_CPU]
        peer = [e for e in range(boot.num_experts) if int(tm0.tier_of[l, e]) in PEERS]
        hot[l] = [peer[0], peer[1], cold[0]]  # 3080 experts hammered: 3080 -> 5090, the 5090's coldest down
    caplog.set_level(logging.INFO, logger=sc.logger.name)
    for _ in range(120):
        base._run(world, src, col, 1, hot)  # every round's output against the dense reference
        tmh = world.tier_maps["host"]
        if drv.state == drv.IDLE and all(int(tmh.tier_of[l, hot[l][0]]) == TIER_HOST for l in range(L)):
            break
    base._run(world, src, col, 2, hot)
    assert drv.disabled is None, drv.disabled
    m = world.tier_maps
    for r in ("peer1", "peer2"):
        assert torch.equal(m["host"].tier_of, m[r].tier_of) and torch.equal(m["host"].slot_of, m[r].slot_of)
        assert torch.equal(m["host"].cpu_row, m[r].cpu_row)
    for t in (TIER_HOST, TIER_PEER1, TIER_PEER2, TIER_CPU):
        assert int((m["host"].tier_of == t).sum()) == int((tm0.tier_of == t).sum())
    for l in range(L):
        assert int(m["host"].tier_of[l, hot[l][0]]) == TIER_HOST, l
    links = [r.getMessage() for r in caplog.records if r.getMessage().startswith("FORMHP-SWAP-LINKS")]
    assert links and all("p2p=in_process" in x for x in links), links
    assert sum(int(x.split("bar1_down=")[1].split()[0]) for x in links) > 0, links
    assert sum(int(x.split("bar1_up=")[1].split()[0]) for x in links) > 0, links
    assert mb.bar.xfer["down"] > 0 and mb.bar.xfer["up"] > 0
    if push:  # every UP expert was written into the 5090's zone by its 3080 and landed locally; no read over the link
        assert gets["n"] == 0 and mb.bar.xfer.get("up_local", 0) > 0
        prep = [r.getMessage() for r in caplog.records if " prepare " in r.getMessage()]
        assert any("push_up=" in p and " bar1=0 " not in p for p in prep), prep
    # formhp-p2p2-1026: where every ms went, per step, with calls / bytes / ms / GB/s / thread
    steps = [r.getMessage() for r in caplog.records if r.getMessage().startswith("FORMHP-SWAP-STEPS")]
    assert steps and len(steps) == len(links), (len(steps), len(links))
    joined = " ".join(steps)
    for tok in ("down_bar1_seat", "commit_land_bar1=", "commit_flip_send=", "GBps@", "stage_down_ms="):
        assert tok in joined, (tok, steps)
    prep = [p for p in (r.getMessage() for r in caplog.records) if " prepare " in p and p.startswith("FORMHP-SWAP-PEER")]
    assert prep and all("steps mailbox=" in p and "thread=" in p for p in prep), prep
    peer = [r.getMessage() for r in caplog.records if r.getMessage().startswith("FORMHP-SWAP-PEER")]
    assert any("bar1=" in p and " bar1=0 " not in p for p in peer), peer
    world.close()
    drv.close()
    assert not world.errors, world.errors
    engine.close()


def test_bar1_runs_are_one_write_per_chunk_and_reads_one_per_range(nv, monkeypatch):
    """formhp-p2p2-1026: formb55 wrote one put per expert and field (+ exact, header, 2 fences) and read the same way:
    1.9-2.2 GB/s on a 20.45 GB/s link. Now one write per staging chunk, one read per range of consecutive slots.
    formhp-p2pcheck-1028: the sampled read-back off here (its reads are pinned in test_formhp_p2pcheck_1028)."""
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_P2P_CHECK", "0")
    _boot, _src, gpu, _cpu = nv
    blk = gpu[TIER_HOST].blocks[0]
    codec = sc.MarlinPayloadCodec.from_block(blk)
    lanes = sc.SwapBar1Lanes.in_process(codec, 8)
    lanes.addr = None  # formhp-putruns-1029: the Python put's write count (the native job's: test_formhp_putruns_1029)
    calls = {"put": 0, "get": 0}
    put0, get0 = lanes._put, lanes._get
    lanes._put = lambda *a: (calls.__setitem__("put", calls["put"] + 1), put0(*a))[1]
    lanes._get = lambda *a: (calls.__setitem__("get", calls["get"] + 1), get0(*a))[1]
    items = [(0, 0, 10, 3), (1, 0, 11, 0), (2, 1, 12, 2), (3, 1, 13, 1)]
    blocks = {0: blk, 1: gpu[TIER_HOST].blocks[1]}
    lanes.put_runs(1, 4, items, blocks)
    assert calls["put"] == 1  # one chunk on a CPU "card" (no VRAM limit)
    assert lanes.index(1, sc.DOWN, 4) == {(0, 10): 0, (0, 11): 1, (1, 12): 2, (1, 13): 3}
    lanes.put_own_run(0, 0, 5, 0, [7, 8, 9], blk, [1, 3, 0])
    z = _clone_marlin(gpu[TIER_HOST].blocks[1])
    lanes.land_run(0, [0, 1, 2], 5, 0, [7, 8, 9], z, [0, 2, 3])
    assert calls["get"] == 1
    lanes.land_run(0, [2, 0], 5, 0, [9, 7], z, [3, 0])  # two ranges
    assert calls["get"] == 3
    assert sc.staging_room_bytes(torch.device("cpu")) is None
