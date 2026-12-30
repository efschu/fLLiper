"""formhp-swapbw-1026 -- the expert swap copy at link bandwidth, CPU only.

Boot formb21 (26.10.): ``FORMHP-SWAP`` jobs of 56-140 moves at gbps 1.2-2.3 (busy 3.5-8.6), commit_ms 20-28 on the round
boundary, 3-6 round boundaries per job (job_s ~4 s with 1.3 s prefill rounds) and job 47 stuck 69.9 s without rounds.
These tests pin the replacement:

* runs of experts per DMA: ``SwapMailbox.put_block_run`` / ``put_fields_run`` / ``run_to_device`` +
  ``scatter_rows_to_block`` are byte-identical to the per-expert ``put`` / ``block_write`` (float8 scale fields included:
  the gathers run on raw bytes), the header index replaces the linear scan;
* ``_assign_runs`` numbers the mailbox slots so that every (seat, layer) group of 5090 items is ONE run, CPU-sourced
  items after, both halves of a pair on the same slot;
* the PREPARE goes out at the plan (beside the down staging);
* the idle push: with no running batch the scheduler-loop hook drives the state machine and plans jobs bounded only by the
  mailbox, outputs exact and the three maps equal afterwards; a running batch or a recent round makes it a no-op;
* the FORMHP-SWAP-LINKS instrument (bytes / GB/s per link route, distinct experts, backlog, round_ms busy/idle).
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

import logging
import time

import numpy as np
import pytest
import torch

from flliper.srt import formhp_construct as fc
from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST, TIER_PEER1, TIER_PEER2
from flliper.srt.layers.moe import formhp_cpu_nvfp4_avx2 as k
from flliper.srt.layers.moe import formhp_swap_cascade as sc
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=180, suite="base-a-test-cpu")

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
    tmp = tmp_path_factory.mktemp("swapbw")
    boot = make_boot(tmp)
    src = SyntheticNvfp4Source()
    gpu = {t: fc.MarlinArenas(fc.build_marlin_arenas(src, boot.tables, t)) for t in (TIER_HOST, TIER_PEER1, TIER_PEER2)}
    cpu = fc.build_cpu_arenas(src, boot.tables)
    return boot, src, gpu, cpu


def _mailbox(codec, slots):
    return sc.SwapMailbox(torch.zeros(sc.SwapMailbox.bytes_needed(codec, slots), dtype=torch.uint8), codec, slots)


def _payload(mb, seat, d, k0, n):
    return mb.rows(seat, d, k0, n)[:, sc._HDR_BYTES:sc._HDR_BYTES + mb.codec.nbytes].clone()


# ---------------------------------------------------------------------------------------------------------------
# runs == per-expert copies, byte for byte
# ---------------------------------------------------------------------------------------------------------------
def test_block_run_equals_per_expert_put(nv):
    _boot, _src, gpu, _cpu = nv
    blk = gpu[TIER_HOST].blocks[0]
    assert any(getattr(blk, f).dtype == torch.float8_e4m3fn for f in sc.MARLIN_FIELDS)  # the case index_copy_ lacks
    codec = sc.MarlinPayloadCodec.from_block(blk)
    a, b = _mailbox(codec, 4), _mailbox(codec, 4)
    addrs, experts = [2, 0, 1], [7, 5, 6]
    a.put_block_run(1, sc.DOWN, 1, 9, 0, experts, blk, addrs)
    for j, (ad, e) in enumerate(zip(addrs, experts)):
        b.put(1, sc.DOWN, 1 + j, 9, 0, e, sc.block_view(blk, ad), sc.block_exact(blk, ad))
    assert torch.equal(_payload(a, 1, sc.DOWN, 1, 3), _payload(b, 1, sc.DOWN, 1, 3))
    assert np.array_equal(a.headers(1, sc.DOWN), b.headers(1, sc.DOWN))
    assert a.index(1, sc.DOWN, 9) == {(0, 7): 1, (0, 5): 2, (0, 6): 3}
    assert a.find(1, sc.DOWN, job=9, layer=0, expert=6) == 3
    a.check_run(1, sc.DOWN, 1, 9, [0, 0, 0], experts)
    with pytest.raises(sc.FormhpControlError, match="expected"):
        a.check_run(1, sc.DOWN, 1, 9, [0, 0, 0], [7, 5, 99])


@pytest.fixture(autouse=True)
def _no_lfu_noise_margin(monkeypatch):
    # formhp-lfunoise-1028: these tests pin the LFU algorithm on toy rates (heat 1-60 lookups, arrival within N rounds); the
    # noise margin (z sigma of the decayed count) is pinned on lookup-scale heat in test_formhp_lfunoise_1028
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_LFU_NOISE_Z", "0")


def test_fields_run_equals_per_expert_put(nv):
    _boot, _src, gpu, _cpu = nv
    blk = gpu[TIER_PEER1].blocks[1]
    codec = sc.MarlinPayloadCodec.from_block(blk)
    a, b = _mailbox(codec, 3), _mailbox(codec, 3)
    fields = {f: getattr(blk, f)[0:2].clone() for f in sc.MARLIN_FIELDS}
    exact = torch.tensor([list(sc.block_exact(blk, 0)), list(sc.block_exact(blk, 1))], dtype=torch.float32)
    a.put_fields_run(0, sc.UP, 0, 4, [1, 1], [3, 8], fields, exact)
    for j in range(2):
        b.put(0, sc.UP, j, 4, 1, (3, 8)[j], sc.block_view(blk, j), sc.block_exact(blk, j))
    assert torch.equal(_payload(a, 0, sc.UP, 0, 2), _payload(b, 0, sc.UP, 0, 2))


def test_scatter_equals_block_write(nv):
    _boot, _src, gpu, _cpu = nv
    src_blk = gpu[TIER_HOST].blocks[0]
    codec = sc.MarlinPayloadCodec.from_block(src_blk)
    mb = _mailbox(codec, 4)
    mb.put_block_run(0, sc.DOWN, 0, 1, 0, [10, 11, 12], src_blk, [3, 1, 0])
    x, y = _clone_marlin(gpu[TIER_HOST].blocks[1]), _clone_marlin(gpu[TIER_HOST].blocks[1])
    rows, nbytes = mb.run_to_device(0, sc.DOWN, 0, 3, "cpu")
    assert nbytes == 0  # a CPU device takes the mailbox view
    sc.scatter_rows_to_block(codec, x, [2, 0, 3], rows)
    for k_, slot in enumerate([2, 0, 3]):
        f, ex = mb.get(0, sc.DOWN, k_, job=1, layer=0, expert=10 + k_)
        sc.block_write(y, slot, f, ex)
    for f in sc.MARLIN_FIELDS + ("gs13_f32", "gs2_f32"):
        tx, ty = getattr(x, f, None), getattr(y, f, None)
        if tx is None:
            continue
        assert torch.equal(tx.reshape(-1).view(torch.uint8), ty.reshape(-1).view(torch.uint8)), f


def test_runs_helpers():
    assert sc.consecutive_runs([0, 1, 2, 5, 6, 9]) == [(0, 3), (3, 5), (5, 6)]
    assert sc._layer_runs([0, 1, 2, 3], [4, 4, 7, 7]) == [(0, 2), (2, 4)]
    assert sc.consecutive_runs([]) == [] and sc._layer_runs([], []) == []


def test_assign_runs_groups_seat_layer_host_first():
    job = sc._Job(1, [], {}, 0, 0)
    # (seat, k, layer, expert, src tier, addr) / (seat, k, layer, expert, peer tier, slot, dst tier, addr)
    spec = [(0, 3, TIER_CPU), (0, 1, TIER_HOST), (1, 2, TIER_HOST), (0, 3, TIER_HOST), (0, 1, TIER_HOST),
            (1, 0, TIER_CPU), (0, 0, TIER_CPU), (1, 2, TIER_HOST)]
    for i, (s, l, other) in enumerate(spec):
        peer = PEERS[s]
        job.down.append((s, -1, l, 100 + i, other, i))
        job.up.append((s, -1, l, 200 + i, peer, i, other, i))
    sc._assign_runs(job)
    for s in (0, 1):
        d = [it for it in job.down if it[0] == s]
        assert [it[1] for it in d] == list(range(len(d)))  # slots 0..n-1, in order
        kinds = [it[4] != TIER_HOST for it in d]
        assert kinds == sorted(kinds)  # 5090-sourced first
        hl = [it[2] for it in d if it[4] == TIER_HOST]
        assert hl == sorted(hl)  # grouped by layer -> one run per (seat, layer)
    for dn, up in zip(job.down, job.up):
        assert (dn[0], dn[1], dn[2]) == (up[0], up[1], up[2]) and dn[3] - 100 == up[3] - 200  # two halves of a pair
    h0 = [it for it in job.down if it[0] == 0 and it[4] == TIER_HOST]
    assert sc._layer_runs([it[1] for it in h0], [it[2] for it in h0]) == [(0, 2), (2, 3)]


# ---------------------------------------------------------------------------------------------------------------
# the idle push on the production wiring (decayed LFU, real-NVFP4 world)
# ---------------------------------------------------------------------------------------------------------------
def _lfu_world(nv, tmp_path, **kw):
    import test_formhp_swap_cascade_1026 as base

    return base._world(nv, tmp_path, background=True, policy="decayed_lfu", seed_gap_host_cpu=1.0, seed_gap_peer_cpu=1.0,
                       seed_gap_host_peer=3.0, tune_every_s=0.0, **kw)


@pytest_avx2
@pytest.mark.parametrize("staged", [False, True, "direct"])
def test_idle_push_and_early_prepare_end_to_end(nv, tmp_path, caplog, monkeypatch, staged):
    import test_formhp_swap_cascade_1026 as base

    if staged:  # the device staging code (chunks of one, staged landings on host + peers) with CPU tensors as the cards
        monkeypatch.setattr(sc, "_FORCE_STAGING", True)
        monkeypatch.setattr(sc, "_device_chunk", lambda dev, n, per: 1)
    if staged == "direct":  # formhp-chain-1026: card <-> pinned rows without staging (a card at its corridor floor)
        monkeypatch.setattr(sc, "_FORCE_DIRECT", True)

    boot, src, _gpu, _cpu = nv
    world, engine, col, _g, _c = _lfu_world(nv, tmp_path)
    world.start_peers()
    drv = world.host.driver
    L = boot.num_layers
    tm0 = boot.tier_map()
    hot = {}
    for l in range(L):
        cold = [e for e in range(boot.num_experts) if int(tm0.tier_of[l, e]) == TIER_CPU]
        peer = [e for e in range(boot.num_experts) if int(tm0.tier_of[l, e]) in PEERS]
        hot[l] = [cold[0], peer[0], peer[1]]
    caplog.set_level(logging.INFO, logger=sc.logger.name)
    sent = []
    orig = drv._send_prepare

    def spy():
        sent.append(drv.job.stage_down_ms)  # 0.0 = sent at the plan, before the down staging ran
        orig()

    drv._send_prepare = spy
    drv.hold = True  # the heat builds up over rounds, but no job starts at a round boundary (the KV-elastic hold)
    base._run(world, src, col, 2, hot)
    drv.hold = False
    # a running batch / a recent round: no-op
    j0 = drv.jobs_done
    assert drv.idle_tick(running=True) is False
    drv._last_round_t = time.monotonic()
    drv.idle_tick(running=False)
    assert drv.idle_ticks == 0
    # no round for two window times: the loop drives the cascade to the end
    drv._last_round_t = time.monotonic() - 1e3
    deadline = time.monotonic() + 120.0
    while time.monotonic() < deadline:
        busy = drv.idle_tick(running=False)
        if not busy and drv.state == drv.IDLE and drv.jobs_done > j0:
            break
        time.sleep(0.005)
    assert drv.disabled is None, drv.disabled
    assert drv.idle_ticks > 0 and drv.jobs_done > j0
    assert drv.state == drv.IDLE and drv.backlog == 0
    links = [r.getMessage() for r in caplog.records if "FORMHP-SWAP-LINKS" in r.getMessage()]
    assert any("unbounded=1" in m for m in links), links
    for tok in ("host_peer1=", "host_peer2=", "host_cpu=", "peer_cpu=", "distinct=", "backlog=", "round_ms",
                "mailbox_direct=", "land_direct=", "free_above_floor_mib=", "commit_land_ms=", "commit_cpu_ms="):
        assert tok in links[-1], (tok, links[-1])
    if staged == "direct":  # both directions went card <-> pinned rows without staging
        assert sum(int(m.split("mailbox_direct=")[1].split()[0]) for m in links) > 0, links
        assert sum(int(m.split("land_direct=")[1].split()[0]) for m in links) > 0, links
        assert sum(int(m.split("mailbox_chunks=")[1].split()[0]) for m in links) == 0, links
    # the PREPARE of a peer job went out at the PLAN (state staging_down set right after, the down staging not done yet
    # or just done) -- never only after a separate boundary
    assert sent and any(sd == 0.0 for sd in sent), sent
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


def test_scheduler_idle_tick_hook():
    calls = []

    class D:
        def idle_tick(self, running=False):
            calls.append(running)
            return not running

    class Sleeper:
        n = 0

        def reset(self):
            Sleeper.n += 1

    class RB:
        def __init__(self, empty):
            self.empty = empty

        def is_empty(self):
            return self.empty

    class Sched:
        idle_sleeper = Sleeper()

    try:
        sc.install_driver(D())
        s = Sched()
        s.running_batch = RB(True)
        assert sc.scheduler_idle_tick(s) is True and Sleeper.n == 1  # idle: work pending keeps the poll at zero
        s.running_batch = RB(False)
        assert sc.scheduler_idle_tick(s) is False and Sleeper.n == 1
        assert calls == [False, True]
    finally:
        sc.install_driver(None)
    assert sc.scheduler_idle_tick(Sched()) is False  # nothing installed: no-op


@pytest_avx2
def test_unbounded_plan_ignores_the_per_round_count(nv, tmp_path):
    """formhp-chain-1026: the decode-time bound of a job is Basalt's per-round count (adapt_swaps into the 5090,
    peer_adapt_swaps into each 3080), no longer the measured staging time; the idle push lifts it (mailbox only)."""
    import dataclasses

    import test_formhp_swap_cascade_1026 as base

    boot, src, _gpu, _cpu = nv
    world, engine, col, _g, _c = _lfu_world(nv, tmp_path, slots=8)
    ex = world.host.executor
    tm0 = boot.tier_map()
    L = boot.num_layers
    hot = {}
    for l in range(L):
        cold = [e for e in range(boot.num_experts) if int(tm0.tier_of[l, e]) == TIER_CPU]
        hot[l] = [cold[0], cold[1], cold[2]]
    for l in range(L):
        for _ in range(50):
            ex.observe_counts(l, {e: 6.0 for e in hot[l]})
    ex.settings = dataclasses.replace(ex.settings, adapt_swaps=1, peer_adapt_swaps=1)
    chosen_b, planned, _l, deferred_b = ex.plan_programs()
    dirs = sc.move_directions(sc.net_moves(ex.tables, chosen_b))
    assert planned and deferred_b > 0
    assert dirs["cpu>host"] + dirs["peer1>host"] + dirs["peer2>host"] <= 1
    assert dirs["cpu>peer1"] <= 1 and dirs["cpu>peer2"] <= 1
    ex.unbounded_job = True
    try:
        chosen_u, _p, _l, deferred_u = ex.plan_programs()
    finally:
        ex.unbounded_job = False
    assert len(chosen_u) > len(chosen_b) and deferred_u < deferred_b
    world.close()
    engine.close()


# ---------------------------------------------------------------------------------------------------------------
# the device staging code in chunks (the card's free VRAM above the corridor floor bounds a staging step), run with
# CPU tensors standing in for the card
# ---------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("chunk", [1, 2])
def test_staged_runs_in_chunks_equal_per_expert(nv, monkeypatch, chunk):
    _boot, _src, gpu, _cpu = nv
    monkeypatch.setattr(sc, "_FORCE_STAGING", True)
    monkeypatch.setattr(sc, "_device_chunk", lambda dev, n, per: min(n, chunk))
    blk = gpu[TIER_HOST].blocks[0]
    codec = sc.MarlinPayloadCodec.from_block(blk)
    a, b = _mailbox(codec, 4), _mailbox(codec, 4)
    addrs, experts = [3, 0, 2], [1, 2, 3]
    moved = a.put_block_run(0, sc.DOWN, 0, 5, 0, experts, blk, addrs)
    assert moved == 3 * a.stride
    for j, (ad, e) in enumerate(zip(addrs, experts)):
        b.put(0, sc.DOWN, j, 5, 0, e, sc.block_view(blk, ad), sc.block_exact(blk, ad))
    assert torch.equal(_payload(a, 0, sc.DOWN, 0, 3), _payload(b, 0, sc.DOWN, 0, 3))
    fields = {f: getattr(blk, f)[0:3].clone() for f in sc.MARLIN_FIELDS}
    exact = sc._block_exact_rows(blk, torch.arange(3))
    a.put_fields_run(1, sc.UP, 1, 6, [0, 0, 0], [7, 8, 9], fields, exact)
    for j in range(3):
        b.put(1, sc.UP, 1 + j, 6, 0, 7 + j, sc.block_view(blk, j), sc.block_exact(blk, j))
    assert torch.equal(_payload(a, 1, sc.UP, 1, 3), _payload(b, 1, sc.UP, 1, 3))
    rows, nb = a.run_to_device(0, sc.DOWN, 0, 3, "cpu")
    assert nb == 3 * a.stride and rows.data_ptr() != a.rows(0, sc.DOWN, 0, 3).data_ptr()  # a staged copy, not the view


# ---------------------------------------------------------------------------------------------------------------
# formhp-chain-1026: card <-> pinned rows without device staging == the staged runs, byte for byte
# ---------------------------------------------------------------------------------------------------------------
def test_direct_copies_equal_the_staged_runs(nv, monkeypatch):
    _boot, _src, gpu, _cpu = nv
    blk = gpu[TIER_HOST].blocks[0]
    codec = sc.MarlinPayloadCodec.from_block(blk)
    a, b = _mailbox(codec, 4), _mailbox(codec, 4)
    a.tensor.fill_(0xA5)  # stale bytes everywhere: the direct path must leave the same slot bytes as the staged one
    b.tensor.fill_(0x5A)
    addrs, experts = [3, 0, 2], [1, 2, 3]
    monkeypatch.setattr(sc, "_FORCE_STAGING", True)
    monkeypatch.setattr(sc, "_FORCE_DIRECT", True)
    moved = a.put_block_run(0, sc.DOWN, 0, 5, 0, experts, blk, addrs)
    assert moved > 0 and a.xfer["direct"] == 3
    monkeypatch.setattr(sc, "_FORCE_DIRECT", False)
    b.put_block_run(0, sc.DOWN, 0, 5, 0, experts, blk, addrs)
    assert torch.equal(a.rows(0, sc.DOWN, 0, 3)[:, sc._HDR_BYTES:], b.rows(0, sc.DOWN, 0, 3)[:, sc._HDR_BYTES:])
    for j, e in enumerate(experts):
        assert a.find(0, sc.DOWN, job=5, layer=0, expert=e) == j
    fields = {f: getattr(blk, f)[0:3].clone() for f in sc.MARLIN_FIELDS}
    exact = sc._block_exact_rows(blk, torch.arange(3))
    monkeypatch.setattr(sc, "_FORCE_DIRECT", True)
    a.put_fields_run(1, sc.UP, 1, 6, [0, 0, 0], [7, 8, 9], fields, exact)
    monkeypatch.setattr(sc, "_FORCE_DIRECT", False)
    b.put_fields_run(1, sc.UP, 1, 6, [0, 0, 0], [7, 8, 9], fields, exact)
    assert torch.equal(a.rows(1, sc.UP, 1, 3)[:, sc._HDR_BYTES:], b.rows(1, sc.UP, 1, 3)[:, sc._HDR_BYTES:])
    # landing: pinned rows -> slots in place == the scatter of the staged path (fields + exact-scale sidecars)
    x, y = _clone_marlin(gpu[TIER_HOST].blocks[1]), _clone_marlin(gpu[TIER_HOST].blocks[1])
    rows = a.rows(0, sc.DOWN, 0, 3)
    nb = sc.land_rows_direct(codec, x, [2, 0, 3], rows)
    assert nb > 0
    sc.scatter_rows_to_block(codec, y, [2, 0, 3], rows)
    for f in sc.MARLIN_FIELDS + ("gs13_f32", "gs2_f32"):
        tx, ty = getattr(x, f, None), getattr(y, f, None)
        if tx is None:
            continue
        assert torch.equal(tx.reshape(-1).view(torch.uint8), ty.reshape(-1).view(torch.uint8)), f
