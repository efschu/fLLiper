# SPDX-License-Identifier: Apache-2.0
"""formhp-swapfix-1027: the swap job beside a decode lands in ONE flip, and the flip costs the decode round nothing extra.

formb105 (e763a3426) job 4: 6903 MB in 10.49 s (0.658 GB/s), 3.24 s of work and 144 COMMIT parts at lane_items=5 -- one part
per decode round, ~7 s of the job waiting for round boundaries. formhp-cpuswap-1026 (commit = flip, merged from
wip/formhp-orphans-1027) writes every incoming expert into a SPARE home during the staging; the COMMIT is one table flip.
These tests pin what this branch adds on top of it:

(1) the spare counts per layer are ONE numpy pass (``CascadeSwapDriver._spare_counts``), equal to ``len(_spares(l, tier))``
    for every layer and tier; ``_flip_ready`` and the ring check of every IDLE plan no longer build a Python list of the
    homes of every layer (measured on the CPU, 48 layers x 512 experts: ~1.7-2.0 ms each, ``_flip_ready`` twice per plan --
    ~4-6 ms of the scheduler thread at every idle round boundary, inside the decode round's pre-replay stretch);
(2) the flip's COMMIT on the captured decode path fences on an EVENT (formhp-hostrunde2-1027's pattern of ``_commit_part``):
    no stream sync, the digest from the map's host copy; the next ``_advance`` fences first; every other path keeps the sync;
(3) end to end beside a decode (round boundaries only, no idle push): every job commits in ONE part (``commit=flip``) within
    a few rounds, outputs exact, the three maps equal.

CPU only, one file, plain pytest (never -n).
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

import logging
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST, TIER_PEER1, TIER_PEER2
from flliper.srt.layers.moe import formhp_cpu_nvfp4_avx2 as k
from flliper.srt.layers.moe import formhp_swap_cascade as sc
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=90, suite="base-a-test-cpu")

PEERS = (TIER_PEER1, TIER_PEER2)
pytest_avx2 = pytest.mark.skipif(not k.cpu_has_avx2(), reason="needs avx2/fma/f16c for the CPU tier engine")


@pytest.fixture(autouse=True)
def _pair_cascade(monkeypatch):
    """Every card of this world is full and every exchange has a partner: the PAIR cascade. The one distributor that plans since 18.11. lands an expert in a free row only
    (its own data plane: test_formhp_swap_lfu_1026, the world with ``spare_rows``); both go through the same movers."""
    monkeypatch.setenv("FLLIPER_FORMHP_CENTRAL_PLACE", "0")


# ---------------------------------------------------------------------------------------------------------------------
# (1) the spare counts
# ---------------------------------------------------------------------------------------------------------------------
def _tables(L=6, E=40, seed=0, nh=12, n1=8, n2=8):
    rng = np.random.default_rng(seed)
    tier_of = np.zeros((L, E), np.uint8)
    slot_of = np.full((L, E), -1, np.int16)
    cpu_row = np.full((L, E), -1, np.int32)
    for l in range(L):
        p = rng.permutation(E)
        h, a, b, c = p[:nh], p[nh:nh + n1], p[nh + n1:nh + n1 + n2], p[nh + n1 + n2:]
        tier_of[l, h], tier_of[l, a], tier_of[l, b], tier_of[l, c] = TIER_HOST, TIER_PEER1, TIER_PEER2, TIER_CPU
        # homes scattered over a range larger than the occupancy: holes = spares, some beyond the mapped bound
        slot_of[l, h] = rng.choice(nh + 4, nh, replace=False)
        slot_of[l, a] = rng.choice(n1 + 2, n1, replace=False)
        slot_of[l, b] = rng.choice(n2 + 3, n2, replace=False)
        cpu_row[l, c] = rng.choice(len(c) + 5, len(c), replace=False)
    return SimpleNamespace(tier_of=tier_of, slot_of=slot_of, cpu_row=cpu_row)


def _driver(t, *, host_rows, peer_caps, cpu_rows, bound=None, ring=2):
    d = object.__new__(sc.CascadeSwapDriver)
    L = t.tier_of.shape[0]
    d.executor = SimpleNamespace(tables=t, heat=np.random.default_rng(1).random(t.tier_of.shape),
                                 cfg=SimpleNamespace(pinned={}))
    blk = SimpleNamespace(w13=np.zeros((host_rows, 1)))
    d.store = SimpleNamespace(cpu={l: [object()] * cpu_rows[l] for l in range(L)},
                              host=SimpleNamespace(blocks={l: blk for l in range(L)}))
    d.settings = sc.CascadeSettings(ring_slots=ring)
    d.slot_bound = bound
    d.holder = {l: {} for l in range(L)}
    d._caps = {(l, tier): peer_caps[tier] for l in range(L) for tier in PEERS}
    d.seat_of_tier = {TIER_PEER1: 0, TIER_PEER2: 1}
    return d


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("bounded", [False, True])
def test_spare_counts_equal_the_spare_lists(seed, bounded):
    t = _tables(seed=seed)
    L = t.tier_of.shape[0]
    rows = [int(np.count_nonzero(t.tier_of[l] == TIER_CPU)) + 5 - (l % 3) for l in range(L)]
    bound = (lambda l: 12 + (l % 4)) if bounded else None
    d = _driver(t, host_rows=16, peer_caps={TIER_PEER1: 10, TIER_PEER2: 9}, cpu_rows=rows, bound=bound)
    for tier in (TIER_HOST, TIER_PEER1, TIER_PEER2, TIER_CPU):
        got = d._spare_counts(tier)
        want = [len(d._spares(l, tier)) for l in range(L)]
        assert got.tolist() == want, (tier, got.tolist(), want)


def test_an_unreadable_bound_gives_no_host_spare_like_the_list():
    t = _tables()

    def bound(l):
        raise RuntimeError("unmapped")

    d = _driver(t, host_rows=16, peer_caps={TIER_PEER1: 10, TIER_PEER2: 11}, cpu_rows=[40] * 6, bound=bound)
    assert d._spare_counts(TIER_HOST).tolist() == [0] * 6 == [len(d._spares(l, TIER_HOST)) for l in range(6)]


def test_flip_ready_and_the_full_ring_build_no_per_layer_list(monkeypatch):
    """The steady state of every IDLE plan: spare CPU rows in every layer, the ring of spare slots complete -- answered
    from the counts alone, ``_spares`` (a Python list over every home of a layer) is not called."""
    t = _tables()
    L = t.tier_of.shape[0]
    d = _driver(t, host_rows=16, peer_caps={TIER_PEER1: 10, TIER_PEER2: 11},
                cpu_rows=[int(np.count_nonzero(t.tier_of[l] == TIER_CPU)) + 5 for l in range(L)], ring=2)
    assert all(len(d._spares(l, tier)) >= 2 for l in range(L) for tier in (TIER_HOST, TIER_PEER1, TIER_PEER2))

    def boom(*a, **kw):
        raise AssertionError("_spares called in the steady state")

    monkeypatch.setattr(sc.CascadeSwapDriver, "_spares", boom)
    assert d._flip_ready() is True
    assert d._ring_moves(lambda seat: True) == []


def test_ring_moves_unchanged_where_a_card_is_short():
    """A card short of spares still gets exactly its coldest experts moved (the per-layer path runs only there)."""
    t = _tables()
    L = t.tier_of.shape[0]
    for l in range(L):  # dense homes: the 5090 one spare short (13 rows, 12 experts), peer1 full (8), peer2 three spare
        for tier in (TIER_HOST, TIER_PEER1, TIER_PEER2):
            es = np.nonzero(t.tier_of[l] == tier)[0]
            t.slot_of[l, es] = np.arange(len(es))
    rows = [int(np.count_nonzero(t.tier_of[l] == TIER_CPU)) + 5 for l in range(L)]
    d = _driver(t, host_rows=13, peer_caps={TIER_PEER1: 8, TIER_PEER2: 11}, cpu_rows=rows, ring=2)
    moves = d._ring_moves(lambda seat: True, lambda seat: True)
    host_short = [l for l in range(L) if len(d._spares(l, TIER_HOST)) < 2]
    p1_short = [l for l in range(L) if len(d._spares(l, TIER_PEER1)) < 2]
    assert host_short and p1_short
    for l in range(L):
        for tier in (TIER_HOST, TIER_PEER1, TIER_PEER2):
            need = max(0, 2 - len(d._spares(l, tier)))
            got = [m for m in moves if m[0] == l and m[2] == tier]
            assert len(got) == need, (l, tier, need, got)
            heat = d.executor.heat[l]
            es = sorted((int(e) for e in np.nonzero(t.tier_of[l] == tier)[0]), key=lambda e: (heat[e], e))
            assert [m[1] for m in got] == es[:need]
            if tier == TIER_HOST:   # formhp-ringgpu-1107: a 5090 expert goes to a FREE GPU home above the partner's ring target first, the CPU row only when none is free
                free = {u: max(0, len(d._spares(l, u)) - 2) for u in (TIER_PEER1, TIER_PEER2)}
                to_gpu = [m for m in got if m[4] != TIER_CPU]
                assert all(m[4] in free for m in to_gpu) and sum(1 for m in to_gpu if m[4] == TIER_PEER2) == min(len(got), free[TIER_PEER2])
                assert len(to_gpu) == min(len(got), sum(free.values()))
                assert all(m[4] == TIER_CPU for m in got[len(to_gpu):])
            else:   # a partner card's expert: no card-to-card path in this tree -> the CPU row
                assert all(m[4] == TIER_CPU for m in got)


# ---------------------------------------------------------------------------------------------------------------------
# (2) the flip's COMMIT on the captured decode path
# ---------------------------------------------------------------------------------------------------------------------
class _Rec:
    def __init__(self):
        self.calls = []


@pytest.fixture
def fake_cuda(monkeypatch):
    rec = _Rec()

    class _Stream:
        def synchronize(self):
            rec.calls.append("stream.synchronize")

    class _Event:
        n = 0

        def __init__(self):
            _Event.n += 1
            self.id = _Event.n

        def record(self):
            rec.calls.append(f"event{self.id}.record")

        def synchronize(self):
            rec.calls.append(f"event{self.id}.synchronize")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a, **kw: _Stream())
    monkeypatch.setattr(torch.cuda, "Event", _Event)
    monkeypatch.setattr(sc, "apply_cells", lambda m, cells, non_blocking=False: rec.calls.append("apply_cells"))
    monkeypatch.setattr(sc, "cells_of_programs", lambda progs: np.zeros((len(progs), 5), np.int32))
    monkeypatch.setattr(sc, "tier_map_digest",
                        lambda m, prefer_host=False: (rec.calls.append("digest:host" if prefer_host else "digest"), b"\0" * 8)[1])
    return rec


def _flip_driver(rec, *, stats=True):
    d = object.__new__(sc.CascadeSwapDriver)
    d.control = SimpleNamespace(acked=lambda: True,
                                send=lambda cells, dig, kind=None, job=None: rec.calls.append(f"send:{kind}"))
    d.settings = sc.CascadeSettings(background=False, summary_every_s=0.0, tune_every_s=0.0)
    d.live_map = SimpleNamespace(tier_of=SimpleNamespace(device=SimpleNamespace(type="cuda")))
    d.store = SimpleNamespace(cpu={}, door_register=None)
    d.executor = SimpleNamespace(apply_edits=lambda progs: rec.calls.append("executor.apply_edits"), tuner=None)
    d.holder = None
    d.flip_totals = {"jobs": 0, "ring_jobs": 0, "moves": 0, "zero_copy": 0, "flip_ms_max": 0.0}
    d.state = d.STAGING_UP
    d._replay_tick = False
    if stats:
        d._commit_pending = []
        d.commit_ev_stats = {"ev1": 0, "sync1": 0, "ev2": 0, "sync2": 0, "fences": 0, "fence_ms": 0.0}
    d._commit_finish = lambda job: rec.calls.append("finish")
    job = sc._Job(9, [SimpleNamespace(layer=0)], {}, 0, 0)
    job.flip = True
    d.job = job
    return d, job


def test_captured_flip_commit_fences_on_an_event(fake_cuda):
    rec = fake_cuda
    d, job = _flip_driver(rec)
    d._replay_tick = True  # what tick_deferred sets around the tick
    d._commit_flip()
    d._replay_tick = False
    assert rec.calls == ["executor.apply_edits", "apply_cells", "event1.record", "digest:host",
                         "send:%d" % sc.KIND_COMMIT, "finish"], rec.calls
    assert "stream.synchronize" not in rec.calls
    assert len(d._commit_pending) == 1 and d.commit_ev_stats["ev2"] == 1 and d.commit_ev_stats["sync2"] == 0
    assert job.commit_records == 1 and job.commit_parts == []
    # the next tick fences on that event before anything else (a vacated home is a spare the next job may write)
    rec.calls.clear()
    d._commit_fence()
    assert rec.calls == ["event1.synchronize"] and not d._commit_pending


def test_eager_flip_commit_keeps_the_stream_sync(fake_cuda):
    rec = fake_cuda
    d, _job = _flip_driver(rec)
    d._commit_flip()  # not inside tick_deferred: an eager round boundary / the idle push
    assert rec.calls == ["executor.apply_edits", "apply_cells", "stream.synchronize", "digest",
                         "send:%d" % sc.KIND_COMMIT, "finish"], rec.calls
    assert not d._commit_pending and d.commit_ev_stats["sync2"] == 1


def test_flip_commit_switch_off_keeps_the_stream_sync(fake_cuda, monkeypatch):
    rec = fake_cuda
    monkeypatch.setenv("FLLIPER_FORMHP_COMMIT_EVENTS", "0")
    d, _job = _flip_driver(rec)
    d._replay_tick = True
    d._commit_flip()
    assert "stream.synchronize" in rec.calls and "digest" in rec.calls and not d._commit_pending


def test_flip_commit_of_a_bare_driver_syncs(fake_cuda):
    """A driver built without the event bookkeeping (a foreign construction) syncs, never raises."""
    rec = fake_cuda
    d, _job = _flip_driver(rec, stats=False)
    d._replay_tick = True
    d._commit_flip()
    assert "stream.synchronize" in rec.calls and rec.calls[-1] == "finish"


# ---------------------------------------------------------------------------------------------------------------------
# (3) end to end beside a decode: round boundaries only, no idle push
# ---------------------------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def nv(tmp_path_factory):
    from flliper.srt import formhp_construct as fc
    from test_formhp_construct_nvfp4_wp11b import SyntheticNvfp4Source, make_boot

    tmp = tmp_path_factory.mktemp("swapfix")
    boot = make_boot(tmp)
    src = SyntheticNvfp4Source()
    gpu = {t: fc.MarlinArenas(fc.build_marlin_arenas(src, boot.tables, t)) for t in (TIER_HOST, TIER_PEER1, TIER_PEER2)}
    cpu = fc.build_cpu_arenas(src, boot.tables)
    return boot, src, gpu, cpu


@pytest_avx2
def test_jobs_beside_a_decode_commit_in_one_flip_within_a_few_rounds(nv, tmp_path, caplog):
    import test_formhp_cpuswap_1026 as cs
    import test_formhp_swap_cascade_1026 as base

    boot, src, _gpu, _cpu = nv
    world, engine, col, cpu_priv, holder = cs._flip_world(nv, tmp_path, gpu_convert=False)
    world.start_peers()
    drv = world.host.driver
    assert drv._flip_ready()
    tm0 = boot.tier_map()
    hot = {}
    for l in range(boot.num_layers):
        cold = [e for e in range(boot.num_experts) if int(tm0.tier_of[l, e]) == TIER_CPU]
        peer = [e for e in range(boot.num_experts) if int(tm0.tier_of[l, e]) in PEERS]
        hot[l] = [cold[0], cold[1], peer[0]]
    caplog.set_level(logging.INFO, logger=sc.logger.name)
    states = set()
    for _ in range(400):  # decode rounds only: every tick is a round boundary of the host runtime
        base._run(world, src, col, 1, hot)
        states.add(drv.state)
        if drv.flip_totals["jobs"] > drv.flip_totals["ring_jobs"] and drv.state == drv.IDLE:
            break
    assert drv.disabled is None, drv.disabled
    assert drv.idle_ticks == 0  # no idle push ran: every job was planned and committed beside the decode
    assert drv.flip_totals["jobs"] > drv.flip_totals["ring_jobs"] >= 1, drv.flip_totals
    assert drv.COMMITTING not in states  # never a COMMIT in parts
    swap = [r.getMessage() for r in caplog.records if r.getMessage().startswith("FORMHP-SWAP job=")]
    assert swap, "no FORMHP-SWAP line"
    for m in swap:
        assert " commit_parts=1 " in m, m
        rounds = int(m.split(" rounds=")[1].split()[0])
        assert rounds <= 40, m  # formb105: 144 parts = 144 rounds of commit alone
    links = [r.getMessage() for r in caplog.records if "FORMHP-SWAP-LINKS" in r.getMessage()]
    assert links and all(" unbounded=0 " in m for m in links), links
    paths = [r.getMessage() for r in caplog.records if "FORMHP-SWAP-PATH" in r.getMessage()]
    assert paths and all("commit=flip" in m for m in paths), paths
    # outputs exact on the new placement (``_run`` checks against the dense reference), the three maps equal
    base._run(world, src, col, 2, hot)
    m = world.tier_maps
    for r in ("peer1", "peer2"):
        assert torch.equal(m["host"].tier_of, m[r].tier_of) and torch.equal(m["host"].slot_of, m[r].slot_of)
        assert torch.equal(m["host"].cpu_row, m[r].cpu_row)
    assert cs._check_rows(src, drv, cpu_priv, holder) > 0
    world.close()
    drv.close()
    assert not world.errors, world.errors
    engine.close()
