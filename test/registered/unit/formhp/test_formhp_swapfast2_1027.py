# SPDX-License-Identifier: Apache-2.0
"""formhp-swapfast2-1027 part 1: the cascade's repair after a long prefill is no longer spread over dozens of rounds.

1. formb97 (122ccbc2f, boot_..._1027_100341): after the 140k prefill the chunk room's give-back kept a rest lent
   ("give 1070 MiB (was 2072) ... partial ... keeps 1280 = line 768 + decode cache 512 MiB"; still 672 MiB).
   ``room_held`` read every lent byte as "a prefill chunk holds the room", so the repair / drift window never
   opened (0 "repair window open" lines after 10:10) -- the jobs after the prefill ran paced (job=85 pace_wait=11x/303 ms).
   A rest OWED back is not a room in use (``formhp_kv_elastic.room_in_use``).
2. In the repair window a job's COMMIT lands in ONE part (formb94 job=25: 126 ms of commit work in 45 parts = 45 round
   boundaries of a 1.66 s job; formb97 job=83/85: 6/10 parts at ~150 ms rounds), and its staging waits for the round gate
   once per stage, not per unit (formb94 job=102 gate_wait=204x/2654 ms).
"""

from __future__ import annotations

import logging
import os
import sys
import types

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as sc  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=120, suite="base-a-test-cpu")

MIB = 1 << 20


# ---------------------------------------------------------------------------------------------------------------------------
# 1. a give-back's rest is owed back, not a room in use
# ---------------------------------------------------------------------------------------------------------------------------
def _sf():
    import test_formhp_swapfast_1027 as sf

    return sf


@pytest.fixture(autouse=True)
def _pair_cascade(monkeypatch):
    """Exchanges on full cards = the pair cascade; the one distributor that plans since 18.11. lands an expert in a free row only (its data plane: test_formhp_swap_lfu_1026).
    Alone these tests waited for a job that could not come; in the long lists another file had the switch off for them."""
    monkeypatch.setenv("FLLIPER_FORMHP_CENTRAL_PLACE", "0")


def test_repro_formb97_a_partial_give_backs_rest_does_not_hold_the_window(monkeypatch):
    sf = _sf()
    card = sf._Card(free_mib=3401 - 512, general_cache_mib=512)  # "card free 3401 MiB pays 2033 of 4105 MiB"
    ex = sf._elastic(card, transient_mib=4105)
    f = sf._fit(monkeypatch, card, ex)
    assert ke.room_in_use(ex)  # the prefill's room, in use
    f.room(16384, 0)  # "cause=prefill-done"
    assert 0 < ex.transient < 4105 * MIB and ex.room_owed
    assert not ke.room_in_use(ex)  # before: transient > 0 -> room_held -> urgent_now() False for the whole decode
    # it waits ("pays no row back yet"): still owed, still not in use
    f._room_retry_t = 0.0
    card.free = 600 * MIB
    f.room(16384, 0)
    assert ex.room_owed and not ke.room_in_use(ex)


def test_a_new_prefill_room_is_in_use_again(monkeypatch):
    sf = _sf()
    card = sf._Card(free_mib=200, general_cache_mib=0)
    ex = sf._elastic(card, transient_mib=600)
    ex.room_owed = True
    f = sf._fit(monkeypatch, card, ex)
    monkeypatch.setattr(cf, "room_min_saved_chunks", lambda: 0)
    f.sample = (4096, 3000 * MIB)
    f._avail = 200 * MIB
    grown = []
    ex.grow = lambda tokens, *, sync_max=None, why=None, waiting=None, sync_ok=None: grown.append(tokens)  # chunk64: the price
    monkeypatch.setattr(ke.HostKvElastic, "k_for", lambda self, t, g=None: self.k + 1)
    f.room(1024, 60000)  # a long prompt asks the room to grow
    assert grown and ex.transient > 600 * MIB and not ex.room_owed and ke.room_in_use(ex)


def test_the_reserve_release_and_the_window_read_room_in_use():
    ex = types.SimpleNamespace(transient=500 * MIB, room_owed=True)
    assert not ke.room_in_use(ex)
    ex.room_owed = False
    assert ke.room_in_use(ex)
    assert not ke.room_in_use(types.SimpleNamespace(transient=0))


# ---------------------------------------------------------------------------------------------------------------------------
# 2. one round gate per repair stage
# ---------------------------------------------------------------------------------------------------------------------------
def _paced_driver(job_urgent):
    d = sc.CascadeSwapDriver.__new__(sc.CascadeSwapDriver)
    d.settings = types.SimpleNamespace(lfu=False, stage_budget_ms=0.0, background=True, stage_idle_s=0.01)
    d.job = types.SimpleNamespace(steps=[], step=lambda name, nb, s: d.job.steps.append(name), urgent=job_urgent)
    d._cancel = False
    d.pace_waits = 0
    return d


@pytest.mark.parametrize("urgent,gates", [(False, 12), (True, 1)])
def test_a_repair_stage_waits_for_the_round_gate_once(monkeypatch, urgent, gates):
    from flliper.srt import formhp_round_gate as rg

    calls = []
    monkeypatch.setattr(rg, "wait_outside", lambda: calls.append(1) or 0.001)
    d = _paced_driver(urgent)
    ran = []
    d._paced(list(range(12)), ran.append, unbounded=False, urgent=urgent)
    assert ran == list(range(12)) and len(calls) == gates


def test_the_gate_switch_restores_one_gate_per_unit(monkeypatch):
    from flliper.srt import formhp_round_gate as rg

    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_REPAIR_ONE_GATE", "0")
    calls = []
    monkeypatch.setattr(rg, "wait_outside", lambda: calls.append(1) or 0.0)
    d = _paced_driver(True)
    d._paced(list(range(5)), lambda it: None, unbounded=False, urgent=True)
    assert len(calls) == 5


# ---------------------------------------------------------------------------------------------------------------------------
# 3. a repair job commits in ONE part, outputs exact (the real-NVFP4 world of test_formhp_swap_lfu_1026)
# ---------------------------------------------------------------------------------------------------------------------------
def _lfu():
    import test_formhp_swap_lfu_1026 as lfu

    return lfu


@pytest.fixture(scope="module")
def nv(tmp_path_factory):
    lfu = _lfu()
    if not lfu.k.cpu_has_avx2():
        pytest.skip("needs avx2/fma/f16c for the CPU tier engine")
    tmp = tmp_path_factory.mktemp("swapfast2")
    boot = lfu.make_boot(tmp)
    src = lfu.SyntheticNvfp4Source()
    gpu = {t: lfu.fc.MarlinArenas(lfu.fc.build_marlin_arenas(src, boot.tables, t))
           for t in (lfu.TIER_HOST, lfu.TIER_PEER1, lfu.TIER_PEER2)}
    cpu = lfu.fc.build_cpu_arenas(src, boot.tables)
    return boot, src, gpu, cpu


def _drive_repair(nv, tmp_path, caplog):
    import test_formhp_swap_cascade_1026 as base

    lfu = _lfu()
    boot, src, gpu, cpu = nv
    world, engine, col, _g, _c = base._world(
        (boot, src, gpu, cpu), tmp_path, background=True, policy="decayed_lfu", tune_every_s=0.0,
        commit_budget_ms=1e-6, seed_land_gbps=1e-6, commit_fixed_amortise=False,  # one expert a part outside the window
    )
    world.start_peers()
    drv = world.host.driver
    drv.urgent_now = lambda: True  # the repair window is open (a drift after the prefill)
    tm0 = boot.tier_map()
    hot = {}
    for l in range(boot.num_layers):
        cold = [e for e in range(boot.num_experts) if int(tm0.tier_of[l, e]) == lfu.TIER_CPU]
        peer = [e for e in range(boot.num_experts) if int(tm0.tier_of[l, e]) in lfu.PEERS]
        hot[l] = [cold[0], cold[1], peer[0]]
    caplog.set_level(logging.INFO, logger=sc.logger.name)
    for _ in range(120):
        base._run(world, src, col, 1, hot)  # every round's output against the dense reference
        if drv.jobs_done >= 2 and drv.state == drv.IDLE:
            break
    base._run(world, src, col, 2, hot)
    assert drv.disabled is None, drv.disabled
    m = world.tier_maps
    for r in ("peer1", "peer2"):
        assert torch.equal(m["host"].tier_of, m[r].tier_of) and torch.equal(m["host"].slot_of, m[r].slot_of)
        assert torch.equal(m["host"].cpu_row, m[r].cpu_row)
    for t in (lfu.TIER_HOST, lfu.TIER_PEER1, lfu.TIER_PEER2, lfu.TIER_CPU):
        assert int((m["host"].tier_of == t).sum()) == int((tm0.tier_of == t).sum())
    jobs = [r.getMessage() for r in caplog.records if r.getMessage().startswith("FORMHP-SWAP job=")]
    world.close()
    drv.close()
    assert not world.errors, world.errors
    engine.close()
    return jobs


def test_a_repair_job_commits_in_one_part_with_exact_outputs(nv, tmp_path, caplog, monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_SWAP_REPAIR_ONE_PART", raising=False)
    jobs = _drive_repair(nv, tmp_path, caplog)
    assert jobs and all(int(j.split("commit_parts=")[1].split()[0]) == 1 for j in jobs), jobs
    assert all(" urgent=1 " in j for j in jobs), jobs


def test_the_part_switch_restores_the_budgeted_parts(nv, tmp_path, caplog, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_REPAIR_ONE_PART", "0")
    jobs = _drive_repair(nv, tmp_path, caplog)
    assert any(int(j.split("commit_parts=")[1].split()[0]) > 1 for j in jobs), jobs


# ---------------------------------------------------------------------------------------------------------------------------
# 4. part 2: the mover's ggml results land in page-locked memory (async DMA, one sync per batch), bytes unchanged
# ---------------------------------------------------------------------------------------------------------------------------
def test_pinned_landing_is_byte_identical_and_kept_per_batch(nv, monkeypatch):
    """formb97 host_cpu=1.41-1.42 GB/s and up_mailbox_to_cpu 1.59-3.67 GB/s: both through _ggml_to_experts' pageable
    .to("cpu"). The pinned branch (forced here on CPU tensors: same copies, no page lock) gives the same bytes; every batch
    lands in its OWN buffers (the staged rows are kept until the COMMIT -- a reused staging would overwrite them)."""
    lfu = _lfu()
    boot, src, gpu, cpu = nv
    blk = gpu[lfu.TIER_HOST].blocks[0]
    # bulk=False: the per-batch landing of _ggml_to_experts (formhp-cpuswap-1026's bulk run, default on, packs the batch into
    # ONE pinned ring run instead -- its bytes are pinned by test_formhp_cpuswap_1026)
    mv = sc.ExpertLayoutMover("cpu", param_dtype=blk.gs13.dtype, batch=2, mode="auto", bulk=False)
    assert mv.mode == "gpu"
    monkeypatch.setattr(sc, "_FORCE_PINNED_LAND", False)
    want = mv.slots_to_cpu(blk, [2, 0, 1])
    pls = [(sc.block_read(blk, a), sc.block_exact(blk, a)) for a in range(3)]
    want_pl = mv.marlin_to_cpu(pls)
    monkeypatch.setattr(sc, "_FORCE_PINNED_LAND", True)
    n0 = int(getattr(mv, "pinned_lands", 0))
    got = mv.slots_to_cpu(blk, [2, 0, 1])  # batches of 2 then 1
    assert int(mv.pinned_lands) - n0 == 2
    for g, w in zip(got, want):
        lfu._eq_ggml(g, w)
    storages = {g.gu.untyped_storage().data_ptr() for g in got}
    assert len(storages) == 2  # one buffer per batch, none reused while its rows are staged
    for g, w in zip(mv.marlin_to_cpu(pls), want_pl):
        lfu._eq_ggml(g, w)


def test_pinned_landing_switch_and_fallback(monkeypatch):
    mv = sc.ExpertLayoutMover("cpu", mode="cpu")
    a, b = torch.arange(8, dtype=torch.uint8).reshape(2, 4), torch.arange(6, dtype=torch.uint8).reshape(2, 3)
    monkeypatch.setattr(sc, "_FORCE_PINNED_LAND", False)
    x, y = mv._land_on_host(a, b)  # CPU sources: the plain path
    assert torch.equal(x, a) and torch.equal(y, b) and mv.pageable_lands == 1
    monkeypatch.setattr(sc, "_FORCE_PINNED_LAND", True)
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_PINNED_LAND", "0")
    x, y = mv._land_on_host(a, b)
    assert torch.equal(x, a) and x.data_ptr() != a.data_ptr() and mv.pinned_lands == 1
    real_empty = torch.empty

    def refuse(*args, **kw):
        raise RuntimeError("cudaHostAlloc failed")

    monkeypatch.setattr(torch, "empty", refuse)
    try:
        x, y = mv._land_on_host(a, b)  # refused: the pageable path, named once
    finally:
        monkeypatch.setattr(torch, "empty", real_empty)
    assert torch.equal(x, a) and mv.pageable_lands == 2 and mv._pinned_land_said


# ---------------------------------------------------------------------------------------------------------------------------
# 5. part 2: parallel per-card staging lanes in repair jobs (room split, honest bytes, exact outputs)
# ---------------------------------------------------------------------------------------------------------------------------
def test_a_lane_sees_its_share_of_the_staging_room(monkeypatch):
    from flliper.srt.planner import graph_pool_ledger as gpl

    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a, **k: (2000 * MIB, 32111 * MIB))
    monkeypatch.setattr(sc, "_corridor_floor_bytes", lambda: 1000 * MIB)
    monkeypatch.setattr(gpl, "last_private_free_or_none", lambda: None)
    dev = torch.device("cuda", 0)
    assert sc.staging_room_bytes(dev) == 1000 * MIB
    monkeypatch.setattr(sc, "_ROOM_SHARE", [3])
    assert sc.staging_room_bytes(dev) == 1000 * MIB // 3  # three lanes never take the room three times


def test_mover_bytes_are_attributed_per_thread():
    import threading

    mv = sc.ExpertLayoutMover("cpu", mode="cpu")
    seen = {}

    def lane(name, n):
        b0 = mv.thread_bytes()
        for _ in range(100):
            mv._count(h2d=n)
        seen[name] = mv.thread_bytes() - b0

    ts = [threading.Thread(target=lane, args=(f"t{i}", i + 1)) for i in range(3)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert seen == {"t0": 100, "t1": 200, "t2": 300}
    assert mv.bytes_h2d == 600 and mv.bytes_d2h == 0
    mv.bytes_h2d = 0  # the self-check's reset still works
    assert mv.bytes_h2d == 0


def test_run_lanes_runs_in_parallel_only_for_repair_jobs(monkeypatch):
    import threading

    d = _paced_driver(True)
    d.device = torch.device("cpu")
    d.settings.lfu = False
    names = []
    unit = lambda: names.append(threading.current_thread().name)  # noqa: E731
    job = types.SimpleNamespace(urgent=True, unbounded=False, lanes=1)
    monkeypatch.setattr(sc, "_FORCE_LANES", True)
    from flliper.srt import formhp_round_gate as rg

    monkeypatch.setattr(rg, "wait_outside", lambda: 0.0)
    d._run_lanes({"host_cpu": [unit, unit], "seat0": [unit], "seat1": [unit]}, job)
    assert len(names) == 4 and job.lanes == 3
    assert sum(1 for n in names if n.startswith("formhp-swap-lane")) == 2  # two lanes on the pool, one on this thread
    d._lanes_pool.shutdown(wait=True)
    names.clear()
    job2 = types.SimpleNamespace(urgent=False, unbounded=False, lanes=1)
    d._run_lanes({"host_cpu": [unit], "seat0": [unit]}, job2)
    assert job2.lanes == 1 and all(not n.startswith("formhp-swap-lane") for n in names)  # a paced job: one sequence
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_REPAIR_LANES", "0")
    names.clear()
    d._run_lanes({"host_cpu": [unit], "seat0": [unit]}, job)
    assert all(not n.startswith("formhp-swap-lane") for n in names)


def test_a_lane_error_is_raised_after_every_lane_finished(monkeypatch):
    d = _paced_driver(True)
    d.device = torch.device("cpu")
    monkeypatch.setattr(sc, "_FORCE_LANES", True)
    from flliper.srt import formhp_round_gate as rg

    monkeypatch.setattr(rg, "wait_outside", lambda: 0.0)
    done = []

    def boom():
        raise RuntimeError("lane failed")

    job = types.SimpleNamespace(urgent=True, unbounded=False, lanes=1)
    with pytest.raises(RuntimeError, match="lane failed"):
        d._run_lanes({"a": [lambda: done.append("a")], "b": [boom], "c": [lambda: done.append("c")]}, job)
    assert sorted(done) == ["a", "c"]
    d._lanes_pool.shutdown(wait=True)


def test_repair_jobs_with_parallel_lanes_keep_outputs_exact(nv, tmp_path, caplog, monkeypatch):
    monkeypatch.setattr(sc, "_FORCE_LANES", True)
    # formhp-decodepaced-1027: the harness ticks rounds (= decode live -> no lanes); the lanes' exactness is pinned with the
    # decode pacing off, as before (the decode-live case: test_formhp_decodepaced_1027)
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_DECODE_PACED", "0")
    jobs = _drive_repair(nv, tmp_path, caplog)
    assert jobs and all(int(j.split("commit_parts=")[1].split()[0]) == 1 for j in jobs), jobs
    assert any(int(j.split(" lanes=")[1].split()[0]) >= 2 for j in jobs), jobs
