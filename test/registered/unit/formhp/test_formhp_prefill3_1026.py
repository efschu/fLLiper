# SPDX-License-Identifier: Apache-2.0
"""formhp-prefill3-1026, stage 1: the three cards share the prefill's cold experts for real.

Pinned here (CPU only, one file, plain pytest, never -n):
  * ``relocate_into_share``: experts placed in PRIVATE per-layer mappings (the boot store's ``_placed`` form, formb31: the shared
    file stayed empty, ``11066 outside``) are copied into the shared file, rebound IN PLACE in their lists (same list objects,
    ``_placed``, ``_arena`` = the file), every byte equal; ``publish`` then finds all of them inside; the private mappings are
    closed (their RAM given back); a geometry the file does not hold stays private, counted;
  * ``ExpertTierMap`` host mirror: ``live_cpu_rows`` = the CPU rows of the CPU-tier experts only (a standby row of a host
    expert is not live), kept current by ``apply_cells`` (the map's one writer), ``verify_host_rows`` finds and re-reads a
    mirror out of step;
  * ``GpuStreamColdWave`` with ``live_rows``: a stream-all window streams only the live rows (bytes and experts counted, idle
    rows counted as skipped), the prefetch of layer + 1 queues only live rows, and the output equals the dense reference;
  * ``HostPeerCold`` with ``live_rows``: a stream-all split covers exactly the live rows (no idle row is owned by any card), the
    prediction and the assignment agree, the idle rows are counted for ``cold_rows_idle_skipped``.
"""

from __future__ import annotations

import mmap
import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))

from flliper.srt.formhp_placement import NO_ROW, NO_SLOT, TIER_CPU, TIER_HOST, TIER_PEER1
from flliper.srt.layers.moe import formhp_peer_cold as PC
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")


def _private_arenas(n_layers=3, rows=4):
    """The boot store's form: ONE private anonymous mapping per layer, every expert a view into it, ``_placed`` + ``_arena``."""
    import test_formhp_prefill_stream_1026 as ps
    from flliper.srt.layers.moe.formhp_cpu_nvfp4_avx2 import ExpertGGML

    out, maps, ref = {}, {}, {}
    for l in range(n_layers):
        src = [ps.expert(100 * l + 10 * i + 1) for i in range(rows)]
        ng, nd = src[0].gu.numel(), src[0].down.numel()
        rec = ((ng + 4095) // 4096 + (nd + 4095) // 4096) * 4096
        mm = mmap.mmap(-1, rows * rec, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
        flat = torch.frombuffer(mm, dtype=torch.uint8)
        lst = []
        for r, e in enumerate(src):
            gu = flat[r * rec : r * rec + ng].view(e.gu.shape)
            dn = flat[r * rec + (ng + 4095) // 4096 * 4096 : r * rec + (ng + 4095) // 4096 * 4096 + nd].view(e.down.shape)
            gu.copy_(e.gu)
            dn.copy_(e.down)
            pe = ExpertGGML(gu, dn, e.sg, e.su, e.sd)
            pe._arena = mm
            pe._placed = True
            lst.append(pe)
        del flat
        out[l], maps[l], ref[l] = lst, mm, src
    return out, maps, ref


# ---------------------------------------------------------------------------------------------------------------------
# the CPU tier moves into the shared file
# ---------------------------------------------------------------------------------------------------------------------
def test_relocation_moves_private_experts_into_the_file_in_place_and_frees_the_private_maps():
    arenas, maps, ref = _private_arenas()
    lists = {l: arenas[l] for l in arenas}
    sh = PC.create_local(PC.ColdShare.layout_for(arenas))
    assert sh.publish(arenas) == (0, 12)  # formb31: every placed expert outside the file -> the board stays off
    rep = PC.relocate_into_share(sh, arenas, threads=2)
    assert rep["layers"] == 3 and rep["experts"] == 12 and rep["kept_private"] == 0
    assert rep["closed"] == 3 and rep["open"] == 0 and all(mm.closed for mm in maps.values())
    for l in arenas:
        assert arenas[l] is lists[l]  # rebound IN PLACE: every holder of the list sees the shared rows
        for r, e in enumerate(arenas[l]):
            assert e._placed and e._arena is sh.keep
            assert torch.equal(e.gu, ref[l][r].gu) and torch.equal(e.down, ref[l][r].down)
            assert (e.sg, e.su, e.sd) == (ref[l][r].sg, ref[l][r].su, ref[l][r].sd)
    assert sh.publish(arenas) == (12, 0) and sh.active
    arenas[2][1].gu.fill_(9)  # an in-place swap write on the host is what a peer streams
    assert int(sh.expert_view(2, 1).gu.view(-1)[0]) == 9


def test_relocation_keeps_a_layer_private_when_the_file_cannot_hold_it():
    arenas, maps, _ref = _private_arenas(2, 3)
    lay = PC.ColdShare.layout_for({0: arenas[0]})  # the file holds layer 0 only
    lay["layers"], lay["rows"] = 2, 3
    sh = PC.create_local(lay)
    rep = PC.relocate_into_share(sh, arenas, threads=1)
    assert rep["experts"] == 3 and rep["kept_private"] == 3 and maps[0].closed and not maps[1].closed
    assert sh.publish(arenas) == (3, 3)


# ---------------------------------------------------------------------------------------------------------------------
# the live CPU rows (host mirror of the tier map)
# ---------------------------------------------------------------------------------------------------------------------
def _map():
    from flliper.srt.layers.moe.formhp_tier_map import ExpertTierMap

    # layer 0: experts 0,1 host; 2 peer1; 3,4 cpu rows 0,1; layer 1: expert 0 cpu row 0, the rest host
    tier = np.array([[TIER_HOST, TIER_HOST, TIER_PEER1, TIER_CPU, TIER_CPU],
                     [TIER_CPU, TIER_HOST, TIER_HOST, TIER_HOST, TIER_PEER1]], np.uint8)
    slot = np.array([[0, 1, 0, NO_SLOT, NO_SLOT], [NO_SLOT, 0, 1, 2, 0]], np.int16)
    row = np.array([[NO_ROW, NO_ROW, NO_ROW, 0, 1], [0, NO_ROW, NO_ROW, NO_ROW, NO_ROW]], np.int32)
    return ExpertTierMap(torch.from_numpy(tier), torch.from_numpy(slot), torch.from_numpy(row), device="cpu")


def test_live_rows_are_the_cpu_tier_rows_and_follow_apply_cells():
    from flliper.srt.layers.moe.formhp_control import apply_cells

    tm = _map()
    assert tm.live_cpu_rows(0) == [0, 1] and tm.live_cpu_rows(1) == [0]
    # a KV-elastic tier flip: host expert 1 of layer 0 goes to its standby CPU row 2; cpu expert 3 is promoted to host slot 1
    apply_cells(tm, np.array([[0, 1, TIER_CPU, NO_SLOT, 2], [0, 3, TIER_HOST, 1, NO_ROW]], np.int32))
    assert tm.live_cpu_rows(0) == [1, 2] and tm.verify_host_rows() == 0


def test_verify_finds_and_rereads_a_mirror_out_of_step():
    tm = _map()
    tm.cpu_row[0, 0] = 3  # a write past apply_cells (the defect the round-end guard names)
    tm.tier_of[0, 0] = TIER_CPU
    assert tm.verify_host_rows() == 1
    assert tm.live_cpu_rows(0) == [0, 1, 3] and tm.verify_host_rows() == 0


# ---------------------------------------------------------------------------------------------------------------------
# the cold stream and the split stream only live rows
# ---------------------------------------------------------------------------------------------------------------------
def test_stream_all_streams_only_live_rows_and_equals_the_reference():
    import test_formhp_prefill_stream_1026 as ps
    from flliper.srt.layers.moe import formhp_cold_stream as CS

    arenas = {0: ps.arena(8), 1: [ps.expert(500 + 10 * i) for i in range(8)]}
    live = {0: [1, 3, 4, 6], 1: [0, 2, 5]}
    cs = CS.GpuStreamColdWave(arenas, device="cpu", wave=3, stream_all_min=1, sub_chunk_rows=64,
                              tier_fn=ps.marlin_dense_tier_fn, pin=False, prefetch=True)
    cs.live_rows = lambda layer: live[layer]
    h, slots, w = ps.window(7, T=10, cold=8, n_rows=8)
    s0, w0 = PC.restrict_slots(slots, w, live[0], 8)  # lookups only ever reach live rows
    got = cs(0, h, s0, w0)
    ps.assert_near(got, ps.dense_reference(arenas[0], h, s0, w0))
    assert cs.stats["experts"] == 4 and cs.stats["rows_skipped"] == 4
    assert [a[0] for a in cs._ahead[1]] == [(0, 2, 5)]  # the prefetch of layer 1: its live rows only
    s1, w1 = PC.restrict_slots(slots, w, live[1], 8)
    got1 = cs(1, h, s1, w1)
    ps.assert_near(got1, ps.dense_reference(arenas[1], h, s1, w1))
    assert cs.stats["prefetch_hits"] == 1 and cs.stats["experts"] == 7 and cs.take_skipped() == 9
    assert cs.take_skipped() == 0
    cs.end_round()


class _E:
    sg = su = sd = 1.0


def test_stream_all_split_covers_exactly_the_live_rows():
    n_rows, L = 10, 3
    sh = PC.create_local({"layers": L, "rows": n_rows, "gu_shape": (1,), "down_shape": (1,), "size": 4 << 20,
                          "expert_bytes": 128})
    sh.offs[:] = 0
    pc = PC.HostPeerCold(sh, layers=L, stream_all_min=16)
    pc.stream_all_host_only = False  # formhp-pfbw-1026: the three-card stream-all split (A/B path)
    live = {0: [0, 1, 2], 1: [1, 4, 5, 7, 9], 2: []}
    pc.live_rows = lambda layer: live[layer]
    arena = [_E() for _ in range(n_rows)]
    slots = torch.full((32, 2), -1, dtype=torch.int32)
    pc.assign(0, 100, slots, arena, 32, stream=True, n_cold=-1)
    pred = pc.predict(1, n_rows, 32)
    host = pc.assign(1, 101, slots, arena, 32, stream=True, n_cold=-1)
    assert host == pred
    own = sh.owners[1]
    assert sorted(np.flatnonzero(own[1:] >= 0).tolist()) == live[1]  # no idle row is owned by any card
    assert set(np.flatnonzero(own[1:] == PC.CARD_P1).tolist()) and set(np.flatnonzero(own[1:] == PC.CARD_P2).tolist())
    assert pc.assign(2, 102, slots, arena, 32, stream=True, n_cold=-1) == []
    r = pc.take_round()
    assert r["idle_skipped"] == (10 - 3) + (10 - 5) + 10
    assert r["host"] + r["peer1"] + r["peer2"] == 8


# ---------------------------------------------------------------------------------------------------------------------
# stage 2: layer + 1's owners are stamped one window early and each 3080 copies its share while layer l runs
# ---------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def rig_factory():
    import test_formhp_worker_forward_wp11 as wp11

    rigs = []

    def make(**kw):
        r = wp11.Rig(**kw)
        rigs.append(r)
        return r

    yield make
    for r in rigs:
        r.stop.set()
        for t in r.threads:
            t.join(10.0)


def _wire_stream_all(rig, prefetch=True):
    import test_formhp_peercold_1026 as pct

    stream, sh, lines = pct._wire(rig)
    stream.stream_all_min = 1
    pc = rig.host.peer_cold
    pc.stream_all_min = 1
    pc.arenas = stream.arenas
    pc.pre_assign = prefetch
    rig.host.prefill_nosync = True
    for peer in rig.peers.values():
        peer.cold.prefetch = prefetch
    return stream, sh, lines


@pytest.mark.parametrize("prefetch", [True, False])
def test_pre_assigned_layer_is_prefetched_by_the_peers_and_the_window_stays_exact(rig_factory, prefetch):
    rig = rig_factory()
    stream, sh, lines = _wire_stream_all(rig, prefetch)
    rig.forward(12)  # prefill, stream-all, no-sync: checked against the dense reference, exactly
    rig.forward(12)
    rig.close()
    pc = rig.host.peer_cold
    L = pc.L
    assert pc.stats["peer1"] > 0 and pc.stats["peer2"] > 0, pc.stats
    assert pc.stats["fallbacks"] == 0 and pc.stats["pre_assign_mismatch"] == 0
    if prefetch:
        assert pc.stats["pre_assigned"] == 2 * (L - 1)  # every layer but the last of each round
        for rank in (1, 2):
            st = rig.peers[rank].cold.stats
            assert st["prefetch_stale"] == 0 and st["prefetch_hits"] == st["prefetched"] > 0, st
            assert "prefetch_hits=" in lines[rank][-1]
    else:
        assert pc.stats["pre_assigned"] == 0
        assert all(rig.peers[r].cold.stats["prefetched"] == 0 for r in (1, 2))


def test_a_stale_prefetch_is_dropped_and_the_window_copies_its_own_rows():
    sh = PC.create_local({"layers": 3, "rows": 6, "gu_shape": (1,), "down_shape": (1,), "size": 4 << 20, "expert_bytes": 128})
    calls = []

    def stager(layer, rows):
        calls.append((layer, tuple(rows)))
        return (lambda h, s, w: torch.zeros(h.shape[0], 4)), len(rows), 0

    ex = PC.PeerColdExecutor(sh, 0, device="cpu", wave=4, stager=stager, emit=lambda line: None)
    ex.prefetch = True
    sh.owners[1, 0] = 11 + 1  # layer 1 stamped for seq 11 (pre-assigned by the host during layer 0, seq 10)
    sh.owners[1, 1:] = PC.NO_OWNER
    sh.owners[1, 1 + 2] = PC.CARD_P1
    sh.owners[1, 1 + 4] = PC.CARD_P1
    assert ex.prefetch_next(0, 10, 3) and ex.stats["prefetched"] == 1
    assert ex.take_prefetched(1, 11, [2, 4]) is not None and ex.stats["prefetch_hits"] == 1
    assert ex.prefetch_next(0, 10, 3)
    assert ex.take_prefetched(1, 11, [2, 5]) is None and ex.stats["prefetch_stale"] == 1  # owners differ: dropped
    assert not ex.prefetch_next(2, 12, 3)  # the last layer of a round: nothing to prefetch
    sh.owners[1, 0] = 0
    assert not ex.prefetch_next(0, 10, 3)  # layer 1 not stamped yet: never waits


# ---------------------------------------------------------------------------------------------------------------------
# stage 3: the stream-all threshold is measured (routed fraction of the live cold rows), not the fixed 6144
# ---------------------------------------------------------------------------------------------------------------------
def test_stream_all_threshold_follows_the_measured_routed_fraction():
    from flliper.srt.layers.moe.formhp_cold_stream import StreamAllPolicy

    lines = []

    class Tgt:
        stream_all_min = 6144

    tgt = Tgt()
    pol = StreamAllPolicy(6144, frac=0.5, floor=256, emit=lines.append, q_seed=0)  # unseeded: starts at the cap
    pol.add_target(tgt)
    assert pol.end_round() == 6144 and not lines  # nothing observed: the cap stays
    for _ in range(48):  # formb33: ~75 of ~125 live cold rows routed per layer at 1152 rows
        pol.observe(1152, 75, 125)
    thr = pol.end_round()
    # f(T) = 1 - (1 - q)^T with q from f(1152) = 0.6 -> f = 0.5 at ~871 rows -> 896 on the 64 grid
    # unseeded: the single-q curve anchored at the measured bucket: f = 0.5 at ~750 rows -> 768 on the 64 grid
    assert thr == 768 and tgt.stream_all_min == 768 and len(lines) == 1 and "6144 -> 768" in lines[0]
    for _ in range(48):
        pol.observe(500, 0, 125)  # nothing routed: q falls (EWMA), the threshold rises, bounded by the cap
    assert 896 < pol.end_round() <= 6144
    pol2 = StreamAllPolicy(6144, frac=0.5, floor=256, emit=lines.append, q_seed=0)
    pol2.observe(300, 125, 125)  # everything routed: the floor
    assert pol2.end_round() == 256


def test_a_routed_round_lowers_the_threshold_and_the_next_round_streams_all_exactly(rig_factory):
    from flliper.srt.layers.moe.formhp_cold_stream import StreamAllPolicy

    rig = rig_factory()
    stream, sh, lines = _wire_stream_all(rig, prefetch=True)
    pc = rig.host.peer_cold
    pol = StreamAllPolicy(64, frac=0.1, floor=4, grid=4, emit=lambda line: None, q_seed=0)  # the rig's scale: 12-row windows
    stream.stream_all_min = pc.stream_all_min = 64  # the cap: a 12-row window starts routed-only
    stream.policy = pol
    pc.policy = pol
    pol.targets += [stream, pc]
    rig.forward(12)  # routed: the fraction is measured at the round end
    assert pc.stats["pre_assigned"] == 0 and pol.rounds == 1 and pol.threshold <= 12
    rig.forward(12)  # stream-all now: pre-assigned, prefetched, still exact against the dense reference
    rig.close()
    assert pc.stats["pre_assigned"] == pc.L - 1 and pc.stats["fallbacks"] == 0
    st = [rig.peers[r].cold.stats for r in (1, 2)]
    assert sum(x["prefetch_hits"] for x in st) > 0 and all(x["prefetch_stale"] == 0 for x in st)  # 3 cold rows a layer: a peer may
    # take none in a layer once the rates are measured


def test_a_peer_without_rows_in_layer_l_still_prefetches_layer_l_plus_1():
    import types

    from flliper.srt import formhp_worker_forward as fw

    sh = PC.create_local({"layers": 3, "rows": 6, "gu_shape": (1,), "down_shape": (1,), "size": 4 << 20, "expert_bytes": 128})
    ex = PC.PeerColdExecutor(sh, 0, device="cpu", wave=4, stager=lambda l, r: ((lambda h, s, w: None), len(r), 0),
                             emit=lambda line: None)
    ex.prefetch = True
    sh.owners[0, 0] = 10 + 1  # layer 0 stamped, no row for this card
    sh.owners[0, 1:] = PC.NO_OWNER
    sh.owners[1, 0] = 11 + 1  # layer 1 pre-assigned: row 3 is ours
    sh.owners[1, 1:] = PC.NO_OWNER
    sh.owners[1, 1 + 3] = PC.CARD_P1
    rt = types.SimpleNamespace(exchange=types.SimpleNamespace(geometry=types.SimpleNamespace(layers_per_round=3)))
    pend, ok = fw.FormhpPeerRuntime._cold_begin(rt, ex, 0, 0, 10, 12, 1, 0.0)
    assert (pend, ok) == (None, False) and ex.stats["prefetched"] == 1
    assert ex.take_prefetched(1, 11, [3]) is not None



# ---------------------------------------------------------------------------------------------------------------------
# formb40/41 (metal): prefetch_hits=0 on both peers -- the threshold started at the cap, the first (4928-row) chunk ran routed and
# every later chunk was below the fitted threshold: no stream-all window ever ran. The seed puts the first big chunk into stream-all.
# ---------------------------------------------------------------------------------------------------------------------
def test_the_seeded_threshold_puts_the_first_big_chunk_into_stream_all_and_the_first_measurement_replaces_it():
    from flliper.srt.layers.moe.formhp_cold_stream import StreamAllPolicy

    class Tgt:
        stream_all_min = 6144

    host, split = Tgt(), Tgt()
    pol = StreamAllPolicy(6144, emit=lambda line: None)
    pol.add_target(host)
    pol.add_target(split)
    assert pol.threshold == 1728 and host.stream_all_min == split.stream_all_min == 1728  # both at once, not at a round end
    assert 4928 >= split.stream_all_min and 1698 < split.stream_all_min  # formb41's chunks: the 4928 streams all
    pol.observe(1000, 10, 125)  # a routed round with a very different fraction replaces the seed in its bucket
    pol.end_round()
    assert pol.f_bucket == {10: pytest.approx(10 / 125)} and host.stream_all_min == pol.threshold > 1728


def test_a_tiny_round_moves_only_its_own_bucket():
    """formb43: one 57-row round (f = 0.16) dropped the single-q threshold 1792 -> 256, so a 300-row chunk would have streamed
    every live cold row. Per-bucket fractions: the 57-row round speaks for 2^6 only."""
    from flliper.srt.layers.moe.formhp_cold_stream import StreamAllPolicy

    pol = StreamAllPolicy(6144, emit=lambda line: None)
    start = pol.threshold
    pol.observe(57, 20, 125, layer=0)
    pol.observe(57, 99, 125, layer=0)  # a second observation of the same layer in the round is ignored (the CPU split's wins)
    assert pol.end_round() == start and pol.f_bucket == {6: pytest.approx(0.16)}
    pol.observe(1698, 81, 125)  # formb41: 0.65 at 1698
    assert pol.end_round() < start and pol.f_of(300) < 0.5


def test_metal_case_first_chunk_above_the_seeded_threshold_both_peers_prefetch(rig_factory):
    """The formb41 situation at the rig's scale: no round measured yet, a chunk at/above the SEEDED threshold, both peers with
    their share: every layer but the last is pre-assigned and BOTH peers hit their prefetch (hits > 0, stale 0), output exact."""
    from flliper.srt.layers.moe.formhp_cold_stream import StreamAllPolicy

    rig = rig_factory()
    stream, sh, lines = _wire_stream_all(rig, prefetch=True)
    pc = rig.host.peer_cold
    stream.stream_all_min = pc.stream_all_min = 64  # what the construction handed both before (the cap)
    pol = StreamAllPolicy(64, frac=0.5, floor=4, grid=4, emit=lambda line: None, q_seed=0.2)  # seed -> threshold 4 <= 12
    stream.policy = pc.policy = pol
    pol.add_target(stream)
    pol.add_target(pc)
    assert pc.stream_all_min <= 12 and stream.stream_all_min <= 12
    rig.forward(12)  # the FIRST prefill round: stream-all from the seed, exact against the dense reference
    rig.close()
    assert pc.stats["pre_assigned"] == pc.L - 1 and pc.stats["fallbacks"] == 0 and pc.stats["pre_assign_mismatch"] == 0
    for r in (1, 2):
        st = rig.peers[r].cold.stats
        assert st["prefetch_hits"] > 0 and st["prefetch_stale"] == 0, (r, st)
        assert "prefetch_hits=0 " not in lines[r][-1]



# ---------------------------------------------------------------------------------------------------------------------
# formb43: few-row cold experts of a routed prefill window go to the CPU part (FORMHP-PREFILL-CPUSPLIT)
# ---------------------------------------------------------------------------------------------------------------------
def test_cpu_split_takes_the_few_row_experts_and_keeps_the_cpu_part_below_the_gpu_side():
    from flliper.srt.layers.moe.formhp_prefill_cpu_split import PrefillCpuSplit

    sp = PrefillCpuSplit(None, cpu_per_expert_us=52.9, cpu_per_row_us=23.5, rates=lambda: (0.103, 0.029, 0.001))
    assert 5 < sp.r_star() < 7  # (103 + 29) us / (23.5 - 1) us per row
    counts = {r: 3 for r in range(20)}  # formb43: ~19.5 cold experts per layer, ~3 rows each
    counts.update({100: 40, 101: 60})  # two heavy ones stream
    cpu, stream, pred = sp.decide(counts)
    assert 100 in stream and 101 in stream and set(cpu) <= set(range(20)) and len(cpu) >= 1
    # the CPU part stays under the remaining GPU side spread over the three cards
    gpu_left = sum((0.103 + 0.029) * 1000 + n for r, n in counts.items() if r in stream)
    assert pred * 1000 <= max(gpu_left / 3.0, sp.cpu_us(3)) + 1e-6
    heavy = {r: 50 for r in range(10)}
    assert sp.decide(heavy)[0] == []  # 50 rows each: streaming wins everywhere


def test_cpu_split_scale_follows_the_measured_wall():
    from flliper.srt.layers.moe.formhp_prefill_cpu_split import PrefillCpuSplit

    def slow(layer, h, s, w):
        import time as _t

        _t.sleep(0.02)
        return torch.zeros(h.shape[0], h.shape[1])

    sp = PrefillCpuSplit(slow, cpu_per_expert_us=50, cpu_per_row_us=20)
    sp.run(0, torch.zeros(4, 8), torch.zeros(4, 2, dtype=torch.int32), torch.zeros(4, 2), 2, 4, pred_ms=0.1)
    # 20 ms measured against 0.1 ms predicted: the CPU is priced up (formhp-smallpf-1030: by at most RATIO_CLIP per window,
    # 0.7 + 0.3 x 2 = 1.3; was 0.7 + 0.3 x 200 -> the bound 8 from one window)
    assert sp.scale > 1.25
    r = sp.take_round()
    assert r["windows"] == 1 and r["cpu_experts"] == 2 and r["cpu_ms"] >= 19 and sp.take_round()["windows"] == 0


@pytest.mark.parametrize("cheap_cpu", [True, False])
def test_routed_window_with_a_cpu_part_stays_exact_and_the_peers_take_less(rig_factory, cheap_cpu):
    import test_formhp_peercold_1026 as pct
    from flliper.srt import formhp_worker_forward as fw
    from flliper.srt.layers.moe.formhp_prefill_cpu_split import PrefillCpuSplit

    rig = rig_factory()
    stream, sh, lines = pct._wire(rig)
    cpu_apply = rig.arenas[TIER_CPU].apply
    calls = []

    def engine(layer, h, slots, w):
        calls.append((layer, int((slots >= 0).sum())))
        return fw.reference_masked_partial(cpu_apply, layer, h.to(torch.float32), slots, w)

    per = 0.001 if cheap_cpu else 1e6
    rig.host.cpu_split = PrefillCpuSplit(engine, cpu_per_expert_us=per, cpu_per_row_us=per, rates=lambda: (0.1, 0.01, 0.0))
    host_lines = []
    rig.host.prefillclock.emit = host_lines.append
    rig.forward(12)  # routed prefill: checked against the dense reference, exactly (CPU part + streamed rest + residents)
    rig.close()
    pc = rig.host.peer_cold
    if cheap_cpu:
        assert calls and all(n > 0 for _l, n in calls)
        assert "cpu_split=windows:" in host_lines[-1]
    else:
        assert not calls and "cpu_split=" not in host_lines[-1]
        assert pc.stats["peer1"] + pc.stats["peer2"] > 0
