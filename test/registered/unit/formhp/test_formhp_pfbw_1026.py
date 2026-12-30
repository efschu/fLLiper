# SPDX-License-Identifier: Apache-2.0
"""formhp-pfbw-1026: prefill link rate / overlap (formb45 + formb46).

Pinned here (CPU only, one file, plain pytest, never -n):
  * the stream-all ring spans LAYERS (Basalt prefill.cpp 1655-1657, 1720-1747, ring 256 / 384 slots): the prefetch walks layer + 1,
    layer + 2, ... until every group holds an unconsumed copy; outputs stay exact; a later layer's prefetch whose group an
    on-demand copy needs is dropped (counted) and copied again; the depth grows with the chunk; the plan books it;
  * a stream-all window gives every live cold row to the host card (Basalt: a streamed chunk's peer computes only what it holds);
    the routed split is unchanged;
  * the no-sync prefill window counts the router ids without torch.bincount (two device->host reads on CUDA);
  * FORMHP-PREFILLBW: gbps per card and the copy / convert / wait shares.
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))

from flliper.srt.layers.moe import formhp_cold_stream as CS
from flliper.srt.layers.moe import formhp_peer_cold as PC
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")


# ---------------------------------------------------------------------------------------------------------------------
# the ring's depth
# ---------------------------------------------------------------------------------------------------------------------
def test_ring_depth_is_basalts_and_grows_with_the_chunk():
    g = CS.ring_groups_for
    assert g(64, 32, 256, 384) == 2 and g(1535, 32, 256, 384) == 2  # small chunks: the two-wave ring
    assert g(2304, 32, 256, 384) == 4 and g(4096, 32, 256, 384) == 8  # 256 slots from 4096 rows on
    assert g(9920, 32, 256, 384) == 8 and g(16384, 32, 256, 384) == 12  # kPrefillRingDeep from kDeepRingTokens
    assert g(100000, 32, 64, None) == 2 and g(100000, 32, 0, 0) == 2  # never below two groups


def test_plan_books_the_ring_beyond_the_two_wave_one(monkeypatch):
    from flliper.srt import formhp_chunk_fit as F
    from flliper.srt import formhp_plan as P

    assert P.cold_ring_extra_mib(1024) == 0.0
    assert P.cold_ring_extra_mib(4096) == pytest.approx(6 * 32 * P.EXPERT_LAYER_BYTES / 2**20)
    assert P.cold_ring_extra_mib(16384) == pytest.approx(10 * 32 * P.EXPERT_LAYER_BYTES / 2**20)
    with_ring = F.plan_need_bytes(4096)
    monkeypatch.setenv("FLLIPER_FORMHP_COLD_STREAM_RING", "0")
    assert P.cold_ring_extra_mib(4096) == 0.0
    assert with_ring - F.plan_need_bytes(4096) == pytest.approx(6 * 32 * P.EXPERT_LAYER_BYTES, abs=2 << 20)


# ---------------------------------------------------------------------------------------------------------------------
# the cross-layer ring (CPU: copies run synchronously, the ordering logic is the same)
# ---------------------------------------------------------------------------------------------------------------------
def _cs(layers=4, wave=2, ring_slots=12, prefetch=True):
    import test_formhp_prefill_stream_1026 as p1

    arenas = {l: [p1.expert(100 * l + 10 * i + 1) for i in range(p1.E)] for l in range(layers)}
    cs = CS.GpuStreamColdWave(arenas, device="cpu", wave=wave, stream_all_min=1, sub_chunk_rows=8,
                              tier_fn=p1.marlin_dense_tier_fn, pin=False, prefetch=prefetch, ring_slots=ring_slots)
    cs.ring_rows_per_group = 1  # the test's 12-row windows take the full depth
    return p1, arenas, cs


def test_ring_prefetches_across_layers_and_stays_exact(monkeypatch):
    # Package G (formhp-coldgroup-nvfp4-1104) defaulted the NVFP4 converter to grouped; THIS test pins the ring WAVE structure
    # (waves per layer, prefetch hits, bit-identity across ring states) -- its subject is explicitly the wave form (A/B off).
    monkeypatch.setenv("FLLIPER_FORMHP_COLD_GROUPED_NVFP4", "0")
    p1, arenas, cs = _cs()
    _p, _a, ref = _cs(prefetch=False)
    live = {l: list(range(0, p1.E, 1)) for l in arenas}  # 10 rows a layer = 5 waves of 2; ring = 6 groups
    cs.live_rows = lambda layer: live[layer]
    ref.live_rows = cs.live_rows
    for layer in range(4):
        h, slots, w = p1.window(20 + layer)
        got = cs(layer, h, slots, w)
        assert torch.equal(got, ref(layer, h, slots, w))
        p1.assert_near(got, p1.dense_reference(arenas[layer], h, slots, w))
        if layer == 0:  # layer 1's five waves AND layer 2's first wave are in flight (6 groups)
            assert len(cs._ahead[1]) == 5 and len(cs._ahead[2]) == 1 and len(cs._ring) == 6
    # layers 1..3 found every wave copied (15 hits); the last layer queues nothing
    assert cs.stats["prefetch_hits"] == 15 and cs.stats["prefetch_dropped"] == 0
    assert not cs._ahead
    cs.end_round()
    assert cs._ring is None and cs._pf_cursor is None


def test_a_stale_later_prefetch_is_dropped_and_copied_again_exactly():
    p1, arenas, cs = _cs(ring_slots=16)  # 8 groups: layer 1 (5 waves) + 3 waves of layer 2 in flight after layer 0
    live = {l: list(range(p1.E)) for l in arenas}
    cs.live_rows = lambda layer: live[layer]
    h, slots, w = p1.window(30)
    cs(0, h, slots, w)
    assert len(cs._ahead[1]) == 5 and len(cs._ahead[2]) == 3
    live[1] = [0, 2, 4, 6, 8, 9]  # layer 1's rows changed (a swap): its prefetch is stale, on-demand copies need groups
    h, slots, w = p1.window(31)
    slots = torch.where(slots >= 0, torch.tensor(live[1])[slots.clamp(min=0) % len(live[1])], slots).to(torch.int32)
    got = cs(1, h, slots, w)
    p1.assert_near(got, p1.dense_reference(arenas[1], h, slots, w))
    assert cs.stats["prefetch_dropped"] >= 1  # layer 2's queued waves gave their groups back ...
    h, slots, w = p1.window(32)
    got = cs(2, h, slots, w)  # ... and were copied again in order: exact
    p1.assert_near(got, p1.dense_reference(arenas[2], h, slots, w))


# ---------------------------------------------------------------------------------------------------------------------
# a stream-all window is the host card's alone
# ---------------------------------------------------------------------------------------------------------------------
def test_stream_all_window_gives_every_live_row_to_the_host_routed_split_unchanged():
    sh = PC.create_local({"layers": 3, "rows": 10, "gu_shape": (1,), "down_shape": (1,), "size": 4 << 20, "expert_bytes": 128})
    sh.offs[:] = 0
    pc = PC.HostPeerCold(sh, layers=3, stream_all_min=16)
    pc.stream_all_host_only = True  # this test exercises the host-only split (FLLIPER_FORMHP_STREAM_ALL_HOST_ONLY=1; default 0 since formb49)

    class _E:
        sg = su = sd = 1.0

    arena = [_E() for _ in range(10)]
    pc.live_rows = lambda layer: [1, 3, 4, 8]
    slots = torch.full((32, 2), -1, dtype=torch.int32)
    host = pc.assign(0, 100, slots, arena, 32, stream=True, n_cold=-1)
    assert host == [1, 3, 4, 8] or sorted(host) == [1, 3, 4, 8]
    assert set(np.flatnonzero(sh.owners[0, 1:] >= 0).tolist()) == {1, 3, 4, 8}
    assert not np.any(sh.owners[0, 1:] == PC.CARD_P1) and not np.any(sh.owners[0, 1:] == PC.CARD_P2)
    assert sorted(pc.predict(1, 10, 32)) == [1, 3, 4, 8]
    # a routed window (counts known) is still split over the three cards
    routed = torch.tensor([[r, -1] for r in range(8)], dtype=torch.int32)
    host_r = pc.assign(2, 102, routed, arena, 8, stream=True, n_cold=8)
    assert len(host_r) < 8 and np.any(sh.owners[2, 1:] == PC.CARD_P1)


def test_env_switch_restores_the_three_card_stream_all_split(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_STREAM_ALL_HOST_ONLY", "0")
    sh = PC.create_local({"layers": 1, "rows": 6, "gu_shape": (1,), "down_shape": (1,), "size": 4 << 20, "expert_bytes": 128})
    assert PC.HostPeerCold(sh, layers=1, stream_all_min=16).stream_all_host_only is False


# ---------------------------------------------------------------------------------------------------------------------
# no device->host read in the no-sync window's id counts
# ---------------------------------------------------------------------------------------------------------------------
def test_index_add_counts_equal_bincount():
    ids = torch.randint(0, 512, (4096, 10), dtype=torch.int32)
    flat = ids.reshape(-1).long().clamp(0, 511)
    c = torch.zeros(512, dtype=torch.int64)
    c.index_add_(0, flat, torch.ones_like(flat))
    assert torch.equal(c, torch.bincount(flat, minlength=512))


def test_no_sync_window_never_calls_bincount():
    import inspect

    from flliper.srt import formhp_worker_forward as fw

    # the window's body moved to _window_body (_window is a thin wrapper since 5671a9f52 / S5e): the pin follows the code
    src = inspect.getsource(fw.FormhpHostRuntime._window_body)
    body = src[src.index("elif nosync:"): src.index("else:", src.index("elif nosync:"))]
    assert "torch.bincount(" not in body and "index_add_" in body


# ---------------------------------------------------------------------------------------------------------------------
# FORMHP-PREFILLBW
# ---------------------------------------------------------------------------------------------------------------------
def test_bandwidth_line_rates_and_shares():
    ln = CS.bandwidth_line(rank=1, card="peer1", tokens=9920, wall_ms=2600.0, copy_bytes=int(3.4e9), copy_ms=340.0,
                           convert_ms=39.0, compute_ms=182.0, wait_copy_ms=26.0, resident_ms=479.0, idle_ms=1830.0)
    assert ln.startswith("FORMHP-PREFILLBW rank=1 card=peer1 tokens=9920 wall_ms=2600.0 ")
    assert " gbps=10.0 " in ln and " copy_pct=13 " in ln and " wait_copy_pct=1 " in ln and " idle_pct=70 " in ln


def test_host_clock_emits_the_bw_line_with_all_cards_on_the_uplink():
    got = []
    clk = CS.PrefillClock(rank=0, emit=lambda s: None)
    clk.emit_bw = got.append
    clk.begin_window(7, 9920)
    clk.add("collect", 1000.0)
    clk.note_cold("gpu", 5600, int(14.8e9))
    clk.peer_bytes = int(6.3e9)
    clk.note_branch(True)
    clk.note_branch(False)
    clk.add_host("issue", 12.5)
    clk.end_window({"cold_h2d": 650.0, "cold_wait": 40.0, "cold_convert": 78.0, "cold_compute": 330.0})
    assert len(got) == 1 and got[0].startswith("FORMHP-PREFILLBW rank=0 card=host tokens=9920 ")
    assert " gbps=22.8 " in got[0] and "peers_gib=5.87 " in got[0] and "uplink_gbps=31.5 " in got[0]
    assert "host_late=1 peer_late=1 " in got[0] and "issue_ms=12.5 " in got[0] and " wait_copy_ms=40.0 " in got[0]


def test_a_deep_ring_that_does_not_fit_runs_with_half_its_groups_exactly(monkeypatch):
    # Package G: the ring-short fall-back is a WAVE-path property -- pin the subject on the A/B off form
    monkeypatch.setenv("FLLIPER_FORMHP_COLD_GROUPED_NVFP4", "0")
    p1, arenas, cs = _cs()
    live = {l: list(range(p1.E)) for l in arenas}
    cs.live_rows = lambda layer: live[layer]
    real_empty = torch.empty
    n = {"calls": 0}

    def empty(*a, **kw):
        n["calls"] += 1
        if n["calls"] == 5:  # the third group of the six-group ring: the card lacks it
            raise torch.OutOfMemoryError("test")
        return real_empty(*a, **kw)

    monkeypatch.setattr(CS.torch, "empty", empty)
    for layer in range(3):
        h, slots, w = p1.window(40 + layer)
        got = cs(layer, h, slots, w)
        p1.assert_near(got, p1.dense_reference(arenas[layer], h, slots, w))
    # formhp-vramnext-1111: the groups are halved until the ring fits (six -> three here), never below two; named once, kept for the round
    assert cs.stats["ring_short"] == 1 and len(cs._ring) == 3
    cs.end_round()
    assert cs._ring_short is False
