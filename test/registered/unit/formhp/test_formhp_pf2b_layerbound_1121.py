# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-layerbound-1121: a stage card computes the MoE of its layers ALONE -- resident experts + the rest streamed host -> device.

21.11.: the card that computes the block streams to ITSELF (h2d), never to the 5090, on the path
the prefill already has. Built before (the design's "Option 1", StageMoeSender): every stage window goes to every other card.

Pinned here, CPU only, on the REAL tier map (ExpertTierMap.classify) and the real masked-id reference: the stage's sum equals the full MoE of the layer
whatever part of it is resident, a layer larger than the cold ring streams in waves, and a layer that is not bound to its card ends BY NAME before a
single expert is computed (never a silently wrong sum).
"""
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from flliper.srt import formhp_pf2b_sender as SD
from flliper.srt.formhp_placement import NO_ROW, NO_SLOT, TIER_CPU, TIER_HOST, TIER_PEER1, TIER_PEER2
from flliper.srt.formhp_worker_forward import reference_masked_partial
from flliper.srt.layers.moe.formhp_tier_map import ExpertTierMap

L, E, H, K, T = 3, 12, 8, 3, 10
ME = TIER_PEER1


def _weights(seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(L, E, H, H, generator=g)


def _tables(resident, *, other=None, rowless=()):
    """Per layer: the experts in ``resident[l]`` live on the stage card (slots in a shuffled order), ``other`` = {(l, e): tier} live on another card,
    the rest on the CPU tier with a host row (shuffled); ``rowless`` = CPU-tier cells WITHOUT a row."""
    other = dict(other or {})
    tier = torch.full((L, E), TIER_CPU, dtype=torch.uint8)
    slot = torch.full((L, E), NO_SLOT, dtype=torch.int16)
    row = torch.full((L, E), NO_ROW, dtype=torch.int32)
    rng = np.random.default_rng(7)
    for l in range(L):
        res = [e for e in resident[l] if (l, e) not in other]
        for s, e in zip(rng.permutation(len(res)).tolist(), res):
            tier[l, e], slot[l, e] = ME, s
        k = 0
        for e in range(E):
            if (l, e) in other:
                tier[l, e], slot[l, e] = other[(l, e)], 40 + e
            elif e not in res and (l, e) not in rowless:
                k += 1
        cold = [e for e in range(E) if e not in res and (l, e) not in other and (l, e) not in rowless]
        for r, e in zip(rng.permutation(len(cold)).tolist(), cold):
            row[l, e] = r
    return tier, slot, row


class _Cold:
    """The cold ring of the card as PeerColdExecutor shows it to the stage: ``stage`` holds a set of host rows, ``apply`` answers the partial of
    exactly those rows (a row it does not hold contributes nothing: ``pos_lut`` -1)."""

    def __init__(self, W, row, ring_max):
        self.W, self.ring_max, self.waves = W, int(ring_max), []
        self.expert_of = {(l, int(row[l, e])): e for l in range(L) for e in range(E) if int(row[l, e]) != NO_ROW}

    def stage(self, layer, rows):
        assert 0 < len(rows) <= self.ring_max, "a wave larger than the ring"
        self.waves.append((int(layer), tuple(rows)))
        return int(layer), set(int(r) for r in rows)

    def apply(self, staged, h, cpu_slots, cpu_w):
        layer, rows = staged
        keep = torch.zeros_like(cpu_slots, dtype=torch.bool)
        for r in rows:
            keep |= cpu_slots == r
        slots = torch.where(keep, cpu_slots, torch.full_like(cpu_slots, -1))
        return reference_masked_partial(lambda l, r, x: x @ self.W[l, self.expert_of[(l, r)]].T, layer, h, slots, cpu_w)


def _rig(resident, *, ring_max=3, other=None, rowless=(), cold=True, layers=None, shared=True):
    W = _weights()
    tier, slot, row = _tables(resident, other=other, rowless=rowless)
    tm = ExpertTierMap(tier, slot, row, device="cpu")
    expert_at = {(l, int(slot[l, e])): e for l in range(L) for e in range(E) if int(tier[l, e]) == ME}
    calls = {"experts": 0}

    def experts(layer, h, slots, weights):
        calls["experts"] += 1
        return reference_masked_partial(lambda l, s, x: x @ W[l, expert_at[(l, s)]].T, layer, h, slots, weights)

    ring = _Cold(W, row, ring_max) if cold else None
    rt = SimpleNamespace(tier_map=tm, my_tier=ME, device=torch.device("cpu"), experts=experts, cold=ring)
    g = torch.Generator().manual_seed(3)
    ids = torch.stack([torch.randperm(E, generator=g)[:K] for _ in range(T)])
    w = torch.rand(T, K, generator=g)
    h = torch.randn(T, H, generator=g)
    sh = torch.randn(T, H, generator=g) if shared else None
    n_census = {"n": 0}
    census = SD.peer_layer_census(rt)

    def counted(layer):
        n_census["n"] += 1
        return census(layer)

    st = SD.StageMoeLocal(1, census=counted, parts=SD.peer_local_parts(rt), hidden=H, route_fn=lambda mlp, hh, fb: (ids, w),
                          shared_fn=lambda mlp, hh: sh, layers=layers, card="3080a", episode=4)
    return SimpleNamespace(st=st, W=W, ids=ids, w=w, h=h, sh=sh, ring=ring, calls=calls, n_census=n_census, row=row, tier=tier)


def _full(r, layer):
    out = torch.zeros(T, H)
    for t in range(T):
        for j in range(K):
            out[t] += r.w[t, j] * (r.h[t] @ r.W[layer, int(r.ids[t, j])].T)
    return out + (r.sh if r.sh is not None else 0)


RES = {0: list(range(7)), 1: list(range(3, 12)), 2: [0, 5, 11]}        # 7 / 9 / 3 of 12 experts resident, the rest streamed


@pytest.mark.parametrize("layer", range(L))
@pytest.mark.parametrize("ring_max", [1, 3, 64])
def test_the_stage_alone_computes_the_full_moe_of_its_layer_whatever_part_is_resident(layer, ring_max):
    r = _rig(RES, ring_max=ring_max)
    y = r.st.moe(None, r.h, None, layer)
    assert y.dtype == r.h.dtype and torch.allclose(y, _full(r, layer), atol=1e-4)
    n_cold = E - len(RES[layer])
    waves = [w for w in r.ring.waves if w[0] == layer]
    assert sorted(x for _l, rows in waves for x in rows) == list(range(n_cold)), "every host row of the layer streams exactly once per window"
    assert len(waves) == -(-n_cold // ring_max) and all(len(rows) <= ring_max for _l, rows in waves)


def test_a_layer_that_is_all_resident_touches_no_ring_and_no_other_card():
    r = _rig({l: list(range(E)) for l in range(L)}, cold=False)
    for l in range(L):
        assert torch.allclose(r.st.moe(None, r.h, None, l), _full(r, l), atol=1e-4)
    assert r.st.seats == () and r.st.frame_bad() == 0 and r.st.c["streamed"] == 0 and r.st.c["resident"] == L * E


def test_the_streamed_share_is_part_of_the_sum_dropping_it_is_seen():
    """MUTANT: a parts function that forgets the cold share (the resident experts alone) does not give the layer's MoE."""
    r = _rig(RES)
    real = r.st.parts
    r.st.parts = lambda *a: (real(*a)[0], None)
    assert not torch.allclose(r.st.moe(None, r.h, None, 2), _full(r, 2), atol=1e-4)


def test_an_expert_on_another_card_ends_the_layer_by_name_before_anything_is_computed():
    r = _rig(RES, other={(1, 5): TIER_HOST, (1, 9): TIER_PEER2})
    with pytest.raises(SD.StageLayerUnbound) as ei:
        r.st.moe(None, r.h, None, 1)
    msg = str(ei.value)
    assert "layer 1" in msg and "2 of its experts" in msg and "expert 5" in msg and "card=3080a" in msg and "episode=4" in msg
    assert r.calls["experts"] == 0 and r.ring.waves == []
    assert torch.allclose(r.st.moe(None, r.h, None, 0), _full(r, 0), atol=1e-4)        # the other layers of the stage are bound


def test_an_expert_to_stream_without_a_host_row_is_unbound_too():
    r = _rig(RES, rowless={(2, 7)})
    with pytest.raises(SD.StageLayerUnbound) as ei:
        r.st.moe(None, r.h, None, 2)
    assert "expert 7" in str(ei.value) and f"tier code {TIER_CPU}" in str(ei.value)


def test_a_layer_outside_the_cards_stage_is_refused_by_name():
    r = _rig(RES, layers=[0, 1])
    assert torch.allclose(r.st.moe(None, r.h, None, 1), _full(r, 1), atol=1e-4)
    with pytest.raises(SD.StageLayerUnbound) as ei:
        r.st.moe(None, r.h, None, 2)
    assert "layer 2 is not a layer of this card's stage" in str(ei.value)


def test_rows_to_stream_on_a_card_without_a_cold_ring_end_by_name():
    r = _rig(RES, cold=False)
    with pytest.raises(SD.StageLayerUnbound) as ei:
        r.st.moe(None, r.h, None, 0)
    assert "no cold ring" in str(ei.value)


def test_the_placement_is_read_once_per_layer_and_episode_and_again_after_reset():
    r = _rig(RES)
    for _ in range(3):
        r.st.moe(None, r.h, None, 0)
        r.st.moe(None, r.h, None, 1)
    assert r.n_census["n"] == 2 and r.st.c["windows"] == 6 and r.st.c["rows"] == 6 * T and r.st.c["layers"] == 2
    assert r.st.c["resident"] == 7 + 9 and r.st.c["streamed"] == 5 + 3
    line = r.st.line(4)
    assert line.startswith("FORMHP-PF2B-LAYERBOUND card=3080a episode=4 windows=6") and "owners=[]" in line and "streamed=8" in line
    r.st.reset()
    r.st.moe(None, r.h, None, 0)
    assert r.n_census["n"] == 3 and r.st.c["windows"] == 1


def test_an_empty_window_is_returned_untouched():
    r = _rig(RES)
    empty = r.h[:0]
    assert r.st.moe(None, empty, None, 0) is empty and r.n_census["n"] == 0


def test_layer_census_is_plain_arithmetic_over_one_row_of_the_tables():
    tier = np.array([ME, TIER_CPU, TIER_HOST, ME, TIER_CPU, TIER_CPU], np.uint8)
    row = np.array([NO_ROW, 4, NO_ROW, NO_ROW, 1, NO_ROW], np.int32)
    own, rows, foreign = SD.layer_census(tier, row, ME, TIER_CPU, NO_ROW)
    assert own == 2 and rows == [1, 4] and foreign == [(2, TIER_HOST), (5, TIER_CPU)]
    assert SD.layer_census(np.full(4, ME, np.uint8), np.full(4, NO_ROW, np.int32), ME, TIER_CPU, NO_ROW) == (4, [], [])
