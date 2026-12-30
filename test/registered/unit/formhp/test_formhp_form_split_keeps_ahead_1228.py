"""ds41-1228: a layer with an expert in the form ring keeps the waves that were brought ahead for it.

The cold stream takes a layer's experts that lie in the form ring from their records and the rest from the CPU rows (formhp-coldsplit-1128). The rest was cut into waves of its own, none of them was a wave
brought ahead, and all of the layer's other experts came over the link again while the card stood: five layers a pass on the 422B (nacht73), 35 to 59 ms each (nacht74).

  * whole layers through the stream, with some of their experts in the ring: every sum right, every lookup served once, no wave copied twice;
  * a layer larger than the ring (the wave path) the same;
  * without a wave ahead (a round's first layer) the rest is cut as before.
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest
import torch

import test_formhp_coldgroup_1031 as G
from flliper.srt.layers.moe import formhp_cold_stream as CS
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

WAVE = 2


def _with_ring(monkeypatch, cs, arenas, ring):
    """The form ring holds ``ring[layer]`` (rows): what ``_form_ring_part`` does with them, their records stood in for by the arena rows. -> the lookups it served, by layer."""
    monkeypatch.setattr(CS, "FORM_SOURCE", {"store": object()})
    monkeypatch.setattr(CS, "form_stream_on", lambda: True)
    monkeypatch.setattr(cs, "_form_pieces", lambda *_a: 0)
    served = {}

    def part(layer, rows, W, pos, h, weights, out, cur, sg_all, sd_all):
        ia = [i for i, r in enumerate(rows) if r in ring.get(layer, ())]
        if not ia:
            return None
        mine = torch.isin(pos, torch.tensor(ia))
        out += G.reference(arenas[layer], h, torch.where(mine, pos, torch.full_like(pos, -1)), weights)        # (every expert is cold here: a row's position is its number)
        served[layer] = int(mine.sum())
        return cs._form_rest(layer, rows, ia, [i for i in range(len(rows)) if i not in ia], W, pos, h, weights, out, cur, sg_all, sd_all, ran=True)

    monkeypatch.setattr(cs, "_form_ring_part", part)
    return served


@pytest.mark.parametrize("ring_slots,grouped", [(12, True), (8, False)])
def test_what_was_brought_ahead_is_used(monkeypatch, ring_slots, grouped):
    arenas, cs = G._cs(ring_slots=ring_slots, wave=WAVE)          # five waves a layer: six groups take them, four do not
    lanes = []
    real = cs.tier_fn
    cs.tier_fn = lambda block, h, slots, w: lanes.append(int((slots >= 0).sum())) or real(block, h, slots, w)
    ring = {1: {3}, 2: {0, 9}, 3: {4, 5, 6}}
    served = _with_ring(monkeypatch, cs, arenas, ring)
    plain = G._cs(ring_slots=ring_slots, wave=WAVE)[1]
    for layer in range(4):
        h, slots, w = G.window(10 + layer)
        lanes.clear()
        before, hits, had = cs._iss_n["miss_waves"], cs.stats["prefetch_hits"], [a[0] for a in cs._ahead.get(layer, ())]
        got = cs(layer, h, slots, w)
        plain(layer, h, slots, w)
        assert torch.allclose(got, G.reference(arenas[layer], h, slots, w), rtol=1e-6, atol=1e-4), layer
        assert sum(lanes) + served.get(layer, 0) == int((slots >= 0).sum()), "every lookup once"
        assert cs.stats["prefetch_hits"] - hits == len(had) and cs._iss_n["miss_waves"] - before == 5 - len(had), (layer, had)
        cs.pump(capped=False), plain.pump(capped=False)
    assert set(served) == set(ring) and (cs.stats["grouped_calls"] > 0) is grouped
    assert cs.stats["prefetch_hits"] == plain.stats["prefetch_hits"] and cs._iss_n["miss_waves"] == plain._iss_n["miss_waves"], "as many as without a ring"
    assert cs._iss_n["miss_waves"] == (5 if grouped else 5 + 3)


def test_nothing_ahead_the_rest_is_cut_as_before(monkeypatch):
    arenas, cs = G._cs(ring_slots=12, wave=WAVE, layers=1)
    served = _with_ring(monkeypatch, cs, arenas, {0: {0, 1, 2}})
    h, slots, w = G.window(3)
    got = cs(0, h, slots, w)
    assert torch.allclose(got, G.reference(arenas[0], h, slots, w), rtol=1e-6, atol=1e-4) and served
    assert cs.stats["experts"] == 7 and cs._iss_n["miss_waves"] == 4          # seven rows left: four waves, the ring's three are not loaded
