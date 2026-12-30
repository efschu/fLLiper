# SPDX-License-Identifier: Apache-2.0
"""FLLIPER_FORMHP_COLD_STREAM_RING and _INFLIGHT in the switch file: the ring of the streamed experts has the size that stands there at a layer's window, so many copies run ahead as stand there, the experts' sums are
the same with every number, and the plan and the price of a pass reckon with the ring's."""
from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch

from flliper.srt import formhp_chunk_fit as CF
from flliper.srt import formhp_pass_price as P
from flliper.srt import formhp_pf2b_switches as SW
from flliper.srt import formhp_plan as FP
from flliper.srt.layers.moe import formhp_cold_stream as CS
from flliper.test.ci.ci_register import register_cpu_ci
from test_formhp_pfbw_1026 import _cs

register_cpu_ci(est_time=20, suite="base-a-test-cpu")
MIB = 1 << 20
RING, DEEP, AHEAD = "FLLIPER_FORMHP_COLD_STREAM_RING", "FLLIPER_FORMHP_COLD_STREAM_RING_DEEP", "FLLIPER_FORMHP_COLD_STREAM_INFLIGHT"


@pytest.fixture(autouse=True)
def start(monkeypatch):
    """The 422B's start: 96 slots for every width, three waves of 32."""
    monkeypatch.setenv(RING, "96")
    monkeypatch.setenv(DEEP, "96")
    monkeypatch.setenv("FLLIPER_FORMHP_COLD_STREAM", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_COLD_STREAM_WAVE", "32")
    monkeypatch.setenv("FLLIPER_FORMHP_COLD_GROUPED_NVFP4", "0")
    P.reset()
    yield
    P.reset()


def test_the_servers_stream_takes_the_size_that_stands_there_now(monkeypatch):
    p1, arenas, _x = _cs()
    monkeypatch.setenv("FLLIPER_FORMHP_COLD_STREAM_PIN", "0")
    cs = CS.cold_stream_from_env(arenas, device="cpu", tier_fn=p1.marlin_dense_tier_fn)
    assert cs.wave == 32 and [cs.ring_groups(t) for t in (512, 1024, 2048, 4096, 16384)] == [2, 2, 3, 3, 3]
    monkeypatch.setenv(RING, "128")
    assert [cs.ring_groups(t) for t in (1024, 2048, 4096, 16383, 16384)] == [2, 4, 4, 4, 3]                       # (the deep one is a number of its own)
    monkeypatch.setenv(DEEP, "0")
    assert cs.ring_groups(16384) == 4                                                                          # 0 = as the first
    monkeypatch.setenv(RING, "0")
    assert cs.ring_groups(4096) == 2                                                                           # 0 = two waves
    monkeypatch.setenv(RING, "256")
    assert cs.ring_groups(2048) == 4 and cs.ring_groups(8192) == 8                                             # a window's rows bound it as before


def test_a_stream_made_with_a_size_of_its_own_keeps_it(monkeypatch):
    _p1, _arenas, cs = _cs(ring_slots=12)
    monkeypatch.setenv(RING, "4")
    assert not cs.ring_live and cs.ring_groups(12) == 6


def test_the_sums_are_the_same_while_the_size_is_turned_between_layers(monkeypatch):
    """Down and up again in the middle of a pass: the copies queued ahead go, the ring is made anew, every layer's experts are right."""
    p1, arenas, cs = _cs(layers=6)
    _p, _a, ref = _cs(layers=6, prefetch=False)
    cs.ring_live = True
    cs.live_rows = ref.live_rows = lambda layer: list(range(p1.E))
    seen = []
    for layer, slots_now in enumerate(("12", "12", "4", "4", "16", "16")):
        monkeypatch.setenv(RING, slots_now)
        monkeypatch.setenv(DEEP, "0")
        h, slots, w = p1.window(40 + layer)
        got = cs(layer, h, slots, w)
        assert torch.equal(got, ref(layer, h, slots, w))
        p1.assert_near(got, p1.dense_reference(arenas[layer], h, slots, w))
        seen.append(None if cs._ring is None else len(cs._ring))
    assert seen[:5] == [6, 6, 2, 2, 8] and cs.stats["prefetch_hits"] > 0
    cs.end_round()
    assert cs._ring is None and not cs._ahead


@pytest.mark.parametrize("live", [True, False])
def test_as_many_copies_run_ahead_as_stand_there(monkeypatch, live):
    p1, arenas, cs = _cs(layers=4)
    _p, _a, ref = _cs(layers=4, prefetch=False)
    cs.ring_live = live
    cs.inflight_cap_experts = 2                                                                                # one wave of 2: what an object of its own has
    cs.live_rows = ref.live_rows = lambda layer: list(range(p1.E))
    monkeypatch.setattr(cs, "_inflight_waves", lambda: sum(len(v) for v in cs._ahead.values()))              # (a copy on the CPU is through at once: each counts as on its way)
    monkeypatch.setenv(RING, "12")
    monkeypatch.setenv(DEEP, "0")
    ahead = lambda: sum(len(v) for v in cs._ahead.values())  # noqa: E731
    monkeypatch.setenv(AHEAD, "2")
    h, slots, w = p1.window(20)
    torch.testing.assert_close(cs(0, h, slots, w), ref(0, h, slots, w), rtol=1e-5, atol=1e-4)
    assert ahead() == 1 and cs.pump() == 0
    monkeypatch.setenv(AHEAD, "6")
    assert cs.pump() == (2 if live else 0) and ahead() == (3 if live else 1)
    monkeypatch.setenv(AHEAD, "0")
    assert cs.pump() == (3 if live else 0) and ahead() == (6 if live else 1)                                   # 0 = all six groups
    for layer in (1, 2, 3):
        h, slots, w = p1.window(20 + layer)
        torch.testing.assert_close(cs(layer, h, slots, w), ref(layer, h, slots, w), rtol=1e-5, atol=1e-4)
    cs.end_round()


def test_plan_and_width_reckon_with_the_size_that_stands_there(monkeypatch):
    slot = FP.expert_layer_bytes()
    small = CF._ring_geometry_uncapped(4096)
    assert small == 96 * slot
    monkeypatch.setenv(RING, "128")
    assert CF._ring_geometry_uncapped(4096) == 128 * slot
    assert CF._price_env_sig() != () and FP.cold_ring_extra_mib(4096) == pytest.approx(2 * 32 * slot / MIB)
    assert {RING, DEEP, AHEAD} <= set(SW.NAMES)


def test_the_price_keeps_the_passes_of_each_size_apart(monkeypatch):
    monkeypatch.setattr(FP, "model_profile", lambda: {"pass_saturates": True})
    policy = CS.StreamAllPolicy(6144, priced=False, explore=False, emit=lambda line: None)
    policy.threshold = 1792
    monkeypatch.setattr(CS, "ACTIVE_POLICY", [policy])
    of = lambda rows, before=0: P.price(rows, before * MIB) / MIB  # noqa: E731
    assert of(3000, before=700) == 700, "a start whose switches nobody turned has the price it had"
    for rows, mib in ((4096, 1660), (2100, 1500), (3000, 1580), (5000, 1790)):
        assert P.note(rows, 0, mib * MIB, 0, 0, mode="stream_all")
    at96 = of(3000)
    assert 1500 < at96 < 1700
    monkeypatch.setenv(RING, "128")
    more = 32 * FP.expert_layer_bytes() / MIB
    assert of(3000) == pytest.approx(P.DEAR[0] + P.DEAR[1] * 3000 + more, abs=1), "the first pass with a larger ring: what the dearest passes took, and the wave more"
    assert P.note(3000, 0, 1900 * MIB, 0, 0, mode="stream_all") and of(3000, before=9000) == pytest.approx(1900, abs=1), "then what it took"
    monkeypatch.setenv(RING, "64")
    assert of(3000) == pytest.approx(P.DEAR[0] + P.DEAR[1] * 3000, abs=1), "a smaller one is not cheaper before somebody has seen it"
    monkeypatch.setenv(RING, "96")
    assert of(3000) == at96
