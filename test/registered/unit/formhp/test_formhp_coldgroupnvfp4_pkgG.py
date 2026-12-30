# SPDX-License-Identifier: Apache-2.0
"""formhp-coldgroup-nvfp4-1104 (package G, + §5): the grouped layer call for NVFP4.

Finding (230bu / boot b1c70c41c, FORMHP-COLDISSUE rank=0): the wave path costs 0.12-0.20 ms of rank 0's HOST THREAD per cold
expert (wave_ms 831 ms at 8k, 1193 ms at 16k = 36-38 % of the critical path) because every 32-expert wave converts AND runs the
tier call per sub-chunk on its own. NVFP4 rides the ring's GROUPED layer call now: gather the layer's used ring slices + their
row scales, ONE convert over that batch, ONE tier call per sub-chunk over all the layer's cold experts (packed slot ids).

Pinned here (CPU only, one file, plain pytest, never -n):
  * grouped == per-wave == reference, within tolerance (same bytes, same tier math; the per-token sum follows the one call's
    slot order -- a computation order, rule 04.11); ONE convert + ceil(T/sub_chunk) tier calls per layer instead of per wave;
  * the scales land on THEIR expert's slot: per-row scales all distinct, grouped result must equal the reference
    (mutant "slice/scale offset by one" turns this red -- the Gefahrrichtung falscher Experte / falsche Zeilen);
  * a layer larger than the ring keeps the wave path, counted, exact (scales still land);
  * the master switch off (grouped=False) runs the wave path;
  * the copy-ahead pool (`picked`) is crossed on the grouped copies too (never re-copied from host);
  * the NVFP4 gate: env FLLIPER_FORMHP_COLD_GROUPED_NVFP4 default ON -> cold_convert() carries grouped + grouped_scales,
    0 -> the raw ggml_gate_up_to_marlin_gpu (no grouped attrs); the expfmt entry wrapper passes both attrs through.
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))

from flliper.srt.layers.moe import formhp_cold_stream as CS
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

E, H, K = 10, 6, 2
LAYERS, WAVE, RING = 4, 2, 12       # 6 groups of 2: a 10-row layer = 5 waves fits
calls = {"convert": 0, "tier": 0}


class _Row:
    """A byte row with its OWN global scales (the NVFP4 shape: ggml bytes + fp32 globals per projection)."""

    def __init__(self, seed):
        g = torch.Generator().manual_seed(seed)
        self.gu = torch.randint(0, 255, (4, 3), generator=g, dtype=torch.uint8)
        self.down = torch.randint(0, 255, (2, 3), generator=g, dtype=torch.uint8)
        r = float(seed % 97)
        self.sg = 1.0 + 0.07 * r
        self.su = self.sg                      # Marlin carries one w13 global (the gate's)
        self.sd = 0.5 + 0.13 * r


def _val(gu, down):
    return gu.float().flatten(1).sum(1) + 2.0 * down.float().flatten(1).sum(1)


def nvfp4_like_convert(w13, w2, gs13, gs2, *, block=None):
    calls["convert"] += 1
    assert gs13 is not None and gs2 is not None, "a scale-consuming grouped converter must be handed the scales"
    return (w13, w2, gs13, gs2)


nvfp4_like_convert.grouped = True
nvfp4_like_convert.grouped_scales = True


def tier_fn(block, h, slots, w):
    calls["tier"] += 1
    w13, w2, gs13, gs2 = block
    v = _val(w13, w2) * (1.0 + gs13) + gs2
    s = slots.to(torch.int64)
    lane = torch.where(s >= 0, v[s.clamp(min=0)], torch.zeros((), dtype=torch.float32))
    return (w.float() * lane).sum(1, keepdim=True) * h.float()


def reference(rows, h, slots, w):
    v = torch.stack([_val(r.gu[None], r.down[None])[0] * (1.0 + r.sg) + r.sd for r in rows])
    s = slots.to(torch.int64)
    lane = torch.where(s >= 0, v[s.clamp(min=0)], torch.zeros((), dtype=torch.float32))
    return (w.float() * lane).sum(1, keepdim=True) * h.float()


def window(seed, T=12):
    g = torch.Generator().manual_seed(seed)
    slots = torch.randint(-1, E, (T, K), generator=g, dtype=torch.int32)
    w = torch.where(slots >= 0, torch.rand(T, K, generator=g), torch.zeros(T, K))
    return torch.randn(T, H, generator=g), slots, w


def _cs(grouped=True, convert=nvfp4_like_convert, ring_slots=RING):
    arenas = {l: [_Row(100 * l + i) for i in range(E)] for l in range(LAYERS)}
    cs = CS.GpuStreamColdWave(arenas, device="cpu", wave=WAVE, stream_all_min=1, sub_chunk_rows=8, convert=convert,
                              tier_fn=tier_fn, pin=False, prefetch=True, ring_slots=ring_slots, grouped=grouped)
    cs.ring_rows_per_group = 1
    cs.live_rows = lambda layer: list(range(E))
    return arenas, cs


def _run(cs, arenas, seed0=10):
    outs = []
    for layer in range(LAYERS):
        h, slots, w = window(seed0 + layer)
        got = cs(layer, h, slots, w)
        assert torch.allclose(got, reference(arenas[layer], h, slots, w), rtol=1e-6, atol=1e-4)
        outs.append(got)
    return outs


def test_grouped_nvfp4_is_one_convert_one_tier_per_layer_and_exact():
    arenas, cs = _cs()
    assert cs.grouped and cs.grouped_scales
    calls.update(convert=0, tier=0)
    _run(cs, arenas)
    assert cs.stats["grouped_calls"] == LAYERS and cs.stats["grouped_fallback"] == 0
    assert calls["convert"] == LAYERS and calls["tier"] == LAYERS * 2          # 12-row windows, sub_chunk 8: two tier calls/layer
    _a, ref = _cs(grouped=False)                                              # the wave path (master switch off)
    calls.update(convert=0, tier=0)
    want = _run(ref, _a)
    assert ref.grouped is False and calls["convert"] == LAYERS * 5            # one convert per WAVE there
    a2, c2 = _cs()
    for a, b in zip(_run(c2, a2), want):
        assert torch.allclose(a, b, rtol=1e-6, atol=1e-5)


def test_scales_land_on_their_own_slot_in_the_one_call():
    # every row has a DIFFERENT scale pair: a slice/scale landing off by one changes the values (Gefahrrichtung)
    arenas, cs = _cs()
    for layer in range(LAYERS):
        h, slots, w = window(50 + layer)
        got = cs(layer, h, slots, w)
        # values reach ~1e4 here; grouped sums all K lanes of the one call (the wave path adds per-wave partials):
        # a float sum-order difference of ~1e-7 RELATIVE is the accepted price (rule 04.11), a misplaced row is orders away
        assert torch.allclose(got, reference(arenas[layer], h, slots, w), rtol=1e-5, atol=2e-2)
    assert cs.stats["grouped_calls"] == LAYERS


def test_layer_bigger_than_the_ring_keeps_the_wave_path_with_scales_exact():
    arenas, cs = _cs(ring_slots=4)                                            # 2 groups: 5 waves cannot be one call
    _run(cs, arenas)
    assert cs.stats["grouped_calls"] == 0 and cs.stats["grouped_fallback"] == LAYERS


def test_copy_ahead_pool_is_crossed_on_grouped_copies():
    arenas, cs = _cs()
    seen = []
    orig = cs._copy_wave
    sent = ([], torch.empty(0, dtype=torch.uint8), torch.empty(0, dtype=torch.uint8))

    def spy(experts, wave, buf, consumed, stream=None, picked=None):
        seen.append(picked)
        return orig(experts, wave, buf, consumed, stream=stream, picked=picked)

    cs._copy_wave = spy
    cs._ca_pool = {0: object()}                                               # layer 0's call may take the pool
    cs._ca_take = lambda layer: sent if layer == 0 else None
    h, slots, w = window(70)
    cs(0, h, slots, w)
    n_w = -(-E // 2)                                                          # 10 rows, wave 2: five waves = five grouped copies
    assert cs.stats["grouped_calls"] == 1 and len(seen) >= n_w
    assert all(p is sent for p in seen[:n_w]), seen[:n_w]                     # every grouped miss-copy crossed the pool
    assert all(p is None for p in seen[n_w:]), seen[n_w:]                     # the look-ahead copies layer + 1 rows: inline by design


def test_nvfp4_gate_switch_on_default_and_off(monkeypatch):
    from flliper.srt.expfmt.formats import nvfp4 as NF

    fn = NF._Nvfp4Ops.cold_convert()
    assert getattr(fn, "grouped", False) and getattr(fn, "grouped_scales", False)   # Vorgabe AN (rule 14.10.)
    monkeypatch.setenv("FLLIPER_FORMHP_COLD_GROUPED_NVFP4", "0")
    off = NF._Nvfp4Ops.cold_convert()
    assert not getattr(off, "grouped", False) and not getattr(off, "grouped_scales", False)


def test_expfmt_entry_wrapper_passes_grouped_scales():
    from flliper.srt.expfmt import entry as EN

    class _Ops:
        @staticmethod
        def cold_convert():
            def f(w13, w2, gs13=None, gs2=None):
                return None

            f.grouped = True
            f.grouped_scales = True
            return f

    fmt = object.__new__(EN.ExpertFormat)
    object.__setattr__(fmt, "name", "pkgG-fake")
    saved = EN._OPS
    try:
        EN._OPS = {"pkgG-fake": _Ops}
        wrapped = fmt.cold_convert()
        assert wrapped.grouped is True and wrapped.grouped_scales is True
    finally:
        EN._OPS = saved
