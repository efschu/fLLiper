# SPDX-License-Identifier: Apache-2.0
"""formhp-coldh2d-1031 (2/2): the cold ring computes a layer in ONE call of the format's arena kernel; GGUF skips dead lanes.

Finding (formb218 GGUF, …_3d0d75bdb2_1031_080626.D.log): PREFILLCLOCK tokens=3627 cold_compute_ms=10395 cold_experts=6554
(1.6 ms per expert, NVFP4 ~0.06) -> 251 tok/s. Two causes, both pinned here (CPU only, one file, plain pytest, never -n):
  * ``gguf_arena.masked_moe`` put every dead lane on slot 0 and computed it (weight 0): a cold-ring wave covers ~32 of a layer's
    ~136 cold experts, yet each wave call computed all T x K lanes. Now the MMQ families align on ids with -1 (the align kernel's
    +1 shift puts them in bucket 0 = expert id -1, skipped by ``exp_idx < 0``), unwritten rows are zeroed; mmvq-only calls keep
    the old lanes; live lanes unchanged;
  * the ring called the arena kernel once per 32-expert wave (and per sub-chunk): a format whose cold converter is the identity
    (``convert.grouped``) now runs ONE convert + ONE kernel call per layer over the whole ring with global slot ids; misses take only
    groups the layer does not hold; a layer larger than the ring keeps the wave path; Marlin formats are untouched.
"""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))

from flliper.srt.layers.moe import formhp_cold_stream as CS
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

E, H, K = 10, 6, 2


# ---------------------------------------------------------------------------------------------------------------------
# a byte-row format with an identity cold converter (stands for GGUF: ring rows = arena rows)
# ---------------------------------------------------------------------------------------------------------------------
class _Row:
    def __init__(self, seed):
        g = torch.Generator().manual_seed(seed)
        self.gu = torch.randint(0, 255, (4, 3), generator=g, dtype=torch.uint8)
        self.down = torch.randint(0, 255, (2, 3), generator=g, dtype=torch.uint8)
        self.sg = self.su = self.sd = 1.0


def _val(gu, down):
    return gu.float().flatten(1).sum(1) + 2.0 * down.float().flatten(1).sum(1)


calls = {"convert": 0, "tier": 0}


def identity_convert(w13, w2, gs13=None, gs2=None, *, layer=None):
    calls["convert"] += 1
    return (w13, w2)


identity_convert.grouped = True
identity_convert.wants_layer = True


def tier_fn(block, h, slots, w):
    calls["tier"] += 1
    w13, w2 = block
    v = _val(w13, w2)
    s = slots.to(torch.int64)
    lane = torch.where(s >= 0, v[s.clamp(min=0)], torch.zeros((), dtype=torch.float32))
    return (w.float() * lane).sum(1, keepdim=True) * h.float()


def reference(rows, h, slots, w):
    v = torch.stack([_val(r.gu[None], r.down[None])[0] for r in rows])
    s = slots.to(torch.int64)
    lane = torch.where(s >= 0, v[s.clamp(min=0)], torch.zeros((), dtype=torch.float32))
    return (w.float() * lane).sum(1, keepdim=True) * h.float()


def window(seed, T=12):
    g = torch.Generator().manual_seed(seed)
    slots = torch.randint(-1, E, (T, K), generator=g, dtype=torch.int32)
    w = torch.where(slots >= 0, torch.rand(T, K, generator=g), torch.zeros(T, K))
    return torch.randn(T, H, generator=g), slots, w


def _cs(grouped=True, ring_slots=12, wave=2, layers=4, convert=identity_convert):
    arenas = {l: [_Row(100 * l + i) for i in range(E)] for l in range(layers)}
    cs = CS.GpuStreamColdWave(arenas, device="cpu", wave=wave, stream_all_min=1, sub_chunk_rows=8, convert=convert,
                              tier_fn=tier_fn, pin=False, prefetch=True, ring_slots=ring_slots, grouped=grouped)
    cs.ring_rows_per_group = 1
    cs.live_rows = lambda layer: list(range(E))
    return arenas, cs


def _run(cs, arenas, seed0=10):
    outs = []
    for layer in range(len(arenas)):
        h, slots, w = window(seed0 + layer)
        got = cs(layer, h, slots, w)
        assert torch.allclose(got, reference(arenas[layer], h, slots, w), rtol=1e-6, atol=1e-4)
        outs.append(got)
    return outs


def test_grouped_layer_is_one_convert_and_one_kernel_call_per_sub_chunk_and_exact():
    arenas, cs = _cs(ring_slots=12)  # 6 groups of 2: a layer = 5 waves fits
    assert cs.grouped and cs._ring is None
    calls.update(convert=0, tier=0)
    got = _run(cs, arenas)
    assert cs.stats["grouped_calls"] == 4 and cs.stats["grouped_fallback"] == 0
    assert calls["convert"] == 4 and calls["tier"] == 4 * 2  # 12-row windows, sub_chunk 8: two kernel calls per layer
    assert cs.stats["prefetch_hits"] == 15 and cs.stats["experts"] == 40
    _a, ref = _cs(grouped=False)
    calls.update(convert=0, tier=0)
    want = _run(ref, _a)
    assert calls["convert"] == 20  # the wave path: one convert per wave
    for a, b in zip(got, want):
        assert torch.allclose(a, b, rtol=1e-6, atol=1e-5)


def test_ring_is_one_tensor_with_group_views_only_for_a_grouped_format():
    arenas, cs = _cs()
    h, slots, w = window(1)
    cs(0, h, slots, w)
    big13, big2 = cs._ring_big
    assert big13.shape[0] == 12 and all(g[0].data_ptr() == big13[i * 2:].data_ptr() for i, g in enumerate(cs._ring))
    _a, m = _cs(convert=lambda w13, w2, gs13=None, gs2=None: (w13, w2))  # a converter without ``grouped`` (Marlin formats)
    assert m.grouped is False
    m(0, h, slots, w)
    assert m._ring_big is None and m.stats["grouped_calls"] == 0


def test_layer_larger_than_the_ring_keeps_the_wave_path_exactly():
    arenas, cs = _cs(ring_slots=4)  # 2 groups: a 5-wave layer cannot be one call
    _run(cs, arenas)
    assert cs.stats["grouped_calls"] == 0 and cs.stats["grouped_fallback"] == 4


def test_a_miss_never_overwrites_a_group_the_layer_holds():
    arenas, cs = _cs(ring_slots=16)  # 8 groups: after layer 0, layer 1's 5 waves + 3 of layer 2 are in flight
    h, slots, w = window(20)
    cs(0, h, slots, w)
    live1 = [0, 1, 2, 3, 4, 5, 7, 6, 8, 9]  # waves 0-2 still hit, waves 3-4 miss (order changed)
    cs.live_rows = lambda layer: live1 if layer == 1 else list(range(E))
    h, slots, w = window(21)
    got = cs(1, h, slots, w)
    assert torch.allclose(got, reference(arenas[1], h, slots, w), rtol=1e-6, atol=1e-4)
    assert cs.stats["grouped_calls"] == 2 and cs.stats["prefetch_dropped"] >= 1
    h, slots, w = window(22)
    got = cs(2, h, slots, w)  # layer 2's dropped prefetch was copied again: exact
    assert torch.allclose(got, reference(arenas[2], h, slots, w), rtol=1e-6, atol=1e-4)


def test_env_switch(monkeypatch):
    arenas = {0: [_Row(i) for i in range(E)]}
    cs = CS.cold_stream_from_env(arenas, device="cpu", convert=identity_convert, tier_fn=tier_fn)
    assert cs.grouped is True and "grouped=1" in cs.describe()
    monkeypatch.setenv("FLLIPER_FORMHP_COLD_GROUPED", "0")
    cs = CS.cold_stream_from_env(arenas, device="cpu", convert=identity_convert, tier_fn=tier_fn)
    assert cs.grouped is False


def test_gguf_cold_converter_is_grouped():
    from flliper.srt.expfmt.formats import gguf

    assert getattr(gguf._cold_identity, "grouped", False) and getattr(gguf._cold_identity, "wants_layer", False)


# ---------------------------------------------------------------------------------------------------------------------
# GGUF: the MMQ families skip dead lanes (fake kernels; the real ones are on the card)
# ---------------------------------------------------------------------------------------------------------------------
def _gguf_case(seed=3, T=9, I=4, NE=5):
    g = torch.Generator().manual_seed(seed)
    blk = SimpleNamespace(inter=I, hidden=H, num_experts=NE, w13=torch.randn(NE, 2 * I, H, generator=g), w1=None, w3=None,
                          w2=torch.randn(NE, H, I, generator=g), t1=8, t3=8, t2=8)
    ids = torch.randint(0, NE, (T, K), generator=g, dtype=torch.int32)
    live = torch.rand(T, K, generator=g) > 0.4
    weights = torch.where(live, torch.rand(T, K, generator=g), torch.zeros(T, K))
    x = torch.randn(T, H, generator=g)
    return blk, ids, live, weights, x


def _fake_mul_mat_id(kind, seen):
    def f(x, w, t, rows, top_k, tokens, rt, strided=False):
        ids = (rt.ids_live if kind == "mmq" else rt.ids).reshape(-1)
        seen.append((kind, ids.clone()))
        out = torch.empty(ids.numel(), rows)
        for i in range(ids.numel()):
            tok = i // top_k if top_k > 1 else i
            e = int(ids[i])
            out[i] = float("nan") if e < 0 else x[tok] @ w[e].T  # a skipped lane's row is never written
        return out
    return f


def _ref(blk, ids, live, weights, x):
    T = x.shape[0]
    out = torch.zeros(T, H)
    for t in range(T):
        for k in range(K):
            if not live[t, k]:
                continue
            e = int(ids[t, k])
            gu = blk.w13[e] @ x[t]
            gg, uu = gu[:blk.inter], gu[blk.inter:]
            hh = gg / (1.0 + torch.exp(-gg)) * uu
            out[t] += weights[t, k] * (blk.w2[e] @ hh)
    return out


@pytest.mark.parametrize("kind", ["mmq", "mmvq"])
def test_gguf_dead_lanes_are_skipped_by_mmq_and_kept_by_mmvq(monkeypatch, kind):
    from flliper.srt.expfmt.kernel_impl import gguf_arena as GA

    blk, ids, live, weights, x = _gguf_case()
    seen = []
    monkeypatch.setattr(GA, "kernel_for", lambda t, m, n, k, *a, **kw: kind)
    monkeypatch.setattr(GA, "_mul_mat_id", _fake_mul_mat_id(kind, seen))
    safe = torch.where(live, ids, torch.zeros_like(ids))
    got = GA._llama(x, blk, safe, weights, live=live)
    assert torch.isfinite(got).all()
    assert torch.allclose(got, _ref(blk, ids, live, weights, x), rtol=1e-5, atol=1e-5)
    if kind == "mmq":
        assert (seen[0][1] == torch.where(live, ids, torch.full_like(ids, -1)).reshape(-1)).all()
    else:
        assert (seen[0][1] == safe.reshape(-1)).all()  # mmvq-only: the old lanes (slot 0), no ids_live built


def test_gguf_lane_skip_switch_off_is_the_old_lanes(monkeypatch):
    from flliper.srt.expfmt.kernel_impl import gguf_arena as GA

    blk, ids, live, weights, x = _gguf_case(seed=4)
    seen = []
    monkeypatch.setenv("FLLIPER_FORMHP_GGUF_LANE_SKIP", "0")
    monkeypatch.setattr(GA, "kernel_for", lambda t, m, n, k, *a, **kw: "mmq")
    monkeypatch.setattr(GA, "_mul_mat_id", _fake_mul_mat_id("mmq", seen))
    safe = torch.where(live, ids, torch.zeros_like(ids))
    got = GA._llama(x, blk, safe, weights, live=live)
    assert (seen[0][1] == safe.reshape(-1)).all()  # ids_live is ids: dead lanes computed on slot 0, weighted 0
    assert torch.allclose(got, _ref(blk, ids, live, weights, x), rtol=1e-5, atol=1e-5)


def test_gguf_live_lanes_equal_with_and_without_skip(monkeypatch):
    """A live lane's value does not depend on whether the dead lanes were computed (per-row kernels)."""
    from flliper.srt.expfmt.kernel_impl import gguf_arena as GA

    blk, ids, live, weights, x = _gguf_case(seed=5)
    safe = torch.where(live, ids, torch.zeros_like(ids))
    monkeypatch.setattr(GA, "kernel_for", lambda t, m, n, k, *a, **kw: "mmq")
    monkeypatch.setattr(GA, "_mul_mat_id", _fake_mul_mat_id("mmq", []))
    on = GA._llama(x, blk, safe, weights, live=live)
    monkeypatch.setenv("FLLIPER_FORMHP_GGUF_LANE_SKIP", "0")
    off = GA._llama(x, blk, safe, weights, live=live)
    assert torch.equal(on, off)


def test_nvfp4_grouped_by_default_the_wave_path_stays_the_ab_off_form(monkeypatch):
    """formhp-coldgroup-nvfp4-1104 (package G) changed the default this test pinned: the NVFP4 converter now carries
    ``grouped`` + ``grouped_scales`` (one convert + one tier call per sub-chunk for a stream-all layer, exactness pinned in
    test_formhp_coldgroupnvfp4_pkgG). The old form stays the named A/B: with FLLIPER_FORMHP_COLD_GROUPED_NVFP4=0 the converter is
    the raw ggml -> Marlin per wave, the ring, its allocations and the per-wave calls are the old ones (exactness:
    test_formhp_prefill_stream_1026 / prefill2 / pfbw)."""
    import test_formhp_prefill_stream_1026 as p1

    cs = CS.GpuStreamColdWave({0: p1.arena()}, device="cpu", wave=3, stream_all_min=1, tier_fn=p1.marlin_dense_tier_fn, pin=False)
    assert getattr(cs.convert, "grouped", False) and cs.grouped and cs.grouped_scales
    monkeypatch.setenv("FLLIPER_FORMHP_COLD_GROUPED_NVFP4", "0")
    cs0 = CS.GpuStreamColdWave({0: p1.arena()}, device="cpu", wave=3, stream_all_min=1, tier_fn=p1.marlin_dense_tier_fn, pin=False)
    assert not getattr(cs0.convert, "grouped", False) and cs0.grouped is False and cs0.grouped_scales is False
    h, slots, w = p1.window(7)
    got0 = cs0(0, h, slots, w)
    p1.assert_near(got0, p1.dense_reference(cs0.arenas[0], h, slots, w))     # the old form still computes exactly
    assert cs0._ring_big is None and cs0.stats["grouped_calls"] == 0         # and it allocates the old per-group ring
