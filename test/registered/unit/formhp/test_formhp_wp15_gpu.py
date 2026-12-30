"""Form B WP15 part B, GPU-window tests (skipped without CUDA; skipped under TRITON_INTERPRET=1).

Run ONLY inside a booked gpuq window, one card, one file, plain pytest (never -n):

    CUDA_VISIBLE_DEVICES=<nvml idx> PYTHONPATH=python python3 -m pytest -q -s \
        test/registered/unit/formhp/test_formhp_wp15_gpu.py            # add -k <name> to run one

Every test prints ``FORMHP-WP15 <name> ... PASS|FAIL`` lines (``-s``) with the numbers the report needs.
Parity first, timing second; a parity FAIL makes the timing of that group meaningless.

  test_classify_parity_and_graph      Triton classify == torch reference on the card (real geometry, decode
                                      T=1..8 and prefill T=8192 k=10), CUDA-graph capture + replay with new
                                      ids, timings (us) decode / prefill.
  test_layout_kernels_parity_all      all six conversions on the card == the torch reference (E=6, real NF
                                      geometry), subsets.
  test_layout_kernels_timing          134-expert host tier (the C2 wave), Marlin->native fused vs torch gather:
                                      ms/layer, ms/chunk (x48), GB/s of read+write; target <= 30 ms/chunk on
                                      the 5090 (0.62 ms/layer), decision threshold 60 ms/chunk (V2 above).
  test_layout_swap_pair_timing        per-expert moves of the swap executor: native->Marlin (receiver 3080),
                                      Marlin->native (sender 3080), native<->ggml, Marlin->ggml: us/expert
                                      for a 96-pair batch.
  test_marlin_masked_call_real_kernel the REAL fused_marlin_moe in filtered-lane form (-1 lanes) and zero_row
                                      form: tier partials sum to the unmasked call; speed of the masked call
                                      vs the full call at decode T=4 (this is also the first check that the
                                      NVFP4 Marlin kernel really skips -1 lanes).
"""

from __future__ import annotations

import os
import time

import numpy as np
import pytest
import torch

#: CPU dry run of THIS file's code paths (small geometry, interpreter, no graph / real Marlin kernel):
#:   FORMHP_WP15_DRYRUN=1 TRITON_INTERPRET=1 CUDA_VISIBLE_DEVICES="" pytest test_formhp_wp15_gpu.py -k "parity or timing"
DRY = os.environ.get("FORMHP_WP15_DRYRUN") == "1"

pytestmark = pytest.mark.skipif(
    not DRY and (not torch.cuda.is_available() or os.environ.get("TRITON_INTERPRET") == "1"),
    reason="GPU-window test: needs CUDA and a real (non-interpreter) Triton",
)

if DRY or (torch.cuda.is_available() and os.environ.get("TRITON_INTERPRET") != "1"):
    import flliper.srt.layers.quantization.nvfp4_expert_layout_kernels as K
    import flliper.srt.layers.quantization.nvfp4_expert_layouts as L
    from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST, TIER_PEER1, TIER_PEER2, deal_placement
    from flliper.srt.layers.moe.formhp_classify_kernel import (
        ClassifyWorkspace,
        classify_reference,
        classify_triton,
    )
    from flliper.srt.layers.moe.formhp_tier_map import ExpertTierMap

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

H, I = (128, 64) if DRY else (2560, 640)
EXPERT_BYTES = (2 * I * H + H * I) // 2 + (2 * I * H + H * I) // 16


def _dev():
    return torch.device("cpu") if DRY else torch.device("cuda", torch.cuda.current_device())


def _sync_time(fn, warmup=3, iters=20):
    if DRY:
        fn()
        t0 = time.perf_counter()
        fn()
        return (time.perf_counter() - t0) * 1e3
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(iters):
        fn()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) / iters  # ms


def _say(name, ok, **kw):
    extra = " ".join(f"{k}={v}" for k, v in kw.items())
    print(f"FORMHP-WP15 {name} {extra} {'PASS' if ok else 'FAIL'}")


def rand_native(e, h=H, i=I, seed=0, scale_lo=0x20, scale_hi=0x34):
    g = torch.Generator().manual_seed(seed)
    w13 = torch.randint(0, 256, (e, 2 * i, h // 2), dtype=torch.uint8, generator=g)
    w2 = torch.randint(0, 256, (e, h, i // 2), dtype=torch.uint8, generator=g)
    s13 = torch.randint(scale_lo, scale_hi, (e, 2 * i, h // 16), dtype=torch.uint8, generator=g).view(torch.float8_e4m3fn)
    s2 = torch.randint(scale_lo, scale_hi, (e, h, i // 16), dtype=torch.uint8, generator=g).view(torch.float8_e4m3fn)
    gs13 = torch.randint(32, 96, (e,), generator=g).float() / 6400
    gs2 = torch.randint(32, 96, (e,), generator=g).float() / 6400
    return L.native_block_from_checkpoint(w13, w2, s13, s2, gs13, gs2)


def _to_dev(b):
    for f in b.__dataclass_fields__:
        v = getattr(b, f)
        if isinstance(v, torch.Tensor):
            setattr(b, f, v.to(_dev()))
    return b


def _bytes(t):
    return t.contiguous().view(torch.uint8).cpu()


def _eq(a, b, fields):
    return all(torch.equal(_bytes(getattr(a, f)), _bytes(getattr(b, f))) for f in fields)


def _ref_ggml(nb):
    nbc = nb
    s13 = L.unswizzle_blockscale_batched(nbc.s13, 2 * I, H // 16)
    s2 = L.unswizzle_blockscale_batched(nbc.s2, H, I // 16)
    w13 = torch.stack([L.native_to_ggml(nbc.w13[e], s13[e]) for e in range(nbc.num_experts)])
    w2 = torch.stack([L.native_to_ggml(nbc.w2[e], s2[e]) for e in range(nbc.num_experts)])
    return w13, w2


# ---------------------------------------------------------------------------------------------
def test_classify_parity_and_graph():
    dev = _dev()
    heat = np.random.default_rng(0).integers(0, 1000, (48, 512))
    tables = deal_placement(
        heat, {TIER_HOST: 92, TIER_PEER1: 137, TIER_PEER2: 131, TIER_CPU: 152}, num_experts=512, num_layers=48,
        heat_source="wp15-gpu",
    )
    tmap = ExpertTierMap.from_placement(tables, device=str(dev))
    rng = np.random.default_rng(1)
    ok = True
    for t_rows in ((1, 4, 200) if DRY else (1, 2, 4, 8, 8192)):
        ids = torch.from_numpy(rng.integers(0, 512, (t_rows, 10))).to(dev)
        for layer in (0, 23, 47):
            got = classify_triton(tmap, layer, ids)
            ref = classify_reference(tmap, layer, ids)
            for f in got.__dataclass_fields__:
                same = torch.equal(getattr(got, f), getattr(ref, f))
                ok &= same
                if not same:
                    _say("classify-field", False, field=f, T=t_rows, layer=layer)
    _say("classify-parity", ok)
    assert ok
    # timings (workspace reused; includes the memsets / fills of the wrapper)
    for t_rows in ((4, 200) if DRY else (4, 8192)):
        ws = ClassifyWorkspace(t_rows * 10, 512, dev)
        ids = torch.from_numpy(rng.integers(0, 512, (t_rows, 10))).to(dev)
        ms = _sync_time(lambda: classify_triton(tmap, 5, ids, workspace=ws))
        _say("classify-time", True, T=t_rows, us=f"{ms * 1e3:.1f}")
    if DRY:
        return
    # CUDA graph: capture once, replay with different ids content
    ws = ClassifyWorkspace(8 * 10, 512, dev)
    static_ids = torch.from_numpy(rng.integers(0, 512, (8, 10))).to(dev)
    classify_triton(tmap, 7, static_ids, workspace=ws)  # warm / compile
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        win = classify_triton(tmap, 7, static_ids, workspace=ws)
    graph_ok = True
    for seed in range(3):
        static_ids.copy_(torch.from_numpy(np.random.default_rng(10 + seed).integers(0, 512, (8, 10))).to(dev))
        g.replay()
        torch.cuda.synchronize()
        ref = classify_reference(tmap, 7, static_ids)
        graph_ok &= all(torch.equal(getattr(win, f), getattr(ref, f)) for f in win.__dataclass_fields__)
    _say("classify-graph-replay", graph_ok)
    assert graph_ok


def test_layout_kernels_parity_all():
    nb = rand_native(6, seed=3)
    mb_cpu = L.native_to_marlin(nb)
    nbd, mbd = _to_dev(rand_native(6, seed=3)), _to_dev(L.native_to_marlin(nb))
    ok = True
    ok &= _eq(K.native_to_marlin_gpu(nbd), mb_cpu, ("w13", "w2", "s13", "s2"))
    _say("n2m", ok)
    ok2 = _eq(K.marlin_to_native_gpu(mbd), nb, ("w13", "w2", "s13", "s2"))
    _say("m2n", ok2)
    rw13, rw2 = _ref_ggml(nb)
    gg = K.native_to_ggml_gpu(nbd)
    ok3 = torch.equal(gg.w13.cpu(), rw13) and torch.equal(gg.w2.cpu(), rw2)
    _say("n2g", ok3)
    ok4 = _eq(K.ggml_to_native_gpu(gg), nb, ("w13", "w2", "s13", "s2"))
    _say("g2n", ok4)
    g2 = K.marlin_to_ggml_gpu(mbd)
    ok5 = torch.equal(g2.w13.cpu(), rw13) and torch.equal(g2.w2.cpu(), rw2)
    _say("m2g", ok5)
    ok6 = _eq(K.ggml_to_marlin_gpu(gg), mb_cpu, ("w13", "w2", "s13", "s2"))
    _say("g2m", ok6)
    ids = [5, 0, 5, 2]
    sub = K.marlin_to_native_gpu(mbd, ids=ids)
    ok7 = all(torch.equal(_bytes(getattr(sub, f)), _bytes(getattr(nb, f)[ids])) for f in ("w13", "w2", "s13", "s2"))
    _say("m2n-subset", ok7)
    # the torch gather on the card agrees as well (the fallback must stay a valid oracle)
    gat = L.marlin_to_native(mbd, impl="gather")
    ok8 = _eq(gat, nb, ("w13", "w2", "s13", "s2"))
    _say("gather-on-card", ok8)
    assert ok and ok2 and ok3 and ok4 and ok5 and ok6 and ok7 and ok8


def test_layout_kernels_timing():
    e = 5 if DRY else 134
    free_gib = float("inf") if DRY else torch.cuda.mem_get_info()[0] / 2**30
    need_gib = 134 * 2.637 * 3 / 1024 + 1.0
    if free_gib < need_gib:
        pytest.skip(f"needs ~{need_gib:.1f} GiB free, card has {free_gib:.1f}")
    nbd = _to_dev(rand_native(e, seed=11))
    mbd = K.native_to_marlin_gpu(nbd)
    if not DRY:
        torch.cuda.synchronize()
    nbytes = e * EXPERT_BYTES
    ms_fused = _sync_time(lambda: K.marlin_to_native_gpu(mbd), warmup=2, iters=10)
    ms_gather = _sync_time(lambda: L.marlin_to_native(mbd, impl="gather"), warmup=1, iters=3)
    gbps = 2 * nbytes / (ms_fused * 1e-3) / 1e9
    _say("m2n-134-experts", True, fused_ms_layer=f"{ms_fused:.3f}", gather_ms_layer=f"{ms_gather:.3f}",
         fused_ms_chunk_x48=f"{ms_fused * 48:.1f}", gather_ms_chunk_x48=f"{ms_gather * 48:.1f}",
         GBps_read_plus_write=f"{gbps:.0f}", speedup=f"{ms_gather / ms_fused:.1f}x",
         target_ms_chunk=30, V2_threshold_ms_chunk=60)
    ms_fwd = _sync_time(lambda: K.native_to_marlin_gpu(nbd), warmup=2, iters=10)
    _say("n2m-134-experts", True, ms_layer=f"{ms_fwd:.3f}", ms_chunk_x48=f"{ms_fwd * 48:.1f}")
    ms_w = _sync_time(lambda: K.convert_weights(mbd.w13, L.MARLIN, L.NATIVE, 2 * I, H, swap_halves=True), 2, 10)
    ms_s = _sync_time(lambda: K.convert_scales(mbd.s13, L.MARLIN, L.NATIVE, 2 * I, H // 16, swap_halves=True), 2, 10)
    _say("m2n-w13-split", True, weights_ms=f"{ms_w:.3f}", scales_ms=f"{ms_s:.3f}")
    # block-size knob (tuning hint for the next iteration)
    for blk in ((512, 2048) if DRY else (256, 512, 1024, 2048, 4096)):
        ms = _sync_time(lambda: K.convert_weights(mbd.w13, L.MARLIN, L.NATIVE, 2 * I, H, swap_halves=True, block=blk), 2, 10)
        _say("m2n-w13-block", True, BLOCK=blk, ms=f"{ms:.3f}")


def test_layout_swap_pair_timing():
    pairs = 3 if DRY else 96
    nbd = _to_dev(rand_native(pairs, seed=21))
    mbd = K.native_to_marlin_gpu(nbd)
    ggd = K.native_to_ggml_gpu(nbd)
    for name, fn in (
        ("native->marlin (receiver 3080)", lambda: K.native_to_marlin_gpu(nbd)),
        ("marlin->native (sender 3080)", lambda: K.marlin_to_native_gpu(mbd)),
        ("native->ggml (to CPU tier)", lambda: K.native_to_ggml_gpu(nbd)),
        ("ggml->native (from CPU tier, 5090)", lambda: K.ggml_to_native_gpu(ggd)),
        ("marlin->ggml (3080 to CPU tier)", lambda: K.marlin_to_ggml_gpu(mbd)),
        ("ggml->marlin (CPU tier to 3080)", lambda: K.ggml_to_marlin_gpu(ggd)),
    ):
        ms = _sync_time(fn, warmup=2, iters=10)
        _say("swap-batch-96", True, move=repr(name), batch_ms=f"{ms:.3f}", us_per_expert=f"{ms * 1e3 / pairs:.1f}",
             design_budget_us_per_expert=16)


def test_marlin_masked_call_real_kernel():
    if DRY:
        pytest.skip("real Marlin kernel needs the card")
    import flliper.srt.layers.moe.formhp_marlin_grouped as G
    from flliper.srt.layers.moe.fused_moe_triton.fused_marlin_moe import fused_marlin_moe

    dev = _dev()
    e, t, k = 40, 4, 10
    arena = _to_dev(L.native_to_marlin(rand_native(e, seed=31)))
    g = torch.Generator(device="cpu").manual_seed(5)
    x = torch.randn(t, H, generator=g).to(torch.bfloat16).to(dev)
    ids = torch.stack([torch.randperm(e, generator=g)[:k] for _ in range(t)]).to(torch.int32).to(dev)
    w = torch.softmax(torch.randn(t, k, generator=g), dim=1).to(dev)

    def full():
        return fused_marlin_moe(hidden_states=x, w1=arena.w13, w2=arena.w2, w1_scale=arena.s13, w2_scale=arena.s2,
                                gating_output=w, topk_weights=w, topk_ids=ids, w1_global_scale=arena.gs13,
                                w2_global_scale=arena.gs2, num_bits=4)

    ref = full().float()
    in_a = ids < (e // 2)
    ids_a = torch.where(in_a, ids, torch.full_like(ids, -1))
    ids_b = torch.where(~in_a, ids, torch.full_like(ids, -1))
    for mode in ("compact", "filtered", "zero_row"):
        pa = G.marlin_masked_moe(x, arena, ids_a, w, mode=mode).float()
        pb = G.marlin_masked_moe(x, arena, ids_b, w, mode=mode).float()
        err = float((pa + pb - ref).abs().max())
        tol = 3e-2 * float(ref.abs().max()) + 1e-6
        _say("masked-sum-vs-full", err <= tol, mode=mode, max_abs_err=f"{err:.3e}", tol=f"{tol:.3e}")
        assert err <= tol
        none = G.marlin_masked_moe(x, arena, torch.full_like(ids, -1), w, mode=mode)
        assert float(none.abs().max()) == 0.0, f"{mode}: all-masked call must give exactly 0"
    # speed: a tier owning ~3 of 40 lookups against the full call
    few = torch.full_like(ids, -1)
    few[0, :2] = ids[0, :2]
    few[1, 0] = ids[1, 0]
    ms_full = _sync_time(full)
    ms_few = _sync_time(lambda: G.marlin_masked_moe(x, arena, few, w))
    ms_zero = _sync_time(lambda: G.marlin_masked_moe(x, arena, few, w, mode="zero_row"))
    _say("masked-call-time", True, T=t, full_us=f"{ms_full * 1e3:.1f}", masked_filtered_us=f"{ms_few * 1e3:.1f}",
         masked_zero_row_us=f"{ms_zero * 1e3:.1f}", live_lanes=3, lanes=t * k,
         note="filtered < zero_row confirms the NVFP4 Marlin kernel skips -1 blocks")
