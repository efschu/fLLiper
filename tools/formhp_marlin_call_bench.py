#!/usr/bin/env python3
"""GPU-window script (NOT run by the desk): masked vs compact Marlin tier call, plus the conversion block sweep.

Written for formhp-n (25.10.2026). One card per process, plain python, needs a booked gpuq window and the real
Triton / Marlin ops (flliper container, CUDA_DEVICE_ORDER=PCI_BUS_ID):

    cd /srv/flliper/wt-fl-formhp-n-1025
    CUDA_VISIBLE_DEVICES=<nvml idx> PYTHONPATH=python python3 tools/formhp_marlin_call_bench.py \
        --out -<card>-<ts>.json
    # conversion block sweep / W4A4 prefill scratch conversion only (134 experts):
    CUDA_VISIBLE_DEVICES=<nvml idx> PYTHONPATH=python python3 tools/formhp_marlin_call_bench.py --only conv
    CUDA_VISIBLE_DEVICES=<nvml idx> PYTHONPATH=python python3 tools/formhp_marlin_call_bench.py --only scratch

What it answers (the 25.10. window found the -1 masked call costs as much as the full call, 5090 full 221 us /
filtered 323 us / zero_row 349 us at T=4, 3 live lanes of 40; the eager timing there includes the python side of
``fused_marlin_moe`` (~15 launches, env probes, allocator) so it may be CPU-bound -- hence BOTH numbers below):

  1. PARITY first: compact vs filtered (max |diff|, expect 0.0 or bf16 noise from atomics) and the all-dead call
     (exactly 0). A parity FAIL makes the timing meaningless.
  2. For T in {1, 4, 8, 32, 300, 2048, 8192} x live fraction {1.0 (full call), 0.3, 0.075, 0 (dead tier)}: the four forms
     ``full`` (plain fused_marlin_moe, every lane live), ``filtered`` (the -1 mask), ``zero_row``, ``compact``:
       eager_us   cuda-event time per call over --iters back-to-back calls (CPU launch cost included)
       graph_us   the same call captured in a CUDA graph and replayed (device time + launch gaps only)
  3. The align step alone: the in-tree sgl ``moe_align_block_size`` (EP -1 bucket form) vs ``compact_align_reference``
     (torch, ~15 tiny kernels; 43-80 us at decode in the formhp-n window) vs ``compact_align_triton`` (formhp-s, one
     program; target <= ~6 us), eager and graph, bit-identity of the two compact forms checked first.
  5. W4A4 PREFILL SCRATCH (``--only scratch``): the Marlin->native conversion of a prefill wave through the production
     entry (``formhp_host_prefill_moe.convert_scratch`` = ``convert_for_prefill(impl="auto")``) against the explicit
     torch ``impl="gather"`` fallback (the 25.10. GatherOnGpu test measured THAT one: 176 us/expert = 1132 ms per
     48-layer chunk) and the fused Triton batched kernel (one launch per tensor over ALL wave experts, grid
     (blocks, n_experts); weights block 256). Bit-identity fused == gather is checked first. Per wave size 8/32/134:
     us/expert, ms/layer, ms/chunk x48, and which implementation ``auto`` picked on this card.
  4. Conversion block sweep (``--only conv`` or default): Marlin->native and native->Marlin, 134 experts (the host
     tier), block 128/256/512/1024/2048 for weights and scales together = the FLLIPER_FORMHP_LAYOUT_BLOCK knob;
     the 25.10. sweep says 256 (48.8 ms/chunk x48) vs 76.4 ms at the old default 1024 on the 5090.

Decision rule: the default is ``auto`` (compact up to 8 tokens, ``filtered`` above: FLLIPER_FORMHP_MARLIN_CALL /
FLLIPER_FORMHP_MARLIN_COMPACT_MAX_TOKENS). The 25.10. window measured filtered 1.4-2.2x faster than zero_row at
prefill and compact == masked at decode; this script adds compact at T=300..8192. If graph_us(compact) is clearly
below graph_us(filtered) at T>=512, raise FLLIPER_FORMHP_MARLIN_COMPACT_MAX_TOKENS; if it is worse at T=4 on a
card, set FLLIPER_FORMHP_MARLIN_CALL=filtered; report the numbers either way.
Output: one ``FORMHP-N <name> k=v ...`` line per measurement on stdout and the JSON file given by --out.
"""

from __future__ import annotations

import argparse
import json
import os
import time

import torch

HIDDEN, INTER = 2560, 640


def say(rows, name, **kw):
    rows.append(dict(name=name, **kw))
    print("FORMHP-N", name, " ".join(f"{k}={v}" for k, v in kw.items()), flush=True)


def ev_time(fn, warmup, iters):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(iters):
        fn()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) / iters * 1e3  # us


def graph_time(fn, iters):
    """us per replay of ``fn`` captured in a CUDA graph (static inputs; fn must not sync)."""
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize()
    for _ in range(5):
        g.replay()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(iters):
        g.replay()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) / iters * 1e3


def rand_native(e, seed=0):
    import flliper.srt.layers.quantization.nvfp4_expert_layouts as L

    h, i = HIDDEN, INTER
    g = torch.Generator().manual_seed(seed)
    w13 = torch.randint(0, 256, (e, 2 * i, h // 2), dtype=torch.uint8, generator=g)
    w2 = torch.randint(0, 256, (e, h, i // 2), dtype=torch.uint8, generator=g)
    s13 = torch.randint(0x20, 0x34, (e, 2 * i, h // 16), dtype=torch.uint8, generator=g).view(torch.float8_e4m3fn)
    s2 = torch.randint(0x20, 0x34, (e, h, i // 16), dtype=torch.uint8, generator=g).view(torch.float8_e4m3fn)
    gs13 = torch.randint(32, 96, (e,), generator=g).float() / 6400
    gs2 = torch.randint(32, 96, (e,), generator=g).float() / 6400
    nb = L.native_block_from_checkpoint(w13, w2, s13, s2, gs13, gs2)
    for f in nb.__dataclass_fields__:
        v = getattr(nb, f)
        if isinstance(v, torch.Tensor):
            setattr(nb, f, v.cuda())
    return nb


def bench_call(rows, args):
    import flliper.srt.layers.moe.formhp_marlin_grouped as G
    import flliper.srt.layers.quantization.nvfp4_expert_layout_kernels as K
    from flliper.srt.layers.moe.formhp_compact_align import compact_align_reference, compact_align_triton, moe_align_block_size_det
    from flliper.srt.layers.moe.fused_moe_triton import moe_align_block_size
    from flliper.srt.layers.moe.fused_moe_triton.fused_marlin_moe import fused_marlin_moe

    s, k = args.slots, args.topk
    arena = K.native_to_marlin_gpu(rand_native(s, seed=31))
    torch.cuda.synchronize()
    ws = torch.zeros(1 << 16, dtype=torch.int32, device="cuda")
    gen = torch.Generator().manual_seed(5)
    all_ok = True
    for t in args.tokens:
        x = torch.randn(t, HIDDEN, generator=gen).to(torch.bfloat16).cuda()
        w = torch.softmax(torch.randn(t, k, generator=gen), dim=1).cuda()
        ids_full = torch.stack([torch.randperm(s, generator=gen)[:k] for _ in range(t)]).to(torch.int32).cuda()

        def full():
            return fused_marlin_moe(hidden_states=x, w1=arena.w13, w2=arena.w2, w1_scale=arena.s13, w2_scale=arena.s2,
                                    gating_output=w, topk_weights=w, topk_ids=ids_full, global_num_experts=s,
                                    w1_global_scale=arena.gs13, w2_global_scale=arena.gs2, workspace=ws, num_bits=4)

        for frac in args.live:
            n_live = int(round(frac * t * k))
            flat = torch.full((t * k,), -1, dtype=torch.int32)
            if n_live:
                pick = torch.randperm(t * k, generator=gen)[:n_live]
                flat[pick] = ids_full.cpu().reshape(-1)[pick]
            ids = flat.reshape(t, k).cuda()
            ref_full = full().float()
            res = {}
            for mode in ("filtered", "zero_row", "compact"):
                res[mode] = G.marlin_masked_moe(x, arena, ids, w, mode=mode, workspace=ws).float()
            # tier partial vs the unmasked call restricted to the live lanes: build it from two complementary masks
            comp = torch.where(ids >= 0, torch.full_like(ids, -1), ids_full)
            other = G.marlin_masked_moe(x, arena, comp, w, mode="filtered", workspace=ws).float()
            tol = 3e-2 * float(ref_full.abs().max()) + 1e-6
            d_cf = float((res["compact"] - res["filtered"]).abs().max())
            d_sum = float((res["compact"] + other - ref_full).abs().max())
            dead_ok = True
            if n_live == 0:
                dead_ok = float(res["compact"].abs().max()) == 0.0
            ok = d_cf <= tol and d_sum <= tol and dead_ok
            all_ok &= ok
            say(rows, "parity", T=t, live=n_live, lanes=t * k, compact_vs_filtered=f"{d_cf:.3e}",
                compact_plus_rest_vs_full=f"{d_sum:.3e}", tol=f"{tol:.3e}", dead_zero=dead_ok, PASS=ok)
            if not ok:
                continue
            fns = {
                "full": full,
                "filtered": lambda: G.marlin_masked_moe(x, arena, ids, w, mode="filtered", workspace=ws),
                "zero_row": lambda: G.marlin_masked_moe(x, arena, ids, w, mode="zero_row", workspace=ws),
                "compact": lambda: G.marlin_masked_moe(x, arena, ids, w, mode="compact", workspace=ws),
            }
            out = {}
            for name, fn in fns.items():
                out[f"{name}_eager_us"] = f"{ev_time(fn, 5, args.iters):.1f}"
                try:
                    out[f"{name}_graph_us"] = f"{graph_time(fn, args.iters):.1f}"
                except Exception as exc:  # noqa: BLE001 - report, keep going
                    out[f"{name}_graph_us"] = f"ERR:{type(exc).__name__}"
            say(rows, "call-time", T=t, live=n_live, lanes=t * k, **out)
        # the align step alone
        bs = 8 if t * k / s / 8 < 0.9 else 16 if t * k / s / 16 < 0.9 else 64
        ids_m = torch.where(torch.rand(t, k, generator=gen) < 0.5, ids_full.cpu(), torch.full_like(ids_full.cpu(), -1)).cuda()
        sgl = lambda: moe_align_block_size(ids_m, bs, s)  # noqa: E731
        ref_ = lambda: compact_align_reference(ids_m, bs, s)  # noqa: E731
        trt_ = lambda: compact_align_triton(ids_m, bs, s)  # noqa: E731
        same = all(torch.equal(a, b) for a, b in zip(ref_(), trt_()))
        all_ok &= same
        # formhp-detalign-1031: the deterministic drop-in of the sgl align (-1 bucket first, ascending lanes per expert): the structure
        # equals the sgl op's (total, expert_ids of the used blocks, the multiset of sorted ids), the time against it, eager and in a graph
        det = lambda: moe_align_block_size_det(ids_m, bs, s)  # noqa: E731
        d_st, d_ex, d_tot = det()
        g_st, g_ex, g_tot = sgl()
        nblk = int(g_tot) // bs
        det_struct = (int(d_tot) == int(g_tot) and torch.equal(d_ex[:nblk], g_ex[:nblk])
                      and torch.equal(torch.sort(d_st[: int(d_tot)]).values, torch.sort(g_st[: int(g_tot)]).values))
        all_ok &= det_struct
        say(rows, "det-align-time", T=t, block=bs, structure_equals_sgl=det_struct, sgl_eager_us=f"{ev_time(sgl, 5, args.iters):.1f}",
            sgl_graph_us=f"{graph_time(sgl, args.iters):.1f}", det_eager_us=f"{ev_time(det, 5, args.iters):.1f}",
            det_graph_us=f"{graph_time(det, args.iters):.1f}")
        say(rows, "align-time", T=t, block=bs, triton_equals_reference=same, sgl_eager_us=f"{ev_time(sgl, 5, args.iters):.1f}",
            sgl_graph_us=f"{graph_time(sgl, args.iters):.1f}", ref_eager_us=f"{ev_time(ref_, 5, args.iters):.1f}",
            ref_graph_us=f"{graph_time(ref_, args.iters):.1f}", triton_eager_us=f"{ev_time(trt_, 5, args.iters):.1f}",
            triton_graph_us=f"{graph_time(trt_, args.iters):.1f}")
    say(rows, "call-parity-all", PASS=all_ok)


def bench_align(rows, args):
    """formhp-detalign-1031 (2/2): the align alone at decode AND prefill lane counts (``--align-tokens``, T x k lanes, a tier's ids with ~50 % dead
    lanes, ``--slots`` buckets): the in-tree sgl atomics align against the deterministic drop-in (multi-CTA counting sort above 192 lanes,
    one program below), the torch stable sort that formb228 ran at prefill (``--torch-ref``), structure check against the sgl op, eager and in
    a CUDA graph. The acceptance of the deterministic form: <= the sgl align + 10 % at prefill sizes."""
    from flliper.srt.layers.moe.formhp_compact_align import compact_align_reference, moe_align_block_size_det
    from flliper.srt.layers.moe.fused_moe_triton import moe_align_block_size

    s, k = args.slots, args.topk
    gen = torch.Generator().manual_seed(11)
    for t in args.align_tokens:
        ids = torch.randint(0, s, (t, k), generator=gen, dtype=torch.int32)
        ids = torch.where(torch.rand(t, k, generator=gen) < 0.5, ids, torch.full_like(ids, -1)).cuda()
        bs = next((b for b in (8, 16, 32, 48, 64) if t * k / s / b < 0.9), 64)
        sgl = lambda: moe_align_block_size(ids, bs, s)  # noqa: E731
        det = lambda: moe_align_block_size_det(ids, bs, s)  # noqa: E731
        g_st, g_ex, g_tot = sgl()
        d_st, d_ex, d_tot = det()
        nblk = int(g_tot) // bs
        ok = (int(d_tot) == int(g_tot) and torch.equal(d_ex[:nblk], g_ex[:nblk])
              and torch.equal(torch.sort(d_st[: int(d_tot)]).values, torch.sort(g_st[: int(g_tot)]).values)
              and all(torch.equal(a, b) for a, b in zip(det(), det())))
        out = dict(T=t, lanes=t * k, block=bs, structure_equals_sgl_and_repeatable=ok,
                   sgl_eager_us=f"{ev_time(sgl, 5, args.iters):.1f}", sgl_graph_us=f"{graph_time(sgl, args.iters):.1f}",
                   det_eager_us=f"{ev_time(det, 5, args.iters):.1f}", det_graph_us=f"{graph_time(det, args.iters):.1f}")
        if args.torch_ref:
            ref = lambda: compact_align_reference(ids, bs, s, keep_dead=True)  # noqa: E731
            out["torch_stable_sort_eager_us"] = f"{ev_time(ref, 3, max(5, args.iters // 5)):.1f}"
        say(rows, "det-align-prefill", **out)


def bench_conv(rows, args):
    import flliper.srt.layers.quantization.nvfp4_expert_layout_kernels as K
    import flliper.srt.layers.quantization.nvfp4_expert_layouts as L

    e = args.conv_experts
    free_gib = torch.cuda.mem_get_info()[0] / 2**30
    need = e * 2.637 * 3 / 1024 + 1.0
    if free_gib < need:
        say(rows, "conv-skip", reason=f"needs {need:.1f} GiB free, has {free_gib:.1f}")
        return
    nb = rand_native(e, seed=11)
    mb = K.native_to_marlin_gpu(nb)
    torch.cuda.synchronize()
    say(rows, "conv-default", DEFAULT_BLOCK=K.DEFAULT_BLOCK, env=os.environ.get(K.LAYOUT_BLOCK_ENV))
    for blk in (128, 256, 512, 1024, 2048):
        m2n = ev_time(lambda: K.convert_block(mb, L.NATIVE, block=blk), 2, 10)
        n2m = ev_time(lambda: K.convert_block(nb, L.MARLIN, block=blk), 2, 10)
        say(rows, "conv-block", BLOCK=blk, experts=e, m2n_ms_layer=f"{m2n / 1e3:.3f}", m2n_ms_chunk_x48=f"{m2n / 1e3 * 48:.1f}",
            n2m_ms_layer=f"{n2m / 1e3:.3f}", n2m_ms_chunk_x48=f"{n2m / 1e3 * 48:.1f}")
    d = ev_time(lambda: K.convert_block(mb, L.NATIVE), 2, 10)
    say(rows, "conv-default-timing", m2n_ms_layer=f"{d / 1e3:.3f}", m2n_ms_chunk_x48=f"{d / 1e3 * 48:.1f}",
        target_ms_chunk=30, threshold_ms_chunk=60)


def bench_scratch(rows, args):
    import flliper.srt.layers.moe.formhp_host_prefill_arith as A
    import flliper.srt.layers.moe.formhp_host_prefill_moe as M
    import flliper.srt.layers.quantization.nvfp4_expert_layout_kernels as K

    e = args.conv_experts
    free_gib = torch.cuda.mem_get_info()[0] / 2**30
    need = e * 2.637 * 4 / 1024 + 1.0
    if free_gib < need:
        say(rows, "scratch-skip", reason=f"needs {need:.1f} GiB free, has {free_gib:.1f}")
        return
    nb = rand_native(e, seed=13)
    arena = K.native_to_marlin_gpu(nb)
    torch.cuda.synchronize()
    say(rows, "scratch-impl", auto_picks=M.conversion_impl(arena), fused_env=os.environ.get(A.FUSED_LAYOUT_ENV))
    ids_all = list(range(e))
    fused = A.convert_for_prefill(arena, ids=ids_all[:16], impl="fused")
    gather = A.convert_for_prefill(arena, ids=ids_all[:16], impl="gather")
    same = all(torch.equal(getattr(fused, f).contiguous().view(torch.uint8), getattr(gather, f).contiguous().view(torch.uint8))
               for f in ("w13", "w2", "s13", "s2"))
    say(rows, "scratch-parity", fused_equals_gather=same, PASS=same)
    if not same:
        return
    for wave in (8, 32, e):
        ids = ids_all[:wave]
        out = {}
        for impl in ("auto", "fused", "gather"):
            ms = ev_time(lambda: A.convert_for_prefill(arena, ids=ids, impl=impl), 2, 5 if impl == "gather" else 10) / 1e3  # ev_time is us -> ms
            out[f"{impl}_us_per_expert"] = f"{ms * 1e3 / wave:.1f}"
            out[f"{impl}_ms_layer_x{e}"] = f"{ms * e / wave:.3f}"
            out[f"{impl}_ms_chunk_x48"] = f"{ms * e / wave * 48:.1f}"
        ms = ev_time(lambda: M.convert_scratch(arena, ids), 2, 10) / 1e3  # ev_time is us -> ms
        out["convert_scratch_us_per_expert"] = f"{ms * 1e3 / wave:.1f}"
        say(rows, "scratch-time", wave=wave, **out, target_ms_chunk=30, threshold_ms_chunk=60)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--only", choices=("call", "conv", "scratch", "align"), default=None)
    ap.add_argument("--align-tokens", type=int, nargs="+", default=[4, 16, 48, 300, 1024, 2048, 8192, 16384],
                    help="det-align-prefill rows: tokens T (lanes = T x topk)")
    ap.add_argument("--torch-ref", action="store_true", help="also time the torch stable-sort reference (what formb228 ran at prefill)")
    ap.add_argument("--tokens", type=int, nargs="+", default=[1, 4, 8, 32, 300, 2048, 8192])
    ap.add_argument("--live", type=float, nargs="+", default=[1.0, 0.3, 0.075, 0.0])
    ap.add_argument("--slots", type=int, default=92, help="arena slots of the tier (host tier 92)")
    ap.add_argument("--topk", type=int, default=10)
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--conv-experts", type=int, default=134)
    args = ap.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("needs a CUDA device (run inside a booked gpuq window, CUDA_VISIBLE_DEVICES=<idx>)")
    rows = []
    say(rows, "device", dev=torch.cuda.get_device_name(0), cc=torch.cuda.get_device_capability(0), t0=time.strftime("%FT%T"))
    if args.only in (None, "call"):
        bench_call(rows, args)
    if args.only in (None, "align"):
        bench_align(rows, args)
    if args.only in (None, "conv"):
        bench_conv(rows, args)
    if args.only in (None, "scratch"):
        bench_scratch(rows, args)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(rows, f, indent=1)
        print("FORMHP-N wrote", args.out)


if __name__ == "__main__":
    main()
