#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""formhp-prec12-1030 MICROBENCH: one Form B expert layer in PREFILL, W4A16 Marlin vs W4A4 flashinfer-CUTLASS vs W4A8 Marlin-int8.

 This measures; it switches nothing.

One card per run, inside a throw-away container that sees exactly that card (``--gpus device=<uuid>``, resolved on the host BY NVML
NAME, never by index); the script checks the card name itself (``--card``). Rows per kernel and prefill size (default 512 / 2048 /
8192 tokens, cut into the exchange's 2048-row sub-chunks like production):

  marlin            formhp_marlin_grouped.marlin_masked_moe forced to w4a16 on the Marlin arena -- the production call, the DEFAULT
  w4a4_cutlass      the arena switch's pipeline path: per-wave Marlin->native conversion + flashinfer cutlass_fused_moe (NVFP4 x NVFP4,
                    FP4 tensor cores, sm_120 only)
  w4a4_cutlass_k    kernel only: the same call on experts already in the native layout (what a native-resident arena would cost)
  w4a8_marlin       the arena switch's pipeline path: per-wave NVFP4 -> int4-g32 requantisation + vendored vLLM Marlin W4A8 (int8 TC)
  w4a8_marlin_k     kernel only: Marlin W4A8 on experts already requantised (what an int4-g32-resident arena would cost)
  chain_w4a4/_w4a8  the OLD exprec int8 chain (the "veraltete langsame", for the record; --kernels to include)
  convert rows      native conversion / int4 requantisation of the whole tier once (what the pipeline paths pay per call)

Error columns (first --err-rows rows of the first sub-chunk): rel_rms against a BF16-ACTIVATION reference on the exact NVFP4 weight
values (x bf16, gate/up fp32, h rounded to bf16, down fp32) and against Marlin W4A16; for w4a8 also the weight requantisation error
alone (weight_rel_rms). The arena is SYNTHETIC but NVFP4-faithful: Gaussian weights quantised with the ModelOpt rule (per-16 e4m3
block scale, per-expert fp32 global scale), activations randn x --act-std.

START (on the rig host, card free, NF server stopped; writes JSON + log next to --out). Caches: the docker volume formb-flashinfer
already holds flashinfer 0.7.0's sm_120 CUTLASS MoE (0.7.0/120f/cached_ops/fused_moe_120.so, built 25.10.); $CACHE/tvm-ffi holds the
Marlin W4A8 modules built by --prebuild-only (no GPU) -- otherwise the first call JIT-compiles (minutes), outside the timing:

    IMG=flliper:0.1.0-formb204pd-cu130; SUB=/srv/rootfs; WT=$SUB/srv/flliper/wt-fl-prec12-1030
    OUT=$SUB; CACHE=$OUT/cache
    for name in 5090 3080; do
      uuid=$(nvidia-smi --query-gpu=name,uuid --format=csv,noheader | grep "$name" | head -1 | cut -d, -f2 | xargs)
      timeout -s KILL 3600 docker run --rm --name formhp-expprec-$name --gpus device=$uuid --ipc=host \\
        -v $WT:/wt:ro -v $OUT:/out -v $CACHE:/cache -v formb-flashinfer:/root/.cache/flashinfer -e PYTHONPATH=/wt/python \\
        -e TVM_FFI_CACHE_DIR=/cache/tvm-ffi -e TRITON_CACHE_DIR=/cache/triton -w /wt --entrypoint python3 $IMG \\
        devtools/formhp_expprec_bench_1030.py --card $name --out /out/expprec_$name.json > $OUT/expprec_$name.log 2>&1
    done

  (3080: w4a4_cutlass* are skipped -- no FP4 tensor cores; w4a8_marlin* run on its sm_86.)
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from typing import Callable, Dict, List, Optional, Tuple

import torch

H, I = 2560, 640
FLOP_PER_LOOKUP = 2 * (H * 2 * I + I * H)
PEAKS = {  # datasheet dense peaks (TFLOPS / TOPS); 3080 BF16 = the measured GA10X unlock value
    "5090": {"bf16": 209.5, "int8": 838.0, "fp4": 1676.0},
    "3080": {"bf16": 109.8, "int8": 238.0, "fp4": 0.0},
}
E2M1_POS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


# ---------------------------------------------------------------------------------------------------------------------------------
# synthetic NVFP4 arena (ModelOpt quantisation of Gaussian weights)
# ---------------------------------------------------------------------------------------------------------------------------------
def nvfp4_quantize(w: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """fp32 [n, N, K] -> (codes uint8 [n, N, K/2] low nibble = even k, e4m3 block scales [n, N, K/16], fp32 global [n])."""
    n, N, K = w.shape
    gamax = w.abs().amax(dim=(1, 2)).clamp_min(1e-12)
    gs = gamax / (6.0 * 448.0)
    blk = w.view(n, N, K // 16, 16)
    s = (blk.abs().amax(dim=-1) / 6.0 / gs.view(n, 1, 1)).clamp(max=448.0).to(torch.float8_e4m3fn)
    sf = s.to(torch.float32) * gs.view(n, 1, 1)
    v = blk / sf.clamp_min(1e-30).unsqueeze(-1)
    grid = torch.tensor(E2M1_POS, device=w.device)
    idx = (v.abs().unsqueeze(-1) - grid).abs().argmin(dim=-1)                  # nearest magnitude code 0..7
    code = (idx | ((v < 0).to(torch.long) << 3)).to(torch.uint8).view(n, N, K)
    packed = (code[..., 0::2] | (code[..., 1::2] << 4)).contiguous()
    return packed, s, gs


def make_arena(E: int, dev: torch.device, seed: int, w_std: float):
    from flliper.srt.layers.quantization import nvfp4_expert_layout_kernels as K
    from flliper.srt.layers.quantization import nvfp4_expert_layouts as L

    g = torch.Generator(device=dev).manual_seed(seed)
    parts = {k: [] for k in ("w13", "s13", "g13", "w2", "s2", "g2")}
    for c0 in range(0, E, 8):
        c = min(8, E - c0)
        a, b, gg = nvfp4_quantize(torch.randn(c, 2 * I, H, generator=g, device=dev) * w_std)
        parts["w13"].append(a), parts["s13"].append(b), parts["g13"].append(gg)
        a, b, gg = nvfp4_quantize(torch.randn(c, H, I, generator=g, device=dev) * w_std)
        parts["w2"].append(a), parts["s2"].append(b), parts["g2"].append(gg)
    cat = {k: torch.cat(v) for k, v in parts.items()}
    # the ModelOpt Marlin path keeps ONE w13 global scale (gate == up): the generator above already gives one per expert
    nb = L.native_block_from_checkpoint(cat["w13"], cat["w2"], cat["s13"], cat["s2"], cat["g13"], cat["g2"])
    mb = K.native_to_marlin_gpu(nb)
    return nb, mb


def routing_prefill(T: int, k: int, E: int, share: float, seed: int):
    g = torch.Generator().manual_seed(seed)
    scores = torch.rand(T, E, generator=g)
    perm = scores.argsort(dim=1)[:, :k].to(torch.int32)
    live = torch.rand(T, k, generator=g) < share
    slots = torch.where(live, perm, torch.full_like(perm, -1))
    w = torch.rand(T, k, generator=g)
    return slots, torch.where(slots >= 0, w, torch.zeros_like(w))


# ---------------------------------------------------------------------------------------------------------------------------------
# reference
# ---------------------------------------------------------------------------------------------------------------------------------
def bf16_reference(nb, h: torch.Tensor, slots: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    from flliper.srt.layers.moe import formhp_exp_measure as M

    T = int(h.shape[0])
    out = torch.zeros((T, H), dtype=torch.float32, device=h.device)
    lk = M.compact(slots, w, int(nb.num_experts))
    for e in lk.used:
        m = lk.slot == e
        tok = lk.tok[m]
        d13, d2 = M.dequant_native(nb, [e])
        y = M.expert_bf16_ref(h.index_select(0, tok), d13[0], d2[0])
        out.index_add_(0, tok, y * lk.weight[m].unsqueeze(1))
    return out


def rel_rms(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.double(), b.double()
    den = float(b.pow(2).mean().sqrt())
    return float((a - b).pow(2).mean().sqrt()) / (den if den > 0 else 1.0)


# ---------------------------------------------------------------------------------------------------------------------------------
# kernels
# ---------------------------------------------------------------------------------------------------------------------------------
def kernels_for(card: str, mb, nb, nb_full_native, w4a8_full, wave: int) -> Dict[str, Callable]:
    from flliper.srt.layers.moe import formhp_exp_measure as M
    from flliper.srt.layers.moe import formhp_exprec as xp
    from flliper.srt.layers.moe.formhp_marlin_grouped import marlin_masked_moe

    def marlin(h, s, w):
        with xp.force("w4a16"):
            return marlin_masked_moe(h, mb, s, w, masked_weights=True, out_fp32=True)

    def compact_call(fn):
        def f(h, s, w):
            lk = M.compact(s, w, int(mb.num_experts))
            out = torch.zeros((int(h.shape[0]), H), dtype=torch.float32, device=h.device)
            if lk.tok.numel():
                out.index_add_(0, lk.tok, fn(h.index_select(0, lk.tok), lk.slot, lk.weight, h).to(torch.float32))
            return out
        return f

    ks: Dict[str, Callable] = {"marlin": marlin}
    if card == "5090":
        ks["w4a4_cutlass"] = lambda h, s, w: M.tier_call(h, mb, s, w, "cutlass", wave=wave)
        in2 = {}

        def cut(rows, ids, ww, h):
            if "v" not in in2:
                in2["v"] = M.calibrate_in2(nb_full_native(), rows, ids)
            return M.cutlass_call(rows, nb_full_native(), ids, ww, M.in13_dynamic(h), in2["v"])
        ks["w4a4_cutlass_k"] = compact_call(cut)
    ks["w4a8_marlin"] = lambda h, s, w: M.tier_call(h, mb, s, w, "marlin_w4a8", wave=wave)
    ks["w4a8_marlin_k"] = compact_call(lambda rows, ids, ww, h: M.marlin_w4a8_call(rows, w4a8_full(), ids, ww))
    ks["chain_w4a4"] = lambda h, s, w: xp.run_chain(h, mb, s, w, "w4a4", out_fp32=True)
    ks["chain_w4a8"] = lambda h, s, w: xp.run_chain(h, mb, s, w, "w4a8", out_fp32=True)
    return ks


def _autotuned(fn) -> None:
    try:
        from flashinfer.autotuner import autotune
    except Exception as exc:  # noqa: BLE001 -- named, then the default tactic is timed
        print(f"# flashinfer autotune unavailable ({type(exc).__name__}: {exc}); default tactic", flush=True)
        fn()
        return
    with autotune(True):
        fn()


def time_chunks(fn, chunks, reps: int, warmup: int) -> float:
    for _ in range(warmup):
        for c in chunks:
            fn(*c)
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        for c in chunks:
            fn(*c)
        b.record()
        b.synchronize()
        ts.append(a.elapsed_time(b) * 1000.0)
    return statistics.median(ts)


def timed(fn, reps: int = 3) -> float:
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(ts)


# ---------------------------------------------------------------------------------------------------------------------------------
# prebuild (no GPU): the JIT modules of both measurement kernels, compiled for sm_120 (and sm_86 for Marlin W4A8)
# ---------------------------------------------------------------------------------------------------------------------------------
def prebuild(archs: List[str], flashinfer: bool) -> Dict[str, str]:
    import os

    res: Dict[str, str] = {}
    from flliper.jit_kernel import gptq_marlin_repack as R
    from flliper.jit_kernel import moe_wna16_marlin as MW
    from flliper.jit_kernel.utils import override_jit_cuda_arch

    for arch in archs:
        major, minor = (int(v) for v in arch.split("."))
        for name, fn in (("moe_wna16_marlin_a8 bf16", lambda: MW._jit_moe_wna16_marlin_a8_module(torch.bfloat16)),
                         ("gptq_marlin_repack_a8", R._jit_gptq_marlin_repack_a8_module)):
            t0 = time.time()
            try:
                with override_jit_cuda_arch(major, minor):
                    fn()
                res[f"{name} sm{major}{minor}"] = f"ok {time.time() - t0:.0f}s"
            except Exception as exc:  # noqa: BLE001 -- the error IS the result
                res[f"{name} sm{major}{minor}"] = f"FAILED {type(exc).__name__}: {str(exc)[-1500:]}"
            print(json.dumps({k: v[:300] for k, v in res.items()}), flush=True)
    if flashinfer:
        os.environ.setdefault("FLASHINFER_CUDA_ARCH_LIST", "12.0f")
        t0 = time.time()
        try:
            from flashinfer.jit.fused_moe import gen_cutlass_fused_moe_sm120_module

            gen_cutlass_fused_moe_sm120_module(False).build()
            res["flashinfer cutlass_fused_moe sm120"] = f"ok {time.time() - t0:.0f}s"
        except Exception as exc:  # noqa: BLE001
            res["flashinfer cutlass_fused_moe sm120"] = f"FAILED {type(exc).__name__}: {str(exc)[-1500:]}"
    return res


# ---------------------------------------------------------------------------------------------------------------------------------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--card", choices=("5090", "3080"), help="the card this container must see (checked by name)")
    ap.add_argument("--experts", type=int, default=0, help="arena slots of the tier (0 = 160 on a 5090, 64 on a 3080)")
    ap.add_argument("--share", type=float, default=0.0, help="this tier's share of the lookups (0 = 0.5 host / 0.15 peer)")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--rows", default="512,2048,8192")
    ap.add_argument("--sub-chunk", type=int, default=2048, help="rows per call (production prefill sub-chunk); 0 = whole T")
    ap.add_argument("--kernels", default="marlin,w4a4_cutlass,w4a4_cutlass_k,w4a8_marlin,w4a8_marlin_k,chain_w4a4,chain_w4a8")
    ap.add_argument("--wave", type=int, default=32, help="experts per conversion wave of the pipeline paths")
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--err-rows", type=int, default=256)
    ap.add_argument("--no-fi-autotune", dest="fi_autotune", action="store_false",
                    help="time flashinfer's default CUTLASS tactic instead of the autotuned one")
    ap.add_argument("--w-std", type=float, default=0.02)
    ap.add_argument("--act-std", type=float, default=1.5)
    ap.add_argument("--seed", type=int, default=20261030)
    ap.add_argument("--out", default="")
    ap.add_argument("--prebuild-only", action="store_true", help="no GPU: JIT-build Marlin W4A8 (sm_120 + sm_86) and flashinfer's "
                    "sm_120 CUTLASS MoE into the caches, then exit")
    ap.add_argument("--prebuild-archs", default="12.0,8.6")
    ap.add_argument("--no-flashinfer-prebuild", action="store_true")
    a = ap.parse_args(argv)

    if a.prebuild_only:
        res = prebuild([x for x in a.prebuild_archs.split(",") if x], not a.no_flashinfer_prebuild)
        print("PREBUILD " + json.dumps(res, indent=1), flush=True)
        if a.out:
            with open(a.out, "w") as f:
                json.dump(res, f, indent=1)
        return 0 if all(v.startswith("ok") for v in res.values()) else 1

    if not a.card:
        ap.error("--card is required (the card is named, never indexed)")
    from flliper.srt.layers.moe import formhp_exp_measure as M
    from flliper.srt.layers.moe import formhp_exprec as xp

    if torch.cuda.device_count() != 1:
        print(f"REFUSED: the container must see exactly one card (sees {torch.cuda.device_count()}); pass --gpus device=<uuid>")
        return 2
    dev = torch.device("cuda", 0)
    name = torch.cuda.get_device_name(dev)
    if a.card not in name:
        print(f"REFUSED: --card {a.card} but the visible card is {name!r}")
        return 2
    torch.cuda.set_device(dev)
    card = xp.card_of(dev) or a.card
    E = a.experts or (160 if card == "5090" else 64)
    share = a.share or (0.5 if card == "5090" else 0.15)
    peaks = PEAKS[card]
    want = [k for k in a.kernels.split(",") if k and (card == "5090" or not k.startswith("w4a4_cutlass"))]
    print(f"# card={card} ({name}) experts={E} share={share} k={a.k} rows={a.rows} sub_chunk={a.sub_chunk} wave={a.wave} "
          f"kernels={want}", flush=True)
    t0 = time.time()
    nb, mb = make_arena(E, dev, a.seed, a.w_std)
    torch.cuda.synchronize()
    print(f"# arena built in {time.time() - t0:.1f}s ({mb.nbytes() / 2**20:.0f} MiB Marlin)", flush=True)

    cache: Dict[str, object] = {}
    conv_rows = []

    def nb_full_native():
        if "nb" not in cache:
            cache["nb"] = M.native_wave(mb, list(range(E)))
        return cache["nb"]

    def w4a8_full():
        if "w8" not in cache:
            blk, info = M.requant_w4a8(nb_full_native(), with_error=True)
            cache["w8"], cache["w8info"] = blk, info
        return cache["w8"]

    if card == "5090" and any(k.startswith("w4a4_cutlass") for k in want):
        ms = timed(lambda: M.native_wave(mb, list(range(E))))
        conv_rows.append(dict(card=card, phase="convert", kernel="marlin->native (whole tier)", ms=round(ms, 2), experts=E))
    if any(k.startswith("w4a8_marlin") for k in want):
        nbn = nb_full_native()
        ms = timed(lambda: M.requant_w4a8(nbn), reps=2)
        w4a8_full()
        conv_rows.append(dict(card=card, phase="convert", kernel="native->int4-g32 requant+repack (whole tier)", ms=round(ms, 2),
                              experts=E, weight_rel_rms=round(cache["w8info"].get("weight_rel_rms", float("nan")), 5)))
    for r in conv_rows:
        print(json.dumps(r), flush=True)

    fns = kernels_for(card, mb, nb, nb_full_native, w4a8_full, a.wave)
    rows_out: List[dict] = []
    for T in [int(x) for x in a.rows.split(",") if x]:
        slots, w = routing_prefill(T, a.k, E, share, a.seed + T)
        h = (torch.randn(T, H, generator=torch.Generator().manual_seed(T)) * a.act_std).to(torch.bfloat16).to(dev)
        sc = a.sub_chunk if a.sub_chunk > 0 else T
        chunks = [(h[s:s + sc], slots[s:s + sc].to(dev), w[s:s + sc].to(dev)) for s in range(0, T, sc)]
        lookups = int((slots >= 0).sum())
        flops = FLOP_PER_LOOKUP * lookups
        R = min(a.err_rows, int(chunks[0][0].shape[0]))
        ref = bf16_reference(nb, chunks[0][0][:R], chunks[0][1][:R], chunks[0][2][:R])
        ym = None
        with xp.phase_scope("prefill"):
            if "marlin" in fns:
                ym = fns["marlin"](*chunks[0])[:R]
            for kern in want:
                fn = fns.get(kern)
                if fn is None:
                    continue
                try:
                    if kern.startswith("w4a4_cutlass") and a.fi_autotune:
                        _autotuned(lambda: [fn(*c) for c in chunks])   # flashinfer picks its CUTLASS tactics (as a server warm-up)
                    y = fn(*chunks[0])[:R]          # first call: JIT builds happen here, outside the timing
                    torch.cuda.synchronize()
                    us = time_chunks(fn, chunks, a.reps, a.warmup)
                except Exception as exc:  # noqa: BLE001 -- named in the table
                    print(f"prefill T={T} {kern}: FAILED {type(exc).__name__}: {str(exc)[:600]}", flush=True)
                    rows_out.append(dict(card=card, phase="prefill", rows=T, kernel=kern, error=f"{type(exc).__name__}: {exc}"[:600]))
                    continue
                cls = "bf16" if kern == "marlin" else ("fp4" if kern.startswith("w4a4_cutlass") else "int8")
                tops = flops / us / 1e6
                row = dict(card=card, phase="prefill", rows=T, kernel=kern, us=round(us, 1), lookups=lookups,
                           tok_per_s_layer=round(T / us * 1e6, 0), tops=round(tops, 2),
                           pct_peak=round(100 * tops / peaks[cls], 1) if peaks[cls] else None, peak_class=cls,
                           rel_rms_vs_bf16=round(rel_rms(y, ref), 5),
                           rel_rms_vs_marlin=round(rel_rms(y, ym), 5) if ym is not None else None,
                           finite=bool(torch.isfinite(y).all()))
                if kern.startswith("w4a8_marlin") and "w8info" in cache:
                    row["weight_rel_rms"] = round(cache["w8info"].get("weight_rel_rms", float("nan")), 5)
                rows_out.append(row)
                print(json.dumps(row), flush=True)
    base = {r["rows"]: r["us"] for r in rows_out if r.get("kernel") == "marlin" and "us" in r}
    for r in rows_out:
        if "us" in r and r["rows"] in base:
            r["speedup_vs_marlin"] = round(base[r["rows"]] / r["us"], 3)
    if a.out:
        with open(a.out, "w") as f:
            json.dump({"card": card, "device_name": name, "experts": E, "share": share, "k": a.k, "sub_chunk": a.sub_chunk,
                       "wave": a.wave, "peaks": peaks, "convert": conv_rows, "rows": rows_out}, f, indent=1)
    print("\n| rows | kernel | us | x vs marlin | TOPS | %peak | rel_rms vs bf16 | vs marlin | w-requant |")
    print("|---|---|---|---|---|---|---|---|---|")
    for r in rows_out:
        if "us" not in r:
            print(f"| {r['rows']} | {r['kernel']} | FAILED | | | | | | |")
            continue
        print(f"| {r['rows']} | {r['kernel']} | {r['us']} | {r.get('speedup_vs_marlin')} | {r['tops']} | {r['pct_peak']} | "
              f"{r['rel_rms_vs_bf16']} | {r['rel_rms_vs_marlin']} | {r.get('weight_rel_rms', '')} |")
    for r in conv_rows:
        print(f"| convert | {r['kernel']} | {r['ms']} ms | | | | | | {r.get('weight_rel_rms', '')} |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
