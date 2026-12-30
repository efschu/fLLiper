#!/usr/bin/env python3
"""GPU smoke for the Form B online-FP8 dense set (formhp-fp8-1026): numerics + latency, BF16 vs FormhpDenseFp8LinearMethod.

    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=/w/python python3 /w/scripts/formhp/formhp_dense_fp8_smoke.py \
        [--model-dir DIR] [--tokens 1,4,16,64,256,4096] [--tune --tune-out PATH] [--list]

ONE card (the RTX 5090, sm_120). NEEDS A gpuq WINDOW (books nothing itself). Budget: ~1 min plain, ~3-5 min with
--tune; < 10 GiB VRAM (rotation copies <= 400 MiB FP8 + 800 MiB BF16 per module; the lm_head at T=4096 peaks at
~5.6 GiB: weights 1.18 + 0.59 GiB + [4096, 248320] BF16 outputs).

What it does, per module (one real dense module of each quantised kind, read from the checkpoint's safetensors):
  attn_qkv (q|k|v merged), attn_o, attn_index_qk (QSA indexer), gdn_in_proj_qkvz (in_proj_qkv|in_proj_z merged),
  gdn_out_proj, shared_gate_up (gate|up merged), shared_down, hc_mix_down / hc_mix_up (attn hyper-connection mixer),
  lm_head.
  * FP8: the REAL load path -- the module class the model builds (MergedColumnParallelLinear / RowParallelLinear /
    ReplicatedLinear / ParallelLMHead, tp_size 1) constructed while the seam is armed (formhp_dense_quant.arm), the
    BF16 checkpoint tensors through the module's quantising weight loader (shard by shard), process_weights_after_loading,
    then ``quant_method.apply`` (dynamic per-token FP8 activation x per-channel FP8 weight, cutlass fp8_scaled_mm).
    The script REFUSES (exit 2) if the seam did not give the module FormhpDenseFp8LinearMethod.
  * BF16 reference: the same constituent tensors concatenated, ``F.linear`` (what the unquantised path computes).
  * Lanes per T (same e4m3 bytes, no second copy): ``gemv`` (W8A16, formhp_fp8_gemv, T <= 16, tiles from the tune
    table or the heuristic), ``w8a8_cutlass`` / ``w8a8_torch`` / ``w8a8_triton`` / ``w8a8_vllm`` (dynamic per-token
    activation; sgl-kernel fp8_scaled_mm / torch._scaled_mm rowwise / triton_scaled_mm / vLLM cutlass_scaled_mm if
    importable, each ALONE -- a refusing backend is a
    declined lane, not a silent fallback), ``apply`` (what the model runs; ``lane`` names the choice). Errors are
    checked for every FP8 lane, all must pass.
  * Timings: ``eager_us`` (CUDA events around single calls; the launch path) and, for T <= --graph-max-t (256),
    ``graph_us``: the calls captured in a CUDA graph over ``copies`` weight copies rotated so one replay reads
    >= --rot-mib (400) MiB of FP8 weight -- 4x the 96 MB L2, so a small matrix cannot sit in L2 (smoke v2 had BF16
    graph times BELOW the HBM floor) -- replayed --replays times; per call = replay time / (replays x copies).
    Next to it ``floor_us`` (bytes / --hbm-gbps 1800) and ``graph_ratio_vs_bf16``.
  * ``--tune``: per module, the GEMV tile grid (BLOCK_N x BLOCK_K x SPLIT_K x warps) at T = 1 / 4 / 16 and the W8A8
    backends + 5 triton tiles at T = 1..256, graph-timed the same way; the best per (shape, T) goes into ``tune``
    (with % of the FP8 floor for the GEMV) and, with ``--tune-out PATH``, into the JSON table that
    ``FLLIPER_FORMHP_FP8_TUNE=PATH`` makes the model use. ``small_t`` = the measured GEMV/W8A8 crossover (summed over
    the shapes). Re-run without --tune and with the table set to see the dispatched ``apply`` lane.
  * Input x ~ N(0, 1) BF16 [T, in], fixed seed. Errors vs BF16 over the whole output (row-chunked, fp32): max_abs,
    rel = ||y8 - y16||_F / ||y16||_F, cosine. Latency: CUDA events, median of ``--iters`` calls after ``--warmup``,
    microseconds per call, BF16 and FP8; speedup = bf16_us / fp8_us (> 1: FP8 faster).
Verdict: every module x T must have cos >= --min-cos and rel <= --max-rel (W8A8: weight e4m3 RMS ratio <= 0.036 by
the WP8 bound, plus the activation's own e4m3 rounding). Latency is REPORTED, never a pass criterion.

Output: one line per module x T (human), then ONE line ``FORMHP-DENSE-FP8-SMOKE {json}``; exit 0 = numerics pass,
1 = a numerics failure (named in "failures"), 2 = setup refused (no CUDA / no native FP8 / checkpoint / seam).
``--list`` prints the module selection and exits 0 without touching a GPU (CPU check of the selection).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import sys
import time
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Sequence

MARKER = "FORMHP-DENSE-FP8-SMOKE "
#: First existing checkpoint wins. Container path first (the boot's model), then the host's caches. The dense names
#: and shapes of the dealignai and nvidia NVFP4 exports are identical (pinned by test_formhp_dense_fp8_wired_1026).
DEFAULT_MODEL_DIRS = (
    "/models/Qwen3.8-Flash-Next-ABLITERATED-NVFP4-dealignai",
    "/models/Qwen3.8-Flash-Next-ABLITERATED-NVFP4-dealignai",
    "/models/Qwen3.8-Flash-Next-NVFP4-nvidia",
)
LM = "model.language_model."


@dataclass
class ModuleSpec:
    name: str        # report key
    cls: str         # merged | row | replicated | lm_head
    prefix: str      # the module prefix the model builds (what the seam judges)
    tensors: List[str] = field(default_factory=list)  # checkpoint tensors, concatenated along dim 0 in this order


def parse_tokens(s: str) -> List[int]:
    try:
        out = [int(x) for x in str(s).split(",") if x.strip()]
    except ValueError:
        raise argparse.ArgumentTypeError(f"--tokens wants positive integers, got {s!r}") from None
    if not out or any(t <= 0 for t in out):
        raise argparse.ArgumentTypeError(f"--tokens wants positive integers, got {s!r}")
    return out


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model-dir", default="", help="checkpoint dir (default: first existing of %s)" % (DEFAULT_MODEL_DIRS,))
    p.add_argument("--tokens", type=parse_tokens, default=[1, 4, 16, 64, 256, 4096])
    p.add_argument("--iters", type=int, default=50)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--replays", type=int, default=50, help="CUDA-graph replays per (module, T, lane) (x copies calls)")
    p.add_argument("--graph-max-t", type=int, default=256, help="graph timing only for T <= this")
    p.add_argument("--rot-mib", type=float, default=400.0,
                   help="weight copies per module rotated inside the graph so each lane reads >= this many MiB of "
                        "FP8 weight per replay (>= 4x the 5090's 96 MB L2: HBM-honest timing)")
    p.add_argument("--tune", action="store_true",
                   help="sweep GEMV tiles (T=1/4/16) and W8A8 backends/tiles (T=1..256); report best + crossover")
    p.add_argument("--tune-replays", type=int, default=10)
    p.add_argument("--tune-out", default="", help="write the tune table JSON here (FLLIPER_FORMHP_FP8_TUNE reads it)")
    p.add_argument("--hbm-gbps", type=float, default=1800.0, help="bandwidth for the floor (5090 ~1.8 TB/s)")
    p.add_argument("--min-cos", type=float, default=0.998)
    p.add_argument("--max-rel", type=float, default=0.07)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--list", action="store_true", help="print the module selection and exit (no GPU)")
    return p


def resolve_model_dir(arg: str) -> Optional[str]:
    for d in ([arg] if arg else list(DEFAULT_MODEL_DIRS)):
        if d and os.path.exists(os.path.join(d, "model.safetensors.index.json")):
            return d
    return None


def load_weight_map(model_dir: str) -> Dict[str, str]:
    with open(os.path.join(model_dir, "model.safetensors.index.json")) as f:
        return json.load(f)["weight_map"]


def _first_layer(weight_map: Dict[str, str], suffix: str) -> int:
    pat = re.compile(r"^" + re.escape(LM) + r"layers\.(\d+)\." + re.escape(suffix) + r"$")
    ids = sorted(int(m.group(1)) for n in weight_map for m in [pat.match(n)] if m)
    if not ids:
        raise KeyError(f"no {LM}layers.N.{suffix} in the checkpoint")
    return ids[0]


def select_modules(weight_map: Dict[str, str]) -> List[ModuleSpec]:
    """One module of each quantised kind, from the first full-attention layer (A) and the first GDN layer (G)."""
    a = _first_layer(weight_map, "self_attn.q_proj.weight")
    g = _first_layer(weight_map, "linear_attn.in_proj_qkv.weight")
    A, G = f"{LM}layers.{a}.", f"{LM}layers.{g}."
    specs = [
        # the model drops ".self_attn" from the attention module path (Qwen4Exp load_weights)
        ModuleSpec("attn_qkv", "merged", f"{A}qkv_proj", [f"{A}self_attn.{x}_proj.weight" for x in "qkv"]),
        ModuleSpec("attn_o", "row", f"{A}o_proj", [f"{A}self_attn.o_proj.weight"]),
        ModuleSpec("attn_index_qk", "replicated", f"{A}indexer.index_qk_proj", [f"{A}self_attn.indexer.index_qk_proj.weight"]),
        ModuleSpec("gdn_in_proj_qkvz", "merged", f"{G}linear_attn.in_proj_qkvz",
                   [f"{G}linear_attn.in_proj_qkv.weight", f"{G}linear_attn.in_proj_z.weight"]),
        ModuleSpec("gdn_out_proj", "row", f"{G}linear_attn.out_proj", [f"{G}linear_attn.out_proj.weight"]),
        ModuleSpec("shared_gate_up", "merged", f"{G}mlp.shared_expert.gate_up_proj",
                   [f"{G}mlp.shared_expert.gate_proj.weight", f"{G}mlp.shared_expert.up_proj.weight"]),
        ModuleSpec("shared_down", "row", f"{G}mlp.shared_expert.down_proj", [f"{G}mlp.shared_expert.down_proj.weight"]),
        ModuleSpec("hc_mix_down", "replicated", f"{G}attn_hyper_connection.input_mix_weight_down",
                   [f"{G}attn_hyper_connection.input_mix_weight_down.weight"]),
        ModuleSpec("hc_mix_up", "replicated", f"{G}attn_hyper_connection.input_mix_weight_up",
                   [f"{G}attn_hyper_connection.input_mix_weight_up.weight"]),
        ModuleSpec("lm_head", "lm_head", "lm_head", ["lm_head.weight"]),
    ]
    missing = [t for s in specs for t in s.tensors if t not in weight_map]
    if missing:
        raise KeyError(f"checkpoint lacks {missing}")
    return specs


# ------------------------------------------------------------------------------------------------ GPU half
def _read(model_dir: str, weight_map: Dict[str, str], names: Sequence[str]):
    from safetensors import safe_open

    out = []
    for n in names:
        with safe_open(os.path.join(model_dir, weight_map[n]), framework="pt", device="cpu") as f:
            out.append(f.get_tensor(n))
    return out


def _build_fp8(spec: ModuleSpec, parts):
    """The module class the model builds, constructed ARMED on cuda, loaded through its quantising loader."""
    import torch

    from flliper.srt import formhp_dense_quant as fdq
    from flliper.srt.layers.quantization.formhp_dense_fp8 import FormhpDenseFp8LinearMethod

    rows = [int(p.shape[0]) for p in parts]
    k = int(parts[0].shape[1])
    fdq.arm(dense=True, head=True)
    try:
        with torch.device("cuda"):
            if spec.cls == "merged":
                from flliper.srt.layers.linear import MergedColumnParallelLinear

                layer = MergedColumnParallelLinear(k, rows, bias=False, quant_config=None, prefix=spec.prefix,
                                                   tp_rank=0, tp_size=1, params_dtype=torch.bfloat16)
            elif spec.cls == "row":
                from flliper.srt.layers.linear import RowParallelLinear

                layer = RowParallelLinear(k, rows[0], bias=False, quant_config=None, reduce_results=False,
                                          prefix=spec.prefix, tp_rank=0, tp_size=1, params_dtype=torch.bfloat16)
            elif spec.cls == "replicated":
                from flliper.srt.layers.linear import ReplicatedLinear

                layer = ReplicatedLinear(k, rows[0], bias=False, quant_config=None, prefix=spec.prefix,
                                         params_dtype=torch.bfloat16)
            else:
                from flliper.srt.layers.vocab_parallel_embedding import ParallelLMHead

                layer = ParallelLMHead(rows[0], k, quant_config=None, prefix=spec.prefix, enable_tp=False,
                                       params_dtype=torch.bfloat16)
    finally:
        fdq.disarm()
    if not isinstance(layer.quant_method, FormhpDenseFp8LinearMethod):
        raise RuntimeError(f"{spec.name}: the armed seam gave {type(layer.quant_method).__name__}, not the FP8 method")
    loader = layer.weight.weight_loader
    if spec.cls == "merged":
        for sid, p in enumerate(parts):
            loader(layer.weight, p, sid)
    else:
        loader(layer.weight, parts[0])
    layer.quant_method.process_weights_after_loading(layer)
    if layer.weight.dtype != torch.float8_e4m3fn:
        raise RuntimeError(f"{spec.name}: weight is {layer.weight.dtype} after the load, not e4m3")
    return layer


def _time_us(fn, iters: int, warmup: int) -> float:
    """EAGER: CUDA events around single calls (includes launch / CPU gaps -- the launch path, not the GEMM)."""
    import torch

    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        e.synchronize()
        times.append(s.elapsed_time(e) * 1000.0)
    return statistics.median(times)


def _graph_us(fn_i, copies: int, replays: int, warmup: int) -> Optional[float]:
    """HBM-HONEST GPU time per call: ``fn_i(i)`` for i in 0..copies-1 (each call on its OWN weight copy, together
    >= --rot-mib, i.e. several times the 5090's 96 MB L2) captured in ONE CUDA graph, replayed back to back; the
    replay time divided by replays x copies. None if the lane cannot be captured (named in graph_errors)."""
    import torch

    def body():
        for i in range(copies):
            fn_i(i)

    try:
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):  # first launches (triton JIT, cuBLAS/cutlass handles) outside the capture
            body()
            body()
        torch.cuda.current_stream().wait_stream(side)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            body()
        for _ in range(warmup):
            g.replay()
        torch.cuda.synchronize()
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(replays):
            g.replay()
        e.record()
        e.synchronize()
        us = s.elapsed_time(e) * 1000.0 / (replays * copies)
        del g
        return us
    except Exception as exc:  # noqa: BLE001 -- reported, never fatal
        print(f"  graph capture failed: {type(exc).__name__}: {str(exc)[:200]}", flush=True)
        return None


def _floor_us(out_rows: int, k: int, T: int, weight_bytes_per_elem: float, scale_bytes: int, gbps: float) -> float:
    """Bandwidth floor: weight (+ per-row scale) + BF16 activation in + BF16 output out, at ``gbps`` GB/s."""
    nbytes = out_rows * k * weight_bytes_per_elem + scale_bytes + T * k * 2 + T * out_rows * 2
    return nbytes / (gbps * 1e9) * 1e6


def _errors(y8, y16, chunk_rows: int = 256):
    max_abs, se, sr, dot, n8 = 0.0, 0.0, 0.0, 0.0, 0.0
    for r0 in range(0, y16.shape[0], chunk_rows):
        a, b = y8[r0:r0 + chunk_rows].float(), y16[r0:r0 + chunk_rows].float()
        d = a - b
        max_abs = max(max_abs, float(d.abs().max()))
        se += float((d * d).sum())
        sr += float((b * b).sum())
        dot += float((a * b).sum())
        n8 += float((a * a).sum())
    rel = (se / sr) ** 0.5 if sr > 0 else 0.0
    cos = dot / ((n8 ** 0.5) * (sr ** 0.5)) if n8 > 0 and sr > 0 else 0.0
    return max_abs, rel, cos


def gemv_sweep_configs(n: int, k: int, sm: int = 170) -> List[tuple]:
    """The GEMV tile grid --tune measures for one shape: BLOCK_N x BLOCK_K x SPLIT_K x warps (stages 3), pruned to
    splits that keep >= 2 k-tiles per split and are not already far past 4 CTAs per SM without splitting."""
    out = []
    for bn in (16, 32, 64, 128):
        ctas = -(-n // bn)
        for bk in (128, 256, 512):
            if bk > max(128, k):
                continue
            for split in (1, 2, 4, 8, 16):
                if split > 1 and (k // split < 2 * bk or ctas * split // 2 >= 4 * sm):
                    continue
                for warps in (4, 8):
                    out.append((bn, bk, split, warps, 3))
    return out


W8A8_TRITON_TILES = ("16,64,256", "32,64,256", "64,64,256", "32,128,128", "64,128,128")


def run(args, model_dir: str, specs: List[ModuleSpec]) -> int:
    import math
    import types

    import torch
    import torch.nn.functional as F

    t0 = time.time()
    if not torch.cuda.is_available():
        return _emit({"ok": False, "refused": "no CUDA device"}, 2)
    dev = torch.cuda.current_device()
    cc = torch.cuda.get_device_capability(dev)
    name = torch.cuda.get_device_name(dev)
    sm = torch.cuda.get_device_properties(dev).multi_processor_count
    from flliper.srt.layers.quantization import formhp_fp8_gemv as g
    from flliper.srt.layers.quantization.fp8_utils import cutlass_fp8_supported

    if not cutlass_fp8_supported(dev):
        return _emit({"ok": False, "refused": f"{name} sm_{cc[0]}{cc[1]}: no native FP8 GEMM"}, 2)
    weight_map = load_weight_map(model_dir)
    report: Dict[str, dict] = {}
    failures: List[str] = []
    graph_errors: List[str] = []
    tune = {"gemv": {}, "w8a8": {}, "measured": {}}
    gen = torch.Generator(device="cuda").manual_seed(args.seed)
    tune_gemv_t = [t for t in (1, 4, 16) if t <= g.GEMV_MAX_ROWS]
    tune_w8a8_t = [1, 4, 16, 32, 64, 128, 256]
    for spec in specs:
        parts = _read(model_dir, weight_map, spec.tensors)
        w16 = torch.cat(parts, dim=0).to("cuda", torch.bfloat16) if len(parts) > 1 else parts[0].to("cuda", torch.bfloat16)
        layer = _build_fp8(spec, parts)
        del parts
        meth = layer.quant_method
        out_rows, k = int(w16.shape[0]), int(w16.shape[1])
        fp8_bytes = out_rows * k + out_rows * 4
        copies = max(1, math.ceil(args.rot_mib * 2**20 / fp8_bytes))
        # rotation copies: every graph call reads weights nobody read since > --rot-mib ago (L2 cannot hold them)
        w16s = [w16] + [w16.clone() for _ in range(copies - 1)]
        views = [layer] + [types.SimpleNamespace(weight=layer.weight.t().clone().t(),
                                                 weight_scale=layer.weight_scale.clone())
                           for _ in range(copies - 1)]
        key = g.shape_key(out_rows, k)
        rec = {"shape": [out_rows, k], "prefix": spec.prefix, "tensors": spec.tensors, "copies": copies,
               "gemv_default_cfg": {str(b): list(g.default_gemv_config(b, out_rows, k, sm)) for b in tune_gemv_t},
               "tokens": {}}
        timings_for_tune = {}
        for T in sorted(set(args.tokens) | (set(tune_gemv_t + tune_w8a8_t) if args.tune else set())):
            x = torch.randn(T, k, device="cuda", dtype=torch.bfloat16, generator=gen)
            y16 = F.linear(x, w16)
            lanes = {"bf16": lambda i, x=x: F.linear(x, w16s[i])}
            if T <= g.GEMV_MAX_ROWS:
                lanes["gemv"] = lambda i, x=x: meth.apply_w8a16(views[i], x)
            for b in g.W8A8_BACKENDS:
                lanes[f"w8a8_{b}"] = _w8a8_lane(meth, views, x, b, g)
            lanes["apply"] = lambda i, x=x: meth.apply(views[i], x)
            r = {"lane": meth.lane(x), "errors": {}, "graph_us": {}, "eager_us": {}}
            ok = True
            for lname, fn in lanes.items():
                if lname == "bf16":
                    continue
                y = fn(0)
                if y is None:
                    if lname != "w8a8_cutlass" and lname.startswith("w8a8_"):  # an optional backend refusing is data, not a failure
                        r.setdefault("declined", []).append(lname)
                        continue
                    failures.append(f"{spec.name}@T={T} {lname}: lane declined")
                    ok = False
                    continue
                m2, r2, c2 = _errors(y[:, :out_rows], y16)
                del y
                r["errors"][lname] = {"max_abs": m2, "rel": r2, "cos": c2}
                if not (c2 >= args.min_cos and r2 <= args.max_rel):
                    failures.append(f"{spec.name}@T={T} {lname}: cos {c2:.5f} rel {r2:.4f}")
                    ok = False
            del y16
            in_report = T in args.tokens
            for lname in r.get("declined", []):
                lanes.pop(lname)
            if in_report:
                for lname, fn in lanes.items():
                    r["eager_us"][lname] = _time_us(lambda fn=fn: fn(0), args.iters, args.warmup)
            if T <= args.graph_max_t:
                for lname, fn in lanes.items():
                    if not in_report and lname == "apply":
                        continue
                    v = _graph_us(fn, copies, args.replays if in_report else args.tune_replays, 2)
                    r["graph_us"][lname] = v
                    if v is None:
                        graph_errors.append(f"{spec.name}@T={T} {lname}")
            gb = r["graph_us"].get("bf16")
            r["floor_us"] = {"bf16": _floor_us(out_rows, k, T, 2, 0, args.hbm_gbps),
                             "fp8": _floor_us(out_rows, k, T, 1, out_rows * 4, args.hbm_gbps)}
            r["graph_ratio_vs_bf16"] = {n_: (v / gb if v and gb else None) for n_, v in r["graph_us"].items()
                                        if n_ != "bf16"}
            r["ok"] = ok
            timings_for_tune[T] = r
            if in_report:
                rec["tokens"][str(T)] = r
                fmt = lambda v: f"{v:8.1f}" if v else "     n/a"  # noqa: E731
                gu, eu = r["graph_us"], r["eager_us"]
                print(f"{spec.name:18s} [{out_rows:6d}x{k:5d}] T={T:5d} lane={r['lane']:5s} {'ok' if ok else 'FAIL'}  "
                      f"floor bf16 {r['floor_us']['bf16']:7.1f} fp8 {r['floor_us']['fp8']:7.1f}", flush=True)
                for lname in lanes:
                    e = r["errors"].get(lname, {})
                    print(f"{'':20s}{lname:14s} graph {fmt(gu.get(lname))} us  eager {fmt(eu.get(lname))} us"
                          + (f"  rel {e['rel']:.4f} cos {e['cos']:.6f}" if e else ""), flush=True)
            # ---- tune: GEMV tiles at T in 1/4/16, W8A8 backends + triton tiles at T in 1..256
            if args.tune and T in tune_gemv_t:
                best = None
                for cfg in gemv_sweep_configs(out_rows, k, sm):
                    v = _graph_us(lambda i, x=x, cfg=cfg: meth.apply_w8a16(views[i], x, cfg=cfg), copies,
                                  args.tune_replays, 2)
                    if v is not None and (best is None or v < best[0]):
                        best = (v, list(cfg))
                if best:
                    tune["gemv"].setdefault(key, {})[str(T)] = best[1]
                    tune["measured"].setdefault(key, {}).setdefault(str(T), {})["gemv"] = {
                        "us": best[0], "cfg": best[1], "pct_of_fp8_floor": 100.0 * r["floor_us"]["fp8"] / best[0]}
            if args.tune and T in tune_w8a8_t:
                cands = list(g.W8A8_BACKENDS) + [f"triton:{t}" for t in W8A8_TRITON_TILES]
                best = None
                for b in cands:
                    if f"w8a8_{b}" in r.get("declined", []):
                        continue
                    if b in g.W8A8_BACKENDS and f"w8a8_{b}" in r["graph_us"]:
                        v = r["graph_us"][f"w8a8_{b}"]
                    else:
                        lane_fn = _w8a8_lane(meth, views, x, b, g)
                        if lane_fn(0) is None:  # refused: a capture would time only the activation quant
                            continue
                        v = _graph_us(lane_fn, copies, args.tune_replays, 2)
                    if v is not None and (best is None or v < best[0]):
                        best = (v, b)
                if best:
                    if T >= 16:
                        tune["w8a8"].setdefault(key, {})[str(T)] = best[1]
                    tune["measured"].setdefault(key, {}).setdefault(str(T), {})["w8a8"] = {
                        "us": best[0], "backend": best[1], "bf16_us": r["graph_us"].get("bf16")}
            del x
        report[spec.name] = rec
        del layer, w16, w16s, views
        torch.cuda.empty_cache()
    out = {
        "ok": not failures, "failures": failures, "graph_errors": graph_errors, "device": name, "cc": f"sm_{cc[0]}{cc[1]}",
        "sms": sm, "model_dir": model_dir, "tokens": args.tokens, "iters": args.iters, "warmup": args.warmup,
        "replays": args.replays, "graph_max_t": args.graph_max_t, "hbm_gbps": args.hbm_gbps, "rot_mib": args.rot_mib,
        "small_t_in_effect": small_t_in_effect(), "tune_table_in_effect": os.environ.get("FLLIPER_FORMHP_FP8_TUNE", ""),
        "thresholds": {"min_cos": args.min_cos, "max_rel": args.max_rel},
        "modules": report,
    }
    if args.tune:
        tune["small_t"] = crossover_small_t(tune["measured"])
        out["tune"] = tune
        if args.tune_out:
            try:
                with open(args.tune_out, "w") as f:
                    json.dump({k_: tune[k_] for k_ in ("small_t", "gemv", "w8a8")}, f, indent=1, sort_keys=True)
                out["tune_out"] = args.tune_out
            except OSError as exc:
                out["tune_out_error"] = f"{type(exc).__name__}: {exc}"
    out["peak_vram_gib"] = torch.cuda.max_memory_allocated() / 2**30
    out["elapsed_s"] = time.time() - t0
    return _emit(out, 0 if not failures else 1)


def _w8a8_lane(meth, views, x, backend: str, g):
    """One W8A8 backend ALONE: cutlass through the method (the parent apply); torch / triton straight through
    formhp_fp8_gemv.w8a8_gemm, so a refusing backend shows as a declined lane instead of silently timing cutlass."""
    if backend == "cutlass":
        return lambda i: meth.apply_w8a8(views[i], x, backend="cutlass")
    return lambda i: g.w8a8_gemm(x, views[i].weight, views[i].weight_scale, backend)


def small_t_in_effect() -> int:
    from flliper.srt.layers.quantization.formhp_dense_fp8 import FormhpDenseFp8LinearMethod

    return FormhpDenseFp8LinearMethod().small_t()


def crossover_small_t(measured: Dict[str, dict]) -> int:
    """Largest GEMV row bucket (0 / 1 / 4 / 16) up to which the tuned GEMV beats the best W8A8 summed over all
    measured shapes at EVERY bucket up to it (the forward pays the sum)."""
    small_t = 0
    for b in (1, 4, 16):
        gsum = wsum = 0.0
        for per in measured.values():
            m = per.get(str(b), {})
            if "gemv" in m and "w8a8" in m:
                gsum += m["gemv"]["us"]
                wsum += m["w8a8"]["us"]
        if gsum == 0.0 or gsum > wsum:
            break
        small_t = b
    return small_t


def _emit(obj: dict, code: int) -> int:
    print(MARKER + json.dumps(obj, sort_keys=True), flush=True)
    return code


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    model_dir = resolve_model_dir(args.model_dir)
    if model_dir is None:
        return _emit({"ok": False, "refused": f"no checkpoint at {args.model_dir or DEFAULT_MODEL_DIRS}"}, 2)
    try:
        specs = select_modules(load_weight_map(model_dir))
    except KeyError as exc:
        return _emit({"ok": False, "refused": f"module selection: {exc}", "model_dir": model_dir}, 2)
    if args.list:
        return _emit({"ok": True, "list": True, "model_dir": model_dir, "modules": [asdict(s) for s in specs]}, 0)
    try:
        return run(args, model_dir, specs)
    except RuntimeError as exc:  # seam / load refusals are setup failures, by name
        return _emit({"ok": False, "refused": f"{type(exc).__name__}: {exc}", "model_dir": model_dir}, 2)


if __name__ == "__main__":
    sys.exit(main())
