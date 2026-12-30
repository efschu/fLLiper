#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""attnbench worker: ONE card, ONE process -- per-layer microbench of the Qwen3.8-Flash-Next (NF) layer parts.

Started by ``attnbench.py``, once a card, with the server's own kernels.

WHAT. For each chunk width T in --widths (default 2048, 4096, 8192, 16384) the time in ms of ONE layer, split in the parts
the server launches, each part through the SAME launcher the server uses:

  QSA attention layer (full_attention, layer 3 of 4):
    gemm.qkv          q+gate / k / v projection (BF16 [13312, 2560], one GEMM, checkpoint weights layer 3)
    gemm.idx_proj     indexer q/k projection (BF16 [640, 2560])
    idx.select        QSAIndexer.select_prefill_tokens: TileLang MQA logits + fast top-k + expand (real, with prefix)
    qsa.rows.std      sparse_attn_rows_triton, config as the server runs it (env unset)
    qsa.rows.ovr      the same with FLLIPER_FORCE_QSA_ROWS_CONFIG=sm<arch>:inf=32/8/2 (the spill-free override)
    qsa.prefill.std   prefix-free first chunk: sparse_gqa_fwd_interface_triton (+ .ovr: FLLIPER_PDFLIP_QSA_PREFILL_CONFIG)
    idx.select0       the indexer chain without prefix (first chunk)
    gemm.o_proj       output projection (BF16 [2560, 6144])
  GDN layer (linear_attention):
    gemm.gdn_qkvz / gemm.gdn_ba / gdn.conv (causal_conv1d_fn) / gdn.gating (fused_gdn_gating) /
    gdn.chunk (TritonGDNKernel.extend = chunk_gated_delta_rule, 16 q/k heads, 48 v heads, state fp32) /
    gdn.norm (RMSNormGated + z) / gemm.gdn_out
  Dense part (every layer):
    dense.hc_attn / dense.hc_mlp   GatedResidual.read + combine (the layer's two hyper-connection halves; fused read
                                   where the tree serves it, torch.compile fallback elsewhere -- what THIS card takes)
    dense.shared      shared expert (gate_up GEMM, silu*mul, down GEMM)
    dense.router      router GEMM [512, 2560]

NOT in it (named, never silently left out): q/k RMSNorm + RoPE + KV-pool write (memory bound, a few ms), indexer
compress/rope/norm of the K state, routed experts (Form B expert tier), the PLE of layer 1, top-k softmax of the router,
the gate multiply. The orchestrator adds the parts to layer totals; the JSON keeps every part.

Weights: the REAL checkpoint tensors of layer 0 (GDN) and layer 3 (attention) when --model is readable (BF16 as in the
checkpoint, no requantisation); random BF16 of the checkpoint's shapes otherwise (printed). Timing is value independent.

Kernel spill/registers: after the QSA launches the Triton caches of ``_sparse_attn_rows_fwd`` / ``_sparse_gqa_prefill``
are read (n_regs, local bytes per thread = spill stack, shared bytes, warps) -- cheap, in process, no cuobjdump.

Every part runs in its own try/except: one broken part never costs the card's other numbers (``errors`` in the JSON).
A time budget (--budget-s) skips what is left instead of overrunning the window (``skipped``).
No import of this module touches CUDA; the module-level code is stdlib only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import struct
import sys
import time
import traceback
import zlib
from types import SimpleNamespace

SCHEMA = 1

# NF geometry (config.json text_config); ``load_geometry`` re-reads it from the checkpoint when --model is readable
GEOM_BUILTIN = dict(
    hidden=2560, hq=24, hkv=2, head_dim=256, attn_q_out=12288, attn_kv_out=512, attn_o_in=6144,
    idx_heads=4, idx_kv_heads=1, idx_dim=128, idx_budget=2048, idx_ratio=4, idx_qk_out=640,
    group_topk=512, topk_cols=2051,
    gdn_qkv=10240, gdn_z=6144, gdn_ba=96, gdn_out_in=6144, gdn_hk=16, gdn_hv=48, gdn_dk=128, gdn_dv=128, conv_w=4,
    hc_count=4, hc_lowrank=320, rms_eps=1e-6,
    shared_inter=640, router_out=512,
    layers=48, full_attention_interval=4,
)
ATTN_LAYER, GDN_LAYER = 3, 0  # checkpoint layers whose weights are used (layer 3 = first full_attention, layer 0 = linear)

# part id -> (layer kind, label); the orchestrator composes layers from these
PARTS = [
    "gemm.qkv", "gemm.idx_proj", "idx.select", "idx.select0", "qsa.rows.std", "qsa.rows.ovr",
    "qsa.prefill.std", "qsa.prefill.ovr", "gemm.o_proj",
    "gemm.gdn_qkvz", "gemm.gdn_ba", "gdn.conv", "gdn.gating", "gdn.chunk", "gdn.norm", "gemm.gdn_out",
    "dense.hc_attn", "dense.hc_mlp", "dense.shared", "dense.router", "dense.hc_gemm",
]
RANK = {  # run order = priority under the time budget (what the table needs first)
    "qsa.rows.std": 0, "qsa.rows.ovr": 1, "gdn.chunk": 2, "gemm.qkv": 3, "gemm.o_proj": 4, "gemm.gdn_qkvz": 5,
    "gemm.gdn_out": 6, "dense.shared": 7, "dense.router": 8, "idx.select": 9, "gemm.idx_proj": 10, "gdn.conv": 11,
    "gdn.gating": 12, "gdn.norm": 13, "gemm.gdn_ba": 14, "dense.hc_attn": 15, "dense.hc_mlp": 16,
    "qsa.prefill.std": 17, "qsa.prefill.ovr": 18, "idx.select0": 19, "dense.hc_gemm": 20,
}


def _log(msg: str) -> None:
    print(f"ATTNBENCH-WORKER {time.strftime('%H:%M:%SZ', time.gmtime())} {msg}", flush=True)


# ---------------------------------------------------------------------------------------------------- checkpoint

def _st_header(path: str) -> dict:
    with open(path, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        return json.loads(fh.read(n))


def load_geometry(model_dir: str):
    """(geometry, source). Shapes of layer 3 / layer 0 from the safetensors headers (no tensor is read); the builtin
    NF numbers when the checkpoint is not readable. A shape that disagrees with the builtin one is returned as the
    checkpoint says and named in ``source``."""
    g = dict(GEOM_BUILTIN)
    if not model_dir:
        return g, "builtin NF numbers"
    try:
        cfg = json.load(open(os.path.join(model_dir, "config.json")))
        tc = cfg.get("text_config", cfg)
        g.update(hidden=int(tc["hidden_size"]), hq=int(tc["num_attention_heads"]), hkv=int(tc["num_key_value_heads"]),
                 head_dim=int(tc["head_dim"]), idx_heads=int(tc["indexer_n_heads"]), idx_kv_heads=int(tc["indexer_kv_heads"]),
                 idx_dim=int(tc["indexer_head_dim"]), idx_budget=int(tc["indexer_budget"]),
                 idx_ratio=int(tc["indexer_compress_ratio"]), gdn_hk=int(tc["linear_num_key_heads"]),
                 gdn_hv=int(tc["linear_num_value_heads"]), gdn_dk=int(tc["linear_key_head_dim"]),
                 gdn_dv=int(tc["linear_value_head_dim"]), conv_w=int(tc["linear_conv_kernel_dim"]),
                 hc_count=int(tc["hc_count"]), hc_lowrank=int(tc["hc_lowrank"]), rms_eps=float(tc["rms_norm_eps"]),
                 shared_inter=int(tc["shared_expert_intermediate_size"]), layers=int(tc["num_hidden_layers"]),
                 full_attention_interval=int(tc["full_attention_interval"]))
        g["topk_cols"] = g["idx_budget"] + g["idx_ratio"] - 1
        g["group_topk"] = g["idx_budget"] // g["idx_ratio"]
        idx = json.load(open(os.path.join(model_dir, "model.safetensors.index.json")))["weight_map"]
        pre = "model.language_model.layers."
        shapes = {}
        for fname in sorted({idx[k] for k in idx if k.startswith(pre + f"{ATTN_LAYER}.") or k.startswith(pre + f"{GDN_LAYER}.")}):
            h = _st_header(os.path.join(model_dir, fname))
            for k, v in h.items():
                if (k.startswith(pre + f"{ATTN_LAYER}.") or k.startswith(pre + f"{GDN_LAYER}.")) and "experts." not in k:
                    shapes[k[len(pre):]] = (v["dtype"], v["shape"])
        a = f"{ATTN_LAYER}.self_attn."
        g.update(attn_q_out=shapes[a + "q_proj.weight"][1][0], attn_kv_out=shapes[a + "k_proj.weight"][1][0],
                 attn_o_in=shapes[a + "o_proj.weight"][1][1], idx_qk_out=shapes[a + "indexer.index_qk_proj.weight"][1][0])
        n = f"{GDN_LAYER}.linear_attn."
        g.update(gdn_qkv=shapes[n + "in_proj_qkv.weight"][1][0], gdn_z=shapes[n + "in_proj_z.weight"][1][0],
                 gdn_ba=shapes[n + "in_proj_a.weight"][1][0] + shapes[n + "in_proj_b.weight"][1][0],
                 gdn_out_in=shapes[n + "out_proj.weight"][1][1])
        g["router_out"] = shapes[f"{ATTN_LAYER}.mlp.gate.weight"][1][0]
        dts = sorted({v[0] for v in shapes.values()})
        g["checkpoint_dtypes"] = dts
        return g, f"checkpoint headers ({model_dir}); dtypes {','.join(dts)}"
    except Exception as exc:  # noqa: BLE001 -- builtin numbers are the NF numbers
        return g, f"builtin NF numbers (checkpoint not readable: {type(exc).__name__}: {exc})"


def plan_need_mib(g: dict, width: int, prefix: int) -> dict:
    """Rough peak device MiB per part at one width (inputs + outputs + scratch), used to skip a width that cannot fit
    instead of letting the allocator die. Deliberately generous; the parts free their tensors between widths."""
    t = width
    mib = lambda b: int(b / (1 << 20)) + 1  # noqa: E731
    q = t * g["hq"] * g["head_dim"] * 2
    out = {
        "qsa.rows": mib(q * 3 + t * g["topk_cols"] * 4 * 3 + (prefix + t + 640) * g["hkv"] * g["head_dim"] * 2),
        "qsa.prefill": mib(q * 3 + t * g["topk_cols"] * 4 * 2 + 3 * t * g["hkv"] * g["head_dim"] * 2),
        "idx.select": mib(160 * (1 << 20) + t * (g["topk_cols"] + g["group_topk"]) * 4 * 2),
        "gdn.chunk": mib(t * g["gdn_qkv"] * 2 * 3 + t * g["gdn_hv"] * g["gdn_dv"] * 2 * 4
                         + (t // 64 + 1) * g["gdn_hv"] * g["gdn_dk"] * g["gdn_dv"] * 4 * 2),
        "gemm": mib(t * (g["attn_q_out"] + g["attn_kv_out"] * 2 + g["gdn_qkv"] + g["gdn_z"]) * 2 * 2),
        "dense": mib(t * g["hc_count"] * g["hidden"] * 2 * 8),
    }
    out["peak"] = max(out.values())
    return out


def need_family(pid: str) -> str:
    """Key of ``plan_need_mib`` a part is checked against."""
    if pid.startswith("gemm."):
        return "gemm"
    if pid.startswith("dense."):
        return "dense"
    if pid.startswith("qsa.rows"):
        return "qsa.rows"
    if pid.startswith("qsa.prefill"):
        return "qsa.prefill"
    if pid.startswith("idx."):
        return "idx.select"
    return "gdn.chunk"


# ---------------------------------------------------------------------------------------------------- timing

class Clock:
    """CUDA-event timing (or perf_counter on cpu: only for the harness's own unit test)."""

    def __init__(self, torch, device):
        self.torch, self.device = torch, device
        self.cuda = device.type == "cuda"

    def sync(self):
        if self.cuda:
            self.torch.cuda.synchronize()

    def once(self, fn) -> float:
        """ms of one call, synchronised on both sides (the first call carries the compile)."""
        self.sync()
        if self.cuda:
            a = self.torch.cuda.Event(enable_timing=True)
            b = self.torch.cuda.Event(enable_timing=True)
            a.record()
            fn()
            b.record()
            b.synchronize()
            return float(a.elapsed_time(b))
        t0 = time.perf_counter()
        fn()
        return (time.perf_counter() - t0) * 1000.0

    def measure(self, fn, *, min_reps=3, max_reps=12, budget_ms=1500.0) -> dict:
        first = self.once(fn)  # compile / autotune / lazy init
        warm = self.once(fn)
        ts = []
        spent = 0.0
        while len(ts) < max_reps and (len(ts) < min_reps or spent < budget_ms):
            ms = self.once(fn)
            ts.append(ms)
            spent += ms
        return dict(ms_med=statistics.median(ts), ms_min=min(ts), ms_max=max(ts), reps=len(ts),
                    first_ms=first, warm_ms=warm)


# ---------------------------------------------------------------------------------------------------- weights

class Weights:
    """The layer-0 / layer-3 tensors, real when readable. Everything lands on the device in BF16 (checkpoint dtype)."""

    def __init__(self, torch, device, model_dir: str, g: dict, mode: str):
        self.torch, self.device, self.g = torch, device, g
        self.source = "random"
        self.t = {}
        self.real_missing = []
        handle = {}
        if mode == "real" and model_dir and os.path.isdir(model_dir):
            try:
                from safetensors import safe_open

                idx = json.load(open(os.path.join(model_dir, "model.safetensors.index.json")))["weight_map"]
                pre = "model.language_model.layers."
                for k, fname in idx.items():
                    if k.startswith(pre + f"{ATTN_LAYER}.") or k.startswith(pre + f"{GDN_LAYER}."):
                        if "experts." in k:
                            continue
                        if fname not in handle:
                            handle[fname] = safe_open(os.path.join(model_dir, fname), framework="pt", device="cpu")
                        self.t[k[len(pre):]] = handle[fname].get_tensor(k).to(device)
                self.source = f"checkpoint ({model_dir}) layers {GDN_LAYER}/{ATTN_LAYER}"
            except Exception as exc:  # noqa: BLE001 -- random weights of the same shapes
                self.source = f"random (checkpoint read failed: {type(exc).__name__}: {exc})"
                self.t = {}

    def get(self, key: str, shape, dtype=None):
        torch = self.torch
        dtype = dtype or torch.bfloat16
        t = self.t.get(key)
        if t is not None and tuple(t.shape) == tuple(shape):
            return t.to(dtype) if t.dtype != dtype else t
        if self.t:
            self.real_missing.append(key)
        gen = torch.Generator(device="cpu").manual_seed(zlib.crc32(key.encode()) & 0x7FFFFFFF)
        return (torch.randn(*shape, generator=gen) * 0.02).to(self.device, dtype)


# ---------------------------------------------------------------------------------------------------- parts

class Ctx:
    """Everything a part builder needs; torch is imported once, lazily."""

    def __init__(self, args, torch, device):
        self.args, self.torch, self.device = args, torch, device
        self.clock = Clock(torch, device)
        self.g, self.geom_source = load_geometry(args.model)
        self.arch = 0
        if device.type == "cuda":
            major, minor = torch.cuda.get_device_capability(device)
            self.arch = major * 10 + minor
        self.w = Weights(torch, device, args.model, self.g, args.weights)
        self.prefix = int(args.prefix)
        self.kernel_info = []
        self.notes = []

    def randn(self, *shape, dtype=None, scale=1.0, seed=0):
        """Random activations generated ON the device (a 16k x 10240 CPU randn costs seconds and 0.7 GB of host RAM)."""
        torch = self.torch
        gen = torch.Generator(device=self.device).manual_seed(1234 + int(seed))
        x = torch.randn(*shape, device=self.device, generator=gen, dtype=torch.float32) * scale
        return x.to(dtype or torch.bfloat16)


def _linear_builder(ctx: Ctx, wkey, out_f, in_f):
    torch = ctx.torch

    def build(t):
        w = wkey() if callable(wkey) else wkey
        x = ctx.randn(t, in_f, seed=t)

        def fn():
            return torch.nn.functional.linear(x, w)
        return fn
    return build


def build_parts(ctx: Ctx):
    """part id -> builder(width) -> zero-arg closure. Builders import their kernels lazily so a missing module
    costs that part only."""
    torch, g, w = ctx.torch, ctx.g, ctx.w
    parts = {}
    a = f"{ATTN_LAYER}.self_attn."
    n = f"{GDN_LAYER}.linear_attn."
    cache = {}

    def weight_qkv():
        if "qkv" not in cache:
            cache["qkv"] = torch.cat([
                w.get(a + "q_proj.weight", (g["attn_q_out"], g["hidden"])),
                w.get(a + "k_proj.weight", (g["attn_kv_out"], g["hidden"])),
                w.get(a + "v_proj.weight", (g["attn_kv_out"], g["hidden"]))], dim=0).contiguous()
        return cache["qkv"]

    def weight_qkvz():
        if "qkvz" not in cache:
            cache["qkvz"] = torch.cat([
                w.get(n + "in_proj_qkv.weight", (g["gdn_qkv"], g["hidden"])),
                w.get(n + "in_proj_z.weight", (g["gdn_z"], g["hidden"]))], dim=0).contiguous()
        return cache["qkvz"]

    def weight_ba():
        if "ba" not in cache:
            half = g["gdn_ba"] // 2
            cache["ba"] = torch.cat([
                w.get(n + "in_proj_b.weight", (half, g["hidden"])),
                w.get(n + "in_proj_a.weight", (half, g["hidden"]))], dim=0).contiguous()
        return cache["ba"]

    parts["gemm.qkv"] = _linear_builder(ctx, weight_qkv, g["attn_q_out"] + 2 * g["attn_kv_out"], g["hidden"])
    parts["gemm.idx_proj"] = _linear_builder(
        ctx, lambda: w.get(a + "indexer.index_qk_proj.weight", (g["idx_qk_out"], g["hidden"])), g["idx_qk_out"], g["hidden"])
    parts["gemm.o_proj"] = _linear_builder(
        ctx, lambda: w.get(a + "o_proj.weight", (g["hidden"], g["attn_o_in"])), g["hidden"], g["attn_o_in"])
    parts["gemm.gdn_qkvz"] = _linear_builder(ctx, weight_qkvz, g["gdn_qkv"] + g["gdn_z"], g["hidden"])
    parts["gemm.gdn_ba"] = _linear_builder(ctx, weight_ba, g["gdn_ba"], g["hidden"])
    parts["gemm.gdn_out"] = _linear_builder(
        ctx, lambda: w.get(n + "out_proj.weight", (g["hidden"], g["gdn_out_in"])), g["hidden"], g["gdn_out_in"])
    parts["dense.router"] = _linear_builder(
        ctx, lambda: w.get(f"{ATTN_LAYER}.mlp.gate.weight", (g["router_out"], g["hidden"])), g["router_out"], g["hidden"])

    # ---- shared expert: gate_up GEMM, silu*mul, down GEMM
    def build_shared(t):
        gate = w.get(f"{ATTN_LAYER}.mlp.shared_expert.gate_proj.weight", (g["shared_inter"], g["hidden"]))
        up = w.get(f"{ATTN_LAYER}.mlp.shared_expert.up_proj.weight", (g["shared_inter"], g["hidden"]))
        down = w.get(f"{ATTN_LAYER}.mlp.shared_expert.down_proj.weight", (g["hidden"], g["shared_inter"]))
        gu = torch.cat([gate, up], dim=0).contiguous()
        x = ctx.randn(t, g["hidden"], seed=t)
        silu_and_mul = None
        try:
            from sgl_kernel import silu_and_mul as _sam  # the server's fused activation

            _sam(torch.zeros(2, 2 * g["shared_inter"], dtype=torch.bfloat16, device=ctx.device))  # probe: the call, not just the import
            silu_and_mul = _sam
        except Exception as exc:  # noqa: BLE001 -- torch ops: the part names it
            note = f"dense.shared: sgl_kernel.silu_and_mul unusable ({type(exc).__name__}), torch silu*mul used"
            if note not in ctx.notes:
                ctx.notes.append(note)

        def fn():
            h = torch.nn.functional.linear(x, gu)
            if silu_and_mul is not None:
                h = silu_and_mul(h)
            else:
                h = torch.nn.functional.silu(h[:, :g["shared_inter"]]) * h[:, g["shared_inter"]:]
            return torch.nn.functional.linear(h, down)
        return fn
    parts["dense.shared"] = build_shared

    # ---- hyper-connection halves: the tree's own GatedResidual (read + combine)
    def hc_module(which):
        key = "hc_" + which
        if key in cache:
            return cache[key]
        from flliper.srt.layers.hyperconnection import GatedResidual, HyperConnectionConfig

        cfg = HyperConnectionConfig(hc_count=g["hc_count"], hidden_size=g["hidden"], params_dtype=torch.bfloat16,
                                    hc_lowrank=g["hc_lowrank"], rms_norm_eps=g["rms_eps"], hc_per_branch_norm=True)
        prev = torch.get_default_dtype()
        torch.set_default_dtype(torch.bfloat16)
        try:
            with torch.device(ctx.device):
                mod = GatedResidual(cfg, use_mix=True, use_combine=True, quant_config=None, prefix=f"layers.{ATTN_LAYER}.{which}_hyper_connection")
        finally:
            torch.set_default_dtype(prev)
        pre = f"{ATTN_LAYER}.{which}_hyper_connection."
        hd = g["hc_count"] * g["hidden"]
        try:
            with torch.no_grad():
                mod.hc_norm.to(ctx.device, torch.bfloat16)
                mod.hc_norm.weight.copy_(w.get(pre + "hc_norm.weight", (hd,)))
                mod.input_mix_weight_down.weight.copy_(w.get(pre + "input_mix_weight_down.weight", (g["hc_lowrank"], hd)))
                mod.input_mix_weight_up.weight.copy_(w.get(pre + "input_mix_weight_up.weight", (hd, g["hc_lowrank"])))
                mod.block_inject_weight.weight.copy_(w.get(pre + "block_inject_weight.weight", (g["hc_count"], hd)))
        except Exception as exc:  # noqa: BLE001 -- module defaults: timing is value independent
            ctx.notes.append(f"dense.hc_{which}: real weights not copied ({type(exc).__name__}: {exc})")
        cache[key] = mod
        return mod

    def build_hc(which):
        def build(t):
            mod = hc_module(which)
            hd = g["hc_count"] * g["hidden"]
            x = ctx.randn(t, hd, seed=t)
            blk = ctx.randn(t, g["hidden"], seed=t + 1)

            def fn():
                with torch.no_grad():
                    _mixed, res = mod.read(x, None)
                    return mod.combine(blk, res)
            return fn
        return build
    def build_hc_gemm(t):
        """The two mixer GEMMs of ONE hyper-connection half (down [320, 10240], up [10240, 320]) and nothing else: the part a
        card without the tree's fused HC kernels (the V100) can be compared on."""
        hd = g["hc_count"] * g["hidden"]
        pre = f"{ATTN_LAYER}.attn_hyper_connection."
        down = w.get(pre + "input_mix_weight_down.weight", (g["hc_lowrank"], hd))
        up = w.get(pre + "input_mix_weight_up.weight", (hd, g["hc_lowrank"]))
        x = ctx.randn(t, hd, seed=t)

        def fn():
            return torch.nn.functional.linear(torch.nn.functional.linear(x, down), up)
        return fn
    parts["dense.hc_gemm"] = build_hc_gemm
    parts["dense.hc_attn"] = build_hc("attn")
    parts["dense.hc_mlp"] = build_hc("mlp")

    # ---- QSA rows kernel (std / override)
    def rows_inputs(t):
        from flliper.srt.pdflip.tools import qsa_rows_bench as qrb

        dev = ctx.device
        gen = torch.Generator(device=dev).manual_seed(65)
        total_tok = ctx.prefix + t
        pages = (total_tok + qrb.PAGE - 1) // qrb.PAGE
        perm = torch.randperm(pages + 8, device=dev, generator=gen)[:pages] + 1
        pool_rows = (pages + 9) * qrb.PAGE
        kp = (torch.randn(pool_rows, g["hkv"], g["head_dim"], device=dev, generator=gen) * 2).to(torch.float8_e4m3fn)
        vp = (torch.randn(pool_rows, g["hkv"], g["head_dim"], device=dev, generator=gen) * 2).to(torch.float8_e4m3fn)
        q = torch.randn(t, g["hq"], g["head_dim"], device=dev, generator=gen).to(torch.bfloat16)
        pos = ctx.prefix + torch.arange(t, device=dev)
        logical = qrb._selection(torch, pos, "shared", gen, dev)
        safe = logical.clamp(min=0).long()
        slots = perm[safe // qrb.PAGE] * qrb.PAGE + safe % qrb.PAGE
        rows = torch.where(logical >= 0, slots, -1).to(torch.int32).contiguous()
        del safe, slots, logical
        return q, kp, vp, rows

    def build_rows(variant):
        def build(t):
            from flliper.srt.environ import envs
            from flliper.srt.layers.attention.qsa import sparse_attn as sa

            q, kp, vp, rows = rows_inputs(t)
            scale = 1.0 / (g["head_dim"] ** 0.5)
            raw = "" if variant == "std" else f"sm{ctx.arch}:inf=32/8/2"

            def fn():
                with envs.FLLIPER_FORCE_QSA_ROWS_CONFIG.override(raw):
                    return sa.sparse_attn_rows_triton(q, kp, vp, rows, scale)

            # sanity: the override changes the launch, not the answer. 576 rows = above the table's 512-row band, so the std
            # reference is the same build as the timed std launch (a 64-row slice would pick another band)
            if variant == "ovr":
                n_chk = min(t, 576)
                with envs.FLLIPER_FORCE_QSA_ROWS_CONFIG.override(""):
                    ref = sa.sparse_attn_rows_triton(q[:n_chk], kp, vp, rows[:n_chk], scale)[0].float()
                with envs.FLLIPER_FORCE_QSA_ROWS_CONFIG.override(raw):
                    got = sa.sparse_attn_rows_triton(q[:n_chk], kp, vp, rows[:n_chk], scale)[0].float()
                ctx.notes.append(f"qsa.rows.ovr w={t}: max|ovr-std| over {n_chk} rows = {float((got - ref).abs().max()):.3g}")
                del ref, got
            return fn
        return build
    parts["qsa.rows.std"] = build_rows("std")
    parts["qsa.rows.ovr"] = build_rows("ovr")

    # ---- QSA prefix-free prefill kernel (first chunk)
    def build_prefill(variant):
        def build(t):
            from flliper.srt.environ import envs
            from flliper.srt.layers.attention.qsa import sparse_attn as sa
            from flliper.srt.pdflip.tools import qsa_rows_bench as qrb

            dev = ctx.device
            gen = torch.Generator(device=dev).manual_seed(65)
            q = torch.randn(t, g["hq"], g["head_dim"], device=dev, generator=gen).to(torch.bfloat16)
            k = torch.randn(t, g["hkv"], g["head_dim"], device=dev, generator=gen).to(torch.bfloat16)
            v = torch.randn(t, g["hkv"], g["head_dim"], device=dev, generator=gen).to(torch.bfloat16)
            idx = qrb._selection(torch, torch.arange(t, device=dev), "shared", gen, dev)
            cu = torch.tensor([0, t], dtype=torch.int32, device=dev)
            scale = 1.0 / (g["head_dim"] ** 0.5)
            raw = "" if variant == "std" else f"sm{ctx.arch}:inf=32/8/2"

            def fn():
                with envs.FLLIPER_PDFLIP_QSA_PREFILL_CONFIG.override(raw):
                    return sa.sparse_gqa_fwd_interface_triton(q, k, v, t, idx, cu, scale)
            return fn
        return build
    parts["qsa.prefill.std"] = build_prefill("std")
    parts["qsa.prefill.ovr"] = build_prefill("ovr")

    # ---- indexer selection chain (TileLang MQA logits + fast top-k + expand), the server's own method
    def build_select(prefix):
        def build(t):
            from flliper.srt.layers.attention.qsa.qsa_indexer import QSAIndexer

            dev = ctx.device
            ratio = g["idx_ratio"]
            kc = max(1, (prefix + t) // ratio)
            ns = SimpleNamespace(token_topk=g["idx_budget"], compress_ratio=ratio, block_topk=g["idx_budget"] // ratio)
            q = ctx.randn(t, g["idx_heads"], g["idx_dim"], seed=t)
            ck = ctx.randn(kc, g["idx_kv_heads"], g["idx_dim"], seed=t + 7)
            starts = torch.zeros(t, dtype=torch.int32, device=dev)
            pos = prefix + torch.arange(t, device=dev, dtype=torch.int64)
            ends = ((pos + 1) // ratio).clamp(max=kc).to(torch.int32)
            seqlens = torch.full((t,), prefix + t, dtype=torch.int32, device=dev)

            def fn():
                return QSAIndexer.select_prefill_tokens(ns, q, ck, starts, ends, pos, seqlens)
            return fn
        return build
    parts["idx.select"] = build_select(ctx.prefix)
    parts["idx.select0"] = build_select(0)

    # ---- GDN: conv, gating, chunk kernel, gated norm
    def build_conv(t):
        from flliper.srt.layers.attention.linear import gdn_backend as gb

        dev = ctx.device
        x = ctx.randn(t, g["gdn_qkv"], seed=t).transpose(0, 1)  # (dim, T) channel-last view, as the backend hands it over
        weight = w.get(n + "conv1d.weight", (g["gdn_qkv"], 1, g["conv_w"])).reshape(g["gdn_qkv"], g["conv_w"]).contiguous()
        qsl = torch.tensor([0, t], dtype=torch.int32, device=dev)
        ci = torch.tensor([0], dtype=torch.int32, device=dev)
        has = torch.tensor([ctx.prefix > 0], dtype=torch.bool, device=dev)
        dim, wm1 = g["gdn_qkv"], g["conv_w"] - 1
        layouts = (  # the pool's slot layout is (slots, dim, width-1); channel-last is the kernel's other accepted form
            lambda: torch.zeros(2, dim, wm1, dtype=torch.bfloat16, device=dev),
            lambda: torch.zeros(2, wm1, dim, dtype=torch.bfloat16, device=dev).transpose(1, 2),
        )
        last = None
        for mk in layouts:
            states = mk()

            def fn(states=states):
                return gb.causal_conv1d_fn(x, weight, None, activation="silu", conv_states=states, has_initial_state=has,
                                           cache_indices=ci, query_start_loc=qsl, seq_lens_cpu=[t])
            try:
                fn()
                return fn
            except Exception as exc:  # noqa: BLE001 -- try the other state layout
                last = exc
        raise last
    parts["gdn.conv"] = build_conv

    def build_gating(t):
        from flliper.srt.layers.attention.fla.fused_gdn_gating import fused_gdn_gating

        dev = ctx.device
        a_log = w.get(n + "A_log", (g["gdn_hv"],), torch.float32)
        dt_bias = w.get(n + "dt_bias", (g["gdn_hv"],))
        a = ctx.randn(t, g["gdn_hv"], seed=t)
        b = ctx.randn(t, g["gdn_hv"], seed=t + 1)

        def fn():
            return fused_gdn_gating(a_log.to(dev), a, b, dt_bias)
        return fn
    parts["gdn.gating"] = build_gating

    def build_chunk(t):
        from flliper.srt.layers.attention.fla.fused_gdn_gating import fused_gdn_gating
        from flliper.srt.layers.attention.linear.kernels.gdn_triton import TritonGDNKernel

        dev = ctx.device
        mixed = ctx.randn(t, g["gdn_qkv"], seed=t, scale=0.5)
        qd, kd, vd = g["gdn_hk"] * g["gdn_dk"], g["gdn_hk"] * g["gdn_dk"], g["gdn_hv"] * g["gdn_dv"]
        q, k, v = torch.split(mixed, [qd, kd, vd], dim=-1)  # strided views, as gdn_backend (qkv_dim > 8192: no fused split)
        q = q.view(1, t, g["gdn_hk"], g["gdn_dk"])
        k = k.view(1, t, g["gdn_hk"], g["gdn_dk"])
        v = v.view(1, t, g["gdn_hv"], g["gdn_dv"])
        a_log = w.get(n + "A_log", (g["gdn_hv"],), torch.float32).to(dev)
        dt_bias = w.get(n + "dt_bias", (g["gdn_hv"],))
        gg, beta = fused_gdn_gating(a_log, ctx.randn(t, g["gdn_hv"], seed=t), ctx.randn(t, g["gdn_hv"], seed=t + 1), dt_bias)
        state = torch.zeros(2, g["gdn_hv"], g["gdn_dv"], g["gdn_dk"], dtype=torch.float32, device=dev)
        ci = torch.tensor([0], dtype=torch.int32, device=dev)
        qsl = torch.tensor([0, t], dtype=torch.int32, device=dev)
        kern = TritonGDNKernel()

        def fn():
            return kern.extend(q=q, k=k, v=v, g=gg, beta=beta, ssm_states=state, cache_indices=ci, query_start_loc=qsl)
        return fn
    parts["gdn.chunk"] = build_chunk

    def build_norm(t):
        from flliper.srt.layers.attention.fla.layernorm_gated import RMSNorm as RMSNormGated

        dev = ctx.device
        kw = dict(group_size=None, norm_before_gate=True, device=dev, dtype=torch.bfloat16)
        try:
            mod = RMSNormGated(g["gdn_dv"], eps=g["rms_eps"], activation="sigmoid", **kw)
        except TypeError:
            mod = RMSNormGated(g["gdn_dv"], eps=g["rms_eps"], **kw)
        x = ctx.randn(t * g["gdn_hv"], g["gdn_dv"], seed=t)
        z = ctx.randn(t * g["gdn_hv"], g["gdn_dv"], seed=t + 1)

        def fn():
            with torch.no_grad():
                return mod(x, z)
        return fn
    parts["gdn.norm"] = build_norm
    return parts


# ---------------------------------------------------------------------------------------------------- kernel info

def read_triton_kernels(ctx: Ctx):
    """Registers / local (spill) bytes / shared / warps of every compiled variant of the two QSA kernels, from the
    Triton in-process caches. Best effort: any attribute the installed Triton does not expose is left out."""
    out = []
    try:
        from flliper.srt.layers.attention.qsa import sparse_attn as sa
    except Exception as exc:  # noqa: BLE001
        return [dict(error=f"{type(exc).__name__}: {exc}")]
    for name in ("_sparse_attn_rows_fwd", "_sparse_gqa_prefill"):
        fn = getattr(sa, name, None)
        caches = getattr(fn, "device_caches", None)
        if not caches:
            out.append(dict(kernel=name, error="no device_caches on this Triton"))
            continue
        for dev_cache in caches.values():
            kc = dev_cache[0] if isinstance(dev_cache, (tuple, list)) else dev_cache
            try:
                kernels = list(kc.values())
            except Exception:  # noqa: BLE001
                continue
            for ck in kernels:
                rec = dict(kernel=name)
                for attr in ("n_regs", "n_spills", "n_max_threads"):
                    val = getattr(ck, attr, None)
                    if val is not None:
                        rec[attr] = int(val)
                if "n_spills" in rec:
                    rec["local_bytes_per_thread"] = rec["n_spills"] * 4  # Triton: local size bytes / 4
                md = getattr(ck, "metadata", None)
                for attr in ("num_warps", "num_stages", "shared"):
                    val = getattr(md, attr, None) if md is not None else None
                    if val is None and isinstance(md, dict):
                        val = md.get(attr)
                    if val is not None:
                        rec[attr] = int(val)
                try:
                    consts = getattr(ck.src, "constants", {}) or {}
                    for key, val in consts.items():
                        if "BLOCK_N" in str(key) or "BLOCK_M" in str(key):
                            rec[str(key).strip("()'\" ,")] = val if isinstance(val, (int, float, bool)) else str(val)
                except Exception:  # noqa: BLE001
                    pass
                out.append(rec)
    return out


# ---------------------------------------------------------------------------------------------------- driver

def run(args) -> dict:
    t_start = time.time()
    deadline = t_start + float(args.budget_s)
    import torch

    device = torch.device("cuda", 0) if args.device == "cuda" else torch.device("cpu")
    ctx = Ctx(args, torch, device)
    widths = [int(x) for x in args.widths.split(",") if x]
    wanted = [p for p in (args.parts.split(",") if args.parts else PARTS) if p]
    wanted.sort(key=lambda p: RANK.get(p, 99))
    res = dict(schema=SCHEMA, kind="worker", label=args.label, started_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t_start)),
               params=dict(widths=widths, prefix=ctx.prefix, budget_s=args.budget_s, weights=args.weights, parts=wanted,
                           min_reps=args.min_reps, max_reps=args.max_reps, budget_ms=args.rep_budget_ms),
               geometry=ctx.g, geometry_source=ctx.geom_source, results=[], errors={}, skipped={}, notes=ctx.notes,
               kernel_info=[])
    info = dict(torch=torch.__version__, python=sys.version.split()[0])
    try:
        import triton

        info["triton"] = triton.__version__
    except Exception:  # noqa: BLE001
        pass
    try:
        import tilelang

        info["tilelang"] = tilelang.__version__
    except Exception:  # noqa: BLE001
        pass
    if device.type == "cuda":
        prop = torch.cuda.get_device_properties(device)
        free, total = torch.cuda.mem_get_info(device)
        info.update(device_name=prop.name, arch=ctx.arch, sm_count=prop.multi_processor_count, total_mib=total >> 20,
                    free_mib_at_start=free >> 20, cuda=torch.version.cuda,
                    visible=os.environ.get("CUDA_VISIBLE_DEVICES", ""))
    res["env"] = info
    res["code_sha"] = _code_hashes()
    _log(f"start label={args.label} device={info.get('device_name', 'cpu')} arch=sm{ctx.arch} widths={widths} prefix={ctx.prefix} "
         f"weights={ctx.w.source} geometry={ctx.geom_source} budget_s={args.budget_s}")
    parts = build_parts(ctx)
    cuda = device.type == "cuda"

    for pid in wanted:
        if pid not in parts:
            res["skipped"][pid] = "unknown part"
            continue
        for t in widths:
            key = f"{pid}@{t}"
            if time.time() > deadline:
                res["skipped"][key] = f"time budget {args.budget_s}s used up"
                continue
            need = plan_need_mib(ctx.g, t, ctx.prefix)
            need_mib = need.get(need_family(pid), need["peak"])
            if cuda:
                free_mib = torch.cuda.mem_get_info(device)[0] >> 20
                if free_mib < need_mib + 256:
                    res["skipped"][key] = f"free {free_mib} MiB < need ~{need_mib}+256 MiB"
                    continue
            t0 = time.time()
            fn = None
            try:
                fn = parts[pid](t)
                m = ctx.clock.measure(fn, min_reps=args.min_reps, max_reps=args.max_reps, budget_ms=args.rep_budget_ms)
                m.update(part=pid, width=t, wall_s=round(time.time() - t0, 2))
                if cuda:
                    m["peak_alloc_mib"] = int(torch.cuda.max_memory_allocated(device) >> 20)
                res["results"].append(m)
                _log(f"{pid} T={t} ms_med={m['ms_med']:.3f} ms_min={m['ms_min']:.3f} reps={m['reps']} first_ms={m['first_ms']:.0f} wall={m['wall_s']}s")
            except Exception as exc:  # noqa: BLE001 -- this part only; the card's other numbers stand
                from flliper.srt.distributed.device_communicators.barlink_abort_gate import note_poison

                note_poison("attnbench", exc)
                msg = f"{type(exc).__name__}: {exc}"
                res["errors"][key] = msg
                _log(f"{pid} T={t} ERROR {msg}")
                if os.environ.get("ATTNBENCH_TRACE"):
                    traceback.print_exc()
                if "out of memory" in msg.lower():
                    # wider widths of the same part cannot fit either
                    for t2 in widths:
                        if t2 > t:
                            res["skipped"][f"{pid}@{t2}"] = "OOM at a narrower width"
                    fn = None
                    if cuda:
                        torch.cuda.empty_cache()
                    break
            finally:
                fn = None
                if cuda:
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats(device)
    if cuda:
        res["kernel_info"] = read_triton_kernels(ctx)
        for rec in res["kernel_info"]:
            _log("KERNEL " + json.dumps(rec, sort_keys=True))
    res["notes"] = list(ctx.notes) + (["real weights missing for: " + ",".join(sorted(set(ctx.w.real_missing)))] if ctx.w.real_missing else [])
    res["weights_source"] = ctx.w.source
    res["elapsed_s"] = round(time.time() - t_start, 1)
    return res


def _code_hashes() -> dict:
    """sha256[:12] of the kernel files this worker ran, so a table ties to a code state."""
    out = {}
    try:
        import flliper.srt as _srt

        root = os.path.dirname(_srt.__file__)
        for rel in ("layers/attention/qsa/sparse_attn.py", "layers/attention/qsa/qsa_indexer.py", "layers/attention/qsa/mqa.py",
                    "layers/attention/fla/chunk.py", "layers/attention/linear/kernels/gdn_triton.py", "layers/hyperconnection.py"):
            p = os.path.join(root, rel)
            if os.path.exists(p):
                out[rel] = hashlib.sha256(open(p, "rb").read()).hexdigest()[:12]
        out["_root"] = root
    except Exception as exc:  # noqa: BLE001
        out["error"] = f"{type(exc).__name__}: {exc}"
    return out


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--label", required=True, help="the card's name in the result (5090, 3080a, ...)")
    ap.add_argument("--out", required=True, help="raw JSON path")
    ap.add_argument("--widths", default="2048,4096,8192,16384")
    ap.add_argument("--prefix", type=int, default=32768, help="prefix tokens behind the chunk for rows / indexer (x162 geometry: 32k..80k)")
    ap.add_argument("--model", default="", help="the checkpoint; without it the shapes are the builtin ones and the weights random")
    ap.add_argument("--weights", default="real", choices=("real", "random"))
    ap.add_argument("--parts", default="", help="comma list of part ids (default all)")
    ap.add_argument("--budget-s", type=float, default=420.0, help="wall budget of this worker; what is left is skipped, not overrun")
    ap.add_argument("--min-reps", type=int, default=3)
    ap.add_argument("--max-reps", type=int, default=12)
    ap.add_argument("--rep-budget-ms", type=float, default=1500.0, help="stop adding reps once this much kernel time was measured")
    ap.add_argument("--device", default="cuda", choices=("cuda", "cpu"), help="cpu = harness unit test only")
    ap.add_argument("--dry-run", action="store_true", help="geometry + plan only: no torch, no CUDA")
    return ap.parse_args(argv)


def dry_run(args) -> int:
    g, src = load_geometry(args.model)
    widths = [int(x) for x in args.widths.split(",") if x]
    print(f"ATTNBENCH-WORKER dry-run label={args.label} geometry={src}")
    print("  geometry: " + json.dumps({k: v for k, v in g.items()}, sort_keys=True))
    for t in widths:
        print(f"  width {t}: planned need MiB {json.dumps(plan_need_mib(g, t, args.prefix), sort_keys=True)}")
    order = sorted(PARTS, key=lambda p: RANK.get(p, 99))
    print("  parts in run order: " + ", ".join(order))
    return 0


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.dry_run:
        return dry_run(args)
    res = run(args)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    tmp = args.out + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(res, fh, indent=1, sort_keys=True)
    os.replace(tmp, args.out)
    _log(f"done label={args.label} results={len(res['results'])} errors={len(res['errors'])} skipped={len(res['skipped'])} "
         f"elapsed_s={res['elapsed_s']} -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
