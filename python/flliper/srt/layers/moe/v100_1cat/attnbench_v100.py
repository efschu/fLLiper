#!/usr/bin/env python3
"""attnbench V100 probe (v2): ONE Tesla V100 (sm_70), STANDALONE, started by hand:
``layers/moe/formhp_v100_container/v100_run.sh <this file> --label v100a --out <file>`` (the V100s' environment, behind their driver).

The flliper tree has no attention / GDN / dense path for sm70 and its torch (cu130) has no sm70. The V100 env carries the 1Cat-vLLM 1.5.2 wheel
(Apache-2.0) with REAL sm70 kernels, and -- found 07.11. while reading the wheel, not in the desk's research note -- a complete Qwen4Exp
(= our NF architecture) NVIDIA model package with its own sm70 QSA ops. This probe calls those kernels with OUR layer geometry
(hidden 2560, 24 q heads / 2 kv heads, head_dim 256, indexer 4x128, topk 2048 / ratio 4, GDN 16 q/k + 48 v heads x 128, fp16 activations,
fp8 e4m3 KV, prefix 32768, widths 2048..16384) and reports under the SAME part ids as ``attnbench_worker``.

PARTS, and how close each is to our semantics (the report repeats this; "kernel" = a wheel kernel, "eager" = plain torch fp16, unfused = upper bound):
  gemm.*, dense.router, dense.shared, dense.hc_gemm   cuBLAS fp16 with the checkpoint shapes (random weights; V100 has no bf16).        [exact shape]
  idx.select / idx.select0   vllm.models.qwen4_exp.nvidia.ops.qsa.qsa_select_paged_tokens: q [T,4,128] fp16 x paged index keys [.,.,1,128]
                             fp16 (cuBLAS logits tiles + relu head-sum + lexicographic top-512 + expand to 2051). Same op as our
                             QSAIndexer.select_prefill_tokens, written for Qwen4Exp on sm70.                                            [kernel, same semantics]
  qsa.rows.std / qsa.prefill.std   qsa_sparse_paged_attention: Triton split-K sparse GQA over the 2051 selected logical rows of paged fp8-e4m3 K/V
                             (software e4m3 decode in the kernel, fp16 tensor cores). The counterpart of our sparse_attn_rows_triton.   [kernel, same semantics]
                             The wheel's TP4 "xqa page4" shortcuts need q [.,6,256]; a whole 24-head layer takes the generic split-K path.
  attn.bridge                fp8_e4m3_paged_kv_to_fp16 (flash_attn_v100): the live K/V expanded to fp16 pages, as flash_v100's fp8 prefill bridge does.
  attn.dense                 flash_attn_prefill_paged, causal, fp16: DENSE attention over all P+T keys. NOT our QSA semantics (QSA reads 2051 keys per query);
                             it is what a V100 would pay without the indexer, i.e. an UPPER bound for the attention kernel.
  attn.window                the same kernel with window (2050, 0): every query sees its last 2051 keys = the FLOPs of the QSA selection, but contiguous
                             (no gather): a LOWER bound for the attention kernel. QSA rows sit between window and dense.
  gdn.chunk                  flash_qla chunk_gated_delta_rule_fwd_sm70_vlk_varlen (bundled prebuilt .so, MIT): fp16 q/k/v, K=V=128, varlen, fp32 state [N,Hv,V,K],
                             16 q/k heads and 48 v heads. This is what the wheel's GDN selector picks on sm70 for fp16 (mirrored in ``gdn_selector_decision``).
                                                                                                                                         [kernel, same semantics]
  gdn.conv / gdn.gating / gdn.norm / dense.hc_attn / dense.hc_mlp   EAGER torch fp16 ports of the same math (causal depthwise conv + silu, softplus gate + sigmoid
                             beta, rmsnorm x sigmoid(z), GatedResidual read + combine). The wheel's fused HC kernels are decode GEMVs bound to its engine
                             objects, not callable standalone; eager = unfused = upper bound for these small parts.                   [eager, same math]

HOW IT RUNS WITHOUT THE ENGINE. The v100 env lacks vllm's dependencies (regex, pydantic, ...), so ``import vllm`` fails. ``install_stubs`` registers bare
package shells over the real directories (no ``__init__`` runs) plus five tiny stand-ins (logger, platforms, sm70_sparse policy with the wheel's own legacy-reader
defaults, runtime_resources, triton_utils) and loads ``vllm._C_stable_libtorch`` (holds torch.ops._C.qsa_lexicographic_topk) by path. The wheel's QSA ops module then
imports as it is -- checked without CUDA on 07.11. (``--dry-run``). NO CUDA is touched at import; ``--dry-run`` stays CUDA free.

SAFETY (07.11. the parallel bench dropped both V100 off the bus, Xid 154): one V100 at a time, with the persistence mode on; this file adds short
cool-downs between parts and short measurement bursts (--rep-budget-ms 600).
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import logging
import os
import re
import statistics
import sys
import time
import types

SCHEMA = 1
G = dict(hidden=2560, hq=24, hkv=2, head_dim=256, attn_qkv_out=13312, attn_o_in=6144, idx_qk_out=640, idx_heads=4, idx_dim=128,
         idx_budget=2048, idx_ratio=4, topk_cols=2051, gdn_qkvz=16384, gdn_qkv=10240, gdn_z=6144, gdn_ba=96, gdn_out_in=6144,
         gdn_hk=16, gdn_hv=48, gdn_dk=128, gdn_dv=128, conv_w=4, shared_inter=640, router_out=512, hc_count=4, hc_dim=10240,
         hc_lowrank=320, rms_eps=1e-6)
PARTS = ["gemm.qkv", "gemm.o_proj", "gemm.idx_proj", "idx.select", "qsa.rows.std", "attn.bridge", "attn.dense", "attn.window",
         "gemm.gdn_qkvz", "gemm.gdn_out", "gemm.gdn_ba", "gdn.chunk", "gdn.conv", "gdn.gating", "gdn.norm",
         "dense.shared", "dense.router", "dense.hc_gemm", "dense.hc_attn", "dense.hc_mlp", "idx.select0", "qsa.prefill.std"]
PAGE = 64              # K/V page of the sparse cache (any page size works on the generic split-K path)
BRIDGE_IN_PAGE = 16    # input page of the fp8 cache the bridge expands (flash_v100 pages)
BRIDGE_OUT_PAGE = 784  # vllm.v1.attention.backends.flash_v100.dense_prefill._FP8_PREFILL_BRIDGE_PAGE_SIZE


def _log(msg: str) -> None:
    print(f"ATTNBENCH-V100 {time.strftime('%H:%M:%SZ', time.gmtime())} {msg}", flush=True)


# ------------------------------------------------------------------------------------------------ vllm stand-ins

QSA_POLICY_DEFAULTS = {  # vllm/config/sm70_sparse.py read_sparse_legacy defaults of the wheel (no env set)
    "qsa_indexer_cublas": True, "qsa_cublas_min_rows": 512, "qsa_cublas_min_score_elements": 1024 ** 2, "qsa_score_tile_mb": 64,
    "qsa_xqa_page4": True, "qsa_xqa_page4_min_rows": 64, "qsa_grouped_page4": True, "qsa_grouped_pad_fix": True,
    "qsa_mtp_topk": False, "qsa_strict_scales": None,
}


class SparsePolicy:
    """What ``sparse_policy()`` hands the QSA ops: ``.value(name)`` with the wheel's legacy-reader defaults; flags not listed are off."""

    qsa_decode_partition_topk = False
    qsa_prefill_tp_rows = False

    def value(self, name):
        return QSA_POLICY_DEFAULTS.get(name, False)


class Platform:
    """The few ``current_platform`` queries of the QSA ops, answered from torch (lazily: nothing is asked at import)."""

    def _cap(self):
        import torch

        return torch.cuda.get_device_capability()

    def is_cuda(self):
        return True

    def is_device_capability(self, c):
        a, b = self._cap()
        return a * 10 + b == c

    def is_device_capability_family(self, c):
        return self._cap()[0] * 10 == c

    def has_device_capability(self, c):
        a, b = self._cap()
        return a * 10 + b >= c


def site_packages() -> str:
    import torch

    return os.path.dirname(os.path.dirname(torch.__file__))


def install_stubs(site: str = ""):
    """Make ``vllm.models.qwen4_exp.nvidia.ops.qsa`` importable in an env that lacks vllm's dependencies. Idempotent. Touches no CUDA."""
    site = site or site_packages()
    if "vllm._flliper_attnbench_stubs" in sys.modules:
        return
    sys.modules.setdefault("regex", re)

    def shell(name):  # bare package over the real directory: its __init__ is NOT executed
        m = types.ModuleType(name)
        m.__path__ = [os.path.join(site, *name.split("."))]
        sys.modules[name] = m
        return m

    for n in ("vllm", "vllm.models", "vllm.models.qwen4_exp", "vllm.models.qwen4_exp.nvidia", "vllm.models.qwen4_exp.nvidia.ops",
              "vllm.models.qwen4_exp.common", "vllm.models.deepseek_v4", "vllm.models.deepseek_v4.common",
              "vllm.models.deepseek_v4.common.ops", "vllm.v1", "vllm.v1.attention", "vllm.v1.attention.ops", "vllm.config"):
        shell(n)
    import triton
    import triton.language as tl

    tu = types.ModuleType("vllm.triton_utils")
    tu.triton, tu.tl, tu.HAS_TRITON = triton, tl, True
    sys.modules["vllm.triton_utils"] = tu

    class _Log(logging.Logger):
        def info_once(self, *a, **k):
            pass

        warning_once = info_once

    lg = types.ModuleType("vllm.logger")
    lg.init_logger = lambda name: _Log(name)
    sys.modules["vllm.logger"] = lg
    rr = types.ModuleType("vllm.runtime_resources")
    rr.current_runtime_resources = lambda: None
    sys.modules["vllm.runtime_resources"] = rr
    pl = types.ModuleType("vllm.platforms")
    pl.current_platform = Platform()
    sys.modules["vllm.platforms"] = pl
    sp = types.ModuleType("vllm.config.sm70_sparse")
    sp.sparse_policy = lambda config=None: SparsePolicy()
    sys.modules["vllm.config.sm70_sparse"] = sp
    for lib in ("_C_stable_libtorch",):  # torch.ops._C.qsa_lexicographic_topk lives here
        path = os.path.join(site, "vllm", lib + ".abi3.so")
        spec = importlib.util.spec_from_file_location("vllm." + lib, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules["vllm." + lib] = mod
        spec.loader.exec_module(mod)
    sys.modules["vllm._flliper_attnbench_stubs"] = types.ModuleType("vllm._flliper_attnbench_stubs")


def load_ops():
    """(namespace of the wheel entry points, {name: error}). Every import is separate: one missing piece costs only its parts."""
    ops, errors = types.SimpleNamespace(), {}
    try:
        install_stubs()
        ops.qsa = importlib.import_module("vllm.models.qwen4_exp.nvidia.ops.qsa")
    except Exception as exc:  # noqa: BLE001
        ops.qsa, errors["qsa"] = None, f"{type(exc).__name__}: {exc}"
    try:
        import flash_attn_v100 as fa

        ops.fa = fa
        from flash_attn_v100 import flash_attn_interface as fai

        ops.fa_native = getattr(fai, "flash_attn_v100_cuda", None)
    except Exception as exc:  # noqa: BLE001
        ops.fa, ops.fa_native, errors["flash_attn_v100"] = None, None, f"{type(exc).__name__}: {exc}"
    try:
        from flash_qla.ops.gated_delta_rule.chunk.sm70 import chunk_gated_delta_rule_fwd_sm70_vlk_varlen as gdn

        ops.gdn = gdn
    except Exception as exc:  # noqa: BLE001
        ops.gdn, errors["flash_qla"] = None, f"{type(exc).__name__}: {exc}"
    return ops, errors


def gdn_selector_decision(capability, head_k_dim, model_dtype, flash_qla_importable, requested="auto"):
    """Mirror of vllm/model_executor/layers/fla/ops/gdn_selector.py::_resolve_gdn_prefill_backend for sm70 (lines 91-186 of the wheel's file; the original
    needs a VllmConfig and is not callable here). Returns (backend, reason)."""
    major, minor = capability
    if (major, minor) == (9, 0):
        return "flashinfer", "sm90"
    if head_k_dim == 128 and requested in ("auto", "flashqla_sm70"):
        if (major, minor) == (7, 5):
            return "triton", "sm75: FlashQLA-SM70 needs 86016 B shared, Turing caps at 65536 B"
        if (major, minor) == (7, 0):
            if model_dtype != "float16":
                return "triton", "sm70 is production-validated only for fp16 activations"
            return ("flashqla_sm70", "sm70 + K=128 + fp16 + flash_qla importable") if flash_qla_importable else ("triton", "flash_qla not importable")
    return "triton", "no sm70 flash_qla route for this device/dtype/head_k_dim"


# ------------------------------------------------------------------------------------------------ inputs

def selection(torch, positions, gen, dev, group_topk=512, ratio=4, pattern="shared"):
    """[n, 2051] logical token positions, valid first, -1 padded, as QSA's top-k hands them over (4 sink groups + 32 local + 476 far; 'shared' = the far groups
    of 64 consecutive queries share a candidate set of 952). Port of ``pdflip/tools/qsa_rows_bench._selection`` (the flliper tree cannot be imported in this env)."""
    n = positions.numel()
    visible = (positions + 1) // ratio
    far_n = group_topk - 4 - 32
    blk = 64
    nb = (n + blk - 1) // blk
    lo = 4
    hi_q = (visible - 32).clamp(min=lo + 1)
    hi_b = hi_q.view(-1)[torch.arange(nb, device=dev) * blk]
    span = (hi_b - lo).clamp(min=1)
    cand_n = 2 * far_n
    u = torch.rand(nb, cand_n, device=dev, generator=gen)
    cand = lo + (u * span.unsqueeze(1)).long()
    pick = torch.rand(n, cand_n, device=dev, generator=gen).argsort(dim=1)[:, :far_n]
    far = cand.repeat_interleave(blk, dim=0)[:n].gather(1, pick)
    sink = torch.arange(4, device=dev).expand(n, 4)
    local = (visible.unsqueeze(1) - 32 + torch.arange(32, device=dev)).clamp(min=0)
    groups = torch.cat([sink, local, far], dim=1)
    allg = torch.arange(group_topk, device=dev).expand(n, group_topk)
    short = visible.unsqueeze(1) <= group_topk
    groups = torch.where(short, torch.where(allg < visible.unsqueeze(1), allg, -1), groups)
    tok = groups.unsqueeze(-1) * ratio + torch.arange(ratio, device=dev)
    tok = torch.where(groups.unsqueeze(-1) >= 0, tok, -1).reshape(n, group_topk * ratio)
    tail_start = visible * ratio
    tail = tail_start.unsqueeze(1) + torch.arange(ratio - 1, device=dev)
    tail = torch.where(tail <= positions.unsqueeze(1), tail, -1)
    sel = torch.cat([tok, tail], dim=1)
    order = torch.where(sel >= 0, 0, 1).argsort(dim=1, stable=True)
    return sel.gather(1, order).to(torch.int32)


class Ctx:
    def __init__(self, torch, dev, ops, prefix, dtype=None):
        self.torch, self.dev, self.ops, self.prefix = torch, dev, ops, int(prefix)
        self.dt = dtype or torch.float16
        self.notes = []

    def rnd(self, *shape, scale=1.0, seed=0, dtype=None):
        torch = self.torch
        gen = torch.Generator(device=self.dev).manual_seed(1234 + int(seed))
        return (torch.randn(*shape, device=self.dev, generator=gen, dtype=torch.float32) * scale).to(dtype or self.dt)


def build(ctx: Ctx, part: str, t: int):
    """zero-arg closure for one part at width t (inputs are built here, outside the timed closure)."""
    torch, g, dev, ops = ctx.torch, G, ctx.dev, ctx.ops
    lin = torch.nn.functional.linear
    P = ctx.prefix
    simple = {"gemm.qkv": (g["attn_qkv_out"], g["hidden"]), "gemm.idx_proj": (g["idx_qk_out"], g["hidden"]),
              "gemm.o_proj": (g["hidden"], g["attn_o_in"]), "gemm.gdn_qkvz": (g["gdn_qkvz"], g["hidden"]),
              "gemm.gdn_ba": (g["gdn_ba"], g["hidden"]), "gemm.gdn_out": (g["hidden"], g["gdn_out_in"]),
              "dense.router": (g["router_out"], g["hidden"])}
    if part in simple:
        out_f, in_f = simple[part]
        w, x = ctx.rnd(out_f, in_f, scale=0.02, seed=1), ctx.rnd(t, in_f, seed=t)
        return lambda: lin(x, w)
    if part == "dense.shared":
        gu, dn = ctx.rnd(2 * g["shared_inter"], g["hidden"], scale=0.02, seed=2), ctx.rnd(g["hidden"], g["shared_inter"], scale=0.02, seed=3)
        x = ctx.rnd(t, g["hidden"], seed=t)

        def shared():
            h = lin(x, gu)
            return lin(torch.nn.functional.silu(h[:, :g["shared_inter"]]) * h[:, g["shared_inter"]:], dn)
        return shared
    if part == "dense.hc_gemm":
        down, up = ctx.rnd(g["hc_lowrank"], g["hc_dim"], scale=0.02, seed=4), ctx.rnd(g["hc_dim"], g["hc_lowrank"], scale=0.02, seed=5)
        x = ctx.rnd(t, g["hc_dim"], seed=t)
        return lambda: lin(lin(x, down), up)
    if part in ("dense.hc_attn", "dense.hc_mlp"):
        # eager fp16 port of GatedResidual.read + combine (layers/hyperconnection.py _mix_compute / _combine_compute, per-branch Gemma norm)
        hc, hs = g["hc_count"], g["hidden"]
        down, up = ctx.rnd(g["hc_lowrank"], g["hc_dim"], scale=0.02, seed=4), ctx.rnd(g["hc_dim"], g["hc_lowrank"], scale=0.02, seed=5)
        inj = ctx.rnd(hc, g["hc_dim"], scale=0.02, seed=6)
        nw = ctx.rnd(g["hc_dim"], scale=0.02, seed=7, dtype=torch.float32)
        x, blk = ctx.rnd(t, g["hc_dim"], seed=t), ctx.rnd(t, hs, seed=t + 1)

        def hcx():
            with torch.no_grad():
                xf = x.float().view(t, hc, hs)
                normed = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + g["rms_eps"])).view(t, -1) * (1.0 + nw)
                normed = normed.to(x.dtype)
                w = torch.sigmoid(lin(torch.nn.functional.silu(lin(normed, down) / hc), up)).view(t, hc, hs)
                mixed = (w * normed.view(t, hc, hs)).mean(dim=-2)
                gate = 2 * torch.sigmoid(lin(normed, inj) / hc)
                comb = (x.view(t, hc, hs) + blk.unsqueeze(-2) * gate.unsqueeze(-1)).flatten(-2)
                return mixed, comb
        return hcx
    if part == "gdn.conv":
        w = ctx.rnd(g["gdn_qkv"], 1, g["conv_w"], scale=0.2, seed=8)
        x = ctx.rnd(t, g["gdn_qkv"], seed=t)

        def conv():
            with torch.no_grad():
                y = torch.nn.functional.conv1d(x.t().unsqueeze(0), w, padding=g["conv_w"] - 1, groups=g["gdn_qkv"])[..., :t]
                return torch.nn.functional.silu(y)
        return conv
    if part == "gdn.gating":
        a_log, dt_bias = ctx.rnd(g["gdn_hv"], seed=9, dtype=torch.float32), ctx.rnd(g["gdn_hv"], seed=10)
        a, b = ctx.rnd(t, g["gdn_hv"], seed=t), ctx.rnd(t, g["gdn_hv"], seed=t + 1)

        def gating():
            return -torch.exp(a_log) * torch.nn.functional.softplus(a.float() + dt_bias.float()), torch.sigmoid(b.float())
        return gating
    if part == "gdn.norm":
        wgt = ctx.rnd(g["gdn_dv"], seed=11, dtype=torch.float32)
        x, z = ctx.rnd(t * g["gdn_hv"], g["gdn_dv"], seed=t), ctx.rnd(t * g["gdn_hv"], g["gdn_dv"], seed=t + 1)

        def norm():
            xf = x.float()
            y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + g["rms_eps"]) * wgt
            return (y * torch.sigmoid(z.float())).to(x.dtype)
        return norm
    if part == "gdn.chunk":
        if ops.gdn is None:
            raise RuntimeError("flash_qla sm70 GDN not importable")
        q = ctx.rnd(1, t, g["gdn_hk"], g["gdn_dk"], scale=0.5, seed=t)
        k = ctx.rnd(1, t, g["gdn_hk"], g["gdn_dk"], scale=0.5, seed=t + 1)
        v = ctx.rnd(1, t, g["gdn_hv"], g["gdn_dv"], scale=0.5, seed=t + 2)
        gg = torch.nn.functional.logsigmoid(ctx.rnd(1, t, g["gdn_hv"], seed=t + 3, dtype=torch.float32))
        beta = torch.sigmoid(ctx.rnd(1, t, g["gdn_hv"], seed=t + 4))
        state = torch.zeros(1, g["gdn_hv"], g["gdn_dv"], g["gdn_dk"], dtype=torch.float32, device=dev)
        cu = torch.tensor([0, t], dtype=torch.int32, device=dev)
        # pf2b-1108 capture fix: validate_cu_seqlens=True reads cu_seqlens on the host (fused_fwd.py:222 ``.cpu()``, gdn_forward.cu
        # ``.item()``) -- a host sync inside the capture; the wheel's own prefill path passes False (fla/ops/sm70/gdn_prefill.py:222)
        return lambda: ops.gdn(q, k, v, gg, beta, cu, initial_state=state, output_final_state=True, validate_cu_seqlens=False)
    if part in ("idx.select", "idx.select0"):
        if ops.qsa is None:
            raise RuntimeError("wheel QSA ops not importable")
        prefix = P if part == "idx.select" else 0
        ratio = g["idx_ratio"]
        kc = max(1, (prefix + t) // ratio)
        pages = (kc + PAGE - 1) // PAGE + 2
        gen = torch.Generator(device=dev).manual_seed(65)
        keys = ctx.rnd(pages, PAGE, 1, g["idx_dim"], seed=t + 7)
        perm = torch.randperm(pages, device=dev, generator=gen).to(torch.int32).unsqueeze(0).contiguous()
        q = ctx.rnd(t, g["idx_heads"], g["idx_dim"], seed=t)
        pos = (prefix + torch.arange(t, device=dev)).to(torch.int64)
        seqlens = torch.tensor([prefix + t], dtype=torch.int32, device=dev)
        t2r = torch.zeros(t, dtype=torch.int32, device=dev)
        qsl = torch.tensor([0, t], dtype=torch.int32)

        def select():
            return ops.qsa.qsa_select_paged_tokens(q, keys, perm, t2r, pos, seqlens, g["idx_budget"], ratio,
                                                   query_start_loc_cpu=qsl, max_seq_len=prefix + t)
        return select
    if part in ("qsa.rows.std", "qsa.prefill.std"):
        if ops.qsa is None:
            raise RuntimeError("wheel QSA ops not importable")
        prefix = P if part == "qsa.rows.std" else 0
        total = prefix + t
        pages = (total + PAGE - 1) // PAGE + 1
        gen = torch.Generator(device=dev).manual_seed(65)

        def e4m3(*shape):
            return (torch.randn(*shape, device=dev, generator=gen) * 2).to(torch.float8_e4m3fn).view(torch.uint8)
        kc, vc = e4m3(pages, PAGE, g["hkv"], g["head_dim"]), e4m3(pages, PAGE, g["hkv"], g["head_dim"])
        bt = torch.randperm(pages, device=dev, generator=gen).to(torch.int32).unsqueeze(0).contiguous()
        q = ctx.rnd(t, g["hq"], g["head_dim"], seed=t)
        pos = prefix + torch.arange(t, device=dev)
        idx = selection(torch, pos, gen, dev)
        t2r = torch.zeros(t, dtype=torch.int32, device=dev)
        qpos = pos.to(torch.int64)
        seqlens = torch.tensor([total], dtype=torch.int32, device=dev)

        def rows():
            return ops.qsa.qsa_sparse_paged_attention(q, kc, vc, idx, bt, t2r, query_positions=qpos, sequence_lengths=seqlens,
                                                      kv_cache_dtype="fp8_e4m3", k_scale=1.0, v_scale=1.0)
        return rows
    if part in ("attn.bridge", "attn.dense", "attn.window"):
        if ops.fa is None:
            raise RuntimeError("flash_attn_v100 not importable")
        total = P + t
        nb_in = (total + BRIDGE_IN_PAGE - 1) // BRIDGE_IN_PAGE
        nb_out = (total + BRIDGE_OUT_PAGE - 1) // BRIDGE_OUT_PAGE
        gen = torch.Generator(device=dev).manual_seed(65)
        kin = (torch.randn(nb_in, BRIDGE_IN_PAGE, g["hkv"], g["head_dim"], device=dev, generator=gen) * 2).to(torch.float8_e4m3fn).view(torch.uint8)
        vin = (torch.randn(nb_in, BRIDGE_IN_PAGE, g["hkv"], g["head_dim"], device=dev, generator=gen) * 2).to(torch.float8_e4m3fn).view(torch.uint8)
        bt_in = torch.arange(nb_in, dtype=torch.int32, device=dev).unsqueeze(0).contiguous()
        seqlens = torch.tensor([total], dtype=torch.int32, device=dev)
        kout = torch.zeros(nb_out, BRIDGE_OUT_PAGE, g["hkv"], g["head_dim"], dtype=torch.float16, device=dev)
        vout = torch.zeros_like(kout)
        bt_out = torch.arange(nb_out, dtype=torch.int32, device=dev).unsqueeze(0).contiguous()
        if part == "attn.bridge":
            return lambda: ops.fa.fp8_e4m3_paged_kv_to_fp16(kin, vin, bt_in, seqlens, kout, vout, 1.0, 1.0)
        ops.fa.fp8_e4m3_paged_kv_to_fp16(kin, vin, bt_in, seqlens, kout, vout, 1.0, 1.0)  # the attention reads the expanded fp16 pages
        q = ctx.rnd(1, t, g["hq"], g["head_dim"], seed=t)
        window = (-1, -1) if part == "attn.dense" else (g["topk_cols"] - 1, 0)
        scale = g["head_dim"] ** -0.5

        def attn():
            return ops.fa.flash_attn_prefill_paged(q, kout, vout, bt_out, seqlens, softmax_scale=scale, kv_cache_dtype="fp16",
                                                   causal=True, window_size=window)
        return attn
    raise KeyError(part)


def measure(torch, fn, min_reps=3, max_reps=12, budget_ms=600.0) -> dict:
    def once():
        torch.cuda.synchronize()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        b.synchronize()
        return float(a.elapsed_time(b))

    first = once()
    warm = once()
    ts, spent = [], 0.0
    while len(ts) < max_reps and (len(ts) < min_reps or spent < budget_ms):
        ms = once()
        ts.append(ms)
        spent += ms
    return dict(ms_med=statistics.median(ts), ms_min=min(ts), ms_max=max(ts), reps=len(ts), first_ms=first, warm_ms=warm)


def read_kernel_info(ops):
    out = []
    if ops.qsa is None:
        return out
    for name in ("_qsa_sparse_paged_gqa_splitk_kernel", "_qsa_merge_splitk_kernel", "_qsa_mqa_paged_kernel", "_qsa_relu_headsum_visible_kernel"):
        fn = getattr(ops.qsa, name, None)
        caches = getattr(fn, "device_caches", None)
        if not caches:
            continue
        for dc in caches.values():
            kc = dc[0] if isinstance(dc, (tuple, list)) else dc
            try:
                for ck in kc.values():
                    rec = dict(kernel=name)
                    for attr in ("n_regs", "n_spills", "n_max_threads"):
                        val = getattr(ck, attr, None)
                        if val is not None:
                            rec[attr] = int(val)
                    if "n_spills" in rec:
                        rec["local_bytes_per_thread"] = rec["n_spills"] * 4
                    md = getattr(ck, "metadata", None)
                    for attr in ("num_warps", "num_stages", "shared"):
                        val = getattr(md, attr, None) if md is not None else None
                        if val is not None:
                            rec[attr] = int(val)
                    out.append(rec)
            except Exception:  # noqa: BLE001
                continue
    return out


# ------------------------------------------------------------------------------------------------ dry run / main

def dry_run(a) -> int:
    """No CUDA: imports of the wheel pieces through the stand-ins, what exists, the GDN selector's decision, the plan."""
    import torch

    ops, errors = load_ops()
    print(f"ATTNBENCH-V100 dry-run label={a.label} torch={torch.__version__} cuda_initialized={torch.cuda.is_initialized()}")
    print(f"  site-packages: {site_packages()}")
    print(f"  wheel QSA ops (vllm.models.qwen4_exp.nvidia.ops.qsa): {'OK' if ops.qsa is not None else 'FAILED ' + errors.get('qsa', '')}")
    if ops.qsa is not None:
        have = [n for n in ("qsa_select_paged_tokens", "qsa_sparse_paged_attention", "qsa_store_cache_rows") if hasattr(ops.qsa, n)]
        topk = hasattr(torch.ops._C, "qsa_lexicographic_topk")
        print(f"    entry points: {have}; torch.ops._C.qsa_lexicographic_topk: {topk}")
    native = ops.fa_native
    print(f"  flash_attn_v100: {'OK' if ops.fa is not None else 'FAILED ' + errors.get('flash_attn_v100', '')}")
    if native is not None:
        print("    native symbols: " + ", ".join(f"{n}={hasattr(native, n)}" for n in ("prefill_paged_fwd", "fp8_e4m3_paged_kv_to_fp16")))
    print(f"  flash_qla sm70 GDN: {'OK' if ops.gdn is not None else 'FAILED ' + errors.get('flash_qla', '')}")
    so = os.path.join(site_packages(), "flash_qla", "ops", "gated_delta_rule", "chunk", "sm70", "flash_qla_sm70_gdn_strided.so")
    print(f"    bundled prebuilt extension: {os.path.exists(so)} ({so})")
    backend, why = gdn_selector_decision((7, 0), G["gdn_dk"], "float16", ops.gdn is not None)
    print(f"  GDN selector (mirrored, sm70, K={G['gdn_dk']}, fp16): {backend} -- {why}")
    widths = [int(x) for x in a.widths.split(",") if x]
    print(f"  widths {widths}, prefix {a.prefix}, parts in run order: {', '.join(PARTS)}")
    print(f"  need MiB at width {max(widths)}: {need_mib(max(widths), a.prefix)} (V100 16 GiB; the probe refuses below {a.min_free_mib} MiB free)")
    print(f"  cuda initialized after the dry run: {torch.cuda.is_initialized()}")
    return 0 if ops.qsa is not None and ops.gdn is not None and ops.fa is not None else 1


def need_mib(width: int, prefix: int) -> int:
    t = width
    mib = lambda b: int(b / (1 << 20)) + 1  # noqa: E731
    return max(
        mib(t * G["hq"] * G["head_dim"] * 2 * 3 + t * G["topk_cols"] * 4 * 3 + (prefix + t) * G["hkv"] * G["head_dim"] * 4),
        mib(t * G["gdn_qkv"] * 2 * 3 + t * G["gdn_hv"] * G["gdn_dv"] * 2 * 4 + G["gdn_hv"] * 128 * 128 * 4),
        mib(t * G["hc_dim"] * 2 * 10),
        mib((1 << 28) + t * 16))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--widths", default="2048,4096,8192,16384")
    ap.add_argument("--prefix", type=int, default=32768)
    ap.add_argument("--budget-s", type=float, default=240.0)
    ap.add_argument("--parts", default="")
    ap.add_argument("--min-free-mib", type=int, default=2500)
    ap.add_argument("--rep-budget-ms", type=float, default=600.0, help="short bursts: the V100 dropped off the bus under parallel full load")
    ap.add_argument("--cooldown-s", type=float, default=0.25, help="pause between measurements")
    ap.add_argument("--dry-run", action="store_true", help="import checks only, no CUDA")
    a = ap.parse_args(argv)
    if a.dry_run:
        return dry_run(a)
    t0 = time.time()
    deadline = t0 + a.budget_s
    import torch

    dev = torch.device("cuda", 0)
    cap = torch.cuda.get_device_capability(dev)
    prop = torch.cuda.get_device_properties(dev)
    free, total = torch.cuda.mem_get_info(dev)
    ops, load_errors = load_ops()
    widths = [int(x) for x in a.widths.split(",") if x]
    res = dict(schema=SCHEMA, kind="worker", label=a.label, compute_dtype="float16", started_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t0)),
               env=dict(torch=torch.__version__, cuda=torch.version.cuda, device_name=prop.name, arch=cap[0] * 10 + cap[1], sm_count=prop.multi_processor_count,
                        total_mib=total >> 20, free_mib_at_start=free >> 20, visible=os.environ.get("CUDA_VISIBLE_DEVICES", "")),
               params=dict(widths=widths, prefix=a.prefix, budget_s=a.budget_s, rep_budget_ms=a.rep_budget_ms, cooldown_s=a.cooldown_s),
               results=[], errors=dict((f"import:{k}", v) for k, v in load_errors.items()), skipped={}, kernel_info=[], weights_source="random fp16 (checkpoint shapes)",
               gdn_selector=dict(zip(("backend", "reason"), gdn_selector_decision(cap, G["gdn_dk"], "float16", ops.gdn is not None))),
               notes=["V100 parts: idx.select, qsa.rows.std, qsa.prefill.std, gdn.chunk = wheel kernels (1Cat-vLLM 1.5.2 qwen4_exp sm70 ops, flash_qla sm70); "
                      "attn.* = flash_attn_v100 (attn.dense = dense upper bound, attn.window = 2051-key window lower bound, NOT QSA semantics); "
                      "gdn.conv/gating/norm, dense.hc_attn/hc_mlp = eager torch fp16 ports (unfused, upper bound); GEMMs = cuBLAS fp16.",
                      "fp16 activations (no bf16 on Volta), fp8 e4m3 K/V for QSA, fp32 GDN state."])
    if free >> 20 < a.min_free_mib:
        res["skipped"]["*"] = f"only {free >> 20} MiB free (< {a.min_free_mib}): another process holds the V100 (the V100 peer?)"
    _log(f"start label={a.label} {prop.name} sm{cap[0]}{cap[1]} free={free >> 20}/{total >> 20} MiB widths={widths} prefix={a.prefix} errors_at_import={list(load_errors)}")
    ctx = Ctx(torch, dev, ops, a.prefix)
    wanted = [p for p in (a.parts.split(",") if a.parts else PARTS) if p]
    for pid in wanted:
        for t in widths:
            key = f"{pid}@{t}"
            if "*" in res["skipped"]:
                break
            if time.time() > deadline:
                res["skipped"][key] = f"time budget {a.budget_s}s used up"
                continue
            fn = None
            try:
                tt = time.time()
                fn = build(ctx, pid, t)
                m = measure(torch, fn, budget_ms=a.rep_budget_ms)
                m.update(part=pid, width=t, wall_s=round(time.time() - tt, 2))
                res["results"].append(m)
                _log(f"{pid} T={t} ms_med={m['ms_med']:.3f} reps={m['reps']} first_ms={m['first_ms']:.0f}")
            except Exception as exc:  # noqa: BLE001 -- this part only
                msg = f"{type(exc).__name__}: {exc}"
                res["errors"][key] = msg[:400]
                _log(f"{pid} T={t} ERROR {msg[:300]}")
                if "out of memory" in msg.lower():
                    break
                if "unknown error" in msg.lower() or "illegal" in msg.lower() or "fallen" in msg.lower():
                    res["skipped"]["*"] = f"CUDA error after {key}: the context is dead, stopping (no further launches on this card)"
                    break
            finally:
                fn = None
                torch.cuda.empty_cache()
                time.sleep(a.cooldown_s)
    try:
        res["kernel_info"] = read_kernel_info(ops)
    except Exception:  # noqa: BLE001
        pass
    res["elapsed_s"] = round(time.time() - t0, 1)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    tmp = a.out + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(res, fh, indent=1, sort_keys=True)
    os.replace(tmp, a.out)
    _log(f"done results={len(res['results'])} errors={len(res['errors'])} skipped={len(res['skipped'])} -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
