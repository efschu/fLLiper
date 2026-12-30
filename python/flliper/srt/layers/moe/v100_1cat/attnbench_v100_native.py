#!/usr/bin/env python3
"""attnbench V100 probe, NATIVE path (v3): ONE Tesla V100 (sm_70), STANDALONE, started by hand:
``layers/moe/formhp_v100_container/v100_run.sh <this file> --label v100a --out <file>``. It never imports flliper; the sibling ``attnbench_v100.py`` is loaded BY PATH, it is stdlib-only at import.

Why a second probe (desk 08.11., prefill-partner-attention-zielbild-1108.md): the 08.11. run (attnbench-20261108.md) measured the QSA rows with
the wheel's GENERIC Triton split-K kernel (a whole 24-head layer in one call: 54 ms / 2048 rows, ~10x the 5090) and conv / norm / HC as EAGER
torch (upper bounds). The research note (v100-attn-gdn-kernel-recherche-1107.md) recommends the NATIVE flash_v100 route. This probe measures it:

  qsa.rows.std / qsa.prefill.std   the wheel's ``qsa_sparse_paged_attention`` called the way the wheel's own TP4 engine calls it: q [rows, 6, 256]
                             fp16 against ONE kv head (cache [pages, P, 1, 256], e4m3 uint8, stride(1) == 256) -> the flash_v100 "grouped page4"
                             prefill kernel (grouped_sparse_page4_plan_fwd + grouped_sparse_page4_fwd, ABI v2 for e4m3) or its XQA page4 batch
                             route. Our 24 q heads / 2 kv heads = 4 such calls (heads 0-5, 6-11 on kv head 0; 12-17, 18-23 on kv head 1). Input =
                             OUR indexer list form: [rows, 2051] int32 logical token positions (2048 selected + 3 open-tail), -1 padded, the
                             same generator as the 08.11. probe. The route the wheel took is read back and reported (``qsa_route``).
  qsa.rows.f16kv             the same with an fp16 K/V cache (``auto``): what the route costs without the software e4m3 decode (2x KV bytes).
  qsa.rows.splitk            the 08.11. reference: one 24-head call -> generic Triton split-K (comparison row, same inputs).
  idx.select / idx.select0   wheel ``qsa_select_paged_tokens`` (cuBLAS logits + relu head-sum + lexicographic top-k), as 08.11.
  gdn.chunk                  flash_qla ``chunk_gated_delta_rule_fwd_sm70_vlk_varlen`` (prebuilt sm70 .so, MIT), fp16 q/k/v, fp32 state, as 08.11.
  gdn.conv                   wheel ``causal_conv1d_fn`` (Triton, varlen, conv state written) instead of eager conv1d.
  gdn.norm                   wheel ``rmsnorm_fn`` (fla layernorm_guard Triton, gated, swish) over [T*48, 128] instead of the eager port.
  dense.hc_attn / dense.hc_mlp   wheel HC Triton ops (``_hc_combine_norm`` -> lora-down GEMM -> ``_hc_silu`` -> up GEMM -> ``_hc_gate_mix``), i.e.
                             ``Qwen4ExpHyperConnection.combine_and_mix`` of the wheel with N = rows (prefill), instead of the eager port.
  attn.dense / attn.window   flash_attn_prefill_paged with kv_cache_dtype "auto" (08.11. passed "fp16" -> RuntimeError): dense upper bound /
                             2051-key window lower bound, NOT QSA semantics.
  gemm.*, dense.shared, dense.router, dense.hc_gemm, gdn.gating, attn.bridge   unchanged from attnbench_v100.py (cuBLAS fp16 / eager / bridge).

Same part ids as the tree worker, and two rows more (qsa.rows.f16kv, qsa.rows.splitk). Precision: fp16 activations (Volta has no bf16), fp8 e4m3 K/V, fp32 GDN state.

SAFETY (07.11. a PARALLEL bench dropped both V100 off the bus, Xid 154): this probe drives ONE card, never start two;
short bursts (--rep-budget-ms) and cool-downs between parts. ``--dry-run`` touches no
CUDA: it imports only modules that are CUDA free at import and checks the others by file (fla.ops.utils queries the device capability at import).
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import os
import sys
import time
import types

HERE = os.path.dirname(os.path.abspath(__file__))
SCHEMA = 1
PROBE = "native-v3"
HEAD_GROUP = 6          # q heads per call of the wheel's page4 route (its TP4 shape)
KV_PAGE = 64            # page of the per-kv-head e4m3 cache (multiple of 4: the page4 route reads 4-token micro-pages)
HC_PAD = 4              # pad of the lora-down + injection projection (320 + 4 + pad), as the wheel's split_sizes
NATIVE_PARTS = ["gemm.qkv", "gemm.o_proj", "gemm.idx_proj", "idx.select", "qsa.rows.std", "qsa.rows.f16kv", "qsa.rows.splitk",
                "attn.bridge", "attn.dense", "attn.window",
                "gemm.gdn_qkvz", "gemm.gdn_out", "gemm.gdn_ba", "gdn.chunk", "gdn.conv", "gdn.gating", "gdn.norm",
                "dense.shared", "dense.router", "dense.hc_gemm", "dense.hc_attn", "dense.hc_mlp", "idx.select0", "qsa.prefill.std"]
REPLACED = {  # part -> what this probe runs instead of attnbench_v100.py
    "qsa.rows.std": "flash_v100 page4 route, 4 calls x 6 q heads / 1 kv head, e4m3 KV",
    "qsa.prefill.std": "flash_v100 page4 route, prefix 0",
    "gdn.conv": "wheel causal_conv1d_fn (Triton)",
    "gdn.norm": "wheel fla rmsnorm_fn gated (Triton)",
    "dense.hc_attn": "wheel HC Triton ops (combine_and_mix)",
    "dense.hc_mlp": "wheel HC Triton ops (combine_and_mix)",
    "attn.dense": "flash_attn_prefill_paged kv_cache_dtype=auto",
    "attn.window": "flash_attn_prefill_paged kv_cache_dtype=auto, window (2050, 0)",
}


def load_base():
    """attnbench_v100.py by PATH (stdlib-only at import; no flliper package import under python -I)."""
    path = os.path.join(HERE, "attnbench_v100.py")
    spec = importlib.util.spec_from_file_location("attnbench_v100_base", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["attnbench_v100_base"] = mod
    spec.loader.exec_module(mod)
    return mod


base = load_base()
G = base.G
_log = base._log


class NativePlatform(base.Platform):
    """``current_platform`` answers the native modules ask for on top of the QSA ops' few (all lazy: nothing asked at import)."""

    def is_cuda_alike(self):
        return True

    def is_rocm(self):
        return False

    def is_xpu(self):
        return False

    def is_arch_support_pdl(self):
        return False  # PDL is sm90+; the wheel's own sm70 path launches without it

    def num_compute_units(self, device_id=0):
        import torch

        return torch.cuda.get_device_properties(device_id).multi_processor_count

    def get_device_capability(self, device_id=0):
        import torch

        a, b = torch.cuda.get_device_capability(device_id)
        return types.SimpleNamespace(major=a, minor=b, to_int=lambda: a * 10 + b)


def install_native_stubs(site: str = ""):
    """attnbench_v100.install_stubs + the shells / stand-ins the native GDN and HC modules need. Idempotent, touches no CUDA."""
    site = site or base.site_packages()
    base.install_stubs(site)
    if "vllm._flliper_attnbench_native_stubs" in sys.modules:
        return
    sys.modules["vllm.platforms"].current_platform = NativePlatform()

    def shell(name):  # bare package over the real directory: its __init__ is NOT executed
        if name in sys.modules:
            return sys.modules[name]
        m = types.ModuleType(name)
        m.__path__ = [os.path.join(site, *name.split("."))]
        sys.modules[name] = m
        return m

    for n in ("vllm.utils", "vllm.model_executor", "vllm.model_executor.layers", "vllm.model_executor.layers.fla",
              "vllm.model_executor.layers.fla.ops", "vllm.model_executor.layers.mamba", "vllm.model_executor.layers.mamba.ops",
              "vllm.v1.attention.backends"):
        shell(n)
    tu = types.ModuleType("vllm.utils.torch_utils")  # the real one imports vllm.envs; the HC module only registers custom ops with it
    tu.direct_register_custom_op = lambda *a, **k: None
    sys.modules["vllm.utils.torch_utils"] = tu
    bu = types.ModuleType("vllm.v1.attention.backends.utils")  # causal_conv1d only needs PAD_SLOT_ID from this engine module
    bu.PAD_SLOT_ID = -1
    sys.modules["vllm.v1.attention.backends.utils"] = bu
    if importlib.util.find_spec("einops") is None:  # layernorm_guard imports rearrange for its torch reference only (not rmsnorm_fn)
        ei = types.ModuleType("einops")

        def rearrange(*a, **k):
            raise RuntimeError("einops is not installed in the v100 env (stand-in): the torch reference path of layernorm_guard is not used")
        ei.rearrange = rearrange
        sys.modules["einops"] = ei
    sys.modules["vllm._flliper_attnbench_native_stubs"] = types.ModuleType("vllm._flliper_attnbench_native_stubs")


# modules: (attr, module, CUDA free at import?)
NATIVE_MODULES = [
    ("hc", "vllm.models.qwen4_exp.nvidia.ops.hc", True),
    ("conv", "vllm.model_executor.layers.mamba.ops.causal_conv1d", True),
    ("norm", "vllm.model_executor.layers.fla.ops.layernorm_guard", False),  # imports fla.ops.utils -> device capability at import
]


def load_native_ops(cuda_ok: bool):
    """(ops of attnbench_v100.load_ops + hc/conv/norm, {name: error}). Modules that touch CUDA at import are only file-checked when not cuda_ok."""
    ops, errors = base.load_ops()
    try:
        install_native_stubs()
    except Exception as exc:  # noqa: BLE001
        errors["native_stubs"] = f"{type(exc).__name__}: {exc}"
        for attr, _, _ in NATIVE_MODULES:
            setattr(ops, attr, None)
        return ops, errors
    for attr, name, cuda_free in NATIVE_MODULES:
        if not cuda_free and not cuda_ok:
            spec = importlib.util.find_spec(name)
            setattr(ops, attr, None)
            if spec is None:
                errors[attr] = f"{name} not found"
            else:
                errors.setdefault("deferred", []).append(f"{attr}: {name} at {spec.origin} (imports at run time: queries the device at import)")
            continue
        try:
            setattr(ops, attr, importlib.import_module(name))
        except Exception as exc:  # noqa: BLE001
            setattr(ops, attr, None)
            errors[attr] = f"{type(exc).__name__}: {exc}"
    return ops, errors


def page4_info(ops):
    """What the flash_v100 build offers for the QSA page4 route (no CUDA: attribute reads only)."""
    info = {}
    try:
        from flash_attn_v100.flash_attn_interface import flash_attn_v100_cuda as fc
    except Exception as exc:  # noqa: BLE001
        return {"error": f"{type(exc).__name__}: {exc}"}
    info["decode_paged_xqa_fwd"] = hasattr(fc, "decode_paged_xqa_fwd")
    info["grouped_sparse_page4_fwd"] = callable(getattr(fc, "grouped_sparse_page4_fwd", None))
    info["grouped_sparse_page4_plan_fwd"] = callable(getattr(fc, "grouped_sparse_page4_plan_fwd", None))
    if ops.qsa is not None:
        try:
            info["grouped_abi"] = int(ops.qsa._qsa_grouped_page4_abi_version(fc))
            info["grouped_e4m3"] = bool(ops.qsa._qsa_grouped_page4_supported(fc, "fp8_e4m3"))
            info["grouped_queries"] = int(getattr(ops.qsa, "_SM70_QSA_GROUPED_PAGE4_QUERIES", 0))
        except Exception as exc:  # noqa: BLE001
            info["abi_error"] = f"{type(exc).__name__}: {exc}"
    return info


class RouteSpy:
    """Counts which internal route of the wheel's qsa_sparse_paged_attention ran (wraps the module functions, restores them on exit)."""

    NAMES = ("_qsa_sparse_paged_attention_sm70_grouped_page4", "_qsa_sparse_paged_attention_sm70_xqa_page4_batch",
             "_qsa_sparse_paged_gqa_splitk_kernel")

    def __init__(self, mod):
        self.mod, self.saved, self.calls = mod, {}, {}

    def __enter__(self):
        for n in self.NAMES[:2]:
            fn = getattr(self.mod, n, None)
            if fn is None:
                continue
            self.saved[n] = fn

            def wrap(*a, _n=n, _fn=fn, **k):
                self.calls[_n] = self.calls.get(_n, 0) + 1
                return _fn(*a, **k)
            setattr(self.mod, n, wrap)
        return self

    def __exit__(self, *exc):
        for n, fn in self.saved.items():
            setattr(self.mod, n, fn)
        return False

    def route(self):
        if self.calls.get(self.NAMES[0]) and self.calls.get(self.NAMES[1]):
            return "grouped_page4+xqa_page4"
        if self.calls.get(self.NAMES[0]):
            return "grouped_page4"
        if self.calls.get(self.NAMES[1]):
            return "xqa_page4"
        return "generic_splitk"


def build_native(ctx, part: str, t: int, notes: dict):
    """zero-arg closure for one part at width t; parts not replaced here come from attnbench_v100.build (identical inputs)."""
    torch, g, dev, ops = ctx.torch, G, ctx.dev, ctx.ops
    lin = torch.nn.functional.linear
    if part in ("qsa.rows.std", "qsa.prefill.std", "qsa.rows.f16kv", "qsa.rows.splitk"):
        if ops.qsa is None:
            raise RuntimeError("wheel QSA ops not importable")
        prefix = 0 if part == "qsa.prefill.std" else ctx.prefix
        total = prefix + t
        pages = (total + KV_PAGE - 1) // KV_PAGE + 1
        gen = torch.Generator(device=dev).manual_seed(65)
        e4m3 = part != "qsa.rows.f16kv"

        def cache(nheads):
            x = torch.randn(pages, KV_PAGE, nheads, g["head_dim"], device=dev, generator=gen) * 2
            return x.to(torch.float8_e4m3fn).view(torch.uint8) if e4m3 else x.to(torch.float16)
        bt = torch.randperm(pages, device=dev, generator=gen).to(torch.int32).unsqueeze(0).contiguous()
        q = ctx.rnd(t, g["hq"], g["head_dim"], seed=t)
        pos = prefix + torch.arange(t, device=dev)
        idx = base.selection(torch, pos, gen, dev)  # OUR indexer list form [t, 2051]
        t2r = torch.zeros(t, dtype=torch.int32, device=dev)
        qpos = pos.to(torch.int64)
        seqlens = torch.tensor([total], dtype=torch.int32, device=dev)
        kvd = "fp8_e4m3" if e4m3 else "auto"
        if part == "qsa.rows.splitk":  # the 08.11. call: one 24-head layer, 2 kv heads -> generic split-K
            kc, vc = cache(g["hkv"]), cache(g["hkv"])
            return lambda: ops.qsa.qsa_sparse_paged_attention(q, kc, vc, idx, bt, t2r, query_positions=qpos, sequence_lengths=seqlens,
                                                              kv_cache_dtype=kvd, k_scale=1.0, v_scale=1.0)
        per_kv = g["hq"] // g["hkv"]
        groups = []  # (q slice [t, 6, 256] contiguous, k cache, v cache, out slice)
        kvs = [(cache(1), cache(1)) for _ in range(g["hkv"])]
        out = torch.empty_like(q)
        outs = []
        for h0 in range(0, g["hq"], HEAD_GROUP):
            kc, vc = kvs[h0 // per_kv]
            qs = q[:, h0:h0 + HEAD_GROUP, :].contiguous()
            os_ = torch.empty_like(qs)
            groups.append((qs, kc, vc, os_))
            outs.append((h0, os_))
        with RouteSpy(ops.qsa) as spy:  # one untimed call per group to read the route the wheel takes for this shape
            for qs, kc, vc, os_ in groups:
                ops.qsa.qsa_sparse_paged_attention(qs, kc, vc, idx, bt, t2r, out=os_, query_positions=qpos, sequence_lengths=seqlens,
                                                   kv_cache_dtype=kvd, k_scale=1.0, v_scale=1.0)
        notes[f"qsa_route:{part}@{t}"] = spy.route()

        def rows():
            for qs, kc, vc, os_ in groups:
                ops.qsa.qsa_sparse_paged_attention(qs, kc, vc, idx, bt, t2r, out=os_, query_positions=qpos, sequence_lengths=seqlens,
                                                   kv_cache_dtype=kvd, k_scale=1.0, v_scale=1.0)
            for h0, os_ in outs:  # heads back into the layer's [t, 24, 256] output (part of the real cost of the split)
                out[:, h0:h0 + HEAD_GROUP, :].copy_(os_)
            return out
        return rows
    if part == "gdn.conv":
        if ops.conv is None:
            raise RuntimeError("wheel causal_conv1d not importable")
        dim = g["gdn_qkv"]
        x = ctx.rnd(t, dim, seed=t).t()  # (dim, cu_seq_len) view of channel-last storage, as the GDN projection hands it over (x.stride(0) == 1)
        w = ctx.rnd(dim, g["conv_w"], scale=0.2, seed=8)
        conv_states = torch.zeros(1, dim, g["conv_w"] - 1, dtype=ctx.dt, device=dev)
        qsl = torch.tensor([0, t], dtype=torch.int32, device=dev)
        cache_idx = torch.zeros(1, dtype=torch.int32, device=dev)
        has_init = torch.zeros(1, dtype=torch.bool, device=dev)
        # pf2b-1108 capture fix: without ``metadata=`` causal_conv1d_fn copies query_start_loc to the host (causal_conv1d.py:550
        # ``.diff().to("cpu")``) and fills batch_ptr / token_chunk_offset_ptr from pageable host memory in its grid callback -- both invalidate a
        # stream capture. The varlen metadata is built OUTSIDE the graph into static device buffers, as vLLM's GDN metadata builder does
        # (vllm/v1/attention/backends/utils.py compute_causal_conv1d_metadata, BLOCK_M = 8; inlined: under python -I that module is a stub).
        nprog = -(-t // 8)                                    # one segment [0, t)
        bp = torch.full((max(1024, nprog) * 2,), -1, dtype=torch.int32, device=dev)   # -1 = PAD_SLOT_ID
        tco = torch.full_like(bp, -1)
        bp[:nprog].zero_()
        tco[:nprog].copy_(torch.arange(nprog, dtype=torch.int32, device=dev))
        torch.cuda.synchronize(dev)
        meta = types.SimpleNamespace(batch_ptr=bp, token_chunk_offset_ptr=tco, nums_dict={8: dict(
            tot=nprog, mlist=None, mlist_len=nprog, offsetlist=None, batch_ptr=bp, token_chunk_offset_ptr=tco)})
        return lambda: ops.conv.causal_conv1d_fn(x, w, None, conv_states, qsl, cache_indices=cache_idx, has_initial_state=has_init,
                                                 activation="silu", metadata=meta)
    if part == "gdn.norm":
        if ops.norm is None:
            ops.norm = importlib.import_module("vllm.model_executor.layers.fla.ops.layernorm_guard")  # deferred import (touches CUDA)
        wgt = ctx.rnd(g["gdn_dv"], seed=11)
        x, z = ctx.rnd(t * g["gdn_hv"], g["gdn_dv"], seed=t), ctx.rnd(t * g["gdn_hv"], g["gdn_dv"], seed=t + 1)
        return lambda: ops.norm.rmsnorm_fn(x, wgt, None, z=z, eps=g["rms_eps"], group_size=None, norm_before_gate=True, activation="swish")
    if part in ("dense.hc_attn", "dense.hc_mlp"):
        if ops.hc is None:
            raise RuntimeError("wheel HC ops not importable")
        hc, hs, lr = g["hc_count"], g["hidden"], g["hc_lowrank"]
        down = ctx.rnd(lr + hc + HC_PAD, g["hc_dim"], scale=0.02, seed=4)  # input_mix_weight_down_block_inject
        up = ctx.rnd(g["hc_dim"], lr, scale=0.02, seed=5)                  # input_mix_weight_up
        nw = ctx.rnd(hs, seed=7)                                            # hc_norm weight (shared over the hc groups)
        resid = ctx.rnd(t, g["hc_dim"], seed=t)
        blk = ctx.rnd(t, hs, seed=t + 1)
        inj = ctx.rnd(t, hc, seed=t + 2).contiguous()

        def combine_and_mix():
            h, xn = ops.hc._hc_combine_norm(resid, blk, inj, nw, g["rms_eps"], hc)
            lora, injection, _ = lin(xn, down).split([lr, hc, HC_PAD], dim=-1)
            lora = ops.hc._hc_silu(lora.contiguous(), hc)
            gate = lin(lora, up)
            return h, ops.hc._hc_gate_mix(xn, gate, hc), injection
        return combine_and_mix
    if part in ("attn.dense", "attn.window"):
        if ops.fa is None:
            raise RuntimeError("flash_attn_v100 not importable")
        P = ctx.prefix
        total = P + t
        nb_in = (total + base.BRIDGE_IN_PAGE - 1) // base.BRIDGE_IN_PAGE
        nb_out = (total + base.BRIDGE_OUT_PAGE - 1) // base.BRIDGE_OUT_PAGE
        gen = torch.Generator(device=dev).manual_seed(65)
        kin = (torch.randn(nb_in, base.BRIDGE_IN_PAGE, g["hkv"], g["head_dim"], device=dev, generator=gen) * 2).to(torch.float8_e4m3fn).view(torch.uint8)
        vin = (torch.randn(nb_in, base.BRIDGE_IN_PAGE, g["hkv"], g["head_dim"], device=dev, generator=gen) * 2).to(torch.float8_e4m3fn).view(torch.uint8)
        bt_in = torch.arange(nb_in, dtype=torch.int32, device=dev).unsqueeze(0).contiguous()
        seqlens = torch.tensor([total], dtype=torch.int32, device=dev)
        kout = torch.zeros(nb_out, base.BRIDGE_OUT_PAGE, g["hkv"], g["head_dim"], dtype=torch.float16, device=dev)
        vout = torch.zeros_like(kout)
        bt_out = torch.arange(nb_out, dtype=torch.int32, device=dev).unsqueeze(0).contiguous()
        ops.fa.fp8_e4m3_paged_kv_to_fp16(kin, vin, bt_in, seqlens, kout, vout, 1.0, 1.0)
        q = ctx.rnd(1, t, g["hq"], g["head_dim"], seed=t)
        window = (-1, -1) if part == "attn.dense" else (g["topk_cols"] - 1, 0)
        scale = g["head_dim"] ** -0.5
        return lambda: ops.fa.flash_attn_prefill_paged(q, kout, vout, bt_out, seqlens, softmax_scale=scale, kv_cache_dtype="auto",
                                                       causal=True, window_size=window)
    return base.build(ctx, part, t)


def dry_run(a) -> int:
    """No CUDA: imports of the CUDA-free wheel pieces through the stand-ins, file checks of the others, the flash_v100 page4 ABI, the plan."""
    import torch

    ops, errors = load_native_ops(cuda_ok=False)
    print(f"ATTNBENCH-V100N dry-run probe={PROBE} label={a.label} torch={torch.__version__} cuda_initialized={torch.cuda.is_initialized()}")
    print(f"  site-packages: {base.site_packages()}")
    ok = True
    for attr, name in (("qsa", "wheel QSA ops"), ("fa", "flash_attn_v100"), ("gdn", "flash_qla sm70 GDN"), ("hc", "wheel HC ops"),
                       ("conv", "wheel causal_conv1d")):
        have = getattr(ops, attr, None) is not None
        ok = ok and have
        print(f"  {name}: {'OK' if have else 'FAILED ' + str(errors.get(attr, errors.get(name, '')))}")
    if ops.hc is not None:
        print("    HC entry points: " + ", ".join(f"{n}={hasattr(ops.hc, n)}" for n in ("_hc_combine_norm", "_hc_silu", "_hc_gate_mix")))
    for d in errors.get("deferred", []):
        print(f"  deferred (file found, imported in the GPU run): {d}")
    if any(k == "norm" for k in errors):
        ok = False
        print(f"  wheel fla rmsnorm_fn: FAILED {errors['norm']}")
    info = page4_info(ops)
    print(f"  flash_v100 page4 route: {info}")
    if not info.get("grouped_e4m3"):
        print("    NOTE: no grouped page4 ABI v2 for e4m3 -> the wheel slices e4m3 into 16-row XQA launches (slow); qsa.rows.f16kv shows the fp16-KV route")
    backend, why = base.gdn_selector_decision((7, 0), G["gdn_dk"], "float16", ops.gdn is not None)
    print(f"  GDN selector (mirrored, sm70, K={G['gdn_dk']}, fp16): {backend} -- {why}")
    widths = [int(x) for x in a.widths.split(",") if x]
    print(f"  widths {widths}, prefix {a.prefix}, parts in run order: {', '.join(NATIVE_PARTS)}")
    print(f"  replaced against attnbench_v100.py: " + "; ".join(f"{k} = {v}" for k, v in REPLACED.items()))
    print(f"  need MiB at width {max(widths)}: {base.need_mib(max(widths), a.prefix)} (V100 16 GiB; the probe refuses below {a.min_free_mib} MiB free)")
    print(f"  cuda initialized after the dry run: {torch.cuda.is_initialized()}")
    return 0 if ok and not torch.cuda.is_initialized() else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--widths", default="2048,4096,8192,16384")
    ap.add_argument("--prefix", type=int, default=32768)
    ap.add_argument("--budget-s", type=float, default=240.0)
    ap.add_argument("--parts", default="", help="comma list (default: all native parts, see the module doc)")
    ap.add_argument("--min-free-mib", type=int, default=2500)
    ap.add_argument("--rep-budget-ms", type=float, default=600.0, help="short bursts: the V100 dropped off the bus under parallel full load")
    ap.add_argument("--cooldown-s", type=float, default=0.25, help="pause between measurements")
    ap.add_argument("--dry-run", action="store_true", help="import / ABI checks only, no CUDA")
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
    ops, load_errors = load_native_ops(cuda_ok=True)
    load_errors.pop("deferred", None)
    widths = [int(x) for x in a.widths.split(",") if x]
    route_notes: dict = {}
    res = dict(schema=SCHEMA, kind="worker", probe=PROBE, label=a.label, compute_dtype="float16",
               started_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t0)),
               env=dict(torch=torch.__version__, cuda=torch.version.cuda, device_name=prop.name, arch=cap[0] * 10 + cap[1], sm_count=prop.multi_processor_count,
                        total_mib=total >> 20, free_mib_at_start=free >> 20, visible=os.environ.get("CUDA_VISIBLE_DEVICES", "")),
               params=dict(widths=widths, prefix=a.prefix, budget_s=a.budget_s, rep_budget_ms=a.rep_budget_ms, cooldown_s=a.cooldown_s,
                           head_group=HEAD_GROUP, kv_page=KV_PAGE),
               results=[], errors=dict((f"import:{k}", v) for k, v in load_errors.items()), skipped={}, kernel_info=[],
               weights_source="random fp16 (checkpoint shapes)", page4=page4_info(ops), replaced=REPLACED,
               gdn_selector=dict(zip(("backend", "reason"), base.gdn_selector_decision(cap, G["gdn_dk"], "float16", ops.gdn is not None))),
               notes=["V100 NATIVE probe (attnbench_v100_native.py): qsa.rows.std / qsa.prefill.std = flash_v100 page4 route of the 1Cat wheel "
                      "(4 calls x 6 q heads on 1 kv head, e4m3 KV, our [rows, 2051] indexer list), qsa.rows.f16kv = same with fp16 KV, "
                      "qsa.rows.splitk = the 08.11. generic split-K reference; gdn.conv / gdn.norm / dense.hc_* = wheel Triton kernels "
                      "(causal_conv1d_fn, fla rmsnorm_fn gated, HC combine_and_mix ops); gdn.chunk = flash_qla sm70; GEMMs cuBLAS fp16.",
                      "fp16 activations (no bf16 on Volta), fp8 e4m3 K/V for QSA, fp32 GDN state."])
    if free >> 20 < a.min_free_mib:
        res["skipped"]["*"] = f"only {free >> 20} MiB free (< {a.min_free_mib}): another process holds the V100 (the V100 peer?)"
    _log(f"start probe={PROBE} label={a.label} {prop.name} sm{cap[0]}{cap[1]} free={free >> 20}/{total >> 20} MiB widths={widths} "
         f"prefix={a.prefix} page4={res['page4']} errors_at_import={list(load_errors)}")
    ctx = base.Ctx(torch, dev, ops, a.prefix)
    wanted = [p for p in (a.parts.split(",") if a.parts else NATIVE_PARTS) if p]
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
                fn = build_native(ctx, pid, t, route_notes)
                m = base.measure(torch, fn, budget_ms=a.rep_budget_ms)
                m.update(part=pid, width=t, wall_s=round(time.time() - tt, 2))
                route = route_notes.get(f"qsa_route:{pid}@{t}")
                if route:
                    m["route"] = route
                res["results"].append(m)
                _log(f"{pid} T={t} ms_med={m['ms_med']:.3f} reps={m['reps']} first_ms={m['first_ms']:.0f}" + (f" route={route}" if route else ""))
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
    routes = sorted({v for v in route_notes.values()})
    if routes:
        res["notes"].append("QSA route(s) the wheel took: " + ", ".join(routes) + " (" + ", ".join(f"{k}={v}" for k, v in sorted(route_notes.items())) + ")")
    try:
        res["kernel_info"] = base.read_kernel_info(ops)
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
