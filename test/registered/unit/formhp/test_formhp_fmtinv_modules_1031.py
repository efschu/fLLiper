# SPDX-License-Identifier: Apache-2.0
"""formhp-fmtinv-1031: the TIER MODULE of every expert format -- the layer under the expfmt kernel library.

The rule 31.10.2026: Form B is ONE generic path, the formats differ only in their
weights. The conformance set (test_formhp_conformance_1031) proves the expfmt layer (records, arenas, codec, movers, CPU rows ...) for
nine formats on synthetic tensors; it never builds the model module that FILLS the GPU arena. On the host card and on the peers the
arena IS the expert module of the model (``MarlinArenas.from_model_layers`` -> ``ExpertFormat.marlin_block_from_layer``): the server's
quant method of the checkpoint creates its parameters, loads the checkpoint's tensors into them and repacks them to Marlin. So every
format needs, besides the expfmt entry, a SERVER quant method that

    build   accepts the Form B profile's ``--moe-runner-backend marlin`` and the tier scope (FusedMoE under ``tier_module_scope``)
    names    the arena the way ``ExpertFormat.module_params()`` says (else ``marlin_block_from_layer`` refuses the module by name)
    load     takes every expert tensor of the checkpoint through ``FusedMoE.weight_loader`` into its slot

This file builds that module on CPU (tiny shapes, real tensors, the conformance checkpoints) with the quant config the server resolves
(``ModelConfig._verify_quantization``'s override loop). Found by it (31.10., formhp-fmtinv-1031) and closed: GPTQ and AWQ MoE asserted
``--moe-runner-backend auto`` (the Form B profiles pass ``marlin``: every GPTQ / AWQ-gemm boot died at the module build); the grouped
entry knew no tier-module names for the ``gptq`` and ``ct-int-sym`` adapters (act_order, 8 bit, other groups: refused by name); FP8
experts stayed native under ``marlin`` (sm_120: no Marlin arena at all). compressed-tensors MXFP4 (``mxfp4-pack-quantized``, W4A16 and W4A4) had no
Form B module scheme: CLOSED by formhp-ctmx-1031 (``CompressedTensorsW4A16Mxfp4MoE``, Marlin W4A16 of the shipped bytes; EXPECTED row ``mxfp4``, the
byte / value / routing proofs live in test_formhp_ctmx_1031.py). compressed-tensors NVFP4 (``nvfp4-pack-quantized``) is CLOSED by formhp-ctnv-1031 (``CompressedTensorsW4A16Nvfp4MoE``; EXPECTED row ``ct_nvfp4``,
the proofs live in test_formhp_ctnv_1031.py). Still open, named below: compressed-tensors int-quantized W8A16 (no export ships it). compressed-tensors FP8 (W8A16 / W8A8, static /
dynamic, tensor / channel / block) is CLOSED by formhp-fp8t-1031: the MoE scheme is Marlin W8A16 in a tier module, its EXPECTED rows live
in test_formhp_fp8t_1031.py (with the byte-equality / value proof of per-tensor FP8, which is no longer requantised).

Plain pytest, one file, never -n (``PYTHONPATH=python pytest test/registered/unit/formhp/test_formhp_fmtinv_modules_1031.py -q``).
"""

from __future__ import annotations

import contextlib
import json
import os
import socket
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402
import torch  # noqa: E402

import formhp_conformance_synth_1031 as Y  # noqa: E402

CASE_BY_ID = Y.CASE_BY_ID

#: case id -> (server quant-method class name, scheme class name or "")
EXPECTED = {
    "nvfp4": ("ModelOptNvFp4FusedMoEMethod", ""),
    "int4g128": ("CompressedTensorsFusedMoEMethod", "CompressedTensorsWNA16MoE"),
    "awq_g32zp": ("CompressedTensorsFusedMoEMethod", "CompressedTensorsWNA16MoE"),
    "gptq": ("GPTQMarlinMoEMethod", ""),
    "gptq_act": ("GPTQMarlinMoEMethod", ""),
    "int8_pack": ("CompressedTensorsFusedMoEMethod", "CompressedTensorsWNA16MoE"),
    "fp8": ("Fp8MoEMethod", ""),
    # formhp-ctmx-1031: compressed-tensors MXFP4 (fp4 e2m1, e8m0 g32) = Marlin W4A16 of the shipped bytes (test_formhp_ctmx_1031.py: bytes, values, routing)
    "mxfp4": ("CompressedTensorsFusedMoEMethod", "CompressedTensorsW4A16Mxfp4MoE"),
    # formhp-ctnv-1031: compressed-tensors NVFP4 (nvfp4-pack-quantized, the real RedHatAI W4A4 export read as W4A16) = Marlin W4A16 of the shipped bytes, global scale inverted
    # once = the ModelOpt module's own repack (test_formhp_ctnv_1031.py: bytes equal to the ModelOpt module, values, routing, born arena)
    "ct_nvfp4": ("CompressedTensorsFusedMoEMethod", "CompressedTensorsW4A16Nvfp4MoE"),
}
BUILDS = list(EXPECTED)
#: formats whose server module the line cannot build yet: the reason, named (pinned by a refusal test: the day it is built it goes red)
OPEN = {
    "int8": "compressed-tensors int-quantized with no activation quantisation is no export a W8A16 checkpoint ships (weight-only int8 is "
            "pack-quantized, case int8_pack): CompressedTensorsConfig asserts on it",
}
CARD_CC = (8, 6)


class _Rig:
    def __init__(self):
        self.st = contextlib.ExitStack()

    def __enter__(self):
        st = self.st

        def setenv(k, v):
            old = os.environ.get(k)
            os.environ[k] = v
            st.callback(lambda: os.environ.pop(k, None) if old is None else os.environ.__setitem__(k, old))

        setenv("FLLIPER_FORMHP", "1")
        from flliper.srt.runtime_context import get_context

        ov = get_context().override_server_args(model_path="/nonexistent", device="cpu", tp_size=1, moe_runner_backend="marlin")
        self.sa = ov.install()
        st.callback(ov.restore)
        from flliper.srt.layers.moe.utils import MoeRunnerBackend, get_flags

        moe = get_flags().moe
        old_backend = moe.runner_backend
        moe.runner_backend = MoeRunnerBackend("marlin")   # what every Form B profile passes (nf-nvfp4-d: --moe-runner-backend marlin)
        st.callback(lambda: setattr(moe, "runner_backend", old_backend))
        _gc = torch.cuda.get_device_capability
        torch.cuda.get_device_capability = lambda *a, **k: CARD_CC   # sm_86 (a 3080)
        st.callback(lambda: setattr(torch.cuda, "get_device_capability", _gc))
        old_dt = torch.get_default_dtype()
        torch.set_default_dtype(torch.bfloat16)
        st.callback(lambda: torch.set_default_dtype(old_dt))
        import torch.distributed as dist

        from flliper.srt.distributed import init_distributed_environment, initialize_model_parallel
        from flliper.srt.distributed import parallel_state as ps

        if not dist.is_initialized():
            s = socket.socket()
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
            s.close()
            init_distributed_environment(backend="gloo", world_size=1, rank=0, local_rank=0,
                                         distributed_init_method=f"tcp://127.0.0.1:{port}")
            initialize_model_parallel(tensor_model_parallel_size=1)
            st.callback(ps.destroy_distributed_environment)
            st.callback(ps.destroy_model_parallel)
        return self

    def __exit__(self, *exc):
        self.st.close()


@pytest.fixture(scope="module")
def rig():
    with _Rig() as r:
        yield r


@pytest.fixture(scope="module")
def roots(tmp_path_factory):
    out = {}
    for c in Y.CASES:
        if c.id == "gguf":
            continue
        d = Y.Data(c)
        out[c.id] = d.write(str(tmp_path_factory.mktemp("fmtinv_" + c.id)))
    return out


def _method_of(q):
    """The quantization method name the server settles on (ModelConfig._verify_quantization's override loop). The two Marlin overrides
    (gptq -> gptq_marlin, awq -> awq_marlin) test the CARD through the platform layer, which a CPU box lacks: they are the answer on
    every CUDA card of the rig (sm_86 / sm_120), so they are applied here."""
    from flliper.srt.layers.quantization import QUANTIZATION_METHODS as QM

    method = str(q.get("quant_method", "")).lower()
    for _n, cls in QM.items():
        ov = cls.override_quantization_method(q, None)
        if ov:
            return ov
    return {"gptq": "gptq_marlin", "awq": "awq_marlin"}.get(method, method)


def _quant_config(root):
    """The quant config the server resolves for this checkpoint directory (ModelConfig._verify_quantization's override loop)."""
    from flliper.srt.layers.quantization import QUANTIZATION_METHODS as QM

    cfgp = os.path.join(root, "config.json")
    cfg = json.load(open(cfgp)) if os.path.exists(cfgp) else {}
    q = cfg.get("quantization_config")
    if q is None:   # ModelOpt NVFP4: hf_quant_config.json
        hq = json.load(open(os.path.join(root, "hf_quant_config.json")))["quantization"]
        return QM["modelopt_fp4"].from_config(hq)
    return QM[_method_of(q)].from_config(q)


def _build(rig, root, qc=None, patch_cuda=False):
    """(fmt, FusedMoE) of the checkpoint at ``root`` under the tier scope; the boot's expert format is activated first."""
    from flliper.srt import formhp_construct as fc
    from flliper.srt import formhp_expert_format as ef
    from flliper.srt.layers.moe.fused_moe_triton.layer import FusedMoE

    fmt = ef.activate_from_checkpoint(root) if root else ef.current()
    qc = qc or _quant_config(root)
    tok = fc._TIER_SCOPE.set(True)
    try:
        with contextlib.ExitStack() as st:
            if patch_cuda:   # Fp8MoEMethod resolves its Marlin fallback only on a CUDA build (``_is_cuda``); this box has none
                from flliper.srt.layers.quantization import fp8 as _fp8

                old = _fp8._is_cuda
                _fp8._is_cuda = True
                st.callback(lambda: setattr(_fp8, "_is_cuda", old))
            lay = FusedMoE(num_experts=Y.EXPERTS, hidden_size=Y.H, intermediate_size=Y.I, layer_id=0, top_k=2, quant_config=qc,
                           prefix="model.language_model.layers.0.mlp.experts")
    finally:
        fc._TIER_SCOPE.reset(tok)
    return fmt, lay


@pytest.fixture(autouse=True)
def _reset_format():
    yield
    from flliper.srt import formhp_expert_format as ef

    ef.set_current(None)


def _scheme_name(lay):
    s = getattr(lay, "scheme", None)    # compressed-tensors: the per-layer MoE scheme is ``layer.scheme``
    return type(s).__name__ if s is not None else ""


# =====================================================================================================================
# build: the server's quant method takes the tier scope and the Form B profile's marlin runner
# =====================================================================================================================
@pytest.mark.parametrize("cid", BUILDS)
def test_tier_module_builds_under_the_form_b_profile(rig, roots, cid):
    fmt, lay = _build(rig, roots[cid], patch_cuda=(cid == "fp8"))
    assert lay._formhp_tier_module, "FusedMoE under tier_module_scope must be a tier module"
    want_cls, want_scheme = EXPECTED[cid]
    assert type(lay.quant_method).__name__ == want_cls, (cid, type(lay.quant_method).__name__)
    if want_scheme:
        assert _scheme_name(lay) == want_scheme, (cid, _scheme_name(lay))


@pytest.mark.parametrize("cid", sorted(OPEN))
def test_open_formats_are_named(rig, roots, cid):
    """The formats whose module the line cannot build: they refuse at the module build, by name (never a silent wrong-bits module).
    The day a scheme exists this test fails -- move the case to EXPECTED."""
    with pytest.raises((ValueError, RuntimeError, AssertionError, NotImplementedError, KeyError)) as ei:
        _build(rig, roots[cid])
    assert ei.value is not None, OPEN[cid]


# =====================================================================================================================
# names: the module carries the arena the way the format's entry says (before the repack the names are the final ones)
# =====================================================================================================================
@pytest.mark.parametrize("cid", [c for c in BUILDS if c != "fp8"])
def test_module_names_the_arena_like_the_format_entry(rig, roots, cid):
    fmt, lay = _build(rig, roots[cid])
    want = [p for _f, p in fmt.module_params()]
    if cid == "ct_nvfp4":   # formhp-ctnv-1031: the two global scales are made by process_weights_after_loading (1 / weight_global_scale); test_formhp_ctnv_1031 pins them
        want = [p for f, p in fmt.module_params() if f not in ("gs13", "gs2")]
    missing = [p for p in want if not hasattr(lay, p)]
    assert not missing, f"{cid}: format {fmt.name} adapter {fmt.adapter().name} expects module parameters {want}; the module of " \
                        f"{type(lay.quant_method).__name__} lacks {missing} (marlin_block_from_layer would refuse it)"
    if cid not in ("nvfp4", "mxfp4", "ct_nvfp4"):   # the fp4 modules hold the packed uint8 fp4 codes until their Marlin repack; the integer methods hold int32 words
        assert getattr(lay, dict(fmt.module_params())["w13"]).dtype == torch.int32


# =====================================================================================================================
# load: every expert tensor of the checkpoint goes through the module's weight loader into its slot
# =====================================================================================================================
@pytest.mark.parametrize("cid", [c for c in BUILDS])
def test_every_expert_tensor_loads_into_the_module(rig, roots, cid):
    from safetensors import safe_open

    fmt, lay = _build(rig, roots[cid], patch_cuda=(cid == "fp8"))
    wm = json.load(open(os.path.join(roots[cid], "model.safetensors.index.json")))["weight_map"]
    n = bad = 0
    with safe_open(os.path.join(roots[cid], "model.safetensors"), framework="pt") as fh:
        for k in sorted(wm):
            if ".layers.0." not in k:
                continue
            pr = k.split(".experts.")[1]
            e, proj = int(pr.split(".")[0]), pr.split(".")[1]
            pn = ("w13_" if proj in ("gate_proj", "up_proj") else "w2_") + ".".join(pr.split(".")[2:])
            shard = {"gate_proj": "w1", "down_proj": "w2", "up_proj": "w3"}[proj]
            n += 1
            assert hasattr(lay, pn), f"{cid}: checkpoint tensor {k} has no module parameter {pn}"
            try:
                lay.weight_loader(getattr(lay, pn), fh.get_tensor(k), k, shard, e)
            except Exception as exc:  # noqa: BLE001
                bad += 1
                pytest.fail(f"{cid}: {k} -> {pn}: {type(exc).__name__}: {exc}")
    assert n and not bad


# =====================================================================================================================
# the FP8 module is the Marlin W8A16 form on every card of a tier (Notaus: FLLIPER_FORMHP_FP8_TIER_MARLIN=0)
# =====================================================================================================================
@pytest.mark.parametrize("cc", [(8, 6), (12, 0)])
def test_fp8_tier_module_is_marlin_on_every_card(rig, roots, cc):
    old = torch.cuda.get_device_capability
    torch.cuda.get_device_capability = lambda *a, **k: cc
    try:
        _fmt, lay = _build(rig, roots["fp8"], patch_cuda=True)
    finally:
        torch.cuda.get_device_capability = old
    assert lay.quant_method.use_marlin, f"sm_{cc[0]}{cc[1]}: the FP8 tier module must keep the Marlin W8A16 arena form (marlin_block_from_layer)"


def test_fp8_tier_marlin_notaus(rig, roots, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_FP8_TIER_MARLIN", "0")
    old = torch.cuda.get_device_capability
    torch.cuda.get_device_capability = lambda *a, **k: (12, 0)   # the 5090: native FP8 -> the stock resolution (no Marlin)
    try:
        _fmt, lay = _build(rig, roots["fp8"], patch_cuda=True)
    finally:
        torch.cuda.get_device_capability = old
    assert not lay.quant_method.use_marlin


def test_fp8_outside_a_tier_keeps_the_stock_resolution(rig, roots):
    """Form A / the draft / any non-tier FusedMoE: untouched (use_marlin follows the card, as before)."""
    from flliper.srt import formhp_expert_format as ef
    from flliper.srt.layers.moe.fused_moe_triton.layer import FusedMoE
    from flliper.srt.layers.quantization import fp8 as _fp8

    ef.activate_from_checkpoint(roots["fp8"])
    old_c = torch.cuda.get_device_capability
    torch.cuda.get_device_capability = lambda *a, **k: (12, 0)
    old = _fp8._is_cuda
    _fp8._is_cuda = True
    try:
        lay = FusedMoE(num_experts=Y.EXPERTS, hidden_size=Y.H, intermediate_size=Y.I, layer_id=0, top_k=2,
                       quant_config=_quant_config(roots["fp8"]), prefix="model.language_model.layers.0.mlp.experts")
    finally:
        _fp8._is_cuda = old
        torch.cuda.get_device_capability = old_c
    assert not lay._formhp_tier_module


# =====================================================================================================================
# the arena of a GPTQ / compressed-tensors act_order module: g_idx under both quant methods' names
# =====================================================================================================================
@pytest.mark.parametrize("names", [("w13_g_idx", "w2_g_idx"), ("w13_weight_g_idx", "w2_weight_g_idx")], ids=["gptq", "ct"])
def test_act_order_arena_reads_both_modules_g_idx_names(rig, roots, names):
    from flliper.srt import formhp_expert_format as ef
    from flliper.srt.expfmt.loaders import gptq_family as gf

    fmt = ef.activate_from_checkpoint(roots["gptq_act"])
    assert fmt.descriptor.act_order
    s = Y.EXPERTS
    gidx_w13, gidx_w2 = names
    base = (gf.GPTQ_FAMILY_PARAMS if gidx_w13 == "w13_g_idx" else gf.CT_INT_SYM_PARAMS)
    ns = types.SimpleNamespace(
        **{p: torch.zeros((s, 4, 4), dtype=torch.int32) if f in ("w13", "w2") else torch.zeros((s, 2, 4), dtype=torch.bfloat16)
           for f, p in base},
        **{gidx_w13: torch.arange(s * Y.H, dtype=torch.int32).reshape(s, Y.H), gidx_w2: torch.arange(s * Y.I, dtype=torch.int32).reshape(s, Y.I),
           "w13_g_idx_sort_indices": torch.zeros((s, Y.H), dtype=torch.int32), "w2_g_idx_sort_indices": torch.zeros((s, Y.I), dtype=torch.int32)})
    from flliper.srt.expfmt.entry import set_current

    # the adapter of THIS module convention decides the names (entry.module_params): the boot adapter is the gptq one, so the
    # compressed-tensors names go through the same code under their own adapter
    ad_name = "gptq" if gidx_w13 == "w13_g_idx" else "ct-int-sym"
    ad = next(a for a in __import__("flliper.srt.expfmt", fromlist=["adapters"]).adapters() if a.name == ad_name)
    set_current(fmt, ad)
    blk = fmt.marlin_block_from_layer(ns)
    assert blk.g13idx is not None and blk.g2idx is not None and blk.sort13 is not None and blk.sort2 is not None
    assert tuple(blk.g13idx.shape) == (s, Y.H) and tuple(blk.g2idx.shape) == (s, Y.I)


@pytest.mark.parametrize("adapter", ["gptq", "ct-int-sym"])
def test_group_adapters_have_tier_module_names(adapter):
    from flliper.srt.expfmt.entry import _MODULE_PARAMS

    got = dict(_MODULE_PARAMS[adapter])
    assert set(got) == {"w13", "w2", "s13", "s2"}


# =====================================================================================================================
# AutoAWQ gemm (quant_method awq): the module builds under the marlin runner of the Form B profiles (config only; no synthetic
# AWQ-packed checkpoint is written by the conformance set)
# =====================================================================================================================
def test_awq_gemm_module_builds_under_the_marlin_runner(rig, monkeypatch):
    from flliper.srt import formhp_expert_format as ef
    from flliper.srt.layers.quantization import QUANTIZATION_METHODS as QM
    from flliper.srt.layers.quantization import marlin_utils

    monkeypatch.setattr(marlin_utils, "get_cuda_sm", lambda: 86)   # the card the Marlin support table asks (this box has none)
    ef.set_current(None)
    q = {"quant_method": "awq", "bits": 4, "group_size": 128, "zero_point": True, "version": "gemm"}
    qc = QM[_method_of(q)].from_config(q)
    _fmt, lay = _build(rig, None, qc=qc)
    assert lay._formhp_tier_module
    assert hasattr(lay, "w13_qweight") and hasattr(lay, "w13_qzeros") and hasattr(lay, "w13_scales"), \
        sorted(n for n, _ in lay.named_parameters())
