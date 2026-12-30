"""pd-v100 1223: the drafter's own weights in 8 bit with one FP16 scale per 32 values of a row, activations in BF16 (FLLIPER_FORMHP_DRAFT_QUANT=int8g32_w8a16).
The drafter is the real DFlash2 with the real loader in a small geometry; the card's kernel is checked by karte/pdv100/q8_probe."""
from __future__ import annotations

import importlib.util
import os
import re
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch
import torch.nn.functional as F

from flliper.jit_kernel import q8g32_rows as q8
from flliper.srt import formhp_draft_quant as dq
from flliper.srt.layers import linear as linear_mod
from flliper.srt.speculative import dflash_utils as du
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")
MODE = "int8g32_w8a16"


def _load(name, rel):
    here = os.path.dirname(os.path.abspath(__file__))
    spec = importlib.util.spec_from_file_location(name, os.path.join(here, rel))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


OLD = _load("_draft_quant_1030", "test_formhp_draft_quant_1030.py")
_ctx = OLD._ctx                                                                      # its parallel context, for every test here
OLD.INTERMEDIATE = 512                                                               # whole K groups (the real one: 7 680)
SHAPES = {"qkv": (6144, 2560), "o": (2560, 4096), "gate_up": (15360, 2560), "down": (2560, 7680), "kproj": (640, 2560), "fc": (2560, 12800)}      # Qwen3.8-Flash-Next-DFlash2


def _loaded(mode=MODE):
    ck = OLD._checkpoint()
    cm = OLD._build(mode)
    model, a = cm.__enter__()
    model.load_weights(list(ck.items()))
    return cm, model, ck, a


# ------------------------------------------------------------------------------------------------------------------------------------------------- the numbers
def test_every_weight_lies_within_half_a_step_of_its_groups_scale():
    g = torch.Generator().manual_seed(1)
    w = (torch.randn(96, 256, generator=g) * torch.exp(2.0 * torch.randn(96, 1, generator=g)) * 0.02).to(torch.bfloat16)
    w[3, 32:64] = 0.0                                                                # a group of zeros
    w[4, :32] = 1e-9                                                                 # below FP16's smallest step: zero, no division by it
    w[6] *= 1e-3                                                                     # tiny weights: FP16's steps are coarse there, the scale must not fall short of the group's largest
    w[5, 0] = 30.0                                                                   # one value far out: only its own 32 pay for it
    codes, scales = q8.quantize(w)
    assert codes.dtype == torch.int8 and scales.dtype == torch.float16 and scales.shape == (96, 8)
    back = q8.dequantize(codes, scales)
    s = scales.to(torch.float32).repeat_interleave(32, 1)
    ok = (back - w.float()).abs() <= s * (0.5 + 2.0**-8) + 1e-12
    assert bool(ok.all()) and float(back[3, 32:64].abs().max()) == 0.0 and float(back[4, :32].abs().max()) == 0.0
    assert float((back[5, 32:] - w[5, 32:].float()).abs().max()) <= float(s[5, 32:].max()) * 0.51 and int(codes[5, 0]) == 127
    c2, s2 = q8.quantize(w, chunk_rows=7)
    assert torch.equal(codes, c2) and torch.equal(scales, s2)
    assert torch.equal(dq.emulate_weight(w, MODE), back)                             # what the offline comparison multiplies by


def test_the_fine_scale_halves_the_error_of_one_scale_a_row():
    g = torch.Generator().manual_seed(2)
    w = (torch.randn(512, 2560, generator=g) * 0.02).to(torch.bfloat16)
    rel = {m: float((dq.emulate_weight(w, m, torch.float32) - w.float()).norm() / w.float().norm()) for m in (MODE, "int8_w8a16")}
    assert rel[MODE] < 0.7 * rel["int8_w8a16"] and rel[MODE] < 0.006, rel


# --------------------------------------------------------------------------------------------------------------------------------------- the real drafter's loader
def test_the_real_loader_writes_codes_and_scales_and_keeps_k_and_v_as_shipped():
    cm, model, ck, a = _loaded()
    try:
        linears = {n: m for n, m in model.named_modules() if isinstance(m, linear_mod.LinearBase)}
        assert len(linears) == 6 * OLD.LAYERS + 1 and a.decisions[MODE] == len(linears) - OLD.LAYERS         # one projection a layer stays as shipped (KEEP_BF16)
        params = dict(model.named_parameters())
        att = "layers.0.self_attn."
        qkv = torch.cat([ck[att + f"{p}_proj.weight"] for p in "qkv"])
        for prefix, w in {att + "qkv_proj": qkv, "layers.1.mlp.gate_up_proj": torch.cat([ck["layers.1.mlp.gate_proj.weight"], ck["layers.1.mlp.up_proj.weight"]]),
                          "layers.1.mlp.down_proj": ck["layers.1.mlp.down_proj.weight"], "fc": ck["fc.weight"],
                          "layers.0.mlp_conv.kernel_projection": ck["layers.0.mlp_conv.kernel_projection.weight"]}.items():
            codes, scales = q8.quantize(w)
            assert torch.equal(params[prefix + ".weight"], codes) and torch.equal(params[prefix + ".weight_scale"], scales), prefix
        for i in range(OLD.LAYERS):
            attn = model.layers[i].self_attn
            assert du.can_dflash_use_fused_qkv_proj(attn.qkv_proj) == (True, "")
            assert torch.equal(du.dflash_kv_rows(attn.qkv_proj, attn.q_size, attn.kv_size),
                               torch.cat([ck[f"layers.{i}.self_attn.k_proj.weight"], ck[f"layers.{i}.self_attn.v_proj.weight"]]).to(torch.bfloat16))
        x = torch.randn(3, OLD.HIDDEN, dtype=torch.bfloat16)
        k, v = model.layers[0].self_attn.kv_proj_only(x)                             # the context's K/V: what the unquantised drafter writes
        assert torch.equal(k, F.linear(x, ck[att + "k_proj.weight"].to(x.dtype))) and torch.equal(v, F.linear(x, ck[att + "v_proj.weight"].to(x.dtype)))
        assert not any("kv_weight_bf16" in n for n in params)                        # no parameter: it lies on the host, the fused helper stacks it once
        line = dq.boot_line(MODE, dq.draft_quant_census(model), rank=0, fused_kv=True, decisions=dict(a.decisions))
        assert " kernel=q8g32_rows(" in line and " fused_kv=on" in line and f"kept_linears={OLD.LAYERS}" in line
    finally:
        cm.__exit__(None, None, None)


def test_a_missing_weight_and_a_wrong_split_are_named():
    ck = OLD._checkpoint()
    ck.pop("layers.1.self_attn.v_proj.weight")
    with OLD._build(MODE) as (model, _a):
        attn = model.layers[1].self_attn
        assert getattr(attn.qkv_proj, "kv_weight_bf16", None) is None                # nothing kept before both came
        assert du.can_dflash_use_fused_qkv_proj(attn.qkv_proj)[0] is False
        attn.qkv_proj.kv_weight_bf16 = torch.zeros(3, 4)
        with pytest.raises(ValueError, match="expected"):
            du.dflash_kv_rows(attn.qkv_proj, attn.q_size, attn.kv_size)
    ck = OLD._checkpoint()
    ck.pop("layers.1.mlp.down_proj.weight")
    with OLD._build(MODE) as (model, _a):
        with pytest.raises(ValueError, match="unloaded"):
            model.load_weights(list(ck.items()))


def test_the_layers_on_the_cpu_compute_the_dequantised_product():
    cm, model, ck, _a = _loaded()
    try:
        m = model.layers[1].mlp.down_proj
        m.quant_method.process_weights_after_loading(m)
        x = torch.randn(2, 4, OLD.INTERMEDIATE, dtype=torch.bfloat16)
        want = F.linear(x.float(), dq.emulate_weight(ck["layers.1.mlp.down_proj.weight"], MODE)).to(torch.bfloat16)
        assert torch.equal(m.quant_method.apply(m, x), want) and want.shape == (2, 4, OLD.HIDDEN)
    finally:
        cm.__exit__(None, None, None)


# ----------------------------------------------------------------------------------------------------------------------------------- the variants of the kernel
def test_python_and_source_name_the_same_variants():
    src = open(os.path.join(os.path.dirname(q8.__file__), "csrc", "gemm", "q8g32_rows.cuh")).read()
    s = src[src.index("#define Q8G32_SLICED_VARIANTS"): src.index("#define Q8G32_TILE_VARIANTS")]
    t = src[src.index("#define Q8G32_TILE_VARIANTS"): src.index("namespace {", src.index("#define Q8G32_TILE_VARIANTS"))]
    assert tuple((int(a), int(b), int(c == "true")) for a, b, c in re.findall(r"Q8S\((\d+), (\d+), (true|false)\)", s)) == q8.SLICED
    assert tuple(tuple(int(x) for x in m) for m in re.findall(r"Q8T\((\d+), (\d+), (\d+),", t)) == q8.TILES


@pytest.mark.parametrize("name", sorted(SHAPES))
def test_every_shape_of_the_drafter_has_a_built_variant_at_every_number_of_rows(name):
    n, k = SHAPES[name]
    assert q8.unfit(n, k) is None and dq.shape_ok(MODE, n, k)
    for t in list(range(1, 130)) + [512, 2048, 4096]:
        mode, a, b, c = q8.config(t, n, k)
        if mode == 0:
            assert (a, b, c) in q8.SLICED and k % (64 * b) == 0 and t <= 2 * a, (t, a, b)       # at most two columns of blocks
        else:
            assert (a, b, c) in q8.TILES and k % 256 == 0
        assert (mode, a, b, c) in q8.candidates(t, n, k) or t > 64
        for cfg in q8.candidates(t, n, k):
            assert (cfg[1:] in q8.SLICED and k % (64 * cfg[2]) == 0) if cfg[0] == 0 else cfg[1:] in q8.TILES
    assert len(q8.candidates(8, n, k)) >= 3 and len(q8.candidates(64, n, k)) >= 4
    assert q8.unfit(n + 8, k) and q8.unfit(n, k + 64) and not dq.shape_ok(MODE, n + 8, k)


def test_the_table_of_the_card_names_built_variants_that_fit():
    for (n, k), row in q8.MEASURED.items():
        for t, cfg in zip((8, 16, 32, 64), row):
            assert cfg in q8.candidates(t, n, k), (n, k, t)
            assert q8.config(t, n, k) == cfg and q8.config(t - 1, n, k) == cfg


def test_the_projection_that_makes_the_convolution_in_front_of_the_attention_stays_16_bit():
    cm, model, ck, a = _loaded()
    try:
        for i, l in enumerate(model.layers):
            assert type(l.attention_conv.kernel_projection.quant_method).__name__ == "UnquantizedLinearMethod"
            w = l.attention_conv.kernel_projection.weight.data
            assert w.is_floating_point() and torch.equal(w, ck[f"layers.{i}.attention_conv.kernel_projection.weight"].to(w.dtype))
            assert l.mlp_conv.kernel_projection.weight.dtype == torch.int8                # the other one of a layer does not matter as much
        assert a.decisions["keep:sensitive"] == len(model.layers) and not any(m.endswith("attention_conv.kernel_projection") for m in a.modules)
    finally:
        cm.__exit__(None, None, None)
    for other in ("int8_w8a16", "fp8_w8a16"):                                           # the modes of October quantise what they did
        with OLD._build(other) as (_m, b):
            assert b.decisions["keep:sensitive"] == 0


def test_bytes_of_the_mode():
    assert dq.weight_bytes(6144, 2560, MODE) == 6144 * 2560 * 17 // 16
    total = sum(5 * (2 if s == "kproj" else 1) * dq.weight_bytes(*SHAPES[s], MODE) for s in SHAPES if s != "fc") + dq.weight_bytes(*SHAPES["fc"], MODE)
    assert 480 < total / 2**20 < 482.0                                               # of 906 MiB in BF16
    assert 488 < (total + 5 * 640 * 2560 * (2 - 17 / 16)) / 2**20 < 490.0             # with the convolution's projection as shipped
