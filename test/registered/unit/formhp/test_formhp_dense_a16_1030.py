# SPDX-License-Identifier: Apache-2.0
"""formhp-a16-1030: the FP8 dense rows above small-T keep BF16 activations (W8A16) by default;
W8A8 only as a switch (FLLIPER_FORMHP_DENSE_PREFILL_ACT=a8).

Pinned on the CPU:
  * the switch (a16 default | a8, typo refused by name) and the lanes by row count: <= small_t GEMV, > small_t "a16" (never W8A8)
    unless a8;
  * the A16 GEMM (FP8 slab dequant exact to bf16 + F.linear + per-row scale): matches the exact dequantised product within two
    bf16 roundings, one slab == many slabs (N and M tiling), bias / 3-D input; its error is far below a simulated W8A8 activation
    quantiser on the same data;
  * routing: <= 64 rows the GEMV (tuned GEMV tile or default tile, max_rows 64), a declining GEMV -> A16 GEMM, > 64 rows -> A16 GEMM,
    W8A8 never reached under a16; the small-T GEMV declining keeps W8A16; one FORMHP-DENSE-A16 line;
  * the autotuner under a16 times GEMV tiles only with the GEMV default as the default lane;
  * FORMHP-PRECISION: dense=fp8(w8a16 decode, w8a16 prefill) (a8: w8a8 prefill);
  * launcher / argparse / env / profile defaults a16; construct refuses a typo; KLD a8 arm gets its own dump.
"""

from __future__ import annotations

import logging
import os
import types

import pytest
import torch

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

from flliper.srt import formhp_dense_quant as fdq
from flliper.srt.layers.quantization import formhp_dense_fp8 as D
from flliper.srt.layers.quantization import formhp_fp8_autotune as at
from flliper.srt.layers.quantization import formhp_fp8_gemv as fg
from flliper.srt.layers.quantization.formhp_dense_fp8 import FormhpDenseFp8LinearMethod

HIDDEN = 2560


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for k in ("FLLIPER_FORMHP_DENSE_PREFILL_ACT", "FLLIPER_FORMHP_FP8_SMALL_T", "FLLIPER_FORMHP_FP8_TUNE",
              "FLLIPER_FORMHP_DENSE_A16_CHUNK_MIB", "FLLIPER_FORMHP_SHARED_HC_QUANT"):
        monkeypatch.delenv(k, raising=False)
    fg._load_table.cache_clear()
    fdq.disarm()
    at.reset()
    yield
    fdq.disarm()
    at.reset()
    fg._load_table.cache_clear()


class _X:
    """Shape surface of a CUDA activation without a GPU."""

    def __init__(self, rows, k=HIDDEN, cuda=True):
        self.shape, self.is_cuda, self.dtype = (rows, k), cuda, torch.bfloat16

    def dim(self):
        return 2

    def numel(self):
        return self.shape[0] * self.shape[1]


# --------------------------------------------------------------------------- the switch and the lanes
def test_switch_default_and_refusal(monkeypatch):
    from flliper.srt.environ import envs

    assert envs.FLLIPER_FORMHP_DENSE_PREFILL_ACT.default == "a16" and envs.FLLIPER_FORMHP_DENSE_A16_CHUNK_MIB.default == 96
    assert D.PREFILL_ACTS == ("a16", "a8") and D.prefill_act_switch() == "a16" and D.prefill_act_switch("A8") == "a8"
    monkeypatch.setenv("FLLIPER_FORMHP_DENSE_PREFILL_ACT", "w8a8")
    with pytest.raises(ValueError, match="FLLIPER_FORMHP_DENSE_PREFILL_ACT"):
        D.prefill_act_switch()


@pytest.mark.parametrize("act,rows,want", [
    (None, 1, "w8a16"), (None, 16, "w8a16"), (None, 17, "a16"), (None, 64, "a16"), (None, 16384, "a16"),
    ("a8", 16, "w8a16"), ("a8", 17, "w8a8"), ("a8", 16384, "w8a8"),
])
def test_lane_by_rows_and_switch(act, rows, want, monkeypatch):
    if act:
        monkeypatch.setenv("FLLIPER_FORMHP_DENSE_PREFILL_ACT", act)
    m = FormhpDenseFp8LinearMethod()
    assert m.lane(_X(rows)) == want
    assert m.lane(_X(rows, cuda=False)) == "w8a8"  # no GPU lane off the GPU


# --------------------------------------------------------------------------- the A16 GEMM
def _fp8_weight(n, k, seed=0):
    torch.manual_seed(seed)
    w = (torch.randn(n, k) * torch.logspace(-3, 0, n).unsqueeze(1)).to(torch.bfloat16)
    codes, scales = fdq.quantize_rows_chunked(w)
    return codes, scales


def _bf16_bound(ref, sab):
    # two roundings of the output to bf16 (GEMM, scale): 2 x half an ulp = 2**-8 relative (2**-7 with slack), plus the fp32
    # accumulation-order slack relative to the term scale sum |x||w| (cancellation near 0)
    return ref.abs() * 2.0**-7 + sab * 2.0**-14


def _ref(x2, codes, scales):
    wd = codes.double() * scales.double().reshape(-1, 1)
    return x2.double() @ wd.t(), x2.double().abs() @ wd.abs().t()


def test_a16_gemm_matches_the_exact_dequantised_product():
    codes, scales = _fp8_weight(512, 256)
    x = (torch.randn(37, 256) * 0.5).to(torch.bfloat16)
    ref, sab = _ref(x, codes, scales)
    y = D.a16_gemm(x, codes, scales.unsqueeze(1))
    assert y.dtype == torch.bfloat16 and y.shape == (37, 512)
    assert bool(((y.double() - ref).abs() <= _bf16_bound(ref, sab)).all())
    # e4m3 -> bf16 is exact: the slab holds the codes' values bit for bit
    assert torch.equal(codes.to(torch.bfloat16).float(), codes.float())


def test_a16_gemm_slabs_equal_one_slab_and_bias_3d():
    codes, scales = _fp8_weight(1000, 256, seed=1)
    x = (torch.randn(2, 50, 256) * 0.5).to(torch.bfloat16)
    one = D.a16_gemm(x, codes, scales, cap_bytes=1 << 30)
    many = D.a16_gemm(x, codes, scales, cap_bytes=128 * 256 * 2)     # N slabs of 128 rows
    tiny = D.a16_gemm(x, codes, scales, cap_bytes=128 * 256 * 2 // 4)  # forces the M tiling of each output tile too
    assert one.shape == many.shape == tiny.shape == (2, 50, 1000)
    ref, sab = _ref(x.reshape(-1, 256), codes, scales)
    for y in (one, many, tiny):
        assert bool(((y.reshape(-1, 1000).double() - ref).abs() <= _bf16_bound(ref, sab)).all())
    b = torch.randn(1000).to(torch.bfloat16)
    assert torch.allclose(D.a16_gemm(x, codes, scales, bias=b).float(), (one + b).float())


def test_a16_error_is_far_below_a_simulated_w8a8_activation():
    """Same FP8 weight: A16 (bf16 activation) vs a per-token e4m3 activation (what the a8 lane quantises) against the exact
    product of the dequantised weight with the BF16 activation."""
    codes, scales = _fp8_weight(256, 512, seed=2)
    torch.manual_seed(3)
    x = (torch.randn(64, 512) * torch.logspace(-2, 1, 512)).to(torch.bfloat16)
    wd = codes.double() * scales.double().unsqueeze(1)
    ref = x.double() @ wd.t()
    a16 = D.a16_gemm(x, codes, scales).double()
    xs = x.float().abs().amax(dim=1, keepdim=True) / 448.0
    xq = (x.float() / xs).to(torch.float8_e4m3fn).float() * xs
    a8 = xq.double() @ wd.t()
    rel = lambda y: float((y - ref).norm() / ref.norm())  # noqa: E731
    assert rel(a16) < 4e-3 and rel(a8) > 5 * rel(a16), (rel(a16), rel(a8))


# --------------------------------------------------------------------------- routing
def _layer(n=64, k=32):
    codes, scales = _fp8_weight(n, k, seed=4)
    return types.SimpleNamespace(weight=codes.t(), weight_scale=scales.unsqueeze(1))  # [in, out] view like the loaded module


def test_apply_routes_a16_never_w8a8(monkeypatch, caplog):
    m = FormhpDenseFp8LinearMethod()
    monkeypatch.setattr(m, "apply_w8a8", lambda *a, **k: (_ for _ in ()).throw(AssertionError("W8A8 under a16")))
    monkeypatch.setattr(m, "apply_tuned", lambda *a, **k: (_ for _ in ()).throw(AssertionError("W8A8 tuner under a16")))
    lay = _layer()
    got = []

    def fake_gemv(x, w_nk, sc, dt, cfg=None, native=None, sk=None, max_rows=16):
        got.append(("gemv", cfg, max_rows, tuple(w_nk.shape)))
        return torch.ones(x.shape[0], w_nk.shape[0])

    monkeypatch.setattr(fg, "formhp_fp8_gemv", fake_gemv)
    monkeypatch.setattr(m, "lane", lambda x: "a16")
    x48 = torch.zeros(48, 32, dtype=torch.bfloat16)
    # a GEMV decision of the (GEMV-only) tuner: its tile, max_rows 64
    monkeypatch.setattr(at, "pick", lambda method, lyr, xx: at.Decision("gemv", (64, 128, 2, 4, 3), 5.0, 9.0))
    y = m.apply(lay, x48, bias=torch.full((64,), 2.0))
    assert got == [("gemv", (64, 128, 2, 4, 3), 64, (64, 32))] and float(y[0, 0]) == 3.0
    # no decision: the GEMV's default tile
    got.clear()
    monkeypatch.setattr(at, "pick", lambda method, lyr, xx: None)
    m.apply(lay, x48)
    assert got == [("gemv", None, 64, (64, 32))]
    # a declining GEMV and > 64 rows: the A16 GEMM, named once
    seen = []
    monkeypatch.setattr(D, "a16_gemm", lambda x, w, s, bias=None: seen.append((tuple(x.shape), tuple(w.shape))) or "A16")
    monkeypatch.setattr(fg, "formhp_fp8_gemv", lambda *a, **k: None)
    D._A16_NOTED.clear()
    with caplog.at_level(logging.INFO, logger=D.__name__):
        assert m.apply(lay, x48) == "A16"
        assert m.apply(lay, torch.zeros(4096, 32, dtype=torch.bfloat16)) == "A16"
    assert seen == [((48, 32), (64, 32)), ((4096, 32), (64, 32))]
    lines = [r.getMessage() for r in caplog.records if "FORMHP-DENSE-A16" in r.getMessage()]
    assert len(lines) == 1 and "+5-9 % prefill time" in lines[0]
    # the small-T GEMV declining keeps W8A16 numerics (A16), never W8A8
    calls = []
    monkeypatch.setattr(m, "lane", lambda x: "w8a16")
    monkeypatch.setattr(m, "apply_w8a16", lambda *a, **k: calls.append("w8a16") or None)
    monkeypatch.setattr(m, "apply_a16", lambda *a, **k: calls.append("a16") or "A")
    assert m.apply(lay, _X(4)) == "A" and calls == ["w8a16", "a16"]


def test_apply_a8_keeps_the_old_lane(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_DENSE_PREFILL_ACT", "a8")
    m = FormhpDenseFp8LinearMethod()
    monkeypatch.setattr(m, "apply_a16", lambda *a, **k: (_ for _ in ()).throw(AssertionError("A16 under a8")))
    monkeypatch.setattr(m, "apply_tuned", lambda *a, **k: None)
    monkeypatch.setattr(m, "apply_w8a8", lambda layer, x, bias=None, backend=None: "W8A8")
    assert m.apply(None, _X(4096)) == "W8A8"
    monkeypatch.setattr(m, "apply_w8a16", lambda *a, **k: None)
    assert m.apply(None, _X(4)) == "W8A8"


def test_a16_gemm_end_to_end_on_a_loaded_module():
    """A real online-FP8 module (loaded through the quantising loader) on the A16 GEMM: the BF16 checkpoint weight's product within
    the e4m3 weight error, and exactly the dequantised product within two bf16 roundings."""
    from flliper.srt.layers.linear import ReplicatedLinear

    fdq.arm("fp8", False)
    lin = ReplicatedLinear(HIDDEN, 512, bias=False, quant_config=None, prefix="model.language_model.layers.0.linear_attn.out_proj",
                           params_dtype=torch.bfloat16)
    fdq.disarm()
    torch.manual_seed(5)
    w = (torch.randn(512, HIDDEN) * 0.02).to(torch.bfloat16)
    lin.weight.weight_loader(lin.weight, w)
    lin.quant_method.process_weights_after_loading(lin)
    x = (torch.randn(100, HIDDEN) * 0.5).to(torch.bfloat16)
    y = lin.quant_method.apply_a16(lin, x)
    ref, sab = _ref(x, lin.weight.t(), lin.weight_scale)
    assert bool(((y.double() - ref).abs() <= _bf16_bound(ref, sab)).all())
    full = x.double() @ w.double().t()
    assert float((y.double() - full).norm() / full.norm()) < 0.05  # the e4m3 weight error (~2.6 %) dominates


# --------------------------------------------------------------------------- autotuner
def test_autotuner_under_a16_times_gemv_tiles_only(monkeypatch):
    seen = {}

    def fake_tune(n, k, bm, run, default, sm, **kw):
        seen.update(default=default, backends=kw.get("backends"), allow_gemv=kw.get("allow_gemv"))
        return None, "keep"

    monkeypatch.setattr(at, "tune", fake_tune)
    monkeypatch.setattr(at, "_capturing", lambda: False)
    monkeypatch.setattr(at, "timer_for", lambda dev: (lambda fn: 1.0, "warm"))
    monkeypatch.setattr(at, "_env", lambda name, default: 0 if name == "FLLIPER_FORMHP_FP8_AUTOTUNE_GEMV" else default)
    m = FormhpDenseFp8LinearMethod()
    layer = types.SimpleNamespace(weight=types.SimpleNamespace(shape=(4096, 2560)), weight_scale=None)
    x = _X(24, k=4096)
    x.device = None
    assert at.pick(m, layer, x) is None
    assert seen["default"][0] == "gemv" and seen["backends"] == () and seen["allow_gemv"] is True
    assert seen["default"][1] == tuple(fg.default_gemv_config(32, 2560, 4096, fg._sm_count(None)))
    # a8: the W8A8 default and backends as before
    at.reset()
    monkeypatch.setenv("FLLIPER_FORMHP_DENSE_PREFILL_ACT", "a8")
    at.pick(FormhpDenseFp8LinearMethod(), layer, x)
    assert seen["default"][0] == "w8a8" and seen["backends"] == ("cutlass", "torch", "triton")


# --------------------------------------------------------------------------- FORMHP-PRECISION
def test_precision_label_and_line(monkeypatch):
    from flliper.srt import formhp_precision as P
    from flliper.srt.layers.linear import ReplicatedLinear

    assert FormhpDenseFp8LinearMethod().precision_label() == "fp8(w8a16 decode, w8a16 prefill)"
    assert FormhpDenseFp8LinearMethod.label == "formhp-dense-fp8"  # the census label is untouched
    fdq.arm("fp8", False)
    root = torch.nn.Module()
    root.model = torch.nn.Module()
    lay = torch.nn.Module()
    lay.qkv_proj = ReplicatedLinear(HIDDEN, 640, bias=False, quant_config=None, prefix="model.layers.0.qkv_proj",
                                    params_dtype=torch.bfloat16)
    root.model.layers = torch.nn.ModuleList([lay])
    fdq.disarm()
    m = lay.qkv_proj
    m.weight.weight_loader(m.weight, (torch.randn(640, HIDDEN) * 0.02).to(torch.bfloat16))
    m.quant_method.process_weights_after_loading(m)
    line = P.precision_line(types.SimpleNamespace(model=root, tp_rank=0), None, "host")
    assert "dense=fp8(w8a16 decode, w8a16 prefill)[1]" in line
    monkeypatch.setenv("FLLIPER_FORMHP_DENSE_PREFILL_ACT", "a8")
    assert FormhpDenseFp8LinearMethod().precision_label() == "fp8(w8a16 decode, w8a8 prefill)"


# --------------------------------------------------------------------------- launcher / argparse / profile / construct / KLD
def test_launcher_env_and_argparse():
    from flliper.srt.pdflip import formhp_launch as F

    assert F.DENSE_PREFILL_ACTS == ("a16", "a8")
    d = F.options_from_namespace(types.SimpleNamespace())
    assert d.dense_prefill_act == "a16" and F.formhp_env(d)["FLLIPER_FORMHP_DENSE_PREFILL_ACT"] == "a16"
    o = F.options_from_namespace(types.SimpleNamespace(formhp_dense_prefill_act="a8"))
    assert F.formhp_env(o)["FLLIPER_FORMHP_DENSE_PREFILL_ACT"] == "a8"
    with pytest.raises(F.FormHpRefused, match="--formhp-dense-prefill-act"):
        F.FormHpOptions(dense_prefill_act="w8a8").validate()
    src = open(os.path.join(os.path.dirname(__file__), "../../../../python/flliper/srt/pdflip/launcher.py")).read()
    assert 'ap.add_argument("--formhp-dense-prefill-act", choices=("a16", "a8"), default="a16"' in src


def test_profile_default_a16():
    src = open(os.path.join(os.path.dirname(__file__), "../../../../tools/profiles/profconv/nf-nvfp4-b.env")).read()
    assert 'NF_FORMB_DENSE_PREFILL_ACT="${NF_FORMB_DENSE_PREFILL_ACT:-a16}"' in src
    assert 'case "$NF_FORMB_DENSE_PREFILL_ACT" in a16|a8)' in src
    assert '--formhp-dense-prefill-act "$NF_FORMB_DENSE_PREFILL_ACT"' in src


def test_construct_refuses_a_typo(monkeypatch):
    from flliper.srt import formhp_construct as fc

    assert fc._prefill_act_switch() == "a16"
    monkeypatch.setenv("FLLIPER_FORMHP_DENSE_PREFILL_ACT", "fp8")
    with pytest.raises(fc.FormhpConstructError, match="FLLIPER_FORMHP_DENSE_PREFILL_ACT"):
        fc._prefill_act_switch()


def test_kld_a8_arm_variant(monkeypatch):
    from flliper.srt import formhp_kld_report as K

    assert K.variant_tag("fp8", "fp8", "bf16", "a16") == ""
    assert K.variant_tag("fp8", "fp8", "bf16", "a8") == "act_a8"
    assert K.variant_tag("bf16", "bf16", "bf16", "a8") == ""         # no FP8 module: a8 changes nothing
    assert K.variant_tag("int8g32", "fp8", "follow", "a8") == "shc_follow-act_a8"
    monkeypatch.setenv("FLLIPER_FORMHP_DENSE_PREFILL_ACT", "a8")
    assert "dense_act=a8" in K.boot_context()
