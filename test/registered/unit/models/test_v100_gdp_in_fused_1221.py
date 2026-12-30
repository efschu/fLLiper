"""v100 2a: a prefill pass's GDP input projections as ONE product each from the fused
storage the loader builds anyway (``GDPMixer.materialize_fused``: under MXFP8 ``w_in`` = MxCat(q | k | v | gate one MXFP8 storage,
decay | beta in the model dtype), else one model-dtype ``w_in``) instead of six F.linear calls and the torch.cat of q | k | v -- Basalt
models/mistral5/session_forward.cpp:126-130 (mx8(in), bf16(ab); MIT). On CPU:

  * the mixer's sequence form (the prefill pass, ``GDPMixer.forward``) with the fused in-projection = the six products BIT FOR BIT
    (the outputs, the final delta state, the conv tail) -- MXFP8 on (MxCat) and off (the model-dtype w_in), a fresh state and a carried one;
  * the rows the conv reads are a strided view of the one product (no copy of q | k | v);
  * ``gdp_in_fused_selftest`` (the boot's check) finds the four parts equal;
  * the selftest judges by the tolerance contract and against ONE FP32 reference (with BF16 activations the two forms sum K in
    another order -- 6d3b533ea3 died at boot on): the same products with the keys
    summed in another order pass, both forms equally near the reference, although values near zero sit many bf16 steps apart (the former "one
    step" rule refuses them: the mutant);
  * MUTANTS with a real error stop the boot: the gate read one column off (also caught by the forward comparison), q and k
    swapped, the slice one weight row off, E4M3 activations in the one product, a scale group 6 % off -- and E4M3 activations in BOTH forms,
    which agree with each other: only the FP32 reference sees them;
  * the switch: on by default, FLLIPER_ML5_GDP_IN_FUSED=0 = the six products.
"""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nc_ref as R  # noqa: E402

from flliper.srt.configs.mistral_large_5 import mistral_large_5_config_from_params  # noqa: E402
from flliper.srt.models import mistral_large_5 as M  # noqa: E402
from flliper.srt.models import ml5_mxfp8 as mxm  # noqa: E402


def _aligned_params():
    """Every MXFP8 projection on Basalt's 128 grid (as test_ml5_mxfp8_model_1220): GDP one head of 128, k / v 3 x 128."""
    p = R.small_params(dim=128)
    p.update({"head_dim": 128, "n_heads": 1, "vocab_size": 256})
    p["dsa"] = {"topk": 8, "n_heads": 1, "head_dim": 128, "norm_eps": 1e-6}
    p["gdp"] = dict(p["gdp"], n_qk_heads=1, n_v_heads=1, qk_head_dim=128, v_head_dim=128)
    p["moe"] = dict(p["moe"], num_experts=4, num_experts_per_tok=2, expert_hidden_dim=128, expert_latent_dim=32)
    return p


def _mixer(monkeypatch, mx: bool):
    gs = pytest.importorskip("flliper.kernels.ops.mamba.gdp_step")
    monkeypatch.setenv("FLLIPER_ML5_MXFP8", "1" if mx else "0")
    monkeypatch.delenv("FLLIPER_ML5_GDP_IN_FUSED", raising=False)
    mxm.reset_activation_cache()
    params = _aligned_params()
    params["gdp"] = dict(params["gdp"], conv_kernel_size=gs.GDP_TAPS)
    cfg = mistral_large_5_config_from_params(params)
    with torch.device("meta"):
        model = M.MistralLarge5TextModel(cfg, dtype=torch.bfloat16)
    assert M.materialize_gdp_fused(model, torch.device("cpu")) > 0
    for mod in model.modules():
        for n, p in list(mod._parameters.items()):
            if p is not None and p.device.type == "meta":
                mod._parameters[n] = torch.nn.Parameter(torch.empty(p.shape, dtype=p.dtype), requires_grad=False)
    M.mx_bind(model)
    M.load_checkpoint(model, R.random_weights(params, seed=3).items(), strict=False)
    g = next(b.mixer for b in model.blocks.values() if isinstance(b.mixer, M.GDPMixer))
    assert isinstance(g.w_in, mxm.MxCat) == mx
    return g


def _run(monkeypatch, g, form: str, x: torch.Tensor):
    monkeypatch.setenv("FLLIPER_ML5_GDP_IN_FUSED", form)
    mxm.reset_activation_cache()
    seen = []
    chain = g._conv_chain

    def spy(raw, tail):
        seen.append((tuple(raw.stride()), raw.is_contiguous()))
        return chain(raw, tail)

    g._conv_chain = spy
    try:
        st = {}
        y1 = g.forward(x[:24], st)                 # a fresh state
        y2 = g.forward(x[24:], st)                 # the state the first part left
    finally:
        del g._conv_chain
    return (y1, y2, st["S"].clone(), st["conv"].clone()), seen


@pytest.mark.parametrize("mx", [True, False], ids=["mxfp8", "model-dtype"])
def test_the_fused_in_projection_is_the_six_products_bit_for_bit(monkeypatch, mx):
    g = _mixer(monkeypatch, mx)
    assert M.gdp_in_fused(), "on by default"
    x = torch.randn(40, int(g.wq.shape[1]), generator=torch.Generator().manual_seed(0), dtype=torch.float32).to(torch.bfloat16)
    six, seen6 = _run(monkeypatch, g, "0", x)
    one, seen1 = _run(monkeypatch, g, "1", x)
    for name, a, b in zip(("y fresh", "y carried", "state S", "conv tail"), six, one):
        assert torch.equal(a, b), f"{name}: the fused in-projection differs from the six products"
    c = int(g.wq.shape[0]) + int(g.wk.shape[0]) + int(g.wv.shape[0])
    # the row stride of the one product: q | k | v | gate (MXFP8: decay | beta is a product of its own) or the whole w_in (model dtype)
    width = c + int(g.wo_gate.shape[0]) + (0 if mx else int(g.w_decay.shape[0]) + int(g.w_beta.shape[0]))
    assert all(cont for _, cont in seen6), seen6                                  # the six products: the torch.cat's copy
    assert all(stride[0] == width and not cont for stride, cont in seen1), seen1  # the one product: a strided view, no copy
    txt = M.gdp_in_fused_selftest(g, "cpu", rows=64)
    for part in ("raw", "gate", "decay", "beta"):
        assert f"{part} equal, to the FP32 reference fused " in txt, txt
    monkeypatch.setenv("FLLIPER_ML5_GDP_IN_FUSED", "0")
    assert not M.gdp_in_fused() and g._in_proj(x) is None


def test_mutant_gate_one_column_off_is_caught(monkeypatch):
    g = _mixer(monkeypatch, True)
    x = torch.randn(40, int(g.wq.shape[1]), generator=torch.Generator().manual_seed(1), dtype=torch.float32).to(torch.bfloat16)
    six, _ = _run(monkeypatch, g, "0", x)
    orig = M.GDPMixer._in_proj

    def bad(self, xx):
        got = orig(self, xx)
        if got is None:
            return got
        raw, gate, d, b = got
        return raw, torch.roll(gate, 1, dims=-1), d, b

    monkeypatch.setattr(M.GDPMixer, "_in_proj", bad)
    one, _ = _run(monkeypatch, g, "1", x)
    assert not torch.equal(six[0], one[0]), "the forward comparison must see the shifted gate"
    with pytest.raises(RuntimeError, match="GDP-IN-FUSED SELFTEST gate"):
        M.gdp_in_fused_selftest(g, "cpu", rows=64)


def _w32(mixer):
    return torch.cat([mxm.dequant_mxfp8(p.mx.codes, p.mx.sbytes(), torch.float32) for p in (mixer.wq, mixer.wk, mixer.wv, mixer.wo_gate)])


def _one_product(monkeypatch, form):
    """``form(mixer, x)`` -> the MXFP8 product's [M, q|k|v|gate] in place of the card's one product."""
    orig = M.GDPMixer._in_proj

    def other(self, xx):
        got = orig(self, xx)
        if got is None:
            return got
        c = int(self.wq.shape[0]) + int(self.wk.shape[0]) + int(self.wv.shape[0])
        y = form(self, xx).to(torch.bfloat16)
        return y[:, :c], y[:, c:], got[2], got[3]

    monkeypatch.setattr(M.GDPMixer, "_in_proj", other)


def _key_order(mixer, x, spoil=1.0):
    """The keys summed in another order in float32 (what cuBLASLt does for another output width); ``spoil``: the last quarter scaled."""
    w, x32 = _w32(mixer), x.float()
    k = int(w.shape[1])
    acc = torch.zeros(x.shape[0], w.shape[0], dtype=torch.float32)
    for q in (3, 1, 0, 2):                                                  # quarters of the keys, not in order
        c0, c1 = q * k // 4, (q + 1) * k // 4
        acc += (spoil if q == 3 else 1.0) * (x32[:, c0:c1] @ w[:, c0:c1].t())
    return acc


def test_another_summation_order_passes_and_the_one_step_rule_refused_it(monkeypatch):
    g = _mixer(monkeypatch, True)
    _one_product(monkeypatch, _key_order)
    txt = M.gdp_in_fused_selftest(g, "cpu", rows=2048)
    m = __import__("re").search(r"raw worst (\S+) of the contract, (\d+) of (\d+) not bit-equal, to the FP32 reference fused (\S+) / six ([0-9.e-]+)", txt)
    assert m and int(m.group(2)) > 0 and "decay equal" in txt and "beta equal" in txt, txt
    e1, e6 = float(m.group(4)), float(m.group(5))
    assert abs(e1 - e6) < 0.02 * e6 and 1e-3 < e6 < 3e-3, txt               # both equally near: the bf16 output's rounding
    # MUTANT: the rule before ("at most one bf16 step", _bf16_steps) refuses the very same values
    x = torch.randn(2048, int(g.wq.shape[1]), generator=torch.Generator().manual_seed(1221), dtype=torch.float32).to(torch.bfloat16)
    raw = g._in_proj(x)[0]
    six = torch.cat((M.F.linear(x, g.wq), M.F.linear(x, g.wk), M.F.linear(x, g.wv)), dim=-1)
    n, worst = M._bf16_steps(raw, six)
    assert n > 0 and worst > 1.0 + 1e-6, (n, worst)


def _swapped(mixer, x):
    y = _key_order(mixer, x)
    nq = int(mixer.wq.shape[0])
    return torch.cat((y[:, nq:2 * nq], y[:, :nq], y[:, 2 * nq:]), dim=-1)    # q's columns hold k's first, and the other way round


def _row_off(mixer, x):
    return x.float() @ torch.roll(_w32(mixer), 1, dims=0).t()                # every output reads its neighbour's weight row


def _e4m3(mixer, x):
    return mxm.dequant_mxfp8(*mxm.act_quant_ref(x), torch.float32) @ _w32(mixer).t()


@pytest.mark.parametrize("name, form", [("q and k swapped", _swapped), ("one weight row off", _row_off), ("E4M3 activations", _e4m3),
                                        ("a scale group 6 % off", lambda m, x: _key_order(m, x, spoil=1.0625))])
def test_a_real_error_in_the_one_product_stops_the_boot(monkeypatch, name, form):
    g = _mixer(monkeypatch, True)
    _one_product(monkeypatch, form)
    with pytest.raises(RuntimeError, match=r"GDP-IN-FUSED SELFTEST raw \(q, .*: off by"):
        M.gdp_in_fused_selftest(g, "cpu", rows=2048)


def test_e4m3_activations_in_both_forms_are_seen_by_the_fp32_reference(monkeypatch):
    g = _mixer(monkeypatch, True)
    _one_product(monkeypatch, _e4m3)
    real = M.F.linear

    def linear(x, w, bias=None):
        return mxm.linear_ref(x, w.mx) if getattr(w, "mx", None) is not None else real(x, w, bias)

    monkeypatch.setattr(M.F, "linear", linear)
    # nemochonk-1222: the way back is wrong too, so this is no verdict of the self-test (which would hand the pass to the six products) but the boot's end
    with pytest.raises(RuntimeError, match=r"GDP-IN-FUSED raw: rel_rms to the FP32 reference fused 2\.\d+e-02, six products 2\.\d+e-02 .*no way back"):
        M.gdp_in_fused_selftest(g, "cpu", rows=2048)


def test_six_products_that_are_wrong_themselves_are_no_way_back(monkeypatch):
    """nemochonk-1222: the boot answers a failure by going back to the six products -- not when it is THEY that are off (here by one weight row), the one product being right."""
    g = _mixer(monkeypatch, True)
    _one_product(monkeypatch, _key_order)
    real = M.F.linear

    def linear(x, w, bias=None):
        return torch.roll(mxm.linear_ref(x, w.mx), 1, dims=-1) if getattr(w, "mx", None) is not None else real(x, w, bias)

    monkeypatch.setattr(M.F, "linear", linear)
    with pytest.raises(RuntimeError, match=r"^GDP-IN-FUSED raw \(q, columns .*the six products are .* from the FP32 reference themselves .*no way back"):
        M.gdp_in_fused_selftest(g, "cpu", rows=256)
