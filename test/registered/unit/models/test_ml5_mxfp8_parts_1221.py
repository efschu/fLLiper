"""nemochonk-1221 (v100 mx3).

K3'''' 53b724747d: the logit probe top1 95.07 % against the noise floor 98.3 %, the draft acceptance below its gate on
werkzeug / code -- the A/B boots measure which MXFP8 part moves it. Each part has its boot switch (ml5_mxfp8.PARTS), default ON:
  head  FLLIPER_ML5_MXFP8_HEAD   the output head (own scales)
  gdp   FLLIPER_ML5_MXFP8_GDP    the GDP mixers' wq / wk / wv / wo_gate and wo (own scales)
  qat   FLLIPER_ML5_MXFP8_QAT    the text model's release-scale projections (SDSA, indexer wq_b, dense, shared expert)
  mtp   FLLIPER_ML5_MXFP8_MTP    everything the MTP head declares (mtp_linear, its SDSA, indexer, shared expert)
A part switched off is that part as shipped (BF16): not declared, not packed, its release scales not read, booked as shipped.
"""
import contextlib
import json
import os
import sys
import types

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nc_ref as R  # noqa: E402

from flliper.srt.configs.mistral_large_5 import (KIND_FP8_SCALE, Assignment,  # noqa: E402
                                                 mistral_large_5_config_from_params)
from flliper.srt.models import mistral_large_5 as M  # noqa: E402
from flliper.srt.models import ml5_mxfp8 as mx  # noqa: E402

SWITCHES = {p: f"FLLIPER_ML5_MXFP8_{p.upper()}" for p in mx.PARTS}


@pytest.fixture
def env(monkeypatch):
    monkeypatch.setenv("FLLIPER_ML5_MXFP8", "1")
    for v in SWITCHES.values():
        monkeypatch.delenv(v, raising=False)
    for v in ("FLLIPER_ML5_MXFP8_ACT", "FLLIPER_ML5_MXFP8_MTP_ACT", "FLLIPER_ML5_W8A16_SCRATCH_MIB", "TRITON_INTERPRET"):
        monkeypatch.delenv(v, raising=False)          # TRITON_INTERPRET: off the card the products are the references here
    mx.reset_activation_cache()
    yield monkeypatch
    mx.w16_scratch_drop_for_tests()            # nemochonk-1222: the selftest block makes the unpack scratch (here on the CPU)


def _nano_cfg():
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "nc_ref_nano_params.json")) as fh:
        return mistral_large_5_config_from_params(json.load(fh))


def _targets():
    from flliper.srt import formhp_construct as fc

    cfg = _nano_cfg()
    text, mtp = fc._ml5_mx_targets(cfg)
    return cfg, set(text), set(mtp)


def _part_of(cfg, name):
    """The part a text-model projection belongs to, from the geometry alone (not from the code under test)."""
    gdp = {str(b.idx) for b in cfg.blocks if b.mixer == "gdp"}
    if name == "lm_head":
        return "head"
    bits = name.split(".")
    if bits[0] == "blocks" and bits[1] in gdp and bits[2] == "mixer" and bits[-1] in ("wq", "wk", "wv", "wo_gate", "wo"):
        return "gdp"
    return "qat"


def test_the_default_is_todays_model(env):
    cfg, text, mtp = _targets()
    by = {p: {n for n in text if _part_of(cfg, n) == p} for p in ("head", "gdp", "qat")}
    assert len(by["head"]) == 1 and len(by["gdp"]) == 32 * 5 and len(by["qat"]) == 8 * 5 + 4 * 2 + 28 * 2, {k: len(v) for k, v in by.items()}
    assert mtp == {"proj", "mixer.wq", "mixer.wk", "mixer.wv", "mixer.wo", "mixer.indexer.wq", "moe.shared_w1", "moe.shared_w2"}
    assert mx.parts_line() == "parts head=on gdp=on qat=on mtp=on act=bf16 mtp_act=bf16"      # nemochonk-1222: + the activations


@pytest.mark.parametrize("part", mx.PARTS)
def test_each_switch_keeps_exactly_its_part_as_shipped(env, part):
    cfg, text_all, mtp_all = _targets()
    env.setenv(SWITCHES[part], "0")
    _, text, mtp = _targets()
    assert text == {n for n in text_all if part == "mtp" or _part_of(cfg, n) != part}, part
    assert mtp == (set() if part == "mtp" else mtp_all), part
    assert f"{part}=off" in mx.parts_line() and mx.parts_line().count("=on") == 3


def test_all_four_off_is_the_master_switch(env):
    for v in SWITCHES.values():
        env.setenv(v, "0")
    _, text, mtp = _targets()
    assert not text and not mtp
    env.setenv("FLLIPER_ML5_MXFP8", "0")
    for v in SWITCHES.values():
        env.delenv(v)
    _, text, mtp = _targets()
    assert not text and not mtp and mx.parts_line() == "parts head=off gdp=off qat=off mtp=off act=bf16 mtp_act=bf16"


def test_the_release_scales_are_read_only_for_their_part(env):
    host = types.SimpleNamespace(formb_role="host", _formb_assignment=lambda n: Assignment(KIND_FP8_SCALE, "blocks.0.mlp.w1"))
    drafter = types.SimpleNamespace(shadow=False)
    assert M.MistralLarge5ForCausalLM.weight_name_needed(host, "layers.1.ffn.ffn.w1.qscale_weight")
    assert M.MistralLarge5MTP.weight_name_needed(drafter, "mtp_linear.qscale_weight")
    env.setenv(SWITCHES["qat"], "0")
    assert not M.MistralLarge5ForCausalLM.weight_name_needed(host, "layers.1.ffn.ffn.w1.qscale_weight")
    assert M.MistralLarge5MTP.weight_name_needed(drafter, "mtp_linear.qscale_weight")
    env.setenv(SWITCHES["mtp"], "0")
    assert not M.MistralLarge5MTP.weight_name_needed(drafter, "mtp_linear.qscale_weight")
    assert M.MistralLarge5MTP.weight_name_needed(drafter, "mtp_linear.weight")


def _aligned_params():
    p = R.small_params(dim=128)
    p.update({"head_dim": 128, "n_heads": 1, "vocab_size": 256})
    p["dsa"] = {"topk": 8, "n_heads": 1, "head_dim": 128, "norm_eps": 1e-6}
    p["gdp"] = dict(p["gdp"], n_qk_heads=1, n_v_heads=1, qk_head_dim=128, v_head_dim=128)
    p["moe"] = dict(p["moe"], num_experts=4, num_experts_per_tok=2, expert_hidden_dim=128, expert_latent_dim=32)
    return p


def test_a_model_with_the_head_off_loads_the_head_as_shipped_and_names_the_parts(env):
    env.setenv(SWITCHES["head"], "0")
    params = _aligned_params()
    cfg = mistral_large_5_config_from_params(params)
    model = M.MistralLarge5TextModel(cfg, dtype=torch.float32)
    M.mx_bind(model)
    w = R.random_weights(params, seed=3)
    counts = M.load_checkpoint(model, w.items())
    views = {n: p.mx for n, p in model.named_parameters() if getattr(p, "mx", None) is not None}
    assert "lm_head" not in views and views and counts["mxfp8_packed"] == len(views)
    assert model.lm_head.dtype == torch.float32 and torch.equal(model.lm_head, w["output.weight"].float())
    assert not hasattr(M._HeadWeight(model.lm_head), "quant_method")
    assert model.__dict__["_mx_off"] == {"lm_head": "head"}
    assert M.mx_part_counts(model) == {"head": 0, "gdp": len([n for n in views if _part_of(cfg, n) == "gdp"]),
                                       "qat": len([n for n in views if _part_of(cfg, n) == "qat"]), "mtp": 0}
    said = []
    env.setattr(M, "logger", types.SimpleNamespace(info=lambda fmt, *a: said.append(fmt % a), warning=lambda *a: None))
    M.MistralLarge5ForCausalLM._mx_selftest(types.SimpleNamespace(model=model))
    # nemochonk-1222 (W8A16): first the unpack scratch's line, then the selftest's (the ways named: "ref" off the card)
    assert len(said) == 2 and said[0].startswith("ML5-W8A16 SCRATCH made "), said
    assert said[1].startswith("ML5-MXFP8 SELFTEST OK parts head=off gdp=on qat=on mtp=on act=bf16 mtp_act=bf16 "), said
    assert "lm_head@" not in said[1] and "wq@4/ref=" in said[1], said


def test_mutant_the_mtp_head_without_its_part_scope_is_caught(env):
    """Mutant: the MTP head's SDSA / indexer / shared expert declared without the "mtp" scope -- they would follow the QAT switch and
    stay MXFP8 with FLLIPER_ML5_MXFP8_MTP=0."""
    env.setenv(SWITCHES["mtp"], "0")
    env.setattr(M, "_mx_part", lambda part: contextlib.nullcontext())
    _, _, mtp = _targets()
    with pytest.raises(AssertionError):
        assert mtp == set(), sorted(mtp)


def test_mutant_a_switch_that_is_not_read_is_caught(env):
    """Mutant: part_on ignoring the part's switch (only the master) -- FLLIPER_ML5_MXFP8_HEAD=0 would leave the head MXFP8."""
    env.setenv(SWITCHES["head"], "0")
    env.setattr(mx, "part_on", lambda part: mx.on())
    _, text, _ = _targets()
    with pytest.raises(AssertionError):
        assert "lm_head" not in text


def test_a_model_with_gdp_off_fuses_its_input_projection_as_shipped(env):
    """FLLIPER_ML5_MXFP8_GDP=0: the GDP mixers' fused input projection is the BF16 tensor as before MXFP8 (materialize_fused), the
    SDSA mixers stay MXFP8 (qat on)."""
    pytest.importorskip("flliper.kernels.ops.mamba.gdp_step")
    from flliper.kernels.ops.mamba.gdp_step import GDP_TAPS

    env.setenv(SWITCHES["gdp"], "0")
    params = _aligned_params()
    params["gdp"] = dict(params["gdp"], conv_kernel_size=GDP_TAPS)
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
    assert not isinstance(g.w_in, mx.MxCat) and g.w_in.dtype == torch.bfloat16
    assert getattr(g.wq, "mx", None) is None and getattr(g.wo, "mx", None) is None
    sdsa = next(b.mixer for b in model.blocks.values() if isinstance(b.mixer, M.SparseMQAMixer))
    assert getattr(sdsa.wq, "mx", None) is not None
    x = torch.randn(4, int(params["dim"])).to(torch.bfloat16)
    assert torch.equal(M.F.linear(x, g.w_in), torch.nn.functional.linear(x, g.w_in))
