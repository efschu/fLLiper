# SPDX-License-Identifier: Apache-2.0
"""formhp-sharedhc-1030: shared experts + hyper-connection mixers stay BF16 whatever FLLIPER_FORMHP_DENSE_QUANT says
(+~0.8 GiB 5090).

Pinned on the CPU:
  * the switch: FLLIPER_FORMHP_SHARED_HC_QUANT bf16 (default) | follow, a typo refused by name; the family rule (shared
    expert gate/up/down, every input_mix_weight_* incl. the top-level mixer; NOT the shared-expert gate, router, GDN);
  * the load seam: under bf16 the shared experts and HC mixers keep the unquantized method for fp8 AND int8g32 dense sets
    while attention / GDN still take the online method; follow = the pre-1030 behaviour; the real layers (Merged gate_up,
    Row down, Replicated HC up K=320) load BF16 weights bit-exact (no quantiser on them);
  * the census and the plan: the census splits the shared/HC part off the FP8 saving; the solve keeps it on the host
    (dense post + keep), follow = the old post, int8g32 15/16, BF16 dense 0; peers untouched; the boot plan reads the switch
    and books the checkpoint's own census;
  * FORMHP-PRECISION shows shared=bf16 / hc=bf16 next to dense=fp8; FORMHP-SHARED-HC names the declined FP8 fused paths;
  * launcher / argparse / env / profile defaults bf16; the KLD measurement arm gets its own dump.
"""

from __future__ import annotations

import logging
import os
import types

import pytest
import torch

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

from flliper.srt import formhp_dense_quant as fdq
from flliper.srt.layers.quantization.formhp_dense_fp8 import FormhpDenseFp8LinearMethod
from flliper.srt.layers.quantization.formhp_dense_int8g32 import FormhpDenseInt8G32LinearMethod
from flliper.srt.layers.quantization.unquant import UnquantizedLinearMethod

NVIDIA = "/models/Qwen3.8-Flash-Next-NVFP4-nvidia"
HIDDEN = 2560
L = "model.language_model.layers.3"


@pytest.fixture(autouse=True)
def _disarmed(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_SHARED_HC_QUANT", raising=False)
    fdq.disarm()
    yield
    fdq.disarm()


class _Layer:
    def __init__(self, out, inp):
        self.output_size, self.input_size, self.params_dtype = out, inp, torch.bfloat16


SHARED_GU = f"{L}.mlp.shared_expert.gate_up_proj"
SHARED_DOWN = f"{L}.mlp.shared_expert.down_proj"
HC_UP = f"{L}.attn_hyper_connection.input_mix_weight_up"
HC_DOWN = f"{L}.mlp_hyper_connection.input_mix_weight_down"
HC_TOP = "model.language_model.hyper_connection_mixer.input_mix_weight_up"
GDN = "model.language_model.layers.0.linear_attn.in_proj_qkvz"
QKV = "model.language_model.layers.11.qkv_proj"
SHAPES = {SHARED_GU: (1024, HIDDEN), SHARED_DOWN: (HIDDEN, 512), HC_UP: (4 * HIDDEN, 320), HC_DOWN: (320, 4 * HIDDEN),
          HC_TOP: (4 * HIDDEN, 320), GDN: (16384, HIDDEN), QKV: (8192, HIDDEN)}


def _method(prefix):
    return fdq.online_fp8_method(_Layer(*SHAPES[prefix]), prefix, UnquantizedLinearMethod())


# --------------------------------------------------------------------------- the switch
def test_switch_default_values_and_refusal(monkeypatch):
    from flliper.srt.environ import envs

    assert envs.FLLIPER_FORMHP_SHARED_HC_QUANT.default == "bf16"
    assert fdq.SHARED_HC_DEFAULT == "bf16" and fdq.SHARED_HC_MODES == ("bf16", "follow")
    assert fdq.shared_hc_switch() == "bf16"
    monkeypatch.setenv("FLLIPER_FORMHP_SHARED_HC_QUANT", "follow")
    assert fdq.shared_hc_switch() == "follow"
    monkeypatch.setenv("FLLIPER_FORMHP_SHARED_HC_QUANT", "fp8")
    with pytest.raises(ValueError, match="FLLIPER_FORMHP_SHARED_HC_QUANT"):
        fdq.shared_hc_switch()
    assert fdq.shared_hc_switch("BF16") == "bf16"
    # effective precision table
    assert fdq.shared_hc_effective("fp8", "bf16") == "bf16"
    assert fdq.shared_hc_effective("int8g32", "bf16") == "bf16"
    assert fdq.shared_hc_effective("fp8", "follow") == "fp8"
    assert fdq.shared_hc_effective("int8g32", "follow") == "int8g32"
    assert fdq.shared_hc_effective("bf16", "follow") == "bf16"
    assert fdq.shared_hc_effective(None, "follow") == "bf16"


def test_family_rule():
    m = fdq.shared_hc_member
    for t in ("gate_proj", "up_proj", "down_proj"):
        assert m(f"{L}.mlp.shared_expert.{t}.weight") == "shared"
    for name in (HC_UP, HC_DOWN, HC_TOP):
        assert m(name + ".weight") == "hc"
    for name in (f"{L}.mlp.shared_expert_gate.weight", f"{L}.mlp.gate.weight", f"{L}.self_attn.q_proj.weight",
                 f"{L}.linear_attn.in_proj_qkv.weight", f"{L}.attn_hyper_connection.block_inject_weight.weight",
                 "lm_head.weight", f"{L}.mlp.experts.0.down_proj.weight"):
        assert m(name) is None, name
    # the merged shared gate_up module maps onto its first constituent, which is in the family
    assert m(fdq.module_tensor_name(SHARED_GU)) == "shared"


# --------------------------------------------------------------------------- the seam
@pytest.mark.parametrize("dense,online", [("fp8", FormhpDenseFp8LinearMethod), ("int8g32", FormhpDenseInt8G32LinearMethod)])
def test_seam_keeps_shared_and_hc_bf16_by_default(dense, online):
    a = fdq.arm(dense, "fp8")  # switch not given: FLLIPER_FORMHP_SHARED_HC_QUANT, default bf16
    assert a.shared_hc == "bf16"
    for p in (SHARED_GU, SHARED_DOWN, HC_UP, HC_DOWN, HC_TOP):
        assert isinstance(_method(p), UnquantizedLinearMethod), p
    for p in (GDN, QKV):
        assert isinstance(_method(p), online), p
    assert a.decisions["keep_shared_bf16"] == 2 and a.decisions["keep_hc_bf16"] == 3
    assert sorted(a.shared_hc_kept) == sorted([SHARED_GU, SHARED_DOWN, HC_UP, HC_DOWN, HC_TOP])
    assert sorted(a.fp8_modules) == sorted([GDN, QKV])


@pytest.mark.parametrize("dense,online", [("fp8", FormhpDenseFp8LinearMethod), ("int8g32", FormhpDenseInt8G32LinearMethod)])
def test_seam_follow_is_the_pre_1030_behaviour(dense, online, monkeypatch):
    a = fdq.arm(dense, "fp8", shared_hc="follow")
    for p in (SHARED_GU, SHARED_DOWN, HC_UP, HC_DOWN, HC_TOP, GDN, QKV):
        assert isinstance(_method(p), online), p
    assert not a.shared_hc_kept
    fdq.disarm()
    monkeypatch.setenv("FLLIPER_FORMHP_SHARED_HC_QUANT", "follow")
    assert fdq.arm(dense, False).shared_hc == "follow"
    assert isinstance(_method(HC_UP), online)


def test_seam_refuses_a_bad_switch_and_bf16_dense_keeps_everything():
    with pytest.raises(ValueError):
        fdq.arm("fp8", "fp8", shared_hc="int8g32")
    fdq.arm("bf16", "fp8", shared_hc="follow")
    for p in (SHARED_GU, HC_UP, GDN):
        assert isinstance(_method(p), UnquantizedLinearMethod), p


def test_real_layers_load_bf16_bit_exact_under_the_default():
    """Ladepfad: the shared expert's merged gate_up / Row down and the Replicated HC mixer (K = 320) built while the seam is
    armed fp8 keep the unquantized method, carry BF16 weights, take no quantiser on their loader and hold the checkpoint
    bytes exactly; the attention module next to them still loads FP8."""
    from flliper.srt.layers.linear import MergedColumnParallelLinear, QKVParallelLinear, ReplicatedLinear, RowParallelLinear

    fdq.arm("fp8", "fp8")
    torch.manual_seed(1)
    gu = MergedColumnParallelLinear(HIDDEN, [512, 512], bias=False, quant_config=None, prefix=SHARED_GU, tp_rank=0, tp_size=1,
                                    params_dtype=torch.bfloat16)
    down = RowParallelLinear(512, HIDDEN, bias=False, quant_config=None, reduce_results=False, prefix=SHARED_DOWN,
                             tp_rank=0, tp_size=1, params_dtype=torch.bfloat16)
    up = ReplicatedLinear(320, 4 * HIDDEN, bias=False, quant_config=None, prefix=HC_UP, params_dtype=torch.bfloat16)
    qkv = QKVParallelLinear(HIDDEN, 256, 8, 2, bias=False, quant_config=None, prefix=QKV, tp_rank=0, tp_size=1)
    for m in (gu, down, up):
        assert isinstance(m.quant_method, UnquantizedLinearMethod)
        assert m.weight.dtype == torch.bfloat16
        assert not getattr(m, "_formhp_dense_fp8", False) and not getattr(m, "_formhp_dense_int8g32", False)
        assert not hasattr(m, "weight_scale")
    assert isinstance(qkv.quant_method, FormhpDenseFp8LinearMethod)
    g = (torch.randn(512, HIDDEN) * 0.02).to(torch.bfloat16)
    u = (torch.randn(512, HIDDEN) * 0.02).to(torch.bfloat16)
    gu.weight.weight_loader(gu.weight, g, 0)
    gu.weight.weight_loader(gu.weight, u, 1)
    assert torch.equal(gu.weight.data, torch.cat([g, u]))
    w = (torch.randn(HIDDEN, 512) * 0.02).to(torch.bfloat16)
    down.weight.weight_loader(down.weight, w)
    assert torch.equal(down.weight.data, w)
    w = (torch.randn(4 * HIDDEN, 320) * 0.02).to(torch.bfloat16)
    up.weight.weight_loader(up.weight, w)
    up.quant_method.process_weights_after_loading(up)
    assert torch.equal(up.weight.data, w) and up.weight.dtype == torch.bfloat16
    x = (torch.randn(3, 320) * 0.1).to(torch.bfloat16)
    assert torch.equal(up.quant_method.apply(up, x), torch.nn.functional.linear(x, w))


def test_hc_mixers_still_replicated_linear_and_decline_named(caplog):
    from flliper.srt.layers import hyperconnection as hcm
    from flliper.srt.layers.linear import ReplicatedLinear

    fdq.arm("fp8", "fp8")
    assert hcm.hc_mixer_formhp_fp8_on()  # built as ReplicatedLinear: the blocked mix chain (hc_mix_transient) serves them
    down = ReplicatedLinear(4 * HIDDEN, 320, bias=False, quant_config=None, prefix=HC_DOWN,
                            params_dtype=torch.bfloat16)
    up = ReplicatedLinear(320, 4 * HIDDEN, bias=False, quant_config=None, prefix=HC_UP, params_dtype=torch.bfloat16)
    assert hcm._bf16_mixers(down, up)
    hcm._BF16_MIXER_NOTED.clear()
    with caplog.at_level(logging.INFO, logger=hcm.__name__):
        for _ in range(3):
            hcm.note_bf16_mixer_decline("mix")
            hcm.note_bf16_mixer_decline("read")
    lines = [r.getMessage() for r in caplog.records if "FORMHP-SHARED-HC" in r.getMessage()]
    assert len(lines) == 2  # once per path and process
    assert any("FORMHP-HC-MIX" in m and "unfused BF16" in m for m in lines)
    assert any("FORMHP-HC-READ" in m and "today's chain" in m for m in lines)
    fp8_up = types.SimpleNamespace(weight=torch.empty(4, 4, dtype=torch.float8_e4m3fn))
    assert not hcm._bf16_mixers(down, fp8_up)


def test_load_scope_line_names_the_kept_modules_and_declined_paths(caplog):
    from flliper.srt import formhp_construct as fc

    a = fdq.arm("fp8", "fp8")
    for p in (SHARED_GU, SHARED_DOWN, HC_UP, HC_DOWN, GDN):
        _method(p)
    with caplog.at_level(logging.INFO, logger=fc.__name__):
        line = fc._log_shared_hc(types.SimpleNamespace(tp_rank=0), a)
    assert line.startswith("FORMHP-SHARED-HC rank 0 role=host switch=bf16 shared=bf16 hc=bf16 (dense=fp8)")
    assert "kept BF16 4 module(s) (shared 2, hc 2)" in line
    assert "HC fused mix" in line and "HC fused read" in line and "GDN fused in/out unchanged" in line
    fdq.disarm()
    a = fdq.arm("int8g32", "fp8", shared_hc="follow")
    line = fc._log_shared_hc(types.SimpleNamespace(tp_rank=0), a)
    assert "switch=follow shared=int8g32 hc=int8g32" in line


def test_construct_switch_refuses_by_name(monkeypatch):
    from flliper.srt import formhp_construct as fc

    assert fc._shared_hc_switch() == "bf16"
    monkeypatch.setenv("FLLIPER_FORMHP_SHARED_HC_QUANT", "nope")
    with pytest.raises(fc.FormhpConstructError, match="FLLIPER_FORMHP_SHARED_HC_QUANT"):
        fc._shared_hc_switch()


# --------------------------------------------------------------------------- census + plan
def _census_rows():
    return [
        (f"{L}.self_attn.q_proj.weight", [8192, HIDDEN], "BF16"),
        (f"{L}.mlp.shared_expert.gate_proj.weight", [512, HIDDEN], "BF16"),
        (f"{L}.mlp.shared_expert.up_proj.weight", [512, HIDDEN], "BF16"),
        (f"{L}.mlp.shared_expert.down_proj.weight", [HIDDEN, 512], "BF16"),
        (HC_UP + ".weight", [4 * HIDDEN, 320], "BF16"),
        (HC_DOWN + ".weight", [320, 4 * HIDDEN], "BF16"),
        (f"{L}.mlp.shared_expert_gate.weight", [1, HIDDEN], "BF16"),
        (f"{L}.mlp.gate.weight", [512, HIDDEN], "BF16"),
    ]


def test_census_splits_the_shared_hc_part():
    c = fdq.dense_fp8_census(_census_rows())
    sh_hc = [r for r in _census_rows() if fdq.shared_hc_member(r[0])]
    bf16 = sum(r[1][0] * r[1][1] * 2 for r in sh_hc)
    fp8 = sum(r[1][0] * r[1][1] + r[1][0] * 4 for r in sh_hc)
    assert (c.tensors_shared_hc, c.shared_hc_bf16_bytes, c.shared_hc_fp8_bytes) == (5, bf16, fp8)
    assert c.tensors_fp8 == 6 and c.shared_hc_savings_bytes == bf16 - fp8
    assert c.dense_savings_bytes > c.shared_hc_savings_bytes > 0  # still part of the whole FP8 set


def _solve(**kw):
    from flliper.srt.formhp_plan import QWEN38_FLASH_NEXT_GEOMETRY, RIG_CARDS_FORM_B, FormHPPosts, solve_form_hp

    import dataclasses

    posts = dataclasses.replace(FormHPPosts.section_2_3(mtp_gib=2.51), **kw.pop("posts", {}))
    # formhp-densebf16-1030: the shared/HC switch only acts on an online (FP8 / int8g32) dense set; BF16 is the solve's default
    # now, so these plans name the FP8 arm unless a test names another precision
    kw.setdefault("dense_precision", "fp8")
    kw.setdefault("head_precision", "fp8")
    return solve_form_hp(RIG_CARDS_FORM_B(), posts, QWEN38_FLASH_NEXT_GEOMETRY, **kw)


def test_plan_books_the_shared_hc_keep_on_the_host_only():
    from flliper.srt.formhp_plan import INT8G32_OF_FP8_SAVING, SHARED_HC_PRECISIONS, FormHPConfigInvalid

    assert SHARED_HC_PRECISIONS == ("bf16", "follow")
    pp = {"dense_fp8_savings_gib": 3.0, "shared_hc_fp8_savings_gib": 0.8}
    old = _solve(posts=pp, shared_hc_precision="follow")
    new = _solve(posts=pp)  # default = bf16
    assert new.shared_hc_precision == "bf16" and old.shared_hc_precision == "follow"
    assert abs(old.dense_post_gib - (6.85 - 3.0)) < 1e-9 and old.shared_hc_keep_gib == 0.0
    assert abs(new.dense_post_gib - (6.85 - 2.2)) < 1e-9 and abs(new.shared_hc_keep_gib - 0.8) < 1e-12
    assert abs((new.fixed_gib[0] - old.fixed_gib[0]) - 0.8) < 1e-9
    assert new.fixed_gib[1:] == old.fixed_gib[1:] and new.slots[1:] == old.slots[1:]  # peers hold no shared expert / HC
    assert new.slots[0] < old.slots[0]
    assert new.card_terms[0]["dense"] == new.dense_post_gib
    assert "shared experts + HC mixers bf16 (BF16 keeps 0.800 GiB more on the host than fp8)" in new.report()
    # int8g32: the conservative 15/16 applies to both parts
    i_old = _solve(posts=pp, dense_precision="int8g32", shared_hc_precision="follow")
    i_new = _solve(posts=pp, dense_precision="int8g32")
    assert abs(i_old.dense_post_gib - (6.85 - 3.0 * INT8G32_OF_FP8_SAVING)) < 1e-9
    assert abs(i_new.dense_post_gib - (6.85 - 2.2 * INT8G32_OF_FP8_SAVING)) < 1e-9
    assert abs(i_new.shared_hc_keep_gib - 0.8 * INT8G32_OF_FP8_SAVING) < 1e-12
    # a BF16 dense set: nothing to keep, identical plans
    b_old, b_new = _solve(posts=pp, dense_precision="bf16", shared_hc_precision="follow"), _solve(posts=pp, dense_precision="bf16")
    assert b_old.dense_post_gib == b_new.dense_post_gib == 6.85 and b_new.shared_hc_keep_gib == 0.0
    # heads layout comparison re-solves under the same switch
    assert new.heads_layout_comparison() is not None
    with pytest.raises(FormHPConfigInvalid):
        _solve(posts=pp, shared_hc_precision="fp8")


def test_plan_spec_value_when_the_census_is_missing():
    from flliper.srt.formhp_plan import POST_FIELDS, SPEC_SHARED_HC_FP8_SAVINGS_GIB

    assert "shared_hc_fp8_savings_gib" in POST_FIELDS
    assert abs(SPEC_SHARED_HC_FP8_SAVINGS_GIB - 0.8073) < 1e-9
    p = _solve()
    assert abs(p.shared_hc_keep_gib - SPEC_SHARED_HC_FP8_SAVINGS_GIB) < 1e-12
    assert abs(p.dense_post_gib - (6.85 / 2 + SPEC_SHARED_HC_FP8_SAVINGS_GIB)) < 1e-9
    # never more than the saving itself
    p = _solve(posts={"dense_fp8_savings_gib": 0.5, "shared_hc_fp8_savings_gib": 0.8})
    assert abs(p.dense_post_gib - 6.85) < 1e-9 and abs(p.shared_hc_keep_gib - 0.5) < 1e-12


def test_boot_plan_reads_the_switch_and_defaults_bf16():
    from flliper.srt import formhp_construct as fc

    cards = (32607, 20480, 20480)
    assert fc.BootInputs(budgets_mib=cards).shared_hc_precision == "bf16"
    fp8 = dict(dense_precision="fp8", head_precision="fp8")  # formhp-densebf16-1030: the switch acts on the FP8 arm only
    new = fc.solve_boot_plan(fc.BootInputs(budgets_mib=cards, **fp8))
    old = fc.solve_boot_plan(fc.BootInputs(budgets_mib=cards, shared_hc_precision="follow", **fp8))
    assert new.plan.shared_hc_precision == "bf16" and new.plan.shared_hc_keep_gib > 0.7
    assert new.plan.dense_post_gib - old.plan.dense_post_gib == pytest.approx(new.plan.shared_hc_keep_gib)
    assert new.plan.slots[1:] == old.plan.slots[1:] and new.plan.slots[0] < old.plan.slots[0]
    # the default boot plan (BF16 dense + head): the switch has nothing to keep
    d = fc.solve_boot_plan(fc.BootInputs(budgets_mib=cards))
    assert (d.plan.dense_precision, d.plan.head_precision, d.plan.shared_hc_keep_gib) == ("bf16", "bf16", 0.0)


@pytest.mark.skipif(not os.path.exists(os.path.join(NVIDIA, "model.safetensors.index.json")), reason="checkpoint not present")
def test_boot_plan_books_the_checkpoint_census():
    from flliper.srt import formhp_construct as fc

    cards = (32607, 20480, 20480)
    fp8 = dict(dense_precision="fp8", head_precision="fp8")  # formhp-densebf16-1030: the FP8 arm, named
    new = fc.solve_boot_plan(fc.BootInputs(budgets_mib=cards, model_dir=NVIDIA, **fp8))
    old = fc.solve_boot_plan(fc.BootInputs(budgets_mib=cards, model_dir=NVIDIA, shared_hc_precision="follow", **fp8))
    got = new.plan.posts.shared_hc_fp8_savings_gib
    assert got == pytest.approx(0.8073, abs=5e-4)  # shared 0.2190 + HC 0.5883 GiB (NVIDIA NVFP4 headers)
    assert new.plan.posts.source_of("shared_hc_fp8_savings_gib")[0] == "geometry"
    assert new.plan.shared_hc_keep_gib == pytest.approx(got)
    assert new.plan.fixed_gib[0] - old.plan.fixed_gib[0] == pytest.approx(got)
    assert new.plan.slots[1:] == old.plan.slots[1:]
    assert old.plan.slots[0] - new.plan.slots[0] >= 6  # ~0.81 GiB / 0.1236 GiB per slot


# --------------------------------------------------------------------------- FORMHP-PRECISION
def test_precision_line_shows_shared_and_hc_bf16(monkeypatch):
    from flliper.srt import formhp_precision as P
    from flliper.srt.layers.linear import ReplicatedLinear

    fdq.arm("fp8", "fp8")
    root = torch.nn.Module()
    root.model = torch.nn.Module()
    lay = torch.nn.Module()
    lay.qkv_proj = ReplicatedLinear(HIDDEN, 640, bias=False, quant_config=None, prefix="model.layers.0.qkv_proj")
    lay.mlp = torch.nn.Module()
    lay.mlp.shared_expert = torch.nn.Module()
    lay.mlp.shared_expert.down_proj = ReplicatedLinear(640, HIDDEN, bias=False, quant_config=None,
                                                       prefix="model.layers.0.mlp.shared_expert.down_proj",
                                                       params_dtype=torch.bfloat16)
    lay.attn_hyper_connection = torch.nn.Module()
    lay.attn_hyper_connection.input_mix_weight_up = ReplicatedLinear(
        320, 4 * HIDDEN, bias=False, quant_config=None, prefix="model.layers.0.attn_hyper_connection.input_mix_weight_up",
        params_dtype=torch.bfloat16)
    root.model.layers = torch.nn.ModuleList([lay])
    fdq.disarm()
    m = lay.qkv_proj
    m.weight.weight_loader(m.weight, (torch.randn(640, HIDDEN) * 0.02).to(torch.bfloat16))
    m.quant_method.process_weights_after_loading(m)
    monkeypatch.setenv("FLLIPER_FORMHP_DRAFTER", "dflash2")
    line = P.precision_line(types.SimpleNamespace(model=root, tp_rank=0), None, "host")
    assert "shared=bf16[1]" in line and "hc=bf16[1]" in line
    assert "dense=fp8(w8a16 decode, w8a16 prefill)[1]" in line  # formhp-a16-1030: the FP8 method names its lanes


# --------------------------------------------------------------------------- launcher / argparse / profile / KLD
def test_launcher_option_env_and_validation():
    from flliper.srt.pdflip import formhp_launch as F

    assert F.SHARED_HC_QUANTS == ("bf16", "follow")
    d = F.options_from_namespace(types.SimpleNamespace())
    assert d.shared_hc_quant == "bf16" and F.formhp_env(d)["FLLIPER_FORMHP_SHARED_HC_QUANT"] == "bf16"
    o = F.options_from_namespace(types.SimpleNamespace(formhp_shared_hc_quant="follow"))
    assert F.formhp_env(o)["FLLIPER_FORMHP_SHARED_HC_QUANT"] == "follow"
    o.validate()
    with pytest.raises(F.FormHpRefused, match="--formhp-shared-hc-quant"):
        F.FormHpOptions(shared_hc_quant="fp8").validate()
    src = open(os.path.join(os.path.dirname(__file__), "../../../../python/flliper/srt/pdflip/launcher.py")).read()
    assert 'ap.add_argument("--formhp-shared-hc-quant", choices=("bf16", "follow"), default="bf16"' in src


def test_profile_default_bf16_and_passes_the_flag():
    src = open(os.path.join(os.path.dirname(__file__), "../../../../tools/profiles/profconv/nf-nvfp4-b.env")).read()
    assert 'NF_FORMB_SHARED_HC_QUANT="${NF_FORMB_SHARED_HC_QUANT:-bf16}"' in src
    assert 'case "$NF_FORMB_SHARED_HC_QUANT" in bf16|follow)' in src
    assert '--formhp-shared-hc-quant "$NF_FORMB_SHARED_HC_QUANT"' in src


def test_kld_measurement_arm_has_its_own_dump(tmp_path, monkeypatch):
    from flliper.srt import formhp_kld_report as K

    assert K.variant_tag("fp8", "fp8", "bf16") == "" and K.variant_tag("bf16", "bf16", "follow") == ""
    assert K.variant_tag("fp8", "fp8", "follow") == "shc_follow"
    assert K.dump_path("/d", "fp8", "fp8").endswith("kld-dense_fp8-head_fp8.npz")
    assert K.dump_path("/d", "fp8", "fp8", "shc_follow").endswith("kld-dense_fp8-head_fp8-shc_follow.npz")
    # formhp-densebf16-1030: fp8/fp8 is a measurement pair now (dumps in auto); the default pair bf16/bf16 does not
    assert not K.wanted("bf16", "bf16", True, "auto") and K.wanted("fp8", "fp8", True, "auto")
    assert K.wanted("fp8", "fp8", True, "auto", "shc_follow")
    assert not K.wanted("fp8", "fp8", True, "off", "shc_follow")
    monkeypatch.setenv("FLLIPER_FORMHP_DENSE_QUANT", "fp8")
    assert "shared_hc=bf16" in K.boot_context()
    monkeypatch.setenv("FLLIPER_FORMHP_SHARED_HC_QUANT", "follow")
    assert "shared_hc=fp8" in K.boot_context()
    assert "no dump of this pair" in K.kld_lines(str(tmp_path), "fp8", "fp8", "shc_follow")[0]
