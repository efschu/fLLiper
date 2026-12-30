# SPDX-License-Identifier: Apache-2.0
"""formhp-fp8-1026: the WP8 online FP8 quantiser of the Form B host's dense set + lm_head is WIRED into the load.

What is pinned (CPU only; the GEMM itself -- cutlass fp8_scaled_mm on sm_120 -- needs the GPU smoke named in the
report):
  * the construction seam (formhp_dense_quant.online_fp8_method) is the identity unless armed, and armed it gives
    exactly the policy's FP8 set + the head the FP8 method -- judged per MODULE with the same verdict the spec gives
    every constituent CHECKPOINT tensor (real headers of both NVFP4 exports when present);
  * the real model layers (Merged/QKV/Row/Replicated linear, ParallelLMHead) built while armed hold e4m3 weights +
    per-row fp32 scales after the loader ran, bit-identical to the spec quantiser and inside its closed error bound,
    and NO BF16 copy of the weight is ever created (the tag-pool trap of WP11d);
  * the hyper-connection mixers are built as quantisable ReplicatedLinear when armed (and as before otherwise);
  * dense_fp8_load_scope arms only the Form B host's target build (not a peer, not the draft runner, not bf16, not
    a card without native FP8) and disarms after; FORMHP-DENSE-FP8 names what the loader did;
  * the plan prices what the loader does: DENSE_QUANT_WIRED is True, the spec plan is back to 134 / 110 and the
    checkpoint-measured plan books the real FP8 set (3.313 GiB freed, not 3.425) -> 133 / 111;
  * FORMHP-LOAD-LEDGER carries dense_gib vs plan_dense_gib; the DFlash2 solo head resolver treats an e4m3 head as a
    quantised head, not as a dense matrix.
"""

from __future__ import annotations

import logging
import os
import re
import types
from collections import defaultdict

import pytest
import torch

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=40, suite="base-a-test-cpu")

from formhp_plan_vectors import follows

from flliper.srt import formhp_construct as fc
from flliper.srt import formhp_dense_quant as fdq
from flliper.srt.formhp_dense_quant import (
    dense_quant_policy,
    fp8_e4m3_elementwise_bound,
    module_quant_action,
    quantize_dense_e4m3_per_channel,
)
from flliper.srt.formhp_plan import FormHPConfigInvalid, FormHPPosts
from flliper.srt.layers.quantization.formhp_dense_fp8 import FormhpDenseFp8LinearMethod
from flliper.srt.layers.quantization.unquant import UnquantizedEmbeddingMethod, UnquantizedLinearMethod

NVIDIA = "/models/Qwen3.8-Flash-Next-NVFP4-nvidia"
DEALIGNAI = "/tmp/formb_dry/models/Qwen3.8-Flash-Next-ABLITERATED-NVFP4-dealignai"  # header-only copy (formb_dry)
CARDS = (32607, 20480, 20480)
HIDDEN = 2560


def _has(d):
    return os.path.exists(os.path.join(d, "model.safetensors.index.json"))


@pytest.fixture(autouse=True)
def _disarmed():
    fdq.disarm()
    yield
    fdq.disarm()


# --------------------------------------------------------------------------- the seam
class _Layer:
    def __init__(self, out, inp, dtype=torch.bfloat16):
        self.output_size, self.input_size, self.params_dtype = out, inp, dtype


class _Head:  # ParallelLMHead surface the seam reads
    org_vocab_size, embedding_dim = 248320, HIDDEN


def test_seam_is_identity_unless_armed():
    cur = UnquantizedLinearMethod()
    assert fdq.online_fp8_method(_Layer(16384, HIDDEN), "model.language_model.layers.0.linear_attn.in_proj_qkvz", cur) is cur


@pytest.mark.parametrize("prefix,shape,want", [
    ("model.language_model.layers.0.linear_attn.in_proj_qkvz", (16384, HIDDEN), True),
    ("model.language_model.layers.0.linear_attn.out_proj", (HIDDEN, 4096), True),
    ("model.language_model.layers.0.linear_attn.in_proj_ba", (96, HIDDEN), False),  # 0.47 MiB < 1 MiB: tiny table
    ("model.language_model.layers.11.qkv_proj", (8192 + 1024, HIDDEN), True),  # .self_attn dropped by the model
    ("model.layers.11.self_attn.qkv_proj", (8192 + 1024, HIDDEN), True),
    ("model.language_model.layers.11.o_proj", (HIDDEN, 4096), True),
    ("model.language_model.layers.11.indexer.index_qk_proj", (640, HIDDEN), True),
    ("model.language_model.layers.3.mlp.shared_expert.gate_up_proj", (1024, HIDDEN), True),
    ("model.language_model.layers.3.mlp.shared_expert.down_proj", (HIDDEN, 512), True),
    ("model.language_model.layers.3.mlp.gate", (512, HIDDEN), False),  # router: keep-rule
    ("model.language_model.layers.1.ple.key_proj", (1024, HIDDEN), False),  # not in the enumerated set
    ("model.language_model.layers.3.attn_hyper_connection.input_mix_weight_down", (320, 4 * HIDDEN), True),
    ("model.hyper_connection_mixer.input_mix_weight_up", (4 * HIDDEN, 320), True),
    ("mtp.layers.0.qkv_proj", (9216, HIDDEN), False),  # the drafter: never
    ("visual.blocks.0.attn.qkv_proj", (3456, 1152), False),
])
def test_seam_gives_the_policy_fp8_set_the_fp8_method(prefix, shape, want):
    # formhp-sharedhc-1030: the shared experts / HC mixers take FP8 only on the follow arm (default: BF16,
    # test_formhp_sharedhc_1030.py); this pins the FP8 wiring of the whole policy set
    a = fdq.arm(dense=True, head=True, shared_hc="follow")
    got = fdq.online_fp8_method(_Layer(*shape), prefix, UnquantizedLinearMethod())
    assert isinstance(got, FormhpDenseFp8LinearMethod) is want, (prefix, module_quant_action(prefix, shape, torch.bfloat16))
    assert (prefix in a.fp8_modules) is want


def test_seam_head_and_dense_switch_independently_and_respect_a_checkpoint_method():
    fdq.arm(dense=False, head=True)
    assert isinstance(fdq.online_fp8_method(_Head(), "lm_head", UnquantizedEmbeddingMethod()), FormhpDenseFp8LinearMethod)
    assert isinstance(fdq.online_fp8_method(_Layer(16384, HIDDEN), "model.layers.0.linear_attn.in_proj_qkvz",
                                            UnquantizedLinearMethod()), UnquantizedLinearMethod)
    a = fdq.arm(dense=True, head=False)
    assert isinstance(fdq.online_fp8_method(_Head(), "lm_head", UnquantizedEmbeddingMethod()), UnquantizedEmbeddingMethod)
    claimed = types.SimpleNamespace()  # e.g. a ModelOpt NVFP4 method the checkpoint asked for
    assert fdq.online_fp8_method(_Layer(16384, HIDDEN), "model.layers.0.linear_attn.in_proj_qkvz", claimed) is claimed
    assert a.decisions["skip:SimpleNamespace"] == 1


# Load-time renames of Qwen4ExpForConditionalGeneration.load_weights (stacked_params_mapping + ".self_attn" dropped).
_STACK = (("q_proj", "qkv_proj"), ("k_proj", "qkv_proj"), ("v_proj", "qkv_proj"), ("gate_proj", "gate_up_proj"),
          ("up_proj", "gate_up_proj"), ("in_proj_qkv", "in_proj_qkvz"), ("in_proj_z", "in_proj_qkvz"),
          ("in_proj_b", "in_proj_ba"), ("in_proj_a", "in_proj_ba"))


def _module_of(name):
    mod = name[: -len(".weight")]
    for a, b in _STACK:
        if mod.endswith("." + a):
            mod = mod[: -len(a)] + b
            break
    return mod.replace(".self_attn.", ".")


@pytest.mark.parametrize("ckpt", [NVIDIA, DEALIGNAI])
def test_module_verdict_equals_every_constituent_tensor_verdict_on_the_real_checkpoint(ckpt):
    if not _has(ckpt):
        pytest.skip(f"{ckpt} not on this box")
    import json

    from flliper.srt.formhp_loader_plan import _safetensors_header

    shards = sorted(set(json.load(open(os.path.join(ckpt, "model.safetensors.index.json")))["weight_map"].values()))
    modules = defaultdict(list)  # module prefix -> [(tensor name, shape, verdict)]
    for shard in shards:
        for name, meta in _safetensors_header(os.path.join(ckpt, shard)).items():
            if name == "__metadata__" or not name.endswith(".weight") or not fdq.host_dense_tensor(name):
                continue
            if len(meta["shape"]) != 2 or meta["dtype"] != "BF16" or "embed_tokens" in name:
                continue
            modules[_module_of(name)].append(
                (name, meta["shape"], dense_quant_policy(name, torch.Size(meta["shape"]), torch.bfloat16).action))
    n_fp8 = 0
    for mod, parts in modules.items():
        rows = sum(int(s[0]) for _n, s, _v in parts)
        cols = int(parts[0][1][1])
        verdict = module_quant_action(mod, (rows, cols), torch.bfloat16).action
        assert {v for _n, _s, v in parts} == {verdict}, (mod, verdict, parts)
        n_fp8 += verdict in ("fp8", "fp8_head")
    assert n_fp8 == 36 * 2 + 12 * 3 + 48 * 6 + 2 + 1  # GDN 2, attention 3, shared 2 + mixers 4 per layer, model mixer, head


# --------------------------------------------------------------------------- the real layers, loaded
def _check_loaded(layer, full_bf16):
    """weight e4m3 [in, out] view after process_weights_after_loading, scale [out, 1]; == the spec quantiser."""
    layer.quant_method.process_weights_after_loading(layer)
    w, sc = layer.weight, layer.weight_scale
    assert w.dtype == torch.float8_e4m3fn and sc.dtype == torch.float32
    codes, scales = quantize_dense_e4m3_per_channel(full_bf16)
    rows = full_bf16.shape[0]
    assert torch.equal(w.t()[:rows].view(torch.uint8), codes.view(torch.uint8))
    assert torch.equal(sc[:rows, 0], scales)
    w_hat = w.t()[:rows].to(torch.float32) * sc[:rows]
    assert bool(((w_hat - full_bf16.float()).abs() <= fp8_e4m3_elementwise_bound(full_bf16, scales)).all())


def _no_bf16_weight_storage(layer):
    return all(p.dtype != torch.bfloat16 for n, p in layer.named_parameters() if n == "weight")


def test_merged_gdn_in_proj_loads_through_the_spec_quantiser():
    from flliper.srt.layers.linear import MergedColumnParallelLinear

    fdq.arm(dense=True, head=True)
    sizes = [256, 256, 512, 512]  # q, k, v, z (7.5 MiB BF16: above the tiny-table floor)
    layer = MergedColumnParallelLinear(HIDDEN, sizes, bias=False, quant_config=None,
                                       prefix="model.language_model.layers.0.linear_attn.in_proj_qkvz", tp_rank=0,
                                       tp_size=1)
    assert isinstance(layer.quant_method, FormhpDenseFp8LinearMethod) and _no_bf16_weight_storage(layer)
    assert getattr(layer.weight.weight_loader, "formhp_dense_fp8", False)
    torch.manual_seed(0)
    full = (torch.randn(sum(sizes), HIDDEN) * torch.logspace(-3, 0, sum(sizes)).unsqueeze(1)).to(torch.bfloat16)
    # the checkpoint's split form: in_proj_qkv (shards 0,1,2) arrives per int shard after the packed wrapper, z = 3
    off = 0
    for sid, n in enumerate(sizes):
        layer.weight.weight_loader(layer.weight, full[off: off + n], sid)
        off += n
    _check_loaded(layer, full)


def test_gdn_packed_checkpoint_loader_wraps_the_quantising_loader():
    """The model's own packed loader (Qwen3_5GatedDeltaNet._bind_packed_weight_loaders: in_proj_qkv arrives as ONE
    tensor with shard ids (0, 1, 2), in_proj_z as 3) wraps the quantising loader of the weight AND the scale's own
    loader; the result is the same as quantising the merged matrix."""
    from flliper.srt.layers.linear import MergedColumnParallelLinear
    from flliper.srt.models.qwen3_5 import Qwen3_5GatedDeltaNet

    fdq.arm(dense=True, head=True)
    sizes = [256, 256, 512, 512]
    layer = MergedColumnParallelLinear(HIDDEN, sizes, bias=False, quant_config=None,
                                       prefix="model.language_model.layers.0.linear_attn.in_proj_qkvz", tp_rank=0,
                                       tp_size=1)
    for attr in ("weight", "weight_scale"):  # what _bind_packed_weight_loaders does
        p = getattr(layer, attr)
        Qwen3_5GatedDeltaNet._override_weight_loader(
            p, Qwen3_5GatedDeltaNet._make_packed_weight_loader(layer, p.weight_loader))
    full = (torch.randn(sum(sizes), HIDDEN) * 0.02).to(torch.bfloat16)
    layer.weight.weight_loader(layer.weight, full[:1024], (0, 1, 2))
    layer.weight.weight_loader(layer.weight, full[1024:], 3)
    _check_loaded(layer, full)


def test_qkv_row_replicated_and_router_keep():
    from flliper.srt.layers.linear import QKVParallelLinear, ReplicatedLinear, RowParallelLinear

    fdq.arm(dense=True, head=True, shared_hc="follow")  # formhp-sharedhc-1030: the HC mixer below is FP8 on the follow arm
    qkv = QKVParallelLinear(HIDDEN, 256, 8, 2, bias=False, quant_config=None,
                            prefix="model.language_model.layers.11.qkv_proj", tp_rank=0, tp_size=1)
    assert isinstance(qkv.quant_method, FormhpDenseFp8LinearMethod)
    full = (torch.randn(256 * 12, HIDDEN) * 0.02).to(torch.bfloat16)
    qkv.weight.weight_loader(qkv.weight, full[: 256 * 8], "q")
    qkv.weight.weight_loader(qkv.weight, full[256 * 8: 256 * 10], "k")
    qkv.weight.weight_loader(qkv.weight, full[256 * 10:], "v")
    _check_loaded(qkv, full)

    o = RowParallelLinear(4096, HIDDEN, bias=False, quant_config=None, reduce_results=False,
                          prefix="model.language_model.layers.11.o_proj", tp_rank=0, tp_size=1)
    assert isinstance(o.quant_method, FormhpDenseFp8LinearMethod)
    full = (torch.randn(HIDDEN, 4096) * 0.02).to(torch.bfloat16)
    o.weight.weight_loader(o.weight, full)
    _check_loaded(o, full)

    mix = ReplicatedLinear(4 * HIDDEN, 320, bias=False, quant_config=None,
                           prefix="model.language_model.layers.0.attn_hyper_connection.input_mix_weight_down")
    assert isinstance(mix.quant_method, FormhpDenseFp8LinearMethod)
    full = (torch.randn(320, 4 * HIDDEN) * 0.02).to(torch.bfloat16)
    mix.weight.weight_loader(mix.weight, full)
    _check_loaded(mix, full)

    router = ReplicatedLinear(HIDDEN, 512, bias=False, quant_config=None,
                              prefix="model.language_model.layers.3.mlp.gate")
    assert isinstance(router.quant_method, UnquantizedLinearMethod) and router.weight.dtype != torch.float8_e4m3fn


def test_unarmed_layers_are_the_default_path():
    from flliper.srt.layers.linear import MergedColumnParallelLinear

    layer = MergedColumnParallelLinear(HIDDEN, [256, 256, 512, 512], bias=False, quant_config=None,
                                       prefix="model.language_model.layers.0.linear_attn.in_proj_qkvz", tp_rank=0,
                                       tp_size=1)
    assert isinstance(layer.quant_method, UnquantizedLinearMethod) and layer.weight.dtype != torch.float8_e4m3fn
    assert not getattr(layer.weight, "weight_loader", None) or not getattr(layer.weight.weight_loader, "formhp_dense_fp8", False)


def test_lm_head_loads_fp8_with_vocab_padding_and_embed_stays_bf16():
    from flliper.srt.layers.vocab_parallel_embedding import ParallelLMHead, VocabParallelEmbedding

    fdq.arm(dense=True, head=True)
    vocab = 4000  # padded to 4032 rows
    head = ParallelLMHead(vocab, HIDDEN, quant_config=None, prefix="lm_head", enable_tp=False,
                          params_dtype=torch.bfloat16)
    assert isinstance(head.quant_method, FormhpDenseFp8LinearMethod)
    assert head.weight.dtype == torch.float8_e4m3fn and head.weight.shape[0] == head.num_embeddings_padded > vocab
    full = (torch.randn(vocab, HIDDEN) * 0.02).to(torch.bfloat16)
    head.weight.weight_loader(head.weight, full)
    _check_loaded(head, full)
    assert bool((head.weight_scale[vocab:] == 0).all())  # padding rows: zero scale -> zero logits
    emb = VocabParallelEmbedding(vocab, HIDDEN, quant_config=None, prefix="model.language_model.embed_tokens",
                                 enable_tp=False, params_dtype=torch.bfloat16)
    assert isinstance(emb.quant_method, UnquantizedEmbeddingMethod) and emb.weight.dtype == torch.bfloat16
    from flliper.srt.layers.logits_processor import should_apply_lm_head_quant_method

    assert should_apply_lm_head_quant_method(head, head.quant_method)


def test_hyper_connection_mixers_are_quantisable_only_when_armed():
    from flliper.srt.layers.hyperconnection import GatedResidual, HyperConnectionConfig
    from flliper.srt.layers.linear import ReplicatedLinear

    cfg = HyperConnectionConfig(hc_count=4, hidden_size=HIDDEN, params_dtype=torch.bfloat16, hc_lowrank=320,
                                rms_norm_eps=1e-6, hc_per_branch_norm=True)
    fdq.arm(dense=True, head=True, shared_hc="follow")  # formhp-sharedhc-1030: FP8 mixers = the follow arm
    hc = GatedResidual(cfg, use_mix=True, use_combine=False, quant_config=None,  # combine builds on cuda:N
                       prefix="model.language_model.layers.0.attn_hyper_connection")
    assert hc._mix_quantized
    for lin in (hc.input_mix_weight_down, hc.input_mix_weight_up):
        assert isinstance(lin, ReplicatedLinear) and isinstance(lin.quant_method, FormhpDenseFp8LinearMethod)
    fdq.arm(dense=False, head=True)
    if not torch.cuda.is_available():
        # the BF16 branch builds nn.Linear on torch.cuda.current_device(); the predicate is what is pinned here
        from flliper.srt.layers.hyperconnection import hc_mixer_formhp_fp8_on

        assert not hc_mixer_formhp_fp8_on()
        fdq.disarm()
        assert not hc_mixer_formhp_fp8_on()


# --------------------------------------------------------------------------- the scope
def _runner(draft=False, rank=0):
    return types.SimpleNamespace(is_draft_worker=draft, tp_rank=rank, gpu_id=0, model=torch.nn.Module())


@pytest.fixture
def _formhp_host(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    # formhp-densebf16-1030: BF16 is the default now; the scope tests are about the FP8 measurement arm -> named explicitly
    monkeypatch.setenv("FLLIPER_FORMHP_DENSE_QUANT", "fp8")
    monkeypatch.setenv("FLLIPER_FORMHP_HEAD_QUANT", "fp8")
    boot = fc.solve_boot_plan(fc.BootInputs(budgets_mib=CARDS, dense_precision="fp8", head_precision="fp8"))
    fc.set_process_boot(boot, "host")
    monkeypatch.setattr(fc, "_native_fp8_refusal", lambda mr: None)
    yield boot
    fc.set_process_boot(None)


def test_scope_arms_the_host_target_build_and_disarms_after(_formhp_host, caplog):
    seen = []
    with caplog.at_level(logging.INFO, logger=fc.logger.name):
        with fc.dense_fp8_load_scope(_runner()) as arm:
            seen.append(fdq.armed())
    assert arm is not None and seen == [arm] and arm.dense and arm.head
    assert fdq.armed() is None
    line = [r.getMessage() for r in caplog.records if "FORMHP-DENSE-FP8" in r.getMessage()]
    assert line and "modules=0" in line[0]
    # armed, but nothing took the method: named (an empty model is exactly that case)
    assert any(r.levelno == logging.WARNING and "FORMHP-DENSE-FP8" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize("case", ["draft", "peer", "bf16", "default", "no-fp8-card", "formhp-off"])
def test_scope_does_not_arm(case, _formhp_host, monkeypatch, caplog):
    runner = _runner(draft=(case == "draft"))
    if case == "peer":
        fc.set_process_boot(_formhp_host, "peer1")
    if case == "bf16":
        monkeypatch.setenv("FLLIPER_FORMHP_DENSE_QUANT", "bf16")
        monkeypatch.setenv("FLLIPER_FORMHP_HEAD_QUANT", "bf16")
    if case == "default":
        # formhp-densebf16-1030 (dense + head as in the checkpoint): the unset switches arm nothing
        monkeypatch.delenv("FLLIPER_FORMHP_DENSE_QUANT")
        monkeypatch.delenv("FLLIPER_FORMHP_HEAD_QUANT")
    if case == "no-fp8-card":
        monkeypatch.setattr(fc, "_native_fp8_refusal", lambda mr: "card cuda:0 sm_86 has no native FP8 GEMM")
    if case == "formhp-off":
        monkeypatch.delenv("FLLIPER_FORMHP")
    with caplog.at_level(logging.INFO, logger=fc.logger.name):
        with fc.dense_fp8_load_scope(runner) as arm:
            assert fdq.armed() is None
    assert arm is None
    warned = [r for r in caplog.records if r.levelno == logging.WARNING and "NOT armed" in r.getMessage()]
    assert bool(warned) == (case == "no-fp8-card")


def test_scope_disarms_on_a_failed_load(_formhp_host):
    with pytest.raises(RuntimeError):
        with fc.dense_fp8_load_scope(_runner()):
            raise RuntimeError("load died")
    assert fdq.armed() is None


def test_the_model_runner_wraps_load_model_in_the_scope():
    src = open(os.path.join(os.path.dirname(fc.__file__), "model_executor", "model_runner.py")).read()
    i = src.index("formhp_prepare_process(self)")
    block = src[i: src.index("self.load_model()", i) + len("self.load_model()")]
    # formhp-draftq-1030: the draft-quant scope shares the with statement (one load, both scopes)
    assert "dense_fp8_load_scope(self)" in block and "with _formhp_fp8_scope, _formhp_dq_scope:" in block
    assert "draft_quant_load_scope(self)" in block


# --------------------------------------------------------------------------- the plan
def test_the_plan_prices_fp8_again_spec_134_measured_133():
    assert fc.DENSE_QUANT_WIRED is True
    assert fc.effective_precisions("fp8", "fp8") == ("fp8", "fp8", "")
    fp8 = dict(dense_precision="fp8", head_precision="fp8")  # formhp-densebf16-1030: the FP8 arm is a switch, named
    boot = fc.solve_boot_plan(fc.BootInputs(budgets_mib=CARDS, **fp8))
    # formhp-vision-1026: the vision post moved from peer2 to the host (134/131 -> 127/137)
    # formhp-slots-1026: measured posts + the vision encode transient (1.93 GiB at the processor limit) on the host
    # regr-1031: the plan goldens of 26.10. (105/140/140/127, 104/140/140/128) follow the INTENDED planner books of 26.-30.10. -- c2e7fd792 BAR1
    # swap region on the peers, 6d7e1673d peerpost-1028 (+411 MiB measured peer gap), 0d34c92a1 hcpeak-1028 (PLE conv 3rd copy), pdconc lane /
    # exprec / prec12 posts (1029/1030); the FP8 plan reads 92/138/136/146 at 40f6e7d34 already; every vector sums to the 512 experts
    # .. and since 31.10. (93/138/136/145): two experts fewer on the 5090, three on each 3080, each step with its post in formhp_plan_vectors
    assert boot.capacity == {0: 91, 1: 135, 2: 133, 3: 153} and follows(boot)
    # no note says that what was asked for is not what is priced (the plan's other notes name what it booked; their number grows with it)
    assert not [n for n in boot.notes if "FP8 quantiser" in n]
    # regr-1031: ab18a4c58 (formhp-sharedhc-1030): the shared experts + HC mixers stay BF16,
    # the planner books the host delta -- 3.425 (= 6.85 / 2) then, 4.2323 now
    assert boot.plan.dense_post_gib == pytest.approx(4.2323, abs=1e-3)
    posts = FormHPPosts.section_2_3(mtp_gib=4.856)
    import dataclasses

    measured = dataclasses.replace(posts, dense_fp8_savings_gib=3.3125312)
    b2 = fc.solve_boot_plan(fc.BootInputs(budgets_mib=CARDS, posts=measured, **fp8))
    # regr-1031: ab18a4c58 keeps the shared experts + HC mixers BF16: the measured saving loses their 0.807 GiB (126/137/137/112 then)
    assert b2.capacity == {0: 120, 1: 137, 2: 137, 3: 118} and follows(b2)
    assert b2.plan.dense_post_gib == pytest.approx(6.85 - 3.3125312 + 0.807, abs=2e-3)
    assert "measured FP8 set" in b2.plan.report()
    with pytest.raises(FormHPConfigInvalid):
        fc.solve_boot_plan(fc.BootInputs(budgets_mib=CARDS, posts=dataclasses.replace(posts, dense_fp8_savings_gib=3.5), **fp8))
    bf = fc.solve_boot_plan(fc.BootInputs(budgets_mib=CARDS, dense_precision="bf16", head_precision="bf16"))
    # regr-1031: 73/140/140/159 on 26.10. (formhp-slots-1026); 5e93e5dac formhp-densebf16-1030 + the later books -> the BF16 plan of the c2 test
    # .. (67/138/136/171 on 31.10.) and the same three posts since
    assert bf.capacity == {0: 65, 1: 135, 2: 133, 3: 179} and follows(bf)


@pytest.mark.parametrize("ckpt", [NVIDIA, DEALIGNAI])
def test_the_checkpoint_census_is_what_the_loader_quantises(ckpt):
    if not _has(ckpt):
        pytest.skip(f"{ckpt} not on this box")
    c = fdq.dense_fp8_census_from_dir(ckpt)
    gib = 2.0**30
    assert c.tensors_fp8 == 506
    assert c.dense_bf16_bytes / gib == pytest.approx(6.640625, abs=1e-6)
    assert c.dense_savings_bytes / gib == pytest.approx(3.31253, abs=1e-4)  # half minus one fp32 scale per row
    assert c.dense_kept_bytes / gib == pytest.approx(0.20702, abs=1e-4)
    assert c.head_savings_bytes / gib == pytest.approx(0.59112, abs=1e-4)
    # formhp-densebf16-1030: the FP8 measurement arm, named (the default is BF16 now)
    boot = fc.solve_boot_plan(fc.BootInputs(budgets_mib=CARDS, model_dir=ckpt, dense_precision="fp8", head_precision="fp8"))
    # regr-1031: the plan goldens of 26.10. (105/140/140/127, 104/140/140/128) follow the INTENDED planner books of 26.-30.10. -- c2e7fd792 BAR1
    # swap region on the peers, 6d7e1673d peerpost-1028 (+411 MiB measured peer gap), 0d34c92a1 hcpeak-1028 (PLE conv 3rd copy), pdconc lane /
    # exprec / prec12 posts (1029/1030); the FP8 plan reads 92/138/136/146 at 40f6e7d34 already; every vector sums to the 512 experts
    # .. (92/138/136/146 on 31.10., vision + encode transient on the host) and since then the same three posts as above
    assert boot.capacity == {0: 90, 1: 135, 2: 133, 3: 154} and follows(boot), boot.posts_source
    assert "vision tower measured" in boot.posts_source and abs(boot.plan.posts.vision_gib - 0.8362) < 1e-3
    assert "measured dense FP8 set" in boot.plan.posts.source and "MTP measured" in boot.posts_source


# --------------------------------------------------------------------------- ledger + DFlash2 head resolver
def test_load_ledger_carries_dense_vs_plan(monkeypatch, caplog):
    boot = fc.solve_boot_plan(fc.BootInputs(budgets_mib=CARDS))
    model = torch.nn.Module()
    model.lin = torch.nn.Linear(4, 4)
    model.lin._formhp_dense_fp8 = True
    runner = types.SimpleNamespace(tp_rank=0, gpu_id=0, model=model)
    with caplog.at_level(logging.INFO, logger=fc.logger.name):
        out = fc.log_load_ledger(runner, boot, "host", torch.nn.Module())
    assert out["plan_dense_gib"] == pytest.approx(boot.plan.dense_post_gib + boot.plan.heads_host_gib)
    assert out["fp8_dense_modules"] == 1 and "dense_gib" in out
    # (the first line of that name is the dense set's detail since formhp-int4dense-1101; the ledger is the one with the role)
    msg = [r.getMessage() for r in caplog.records if "FORMHP-LOAD-LEDGER rank 0 role=host" in r.getMessage()][0]
    # formhp-vision-1026: the tower is its own pair of fields (not part of the dense set)
    assert re.search(r"dense_gib=\d+\.\d{3} plan_dense_gib=\d+\.\d{3} vision_gib=\d+\.\d{3} "
                     r"plan_vision_gib=\d+\.\d{3} fp8_dense_modules=1\.000", msg), msg


def test_dflash_solo_resolver_treats_an_e4m3_head_as_quantised():
    from flliper.srt.speculative.dflash_worker_v2 import _resolve_lm_head_compute

    fdq.arm(dense=True, head=True)
    from flliper.srt.layers.vocab_parallel_embedding import ParallelLMHead

    head = ParallelLMHead(4000, HIDDEN, quant_config=None, prefix="lm_head", enable_tp=False,
                          params_dtype=torch.bfloat16)
    head.weight.weight_loader(head.weight, (torch.randn(4000, HIDDEN) * 0.02).to(torch.bfloat16))
    head.quant_method.process_weights_after_loading(head)
    weight, qm = _resolve_lm_head_compute(head, "test")
    assert weight is None and qm is head.quant_method


# --------------------------------------------------------------------------- the small-T lanes (formhp_fp8_gemv)
class _X:
    """Shape surface FormhpDenseFp8LinearMethod.lane reads (a CUDA activation without a GPU)."""

    def __init__(self, rows, k=HIDDEN, cuda=True):
        self.shape, self.is_cuda = (rows, k), cuda

    def dim(self):
        return 2

    def numel(self):
        return self.shape[0] * self.shape[1]


@pytest.fixture
def _no_table(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_FP8_TUNE", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_FP8_SMALL_T", raising=False)
    from flliper.srt.layers.quantization import formhp_fp8_gemv as g

    g._load_table.cache_clear()
    yield g
    g._load_table.cache_clear()


@pytest.mark.parametrize("env,rows,want", [
    (None, 1, "w8a16"), (None, 4, "w8a16"), (None, 16, "w8a16"), (None, 17, "w8a8"), (None, 64, "w8a8"),
    ("0", 1, "w8a8"), ("4", 5, "w8a8"), ("4", 4, "w8a16"), ("200", 16, "w8a16"), ("200", 17, "w8a8"),
])
def test_lane_by_token_count(env, rows, want, monkeypatch, _no_table):
    # formhp-a16-1030: the > small-T W8A8 lane is the a8 arm (default a16: test_formhp_sharedhc_1030.py)
    monkeypatch.setenv("FLLIPER_FORMHP_DENSE_PREFILL_ACT", "a8")
    if env is not None:
        monkeypatch.setenv("FLLIPER_FORMHP_FP8_SMALL_T", env)
    m = FormhpDenseFp8LinearMethod()
    assert m.lane(_X(rows)) == want
    assert m.lane(_X(rows, cuda=False)) == "w8a8"  # no GEMV off the GPU


def test_small_t_auto_reads_the_tune_table(tmp_path, monkeypatch, _no_table):
    t = tmp_path / "tune.json"
    t.write_text('{"small_t": 4, "gemv": {}, "w8a8": {}}')
    monkeypatch.setenv("FLLIPER_FORMHP_FP8_TUNE", str(t))
    assert FormhpDenseFp8LinearMethod().small_t() == 4
    monkeypatch.setenv("FLLIPER_FORMHP_FP8_SMALL_T", "1")  # an explicit value beats the table
    assert FormhpDenseFp8LinearMethod().small_t() == 1


def test_apply_dispatch_and_decline_fall_back_to_w8a8(monkeypatch, _no_table):
    monkeypatch.setenv("FLLIPER_FORMHP_DENSE_PREFILL_ACT", "a8")  # formhp-a16-1030: the W8A8 fallback is the a8 arm
    m = FormhpDenseFp8LinearMethod()
    calls = []
    monkeypatch.setattr(m, "apply_w8a16", lambda layer, x, bias=None: calls.append("w8a16") or "Y16")
    monkeypatch.setattr(m, "apply_w8a8", lambda layer, x, bias=None: calls.append("w8a8") or "Y8")
    assert m.apply(None, _X(4)) == "Y16" and m.apply(None, _X(4096)) == "Y8"
    monkeypatch.setattr(m, "apply_w8a16", lambda layer, x, bias=None: calls.append("w8a16") or None)  # GEMV declined
    assert m.apply(None, _X(1)) == "Y8"
    assert calls == ["w8a16", "w8a8", "w8a16", "w8a8"]


def _loaded_linear(out=1024):
    from flliper.srt.layers.linear import ReplicatedLinear

    fdq.arm(dense=True, head=True)
    lin = ReplicatedLinear(HIDDEN, out, bias=False, quant_config=None,
                           prefix="model.language_model.layers.0.linear_attn.out_proj")
    fdq.disarm()
    lin.weight.weight_loader(lin.weight, (torch.randn(out, HIDDEN) * 0.02).to(torch.bfloat16))
    lin.quant_method.process_weights_after_loading(lin)
    return lin


def test_w8a16_reads_the_same_bytes(monkeypatch, _no_table):
    """apply_w8a16 hands the GEMV the [out, in] storage of the loaded weight and its own scale (no copy)."""
    g = _no_table
    lin = _loaded_linear()
    seen = {}

    def fake(x, w_nk, scale, out_dtype, cfg=None, native=None):
        seen.update(ptr=w_nk.data_ptr(), shape=tuple(w_nk.shape), contig=w_nk.is_contiguous(), scale=scale, cfg=cfg)
        return torch.zeros(x.shape[0], w_nk.shape[0])

    monkeypatch.setattr(g, "formhp_fp8_gemv", fake)
    y = lin.quant_method.apply_w8a16(lin, torch.zeros(3, HIDDEN), bias=torch.ones(1024))
    assert seen["ptr"] == lin.weight.data_ptr() and seen["shape"] == (1024, HIDDEN) and seen["contig"]
    assert seen["scale"] is lin.weight_scale and seen["cfg"] is None
    assert torch.equal(y, torch.ones(3, 1024))


def test_w8a8_backend_routing(monkeypatch, tmp_path, _no_table):
    g = _no_table
    lin = _loaded_linear()
    used = []
    monkeypatch.setattr(g, "w8a8_gemm", lambda x, w, s, b, bias=None: used.append(b) or ("G", b))
    from flliper.srt.layers.quantization.w8a8_fp8 import W8A8Fp8LinearMethod

    monkeypatch.setattr(W8A8Fp8LinearMethod, "apply", lambda self, layer, x, bias=None: used.append("cutlass") or "C")
    m = lin.quant_method
    x = torch.zeros(64, HIDDEN)
    assert m.apply_w8a8(lin, x) == "C"  # no table: cutlass
    t = tmp_path / "tune.json"
    t.write_text(json_dumps({"w8a8": {"1024x2560": {"32": "torch", "64": "triton:32,64,256", "256": "cutlass"}}}))
    monkeypatch.setenv("FLLIPER_FORMHP_FP8_TUNE", str(t))
    g._load_table.cache_clear()
    assert m.apply_w8a8(lin, torch.zeros(20, HIDDEN)) == ("G", "torch")
    assert m.apply_w8a8(lin, x) == ("G", "triton:32,64,256")
    assert m.apply_w8a8(lin, torch.zeros(200, HIDDEN)) == "C"
    assert m.apply_w8a8(lin, torch.zeros(4096, HIDDEN)) == "C"  # beyond the largest bucket: the largest bucket
    monkeypatch.setattr(g, "w8a8_gemm", lambda *a, **k: used.append("refused") or None)
    assert m.apply_w8a8(lin, torch.zeros(20, HIDDEN)) == "C"  # a refusing backend falls back to cutlass
    assert used == ["cutlass", "torch", "triton:32,64,256", "cutlass", "cutlass", "refused", "cutlass"]


def test_w8a8_vllm_backend_declines_without_vllm_and_routes_with_it(monkeypatch, _no_table):
    """The optional ``vllm`` lane (M-bucketed sm_120 cutlass tiles): None (= refused, caller falls back to cutlass)
    when vllm's ops are not importable; otherwise cutlass_scaled_mm gets (q, [K, N] weight, per-token scale,
    per-channel scale [N, 1], out dtype, bias)."""
    import sys
    import types

    g = _no_table
    from flliper.srt.layers.quantization import fp8_kernel

    q = torch.zeros(3, 8)
    xs = torch.ones(3, 1)
    monkeypatch.setattr(fp8_kernel, "flliper_per_token_quant_fp8", lambda x2: (q, xs))
    w_kn = torch.zeros(8, 5)
    ws = torch.ones(5)
    x = torch.zeros(3, 8, dtype=torch.bfloat16)
    monkeypatch.setitem(sys.modules, "vllm", None)  # import vllm -> ImportError
    assert g.w8a8_gemm(x, w_kn, ws, "vllm") is None
    seen = {}

    def fake_mm(a, b, sa, sb, dt, bias):
        seen.update(a=a, b=b, sa=sa, sb=tuple(sb.shape), dt=dt, bias=bias)
        return torch.full((a.shape[0], b.shape[1]), 2.0)

    ops = types.ModuleType("vllm._custom_ops")
    ops.cutlass_scaled_mm = fake_mm
    pkg = types.ModuleType("vllm")
    pkg._custom_ops = ops
    monkeypatch.setitem(sys.modules, "vllm", pkg)
    monkeypatch.setitem(sys.modules, "vllm._custom_ops", ops)
    y = g.w8a8_gemm(x, w_kn, ws, "vllm")
    assert y.shape == (3, 5) and torch.equal(y, torch.full((3, 5), 2.0))
    assert seen["a"] is q and seen["b"] is w_kn and seen["sa"] is xs and seen["sb"] == (5, 1)
    assert seen["dt"] == torch.bfloat16 and seen["bias"] is None
    assert "vllm" in g.W8A8_BACKENDS


def json_dumps(o):
    import json

    return json.dumps(o)


def test_gemv_heuristic_and_table(tmp_path, monkeypatch, _no_table):
    g = _no_table
    # >= 2 CTAs per SM on 170 SMs: wide N keeps one pass, narrow N splits K
    assert g.default_gemv_config(1, 248320, 2560, 170) == (64, 256, 1, 4, 3)       # lm_head: 3880 CTAs
    assert g.default_gemv_config(1, 16384, 2560, 170) == (32, 256, 1, 4, 3)        # gdn in_proj: 512 CTAs
    assert g.default_gemv_config(1, 2560, 6144, 170) == (16, 256, 4, 4, 3)         # attn o: 160 -> 640 CTAs
    assert g.default_gemv_config(1, 320, 10240, 170) == (16, 256, 16, 4, 3)        # hc mix down: 20 -> 320
    assert g.default_gemv_config(1, 10240, 320, 170) == (16, 128, 1, 4, 3)         # hc mix up: K 320
    assert [g.gemv_bucket(r) for r in (1, 2, 4, 5, 16)] == [1, 4, 4, 16, 16]
    assert [g.w8a8_bucket(r) for r in (1, 16, 17, 64, 65, 256)] == [16, 16, 32, 64, 128, 256]
    t = tmp_path / "tune.json"
    t.write_text(json_dumps({"gemv": {"2560x6144": {"1": [32, 512, 8, 8, 3]}}}))
    monkeypatch.setenv("FLLIPER_FORMHP_FP8_TUNE", str(t))
    g._load_table.cache_clear()
    assert g.gemv_config(1, 2560, 6144) == (32, 512, 8, 8, 3)
    assert g.gemv_config(4, 2560, 6144, 170) == (16, 256, 4, 4, 3)  # bucket not in the table: heuristic
    t.write_text("not json")
    g._load_table.cache_clear()
    assert g.tune_table() == {}  # unreadable table: warned, heuristic


def test_gemv_declines_what_it_cannot_serve(_no_table):
    g = _no_table
    w = torch.zeros(256, HIDDEN, dtype=torch.float8_e4m3fn)
    s = torch.ones(256, 1)
    assert g.formhp_fp8_gemv(torch.zeros(17, HIDDEN), w, s, torch.bfloat16) is None       # > 16 rows
    assert g.formhp_fp8_gemv(torch.zeros(1, HIDDEN), w.t().contiguous().t(), s, torch.bfloat16) is None  # K strided
    assert g.formhp_fp8_gemv(torch.zeros(1, HIDDEN), w.to(torch.bfloat16), s, torch.bfloat16) is None  # not e4m3
    assert g.formhp_fp8_gemv(torch.zeros(1, HIDDEN), w, s[:100], torch.bfloat16) is None  # scale length


_INTERP = r"""
import json, sys, torch
from flliper.srt.layers.quantization.formhp_fp8_gemv import formhp_fp8_gemv
from flliper.srt.formhp_dense_quant import quantize_dense_e4m3_per_channel as q
torch.manual_seed(0)
out = []
for N, K in ((96, 640), (40, 320)):
    codes, s = q((torch.randn(N, K) * 0.05).bfloat16())
    ref_w = codes.float() * s[:, None]
    for M in (1, 3, 16):
        x = torch.randn(M, K).bfloat16()
        ref = x.float() @ ref_w.t()
        for native in (False, True):
            for cfg in ((16, 128, 1, 4, 3), (32, 256, 2, 4, 3), (16, 128, 4, 4, 3), (64, 64, 3, 4, 3)):
                y = formhp_fp8_gemv(x, codes, s.unsqueeze(1), torch.float32, cfg=cfg, native=native)
                out.append([N, K, M, native, list(cfg), list(y.shape), float((y - ref).abs().max() / ref.abs().max())])
print("RES " + json.dumps(out))
"""


def test_gemv_kernel_numerics_under_the_triton_interpreter():
    """The kernel itself, on CPU (TRITON_INTERPRET=1, fp32 dot operands -- the interpreter mis-handles bf16 ones):
    native and arithmetic e4m3 decode, split-K 1/2/3/4 (atomic workspace), N and K tails, M 1/3/16 -- all equal to
    the dequantised reference to fp32 rounding."""
    import json
    import subprocess
    import sys

    env = dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES="",
               PYTHONPATH=os.path.join(os.path.dirname(fc.__file__), "..", ".."))
    p = subprocess.run([sys.executable, "-c", _INTERP], env=env, capture_output=True, text=True, timeout=600)
    line = [l for l in p.stdout.splitlines() if l.startswith("RES ")]
    assert line, p.stdout[-2000:] + p.stderr[-3000:]
    res = json.loads(line[0][4:])
    assert len(res) == 2 * 3 * 2 * 4
    for N, K, M, native, cfg, shape, err in res:
        assert shape == [M, N] and err < 1e-5, (N, K, M, native, cfg, err)
