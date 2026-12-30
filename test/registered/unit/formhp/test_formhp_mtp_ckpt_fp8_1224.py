# SPDX-License-Identifier: Apache-2.0
"""qwen-mtp-1224: the MTP drafter in the checkpoint's own format (FLLIPER_FORMHP_MTP_FORMAT=ckpt), nvidia/Qwen3.8-Flash-Next-NVFP4: experts FP8 in 128 x 128 blocks
(``weight`` F8_E4M3 + ``weight_scale_inv``), "FP8_PB_WO" = weights only, everything else BF16.

The start command of the Qwen says --moe-runner-backend marlin, its host card is an sm_120 with native FP8, the drafter is no tier module: with exactly these three the experts' method had no kernel
(``use_marlin`` False, ``create_moe_runner`` without a branch), found at the desk on 24.12.2026 before the first start with this format.

The real drafter class through its own constructors at the checkpoint's sizes (three experts instead of 512), every tensor by the name, shape and dtype the checkpoint ships; no card: the Marlin repack
runs as the numpy reference of its layout (test_formhp_fp8t_1031)."""

from __future__ import annotations

import os
import pathlib
import sys
from unittest import mock

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import pytest  # noqa: E402
import torch  # noqa: E402

import test_formhp_mtp_prefill_1224 as P  # noqa: E402
from test_formhp_fp8t_1031 import _arena_scales_f32, _cpu_repack, _unpack_w  # noqa: E402
from test_formhp_mtp_prefill_1224 import world  # noqa: E402,F401 -- the one-process parallel state

from flliper.srt import formhp_mtp_basalt as mb  # noqa: E402

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=60, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass

H, FF, E, HC, VOCAB = 2560, 640, 3, 4, 96
QUANT = {"quant_method": "modelopt", "quant_algo": "MIXED_PRECISION", "producer": {"name": "modelopt", "version": "0.46.0.dev281+g73d778422"},
         "ignore": ["lm_head", "model.language_model.embed_tokens", "model.language_model.layers.0.linear_attn*"],
         "quantized_layers": {"model.language_model.layers.0.mlp.experts": {"quant_algo": "NVFP4", "group_size": 16},
                              "mtp.layers.0.mlp.experts": {"quant_algo": "FP8_PB_WO", "group_size": 128}}}
#: name -> (dtype, shape), read out of the checkpoint's headers on 24.12.2026 (the experts below)
BF16, F8 = torch.bfloat16, torch.float8_e4m3fn
SHIPPED = {
    "mtp.fc_embedding.weight": (BF16, (H, H)), "mtp.fc_hidden.weight": (BF16, (H, H)),
    "mtp.hyper_connection_mixer.hc_norm.weight": (BF16, (10240,)), "mtp.hyper_connection_mixer.input_mix_weight_down.weight": (BF16, (320, 10240)),
    "mtp.hyper_connection_mixer.input_mix_weight_up.weight": (BF16, (10240, 320)),
    "mtp.layers.0.attn_hyper_connection.block_inject_weight.weight": (BF16, (4, 10240)), "mtp.layers.0.attn_hyper_connection.hc_norm.weight": (BF16, (10240,)),
    "mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight": (BF16, (320, 10240)),
    "mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight": (BF16, (10240, 320)),
    "mtp.layers.0.mlp.gate.weight": (BF16, (E, H)), "mtp.layers.0.mlp.shared_expert.down_proj.weight": (BF16, (H, FF)),
    "mtp.layers.0.mlp.shared_expert.gate_proj.weight": (BF16, (FF, H)), "mtp.layers.0.mlp.shared_expert.up_proj.weight": (BF16, (FF, H)),
    "mtp.layers.0.mlp.shared_expert_gate.weight": (BF16, (1, H)),
    "mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight": (BF16, (4, 10240)), "mtp.layers.0.mlp_hyper_connection.hc_norm.weight": (BF16, (10240,)),
    "mtp.layers.0.mlp_hyper_connection.input_mix_weight_down.weight": (BF16, (320, 10240)),
    "mtp.layers.0.mlp_hyper_connection.input_mix_weight_up.weight": (BF16, (10240, 320)),
    "mtp.layers.0.self_attn.indexer.index_qk_proj.weight": (BF16, (640, H)), "mtp.layers.0.self_attn.indexer.k_layernorm.weight": (BF16, (128,)),
    "mtp.layers.0.self_attn.indexer.q_layernorm.weight": (BF16, (128,)), "mtp.layers.0.self_attn.k_norm.weight": (BF16, (256,)),
    "mtp.layers.0.self_attn.k_proj.weight": (BF16, (512, H)), "mtp.layers.0.self_attn.o_proj.weight": (BF16, (H, 6144)),
    "mtp.layers.0.self_attn.q_norm.weight": (BF16, (256,)), "mtp.layers.0.self_attn.q_proj.weight": (BF16, (12288, H)),
    "mtp.layers.0.self_attn.v_proj.weight": (BF16, (512, H)), "mtp.pre_fc_norm_embedding.weight": (BF16, (H,)), "mtp.pre_fc_norm_hidden.weight": (BF16, (10240,)),
}
for _e in range(E):
    for _p, _w, _s in (("gate_proj", (FF, H), (5, 20)), ("up_proj", (FF, H), (5, 20)), ("down_proj", (H, FF), (20, 5))):
        SHIPPED[f"mtp.layers.0.mlp.experts.{_e}.{_p}.weight"] = (F8, _w)
        SHIPPED[f"mtp.layers.0.mlp.experts.{_e}.{_p}.weight_scale_inv"] = (BF16, _s)


def _config():
    from flliper.srt.configs.qwen4_exp import Qwen4ExpTextConfig

    return Qwen4ExpTextConfig(
        hc_count=HC, hc_lowrank=320, hidden_size=H, num_attention_heads=24, num_key_value_heads=2, head_dim=256, vocab_size=VOCAB, num_hidden_layers=48,
        layer_types=(["linear_attention"] * 3 + ["full_attention"]) * 12, full_attention_interval=4, num_experts=E, num_experts_per_tok=2, moe_intermediate_size=FF,
        shared_expert_intermediate_size=FF, intermediate_size=FF, rms_norm_eps=1e-6, max_position_embeddings=262144, ple_layer_ids=[1],
        indexer_budget=2048, indexer_compress_ratio=4, indexer_head_dim=128, indexer_kv_heads=1, indexer_n_heads=4,
        rope_parameters={"rope_type": "default", "rope_theta": 10000000, "partial_rotary_factor": 0.25})


def _tensors():
    g = torch.Generator().manual_seed(24)
    out = {}
    for name, (dt, shape) in SHIPPED.items():
        if dt is F8:
            b = torch.randint(0, 256, shape, dtype=torch.uint8, generator=g)
            out[name] = torch.where((b & 0x7F) == 0x7F, b - 1, b).view(F8)                 # no NaN codes
        elif name.endswith("weight_scale_inv"):
            out[name] = (torch.rand(shape, generator=g) * 1e-3 + 1e-4).to(BF16)
        else:
            out[name] = (torch.randn(shape, generator=g) * 0.02).to(BF16)
    return out


def _build(monkeypatch, scope=True, cc=(12, 0)):
    """The drafter as the Qwen's start command builds it on the host: Form B, --moe-runner-backend marlin, a card of capability ``cc``."""
    from flliper.srt.layers.moe import MoeRunnerBackend
    from flliper.srt.layers.quantization import fp8
    from flliper.srt.model_loader.utils import set_default_torch_dtype
    from flliper.srt.layers.quantization import modelopt_quant as M
    from flliper.srt.models import qwen4_exp_mtp as Q
    from flliper.srt.runtime_context import get_flags

    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    monkeypatch.setattr(get_flags().moe, "runner_backend", MoeRunnerBackend.MARLIN)
    monkeypatch.setattr(fp8, "_is_cuda", True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: cc)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: "cpu")
    with mb.shipped_scope(scope), set_default_torch_dtype(BF16):                              # the loader's own two
        return Q.Qwen4ExpForCausalLMMTP(_config(), M.ModelOptMixedPrecisionConfig.from_config({**QUANT, "packed_modules_mapping": {}}), "")   # {} = model_loader's own


@pytest.fixture
def cpu_marlin(monkeypatch):
    from flliper.srt.layers.quantization import marlin_utils_fp8 as mf

    monkeypatch.setattr(mf, "gptq_marlin_repack", _cpu_repack, raising=False)
    monkeypatch.setattr(mf, "marlin_make_workspace", lambda device, max_blocks_per_sm=1: torch.zeros(4, dtype=torch.int32))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)


def test_the_shipped_experts_have_a_kernel_on_the_5090(world, monkeypatch):  # noqa: F811
    m = _build(monkeypatch)
    q = m.model.layers[0].mlp.experts.quant_method
    assert type(q).__name__ == "Fp8MoEMethod" and q.block_quant and list(q.weight_block_size) == [128, 128]
    assert q.use_marlin and q.runner.runner_backend.is_marlin()                              # W8A16, what "weights only" means


def test_without_the_drafters_scope_there_is_no_kernel_and_it_is_said(world, monkeypatch, caplog):  # noqa: F811
    m = _build(monkeypatch, scope=False)
    q = m.model.layers[0].mlp.experts.quant_method
    assert not q.use_marlin and not hasattr(q, "runner")                                      # how every start with this format would have ended: in its first draft
    assert any("NO kernel" in r.getMessage() for r in caplog.records)


def test_every_shipped_tensor_arrives_and_the_repack_keeps_the_checkpoints_values(world, monkeypatch, cpu_marlin):  # noqa: F811
    m = _build(monkeypatch)
    for _n, p in m.named_parameters():
        if p.dtype in (torch.bfloat16, torch.float32, torch.float16):
            p.data.fill_(float("nan"))
    t = _tensors()
    m.load_weights(iter(t.items()))
    left = [n for n, p in m.named_parameters() if p.dtype in (torch.bfloat16, torch.float32, torch.float16) and bool(torch.isnan(p.data).any())]
    assert all(n.startswith(("lm_head.", "model.embed_tokens.")) for n in left), left          # the two tables come from the target
    x = m.model.layers[0].mlp.experts
    name = "mtp.layers.0.mlp.experts.{}.{}.{}".format
    raw = lambda e, p: t[name(e, p, "weight")].view(torch.uint8)  # noqa: E731
    scale = lambda e, p: t[name(e, p, "weight_scale_inv")].float()  # noqa: E731
    assert torch.equal(x.w13_weight.data[1].view(torch.uint8), torch.cat([raw(1, "gate_proj"), raw(1, "up_proj")]))
    x.quant_method.process_weights_after_loading(x)
    for e in range(E):
        w13, w2 = _unpack_w(x.w13_weight.data[e], H, 2 * FF).to(torch.uint8), _unpack_w(x.w2_weight.data[e], FF, H).to(torch.uint8)          # [K, N] bytes
        assert torch.equal(w13.t(), torch.cat([raw(e, "gate_proj"), raw(e, "up_proj")])) and torch.equal(w2.t(), raw(e, "down_proj"))
        s13, s2 = _arena_scales_f32(x.w13_weight_scale.data[e], 2 * FF, H, 128), _arena_scales_f32(x.w2_weight_scale.data[e], H, FF, 128)    # [N, K / 128]
        assert torch.equal(s13, torch.cat([scale(e, "gate_proj"), scale(e, "up_proj")]).repeat_interleave(128, 0))
        assert torch.equal(s2, scale(e, "down_proj").repeat_interleave(128, 0))


@pytest.mark.parametrize("fmt", ["q2q8", "nvfp4"])
def test_a_checkpoint_with_bf16_experts_takes_the_armed_format(world, monkeypatch, fmt):  # noqa: F811
    """Experts in BF16 (another checkpoint than nvidia's): their method is an nn.Module, and torch refused the armed format's in its place -- the start died in the constructor."""
    from flliper.srt.layers.moe import MoeRunnerBackend
    from flliper.srt.models import qwen4_exp_mtp as Q
    from flliper.srt.runtime_context import get_flags

    monkeypatch.setattr(get_flags().moe, "runner_backend", MoeRunnerBackend.MARLIN)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: "cpu")
    plain = Q.Qwen4ExpForCausalLMMTP(_config(), None, "").model.layers[0].mlp.experts.quant_method
    assert isinstance(plain, torch.nn.Module)
    mb.arm(fmt, "own")
    try:
        q = Q.Qwen4ExpForCausalLMMTP(_config(), None, "").model.layers[0].mlp.experts.quant_method
    finally:
        mb.disarm()
    assert type(q).__name__ == {"q2q8": "FormhpMtpQ2_0MoEMethod", "nvfp4": "FormhpMtpNvFp4MarlinMoEMethod"}[fmt]


def test_the_plan_books_what_the_drafter_holds(world, monkeypatch):  # noqa: F811
    """The plan's post under ckpt is the checkpoint's bytes; the scales grow by the repack (one a row instead of one a block): 37.4 MiB for 512 experts, named in the measuring plan."""
    rows = [(n, s, torch.empty(0, dtype=d).element_size() * int(torch.Size(s).numel())) for n, (d, s) in SHIPPED.items()]
    p = mb.mtp_post_bytes_planned(rows, "ckpt")
    assert p["decision"] == "shipped" and p["total"] == sum(b for _n, _s, b in rows)
    assert mb.mtp_post_bytes_planned(rows, "bf16") == p                                       # the old name means the same


def test_the_formats_names():
    assert mb.parse_format("ckpt") == mb.parse_format("bf16") == mb.parse_format(" BF16 ") == "ckpt" and mb.FORMATS == ("q2q8", "nvfp4", "ckpt")
    with pytest.raises(ValueError):
        mb.parse_format("fp8")


def test_the_scope_stands_only_around_the_load_in_the_checkpoints_format(monkeypatch):
    from test_formhp_mtpfmt_1104 import _scope

    for fmt, want in (("ckpt", True), ("bf16", True), ("nvfp4", False)):
        with _scope(monkeypatch, fmt):
            assert mb.in_shipped_scope() is want, fmt
        assert mb.in_shipped_scope() is False
    with pytest.raises(RuntimeError):
        with _scope(monkeypatch, "ckpt"):
            raise RuntimeError("load failed")
    assert mb.in_shipped_scope() is False
