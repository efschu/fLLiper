# SPDX-License-Identifier: Apache-2.0
"""formhp-int8g32-1030: dense + head as W8A16 INT8 with one bf16 scale per 32 weights (Q8_0 style) on GPTQ-Marlin, a
MEASUREMENT switch.

Pinned on the CPU (the GEMM itself -- Marlin uint8b128 group 32 on sm_120 / sm_86 -- needs the GPU window, report
INT8G32-PRECISION-1030.md):
  * the quantiser: closed bound |w_hat - w| <= s (1/2 + 2**-16) against the STORED bf16 scale, on synthetic and on a real
    checkpoint slice; ~5x below the FP8 per-channel error;
  * the Marlin layout: the chunked CPU pack equals vLLM's marlin_weights reference (copied below from
    python/flliper/test/test_marlin_utils.py, which needs sgl_kernel), unpack inverts it, the scale permutation inverts;
  * the real layers (QKV / merged GDN in_proj through the model's packed loader / Row / Replicated HC mixer with K = 320 /
    vocab-padded lm_head) built while armed with int8g32 load through the quantiser and repack IN THE SAME STORAGE
    (no new weight tensor), and the CPU apply equals F.linear on the Marlin-semantics weight;
  * the seam: int8g32 only by the switch; dense and head independent; the default arm (bool / fp8) unchanged;
  * the launcher / profile / plan: int8g32 accepted for dense and head, the head decoupled (any pair), defaults unchanged;
    the plan books int8g32 between fp8 and bf16;
  * FORMHP-PRECISION reads labels from the loaded modules; the KLD report math, the auto rule and the reference lines.
"""

from __future__ import annotations

import os
import types

import numpy as np
import pytest
import torch

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

from flliper.srt import formhp_dense_quant as fdq
from flliper.srt.layers.quantization import formhp_dense_int8g32 as q8
from flliper.srt.layers.quantization.formhp_dense_fp8 import FormhpDenseFp8LinearMethod
from flliper.srt.layers.quantization.formhp_dense_int8g32 import FormhpDenseInt8G32LinearMethod
from flliper.srt.layers.quantization.unquant import UnquantizedEmbeddingMethod, UnquantizedLinearMethod

NVIDIA = "/models/Qwen3.8-Flash-Next-NVFP4-nvidia"
HIDDEN = 2560


@pytest.fixture(autouse=True)
def _disarmed():
    fdq.disarm()
    yield
    fdq.disarm()


# --------------------------------------------------------------------------- the quantiser
def _check_bound(w):
    c, s = q8.quantize_int8_g32(w)
    assert c.dtype == torch.int8 and s.dtype == torch.bfloat16 and s.shape == (w.shape[0], w.shape[1] // 32)
    err = (q8.dequantize_int8_g32(c, s) - w.float()).abs()
    assert bool((err <= q8.elementwise_bound(s, w.shape[1])).all())
    return c, s


def test_quantiser_bound_and_against_fp8():
    from flliper.srt.formhp_dense_quant import dequantize_e4m3_per_channel, quantize_dense_e4m3_per_channel

    torch.manual_seed(0)
    w = (torch.randn(640, HIDDEN) * torch.logspace(-3, 0, 640).unsqueeze(1)).to(torch.bfloat16)
    c, s = _check_bound(w)
    rel_i8 = float((q8.dequantize_int8_g32(c, s) - w.float()).norm() / w.float().norm())
    c8, s8 = quantize_dense_e4m3_per_channel(w)
    rel_f8 = float((dequantize_e4m3_per_channel(c8, s8) - w.float()).norm() / w.float().norm())
    assert rel_i8 < 0.01 and rel_i8 * 4 < rel_f8, (rel_i8, rel_f8)
    # the kernel's bf16 product adds at most half a bf16 ulp per element
    wk = q8.dequantize_marlin_semantics(c, s).float()
    assert bool(((wk - q8.dequantize_int8_g32(c, s)).abs() <= q8.dequantize_int8_g32(c, s).abs() * 2.0**-8 + 1e-30).all())


def test_quantiser_zero_groups_chunking_and_refusals():
    w = torch.zeros(10000, 64, dtype=torch.bfloat16)  # > QUANT_CHUNK_ROWS: chunked
    w[5, 3] = 1.0
    c, s = _check_bound(w)
    assert int(c[5, 3]) == 127 and int(c.abs().sum()) == 127
    assert bool((q8.dequantize_int8_g32(c, s)[w.float() == 0] == 0).all())
    with pytest.raises(ValueError):
        q8.quantize_int8_g32(torch.zeros(4, 48, dtype=torch.bfloat16))  # 48 not a multiple of 32
    with pytest.raises(ValueError):
        q8.quantize_int8_g32(torch.zeros(4, 64, dtype=torch.int8))


def test_quantiser_bound_on_a_real_checkpoint_slice():
    if not os.path.exists(os.path.join(NVIDIA, "model.safetensors.index.json")):
        pytest.skip("checkpoint not on this box")
    import json

    from safetensors import safe_open

    wm = json.load(open(os.path.join(NVIDIA, "model.safetensors.index.json")))["weight_map"]
    name = "model.language_model.layers.0.linear_attn.out_proj.weight"
    with safe_open(os.path.join(NVIDIA, wm[name]), framework="pt") as f:
        w = f.get_slice(name)[:512]
    assert w.dtype == torch.bfloat16
    _check_bound(w)


def test_marlin_shape_rule():
    assert q8.marlin_shape_ok(10240, 320) is None  # the HC up mixer: K = 5 x 64 (kernel thread_k 64)
    assert q8.marlin_shape_ok(248320, HIDDEN) is None
    assert "min_thread_n" in q8.marlin_shape_ok(100, 256)
    assert "min_thread_k" in q8.marlin_shape_ok(128, 96)


# --------------------------------------------------------------------------- the Marlin layout
def _vllm_marlin_weights(q_w, size_k, size_n, perm):
    """vLLM marlin_utils_test.marlin_permute_weights + marlin_weights (num_bits 8), verbatim logic."""
    tile = 16
    q_w = q_w.reshape((size_k // tile, tile, size_n // tile, tile)).permute((0, 2, 1, 3)).reshape((size_k // tile, size_n * tile))
    q_w = q_w.reshape((-1, perm.numel()))[:, perm].reshape(q_w.shape)
    q = q_w.cpu().numpy().astype(np.uint32)
    qp = np.zeros((q.shape[0], q.shape[1] // 4), dtype=np.uint32)
    for i in range(4):
        qp |= q[:, i::4] << 8 * i
    return torch.from_numpy(qp.astype(np.int32))


def _vllm_weight_perm_8bit():
    perm_list = []
    for i in range(32):
        perm1 = []
        col = i // 4
        for block in [0, 1]:
            for row in [2 * (i % 4), 2 * (i % 4) + 1, 2 * (i % 4 + 4), 2 * (i % 4 + 4) + 1]:
                perm1.append(16 * row + col + 8 * block)
        for j in range(4):
            perm_list.extend([p + 256 * j for p in perm1])
    perm = np.array(perm_list)
    perm = perm.reshape((-1, 4))[:, np.array([0, 2, 1, 3])].ravel()
    return torch.from_numpy(perm)


@pytest.mark.parametrize("n,k,chunk", [(640, HIDDEN, 4096), (10240, 320, 4096), (320, 10240, 64), (192, 128, 128)])
def test_pack_equals_vllm_reference_and_unpacks(n, k, chunk):
    assert torch.equal(q8.marlin_weight_perm(8), _vllm_weight_perm_8bit())
    g = torch.Generator().manual_seed(n + k)
    codes = torch.randint(-128, 128, (n, k), dtype=torch.int8, generator=g)
    got = q8.marlin_pack_int8(codes, chunk_n=chunk)
    assert got.shape == (k // 16, n * 4) and got.dtype == torch.int32
    assert torch.equal(got, _vllm_marlin_weights((codes.to(torch.int32) + 128).t().contiguous(), k, n, _vllm_weight_perm_8bit()))
    assert torch.equal(q8.marlin_unpack_int8(got, n, k), codes)
    s = torch.rand(n, k // 32, generator=g).to(torch.bfloat16)
    from flliper.srt.layers.quantization.marlin_utils import marlin_permute_scales

    assert torch.equal(q8.marlin_scales(s, k), marlin_permute_scales(s.t().contiguous(), k, n, 32))
    assert torch.equal(q8.marlin_unscales(q8.marlin_scales(s, k), n, k), s)


# --------------------------------------------------------------------------- the real layers
def _check_layer(layer, full):
    assert isinstance(layer.quant_method, FormhpDenseInt8G32LinearMethod) and layer.weight.dtype == torch.int8
    ptr_w, ptr_s = layer.weight.data_ptr(), layer.weight_scale.data_ptr()
    layer.quant_method.process_weights_after_loading(layer)
    n, k = layer._formhp_int8g32_n_k
    assert layer.weight.dtype == torch.int32 and layer.weight.shape == (k // 16, n * 4)
    assert layer.weight.data_ptr() == ptr_w and layer.weight_scale.data_ptr() == ptr_s  # repacked IN PLACE
    rows = full.shape[0]
    codes, scales = q8.quantize_int8_g32(full)
    assert torch.equal(q8.marlin_unpack_int8(layer.weight.data, n, k)[:rows], codes)
    assert torch.equal(q8.marlin_unscales(layer.weight_scale.data, n, k)[:rows], scales)
    x = torch.randn(3, k, dtype=torch.bfloat16)
    y = layer.quant_method.apply(layer, x)
    ref = torch.nn.functional.linear(x, q8.dequantize_marlin_semantics(codes, scales))
    assert torch.equal(y[:, :rows], ref)
    layer.quant_method.process_weights_after_loading(layer)  # idempotent
    assert layer.weight.data_ptr() == ptr_w


def test_qkv_row_hc_mixer_and_router_keep():
    from flliper.srt.layers.linear import QKVParallelLinear, ReplicatedLinear, RowParallelLinear

    # formhp-sharedhc-1030: the HC mixer below is int8g32 only on the follow arm (the default keeps it BF16)
    fdq.arm("int8g32", "fp8", shared_hc="follow")
    qkv = QKVParallelLinear(HIDDEN, 256, 8, 2, bias=False, quant_config=None,
                            prefix="model.language_model.layers.11.qkv_proj", tp_rank=0, tp_size=1)
    full = (torch.randn(256 * 12, HIDDEN) * 0.02).to(torch.bfloat16)
    qkv.weight.weight_loader(qkv.weight, full[: 256 * 8], "q")
    qkv.weight.weight_loader(qkv.weight, full[256 * 8: 256 * 10], "k")
    qkv.weight.weight_loader(qkv.weight, full[256 * 10:], "v")
    _check_layer(qkv, full)

    o = RowParallelLinear(4096, HIDDEN, bias=False, quant_config=None, reduce_results=False,
                          prefix="model.language_model.layers.11.o_proj", tp_rank=0, tp_size=1)
    full = (torch.randn(HIDDEN, 4096) * 0.02).to(torch.bfloat16)
    o.weight.weight_loader(o.weight, full)
    _check_layer(o, full)

    up = ReplicatedLinear(320, 4 * HIDDEN, bias=False, quant_config=None,
                          prefix="model.language_model.layers.0.attn_hyper_connection.input_mix_weight_up")
    full = (torch.randn(4 * HIDDEN, 320) * 0.02).to(torch.bfloat16)
    up.weight.weight_loader(up.weight, full)
    _check_layer(up, full)
    assert not getattr(up, "_formhp_dense_fp8", False)  # the FP8-only fused HC kernels decline for it

    router = ReplicatedLinear(HIDDEN, 512, bias=False, quant_config=None, prefix="model.language_model.layers.3.mlp.gate")
    assert isinstance(router.quant_method, UnquantizedLinearMethod)


def test_merged_gdn_in_proj_through_the_packed_checkpoint_loader():
    from flliper.srt.layers.linear import MergedColumnParallelLinear
    from flliper.srt.models.qwen3_5 import Qwen3_5GatedDeltaNet

    fdq.arm("int8g32", False)
    sizes = [256, 256, 512, 512]
    layer = MergedColumnParallelLinear(HIDDEN, sizes, bias=False, quant_config=None,
                                       prefix="model.language_model.layers.0.linear_attn.in_proj_qkvz", tp_rank=0, tp_size=1)
    assert getattr(layer.weight.weight_loader, "formhp_dense_int8g32", False)
    for attr in ("weight", "weight_scale"):
        p = getattr(layer, attr)
        Qwen3_5GatedDeltaNet._override_weight_loader(p, Qwen3_5GatedDeltaNet._make_packed_weight_loader(layer, p.weight_loader))
    full = (torch.randn(sum(sizes), HIDDEN) * torch.logspace(-3, 0, sum(sizes)).unsqueeze(1)).to(torch.bfloat16)
    layer.weight.weight_loader(layer.weight, full[:1024], (0, 1, 2))
    layer.weight.weight_loader(layer.weight, full[1024:], 3)
    _check_layer(layer, full)


def test_lm_head_int8g32_with_vocab_padding_embed_stays_bf16():
    from flliper.srt.layers.logits_processor import should_apply_lm_head_quant_method
    from flliper.srt.layers.vocab_parallel_embedding import ParallelLMHead, VocabParallelEmbedding

    fdq.arm(False, "int8g32")
    vocab = 4000  # padded to 4032 rows (a multiple of 64: Marlin N)
    head = ParallelLMHead(vocab, HIDDEN, quant_config=None, prefix="lm_head", enable_tp=False, params_dtype=torch.bfloat16)
    assert isinstance(head.quant_method, FormhpDenseInt8G32LinearMethod) and head.weight.shape[0] == head.num_embeddings_padded
    full = (torch.randn(vocab, HIDDEN) * 0.02).to(torch.bfloat16)
    head.weight.weight_loader(head.weight, full)
    _check_layer(head, full)
    n, k = head._formhp_int8g32_n_k
    assert bool((q8.marlin_unscales(head.weight_scale.data, n, k)[vocab:] == 0).all())  # padded rows: logit 0
    assert should_apply_lm_head_quant_method(head, head.quant_method)
    emb = VocabParallelEmbedding(vocab, HIDDEN, quant_config=None, prefix="model.language_model.embed_tokens",
                                 enable_tp=False, params_dtype=torch.bfloat16)
    assert isinstance(emb.quant_method, UnquantizedEmbeddingMethod) and emb.weight.dtype == torch.bfloat16


# --------------------------------------------------------------------------- the seam
class _Layer:
    def __init__(self, out, inp):
        self.output_size, self.input_size, self.params_dtype = out, inp, torch.bfloat16


class _Head:
    org_vocab_size, embedding_dim, num_embeddings_padded = 248320, HIDDEN, 248320


def test_seam_modes_independent_and_default_unchanged():
    gdn = "model.language_model.layers.0.linear_attn.in_proj_qkvz"
    a = fdq.arm(True, True)  # the original boolean contract = FP8
    assert (a.dense_mode, a.head_mode) == ("fp8", "fp8")
    assert isinstance(fdq.online_fp8_method(_Layer(16384, HIDDEN), gdn, UnquantizedLinearMethod()), FormhpDenseFp8LinearMethod)
    a = fdq.arm("int8g32", "bf16")
    assert a.dense and not a.head
    assert isinstance(fdq.online_fp8_method(_Layer(16384, HIDDEN), gdn, UnquantizedLinearMethod()), FormhpDenseInt8G32LinearMethod)
    assert isinstance(fdq.online_fp8_method(_Head(), "lm_head", UnquantizedEmbeddingMethod()), UnquantizedEmbeddingMethod)
    fdq.arm("bf16", "int8g32")
    assert isinstance(fdq.online_fp8_method(_Head(), "lm_head", UnquantizedEmbeddingMethod()), FormhpDenseInt8G32LinearMethod)
    assert isinstance(fdq.online_fp8_method(_Layer(16384, HIDDEN), gdn, UnquantizedLinearMethod()), UnquantizedLinearMethod)
    a = fdq.arm("fp8", "int8g32")
    assert isinstance(fdq.online_fp8_method(_Layer(16384, HIDDEN), gdn, UnquantizedLinearMethod()), FormhpDenseFp8LinearMethod)
    assert a.decisions["fp8"] == 1
    with pytest.raises(ValueError):
        fdq.arm("int4", False)


def test_hc_mixers_are_linear_when_armed_int8g32():
    from flliper.srt.layers.hyperconnection import hc_mixer_formhp_fp8_on

    fdq.arm("int8g32", False)
    assert hc_mixer_formhp_fp8_on()


# --------------------------------------------------------------------------- launcher / profile / env / plan
def test_launcher_accepts_int8g32_and_decouples_the_head():
    from flliper.srt.pdflip import formhp_launch as F

    assert "int8g32" in F.DENSE_QUANTS and "int8g32" in F.HEAD_QUANTS
    for d in F.DENSE_QUANTS:
        for h in F.HEAD_QUANTS:
            F.FormHpOptions(dense_quant=d, head_quant=h).validate()  # any pair (head decoupled)
    with pytest.raises(F.FormHpRefused):
        F.FormHpOptions(dense_quant="int4").validate()
    ns = types.SimpleNamespace(formhp_dense_quant="int8g32", formhp_head_quant=None)
    assert F.options_from_namespace(ns).head_quant == "int8g32"  # unnamed head follows dense
    ns = types.SimpleNamespace(formhp_dense_quant="int8g32", formhp_head_quant="bf16")
    o = F.options_from_namespace(ns)
    env = F.formhp_env(o)
    assert env["FLLIPER_FORMHP_DENSE_QUANT"] == "int8g32" and env["FLLIPER_FORMHP_HEAD_QUANT"] == "bf16"
    d = F.options_from_namespace(types.SimpleNamespace())
    # formhp-densebf16-1030: the default is the checkpoint's BF16; int8g32 never becomes it
    assert (d.dense_quant, d.head_quant) == ("bf16", "bf16")


def test_launcher_argparse_and_env_defaults_unchanged():
    from flliper.srt.environ import envs

    # formhp-densebf16-1030: the defaults moved to bf16 (checkpoint precision); int8g32 is still never a default
    assert envs.FLLIPER_FORMHP_DENSE_QUANT.default == "bf16" and envs.FLLIPER_FORMHP_HEAD_QUANT.default == "bf16"
    src = open(os.path.join(os.path.dirname(__file__), "../../../../python/flliper/srt/pdflip/launcher.py")).read()
    assert 'ap.add_argument("--formhp-dense-quant", choices=("fp8", "bf16", "int8g32"), default="bf16"' in src
    assert 'ap.add_argument("--formhp-head-quant", choices=("fp8", "bf16", "int8g32"), default=None' in src


def test_profile_accepts_int8g32_and_keeps_the_defaults():
    p = os.path.join(os.path.dirname(__file__), "../../../../tools/profiles/profconv/nf-nvfp4-b.env")
    src = open(p).read()
    assert 'NF_FORMB_DENSE_QUANT="${NF_FORMB_DENSE_QUANT:-bf16}"' in src  # formhp-densebf16-1030
    assert 'NF_FORMB_HEAD_QUANT="${NF_FORMB_HEAD_QUANT:-$NF_FORMB_DENSE_QUANT}"' in src
    assert 'case "$NF_FORMB_DENSE_QUANT" in fp8|bf16|int8g32)' in src
    assert 'case "$NF_FORMB_HEAD_QUANT" in fp8|bf16|int8g32)' in src


def test_plan_prices_int8g32_between_fp8_and_bf16():
    from flliper.srt import formhp_heads as H
    from flliper.srt.formhp_plan import INT8G32_EMBED_HEAD_KEEP, INT8G32_OF_FP8_SAVING, PRECISIONS

    assert "int8g32" in PRECISIONS and PRECISIONS[0] == "fp8"
    hb = {p: H.heads_bytes(head_precision=p).lm_head for p in ("bf16", "fp8", "int8g32")}
    assert hb["fp8"] < hb["int8g32"] < hb["bf16"]
    assert hb["int8g32"] == 248320 * HIDDEN + 248320 * (HIDDEN // 32) * 2
    assert abs(INT8G32_EMBED_HEAD_KEEP - (0.5 + 0.5 * 17 / 32)) < 1e-12 and INT8G32_OF_FP8_SAVING == 15 / 16
    from flliper.srt import formhp_construct as fc

    cards = (32607, 20480, 20480)
    posts = {}
    for d, h in (("fp8", "fp8"), ("int8g32", "int8g32"), ("bf16", "bf16"), ("int8g32", "bf16")):
        b = fc.solve_boot_plan(fc.BootInputs(budgets_mib=cards, dense_precision=d, head_precision=h))
        posts[(d, h)] = (b.plan.dense_post_gib, b.plan.heads_host_gib)
    assert posts[("fp8", "fp8")][0] < posts[("int8g32", "int8g32")][0] < posts[("bf16", "bf16")][0]
    assert posts[("fp8", "fp8")][1] < posts[("int8g32", "int8g32")][1] < posts[("bf16", "bf16")][1]
    assert posts[("int8g32", "bf16")] == (posts[("int8g32", "int8g32")][0], posts[("bf16", "bf16")][1])


# --------------------------------------------------------------------------- FORMHP-PRECISION
def test_precision_line_reads_the_loaded_modules(monkeypatch):
    from flliper.srt import formhp_precision as P
    from flliper.srt.layers.linear import ReplicatedLinear

    fdq.arm("int8g32", False, shared_hc="follow")  # formhp-sharedhc-1030: the shared expert follows dense on this arm
    root = torch.nn.Module()
    root.model = torch.nn.Module()
    lay = torch.nn.Module()
    lay.qkv_proj = ReplicatedLinear(HIDDEN, 640, bias=False, quant_config=None, prefix="model.layers.0.qkv_proj")
    lay.mlp = torch.nn.Module()
    lay.mlp.shared_expert = torch.nn.Module()
    lay.mlp.shared_expert.down_proj = ReplicatedLinear(640, HIDDEN, bias=False, quant_config=None,
                                                       prefix="model.layers.0.mlp.shared_expert.down_proj")
    lay.input_mix_weight_up = torch.nn.Linear(320, 256, bias=False, dtype=torch.bfloat16)
    root.model.layers = torch.nn.ModuleList([lay])
    root.model.embed_tokens = torch.nn.Embedding(64, 32, dtype=torch.bfloat16)
    fdq.disarm()
    for m in (lay.qkv_proj, lay.mlp.shared_expert.down_proj):
        m.weight.weight_loader(m.weight, (torch.randn(m.weight.shape[0], m.weight.shape[1]) * 0.02).to(torch.bfloat16))
        m.quant_method.process_weights_after_loading(m)
    root.lm_head = torch.nn.Linear(32, 64, bias=False).to(torch.float8_e4m3fn)
    draft = types.SimpleNamespace(draft_model=torch.nn.Sequential(torch.nn.Linear(8, 8, dtype=torch.bfloat16)))
    monkeypatch.setenv("FLLIPER_FORMHP_DRAFTER", "dflash2")
    line = P.precision_line(types.SimpleNamespace(model=root, tp_rank=0), draft, "host")
    assert line.startswith("FORMHP-PRECISION rank=0 role=host")
    assert "dense=int8g32[1]" in line and "shared=int8g32[1]" in line and "hc=bf16[1]" in line
    assert "embed=bf16[1]" in line and "head=fp8[1]" in line and "draft=dflash2:bf16[1]" in line
    assert " experts=" in line and "pending" in line
    assert P.part_of("model.language_model.layers.3.mlp.shared_expert_gate") is None
    assert P.part_of("model.language_model.layers.3.mlp.experts.w13") is None
    assert P.part_of("mtp.layers.0.qkv_proj") is None


def test_precision_line_is_off_without_formhp(monkeypatch):
    from flliper.srt import formhp_precision as P

    monkeypatch.delenv("FLLIPER_FORMHP", raising=False)
    assert P.log_precision_line(types.SimpleNamespace(model=None, tp_rank=0), None, "host") is None


# --------------------------------------------------------------------------- KLD report
def test_kld_auto_rule():
    from flliper.srt import formhp_kld_report as K

    # formhp-densebf16-1030: bf16/bf16 is the default pair -- the default boot sends no request of its own
    assert not K.wanted("bf16", "bf16", True, "auto")
    assert K.wanted("int8g32", "fp8", True, "auto") and K.wanted("fp8", "fp8", True, "auto")
    assert K.wanted("bf16", "bf16", True, "always")
    assert not K.wanted("int8g32", "int8g32", False, "always") and not K.wanted("int8g32", "bf16", True, "off")


def _meta(rng, n_pos, k, shift=0.0):
    itl, itop = [None], [None]
    for _ in range(1, n_pos):
        lp = np.log(np.sort(rng.dirichlet(np.ones(40)))[::-1][:k] + 1e-9)
        ids = list(range(k))
        itop.append([[float(v + shift * (j == 0)), int(i), None] for j, (v, i) in enumerate(zip(lp, ids))])
        itl.append([float(lp[0]), 7, None])
    return {"input_token_logprobs": itl, "input_top_logprobs": itop}


def test_kld_dump_compare_lines(tmp_path, monkeypatch):
    from flliper.srt import formhp_kld_report as K

    rng = np.random.default_rng(3)
    metas = {"same": _meta(rng, 9, 5)}
    rng = np.random.default_rng(3)
    metas["shift"] = _meta(rng, 9, 5, shift=-0.05)

    def fake_post(which):
        return lambda url, payload, api_key="", timeout=600.0: {"meta_info": metas[which]}

    monkeypatch.setattr(K, "_post", fake_post("same"))
    assert K.dump("http://x", K.dump_path(str(tmp_path), "bf16", "bf16"), 5, "", "ctxA") == 8 * len(K.TEXTS)
    assert "no dump of this pair" in K.kld_lines(str(tmp_path), "int8g32", "bf16")[0]
    monkeypatch.setattr(K, "_post", fake_post("shift"))
    K.dump("http://x", K.dump_path(str(tmp_path), "int8g32", "bf16"), 5, "", "ctxB")
    lines = K.kld_lines(str(tmp_path), "int8g32", "bf16")
    ref = [l for l in lines if "ref=bf16/bf16" in l][0]
    assert ref.startswith("FORMHP-KLD dense=int8g32 head=bf16 ref=bf16/bf16 n=48") and "ctx=DIFFERS" in ref
    assert float(ref.split("mean=")[1].split()[0]) > 0
    assert any("ref=fp8/fp8 missing" in l for l in lines)
    assert K.kld_row([1, 2], [-0.1, -2.0], [1, 2], [-0.1, -2.0]) == 0.0
    # the reference boot names itself
    monkeypatch.setattr(K, "_post", fake_post("same"))
    out = K.run("http://x", "bf16", "bf16", str(tmp_path), 5)
    assert any("is the REFERENCE" in l for l in out)
