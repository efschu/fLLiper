# SPDX-License-Identifier: Apache-2.0
"""desk/formhp-w6gemm-1031: the Humming route of the native N-bit dense linears (schemes/wna16_humming.py).

CPU tests (no GPU, no Humming import):

* Notaus / default: FLLIPER_WNA16_HUMMING default ON, 0 = no adoption, and Humming is never imported by a probe (its import spawns builds);
* what is eligible: the REAL int6 g64 shapes of the Minachist checkpoint after the model's merges (GDN qkvz 16384x2560, attention qkv
  13312x2560, shared gate_up 1280x2560, the o / out / down projections) need no padding (booked bytes stay the checkpoint's); the unmerged
  640x2560 / 512x2560 are refused by name, so are zero point, act-order, per-word packing, channel scales, an unknown card, a worker thread;
* the code space: bf16 / fp16 represent every 6-bit code exactly in Humming's magic-exponent dequant ((128 + c) - (128 + 32) for bf16,
  (1024 + c) - (1024 + 32) for fp16), the weight the kernel multiplies with differs from the checkpoint's (c - 32) * s_fp16 by at most the two
  16-bit roundings (the scale to the activation dtype, the product; 2^-8 each): measured on the real scales;
* the gate arithmetic (speed_verdict) with fabricated times, and the adoption path with stub kernels: an adopted layer's apply_weights
  takes the Humming state ("w6a16 takes the new kernel"), keeps its parameter NAMES and booked bytes, labels itself; a refused / failing /
  missing Humming leaves the checkpoint tensors and the native route untouched, named; the verdict is cached per signature; a CUDA error
  propagates; the scheme calls finalize_native first and Humming after;
* the real Humming code (read, not run): ``prepare_humming_weight`` does NOT set should_preprocess_for_int2fp for a symmetric 6-bit weight
  and a 16-bit activation (the repack is a pure bit permutation), asserted from the installed package source when it is present.
"""

from __future__ import annotations

import importlib.util
import json
import logging
import os
import struct
import sys
import threading
import types

import pytest
import torch

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=300, suite="base-a-test-cpu")

CKPT = os.environ.get(
    "FLLIPER_TEST_MINACHIST_CKPT",
    "/models/Qwen3.8-Flash-Next-INT4-Mixed-AutoRound-Minachist-abl-wxp",
)


@pytest.fixture
def H(monkeypatch):
    from flliper.srt.layers.quantization.compressed_tensors.schemes import wna16_humming as h

    monkeypatch.delenv("FLLIPER_WNA16_HUMMING", raising=False)
    monkeypatch.delenv("FLLIPER_WNA16_HUMMING_BITS", raising=False)
    monkeypatch.setattr(h, "_PROBE", None)
    monkeypatch.setattr(h, "_VERDICT", {})
    monkeypatch.setattr(h, "_SAID", set())
    monkeypatch.setattr(h, "_LAYERS", {"layers": 0, "bytes": 0})
    return h


def _native_layer(n=256, k=640, bits=6, group=64, seed=0):
    """A real native N-bit layer (CompressedTensorsWNA16 scheme, checkpoint tensors loaded, process_weights_after_loading run on the host:
    Humming is not eligible there -- no CUDA device -- so the layer is exactly the native one)."""
    from flliper.srt.layers.quantization import wna16_nbit_triton as nb
    from flliper.srt.layers.quantization.compressed_tensors.schemes.compressed_tensors_wNa16 import CompressedTensorsWNA16

    g = torch.Generator().manual_seed(seed)
    prev = os.environ.get("FLLIPER_WNA16_HUMMING")
    os.environ["FLLIPER_WNA16_HUMMING"] = "0"     # the layer under test is the NATIVE one; the tests call finalize themselves
    s = CompressedTensorsWNA16(strategy="group", num_bits=bits, group_size=group, symmetric=True)
    layer = torch.nn.Module()
    s.create_weights(layer, output_size=n, input_size=k, output_partition_sizes=[n], input_size_per_partition=k,
                     params_dtype=torch.bfloat16, weight_loader=None)
    codes = torch.randint(0, 1 << bits, (n, k), generator=g, dtype=torch.int32)
    packed = nb.pack_codes_ref(codes, bits, 0)
    scale = (torch.rand(n, k // group, generator=g) * 0.02 + 0.001).to(torch.float16)
    layer.weight_packed.load_column_parallel_weight(packed, tp_rank=0)
    layer.weight_scale.load_column_parallel_weight(scale, tp_rank=0)
    try:
        s.process_weights_after_loading(layer)
    finally:
        if prev is None:
            os.environ.pop("FLLIPER_WNA16_HUMMING", None)
        else:
            os.environ["FLLIPER_WNA16_HUMMING"] = prev
    layer.scheme = s
    return s, layer, packed, scale


# ------------------------------------------------------------------------------------------------------------------------------
# switch, probe
# ------------------------------------------------------------------------------------------------------------------------------


def test_default_on_notaus_registered(H, monkeypatch):
    from flliper.srt.environ import envs

    assert envs.FLLIPER_WNA16_HUMMING.get() is True and H.armed()
    assert envs.FLLIPER_WNA16_HUMMING_BITS.get() == "6" and H.bits_routed() == frozenset({6})
    assert envs.FLLIPER_WNA16_HUMMING_GATE.get() is True
    assert 0.5 < envs.FLLIPER_WNA16_HUMMING_MARGIN.get() <= 1.0 and envs.FLLIPER_WNA16_HUMMING_PREFILL_SLACK.get() >= 1.0
    monkeypatch.setenv("FLLIPER_WNA16_HUMMING", "0")
    assert not H.armed()
    s, layer, _p, _s = _native_layer()
    assert H.eligible(s, layer) == (False, "FLLIPER_WNA16_HUMMING=0")
    assert H.finalize(s, layer) is False and "_humming" not in layer.__dict__


def test_probe_never_imports_humming_and_names_what_is_missing(H, monkeypatch):
    sys.modules.pop("humming", None)
    real_find = importlib.util.find_spec

    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a, **k: None if name == "humming" else real_find(name, *a, **k))
    ok, why = H.probe()
    assert not ok and "not installed" in why
    assert "humming" not in sys.modules
    monkeypatch.setattr(H, "_PROBE", None)
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a, **k: None if name == "cuda.bindings" else (object() if name == "humming" else real_find(name, *a, **k)))
    ok, why = H.probe()
    assert not ok and "cuda-bindings" in why
    monkeypatch.setattr(H, "_PROBE", None)
    import importlib.metadata as md

    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a, **k: object())
    monkeypatch.setattr(md, "version", lambda name: "0.1.4")
    ok, why = H.probe()
    assert not ok and "0.1.4 < 0.1.10" in why
    monkeypatch.setattr(H, "_PROBE", None)
    monkeypatch.setattr(md, "version", lambda name: "0.1.19")
    assert H.probe() == (True, "humming-kernels 0.1.19")
    assert "humming" not in sys.modules


def test_version_parse(H):
    assert H._parse_version("0.1.10") > H._parse_version("0.1.9") and H._parse_version("0.1.19.dev3") == (0, 1, 19, 3)


# ------------------------------------------------------------------------------------------------------------------------------
# eligibility
# ------------------------------------------------------------------------------------------------------------------------------


def test_eligibility_named_reasons(H, monkeypatch):
    monkeypatch.setattr(H, "_cuda_sm", lambda t: 120)
    s, layer, _p, _s = _native_layer(256, 640)
    assert H.eligible(s, layer) == (True, "")
    # unmerged shared-expert / k / v projections: padding to 256 x 128 would change the booked bytes
    s2, l2, _p, _s = _native_layer(192, 640)
    ok, why = H.eligible(s2, l2)
    assert not ok and "needs padding to 256x128" in why
    s3, l3, _p, _s = _native_layer(256, 704)
    assert "needs padding" in H.eligible(s3, l3)[1]
    # other widths are not routed unless named
    s5, l5, _p, _s = _native_layer(256, 640, bits=5)
    assert "not in FLLIPER_WNA16_HUMMING_BITS" in H.eligible(s5, l5)[1]
    monkeypatch.setenv("FLLIPER_WNA16_HUMMING_BITS", "5,6")
    assert H.eligible(s5, l5) == (True, "")
    monkeypatch.delenv("FLLIPER_WNA16_HUMMING_BITS")
    # unknown card
    monkeypatch.setattr(H, "_cuda_sm", lambda t: 70)
    assert "no Humming heuristics for sm_70" in H.eligible(s, layer)[1]
    monkeypatch.setattr(H, "_cuda_sm", lambda t: None)
    assert H.eligible(s, layer) == (False, "no CUDA device")
    monkeypatch.setattr(H, "_cuda_sm", lambda t: 86)
    # zero point / act-order / per-word packing / channel scales
    layer.weight_zero_point = torch.zeros(1, 1, dtype=torch.int32)
    assert H.eligible(s, layer)[1] == "zero point present"
    del layer.weight_zero_point
    layer.weight_g_idx = torch.zeros(640, dtype=torch.int32)
    assert "act-order" in H.eligible(s, layer)[1]
    del layer.weight_g_idx
    layer._nbit_layout = 1
    assert "per-word" in H.eligible(s, layer)[1]
    layer._nbit_layout = 0
    layer._nbit_group = -1
    assert "channel" in H.eligible(s, layer)[1]
    layer._nbit_group = 64
    s.symmetric = False
    assert "zero-point layers" in H.eligible(s, layer)[1]
    s.symmetric = True
    # a worker thread (Humming's launcher asserts the main thread)
    box = []
    t = threading.Thread(target=lambda: box.append(H.eligible(s, layer)))
    t.start()
    t.join()
    assert box == [(False, "not the main thread (Humming's launcher asserts it)")]


def _header(path):
    with open(path, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        return json.loads(fh.read(n))


@pytest.mark.skipif(not os.path.isdir(CKPT), reason="Minachist checkpoint not on this host")
def test_real_int6_shapes_after_the_models_merges_need_no_padding(H, monkeypatch):
    """GDN in_proj_qkv + in_proj_z -> qkvz, attention q + k + v -> qkv, shared gate + up -> gate_up; out / o / down stay: every merged shape
    is a multiple of 256 x 128, so the Humming tensors hold exactly the booked bytes."""
    idx = json.load(open(os.path.join(CKPT, "model.safetensors.index.json")))["weight_map"]
    files = sorted(set(idx.values()))
    heads = {}
    for f in files:
        heads.update({k: v for k, v in _header(os.path.join(CKPT, f)).items() if k != "__metadata__"})
    shapes = {}
    for k, v in heads.items():
        if not k.endswith(".weight_packed") or "experts." in k.replace("shared_expert", "S"):
            continue
        m = k[: -len(".weight_packed")]
        g = heads[m + ".weight_scale"]["shape"][1]
        n, words = v["shape"]
        if words * 32 == g * 64 * 6:
            shapes[m] = (n, g * 64)
    assert len(shapes) == 300
    merged = {}
    for m, (n, k) in shapes.items():
        leaf = m.split(".layers.")[1].split(".", 1)
        layer_id, name = leaf[0], leaf[1]
        key = None
        if name in ("linear_attn.in_proj_qkv", "linear_attn.in_proj_z"):
            key = (layer_id, "linear_attn.in_proj_qkvz")
        elif name in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"):
            key = (layer_id, "self_attn.qkv_proj")
        elif name in ("mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj"):
            key = (layer_id, "mlp.shared_expert.gate_up_proj")
        else:
            key = (layer_id, name)
        n0, k0 = merged.get(key, (0, k))
        assert k0 == k
        merged[key] = (n0 + n, k)
    assert len(merged) == 36 * 2 + 12 * 2 + 48 * 2 == 192, len(merged)   # 96 dense + 96 shared-expert modules
    bad = {key: nk for key, nk in merged.items() if nk[0] % 256 or nk[1] % 128}
    assert not bad, bad
    assert {nk for nk in merged.values()} == {(16384, 2560), (2560, 6144), (13312, 2560), (1280, 2560), (2560, 640)}


# ------------------------------------------------------------------------------------------------------------------------------
# the code space and the value path
# ------------------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("dtype,base", [(torch.bfloat16, 128.0), (torch.float16, 1024.0)])
def test_every_6bit_code_is_exact_in_the_magic_exponent_dequant(dtype, base):
    """uint_to_f16: the code is OR'd into the mantissa of ``base`` (0x4300 = 128.0 bf16, 0x6400 = 1024.0 fp16) and (base + 2^(B-1)) is subtracted
    in 16-bit arithmetic: both operands and the result are exact integers in the 16-bit format for every code of 1..7 bits (bf16) / 1..10 (fp16)."""
    for bits in range(1, 8 if dtype == torch.bfloat16 else 11):
        c = torch.arange(1 << bits, dtype=torch.float32)
        hi = (c + base).to(dtype)
        assert torch.equal(hi.float(), c + base)  # the OR'd register IS base + c: exactly representable
        d = (hi - torch.tensor(base + (1 << (bits - 1)), dtype=dtype)).float()
        assert torch.equal(d, c - (1 << (bits - 1)))


@pytest.mark.skipif(not os.path.isdir(CKPT), reason="Minachist checkpoint not on this host")
def test_effective_weight_differs_from_the_checkpoint_by_two_bf16_roundings_at_most():  # u(bf16) = 2^-8: <= 2^-7 relative
    """w_eff = RN_bf16((c - 32) * RN_bf16(s_fp16)) against the exact (c - 32) * s_fp16, on the REAL scales and random codes of the real shapes:
    relative error <= 2 * 2^-8 (bf16 has 8 significant bits: unit roundoff 2^-8) for the scale rounding and the product rounding."""
    from safetensors import safe_open

    idx = json.load(open(os.path.join(CKPT, "model.safetensors.index.json")))["weight_map"]
    name = "model.language_model.layers.0.linear_attn.in_proj_qkv.weight_scale"
    with safe_open(os.path.join(CKPT, idx[name]), "pt") as h:
        s = h.get_tensor(name)
    assert s.dtype == torch.float16
    g = torch.Generator().manual_seed(7)
    c = torch.randint(0, 64, (s.shape[0], s.shape[1], 64), generator=g)
    q = (c - 32).to(torch.float64)
    exact = q * s.to(torch.float64).unsqueeze(-1)
    sb = s.to(torch.bfloat16)
    weff = (q.to(torch.bfloat16) * sb.unsqueeze(-1)).to(torch.float64)
    nz = exact != 0
    rel = ((weff - exact).abs()[nz] / exact.abs()[nz]).max().item()
    assert rel <= 2 * 2.0**-8 * 1.001 + 1e-12, rel
    assert rel > 2.0**-8   # and the bound is not slack: the route does cost up to ~2^-7 per weight (reported, graded by the load-time gate)
    assert (weff[~nz] == 0).all()


def test_humming_source_symmetric_6bit_16bit_activation_is_a_pure_bit_permutation():
    """read, not run: prepare_humming_weight leaves should_preprocess_for_int2fp False for bf16 / fp16 activations, a 6-bit weight and no zero
    point (so weight_repack_nk only permutes bits and the kernel subtracts the zero point exactly)."""
    spec = importlib.util.find_spec("humming")
    if spec is None or not spec.submodule_search_locations:
        pytest.skip("humming-kernels not installed on this host")
    src = open(os.path.join(list(spec.submodule_search_locations)[0], "utils", "weight.py")).read()
    body = src[src.index("def prepare_humming_weight("): src.index("def prepare_humming_weight_scale")]
    assert "elif a_dtype == dtypes.bfloat16 and not has_zero_point:\n            should_preprocess_for_int2fp = b_dtype.num_bits > 7" in body
    assert "if a_dtype.num_bits < 16:\n            should_preprocess_for_int2fp = True" in body


# ------------------------------------------------------------------------------------------------------------------------------
# the gate arithmetic
# ------------------------------------------------------------------------------------------------------------------------------


def _times(h, dec, pre):
    nat = {1: 10.0, 8: 20.0, 48: 40.0, 2048: 400.0}
    hum = {1: 10.0 * dec[0], 8: 20.0 * dec[1], 48: 40.0 * dec[2], 2048: 400.0 * pre}
    return nat, hum


def test_speed_verdict(H):
    ok, txt = H.speed_verdict(*_times(H, (0.6, 0.7, 0.8), 1.0), 0.97, 1.15)
    assert ok and "geomean" in txt
    ok, txt = H.speed_verdict(*_times(H, (1.0, 1.0, 1.0), 1.0), 0.97, 1.15)
    assert not ok and txt.startswith("decode not faster")
    ok, txt = H.speed_verdict(*_times(H, (0.4, 0.4, 1.3), 1.0), 0.97, 1.15)  # fast on average, one row count far slower
    assert not ok and txt.startswith("a decode row count is much slower")
    ok, txt = H.speed_verdict(*_times(H, (0.6, 0.7, 0.8), 1.2), 0.97, 1.15)
    assert not ok and txt.startswith("prefill slower")
    ok, _t = H.speed_verdict(*_times(H, (0.6, 0.7, 0.8), 1.15), 0.97, 1.15)
    assert ok


# ------------------------------------------------------------------------------------------------------------------------------
# the adoption path with stub kernels
# ------------------------------------------------------------------------------------------------------------------------------


def _stub_state_cls(H):
    class Stub(H.HummingState):
        calls = 0

        def run(self, x2):
            type(self).calls += 1
            return torch.full((x2.shape[0], self.n), 7.0, dtype=self.act_dtype)

    return Stub


def _arm(H, monkeypatch, correct=(True, "stub ok"), speed=(True, "stub fast"), build_raises=None):
    Stub = _stub_state_cls(H)
    log = {"build": 0, "correct": 0, "speed": 0}
    monkeypatch.setattr(H, "_cuda_sm", lambda t: 120)
    monkeypatch.setattr(H, "probe", lambda: (True, "humming-kernels 0.1.10"))

    def fake_build(scheme, layer, act_dtype, survivor):
        log["build"] += 1
        if build_raises is not None:
            raise build_raises
        n, k, bits, group = layer._nbit_n, layer._nbit_k, scheme.src_num_bits, layer._nbit_group
        holder = torch.nn.Module()
        holder.weight = torch.nn.Parameter(survivor(torch.zeros(k // 16, n * bits // 2, dtype=torch.int32)), requires_grad=False)
        holder.weight_scale = torch.nn.Parameter(survivor(torch.ones(k // group, n, dtype=act_dtype)), requires_grad=False)
        nbytes = holder.weight.numel() * 4 + holder.weight_scale.numel() * 2
        return Stub(holder, "{}", n, k, bits, group, act_dtype, nbytes)

    def fake_correct(*a, **kw):
        log["correct"] += 1
        return correct

    def fake_speed(*a, **kw):
        log["speed"] += 1
        return speed

    monkeypatch.setattr(H, "_build", fake_build)
    monkeypatch.setattr(H, "correctness", fake_correct)
    monkeypatch.setattr(H, "speed", fake_speed)
    return Stub, log


def test_adopted_layer_takes_humming_keeps_names_and_bytes(H, monkeypatch):
    Stub, log = _arm(H, monkeypatch)
    s, layer, packed, scale = _native_layer(256, 640)
    before = sum(p.numel() * p.element_size() for p in layer.parameters())
    assert H.finalize(s, layer) is True
    assert layer.__dict__["_humming"].__class__ is Stub
    assert log == {"build": 1, "correct": 1, "speed": 1}
    assert {n for n, _p in layer.named_parameters()} >= {"weight_packed", "weight_scale", "weight_shape"}
    assert layer.weight_packed.dtype == torch.int32 and layer.weight_packed.numel() == packed.numel()   # the same words, tile order
    assert layer.weight_packed is layer._humming.holder.weight and layer.weight_scale is layer._humming.holder.weight_scale
    held = sum(p.numel() * p.element_size() for p in layer.parameters())
    assert held == before   # scale dtype fp16 -> bf16 is the same two bytes; no padding: the booked bytes
    x = torch.randn(3, 5, 640, dtype=torch.bfloat16)
    y = s.apply_weights(layer, x, None)       # "w6a16 takes the new kernel"
    assert Stub.calls == 1 and y.shape == (3, 5, 256) and bool((y == 7).all())
    y = s.apply_weights(layer, x, torch.ones(256, dtype=torch.bfloat16))
    assert Stub.calls == 2 and bool((y == 8).all())
    assert s.precision_label(layer) == "w6a16-humming(dense,g64,bfloat16)"
    assert H.census() == {"layers": 1, "bytes": layer._humming.nbytes}
    assert "humming" in type(s)._kernel_backends_being_used


def test_refused_gate_leaves_the_native_tensors_untouched_and_is_cached(H, monkeypatch, caplog):
    Stub, log = _arm(H, monkeypatch, speed=(False, "decode not faster than the native kernels: stub"))
    s, layer, packed, scale = _native_layer(256, 640)
    wp0, ws0 = layer.weight_packed, layer.weight_scale
    with caplog.at_level(logging.WARNING):
        assert H.finalize(s, layer) is False
    assert "_humming" not in layer.__dict__ and layer.weight_packed is wp0 and layer.weight_scale is ws0
    assert torch.equal(layer.weight_packed.data, packed) and torch.equal(layer.weight_scale.data, scale)
    assert any("WNA16-HUMMING GATE refused" in r.getMessage() and "every layer of this signature runs native" in r.getMessage() for r in caplog.records)
    assert s.precision_label(layer) == "w6a16-native(dense,g64,float16)"
    s2, l2, _p, _s = _native_layer(256, 640, seed=1)
    assert H.finalize(s2, l2) is False
    assert log == {"build": 1, "correct": 1, "speed": 1}   # the second layer of the refused signature never builds
    assert H.census() == {"layers": 0, "bytes": 0}


def test_correctness_failure_skips_the_speed_gate(H, monkeypatch):
    Stub, log = _arm(H, monkeypatch, correct=(False, "M=33: 3.1 x tolerance"))
    s, layer, *_ = _native_layer(256, 640)
    assert H.finalize(s, layer) is False and log["speed"] == 0 and "_humming" not in layer.__dict__


def test_gate_off_adopts_on_correctness_alone(H, monkeypatch):
    monkeypatch.setenv("FLLIPER_WNA16_HUMMING_GATE", "0")
    Stub, log = _arm(H, monkeypatch)
    s, layer, *_ = _native_layer(256, 640)
    assert H.finalize(s, layer) is True and log["speed"] == 0


def test_verdict_is_per_signature_an_ok_one_builds_every_layer_without_testing_again(H, monkeypatch):
    Stub, log = _arm(H, monkeypatch)
    for i in range(3):
        s, layer, *_ = _native_layer(256, 640, seed=i)
        assert H.finalize(s, layer) is True
    assert log == {"build": 3, "correct": 1, "speed": 1}
    s, layer, *_ = _native_layer(256, 1280, seed=9)   # another signature: tested on its own
    assert H.finalize(s, layer) is True and log == {"build": 4, "correct": 2, "speed": 2}


def test_exception_of_the_jit_is_a_verdict_not_a_boot_abort_cuda_error_propagates(H, monkeypatch, caplog):
    Stub, log = _arm(H, monkeypatch, build_raises=RuntimeError("<class 'humming.kernel.humming.HummingKernel'> run failed"))
    s, layer, packed, _sc = _native_layer(256, 640)
    with caplog.at_level(logging.ERROR):
        assert H.finalize(s, layer) is False
    assert torch.equal(layer.weight_packed.data, packed) and "_humming" not in layer.__dict__
    assert any("WNA16-HUMMING GATE FAILED" in r.getMessage() and "run failed" in r.getMessage() for r in caplog.records)
    # API drift of the third-party package (AttributeError) is the same verdict
    monkeypatch.setattr(H, "_VERDICT", {})
    _arm(H, monkeypatch, build_raises=AttributeError("module 'humming.layer' has no attribute 'HummingMethod'"))
    s2, l2, *_ = _native_layer(256, 640, seed=3)
    assert H.finalize(s2, l2) is False
    monkeypatch.setattr(H, "_VERDICT", {})
    _arm(H, monkeypatch, build_raises=RuntimeError("CUDA error: an illegal memory access was encountered"))
    s3, l3, *_ = _native_layer(256, 640, seed=4)
    with pytest.raises(RuntimeError, match="CUDA error"):
        H.finalize(s3, l3)


def test_missing_humming_is_named_once_and_changes_nothing(H, monkeypatch, caplog):
    monkeypatch.setattr(H, "_cuda_sm", lambda t: 120)
    monkeypatch.setattr(H, "probe", lambda: (False, "humming-kernels is not installed in this image"))
    called = []
    monkeypatch.setattr(H, "_build", lambda *a, **k: called.append(1))
    with caplog.at_level(logging.WARNING):
        for i in range(3):
            s, layer, packed, _sc = _native_layer(256, 640, seed=i)
            assert H.finalize(s, layer) is False
            assert torch.equal(layer.weight_packed.data, packed)
    assert not called
    msgs = [r.getMessage() for r in caplog.records if "WNA16-HUMMING unavailable" in r.getMessage()]
    assert len(msgs) == 1 and "install humming-kernels" in msgs[0]


def test_scheme_runs_finalize_native_then_humming(H, monkeypatch):
    from flliper.srt.layers.quantization.compressed_tensors.schemes import compressed_tensors_wNa16 as W

    order = []
    monkeypatch.setattr(W, "finalize_native", lambda scheme, layer: order.append("native"))
    monkeypatch.setattr(W._humming, "finalize", lambda scheme, layer: order.append("humming") or False)
    s = W.CompressedTensorsWNA16(strategy="group", num_bits=6, group_size=64, symmetric=True)
    assert s.native
    s.process_weights_after_loading(torch.nn.Module())
    assert order == ["native", "humming"]


def test_apply_native_prefers_the_humming_state_before_touching_native_tensors(H):
    from flliper.srt.layers.quantization.compressed_tensors.schemes.wna16_nbit_native import apply_native

    seen = []

    class Hm:
        def apply(self, x, bias):
            seen.append((tuple(x.shape), bias))
            return torch.zeros(x.shape[0], 4)

    layer = torch.nn.Module()
    layer._humming = Hm()      # no weight_packed at all: the native route would raise
    y = apply_native(types.SimpleNamespace(src_num_bits=6), layer, torch.zeros(2, 8), None)
    assert tuple(y.shape) == (2, 4) and seen == [((2, 8), None)]


def test_state_apply_casts_flattens_and_adds_bias(H):
    class St(H.HummingState):
        def run(self, x2):
            assert x2.dtype == self.act_dtype and x2.is_contiguous() and x2.dim() == 2
            return x2[:, :4].clone()

    st = St(torch.nn.Module(), "{}", 4, 8, 6, 64, torch.bfloat16, 0)
    x = torch.arange(2 * 3 * 8, dtype=torch.float32).reshape(2, 3, 8).transpose(0, 1)   # not contiguous, fp32
    y = st.apply(x, torch.ones(4))
    assert y.dtype == torch.float32 and tuple(y.shape) == (3, 2, 4)
    ref = x.to(torch.bfloat16)[..., :4].float() + 1
    assert torch.equal(y, ref)
    assert tuple(st.apply(torch.zeros(0, 8, dtype=torch.bfloat16), None).shape) == (0, 4)
