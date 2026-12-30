"""D4-M1 formhp-mtpfmt-1104: the Form B MTP drafter in Basalt's formats (FLLIPER_FORMHP_MTP_FORMAT=q2q8 default | nvfp4 | bf16).

CPU only. Pinned here:
* the quantisers byte for byte: Q2_0 against a verbatim numpy copy of Basalt's ``q2_0`` (tools/convert/model_sections.py:360-384 @ bbf2f5bb,
  MIT), Q8_0 against Basalt's / ggml's ``q8_0``, NVFP4 against the tree's tier-numerics reference;
* against Basalt's DOWNLOADED sections when they are on this machine (skip elsewhere): our Q2_0 of the BF16 source == ``mtp/experts``,
  our Q8_0 == the original ``mtp/dense`` Q8_0 tensors, Basalt's blob layout read back into our row order;
* the exact byte accounting per format from the real dealignai header table;
* the construction seams (only ``mtp.`` modules, only while armed, only over the unquantised method -- the danger direction is a TARGET
  module taking a drafter format: that would requantise the main model);
* the Q8_0 linear method's shard loader and apply, the Q2_0 MoE method's loader and apply (reference path; the Triton kernel under
  TRITON_INTERPRET=1 when that works on this host), the NVFP4 fallback's quantiser hook, the Basalt dense substitution of the loader.
"""

import gzip
import json
import os
import pathlib
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from flliper.srt import formhp_mtp_basalt as mb
from flliper.srt.formhp_tier_numerics import quantize_nvfp4_reference
from flliper.srt.layers.quantization import formhp_mtp_quant_methods as qm

FIX = pathlib.Path(__file__).parent / "fixtures"
_CANDIDATES = [os.environ.get("FLLIPER_FORMHP_MTP_BASALT_DIR", ""), mb.DEFAULT_BASALT_DIR,
               "/models/Qwen3.8-Flash-Next-MTP-Basalt-21b8357"]
BASALT = next((pathlib.Path(c) for c in _CANDIDATES if c and (pathlib.Path(c) / mb.BASALT_FILES["experts"]).exists()),
              pathlib.Path(mb.DEFAULT_BASALT_DIR))
HAVE_BASALT = (BASALT / mb.BASALT_FILES["experts"]).exists() and (BASALT / "fixtures" / "gate_up_e0.bf16").exists()


# ----------------------------------------------------------------------------------------------- Basalt's numpy reference (MIT)
def basalt_q2_0(x: np.ndarray) -> np.ndarray:
    """Verbatim: basalt tools/convert/model_sections.py:360-384 @ bbf2f5bb (MIT, Copyright (c) 2026 Jesus Gulfo)."""
    x = x.reshape(-1, 64).astype(np.float32)
    amax = np.abs(x).max(axis=1, keepdims=True)
    best_err = np.full((x.shape[0], 1), np.inf, dtype=np.float32)
    best_d = np.zeros_like(amax)
    for f in np.linspace(0.5, 1.0, 17, dtype=np.float32):
        d = amax * f
        inv = np.where(d > 0, 1.0 / np.where(d > 0, d, 1.0), 0.0)
        q = np.clip(np.rint(x * inv), -1, 2)
        err = ((q * d - x) ** 2).sum(axis=1, keepdims=True)
        better = err < best_err
        best_err = np.where(better, err, best_err)
        best_d = np.where(better, d, best_d)
    d16 = best_d.astype(np.float16)
    d = d16.astype(np.float32)
    inv = np.where(d > 0, 1.0 / np.where(d > 0, d, 1.0), 0.0)
    codes = (np.clip(np.rint(x * inv), -1, 2) + 1).astype(np.uint8)
    c = codes.reshape(-1, 16, 4)
    packed = (c[:, :, 0] | (c[:, :, 1] << 2) | (c[:, :, 2] << 4) | (c[:, :, 3] << 6)).astype(np.uint8)
    out = np.empty((x.shape[0], 18), dtype=np.uint8)
    out[:, :2] = d16.view(np.uint8).reshape(-1, 2)
    out[:, 2:] = packed
    return out.reshape(-1)


def basalt_q8_0(x: np.ndarray) -> bytes:
    """Verbatim: basalt tools/convert/model_sections.py:387-398 @ bbf2f5bb (MIT)."""
    b = x.reshape(-1, 32).astype(np.float32)
    d = np.abs(b).max(axis=1) / 127.0
    inv = np.where(d > 0, 1.0 / np.where(d > 0, d, 1.0), 0.0).astype(np.float32)
    v = b * inv[:, None]
    q = (np.sign(v) * np.floor(np.abs(v) + 0.5)).astype(np.int8)
    out = np.empty((b.shape[0], 34), dtype=np.uint8)
    out[:, :2] = d.astype(np.float16).view(np.uint8).reshape(-1, 2)
    out[:, 2:] = q.view(np.uint8)
    return out.tobytes()


def _w(shape, seed, scale=0.02, outliers=True):
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(*shape, generator=g) * scale
    if outliers:
        w.view(-1)[:: 997] *= 9.0
    return w.to(torch.bfloat16).to(torch.float32)


def _bf16_file(path, shape):
    u = np.fromfile(path, dtype="<u2").astype(np.uint32) << 16
    return torch.from_numpy(u.view(np.float32).reshape(shape).copy())


# ----------------------------------------------------------------------------------------------- switches
@pytest.fixture(autouse=True)
def _kernel_flags():
    """Every test starts with both kernel flags on and leaves them so (a scope test must not switch the Triton path off for the rest)."""
    from flliper.srt.layers.moe import formhp_mtp_q2_moe as q2

    q2.set_kernel_ok(True)
    qm.set_q8_kernel_ok(True)
    yield
    q2.set_kernel_ok(True)
    qm.set_q8_kernel_ok(True)
    mb.disarm()


def test_switch_values_and_typos():
    assert mb.parse_format(None) == "q2q8" and mb.DEFAULT_FORMAT == "q2q8"
    for v in mb.FORMATS:
        assert mb.parse_format(v.upper()) == v
    with pytest.raises(ValueError):
        mb.parse_format("q2q4")
    assert mb.parse_dense(None) == "basalt_tuned"
    with pytest.raises(ValueError):
        mb.parse_dense("tuned")


# ----------------------------------------------------------------------------------------------- Q2_0
@pytest.mark.parametrize("shape,seed", [((1280, 2560), 1), ((2560, 640), 2), ((8, 128), 3)])
def test_q2_0_byte_identical_to_basalt_numpy(shape, seed):
    w = _w(shape, seed)
    ours = mb.quantize_q2_0(w).reshape(-1).numpy()
    ref = basalt_q2_0(w.numpy())
    assert np.array_equal(ours, ref)


def test_q2_0_zero_rows_and_layout():
    w = torch.zeros(2, 128)
    w[1, 5] = 0.5
    blk = mb.quantize_q2_0(w)
    assert blk.shape == (2, 2, 18)
    codes, d = mb.q2_0_split(blk)
    assert codes.shape == (2, 32) and d.shape == (2, 2) and d.dtype == torch.float16
    deq = mb.dequantize_q2_0(blk)
    assert torch.all(deq[0] == 0)
    # element 5 of row 1: byte 1, bits 2..3
    assert int((codes[1, 1] >> 2) & 3) == int(torch.round(deq[1, 5] / d[1, 0].float()) + 1)
    assert torch.allclose(deq, mb.dequantize_q2_0_planar(codes, d))


def test_q2_0_dequant_error_is_bounded_by_the_level_set():
    w = _w((64, 256), 4, outliers=False)
    deq = mb.dequantize_q2_0(mb.quantize_q2_0(w))
    rel = float((deq - w).norm() / w.norm())
    assert 0.2 < rel < 0.6  # 2-bit with a searched scale on Gaussian rows (~0.4); a broken code offset gives > 1


# ----------------------------------------------------------------------------------------------- Q8_0
def test_q8_0_byte_identical_to_ggml_reference_and_dequant():
    w = _w((96, 2560), 5)
    ours = mb.quantize_q8_0(w)
    assert ours.shape == (96, 2560 // 32 * 34)
    assert ours.numpy().tobytes() == basalt_q8_0(w.numpy())
    deq = mb.dequantize_q8_0(ours, 2560)
    assert float((deq - w).abs().max()) <= float(w.abs().max()) / 127.0 * 0.5 + 1e-6 + float(w.abs().max()) * 2e-3


# ----------------------------------------------------------------------------------------------- NVFP4
def test_nvfp4_bit_identical_to_tier_numerics_reference():
    w = _w((128, 512), 6)
    packed, scales, gs = mb.quantize_nvfp4(w)
    ref = quantize_nvfp4_reference(w)
    codes = torch.stack([packed & 0x0F, packed >> 4], dim=-1).reshape(128, 512)
    assert torch.equal(codes, ref.codes)
    assert torch.equal(scales.to(torch.float32), ref.scales)
    assert float(gs) == float(np.float32(ref.global_scale))
    deq = mb.dequantize_nvfp4(packed, scales, gs)
    assert float((deq - w).norm() / w.norm()) < 0.15


def test_nvfp4_shared_global_scale():
    w = _w((32, 64), 7)
    _, _, gs = mb.quantize_nvfp4(w, global_scale=0.001)
    assert abs(float(gs) - 0.001) < 1e-9


# ----------------------------------------------------------------------------------------------- byte accounting
def _real_mtp_rows():
    d = json.load(gzip.open(FIX / "formhp_dealignai_headers.json.gz", "rt"))
    rows = []
    for n, (dt, shape) in d["other"].items():
        if n.startswith("mtp."):
            numel = int(np.prod(shape))
            rows.append((n, tuple(shape), numel * {"BF16": 2, "F32": 4}[dt]))
    return rows


def test_byte_accounting_exact_per_format():
    rows = _real_mtp_rows()
    assert len(rows) == 31
    bf = mb.mtp_post_bytes(rows, "bf16")
    q = mb.mtp_post_bytes(rows, "q2q8")
    nv = mb.mtp_post_bytes(rows, "nvfp4")
    assert bf["total"] == mb.BF16_MTP_BYTES == 5214301696
    w_e = 512 * 1280 * 2560 + 512 * 2560 * 640
    assert q["experts"] == w_e // 64 * 18 == 707788800            # == Basalt's mtp/experts section, byte for byte
    assert nv["experts"] == w_e // 2 + w_e // 16 + 4 * 512 * 3 == 1415583744
    w_q8 = 2 * 2560 * 2560 + 12288 * 2560 + 2 * 512 * 2560 + 2560 * 6144 + 640 * 2560 + 3 * 640 * 2560
    assert q["projections"] == w_q8 // 32 * 34 == 73809920
    assert q["rest"] == bf["rest"] == 42200576
    assert q["total"] == 823799296 and nv["total"] == 1596720640


# ----------------------------------------------------------------------------------------------- Basalt sections (downloaded)
@pytest.mark.skipif(not HAVE_BASALT, reason="Basalt drafter sections not on this machine")
@pytest.mark.parametrize("e", [0, 511])
def test_our_q2_0_equals_basalts_experts_section(e):
    gu = _bf16_file(BASALT / "fixtures" / f"gate_up_e{e}.bf16", (1280, 2560))
    dn = _bf16_file(BASALT / "fixtures" / f"down_e{e}.bf16", (2560, 640))
    g_ref, d_ref = mb.read_basalt_expert(str(BASALT / mb.BASALT_FILES["experts"]), e)
    assert np.array_equal(mb.quantize_q2_0(gu).numpy(), g_ref)
    assert np.array_equal(mb.quantize_q2_0(dn).numpy(), d_ref)


@pytest.mark.skipif(not HAVE_BASALT, reason="Basalt drafter sections not on this machine")
def test_basalt_dense_sections_index_hash_and_q8_identity():
    tuned = mb.load_basalt_dense("basalt_tuned", str(BASALT))
    orig = mb.load_basalt_dense("basalt_orig", str(BASALT))
    assert len(tuned.index) == 29 and sum(e.kind == "q8_0" for e in tuned.index.values()) == 10
    assert set(tuned.index) == set(mb.MTP_Q8) | {e for e in tuned.index if tuned.index[e].kind != "q8_0"}
    for short, f, shape in (("self_attn.k_proj.weight", "mtp.layers.0.self_attn.k_proj.weight", (512, 2560)),
                            ("mlp.shared_expert.down_proj.weight", "mtp.layers.0.mlp.shared_expert.down_proj.weight", (2560, 640)),
                            ("fc_embedding.weight", "mtp.fc_embedding.weight", (2560, 2560))):
        w = _bf16_file(BASALT / "fixtures" / f"{f}.bf16", shape)
        kind, q = orig.tensor(short)
        assert kind == "q8_0" and torch.equal(mb.quantize_q8_0(w), q)
        assert not torch.equal(tuned.tensor(short)[1], q) or short.startswith("self_attn.indexer")
    kind, norm = orig.tensor("pre_fc_norm_hidden.weight")
    assert kind == "f32" and norm.shape == (10240,)   # Basalt folded +1; the reader takes it out again
    assert float(norm.abs().mean()) < 2.0


def test_dense_index_parser_rejects_bad_sizes():
    good = "fc_embedding.weight q8_0 2560 2560 0 6963200\nx.weight bf16 4 10240 6963200 81920\n"
    idx = mb.parse_dense_index(good)
    assert idx["fc_embedding.weight"].nbytes == 6963200
    with pytest.raises(ValueError):
        mb.parse_dense_index("fc_embedding.weight q8_0 2560 2560 0 6963201\n")
    with pytest.raises(ValueError):
        mb.parse_dense_index("a.weight q4_0 1 32 0 18\n")


def test_expert_blob_split_inverts_basalts_layout():
    g = _w((1280, 2560), 8)
    d = _w((2560, 640), 9)
    gb, db = mb.quantize_q2_0(g).numpy(), mb.quantize_q2_0(d).numpy()
    # Basalt mtp_blob (model_sections.py:404-416): interleave gate/up rows, codes plane, then scales plane
    inter = np.empty_like(gb)
    inter[0::2], inter[1::2] = gb[:640], gb[640:]
    blob = np.frombuffer(b"".join([inter[:, :, 2:].tobytes(), db[:, :, 2:].tobytes(), inter[:, :, :2].tobytes(),
                                   db[:, :, :2].tobytes()]), dtype=np.uint8)
    assert blob.size == mb.EXPERT_BLOB_BYTES
    g2, d2 = mb.basalt_expert_blob_split(blob)
    assert np.array_equal(g2, gb) and np.array_equal(d2, db)


# ----------------------------------------------------------------------------------------------- seams
class UnquantizedLinearMethod:  # name-matched stand-in: the seam checks the class name only
    pass


class UnquantizedFusedMoEMethod:
    pass


@pytest.fixture
def armed_q2q8():
    mb.arm("q2q8", "own")
    try:
        yield mb.armed()
    finally:
        mb.disarm()


def test_linear_seam_only_mtp_projections_of_the_q8_set(armed_q2q8):
    cur = UnquantizedLinearMethod()
    for p in ("mtp.layers.0.self_attn.qkv_proj", "mtp.layers.0.self_attn.o_proj", "mtp.layers.0.self_attn.indexer.index_qk_proj",
              "mtp.layers.0.mlp.shared_expert.gate_up_proj", "mtp.layers.0.mlp.shared_expert.down_proj"):
        assert isinstance(mb.linear_method(None, p, cur), qm.FormhpMtpQ8_0LinearMethod), p
    for p in ("mtp.layers.0.mlp.gate", "mtp.layers.0.attn_hyper_connection.input_mix_weight_down",
              "model.layers.3.self_attn.qkv_proj", "model.layers.3.self_attn.o_proj", "layers.0.mlp.shared_expert.down_proj"):
        assert mb.linear_method(None, p, cur) is cur, p   # danger direction: never a target module
    other = object()
    assert mb.linear_method(None, "mtp.layers.0.self_attn.qkv_proj", other) is other
    assert mb.linear_method(None, "mtp.layers.0.self_attn.qkv_proj", cur).shards == (
        "self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight")


def test_seams_are_identity_unarmed_and_moe_seam_only_mtp():
    cur, mcur = UnquantizedLinearMethod(), UnquantizedFusedMoEMethod()
    assert mb.armed() is None
    assert mb.linear_method(None, "mtp.layers.0.self_attn.qkv_proj", cur) is cur
    assert mb.moe_method(None, "mtp.layers.0.mlp.experts", mcur) is mcur
    mb.arm("q2q8", "own")
    try:
        assert isinstance(mb.moe_method(None, "mtp.layers.0.mlp.experts", mcur), qm.FormhpMtpQ2_0MoEMethod)
        assert mb.moe_method(None, "model.layers.7.mlp.experts", mcur) is mcur
    finally:
        mb.disarm()
    mb.arm("bf16")
    try:
        assert mb.moe_method(None, "mtp.layers.0.mlp.experts", mcur) is mcur
        assert mb.linear_method(None, "mtp.layers.0.self_attn.qkv_proj", cur) is cur
    finally:
        mb.disarm()


# ----------------------------------------------------------------------------------------------- Q8_0 linear method
def test_q8_linear_method_merged_shards_and_apply():
    k, sizes = 256, [128, 32, 32]
    layer = torch.nn.Module()
    meth = qm.FormhpMtpQ8_0LinearMethod("mtp.layers.0.self_attn.qkv_proj", ("q", "k", "v"))
    meth.create_weights(layer, k, sizes, k, sum(sizes), torch.bfloat16)
    ws = [_w((s, k), 10 + i) for i, s in enumerate(sizes)]
    for sid, w in zip("qkv", ws):
        layer.weight.weight_loader(layer.weight, w.to(torch.bfloat16), sid)
    meth.process_weights_after_loading(layer)
    x = _w((3, k), 20, scale=1.0).to(torch.bfloat16)
    y = meth.apply(layer, x)
    ref = x.float() @ torch.cat([mb.dequantize_q8_0(mb.quantize_q8_0(w), k) for w in ws]).t()
    assert y.shape == (3, 192) and y.dtype == torch.bfloat16
    assert torch.allclose(y.float(), ref, rtol=1e-2, atol=1e-2)


def test_q8_linear_missing_shard_is_refused():
    layer = torch.nn.Module()
    meth = qm.FormhpMtpQ8_0LinearMethod("mtp.layers.0.mlp.shared_expert.gate_up_proj", ("g", "u"))
    meth.create_weights(layer, 64, [32, 32], 64, 64, torch.bfloat16)
    layer.weight.weight_loader(layer.weight, _w((32, 64), 1).to(torch.bfloat16), 0)
    with pytest.raises(RuntimeError):
        meth.process_weights_after_loading(layer)


def test_q8_loader_takes_basalt_bytes_when_armed():
    k = 64
    tuned_w = _w((32, k), 30)
    blob = mb.quantize_q8_0(tuned_w).numpy().tobytes()
    idx = mb.parse_dense_index(f"self_attn.o_proj.weight q8_0 32 {k} 0 {len(blob)}\n")
    mb.arm("q2q8", "basalt_tuned", mb.BasaltDense(blob, idx, "test"))
    try:
        layer = torch.nn.Module()
        meth = mb.linear_method(None, "mtp.layers.0.self_attn.o_proj", UnquantizedLinearMethod())
        meth.create_weights(layer, k, [32], k, 32, torch.bfloat16)
        ckpt_w = _w((32, k), 31)  # the checkpoint's (abliterated) tensor arrives; Basalt's tuned bytes win
        layer.weight.weight_loader(layer.weight, ckpt_w.to(torch.bfloat16))
        assert layer.weight.data.numpy().tobytes() == blob
    finally:
        mb.disarm()


def test_q8_fusion_projection_module():
    m = qm.FormhpQ8_0Linear(128, 64, "fc_hidden.weight")
    w = _w((64, 128), 40)
    m.weight.weight_loader(m.weight, w.to(torch.bfloat16))
    x = _w((2, 4, 128), 41, scale=1.0).to(torch.bfloat16)  # the fusion's [T, hc, H] view
    y = m(x)
    ref = x.float() @ mb.dequantize_q8_0(mb.quantize_q8_0(w), 128).t()
    assert y.shape == (2, 4, 64) and torch.allclose(y.float(), ref, rtol=1e-2, atol=1e-2)


def test_q8_weight_check_refuses_short_wrong_and_host_sources(monkeypatch):
    # 230cm: Xid 13 in dequantize_block<32,1,dequantize_q8_0> over fc_embedding/fc_hidden (2560 x 2560). The bytes the GGUF kernels read are
    # checked: exactly [n, k/32*34] uint8, contiguous, and on the card when there is one -- else a named refusal.
    n, k = 64, 128
    ok = mb.quantize_q8_0(_w((n, k), 60))
    qm.check_q8_weight(ok, n, k, "fc_hidden.weight")
    with pytest.raises(ValueError, match="Q8_0 weight"):
        qm.check_q8_weight(ok[:-1], n, k, "fc_hidden.weight")                       # a short blob (one row missing)
    with pytest.raises(ValueError, match="Q8_0 weight"):
        qm.check_q8_weight(ok[:, :-34].contiguous(), n, k, "fc_hidden.weight")       # a short row
    with pytest.raises(ValueError, match="Q8_0 weight"):
        qm.check_q8_weight(ok.view(torch.int8), n, k, "fc_hidden.weight")            # wrong dtype
    wide = torch.zeros(n, 2 * ok.shape[1], dtype=torch.uint8)
    with pytest.raises(ValueError, match="contiguous=False"):
        qm.check_q8_weight(wide[:, : ok.shape[1]], n, k, "fc_hidden.weight")         # a view with the wrong stride
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    with pytest.raises(ValueError, match="not on the card"):
        qm.check_q8_weight(ok, n, k, "fc_hidden.weight")                             # a host (mmap / pinned / CPU) source


def test_q8_loaders_refuse_a_short_basalt_blob_and_a_host_weight(monkeypatch):
    m = qm.FormhpQ8_0Linear(128, 64, "fc_hidden.weight")
    short = mb.quantize_q8_0(_w((63, 128), 61))                                     # Basalt bytes one row short
    monkeypatch.setattr(mb, "basalt_dense_tensor", lambda name: ("q8_0", short) if name == "fc_hidden.weight" else None)
    with pytest.raises(ValueError, match="does not match"):
        m.weight.weight_loader(m.weight, _w((64, 128), 62).to(torch.bfloat16))
    assert not m._loaded
    monkeypatch.setattr(mb, "basalt_dense_tensor", lambda name: None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)                   # a card exists, the parameter sits on the host
    with pytest.raises(ValueError, match="not on the card"):
        m.weight.weight_loader(m.weight, _w((64, 128), 62).to(torch.bfloat16))
    assert not m._loaded


def test_q8_layers_reserve_the_dequant_workspace_at_load(monkeypatch):
    # 230cm: the GGUF large-batch path dequantises into the shared #63 workspace; it must be sized at LOAD time (as the GGUF linear methods
    # do), never grown at forward time under a captured graph that still points into the old buffer.
    from flliper.srt.layers.quantization import gguf as _gguf

    calls = []
    monkeypatch.setattr(_gguf, "_reserve_dequant_workspace", lambda numel, dtype, device: calls.append((numel, dtype, torch.device(device).type)))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    qm.reserve_q8_dequant_workspace(2560, 2560, torch.bfloat16, "cuda")
    assert calls == [(2560 * 2560, torch.bfloat16, "cuda")]
    qm.reserve_q8_dequant_workspace(64, 128, torch.bfloat16, "cpu")                 # no card target: nothing to reserve
    assert len(calls) == 1
    monkeypatch.undo()
    seen = []
    monkeypatch.setattr(qm, "reserve_q8_dequant_workspace", lambda n, k, dtype, device: seen.append((n, k, dtype)))
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)                                         # the loader builds the model under its dtype
    try:
        m = qm.FormhpQ8_0Linear(128, 64, "fc_hidden.weight")
    finally:
        torch.set_default_dtype(old)
    m.weight.weight_loader(m.weight, _w((64, 128), 63).to(torch.bfloat16))
    assert seen == [(64, 128, torch.bfloat16)]
    layer = torch.nn.Module()
    meth = qm.FormhpMtpQ8_0LinearMethod("mtp.layers.0.self_attn.o_proj", ("self_attn.o_proj.weight",))
    meth.create_weights(layer, 128, [64], 128, 64, torch.bfloat16)
    layer.weight.weight_loader(layer.weight, _w((64, 128), 64).to(torch.bfloat16))
    meth.process_weights_after_loading(layer)
    assert seen[-1] == (64, 128, torch.bfloat16)


# ----------------------------------------------------------------------------------------------- Q2_0 MoE method
def _q2_layer(e=4, h=128, i=64, seed=50):
    layer = torch.nn.Module()
    meth = qm.FormhpMtpQ2_0MoEMethod("mtp.layers.0.mlp.experts")
    meth.create_weights(layer, e, h, i, torch.bfloat16)
    meth.create_moe_runner(layer, SimpleNamespace(activation="silu", routed_scaling_factor=None))
    w13 = [_w((2 * i, h), seed + j) for j in range(e)]
    w2 = [_w((h, i), seed + 100 + j) for j in range(e)]
    for j in range(e):
        layer.w13_weight.weight_loader(layer.w13_weight, w13[j][:i], "experts.w13_weight", "w1", j)
        layer.w13_weight.weight_loader(layer.w13_weight, w13[j][i:], "experts.w13_weight", "w3", j)
        layer.w2_weight.weight_loader(layer.w2_weight, w2[j], "experts.w2_weight", "w2", j)
    meth.process_weights_after_loading(layer)
    return layer, meth, w13, w2


def _moe_ref(x, w13, w2, wts, ids, i):
    out = torch.zeros(x.shape[0], w2[0].shape[0])
    for t in range(x.shape[0]):
        for s in range(ids.shape[1]):
            e = int(ids[t, s])
            if e < 0:
                continue
            g = mb.dequantize_q2_0(mb.quantize_q2_0(w13[e]))
            d = mb.dequantize_q2_0(mb.quantize_q2_0(w2[e]))
            gu = x[t].float() @ g.t()
            out[t] += float(wts[t, s]) * ((torch.nn.functional.silu(gu[:i]) * gu[i:]) @ d.t())
    return out


def test_q2_moe_method_loader_and_apply_reference_path():
    layer, meth, w13, w2 = _q2_layer()
    x = _w((3, 128), 60, scale=1.0).to(torch.bfloat16)
    ids = torch.tensor([[0, 3], [2, 2], [1, -1]], dtype=torch.int32)
    wts = torch.tensor([[0.6, 0.4], [0.5, 0.5], [1.0, 0.0]])
    out = meth.apply(layer, SimpleNamespace(hidden_states=x, topk_output=(wts, ids, None))).hidden_states
    ref = _moe_ref(x, w13, w2, wts, ids, 64)
    assert out.shape == (3, 128) and out.dtype == torch.bfloat16
    assert torch.allclose(out.float(), ref, rtol=2e-2, atol=2e-2 * float(ref.abs().max()))


def test_q2_moe_missing_shard_is_refused():
    layer = torch.nn.Module()
    meth = qm.FormhpMtpQ2_0MoEMethod("mtp.layers.0.mlp.experts")
    meth.create_weights(layer, 2, 128, 64, torch.bfloat16)
    layer.w2_weight.weight_loader(layer.w2_weight, _w((128, 64), 1), "x", "w2", 0)
    with pytest.raises(RuntimeError):
        meth.process_weights_after_loading(layer)


def test_q2_moe_triton_kernel_in_interpreter(monkeypatch):
    pytest.importorskip("triton")
    monkeypatch.setenv("TRITON_INTERPRET", "1")
    from flliper.srt.layers.moe import formhp_mtp_q2_moe as q2

    layer, _meth, w13, w2 = _q2_layer(e=3, h=128, i=64, seed=70)
    x = _w((2, 128), 71, scale=1.0).to(torch.bfloat16)
    ids = torch.tensor([[0, 2], [1, -1]], dtype=torch.int32)
    wts = torch.tensor([[0.7, 0.3], [1.0, 0.0]])
    args = (layer.w13_weight.data, layer.w13_scale.data, layer.w2_weight.data, layer.w2_scale.data)
    try:
        got = q2.q2_0_moe(x, *args, wts, ids)
    except Exception as exc:  # noqa: BLE001 -- some triton builds cannot interpret on this host
        pytest.skip(f"triton interpreter unavailable: {type(exc).__name__}: {exc}")
    ref = q2.q2_0_moe_reference(x, *args, wts, ids)
    assert torch.allclose(got.float(), ref.float(), rtol=1e-2, atol=1e-2 * float(ref.float().abs().max()))


# ----------------------------------------------------------------------------------------------- NVFP4 fallback
def test_nvfp4_fallback_method_is_marlin_with_our_quantiser():
    pytest.importorskip("flliper.srt.layers.quantization.nvfp4_online")
    m = qm.make_nvfp4_marlin_moe_method("mtp.layers.0.mlp.experts")
    assert m.use_marlin_fallback and not m.enable_flashinfer_trtllm_moe
    assert m._moe_runner_backend.value == "marlin"
    assert getattr(m.quant_config, "online_marlin", False) and m.quant_config.is_nvfp4_online
    w = _w((64, 128), 80)
    p1, s1, g1 = m._quantize_weight_nvfp4(w)
    p2, s2, g2 = mb.quantize_nvfp4(w)
    assert torch.equal(p1, p2) and torch.equal(s1.view(torch.uint8), s2.view(torch.uint8)) and float(g1) == float(g2)


# ----------------------------------------------------------------------------------------------- Basalt dense substitution in the loader
def test_basalt_dense_stream_substitutes_bf16_and_norms_only():
    from flliper.srt.models.qwen4_exp_mtp import _basalt_dense_stream

    router = torch.full((4, 64), 0.25, dtype=torch.bfloat16)
    norm_f32_plus1 = (torch.full((64,), 0.5) + 1.0).numpy().astype(np.float32).tobytes()
    q8 = mb.quantize_q8_0(_w((32, 64), 90)).numpy().tobytes()
    blob = router.view(torch.int16).numpy().tobytes() + norm_f32_plus1 + q8
    o1, o2 = len(router.view(torch.int16).numpy().tobytes()), len(norm_f32_plus1)
    idx = mb.parse_dense_index(f"mlp.gate.weight bf16 4 64 0 {o1}\npre_fc_norm_hidden.weight f32 1 64 {o1} {o2}\n"
                               f"self_attn.o_proj.weight q8_0 32 64 {o1 + o2} {len(q8)}\n")
    mb.arm("q2q8", "basalt_tuned", mb.BasaltDense(blob, idx, "test"))
    try:
        src = [("mtp.layers.0.mlp.gate.weight", torch.zeros(4, 64, dtype=torch.bfloat16)),
               ("mtp.pre_fc_norm_hidden.weight", torch.zeros(64, dtype=torch.bfloat16)),
               ("mtp.layers.0.self_attn.o_proj.weight", torch.ones(32, 64, dtype=torch.bfloat16)),
               ("model.layers.3.mlp.gate.weight", torch.zeros(4, 64, dtype=torch.bfloat16))]
        out = dict(_basalt_dense_stream(iter(src)))
        assert torch.all(out["mtp.layers.0.mlp.gate.weight"] == 0.25)
        assert torch.allclose(out["mtp.pre_fc_norm_hidden.weight"].float(), torch.full((64,), 0.5))
        assert torch.all(out["mtp.layers.0.self_attn.o_proj.weight"] == 1)     # Q8_0: its own loader takes Basalt's bytes
        assert torch.all(out["model.layers.3.mlp.gate.weight"] == 0)           # never a target tensor
        assert mb.armed().decisions["basalt_dense:bf16"] == 1 and mb.armed().decisions["basalt_dense:f32"] == 1
    finally:
        mb.disarm()


def test_boot_line_names_format_and_saving():
    line = mb.boot_line("q2q8", "basalt_tuned", {"total_mib": 785.6, "bf16_total_mib": 4972.7, "saves_mib": 4187.1}, rank=0,
                        decisions={"q8_0": 5, "moe:q2q8": 1})
    assert line.startswith("FORMHP-MTP-FORMAT rank=0 fmt=q2q8 dense=basalt_tuned")
    assert "saves_mib=4187.1" in line and "moe:q2q8:1" in line


def test_byte_accounting_per_expert_fp8_checkpoint_matches_fused():
    """nvidia/...-NVFP4 ships the MTP experts per expert in FP8 with weight_scale_inv blocks: the q2q8 post is the same 707 788 800 B."""
    rows = [(n, s, b) for n, s, b in _real_mtp_rows() if n not in mb.EXPERT_TENSORS]
    for e in range(512):
        for p, shape in (("gate_proj", (640, 2560)), ("up_proj", (640, 2560)), ("down_proj", (2560, 640))):
            rows.append((f"mtp.layers.0.mlp.experts.{e}.{p}.weight", shape, shape[0] * shape[1]))
            rows.append((f"mtp.layers.0.mlp.experts.{e}.{p}.weight_scale_inv", (shape[0] // 128, shape[1] // 128), 2 * 100))
    q = mb.mtp_post_bytes(rows, "q2q8")
    assert q["experts"] == 707788800 and q["total"] == 823799296


def test_q2_moe_method_takes_basalt_section_and_ignores_checkpoint_experts(tmp_path):
    e, h, i = 2, 2560, 640
    blobs, ref = [], []
    for x in range(e):
        g, d = _w((2 * i, h), 200 + x), _w((h, i), 300 + x)
        gb, db = mb.quantize_q2_0(g).numpy(), mb.quantize_q2_0(d).numpy()
        inter = np.empty_like(gb)
        inter[0::2], inter[1::2] = gb[:i], gb[i:]
        blobs.append(b"".join([inter[:, :, 2:].tobytes(), db[:, :, 2:].tobytes(), inter[:, :, :2].tobytes(), db[:, :, :2].tobytes()]))
        ref.append((gb, db))
    path = tmp_path / "experts.bin"
    path.write_bytes(b"".join(blobs))
    layer = torch.nn.Module()
    meth = qm.FormhpMtpQ2_0MoEMethod("mtp.layers.0.mlp.experts", experts_path=str(path))
    meth.create_weights(layer, e, h, i, torch.bfloat16)
    fp8 = torch.zeros(i, h).to(torch.float8_e4m3fn)          # the checkpoint's FP8 expert arrives and is ignored
    layer.w13_weight.weight_loader(layer.w13_weight, fp8, "experts.w13_weight", "w1", 0)
    meth.process_weights_after_loading(layer)
    assert layer._formhp_mtp_q2_ignored == 1
    for x in range(e):
        c, d = mb.q2_0_split(torch.from_numpy(ref[x][0]))
        assert torch.equal(layer.w13_weight.data[x], c) and torch.equal(layer.w13_scale.data[x], d)
        c, d = mb.q2_0_split(torch.from_numpy(ref[x][1]))
        assert torch.equal(layer.w2_weight.data[x], c) and torch.equal(layer.w2_scale.data[x], d)


def _basalt_experts_file(tmp_path, e=2, h=2560, i=640):
    blobs, ref = [], []
    for x in range(e):
        g, d = _w((2 * i, h), 200 + x), _w((h, i), 300 + x)
        gb, db = mb.quantize_q2_0(g).numpy(), mb.quantize_q2_0(d).numpy()
        inter = np.empty_like(gb)
        inter[0::2], inter[1::2] = gb[:i], gb[i:]
        blobs.append(b"".join([inter[:, :, 2:].tobytes(), db[:, :, 2:].tobytes(), inter[:, :, :2].tobytes(), db[:, :, :2].tobytes()]))
        ref.append((gb, db))
    path = tmp_path / "experts.bin"
    path.write_bytes(b"".join(blobs))
    return str(path), ref


def _draft_with_q2_experts(experts_path, e=2, h=2560, i=640):
    """A draft skeleton shaped like Qwen4ExpForCausalLMMTP's: model.layers.0.mlp.experts carries the Q2_0 method as quant_method."""
    model = torch.nn.Module()
    model.model = torch.nn.Module()
    model.model.layers = torch.nn.ModuleList([torch.nn.Module()])
    model.model.layers[0].mlp = torch.nn.Module()
    experts = torch.nn.Module()
    model.model.layers[0].mlp.experts = experts
    model.model.norm = torch.nn.Linear(4, 4, bias=False)
    meth = qm.FormhpMtpQ2_0MoEMethod("model.layers.0.mlp.experts", experts_path=experts_path)
    experts.quant_method = meth
    meth.create_weights(experts, e, h, i, torch.bfloat16)
    return model, experts, meth


def test_basalt_experts_pass_the_loaders_unloaded_draft_check(tmp_path):
    # boot 230ci: Basalt's section was read only in process_weights_after_loading, i.e. AFTER the loader's unloaded-draft check, and
    # w13_scale/w2_scale (no checkpoint tensor names them) stopped the boot. Now: filled inside load_weights and reported as filled.
    from flliper.srt.model_loader.weight_utils import raise_on_unloaded_draft_parameters

    path, ref = _basalt_experts_file(tmp_path)
    model, experts, meth = _draft_with_q2_experts(path)
    # what load_weights reports for the NVIDIA checkpoint: the FP8 expert weights reach w13_weight/w2_weight, the scales nothing
    loaded = {"model.norm.weight", "model.layers.0.mlp.experts.w13_weight", "model.layers.0.mlp.experts.w2_weight"}
    with pytest.raises(ValueError, match="w13_scale"):                 # before any shard: nothing filled, nothing reported
        raise_on_unloaded_draft_parameters(model, loaded, model_path="ckpt")
    fp8 = torch.zeros(640, 2560).to(torch.float8_e4m3fn)
    experts.w13_weight.weight_loader(experts.w13_weight, fp8, "experts.w13_weight", "w1", 0)
    for x in range(2):                                                  # really filled, BEFORE process_weights_after_loading
        c, d = mb.q2_0_split(torch.from_numpy(ref[x][0]))
        assert torch.equal(experts.w13_weight.data[x], c) and torch.equal(experts.w13_scale.data[x], d)
        c, d = mb.q2_0_split(torch.from_numpy(ref[x][1]))
        assert torch.equal(experts.w2_weight.data[x], c) and torch.equal(experts.w2_scale.data[x], d)
    raise_on_unloaded_draft_parameters(model, loaded, model_path="ckpt")   # passes: the scales are reported as filled
    # ... even when no checkpoint expert name reached the codes (Basalt fills them as well)
    raise_on_unloaded_draft_parameters(model, {"model.norm.weight"}, model_path="ckpt")
    # the check itself stays: another unloaded parameter is still named
    with pytest.raises(ValueError, match="model.norm.weight"):
        raise_on_unloaded_draft_parameters(model, {"model.layers.0.mlp.experts.w13_weight"}, model_path="ckpt")
    # a second shard does not reload, process_weights_after_loading neither
    experts.w2_weight.weight_loader(experts.w2_weight, fp8.t().contiguous(), "experts.w2_weight", "w2", 1)
    experts.w13_scale.data.zero_()
    meth.process_weights_after_loading(experts)
    assert not experts.w13_scale.data.any() and experts._formhp_mtp_q2_ignored == 2


def test_own_q2_experts_report_scales_only_when_every_shard_is_in():
    from flliper.srt.model_loader.weight_utils import raise_on_unloaded_draft_parameters

    model, experts, meth = _draft_with_q2_experts(None)
    loaded = {"model.norm.weight", "model.layers.0.mlp.experts.w13_weight", "model.layers.0.mlp.experts.w2_weight"}
    shards = [("w1", experts.w13_weight, (640, 2560)), ("w3", experts.w13_weight, (640, 2560)), ("w2", experts.w2_weight, (2560, 640))]
    for x in range(2):
        for k, (sid, p, shp) in enumerate(shards):
            if (x, sid) == (1, "w2"):
                continue                                                # one shard missing
            p.weight_loader(p, _w(shp, 10 * x + k), f"experts.{sid}", sid, x)
    with pytest.raises(ValueError, match="w2_scale"):                   # incomplete: the scales are NOT reported, the check names them
        raise_on_unloaded_draft_parameters(model, loaded, model_path="ckpt")
    experts.w2_weight.weight_loader(experts.w2_weight, _w((2560, 640), 99), "experts.w2", "w2", 1)
    raise_on_unloaded_draft_parameters(model, loaded, model_path="ckpt")
    with pytest.raises(ValueError, match="w13_weight"):                 # own: the codes come only from the checkpoint names
        raise_on_unloaded_draft_parameters(model, {"model.norm.weight", "model.layers.0.mlp.experts.w2_weight"}, model_path="ckpt")


def test_own_experts_refuse_a_quantised_checkpoint():
    layer = torch.nn.Module()
    meth = qm.FormhpMtpQ2_0MoEMethod("mtp.layers.0.mlp.experts")
    meth.create_weights(layer, 1, 128, 64, torch.bfloat16)
    with pytest.raises(ValueError, match="FLLIPER_FORMHP_MTP_EXPERTS=basalt"):
        layer.w2_weight.weight_loader(layer.w2_weight, torch.zeros(128, 64).to(torch.float8_e4m3fn), "x", "w2", 0)


def test_moe_seam_replaces_a_quantised_mtp_method_only_from_the_basalt_section():
    class Fp8MoEMethod:
        pass

    cur = Fp8MoEMethod()
    mb.arm("q2q8", "own")
    try:   # review M1 blocker 2: a quantised MTP expert method without the Basalt section is refused, never loaded unbooked
        with pytest.raises(mb.MtpFormatRefused, match="Basalt"):
            mb.moe_method(None, "mtp.layers.0.mlp.experts", cur)
    finally:
        mb.disarm()
    mb.arm("q2q8", "own", experts_path="/x/experts.bin")
    try:
        m = mb.moe_method(None, "mtp.layers.0.mlp.experts", cur)
        assert isinstance(m, qm.FormhpMtpQ2_0MoEMethod) and m.experts_path == "/x/experts.bin"
        assert mb.moe_method(None, "model.layers.1.mlp.experts", cur) is cur
    finally:
        mb.disarm()
    assert mb.parse_experts(None) == "basalt"
    with pytest.raises(ValueError):
        mb.parse_experts("file")



# ----------------------------------------------------------------------------------------------- review M1 (05.11.): scope, decision, files
def _fp8_rows():
    rows = [(n, s, b) for n, s, b in _real_mtp_rows() if n not in mb.EXPERT_TENSORS]
    for e in range(512):
        for p, shape in (("gate_proj", (640, 2560)), ("up_proj", (640, 2560)), ("down_proj", (2560, 640))):
            rows.append((f"mtp.layers.0.mlp.experts.{e}.{p}.weight", shape, shape[0] * shape[1]))
            rows.append((f"mtp.layers.0.mlp.experts.{e}.{p}.weight_scale_inv", (shape[0] // 128, shape[1] // 128), 200))
    return rows


def _scope(monkeypatch, fmt, rows=None, dense="basalt_tuned", experts="basalt", d="/nonexistent/basalt"):
    monkeypatch.setenv("FLLIPER_FORMHP_MTP_FORMAT", fmt)
    monkeypatch.setenv("FLLIPER_FORMHP_MTP_DENSE", dense)
    monkeypatch.setenv("FLLIPER_FORMHP_MTP_EXPERTS", experts)
    monkeypatch.setenv("FLLIPER_FORMHP_MTP_BASALT_DIR", d)
    monkeypatch.setattr(mb, "mtp_tensor_rows_from_dir", lambda path: list(rows if rows is not None else _real_mtp_rows()))
    from flliper.srt import formhp_construct as fc

    return fc.mtp_format_load_scope(SimpleNamespace(model=torch.nn.Module(), gpu_id=0, model_config=SimpleNamespace(model_path="/x")),
                                    rank=0)


def test_nvfp4_scope_arms_with_a_valid_dense_source(monkeypatch):
    with _scope(monkeypatch, "nvfp4") as a:            # was: ValueError on dense "-" (review blocker 1)
        assert a is not None and a.fmt == "nvfp4" and a.dense == mb.DEFAULT_DENSE and mb.armed() is a
    assert mb.armed() is None and mb.effective() == {"fmt": "nvfp4", "dense": "-"}


def test_missing_dir_on_a_bf16_checkpoint_falls_back_to_own_and_disarms(monkeypatch):
    with _scope(monkeypatch, "q2q8") as a:
        assert a.dense == "own" and a.basalt is None and a.experts_path is None and "refused" in a.note
        assert mb.armed() is a
    assert mb.armed() is None


def test_scope_disarms_when_the_load_raises(monkeypatch):
    with pytest.raises(RuntimeError, match="load failed"):
        with _scope(monkeypatch, "q2q8"):
            raise RuntimeError("load failed")
    assert mb.armed() is None


def test_bf16_scope_never_arms(monkeypatch):
    with _scope(monkeypatch, "bf16") as a:
        assert a is None and mb.armed() is None


def test_fp8_checkpoint_without_basalt_is_refused_by_scope_and_planner(monkeypatch):
    rows = _fp8_rows()
    with pytest.raises(mb.MtpFormatRefused, match="FLLIPER_FORMHP_MTP_BASALT_DIR"):
        with _scope(monkeypatch, "q2q8", rows=rows):
            pass
    assert mb.armed() is None
    with pytest.raises(mb.MtpFormatRefused):
        mb.mtp_post_bytes_planned(rows, "q2q8", "basalt", basalt_ok=False)
    with pytest.raises(mb.MtpFormatRefused):
        mb.mtp_post_bytes_planned(rows, "nvfp4", "basalt", basalt_ok=True)     # nvfp4 converts only BF16 experts
    ok = mb.mtp_post_bytes_planned(rows, "q2q8", "basalt", basalt_ok=True)
    assert ok["decision"] == "basalt" and ok["experts"] == 707788800
    shipped = mb.mtp_post_bytes_planned(rows, "bf16")
    assert shipped["decision"] == "shipped" and shipped["experts"] == sum(b for n, _, b in rows if ".mlp.experts." in n)


def test_decision_table():
    assert mb.experts_decision("bf16", "basalt", False, False) == "shipped"
    assert mb.experts_decision("q2q8", "basalt", False, True) == "basalt"
    assert mb.experts_decision("q2q8", "basalt", True, False) == "own_q2"
    assert mb.experts_decision("q2q8", "own", True, True) == "own_q2"
    assert mb.experts_decision("nvfp4", "basalt", True, True) == "own_nvfp4"
    with pytest.raises(mb.MtpFormatRefused):
        mb.experts_decision("q2q8", "own", False, True)
    assert mb.ckpt_experts_bf16(_real_mtp_rows()) and not mb.ckpt_experts_bf16(_fp8_rows())


def test_plan_reads_the_format_only_for_the_mtp_drafter(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_MTP_FORMAT", "q2q4")             # a typo
    monkeypatch.setenv("FLLIPER_FORMHP_DRAFTER", "dflash2")
    assert mb.plan_format() == "ckpt"                                  # a DFlash2 boot never reads it
    monkeypatch.setenv("FLLIPER_FORMHP_DRAFTER", "mtp")
    with pytest.raises(ValueError):
        mb.plan_format()


def test_basalt_files_missing_wrong_size_wrong_hash_and_index_hash(tmp_path):
    with pytest.raises(OSError):
        mb.basalt_experts_path(str(tmp_path))
    with pytest.raises(OSError):
        mb.load_basalt_dense("basalt_tuned", str(tmp_path))
    p = tmp_path / mb.BASALT_FILES["experts"]
    p.parent.mkdir(parents=True)
    p.write_bytes(b"\0" * 10)
    with pytest.raises(ValueError):
        mb.basalt_experts_path(str(tmp_path))
    assert not mb.basalt_experts_reachable(str(tmp_path))
    d = tmp_path / mb.BASALT_FILES["dense_tuned"]
    d.write_bytes(b"\0" * 64)
    (tmp_path / mb.BASALT_FILES["dense_index"]).write_text("")
    with pytest.raises(ValueError, match="sha256"):
        mb.load_basalt_dense("basalt_tuned", str(tmp_path))
    assert set(mb.BASALT_SHA256) >= {"experts", "dense_tuned", "dense_orig", "dense_index"}


def test_one_byte_expert_weights_without_scale_tensors_are_not_bf16():
    # A quantised export can ship its experts as bare ``.weight`` tensors at 1 B per element with no ``weight_scale_inv`` beside
    # them; the scale-name early return cannot see that, only the byte count per element can (kills V4: "always True").
    names = [f"mtp.layers.0.mlp.experts.{e}.{w}.weight" for e in range(4) for w in ("gate_proj", "up_proj", "down_proj")]
    shape = lambda n: (2560, 640) if "down_proj" in n else (640, 2560)  # noqa: E731
    one_b = [(n, shape(n), 640 * 2560) for n in names]
    two_b = [(n, shape(n), 2 * 640 * 2560) for n in names]
    assert not any(n.endswith(("weight_scale_inv", "weight_scale")) for n, _, _ in one_b)
    assert not mb.ckpt_experts_bf16(one_b)
    assert mb.ckpt_experts_bf16(two_b)
    # one 1-B tensor among 2-B ones is still not a bf16 checkpoint
    assert not mb.ckpt_experts_bf16(two_b[:-1] + one_b[-1:])
    # no expert rows at all -> not bf16 either (nothing to decide on)
    assert not mb.ckpt_experts_bf16([("mtp.layers.0.self_attn.q_proj.weight", (8, 8), 128)])


def test_dense_index_hash_is_checked_with_dummy_files(tmp_path, monkeypatch):
    # Dummy dense.bin + dense.txt; BASALT_SHA256 is patched to the dummies' hashes so the dense check passes and the index check
    # is actually reached (kills V9: "index hash off" -- on a host without the real files the old test never got that far).
    blob = np.arange(16, dtype=np.uint8).tobytes()  # one bf16 2x4 tensor = 16 B
    d = tmp_path / mb.BASALT_FILES["dense_tuned"]
    d.parent.mkdir(parents=True)
    d.write_bytes(blob)
    ipath = tmp_path / mb.BASALT_FILES["dense_index"]
    ipath.write_text("fc.weight bf16 2 4 0 16\n")
    sha = dict(mb.BASALT_SHA256)
    sha["dense_tuned"] = mb.sha256_of(str(d))
    sha["dense_index"] = "0" * 64
    monkeypatch.setattr(mb, "BASALT_SHA256", sha)
    with pytest.raises(ValueError, match="dense_index"):
        mb.load_basalt_dense("basalt_tuned", str(tmp_path))
    # same files, matching index hash -> loads, and the parsed entry is the dummy's
    sha["dense_index"] = mb.sha256_of(str(ipath))
    got = mb.load_basalt_dense("basalt_tuned", str(tmp_path))
    assert got.blob == blob and set(got.index) == {"fc.weight"}
    kind, t = got.tensor("fc.weight")
    assert kind == "bf16" and tuple(t.shape) == (2, 4)
    # a changed index (still well-formed) under the old hash is refused again
    ipath.write_text("fc.weight bf16 4 2 0 16\n")
    with pytest.raises(ValueError, match="dense_index"):
        mb.load_basalt_dense("basalt_tuned", str(tmp_path))
    # verify=False skips both hashes
    assert set(mb.load_basalt_dense("basalt_tuned", str(tmp_path), verify=False).index) == {"fc.weight"}


def test_selftests_skip_without_cuda_and_leave_the_flags(monkeypatch):
    from flliper.srt import formhp_construct as fc
    from flliper.srt.layers.moe import formhp_mtp_q2_moe as q2

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert fc._mtp_selftests(SimpleNamespace(gpu_id=0)) == "selftest=skipped(no cuda)"
    assert q2.kernel_ok() and qm.q8_kernel_ok()


def test_real_replicated_linear_target_prefix_untouched_mtp_prefix_q8():
    try:
        from flliper.srt.layers.linear import ReplicatedLinear
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"linear import: {exc}")
    mb.arm("q2q8", "own")
    try:
        try:
            tgt = ReplicatedLinear(256, 128, bias=False, prefix="model.language_model.layers.3.self_attn.indexer.index_qk_proj")
            drf = ReplicatedLinear(256, 128, bias=False, prefix="mtp.layers.0.self_attn.indexer.index_qk_proj")
        except Exception as exc:  # noqa: BLE001 -- needs a parallel state on some trees
            pytest.skip(f"ReplicatedLinear construction: {type(exc).__name__}: {exc}")
        assert type(tgt.quant_method).__name__ == "UnquantizedLinearMethod" and tgt.weight.dtype != torch.uint8
        assert isinstance(drf.quant_method, qm.FormhpMtpQ8_0LinearMethod) and drf.weight.dtype == torch.uint8
    finally:
        mb.disarm()
    after = ReplicatedLinear(256, 128, bias=False, prefix="mtp.layers.0.self_attn.indexer.index_qk_proj")
    assert type(after.quant_method).__name__ == "UnquantizedLinearMethod"


@pytest.mark.parametrize("p", ["model.language_model.layers.0.self_attn.qkv_proj", "model.layers.12.mlp.shared_expert.gate_up_proj",
                               "lm_head", "model.language_model.layers.39.mlp.experts", "model.visual.blocks.0.attn.qkv",
                               "model.language_model.layers.5.self_attn.o_proj", "fc_embedding", "fc_hidden"])
def test_main_prefixes_never_mtp(p):
    assert not mb._is_mtp_prefix(p)


def _q2_args(e, h, i, seed):
    g = torch.Generator().manual_seed(seed)
    c13, d13, c2, d2 = [], [], [], []
    for _ in range(e):
        a, b = mb.q2_0_split(mb.quantize_q2_0(torch.randn(2 * i, h, generator=g) * 0.02))
        c13.append(a)
        d13.append(b)
        a, b = mb.q2_0_split(mb.quantize_q2_0(torch.randn(h, i, generator=g) * 0.02))
        c2.append(a)
        d2.append(b)
    return [torch.stack(t) for t in (c13, d13, c2, d2)], g


def test_minus_one_slot_with_nonzero_weight_contributes_nothing(monkeypatch):
    """Mutant C6 of the review: an EP/padding slot -1 must add nothing even when its routing weight is not 0."""
    from flliper.srt.layers.moe import formhp_mtp_q2_moe as q2

    args, g = _q2_args(2, 128, 64, 11)
    x = torch.randn(2, 128, generator=g).to(torch.bfloat16)
    ids = torch.tensor([[0, -1], [1, -1]], dtype=torch.int32)
    w_pad = torch.tensor([[0.6, 0.9], [0.5, 0.7]])
    w_zero = torch.tensor([[0.6, 0.0], [0.5, 0.0]])
    ref = q2.q2_0_moe_reference(x, *args, w_pad, ids)
    assert torch.equal(ref, q2.q2_0_moe_reference(x, *args, w_zero, ids))
    pytest.importorskip("triton")
    monkeypatch.setenv("TRITON_INTERPRET", "1")
    try:
        got = q2.q2_0_moe(x, *args, w_pad, ids)
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"triton interpreter unavailable: {type(exc).__name__}: {exc}")
    assert torch.allclose(got.float(), ref.float(), rtol=1e-2, atol=1e-2 * float(ref.float().abs().max()))


def test_q2_kernel_real_dims_interpreter(monkeypatch):
    pytest.importorskip("triton")
    monkeypatch.setenv("TRITON_INTERPRET", "1")
    from flliper.srt.layers.moe import formhp_mtp_q2_moe as q2

    assert q2.kernel_ok()
    args, g = _q2_args(3, 2560, 640, 5)
    x = torch.randn(2, 2560, generator=g).to(torch.bfloat16)
    ids = torch.tensor([[2, 0, -1], [1, 1, 2]], dtype=torch.int32)
    wts = torch.tensor([[0.5, 0.3, 0.2], [0.4, 0.4, 0.2]])
    try:
        got = q2.q2_0_moe(x, *args, wts, ids)
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"triton interpreter unavailable: {type(exc).__name__}: {exc}")
    ref = q2.q2_0_moe_reference(x, *args, wts, ids)
    assert torch.allclose(got.float(), ref.float(), rtol=1e-2, atol=1e-2 * float(ref.float().abs().max()))
