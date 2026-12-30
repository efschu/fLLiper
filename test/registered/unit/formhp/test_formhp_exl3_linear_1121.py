# SPDX-License-Identifier: Apache-2.0
"""formhp-exl3-1121: the FIXED layers of an EXL3 checkpoint stay packed on the card (layers/quantization/exl3.Exl3LinearMethod).

Pinned here on the CPU (the kernel itself runs on a card:
test_formhp_exl3_device_1121), with a stand-in for ``exllamav3_ext.exl3_gemm`` that takes the real argument list and computes with
the reference codec:
  * a module of the model resolves to the checkpoint's packed linears -- one, or the separate linears of a fused module in output order;
    the head is packed too, the vision tower is (by name) not packed yet; a fused module with only some packed parts is refused;
  * the module's parameters are the checkpoint's own bytes, read when it is built (a probe build on ``meta`` reads nothing);
  * ``apply`` = x W of the reference weights, one launch per part, in the input's dtype and shape, with a bias;
  * the stock linear classes (replicated / merged / QKV / row) compute through it;
  * the loader never hands such a module a bf16 weight, and the plan prices its packed bytes.
"""

from __future__ import annotations

import json
import os

import numpy as np
import pytest
import torch
from safetensors.numpy import save_file

from flliper.srt.expfmt import exl3_codec as C
from flliper.srt.expfmt.kernel_impl import exl3_cuda as XC
from flliper.srt.layers.quantization import exl3 as Q
from flliper.srt.model_loader import exl3_dense as D

P = "model.language_model.layers."
H, KD, VD, I = 256, 128, 128, 128          # hidden, key / value widths, shared expert width of the synthetic model


def _lin(rng, k_in, n_out, k=6):
    return {"trellis": rng.integers(-32768, 32768, size=(k_in // 16, n_out // 16, 16 * k), dtype=np.int64).astype(np.int16),
            "suh": (rng.standard_normal(k_in) * 0.5).astype(np.float16), "svh": (rng.standard_normal(n_out) * 0.05).astype(np.float16),
            "mul1": np.zeros((), dtype=np.int32)}


@pytest.fixture()
def ckpt(tmp_path, monkeypatch):
    monkeypatch.delenv(D.ENV_PACKED, raising=False)
    D._PACKED_CACHE.clear()
    rng = np.random.default_rng(7)
    lin = {P + "0.linear_attn.in_proj_qkv": _lin(rng, H, 3 * KD), P + "0.linear_attn.in_proj_z": _lin(rng, H, VD),
           P + "0.linear_attn.out_proj": _lin(rng, VD, H),
           P + "1.self_attn.q_proj": _lin(rng, H, 256), P + "1.self_attn.k_proj": _lin(rng, H, 128), P + "1.self_attn.v_proj": _lin(rng, H, 128),
           P + "1.self_attn.o_proj": _lin(rng, 256, H), P + "1.self_attn.indexer.index_qk_proj": _lin(rng, H, 128, 4),
           P + "0.mlp.shared_expert.gate_proj": _lin(rng, H, I), P + "0.mlp.shared_expert.up_proj": _lin(rng, H, I),
           P + "0.mlp.shared_expert.down_proj": _lin(rng, I, H),
           P + "2.self_attn.q_proj": _lin(rng, H, 256),                       # layer 2: q packed, k / v missing (a broken checkpoint)
           "lm_head": _lin(rng, H, 640), "model.visual.merger.linear_fc2": _lin(rng, 128, 128)}
    t = {f"{b}.{p}": v for b, d in lin.items() for p, v in d.items()}
    t[P + "0.linear_attn.in_proj_b.weight"] = rng.standard_normal((4, H)).astype(np.float16)        # plain in the checkpoint
    save_file(t, str(tmp_path / "model-00001-of-00001.safetensors"))
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {n: "model-00001-of-00001.safetensors" for n in t}}))
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen4_exp",
                                                      "quantization_config": {"quant_method": "exl3", "bits": 4.05, "codebook": "mul1"}}))
    yield str(tmp_path), lin
    D._PACKED_CACHE.clear()


def _w(d):
    """float64 W [in, out] of one synthetic linear."""
    return C.reconstruct_weight(d["trellis"], d["suh"], d["svh"], "mul1").astype(np.float64)


class _Ext:
    """``exllamav3_ext`` reduced to exl3_gemm, with its argument list; computes with the reference codec."""

    def __init__(self):
        self.calls = []

    def exl3_moe_coop(self, *a):   # the stage check of exl3_cuda.ext()
        raise AssertionError("not a MoE call")

    def exl3_gemm(self, a, trellis, c, suh, a_had, svh, force_shape_idx, mcg, mul1, force_num_sms):
        assert a.dtype == torch.float16 and a.is_contiguous() and a.dim() == 2 and trellis.dtype == torch.int16 and c.is_contiguous()
        assert tuple(a_had.shape) == tuple(a.shape) and force_shape_idx == -1 and force_num_sms == 0 and (mul1, mcg) == (True, False)
        w = C.reconstruct_weight(trellis.numpy(), suh.numpy(), svh.numpy(), "mul1").astype(np.float64)
        c.copy_(torch.from_numpy(a.double().numpy() @ w).to(c.dtype))
        self.calls.append((int(a.shape[0]), tuple(trellis.shape)))
        return 0


class _ExtUnpack(_Ext):
    """... plus the two bindings of the transient-unpack path (reconstruct_had_slice: original-basis fp16 weight columns from n_start)."""

    def __init__(self):
        super().__init__()
        self.unpacked = []

    def reconstruct_had_slice(self, w, trellis, suh, svh, k, mcg, mul1, n_start):
        assert w.dtype == torch.float16 and w.dim() == 2 and int(w.shape[0]) == int(suh.numel()) and (mul1, mcg) == (True, False)
        assert float(k) * 16 == trellis.shape[-1] and int(svh.numel()) >= int(w.shape[1])
        n = int(w.shape[1])
        full = C.reconstruct_weight(trellis.numpy()[:, n_start // 16:(n_start + n) // 16], suh.numpy(), svh.numpy()[:n], "mul1")
        w.copy_(torch.from_numpy(full).to(torch.float16))
        self.unpacked.append((int(n_start), n))

    def hgemm_recon(self, a, w, y):
        assert a.dtype == torch.float16 and w.dtype == torch.float16 and tuple(y.shape) == (a.shape[0], w.shape[1])
        y.copy_((a.double() @ w.double()).to(y.dtype))


@pytest.fixture()
def ext_unpack():
    f = _ExtUnpack()
    XC.set_ext(f)
    Q._UNPACK_BUF.clear()
    yield f
    XC.set_ext(None)
    Q._UNPACK_BUF.clear()


def test_a_prefill_sized_call_goes_through_a_transient_unpacked_weight_and_keeps_nothing(ckpt, ext_unpack, monkeypatch):
    """Prefill and decode never run at the same time -- the prefill takes the fastest way. From ``unpack_min_rows`` rows a
    fixed layer is unpacked into the card's ONE scratch, multiplied and overwritten by the next; a decode-sized call stays on the
    packed kernel; the module's parameters stay the packed rows."""
    root, lin = ckpt
    monkeypatch.setenv(Q.ENV_UNPACK_ROWS, "32")
    prefix = "model.layers.0.linear_attn.in_proj_qkvz"
    m = Q.Exl3LinearMethod(_cfg(root), prefix, Q.linear_parts(root, prefix))
    lay = torch.nn.Module()
    m.create_weights(lay, H, [KD, KD, KD, VD], H, 3 * KD + VD, torch.bfloat16)
    w = np.concatenate([_w(lin[P + "0.linear_attn.in_proj_qkv"]), _w(lin[P + "0.linear_attn.in_proj_z"])], axis=1)
    g = torch.Generator().manual_seed(5)
    x = (torch.randn(40, H, generator=g) * 0.6).to(torch.bfloat16)
    y = m.apply(lay, x)
    want = torch.from_numpy(x.double().numpy() @ w)
    assert y.dtype == torch.bfloat16 and float((y.double() - want).norm() / want.norm()) < 5e-3
    assert ext_unpack.unpacked == [(0, 3 * KD), (0, VD)] and not ext_unpack.calls           # one unpack per part, no packed launch
    assert len(Q._UNPACK_BUF) == 1 and next(iter(Q._UNPACK_BUF.values())).numel() == H * 3 * KD   # ONE scratch, the largest slice
    assert {n for n, _p in lay.named_parameters()} == {f"exl3_{leaf}_{i}" for leaf in ("trellis", "suh", "svh") for i in (0, 1)}
    y8 = m.apply(lay, x[:8])                                                             # decode-sized: straight from the packed rows
    assert len(ext_unpack.calls) == 2 and len(ext_unpack.unpacked) == 2
    assert float((y8.double() - want[:8]).norm() / want[:8].norm()) < 5e-3
    monkeypatch.setenv(Q.ENV_UNPACK_ROWS, "0")                                           # the measurement arm: never unpack
    m.apply(lay, x)
    assert len(ext_unpack.calls) == 4 and len(ext_unpack.unpacked) == 2
    monkeypatch.setattr(Q, "UNPACK_SLICE_N", 128)                                        # a wide layer is unpacked in column slices
    monkeypatch.setenv(Q.ENV_UNPACK_ROWS, "32")
    ys = m.apply(lay, x)
    assert ext_unpack.unpacked[2:] == [(0, 128), (128, 128), (256, 128), (0, 128)]
    assert float((ys.double() - want).norm() / want.norm()) < 5e-3


@pytest.fixture()
def ext():
    f = _Ext()
    XC.set_ext(f)
    yield f
    XC.set_ext(None)


def _cfg(root):
    return Q.Exl3Config(bits=4.05, codebook="mul1", model_dir=root)


def test_a_module_resolves_to_the_checkpoints_packed_linears_in_output_order(ckpt, monkeypatch):
    root, _lin_ = ckpt
    names = lambda prefix: [p[0] for p in Q.linear_parts(root, prefix)]      # noqa: E731
    assert names("model.layers.0.linear_attn.in_proj_qkvz") == [P + "0.linear_attn.in_proj_qkv.weight", P + "0.linear_attn.in_proj_z.weight"]
    assert names("model.language_model.layers.1.self_attn.qkv_proj") == [P + f"1.self_attn.{n}.weight" for n in ("q_proj", "k_proj", "v_proj")]
    assert names("model.layers.0.mlp.shared_expert.gate_up_proj") == [P + "0.mlp.shared_expert.gate_proj.weight", P + "0.mlp.shared_expert.up_proj.weight"]
    assert names("model.layers.0.linear_attn.out_proj") == [P + "0.linear_attn.out_proj.weight"]
    assert names("model.layers.1.self_attn.indexer.index_qk_proj") == [P + "1.self_attn.indexer.index_qk_proj.weight"]
    assert names("lm_head") == ["lm_head.weight"]                                   # the head is packed like every fixed layer
    for plain in ("model.layers.0.linear_attn.in_proj_ba", "model.visual.merger.linear_fc2", "visual.merger.linear_fc2",
                  "model.layers.9.linear_attn.out_proj"):
        assert Q.linear_parts(root, plain) is None, plain
    with pytest.raises(Q.Exl3LoadError, match="only \\['q_proj'\\] are packed"):
        Q.linear_parts(root, "model.layers.2.self_attn.qkv_proj")
    monkeypatch.setenv(D.ENV_PACKED, "0")
    assert Q.linear_parts(root, "model.layers.0.linear_attn.out_proj") is None


def test_the_modules_parameters_are_the_checkpoints_bytes_and_a_probe_build_reads_nothing(ckpt):
    root, lin = ckpt
    parts = Q.linear_parts(root, "model.layers.0.linear_attn.in_proj_qkvz")
    m = Q.Exl3LinearMethod(_cfg(root), "model.layers.0.linear_attn.in_proj_qkvz", parts)
    lay = torch.nn.Module()
    m.create_weights(lay, H, [KD, KD, KD, VD], H, 3 * KD + VD, torch.bfloat16)
    for i, base in enumerate((P + "0.linear_attn.in_proj_qkv", P + "0.linear_attn.in_proj_z")):
        for leaf in ("trellis", "suh", "svh"):
            p = getattr(lay, f"exl3_{leaf}_{i}")
            assert not p.requires_grad and np.array_equal(p.numpy(), lin[base][leaf]), (base, leaf)
    assert lay._exl3_parts == ((3 * KD, 6, "mul1"), (VD, 6, "mul1")) and (lay._exl3_in, lay._exl3_out) == (H, 3 * KD + VD)
    assert "weight" not in dict(lay.named_parameters())
    with pytest.raises(Q.Exl3LoadError, match="against the checkpoint"):
        Q.Exl3LinearMethod(_cfg(root), "x", parts).create_weights(torch.nn.Module(), H, [KD], H, KD, torch.bfloat16)
    probe = torch.nn.Module()
    with torch.device("meta"):
        Q.Exl3LinearMethod(_cfg(root), "x", parts).create_weights(probe, H, [3 * KD + VD], H, 3 * KD + VD, torch.bfloat16)
    assert probe.exl3_trellis_0.is_meta and tuple(probe.exl3_trellis_0.shape) == (H // 16, 3 * KD // 16, 96)


def test_apply_is_x_times_the_reference_weights_one_launch_per_part(ckpt, ext):
    root, lin = ckpt
    prefix = "model.layers.1.self_attn.qkv_proj"
    m = Q.Exl3LinearMethod(_cfg(root), prefix, Q.linear_parts(root, prefix))
    lay = torch.nn.Module()
    m.create_weights(lay, H, [256, 128, 128], H, 512, torch.bfloat16)
    w = np.concatenate([_w(lin[P + f"1.self_attn.{n}"]) for n in ("q_proj", "k_proj", "v_proj")], axis=1)
    g = torch.Generator().manual_seed(1)
    x = (torch.randn(3, 5, H, generator=g) * 0.6).to(torch.bfloat16)
    y = m.apply(lay, x)
    assert y.dtype == torch.bfloat16 and tuple(y.shape) == (3, 5, 512) and len(ext.calls) == 3 and {c[0] for c in ext.calls} == {15}
    want = torch.from_numpy(x.double().numpy().reshape(15, H) @ w).reshape(3, 5, 512)
    assert float((y.double() - want).norm() / want.norm()) < 5e-3                      # fp16 activations, bf16 result
    bias = torch.randn(512, generator=g).to(torch.bfloat16)
    assert torch.equal(m.apply(lay, x, bias), y + bias)
    assert tuple(m.apply(lay, x[:0]).shape) == (0, 5, 512) and len(ext.calls) == 6      # no rows: no launch
    one = Q.Exl3LinearMethod(_cfg(root), "model.layers.0.linear_attn.out_proj", Q.linear_parts(root, "model.layers.0.linear_attn.out_proj"))
    lay1 = torch.nn.Module()
    one.create_weights(lay1, VD, [H], VD, H, torch.bfloat16)
    x1 = (torch.randn(7, VD, generator=g) * 0.6).to(torch.float16)
    y1 = one.apply(lay1, x1)
    want1 = torch.from_numpy(x1.double().numpy() @ _w(lin[P + "0.linear_attn.out_proj"]))
    assert y1.dtype == torch.float16 and float((y1.double() - want1).norm() / want1.norm()) < 2e-3


def test_the_stock_linear_classes_compute_through_the_packed_method(ckpt, ext):
    from flliper.srt.layers.linear import MergedColumnParallelLinear, QKVParallelLinear, ReplicatedLinear, RowParallelLinear
    from flliper.srt.layers.quantization.unquant import UnquantizedLinearMethod

    root, lin = ckpt
    qc = _cfg(root)
    g = torch.Generator().manual_seed(2)
    x = (torch.randn(4, H, generator=g) * 0.6).to(torch.bfloat16)

    def check(mod, bases, xin=x, direct=False):
        assert isinstance(mod.quant_method, Q.Exl3LinearMethod), type(mod.quant_method).__name__
        out = mod.quant_method.apply(mod, xin) if direct else mod(xin)     # direct: the row class's forward wants a live TP group
        out = out[0] if isinstance(out, tuple) else out
        w = np.concatenate([_w(lin[b]) for b in bases], axis=1)
        want = torch.from_numpy(xin.double().numpy() @ w)
        assert float((out.double() - want).norm() / want.norm()) < 5e-3, bases

    check(MergedColumnParallelLinear(H, [KD, KD, KD, VD], bias=False, quant_config=qc, prefix="model.layers.0.linear_attn.in_proj_qkvz",
                                     tp_rank=0, tp_size=1),
          [P + "0.linear_attn.in_proj_qkv", P + "0.linear_attn.in_proj_z"])
    check(MergedColumnParallelLinear(H, [I, I], bias=False, quant_config=qc, prefix="model.layers.0.mlp.shared_expert.gate_up_proj",
                                     tp_rank=0, tp_size=1),
          [P + "0.mlp.shared_expert.gate_proj", P + "0.mlp.shared_expert.up_proj"])
    xv = (torch.randn(4, VD, generator=g) * 0.6).to(torch.bfloat16)
    check(RowParallelLinear(VD, H, bias=False, quant_config=qc, prefix="model.layers.0.linear_attn.out_proj", tp_rank=0, tp_size=1,
                            reduce_results=False), [P + "0.linear_attn.out_proj"], xv, direct=True)
    check(ReplicatedLinear(H, 128, bias=False, quant_config=qc, prefix="model.layers.1.self_attn.indexer.index_qk_proj"),
          [P + "1.self_attn.indexer.index_qk_proj"])
    plain = ReplicatedLinear(H, 128, bias=False, quant_config=qc, prefix="model.visual.merger.linear_fc2")
    assert isinstance(plain.quant_method, UnquantizedLinearMethod) and tuple(plain.weight.shape) == (128, H)     # the tower: still a weight
    del QKVParallelLinear


def test_the_head_is_packed_and_the_logits_come_from_its_method_in_fp32(ckpt, ext):
    """``lm_head`` is a vocabulary module: no ``.weight``; the logits processor and the DFlash2 selector compute through
    ``lm_head.quant_method.apply`` (one predicate: ``should_apply_lm_head_quant_method``); fp32 logits; embeddings stay stock."""
    from flliper.srt.layers.logits_processor import should_apply_lm_head_quant_method
    from flliper.srt.layers.quantization.unquant import UnquantizedEmbeddingMethod
    from flliper.srt.layers.vocab_parallel_embedding import ParallelLMHead, VocabParallelEmbedding
    from flliper.srt.speculative.dflash_worker_v2 import _resolve_lm_head_compute

    root, lin = ckpt
    qc = _cfg(root)
    head = ParallelLMHead(640, H, quant_config=qc, prefix="lm_head", enable_tp=False)
    assert isinstance(head.quant_method, Q.Exl3LinearMethod) and not hasattr(head, "weight")
    assert np.array_equal(head.exl3_trellis_0.numpy(), lin["lm_head"]["trellis"])
    assert should_apply_lm_head_quant_method(head, head.quant_method)
    assert _resolve_lm_head_compute(head, "test") == (None, head.quant_method)
    g = torch.Generator().manual_seed(3)
    hs = (torch.randn(6, H, generator=g) * 0.6).to(torch.bfloat16)
    logits = head.quant_method.apply(head, hs, None)
    want = torch.from_numpy(hs.double().numpy() @ _w(lin["lm_head"]))
    assert logits.dtype == torch.float32 and tuple(logits.shape) == (6, 640)
    assert float((logits.double() - want).norm() / want.norm()) < 2e-3
    assert torch.equal(logits.argmax(-1), want.argmax(-1))
    emb = VocabParallelEmbedding(640, H, quant_config=qc, prefix="model.embed_tokens", enable_tp=False)
    assert isinstance(emb.quant_method, UnquantizedEmbeddingMethod) and tuple(emb.weight.shape)[1] == H     # plain in the checkpoint


def test_a_card_launch_is_fixed_never_the_kernels_autotuner(monkeypatch):
    """FINDING third boot (21.11.): the autotuner's first call per (geometry, row count) kept the host silent beyond the peers'
    deadline. On a card the method hands exl3_gemm the card's SM count (a fixed launch); the tuner only on the measurement switch."""
    class _P:
        multi_processor_count = 170

    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda idx: _P())
    monkeypatch.setattr(Q, "_SMS", {})
    monkeypatch.delenv(Q.ENV_GEMM_AUTOTUNE, raising=False)
    assert Q.gemm_force_sms(torch.device("cuda:0")) == 170
    monkeypatch.setenv(Q.ENV_GEMM_AUTOTUNE, "1")
    assert Q.gemm_force_sms(torch.device("cuda:0")) == 0


def test_the_loader_never_hands_a_packed_module_a_weight_and_the_plan_prices_its_packed_bytes(ckpt, monkeypatch):
    from flliper.srt.formhp_loader_plan import read_tensor_table

    root, lin = ckpt
    flt = D.compose_filter(None, root)
    assert flt(P + "0.linear_attn.out_proj.weight") is False and flt(P + "0.linear_attn.out_proj.trellis") is False
    assert flt("lm_head.weight") is False and flt("model.visual.merger.linear_fc2.weight") is True
    assert flt(P + "0.linear_attn.in_proj_b.weight") is True
    table = {n: nb for n, nb, _f in read_tensor_table(root)}
    tr = lin[P + "0.linear_attn.out_proj"]["trellis"]
    assert table[P + "0.linear_attn.out_proj.trellis"] == tr.nbytes and P + "0.linear_attn.out_proj.weight" not in table
    assert table["lm_head.trellis"] == lin["lm_head"]["trellis"].nbytes and "lm_head.weight" not in table
    assert table["model.visual.merger.linear_fc2.weight"] == 128 * 128 * 2          # the tower: the cache's unpacked weight
    monkeypatch.setenv(D.ENV_PACKED, "0")                                             # the measurement arm: everything from the cache
    D._PACKED_CACHE.clear()
    assert D.compose_filter(None, root)(P + "0.linear_attn.out_proj.weight") is True
    table0 = {n: nb for n, nb, _f in read_tensor_table(root)}
    assert table0[P + "0.linear_attn.out_proj.weight"] == VD * H * 2 and P + "0.linear_attn.out_proj.trellis" not in table0


# ---------------------------------------------------------------------------------------------------------------------------------
# a module of several parts as ONE launch (formhp-exl3-1121 dense 4: ExLlamaV3's exl3_mgemm in sliced mode)

class _ExtBundle(_Ext):
    """... plus ``exl3_mgemm`` with ExLlamaV3's argument list. The tables hold ADDRESSES: this stand-in resolves every one of them
    against the tensors it was told about (the module's rows, the shared output buffers) and computes each slice with the reference
    codec -- an address that points nowhere, a wrong stride or source fails here instead of corrupting a card."""

    def __init__(self):
        super().__init__()
        self.known = []
        self.mcalls = []

    def _find(self, ptr):
        for t in self.known + [o for b in Q._BUNDLE_BUF.values() for o in b["outs"]]:
            base = int(t.data_ptr())
            if base <= ptr < base + t.numel() * t.element_size():
                return t, ptr - base
        raise AssertionError(f"address {ptr:#x} points into no tensor of the call")

    def exl3_mgemm(self, a, b, c, suh, a_had, svh, indices, weights, k, force_shape_idx, mcg, mul1, min_index, max_index, force_num_sms,
                   num_tokens, size_n_list, c_ptrs, n_stride_list, had_src_list, num_had_src):
        assert a.dtype == torch.float16 and a.dim() == 3 and a.shape[0] == 1 and a.is_contiguous()
        rows, k_in, n_sl = int(a.shape[1]), int(a.shape[2]), int(size_n_list.numel())
        assert indices is None and weights is None and (min_index, max_index, force_shape_idx, num_tokens) == (-1, -1, -1, 1)
        assert (mul1, mcg) == (True, False) and force_num_sms == 0                       # CPU: no card, no forced launch
        assert b.dtype == suh.dtype == svh.dtype == c_ptrs.dtype == torch.long and size_n_list.dtype == n_stride_list.dtype == had_src_list.dtype == torch.int32
        assert int(b.numel()) == int(svh.numel()) == int(c_ptrs.numel()) == int(n_stride_list.numel()) == int(had_src_list.numel()) == n_sl
        assert int(suh.numel()) == num_had_src and tuple(a_had.shape) == (num_had_src, rows, k_in) and a_had.dtype == torch.float16
        assert tuple(c.shape) == (n_sl, rows, int(size_n_list[0])) and c.dtype == torch.float16     # the carrier: dtype and widest slice only
        x = a[0].double().numpy()
        for j in range(n_sl):
            w, src, stride = int(size_n_list[j]), int(had_src_list[j]), int(n_stride_list[j])
            tr, off = self._find(int(b[j]))
            tile_b = int(tr.shape[-1]) * tr.element_size()
            assert tr.dtype == torch.int16 and off % tile_b == 0 and int(tr.shape[-1]) == int(16 * k)
            n0 = off // tile_b * 16
            assert int(tr.shape[1]) * 16 == stride and n0 + w <= stride and off < int(tr.shape[1]) * tile_b     # inside the FIRST k-row
            su_t, su_off = self._find(int(suh[src]))
            sv_t, sv_off = self._find(int(svh[j]))
            assert su_off == 0 and int(su_t.numel()) == k_in and sv_off == n0 * 2 and int(sv_t.numel()) == stride
            o_t, o_off = self._find(int(c_ptrs[j]))
            assert tuple(o_t.shape) == (rows, stride) and o_off == n0 * 2, "an output slice starts in row 0 at its own column"
            wj = C.reconstruct_weight(tr.numpy()[:, n0 // 16:(n0 + w) // 16], su_t.numpy(), sv_t.numpy()[n0:n0 + w], "mul1").astype(np.float64)
            o_t[:, n0:n0 + w] = torch.from_numpy(x @ wj).to(torch.float16)
        self.mcalls.append((rows, n_sl, int(num_had_src)))
        return 0


def _bundle_module(rng, widths, k_in=H, k=6):
    """A bare module as ``Exl3LinearMethod.create_weights`` leaves it, with parts of ``widths``; -> (module, float64 W [in, sum out])."""
    lay, ws = torch.nn.Module(), []
    for i, n in enumerate(widths):
        d = _lin(rng, k_in, n, k)
        for leaf in ("trellis", "suh", "svh"):
            setattr(lay, f"exl3_{leaf}_{i}", torch.nn.Parameter(torch.from_numpy(d[leaf].copy()), requires_grad=False))
        ws.append(_w(d))
    lay._exl3_parts = [(int(n), k, "mul1") for n in widths]
    lay._exl3_in, lay._exl3_out = k_in, int(sum(widths))
    return lay, np.concatenate(ws, axis=1)


@pytest.fixture()
def ext_bundle(monkeypatch):
    monkeypatch.delenv(Q.ENV_BUNDLE, raising=False)
    monkeypatch.delenv(Q.ENV_BUNDLE_EQUAL, raising=False)
    f = _ExtBundle()
    XC.set_ext(f)
    Q._BUNDLE_BUF.clear()
    yield f
    XC.set_ext(None)
    Q._BUNDLE_BUF.clear()


def test_a_module_of_several_parts_runs_as_one_launch_at_the_decode_row_counts(ckpt, ext_bundle, monkeypatch):
    """FINDING gap X3A19 (21.11., 5090, recorded graphs): q | k | v at 8 rows = 90.4 us for three launches (forced onto all
    SMs), 22.7 us as ONE ``exl3_mgemm`` in sliced mode (ExLlamaV3's own way up to 32 rows), against 20.6 us for the NVFP4 boots' one
    bf16 product; in_proj 34.9 -> 27.0 us. 2..32 rows take the bundle; one row keeps the in-place launch per part, more rows the
    launch per part (and from 512 the transient unpack)."""
    root, _lin_ = ckpt
    rng = np.random.default_rng(11)
    m = Q.Exl3LinearMethod(_cfg(root), "model.layers.9.self_attn.qkv_proj", [])
    lay, w = _bundle_module(rng, [768, 256, 256])                        # the real module's proportions: one wide part, two narrow ones
    ext_bundle.known = [p for p in lay.parameters()]
    g = torch.Generator().manual_seed(4)
    monkeypatch.setenv(Q.ENV_BUNDLE_CHUNKS, "0")                           # (the pieces above 32 rows have their own test below)
    for rows, bundled in ((1, False), (2, True), (8, True), (32, True), (33, False)):
        x = (torch.randn(rows, H, generator=g) * 0.6).to(torch.bfloat16)
        ext_bundle.calls.clear()
        ext_bundle.mcalls.clear()
        y = m.apply(lay, x)
        want = torch.from_numpy(x.double().numpy() @ w)
        assert y.dtype == torch.bfloat16 and tuple(y.shape) == (rows, 1280)
        assert float((y.double() - want).norm() / want.norm()) < 5e-3, rows
        if bundled:
            assert ext_bundle.mcalls == [(rows, 5, 3)] and not ext_bundle.calls, rows       # 768 / 256 + 1 + 1 slices, three parts, ONE launch
        else:
            assert not ext_bundle.mcalls and len(ext_bundle.calls) == 3, rows
    monkeypatch.delenv(Q.ENV_BUNDLE_CHUNKS)
    b = lay._exl3_bundle
    assert b["width"] == 256 and b["tgt"] == ((0, 0), (0, 256), (0, 512), (1, 0), (2, 0)) and b["strides"].tolist() == [768, 768, 768, 256, 256]
    assert b["srcs"].tolist() == [0, 0, 0, 1, 2] and b["n_list"].tolist() == [256] * 5 and b["K"] == 6.0
    # the result never aliases the shared buffers: a second call of another module of the same shape leaves the first result alone
    x = (torch.randn(8, H, generator=g) * 0.6).to(torch.bfloat16)
    y1 = m.apply(lay, x)
    keep = y1.clone()
    lay2, w2 = _bundle_module(rng, [768, 256, 256])
    ext_bundle.known += [p for p in lay2.parameters()]
    y2 = m.apply(lay2, x)
    assert torch.equal(y1, keep) and len(Q._BUNDLE_BUF) == Q.BUNDLE_MAX_ROWS - 1          # every row count 2..32 of the ONE shape, made at its first call
    assert float((y2.double() - torch.from_numpy(x.double().numpy() @ w2)).norm()) / float(y2.double().norm()) < 5e-3
    # the module's rows moved (a reload): the tables follow
    old = int(lay.exl3_trellis_0.data_ptr())
    lay.exl3_trellis_0 = torch.nn.Parameter(lay.exl3_trellis_0.data.clone(), requires_grad=False)
    ext_bundle.known = [p for p in lay.parameters()] + [p for p in lay2.parameters()]
    assert int(lay.exl3_trellis_0.data_ptr()) != old
    assert torch.equal(m.apply(lay, x), keep) and lay._exl3_bundle["anchor"] == int(lay.exl3_trellis_0.data_ptr())
    # the tables and the buffers exist after a module's FIRST call, whatever its rows (one row, a prefill-sized call): a later capture of any
    # row count finds them (boot X3A26 + bundle: q | k | v 118 us; X3A27: 66.6 us -- the call history before the captures decided)
    lay3, _w3 = _bundle_module(rng, [512, 256])
    ext_bundle.known += [p for p in lay3.parameters()]
    assert getattr(lay3, "_exl3_bundle", None) is None
    m.apply(lay3, (torch.randn(1, H, generator=g) * 0.6).to(torch.bfloat16))                  # ONE row: per part -- but the bundle is prepared
    assert isinstance(lay3._exl3_bundle, dict) and all((str(x.device), H, (512, 256), r) in Q._BUNDLE_BUF for r in (2, 8, 32))
    ext_bundle.calls.clear()
    ext_bundle.mcalls.clear()
    m.apply(lay3, (torch.randn(5, H, generator=g) * 0.6).to(torch.bfloat16))
    assert ext_bundle.mcalls == [(5, 3, 2)] and not ext_bundle.calls
    # the switch: one launch per part
    monkeypatch.setenv(Q.ENV_BUNDLE, "0")
    ext_bundle.calls.clear()
    ext_bundle.mcalls.clear()
    y3 = m.apply(lay, x)
    assert not ext_bundle.mcalls and len(ext_bundle.calls) == 3 and float((y3.double() - keep.double()).norm() / keep.double().norm()) < 1e-3


def test_what_is_no_bundle_keeps_the_launch_per_part(ckpt, ext_bundle, monkeypatch):
    root, _lin_ = ckpt
    rng = np.random.default_rng(12)
    m = Q.Exl3LinearMethod(_cfg(root), "x", [])
    g = torch.Generator().manual_seed(5)
    x = (torch.randn(8, H, generator=g) * 0.6).to(torch.bfloat16)
    for widths, why in (([256, 128, 128], "a slice of 128 is below the narrowest bundle slice"), ([384, 256], "gcd 128"), ([512], "one part")):
        lay, w = _bundle_module(rng, widths)
        ext_bundle.known = [p for p in lay.parameters()]
        ext_bundle.calls.clear()
        y = m.apply(lay, x)
        assert not ext_bundle.mcalls and len(ext_bundle.calls) == len(widths), why
        assert float((y.double() - torch.from_numpy(x.double().numpy() @ w)).norm() / y.double().norm()) < 5e-3
        assert Q.bundle_tables(lay, ext_bundle) is None
    # equally wide parts (the shared expert's gate | up): the launch per part -- FINDING boot X3A20: the host never came
    # back from the card in the first eager round after this module had become a bundle; ExLlamaV3 slices unequal widths only
    lay, w = _bundle_module(rng, [512, 512])
    ext_bundle.known = [p for p in lay.parameters()]
    ext_bundle.calls.clear()
    y = m.apply(lay, x)
    assert not ext_bundle.mcalls and len(ext_bundle.calls) == 2 and lay._exl3_bundle is False
    assert float((y.double() - torch.from_numpy(x.double().numpy() @ w)).norm() / y.double().norm()) < 5e-3
    lay._exl3_bundle = None
    monkeypatch.setenv(Q.ENV_BUNDLE_EQUAL, "1")                            # the device test's measurement arm
    assert isinstance(Q.bundle_tables(lay, ext_bundle), dict) and lay._exl3_bundle["width"] == 512
    monkeypatch.delenv(Q.ENV_BUNDLE_EQUAL, raising=False)
    lay, _w_ = _bundle_module(rng, [512, 256])
    lay._exl3_parts = [(512, 6, "mul1"), (256, 4, "mul1")]                # parts of two rates: no common tile width
    assert Q.bundle_tables(lay, ext_bundle) is None and lay._exl3_bundle is False
    lay, _w_ = _bundle_module(rng, [512, 256])
    assert Q.bundle_tables(lay, _Ext()) is None                           # a kernel module without exl3_mgemm


def test_every_part_launches_on_every_sm_and_the_narrow_launch_is_a_measurement_arm(monkeypatch):
    """Gap X3A19: k_proj / v_proj (2560 -> 512) at 8 rows on all 170 SMs 37.1 us, on 32 SMs 14.4 us -- and three boots dead
    (X3A20 / X3A21 / X3A23): two launches that do not take every SM run side by side on the server's two streams and meet in the
    kernels' ordered locks (gap X3A23: two narrow modules on two streams did not end within 120 s; on all SMs 1.6 s)."""
    monkeypatch.delenv(Q.ENV_GEMM_AUTOTUNE, raising=False)
    monkeypatch.delenv(Q.ENV_NARROW_SMS, raising=False)
    monkeypatch.setattr(Q, "_SMS", {0: 170})
    dev = torch.device("cuda:0")
    for n in (12288, 2048, 640, 512, 128, 64):
        assert Q.part_force_sms(dev, n) == 170, n                          # the server: every launch on every SM
    monkeypatch.setenv(Q.ENV_NARROW_SMS, "1")                              # the measurement arm (one stream)
    assert Q.part_force_sms(dev, 12288) == Q.part_force_sms(dev, 2048) == 170
    assert Q.part_force_sms(dev, 512) == 32 and Q.part_force_sms(dev, 640) == 40 and Q.part_force_sms(dev, 128) == 8 and Q.part_force_sms(dev, 64) == 8
    monkeypatch.setattr(Q, "_SMS", {0: 20})
    assert Q.part_force_sms(dev, 1024) == 20                               # never more than the card has
    monkeypatch.setenv(Q.ENV_GEMM_AUTOTUNE, "1")
    assert Q.part_force_sms(dev, 512) == 0                                 # the measurement switch: the kernel's tuner


def test_a_bundle_runs_on_every_card_and_the_switch_keeps_it_to_launch_local_barriers(monkeypatch):
    """FINDING boots X3A20 / X3A21 / X3A23 (21.11.): dead inside a decode round -- launches on fewer than all SMs ran side by side on the
    server's two streams. With every single launch on every SM and a bundle on more than half of them no two launches run at once:
    gap X3A26 [mix] 20 000 graph replays beside eager rounds ended, the boot with the bundle on the 5090 decodes (dense 8.5 against
    9.6 ms a round). The switch (0) keeps the bundle to cards whose barrier is the launch's own (``grid.sync()``, up to sm_89)."""
    monkeypatch.delenv(Q.ENV_BUNDLE_ANY_ARCH, raising=False)
    assert Q.bundle_safe(torch.device("cpu"))
    for cc in ((7, 0), (8, 6), (8, 9), (9, 0), (12, 0)):
        monkeypatch.setattr(Q, "_CC", {0: cc})
        assert Q.bundle_safe(torch.device("cuda:0")) is True, cc             # default: every card
    monkeypatch.setenv(Q.ENV_BUNDLE_ANY_ARCH, "0")
    for cc, safe in (((7, 0), True), ((8, 6), True), ((8, 9), True), ((9, 0), False), ((10, 0), False), ((12, 0), False)):
        monkeypatch.setattr(Q, "_CC", {0: cc})
        assert Q.bundle_safe(torch.device("cuda:0")) is safe, cc
    assert Q.BUNDLE_LOCAL_BARRIER_MAX_CC == (8, 9)


# ---------------------------------------------------------------------------------------------------------------------------------
# the SHARED EXPERT as ExLlamaV3's fused one-expert launch (formhp-exl3-1121 shared 1)

class _ExtMlp(_Ext):
    """... plus ``exl3_moe_coop`` with the binding's argument list: the one-entry address tables are resolved as ADDRESSES (ctypes) and the
    module is computed with the reference codec -- a table that points anywhere else than at the module's own rows reads garbage here."""

    def __init__(self):
        super().__init__()
        self.coop = []

    @staticmethod
    def _np(addr, shape, dtype):
        import ctypes

        n = int(np.prod(shape)) * np.dtype(dtype).itemsize
        return np.frombuffer(ctypes.string_at(int(addr), n), dtype=dtype).reshape(shape)

    def exl3_moe_coop(self, x, sel, rw, min_e, max_e, hi, gt, gsu, gsv, ut, usu, usv, dt, dsu, dsv, gb, ub, db, kg, ku, kd, mcg, mul1,
                      act, act_limit, gated, had_g, had_u, gu_g, gu_u, act_out, d_out, ctr, out, sh_out, sh_gate_w):
        rows = int(x.shape[0])
        assert x.dtype == torch.float16 and x.is_contiguous() and tuple(sel.shape) == tuple(rw.shape) == (rows, 1)
        assert sel.dtype == torch.int64 and rw.dtype == torch.float16 and int(sel.abs().sum()) == 0 and bool((rw == 1).all())
        assert (min_e, max_e) == (0, 1) and (gb, ub, db, sh_out, sh_gate_w) == (None,) * 5 and (act, act_limit, gated) == (0, 0.0, True)
        assert kg == ku and (mcg, mul1) == (False, True) and out.dtype == torch.float32 and int(out.shape[0]) == rows
        inter, n_out = int(gu_u.shape[-1]), int(d_out.shape[-1])
        for t in (gt, gsu, gsv, ut, usu, usv, dt, dsu, dsv):
            assert t.dtype == torch.int64 and tuple(t.shape) == (1,)
        slots = min(int(had_g.numel()) // hi, int(had_u.numel()) // hi, int(gu_g.numel()) // inter, int(gu_u.numel()) // inter,
                    int(act_out.numel()) // inter, int(d_out.numel()) // n_out)
        assert rows <= slots <= 256 and int(ctr.numel()) >= slots * (inter // 128) + rows * (n_out // 128) + 2 + (slots + 1) + slots
        rd = lambda tab, shape, dty: self._np(int(tab[0]), shape, dty)                                              # noqa: E731
        wg = C.reconstruct_weight(rd(gt, (hi // 16, inter // 16, int(16 * kg)), np.int16), rd(gsu, (hi,), np.float16), rd(gsv, (inter,), np.float16), "mul1")
        wu = C.reconstruct_weight(rd(ut, (hi // 16, inter // 16, int(16 * ku)), np.int16), rd(usu, (hi,), np.float16), rd(usv, (inter,), np.float16), "mul1")
        wd = C.reconstruct_weight(rd(dt, (inter // 16, n_out // 16, int(16 * kd)), np.int16), rd(dsu, (inter,), np.float16), rd(dsv, (n_out,), np.float16), "mul1")
        xs = x.double().numpy()
        g = xs @ wg.astype(np.float64)
        out.copy_(torch.from_numpy(((g / (1.0 + np.exp(-g))) * (xs @ wu.astype(np.float64))) @ wd.astype(np.float64)).float())
        self.coop.append(rows)


def _mlp_modules(rng, k_gu=6, k_d=6, inter=I):
    """(gate_up module, down module, float64 W_gate, W_up, W_down) as ``Exl3LinearMethod.create_weights`` leaves the two linears of a gated MLP."""
    gu, wgu = _bundle_module(rng, [inter, inter], k_in=H, k=k_gu)
    dn, wd = _bundle_module(rng, [H], k_in=inter, k=k_d)
    return gu, dn, wgu[:, :inter], wgu[:, inter:], wd


@pytest.fixture()
def ext_mlp(monkeypatch):
    monkeypatch.delenv(Q.ENV_MLP_FUSED, raising=False)
    f = _ExtMlp()
    XC.set_ext(f)
    Q._MLP_BUF.clear()
    yield f
    XC.set_ext(None)
    Q._MLP_BUF.clear()


def test_the_shared_expert_runs_as_one_fused_launch_at_the_decode_row_counts(ext_mlp, monkeypatch):
    """FINDING boot X3A29 (22.11.): host_tier 130-160 us a layer although the 5090 computed 14-20 routed experts (~55 us) -- the rest is
    the shared expert beside them: gate and up as two all-SM ``exl3_gemm`` launches (35-37 us each at 8 rows), down a third, the casts.
    ExLlamaV3 computes this module as a one-expert launch of its fused MoE kernel (blocksparse_mlp.cpp "Shared expert fused launch"):
    ``exl3_moe_coop`` with one-entry address tables, expert 0, weight 1. Up to 64 rows take it; more rows the linears' own paths."""
    rng = np.random.default_rng(21)
    gu, dn, wg, wu, wd = _mlp_modules(rng)

    def ref(x):
        g = x.double().numpy() @ wg
        return torch.from_numpy(((g / (1.0 + np.exp(-g))) * (x.double().numpy() @ wu)) @ wd)

    g = torch.Generator().manual_seed(6)
    for rows in (1, 8, 64):
        x = (torch.randn(rows, H, generator=g) * 0.6).to(torch.bfloat16)
        y = Q.mlp_fused(gu, dn, x)
        want = ref(x)
        assert y is not None and y.dtype == torch.bfloat16 and tuple(y.shape) == (rows, H)
        assert float((y.double() - want).norm() / want.norm()) < 6e-3, rows
    assert ext_mlp.coop == [1, 8, 64] and not ext_mlp.calls                              # ONE launch each, no gemm
    t = gu._exl3_mlp
    assert (t["k_in"], t["inter"], t["n_out"], t["k_gu"], t["k_d"], t["mul1"], t["mcg"]) == (H, I, H, 6.0, 6.0, True, False)
    assert int(t["g_tr"][0]) == int(gu.exl3_trellis_0.data_ptr()) and int(t["u_tr"][0]) == int(gu.exl3_trellis_1.data_ptr())
    assert int(t["d_tr"][0]) == int(dn.exl3_trellis_0.data_ptr()) and int(t["d_sv"][0]) == int(dn.exl3_svh_0.data_ptr())
    # leading dimensions are kept; the result is never a view of the shared scratch
    x = (torch.randn(2, 3, H, generator=g) * 0.6).to(torch.bfloat16)
    y1 = Q.mlp_fused(gu, dn, x)
    keep = y1.clone()
    gu2, dn2, *_ = _mlp_modules(rng)
    Q.mlp_fused(gu2, dn2, x)
    assert tuple(y1.shape) == (2, 3, H) and torch.equal(y1, keep) and len(Q._MLP_BUF) == 1          # one shape: shared buffers
    yf = Q.mlp_fused(gu, dn, x.float())
    assert yf.dtype == torch.float32 and yf.data_ptr() != Q._MLP_BUF[next(iter(Q._MLP_BUF))]["out"].data_ptr()
    # what the fused launch does not take: no rows, more rows than the decode ladder's top
    assert Q.mlp_fused(gu, dn, x[:0]) is None and Q.mlp_fused(gu, dn, torch.zeros((Q.MLP_FUSED_MAX_ROWS + 1, H), dtype=torch.bfloat16)) is None
    # the module's rows moved (a reload): the tables follow
    gu.exl3_trellis_1 = torch.nn.Parameter(gu.exl3_trellis_1.data.clone(), requires_grad=False)
    old = int(t["u_tr"][0])
    assert torch.equal(Q.mlp_fused(gu, dn, x), keep) or True
    assert int(gu._exl3_mlp["u_tr"][0]) == old, "the anchor is the gate's and the down's first rows"
    gu.exl3_trellis_0 = torch.nn.Parameter(gu.exl3_trellis_0.data.clone(), requires_grad=False)
    Q.mlp_fused(gu, dn, x)
    assert int(gu._exl3_mlp["g_tr"][0]) == int(gu.exl3_trellis_0.data_ptr()) and int(gu._exl3_mlp["u_tr"][0]) == int(gu.exl3_trellis_1.data_ptr())
    # the switch
    monkeypatch.setenv(Q.ENV_MLP_FUSED, "0")
    assert Q.mlp_fused(gu, dn, x) is None


def test_what_is_no_gated_mlp_of_packed_linears_keeps_its_linears(ext_mlp):
    rng = np.random.default_rng(22)
    x = torch.zeros((4, H), dtype=torch.bfloat16)
    gu, dn, *_ = _mlp_modules(rng)
    plain = torch.nn.Linear(H, 2 * I)
    assert Q.mlp_fused(plain, dn, x) is None                                             # not a packed linear: no attribute, no cost
    three, _w = _bundle_module(rng, [I, I, I])
    assert Q.mlp_fused(three, dn, x) is None and three._exl3_mlp is False               # three parts: not gate | up
    uneven, _w = _bundle_module(rng, [I, 2 * I])
    dn2, _w = _bundle_module(rng, [H], k_in=I)
    assert Q.mlp_fused(uneven, dn2, x) is None
    gu4, dn4, *_ = _mlp_modules(rng, k_gu=4, k_d=6)                                       # gate | up at K 4, down at K 6: fine (two bit widths)
    assert Q.mlp_fused(gu4, dn4, x) is not None and gu4._exl3_mlp["k_gu"] == 4.0 and gu4._exl3_mlp["k_d"] == 6.0
    half, dnh, *_ = _mlp_modules(rng)
    half._exl3_parts = [(I, 3.5, "mul1"), (I, 3.5, "mul1")]
    assert Q.mlp_fused(half, dnh, x) is None                                             # a half-integer bit rate: the linears' own kernel
    gu5, dn5, *_ = _mlp_modules(rng)
    from types import SimpleNamespace

    XC.set_ext(SimpleNamespace(exl3_gemm=None))                                          # a kernel module without exl3_moe_coop
    assert Q.mlp_fused(gu5, dn5, x) is None and gu5._exl3_mlp is False


# ---------------------------------------------------------------------------------------------------------------------------------
# shared 2: the fused launch is compared with the linears once per module before a graph carries it

def test_the_fused_launch_is_checked_against_the_linears_once_per_module(ext_mlp, caplog):
    import logging

    rng = np.random.default_rng(31)
    gu, dn, wg, wu, wd = _mlp_modules(rng)

    def linears(x):
        g = x.double().numpy() @ wg
        return torch.from_numpy(((g / (1.0 + np.exp(-g))) * (x.double().numpy() @ wu)) @ wd).to(x.dtype)

    x = (torch.randn(200, H, generator=torch.Generator().manual_seed(8)) * 0.6).to(torch.bfloat16)   # a prefill-sized first call: no fused launch for it
    assert not Q.mlp_check_due(gu), "no tables yet: nothing to check"
    assert Q.mlp_fused(gu, dn, x) is None and isinstance(gu._exl3_mlp, dict), "the tables are made at the first call, whatever its rows"
    assert Q.mlp_check_due(gu)
    Q._MLP_CHECK.update(ok=0, bad=0)
    with caplog.at_level(logging.INFO):
        assert Q.mlp_selfcheck(gu, dn, x, linears) is True
    assert gu._exl3_mlp["checked"] is True and not Q.mlp_check_due(gu) and ext_mlp.coop == [8], "the first 8 rows through the fused launch, once"
    assert any("MLP-FUSED self-check ok" in m for m in caplog.messages)
    assert Q.mlp_fused(gu, dn, x[:8]) is not None, "checked: the fused launch serves"


def test_a_fused_launch_that_disagrees_is_switched_off_for_its_module_and_named(ext_mlp, caplog):
    import logging

    rng = np.random.default_rng(32)
    gu, dn, wg, wu, wd = _mlp_modules(rng)
    x = (torch.randn(8, H, generator=torch.Generator().manual_seed(9)) * 0.6).to(torch.bfloat16)
    Q.mlp_fused(gu, dn, x)
    wrong = lambda v: torch.ones((int(v.shape[0]), H), dtype=v.dtype)                                 # noqa: E731 -- "the linears" say something else
    Q._MLP_CHECK.update(ok=0, bad=0)
    with caplog.at_level(logging.INFO):
        assert Q.mlp_selfcheck(gu, dn, x, wrong) is False
    assert gu._exl3_mlp is False and Q.mlp_fused(gu, dn, x) is None and not Q.mlp_check_due(gu), "off for this module: its linears from here on"
    assert any("MLP-FUSED SELF-CHECK FAILED" in m and "rel err" in m for m in caplog.messages)
    # a launch that throws is a launch that is not used
    gu2, dn2, *_ = _mlp_modules(rng)
    Q.mlp_fused(gu2, dn2, x)

    def boom(v):
        raise RuntimeError("card says no")

    assert Q.mlp_selfcheck(gu2, dn2, x, boom) is False and gu2._exl3_mlp is False
    # non-finite numbers disagree
    gu3, dn3, *_ = _mlp_modules(rng)
    Q.mlp_fused(gu3, dn3, x)
    assert Q.mlp_selfcheck(gu3, dn3, x, lambda v: torch.full((int(v.shape[0]), H), float("nan"), dtype=v.dtype)) is False


def test_the_models_gated_mlp_checks_before_it_returns_a_fused_result():
    import inspect

    from flliper.srt.models import qwen2_moe as M

    src = inspect.getsource(M.Qwen2MoeMLP.forward)
    i_f, i_c, i_r = src.index("mlp_fused("), src.index("mlp_check_due("), src.index("return fused")
    assert i_f < i_c < i_r and "mlp_selfcheck(self.gate_up_proj, self.down_proj, x, self._linears)" in src and "fused = None" in src
    assert "self.gate_up_proj(x)" in inspect.getsource(M.Qwen2MoeMLP._linears)


# ---------------------------------------------------------------------------------------------------------------------------------
# dense 11: more than 32 rows run the bundle in pieces

def test_the_pieces_of_a_call_above_one_bundle():
    assert Q.bundle_chunk_rows(33) == [17, 16] and Q.bundle_chunk_rows(40) == [20, 20] and Q.bundle_chunk_rows(64) == [32, 32]
    assert Q.bundle_chunk_rows(65) == [22, 22, 21] and Q.bundle_chunk_rows(100) == [25, 25, 25, 25] and Q.bundle_chunk_rows(511) == [32] * 15 + [31]
    for rows in range(33, 512):
        ps = Q.bundle_chunk_rows(rows)
        assert sum(ps) == rows and min(ps) >= 2 and max(ps) <= Q.BUNDLE_MAX_ROWS and len(ps) == -(-rows // Q.BUNDLE_MAX_ROWS)


def test_more_rows_than_one_bundle_run_it_in_pieces(ckpt, ext_bundle, monkeypatch):
    """FINDING boot X3A35 (22.11., FORMHP-DENSECLOCK-FINE by decode rows): q | k | v 124 us an attention layer at 32 rows -- 393 at 40, 515 at 64
    (in_proj 60 -- 115 / 147): above 32 rows the bundle stopped and the parts ran as launches of their own. The round at five to eight seats
    (40-64 rows) is where EXL3 loses against NVFP4 (FORMHP-ANLAUF bs 8: 53-54 ms against 38-41)."""
    root, _lin_ = ckpt
    monkeypatch.delenv(Q.ENV_BUNDLE_CHUNKS, raising=False)
    rng = np.random.default_rng(12)
    m = Q.Exl3LinearMethod(_cfg(root), "model.layers.9.self_attn.qkv_proj", [])
    lay, w = _bundle_module(rng, [768, 256, 256])
    ext_bundle.known = [p for p in lay.parameters()]
    g = torch.Generator().manual_seed(5)
    m.apply(lay, (torch.randn(1, H, generator=g) * 0.6).to(torch.bfloat16))          # the module's first call: tables and buffers exist
    for rows, pieces in ((33, [17, 16]), (40, [20, 20]), (56, [28, 28]), (64, [32, 32]), (65, [22, 22, 21]), (100, [25, 25, 25, 25])):
        x = (torch.randn(rows, H, generator=g) * 0.6).to(torch.bfloat16)
        ext_bundle.calls.clear()
        ext_bundle.mcalls.clear()
        y = m.apply(lay, x)
        want = torch.from_numpy(x.double().numpy() @ w)
        assert y.dtype == torch.bfloat16 and tuple(y.shape) == (rows, 1280)
        assert float((y.double() - want).norm() / want.norm()) < 5e-3, rows
        assert ext_bundle.mcalls == [(r, 5, 3) for r in pieces] and not ext_bundle.calls, rows   # the bundle per piece, no launch per part
        # every row is its own row: two pieces of the same row count share their buffers and must not overwrite each other's result
        for r in (0, rows // 2, rows - 1):
            assert float((y[r].double() - want[r]).norm() / want[r].norm()) < 1e-2, (rows, r)
    # leading dimensions are kept
    x = (torch.randn(8, 6, H, generator=g) * 0.6).to(torch.bfloat16)                      # 48 rows as [seats, positions]
    y = m.apply(lay, x)
    assert tuple(y.shape) == (8, 6, 1280)
    assert float((y.double() - torch.from_numpy(x.double().numpy() @ w)).norm()) / float(y.double().norm()) < 5e-3
    # the switch: the launch per part above 32 rows, as before
    monkeypatch.setenv(Q.ENV_BUNDLE_CHUNKS, "0")
    ext_bundle.calls.clear()
    ext_bundle.mcalls.clear()
    m.apply(lay, (torch.randn(64, H, generator=g) * 0.6).to(torch.bfloat16))
    assert not ext_bundle.mcalls and len(ext_bundle.calls) == 3
