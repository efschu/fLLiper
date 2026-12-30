# SPDX-License-Identifier: Apache-2.0
"""formhp-expfmt-gguf-1030: GGUF expert format -- checkpoint reading, ggml geometry, the CPU tier kernel (CPU only).

Oracles: gguf-py's numpy dequantisation (llama.cpp, MIT) for to_float; the host's llama.cpp build (libggml-base / libggml-cpu,
llama.cpp, the SAME commit the vendored sources come from) for to_float, quantize_row_q8_* and vec_dot --
skipped where that build or the real checkpoint is absent.
"""

from __future__ import annotations

import ctypes
import os

import numpy as np
import pytest
import torch

from flliper.srt.expfmt.formats import gguf_types as gt
from flliper.srt.expfmt.kernel_impl import gguf_cpu as gc

SIBLING = "/models/Qwen3.8-Flash-Next-GGUF-unsloth-sibling"
LLAMA_BIN = "llama.cpp/build/bin"
HAVE_CKPT = os.path.isdir(SIBLING) and any(n.endswith(".gguf") for n in os.listdir(SIBLING))
need_ckpt = pytest.mark.skipif(not HAVE_CKPT, reason="real GGUF checkpoint not on this host")


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.int32)


def _same_float(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Bitwise equal where finite; NaN where the other is NaN (random blocks can carry NaN / inf fp16 scales)."""
    a, b = a.to(torch.float32), b.to(torch.float32)
    na, nb = torch.isnan(a), torch.isnan(b)
    if not torch.equal(na, nb):
        return False
    return torch.equal(_bits(torch.where(na, 0.0, a)), _bits(torch.where(nb, 0.0, b)))


def _random_blocks(t: int, rows: int, cols: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    rb = gt.row_bytes(t, cols)
    b = torch.randint(0, 256, (rows, rb), generator=g, dtype=torch.uint8)
    # keep the fp16 / e8m0 block scales finite and small so the dots are meaningful (scale bytes per type: ggml block structs)
    info = gt.ggml_type(t)
    nb = cols // info.block_values
    v = b.view(rows, nb, info.block_bytes)
    if info.name == "MXFP4":
        v[:, :, 0] = torch.randint(118, 130, (rows, nb), generator=g, dtype=torch.uint8)
    else:
        half = torch.empty((rows, nb), dtype=torch.float16).uniform_(0.001, 0.02, generator=g)
        hb = half.view(torch.uint8).view(rows, nb, 2)
        off = {"Q2_K": 80, "Q3_K": 108, "Q4_K": 0, "Q5_K": 0, "Q6_K": 208}.get(info.name, 0)
        v[:, :, off:off + 2] = hb
        if info.name in ("Q2_K", "Q4_K", "Q5_K", "Q4_1", "Q5_1"):  # second fp16 (dmin / m)
            o2 = {"Q2_K": 82, "Q4_K": 2, "Q5_K": 2, "Q4_1": 2, "Q5_1": 2}[info.name]
            v[:, :, o2:o2 + 2] = hb
    return b


def test_type_table_matches_kernel():
    assert {t for t in range(64) if gc.supported(t)} == set(gt.CPU_A16_TYPES)
    from gguf.constants import GGML_QUANT_SIZES, GGMLQuantizationType

    for t in gt.CPU_A16_TYPES:
        qk, bs = GGML_QUANT_SIZES[GGMLQuantizationType(t)]
        assert gc.row_bytes(t, qk * 10) == bs * 10 == gt.row_bytes(t, qk * 10)
    with pytest.raises(gt.GgufTypeError):
        gt.row_bytes(21, 255)


@pytest.mark.parametrize("t", sorted(gt.CPU_A16_TYPES))
def test_to_float_bitexact_vs_gguf_py(t):
    from gguf.constants import GGMLQuantizationType
    from gguf.quants import dequantize

    cols = 512
    b = _random_blocks(t, 6, cols, seed=t)
    ours = gc.to_float(t, b, cols)
    ref = torch.from_numpy(dequantize(b.numpy(), GGMLQuantizationType(t)).astype(np.float32)).reshape(6, cols)
    assert _same_float(ours, ref), gt.ggml_type(t).name


def test_rows_dot_slicing_and_token_grouping_invariant():
    torch.manual_seed(0)
    for t in (21, 20, 23, 8, 12, 14):
        cols = 512
        w = _random_blocks(t, 24, cols, seed=100 + t)
        x = torch.randn(7, cols)
        for arith in (gc.ARITH_LLAMA, gc.ARITH_A16):
            full = gc.rows_dot(t, w, x, arith=arith)
            part = torch.zeros_like(full)
            for r0 in range(0, 24, 5):
                gc.rows_dot(t, w, x, r0, min(24, r0 + 5), out=part, arith=arith)
            assert torch.equal(_bits(full), _bits(part))
            for k in range(7):
                one = gc.rows_dot(t, w, x[k:k + 1], arith=arith)
                assert torch.equal(_bits(full[k:k + 1]), _bits(one))


def test_rows_that_do_not_lie_one_behind_the_other_are_read_from_a_copy_that_is_held(monkeypatch):
    """The kernel gets the address of the copy. RED before: nobody held it, and what is allocated next lies where the kernel reads (here it is allocated in front of the call)."""
    torch.manual_seed(2)
    real = gc.lib()

    class Lib:
        def __getattr__(self, name):
            return getattr(real, name)

        def fgguf_rows_dot(self, t, w, rb, *rest):
            next_ones = [torch.zeros((24, rb), dtype=torch.uint8) for _ in range(16)]
            return real.fgguf_rows_dot(t, w, rb, *rest) if next_ones else None

    for t in (21, 20, 23, 8):
        w, x = _random_blocks(t, 24, 512, seed=300 + t), torch.randn(3, 512)
        want, rb = gc.rows_dot(t, w, x), int(w.shape[1])
        apart = torch.full((24, rb + 37), 0xA5, dtype=torch.uint8)
        apart[:, :rb] = w
        assert not apart[:, :rb].is_contiguous()
        with monkeypatch.context() as m:
            m.setattr(gc, "lib", Lib)
            got = gc.rows_dot(t, apart[:, :rb], x)
        assert torch.equal(_bits(got), _bits(want)), gt.ggml_type(t).name


def test_a16_is_exact_dot_and_llama_is_close():
    torch.manual_seed(1)
    for t in (21, 20, 23, 8):
        cols = 1024
        w = _random_blocks(t, 16, cols, seed=200 + t)
        x = torch.randn(3, cols)
        wf = gc.to_float(t, w, cols).double()
        ref = x.double() @ wf.T
        a16 = gc.rows_dot(t, w, x, arith=gc.ARITH_A16).double()
        lla = gc.rows_dot(t, w, x, arith=gc.ARITH_LLAMA).double()
        scale = ref.abs().max().item()
        assert (a16 - ref).abs().max().item() <= 1e-5 * scale
        # q8 activations (llama.cpp): per-block int8 quantisation of x -> ~0.5 % of the dot's magnitude at most
        assert (lla - ref).abs().max().item() <= 3e-2 * scale
        assert not torch.equal(lla, a16)  # the two arithmetics really differ (the switch is not a no-op)


def test_expert_forward_matches_composition():
    torch.manual_seed(2)
    H, I = 512, 256
    e = gc.GgufCpuRows(torch.cat([_random_blocks(21, I, H, 1), _random_blocks(21, I, H, 2)]), _random_blocks(20, H, I, 3),
                       21, 21, 20, H, I)
    x = torch.randn(5, H)
    for arith in (gc.ARITH_LLAMA, gc.ARITH_A16):
        y = gc.expert_forward(e, x, arith=arith)
        h = gc.gu_rows(e, x, arith=arith)
        y2 = gc.rows_dot(20, e.down, h, arith=arith)
        assert torch.equal(_bits(y), _bits(y2))
    a16 = gc.expert_forward(e, x, arith=gc.ARITH_A16).double()
    g = x.double() @ gc.to_float(21, e.gate, H).double().T
    u = x.double() @ gc.to_float(21, e.up, H).double().T
    ref = (g * torch.sigmoid(g) * u) @ gc.to_float(20, e.down, I).double().T
    assert (a16 - ref).abs().max().item() <= 1e-4 * ref.abs().max().item()


def test_projection_roundtrip_is_identity():
    from flliper.srt.expfmt.record import Projection

    g = Projection(_random_blocks(21, 32, 256, 5), torch.empty((32, 0), dtype=torch.uint8), 1.0, None, None, 21)
    u = Projection(_random_blocks(23, 32, 256, 6), torch.empty((32, 0), dtype=torch.uint8), 1.0, None, None, 23)
    d = Projection(_random_blocks(8, 256, 32, 7), torch.empty((256, 0), dtype=torch.uint8), 1.0, None, None, 8)
    e = gc.rows_from_projections(g, u, d)
    assert (e.tg, e.tu, e.td, e.n_embd, e.n_ff) == (21, 23, 8, 256, 32) and e.gu.dim() == 1  # mixed gate/up types: flat bytes
    assert (e.sg, e.su, e.sd) == (1.0, 1.0, 1.0)
    g2, u2, d2 = gc.projections_from_rows(e)
    for a, b in ((g, g2), (u, u2), (d, d2)):
        assert torch.equal(a.codes, b.codes) and a.extra == b.extra
    e2 = gc.rows_from_projections(g, g, d)
    assert tuple(e2.gu.shape) == (64, gt.row_bytes(21, 256))  # one type: [2I, rb], the ExpertGGML shape the cold ring copies
    x = torch.randn(3, 256)
    assert torch.equal(gc.expert_forward(e, x), gc.expert_forward(gc.rows_from_projections(*gc.projections_from_rows(e)), x))


# ---- llama.cpp host build as the reference ----------------------------------------------------------------------------
class _Traits(ctypes.Structure):
    _fields_ = [("type_name", ctypes.c_char_p), ("blck_size", ctypes.c_int64), ("blck_size_interleave", ctypes.c_int64),
                ("type_size", ctypes.c_size_t), ("is_quantized", ctypes.c_bool), ("to_float", ctypes.c_void_p),
                ("from_float_ref", ctypes.c_void_p)]


class _TraitsCpu(ctypes.Structure):
    _fields_ = [("from_float", ctypes.c_void_p), ("vec_dot", ctypes.c_void_p), ("vec_dot_type", ctypes.c_int),
                ("nrows", ctypes.c_int64)]


def _llama():
    try:
        base = ctypes.CDLL(os.path.join(LLAMA_BIN, "libggml-base.so"), mode=ctypes.RTLD_GLOBAL)
        cpu = ctypes.CDLL(os.path.join(LLAMA_BIN, "libggml-cpu.so"), mode=ctypes.RTLD_GLOBAL)
    except OSError:
        return None
    base.ggml_get_type_traits.restype = ctypes.POINTER(_Traits)
    cpu.ggml_get_type_traits_cpu.restype = ctypes.POINTER(_TraitsCpu)
    cpu.ggml_cpu_init()
    return base, cpu


_TOF = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64)
_DOT = ctypes.CFUNCTYPE(None, ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p,
                        ctypes.c_size_t, ctypes.c_int)


@pytest.mark.skipif(not os.path.exists(os.path.join(LLAMA_BIN, "libggml-cpu.so")), reason="no llama.cpp host build")
@pytest.mark.parametrize("t", sorted(gt.CPU_A16_TYPES))
def test_bitexact_vs_llama_cpp_build(t):
    L = _llama()
    if L is None:
        pytest.skip("llama.cpp libs not loadable")
    base, cpu = L
    cols = 512
    w = _random_blocks(t, 4, cols, seed=300 + t)
    tr = base.ggml_get_type_traits(t).contents
    ref = torch.empty((4, cols), dtype=torch.float32)
    _TOF(tr.to_float)(w.data_ptr(), ref.data_ptr(), 4 * cols)
    assert _same_float(gc.to_float(t, w, cols), ref)
    tc = cpu.ggml_get_type_traits_cpu(t).contents
    q = cpu.ggml_get_type_traits_cpu(tc.vec_dot_type).contents
    x = torch.randn(cols, generator=torch.Generator().manual_seed(t))
    qx = gc.quantize_act(t, x)
    qref = torch.empty_like(qx)
    _TOF(q.from_float)(x.data_ptr(), qref.data_ptr(), cols)  # from_float has the to_float signature shape (src, dst, k)
    assert torch.equal(qx, qref)
    s = torch.zeros(4, dtype=torch.float32)
    rb = gt.row_bytes(t, cols)
    for r in range(4):
        _DOT(tc.vec_dot)(cols, s[r:].data_ptr(), 0, w[r].data_ptr(), 0, qref.data_ptr(), 0, 1)
    ours = gc.rows_dot(t, w, x[None], arith=gc.ARITH_LLAMA)[0]
    assert _same_float(ours, s), (gt.ggml_type(t).name, ours, s)
    assert rb == int(tr.type_size) * cols // int(tr.blck_size)


# ---- the real checkpoint ----------------------------------------------------------------------------------------------
@need_ckpt
def test_detect_and_types_of_real_checkpoint():
    from flliper.srt.expfmt.loaders import gguf as ad
    from flliper.srt.layers.moe import gguf_layout

    ev = ad.detect_gguf(SIBLING)
    assert ev and "IQ3_S" in ev and "IQ4_NL" in ev and "Q8_0" in ev and "IQ4_XS" in ev
    ck = ad.open_checkpoint(SIBLING)
    assert len(ck.layers) == 48 and ck.num_experts == 512 and ck.geometry() == (2560, 640)
    names = gguf_layout.expert_types_per_layer(gguf_layout.source_files(SIBLING))
    for l in ck.layers:
        assert tuple(gt.ggml_type(x).name for x in ck.types(l)) == (names[l]["gate"], names[l]["up"], names[l]["down"])
    rcb = gguf_layout.row_class_bytes(gguf_layout.source_files(SIBLING))
    for l in ck.layers:
        assert ck.expert_bytes(l) == rcb[l]["gate"] + rcb[l]["up"] + rcb[l]["down"]
    assert ad.detect_gguf("/models/Qwen3.8-Flash-Next-NVFP4-nvidia") is None


@need_ckpt
def test_read_projection_is_the_file_bytes():
    from flliper.srt.expfmt.loaders import gguf as ad

    ck = ad.open_checkpoint(SIBLING)
    for layer, expert, proj in ((0, 0, "gate_proj"), (0, 511, "down_proj"), (17, 123, "up_proj"), (47, 7, "down_proj")):
        p = ck.read_projection(layer, expert, proj)
        r = ck.ref(layer, proj)
        rb = ck.row_bytes(layer, proj)
        assert tuple(p.codes.shape) == (r.rows, rb) and p.extra == r.ggml_type and p.factor == 1.0
        import gguf

        t = next(t for t in gguf.GGUFReader(r.file).tensors if t.name == r.name)
        with open(r.file, "rb") as fh:
            fh.seek(int(t.data_offset) + expert * r.tensor_rows * rb + r.row_offset * rb)
            raw = fh.read(r.rows * rb)
        assert bytes(p.codes.numpy().tobytes()) == raw


@need_ckpt
def test_real_expert_cpu_forward_both_arith():
    from gguf.constants import GGMLQuantizationType
    from gguf.quants import dequantize

    from flliper.srt.expfmt.loaders import gguf as ad

    ck = ad.open_checkpoint(SIBLING)
    layer = next(l for l in ck.layers if ck.types(l)[2] == 8)  # a layer with a Q8_0 down projection
    for L in (0, layer):
        g, u, d = (ck.read_projection(L, 3, p) for p in ad.PROJS)
        e = gc.rows_from_projections(g, u, d)
        for p in (g, u, d):  # the checkpoint's own decode == gguf-py, bit for bit
            ref = dequantize(p.codes.numpy(), GGMLQuantizationType(p.extra)).astype(np.float32)
            assert _same_float(gc.to_float(p.extra, p.codes, ref.shape[-1]), torch.from_numpy(ref).reshape(p.codes.shape[0], -1))
        x = torch.randn(2, 2560, generator=torch.Generator().manual_seed(L)).to(torch.bfloat16).float()
        a16 = gc.expert_forward(e, x, arith=gc.ARITH_A16).double()
        lla = gc.expert_forward(e, x, arith=gc.ARITH_LLAMA).double()
        rel = (lla - a16).norm() / a16.norm()
        assert rel < 0.03, float(rel)
