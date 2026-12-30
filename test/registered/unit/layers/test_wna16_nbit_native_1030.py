# SPDX-License-Identifier: Apache-2.0
"""desk/wna16-nbit-native-1030: compressed-tensors pack-quantized W{1..8}A16 computed from the checkpoint packing, no widening.


* the torch reference packs/unpacks both packings found in the wild (dense bitstream, compressed-tensors per-word) for 1..8 bit;
* under TRITON_INTERPRET=1 (subprocess): the kernel's own unpack (dequant kernel) is BIT-EQUAL to the reference for every width,
  both packings, symmetric and zero point, group / channel / act-order / odd group; the GEMM (direct and split-K, bias) matches
  the fp64 reference within fp32-accumulation tolerance;
* the REAL Minachist checkpoint tensors (6-bit g64 dense projections, fp16 scales): kernel unpack == reference == the old
  widening's codes; the scheme keeps the packed words bit for bit and the scales in fp16;
* the interpreter runs fp16 activations: its ``tl.dot`` on bf16 operands is broken in triton 3.6 (measured 30.10.: ones[16,16] @
  (-3) gave 1.28e10 instead of -48, while fp16/fp32 are right); the kernel is dtype-generic and bf16 is measured on the cards
  (devtools/wna16_nbit_bench_1030.py);
* every launch variant the wrapper makes at the checkpoint's shapes compiles with triton.compile for sm_120 AND sm_86 (rule
  triton-kernel-compile-test-sm120: subprocess without TRITON_INTERPRET, CUDA_VISIBLE_DEVICES="").
"""

from __future__ import annotations

import ast
import os
import subprocess
import sys
import textwrap

import pytest
import torch

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=900, suite="base-a-test-cpu")

_PY = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "python"))
CKPT = os.environ.get(
    "FLLIPER_TEST_MINACHIST_CKPT",
    "/models/Qwen3.8-Flash-Next-INT4-Mixed-AutoRound-Minachist-abl-wxp",
)


def _run(code: str, interp: bool, timeout: int = 1800) -> str:
    env = {k: v for k, v in os.environ.items() if k != "TRITON_INTERPRET"}
    env.update(CUDA_VISIBLE_DEVICES="", PYTHONPATH=_PY + os.pathsep + env.get("PYTHONPATH", ""))
    if interp:
        env["TRITON_INTERPRET"] = "1"
    p = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=timeout)
    out = [ln for ln in p.stdout.splitlines() if ln.startswith("RES ")]
    assert out, p.stdout[-2000:] + p.stderr[-4000:]
    return out[-1][4:]


# ------------------------------------------------------------------------------------------------------------------------------
# torch reference (in process, no Triton)
# ------------------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("bits", [1, 2, 3, 4, 5, 6, 7, 8])
@pytest.mark.parametrize("layout", [0, 1])
def test_reference_pack_unpack_roundtrip(bits, layout):
    from flliper.srt.layers.quantization import wna16_nbit_triton as nb

    g = torch.Generator().manual_seed(bits * 10 + layout)
    for n in (5, 64, 96, 2560):
        codes = torch.randint(0, 1 << bits, (7, n), generator=g, dtype=torch.int32)
        packed = nb.pack_codes_ref(codes, bits, layout)
        assert packed.shape == (7, nb.words_per_row(n, bits, layout))
        assert torch.equal(nb.unpack_codes_ref(packed, bits, n, layout), codes)


def test_reference_word_layout_is_compressed_tensors_pack_to_int32():
    from compressed_tensors.compressors.pack_quantized.helpers import pack_to_int32, unpack_from_int32

    from flliper.srt.layers.quantization import wna16_nbit_triton as nb

    g = torch.Generator().manual_seed(1)
    for bits in (2, 3, 4, 5, 6, 7, 8):
        q = torch.randint(-(1 << (bits - 1)), 1 << (bits - 1), (9, 640), generator=g, dtype=torch.int8)
        packed = pack_to_int32(q, bits)
        lay = nb.detect_layout(packed.shape[1], 640, bits)
        codes = nb.unpack_codes_ref(packed, bits, 640, lay)
        assert torch.equal(codes - (1 << (bits - 1)), q.to(torch.int32)), bits
        assert torch.equal(unpack_from_int32(packed, bits, torch.Size((9, 640))).to(torch.int32), q.to(torch.int32))


def test_detect_layout():
    from flliper.srt.layers.quantization import wna16_nbit_triton as nb

    assert nb.detect_layout(480, 2560, 6) == nb.LAYOUT_DENSE  # Minachist
    assert nb.detect_layout(512, 2560, 6) == nb.LAYOUT_WORD  # compressed-tensors 0.17 pack_to_int32
    assert nb.detect_layout(320, 2560, 4) == nb.LAYOUT_DENSE
    with pytest.raises(ValueError):
        nb.detect_layout(500, 2560, 6)
    with pytest.raises(ValueError):
        nb.detect_layout(321, 2560, 4)


def test_scale_mode():
    from flliper.srt.layers.quantization import wna16_nbit_triton as nb

    assert nb.scale_mode_for(64, 2560, False) == nb.SCALE_TILE
    assert nb.scale_mode_for(-1, 2560, False) == nb.SCALE_CHANNEL
    assert nb.scale_mode_for(2560, 2560, False) == nb.SCALE_CHANNEL
    assert nb.scale_mode_for(48, 2560, False) == nb.SCALE_ELEM
    assert nb.scale_mode_for(128, 2560, True) == nb.SCALE_ELEM


# ------------------------------------------------------------------------------------------------------------------------------
# kernel under the interpreter
# ------------------------------------------------------------------------------------------------------------------------------

_INTERP = textwrap.dedent(
    """
    import torch
    from flliper.srt.layers.quantization import wna16_nbit_triton as nb
    torch.manual_seed(0)
    bad = []
    n_cases = 0
    cases = []
    for bits in (2, 3, 4, 5, 6, 7, 8):
        for layout in (0, 1):
            cases.append((bits, layout, 64, False, False))
    cases += [(6, 0, 32, False, False), (6, 0, -1, False, False), (6, 0, 48, False, False), (6, 0, 64, True, False),
              (3, 1, 64, True, False), (5, 0, 128, False, True), (6, 1, 32, True, True), (2, 0, -1, True, False)]
    for bits, layout, group, zp, gidx in cases:
        N, K = 80, 192
        codes = torch.randint(0, 1 << bits, (N, K), dtype=torch.int32)
        packed = nb.pack_codes_ref(codes, bits, layout)
        G = K if group == -1 else group
        ng = -(-K // G)
        if gidx:
            g_idx = torch.randint(0, ng, (K,), dtype=torch.int32)
        else:
            g_idx = None
        scale = (torch.rand(N, ng) * 0.02 + 0.001).to(torch.float16)
        zpk = None
        zl = layout
        if zp:
            zc = torch.randint(0, 1 << bits, (N, ng), dtype=torch.int32)
            zpk = nb.pack_codes_ref(zc.t().contiguous(), bits, zl).t().contiguous()
        kw = dict(bits=bits, k=K, group=group, layout=layout, zero_point=zpk, zp_layout=zl, g_idx=g_idx)
        ref = nb.dequant_ref(packed, scale, **kw)
        got = nb.wna16_nbit_dequant(packed, scale, **kw)
        n_cases += 1
        if not torch.equal(got.double(), ref):
            bad.append(("dequant", bits, layout, group, zp, gidx, float((got.double() - ref).abs().max())))
        bk = min(G, 64) if nb.scale_mode_for(group, K, gidx) == nb.SCALE_TILE else 32
        for M, cfg in ((1, None), (5, nb.NbitConfig(16, 32, bk, 3, 4, 2)), (40, None)):
            x = (torch.randn(M, K) * 0.5).to(torch.float16)
            bias = torch.randn(N).to(torch.float16) if M == 5 else None
            y = nb.wna16_nbit_gemm(x, packed, scale, bias=bias, config=cfg, **kw)
            yr = x.double() @ ref.t()
            if bias is not None:
                yr = yr + bias.double()
            mode = nb.scale_mode_for(group, K, gidx)
            # fp32 accumulation + bf16 output; ELEM additionally rounds (c - z) * s to bf16
            tol = (2.0 ** -7 if mode == nb.SCALE_ELEM else 2.0 ** -8) * (x.double().abs() @ ref.abs().t()) + 1e-6
            err = (y.double() - yr).abs()
            if not bool((err <= tol + yr.abs() * 2.0 ** -8).all()):
                bad.append(("gemm", bits, layout, group, zp, gidx, M, float(err.max())))
    print("RES", [n_cases, bad])
    """
)


def test_kernel_unpack_bit_equal_and_gemm_under_the_interpreter():
    n, bad = ast.literal_eval(_run(_INTERP, True))
    assert n == 22 and bad == [], bad


# ------------------------------------------------------------------------------------------------------------------------------
# the real checkpoint
# ------------------------------------------------------------------------------------------------------------------------------

_CKPT = textwrap.dedent(
    """
    import json, os, torch
    from safetensors import safe_open
    from flliper.srt.layers.quantization import wna16_nbit_triton as nb
    from flliper.srt.layers.quantization.compressed_tensors.schemes import compressed_tensors_wNa16 as W
    ck = CKPT
    idx = json.load(open(os.path.join(ck, "model.safetensors.index.json")))["weight_map"]
    names = ["model.language_model.layers.0.linear_attn.in_proj_qkv", "model.language_model.layers.0.linear_attn.out_proj",
             "model.language_model.layers.0.mlp.shared_expert.down_proj", "model.language_model.layers.3.self_attn.q_proj",
             "model.language_model.layers.3.self_attn.k_proj"]
    bad, seen = [], []
    for nm in names:
        f = idx[nm + ".weight_packed"]
        with safe_open(os.path.join(ck, f), "pt") as h:
            wp = h.get_tensor(nm + ".weight_packed")
            ws = h.get_tensor(nm + ".weight_scale")
            shp = h.get_tensor(nm + ".weight_shape").tolist()
        n, k = int(shp[0]), int(shp[1])
        lay = nb.detect_layout(wp.shape[1], k, 6)
        seen.append((nm.split(".")[-1], n, k, lay, str(ws.dtype)))
        rows = slice(0, 48)
        wp_s, ws_s = wp[rows].contiguous(), ws[rows].contiguous()
        codes = nb.unpack_codes_ref(wp_s, 6, k, lay)
        old = W.unpack_dense_subbyte(wp_s, 6, k)
        if not torch.equal(codes, old):
            bad.append(("ref!=old-widen-codes", nm))
        ref = nb.dequant_ref(wp_s, ws_s, bits=6, k=k, group=64, layout=lay, dtype=torch.float32)
        got = nb.wna16_nbit_dequant(wp_s, ws_s, bits=6, k=k, group=64, layout=lay)
        if not torch.equal(got, ref):
            bad.append(("kernel-dequant!=ref", nm, float((got - ref).abs().max())))
        # compressed-tensors' own dequant (fp16): q * s rounded to fp16 must equal the exact product rounded to fp16
        ct = ((codes - 32).to(torch.float16) * ws_s.repeat_interleave(64, dim=1)[:, :k])
        if not torch.equal(ct, ref.to(torch.float16)):
            bad.append(("ct-fp16-dequant!=exact", nm))
        x = (torch.randn(3, k) * 0.3).to(torch.float16)
        y = nb.wna16_nbit_gemm(x, wp_s, ws_s, bits=6, k=k, group=64, layout=lay)
        yr = x.double() @ ref.double().t()
        rel = float(((y.double() - yr).abs() / (x.double().abs() @ ref.double().abs().t() + 1e-9)).max())
        # the old path's weight: bf16((q - 32) * bf16(s)) -- scale rounded to bf16, product rounded to bf16
        wold = ((codes - 32).to(torch.bfloat16) * ws_s.to(torch.bfloat16).repeat_interleave(64, dim=1)[:, :k])
        rel_old_w = float(((wold.double() - ref.double()).abs() / (ref.double().abs() + 1e-30)).max())
        seen.append(("rel-out-native", rel, "max-rel-weight-err-old-path", rel_old_w))
        if rel > 2.0 ** -8:
            bad.append(("gemm", nm, rel))
    print("RES", [seen, bad])
    """
)


@pytest.mark.skipif(not os.path.isdir(CKPT), reason="Minachist checkpoint not on this host")
def test_real_checkpoint_tensors_under_the_interpreter():
    seen, bad = ast.literal_eval(_run(_CKPT.replace("CKPT", repr(CKPT), 1), True))
    assert bad == [], (bad, seen)
    shapes = [s for s in seen if len(s) == 5]
    assert all(s[3] == 0 and s[4] == "torch.float16" for s in shapes), shapes  # dense bitstream, fp16 scales


# ------------------------------------------------------------------------------------------------------------------------------
# the scheme: packed words and fp16 scales stay as loaded, emergency stop restores the widening
# ------------------------------------------------------------------------------------------------------------------------------

_SCHEME = textwrap.dedent(
    """
    import os, torch
    from flliper.srt.layers.quantization import wna16_nbit_triton as nb
    from flliper.srt.layers.quantization.compressed_tensors.schemes.compressed_tensors_wNa16 import CompressedTensorsWNA16
    res = []
    N, K = 96, 256
    for bits, layout, sym in ((6, 0, True), (6, 1, True), (3, 0, False), (5, 1, True), (2, 0, False)):
        s = CompressedTensorsWNA16(strategy="group", num_bits=bits, group_size=64, symmetric=sym)
        layer = torch.nn.Module()
        s.create_weights(layer, output_size=N, input_size=K, output_partition_sizes=[N], input_size_per_partition=K,
                         params_dtype=torch.bfloat16, weight_loader=None)
        codes = torch.randint(0, 1 << bits, (N, K), dtype=torch.int32)
        packed = nb.pack_codes_ref(codes, bits, layout)
        scale = (torch.rand(N, K // 64) * 0.02 + 0.001).to(torch.float16)
        layer.weight_packed.load_column_parallel_weight(packed, tp_rank=0)
        layer.weight_scale.load_column_parallel_weight(scale, tp_rank=0)
        zpk = None
        if not sym:
            zc = torch.randint(0, 1 << bits, (N, K // 64), dtype=torch.int32)
            zpk = nb.pack_codes_ref(zc.t().contiguous(), bits, layout).t().contiguous()
            layer.weight_zero_point.load_column_parallel_weight(zpk, tp_rank=0)
        s.process_weights_after_loading(layer)
        ok = (s.native and torch.equal(layer.weight_packed.data, packed) and layer.weight_scale.dtype == torch.float16
              and torch.equal(layer.weight_scale.data, scale) and layer._nbit_layout == layout)
        x = (torch.randn(4, K) * 0.3).to(torch.float16)
        y = s.apply_weights(layer, x, None)
        ref = nb.dequant_ref(packed, scale, bits=bits, k=K, group=64, layout=layout, zero_point=zpk, zp_layout=layout)
        yr = x.double() @ ref.t()
        rel = float(((y.double() - yr).abs() / (x.double().abs() @ ref.abs().t() + 1e-9)).max())
        res.append((bits, layout, sym, ok, rel < 2.0 ** -8))
    os.environ["FLLIPER_WNA16_NBIT_NATIVE"] = "0"
    s = CompressedTensorsWNA16(strategy="group", num_bits=6, group_size=64, symmetric=True)
    res.append(("estop", s.native, s.quant_type.size_bits))
    os.environ["FLLIPER_WNA16_NBIT_NATIVE"] = "1"
    s4 = CompressedTensorsWNA16(strategy="group", num_bits=4, group_size=128, symmetric=True)
    os.environ["FLLIPER_WNA16_NBIT_NATIVE_BITS"] = "4"
    s4n = CompressedTensorsWNA16(strategy="group", num_bits=4, group_size=128, symmetric=True)
    res.append(("w4", s4.native, s4n.native))
    print("RES", res)
    """
)


def test_scheme_keeps_checkpoint_packing_and_scale_dtype():
    res = ast.literal_eval(_run(_SCHEME, True))
    rows = [r for r in res if isinstance(r[0], int)]
    assert len(rows) == 5 and all(r[3] and r[4] for r in rows), res
    assert ("estop", False, 8) in res, res
    assert ("w4", False, True) in res, res


# ------------------------------------------------------------------------------------------------------------------------------
# compile for the cards (sm_120 RTX 5090, sm_86 RTX 3080)
# ------------------------------------------------------------------------------------------------------------------------------

_COMPILE = textwrap.dedent(
    """
    import torch
    from flliper.srt.layers.quantization import wna16_nbit_triton as nb
    from flliper.test import triton_compile_check as tcc
    nb._sm_count = lambda i: SMS
    shapes = [(10240, 2560), (6144, 2560), (2560, 9216), (2560, 640), (640, 2560), (12288, 2560), (512, 2560)]
    with tcc.capture(nb, "_wna16_nbit_gemm_kernel") as rec, tcc.capture(nb, "_wna16_nbit_dequant_kernel") as rd, \
            tcc.capture(nb, "_splitk_reduce_kernel") as rr:
        for N, K in shapes:
            wp = torch.zeros(N, nb.words_per_row(K, 6, 0), dtype=torch.int32)
            sc = torch.zeros(N, K // 64, dtype=torch.float16)
            for M in (1, 6, 16, 33, 200, 4096, 16384):
                for dt in (torch.bfloat16, torch.float16):
                    nb.wna16_nbit_gemm(torch.zeros(M, K, dtype=dt), wp, sc, bits=6, k=K, group=64, layout=0)
            nb.wna16_nbit_dequant(wp, sc, bits=6, k=K, group=64, layout=0)
        # the generic matrix: every width, both packings, zero point, channel, act-order, odd group, bias
        N, K = 1024, 2560
        for bits in (1, 2, 3, 4, 5, 6, 7, 8):
            for layout in (0, 1):
                wp = torch.zeros(N, nb.words_per_row(K, bits, layout), dtype=torch.int32)
                for group, zp, gidx in ((64, False, False), (128, True, False), (-1, False, False), (128, True, True), (48, True, False), (32, False, False)):
                    ng = 1 if group == -1 else -(-K // group)
                    sc = torch.zeros(N, ng, dtype=torch.float16)
                    zpk = torch.zeros(nb.words_per_row(N, bits, layout), ng, dtype=torch.int32) if zp else None
                    gi = torch.zeros(K, dtype=torch.int32) if gidx else None
                    for M in (1, 6, 4096):
                        nb.wna16_nbit_gemm(torch.zeros(M, K, dtype=torch.bfloat16), wp, sc, bits=bits, k=K, group=group,
                                           layout=layout, zero_point=zpk, zp_layout=layout, g_idx=gi,
                                           bias=torch.zeros(N, dtype=torch.bfloat16) if M == 4096 else None)
                    nb.wna16_nbit_dequant(wp, sc, bits=bits, k=K, group=group, layout=layout, zero_point=zpk,
                                          zp_layout=layout, g_idx=gi)
    res, shared = [], []
    for cc in (120, 86):
        res += [(cc, k, e) for k, e in tcc.compile_all(rec + rd + rr, cc=cc, shared_out=shared)]
    print("RES", [len(rec), len(rd), len(rr), len(res), max(s for _, s in shared), [f"{cc}:{k} -> {e}" for cc, k, e in res if e is not None][:4]])
    """
)


@pytest.mark.parametrize("sms", [170, 68])
def test_every_launch_variant_compiles_for_sm120_and_sm86(sms):
    ng, nd, nr, nres, max_shared, bad = ast.literal_eval(_run(_COMPILE.replace("SMS", str(sms)), False))
    assert ng > 100 and nd > 50 and nr > 0 and nres > 20, (ng, nd, nr, nres)
    assert bad == [], bad
    assert max_shared <= 101376, max_shared  # 99 KiB opt-in per block on sm_86 and sm_120


# ------------------------------------------------------------------------------------------------------------------------------
# the CUDA kernels (jit_kernel/csrc/gemm/wna16_nbit.cuh) compile for both cards with nvcc, without a GPU
# ------------------------------------------------------------------------------------------------------------------------------

_INST = """
#include "wna16_nbit.cuh"
#define TV tvm::ffi::TensorView
#define INST(B, A, S) \\
  template void wna16_nbit_gemv<B, A, S>(TV, TV, TV, TV, TV, TV, int64_t, int64_t, int64_t); \\
  template void wna16_nbit_mma<B, A, S>(TV, TV, TV, TV, TV, TV, TV, TV, int64_t, int64_t, int64_t, int64_t, int64_t); \\
  template void wna16_nbit_dequant<B, A, S>(TV, TV, TV, TV, int64_t, int64_t);
INST(6, bf16_t, fp16_t)
INST(3, bf16_t, bf16_t)
INST(5, fp16_t, fp16_t)
INST(8, bf16_t, fp32_t)
INST(2, fp16_t, bf16_t)
"""


def _nvcc():
    import glob
    import shutil

    for c in [shutil.which("nvcc")] + sorted(glob.glob("/usr/local/cuda*/bin/nvcc"), reverse=True):
        if c and os.path.exists(c):
            return c
    return None


@pytest.mark.parametrize("arch", [86, 120])
def test_cuda_kernels_compile_for_sm86_and_sm120(arch, tmp_path):
    nvcc = _nvcc()
    try:
        import tvm_ffi

        ffi_inc = os.path.join(os.path.dirname(tvm_ffi.__file__), "include")
    except Exception:  # noqa: BLE001
        ffi_inc = None
    if nvcc is None or ffi_inc is None or not os.path.isdir(ffi_inc):
        pytest.skip("nvcc or tvm_ffi headers not available")
    jk = os.path.join(_PY, "flliper", "jit_kernel")
    src = tmp_path / "inst.cu"
    src.write_text(_INST)
    cmd = [nvcc, "-std=c++20", "-O3", "--expt-relaxed-constexpr", f"-gencode=arch=compute_{arch},code=sm_{arch}",
           f"-DSGL_CUDA_ARCH={arch}0", "-I", os.path.join(jk, "csrc", "gemm"), "-I", ffi_inc, "-I", os.path.join(jk, "include"),
           "-Xptxas", "-v", "-c", str(src), "-o", str(tmp_path / "inst.o")]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=1500)
    assert p.returncode == 0, p.stderr[-4000:]
    smem = [int(t.split(" bytes smem")[0].split()[-1]) for t in p.stderr.splitlines() if " bytes smem" in t]
    assert smem and max(smem) <= 48 * 1024, smem  # static shared memory of every variant


# ------------------------------------------------------------------------------------------------------------------------------
# the VRAM plan and the precision census see the int6 dense set as it is held: 0.75 B per weight, labelled native
# ------------------------------------------------------------------------------------------------------------------------------

def test_dense_census_books_int6_at_checkpoint_bytes():
    """formhp_dense_quant.dense_fp8_census prices the host dense set from the safetensors headers: a 6-bit g64 layer is
    its packed int32 words (0.75 B per weight) + fp16 scales + the shape -- exactly what the native route keeps on the
    card (the 6->8 widening held 1 B per weight and was under-booked by 0.25 B per weight)."""
    from flliper.srt import formhp_dense_quant as dq

    n, k = 10240, 2560
    rows = [
        ("model.language_model.layers.0.linear_attn.in_proj_qkv.weight_packed", [n, k * 6 // 32], "I32"),
        ("model.language_model.layers.0.linear_attn.in_proj_qkv.weight_scale", [n, k // 64], "F16"),
        ("model.language_model.layers.0.linear_attn.in_proj_qkv.weight_shape", [2], "I64"),
    ]
    c = dq.dense_fp8_census(rows)
    assert c.dense_bf16_bytes == 0 and c.dense_kept_bytes == n * k * 3 // 4 + n * (k // 64) * 2 + 16
    assert (n * k * 3 // 4) / (n * k) == 0.75


_HELD = textwrap.dedent(
    """
    import torch
    from flliper.srt.layers.quantization import wna16_nbit_triton as nb
    from flliper.srt.layers.quantization.compressed_tensors.schemes.compressed_tensors_wNa16 import CompressedTensorsWNA16
    from flliper.srt.formhp_precision import module_label
    N, K = 192, 640
    s = CompressedTensorsWNA16(strategy="group", num_bits=6, group_size=64, symmetric=True)
    layer = torch.nn.Module()
    s.create_weights(layer, output_size=N, input_size=K, output_partition_sizes=[N], input_size_per_partition=K,
                     params_dtype=torch.bfloat16, weight_loader=None)
    packed = nb.pack_codes_ref(torch.randint(0, 64, (N, K), dtype=torch.int32), 6, 0)
    scale = (torch.rand(N, K // 64) * 0.02 + 0.001).to(torch.float16)
    layer.weight_packed.load_column_parallel_weight(packed, tp_rank=0)
    layer.weight_scale.load_column_parallel_weight(scale, tp_rank=0)
    s.process_weights_after_loading(layer)
    layer.scheme = s
    held = sum(p.numel() * p.element_size() for p in layer.parameters())
    ckpt = packed.numel() * 4 + scale.numel() * 2 + 2 * 8
    print("RES", [held, ckpt, module_label(layer)])
    """
)


def test_native_layer_holds_exactly_the_checkpoint_bytes_and_says_so():
    held, ckpt, label = ast.literal_eval(_run(_HELD, True))
    assert held == ckpt, (held, ckpt)
    assert label == "w6a16-native(dense,g64,float16)", label
