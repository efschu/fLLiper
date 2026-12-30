"""nemochonk-1222 (v100 W8A16; the decode window's W8A16 product at W8A8's level): jit_kernel/ml5_w8a16_mmv -- the MXFP8 weights
streamed into registers, BF16 activations on the tensor cores (csrc/gemm/ml5_w8a16_mmv.cuh, adapted from Basalt's native_mmvq_mx.cu). No card:

  * the COMPILE PROBE: the source load_jit hands the compiler builds for sm_120 (ptxas included) with every variant of VARIANTS; the list in the
    source and the one in the module are the same;
  * the kernel's own PTX, executed by flliper.test.ptx_emulator: every variant, rows below / at / above its column tile, against the float64
    product of the BF16 rows and the dequantised weight -- subnormal codes, zero blocks, scale bytes over the model's range -- within the
    tolerance contract (rel_rms: the BF16 output rounding, 1.65e-3), nothing written outside y, nothing read outside the operands;
  * MUTANTS of the source are caught by that run: the scale byte of the neighbouring block, an activation permutation that differs from the
    weights', a dropped warp in the fold;
  * config() answers every projection of the model at 1 .. 64 rows with a variant that is built and that fits a block (<= 1024 threads);
  * the wiring: ml5_mxfp8.decode_kernel() defaults to it, w16_product takes it on a card it runs on and names the fallback once, the planner
    books no split-K workspace beside it.
"""
import contextlib
import functools
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
from unittest import mock

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from flliper.jit_kernel import ml5_w8a16_mmv as K  # noqa: E402
from flliper.srt.models import ml5_mxfp8 as X  # noqa: E402

#: every MXFP8 projection of the text model and the MTP head as the model multiplies it (the GDP input fused), N x K
SHAPES = ((18432, 3072), (3072, 1536), (4096, 3072), (256, 3072), (3072, 4096), (512, 3072), (12288, 3072), (3072, 12288), (262144, 3072), (3072, 6144))


def _nvcc():
    for c in (shutil.which("nvcc"), os.path.join(os.environ.get("CUDA_HOME", ""), "bin", "nvcc"), "/usr/local/cuda/bin/nvcc"):
        if c and os.path.isfile(c):
            return c
    return None


def _tvm_includes():
    try:
        import tvm_ffi.libinfo as li

        return [li.find_include_path(), li.find_dlpack_include_path()]
    except Exception:  # noqa: BLE001
        return None


needs_nvcc = pytest.mark.skipif(not (_nvcc() and _tvm_includes()), reason="needs nvcc (compile only, no device) and tvm_ffi headers")


class _Stop(Exception):
    pass


def _plan():
    """What load_jit hands tvm_ffi for the module at sm_120 (no device)."""
    import tvm_ffi.cpp as cpp

    from flliper.jit_kernel import utils as ju

    got = {}

    def fake(name, **kw):
        got.update(kw)
        raise _Stop()

    fn = getattr(K._jit_module, "__wrapped__", K._jit_module)
    with tempfile.TemporaryDirectory(prefix="mmv-tvm-") as cache, mock.patch.dict(os.environ, {"TVM_FFI_CACHE_DIR": cache}), \
            mock.patch.object(cpp, "load_inline", fake), ju.override_jit_cuda_arch(12, 0):
        with contextlib.suppress(_Stop):
            fn()
    assert "cuda_sources" in got, "load_jit never reached the compiler"
    return got


def _build(mode, change=None):
    """nvcc on the plan's source (``mode`` "-c" the object with ptxas, "-ptx" the PTX); ``change``: a function on the .cuh's text."""
    plan = _plan()
    src = "\n".join(plan["cuda_sources"]) + "\n"
    with tempfile.TemporaryDirectory(prefix="mmv-nvcc-") as d:
        cuh = pathlib.Path(re.search(r'#include "([^"]+ml5_w8a16_mmv\.cuh)"', src).group(1))
        if change is not None:
            text = cuh.read_text(encoding="utf-8")
            new = change(text)
            assert new != text, "the mutation found nothing to change"
            cu2 = pathlib.Path(d) / "ml5_w8a16_mmv.cuh"
            cu2.write_text(new, encoding="utf-8")
            src = src.replace(str(cuh), str(cu2))
        cu, out = pathlib.Path(d) / "cuda.cu", pathlib.Path(d) / "out"
        cu.write_text(src, encoding="utf-8")
        cmd = [_nvcc(), mode, str(cu), "-o", str(out), "-Xcompiler", "-fPIC", "-arch=sm_120"] + list(plan.get("extra_cuda_cflags", [])) \
            + ["-I" + str(pathlib.Path(i).resolve()) for i in _tvm_includes() + list(plan.get("extra_include_paths", []))]
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=1200)
        assert p.returncode == 0, f"nvcc rc={p.returncode}\n{(p.stdout + p.stderr)[-3000:]}"
        return out.read_text(encoding="utf-8") if mode == "-ptx" else ""


@functools.lru_cache(maxsize=1)
def _ptx():
    return _build("-ptx")


def _case(ptx, var, m, n, k, seed=0):
    """The variant's PTX on an [m, k] x [n, k] product -> (rel_rms, share of outputs equal to the float64 product rounded once)."""
    from flliper.test.ptx_emulator import Kernel

    ct, rt, kw, xs = var
    g = torch.Generator().manual_seed(seed)
    w = (torch.randn(n, k, generator=g) * 0.02 * 2.0 ** ((torch.arange(k) // 32) % 5).float()).to(torch.bfloat16)
    w[1, 32:64] = 0                                                       # a zero block: scale byte 0
    codes, sb = X.pack_mxfp8(w)
    codes[3, :32] = torch.arange(32, dtype=torch.uint8)                   # the subnormal codes and the first normal ones, both signs
    codes[4, :32] = torch.arange(32, dtype=torch.uint8) + 128
    sw = X.swizzle_128x4(sb)
    x = torch.randn(m, k, generator=g).to(torch.bfloat16)
    ref = x.double() @ X.dequant_mxfp8(codes, sb, torch.float64).t()
    guard = 4096
    bufs = {"W": codes.numpy().reshape(-1).copy(), "S": sw.numpy().copy(), "X": x.view(torch.int16).numpy().view(np.uint8).reshape(-1).copy(),
            "Y": np.full(m * n * 2 + guard, 0xAB, np.uint8)}
    Kernel(ptx, "mmv_kernelILi%dELi%dELi%dELi%dE" % var).run((n // (16 * rt), -(-m // (8 * ct))), 32 * rt * kw,
                                                            ["W", "S", "X", "Y", m, k // 128, 2 * k, n, k], bufs)
    assert (bufs["Y"][m * n * 2:] == 0xAB).all(), "written behind y"
    y = torch.from_numpy(bufs["Y"][:m * n * 2].view(np.int16).copy()).view(torch.bfloat16).view(m, n)
    return float((y.double() - ref).norm() / ref.norm()), float((y == ref.float().to(torch.bfloat16)).float().mean())


def _source():
    return (pathlib.Path(K.__file__).parent / "csrc" / "gemm" / "ml5_w8a16_mmv.cuh").read_text(encoding="utf-8")


def test_the_source_builds_the_modules_variants():
    macro = re.search(r"#define ML5_MMV_VARIANTS(.*?)\n\n", _source(), flags=re.S).group(1)
    assert tuple(tuple(int(v) for v in m) for m in re.findall(r"ML5_MMV\((\d+), (\d+), (\d+), (\d+)\)", macro)) == K.VARIANTS
    assert "Basalt v0.10.0" in _source() and "MIT" in _source()


@needs_nvcc
def test_every_variant_compiles_for_the_5090():
    _build("-c")


@needs_nvcc
@pytest.mark.parametrize("var", K.VARIANTS)
def test_the_kernels_ptx_is_the_w8a16_product(var):
    ct = var[0]
    for m, n, k in ((8 * ct, 128, 128 * var[2] + 128), (max(1, 8 * ct - 3), 256, 384), (min(64, 8 * ct + 1), 128, 256)):
        rel, eq = _case(_ptx(), var, m, n, k, seed=m)
        assert rel < 1.9e-3 and eq > 0.995, (var, m, n, k, rel, eq)


@needs_nvcc
@pytest.mark.parametrize("name, old, new", [
    ("the neighbouring block's scale", "((ra & 127) >> 5) * 4 + t;", "((ra & 127) >> 5) * 4 + (t ^ 1);"),
    ("the activations permuted another way", "* ldx_bytes + 64 * t;", "* ldx_bytes + 64 * (t ^ 1);"),
    ("a warp's sum dropped", "for (int w = 1; w < KW; ++w) v +=", "for (int w = 1; w < KW - 1; ++w) v +="),
])
def test_mutants_of_the_source_are_caught(name, old, new):
    ptx = _build("-ptx", lambda s: s.replace(old, new))
    rel, _ = _case(ptx, (1, 1, 8, 32), 8, 128, 1024)
    assert rel > 2e-2, f"{name}: rel_rms {rel:.2e} passed"


def test_config_answers_every_projection_and_row_count():
    for n, k in SHAPES:
        for m in range(1, K.ROWS_MAX + 1):
            ct, rt, kw, xs = var = K.config(m, n, k)
            assert var in K.VARIANTS, (m, n, k, var)
            assert 32 * rt * kw <= 1024 and n % (16 * rt) == 0 and kw <= max(1, k // 128), (m, n, k, var)


# ------------------------------------------------------------------------------------------------------------------------------- the wiring
@pytest.fixture
def env(monkeypatch):
    monkeypatch.delenv("FLLIPER_ML5_W8A16_DECODE_KERNEL", raising=False)
    monkeypatch.delenv("FLLIPER_ML5_MXFP8_ACT", raising=False)
    monkeypatch.delenv("FLLIPER_ML5_MXFP8_MTP_ACT", raising=False)
    X.w16_scratch_drop_for_tests()
    yield monkeypatch
    X.w16_scratch_drop_for_tests()


def test_the_decode_kernel_defaults_to_it_and_no_workspace_is_booked(env, tmp_path):
    from flliper.srt import formhp_construct as fc

    here = os.path.dirname(os.path.abspath(__file__))
    shutil.copy(os.path.join(here, "nc_ref_nano_params.json"), tmp_path / "params.json")
    assert X.decode_kernel() == "mmv"
    item, mib, why = fc.ml5_w16_sk_item(str(tmp_path))
    assert item == X.W16_SK_ITEM and mib == 0, (item, mib, why)
    env.setenv("FLLIPER_ML5_W8A16_DECODE_KERNEL", "gemv")
    assert X.decode_kernel() == "gemv" and fc.ml5_w16_sk_item(str(tmp_path))[1] > 0
    env.setenv("FLLIPER_ML5_W8A16_DECODE_KERNEL", "tile")
    assert X.decode_kernel() == "tile" and fc.ml5_w16_sk_item(str(tmp_path))[1] == 0
    env.setenv("FLLIPER_ML5_W8A16_DECODE_KERNEL", "b12x")
    with pytest.raises(ValueError):
        X.decode_kernel()


def test_the_product_takes_it_where_it_runs_and_names_the_fallback(env, caplog):
    v = X.MxView(torch.zeros(128, 256, dtype=torch.uint8), torch.zeros(X.swizzled_bytes(128, 256), dtype=torch.uint8), "own", "wq", act="bf16")
    x = torch.zeros(4, 256, dtype=torch.bfloat16)
    calls = []
    env.setattr(K, "mmv", lambda a, c, s, cfg=None: calls.append(("mmv", tuple(a.shape))) or torch.zeros(4, 128, dtype=torch.bfloat16))
    env.setattr(K, "unfit_device", lambda d: None)
    W = X._w16_kernels()
    env.setattr(W, "w8a16", lambda a, c, s: calls.append(("tile", tuple(a.shape))) or torch.zeros(int(a.shape[0]), 128, dtype=torch.bfloat16))
    X.w16_product(x, v)
    assert calls == [("mmv", (4, 256))]
    env.setattr(K, "unfit_device", lambda d: "compute capability 8.6 (the 256-bit loads need 10.0+)")
    with caplog.at_level("INFO"):
        X.w16_product(x, v)
        X.w16_product(x, v)
    assert calls[1:] == [("tile", (4, 256))] * 2
    assert sum("compute capability 8.6" in r.getMessage() for r in caplog.records) == 1, "the fallback is named once"
