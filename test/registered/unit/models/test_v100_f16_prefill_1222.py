"""nemochonk-1222 (v100, prefill; FP16 in the prefill if the whole cold prompt gains 10 % and practically no accuracy is lost):
jit_kernel/ml5_w8a16_f16gemm -- the MXFP8 weights as stored x a pass's BF16 rows, FP16 tensor-core sums folded into FP32. No card:

  * the COMPILE PROBE: the source load_jit hands the compiler builds for sm_120 (ptxas included); source and module name the same folds;
  * the kernels' own PTX, executed by flliper.test.ptx_emulator (tensor maps, mbarriers, ldmatrix, FP16 accumulation with nearest rounding): every fold,
    whole and partly filled activation tiles, against the float64 product -- subnormal codes, zero blocks, rows of very different size;
  * OVERFLOW: the largest products there are stay finite in FP16 (the bound the kernel is built on); with a reference scale that is too small the FP16
    sums do overflow -- the block is computed again with FP32 sums, right, and counted; a non-finite activation touches its own row only and is counted;
  * THE HALVES (fold 0): the kernel's hi / lo codes and scale bytes are halves_ref's; their sum IS the BF16 value down to 2^-13 of the run's largest and off
    by at most 2^-21 of it below; zeros, both signs, subnormals, runs of very different size; a non-finite value makes its row NaN and is counted; the
    product is the float64 product rounded once (rel_rms equal to the best a BF16 output can do);
  * MUTANTS of the source are caught: the neighbouring block's scale, another activation order, a fold left out, no second pass, the lower half left out;
  * the wiring: the default is the BF16 GEMM, the switch turns the kernel on for the prefill's rows only, what does not fit stays on BF16 by name, the
    counters name what moved.
"""
import contextlib
import functools
import os
import pathlib
import re
import subprocess
import sys
import tempfile
from unittest import mock

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from test_v100_w8a16_mmv_1222 import SHAPES, _nvcc, _Stop, _tvm_includes, needs_nvcc  # noqa: E402

from flliper.jit_kernel import ml5_w8a16_f16gemm as G  # noqa: E402
from flliper.srt.models import ml5_mxfp8 as X  # noqa: E402

CUH = pathlib.Path(G.__file__).parent / "csrc" / "gemm" / "ml5_w8a16_f16gemm.cuh"
#: the kernel's shared memory (csrc: SMEM_BYTES)
SMEM = 2 * (2 * 128 * 128 + 128 * 128 + 2 * 512) + 2 * 2 * 8 + 8


def _build(mode, change=None):
    """nvcc on what load_jit hands tvm_ffi for sm_120 (``mode`` "-c" with ptxas, "-ptx"); ``change``: a function on the .cuh's text."""
    import tvm_ffi.cpp as cpp

    from flliper.jit_kernel import utils as ju

    plan = {}

    def fake(name, **kw):
        plan.update(kw)
        raise _Stop()

    with tempfile.TemporaryDirectory(prefix="f16-tvm-") as cache, mock.patch.dict(os.environ, {"TVM_FFI_CACHE_DIR": cache}), \
            mock.patch.object(cpp, "load_inline", fake), ju.override_jit_cuda_arch(12, 0):
        with contextlib.suppress(_Stop):
            G._jit_module.__wrapped__()
    assert ju.get_jit_cuda_arch().target_name != "12.0a", "the target override ends with the build"
    src = "\n".join(plan["cuda_sources"]) + "\n"
    with tempfile.TemporaryDirectory(prefix="f16-nvcc-") as d:
        if change is not None:
            text = CUH.read_text(encoding="utf-8")
            new = change(text)
            assert new != text, "the mutation found nothing to change"
            cu2 = pathlib.Path(d) / CUH.name
            cu2.write_text(new, encoding="utf-8")
            src = src.replace(re.search(r'#include "([^"]+ml5_w8a16_f16gemm\.cuh)"', src).group(1), str(cu2))
        cu, out = pathlib.Path(d) / "cuda.cu", pathlib.Path(d) / "out"
        cu.write_text(src, encoding="utf-8")
        cmd = [_nvcc(), mode, str(cu), "-o", str(out), "-Xcompiler", "-fPIC"] + (["-arch=compute_120a"] if mode == "-ptx" else ["-gencode", "arch=compute_120a,code=sm_120a"]) + list(plan.get("extra_cuda_cflags", [])) \
            + ["-I" + str(pathlib.Path(i).resolve()) for i in _tvm_includes() + list(plan.get("extra_include_paths", []))]
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=1200)
        assert p.returncode == 0, f"nvcc rc={p.returncode}\n{(p.stdout + p.stderr)[-3000:]}"
        return out.read_text(encoding="utf-8") if mode == "-ptx" else ""


@functools.lru_cache(maxsize=1)
def _ptx():
    return _build("-ptx")


def _operands(m, n, k, seed=0):
    g = torch.Generator().manual_seed(seed)
    w = (torch.randn(n, k, generator=g) * 0.02 * 2.0 ** ((torch.arange(k) // 32) % 5).float()).to(torch.bfloat16)
    w[1, 32:64] = 0                                                       # a zero block: scale byte 0
    codes, sb = X.pack_mxfp8(w)
    codes[3, :32] = torch.arange(32, dtype=torch.uint8)                   # the subnormal codes and the first normal ones, both signs
    codes[4, :32] = torch.arange(32, dtype=torch.uint8) + 128
    x = (torch.randn(m, k, generator=g) * 2.0 ** torch.randint(-9, 9, (m, 1), generator=g)).to(torch.bfloat16)
    if m > 2:
        x[1] = 0                                                          # a zero row keeps the scale 1
    return x, codes, sb


def _run(ptx, fold, x, codes, sb, sref=None, keep=None):
    """Both kernels' PTX -> (y, the float64 product, counts)."""
    from flliper.test.ptx_emulator import Kernel, TensorMap

    m, k, n = int(x.shape[0]), int(x.shape[1]), int(codes.shape[0])
    sref = int(sb.max()) if sref is None else sref
    tiles = -(-m // 128)
    b = {"X": x.contiguous().view(torch.uint8).numpy().reshape(-1).copy(), "X16": np.zeros(m * k * 2, np.uint8), "C": np.zeros(8, np.uint8),
         "BACK": np.zeros(m * 4 if fold else tiles * 128 * (k // 32), np.uint8)}
    if fold:
        Kernel(ptx, "widen_kernel").run((m, 1), 256, ["X", k // 2, k, "X16", "BACK"], b)
    else:
        Kernel(ptx, "halves_kernel").run((m, 1), 128, ["X", k // 2, k, "X16", "BACK", "C"], b)
    b.update(W=codes.numpy().reshape(-1).copy(), S=X.swizzle_128x4(sb).numpy().copy(), Y=np.full(m * n * 2 + 256, 0xAB, np.uint8))
    maps = [TensorMap("X16", 2 * k, m, 128, 128), TensorMap("W", k, n, 128, 128)]
    with np.errstate(over="ignore", invalid="ignore"):
        Kernel(ptx, f"gemm_kernelILi{fold}E").run((n // 128 * tiles, 1), 288, [maps, "S", "BACK", "Y", "C", m, tiles, k // 128, n, sref, 2.0 ** (sref - 127) if fold else 1.0], b,
                                                  dynamic_shared=SMEM)
    assert (b["Y"][m * n * 2:] == 0xAB).all(), "written behind y"
    y = torch.from_numpy(b["Y"][:m * n * 2].view(np.int16).copy()).view(torch.bfloat16).view(m, n)
    if keep is not None:
        keep.update(b)
    return y, x.double() @ X.dequant_mxfp8(codes, sb, torch.float64).t(), tuple(int(v) for v in b["C"].view(np.uint32))


def _rel(y, ref):
    """rel_rms of the rows, each against its own size (the rows differ by powers of two)."""
    rows = ref.norm(dim=1) > 0
    return float(((y.double() - ref)[rows].norm(dim=1) / ref[rows].norm(dim=1)).pow(2).mean().sqrt())


def test_source_and_module_name_the_same_folds():
    src = CUH.read_text(encoding="utf-8")
    assert tuple(int(v) for v in re.findall(r"ML5_F16\((\d+)\)", re.search(r"#define ML5_F16_FOLDS(.*)", src).group(1))) == G.FOLDS + (G.HALVES,)
    assert G.FOLD in G.FOLDS and max(G.FOLDS) * 2 * X.E4M3_MAX < G.F16_MAX, "the bound the kernel is built on"
    assert "Apache-2.0" in src and "NInfer" in src
    assert SMEM > 48 << 10 and re.search(r"cudaFuncSetAttribute\(gemm_kernel<F>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES\)", src), \
        "without the attribute the card refuses the launch (bench window 2)"


@needs_nvcc
def test_it_compiles_for_the_5090():
    _build("-c")


@needs_nvcc
@pytest.mark.parametrize("fold", G.FOLDS)
def test_the_kernels_ptx_is_the_w8a16_product(fold):
    for m, n, k in ((130, 256, 384), (5, 128, 128), (128, 128, 640)):
        x, codes, sb = _operands(m, n, k, seed=fold + m)
        y, ref, counts = _run(_ptx(), fold, x, codes, sb)
        assert _rel(y, ref) < 1.85e-3 and counts == (0, 0), (fold, m, n, k, _rel(y, ref), counts)
        assert (y[ref.norm(dim=1) == 0] == 0).all()


@needs_nvcc
def test_the_largest_products_stay_finite():
    codes, sb = torch.full((128, 256), 0x7E, dtype=torch.uint8), torch.full((128, 8), 121, dtype=torch.uint8)      # every weight 448 * 2^-6
    x = torch.full((3, 256), 1.9921875).to(torch.bfloat16)                                                      # BF16's last value below 2
    y, ref, counts = _run(_ptx(), 64, x, codes, sb)
    assert counts == (0, 0) and torch.isfinite(y).all() and _rel(y, ref) < 4e-3
    assert G.bound(codes, sb, 121, 64) == 64 * 2 * 448.0


@needs_nvcc
def test_an_overflow_is_computed_again_and_counted():
    codes, sb = X.pack_mxfp8(torch.full((256, 384), 0.02).to(torch.bfloat16))
    x = torch.full((130, 384), 1.5).to(torch.bfloat16)
    y, ref, counts = _run(_ptx(), 64, x, codes, sb, sref=int(sb.max()) - 5)               # a stale reference scale: 2^5 too small
    assert counts == (4, 0) and _rel(y, ref) < 4e-3, (counts, _rel(y, ref))
    x, codes, sb = _operands(5, 128, 256, seed=9)
    x[2, 7] = float("inf")
    y, ref, counts = _run(_ptx(), 64, x, codes, sb)
    others = [0, 3, 4]
    assert counts == (1, 1) and not torch.isfinite(y[2]).all() and _rel(y[others], ref[others]) < 1.85e-3, counts


@needs_nvcc
@pytest.mark.parametrize("name, old, new", [
    ("the neighbouring block's scale", "(sc[mr] >> (8 * (j >> 1)))", "(sc[mr] >> (8 * ((j >> 1) ^ 1)))"),
    ("the activations in another order", "return s < 8 ? 2 * (s & 6) + (s & 1) : 2 * (s & 6) + 2 + (s & 1);", "return s;"),
    ("a fold left out", "if (!WIDE && j % STEPS == STEPS - 1) {", "if (!WIDE && j == STEPS - 1) {"),
])
def test_mutants_of_the_source_are_caught(name, old, new):
    x, codes, sb = _operands(40, 128, 256, seed=4)
    y, ref, _ = _run(_build("-ptx", lambda s: s.replace(old, new)), 64, x, codes, sb)
    assert not _rel(y, ref) < 2e-2, f"{name}: rel_rms {_rel(y, ref):.2e} passed"


@needs_nvcc
def test_the_halves_are_the_activation_and_their_product_is_rounded_once():
    x, codes, sb = _operands(130, 256, 384, seed=11)
    g = torch.Generator().manual_seed(12)
    x = (x.float() * 2.0 ** torch.randint(-12, 13, (130, 12), generator=g).repeat_interleave(32, dim=1)).to(torch.bfloat16)       # runs of very different size
    x[5, 32:64], x[6, 40:44] = 0, torch.tensor([-0.0, 0.0, 1.0, -1.0]).to(torch.bfloat16)
    x[7] = -x[8]
    keep = {}
    y, ref, counts = _run(_ptx(), G.HALVES, x, codes, sb, keep=keep)
    hi, lo, s = G.halves_ref(x)
    got = torch.from_numpy(keep["X16"].copy()).view(130, 2, 384)
    assert torch.equal(got[:, 0], hi) and torch.equal(got[:, 1], lo), "the kernel's halves are the rule's"
    words = torch.from_numpy(keep["BACK"].copy()).view(2, 3, 128, 4).permute(0, 2, 1, 3).reshape(256, 12)[:130]
    assert torch.equal(words, s), "scale bytes [tile][span][row][run]"
    v, big = G.halves_value(hi, lo, s), x.double().abs().view(130, 12, 32).amax(-1, keepdim=True)
    err, a = (v - x.double()).abs().view(130, 12, 32), x.double().abs().view(130, 12, 32)
    assert (err[a >= big * 2.0 ** -13] == 0).all(), "exact down to 2^-13 of the run's largest"
    assert (err <= big * 2.0 ** -21).all() and bool((err > 0).any()), "the rest within 2^-21 of it (and the case holds such values)"
    best = _rel(ref.float().to(torch.bfloat16), ref)
    assert counts == (0, 0) and _rel(y, ref) < best * 1.001 and float((y == ref.float().to(torch.bfloat16)).float().mean()) > 0.999, (_rel(y, ref), best)


@needs_nvcc
def test_the_halves_edges():
    x, codes, sb = _operands(6, 128, 256, seed=13)
    x[0] = 0
    x[1, 3], x[2, 200] = float("inf"), float("nan")
    x[3] = (x[3].float() * 2.0 ** 60).to(torch.bfloat16)
    x[4] = (x[4].float() * 2.0 ** -60).to(torch.bfloat16)
    y, ref, counts = _run(_ptx(), G.HALVES, x, codes, sb)
    assert (y[0] == 0).all() and torch.isnan(y[1]).all() and torch.isnan(y[2]).all() and counts == (0, 2), "a non-finite value never becomes a number"
    assert torch.isfinite(y[3:]).all() and _rel(y[3:], ref[3:]) < 1.85e-3
    top = torch.full((3, 256), 1.9921875).to(torch.bfloat16)
    y, ref, _ = _run(_ptx(), G.HALVES, top, torch.full((128, 256), 0x7E, dtype=torch.uint8), torch.full((128, 8), 121, dtype=torch.uint8))
    assert _rel(y, ref) < 4e-3


@needs_nvcc
def test_the_lower_half_is_needed():
    x, codes, sb = _operands(40, 128, 256, seed=14)
    ptx = _build("-ptx", lambda s: re.sub(r"mma_mx\(acc\[mt\]\[mr\], lo\[mt\][^;]*;", "", s))
    y, ref, _ = _run(ptx, G.HALVES, x, codes, sb)
    assert _rel(y, ref) > 1e-2, "8-bit activations: caught"


@needs_nvcc
def test_without_the_second_pass_an_overflow_would_reach_the_output():
    ptx = _build("-ptx", lambda s: s.replace("if (!HALVES && bad()) *again = 1u;", "if (false) *again = 1u;"))
    codes, sb = X.pack_mxfp8(torch.full((128, 256), 0.02).to(torch.bfloat16))
    y, _, counts = _run(ptx, 64, torch.full((3, 256), 1.5).to(torch.bfloat16), codes, sb, sref=int(sb.max()) - 5)
    assert counts == (0, 0) and not torch.isfinite(y).any()


def test_the_launches_fit_the_scratch_and_the_waves():
    cap = 72 << 20
    for n, k in SHAPES:
        for m in (65, 1024, 7359, 8192, 14718):
            c = G.chunk_rows(m, n, k, cap, 170)
            assert c % 128 == 0 and 128 <= c and c * (2 * k + k // 32) <= cap, (m, n, k, c)
    assert G.chunk_rows(7359, 18432, 3072, cap, 170) == 58 * 128, "one launch where everything fits"
    r, t, c = 3072 // 128, 58, G.chunk_rows(7359, 3072, 12288, cap, 170) // 128
    assert (t // c) * -(-(r * c) // 170) + -(-(r * (t % c)) // 170) == 9, "nine waves of 170 blocks, the fewest"


# ------------------------------------------------------------------------------------------------------------------------------- the wiring
@pytest.fixture
def env(monkeypatch):
    for nm in ("KERNEL", "FOLD", "BF16"):
        monkeypatch.delenv(f"FLLIPER_ML5_W8A16_PREFILL_{nm}", raising=False)
    monkeypatch.delenv("FLLIPER_ML5_MXFP8_ACT", raising=False)
    X.w16_scratch_drop_for_tests()
    X._F16_COUNTS.clear()
    yield monkeypatch
    X.w16_scratch_drop_for_tests()
    X._F16_COUNTS.clear()


def _view(n=256, k=256, label="blocks.7.mixer.wo"):
    v = X.MxView(torch.zeros(n, k, dtype=torch.uint8), torch.full((X.swizzled_bytes(n, k),), 119, dtype=torch.uint8), "own", "wo", act="bf16")
    v.label = label
    return v


def test_the_switch_turns_it_on_for_the_prefills_rows_only(env, caplog):
    v, calls = _view(), []
    X.w16_scratch_make("cpu", 8 << 20)
    W = X._w16_kernels()
    env.setattr(G, "unfit_device", lambda d: None)
    env.setattr(G, "gemm", lambda x, c, s, sref, buf, cnt, fold: calls.append(("f16" if fold else "halves", int(x.shape[0]), sref, fold, int(cnt.numel()))) or x.new_zeros(x.shape[0], 256))
    env.setattr(W, "unpack_bf16", lambda c, s, buf, a, b: calls.append(("unpack", b - a)) or torch.zeros(b - a, 256, dtype=torch.bfloat16))
    env.setattr(X, "_decode_product", lambda x, w, way: calls.append(("decode", int(x.shape[0]))) or x.new_zeros(x.shape[0], 256))
    env.setattr(X, "decode_way", lambda x, w, kern=None: "mmv")
    rows, few = torch.zeros(300, 256, dtype=torch.bfloat16), torch.zeros(8, 256, dtype=torch.bfloat16)
    assert X.prefill_kernel() == "halves", "the decision of 22.12. after the acceptance"
    X.w16_product(rows, v)
    assert calls == [("halves", 300, 119, 0, 2)]
    calls.clear()
    env.setenv("FLLIPER_ML5_W8A16_PREFILL_KERNEL", "cublas")
    X.w16_product(rows, v)
    env.setenv("FLLIPER_ML5_W8A16_PREFILL_KERNEL", "f16")
    X.w16_product(rows, v)
    X.w16_product(few, v)
    assert calls == [("unpack", 256), ("f16", 300, 119, G.FOLD, 2), ("decode", 8)]
    env.setenv("FLLIPER_ML5_W8A16_PREFILL_FOLD", "32")
    env.setenv("FLLIPER_ML5_W8A16_PREFILL_BF16", "blocks.71.*, *.w2")
    X.w16_product(rows, v)
    kept = _view(label="blocks.71.moe.w2")
    with caplog.at_level("INFO"):
        X.w16_product(rows, kept)
        X.w16_product(rows, kept)
    assert calls[3:] == [("f16", 300, 119, 32, 2), ("unpack", 256), ("unpack", 256)]
    assert sum("blocks.71.moe.w2 stays on the BF16 GEMM" in r.getMessage() for r in caplog.records) == 1, "named once"
    env.setenv("FLLIPER_ML5_W8A16_PREFILL_KERNEL", "halves")
    X.w16_product(rows, v)
    X.w16_product(few, v)
    assert calls[6:] == [("halves", 300, 119, 0, 2), ("decode", 8)]
    env.setenv("FLLIPER_ML5_W8A16_PREFILL_KERNEL", "f16")
    del calls[6:]
    env.setenv("FLLIPER_ML5_W8A16_PREFILL_FOLD", "128")
    X.w16_product(rows, v)
    env.setenv("FLLIPER_ML5_W8A16_PREFILL_KERNEL", "fp8")
    X.w16_product(rows, v)
    assert calls[6:] == [("f16", 300, 119, G.FOLD, 2), ("halves", 300, 119, 0, 2)], "a wrong word in the switch file stops no request"


def test_the_log_says_which_way_really_computed_once_a_change(env, caplog):
    v, kept = _view(), _view(label="blocks.71.moe.w2")
    X.w16_scratch_make("cpu", 8 << 20)
    env.setattr(X, "_PREFILL_WAY", [None])
    env.setattr(G, "unfit_device", lambda d: None)
    env.setattr(G, "gemm", lambda x, c, s, sref, buf, cnt, fold: x.new_zeros(x.shape[0], 256))
    env.setattr(X._w16_kernels(), "unpack_bf16", lambda c, s, buf, a, b: torch.zeros(b - a, 256, dtype=torch.bfloat16))
    rows = torch.zeros(300, 256, dtype=torch.bfloat16)

    def said(way, view=v, n=2, **kw):
        caplog.clear()
        env.setenv("FLLIPER_ML5_W8A16_PREFILL_KERNEL", way)
        with caplog.at_level("INFO"):
            for _ in range(n):
                X.w16_product(rows, view, **kw)
        return [r.getMessage() for r in caplog.records if "ML5-W8A16 PREFILL the products are computed by" in r.getMessage()]

    env.setenv("FLLIPER_ML5_W8A16_PREFILL_BF16", "blocks.71.*")
    assert len(said("cublas")) == 1
    assert said("halves", kept) == []                                    # kept on the BF16 GEMM: the new way has not computed anything yet
    got = said("halves")
    assert len(got) == 1 and "by halves now (before: unpack" in got[0] and "300 rows" in got[0]
    assert said("halves", kept) == [] and said("halves") == []           # one projection beside it changes nothing
    assert said("halves", how="unpack") == []                            # a forced way (selftest, bench) is not the server's
    assert "by cublas now (before: halves" in said("cublas")[0]


def test_one_line_a_minute_says_which_way_ran_and_what_was_not_finite(env, caplog):
    clock = [0.0]
    w = X.PrefillWays(lambda: clock[0])
    env.setattr(X, "_F16_COUNTS", {})
    c = X.f16_counts("cpu")
    a = _view(label="blocks.3.mixer.w_in")
    c.of(a)[1] += 2
    c.host.copy_(c.card)
    with caplog.at_level("INFO"):
        for t in (0.0, 10.0, 59.0):
            clock[0] = t
            for nm in ("blocks.3.mixer.w_in", "blocks.3.mixer.w_out"):
                w.note("halves", nm, 7359 if t else 4096, "cpu")
        assert not caplog.records
        clock[0] = 61.0
        w.note("unpack", "head", 300, "cpu")
        assert len(caplog.records) == 1
        got = caplog.records[0].getMessage()
        assert "last 61 s: halves 6 products of 2 projections (each up to 3x, up to 7359 rows); cublas 1 products of 1 projections" in got
        assert "since boot: 2 non-finite activation row(s) / block(s), 0 block(s) computed again" in got
        clock[0] = 100.0
        w.note("halves", "head", 300, "cpu")
        assert len(caplog.records) == 1                       # a new minute began with the line
        clock[0] = 500.0                                      # after a pause: the first product of the next pass carries the line
        w.note("halves", "head", 300, "cpu")
        assert "last 439 s: halves 2 products" in caplog.records[1].getMessage()


def test_what_does_not_fit_is_said():
    x, c = torch.zeros(300, 256, dtype=torch.bfloat16), torch.zeros(256, 256, dtype=torch.uint8)
    s = torch.zeros(X.swizzled_bytes(256, 256), dtype=torch.uint8)
    assert G.unfit(x, c, s, 1 << 20) is None
    assert "off the 128 grid" in G.unfit(x, c[:96], s, 1 << 20)
    assert "gaps" in G.unfit(torch.zeros(300, 512, dtype=torch.bfloat16)[:, ::2], c, s, 1 << 20)
    assert "scratch" in G.unfit(x, c, s, 1 << 15)
    assert G.unfit_device(torch.device("cpu")) is not None


def test_the_counters_name_what_moved_once(env, caplog):
    c = X.F16Counts("cpu")
    a, b = _view(label="blocks.3.mixer.w_in"), _view(label="mtp.proj")
    c.of(a)
    c.of(b)[0] += 3
    c.of(b)[1] += 1
    with caplog.at_level("WARNING"):
        assert c.read() == [("mtp.proj", 3, 1)] and c.read() == []
        c.of(a)[0] += 2
        assert c.read() == [("blocks.3.mixer.w_in", 2, 0)]
    assert len(caplog.records) == 2 and "mtp.proj=3/1" in caplog.records[0].getMessage()


def test_the_boot_line_names_every_projections_bound(env):
    env.setattr(G, "unfit_device", lambda d: None)
    g = torch.Generator().manual_seed(1)
    vs = []
    for i, scale in enumerate((0.02, 0.3)):
        v = X.MxView(torch.empty(128, 256, dtype=torch.uint8), torch.empty(X.swizzled_bytes(128, 256), dtype=torch.uint8), "own", "wo", act="bf16")
        v.fill((torch.randn(128, 256, generator=g) * scale).to(torch.bfloat16))
        v.label = f"blocks.{i}.mixer.wo"
        vs.append(v)
        w = v.dequant(torch.float64)
        assert v.smax() == int(v.sbytes().max())
        assert G.bound(v.codes, v.sbytes(), v.smax(), 64) == pytest.approx(float(2 * w.abs().view(128, 4, 64).sum(-1).max()) * 2.0 ** (127 - v.smax()), rel=1e-6)
    line = X.f16_boot_text(vs)
    assert "way=halves" in line and all(f"blocks.{i}.mixer.wo=" in line for i in (0, 1)) and "of 65504" in line, line
    vs[0].fill(torch.full((128, 256), 3.0).to(torch.bfloat16))
    assert vs[0].smax() == int(vs[0].sbytes().max()), "a new weight drops the kept scale"


def test_the_switch_file_carries_it():
    from flliper.srt import formhp_pf2b_switches as sw

    assert {"FLLIPER_ML5_W8A16_PREFILL_KERNEL", "FLLIPER_ML5_W8A16_PREFILL_FOLD", "FLLIPER_ML5_W8A16_PREFILL_BF16"} <= set(sw.NAMES)


def test_the_labels_are_the_places_in_the_model():
    from flliper.srt.models import mistral_large_5 as M

    m = torch.nn.Module()
    m.blocks = torch.nn.ModuleDict({"5": torch.nn.Module()})
    b = m.blocks["5"]
    b.register_parameter("w1", torch.nn.Parameter(torch.zeros(128, 128, dtype=torch.uint8), requires_grad=False))
    b.register_parameter("w1__mxs", torch.nn.Parameter(torch.zeros(X.swizzled_bytes(128, 128), dtype=torch.uint8), requires_grad=False))
    b._mx_rules, b._mx_parts = {"w1": "own"}, {"w1": "qat"}
    assert M.mx_bind(m) == 1 and b.w1.mx.label == "blocks.5.w1"
    assert M.mx_bind(b, "mtp") == 1 and b.w1.mx.label == "mtp.w1"


# ------------------------------------------------------------------------------------------------------- the measuring modes (condition 2 a, 2 c)
def test_the_shadow_measures_both_kernels_against_the_exact_product(env, tmp_path):
    """The served output is a product with a known error, the other kernel's another one: the table must give both back, and the largest partial sum."""
    from flliper.srt import ml5_prefill_shadow as S

    S.reset()
    env.setenv("FLLIPER_ML5_PREFILL_SHADOW", "2:f16")
    env.setenv("FLLIPER_ML5_PREFILL_SHADOW_FILE", str(tmp_path / "shadow.json"))
    g = torch.Generator().manual_seed(2)
    v = X.MxView(torch.empty(256, 384, dtype=torch.uint8), torch.empty(X.swizzled_bytes(256, 384), dtype=torch.uint8), "own", "wo", act="bf16")
    v.fill((torch.randn(256, 384, generator=g) * 0.02).to(torch.bfloat16))
    v.label = "blocks.9.mixer.wo"
    x = (torch.randn(200, 384, generator=g) * 2.0 ** torch.randint(-4, 5, (200, 1), generator=g)).to(torch.bfloat16)
    w = v.dequant(torch.float64)
    exact = x.double() @ w.t()
    served, seen = (exact * 1.01).float(), []
    looked = [S.look(x, v, served, "unpack", lambda rows, way: seen.append((int(rows.shape[0]), way)) or (rows.double() @ w.t() * 1.03).float()) for _ in range(4)]
    assert looked == [True, False, True, False] and seen == [(S.ROWS, "f16")] * 2, "every second product"
    for word, want in (("0", (0, "")), ("", (0, "")), ("3", (3, "")), ("3:halves", (3, "halves")), ("3:fp8", (0, "")), ("x", (0, ""))):
        env.setenv("FLLIPER_ML5_PREFILL_SHADOW", word)
        assert S.wanted() == want, word
    r = S.table()["blocks.9.mixer.wo"]
    assert r["looks"] == 2 and r["rows"] == 2 * S.ROWS and r["served"] == "unpack" and (r["n"], r["k"], r["rows_pass"]) == (256, 384, 200)
    assert r["served_rel"] == pytest.approx(0.01, rel=1e-3) and r["other_rel"] == pytest.approx(0.03, rel=1e-3)
    assert r["served_nonfinite"] == r["other_nonfinite"] == 0
    rows = torch.tensor(S.spread(200))
    xs = x[rows].double()
    xs = xs / 2.0 ** torch.floor(torch.log2(xs.abs().amax(1, keepdim=True)))
    steps = torch.einsum("rsk,nsk->srn", xs.view(-1, 24, 16), (w * 2.0 ** (127 - v.smax())).view(-1, 24, 16)).view(6, 4, -1).cumsum(1)
    assert r["partial"] == pytest.approx(float(steps.abs().max()), rel=1e-5) and r["partial"] <= G.bound(v.codes, v.sbytes(), v.smax(), 64)
    import json

    S.flush()
    assert json.load(open(tmp_path / "shadow.json"))["projections"]["blocks.9.mixer.wo"]["looks"] == 2
    env.setenv("FLLIPER_ML5_PREFILL_SHADOW", "0")
    assert not S.look(x, v, served, "unpack", None)
    S.reset()


def test_the_logit_tap_writes_only_the_named_requests_rows(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from flliper.srt import ml5_logit_tap as T
    from flliper.srt.model_executor.forward_batch_info import ForwardMode

    monkeypatch.setenv("FLLIPER_ML5_LOGIT_TAP_DIR", str(tmp_path))
    hidden = torch.arange(30, dtype=torch.float32)[:, None].expand(30, 4).to(torch.bfloat16)
    fb = SimpleNamespace(forward_mode=ForwardMode.EXTEND, rids=["user-1", "v100tap-a/1"], extend_seq_lens=torch.tensor([10, 20]))
    pos = torch.cat((torch.arange(10), torch.arange(100, 120)))
    for off in ("", "0", "8", "0:v100tap", ":v100tap"):
        monkeypatch.setenv("FLLIPER_ML5_LOGIT_TAP", off)
        assert T.take(hidden, pos, fb) == [], off
    monkeypatch.setenv("FLLIPER_ML5_LOGIT_TAP", "8:v100tap")
    files = T.take(hidden, pos, fb)
    assert [os.path.basename(f) for f in files] == ["v100tap-a_1_100.pt"] == os.listdir(tmp_path), "the other request is never written"
    got = torch.load(files[0], weights_only=True)
    assert got["positions"].tolist() == [103, 111, 119] and got["hidden"][:, 0].tolist() == [13.0, 21.0, 29.0] and got["rows"] == 20
    fb.forward_mode = ForwardMode.DECODE
    assert T.take(hidden, pos, fb) == []
