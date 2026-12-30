# SPDX-License-Identifier: Apache-2.0
"""qwen-uebertrag-1223 (q4): the boundary between two halves of a decoder layer in a PROMPT pass through Basalt's kernels (jit_kernel/hc_prompt_basalt).

No card here. The kernels' own PTX, built by nvcc for sm_120, runs in flliper.test.ptx_emulator:
  * hc_read (with and without a half to write), hc_silu, hc_up_mix and hc_write against the float64 form of the same arithmetic, at the model's shape (N 2560, rank 320)
    and at a small one, rows below / at / above the 128-token tile; nothing written outside the outputs, nothing read outside the operands;
  * the chain of both kernels on the same streams as today's chain (combine, hc_norm, mix): inside the tolerance contract, on average closer to the float64 form;
  * MUTANTS of the source are caught: the norm without its one, the injection of the neighbouring stream, a mix that forgets a stream's scale, a token tile off by one.
"""

from __future__ import annotations

import contextlib
import functools
import os
import pathlib
import re
import shutil
import subprocess
import tempfile
from unittest import mock

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.jit_kernel import hc_prompt_basalt as K  # noqa: E402

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=180, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass

SMALL, MODEL = (256, 64), (2560, 320)
EPS = 1e-6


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


def _plan(shape, arch=(12, 0)):
    """What load_jit hands tvm_ffi for the module (no device)."""
    import tvm_ffi.cpp as cpp

    from flliper.jit_kernel import utils as ju

    got = {}

    def fake(name, **kw):
        got.update(kw)
        raise _Stop()

    fn = getattr(K._jit_hc_prompt_module, "__wrapped__", K._jit_hc_prompt_module)
    with tempfile.TemporaryDirectory(prefix="hcp-tvm-") as cache, mock.patch.dict(os.environ, {"TVM_FFI_CACHE_DIR": cache}), \
            mock.patch.object(cpp, "load_inline", fake), ju.override_jit_cuda_arch(*arch):
        with contextlib.suppress(_Stop):
            fn(*shape)
    assert "cuda_sources" in got, "load_jit never reached the compiler"
    return got


def _build(shape, mode, change=None, arch=(12, 0)):
    plan = _plan(shape, arch)
    src = "\n".join(plan["cuda_sources"]) + "\n"
    with tempfile.TemporaryDirectory(prefix="hcp-nvcc-") as d:
        cuh = pathlib.Path(re.search(r'#include "([^"]+hc_prompt_basalt\.cuh)"', src).group(1))
        if change is not None:
            text = cuh.read_text(encoding="utf-8")
            new = change(text)
            assert new != text, "the mutation found nothing to change"
            cu2 = pathlib.Path(d) / "hc_prompt_basalt.cuh"
            cu2.write_text(new, encoding="utf-8")
            src = src.replace(str(cuh), str(cu2))
        cu, out = pathlib.Path(d) / "cuda.cu", pathlib.Path(d) / "out"
        cu.write_text(src, encoding="utf-8")
        cmd = [_nvcc(), mode, str(cu), "-o", str(out), "-Xcompiler", "-fPIC", f"-arch=sm_{arch[0]}{arch[1]}"] + (["-Xptxas", "-v"] if mode == "-c" else []) \
            + list(plan.get("extra_cuda_cflags", [])) + ["-I" + str(pathlib.Path(i).resolve()) for i in _tvm_includes() + list(plan.get("extra_include_paths", []))]
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=1200)
        assert p.returncode == 0, f"nvcc rc={p.returncode}\n{(p.stdout + p.stderr)[-3000:]}"
        return out.read_text(encoding="utf-8") if mode == "-ptx" else p.stdout + p.stderr


@functools.lru_cache(maxsize=4)
def _ptx(shape):
    return _build(shape, "-ptx")


# ---- operands and buffers ------------------------------------------------------------------------------------------------------------------------------------------
def _case(shape, rows, seed=0):
    """A stream with one large channel a token (the model's streams have them), a half's output, its dots, the layer's weights -- all in the model's dtypes."""
    n, lr = shape
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g, dtype=torch.float32)  # noqa: E731
    x = r(rows, 4 * n) * torch.exp(r(rows, 1))
    x[:, 7] *= 60.0
    return dict(x=x.to(torch.bfloat16), bo=(r(rows, n) * 0.5).to(torch.bfloat16), inj=r(rows, 4) * 6.0, w_norm=(r(4 * n) * 0.3).to(torch.bfloat16),
                w_inject=(r(4, 4 * n) * 0.02).to(torch.bfloat16), w_down=(r(lr, 4 * n) * 0.02).to(torch.bfloat16), w_up=(r(4 * n, lr) * 0.2).to(torch.bfloat16))


GUARD = 256


def _in(t):
    return t.contiguous().view(torch.uint8).numpy().reshape(-1).copy()


def _out(shape, dt):
    return np.full(int(np.prod(shape)) * torch.empty((), dtype=dt).element_size() + GUARD, 0xAB, np.uint8)


def _take(buf, shape, dt):
    assert (buf[-GUARD:] == 0xAB).all(), "written behind an output"
    return torch.from_numpy(buf[:-GUARD].copy()).view(dt).view(*shape).clone()


def _run(ptx, entry, grid, threads, args, bufs, dyn=0):
    from flliper.test.ptx_emulator import Kernel

    before = {k: v.copy() for k, v in bufs.items() if k.isupper()}
    Kernel(ptx, entry).run(grid, threads, args, bufs, dynamic_shared=dyn)
    for k, v in before.items():
        assert (bufs[k] == v).all(), f"operand {k} written"


def _read(ptx, c, write=True):
    rows, d = c["x"].shape
    b = {"X": _in(c["x"]), "BO": _in(c["bo"]), "INJ": _in(c["inj"]), "WN": _in(c["w_norm"]), "WI": _in(c["w_inject"]), "x2": _out((rows, d), torch.bfloat16),
         "rs": _out((rows, 4), torch.float32), "xn": _out((rows, d), torch.bfloat16), "inj2": _out((rows, 4), torch.float32)}
    _run(ptx, "hc_read_kernelILb%dE" % write, (rows, 1), 1024, ["X", "x2" if write else 0, "BO" if write else 0, "INJ" if write else 0, "inj2", "WN", "WI", EPS, "rs", "xn"], b)
    if not write:
        assert (b["x2"] == 0xAB).all()
    return K.PromptRead(_take(b["x2"], (rows, d), torch.bfloat16) if write else c["x"], _take(b["rs"], (rows, 4), torch.float32), _take(b["xn"], (rows, d), torch.bfloat16),
                        _take(b["inj2"], (rows, 4), torch.float32))


def _mix(ptx, c, down, x, rs):
    rows, lr = down.shape
    n = x.shape[1] // 4
    b = {"DOWN": _in(down), "lo": _out((rows, lr), torch.bfloat16)}
    _run(ptx, "hc_silu_kernel", (-(-rows * lr // 256), 1), 256, ["DOWN", "lo", rows * lr], b)
    lo = _take(b["lo"], (rows, lr), torch.bfloat16)
    b = {"LO": _in(lo), "WUP": _in(c["w_up"]), "X": _in(x), "RS": _in(rs), "WN": _in(c["w_norm"]), "mixed": _out((rows, n), torch.bfloat16)}
    _run(ptx, "hc_up_mix_kernel", (n // 32, -(-rows // 128)), 256, ["LO", "WUP", "X", "RS", "WN", "mixed", rows], b, dyn=3 * (128 + 128) * 32 * 2)
    return lo, _take(b["mixed"], (rows, n), torch.bfloat16)


def _ulps(a, ref, scale=None):
    """|a - ref| in units of the last bf16 place of the larger of |ref| and ``scale``, the largest."""
    m = ref.double().abs() if scale is None else torch.maximum(ref.double().abs(), scale)
    return float(((a.double() - ref.double()).abs() / (m.clamp_min(1e-30) * 2.0 ** -8)).max())


# ---- the kernels against the float64 form ----------------------------------------------------------------------------------------------------------------------------
def _check_read(got, want, z, c):
    assert _ulps(got.x, want.x) <= 1.0 and float((got.x == want.x).float().mean()) > 0.999      # one rounding of the same value
    assert torch.allclose(got.rs, want.rs, rtol=1e-6, atol=0.0)
    assert _ulps(got.normed, want.normed) <= 1.0 and float((got.normed == want.normed).float().mean()) > 0.999
    term = z.abs() @ c["w_inject"].double().abs().t()                                            # what the dot adds up
    assert float(((got.inj.double() - want.inj.double()).abs() / term).max()) < 1e-6


@needs_nvcc
@pytest.mark.parametrize("shape,rows", [(SMALL, 1), (SMALL, 5), (MODEL, 2)])
def test_the_read_writes_the_half_norms_and_injects(shape, rows):
    c = _case(shape, rows)
    got = _read(_ptx(shape), c)
    want, z = K.read_reference(c["x"], c["bo"], c["inj"], c["w_norm"], c["w_inject"], EPS)
    _check_read(got, want, z, c)
    got = _read(_ptx(shape), c, write=False)                                                     # the first half of a pass: nothing to write
    want, z = K.read_reference(c["x"], None, None, c["w_norm"], c["w_inject"], EPS)
    _check_read(got, want, z, c)


@needs_nvcc
@pytest.mark.parametrize("shape,rows", [(SMALL, 1), (SMALL, 100), (SMALL, 128), (SMALL, 300), (MODEL, 3)])
def test_the_mix_is_the_gated_mean_of_the_streams(shape, rows):
    c = _case(shape, rows, seed=1)
    want, z = K.read_reference(c["x"], None, None, c["w_norm"], c["w_inject"], EPS)
    down = (z @ c["w_down"].double().t()).to(torch.bfloat16)
    lo, mixed = _mix(_ptx(shape), c, down, c["x"], want.rs)
    a = down.double() / 4
    assert _ulps(lo, a * torch.sigmoid(a)) <= 1.0                                                # rounded once
    ref = K.mix_reference(down, c["w_up"], z)
    terms = z.abs().unflatten(-1, (4, -1)).mean(-2)
    assert _ulps(mixed, ref, terms) <= 1.0 and float((mixed == ref).float().mean()) > 0.99


@needs_nvcc
def test_the_write_alone_is_the_reads_first_step():
    for shape, rows in ((SMALL, 3), (MODEL, 1)):
        c = _case(shape, rows, seed=2)
        d = c["x"].shape[1]
        b = {"X": _in(c["x"]), "BO": _in(c["bo"]), "INJ": _in(c["inj"]), "x2": _out((rows, d), torch.bfloat16)}
        _run(_ptx(shape), "hc_write_kernel", (-(-rows * d // 256), 1), 256, ["X", "x2", "BO", "INJ", rows], b)
        got = _take(b["x2"], (rows, d), torch.bfloat16)
        assert torch.equal(got, _read(_ptx(shape), c).x)
        assert float((got == K.write_reference(c["x"], c["bo"], c["inj"])).float().mean()) > 0.999


# ---- against today's chain -------------------------------------------------------------------------------------------------------------------------------------------
def _today(c, down_w):
    """The chain a prompt pass ran: the combine (apply_pending), hc_norm rounded to bf16, down / silu / up / sigmoid / product each rounded to bf16, the mean."""
    from flliper.srt.layers.hc_read_fused import apply_pending

    bf = lambda t: t.to(torch.bfloat16).float()  # noqa: E731
    x = apply_pending(c["x"], c["bo"], c["inj"])
    g = x.float().unflatten(-1, (4, -1))
    normed = bf((g * torch.rsqrt(g.pow(2).mean(-1, keepdim=True) + EPS)).flatten(-2) * (1.0 + c["w_norm"].float()))
    a = bf(bf(normed @ down_w.float().t()) / 4)
    up = bf(bf(a * torch.sigmoid(a)) @ c["w_up"].float().t())
    return (bf(bf(torch.sigmoid(up)) * normed)).unflatten(-1, (4, -1)).mean(-2).to(torch.bfloat16)


@needs_nvcc
def test_the_chain_is_inside_the_contract_and_nearer_to_the_float64_form_than_todays():
    from flliper.srt.layers import hc_mix_fp8_fused as fm

    c = _case(SMALL, 200, seed=3)
    r = _read(_ptx(SMALL), c)
    down = (r.normed.float() @ c["w_down"].float().t()).to(torch.bfloat16)
    _lo, mixed = _mix(_ptx(SMALL), c, down, r.x, r.rs)
    want, z = K.read_reference(c["x"], c["bo"], c["inj"], c["w_norm"], c["w_inject"], EPS)
    gate = torch.sigmoid((lambda a: a * torch.sigmoid(a))((z @ c["w_down"].double().t()) / 4) @ c["w_up"].double().t())
    ref = (gate * z).unflatten(-1, (4, -1)).mean(-2).to(torch.bfloat16)
    terms = z.abs().unflatten(-1, (4, -1)).mean(-2).float()
    ours, today = fm.ErrStats(mixed, ref, terms), fm.ErrStats(_today(c, c["w_down"]), ref, terms)
    assert ours.use <= 1.0 and ours.mean_abs < today.mean_abs, (ours.line(), today.line())   # the tolerance contract; not "nowhere worse": single elements round either way


# ---- mutants ------------------------------------------------------------------------------------------------------------------------------------------------------------
def _reds(change, read=True):
    ptx = _build(SMALL, "-ptx", change)
    c = _case(SMALL, 5, seed=4)
    want, z = K.read_reference(c["x"], c["bo"], c["inj"], c["w_norm"], c["w_inject"], EPS)
    if read:
        with pytest.raises(AssertionError):
            _check_read(_read(ptx, c), want, z, c)
        return
    c = _case(SMALL, 140, seed=4)
    want, z = K.read_reference(c["x"], None, None, c["w_norm"], c["w_inject"], EPS)
    down = (z @ c["w_down"].double().t()).to(torch.bfloat16)
    try:
        _lo, mixed = _mix(ptx, c, down, c["x"], want.rs)
    except (IndexError, AssertionError):
        return                                                                                   # it read or wrote outside
    assert float((mixed == K.mix_reference(down, c["w_up"], z)).float().mean()) < 0.9


@needs_nvcc
@pytest.mark.parametrize("old,new,read", [
    ("v[p][e] * rs * (1.0f + bfv(", "v[p][e] * rs * (0.0f + bfv(", True),
    ("sigm(inj[t * HC + c] / (float) HC)", "sigm(inj[t * HC + (c ^ 1)] / (float) HC)", True),
    ("wi + j * D + k", "wi + (j ^ 1) * D + k", True),
    ("const float rsc[HC] = {r4.x, r4.y, r4.z, r4.w};", "const float rsc[HC] = {r4.x, r4.x, r4.z, r4.w};", False),
    ("const int64_t t = t0 + wm * 32 + mt * 16 + rh * 8 + g;", "const int64_t t = t0 + wm * 32 + mt * 16 + rh * 8 + (g ^ 1);", False),
])
def test_mutants_of_the_source_are_caught(old, new, read):
    def change(text):
        assert old in text, old
        return text.replace(old, new)

    _reds(change, read)


# ---- the build and the gate ----------------------------------------------------------------------------------------------------------------------------------------
@needs_nvcc
def test_the_kernels_build_for_the_5090_and_the_3080():
    for arch in ((12, 0), (8, 6)):
        out = _build(MODEL, "-c", arch=arch)
        got = re.findall(r"Compiling entry function '\S*?(hc_\w+?_kernel)", out)
        assert {"hc_read_kernel", "hc_silu_kernel", "hc_write_kernel", "hc_up_mix_kernel"} <= set(got), out[-1500:]
        regs = {m[0]: int(m[1]) for m in re.findall(r"entry function '\S*?(hc_\w+?_kernel)\S*'.*?Used (\d+) registers", out, flags=re.S)}
        spill = [int(x) for x in re.findall(r"(\d+) bytes spill", out)] + [int(x) for x in re.findall(r"used \d+ registers, \d+ stack, \d+ bytes smem, \d+ bytes cmem\[\d\], (\d+)", out)]
        print(arch, regs)
        assert not any(spill), out[-1500:]


def test_what_the_kernels_cannot_serve_is_named(monkeypatch):
    cuda = torch.device("cuda", 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda d=None: (12, 0))
    assert K.unfit(cuda, 4, 2560, 320) is None
    assert "CUDA only" in K.unfit(torch.device("cpu"), 4, 2560, 320)
    assert "8 streams" in K.unfit(cuda, 8, 2560, 320)
    assert "rank 300" in K.unfit(cuda, 4, 2560, 300)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda d=None: (7, 0))
    assert "8.0+" in K.unfit(cuda, 4, 2560, 320)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
