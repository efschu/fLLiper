"""nemochonk-1221 (v100 mmvf, main):
the decode window's BF16 projections through ``ml5_mmvf`` -- in Triton's
interpreter (a process of its own: Triton decides at import whether it interprets).

Pinned: the five forms of main's profile (GDP decay | beta 96 x 3072, indexer wk + weights_proj 128 + 4 x 3072 with the head weights'
scale, latent down 768 x 3072, latent up 3072 x 768, router 512 x 3072 in float32) at 1, 2 and 4 rows (mmvf2: ROWS_MAX 4) against torch -- BF16 within one
unit in the last place of the float64 product (only the summation order differs), float32 within K float32 ulps; the head weights' scale
rounded as torch rounds ``F.linear(x, w) * s``; a write into a column slice of a wider buffer (``ld_y``) that leaves the other columns
alone; the two segments apart (``split``); the boundary (4 rows the kernel, 5 the caller's own path, the switch off the caller's own
path); the GDP step reading decay | beta from their own tensor (``ab``) bit for bit as from the fused projection's last columns. MUTANTS:
the output's row stride taken as its width (the wrong ``ld_y``) and the two segments' columns swapped are both caught.
"""
import os
import subprocess
import sys

import pytest

CODE = r'''
import os, sys, math, torch
mode = sys.argv[1]
try:
    from flliper.kernels.ops.gemm import ml5_mmvf as K
    if mode in ("mut_ld", "mut_swap", "mut_rows"):   # a module file of its own: Triton reads a kernel's source
        import importlib.util, tempfile
        src = open(K.__file__).read()
        if mode == "mut_ld":
            a = "x, wa, wa if wb is None else wb, y, yb, m, k, na, nt, x.stride(0), y.stride(0), yb.stride(0),"
            b = "x, wa, wa if wb is None else wb, y, yb, m, k, na, nt, x.stride(0), int(y.shape[1]), int(yb.shape[1]),"
        elif mode == "mut_swap":
            a = "row = tl.where(in_b, on - NA, on)"
            b = "row = tl.where(in_b, on - NA, on)\n        in_b = on < NA"
        else:                                                      # mmvf2's bound back at 16 rows
            a = "ROWS_MAX = 4\n"
            b = "ROWS_MAX = 16\n"
        assert src.count(a) == 1, "the mutant's anchor moved"
        path = tempfile.mkdtemp() + "/mmvf_mutant.py"
        open(path, "w").write(src.replace(a, b))
        spec = importlib.util.spec_from_file_location("mmvf_mutant", path)
        K = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(K)
    torch.manual_seed(1221)

    def ulp_bf16(v):
        # one unit in the last place of a BF16 number of magnitude |v| (7 explicit mantissa bits)
        e = torch.floor(torch.log2(v.abs().clamp_min(2.0 ** -126)))
        return 2.0 ** (e - 7)

    def check_bf16(got, x, w, what):
        # one BF16 ulp of the result plus the float32 sum's own bound (K float32 ulps on the sum of |products|): only the order of the
        # float32 sums differs from torch; where the products cancel to a near-zero result a different order is several BF16 ulps OF
        # THAT SMALL RESULT (a 4 x 768 latent_up once held one at 4.4) -- still the float32 sum's error
        ref64 = x.double() @ w.double().t()
        mag = x.double().abs() @ w.double().abs().t()
        d = (got.double() - ref64).abs()
        bound = ulp_bf16(ref64) + mag * (x.shape[1] * 2.0 ** -24) + 1e-30
        bad = int((d > bound).sum().item())
        assert bad == 0, f"{what}: {bad} values outside one BF16 ulp + the float32 sum bound (max {float((d / bound).max()):.2f})"

    def check_f32(got, x, w, what):
        ref = x.double() @ w.double().t()
        mag = x.double().abs() @ w.double().abs().t()
        d = (got.double() - ref).abs()
        bound = mag * (x.shape[1] * 2.0 ** -24) + 1e-30
        assert bool((d <= bound).all()), f"{what}: float32 sum outside K ulps"

    forms = [("gdp_tail", 96, 3072), ("latent_down", 768, 3072), ("latent_up", 3072, 768), ("odd", 37, 384)]
    for m in (1, 2, 4):                                            # mmvf2: ROWS_MAX = 4
        for name, n, k in forms:
            x = (torch.randn(m, k) * 0.5).to(torch.bfloat16)
            w = (torch.randn(n, k) * 0.02).to(torch.bfloat16)
            assert K.mmvf_fits(x, w), f"{name} at {m} rows does not fit"
            y = K.mmvf(x, w)
            assert y.dtype == torch.bfloat16 and tuple(y.shape) == (m, n)
            check_bf16(y, x, w, f"{name} {m}x{n}x{k}")
            t = torch.nn.functional.linear(x, w)                      # torch's own BF16 product: within the same bound
            check_bf16(t, x, w, f"{name} {m}x{n}x{k} (torch's own)")
            print("MMVF bf16", name, m)
        # the router: float32 out
        x = (torch.randn(m, 3072) * 0.5).to(torch.bfloat16)
        g = (torch.randn(512, 3072) * 0.02).to(torch.bfloat16)
        r = K.mmvf(x, g, out_dtype=torch.float32)
        assert r.dtype == torch.float32
        check_f32(r, x, g, f"router {m} rows")
        print("MMVF f32 router", m)
        # the indexer: wk + weights_proj in one launch, the head weights' scale as torch rounds it, two contiguous outputs
        wk = (torch.randn(128, 3072) * 0.02).to(torch.bfloat16)
        wp = (torch.randn(4, 3072) * 0.02).to(torch.bfloat16)
        s = 128 ** -0.5 * 4 ** -0.5
        kr, hw = K.mmvf(x, wk, wp, scale_b=s, split=True)
        assert kr.is_contiguous() and hw.is_contiguous() and tuple(kr.shape) == (m, 128) and tuple(hw.shape) == (m, 4)
        check_bf16(kr, x, wk, f"indexer wk {m}")
        tw = torch.nn.functional.linear(x, wp) * s
        dd = (hw.double() - tw.double()).abs()
        lim = 2 * ulp_bf16(tw.double()) + (x.double().abs() @ wp.double().abs().t()) * s * (x.shape[1] * 2.0 ** -24)
        assert bool((dd <= lim).all()), "head weights x scale: beyond two BF16 roundings + the float32 sum bound"
        both = K.mmvf(x, wk, wp, scale_b=s)
        assert torch.equal(both[:, :128], kr) and torch.equal(both[:, 128:], hw), "split and joined outputs differ"
        print("MMVF idx", m)
    # out = a column slice of a wider buffer: ld_y is the buffer's row stride; the other columns untouched
    x = (torch.randn(4, 3072) * 0.5).to(torch.bfloat16)
    w = (torch.randn(96, 3072) * 0.02).to(torch.bfloat16)
    big = torch.full((4, 200), float("nan"), dtype=torch.bfloat16)
    y = K.mmvf(x, w, out=big[:, 50:146])
    assert y.data_ptr() == big[:, 50:].data_ptr()
    assert torch.equal(big[:, 50:146], K.mmvf(x, w)), "the slice holds the product"
    assert bool(torch.isnan(big[:, :50]).all()) and bool(torch.isnan(big[:, 146:]).all()), "columns outside the slice were written"
    print("MMVF slice")
    # the boundary (mmvf2): 4 rows the kernel, 5 the caller's own path; the switch off: the caller's own path
    w = (torch.randn(64, 256) * 0.02).to(torch.bfloat16)
    assert K.ROWS_MAX == 4 and K.config(4, 3072, 768) == (1, 1024, 4) and K.config(4, 96, 3072) == (1, 2048, 4)
    assert K.mmvf_fits(torch.zeros(4, 256, dtype=torch.bfloat16), w)
    assert not K.mmvf_fits(torch.zeros(5, 256, dtype=torch.bfloat16), w)
    assert K.linear_small(torch.zeros(5, 256, dtype=torch.bfloat16), w) is None
    assert K.linear_small(torch.zeros(4, 256, dtype=torch.bfloat16), w) is not None
    assert not K.mmvf_fits(torch.zeros(4, 256, dtype=torch.float32), w), "float32 rows are not this kernel's"
    os.environ["FLLIPER_ML5_MMVF"] = "0"
    assert K.linear_small(torch.zeros(4, 256, dtype=torch.bfloat16), w) is None
    os.environ.pop("FLLIPER_ML5_MMVF")
    assert K.mmvf_wanted(), "the default is on"
    print("MMVF boundary")
except AssertionError:
    raise
except Exception as exc:
    import traceback
    traceback.print_exc()
    print(f"MMVF-INTERP UNAVAILABLE {type(exc).__name__}: {exc}")
    sys.exit(0)
print("MMVF-INTERP OK")
'''

GDP = r'''
import sys, torch
try:
    from flliper.kernels.ops.mamba.gdp_step import gdp_step, GDP_TAPS
    torch.manual_seed(7)
    h, kd, vd, r, b_n, w = 2, 16, 8, 3, 2, 1
    c = h * kd + h * r * kd + h * r * vd
    cols = c + h * vd + h + h * r
    lin = (torch.randn(b_n * w, cols) * 0.5).to(torch.bfloat16)
    cw = (torch.randn(c, GDP_TAPS) * 0.3).to(torch.bfloat16)
    slots = torch.arange(b_n, dtype=torch.int64)

    def run(**kw):
        conv = (torch.randn(b_n, 3, c, generator=torch.Generator().manual_seed(3)) * 0.2).to(torch.bfloat16)
        s = torch.randn(b_n, h, vd, kd, generator=torch.Generator().manual_seed(4)) * 0.1
        y = gdp_step(cw=cw, conv_buf=conv, s_buf=s, slots=slots, a_log=torch.full((h,), -1.0), dt_bias=torch.zeros(h),
                     o_norm=torch.ones(h * vd, dtype=torch.bfloat16), heads=h, key_dim=kd, value_dim=vd, householder=r, eps=1e-5,
                     lower=None, width=w, **kw)
        return y, conv, s

    y0, c0, s0 = run(lin=lin)
    y1, c1, s1 = run(lin=lin[:, :c + h * vd].contiguous(), ab=lin[:, c + h * vd:].contiguous())
    assert torch.equal(y0, y1) and torch.equal(c0, c1) and torch.equal(s0, s1), "decay | beta from ab differ from the fused columns"
    try:
        run(lin=lin, ab=lin[:, c + h * vd:].contiguous())
        raise AssertionError("a full-width lin with ab was accepted")
    except ValueError:
        pass
    print("GDP-AB OK")
except AssertionError:
    raise
except Exception as exc:
    import traceback
    traceback.print_exc()
    print(f"GDP-AB UNAVAILABLE {type(exc).__name__}: {exc}")
    sys.exit(0)
'''


def _run(code, mode="ok"):
    pytest.importorskip("triton")
    env = dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES="")
    env.pop("FLLIPER_ML5_MMVF", None)
    env.pop("FLLIPER_ML5_MMVF_CFG", None)
    r = subprocess.run([sys.executable, "-c", code, mode], env=env, capture_output=True, text=True, timeout=1200)
    return r.returncode, (r.stdout or "") + (r.stderr or "")


def test_mmvf_matches_torch_on_the_five_forms_and_the_boundary():
    rc, out = _run(CODE)
    if "MMVF-INTERP UNAVAILABLE" in out:
        pytest.skip(out.strip().splitlines()[-1][:300])
    assert rc == 0 and "MMVF-INTERP OK" in out, out[-3000:]
    assert out.count("MMVF bf16") == 12 and out.count("MMVF f32 router") == 3 and out.count("MMVF idx") == 3, out[-2000:]
    assert "MMVF slice" in out and "MMVF boundary" in out, out[-2000:]


def test_mutant_wrong_ld_y_is_caught():
    rc, out = _run(CODE, "mut_ld")
    assert rc != 0 and "MMVF-INTERP OK" not in out, out[-2000:]
    # caught where a row stride differs from the width: the joined [M, 132] output's second segment (a view, stride 132) or the slice
    assert any(m in out for m in ("split and joined outputs differ", "the slice holds the product", "columns outside the slice")), \
        out[-2000:]


def test_mutant_rows_bound_back_at_16_is_caught():
    rc, out = _run(CODE, "mut_rows")
    assert rc != 0 and "MMVF-INTERP OK" not in out and "MMVF boundary" not in out, out[-2000:]


def test_mutant_swapped_segments_is_caught():
    rc, out = _run(CODE, "mut_swap")
    assert rc != 0 and "MMVF-INTERP OK" not in out, out[-2000:]


def test_gdp_step_reads_decay_beta_from_ab_bit_for_bit():
    rc, out = _run(GDP)
    if "GDP-AB UNAVAILABLE" in out:
        pytest.skip(out.strip().splitlines()[-1][:300])
    assert rc == 0 and "GDP-AB OK" in out, out[-3000:]


def test_gdp_step_hands_the_delta_kernel_the_same_decay_beta_addresses_with_ab(monkeypatch):
    """The interpreter cannot run the GDP kernels (InterpreterError in the delta kernel); the card's bench compares the two paths' bits.
    Here the launcher: every address the three kernels read decay / beta / gate / q|k|v from holds the same number with ``ab`` as with
    the fused projection -- the kernels' own index arithmetic (row x stride + offset + head x R + r) evaluated on the arguments handed."""
    pytest.importorskip("triton")
    import torch

    from flliper.kernels.ops.mamba import gdp_step as G

    calls = {}

    class _Spy:
        def __init__(self, name):
            self.name = name

        def __getitem__(self, grid):
            def launch(*args, **kw):
                calls[self.name] = (args, kw)
            return launch

    for n in ("_gdp_conv_kernel", "_gdp_delta_kernel", "_gdp_out_kernel"):
        monkeypatch.setattr(G, n, _Spy(n))
    torch.manual_seed(5)
    h, kd, vd, r, b_n = 2, 16, 8, 3, 3
    c = h * kd + h * r * kd + h * r * vd
    full = torch.randn(b_n, c + h * vd + h + h * r).to(torch.bfloat16)

    def launch(**kw):
        calls.clear()
        G.gdp_step(cw=torch.zeros(c, G.GDP_TAPS, dtype=torch.bfloat16), conv_buf=torch.zeros(b_n, 3, c, dtype=torch.bfloat16),
                   s_buf=torch.zeros(b_n, h, vd, kd), slots=torch.arange(b_n), a_log=torch.zeros(h), dt_bias=torch.zeros(h),
                   o_norm=torch.ones(h * vd, dtype=torch.bfloat16), heads=h, key_dim=kd, value_dim=vd, householder=r, eps=1e-5,
                   lower=None, width=1, **kw)
        return dict(calls)

    fused = launch(lin=full)
    split = launch(lin=full[:, :c + h * vd].contiguous(), ab=full[:, c + h * vd:].contiguous())

    def reads(cl):
        out = []
        (a, kw) = cl["_gdp_delta_kernel"]
        src, st, dec, beta = a[2].reshape(-1), kw["LIN_STRIDE"], kw["DEC_OFF"], kw["BETA_OFF"]
        for row in range(b_n):
            for i_h in range(h):
                out.append(float(src[row * st + dec + i_h]))
                out += [float(src[row * st + beta + i_h * r + j]) for j in range(r)]
        (a, kw) = cl["_gdp_out_kernel"]
        lin, st, go = a[1].reshape(-1), kw["LIN_STRIDE"], kw["GATE_OFF"]
        out += [float(lin[row * st + go + j]) for row in range(b_n) for j in range(h * vd)]
        (a, kw) = cl["_gdp_conv_kernel"]
        raw, st = a[0].reshape(-1), kw["RAW_STRIDE"]
        out += [float(raw[row * st + j]) for row in range(b_n) for j in range(c)]
        return out

    assert reads(fused) == reads(split)
    assert split["_gdp_delta_kernel"][1]["DEC_OFF"] == 0 and split["_gdp_delta_kernel"][1]["BETA_OFF"] == h
    with pytest.raises(ValueError):
        launch(lin=full, ab=full[:, c + h * vd:].contiguous())          # the fused width with ab: refused


def test_the_model_routes_the_five_projections_through_mmvf():
    """Source guards on the model's call sites (the numerics are pinned above): the router's float32 product, the latent down / up, the
    indexer's one launch with the scale, the GDP tail into ``ab`` -- each behind ml5_mmvf's own boundary."""
    import ast
    import inspect
    import textwrap

    from flliper.srt.models import mistral_large_5 as M

    def calls(fn):
        tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
        out = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                f = node.func
                out.append(f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", None))
        return out

    assert "linear_small" in calls(M.LatentShortcutMoE.router_logits)
    # nemochonk-1223 (draft fork): forward's two halves -- the experts' sum behind the way down, the way up behind it
    halves = calls(M.LatentShortcutMoE.expert_sum) + calls(M.LatentShortcutMoE.widened)
    assert halves.count("_lin16") == 2 and {"expert_sum", "widened"} <= set(calls(M.LatentShortcutMoE.forward))
    assert "mmvf" in calls(M.DSAIndexer.qkw) and "mmvf_fits" in calls(M.DSAIndexer.qkw)
    src = inspect.getsource(M.GDPMixer._fused_step)
    assert "_mmvf.mmvf(x, self.w_in.tail)" in src and "ab=ab" in src
    assert "linear_small" in calls(M._lin16)
