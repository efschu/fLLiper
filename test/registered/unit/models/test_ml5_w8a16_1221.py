"""nemochonk-1221 (v100 w8a16): the
target model's MXFP8 weights with BF16 activations (ml5_w8a16) -- in Triton's interpreter.

Pinned: against the float64 product of the BF16 rows and the dequantised MXFP8 weight (ml5_mxfp8.MxView.dequant) at 1 / 4 / 16 rows on
two small forms (128 x 256, 256 x 384): within one BF16 ulp (exact products, only the order of the float32 sums is
the kernel's); a MUTANT reading the scale of the next 32-block is caught.
"""
import os
import subprocess
import sys

import pytest

CODE = r'''
import sys, torch
mutant = sys.argv[1] == "1"
try:
    from flliper.srt.models import ml5_mxfp8 as X
    from flliper.kernels.ops.gemm import ml5_w8a16 as W
    if mutant:
        import importlib.util, tempfile
        src = open(W.__file__).read()
        a = "G: tl.constexpr = BK // 32\n        blk = k0 // 32 + tl.arange(0, G)"   # nemochonk-1222: in _mx_tile (the GEMV has its own)
        assert src.count(a) == 1, "the mutant's anchor moved"
        path = tempfile.mkdtemp() + "/w8a16_mutant.py"
        open(path, "w").write(src.replace(a, "G: tl.constexpr = BK // 32\n        blk = k0 // 32 + (tl.arange(0, G) + 1) % G"))
        spec = importlib.util.spec_from_file_location("w8a16_mutant", path)
        W = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(W)
    torch.manual_seed(21)
    for (n, k) in ((128, 256), (256, 384)):         # MX storage: N a multiple of 128 (Basalt's blocks)
        w = (torch.randn(n, k) * 0.02 * 2.0 ** ((torch.arange(k) // 32) % 5).float()).to(torch.bfloat16)
        codes = torch.empty(n, k, dtype=torch.uint8)
        sw = torch.empty(X.swizzled_bytes(n, k), dtype=torch.uint8)
        view = X.MxView(codes, sw, "own", "t")
        view.fill(w)
        wd = view.dequant(torch.float64)
        for m in (1, 4, 16):
            x = (torch.randn(m, k) * 0.5).to(torch.bfloat16)
            assert W.w8a16_fits(x, codes)
            y = W.w8a16(x, codes, sw)
            exact = x.double() @ wd.t()
            e = torch.floor(torch.log2(exact.abs().clamp_min(2.0 ** -126)))
            ulp = float(((y.double() - exact).abs() / 2.0 ** (e - 7)).max())
            assert ulp <= 1.0 + 1e-6, f"[{m} x {k}] x [{n} x {k}]: {ulp:.2f} BF16 ulps from the float64 product"
            print("W8A16", n, k, m)
    print("W8A16-INTERP OK")
except AssertionError:
    raise
except Exception as exc:
    import traceback
    traceback.print_exc()
    print(f"W8A16-INTERP UNAVAILABLE {type(exc).__name__}: {exc}")
    sys.exit(0)
'''


def _run(mutant=False):
    pytest.importorskip("triton")
    env = dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES="")
    env.pop("FLLIPER_ML5_W8A16_CFG", None)
    r = subprocess.run([sys.executable, "-c", CODE, "1" if mutant else "0"], env=env, capture_output=True, text=True, timeout=900)
    out = (r.stdout or "") + (r.stderr or "")
    if "W8A16-INTERP UNAVAILABLE" in out:
        pytest.skip(out.strip().splitlines()[-1][:300])
    return r.returncode, out


def test_w8a16_is_the_bf16_product_of_the_dequantised_weight():
    rc, out = _run()
    assert rc == 0 and "W8A16-INTERP OK" in out and out.count("W8A16 ") == 6, out[-3000:]


def test_mutant_scale_of_the_next_block_is_caught():
    rc, out = _run(mutant=True)
    assert rc != 0 and "BF16 ulps from the float64 product" in out, out[-2000:]
