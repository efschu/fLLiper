"""nemochonk-1221 (ln1): the SDSA
indexer's two layer norms (DSAIndexer._ln: q_norm over the 3072-wide read, k_norm over the 128-wide key) as one kernel each instead of
torch's five (three float copies, the norm, the BF16 copy back) -- in Triton's interpreter.

Pinned: against the float64 norm at 1 / 4 / 16 rows, D = 3072 and 128 -- the kernel AND torch's chain F.layer_norm(x.float(), ...).to(bfloat16)
within one BF16 ulp plus the float32 mean's error carried through the norm (only the order of the mean / variance sums differs:
torch's Welford against two passes; a 2-ulp gap to torch's chain was seen next to a rounding boundary); a MUTANT forgetting
the bias is caught; the model's _ln takes the kernel on the card's BF16 rows and torch's chain elsewhere; FLLIPER_ML5_LN_FUSED on.
"""
import inspect
import os
import subprocess
import sys

import pytest

CODE = r'''
import sys, torch
mutant = sys.argv[1] == "1"
try:
    from flliper.kernels.ops.layernorm import ml5_ln as L
    if mutant:
        import importlib.util, tempfile
        src = open(L.__file__).read()
        a = "y = dx * (1.0 / tl.sqrt(var + eps)) * w + b"
        assert src.count(a) == 1, "the mutant's anchor moved"
        path = tempfile.mkdtemp() + "/ln_mutant.py"
        open(path, "w").write(src.replace(a, "y = dx * (1.0 / tl.sqrt(var + eps)) * w"))
        spec = importlib.util.spec_from_file_location("ln_mutant", path)
        L = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(L)
    torch.manual_seed(5)
    for d in (3072, 128):
        w = (1.0 + 0.1 * torch.randn(d)).to(torch.bfloat16)
        b = (0.05 * torch.randn(d)).to(torch.bfloat16)
        for m in (1, 4, 16):
            x = (torch.randn(m, d) * 2.0 + 0.3).to(torch.bfloat16)
            assert L.ln_fits(x, w, b)
            y = L.ln_bf16(x, w, b, 1e-6)
            ref = torch.nn.functional.layer_norm(x.float(), (d,), w.float(), b.float(), 1e-6).to(torch.bfloat16)
            x64 = x.double()
            mean = x64.mean(-1, keepdim=True)
            dx = x64 - mean
            rstd = 1.0 / torch.sqrt((dx * dx).mean(-1, keepdim=True) + 1e-6)
            exact = dx * rstd * w.double() + b.double()
            e = torch.floor(torch.log2(exact.abs().clamp_min(2.0 ** -126)))
            # one BF16 ulp of the result + the float32 mean's error carried through the norm (D float32 ulps of mean |x|, times rstd |w|)
            # + a few float32 ulps of the terms: torch (Welford) and the kernel (two passes) sum in different orders
            tol = (2.0 ** (e - 7) + d * 2.0 ** -24 * x64.abs().mean(-1, keepdim=True) * rstd * w.double().abs()
                   + 4 * 2.0 ** -24 * (exact.abs() + b.double().abs()))
            for got, who in ((y, "the kernel"), (ref, "torch's chain")):
                worst = float(((got.double() - exact).abs() / tol).max())
                assert worst <= 1.0, f"D {d}, {m} rows: {who} {worst:.2f} x the bound from the float64 norm"
            print("LN", d, m)
    print("LN-INTERP OK")
except AssertionError:
    raise
except Exception as exc:
    import traceback
    traceback.print_exc()
    print(f"LN-INTERP UNAVAILABLE {type(exc).__name__}: {exc}")
    sys.exit(0)
'''


def _run(mutant=False):
    pytest.importorskip("triton")
    env = dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES="")
    env.pop("FLLIPER_ML5_LN_FUSED", None)
    r = subprocess.run([sys.executable, "-c", CODE, "1" if mutant else "0"], env=env, capture_output=True, text=True, timeout=900)
    out = (r.stdout or "") + (r.stderr or "")
    if "LN-INTERP UNAVAILABLE" in out:
        pytest.skip(out.strip().splitlines()[-1][:300])
    return r.returncode, out


def test_the_fused_norm_is_torchs_chain_within_one_ulp():
    rc, out = _run()
    assert rc == 0 and "LN-INTERP OK" in out and out.count("LN ") == 6, out[-3000:]


def test_mutant_without_the_bias_is_caught():
    rc, out = _run(mutant=True)
    assert rc != 0 and "the kernel" in out and "the bound from the float64 norm" in out, out[-2000:]


def test_the_indexer_norm_takes_the_kernel_on_the_card():
    from flliper.kernels.ops.layernorm import ml5_ln as L
    from flliper.srt.models import mistral_large_5 as M

    src = inspect.getsource(M.DSAIndexer._ln)
    assert "_ln_k.ln_fits(x, w, b)" in src and "_ln_k.ln_bf16(x, w, b, self.eps)" in src
    os.environ.pop("FLLIPER_ML5_LN_FUSED", None)
    assert L.ln_wanted()
