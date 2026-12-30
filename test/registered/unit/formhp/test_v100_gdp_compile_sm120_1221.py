"""v100 7a-1 fix (boot b50c3cb75f_pdv100cand_1221_192126: the GDP-DELTA-TILES selftest's first launch died in Triton's
compiler -- ``_gdp_delta_kernel`` at ``g_j = -tl.exp(tl.load(a_log + i_h)) * sp``: "Expected dtype ['fp32', 'fp64'] but got bf16". Under the
model loader's default dtype bf16 the selftest's unnamed ``torch.randn`` made bf16 parameters; the CPU interpreter never checks tl.math's
dtypes, so the interpreter tests had passed).

Without a GPU (``flliper.test.triton_compile_check``: the wrapper's launches recorded, each compiled by ``triton.compile`` for sm_120, the
5090 that runs the GDP mixer):

  * every launch ``gdp_step`` makes -- conv (v100 1c: the token conv of an INTER pass), delta, out; decode, INTER verify (the runtime pool's intermediate caches), SPEC verify; Basalt's
    tile and the reference tile -- compiles with the MODEL's dtypes (A_log / dt_bias float32, cw / o_norm / lin / conv_buf bf16, the state
    float32) AND with bf16 parameters (the loader's default dtype);
  * ``delta_tiles_case`` names its dtypes: under ``torch.set_default_dtype(torch.bfloat16)`` it still builds the model's dtypes;
  * MUTANT: the a_log load without its widening fails to compile with bf16 parameters ("Expected dtype").
"""
import os
import subprocess
import sys

import pytest

CODE = r'''
import os, sys, torch
mutant = sys.argv[1] == "1"
from flliper.test import triton_compile_check as tcc
from flliper.kernels.ops.mamba import gdp_step as gs
if mutant:   # the a_log load without its widening (a module file of its own: Triton reads the kernel's source)
    import importlib.util, tempfile
    src = open(gs.__file__).read()
    a = "g_j = -tl.exp(tl.load(a_log + i_h).to(tl.float32)) * sp"
    assert src.count(a) == 1, a
    src = src.replace(a, "g_j = -tl.exp(tl.load(a_log + i_h)) * sp")
    path = tempfile.mkdtemp() + "/gdp_step_mutant.py"
    open(path, "w").write(src)
    spec_ = importlib.util.spec_from_file_location("gdp_step_mutant", path)
    gs = importlib.util.module_from_spec(spec_)
    sys.modules["gdp_step_mutant"] = gs
    spec_.loader.exec_module(gs)
H, K, V, R, W = 24, 128, 64, 3, 4          # the model's GDP geometry (boot line GDP-DELTA-TILES: H 24 K 128 V 64 R 3), a verify of 4 tokens
launches = []
for tiles in (gs.REFERENCE_TILES, None):
    for pdt in (torch.float32, torch.bfloat16):
        for mode in ("decode", "inter", "spec", "places"):
            with tcc.capture(gs, "_gdp_conv_kernel") as rc, tcc.capture(gs, "_gdp_delta_kernel") as rd, tcc.capture(gs, "_gdp_out_kernel") as ro, \
                    tcc.capture(gs, "_gdp_conv_tok_kernel") as rt:
                kw, (ssm_shape, conv_shape) = gs.delta_tiles_case("cpu", H, K, V, R, width=W, param_dtype=pdt)
                if mode == "inter":
                    inter = (torch.zeros(ssm_shape, dtype=torch.float32), torch.zeros(conv_shape, dtype=kw["lin"].dtype), kw["slots"].clone())
                    gs.gdp_step(**kw, inter=inter, conv_cm=False, tiles=tiles)
                elif mode == "places":         # the wide round: the states somebody asks for, in one row
                    inter = (torch.zeros((1, 2, *ssm_shape[2:]), dtype=torch.float32), torch.zeros((1, conv_shape[1], 6), dtype=kw["lin"].dtype), torch.zeros_like(kw["slots"]))
                    gs.gdp_step(**kw, inter=inter, conv_cm=False, tiles=tiles, places=torch.zeros(W, dtype=torch.int32))
                elif mode == "spec":
                    slots_n, c = int(kw["s_buf"].shape[0]), int(kw["cw"].shape[0])
                    spec = (torch.zeros(slots_n, 2, W, c, dtype=kw["lin"].dtype), torch.zeros(slots_n, 2, W, c, dtype=kw["lin"].dtype),
                            torch.zeros(slots_n, 2, W, H, dtype=torch.float32), torch.zeros(slots_n, 2, W, H * R, dtype=torch.float32),
                            torch.zeros(int(kw["slots"].shape[0]), dtype=torch.int64), torch.zeros(slots_n, dtype=torch.int64))
                    gs.gdp_step(**kw, spec=spec, tiles=tiles)
                else:
                    gs.gdp_step(**kw, tiles=tiles)
            assert len(rc) + len(rt) == 1 and len(rd) == 1 and len(ro) == 1, (mode, len(rc), len(rt), len(rd), len(ro))
            assert (len(rt) == 1) == (mode in ("inter", "places")), (mode, "v100 1c: the token conv runs the INTER pass only")
            launches += rc + rt + rd + ro
res = tcc.compile_all(launches, cc=120)
bad = [(k, e) for k, e in res if e]
print("COMPILED", len(res), "BAD", len(bad))
for k, e in bad[:6]:
    print("BAD", k[:160], "|", e[:300])
torch.set_default_dtype(torch.bfloat16)        # the model loader's context (boot b50c3cb75f)
kw, _ = gs.delta_tiles_case("cpu", H, K, V, R)
torch.set_default_dtype(torch.float32)
got = {k: kw[k].dtype for k in ("lin", "cw", "conv_buf", "s_buf", "a_log", "dt_bias", "o_norm")}
want = {"lin": torch.bfloat16, "cw": torch.bfloat16, "conv_buf": torch.bfloat16, "s_buf": torch.float32, "a_log": torch.float32,
        "dt_bias": torch.float32, "o_norm": torch.bfloat16}
assert got == want, f"delta_tiles_case under the default dtype bf16: {got}"
assert not bad, f"{len(bad)} of {len(res)} variants do not compile for sm_120"
print("GDP-COMPILE OK", len(res))
'''


def _run(mutant=False):
    pytest.importorskip("triton")
    env = {k: v for k, v in os.environ.items() if k != "TRITON_INTERPRET"}
    env["CUDA_VISIBLE_DEVICES"] = ""
    r = subprocess.run([sys.executable, "-c", CODE, "1" if mutant else "0"], env=env, capture_output=True, text=True, timeout=1700)
    out = (r.stdout or "") + (r.stderr or "")
    if "No module named 'triton.backends.nvidia'" in out or "ptxas" in out and "not found" in out:
        pytest.skip("no NVIDIA Triton backend / ptxas in this environment")
    return r.returncode == 0 and "GDP-COMPILE OK" in r.stdout, out[-4000:]


def test_every_gdp_step_launch_compiles_for_sm120_with_the_models_dtypes_and_bf16_parameters():
    ok, out = _run()
    assert ok, out


def test_mutant_without_the_widening_fails_to_compile():
    ok, out = _run(mutant=True)
    assert not ok and "Expected dtype" in out, out
