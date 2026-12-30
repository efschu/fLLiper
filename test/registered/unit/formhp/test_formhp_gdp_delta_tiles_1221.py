# SPDX-License-Identifier: Apache-2.0
"""v100 (7a):
the GDP delta kernel (kernels.ops.mamba.gdp_step) runs in Basalt's tile -- a warp a value row (``gdp_scan_kernel``, MIT),
DELTA_BV rows a program -- instead of fla's BV 32 x BK 128 on one warp; the old tile stays the reference (``tiles=REFERENCE_TILES``).
Pinned in the Triton CPU interpreter (a subprocess; float32): the new tile gives the reference's outputs and states BIT FOR BIT
(element by element the same arithmetic; the interpreter sums a row the same way in both) for a decode step and a verify pass on the
runtime pool's intermediate caches; the tile rule (Basalt's form, the reference as given); the boot runs the card's comparison.
MUTANT caught: a program whose value rows start at a stale 32-row stride."""
from __future__ import annotations

import inspect
import os
import subprocess
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

SCRIPT = r'''
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
from flliper.kernels.ops.mamba import gdp_step as gs
MUT = os.environ.get("MUT", "")
if MUT == "stale_stride":
    import importlib.util, tempfile
    src = open(gs.__file__).read()
    old = "o_v = (i_v * BV + tl.arange(0, BV)).to(tl.int64)"
    assert src.count(old) == 1
    path = os.path.join(tempfile.mkdtemp(), "mut_gdp_step.py")
    open(path, "w").write(src.replace(old, "o_v = (i_v * 32 + tl.arange(0, BV)).to(tl.int64)"))
    spec = importlib.util.spec_from_file_location("mut_gdp_step", path)
    gs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gs)
kw, (ssm_shape, conv_shape) = gs.delta_tiles_case("cpu", 2, 32, 16, 3, width=2, seqs=2, dtype=torch.float32)
res = {}
for name, tl_ in (("ref", gs.REFERENCE_TILES), ("new", (8, 8))):
    a = dict(kw, s_buf=kw["s_buf"].clone(), conv_buf=kw["conv_buf"].clone())
    y_dec = gs.gdp_step(**a, tiles=tl_)
    b = dict(kw, s_buf=kw["s_buf"].clone(), conv_buf=kw["conv_buf"].clone())
    i_ssm = torch.zeros(ssm_shape, dtype=torch.float32)
    i_conv = torch.zeros(conv_shape, dtype=torch.float32)
    y_int = gs.gdp_step(**b, inter=(i_ssm, i_conv, kw["slots"].clone()), tiles=tl_)
    res[name] = (y_dec, a["s_buf"], y_int, i_ssm)
for i, what in enumerate(("decode_y", "decode_state", "verify_y", "verify_states")):
    print(f"RESULT {what} equal={torch.equal(res['ref'][i], res['new'][i])}")
'''


def _run(mut: str = "") -> str:
    env = dict(os.environ)
    env.update(TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES="", MUT=mut)
    p = subprocess.run([sys.executable, "-c", SCRIPT], capture_output=True, text=True, timeout=900, env=env)
    assert p.returncode == 0, (p.stdout[-2000:], p.stderr[-4000:])
    return p.stdout


def _check(out: str) -> None:
    for what in ("decode_y", "decode_state", "verify_y", "verify_states"):
        assert f"RESULT {what} equal=True" in out, (what, out[-600:])


def test_basalts_tile_is_the_reference_tile_bit_for_bit_in_the_interpreter():
    _check(_run())


def test_mutant_value_rows_at_a_stale_32_row_stride_are_caught():
    with pytest.raises(AssertionError):
        _check(_run("stale_stride"))


def test_the_tile_rule_and_the_boot_check():
    from flliper.kernels.ops.mamba import gdp_step as gs
    from flliper.srt.models import mistral_large_5 as m

    assert gs.delta_tiles(64) == (8, 8) and gs.delta_tiles(64, gs.REFERENCE_TILES) == (32, 1) and gs.delta_tiles(4) == (4, 4)
    src = "".join(inspect.getsource(m).split())
    assert "_gs.delta_tiles_selftest(self.home,int(gdp.h),int(gdp.kd),int(gdp.vd),int(gdp.r))" in src
    body = "".join(inspect.getsource(gs.gdp_step).split())
    assert "bv,warps=delta_tiles(vd,tiles)" in body and "num_warps=warps,num_stages=3)" in body
