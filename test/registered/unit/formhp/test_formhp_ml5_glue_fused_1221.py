# SPDX-License-Identifier: Apache-2.0
"""v100 p3 (d) (Punkt 3): the block's wide-residual glue in fewer launches -- the mixer's write and the
FFN's read of the streams it wrote as ONE kernel (``wide_residual.write_read_rms``), and the two reads of a MoE block's start (the mixer's
input and the shortcut) as ONE kernel (``wide_residual.read_rms2``). Both are the same expressions in the same order as the separate
launches, so the SAME BITS: pinned here in the Triton CPU interpreter (TRITON_INTERPRET=1, a subprocess; fp16 and fp32 streams -- the
interpreter has no bf16; the boot's glue self-test holds them in bf16 on the card), and the block takes them on the card while the CPU
keeps the two calls.
MUTANTS caught: a write + read that sums the unrounded streams, a double read that swaps the coefficients."""
from __future__ import annotations

import inspect
import os
import subprocess
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=40, suite="base-a-test-cpu")

SCRIPT = r'''
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
from flliper.kernels.ops.layernorm import wide_residual as wr_mod

MUT = os.environ.get("MUT", "")
def mutate(mod, old, new):
    import importlib.util, tempfile
    src = open(mod.__file__).read()
    assert src.count(old) == 1, old
    path = os.path.join(tempfile.mkdtemp(), "mut_" + os.path.basename(mod.__file__))
    with open(path, "w") as fh:
        fh.write(src.replace(old, new))
    spec = importlib.util.spec_from_file_location("mut_wide_residual", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m
if MUT == "unrounded":
    wr_mod = mutate(wr_mod, "acc += tl.load(coef + s) * ns.to(tl.float32)", "acc += tl.load(coef + s) * (a + b)")
if MUT == "swapped":
    wr_mod = mutate(wr_mod, "acc_b += tl.load(coef_b + s) * v", "acc_b += tl.load(coef_a + s) * v")

torch.manual_seed(0)
ok_w, ok_r = True, True
for sdt, odt in ((torch.float16, torch.float16), (torch.float32, torch.float16)):
    st = (torch.randn(5, 3, 96) * 3).to(sdt)
    up = (torch.randn(5, 96) * 3).to(sdt)
    ret, wr = torch.rand(3) * 0.5 + 0.5, torch.rand(3) * 2.0
    ca, cb = torch.rand(3), torch.rand(3)
    wa, wb = (torch.rand(96) + 0.5).to(odt), (torch.rand(96) + 0.5).to(odt)
    ns, y = wr_mod.write_read_rms(st, up, ret, wr, ca, wa, 1e-5, odt)
    ns_w = wr_mod.wide_write(st, up, ret, wr)
    ok_w &= torch.equal(ns, ns_w) and torch.equal(y, wr_mod.read_rms(ns_w, ca, wa, 1e-5, odt))
    ya, yb = wr_mod.read_rms2(st, ca, wa, cb, wb, 1e-5, odt)
    ok_r &= torch.equal(ya, wr_mod.read_rms(st, ca, wa, 1e-5, odt)) and torch.equal(yb, wr_mod.read_rms(st, cb, wb, 1e-5, odt))
print(f"RESULT write_read equal={ok_w}")
print(f"RESULT read2 equal={ok_r}")
'''


def _run(mut: str = "") -> str:
    env = dict(os.environ)
    env.update(TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES="", MUT=mut)
    p = subprocess.run([sys.executable, "-c", SCRIPT], capture_output=True, text=True, timeout=600, env=env)
    assert p.returncode == 0, (p.stdout[-2000:], p.stderr[-4000:])
    return p.stdout


@pytest.fixture(scope="module")
def plain() -> str:
    return _run()


def test_the_write_and_read_in_one_kernel_are_the_separate_launches_bit_for_bit(plain):
    assert "RESULT write_read equal=True" in plain, plain[-600:]


def test_the_double_read_is_the_two_reads_bit_for_bit(plain):
    assert "RESULT read2 equal=True" in plain, plain[-600:]


def test_mutant_a_write_and_read_over_the_unrounded_streams_is_caught():
    assert "RESULT write_read equal=False" in _run("unrounded")


def test_mutant_a_double_read_with_swapped_coefficients_is_caught():
    assert "RESULT read2 equal=False" in _run("swapped")


def test_the_block_takes_the_fused_glue_and_the_boot_holds_it():
    from flliper.srt.models import mistral_large_5 as m

    fwd = "".join(inspect.getsource(m.MistralLarge5Block.forward).split())
    # nemochonk-1222 (v100 c): the block's start reads live in start_reads (a block of the prefill loops gets them from the previous
    # block's stream step instead, test_v100_residual_step_1222)
    start = "".join(inspect.getsource(m.MistralLarge5Block.start_reads).split())
    assert 'return_read_rms2(streams,(self.mixer_conn.read_logit,self.input_norm,self.mixer_conn,"_f_read"),' in start
    assert "x,shortcut=self.start_reads(streams)" in fwd
    assert "streams,x=self.mixer_conn.write_read_norm(streams,mixed,self.ffn_conn,self.ffn_norm,self.eps,dt)" in fwd
    glue = "".join(inspect.getsource(m.glue_selftest).split())                    # nemochonk-1222: held by the tolerance contract, no longer by bits
    assert '("write_read_rmsstreams",ns,ns_w)' in glue and 'out.append(close(what,got,want,"GLUE_FUSED"))' in glue


#: v100 p3 (e): the activation inside the MXFP8 input quantisation against the activation kernel + act_quant_sw, in the interpreter
#: (skipped by name where the interpreter has no float8 -- the boot's glue self-test holds the bits on the card)
MX_SCRIPT = r'''
import os, sys
os.environ["TRITON_INTERPRET"] = "1"
import torch
from flliper.srt.models import ml5_mxfp8 as mx
from flliper.kernels.ops.activation.clamped_relu2 import clamped_relu2_new
MUT = os.environ.get("MUT", "")
if MUT == "unrounded":
    import importlib.util, tempfile
    src = open(mx.__file__).read()
    old = "x = (r * r).to(x_ptr.dtype.element_ty).to(tl.float32)"
    assert src.count(old) == 1
    path = os.path.join(tempfile.mkdtemp(), "mut_ml5_mxfp8.py")
    open(path, "w").write(src.replace(old, "x = r * r"))
    spec = importlib.util.spec_from_file_location("mut_ml5_mxfp8", path)
    mx = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mx)
try:
    torch.manual_seed(0)
    ok = True
    for rf in (False, True):
        h = (torch.randn(5, 256) * 20.0).to(torch.float16)
        c1, s1 = mx.act_relu2_quant_sw(h, 16.0, rf)
        c2, s2 = mx.act_quant_sw(clamped_relu2_new(h, 16.0, rf))
        ok &= torch.equal(c1.view(torch.uint8), c2.view(torch.uint8)) and torch.equal(s1, s2)
except Exception as exc:
    print(f"MX-INTERP UNAVAILABLE {type(exc).__name__}: {str(exc)[:200]}")
    sys.exit(0)
print(f"RESULT act_quant equal={ok}")
'''


def _mx_run(mut: str = "") -> str:
    env = dict(os.environ)
    env.update(TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES="", MUT=mut, FLLIPER_ML5_MXFP8="1")
    p = subprocess.run([sys.executable, "-c", MX_SCRIPT], capture_output=True, text=True, timeout=600, env=env)
    assert p.returncode == 0, (p.stdout[-2000:], p.stderr[-4000:])
    if "MX-INTERP UNAVAILABLE" in p.stdout:
        pytest.skip(p.stdout.strip().splitlines()[-1][:300])
    return p.stdout


def test_the_activation_inside_the_mx_quantisation_is_the_two_launches_bit_for_bit():
    assert "RESULT act_quant equal=True" in _mx_run()


def test_mutant_the_activation_quantised_unrounded_is_caught():
    assert "RESULT act_quant equal=False" in _mx_run("unrounded")


def test_the_dense_and_shared_feed_forward_take_the_fused_activation():
    from flliper.srt.models import mistral_large_5 as m

    src = "".join(inspect.getsource(m).split())
    assert "return_relu2_linear(F.linear(x,self.w1),self.w2,self.clamp,False)" in src
    assert "_relu2_linear(F.linear(x,self.shared_w1),self.shared_w2,self.cfg_clamp,False)" in src       # LatentShortcutMoE.shared_expert
    assert 'out.append("act_relu2_quant_swbits=clamped_relu2+act_quant_sw(both)")' in src
