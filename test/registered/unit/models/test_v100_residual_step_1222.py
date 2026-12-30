"""nemochonk-1222 (v100 c) -- a block boundary of the prefill block loops as Basalt's stream step (src/models/mistral5/kernels/streams.cu:139-232).

The finished block's write (the MoE's routed + shared as update + update2,
instead of add_f32 + wide_write) and the next block's read(s) with their RMS norms (the mixer read; for a MoE block also its shortcut read)
run in ONE kernel (kernels.ops.layernorm.wide_residual.stream_step, WideConnection.step, MistralLarge5Block(nxt=, pre=), run_blocks).

  1. The kernel in Triton's interpreter against the launches it replaces (add_f32 + wide_write + read_rms2 / read_rms): update + update2 with
     two reads, update alone with one read, float32 update. Judged by the tolerance contract, and the bit-equal share is named.
     MUTANTS: update2 dropped; the shortcut read with the mixer's coefficients -- both caught.
  2. The wiring on the CPU (the torch path): run_blocks with the step equals the plain block loop on a small model, every block boundary
     passes the next block's reads, and the last block writes alone. MUTANT: the next block's reads taken from other streams are caught.
"""
from __future__ import annotations

import os
import subprocess
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nc_ref as R  # noqa: E402

from flliper.srt.configs.mistral_large_5 import mistral_large_5_config_from_params  # noqa: E402
from flliper.srt.models import mistral_large_5 as M  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

CODE = r'''
import sys, torch
mutant = sys.argv[1]
from flliper.kernels.ops.layernorm import wide_residual as W
from flliper.kernels.ops.elementwise.add_f32 import add_f32
from flliper.srt.layers.formhp_tolerance import tol_pair
if mutant != "0":   # Triton builds a kernel from its source file: a mutant is a copy of the module on disk
    import importlib.util, tempfile
    src = open(W.__file__).read()
    if mutant == "no_update2":
        a, b = "        u = u + tl.load(update2 + t * D + offs, mask=m, other=0).to(tl.float32)\n", "        u = u\n"
    else:
        a, b = "            acc_b = acc_b + tl.load(coef_b + s) * v\n", "            acc_b = acc_b + tl.load(coef_a + s) * v\n"
    assert src.count(a) == 1, a
    path = tempfile.mkdtemp() + "/wide_residual_mutant.py"
    open(path, "w").write(src.replace(a, b))
    spec = importlib.util.spec_from_file_location("wide_residual_mutant", path)
    W = importlib.util.module_from_spec(spec)
    sys.modules["wide_residual_mutant"] = W
    spec.loader.exec_module(W)
from flliper.kernels.ops.layernorm import wide_residual as REF
g = torch.Generator().manual_seed(1222)
bf, f32 = torch.bfloat16, torch.float32
T, S, D = 7, 3, 192
st = torch.randn(T, S, D, generator=g).to(bf)
up = torch.randn(T, D, generator=g).to(bf)
up2 = torch.randn(T, D, generator=g).to(bf)
ret, wr = torch.rand(S, generator=g) * 0.5 + 0.5, torch.rand(S, generator=g) * 2.0
ca, cb = torch.rand(S, generator=g).to(bf).float(), torch.rand(S, generator=g).to(bf).float()
wa, wb = (torch.rand(D, generator=g) + 0.5).to(bf), (torch.rand(D, generator=g) + 0.5).to(bf)
same = total = 0
for case, u, u2, two in (("moe", up, up2, True), ("one read", up, None, False), ("float32 update", up.float(), None, True)):
    s2, xa, xb = W.stream_step(st, u, u2, ret, wr, ca, wa, cb if two else None, wb if two else None, 1e-5, bf)
    ns = REF.wide_write(st, add_f32(u, u2) if u2 is not None else u, ret, wr)
    ref = (ns,) + (REF.read_rms2(ns, ca, wa, cb, wb, 1e-5, bf) if two else (REF.read_rms(ns, ca, wa, 1e-5, bf),))
    got = (s2, xa) + ((xb,) if two else ())
    assert xb is None or two
    for what, a_, b_ in zip(("streams", "mixer read", "shortcut read"), ref, got):
        ok, why, _w = tol_pair(a_, b_)
        assert ok, f"{case} {what}: {why}"
        same += int((a_.view(torch.int16) == b_.view(torch.int16)).sum())
        total += int(a_.numel())
print(f"STEP-INTERP OK {same} of {total} values bit-equal")
'''


def _run(mutant="0"):
    pytest.importorskip("triton")
    env = dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES="")
    r = subprocess.run([sys.executable, "-c", CODE, mutant], env=env, capture_output=True, text=True, timeout=900)
    return r.returncode == 0 and "STEP-INTERP OK" in r.stdout, (r.stdout or "")[-1500:] + (r.stderr or "")[-3000:]


def test_the_stream_step_is_the_launches_it_replaces_in_the_interpreter():
    ok, out = _run()
    assert ok, out


@pytest.mark.parametrize("mutant", ["no_update2", "shortcut_with_mixer_coefs"])
def test_mutants_of_the_step_kernel_are_caught(mutant):
    ok, out = _run(mutant)
    assert not ok and "AssertionError" in out, out


# 2. the wiring on the CPU ------------------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def tiny():
    torch.manual_seed(0)
    params = R.small_params()
    cfg = mistral_large_5_config_from_params(params)
    model = M.MistralLarge5TextModel(cfg, dtype=torch.float32)
    M.load_checkpoint(model, R.random_weights(params, seed=11).items())
    return model


def _streams(model, T=9):
    ids = torch.randint(0, int(model.config.vocab_size), (T,), generator=torch.Generator().manual_seed(3))
    return model.embed(ids)


def test_run_blocks_with_the_step_equals_the_plain_loop(tiny, monkeypatch):
    s0 = _streams(tiny)
    monkeypatch.setattr(M, "RESIDUAL_STEP", False)
    plain = M.run_blocks(tiny.blocks, tiny.block_ids, s0.clone())
    monkeypatch.setattr(M, "RESIDUAL_STEP", True)
    seen = []
    real = M.MistralLarge5Block.forward

    def spy(self, streams, *a, nxt=None, pre=None, **kw):
        seen.append((nxt is not None, pre is not None))
        return real(self, streams, *a, nxt=nxt, pre=pre, **kw)

    monkeypatch.setattr(M.MistralLarge5Block, "forward", spy)
    stepped = M.run_blocks(tiny.blocks, tiny.block_ids, s0.clone())
    assert torch.equal(stepped, plain)
    n = len(list(tiny.block_ids))
    assert seen == [(True, False)] + [(True, True)] * (n - 2) + [(False, True)]     # every boundary passes the reads, the last writes alone


def test_mutant_reads_handed_from_the_wrong_block_are_caught(tiny, monkeypatch):
    s0 = _streams(tiny)
    monkeypatch.setattr(M, "RESIDUAL_STEP", False)
    plain = M.run_blocks(tiny.blocks, tiny.block_ids, s0.clone())
    monkeypatch.setattr(M, "RESIDUAL_STEP", True)
    real_step = M.WideConnection.step

    def wrong(self, streams, update, update2, nxt_block, eps, out_dtype):
        s2, _pre = real_step(self, streams, update, update2, nxt_block, eps, out_dtype)
        return s2, nxt_block.start_reads(s2 * 1.001)         # the next block's reads of other streams
    monkeypatch.setattr(M.WideConnection, "step", wrong)
    assert not torch.equal(M.run_blocks(tiny.blocks, tiny.block_ids, s0.clone()), plain)


def test_the_moe_hands_routed_and_shared_apart_only_on_request(monkeypatch):
    import inspect

    src = inspect.getsource(M.LatentShortcutMoE.joined)                      # both orders of the block end here (nemochonk-1223)
    assert "if split:\n                return routed, shared" in src
    assert "return add_f32(routed, shared)" in src
    blk = inspect.getsource(M.MistralLarge5Block._moe_end)
    assert "u, u2 = upd if isinstance(upd, tuple) else (upd, None)" in blk
    assert "out = self.ffn_conn.step(streams, u, u2, nxt, nxt.eps, dt)" in blk
