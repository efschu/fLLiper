# SPDX-License-Identifier: Apache-2.0
"""formhp-dense-1026 lever A: the captured window's preamble (casts + classify + tier_inputs + stats) as ONE kernel. CPU only.

Pinned:
  * the kernel (run by the Triton interpreter, TRITON_INTERPRET=1) equals the torch chain it replaces BIT FOR BIT -- outputs, the range-error
    count, the distinct-cold count and the heat window -- on random tier maps with duplicate and out-of-range ids, int64 / int32 ids, bf16 /
    fp32 weights, rows 1 / 5 / 16 / 48 (the boot self-test is that same function);
  * the torch chain itself equals a hand-computed oracle on a small case (so "kernel == chain" is not two copies of one mistake);
  * the self-test has teeth: a kernel wrapper that flips one slot / drops one cold expert / miscounts heat / ignores the error count is
    reported as a mismatch (the fallback to the torch chain hangs on this verdict);
  * ``FormhpGraphWindow`` keeps the torch chain on CPU tensors (the existing graph-window suite covers its outputs) and after a failed
    self-test.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import subprocess
import sys
import textwrap

import torch

from flliper.srt.layers.moe import formhp_window_prep as wp
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

_PY = wp.__file__.rsplit("/flliper/", 1)[0]  # the ``python`` dir the subprocess imports flliper from


def _run(code: str) -> str:
    env = dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES="", PYTHONPATH=os.path.abspath(_PY))
    p = subprocess.run([sys.executable, "-c", textwrap.dedent(code)], env=env, capture_output=True, text=True, timeout=900)
    out = [l for l in p.stdout.splitlines() if l.startswith("RES ")]
    assert out, p.stdout[-2000:] + p.stderr[-3000:]
    return out[0][4:]


def test_kernel_equals_the_torch_chain_under_the_triton_interpreter():
    res = _run("""
        from flliper.srt.layers.moe import formhp_window_prep as wp
        prep = wp.WindowPrep(512, "cpu")
        ok, why = wp.selftest(prep, experts=512, top_k=10, rows=(1, 5, 16, 48), device="cpu")
        print("RES", ok, why)
    """)
    assert res == "True ok", res


def test_the_torch_chain_matches_a_hand_computed_oracle():
    E = 8
    tier = torch.tensor([0, 1, 2, 3, 0, 3, 3, 1], dtype=torch.uint8)           # host peer1 peer2 cpu host cpu cpu peer1
    slot = torch.tensor([5, 6, 7, -1, 8, -1, -1, 9], dtype=torch.int16)
    row = torch.tensor([-1, -1, -1, 40, -1, 41, 42, -1], dtype=torch.int32)
    ids = torch.tensor([[3, 3, 0], [9, -2, 6]], dtype=torch.int64)             # row 1: two out-of-range ids (clamped to 7 and 0)
    w = torch.tensor([[0.5, 0.25, 0.125], [1.0, 2.0, 4.0]], dtype=torch.float32)
    err = torch.zeros(1, dtype=torch.int64)
    cold = torch.zeros(1, dtype=torch.int64)
    heat = torch.zeros(E, dtype=torch.int32)
    ids32, w32, cslots, cw, hslots, hw = wp.reference_prep(ids, w, tier, slot, row, err, cold, heat, tier_host=0, tier_cpu=3)
    assert ids32.tolist() == [[3, 3, 0], [9, -2, 6]]
    # safe = [[3,3,0],[7,0,6]] -> tiers [[cpu,cpu,host],[peer1,host,cpu]]
    assert cslots.tolist() == [[40, 40, -1], [-1, -1, 42]]
    assert cw.tolist() == [[0.5, 0.25, 0.0], [0.0, 0.0, 4.0]]
    assert hslots.tolist() == [[-1, -1, 5], [-1, 5, -1]]
    assert hw.tolist() == [[0.0, 0.0, 0.125], [0.0, 2.0, 0.0]]
    assert err.tolist() == [2]
    assert cold.tolist() == [2]                      # experts 3 (twice) and 6
    assert heat.tolist() == [2, 0, 0, 2, 0, 0, 1, 1]  # safe ids 3,3,0,7,0,6


def test_the_self_test_has_teeth():
    res = _run("""
        import torch
        from flliper.srt.layers.moe import formhp_window_prep as wp
        real = wp.window_prep

        def mutant(kind):
            def fn(prep, ids, weights, tier, slot, row, err, cold1, heat, **kw):
                out = real(prep, ids, weights, tier, slot, row, err, cold1, heat, **kw)
                if kind == "slot":
                    out[4][0, 0] += 1
                elif kind == "weight":
                    out[3][0, 0] = out[3][0, 0] + 1.0
                elif kind == "cold":
                    cold1.add_(1)
                elif kind == "heat" and heat is not None:
                    heat[0] += 1
                elif kind == "err":
                    err.sub_(1)
                return out
            return fn

        verdicts = {}
        for kind in ("none", "slot", "weight", "cold", "heat", "err"):
            wp.window_prep = mutant(kind)
            ok, why = wp.selftest(wp.WindowPrep(512, "cpu"), experts=512, top_k=10, rows=(5,), device="cpu")
            verdicts[kind] = ok
        print("RES", verdicts)
    """)
    assert res == "{'none': True, 'slot': False, 'weight': False, 'cold': False, 'heat': False, 'err': False}", res


def test_the_window_keeps_the_torch_chain_off_cuda_and_after_a_failed_selftest():
    from flliper.srt import formhp_graph_window as gw

    class _Fake:
        _prep = None
        chosen = None                          # no router's kernel made this window's tables
        max_rows = 16

    win = _Fake()
    ids = torch.zeros((2, 3), dtype=torch.int64)
    w = torch.zeros((2, 3))
    # CPU tensors: no kernel, nothing cached
    assert gw.FormhpGraphWindow._fused_prep(win, 0, ids, w) is None
    assert win._prep is None

    class _P:
        ok = False

    win._prep = _P()  # a failed self-test is sticky: the chain, never the kernel
    assert gw.FormhpGraphWindow._fused_prep(win, 0, ids, w) is None
