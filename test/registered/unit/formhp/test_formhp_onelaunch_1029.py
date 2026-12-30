# SPDX-License-Identifier: Apache-2.0
"""formhp-onelaunch-1029: a swap conversion unit converts its codes in ONE Triton launch (was four). CPU only: the interpreter
for the bytes, ``triton.compile`` for sm_120 in a subprocess without the interpreter for the card.

formb169 bs1 py-spy, staging thread: convert_weights + convert_scales + Triton's jit run / driver ~1.4 ms of a 21-ms round --
four launches per conversion unit (w13 codes, w13 scales, w2 codes, w2 scales), each through Triton's Python binder holding the
GIL. ``_convert_codes_kernel`` runs the four passes in one grid (programs, experts, 4).

Pinned: ``convert_codes`` ggml <-> marlin = the four-launch bytes, bit for bit; one launch per call; the switch off = four;
every launch the wrapper makes compiles for sm_120 (the card's compiler, not the interpreter).
"""

from __future__ import annotations

import ast
import os
import subprocess
import sys
import textwrap

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt.layers.quantization import nvfp4_expert_layout_kernels as kx  # noqa: E402
from flliper.srt.layers.quantization import nvfp4_expert_layouts as nl  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=400, suite="base-a-test-cpu")

_PY = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "python"))


def _ggml(e, n_ff=128, hidden=128, seed=0):
    g = torch.Generator().manual_seed(seed)
    w13 = torch.randint(0, 256, (e, 2 * n_ff, hidden // 64, 36), dtype=torch.uint8, generator=g)
    w2 = torch.randint(0, 256, (e, hidden, n_ff // 64, 36), dtype=torch.uint8, generator=g)
    return kx.GgmlExpertBlock(w13, w2, None, None)


def _bits(t):
    return t.contiguous().view(torch.uint8).reshape(-1)


def _both(src, dst, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_CONVERT_ONE_LAUNCH", "0")
    four = kx.convert_codes(src, dst)
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_CONVERT_ONE_LAUNCH", "1")
    one = kx.convert_codes(src, dst)
    return four, one


@pytest.mark.parametrize("e", [1, 3])
def test_one_launch_is_bit_identical_both_ways(monkeypatch, e):
    g = _ggml(e, seed=e)
    four, one = _both(g, "marlin", monkeypatch)
    for a, b in zip(four, one):
        assert a.dtype == b.dtype and tuple(a.shape) == tuple(b.shape) and torch.equal(_bits(a), _bits(b))
    mb = nl.MarlinExpertBlock(one[0], one[2], one[1], one[3], None, None)
    four, back = _both(mb, "ggml", monkeypatch)
    assert back[0] is back[1] and back[2] is back[3]  # ggml: one block tensor per matrix
    for a, b in zip(four, back):
        assert torch.equal(_bits(a), _bits(b))


def test_repro_formb169_a_conversion_unit_is_one_launch(monkeypatch):
    seen = []
    for name in ("_convert_weight_kernel", "_convert_scale_kernel", "_convert_codes_kernel"):
        k = getattr(kx, name)

        class Rec:
            def __init__(self, k, name):
                self.k, self.name = k, name

            def __getitem__(self, grid):
                seen.append(self.name)
                return self.k[grid]

        monkeypatch.setattr(kx, name, Rec(k, name))
    g = _ggml(2)
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_CONVERT_ONE_LAUNCH", "1")
    kx.convert_codes(g, "marlin")
    assert seen == ["_convert_codes_kernel"], seen  # before: 2 x weight + 2 x scale
    seen.clear()
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_CONVERT_ONE_LAUNCH", "0")
    kx.convert_codes(g, "marlin")
    assert sorted(seen) == ["_convert_scale_kernel"] * 2 + ["_convert_weight_kernel"] * 2


_CODE = textwrap.dedent(
    """
    import torch
    from flliper.srt.layers.quantization import nvfp4_expert_layout_kernels as kx
    from flliper.srt.layers.quantization import nvfp4_expert_layouts as nl
    from flliper.test import triton_compile_check as tcc
    rec_all = []
    with tcc.capture(kx, "_convert_codes_kernel") as rec:
        for (n_ff, hidden) in ((128, 128), (512, 2048)):            # test geometry and the NF expert (inter 512, hidden 2048)
            for e in (1, 6):
                g = kx.GgmlExpertBlock(torch.zeros(e, 2 * n_ff, hidden // 64, 36, dtype=torch.uint8),
                                       torch.zeros(e, hidden, n_ff // 64, 36, dtype=torch.uint8), None, None)
                for blk in (None, 128, 4096):
                    try:
                        kx.convert_codes(g, "marlin", block=blk)
                    except Exception:
                        pass
                    w13 = torch.zeros(e, hidden // 16, 4 * n_ff, dtype=torch.int32)
                    w2 = torch.zeros(e, n_ff // 16, 2 * hidden, dtype=torch.int32)
                    s13 = torch.zeros(e, hidden // 16, 2 * n_ff, dtype=torch.uint8).view(torch.float8_e4m3fn)
                    s2 = torch.zeros(e, n_ff // 16, hidden, dtype=torch.uint8).view(torch.float8_e4m3fn)
                    try:
                        kx.convert_codes(nl.MarlinExpertBlock(w13, w2, s13, s2, None, None), "ggml", block=blk)
                    except Exception:
                        pass
    res = tcc.compile_all(rec, cc=120)
    bad = [(k, e) for k, e in res if e is not None]
    print("RES", [len(rec), len(res), [k + " -> " + e for k, e in bad][:4]])
    """
)


def test_every_one_launch_variant_compiles_for_sm120():
    env = {k: v for k, v in os.environ.items() if k != "TRITON_INTERPRET"}
    env.update(CUDA_VISIBLE_DEVICES="", PYTHONPATH=_PY, FLLIPER_FORMHP_SWAP_CONVERT_ONE_LAUNCH="1")
    p = subprocess.run([sys.executable, "-c", _CODE], env=env, capture_output=True, text=True, timeout=1800)
    out = [l for l in p.stdout.splitlines() if l.startswith("RES ")]
    assert out, p.stdout[-2000:] + p.stderr[-3000:]
    n_launch, n_variants, bad = ast.literal_eval(out[0][4:])
    assert n_launch >= 12 and n_variants >= 4, (n_launch, n_variants)
    assert bad == [], bad
