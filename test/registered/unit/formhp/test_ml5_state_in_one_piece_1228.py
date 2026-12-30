# SPDX-License-Identifier: Apache-2.0
"""A slot of the state pool in one piece (conv tail and state of all layers behind one another) instead of layer by layer: the GDP mixer's kernels take the distance from one slot to the next as it is. CPU only, in Triton's
interpreter (a process of its own):

  * a decode step and a verify pass (one token a program, and one program for all) leave the same numbers, bit for bit, in both layouts: the output, the state, the tail, what the pass keeps for the commit;
  * nothing outside the slot and the row of the pass is written, in any layer;
  * a layout whose slot is not one piece is refused by name;
  * MUTANT: the state's distance left at the layer-by-layer one."""
import os
import subprocess
import sys

import pytest

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=120, suite="base-a-test-cpu")

CODE = r'''
import os, sys, torch
mutant = sys.argv[1] == "1"
from flliper.kernels.ops.mamba import gdp_step as gs
if mutant:
    import importlib.util, tempfile
    src = open(gs.__file__).read()
    a = "        p_h = s_buf + slot * SLOT + i_h * (V * K)"
    assert src.count(a) == 1, a
    path = tempfile.mkdtemp() + "/gdp_step_mutant.py"
    open(path, "w").write(src.replace(a, "        p_h = s_buf + slot * (H * V * K) + i_h * (V * K)"))
    spec = importlib.util.spec_from_file_location("gdp_step_mutant", path)
    gs = importlib.util.module_from_spec(spec)
    sys.modules["gdp_step_mutant"] = gs
    spec.loader.exec_module(gs)
H, K, V, R, L = 4, 32, 16, 2, 3
C = H * K + H * R * K + H * R * V
S = H * V * K


def pool(slots, layers, *inner):
    """[slot, everything a slot holds] and per inner shape the views [layer, slot, *shape] into it"""
    n = sum(int(torch.Size(x).numel()) for x in inner) * layers
    raw, views, at = torch.randn(slots, n), [], 0
    for x in inner:
        m = int(torch.Size(x).numel())
        views.append(raw[:, at: at + layers * m].reshape(slots, layers, *x).transpose(0, 1) if False else raw.as_strided((layers, slots, *x), (m, n, *torch.empty(x).stride()), at))
        at += layers * m
    return raw, views


for w in (1, 4):
    for mode, conv in (("decode", None), ("inter", "tok"), ("inter", "seq")):
        for layer in (0, 2):
            kw, (ssm_shape, conv_shape) = gs.delta_tiles_case("cpu", H, K, V, R, width=w, dtype=torch.float32)
            slots_n, rows_n = int(kw["s_buf"].shape[0]), int(ssm_shape[0])
            kw["conv_buf"] = kw["conv_buf"].transpose(1, 2).contiguous()       # the pool's tail, [slot, C, 3]
            kw["slots"] = torch.tensor([2, 0], dtype=torch.int64)
            irows = torch.tensor([1, 0], dtype=torch.int64)
            a = dict(kw, s_buf=kw["s_buf"].clone(), conv_buf=kw["conv_buf"].clone())
            ref_i = (torch.zeros(ssm_shape), torch.zeros(conv_shape))
            y0 = gs.gdp_step(**a, conv_cm=True, conv=conv, inter=(*ref_i, irows) if mode == "inter" else None)
            raw, (cv, sv) = pool(slots_n, L, (C, 3), (H, V, K))
            raw_i, (ci, si) = pool(rows_n, L, tuple(conv_shape[1:]), tuple(ssm_shape[1:]))
            cv[layer].copy_(kw["conv_buf"]), sv[layer].copy_(kw["s_buf"])
            assert not sv[layer].is_contiguous()
            before, before_i = raw.clone(), raw_i.clone()
            y1 = gs.gdp_step(**dict(kw, s_buf=sv[layer], conv_buf=cv[layer]), conv_cm=True, conv=conv, inter=(si[layer], ci[layer], irows) if mode == "inter" else None)
            assert torch.equal(y0, y1), (w, mode, conv, layer, "output")
            assert torch.equal(sv[layer], a["s_buf"]) and torch.equal(cv[layer], a["conv_buf"]), (w, mode, conv, layer, "state")
            if mode == "inter":
                assert torch.equal(raw, before), "a verify pass writes no committed state"
                assert torch.equal(si[layer][irows, :w], ref_i[0][irows, :w]) and torch.equal(ci[layer][irows, :, : w + 2], ref_i[1][irows, :, : w + 2]), (w, conv, layer, "kept for the commit")
                sv_, cv_ = si, ci
                raw, before = raw_i, before_i
            else:
                sv_, cv_ = sv, cv
            sv_[layer], cv_[layer] = 0, 0
            keep = torch.zeros_like(raw, dtype=torch.bool)
            kb = pool(raw.shape[0], L, *((C, 3), (H, V, K)) if mode == "decode" else (tuple(conv_shape[1:]), tuple(ssm_shape[1:])))
            mask, (cm, sm) = kb
            mask.zero_()
            sm[layer], cm[layer] = 1, 1
            assert torch.equal(raw[mask == 0], before[mask == 0]), (w, mode, conv, layer, "outside")
            print("PIECE", w, mode, conv, layer)
try:
    gs.gdp_step(**dict(kw, s_buf=kw["s_buf"].transpose(2, 3).contiguous().transpose(2, 3)), conv_cm=True)
    raise SystemExit("not refused")
except ValueError as exc:
    assert "one behind the other" in str(exc), exc
print("PIECE OK")
'''


def _run(mutant):
    pytest.importorskip("triton")
    r = subprocess.run([sys.executable, "-c", CODE, "1" if mutant else "0"], env=dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES=""), capture_output=True, text=True, timeout=1500)
    return (r.stdout or "") + (r.stderr or "")


def test_a_slot_in_one_piece_gives_the_same_numbers_bit_for_bit():
    out = _run(False)
    assert "PIECE OK" in out and out.count("PIECE ") == 13, out[-3000:]


def test_mutant_the_old_distance_is_noticed():
    assert "PIECE OK" not in _run(True)
