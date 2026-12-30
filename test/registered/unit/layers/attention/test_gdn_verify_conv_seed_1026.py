# SPDX-License-Identifier: Apache-2.0
"""formhp-dense-1026 lever C: the GDN TARGET_VERIFY conv-window seed (7 torch ops per layer) as ONE kernel. CPU only.

Pinned:
  * the kernel (Triton interpreter, TRITON_INTERPRET=1) equals the torch statements bit for bit -- the seeded private window (every lane,
    padded ones too) and the kernel row table -- for dense and page-major-strided pools, int32 / int64 slot tables, padded (-1) lanes,
    a window wider than one block;
  * a hand-computed oracle pins the statements themselves;
  * the self-test has teeth (a wrong copy / a wrong pad row / an untouched padded lane is reported);
  * through ``GDNAttnBackend._target_verify_conv`` (the real method, the conv kernel replaced by a recorder): the fused path hands the
    conv kernel the SAME window bytes and the SAME row table as the statements path, and a failed self-test / CPU keeps the statements.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import subprocess
import sys
import textwrap

import torch

from flliper.srt.layers.attention.linear import verify_conv_seed as vcs
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

_PY = vcs.__file__.rsplit("/flliper/", 1)[0]


def _run(code: str) -> str:
    env = dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES="", PYTHONPATH=_PY, FLLIPER_FORMHP_GDN_VERIFY_CONV_DIRECT="0")  # formhp-gdnfuse-1101: these tests pin the SEEDED window (the direct form has its own file)
    p = subprocess.run([sys.executable, "-c", textwrap.dedent(code)], env=env, capture_output=True, text=True, timeout=900)
    out = [l for l in p.stdout.splitlines() if l.startswith("RES ")]
    assert out, p.stdout[-2000:] + p.stderr[-3000:]
    return out[0][4:]


def test_kernel_equals_the_torch_statements_under_the_triton_interpreter():
    res = _run("""
        from flliper.srt.layers.attention.linear import verify_conv_seed as vcs
        print("RES", vcs.selftest("cpu"))
    """)
    assert res == "(True, 'ok')", res


def test_the_statements_match_a_hand_computed_oracle():
    conv = torch.arange(4 * 2 * 3, dtype=torch.float32).reshape(4, 2, 3)   # slot s holds s*6 .. s*6+5
    scratch = torch.full((4, 2, 3), -1.0)
    slots = torch.tensor([2, -1, 3], dtype=torch.int32)
    rows = torch.tensor([0, 1, 2], dtype=torch.int32)
    k = vcs.reference_seed(scratch, conv, slots, rows)
    assert k.tolist() == [0, -1, 2]
    assert scratch[0].flatten().tolist() == [12, 13, 14, 15, 16, 17]       # slot 2
    assert scratch[1].flatten().tolist() == [0, 1, 2, 3, 4, 5]             # padded lane: row 0's window, as the index_copy_ always did
    assert scratch[2].flatten().tolist() == [18, 19, 20, 21, 22, 23]       # slot 3
    assert scratch[3].flatten().tolist() == [-1.0] * 6                     # a row nobody owns is untouched


def test_the_self_test_has_teeth():
    res = _run("""
        import torch
        from flliper.srt.layers.attention.linear import verify_conv_seed as vcs
        real = vcs.seed_verify_conv_window

        def mutant(kind):
            def fn(scratch, conv, slots, rows, **kw):
                out = real(scratch, conv, slots, rows, **kw)
                if kind == "copy":
                    scratch[rows[0].long(), 0, 0] += 1
                elif kind == "pad":
                    out[-1] = rows[-1]
                elif kind == "padded_lane_untouched":
                    scratch[rows[-1].long()].fill_(7)
                elif kind == "dtype":
                    out = out.to(torch.int64)
                return out
            return fn

        verdicts = {}
        for kind in ("none", "copy", "pad", "padded_lane_untouched", "dtype"):
            vcs.seed_verify_conv_window = mutant(kind)
            verdicts[kind] = vcs.selftest("cpu")[0]
        print("RES", verdicts)
    """)
    assert res == "{'none': True, 'copy': False, 'pad': False, 'padded_lane_untouched': False, 'dtype': False}", res


_E2E = """
import torch
from types import SimpleNamespace
from flliper.srt.layers.attention.linear import gdn_backend as gb
from flliper.srt.layers.attention.linear import verify_conv_seed as vcs

seen = {}

def fake_conv(x, state, w, b, act, **kw):
    seen["state"] = state.clone()
    seen["krows"] = kw["conv_state_indices"].clone()
    return x

gb.causal_conv1d_update = fake_conv

def run(ok):
    torch.manual_seed(3)
    pool, dim, W, B = 9, 700, 3, 4
    conv = torch.randn(pool, dim, W)
    scratch = torch.full((B, dim, W), 5.0)
    be = object.__new__(gb.GDNAttnBackend)
    be._verify_conv_scratch = scratch
    st = vcs.SeedState()
    st.ok = ok
    be._verify_conv_seed_state = st
    layer = SimpleNamespace(conv_weights=None, bias=None, activation="silu")
    slots = torch.tensor([4, 1, -1, 7], dtype=torch.int32)
    rows = torch.arange(B, dtype=torch.int32)
    x = torch.zeros(B, 5, 3)
    be._target_verify_conv(layer, x, conv, slots, None, rows, None, None, None)
    return seen["state"], seen["krows"]

sa, ka = run(True)     # fused kernel (Triton interpreter)
sb, kb = run(False)    # the torch statements
print("RES", bool(torch.equal(sa, sb)), bool(torch.equal(ka, kb)), ka.tolist(), ka.dtype == kb.dtype)
"""


def test_target_verify_conv_hands_the_conv_kernel_the_same_window_and_rows_either_way():
    assert _run(_E2E) == "True True [0, 1, -1, 3] True"


def test_cpu_and_failed_selftest_keep_the_statements():
    from flliper.srt.layers.attention.linear import gdn_backend as gb

    be = object.__new__(gb.GDNAttnBackend)
    scratch = torch.zeros(2, 4, 3)
    conv = torch.zeros(3, 4, 3)
    slots = torch.tensor([0, 1], dtype=torch.int32)
    rows = torch.arange(2, dtype=torch.int32)
    assert be._seed_verify_conv_window(scratch, conv, slots, rows) is None      # CPU, no interpreter: declines, verdict False
    assert be._verify_conv_seed_state.ok is False
    be._verify_conv_seed_state.ok = False
    assert be._seed_verify_conv_window(scratch, conv, slots, rows) is None
