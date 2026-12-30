# SPDX-License-Identifier: Apache-2.0
"""formhp-gdnfuse-1101 (FORMHP-GDN-VERIFY-CONV-DIRECT): the GDN TARGET_VERIFY conv reads the pool's conv window in place. CPU only.

Why: formb229c NVFP4 (DENSECLOCK-FINE) gdn_block.core 28.4 us x 36 layers = 1.02 ms/round against a byte floor of 2.2 us/layer (gap 0.94 ms/round).
The core is three graph nodes (verify-conv seed, conv update, ReplaySSM verify with the gnorm epilogue); the seed's private window and the
conv kernel's shifted-window write-back are dead work (nothing reads the written window: outputs / intermediate windows come from the registers
STEP 1 loaded; the commit rebuilds the pool row from the intermediate windows).

Pinned:
  * the conv kernel (Triton interpreter, TRITON_INTERPRET=1) with ``write_state=False`` on the POOL equals the seeded private window path bit for
    bit -- outputs and intermediate windows -- and leaves the pool bytes untouched; dense and page-major-strided pools, int32 / int64 slot tables
    with a padded (-1) lane, steps 1 / 8, widths 3 / 4;
  * the default (``write_state=True``, the decode path) still stores the shifted window (oracle);
  * the self-test has teeth (a wrong output / a write into the pool are reported);
  * through ``GDNAttnBackend._target_verify_conv`` (the real method, the conv kernel replaced by a recorder): a validated state hands the conv
    kernel the POOL with the batch's own slot table and ``write_state=False``; an unvalidated / failed state, the Notaus and a tree draft keep the
    seeded private window; CPU outside the interpreter keeps it;
  * the kernel source: WRITE_STATE gates STEP 2 only.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pathlib
import subprocess
import sys
import textwrap

import torch

from flliper.srt.layers.attention.linear import verify_conv_direct as vcd
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=120, suite="base-a-test-cpu")

_PY = vcd.__file__.rsplit("/flliper/", 1)[0]
KERNEL = pathlib.Path(_PY) / "flliper" / "srt" / "layers" / "attention" / "mamba" / "causal_conv1d_triton.py"


def _run(code: str, **env_extra) -> str:
    env = dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES="", PYTHONPATH=_PY, **env_extra)
    p = subprocess.run([sys.executable, "-c", textwrap.dedent(code)], env=env, capture_output=True, text=True, timeout=1500)
    out = [ln for ln in p.stdout.splitlines() if ln.startswith("RES ")]
    assert out, p.stdout[-2000:] + p.stderr[-3000:]
    return out[0][4:]


def test_direct_form_equals_the_seeded_private_window_under_the_triton_interpreter():
    res = _run("""
        from flliper.srt.layers.attention.linear import verify_conv_direct as vcd
        import torch
        r = []
        for width, steps, dt in ((4, 8, torch.float32), (3, 1, torch.float32), (4, 1, torch.bfloat16), (3, 8, torch.bfloat16)):
            r.append(vcd.selftest("cpu", dim=300, width=width, steps=steps, pool=7, batch_sizes=(2, 3), dtype=dt))
        print("RES", all(ok for ok, _ in r), [w for _, w in r])
    """)
    assert res.startswith("True"), res


def test_the_default_still_stores_the_shifted_window():
    res = _run("""
        import torch
        from flliper.srt.layers.attention.mamba.causal_conv1d_triton import causal_conv1d_update
        torch.manual_seed(1)
        dim, width, steps = 6, 4, 2
        st = torch.arange(3 * dim * (width - 1), dtype=torch.float32).reshape(3, dim, width - 1)
        before = st.clone()
        x = torch.randn(1, steps, dim).transpose(1, 2)
        w = torch.randn(dim, width)
        causal_conv1d_update(x, st, w, None, "silu", conv_state_indices=torch.tensor([2], dtype=torch.int32))
        # row 2 after: [old[1:], x tail] per channel (state_len 3, seqlen 2): window = old[2], x0, x1
        exp = torch.cat([before[2][:, 2:], x[0].t().t()[:, :steps]], dim=1)
        ok = bool(torch.equal(st[2], exp)) and bool(torch.equal(st[0], before[0])) and bool(torch.equal(st[1], before[1]))
        causal_conv1d_update(x, st, w, None, "silu", conv_state_indices=torch.tensor([0], dtype=torch.int32), write_state=False)
        print("RES", ok, bool(torch.equal(st[0], before[0])))
    """)
    assert res == "True True", res


def test_selftest_has_teeth():
    res = _run("""
        import torch
        from flliper.srt.layers.attention.mamba import causal_conv1d_triton as cc
        from flliper.srt.layers.attention.linear import verify_conv_direct as vcd
        orig = cc.causal_conv1d_update
        def wrong_out(*a, **k):
            o = orig(*a, **k)
            if k.get("write_state", True) is False:
                o[0, 0, 0] += 1.0
            return o
        cc.causal_conv1d_update = wrong_out
        a = vcd.selftest("cpu", dim=64, width=4, steps=2, pool=5, batch_sizes=(2,), dtype=torch.float32)
        def writes_pool(*a, **k):
            k = dict(k); k["write_state"] = True
            return orig(*a, **k)
        cc.causal_conv1d_update = writes_pool
        b = vcd.selftest("cpu", dim=64, width=4, steps=2, pool=5, batch_sizes=(2,), dtype=torch.float32)
        print("RES", a, b)
    """)
    assert "'outputs differ" in res and "'the pool changed" in res and res.count("(False,") == 2, res


_E2E = """
import torch
from types import SimpleNamespace
from flliper.srt.layers.attention.linear import gdn_backend as gb
from flliper.srt.layers.attention.linear import verify_conv_direct as vcd
from flliper.srt.layers.attention.linear import verify_conv_seed as vcs

seen = {}

def fake_conv(x, state, w, b, act, **kw):
    seen["state"] = state
    seen["kw"] = kw
    return x

gb.causal_conv1d_update = fake_conv

def run(ok, tree=False):
    torch.manual_seed(3)
    pool, dim, W, B = 9, 700, 3, 4
    conv = torch.randn(pool, dim, W)
    scratch = torch.full((B, dim, W), 5.0)
    be = object.__new__(gb.GDNAttnBackend)
    be._verify_conv_scratch = scratch
    st = vcs.SeedState(); st.ok = False
    be._verify_conv_seed_state = st
    dst = vcd.DirectState(); dst.ok = ok
    be._verify_conv_direct_state = dst
    layer = SimpleNamespace(conv_weights=None, bias=None, activation="silu")
    slots = torch.tensor([4, 1, -1, 7], dtype=torch.int32)
    rows = torch.arange(B, dtype=torch.int32)
    x = torch.zeros(B, 5, 3)
    inter = torch.zeros(B, 3, 5, W - 1)
    parent = torch.zeros(B, 3, dtype=torch.int32) if tree else None
    be._target_verify_conv(layer, x, conv, slots, inter, rows, None, None, parent)
    return conv, scratch, slots, rows, inter

conv, scratch, slots, rows, inter = run(True)
direct = (seen["state"] is conv, seen["kw"]["conv_state_indices"] is slots, seen["kw"].get("write_state"), bool(torch.equal(scratch, torch.full_like(scratch, 5.0))),
          bool(torch.equal(seen["kw"]["intermediate_state_indices"], rows)), seen["kw"]["intermediate_conv_window"] is inter)
conv, scratch, slots, rows, inter = run(False)
seeded = (seen["state"] is scratch, seen["kw"].get("write_state", True))
conv, scratch, slots, rows, inter = run(True, tree=True)
tree = (seen["state"] is scratch, seen["kw"].get("write_state", True))
print("RES", direct, seeded, tree)
"""


def test_target_verify_conv_hands_the_pool_in_place_only_when_validated_and_linear():
    res = _run(_E2E, FLLIPER_FORMHP_GDN_VERIFY_CONV_DIRECT="1")
    assert res == "(True, True, False, True, True, True) (True, True) (True, True)", res


def test_notaus_and_cpu_keep_the_seeded_window():
    res = _run("""
        import torch
        from types import SimpleNamespace
        from flliper.srt.layers.attention.linear import gdn_backend as gb
        be = object.__new__(gb.GDNAttnBackend)
        conv = torch.zeros(3, 8, 3)
        x = torch.zeros(2, 8, 4)
        layer = SimpleNamespace(activation="silu")
        a = be._verify_conv_direct(layer, x, conv)   # interpreter on, switch on: validated by the self-test of the real window shape
        print("RES", a, be._verify_conv_direct_state.ok)
    """, FLLIPER_FORMHP_GDN_VERIFY_CONV_DIRECT="1")
    assert res == "True True", res
    res = _run("""
        import torch
        from types import SimpleNamespace
        from flliper.srt.layers.attention.linear import gdn_backend as gb
        be = object.__new__(gb.GDNAttnBackend)
        a = be._verify_conv_direct(SimpleNamespace(activation="silu"), torch.zeros(2, 8, 4), torch.zeros(3, 8, 3))
        print("RES", a, be._verify_conv_direct_state.ok)
    """, FLLIPER_FORMHP_GDN_VERIFY_CONV_DIRECT="0")
    assert res == "False False", res
    # CPU outside the interpreter: declines, verdict False
    from flliper.srt.layers.attention.linear import gdn_backend as gb

    be = object.__new__(gb.GDNAttnBackend)
    assert be._verify_conv_direct(None, torch.zeros(2, 8, 4), torch.zeros(3, 8, 3)) is False
    assert be._verify_conv_direct_state.ok is False


def test_switch_default_on_and_registered():
    from flliper.srt.environ import envs

    assert envs.FLLIPER_FORMHP_GDN_VERIFY_CONV_DIRECT.get() is True
    assert vcd.on() is True


def test_write_state_gates_step_2_only():
    s = KERNEL.read_text()
    assert "WRITE_STATE: tl.constexpr = True," in s and "write_state: bool = True," in s and "WRITE_STATE=bool(write_state)," in s
    a = s.index("    if WRITE_STATE:\n")
    b = s.index("    # STEP 3: init accumulator")
    block = s[a:b]
    assert "tl.store(conv_state_ptrs_target, new_conv_state, mask)" in block
    # STEP 1's loads (the registers every output reads) are outside the gate, and so are the intermediate-window stores and the outputs
    assert "col0 = tl.load(conv_states_ptrs, mask_w, 0.0)" not in block
    after = s[b:]
    assert "tl.store(o_ptrs, acc, mask=mask_1d)" in after and "tl.store(base_ptr + 0 * stride_inter_win, col0, mask=mask_w)" in after
