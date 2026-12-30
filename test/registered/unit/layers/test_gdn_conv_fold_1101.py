# SPDX-License-Identifier: Apache-2.0
"""formhp-gdnconvfold-1101 (FORMHP-GDN-CONV-FOLD): the GDN target-verify's causal conv as the ReplaySSM verify kernel's prologue. CPU only.

Why: after formhp-gdnfuse-1101 the verify core of a GDN layer is two graph nodes -- the conv update and the ReplaySSM verify kernel that reads its
output as q / k / v. The conv is channel-wise, so the verify kernel computes the taps of the channels it loads itself (gdn_conv_fold.py).

Pinned:
  * the folded kernel (Triton interpreter, TRITON_INTERPRET=1) equals the old pair -- conv kernel (``write_state=False`` on the pool) then the
    verify kernel on its output -- within a TOLERANCE (formhp-p2b-1107, no bit-identity criterion; the summation order is free): ``o``, the d / k / g /
    raw-v caches, the intermediate conv windows, the precise k (bf16 k + raw-k residual), the pool untouched (an integrity check), one
    padded request, window lengths 1 / 2 / 4 / 8, conv widths 3 / 4, with and without bias, fp32 and bf16;
  * the self-test has teeth (a wrong output / cache / window / a write into the pool are reported by name);
  * ``plan``: the verdict decides (True hands the arguments, False declines), the Notaus (FLLIPER_FORMHP_GDN_CONV_FOLD=0), a width / dtype / SiLU /
    shape the kernel was not proven for, CPU outside the interpreter all keep the pair; ``GDNAttnBackend._replayssm_target_verify`` hands the
    plan's dict to the kernel launch;
  * the kernel source: the pool is only read, the q / k windows are written by the one program per k head that writes the k cache, the v windows by
    the program that owns the tile.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pathlib
import subprocess
import sys
import textwrap

import torch

from flliper.srt.layers import gdn_conv_fold as gcf
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=600, suite="base-a-test-cpu")

_PY = gcf.__file__.rsplit("/flliper/", 1)[0]
KERNEL = pathlib.Path(_PY) / "flliper" / "srt" / "layers" / "attention" / "fla" / "gdn_replayssm_spec_decode.py"


def _run(code: str, **env_extra) -> str:
    env = dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES="", PYTHONPATH=_PY, **env_extra)
    p = subprocess.run([sys.executable, "-c", textwrap.dedent(code)], env=env, capture_output=True, text=True, timeout=3000)
    out = [ln for ln in p.stdout.splitlines() if ln.startswith("RES ")]
    assert out, p.stdout[-2000:] + p.stderr[-3000:]
    return out[0][4:]


_SETUP = """
import torch
from types import SimpleNamespace
from flliper.srt.layers import gdn_conv_fold as gcf

def mk(dt, kw, bias, H=2, HV=4, K=32, V=32, L=16, state_dt=torch.float32, rawv=True, seed=5):
    torch.manual_seed(seed)
    dim = 2 * H * K + HV * V
    w = (torch.randn(dim, kw) * 0.5).to(dt)
    b = (torch.randn(dim) * 0.3).to(dt) if bias else None
    layer = SimpleNamespace(num_k_heads=H, head_k_dim=K, num_v_heads=HV, head_v_dim=V, conv_weights=w, bias=b, activation="silu")
    cache = SimpleNamespace(temporal=torch.empty(1, HV, V, K, dtype=state_dt), replayssm_d=torch.empty(1, HV, L, V, dtype=dt),
                            replayssm_k=torch.empty(1, H, L, K, dtype=dt), replayssm_rawv=torch.empty(1, HV, L, V, dtype=dt) if rawv else None,
                            replayssm_rawk=torch.empty(1, H, L, K, dtype=dt) if rawv else None)
    return layer, cache, torch.empty(1, dim, dtype=dt)
"""


def test_folded_kernel_equals_the_conv_node_plus_the_verify_node_under_the_triton_interpreter():
    res = _run(_SETUP + textwrap.dedent("""
        r = []
        for dt, kw, bias, state_dt, shapes in ((torch.float32, 4, True, torch.float32, ((1, 1), (1, 4), (2, 4))),
                                               (torch.float32, 3, False, torch.float32, ((1, 2), (2, 2))),
                                               (torch.bfloat16, 4, True, torch.float32, ((1, 3), (2, 4))),
                                               (torch.bfloat16, 4, False, torch.bfloat16, ((1, 4),))):
            layer, cache, x = mk(dt, kw, bias, state_dt=state_dt)
            r.append(gcf.selftest(layer, cache, x, kw, 8, shapes=shapes))
        print("RES", all(ok for ok, _ in r), [w for _, w in r])
    """))
    assert res.startswith("True"), res


def test_selftest_has_teeth():
    res = _run(_SETUP + textwrap.dedent("""
        from flliper.srt.layers.attention.fla import gdn_replayssm_spec_decode as sd
        orig = sd.gdn_replayssm_spec_decode
        layer, cache, x = mk(torch.float32, 4, True)
        out = {}
        def make(mode):
            def wrapped(*a, **k):
                r = orig(*a, **k)
                c = k.get("conv")
                if c is not None:
                    if mode == "o":
                        k["out"].view(-1)[0] += 1.0
                    elif mode == "cache":
                        k["d_cache"].view(-1)[3] += 1.0
                    elif mode == "win":
                        c["inter"].view(-1)[5] += 1.0
                    elif mode == "pool":
                        c["pool"].view(-1)[1] += 1.0
                return r
            return wrapped
        for mode in ("o", "cache", "win", "pool"):
            sd.gdn_replayssm_spec_decode = make(mode)
            out[mode] = gcf.selftest(layer, cache, x, 4, 8, shapes=((1, 2),))[1]
        sd.gdn_replayssm_spec_decode = orig
        print("RES", out)
    """))
    for needle in ("verify outputs differ", "the d cache differs", "the intermediate conv windows differ", "the pool changed"):
        assert needle in res, (needle, res)


def _plan_fixture(monkeypatch, ok):
    from types import SimpleNamespace

    gcf.FoldState.ok.clear()
    H, HV, K, V, kw, B, S = 2, 4, 32, 32, 4, 2, 4
    dim = 2 * H * K + HV * V
    layer = SimpleNamespace(num_k_heads=H, head_k_dim=K, num_v_heads=HV, head_v_dim=V, conv_weights=torch.zeros(dim, kw), bias=None, activation="silu")
    cache = SimpleNamespace(temporal=torch.empty(1, HV, V, K), replayssm_d=torch.empty(1, HV, 16, V), replayssm_k=torch.empty(1, H, 16, K),
                            replayssm_rawv=None, replayssm_rawk=None)
    x = torch.zeros(B * S, dim)
    pool = torch.zeros(4, dim, kw - 1)
    inter = torch.zeros(4, S, dim, kw - 1)
    rows = torch.arange(4, dtype=torch.int32)
    monkeypatch.setattr(gcf, "_interpreting", lambda: True)
    calls = []

    def fake_selftest(*a, **k):
        calls.append(1)
        return ok, "fake"

    monkeypatch.setattr(gcf, "selftest", fake_selftest)
    return layer, cache, x, pool, inter, rows, B, S, calls


def test_plan_follows_the_verdict_and_asks_once(monkeypatch):
    layer, cache, x, pool, inter, rows, B, S, calls = _plan_fixture(monkeypatch, True)
    got = gcf.plan(layer, x, pool, inter, rows, cache, B, S)
    assert got is not None and got["x"] is x and got["pool"] is pool and got["inter"] is inter and got["silu"] is True
    assert got["rows"].shape[0] == B and got["weight"] is layer.conv_weights
    assert gcf.plan(layer, x, pool, inter, rows, cache, B, S) is not None and len(calls) == 1  # the verdict is kept per geometry
    layer, cache, x, pool, inter, rows, B, S, calls = _plan_fixture(monkeypatch, False)
    assert gcf.plan(layer, x, pool, inter, rows, cache, B, S) is None
    assert gcf.plan(layer, x, pool, inter, rows, cache, B, S) is None and len(calls) == 1  # a failed verdict keeps the pair for the boot


def test_plan_declines_what_the_kernel_was_not_proven_for(monkeypatch):
    layer, cache, x, pool, inter, rows, B, S, calls = _plan_fixture(monkeypatch, True)
    monkeypatch.setenv("FLLIPER_FORMHP_GDN_CONV_FOLD", "0")
    assert gcf.plan(layer, x, pool, inter, rows, cache, B, S) is None and calls == []  # the Notaus
    monkeypatch.delenv("FLLIPER_FORMHP_GDN_CONV_FOLD")
    assert gcf.plan(layer, x, pool, inter, rows, cache, B, S) is not None
    gcf.FoldState.ok.clear()
    assert gcf.plan(layer, x.to(torch.bfloat16), pool, inter, rows, cache, B, S) is None  # mixed dtypes
    assert gcf.plan(layer, x, pool, inter, rows, cache, B, S + 1) is None  # rows != batch x draft
    layer.activation = "gelu"
    assert gcf.plan(layer, x, pool, inter, rows, cache, B, S) is None
    layer.activation = "silu"
    layer.conv_weights = torch.zeros(x.shape[1], 5)
    assert gcf.plan(layer, x, pool, inter, rows, cache, B, S) is None  # width 5
    layer.conv_weights = torch.zeros(x.shape[1], 4)
    assert gcf.plan(layer, x[:, ::2], pool, inter, rows, cache, B, S) is None  # no unit column stride
    layer.num_k_heads = 3
    assert gcf.plan(layer, x, pool, inter, rows, cache, B, S) is None  # dim is not q + k + v


def test_plan_declines_on_cpu_outside_the_interpreter(monkeypatch):
    layer, cache, x, pool, inter, rows, B, S, calls = _plan_fixture(monkeypatch, True)
    monkeypatch.setattr(gcf, "_interpreting", lambda: False)
    assert gcf.plan(layer, x, pool, inter, rows, cache, B, S) is None and calls == []


def test_backend_hands_the_plans_dict_to_the_verify_launch(monkeypatch):
    from types import SimpleNamespace

    from flliper.srt.layers.attention.fla import gdn_replayssm_spec_decode as sd
    from flliper.srt.layers.attention.linear import gdn_backend as gb

    seen = {}
    monkeypatch.setattr(sd, "gdn_replayssm_spec_decode", lambda **kw: seen.update(kw) or kw["out"])
    be = object.__new__(gb.GDNAttnBackend)
    pool = SimpleNamespace(replayssm_spec_write_pos=torch.zeros(2, dtype=torch.int32), replayssm_cache_base=torch.zeros(2, dtype=torch.int32),
                           replayssm_is_flush=torch.zeros(2, dtype=torch.int8))
    be.req_to_token_pool = SimpleNamespace(mamba_pool=pool)
    H, HV, K, V, T = 2, 4, 32, 32, 8
    layer = SimpleNamespace(num_k_heads=H, head_k_dim=K, num_v_heads=HV, head_v_dim=V, A_log=None, dt_bias=None, layer_id=0)
    lc = SimpleNamespace(replayssm_d=torch.zeros(2, HV, 16, V), replayssm_k=None, replayssm_g=None, replayssm_rawv=None, replayssm_rawk=None,
                         temporal=None)
    qkv = torch.zeros(T, 2 * H * K + HV * V)
    q, k, v = (qkv[:, :H * K].view(1, T, H, K), qkv[:, H * K:2 * H * K].view(1, T, H, K), qkv[:, 2 * H * K:].view(1, T, HV, V))
    sentinel = {"fold": True}
    for fold in (sentinel, None):
        seen.clear()
        be._replayssm_target_verify(layer=layer, query=q, key=k, value=v, a=torch.zeros(T, HV), b=torch.zeros(T, HV), layer_cache=lc,
                                    cache_indices=torch.zeros(2, dtype=torch.int32), replay_indices=torch.zeros(2, dtype=torch.int32),
                                    query_start_loc=torch.tensor([0, 4, 8], dtype=torch.int32), draft_token_num=4, conv_fold=fold)
        assert seen["conv"] is fold and seen["launch_mode"] == "verify"
        assert seen["q"].shape == (T, H, K) and seen["q"].stride(0) == qkv.stride(0)  # the pre-conv views, no copy


def test_switch_default_on_and_registered():
    from flliper.srt.environ import envs

    assert envs.FLLIPER_FORMHP_GDN_CONV_FOLD.get() is True
    assert gcf.on() is True


def test_kernel_reads_the_pool_only_and_each_channel_window_has_one_writer():
    s = KERNEL.read_text()
    assert "tl.store(cv_pool" not in s and "cv_pool +" not in s  # the pool pointer is only handed to the loads of _fold_in
    # q / k windows: inside the k-head writer's block; v windows: once per program next to the v tile
    wk = s.index("        if write_k:\n            if FUSE_CONV:")
    assert "_fold_win_store(cv_x, cv_pool, cv_inter, bos, state_idx, cv_row, o_s[:, None], i_h * K + o_kt[None, :]" in s[wk:wk + 1500]
    assert "_fold_win_store(cv_x, cv_pool, cv_inter, bos, state_idx, cv_row_v, o_s[None, :], v_ch" in s
    assert s.count("_fold_win_store(") == 4  # the definition + q + k + v
    # the op sequence of the conv kernel: bias first, taps in order, SiLU, then the cast to the activation dtype and back
    body = s[s.index("def _fold_conv_tile"):s.index("def _fold_win_store")]
    assert body.index("acc = tl.load(cbias") < body.index("acc += xin * wj") < body.index("acc = acc / (1 + tl.exp(-acc))")
    assert "tok - (KW - 1) + j" in body
    assert s.count(".to(q.dtype.element_ty).to(tl.float32)") == 2 and s.count(".to(k.dtype.element_ty).to(tl.float32)") == 2
    assert ".to(v.dtype.element_ty).to(tl.float32)" in s


def test_rawk_diagnosis_tells_the_row_norm_from_the_conv_value():
    # formhp-gdnfolddiag-1101: every boot failed on "the raw k cache differs"; the line now names WHICH arithmetic differs
    import torch

    from flliper.srt.layers.gdn_conv_fold import rawk_diagnosis

    torch.manual_seed(0)
    k = torch.randn(2, 4, 8, 16).to(torch.bfloat16)
    rk = (torch.randn(2, 4, 8, 16) * 1e-3).to(torch.bfloat16)
    p = k.float() + rk.float()

    def split(t):
        kb = t.to(torch.bfloat16)
        return kb, (t - kb.float()).to(torch.bfloat16)

    row = p.clone()
    row[0, 1, 3] *= 1 + 2 ** -22                     # one row scaled: a different k_rnorm
    assert "L2 norm" in rawk_diagnosis(*split(row), k, rk)
    one = p.clone()
    one[0, 1, 3, 5] *= 1 + 2 ** -12                  # one element: a different conv value
    assert "conv value" in rawk_diagnosis(*split(one), k, rk)


# ---- formhp-p2b-1107: the raw-k residual's contract (reduction order free, the precise k within 2 residual quanta) -------------------------------
def _split(t):
    import torch

    kb = t.to(torch.bfloat16)
    return kb, (t - kb.float()).to(torch.bfloat16)


def test_rawk_residual_rounding_flip_passes_the_contract_a_real_deviation_does_not():
    import torch

    from flliper.srt.layers.gdn_conv_fold import RAWK_REL, rawk_within_contract

    torch.manual_seed(1)
    p = torch.randn(2, 4, 8, 128)
    k, rk = _split(p)
    # the L2 norm one fp32 ulp off: every element scales by (1 + 2^-23); the residual's bf16 rounding flips in a few elements
    q = p * (1 + 2.0 ** -23)
    kq, rkq = _split(q)
    ok, worst = rawk_within_contract(kq, rkq, k, rk)
    assert ok and worst < RAWK_REL
    # a wrong conv value in one element (2^-10 relative) is far outside the contract
    bad = p.clone()
    j = int(bad[0, 1, 3].abs().argmax())
    bad[0, 1, 3, j] *= 1 + 2.0 ** -10
    kb, rkb = _split(bad)
    ok, worst = rawk_within_contract(kb, rkb, k, rk)
    assert not ok and worst > RAWK_REL
    assert not hasattr(gcf, "rawk_rel_tol") and rawk_within_contract.__defaults__ == (None,)   # no bit-identity option, no env switch: RAWK_REL is fixed


def test_selftest_accepts_a_residual_rounding_flip_and_refuses_a_k_difference():
    res = _run(_SETUP + textwrap.dedent("""
        from flliper.srt.layers.attention.fla import gdn_replayssm_spec_decode as sd
        orig = sd.gdn_replayssm_spec_decode
        layer, cache, x = mk(torch.float32, 4, True)
        out = {}
        def make(mode):
            def wrapped(*a, **k):
                r = orig(*a, **k)
                c = k.get("conv")
                if c is not None and k.get("rawk_cache") is not None:
                    rk = k["rawk_cache"]
                    if mode == "flip":      # one residual rounding flip: the last mantissa bit of one residual element
                        v = rk.view(-1)
                        v[3] = torch.nextafter(v[3], torch.tensor(1e9, dtype=v.dtype))
                    elif mode == "wrong":   # a real error in the precise k: 2^-6 of the value
                        rk.view(-1)[3] += 0.05
                return r
            return wrapped
        for mode in ("flip", "wrong"):
            sd.gdn_replayssm_spec_decode = make(mode)
            out[mode] = gcf.selftest(layer, cache, x, 4, 8, shapes=((1, 2),))
        sd.gdn_replayssm_spec_decode = orig
        print("RES", out)
    """))
    assert "'flip': (True" in res and "'wrong': (False" in res, res
    assert "within the tolerance" in res and "beyond the contract" in res, res


def test_plan_books_the_folded_layer_effect(monkeypatch):
    from flliper.srt import feature_effect as fe

    fe._FEATURES.pop(gcf.FE_NAME, None)
    gcf._fe_folded()
    gcf._fe_folded()
    f = fe._FEATURES[gcf.FE_NAME]
    assert f.hyp.metric == "folded_layers" and f.hyp.target == 36.0 and f.counters["folded_layers"] == 2.0


def test_within_tol_is_a_dtype_scaled_relative_bound_not_bits():
    import torch

    from flliper.srt.layers.gdn_conv_fold import within_tol

    ref = torch.randn(4, 32).to(torch.bfloat16)
    assert within_tol((ref.float() * (1 + 2.0 ** -9)).to(torch.bfloat16), ref)[0]         # an order-sized deviation passes
    assert not within_tol((ref.float() * 1.1).to(torch.bfloat16), ref)[0]                  # 10 % off does not
    assert not within_tol(ref[:, :16], ref)[0]                                             # a shape mismatch does not
    nan = ref.float().clone()
    nan[0, 0] = float("nan")
    assert not within_tol(nan.to(torch.bfloat16), ref)[0]
    f32 = torch.randn(64)
    assert within_tol(f32 * (1 + 2.0 ** -20), f32)[0] and not within_tol(f32 * (1 + 2.0 ** -8), f32)[0]
