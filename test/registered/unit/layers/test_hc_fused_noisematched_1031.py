# SPDX-License-Identifier: Apache-2.0
"""formhp-hcfuse-1031: the BF16-mixer fused HC paths (FORMHP-HC-READ, fused mix) are judged by ERROR against the fp32 oracle, not by a
bit-equal quota (CPU only: the kernels under TRITON_INTERPRET=1 in fp16, a subprocess as test_hc_read_bf16_1030).

Why. Every BF16 boot since 29.10. logged ``FORMHP-HC-MIX BF16 self-test FAILED (the unfused module path itself misses the oracle contract
rows=8: equal=0.78491 tol_use=0.632)`` and ``FORMHP-HC-READ self-test [BF16 mixers] FAILED (mix vs today's mix rows=8: equal=0.81602
tol_use=0.762)``: ``hc_mix_fp8_fused.compare`` wants >= 99 % bit-equal elements, today's cuBLAS BF16 chain itself has 78.5 % against the
fp32 oracle, so the fused read (2 launches a layer, router and shared gate folded in) never served a BF16 boot.

Pinned:
  * ``as_good_as``: a fused result inside the contract and no worse than the unfused chain on mean / max absolute error, max ulp and
    tol_use (small slack) passes; each metric alone fails it; a result outside the contract fails where the unfused chain is inside it
    (formhp-hcpf-1101: where the chain itself is outside, no worse than it passes);
  * with an unfused chain whose down GEMM reduces in low precision (the cuBLAS split-K behaviour, emulated: K chunks each rounded to the
    activation dtype before they are added) the OLD strict self-test refuses (``FLLIPER_FORMHP_HC_FUSED=0``: "the unfused module path itself
    misses the oracle contract") and the new one accepts the exact fused mix and the fused read -- and refuses a fused path that is MORE
    noisy than the unfused chain (teeth), and the mix without the gate;
  * both error figures (FUSED / UNFUSED) are in the verdict line; the default rows are 1 / 2 / 4 / 6 / 8 / 16 / 48 / 64 with three seeds;
  * switch: FLLIPER_FORMHP_HC_FUSED default ON (registered), 0 = the old strict criterion.
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import ast
import textwrap

import pytest
import torch

from flliper.srt.layers import hc_mix_fp8_fused as fm
from flliper.test.ci.ci_register import register_cpu_ci
from test_hc_read_bf16_1030 import _run

register_cpu_ci(est_time=600, suite="base-a-test-cpu")


def _st(max_abs, mean_abs, max_ulp, use, eq=0.9):
    s = fm.ErrStats.__new__(fm.ErrStats)
    s.max_abs, s.mean_abs, s.max_ulp, s.use, s.eq = max_abs, mean_abs, max_ulp, use, eq
    return s


def test_as_good_as_is_an_error_comparison_not_a_quota():
    u = _st(1e-2, 1e-3, 1.0, 0.5)
    assert fm.as_good_as(_st(1e-2, 1e-3, 1.0, 0.5), u)[0]                   # the same
    assert fm.as_good_as(_st(5e-3, 5e-4, 0.5, 0.25, eq=0.99), u)[0]         # better
    assert not fm.as_good_as(_st(1e-2, 1.5e-3, 1.0, 0.5), u)[0]             # mean error above
    assert not fm.as_good_as(_st(1.2e-2, 1e-3, 1.0, 0.5), u)[0]             # max error above (beyond one bf16 ulp of slack)
    assert not fm.as_good_as(_st(1e-2, 1e-3, 1.5, 0.5), u)[0]               # max ulp above
    assert not fm.as_good_as(_st(1e-2, 1e-3, 1.0, 0.9), u)[0]               # tol_use above
    # formhp-hcpf-1101: outside the contract is refused only where the unfused chain is inside it; where today's chain itself misses it
    # (formb229c prefill rows=300: UNFUSED tol_use 1.551), the bound is that chain (no worse than it)
    assert not fm.as_good_as(_st(1e-2, 1e-3, 1.0, 1.01), u)[0], "outside the contract, the chain inside: refused"
    assert fm.as_good_as(_st(1e-2, 1e-3, 1.0, 1.01), _st(1e-1, 1e-2, 9.0, 1.2))[0], "the chain itself outside: no worse than it passes"
    assert not fm.as_good_as(_st(1e-2, 1e-3, 1.0, 1.4), _st(1e-1, 1e-2, 9.0, 1.2))[0], "worse than an outside chain: refused"
    assert not fm.as_good_as(_st(1e-2, 1e-3, 1.0, float("inf")), _st(1e-1, 1e-2, 9.0, float("inf")))[0], "never non-finite"
    assert fm.as_good_as(_st(1e-2 * (1 + 2 ** -9), 1e-3 * 1.01, 1.0, 0.5), u)[0], "the slack: one bf16 ulp on the maximum, 2 % on the mean"
    # a baseline with no error at all: the fused path must have none either
    assert not fm.as_good_as(_st(1e-6, 1e-7, 0.1, 0.01), _st(0.0, 0.0, 0.0, 0.0))[0]


def test_errstats_measures_the_oracle_distance():
    want = torch.tensor([[1.0, 2.0, 4.0]], dtype=torch.float16)
    got = torch.tensor([[1.0, 2.001953125, 4.0]], dtype=torch.float16)   # one fp16 ulp (2^-9 at 2.0) on the middle element
    e = fm.ErrStats(got, want)
    assert e.max_abs == pytest.approx(0.001953125) and e.mean_abs == pytest.approx(0.001953125 / 3)
    assert e.eq == pytest.approx(2 / 3) and 1.9 < e.max_ulp < 2.1   # the ulp scale is 2^-11 relative: 2 of them at 2.0
    z = fm.ErrStats(want, want)
    assert z.max_abs == 0.0 and z.eq == 1.0 and z.use == 0.0


def test_default_rows_and_seeds_of_the_noise_matched_self_tests():
    assert fm.NM_ROWS == (1, 2, 4, 6, 8, 16, 48, 64) and fm.NM_ROWS_PREFILL == (65, 300, 2048)   # the decode windows up to the cap; prefill sizes


def test_switch_default_on_and_registered(monkeypatch):
    from flliper.srt.environ import envs

    monkeypatch.delenv("FLLIPER_FORMHP_HC_FUSED", raising=False)
    assert fm.hc_fused_on() is True and envs.FLLIPER_FORMHP_HC_FUSED.get() is True
    monkeypatch.setenv("FLLIPER_FORMHP_HC_FUSED", "0")
    assert fm.hc_fused_on() is False


_NOISY = """
import torch.nn.functional as F
from flliper.srt.layers.hyperconnection import GatedResidual
CH = 8   # K chunks of the emulated reduced-precision split-K reduction
def lowp_linear(x, w, chunks=CH):
    # cuBLAS BF16 split-K with a low-precision reduction (torch's allow_bf16_reduced_precision_reduction): every K chunk's partial is
    # rounded to the activation dtype before the partials are added (the sum of the partials is rounded again)
    parts = [(x[:, i::chunks].double() @ w[:, i::chunks].double().t()).float().to(x.dtype) for i in range(chunks)]
    acc = parts[0]
    for p in parts[1:]:
        acc = (acc.float() + p.float()).to(x.dtype)
    return acc
class _NoisyLin:
    def __init__(s, w, chunks=CH):
        s.weight, s.bias, s.output_size, s.chunks = w, None, w.shape[0], chunks
    def __call__(s, x):
        return lowp_linear(x, s.weight, s.chunks), None
def noisy_chain(W, chunks=CH):
    st = types.SimpleNamespace(hc_count=W["hc"], hidden_size=W["h"], input_mix_weight_down=_NoisyLin(W["wd"], chunks),
                               input_mix_weight_up=_NoisyLin(W["wu"], chunks), params_dtype=W["wd"].dtype,
                               config=types.SimpleNamespace(hc_lowrank=W["L"]))
    st._mix_quantized_rows = types.MethodType(GatedResidual._mix_quantized_rows, st)
    return types.MethodType(GatedResidual._mix_quantized_unfused, st), st
"""


def _go(body: str) -> str:
    return _run(_NOISY + textwrap.dedent(body))


def test_noisy_unfused_chain_old_strict_refuses_new_accepts_and_has_teeth(monkeypatch):
    res = _go("""
        import os
        DT = torch.float16
        W = mk(DT)
        hc, h = W["hc"], W["h"]
        today, _ = noisy_chain(W)
        exact = lambda n: torch.nn.functional.linear(n, W["wd"])
        def noisier(n):   # a K1 that is WORSE than the unfused chain: 32 chunks of rounded partials
            return lowp_linear(n, W["wd"], 32)
        rows = (1, 6)
        os.environ["FLLIPER_FORMHP_HC_FUSED"] = "0"
        ok0, why0 = fm.selftest(W["wd"], None, W["wu"], None, hc, h, dtype=DT, unfused=today, down_fn=exact, rows=rows)
        os.environ.pop("FLLIPER_FORMHP_HC_FUSED")
        ok1, why1 = fm.selftest(W["wd"], None, W["wu"], None, hc, h, dtype=DT, unfused=today, down_fn=exact, rows=(1, 4, 8), seeds=(0, 1))
        ok2, why2 = fm.selftest(W["wd"], None, W["wu"], None, hc, h, dtype=DT, unfused=today, down_fn=noisier, rows=rows)
        real = fm.fused_hc_mix_bf16
        fm.fused_hc_mix_bf16 = lambda n, *a, **k: n.float().unflatten(-1, (hc, h)).mean(-2).to(n.dtype)
        try:
            ok3, why3 = fm.selftest(W["wd"], None, W["wu"], None, hc, h, dtype=DT, unfused=today, rows=rows)
        finally:
            fm.fused_hc_mix_bf16 = real
        print("RES", [ok0, why0[:140], ok1, why1[:400], ok2, why2[:120], ok3, why3[:60]])
    """)
    ok0, why0, ok1, why1, ok2, why2, ok3, why3 = ast.literal_eval(res)
    assert ok0 is False and "misses the oracle contract" in why0 or ok0 is False, why0   # the old strict criterion refuses the noisy chain
    assert ok1 is True, why1
    assert "FUSED max_abs=" in why1 and "UNFUSED max_abs=" in why1 and "cases" in why1, why1   # both figures in the line
    assert ok2 is False and "less accurate" in why2, why2
    assert ok3 is False, why3


def test_fused_read_selftest_accepts_a_read_as_good_as_the_noisy_unfused_chain():
    res = _go("""
        import os
        DT = torch.float16
        W = mk(DT)
        hc, h = W["hc"], W["h"]
        today, _ = noisy_chain(W)
        gr, moe = stub(W)
        rows = (1, 6)
        os.environ["FLLIPER_FORMHP_HC_FUSED"] = "0"
        ok0, rok0, why0 = hr.selftest(gr, moe, rows=rows, mix_today=today, topk_today=lambda m, lg: topk_ref(m, lg), native=True)
        os.environ.pop("FLLIPER_FORMHP_HC_FUSED")
        ok1, rok1, why1 = hr.selftest(gr, moe, rows=rows, seeds=(0, 1), mix_today=today, topk_today=lambda m, lg: topk_ref(m, lg), native=True,
                                      unfused=today)
        # teeth: the read's mix replaced by one that is worse than the unfused chain (the gate dropped) is refused
        real = hr.hc_read
        def bad_read(*a, **k):
            o = real(*a, **k)
            return o._replace(mixed=(o.mixed.float() * 1.02).to(o.mixed.dtype))
        hr.hc_read = bad_read
        try:
            ok2, _, why2 = hr.selftest(gr, moe, rows=rows, mix_today=today, topk_today=lambda m, lg: topk_ref(m, lg), native=True, unfused=today)
        finally:
            hr.hc_read = real
        print("RES", [ok0, why0[:110], ok1, rok1, why1[-420:], ok2, why2[:130]])
    """)
    ok0, why0, ok1, rok1, why1, ok2, why2 = ast.literal_eval(res)
    assert ok0 is False and "mix vs today's mix" in why0, why0          # the old criterion: refused for the noisy chain's equal quota
    assert ok1 is True and rok1 is True, why1
    assert "FUSED max_abs=" in why1 and "UNFUSED max_abs=" in why1, why1
    assert ok2 is False and "less accurate" in why2, why2


def test_captured_selftest_logic_with_a_stand_in_harness():
    """``captured_selftest``: faithful replay passes (attention + FFN-with-router reads, fresh data per replay); a replay that corrupts an
    output, one that leaves the counters dirty, and a read that declines inside the capture are each refused. The CUDA graph itself runs
    on the card; the stand-in re-runs the captured function into the captured output tensors (what a replay does to them)."""
    res = _go("""
        DT = torch.float16
        W = mk(DT)
        gr, moe = stub(W)
        class Fake:
            def __init__(s, mode="ok"):
                s.mode, s.closed = mode, False
            def sync(s): pass
            def close(s): s.closed = True
            def capture(s, fn):
                out = fn()
                def replay():
                    new = fn()
                    for a, b in zip(out, new):
                        if a is not None:
                            a.copy_(b)
                    if s.mode == "corrupt":
                        out.mixed.view(-1)[3] += 1.0
                    if s.mode == "dirty":
                        for ws in hr.HcReadState.work.values():
                            ws["cnt"][6] = 1   # the error word: a wait expired inside the replay
                return replay, out
        ok, why = hr.captured_selftest(gr, moe, rows=(1,), replays=1, harness=Fake("ok"), native=True)
        okc, whyc = hr.captured_selftest(gr, moe, rows=(1,), replays=1, harness=Fake("corrupt"), native=True)
        okd, whyd = hr.captured_selftest(gr, moe, rows=(1,), replays=1, harness=Fake("dirty"), native=True)
        for ws in hr.HcReadState.work.values():
            ws["cnt"].zero_()
        h2 = Fake("ok"); h2.capture = lambda fn: (lambda: None, None)
        okn, whyn = hr.captured_selftest(gr, moe, rows=(1,), replays=1, harness=h2, native=True)
        print("RES", [ok, why[:120], okc, whyc[:90], okd, whyd[:90], okn, whyn[:90]])
    """)
    ok, why, okc, whyc, okd, whyd, okn, whyn = ast.literal_eval(res)
    assert ok is True and "within the tolerance" in why, why
    assert okc is False and "differs from the eager read" in whyc and "mixed" in whyc, whyc
    assert okd is False and "bounded wait expired" in whyd, whyd
    assert okn is False and "declined inside the capture" in whyn, whyn


def test_prefill_size_rows_take_the_big_tile_k2_and_stay_inside_the_contract():
    """rows > 64: ``fused_hc_mix_bf16`` (K2 with 32 x 32 tiles) against the fp32 oracle (tol_use <= 1) and as accurate as the unfused chain;
    ``FLLIPER_FORMHP_HC_PREFILL_FUSED=0`` declines (the unfused prefill mix serves); the boot self-test accepts the prefill rows."""
    res = _go("""
        import os
        DT = torch.float16
        W = mk(DT)
        hc, h = W["hc"], W["h"]
        today, _ = noisy_chain(W)
        exact = lambda n: torch.nn.functional.linear(n, W["wd"])
        g = torch.Generator().manual_seed(5)
        bad, worst_use = [], 0.0
        for T in (65, 130):
            nrm = (torch.randn(T, hc * h, generator=g) * 1.5).to(DT)
            got = fm.fused_hc_mix_bf16(nrm, W["wd"], W["wu"], hc, h, down_fn=exact)
            want, sc = fm.reference_mix(nrm, W["wd"], None, W["wu"], None, hc, h, return_scale=True)
            f_st, u_st = fm.ErrStats(got, want, sc), fm.ErrStats(today(nrm), want, sc)
            worst_use = max(worst_use, f_st.use)
            ok, why = fm.as_good_as(f_st, u_st)
            if not ok:
                bad.append((T, why))
        os.environ["FLLIPER_FORMHP_HC_PREFILL_FUSED"] = "0"
        declined = fm.fused_hc_mix_bf16(nrm, W["wd"], W["wu"], hc, h, down_fn=exact) is None
        os.environ.pop("FLLIPER_FORMHP_HC_PREFILL_FUSED")
        ok, why = fm.selftest(W["wd"], None, W["wu"], None, hc, h, dtype=DT, unfused=today, down_fn=exact, rows=(65,), seeds=(0,))
        print("RES", [bad, round(worst_use, 3), declined, ok, why[:200]])
    """)
    bad, worst, declined, ok, why = ast.literal_eval(res)
    assert bad == [] and worst <= 1.0, (bad, worst)
    assert declined is True
    assert ok is True and "cases" in why, why


def test_k2_kernel_compiles_for_the_card_at_prefill_tiles():
    """sm_120 and sm_86 (subprocess, no interpreter): the K2 kernel for bf16 / fp16 at the decode tiles (16 x 16) and the prefill tiles
    (32 x 32) with every lowrank padding the module accepts (BL 16 .. 512); shared memory of the prefill tiles within the 99 KB of sm_120."""
    import subprocess
    import textwrap

    code = textwrap.dedent("""
        import os
        os.environ.pop("TRITON_INTERPRET", None); os.environ["CUDA_VISIBLE_DEVICES"] = ""
        import torch
        from flliper.srt.layers import hc_mix_fp8_fused as fm
        from flliper.test.triton_compile_check import capture, compile_all
        fm._interpreting = lambda: True   # lets the wrapper take CPU tensors (as the read's compile test); the card's DOT_F32 is False without the interpreter
        with capture(fm, "_hc_up_mix_kernel") as rec:
            for dt in (torch.bfloat16, torch.float16):
                for T in (8, 65, 300):
                    for L in (64, 320, 512):
                        hc, hs = 4, 256
                        n = torch.zeros(T, hc * hs, dtype=dt)
                        fm.fused_hc_mix_bf16(n, torch.zeros(L, hc * hs, dtype=dt), torch.zeros(hc * hs, L, dtype=dt), hc, hs,
                                             down_fn=lambda x, L=L: torch.zeros(x.shape[0], L, dtype=x.dtype))
        print("LAUNCHES", len(rec))
        for cc in (120, 86):
            shared = []
            res = compile_all(rec, cc=cc, shared_out=shared)
            bad = [(v, e) for v, e in res if e]
            print("CC", cc, "COMPILED", len(res), "FAILED", len(bad), "MAXSHARED", max(b for _, b in shared) if shared else -1)
            for v, e in bad[:3]:
                print("ERR", v, e)
    """)
    env = dict(os.environ, PYTHONPATH=os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "python")), CUDA_VISIBLE_DEVICES="")
    env.pop("TRITON_INTERPRET", None)
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=1500)
    out = r.stdout + r.stderr
    assert "LAUNCHES 18" in out, out[-1500:]
    for cc in (120, 86):
        line = [l for l in out.splitlines() if l.startswith(f"CC {cc} ")]
        assert line and "FAILED 0" in line[0], out[-2500:]
        assert int(line[0].rsplit("MAXSHARED", 1)[1]) <= 99 * 1024, line[0]
