"""formhp-hccsplit-1028: phase C of the fused HC read as one item per (16-column block, branch), folded in branch order -- within the tolerance.

FORMHP-HCCLOCK on formb159 (3ea0dfc4a, bs6 = 48 rows, 144 samples per read): C (up + gate + mix) 15.5 us in the attention read and 16.1 us in
the FFN read -- the largest phase (A 4.5-4.9, B 10.6-11.0, D 12.8, E 1.0 / 6.6). C had NC = h / 16 = 160 items on 680 persistent CTAs (one
wave, so the phase lasts one item), each looping over the 4 branches serially (weight load, dot, sigmoid, xn load per branch). The split runs
640 items of one branch each; a branch's ``(sg * xn)`` rounded to the activation dtype goes to a scratch, the block's last arriver sums the 4
parts in branch order 0..3 -- the same fp32 additions as the loop, so ``mixed`` and everything downstream (router, top-k) are within the tolerance.

Pinned (CPU, the kernel under TRITON_INTERPRET=1 in a subprocess): (1) split vs loop within the tolerance at rows 1 / 6 / 48, attention read with and
without a pending combine, FFN read with the router; the fold counters back at 0; (2) ``csplit_selftest`` passes on a layer stub and fails on
a read whose split differs; (3) ``resolve_csplit``: explicit wins, else only switch on AND self-test passed.
"""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=200, suite="base-a-test-cpu")

import ast
import os
import subprocess
import sys
import textwrap

_PY = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "python"))

_MK = textwrap.dedent(
    """
    import os, types, torch
    from flliper.srt.layers import hc_read_fused as hr
    DT = torch.bfloat16
    def q(w):
        s = (w.abs().amax(1) / 448.0).float()
        return (w / s[:, None]).to(torch.float8_e4m3fn), s
    def mk(hc=4, h=512, L=64, NE=64, seed=1):
        g = torch.Generator().manual_seed(seed)
        wd, sd = q(torch.randn(L, hc * h, generator=g) * 0.02)
        wu, su = q(torch.randn(hc * h, L, generator=g) * 0.3)
        nw = (torch.randn(hc * h, generator=g) * 0.1).to(DT)
        wi = (torch.randn(hc, hc * h, generator=g) * 0.02).to(DT)
        wr = (torch.randn(NE, h, generator=g) * 0.05).to(DT)
        wg = (torch.randn(1, h, generator=g) * 0.05).to(DT)
        return dict(hc=hc, h=h, wd=wd, sd=sd, wu=wu, su=su, nw=nw, wi=wi, wr=wr, wg=wg)
    def read(W, x, pend, router, cs):
        kw = dict(router_w=W["wr"], gate_w=W["wg"], top_k=10, renormalize=True) if router else {}
        return hr.hc_read(x, pend, W["nw"], W["wd"], W["sd"], W["wu"], W["su"], W["wi"], W["hc"], W["h"], 1e-6, native=False, csplit=cs, **kw)
    def same(a, b):
        return hr.tol_objs(a, b, ("x", "mixed", "inj", "ids", "weights", "gate_sh"))[0]   # ids + weights as one fact (review F4)
    """
)


def _run(code: str, **env_extra):
    env = dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES="", PYTHONPATH=_PY, **env_extra)
    p = subprocess.run([sys.executable, "-c", _MK + textwrap.dedent(code)], env=env, capture_output=True, text=True, timeout=1500)
    out = [l for l in p.stdout.splitlines() if l.startswith("RES ")]
    assert out, p.stdout[-2000:] + p.stderr[-3000:]
    return ast.literal_eval(out[0][4:])


def test_split_phase_c_matches_the_loop_within_tolerance():
    r = _run("""
        W = mk()
        g = torch.Generator().manual_seed(3)
        res = []
        for T in (1, 6, 48):
            x = torch.randn(T, W["hc"] * W["h"], generator=g).to(DT)
            pend = hr.HcPending(torch.randn(T, W["h"], generator=g).to(DT), torch.randn(T, W["hc"], generator=g))
            for p, router in ((None, False), (pend, False), (None, True)):
                a, b = read(W, x, p, router, False), read(W, x, p, router, True)
                res.append(same(a, b))
            ws = [v for v in hr.HcReadState.work.values()]
            res.append(all(int(w["arrc"].count_nonzero()) == 0 for w in ws))
        print("RES", res)
    """)
    assert r and all(r), r


def test_selftest_passes_on_the_stub_and_fails_on_a_differing_split():
    r = _run("""
        W = mk()
        lin = lambda w, sc: types.SimpleNamespace(weight=w.t(), weight_scale=sc.reshape(-1, 1))
        gr = types.SimpleNamespace(hc_count=W["hc"], hidden_size=W["h"], input_mix_weight_down=lin(W["wd"], W["sd"]),
                                   input_mix_weight_up=lin(W["wu"], W["su"]), hc_norm=types.SimpleNamespace(variance_epsilon=1e-6),
                                   block_inject_weight=types.SimpleNamespace(weight=W["wi"]))
        hr._norm_weight = lambda g: W["nw"]
        ok, why = hr.csplit_selftest(gr, None, rows=(1, 8))
        real = hr.hc_read
        def bad(*a, csplit=None, **k):
            o = real(*a, csplit=csplit, **k)
            return o._replace(mixed=o.mixed + 1) if csplit else o
        hr.hc_read = bad
        ok2, why2 = hr.csplit_selftest(gr, None, rows=(1,))
        print("RES", [ok, ok2, "mixed: off by" in why2])
    """)
    assert r == [True, False, True], r


def test_resolve_csplit():
    r = _run("""
        st = hr.HcReadState
        out = [hr.resolve_csplit(True), hr.resolve_csplit(False)]
        st.csplit_ok = None; out.append(hr.resolve_csplit())
        st.csplit_ok = True; out.append(hr.resolve_csplit())
        st.csplit_ok = False; out.append(hr.resolve_csplit())
        st.csplit_ok = True; os.environ["FLLIPER_FORMHP_HC_READ_CSPLIT"] = "0"; out.append(hr.resolve_csplit())
        print("RES", out)
    """)
    assert r == [True, False, False, True, False, False], r
