"""formhp-hcdfast-1028: phases D + E of the fused HC read (FFN read) -- the shared gate's dot split over its K tiles with an ordered fold, the
top-k with one packed-key max per pick -- within the tolerance.

FORMHP-HCCLOCK on formb159 (bs6 = 48 rows, FFN read): D (router logits + shared gate) 12.8 us, E (softmax + top-k) 6.6 us; ~0.97 ms a round.
Cause in the kernel: D runs 32 router blocks x 5 K splits (2 tiles each) but the shared gate's dot was ONE item of h / 256 = 10 serial tiles;
E picked each of the 10 experts with two block reductions (max of p, then min of the ids at that max). Now the gate is one item per K tile
(the same tl.sum over the same tile, parts added in tile order from 0 by the last arriver) and each pick is one max over int64 keys
(bits of p << 32 | 0xFFFFFFFF - id: p >= 0 orders like its bits, equal p by the lowest id).

Pinned (CPU, kernel under TRITON_INTERPRET=1): (1) dfast vs base within the tolerance at rows 1 / 6 / 48 for the FFN read (router + gate), with ties
forced in the router logits, the attention read untouched, also together with CSPLIT + BGROUP; counters back at 0; (2) the self-test passes on
a stub with a router and fails on a differing variant; (3) ``resolve_dfast``.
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
    def read(W, x, pend, router, **v):
        kw = dict(router_w=W["wr"], gate_w=W["wg"], top_k=10, renormalize=True) if router else {}
        return hr.hc_read(x, pend, W["nw"], W["wd"], W["sd"], W["wu"], W["su"], W["wi"], W["hc"], W["h"], 1e-6, native=False, **v, **kw)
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


def test_dfast_is_within_tolerance():
    r = _run("""
        W = mk()
        g = torch.Generator().manual_seed(5)
        res = []
        Wt = dict(W)
        Wt["wr"] = W["wr"].clone(); Wt["wr"][1] = Wt["wr"][0]; Wt["wr"][7] = Wt["wr"][3]   # equal logits: the lowest id must win
        for WW in (W, Wt):
            for T in (1, 6, 48):
                x = torch.randn(T, W["hc"] * W["h"], generator=g).to(DT)
                pend = hr.HcPending(torch.randn(T, W["h"], generator=g).to(DT), torch.randn(T, W["hc"], generator=g))
                for p, router in ((None, True), (pend, True), (None, False)):
                    base = read(WW, x, p, router, dfast=False, bgroup=False, csplit=False)
                    res.append(same(base, read(WW, x, p, router, dfast=True, bgroup=False, csplit=False)))
                    res.append(same(base, read(WW, x, p, router, dfast=True, bgroup=True, csplit=True)))
                res.append(all(int(w["arr"].count_nonzero()) == 0 and int(w["arrc"].count_nonzero()) == 0 for w in hr.HcReadState.work.values()))
        print("RES", res)
    """)
    assert r and all(r), r


def test_selftest_passes_and_fails_on_a_differing_variant():
    r = _run("""
        W = mk()
        lin = lambda w, sc: types.SimpleNamespace(weight=w.t(), weight_scale=sc.reshape(-1, 1))
        gr = types.SimpleNamespace(hc_count=W["hc"], hidden_size=W["h"], input_mix_weight_down=lin(W["wd"], W["sd"]),
                                   input_mix_weight_up=lin(W["wu"], W["su"]), hc_norm=types.SimpleNamespace(variance_epsilon=1e-6),
                                   block_inject_weight=types.SimpleNamespace(weight=W["wi"]))
        hr._norm_weight = lambda g: W["nw"]
        moe = types.SimpleNamespace()
        hr.router_params = lambda m: dict(router_w=W["wr"], gate_w=W["wg"], top_k=10, renormalize=True)
        ok, why = hr.dfast_selftest(gr, moe, rows=(1, 8))
        real = hr.hc_read
        def bad(*a, dfast=None, **k):
            o = real(*a, dfast=dfast, **k)
            return o._replace(ids=o.ids + 1) if (dfast and o.ids is not None) else o
        hr.hc_read = bad
        ok2, why2 = hr.dfast_selftest(gr, moe, rows=(1,))
        print("RES", [ok, ok2, "id sets differ" in why2])
    """)
    assert r == [True, False, True], r


def test_resolve_dfast():
    r = _run("""
        st = hr.HcReadState
        out = [hr.resolve_dfast(True), hr.resolve_dfast(False)]
        st.dfast_ok = None; out.append(hr.resolve_dfast())
        st.dfast_ok = True; out.append(hr.resolve_dfast())
        st.dfast_ok = False; out.append(hr.resolve_dfast())
        st.dfast_ok = True; os.environ["FLLIPER_FORMHP_HC_READ_DFAST"] = "0"; out.append(hr.resolve_dfast())
        print("RES", out)
    """)
    assert r == [True, False, False, True, False, False], r
