"""formhp-hcbgroup-1028: phase B (down projection) of the fused HC read with 4 down blocks of the same split per item -- within the tolerance.

FORMHP-HCCLOCK on formb159 (bs6 = 48 rows): B 10.6 / 11.0 us per read (attn / ffn), ~1.04 ms a round. At 48 rows the down projection runs
split 16, K tile 128, 640 K per split: (20 down blocks + the inject block) x 16 = 336 items, each reading its split's XN K-slice ([48 x 640]
bf16) in 5 tiles for ONE 16-output block -- the XN slice is read 21x per split, ~20 MB of L2 reads for 3.3 MB of weight. Grouped, one item
reads each XN tile once for 4 blocks (one dot of N = 64 instead of four of N = 16): 96 items, a quarter of the XN reads. Same split, same K
tiles in the same order, the same per-row scale, the same fold over the splits in split order -- the boot self-test checks bit equality.

Pinned (CPU, the kernel under TRITON_INTERPRET=1): (1) grouped vs one block per item within the tolerance at rows 1 / 6 / 48, attention read with
and without a pending combine, FFN read with the router, the arrival counters back at 0, also together with the phase C split; (2) the
self-test passes on a stub and fails on a differing variant; (3) ``resolve_bgroup``.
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


def test_grouped_phase_b_is_within_tolerance():
    r = _run("""
        W = mk()
        g = torch.Generator().manual_seed(4)
        res = []
        for T in (1, 6, 48):
            x = torch.randn(T, W["hc"] * W["h"], generator=g).to(DT)
            pend = hr.HcPending(torch.randn(T, W["h"], generator=g).to(DT), torch.randn(T, W["hc"], generator=g))
            for p, router in ((None, False), (pend, False), (None, True)):
                base = read(W, x, p, router, bgroup=False, csplit=False)
                res.append(same(base, read(W, x, p, router, bgroup=True, csplit=False)))
                res.append(same(base, read(W, x, p, router, bgroup=True, csplit=True)))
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
        ok, why = hr.bgroup_selftest(gr, None, rows=(1, 8))
        real = hr.hc_read
        def bad(*a, bgroup=None, **k):
            o = real(*a, bgroup=bgroup, **k)
            return o._replace(inj=o.inj * 2) if bgroup else o
        hr.hc_read = bad
        ok2, why2 = hr.bgroup_selftest(gr, None, rows=(1,))
        print("RES", [ok, ok2, "inj: off by" in why2])
    """)
    assert r == [True, False, True], r


def test_resolve_bgroup():
    r = _run("""
        st = hr.HcReadState
        out = [hr.resolve_bgroup(True), hr.resolve_bgroup(False)]
        st.bgroup_ok = None; out.append(hr.resolve_bgroup())
        st.bgroup_ok = True; out.append(hr.resolve_bgroup())
        st.bgroup_ok = False; out.append(hr.resolve_bgroup())
        st.bgroup_ok = True; os.environ["FLLIPER_FORMHP_HC_READ_BGROUP"] = "0"; out.append(hr.resolve_bgroup())
        print("RES", out)
    """)
    assert r == [True, False, False, True, False, False], r
