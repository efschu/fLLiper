"""formhp-hcclock-1028 (FORMHP-HCCLOCK): phase-end stamps A..E inside the fused HC read kernel, on sampled replays only.

formb154 fresh bs6: hc_attn 38 us / hc_mlp 55 us a layer, each ONE launch of ``_hc_read_kernel`` (FORMHP-HC-READ self-test + router
fold PASSED, grid x4), against ~4 / ~7 us of bytes; the kernel's dependency chain A -> B -> C (-> D -> E) could not be split.

Pinned here (CPU, the kernel under TRITON_INTERPRET=1 in a subprocess; there the stamp is a per-slot sequence instead of
%globaltimer, so only presence and order are checked):
(1) armed flag: the attention read writes start < A < B < C < end, the FFN read (router) start < A < B < C < D < end;
(2) flag off: nothing is written; switch off (FLLIPER_FORMHP_HC_CLOCK=0): no slot, the kernel compiles without stamps;
(3) the outputs are within the tolerance with and without stamps;
(4) host side: every EVERY-th replay is armed, the flag is disarmed after the launch, a landed sample is read on a later
    before_replay, and every LINE samples one FORMHP-HCCLOCK line per layer and read (layer number + attn / ffn from the prefix).
"""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=120, suite="base-a-test-cpu")

import ast
import os
import subprocess
import sys
import textwrap

_PY = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "python"))

_MK = textwrap.dedent(
    """
    import os, torch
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
    def read(W, x, router, slot):
        kw = dict(router_w=W["wr"], gate_w=W["wg"], top_k=10, renormalize=True) if router else {}
        return hr.hc_read(x, None, W["nw"], W["wd"], W["sd"], W["wu"], W["su"], W["wi"], W["hc"], W["h"], 1e-6, native=False,
                          clock_slot=slot, **kw)
    """
)


def _run(code: str, **env_extra) -> list:
    env = dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES="", PYTHONPATH=_PY, **env_extra)
    p = subprocess.run([sys.executable, "-c", _MK + textwrap.dedent(code)], env=env, capture_output=True, text=True, timeout=1500)
    out = [l for l in p.stdout.splitlines() if l.startswith("RES ")]
    assert out, p.stdout[-2000:] + p.stderr[-3000:]
    return ast.literal_eval(out[0][4:])


def test_armed_reads_stamp_every_phase_in_order_and_change_nothing():
    r = _run("""
        W = mk()
        g = torch.Generator().manual_seed(5)
        x = torch.randn(6, W["hc"] * W["h"], generator=g).to(DT)
        sa = hr.clock_slot("model.layers.3.attn_hyper_connection", "cpu")
        sf = hr.clock_slot("model.layers.3.mlp_hyper_connection", "cpu")
        hr.HcClock.flag.fill_(1)
        oa, of = read(W, x, False, sa), read(W, x, True, sf)
        st = hr.HcClock.stamps.tolist()
        hr.HcClock.flag.fill_(0)
        hr.HcClock.stamps.zero_()
        oa2, of2 = read(W, x, False, sa), read(W, x, True, sf)
        quiet = int(hr.HcClock.stamps.count_nonzero())
        pa, pf = read(W, x, False, None), read(W, x, True, None)
        same = (all(hr.tol_pair(a, b)[0] for a, b in [(oa.mixed, pa.mixed), (of.mixed, pf.mixed), (oa.inj, pa.inj), (oa2.mixed, pa.mixed)])
                and hr.tol_topk(pf.ids, pf.weights, of.ids, of.weights)[0])   # ids + weights as one fact (review F4)
        A, F = st[sa][:6], st[sf][:6]
        print("RES", [A[4] == 0, all(v > 0 for v in A[:4] + A[5:6]), A[0] < A[1] < A[2] < A[3] < A[5],
                      all(v > 0 for v in F[:6]), F[0] < F[1] < F[2] < F[3] < F[4] < F[5], quiet, same])
    """)
    assert r == [True, True, True, True, True, 0, True], r


def test_switch_off_gives_no_slot():
    r = _run("""
        print("RES", [hr.clock_slot("model.layers.3.attn_hyper_connection", "cpu"), hr.HcClock.stamps is None])
    """, FLLIPER_FORMHP_HC_CLOCK="0")
    assert r == [None, True], r


def test_host_samples_every_nth_replay_and_writes_one_line_per_layer_and_read():
    r = _run("""
        W = mk()
        x = torch.randn(6, W["hc"] * W["h"], generator=torch.Generator().manual_seed(2)).to(DT)
        keys = [("model.layers.%d.attn_hyper_connection" % l, False) for l in (0, 1)] + [("model.layers.%d.mlp_hyper_connection" % l, True) for l in (0, 1)]
        slots = [(hr.clock_slot(k, "cpu"), rt) for k, rt in keys]
        armed, lines = [], []
        for rnd in range(0, 9):
            hr.clock_before_replay(rnd)
            armed.append(int(hr.HcClock.flag.item()))
            lines += list(hr.HcClock.lines) if hr.HcClock.n_samples and rnd and hr.HcClock.lines else []
            for s, rt in slots:
                read(W, x, rt, s)
            hr.clock_after_replay()
            if int(hr.HcClock.flag.item()) != 0:
                armed.append(-1)
        hr.clock_before_replay(9)
        out = hr.HcClock.lines
        print("RES", [armed, len(out), sorted((l.split()[1], l.split()[2]) for l in out), all("A_us=" in l and "E_us=" in l for l in out),
                      [("D_us=-" in l) for l in sorted(out)]])
    """, FLLIPER_FORMHP_HC_CLOCK_EVERY="4", FLLIPER_FORMHP_HC_CLOCK_LINE="3")
    armed, n, names, fields, d_missing = r
    assert armed == [1, 0, 0, 0, 1, 0, 0, 0, 1], armed
    assert n == 4 and names == [("layer=0", "read=attn"), ("layer=0", "read=ffn"), ("layer=1", "read=attn"), ("layer=1", "read=ffn")], r
    assert fields and d_missing == [True, False, True, False], r
