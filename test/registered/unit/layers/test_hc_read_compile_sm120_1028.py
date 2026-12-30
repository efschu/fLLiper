"""formhp-hcdfastfix-1028: every variant of the fused HC read kernel that ``hc_read`` can launch COMPILES for sm_120 -- without a GPU.

formb164 (TP0): ``FORMHP-HC-READ-DFAST self-test FAILED -> gate loop + max/min top-k (CompilationError: at 270:27: if garr == NGK - 1:
NameError('NGK is not defined'))``. NGK was bound inside the static ``if ROUTER:`` block; the interpreter (TRITON_INTERPRET=1, the only mode
the CPU tests ran in) executes the kernel as Python and found it, the compiler scopes it to the block. The DFAST self-test fell back, so phases
D + E ran the old way for the whole boot.

Pinned: ``hc_read`` is run with the kernel launch recorded (``flliper.test.triton_compile_check``) over the card's variant matrix --
attention / FFN read (router), with / without the pending inject, CSPLIT, BGROUP, DFAST, the clock stamps (on by default on the card),
router K splits 1 and 5 (the card resolves 5; a CPU resolves 1 -- the first version of this test compiled RS = 1 only and passed the broken
kernel), rows 1 / 48 -- and every distinct launch is handed to ``triton.compile`` for cuda sm_120 (frontend through ptxas, triton 3.6.0 as in
the image). Red on 4c36b15a0..6f5da68e5: ``ROUTER=False, DFAST=True`` -> ``CompilationError: at 270:27 ... NameError('NGK is not
defined')``, the card's line verbatim (the attention read with dfast=True, which the first matrix skipped); green after the fix.
"""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=400, suite="base-a-test-cpu")

import ast
import os
import subprocess
import sys
import textwrap

_PY = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "python"))

_CODE = textwrap.dedent(
    """
    import itertools, torch
    from flliper.srt.layers import hc_read_fused as hr
    from flliper.test import triton_compile_check as tcc
    DT = torch.bfloat16
    def q(w):
        s = (w.abs().amax(1) / 448.0).float()
        return (w / s[:, None]).to(torch.float8_e4m3fn), s
    hc, h, L, NE = 4, 2560, 64, 256          # the NF geometry: 4 branches, hidden 2560, 256 experts
    g = torch.Generator().manual_seed(1)
    wd, sd = q(torch.randn(L, hc * h, generator=g) * 0.02)
    wu, su = q(torch.randn(hc * h, L, generator=g) * 0.3)
    nw = (torch.randn(hc * h, generator=g) * 0.1).to(DT)
    wi = (torch.randn(hc, hc * h, generator=g) * 0.02).to(DT)
    wr = (torch.randn(NE, h, generator=g) * 0.05).to(DT)
    wg = (torch.randn(1, h, generator=g) * 0.05).to(DT)
    hr._interpreting = lambda: True    # lets hc_read take CPU tensors; the launches get the card's GT=True below
    hr.HcClock.stamps = torch.zeros(hr.HcClock.MAX_SLOTS, 8, dtype=torch.int64)   # the clock is on on the card: STAMP variants
    hr.HcClock.flag = torch.zeros(1, dtype=torch.int32)
    # the card's forms: rows 1 / 48; router K splits 1 and 5 (formb164: RS = 5 on 170 SMs; the CPU resolves 1); every flag alone, the
    # DFAST read with each other flag and the stamps
    # the attention read with every flag the wrapper accepts -- dfast=True included: formb164's self-test passed it for the attention read
    # (no router) and the kernel's D branch, compiled with ROUTER False, named NGK out of its scope
    combos = [(False, p, cs, bg, df, st, 1) for p in (False, True) for cs in (False, True) for bg in (False, True) for df in (False, True)
              for st in (None, 0)]
    combos += [(True, False, cs, bg, df, st, rs) for cs in (False, True) for bg in (False, True) for df in (False, True)
               for st in (None, 0) for rs in (1, 5)]
    with tcc.capture(hr, "_hc_read_kernel") as rec:
        for T in (1, 48):
            for router, pend, cs, bg, df, slot, rs in combos:
                if T == 1 and (cs or bg):
                    continue
                x = torch.randn(T, hc * h, generator=g).to(DT)
                p = hr.HcPending(torch.randn(T, h, generator=g).to(DT), torch.randn(T, hc, generator=g)) if pend else None
                kw = dict(router_w=wr, gate_w=wg, top_k=10, renormalize=True, router_splits=rs) if router else {}
                try:
                    hr.hc_read(x, p, nw, wd, sd, wu, su, wi, hc, h, 1e-6, native=True, csplit=cs, bgroup=bg, dfast=df, clock_slot=slot, **kw)
                except Exception:
                    pass   # the recorder returns nothing; what follows the launch may trip on the empty outputs
    for ln in rec:
        ln.kwargs["GT"] = True           # the card's form: global-timer stamps
    res = tcc.compile_all(rec, cc=120)
    bad = [(k, e) for k, e in res if e is not None]
    print("RES", [len(rec), len(res), [k + " -> " + e for k, e in bad][:4]])
    """
)


def test_every_hc_read_variant_compiles_for_sm120():
    env = {k: v for k, v in os.environ.items() if k != "TRITON_INTERPRET"}
    env.update(CUDA_VISIBLE_DEVICES="", PYTHONPATH=_PY)
    p = subprocess.run([sys.executable, "-c", _CODE], env=env, capture_output=True, text=True, timeout=1800)
    out = [l for l in p.stdout.splitlines() if l.startswith("RES ")]
    assert out, p.stdout[-2000:] + p.stderr[-3000:]
    n_launch, n_variants, bad = ast.literal_eval(out[0][4:])
    assert n_launch > 0 and n_variants >= 16, (n_launch, n_variants)
    assert bad == [], bad
