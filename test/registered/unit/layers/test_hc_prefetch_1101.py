"""formhp-hcprefetch-1101: the fused HC read with PF=True (L2 prefetch of each item's weights before its phase wait) COMPILES for sm_120
-- FP8 and BF16 mixers, attention and FFN read (router K splits 1 / 5), CSPLIT / BGROUP, rows 1 / 48 -- without a GPU; the launch carries
PF only on the card (the interpreter has no inline PTX) and the switch turns it off.

The prefetch is a cache hint (``prefetch.global.L2``): no value, no order changes; the boot self-tests (FORMHP-HC-READ vs the unfused
chain, captured replays) run the same launch and hold the outputs.
"""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=300, suite="base-a-test-cpu")

import ast
import os
import subprocess
import sys
import textwrap

import torch

from flliper.srt.layers import hc_read_fused as hr

_PY = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "python"))

_CODE = textwrap.dedent(
    """
    import torch
    from flliper.srt.layers import hc_read_fused as hr
    from flliper.test import triton_compile_check as tcc
    DT = torch.bfloat16
    def q(w):
        s = (w.abs().amax(1) / 448.0).float()
        return (w / s[:, None]).to(torch.float8_e4m3fn), s
    hc, h, L, NE = 4, 2560, 320, 256          # the NF geometry (hc_lowrank 320)
    g = torch.Generator().manual_seed(1)
    wd32, wu32 = torch.randn(L, hc * h, generator=g) * 0.02, torch.randn(hc * h, L, generator=g) * 0.3
    wd8, sd = q(wd32)
    wu8, su = q(wu32)
    nw = (torch.randn(hc * h, generator=g) * 0.1).to(DT)
    wi = (torch.randn(hc, hc * h, generator=g) * 0.02).to(DT)
    wr = (torch.randn(NE, h, generator=g) * 0.05).to(DT)
    wg = (torch.randn(1, h, generator=g) * 0.05).to(DT)
    hr._interpreting = lambda: True     # hc_read takes CPU tensors
    hr._pf_launch = lambda x: True      # ... and launches PF as on the card
    mixers = [("fp8", wd8, sd, wu8, su), ("bf16", wd32.to(DT), None, wu32.to(DT), None)]
    with tcc.capture(hr, "_hc_read_kernel") as rec:
        for T in (1, 48):
            for name, wd, sd_, wu, su_ in mixers:
                for router in (False, True):
                    for cs in (False, True):
                        for bg in (False, True):
                            for rs in ((1, 5) if router else (1,)):
                                if T == 1 and (cs or bg):
                                    continue
                                x = torch.randn(T, hc * h, generator=g).to(DT)
                                kw = dict(router_w=wr, gate_w=wg, top_k=10, renormalize=True, router_splits=rs) if router else {}
                                try:
                                    hr.hc_read(x, None, nw, wd, sd_, wu, su_, wi, hc, h, 1e-6, native=True, csplit=cs, bgroup=bg, **kw)
                                except Exception:
                                    pass
    for ln in rec:
        ln.kwargs["GT"] = True
    pf = sorted({bool(ln.kwargs.get("PF")) for ln in rec})
    res = tcc.compile_all(rec, cc=120)
    bad = [(k, e) for k, e in res if e is not None]
    print("RES", [len(rec), len(res), pf, [k + " -> " + e for k, e in bad][:4]])
    """
)


def test_every_prefetch_variant_compiles_for_sm120():
    env = {k: v for k, v in os.environ.items() if k != "TRITON_INTERPRET"}
    env.update(CUDA_VISIBLE_DEVICES="", PYTHONPATH=_PY)
    p = subprocess.run([sys.executable, "-c", _CODE], env=env, capture_output=True, text=True, timeout=1800)
    out = [l for l in p.stdout.splitlines() if l.startswith("RES ")]
    assert out, p.stdout[-2000:] + p.stderr[-3000:]
    n_launch, n_variants, pf, bad = ast.literal_eval(out[0][4:])
    assert n_launch > 0 and n_variants >= 8, (n_launch, n_variants)
    assert pf == [True]
    assert bad == [], bad


def test_pf_only_on_the_card_and_the_switch_turns_it_off(monkeypatch):
    cpu = torch.zeros(1)
    assert hr._pf_launch(cpu) is False                      # no card: no inline PTX
    monkeypatch.setenv("FLLIPER_FORMHP_HC_PREFETCH", "0")
    assert hr.prefetch_on() is False
    monkeypatch.setenv("FLLIPER_FORMHP_HC_PREFETCH", "1")
    assert hr.prefetch_on() is True
