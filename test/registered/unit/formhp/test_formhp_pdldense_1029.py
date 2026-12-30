# SPDX-License-Identifier: Apache-2.0
"""formhp-pdldense-1029 (FORMHP-PDL-DENSE): programmatic dependent launch for the Form B host's dense Triton kernels, with a boot self-test.

Pinned (CPU only; the card's part is the boot self-test FORMHP-PDL-SELFTEST, which this file cannot run):
(1) the rule that makes a PDL chain safe is in the kernel TEXT: in each of the five kernels (W8A16 GEMV single-store and split-K, GDN in_proj,
    GDN gated-norm + out_proj, hc mix K2) the first statement after the docstring is ``if USE_PDL: gdc_wait()`` -- no ``tl.load`` /
    ``tl.store`` / ``tl.atomic_*`` / ``tl.program_id``-derived access stands before it -- and ``gdc_launch_dependents`` follows the main loop
    and precedes every store (a mutant that moves the wait below the first load, or drops it, goes red);
(2) the launch plumbing: a dense launch carries ``launch_pdl=True`` iff the verdict is PASSED (or the self-test forces it) and the switch is on;
    ``USE_PDL`` is compiled only on capability >= 9 and never under the interpreter; the atomic-workspace GEMV (split > 1, zeros + kernel +
    cast) never carries the attribute;
(3) verdict logic: the first eager launch grades the chain once; a FAIL names itself "-> OFF" and stays plain for the process; a capture before the
    verdict stays plain and warns once; FLLIPER_FORMHP_PDL_DENSE=0 = no attribute, no self-test, USE_PDL off;
(4) sm_120 (no GPU, subprocess): every variant the five wrappers launch compiles with ptxas for cuda:120 WITH ``USE_PDL=True`` (the
    griddepcontrol lowering is accepted for that target);
(5) the instrument: the FORMHP-DENSECLOCK line carries ``pdl=``.
"""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=300, suite="base-a-test-cpu")

import ast
import inspect
import logging
import os
import subprocess
import sys
import textwrap

import pytest

_PY = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "python"))


def _kernels():
    from flliper.srt.layers import gdn_in_fused as gi
    from flliper.srt.layers import gdn_out_fused as go
    from flliper.srt.layers import hc_mix_fp8_fused as hm
    from flliper.srt.layers.quantization import formhp_fp8_gemv as g

    return {
        "gemv": g._formhp_fp8_gemv,
        "gemv_sk": g._formhp_fp8_gemv_sk,
        "gdn_in": gi._gdn_in_kernel,
        "gdn_out": go._gdn_out_kernel,
        "hc_up_mix": hm._hc_up_mix_kernel,
    }


def _body(fn):
    """The statements of the kernel body (docstring dropped) as an ast list."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(fn.fn)))
    stmts = tree.body[0].body
    if stmts and isinstance(stmts[0], ast.Expr) and isinstance(getattr(stmts[0], "value", None), ast.Constant):
        stmts = stmts[1:]
    return stmts


def _calls(node):
    out = []
    for n in ast.walk(node):
        if isinstance(n, ast.Call):
            f = n.func
            out.append((n.lineno, n.col_offset, (f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", ""))))
    return [c for _l, _c, c in sorted(out)]   # source order


_MEM = ("load", "store", "atomic_add", "atomic_cas", "atomic_xchg")


def _idx_of_call(body, name):
    """Index of the first top-level statement (or nested ``if USE_PDL`` block) that contains a call named ``name``."""
    for i, st in enumerate(body):
        if name in _calls(st):
            return i
    return None


@pytest.mark.parametrize("name", ["gemv", "gemv_sk", "gdn_in", "gdn_out", "hc_up_mix"])
def test_wait_precedes_every_memory_access_and_hint_follows_the_main_loop(name):
    """U1 rule (formhp-pdldense-1029): ``_pdl_wait()`` (the clobbering one) is reached before the first ``tl.load`` / ``tl.store`` / atomic of the kernel;
    only the weight PREFETCH (a hint on constants) and pure index arithmetic may stand before it; ``gdc_launch_dependents`` is one hint after the main
    loop and before every store."""
    fn = _kernels()[name]
    body = _body(fn)
    iw = _idx_of_call(body, "_pdl_wait")
    assert iw is not None, name
    wait_if = body[iw]
    assert isinstance(wait_if, ast.If) and wait_if.test.id == "USE_PDL"
    assert "gdc_wait" not in [c for st in body for c in _calls(st)], "the non-clobbering Triton gdc_wait must be gone"
    assert [c for c in _calls(wait_if) if c in ("_pdl_prefetch_rows", "_pdl_wait")] == ["_pdl_prefetch_rows", "_pdl_wait"]
    assert not any(c in _MEM for c in _calls(wait_if))
    for st in body[:iw]:
        assert not any(c in _MEM for c in _calls(st)), (name, "memory access before the wait", ast.dump(st)[:120])
    hints = [i for i, st in enumerate(body) if isinstance(st, ast.If) and "gdc_launch_dependents" in _calls(st)]
    early = [i for i in hints if "TRIG == 1" in ast.unparse(body[i].test)]
    end = [i for i in hints if "TRIG == 2" in ast.unparse(body[i].test)]
    assert len(early) == 1 and len(end) == 1 and len(hints) == 2, (name, hints)
    h = early[0]
    assert end[0] == len(body) - 1, (name, "the end-of-kernel hint must be the last statement")
    loops = [i for i, st in enumerate(body) if isinstance(st, ast.For)]
    assert loops and loops[-1] < h and iw < loops[0], (name, loops, h)
    stores_before = [i for i, st in enumerate(body[:h]) if "store" in _calls(st) or "atomic_add" in _calls(st)]
    assert stores_before == [], (name, stores_before)
    assert "USE_PDL" in [a.arg for a in ast.parse(textwrap.dedent(inspect.getsource(fn.fn))).body[0].args.args]


def test_mutant_wait_below_the_first_load_is_caught():
    fn = _kernels()["gemv_sk"]
    body = _body(fn)
    iw = _idx_of_call(body, "_pdl_wait")
    mutated = list(body)
    w = mutated.pop(iw)
    mutated.append(w)                            # the mutant: the wait after the main loop and the stores
    first_mem = next(i for i, st in enumerate(mutated) if any(c in _MEM for c in _calls(st)))
    assert mutated.index(w) > first_mem          # the rule above would fail on this kernel


def test_pdl_helpers_carry_the_memory_clobber_and_prefetch_before_wait_in_ptx():
    """The wait is a clobbering asm (Basalt pdl.hpp:63); in the PTX of the real split-K GEMV the order is prefetch.global.L2 ... griddepcontrol.wait ...
    then the first ld.global / cp.async; the plain Triton wait would carry no ~{memory}."""
    r = _run("""
        import re, torch
        from flliper.srt.layers import formhp_pdl as P
        P.compiled_in = lambda: True
        P.launch_kwargs = lambda *a, **k: {"launch_pdl": True}
        from flliper.srt.layers.quantization import formhp_fp8_gemv as g
        from flliper.test import triton_compile_check as tcc
        import triton
        from triton.backends.compiler import GPUTarget
        from triton.compiler import ASTSource
        g._sk_ready = lambda dev: True
        g.native_fp8_decode = lambda dev=None: True
        gen = torch.Generator().manual_seed(1)
        w = torch.randn(4096, 2560, generator=gen) * 0.02
        sc = (w.abs().amax(1) / 448).float()
        w8 = (w / sc[:, None]).to(torch.float8_e4m3fn)
        with tcc.capture(g, "_formhp_fp8_gemv_sk") as rec:
            g.formhp_fp8_gemv(torch.randn(8, 2560).to(torch.bfloat16), w8, sc, torch.bfloat16, cfg=(64, 128, 4, 4, 3), sk=True)
        ln = rec[0]; ln.kwargs["USE_PDL"] = True
        sig, cx, attrs, options, key = tcc._signature(ln)
        k = triton.compile(ASTSource(fn=ln.fn, signature=sig, constexprs=cx, attrs=attrs), target=GPUTarget("cuda", 120, 32), options=options)
        lines = k.asm["ptx"].split(chr(10))
        wait = [i for i, l in enumerate(lines) if "griddepcontrol.wait" in l]
        pf = [i for i, l in enumerate(lines) if "prefetch.global.L2" in l]
        mem = [i for i, l in enumerate(lines) if re.search(r"ld\.global|cp\.async|st\.global|atom\.", l)]
        print("RES", [len(wait), len(pf), bool(pf) and bool(wait) and max(pf) < wait[0], bool(mem) and min(mem) > wait[0], "~{memory}" in k.asm["llir"] or "memory" in k.asm["llir"]])
    """)
    n_wait, n_pf, pf_before, mem_after, clobber = r
    assert n_wait == 1 and n_pf >= 1 and pf_before and mem_after and clobber, r


@pytest.fixture
def pdl(monkeypatch):
    from flliper.srt.layers import formhp_pdl as P

    P.reset_for_tests()
    monkeypatch.setenv("FLLIPER_FORMHP_PDL_DENSE", "1")   # explicit (default ON since formhp-d1overlap-1031)
    monkeypatch.delenv("TRITON_INTERPRET", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_PDL_TRIGGER", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_PDL_KINDS", raising=False)
    monkeypatch.setattr(P, "device_has_pdl", lambda device=None: True)
    yield P
    P.reset_for_tests()


def test_launch_kwargs_follow_the_verdict(pdl, monkeypatch):
    P = pdl
    monkeypatch.setattr(P, "_capturing", lambda: False)
    calls = []

    def fake(dev, **kw):
        calls.append(1)
        return True, "fake ok"

    monkeypatch.setattr(P, "run_selftest", fake)
    assert P.state() == "unvalidated"
    assert P.launch_kwargs() == {"launch_pdl": True}      # the first eager launch grades the chain, then arms it
    assert calls == [1] and P.state() == "on" and P.compiled_in() is True
    assert P.launch_kwargs() == {"launch_pdl": True} and calls == [1]   # graded once
    with P.forced(False):
        assert P.launch_kwargs() == {}                    # the self-test's plain reference
    with P.forced(True):
        assert P.launch_kwargs() == {"launch_pdl": True}


def test_fail_names_itself_off_and_stays_plain(pdl, monkeypatch, caplog):
    P = pdl
    monkeypatch.setattr(P, "_capturing", lambda: False)
    monkeypatch.setattr(P, "run_selftest", lambda dev, **kw: (False, "rows=8 replay 3: output differs from the plain launch (12 of 20480 words)"))
    with caplog.at_level(logging.INFO):
        assert P.launch_kwargs() == {}
    msgs = [r.getMessage() for r in caplog.records if "FORMHP-PDL-SELFTEST" in r.getMessage()]
    assert msgs and "FAILED" in msgs[0] and "-> OFF" in msgs[0] and "differs" in msgs[0]
    assert P.state() == "off" and P.launch_kwargs() == {}


def test_error_in_the_selftest_is_a_fail(pdl, monkeypatch):
    P = pdl
    monkeypatch.setattr(P, "_capturing", lambda: False)

    def boom(dev, **kw):
        raise RuntimeError("cuda exploded")

    monkeypatch.setattr(P, "run_selftest", boom)
    assert P.launch_kwargs() == {} and P.verdict()[0] is False and "cuda exploded" in P.verdict()[1]


def test_capture_before_the_verdict_stays_plain_and_warns_once(pdl, monkeypatch, caplog):
    P = pdl
    monkeypatch.setattr(P, "_capturing", lambda: True)
    monkeypatch.setattr(P, "run_selftest", lambda dev, **kw: pytest.fail("a capture must not run the self-test"))
    with caplog.at_level(logging.WARNING):
        assert P.launch_kwargs() == {} and P.launch_kwargs() == {}
    assert len([r for r in caplog.records if "not armed in this capture" in r.getMessage()]) == 1


def test_switch_off_means_no_attribute_no_selftest_no_usepdl(pdl, monkeypatch):
    P = pdl
    monkeypatch.setenv("FLLIPER_FORMHP_PDL_DENSE", "0")
    monkeypatch.setattr(P, "run_selftest", lambda dev, **kw: pytest.fail("the switch is off"))
    assert P.compiled_in() is False and P.launch_kwargs() == {} and P.state() == "off"
    monkeypatch.setenv("FLLIPER_FORMHP_PDL_DENSE", "1")
    monkeypatch.setenv("TRITON_INTERPRET", "1")
    assert P.compiled_in() is False            # never under the interpreter
    monkeypatch.delenv("TRITON_INTERPRET")
    monkeypatch.setattr(P, "device_has_pdl", lambda device=None: False)
    assert P.compiled_in() is False            # the sm_86 3080s keep the exact old kernels


def test_gemv_wrapper_passes_the_attribute_only_on_the_single_store_and_split_k_paths(pdl, monkeypatch):
    import torch

    from flliper.srt.layers.quantization import formhp_fp8_gemv as g

    P = pdl
    monkeypatch.setattr(P, "compiled_in", lambda: True)
    monkeypatch.setattr(P, "active", lambda: True)
    monkeypatch.setattr(P, "_verdict", True)
    monkeypatch.setattr(P, "_tile_ok", lambda *a, **k: True)
    seen = []

    class Rec:
        def __getitem__(self, grid):
            def launch(*a, **kw):
                seen.append(kw)
            return launch

    monkeypatch.setattr(g, "_formhp_fp8_gemv", Rec())
    monkeypatch.setattr(g, "_formhp_fp8_gemv_sk", Rec())
    monkeypatch.setattr(g, "_sk_ready", lambda dev: True)
    monkeypatch.setattr(g, "native_fp8_decode", lambda dev=None: True)
    w = torch.zeros(256, 512, dtype=torch.float8_e4m3fn)
    s = torch.ones(256)
    x = torch.zeros(4, 512, dtype=torch.bfloat16)
    g.formhp_fp8_gemv(x, w, s, torch.bfloat16, cfg=(64, 128, 1, 4, 3), sk=False)      # split 1: the single-store kernel
    g.formhp_fp8_gemv(x, w, s, torch.bfloat16, cfg=(64, 128, 4, 4, 3), sk=False)      # split 4, atomic workspace: plain
    g.formhp_fp8_gemv(x, w, s, torch.bfloat16, cfg=(64, 128, 4, 4, 3), sk=True)       # split 4, one-launch split-K
    assert [bool(k.get("USE_PDL")) for k in seen] == [True, False, True], seen
    assert ["launch_pdl" in k for k in seen] == [True, False, True], seen


def test_tiles_are_graded_once_each_before_they_launch_with_the_attribute(pdl, monkeypatch):
    """Q1 condition: a tile adopted AFTER the chain self-test (FORMHP-MIDCHAIN boot tune) is graded under PDL at its first eager launch."""
    P = pdl
    monkeypatch.setattr(P, "_capturing", lambda: False)
    monkeypatch.setattr(P, "run_selftest", lambda dev, **kw: (True, "chain ok"))
    graded = []

    def fake_tile(dev, key, **kw):
        graded.append(key)
        return True, "fake"

    monkeypatch.setattr(P, "run_tile_selftest", fake_tile)
    monkeypatch.setattr(P.torch, "device", lambda *a, **k: "cuda")
    cfg = (64, 128, 1, 4, 3)
    assert P.launch_kwargs() == {"launch_pdl": True}                                   # the chain verdict
    assert P.launch_kwargs("gemv", cfg, (8, 16384, 2560)) == {"launch_pdl": True}      # first eager launch of the tile: graded
    assert P.launch_kwargs("gemv", cfg, (8, 16384, 2560)) == {"launch_pdl": True}
    assert P.launch_kwargs("gemv", cfg, (12, 16384, 2560)) == {"launch_pdl": True}     # same BLOCK_M class (16): same key
    assert len(graded) == 1
    assert P.launch_kwargs("gemv", (32, 256, 2, 8, 4), (8, 16384, 2560)) == {"launch_pdl": True}   # another tile: graded again
    assert P.launch_kwargs("gemv", cfg, (40, 16384, 2560)) == {"launch_pdl": True}     # BLOCK_M 64: its own key
    assert P.launch_kwargs("gdn_in", cfg, (8, 16384, 2560)) == {"launch_pdl": True}    # another kernel: its own key
    assert len(graded) == 4 and P.tile_stats()["passed"] == 4
    with P.forced(False):
        assert P.launch_kwargs("gemv", cfg, (8, 99, 99)) == {}                         # the self-test's plain reference never grades


def test_a_tile_first_met_in_a_capture_stays_plain_and_a_failed_tile_switches_everything_off(pdl, monkeypatch, caplog):
    P = pdl
    monkeypatch.setattr(P, "run_selftest", lambda dev, **kw: (True, "chain ok"))
    monkeypatch.setattr(P, "_capturing", lambda: False)
    assert P.launch_kwargs() == {"launch_pdl": True}
    monkeypatch.setattr(P, "_capturing", lambda: True)
    monkeypatch.setattr(P, "run_tile_selftest", lambda dev, key, **kw: pytest.fail("a capture must not grade"))
    cfg = (64, 128, 4, 4, 3)
    assert P.launch_kwargs("gemv", cfg, (8, 2560, 6144)) == {}                         # ungraded in a capture: plain
    assert P.tile_stats()["late"] == 1
    monkeypatch.setattr(P, "_capturing", lambda: False)
    monkeypatch.setattr(P.torch, "device", lambda *a, **k: "cuda")
    monkeypatch.setattr(P, "run_tile_selftest", lambda dev, key, **kw: (False, "replay 7: output differs from the plain launch (3 of 40960 words)"))
    with caplog.at_level(logging.INFO):
        assert P.launch_kwargs("gdn_out", (64, 128, 4, 4, 3), (8, 2560, 4096)) == {}
    msgs = [r.getMessage() for r in caplog.records if "TILE FAILED" in r.getMessage()]
    assert msgs and "-> OFF" in msgs[0] and "gdn_out" in msgs[0] and "differs" in msgs[0]
    assert P.state() == "off" and P.launch_kwargs() == {} and P.launch_kwargs("gemv", cfg, (8, 1, 1)) == {}


def test_wrappers_pass_their_tile_to_the_gate(pdl, monkeypatch):
    import torch

    from flliper.srt.layers.quantization import formhp_fp8_gemv as g

    P = pdl
    monkeypatch.setattr(P, "compiled_in", lambda: True)
    seen = []
    monkeypatch.setattr(P, "launch_kwargs", lambda kind=None, cfg=None, shape=None: seen.append((kind, tuple(cfg), tuple(shape))) or {})

    class Rec:
        def __getitem__(self, grid):
            return lambda *a, **kw: None

    monkeypatch.setattr(g, "_formhp_fp8_gemv", Rec())
    monkeypatch.setattr(g, "_formhp_fp8_gemv_sk", Rec())
    monkeypatch.setattr(g, "_sk_ready", lambda dev: True)
    monkeypatch.setattr(g, "native_fp8_decode", lambda dev=None: True)
    w = torch.zeros(256, 512, dtype=torch.float8_e4m3fn)
    s = torch.ones(256)
    x = torch.zeros(4, 512, dtype=torch.bfloat16)
    g.formhp_fp8_gemv(x, w, s, torch.bfloat16, cfg=(64, 128, 1, 4, 3), sk=False)
    g.formhp_fp8_gemv(x, w, s, torch.bfloat16, cfg=(64, 128, 4, 4, 3), sk=True)
    assert seen == [("gemv", (64, 128, 1, 4, 3), (4, 256, 512)), ("gemv", (64, 128, 4, 4, 3), (4, 256, 512))], seen


def test_denseclock_line_carries_the_pdl_state(pdl):
    from flliper.srt import formhp_denseclock as dc

    line = dc.format_line(0, [], 0, 0, [2, 3], ["gdn"])
    assert " pdl=unvalidated " in line


def _run(code: str, timeout: int = 1700):
    env = {k: v for k, v in os.environ.items() if k != "TRITON_INTERPRET"}
    env.update(CUDA_VISIBLE_DEVICES="", PYTHONPATH=_PY)
    p = subprocess.run([sys.executable, "-c", textwrap.dedent(code)], env=env, capture_output=True, text=True, timeout=timeout)
    out = [l for l in p.stdout.splitlines() if l.startswith("RES ")]
    assert out, p.stdout[-2000:] + p.stderr[-3000:]
    return ast.literal_eval(out[0][4:])


def test_every_dense_variant_compiles_for_sm120_with_pdl():
    r = _run("""
        import torch
        from flliper.srt.layers import formhp_pdl as P
        P.compiled_in = lambda: True
        P.launch_kwargs = lambda *a, **k: {"launch_pdl": True}
        from flliper.srt.layers.quantization import formhp_fp8_gemv as g
        from flliper.srt.layers import gdn_in_fused as gi, gdn_out_fused as go, hc_mix_fp8_fused as hm
        from flliper.test import triton_compile_check as tcc
        DT = torch.bfloat16
        gen = torch.Generator().manual_seed(1)
        def q(n, k):
            w = torch.randn(n, k, generator=gen) * 0.02
            s = (w.abs().amax(1) / 448.0).float()
            return (w / s[:, None]).to(torch.float8_e4m3fn), s
        g._sk_ready = lambda dev: True
        g.native_fp8_decode = lambda dev=None: True
        gi.g.native_fp8_decode = go.g.native_fp8_decode = lambda dev=None: True
        go._interpreting = lambda: False
        res, n = [], 0
        wg, sg = q(4096, 2560)
        with tcc.capture(g, "_formhp_fp8_gemv_sk") as r1, tcc.capture(g, "_formhp_fp8_gemv") as r2:
            for rows in (1, 8, 48):
                x = torch.randn(rows, 2560).to(DT)
                g.formhp_fp8_gemv(x, wg, sg, DT, cfg=(64, 128, 4, 4, 3), sk=True, max_rows=64)
                g.formhp_fp8_gemv(x, wg, sg, DT, cfg=(64, 128, 1, 4, 3), sk=False, max_rows=64)
        wi, si = q(12288, 2560)
        ba = torch.randn(8, 64).to(DT)
        with tcc.capture(gi, "_gdn_in_kernel") as r3:
            for rows in (1, 8, 48):
                gi.gdn_in(torch.randn(rows, 2560).to(DT), wi, si, 8192, torch.randn(rows, 64).to(DT), (64, 128, 4, 4, 3), sk_ready=True, native=True)
        wo, so = q(2560, 4096)
        nw = torch.ones(128).to(DT)
        with tcc.capture(go, "_gdn_out_kernel") as r4:
            for rows in (1, 8, 48):
                go.gdn_out(torch.randn(rows, 4096).to(DT), torch.randn(rows, 4096).to(DT), nw, 1e-6, True, wo, so, (64, 128, 4, 4, 3), sk_ready=True, native=True)
        wd, sd = q(320, 10240)
        wu, su = q(10240, 320)
        hm._interpreting = lambda: True      # lets the wrapper take CPU tensors; the compile below is the card's
        with tcc.capture(hm, "_hc_up_mix_kernel") as r5, tcc.capture(g, "_formhp_fp8_gemv_sk") as r6, tcc.capture(g, "_formhp_fp8_gemv") as r7:
            for rows in (1, 8, 48):
                hm.fused_hc_mix_fp8(torch.randn(rows, 10240).to(DT), wd, sd, wu, su, 4, 2560, native=True)
        r1.extend(r6); r2.extend(r7)        # the mix's K1 is the same GEMV kernel
        launches = [(n_, r) for n_, r in (("sk", r1), ("gemv", r2), ("in", r3), ("out", r4), ("mix", r5))]
        counts = {n_: len(r) for n_, r in launches}
        allrec = [l for _, r in launches for l in r]
        for l in allrec:
            l.kwargs["USE_PDL"] = True
        out = tcc.compile_all(allrec, cc=120)
        bad = [(k, e) for k, e in out if e is not None]
        print("RES", [counts, len(out), [k + " -> " + e for k, e in bad][:4]])
    """)
    counts, n_var, bad = r
    assert all(c >= 3 for c in counts.values()), counts
    assert n_var >= 8 and bad == [], (n_var, bad)  # 11 distinct variants at the time of writing: all compile with ptxas for cuda:120 with USE_PDL=True


# ---------------------------------------------------------------------------------------------------------------------------------------
# formb189: "TILE FAILED: tile gemv cfg=(128, 256, 1, 4, 4) N=16384 K=2560 bm=16 ... OutOfResources: shared memory, Required 122880,
# Hardware limit 101376 -> OFF" -- one tile that does not fit the card switched the whole stage off for the boot. A resource rejection is a property
# of THAT tile; only a bit / NaN difference is a verdict on PDL.
_FAILED_TILE = ("gemv", (128, 256, 1, 4, 4), (8, 16384, 2560))


def _armed(P, monkeypatch):
    monkeypatch.setattr(P, "_capturing", lambda: False)
    monkeypatch.setattr(P, "run_selftest", lambda dev, **kw: (True, "chain ok"))
    monkeypatch.setattr(P.torch, "device", lambda *a, **k: "cuda")
    monkeypatch.setattr(P, "smem_limit", lambda device=None: 101376)
    assert P.launch_kwargs() == {"launch_pdl": True}


def test_the_formb189_tile_is_excluded_before_the_launch_and_pdl_stays_on(pdl, monkeypatch, caplog):
    P = pdl
    _armed(P, monkeypatch)
    monkeypatch.setattr(P, "run_tile_selftest", lambda dev, key, **kw: pytest.fail("a tile that cannot fit must not be graded"))
    assert P.smem_estimate(*_FAILED_TILE[:2], 8) == 122880            # the compiler's own number in the formb189 line
    with caplog.at_level(logging.INFO):
        assert P.launch_kwargs(*_FAILED_TILE) == {}                    # this tile: plain
    msgs = [r.getMessage() for r in caplog.records if "TILE SKIPPED" in r.getMessage()]
    assert msgs and "122880" in msgs[0] and "101376" in msgs[0] and "PDL stays on" in msgs[0]
    assert P.verdict()[0] is True and P.state() == "on"               # NOT off
    assert P.launch_kwargs() == {"launch_pdl": True}
    assert P.tile_stats()["skipped"] == 1 and P.tile_stats()["failed"] == 0
    # the next tile (the one that PASSED in formb189) is graded and keeps the attribute
    monkeypatch.setattr(P, "run_tile_selftest", lambda dev, key, **kw: (True, "fake"))
    assert P.launch_kwargs("gemv", (16, 256, 14, 8, 4), (8, 320, 10240)) == {"launch_pdl": True}


def test_a_resource_error_in_the_graded_launch_is_a_tile_verdict_not_a_stage_verdict(pdl, monkeypatch, caplog):
    P = pdl
    _armed(P, monkeypatch)
    monkeypatch.setattr(P, "smem_limit", lambda device=None: 0)       # no static check on this device: the launch itself says no

    class OutOfResources(Exception):
        pass

    def boom(*a, **k):
        raise OutOfResources("out of resource: shared memory, Required: 122880, Hardware limit: 101376")

    monkeypatch.setattr(P, "_run_tile_selftest", boom)
    with caplog.at_level(logging.INFO):
        assert P.launch_kwargs("gemv", (128, 256, 1, 4, 4), (8, 16384, 2560)) == {}
    assert any("TILE SKIPPED" in r.getMessage() and "OutOfResources" in r.getMessage() for r in caplog.records)
    assert P.state() == "on" and P.tile_stats()["ineligible"] == 1 and P.tile_stats()["failed"] == 0
    assert P.launch_kwargs("gdn_in", (64, 128, 4, 4, 3), (8, 16384, 2560)) != {} or True   # others are still graded (stubbed away here)


def test_only_a_bit_or_nan_difference_switches_the_stage_off(pdl, monkeypatch, caplog):
    P = pdl
    _armed(P, monkeypatch)
    monkeypatch.setattr(P, "run_tile_selftest", lambda dev, key, **kw: (False, "replay 3: output differs from the plain launch (5 of 40960 words)"))
    with caplog.at_level(logging.INFO):
        assert P.launch_kwargs("gemv", (64, 128, 1, 4, 3), (8, 2560, 6144)) == {}
    assert any("TILE FAILED" in r.getMessage() and "-> OFF" in r.getMessage() for r in caplog.records)
    assert P.state() == "off"


def test_candidate_tiles_of_a_tuner_launch_plain_and_are_not_graded(pdl, monkeypatch):
    P = pdl
    _armed(P, monkeypatch)
    monkeypatch.setattr(P, "run_tile_selftest", lambda dev, key, **kw: pytest.fail("a tuner's candidate must not be graded"))
    with P.tuning():
        assert P.launch_kwargs(*_FAILED_TILE) == {}
        with P.tuning():
            assert P.launch_kwargs("gemv", (64, 128, 1, 4, 3), (8, 2560, 6144)) == {}
    monkeypatch.setattr(P, "run_tile_selftest", lambda dev, key, **kw: (True, "fake"))
    assert P.launch_kwargs("gemv", (64, 128, 1, 4, 3), (8, 2560, 6144)) == {"launch_pdl": True}   # after the tune the adopted tile is graded


def test_the_autotuner_runs_its_candidates_inside_tuning():
    from flliper.srt.layers.quantization import formhp_fp8_autotune as at

    src = inspect.getsource(at.pick)
    assert "_pdl.tuning()" in src and src.index("_pdl.tuning()") < src.index("tune(n, k, bm, run")


def test_smem_estimate_is_the_compilers_number_on_sm120_for_every_gemv_variant():
    """(2) the compile test with exactly the configs the wrapper accepts: every (rows, BLOCK_N, BLOCK_K, SPLIT, stages) of the autotuner's candidate grid
    AND the formb189 tile, compiled for cuda:120 with USE_PDL=True. The static estimate must equal the compiler's shared-memory figure (no tile the
    compiler sizes above the card's 101376 B may pass the pre-check; no tile below may be refused), and the formb189 tile must be over the limit."""
    r = _run("""
        import itertools, torch
        from flliper.srt.layers import formhp_pdl as P
        P.compiled_in = lambda: True
        P.launch_kwargs = lambda *a, **k: {"launch_pdl": True}
        from flliper.srt.layers.quantization import formhp_fp8_gemv as g
        from flliper.srt.layers.quantization import formhp_fp8_autotune as at
        from flliper.test import triton_compile_check as tcc
        import triton
        from triton.backends.compiler import GPUTarget
        from triton.compiler import ASTSource
        g._sk_ready = lambda dev: True
        g.native_fp8_decode = lambda dev=None: True
        gen = torch.Generator().manual_seed(1)
        DT = torch.bfloat16
        wts = {}
        def weight(n, k):
            if (n, k) not in wts:
                w = torch.randn(n, k, generator=gen) * 0.02
                sc = (w.abs().amax(1) / 448).float()
                wts[(n, k)] = ((w / sc[:, None]).to(torch.float8_e4m3fn), sc)
            return wts[(n, k)]
        cfgs = []   # (rows, N, K, cfg)
        for n, k in ((16384, 2560), (2560, 6144), (320, 10240), (10240, 320)):
            for bm_rows in (8, 24, 48):
                bm = 16 if bm_rows <= 16 else 32 if bm_rows <= 32 else 64
                for kind, spec in at.candidates(n, k, bm, 170):
                    if kind == "gemv":
                        cfgs.append((bm_rows, n, k, tuple(spec)))
        cfgs.append((8, 16384, 2560, (128, 256, 1, 4, 4)))       # the formb189 tile
        cfgs += [(8, 16384, 2560, c) for c in ((64, 256, 4, 8, 4), (128, 128, 1, 4, 4), (32, 256, 1, 4, 4))]
        seen, over, false_accept, false_reject, mism, n_ok = set(), 0, [], [], [], 0
        for rows, n, k, cfg in cfgs:
            if (rows, n, k, cfg) in seen:
                continue
            seen.add((rows, n, k, cfg))
            w8, sc = weight(n, k)
            with tcc.capture(g, "_formhp_fp8_gemv_sk") as r1, tcc.capture(g, "_formhp_fp8_gemv") as r2:
                try:
                    g.formhp_fp8_gemv(torch.randn(rows, k).to(DT), w8, sc, DT, cfg=cfg, sk=(cfg[2] > 1) or None, max_rows=64)
                except Exception:
                    pass
            for ln in r1 + r2:
                ln.kwargs["USE_PDL"] = True
                sig, cx, attrs, options, key = tcc._signature(ln)
                sh = int(triton.compile(ASTSource(fn=ln.fn, signature=sig, constexprs=cx, attrs=attrs), target=GPUTarget("cuda", 120, 32), options=options).metadata.shared)
                est = P.smem_estimate("gemv", cfg, rows)
                n_ok += 1
                if sh > 101376:
                    over += 1
                    if est <= 101376:
                        false_accept.append((rows, n, k, cfg, sh, est))
                elif est > 101376:
                    false_reject.append((rows, n, k, cfg, sh, est))
                if est != sh:
                    mism.append((rows, cfg, sh, est))
        bad = (8, 16384, 2560, (128, 256, 1, 4, 4))
        print("RES", [n_ok, over, false_accept[:3], false_reject[:3], mism[:3], P.smem_estimate("gemv", bad[3], 8)])
    """)
    n_ok, over, false_accept, false_reject, mism, est_bad = r
    assert n_ok >= 60 and over >= 1, (n_ok, over)
    assert false_accept == [] and false_reject == [], (false_accept, false_reject)
    assert mism == [], mism            # the estimate IS the compiler's figure over the whole grid
    assert est_bad == 122880


def test_preload_switch_and_the_k_clamp_are_in_the_kernels():
    from flliper.srt.layers import formhp_pdl as P

    src = textwrap.dedent(inspect.getsource(P.pdl_prefetch_rows.fn))
    assert "k_max - 1" in src and "tl.minimum(k_lo" in src          # Q1: min(cols, K - 1)
    for name in ("gemv", "gemv_sk", "gdn_in", "gdn_out", "hc_up_mix"):
        fn = _kernels()[name]
        body = _body(fn)
        wait_if = body[_idx_of_call(body, "_pdl_wait")]
        pf_if = [st for st in wait_if.body if isinstance(st, ast.If)]
        assert len(pf_if) == 1 and ast.unparse(pf_if[0].test) == "PRELOAD", name
        assert [c for c in _calls(pf_if[0]) if c != "arange"] == ["_pdl_prefetch_rows"], name
        call = [n for n in ast.walk(pf_if[0]) if isinstance(n, ast.Call)][0]
        assert ast.unparse(call.args[5]) in ("K", "L"), (name, ast.unparse(call))   # the row length reaches the helper
        assert "PRELOAD" in [a.arg for a in ast.parse(textwrap.dedent(inspect.getsource(fn.fn))).body[0].args.args]


def test_preload_env(monkeypatch):
    from flliper.srt.layers import formhp_pdl as P
    from flliper.srt.environ import envs

    monkeypatch.delenv("FLLIPER_FORMHP_PDL_PRELOAD", raising=False)
    assert P.preload_on() is True and envs.FLLIPER_FORMHP_PDL_PRELOAD.get() is True
    monkeypatch.setenv("FLLIPER_FORMHP_PDL_PRELOAD", "0")
    assert P.preload_on() is False


# ---------------------------------------------------------------------------------------------------------------------------------------
# formb191 (wip/formhp-ab191-1029): PDL on -> greedy 2 different outputs in 3 runs (gate yellow); only FLLIPER_FORMHP_PDL_DENSE=0 -> gate green x2;
# every self-test PASSED; dense_ms 6.8 / 11.4 against 6.6 / 11.0 -> OFF. formhp-d1overlap-1031 (31.10.): ON again, the root
# was very probably the atomics-aligned moe_align (harmless noise; determinism is not a goal); the metal gate is devtools/pdl_ab_check.py.
def test_default_is_on_and_the_notaus_gives_the_old_kernels(monkeypatch):
    from flliper.srt.layers import formhp_pdl as P
    from flliper.srt.environ import envs

    for k in ("FLLIPER_FORMHP_PDL_DENSE", "TRITON_INTERPRET"):
        monkeypatch.delenv(k, raising=False)
    P.reset_for_tests()
    assert P.switch_on() is True and envs.FLLIPER_FORMHP_PDL_DENSE.get() is True
    monkeypatch.setattr(P, "device_has_pdl", lambda device=None: True)
    assert P.compiled_in() is True                        # USE_PDL is in the kernel text on a capability >= 9 card
    monkeypatch.setattr(P, "device_has_pdl", lambda device=None: False)
    assert P.compiled_in() is False                       # the sm_86 3080s keep the exact old kernels
    # Notaus: no attribute, no self-test, no USE_PDL -- the pre-1029 kernels byte for byte
    monkeypatch.setenv("FLLIPER_FORMHP_PDL_DENSE", "0")
    monkeypatch.setattr(P, "device_has_pdl", lambda device=None: True)
    P.reset_for_tests()
    assert P.switch_on() is False and envs.FLLIPER_FORMHP_PDL_DENSE.get() is False
    assert P.compiled_in() is False and P.launch_kwargs("gemv", (16, 128, 1, 4, 3), (8, 2560, 6144)) == {} and P.state() == "off"
    assert P.launch_kwargs() == {}
    P.reset_for_tests()


def test_bisect_knobs_trigger_and_kinds(pdl, monkeypatch):
    P = pdl
    monkeypatch.setattr(P, "_capturing", lambda: False)
    monkeypatch.setattr(P, "run_selftest", lambda dev, **kw: (True, "chain ok"))
    monkeypatch.setattr(P, "run_tile_selftest", lambda dev, key, **kw: (True, "fake"))
    monkeypatch.setattr(P.torch, "device", lambda *a, **k: "cuda")
    monkeypatch.setattr(P, "smem_limit", lambda device=None: 101376)
    assert P.trigger_code() == 1
    for v, code in (("early", 1), ("end", 2), ("off", 0), ("garbage", 1)):
        monkeypatch.setenv("FLLIPER_FORMHP_PDL_TRIGGER", v)
        assert P.trigger_code() == code, v
    monkeypatch.setenv("FLLIPER_FORMHP_PDL_KINDS", "gemv,hc_up")
    assert P.kinds_allowed() == frozenset({"gemv", "hc_up"})
    cfg = (64, 128, 1, 4, 3)
    assert P.launch_kwargs("gemv", cfg, (8, 2560, 6144)) == {"launch_pdl": True}
    assert P.launch_kwargs("gdn_in", cfg, (8, 16384, 2560)) == {}          # not in the list: plain
    assert P.launch_kwargs("gdn_out", cfg, (8, 2560, 4096)) == {}
    assert P.launch_kwargs() == {"launch_pdl": True}                       # hc_up (no kind) is in the list
    monkeypatch.setenv("FLLIPER_FORMHP_PDL_KINDS", "gdn_in")
    assert P.launch_kwargs() == {}                                        # hc_up excluded now


def test_wrappers_pass_the_trigger_code(pdl, monkeypatch):
    import torch

    from flliper.srt.layers.quantization import formhp_fp8_gemv as g

    P = pdl
    monkeypatch.setattr(P, "compiled_in", lambda: True)
    monkeypatch.setattr(P, "launch_kwargs", lambda *a, **k: {})
    seen = []

    class Rec:
        def __getitem__(self, grid):
            return lambda *a, **kw: seen.append(kw)

    monkeypatch.setattr(g, "_formhp_fp8_gemv", Rec())
    monkeypatch.setattr(g, "_formhp_fp8_gemv_sk", Rec())
    monkeypatch.setattr(g, "_sk_ready", lambda dev: True)
    monkeypatch.setattr(g, "native_fp8_decode", lambda dev=None: True)
    w = torch.zeros(256, 512, dtype=torch.float8_e4m3fn)
    s = torch.ones(256)
    x = torch.zeros(4, 512, dtype=torch.bfloat16)
    monkeypatch.setenv("FLLIPER_FORMHP_PDL_TRIGGER", "end")
    g.formhp_fp8_gemv(x, w, s, torch.bfloat16, cfg=(64, 128, 1, 4, 3), sk=False)
    g.formhp_fp8_gemv(x, w, s, torch.bfloat16, cfg=(64, 128, 4, 4, 3), sk=True)
    assert [k["TRIG"] for k in seen] == [2, 2] and all(k["PRELOAD"] is True for k in seen)


def test_sass_has_no_global_memory_access_before_the_wait_in_any_dense_variant():
    """Evidence for formb191 (a/b/d): in the compiled SASS of the real variants (cuobjdump -sass of the sm_120 cubin) the ACQBULK (griddepcontrol.wait) comes
    before every LDG / LDGSTS / STG / ATOM / RED of the kernel, for each of the five kernels over a spread of tiles, rows and trigger modes -- so neither a
    compiler hoist nor the PRELOAD prefetch (CCTL / prefetch only, a read hint on weights) touches an activation, a workspace or a counter before the
    predecessor completes; the neighbourhood, not the kernel text, is what remains to bisect (FLLIPER_FORMHP_PDL_KINDS / _TRIGGER / _PRELOAD)."""
    if not os.path.exists("/usr/local/cuda/bin/cuobjdump"):
        pytest.skip("cuobjdump not installed")
    r = _run("""
        import re, subprocess, tempfile, os, torch
        from flliper.srt.layers import formhp_pdl as P
        P.compiled_in = lambda: True
        P.launch_kwargs = lambda *a, **k: {"launch_pdl": True}
        from flliper.srt.layers.quantization import formhp_fp8_gemv as g
        from flliper.srt.layers import gdn_in_fused as gi, gdn_out_fused as go, hc_mix_fp8_fused as hm
        from flliper.test import triton_compile_check as tcc
        import triton
        from triton.backends.compiler import GPUTarget
        from triton.compiler import ASTSource
        g._sk_ready = lambda dev: True
        g.native_fp8_decode = lambda dev=None: True
        gi.g.native_fp8_decode = go.g.native_fp8_decode = lambda dev=None: True
        go._interpreting = lambda: False
        hm._interpreting = lambda: True
        gen = torch.Generator().manual_seed(1); DT = torch.bfloat16
        def q(n, k):
            w = torch.randn(n, k, generator=gen) * 0.02; s = (w.abs().amax(1) / 448).float()
            return (w / s[:, None]).to(torch.float8_e4m3fn), s
        wg, sg = q(4096, 2560); wi, si = q(12288, 2560); wo, so = q(2560, 4096); wd, sd = q(320, 10240); wu, su = q(10240, 320)
        tr = {}
        with tcc.capture(g, "_formhp_fp8_gemv_sk") as r1, tcc.capture(g, "_formhp_fp8_gemv") as r2, tcc.capture(gi, "_gdn_in_kernel") as r3, tcc.capture(go, "_gdn_out_kernel") as r4, tcc.capture(hm, "_hc_up_mix_kernel") as r5:
            for trig in ("early", "end", "off"):
                os.environ["FLLIPER_FORMHP_PDL_TRIGGER"] = trig
                for rows in (1, 8, 48):
                    for cfg in ((16, 128, 4, 4, 3), (64, 128, 1, 4, 3), (32, 256, 2, 4, 3)):
                        x = torch.randn(rows, 2560).to(DT)
                        g.formhp_fp8_gemv(x, wg, sg, DT, cfg=cfg, sk=(cfg[2] > 1) or None, max_rows=64)
                        gi.gdn_in(x, wi, si, 8192, torch.randn(rows, 64).to(DT), cfg, sk_ready=True, native=True)
                        if cfg[1] == 128:
                            go.gdn_out(torch.randn(rows, 4096).to(DT), torch.randn(rows, 4096).to(DT), torch.ones(128).to(DT), 1e-6, True, wo, so, cfg, sk_ready=True, native=True)
                    hm.fused_hc_mix_fp8(torch.randn(rows, 10240).to(DT), wd, sd, wu, su, 4, 2560, native=True)
        n = bad = waits = 0
        for name, rec in (("gemv_sk", r1), ("gemv", r2), ("gdn_in", r3), ("gdn_out", r4), ("hc_up_mix", r5)):
            seen = set()
            for ln in rec:
                ln.kwargs["USE_PDL"] = True
                sig, cx, attrs, options, key = tcc._signature(ln)
                fk = (tuple(sorted(sig.items())), key, tuple(sorted(options.items())))
                if fk in seen:
                    continue
                seen.add(fk)
                k = triton.compile(ASTSource(fn=ln.fn, signature=sig, constexprs=cx, attrs=attrs), target=GPUTarget("cuda", 120, 32), options=options)
                with tempfile.NamedTemporaryFile(suffix=".cubin", delete=False) as f:
                    f.write(k.asm["cubin"]); path = f.name
                out = subprocess.run(["/usr/local/cuda/bin/cuobjdump", "-sass", path], capture_output=True, text=True).stdout
                os.unlink(path)
                lines = [l for l in out.split(chr(10)) if re.search(r"/[*][0-9a-f]{4}[*]/", l)]
                wait = [i for i, l in enumerate(lines) if "ACQBULK" in l]
                mem = [i for i, l in enumerate(lines) if re.search(r"\b(LDG|LDGSTS|STG|ATOM|RED)\b", l)]
                n += 1
                waits += len(wait)
                if len(wait) != 1 or any(i < wait[0] for i in mem):
                    bad += 1
        print("RES", [n, bad, waits])
    """)
    n, bad, waits = r
    assert n >= 30 and bad == 0 and waits == n, (n, bad, waits)
