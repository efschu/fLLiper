# SPDX-License-Identifier: Apache-2.0
"""formhp-bf16pdl-1104 (D3-2a, Paketplan v8 §4 D3): programmatic dependent launch for the BF16 GEMV of the BF16-dense Form B host.

230br (04.11.): every FORMHP-DENSECLOCK line says ``pdl=unvalidated`` -- the PDL stage (formhp-pdldense-1029) only knows the W8A16 kernels, none of which
runs on a BF16-dense model, so no dense node carried the attribute. Pinned here (CPU only; the card's part is FORMHP-PDL-SELFTEST BF16 at boot):
(1) the kernel text: in ``_bf16_gemv_kernel`` the clobbering ``_pdl_wait()`` (weight prefetch ahead of it) stands before the first load / store /
    atomic, the early hint after the main loop and before every store, the end hint last (a mutant with the wait below the first load is caught);
(2) sm_120 (no GPU, subprocess): PTX order prefetch.global.L2 < griddepcontrol.wait < first ld/st/atom; every candidate tile (wide and narrow)
    compiles with USE_PDL; SASS (cuobjdump, when installed): ACQBULK before every LDG / STG / ATOM / RED;
(3) plumbing: USE_PDL only when compiled in (capability >= 9, not interpreted, switches on); the attribute only after the BF16 verdict and the tile's
    grading; race candidates launch plain inside ``tuning``;
(4) the BF16 family is its own: a BF16 launch grades the BF16 chain (never the W8A16 chain) and vice versa; a BF16 FAIL / failed BF16 tile switches
    only the BF16 family off; a capture before the verdict stays plain and warns once; FLLIPER_FORMHP_PDL_BF16=0 or FLLIPER_FORMHP_PDL_DENSE=0 = no
    attribute, no self-test, USE_PDL off; default on;
(5) instruments: DENSECLOCK's ``pdl=`` names ``on-bf16`` / ``off-bf16`` when only the BF16 family is graded; FEATURE-EFFECT ``bf16-pdl``.
"""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=400, suite="base-a-test-cpu")

import ast
import inspect
import logging
import os
import subprocess
import sys
import textwrap

import pytest
import torch

_PY = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "python"))
_MEM = ("load", "store", "atomic_add", "atomic_cas", "atomic_xchg")


def _kernel():
    from flliper.srt.layers.quantization import formhp_bf16_gemv as bg

    return bg._bf16_gemv_kernel


def _body(fn):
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
    return [c for _l, _c, c in sorted(out)]


def _check_rule(body):
    iw = next((i for i, st in enumerate(body) if "_pdl_wait" in _calls(st)), None)
    assert iw is not None
    wait_if = body[iw]
    assert isinstance(wait_if, ast.If) and wait_if.test.id == "USE_PDL"
    assert "gdc_wait" not in [c for st in body for c in _calls(st)]
    assert [c for c in _calls(wait_if) if c in ("_pdl_prefetch_rows", "_pdl_wait")] == ["_pdl_prefetch_rows", "_pdl_wait"]
    for st in body[:iw + 1]:
        assert not any(c in _MEM for c in _calls(st)), ("memory access before the wait", ast.dump(st)[:160])
    hints = [i for i, st in enumerate(body) if isinstance(st, ast.If) and "gdc_launch_dependents" in _calls(st)]
    early = [i for i in hints if "TRIG == 1" in ast.unparse(body[i].test)]
    end = [i for i in hints if "TRIG == 2" in ast.unparse(body[i].test)]
    assert len(early) == 1 and len(end) == 1 and len(hints) == 2, hints
    assert end[0] == len(body) - 1
    loops = [i for i, st in enumerate(body) if isinstance(st, ast.For)]
    assert loops and iw < loops[0] and loops[-1] < early[0]
    assert [i for i, st in enumerate(body[:early[0]]) if "store" in _calls(st) or "atomic_add" in _calls(st)] == []


def test_wait_precedes_every_memory_access_and_the_hints_sit_after_the_loop():
    fn = _kernel()
    _check_rule(_body(fn))
    args = [a.arg for a in ast.parse(textwrap.dedent(inspect.getsource(fn.fn))).body[0].args.args]
    assert {"USE_PDL", "PRELOAD", "TRIG"} <= set(args)


def test_mutant_wait_below_the_first_load_is_caught():
    body = list(_body(_kernel()))
    iw = next(i for i, st in enumerate(body) if "_pdl_wait" in _calls(st))
    w = body.pop(iw)
    body.insert(len(body) - 2, w)   # the mutant: the wait after the main loop
    with pytest.raises(AssertionError):
        _check_rule(body)


def _run(code: str, timeout: int = 1700):
    env = {k: v for k, v in os.environ.items() if k != "TRITON_INTERPRET"}
    env.update(CUDA_VISIBLE_DEVICES="", PYTHONPATH=_PY)
    p = subprocess.run([sys.executable, "-c", textwrap.dedent(code)], env=env, capture_output=True, text=True, timeout=timeout)
    out = [ln for ln in p.stdout.splitlines() if ln.startswith("RES ")]
    assert out, p.stdout[-2000:] + p.stderr[-3000:]
    return ast.literal_eval(out[0][4:])


_CAPTURE = """
    import os, re, torch
    from flliper.srt.layers import formhp_pdl as P
    P.compiled_in = lambda: True
    P.launch_kwargs = lambda *a, **k: {"launch_pdl": True}
    from flliper.srt.layers.quantization import formhp_bf16_gemv as bg
    from flliper.test import triton_compile_check as tcc
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    shapes = ((2560, 6144), (16384, 2560), (13312, 2560), (1280, 2560), (2560, 640), (512, 2560))
    seen = set()
    with tcc.capture(bg, "_bf16_gemv_kernel") as rec:
        for (n, k) in shapes:
            w = torch.empty(n, k, dtype=torch.bfloat16)
            for cfg0 in bg.candidates(n, k, 64, 170)[:4]:
                for cfg in (cfg0, bg.narrow_cfg(cfg0)):
                    key = (cfg, k if cfg[3] == 1 else 0, n % cfg[1])
                    if key in seen:
                        continue
                    seen.add(key)
                    rows = 8 if cfg[0] == 16 else 48
                    x = torch.empty(rows, k, dtype=torch.bfloat16)
                    out = torch.empty(rows, n, dtype=torch.bfloat16)
                    bufs = (torch.empty(cfg[3] * cfg[0] * n, dtype=torch.float32), torch.zeros(-(-n // cfg[1]), dtype=torch.int32)) if cfg[3] > 1 else (out, out)
                    bg.launch(x, w, out, cfg, bufs)
    assert all(l.kwargs.get("USE_PDL") is True for l in rec), "launch must compile USE_PDL in when compiled_in()"
"""


def test_ptx_order_prefetch_wait_then_memory_and_every_tile_compiles_for_sm120_with_pdl():
    r = _run(_CAPTURE + """
    bad = []
    order_bad = 0
    for ln in rec:
        sig, cx, attrs, options, key = tcc._signature(ln)
        try:
            k = triton.compile(ASTSource(fn=ln.fn, signature=sig, constexprs=cx, attrs=attrs), target=GPUTarget("cuda", 120, 32), options=options)
        except Exception as e:
            bad.append(str(e)[:120]); continue
        lines = k.asm["ptx"].split(chr(10))
        wait = [i for i, l in enumerate(lines) if "griddepcontrol.wait" in l]
        pf = [i for i, l in enumerate(lines) if "prefetch.global.L2" in l]
        mem = [i for i, l in enumerate(lines) if re.search(r"ld\\.global|cp\\.async|st\\.global|atom\\.", l)]
        if not (len(wait) == 1 and pf and max(pf) < wait[0] and mem and min(mem) > wait[0]):
            order_bad += 1
    print("RES", [len(rec), order_bad, bad[:3]])
    """)
    n, order_bad, bad = r
    assert n >= 10 and order_bad == 0 and bad == [], r


def test_sass_has_no_global_memory_access_before_the_wait():
    if not os.path.exists("/usr/local/cuda/bin/cuobjdump"):
        pytest.skip("cuobjdump not installed")
    r = _run(_CAPTURE + """
    import subprocess, tempfile
    n = bad = 0
    for ln in rec:
        sig, cx, attrs, options, key = tcc._signature(ln)
        k = triton.compile(ASTSource(fn=ln.fn, signature=sig, constexprs=cx, attrs=attrs), target=GPUTarget("cuda", 120, 32), options=options)
        with tempfile.NamedTemporaryFile(suffix=".cubin", delete=False) as f:
            f.write(k.asm["cubin"]); path = f.name
        out = subprocess.run(["/usr/local/cuda/bin/cuobjdump", "-sass", path], capture_output=True, text=True).stdout
        os.unlink(path)
        lines = [l for l in out.split(chr(10)) if re.search(r"/[*][0-9a-f]{4}[*]/", l)]
        wait = [i for i, l in enumerate(lines) if "ACQBULK" in l]
        mem = [i for i, l in enumerate(lines) if re.search(r"\\b(LDG|LDGSTS|STG|ATOM|RED)\\b", l)]
        n += 1
        if len(wait) != 1 or any(i < wait[0] for i in mem):
            bad += 1
    print("RES", [n, bad])
    """)
    n, bad = r
    assert n >= 10 and bad == 0, r


@pytest.fixture
def pdl(monkeypatch):
    from flliper.srt.layers import formhp_pdl as P

    P.reset_for_tests()
    monkeypatch.setenv("FLLIPER_FORMHP_PDL_DENSE", "1")
    monkeypatch.delenv("FLLIPER_FORMHP_PDL_BF16", raising=False)
    monkeypatch.delenv("TRITON_INTERPRET", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_PDL_TRIGGER", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_PDL_KINDS", raising=False)
    monkeypatch.setattr(P, "device_has_pdl", lambda device=None: True)
    monkeypatch.setattr(P, "_capturing", lambda: False)
    yield P
    P.reset_for_tests()


CFG = (64, 32, 128, 2, 4, 4)
SHAPE = (8, 2560, 6144)


def test_bf16_launch_grades_the_bf16_chain_only_and_arms_after_the_tile(pdl, monkeypatch):
    P = pdl
    seen = []
    monkeypatch.setattr(P, "run_selftest", lambda dev, **kw: pytest.fail("a BF16 launch must not grade the W8A16 chain"))
    monkeypatch.setattr(P, "run_selftest_bf16", lambda dev, **kw: (seen.append("chain"), (True, "bf16 chain ok"))[1])
    monkeypatch.setattr(P, "run_tile_selftest", lambda dev, key, **kw: (seen.append(key), (True, "tile ok"))[1])
    monkeypatch.setattr(P.torch, "device", lambda *a, **k: "cuda")
    assert P.bf16_switch_on() and P.state() == "unvalidated"
    assert P.launch_kwargs("bf16_gemv", CFG, SHAPE) == {"launch_pdl": True}
    assert seen == ["chain", ("bf16_gemv", CFG, 2560, 6144, 16)]
    assert P.launch_kwargs("bf16_gemv", CFG, SHAPE) == {"launch_pdl": True} and len(seen) == 2   # graded once
    assert P.state() == "on-bf16" and P.verdict()[0] is None and P.verdict_bf16()[0] is True
    with P.tuning():
        assert P.launch_kwargs("bf16_gemv", (64, 16, 128, 1, 4, 4), SHAPE) == {}                 # a race candidate: plain, ungraded
    assert len(seen) == 2


def test_w8a16_launch_never_grades_the_bf16_chain(pdl, monkeypatch):
    P = pdl
    monkeypatch.setattr(P, "run_selftest", lambda dev, **kw: (True, "fp8 chain ok"))
    monkeypatch.setattr(P, "run_selftest_bf16", lambda dev, **kw: pytest.fail("an fp8 launch must not grade the BF16 chain"))
    assert P.launch_kwargs() == {"launch_pdl": True} and P.verdict_bf16()[0] is None and P.state() == "on"


def test_bf16_fail_switches_only_the_bf16_family_off(pdl, monkeypatch, caplog):
    P = pdl
    monkeypatch.setattr(P, "run_selftest", lambda dev, **kw: (True, "fp8 chain ok"))
    monkeypatch.setattr(P, "run_selftest_bf16", lambda dev, **kw: (False, "rows=8 replay 3: output differs from the plain launch (5 of 20480 words)"))
    with caplog.at_level(logging.INFO):
        assert P.launch_kwargs("bf16_gemv", CFG, SHAPE) == {}
    msgs = [r.getMessage() for r in caplog.records if "BF16 FAILED" in r.getMessage()]
    assert msgs and "-> OFF for the BF16 GEMV" in msgs[0] and "differs" in msgs[0]
    assert P.state() == "off-bf16"
    assert P.launch_kwargs() == {"launch_pdl": True} and P.state() == "on"          # the fp8 family is untouched


def test_a_failed_bf16_tile_switches_only_the_bf16_family_off(pdl, monkeypatch, caplog):
    P = pdl
    monkeypatch.setattr(P, "run_selftest", lambda dev, **kw: (True, "fp8 chain ok"))
    monkeypatch.setattr(P, "run_selftest_bf16", lambda dev, **kw: (True, "bf16 chain ok"))
    monkeypatch.setattr(P.torch, "device", lambda *a, **k: "cuda")
    monkeypatch.setattr(P, "run_tile_selftest", lambda dev, key, **kw: (False, "replay 2: output differs from the plain launch (1 of 20480 words)"))
    assert P.launch_kwargs() == {"launch_pdl": True}
    with caplog.at_level(logging.INFO):
        assert P.launch_kwargs("bf16_gemv", CFG, SHAPE) == {}
    assert [r for r in caplog.records if "TILE FAILED" in r.getMessage() and "BF16 GEMV" in r.getMessage()]
    assert P.verdict_bf16()[0] is False and P.verdict()[0] is True
    assert P.launch_kwargs("bf16_gemv", (64, 16, 128, 1, 4, 4), SHAPE) == {}
    monkeypatch.setattr(P, "run_tile_selftest", lambda dev, key, **kw: (True, "ok"))
    assert P.launch_kwargs("gemv", (64, 128, 1, 4, 3), (8, 2560, 2560)) == {"launch_pdl": True}


def test_capture_before_the_bf16_verdict_stays_plain_and_warns_once(pdl, monkeypatch, caplog):
    P = pdl
    monkeypatch.setattr(P, "_capturing", lambda: True)
    monkeypatch.setattr(P, "run_selftest_bf16", lambda dev, **kw: pytest.fail("a capture must not run the self-test"))
    with caplog.at_level(logging.WARNING):
        assert P.launch_kwargs("bf16_gemv", CFG, SHAPE) == {} and P.launch_kwargs("bf16_gemv", CFG, SHAPE) == {}
    assert len([r for r in caplog.records if "(BF16) not armed in this capture" in r.getMessage()]) == 1


def test_switches_default_on_and_off_means_old_kernel(pdl, monkeypatch):
    P = pdl
    from flliper.srt.layers.quantization import formhp_bf16_gemv as bg

    assert P.bf16_switch_on() and bg.pdl_on()
    monkeypatch.setattr(P, "run_selftest_bf16", lambda dev, **kw: pytest.fail("the switch is off"))
    monkeypatch.setenv("FLLIPER_FORMHP_PDL_BF16", "0")
    assert not P.bf16_switch_on() and P.launch_kwargs("bf16_gemv", CFG, SHAPE) == {}
    monkeypatch.setenv("FLLIPER_FORMHP_PDL_BF16", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_PDL_DENSE", "0")
    assert not P.bf16_switch_on() and P.launch_kwargs("bf16_gemv", CFG, SHAPE) == {}


def _rec_launch(monkeypatch, bg):
    seen = []

    class Rec:
        def __getitem__(self, grid):
            return lambda *a, **kw: seen.append(kw)

    monkeypatch.setattr(bg, "_bf16_gemv_kernel", Rec())
    return seen


def test_launch_compiles_use_pdl_in_only_with_the_switches_and_capability(pdl, monkeypatch):
    P = pdl
    from flliper.srt.layers.quantization import formhp_bf16_gemv as bg

    seen = _rec_launch(monkeypatch, bg)
    asked = []
    monkeypatch.setattr(P, "launch_kwargs", lambda kind=None, cfg=None, shape=None: asked.append((kind, cfg, shape)) or {"launch_pdl": True})
    x, w, out = torch.zeros(8, 6144, dtype=torch.bfloat16), torch.zeros(2560, 6144, dtype=torch.bfloat16), torch.zeros(8, 2560, dtype=torch.bfloat16)
    bufs = (torch.empty(0), torch.empty(0))
    bg.launch(x, w, out, CFG, bufs)
    assert seen[-1]["USE_PDL"] is True and seen[-1]["launch_pdl"] is True and asked == [("bf16_gemv", CFG, SHAPE)]
    assert seen[-1]["TRIG"] == 1 and seen[-1]["PRELOAD"] is True
    monkeypatch.setenv("TRITON_INTERPRET", "1")
    bg.launch(x, w, out, CFG, bufs)
    assert seen[-1]["USE_PDL"] is False and "launch_pdl" not in seen[-1] and len(asked) == 1    # interpreter: the kernel of before
    monkeypatch.delenv("TRITON_INTERPRET")
    monkeypatch.setattr(P, "device_has_pdl", lambda device=None: False)
    bg.launch(x, w, out, CFG, bufs)
    assert seen[-1]["USE_PDL"] is False and "launch_pdl" not in seen[-1]                         # the sm_86 3080s
    monkeypatch.setattr(P, "device_has_pdl", lambda device=None: True)
    monkeypatch.setenv("FLLIPER_FORMHP_PDL_BF16", "0")
    bg.launch(x, w, out, CFG, bufs)
    assert seen[-1]["USE_PDL"] is False and "launch_pdl" not in seen[-1]


def test_race_candidates_launch_plain_inside_tuning(pdl, monkeypatch):
    P = pdl
    from flliper.srt.layers.quantization import formhp_bf16_gemv as bg

    bg.reset()
    depth = []
    monkeypatch.setattr(bg, "launch", lambda x, w, out, cfg, bufs: (depth.append(P._tuning_depth[0]), out.copy_((x.float() @ w.float().t()).to(out.dtype))))
    monkeypatch.setattr(bg, "candidates", lambda n, k, bm, sm: [(64, 32, 128, 1, 4, 4)])
    seq = [100.0, 100.0, 40.0, 40.0]
    timer = lambda fn: (fn(), seq.pop(0))[1]  # noqa: E731
    w = (torch.randn(64, 256) * 0.05).to(torch.bfloat16)
    got = bg.decide(64, 256, (64, 64, (8, 48)), w, torch.device("cpu"), timer=timer, sm_count=4)
    assert got is not None and depth and all(d >= 1 for d in depth) and P._tuning_depth[0] == 0


def test_smem_estimate_and_tile_key_of_the_bf16_family(pdl):
    P = pdl
    assert P.smem_estimate("bf16_gemv", (64, 32, 128, 2, 4, 4), 8) == 3 * (64 * 128 + 128 * 32) * 2
    assert P.smem_estimate("bf16_gemv", (16, 64, 256, 1, 8, 4), 8) == 3 * (16 * 256 + 256 * 64) * 2
    assert P._tile_key("bf16_gemv", CFG, SHAPE) == ("bf16_gemv", CFG, 2560, 6144, 16)


def test_denseclock_names_the_bf16_family(pdl, monkeypatch):
    from flliper.srt import formhp_denseclock as dc

    P = pdl
    assert " pdl=unvalidated " in dc.format_line(0, [], 0, 0, [2, 3], ["gdn"])
    monkeypatch.setattr(P, "run_selftest_bf16", lambda dev, **kw: (True, "ok"))
    monkeypatch.setattr(P.torch, "device", lambda *a, **k: "cuda")
    monkeypatch.setattr(P, "run_tile_selftest", lambda dev, key, **kw: (True, "ok"))
    P.launch_kwargs("bf16_gemv", CFG, SHAPE)
    assert " pdl=on-bf16 " in dc.format_line(0, [], 0, 0, [2, 3], ["gdn"])


def test_feature_effect_bf16_pdl(monkeypatch):
    from flliper.srt import feature_effect as fe
    from flliper.srt import feature_effect_lines as fel

    monkeypatch.setattr(fe, "on", lambda: True)
    monkeypatch.setitem(fe._STATE, "t0", None)
    old = fe._FEATURES.pop(fel.BPDL, None)
    try:
        fel.bf16_pdl(True, 50.0, 44.0, 3, "ok")
        f = fe._FEATURES[fel.BPDL]
        assert f.samples["metric"] == [0.88] and f.counters == {"ok": 1.0}
        ev = fe.evaluate(f, 60.0)
        assert ev["verdict"] == "OK" and "plain_us=50" in ev["extra"]
        fel.bf16_pdl(False, None, None, 0, "differs")
        assert fe.evaluate(f, 60.0)["verdict"] == "HARM"
    finally:
        fe._FEATURES.pop(fel.BPDL, None)
        if old is not None:
            fe._FEATURES[fel.BPDL] = old


# ---------------------------------------------------------------------------------------------------------------------------------------------
# review SOLL (§4): the BF16 self-test captures as a gate writer and books its card bytes
# ---------------------------------------------------------------------------------------------------------------------------------------------
def _bf16_capture_lines(P):
    """(func, line) for every ``torch.cuda.graph(`` inside the BF16 self-test functions."""
    out = []
    for fn in (P.run_selftest_bf16, P._run_tile_selftest_bf16):
        src, _base = inspect.getsourcelines(fn)
        out += [(fn.__name__, ln) for ln in src if "torch.cuda.graph(" in ln]
    return out


def test_every_bf16_selftest_capture_takes_the_gate(pdl):
    """d3-review §4: an unguarded capture falls to a foreign thread's synchronize (capgate finding 03.11.) -- the BF16 family then stays off
    quietly. Every capture the BF16 self-test opens must sit on ``_gated_capture`` (the CXXLOOP writer pattern)."""
    P = pdl
    caps = _bf16_capture_lines(P)
    assert len(caps) >= 3, caps  # chain, timing, tile
    for fn, ln in caps:
        assert "_gated_capture(" in ln, (fn, ln.strip())


def test_gated_capture_takes_and_releases_the_writer_on_both_paths(pdl, monkeypatch):
    import threading

    from flliper.srt import formhp_capture_gate as cg

    P = pdl
    monkeypatch.setattr(cg, "install_foreign_guard", lambda *a, **k: ())
    assert cg.gate_on()
    with P._gated_capture("t"):
        assert cg.CAPTURE_GATE._writer == threading.get_ident()
    assert cg.CAPTURE_GATE._writer is None
    with pytest.raises(RuntimeError):
        with P._gated_capture("t"):
            raise RuntimeError("aborted capture")
    assert cg.CAPTURE_GATE._writer is None  # released on the error path too


def test_the_gate_drains_a_foreign_call_before_the_selftest_capture(pdl, monkeypatch):
    """The point of taking the gate: a foreign capture-unsafe call in flight runs to its end BEFORE the recording begins."""
    import threading

    from flliper.srt import formhp_capture_gate as cg

    P = pdl
    monkeypatch.setattr(cg, "install_foreign_guard", lambda *a, **k: ())
    entered = threading.Event()

    def capturer():
        with P._gated_capture("t"):
            entered.set()

    with cg.CAPTURE_GATE.foreign("other-thread sync"):
        t = threading.Thread(target=capturer)
        t.start()
        assert not entered.wait(0.15), "the capture took the gate while a foreign call was still in flight"
    t.join(2.0)
    assert entered.is_set() and not t.is_alive()


def test_gate_busy_leaves_the_bf16_verdict_ungraded_and_says_why(pdl, monkeypatch, caplog):
    """§4's second half: a busy gate is not a failed grade -- the verdict stays ungraded (the next eager BF16 GEMV retries) and one line names
    the reason; BF16 launches keep plain in the meantime."""
    from flliper.srt import formhp_capture_gate as cg

    P = pdl
    monkeypatch.setattr(P.torch, "device", lambda *a, **k: "cuda")
    monkeypatch.setattr(P, "run_selftest", lambda dev, **kw: (True, "fp8 chain ok"))
    monkeypatch.setattr(P, "run_tile_selftest", lambda dev, key, **kw: (True, "tile ok"))

    def busy(dev, **kw):
        raise cg.GateBusy("capture gate: 1 foreign CUDA call(s) still in flight after 2.0 s")

    monkeypatch.setattr(P, "run_selftest_bf16", busy)
    with caplog.at_level(logging.INFO):
        assert P.launch_kwargs("bf16_gemv", CFG, SHAPE) == {}
    assert P.verdict_bf16()[0] is None and P._bf16_verdict is None
    lines = [r.getMessage() for r in caplog.records if "NOT GRADED" in r.getMessage()]
    assert len(lines) == 1 and "capture gate" in lines[0], lines
    # and the retry happens: the NEXT eager BF16 launch grades again
    monkeypatch.setattr(P, "run_selftest_bf16", lambda dev, **kw: (True, "bf16 chain ok"))
    assert P.launch_kwargs("bf16_gemv", CFG, SHAPE) == {"launch_pdl": True}


def test_the_bf16_selftest_books_its_card_bytes_in_the_ledger(pdl, monkeypatch):
    """§3: the test is not pinned to a pre-READY phase (it runs at the FIRST eager BF16 GEMV launch, possibly while serving) -- so the ledger
    carries its card bytes while it runs and the scope is dropped when it ends."""
    import flliper.srt.formhp_vram_ledger as vl

    P = pdl
    monkeypatch.setattr(P.torch, "device", lambda *a, **k: "cuda")
    monkeypatch.setattr(P, "run_selftest", lambda dev, **kw: (True, "fp8 chain ok"))
    monkeypatch.setattr(P, "run_tile_selftest", lambda dev, key, **kw: (True, "tile ok"))
    calls = []
    monkeypatch.setattr(vl, "hold", lambda name, mib, **kw: calls.append((name, float(mib))))
    during = {}

    def fake_run(dev, **kw):
        during["calls"] = list(calls)
        return True, "chain ok"

    monkeypatch.setattr(P, "run_selftest_bf16", fake_run)
    assert P.launch_kwargs("bf16_gemv", CFG, SHAPE) == {"launch_pdl": True}
    assert during["calls"] and during["calls"][0][0] == "pdl bf16 selftest", during
    booked = during["calls"][0][1]
    assert 52.4 <= booked <= 128.0, booked  # covers the 52.4 MiB of weights the review measured, with headroom -- no pauschal seed
    assert ("pdl bf16 selftest", 0.0) in calls, calls  # dropped again when the test ends


def test_the_reserve_covers_the_measured_weight_bytes(pdl):
    """The figure's own physics: _ChainBf16's three bf16 weights are 52.4 MiB (d3-review §3); the booking must sit over that and under a
    quarter of the plan line (it is a transient, not a standing pool)."""
    P = pdl
    hs, n1 = P._ChainBf16.HS, P._ChainBf16.N1
    weights_mib = 2.0 * (n1 * hs + hs * n1 + hs * hs) / (1 << 20)
    assert abs(weights_mib - 52.5) < 0.5, weights_mib
    booked = P._selftest_reserve_mib()
    assert weights_mib <= booked <= 128.0, booked
