"""v100 2b:
a prefill pass's GDP delta rule through Basalt's
prompt kernels (jit_kernel/gdp_prompt_basalt, CUDA source csrc/mamba/gdp_prompt_basalt.cuh, Basalt v0.10.0 a4cfc94, MIT). No card here:

  * the COMPILE PROBE: the source load_jit hands the compiler (the copied kernels + our launchers + the tvm-ffi exports) builds with nvcc
    for sm_120 (-O3, ptxas included); for sm_86 it must NOT (the bulk copies / mbarriers are sm_90+: why the path is gated to 9.0+);
  * Basalt's form in torch (gdp_prompt_basalt.prep_reference / scan_reference: a row's dots with the state taken before its steps, the
    steps coupled by k_i . k_j, the read q . s + sum d_j k_j . q) on the rows ``pack_rows`` lays out = the expansion through the FP32 step
    rule delta_rule_torch (outputs and final state; R 1..4, a fresh and a carried state) -- the layouts the kernels read are the mixer's;
  * the boot selftest (gdp_prompt_scan_selftest) holds with that form in place of the kernels and STOPS a wrong one;
  * where the kernels run: GDPMixer.prompt_unfit names the CPU, another key / value width, a card below 9.0, a decay bound that is none, the switch
    (the bound itself runs in the kernels: test_v100_gdp_bound_1225.py);
  * MUTANTS: the step inputs one column off in pack_rows; the decay not applied to the read (scan) -- both caught.
"""
import contextlib
import importlib
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import types
from unittest import mock

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from flliper.jit_kernel import gdp_prompt_basalt as gpb  # noqa: E402
from flliper.srt.models import mistral_large_5 as M  # noqa: E402


# ------------------------------------------------------------------------------------------------- the compile probe (no device)
def _nvcc():
    for c in (shutil.which("nvcc"), os.path.join(os.environ.get("CUDA_HOME", ""), "bin", "nvcc"), "/usr/local/cuda/bin/nvcc"):
        if c and os.path.isfile(c):
            return c
    return None


def _tvm_includes():
    try:
        import tvm_ffi.libinfo as li

        return [li.find_include_path(), li.find_dlpack_include_path()]
    except Exception:  # noqa: BLE001
        return None


class _Stop(Exception):
    pass


def _compile_plan(arch):
    """The kwargs load_jit hands tvm_ffi's load_inline for _jit_gdp_prompt_module at ``arch`` (the f0k probe's way, no device)."""
    import tvm_ffi.cpp as cpp

    from flliper.jit_kernel import utils as ju

    got = {}

    def fake_load_inline(name, **kw):
        got["name"] = name
        got.update(kw)
        raise _Stop()

    fn = getattr(gpb._jit_gdp_prompt_module, "__wrapped__", gpb._jit_gdp_prompt_module)
    with tempfile.TemporaryDirectory(prefix="gdpps-tvm-") as cache, mock.patch.dict(os.environ, {"TVM_FFI_CACHE_DIR": cache}), \
            mock.patch.object(cpp, "load_inline", fake_load_inline), ju.override_jit_cuda_arch(*arch):
        with contextlib.suppress(_Stop):
            fn()
    return got


def _nvcc_build(arch, opt="-O3"):
    plan = _compile_plan(arch)
    assert "cuda_sources" in plan, "load_jit never reached the compiler"
    major, minor = arch
    flags = [f if not re.fullmatch(r"-O\d", f) else opt for f in plan.get("extra_cuda_cflags", [])]
    incs = _tvm_includes() + list(plan.get("extra_include_paths", []))
    with tempfile.TemporaryDirectory(prefix="gdpps-nvcc-") as d:
        cu = pathlib.Path(d) / "cuda.cu"
        cu.write_text("\n".join(plan["cuda_sources"]) + "\n", encoding="utf-8")
        cmd = [_nvcc(), "-c", str(cu), "-o", str(pathlib.Path(d) / "cuda.o"), "-Xcompiler", "-fPIC", f"-arch=sm_{major}{minor}",
               "-Xptxas", "-v"] + flags + ["-I" + str(pathlib.Path(i).resolve()) for i in incs]
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=1200)
    return p, plan


@pytest.mark.skipif(not (_nvcc() and _tvm_includes()), reason="needs nvcc (compile only, no device) and tvm_ffi headers")
def test_the_kernels_build_for_sm120_and_not_for_sm86():
    p, plan = _nvcc_build((12, 0))
    out = p.stdout + p.stderr
    assert p.returncode == 0, f"nvcc sm_120 rc={p.returncode}\n{out[-3000:]}"
    src = "\n".join(plan["cuda_sources"])
    # the plan includes the .cuh by path: the names and the provenance are checked in the file the compiler read
    src += "\n".join(pathlib.Path(f).read_text(encoding="utf-8") for f in re.findall(r'#include "([^"]+gdp_prompt_basalt\.cuh)"', src))
    for name in ("gdp_prep_kernel", "gdp_gram_kernel", "gdp_scan_prompt_kernel", "gdp_prompt_prep", "gdp_prompt_gram", "gdp_prompt_scan",
                 "gdp_conv_prep_rows_bf16_kernel", "gdp_gate_norm_bf16_kernel", "gdp_prompt_conv_prep", "gdp_prompt_gate_norm"):
        assert name in src, name
    assert "Basalt v0.10.0, commit a4cfc94" in src and "MIT License" in src
    assert src.count("ANGEPASST") >= 2 and "ops.cu:293-357" in src and "ops.cu:682-713" in src   # v100 2c: the two adaptations, marked
    # ptxas reports every instantiated kernel; the scan's three-step form must be among them
    print("\n".join(ln for ln in out.splitlines() if "registers" in ln or "Compiling entry" in ln)[:4000])
    p86, _ = _nvcc_build((8, 6), opt="-O0")
    assert p86.returncode != 0, "sm_86 must not build the bulk-copy / mbarrier scan (the path is gated to compute capability 9.0+)"


# ------------------------------------------------------------------------------------------------- Basalt's form = the step rule
H, K, V = 2, gpb.GDP_K, gpb.GDP_V


def _rows(rows, r, seed):
    g = torch.Generator().manual_seed(seed)

    def f32(*shape, sc=1.0):
        return torch.randn(*shape, generator=g, dtype=torch.float32) * sc

    q, k, v = f32(rows, H, K).to(torch.bfloat16), f32(rows, H, r, K).to(torch.bfloat16), f32(rows, H, r, V).to(torch.bfloat16)
    decay, beta_l = f32(rows, H, sc=2.0).to(torch.bfloat16), f32(rows, H * r, sc=2.0).to(torch.bfloat16)
    a_log, dt_bias = f32(H, sc=0.5), f32(H, sc=0.5)
    return q, k, v, decay, beta_l, a_log, dt_bias


def _basalt_form(q, k, v, decay, beta_l, a_log, dt_bias, s0, r):
    rows = q.shape[0]
    mixed = torch.cat((q.reshape(rows, -1), k.reshape(rows, -1), v.reshape(rows, -1)), dim=-1)
    conv, ab = gpb.pack_rows(mixed, decay, beta_l, H, r)
    s = s0.clone()
    gpb.prep_reference(conv, ab, a_log, dt_bias, H, r)
    return gpb.scan_reference(conv, ab, s, H, r), s


def _step_rule(q, k, v, decay, beta_l, a_log, dt_bias, s0, r):
    rows = q.shape[0]
    g = -torch.exp(a_log) * torch.nn.functional.softplus(decay.float() + dt_bias)
    b = torch.sigmoid(beta_l.float()).reshape(rows, H, r)
    o, s = M.delta_rule_torch(*M.gdp_expand(q, k, v, g, b), s0)
    return o.unflatten(0, (rows, r))[:, -1].reshape(rows, H * V), s


@pytest.mark.parametrize("r", [1, 2, 3, 4])
def test_basalts_form_on_the_packed_rows_is_the_step_rule(r):
    q, k, v, decay, beta_l, a_log, dt_bias = _rows(20, r, seed=r)
    for s0 in (torch.zeros(H, V, K), torch.randn(H, V, K, generator=torch.Generator().manual_seed(9)) * 0.05):
        oa, sa = _basalt_form(q, k, v, decay, beta_l, a_log, dt_bias, s0, r)
        oc, sc = _step_rule(q, k, v, decay, beta_l, a_log, dt_bias, s0, r)
        assert M._rel_floor(oa, oc) < 1e-5 and M._rel_floor(sa, sc) < 1e-5, (r, M._rel_floor(oa, oc), M._rel_floor(sa, sc))


def test_mutant_step_inputs_one_column_off_is_caught(monkeypatch):
    real = gpb.pack_rows

    def off(mixed, decay, beta_l, heads, n):
        conv, ab = real(mixed, decay, beta_l, heads, n)
        ab[:, heads: heads * (1 + n)] = torch.roll(ab[:, heads: heads * (1 + n)].clone(), 1, dims=-1)
        return conv, ab

    monkeypatch.setattr(gpb, "pack_rows", off)
    q, k, v, decay, beta_l, a_log, dt_bias = _rows(20, 3, seed=3)
    s0 = torch.zeros(H, V, K)
    oa, _ = _basalt_form(q, k, v, decay, beta_l, a_log, dt_bias, s0, 3)
    oc, _ = _step_rule(q, k, v, decay, beta_l, a_log, dt_bias, s0, 3)
    assert M._rel_floor(oa, oc) > 1e-3, "the comparison must see the shifted step inputs"


# ------------------------------------------------------------------------------------------------- the boot selftest
def _stub(r=3):
    g = torch.Generator().manual_seed(5)
    return types.SimpleNamespace(h=H, kd=K, vd=V, r=r, A_log=torch.randn(H, generator=g) * 0.5, dt_bias=torch.randn(H, generator=g) * 0.5)


def _torch_scan(conv, ab, a_log, dt_bias, state, heads, n):
    gpb.prep_reference(conv, ab, a_log, dt_bias, heads, n)
    return gpb.scan_reference(conv, ab, state, heads, n)


def test_the_selftest_holds_the_form_and_stops_a_wrong_kernel():
    txt = M.gdp_prompt_scan_selftest(_stub(), "cpu", rows=24, scan=_torch_scan)
    assert "against the FP32 step rule" in txt and "not on this device" in txt, txt

    def no_decay_on_the_read(conv, ab, a_log, dt_bias, state, heads, n):        # MUTANT: the read misses the row's decay
        gpb.prep_reference(conv, ab, a_log, dt_bias, heads, n)
        ab[:, :heads] = 1.0
        return gpb.scan_reference(conv, ab, state, heads, n)

    with pytest.raises(RuntimeError, match="GDP-PROMPT-SCAN SELFTEST"):
        M.gdp_prompt_scan_selftest(_stub(), "cpu", rows=24, scan=no_decay_on_the_read)


# ------------------------------------------------------------------------------------------------- where the kernels run
def test_the_boot_failure_of_ae1416a283_now_names_flas_distance():
    # 21.12.2026 on the card: the prompt kernels within the contract, today's expansion + fla 1.30e-01 away -> the boot stopped.
    # fla is no bound for the exact kernels: its distance to the step rule is measured and named; only an inconsistent triangle stops.
    def fla_off(q, k, v, g, b, s0):                                          # today's path ~bf16 chunk states: the step rule + an error
        o, s = M.delta_rule_torch(q, k, v, g, b, s0)
        gen = torch.Generator().manual_seed(11)
        return o + 0.05 * o.abs().mean() * torch.randn(o.shape, generator=gen), s + 0.05 * s.abs().mean() * torch.randn(s.shape, generator=gen)

    txt = M.gdp_prompt_scan_selftest(_stub(), "cpu", rows=24, scan=_torch_scan, fla=fla_off)
    m = re.search(r"today's expansion \+ fla against the step rule: outputs ([0-9.e+-]+)", txt)
    assert m and float(m.group(1)) > M.PROMPT_SCAN_TOL, txt                 # fla's own distance, named
    assert "within fla's distance + theirs" in txt, txt


def _num(pattern, txt):
    m = re.search(pattern, txt)
    assert m, (pattern, txt)
    return float(m.group(1))


def test_the_boot_failure_of_715916038a_the_triangle_on_one_denominator():
    # 21.12.2026 on the card (the second 2b boot): the kernels 1.15e-05 from the step rule, today's expansion + fla 1.15e-01 --
    # 11.5 % BELOW the exact values in magnitude -- and Basalt's rel_err kernels <-> fla ON FLA's MAGNITUDE 1.30e-01 > 1.15e-01 + 1.15e-05 +
    # 1e-02 -> 2b-fix's triangle stopped the boot. The same numbers here: on ONE denominator (the step rule's) the triangle holds per
    # element and the selftest passes; the old comparison (Basalt's number against the two legs) would still stop.
    def kernels_1e5(conv, ab, a_log, dt_bias, state, heads, n):              # the exact form, 1.15e-05 off (the card's figure)
        return _torch_scan(conv, ab, a_log, dt_bias, state, heads, n) * (1.0 + 1.15e-5)

    def fla_low(q, k, v, g, b, s0):                                          # fla 11.5 % below the step rule in magnitude
        o, s = M.delta_rule_torch(q, k, v, g, b, s0)
        return o * 0.885, s

    txt = M.gdp_prompt_scan_selftest(_stub(), "cpu", rows=24, scan=kernels_1e5, fla=fla_low)   # passes: no stop
    e_o = _num(r"against the FP32 step rule outputs ([0-9.e+-]+)", txt)
    e_bo = _num(r"today's expansion \+ fla against the step rule: outputs ([0-9.e+-]+)", txt)
    e_ab_c = _num(r"the prompt kernels against fla: outputs ([0-9.e+-]+) on the step rule's magnitude", txt)
    e_ab = _num(r"([0-9.e+-]+) on fla's \(Basalt's rel_err\)", txt)
    assert 5e-6 <= e_o <= 1.2e-5 and e_bo > 10 * M.PROMPT_SCAN_TOL, txt     # the kernels ~1e-5, fla far off: named
    assert e_ab > e_bo and e_ab_c <= e_bo + e_o + 1e-3, txt                  # Basalt's number on fla's magnitude is the larger one
                                                                             # (1e-3: the line prints two digits)
    # (the card's exact figures against 2b-fix's comparison: test_rel_on_holds_the_triangle_where_rel_floor_does_not)

    # the contract still stops a wrong kernel with the same fla beside it
    def no_decay_on_the_read(conv, ab, a_log, dt_bias, state, heads, n):
        gpb.prep_reference(conv, ab, a_log, dt_bias, heads, n)
        ab[:, :heads] = 1.0
        return gpb.scan_reference(conv, ab, state, heads, n)

    with pytest.raises(RuntimeError, match="against the FP32 step rule"):
        M.gdp_prompt_scan_selftest(_stub(), "cpu", rows=24, scan=no_decay_on_the_read, fla=fla_low)


def test_rel_on_holds_the_triangle_where_rel_floor_does_not():
    # the card's figures (715916038a): kernels 1.15e-05, fla 1.15e-01 below the exact values, Basalt's rel_err on fla's
    # magnitude 1.30e-01 -> 2b-fix's comparison 1.30e-01 > 1.15e-01 + 1.15e-05 + 1e-02 stopped the boot; on one denominator it holds
    g = torch.Generator().manual_seed(9)
    c = torch.randn(1000, generator=g) * 4.0                                 # the exact values (|c| >> the floor, as on the card)
    b = c * 0.885                                                            # 11.5 % below in magnitude
    a = c * (1.0 + 1.15e-5)
    e_o, e_bo, e_ab = M._rel_floor(a, c), M._rel_floor(b, c), M._rel_floor(a, b)
    assert e_o == pytest.approx(1.15e-5, rel=0.02) and e_bo == pytest.approx(0.115, rel=0.01) and e_ab == pytest.approx(0.130, rel=0.01)
    assert e_ab > e_bo + e_o + M.PROMPT_SCAN_SLACK                           # two denominators: 2b-fix's stop, reproduced
    assert M._rel_on(a, b, c) <= e_o + e_bo + 1e-7                            # one denominator: the triangle per element
    assert M._rel_floor(a.double(), c.double()) == pytest.approx(e_o, rel=1e-3)


def test_prompt_unfit_names_why(monkeypatch):
    monkeypatch.delenv("FLLIPER_ML5_GDP_PROMPT_SCAN", raising=False)
    assert M.gdp_prompt_scan_on(), "on by default"
    assert "CUDA only" in gpb.unfit(torch.device("cpu"), K, V, 3)
    assert gpb.unfit(torch.device("cpu"), K, 128, 3) is not None
    m = M.GDPMixer.__new__(M.GDPMixer)
    torch.nn.Module.__init__(m)
    m.lower, m.kd, m.vd, m.r = None, K, V, 3
    assert "CUDA only" in m.prompt_unfit(torch.device("cpu"))
    m.lower = -5.0
    assert "CUDA only" in m.prompt_unfit(torch.device("cpu")), "a bound is no reason: the kernels hold it"
    m.lower = 5.0
    assert "lower bound 5.0, no negative number" in m.prompt_unfit(torch.device("cpu"))
    monkeypatch.setenv("FLLIPER_ML5_GDP_PROMPT_SCAN", "0")
    assert not M.gdp_prompt_scan_on() and "=0" in m.prompt_unfit(torch.device("cpu"))
    # a card below 9.0 (the 3080) keeps the expansion + fla
    with mock.patch.object(torch.cuda, "get_device_capability", lambda device=None: (8, 6)):
        assert "9.0" in gpb.unfit(torch.device("cuda", 0), K, V, 3)
    with mock.patch.object(torch.cuda, "get_device_capability", lambda device=None: (12, 0)):
        assert gpb.unfit(torch.device("cuda", 0), K, V, 3) is None
