# SPDX-License-Identifier: Apache-2.0
"""qwen-uebertrag-1223 (FORMHP-HC-DOWN): the hyper-connection read of a prompt pass and the mixer's down product as one kernel (jit_kernel/hc_prompt_down).

No card here: the kernels' own PTX, built by nvcc for sm_120, runs in flliper.test.ptx_emulator, at the model's shape (N 2560, rank 320) and at a small one, against the float64 form that rounds where
the kernel rounds -- rows off and on the 16-row grid, tiles cut between blocks, more and fewer blocks than work, with and without a half to write, in place; nothing outside the operands is touched.
Behind it the up product of hc_prompt_basalt, by the tolerance contract and beside today's chain. MUTANTS of the source are caught."""
from __future__ import annotations

import functools
import logging
import os
import pathlib
import re
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.jit_kernel import hc_prompt_basalt as K  # noqa: E402
from flliper.jit_kernel import hc_prompt_down as KD  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import test_formhp_qwen_hc_prompt_1223 as H  # noqa: E402  -- the PTX build and the runner of the sister kernels
import test_formhp_qwen_hc_prompt_read_1223 as R  # noqa: E402  -- the REAL GatedResidual on the CPU, the kernels' PTX on the tensors' own memory

from flliper.srt.layers import hc_read_fused as hr  # noqa: E402
from flliper.srt.layers import hc_read_prompt as P  # noqa: E402

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=300, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass

SMALL, MODEL, EPS, needs_nvcc = H.SMALL, H.MODEL, H.EPS, H.needs_nvcc


def _build(shape, mode, change=None, arch=(12, 0)):
    """H._build for this module's source."""
    import contextlib
    import subprocess
    import tempfile
    from unittest import mock

    import tvm_ffi.cpp as cpp

    from flliper.jit_kernel import utils as ju

    got = {}

    def fake(name, **kw):
        got.update(kw)
        raise H._Stop()

    fn = getattr(KD._jit_hc_prompt_down_module, "__wrapped__", KD._jit_hc_prompt_down_module)
    with tempfile.TemporaryDirectory(prefix="hcd-") as d:
        with mock.patch.dict(os.environ, {"TVM_FFI_CACHE_DIR": d}), mock.patch.object(cpp, "load_inline", fake), ju.override_jit_cuda_arch(*arch), contextlib.suppress(H._Stop):
            fn(*shape)
        src = "\n".join(got["cuda_sources"]) + "\n"
        if change is not None:
            cuh = pathlib.Path(re.search(r'#include "([^"]+hc_prompt_down\.cuh)"', src).group(1))
            text = cuh.read_text(encoding="utf-8")
            new = change(text)
            assert new != text, "the mutation found nothing to change"
            cu2 = pathlib.Path(d) / "hc_prompt_down.cuh"
            cu2.write_text(new, encoding="utf-8")
            src = src.replace(str(cuh), str(cu2))
        cu, out = pathlib.Path(d) / "cuda.cu", pathlib.Path(d) / "out"
        cu.write_text(src, encoding="utf-8")
        cmd = [H._nvcc(), mode, str(cu), "-o", str(out), "-Xcompiler", "-fPIC", f"-arch=sm_{arch[0]}{arch[1]}"] + (["-Xptxas", "-v"] if mode == "-c" else []) \
            + list(got.get("extra_cuda_cflags", [])) + ["-I" + str(pathlib.Path(i).resolve()) for i in H._tvm_includes() + list(got.get("extra_include_paths", []))]
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=1200)
        assert p.returncode == 0, f"nvcc rc={p.returncode}\n{(p.stdout + p.stderr)[-3000:]}"
        return out.read_text(encoding="utf-8") if mode == "-ptx" else p.stdout + p.stderr


@functools.lru_cache(maxsize=4)
def _ptx(shape):
    return _build(shape, "-ptx")


def _down(ptx, c, sms, write=True, in_place=False, lo_t=torch.bfloat16):
    """Both launches as jit_kernel/hc_prompt_down.down_into makes them -> (x', rs, lo, inj)"""
    rows, d = c["x"].shape
    lr = c["w_down"].shape[0]
    b = {"X": H._in(c["x"]), "BO": H._in(c["bo"]), "INJ": H._in(c["inj"]), "WN": H._in(c["w_norm"]), "WI": H._in(c["w_inject"]), "WD": H._in(c["w_down"]), "x2": H._out((rows, d), torch.bfloat16),
         "rs": H._out((rows, 4), torch.float32), "part": H._out((rows, 4, lr + 4), torch.float32)}
    if in_place:
        b["x2"][: -H.GUARD] = b["X"]
    blocks = min(sms, -(-rows // 16) * 4)
    H._run(ptx, "hc_down_kernelILb%dE" % write, (blocks, 1), 512, ["x2" if in_place else "X", "x2" if write else 0, "BO" if write else 0, "INJ" if write else 0, "WN", "WI", "WD", EPS, "rs", "part",
                                                                rows, blocks], b, dyn=KD.smem_bytes(lr))
    if not write:
        assert (b["x2"] == 0xAB).all()
    assert (b["part"][-H.GUARD:] == 0xAB).all(), "written behind part"
    f = {"PART": b["part"][: -H.GUARD].copy(), "lo": H._out((rows, lr), lo_t), "inj2": H._out((rows, 4), torch.float32)}
    H._run(ptx, "hc_fold_kernelILb%dE" % (lo_t == torch.float16), (-(-rows * (lr // 4 + 1) // 256), 1), 256, ["PART", "lo", "inj2", rows], f)
    return (H._take(b["x2"], (rows, d), torch.bfloat16) if write else c["x"], H._take(b["rs"], (rows, 4), torch.float32), H._take(f["lo"], (rows, lr), lo_t),
            H._take(f["inj2"], (rows, 4), torch.float32))


def _check(got, c, write=True):
    want = KD.down_reference(c["x"], *((c["bo"], c["inj"]) if write else (None, None)), c["w_norm"], c["w_inject"], c["w_down"], EPS)
    ref, _z = K.read_reference(c["x"], c["bo"] if write else None, c["inj"] if write else None, c["w_norm"], c["w_inject"], EPS)       # the sister kernels' own reference says the same
    assert torch.equal(want.x, ref.x) and torch.allclose(want.rs, ref.rs) and torch.allclose(want.inj.float(), ref.inj, rtol=1e-4, atol=1e-5)
    why = KD.judge(want, *got)
    assert not why, why


@needs_nvcc
@pytest.mark.parametrize("rows,sms", [(1, 170), (16, 1), (17, 3), (64, 5), (65, 7), (100, 170), (200, 9), (130, 1)])
def test_the_kernel_reads_scales_and_multiplies(rows, sms):
    """(17, 3): 8 units on 3 blocks -- cut inside a stream's tile and inside the short last tile; (100, 170): a block a unit; (130, 1): one block walks every tile."""
    c = H._case(SMALL, rows, seed=rows)
    _check(_down(_ptx(SMALL), c, sms), c)
    if rows in (17, 65):
        _check(_down(_ptx(SMALL), c, sms, lo_t=torch.float16), c)
        _check(_down(_ptx(SMALL), c, sms, write=False), c, write=False)
        _check(_down(_ptx(SMALL), c, sms, in_place=True), c)


@needs_nvcc
@pytest.mark.parametrize("rows,sms,write", [(3, 3, True), (18, 2, False)])
def test_at_the_models_shape(rows, sms, write):
    c = H._case(MODEL, rows, seed=rows)
    _check(_down(_ptx(MODEL), c, sms, write), c, write)


def _mix(ptx, c, lo, x, rs):
    rows, d = x.shape
    b = {"LO": H._in(lo), "WUP": H._in(c["w_up"]), "X": H._in(x), "RS": H._in(rs), "WN": H._in(c["w_norm"]), "mixed": H._out((rows, d // 4), torch.bfloat16)}
    H._run(ptx, "hc_mix_kernel", (d // 4 // 32, -(-rows // 128)), 256, ["LO", "WUP", "X", "RS", "WN", "mixed", rows], b, dyn=3 * (128 + 128) * 32 * 2)
    return H._take(b["mixed"], (rows, d // 4), torch.bfloat16)


def _mix_ref(c, lo, x, rs):
    """The mix in float64 from the same lo; what a value adds up."""
    z = (x.double().unflatten(-1, (4, -1)) * rs.double()[..., None]).flatten(-2) * (1.0 + c["w_norm"].double())
    ref = (torch.sigmoid(lo.double() @ c["w_up"].double().t()) * z).unflatten(-1, (4, -1)).mean(-2)
    return ref, z.abs().unflatten(-1, (4, -1)).mean(-2)


@needs_nvcc
@pytest.mark.parametrize("shape,rows", [(SMALL, 1), (SMALL, 100), (SMALL, 128), (SMALL, 300), (MODEL, 3)])
def test_the_mix_with_half_sums_is_the_gated_mean_of_the_streams(shape, rows):
    c = H._case(shape, rows, seed=1)
    want = KD.down_reference(c["x"], None, None, c["w_norm"], c["w_inject"], c["w_down"], EPS)
    lo = want.lo.float().to(torch.float16)
    mixed = _mix(_ptx(shape), c, lo, c["x"], want.rs)
    ref, terms = _mix_ref(c, lo, c["x"], want.rs)
    # one rounding to bf16 and what FP16 sums may move the gate by: 2^-9 of a stream's value is asked of them
    off = (mixed.double() - ref).abs() - ref.abs() * 2.0 ** -8 - terms * 2.0 ** -9
    assert float(off.max()) <= 0.0 and float((mixed == ref.float().to(torch.bfloat16)).float().mean()) > 0.9


@needs_nvcc
@pytest.mark.parametrize("old,new", [
    ("const float rsc[HC] = {r4.x, r4.y, r4.z, r4.w};", "const float rsc[HC] = {r4.x, r4.x, r4.z, r4.w};"),
    ("const int64_t t = t0 + wm * 32 + mt * 16 + rh * 8 + g;", "const int64_t t = t0 + wm * 32 + mt * 16 + rh * 8 + (g ^ 1);"),
    ("sigm(h_f(acc[mt][c][db][rh] >> 16))", "sigm(h_f(acc[mt][c][db][rh]))"),
    ("b[i] = hf2(lo_f(b[i]), hi_f(b[i]));", "b[i] = hf2(hi_f(b[i]), lo_f(b[i]));"),
    ("(row / MD) * N + d0 + row % MD", "(row / MD) * N + d0 + (row % MD ^ 8)"),
])
def test_mutants_of_the_mix_are_caught(old, new):
    ptx = _build(SMALL, "-ptx", lambda t: t.replace(old, new))
    c = H._case(SMALL, 140, seed=4)
    want = KD.down_reference(c["x"], None, None, c["w_norm"], c["w_inject"], c["w_down"], EPS)
    lo = want.lo.float().to(torch.float16)
    ref, _terms = _mix_ref(c, lo, c["x"], want.rs)
    try:
        mixed = _mix(ptx, c, lo, c["x"], want.rs)
    except (IndexError, AssertionError):
        return
    assert float((mixed == ref.float().to(torch.bfloat16)).float().mean()) < 0.8


@needs_nvcc
def test_the_boundary_is_inside_the_contract_and_nearer_to_the_float64_form_than_todays():
    from flliper.srt.layers import hc_mix_fp8_fused as fm

    c = H._case(SMALL, 200, seed=3)
    x, rs, lo, _inj = _down(_ptx(SMALL), c, 170, lo_t=torch.float16)
    mixed = _mix(_ptx(SMALL), c, lo, x, rs)
    want, z = K.read_reference(c["x"], c["bo"], c["inj"], c["w_norm"], c["w_inject"], EPS)
    gate = torch.sigmoid((lambda a: a * torch.sigmoid(a))((z @ c["w_down"].double().t()) / 4) @ c["w_up"].double().t())
    ref = (gate * z).unflatten(-1, (4, -1)).mean(-2).to(torch.bfloat16)
    terms = z.abs().unflatten(-1, (4, -1)).mean(-2).float()
    ours, today = fm.ErrStats(mixed, ref, terms), fm.ErrStats(H._today(c, c["w_down"]), ref, terms)
    assert ours.use <= 1.0 and ours.mean_abs < today.mean_abs, (ours.line(), today.line())


@needs_nvcc
@pytest.mark.parametrize("old,new", [
    ("a * (1.0f + lo_f(pw[e]))", "a * (0.0f + lo_f(pw[e]))"),                                                                     # the norm without its one
    ("inj[t * HC + it.c] / (float) HC", "inj[t * HC + (it.c ^ 1)] / (float) HC"),                                                 # the neighbouring stream's gate
    ("wi + r * (int64_t) D", "wi + (r ^ 1) * (int64_t) D"),
    ("const float rs = s_rs[r];", "const float rs = s_rs[r ^ 1];"),
    ("load_raw(s % STAGES);", "load_raw((s + 1) % STAGES);"),                                                                     # over the rows that are read next
    ("make(s + 1);", "make(s + 1); if (0)"),                                                                                      # control: changes nothing but the product
    ("g1 = min(TG, g0 + end - u);", "g1 = TG;"),                                                                                  # a block takes its neighbour's groups too
    ("short_n = groups - groups / TG * TG;", "short_n = TG;"),                                                                    # the short last tile read as a whole one
    ("ss = 0.0f;\n#pragma unroll", ";\n#pragma unroll"),                                                                          # the next stream starts with this one's squares
    ("acc[i >> 1][i & 1][2 * h] * rs, acc", "acc[i >> 1][i & 1][2 * h + 1] * rs, acc"),
])
def test_mutants_of_the_source_are_caught(old, new):
    def change(text):
        assert old in text, old
        return text.replace(old, new)

    ptx = _build(SMALL, "-ptx", change)
    c = H._case(SMALL, 70, seed=4)
    with pytest.raises((AssertionError, IndexError)):
        _check(_down(ptx, c, 3, in_place=True), c)                                                 # in place, as the passes run it: a row done twice shows


@needs_nvcc
def test_the_kernel_builds_for_the_5090_without_a_spill():
    out = _build(MODEL, "-c")
    regs, name = {}, None
    for line in out.splitlines():
        m = re.search(r"entry function '\S*?(hc_\w+?_kernel)", line)
        name = m.group(1) if m else name
        m = re.search(r"(?:Used|used) (\d+) registers", line)
        if m and name:
            regs[name] = max(regs.get(name, 0), int(m.group(1)))
    print(regs)
    assert {"hc_down_kernel", "hc_fold_kernel", "hc_mix_kernel"} <= set(regs), out[-1500:]
    assert regs["hc_down_kernel"] <= 128 and regs["hc_mix_kernel"] <= 128, regs                                                      # 512 threads a block, one block an SM
    spilled = {m.group(1): int(m.group(2)) for m in re.finditer(r"Function properties for \S*?(hc_\w+?_kernel(?:ILb[01]E)?)\S*\n[^\n]*?(\d+) bytes spill stores", out)}
    assert spilled["hc_down_kernelILb1E"] == 0 and spilled["hc_down_kernelILb0E"] <= 8 and spilled["hc_mix_kernel"] == 0, spilled     # with a half to write: 95 of a pass's 96 boundaries


# ---- behind the driver (srt/layers/hc_read_prompt) with the model's own module ---------------------------------------------------------------------------------------------------
class DownOnHost(R.OnHost):
    """This module's launchers with the C++ launchers' parameters (test_the_calls_are_the_launchers), their PTX run on the tensors' own memory."""

    def hc_prompt_down(self, x, x_out, bo, inj, write, w_norm, w_inject, w_down, eps, rs, part, sms):
        rows = int(x.shape[0])
        self.calls.append(("down", rows, bool(write), x_out.data_ptr() == x.data_ptr()))
        blocks = min(sms, -(-rows // 16) * 4)
        self._go("hc_down_kernelILb%dE" % write, (blocks, 1), 512, [x, x_out if write else 0, bo if write else 0, inj if write else 0, w_norm, w_inject, w_down, eps, rs, part, rows, blocks],
                 dyn=KD.smem_bytes(w_down.shape[0]))

    def hc_prompt_mix(self, lo, w_up, x, rs, w_norm, mixed):
        assert lo.dtype == torch.float16
        self.calls.append(("mix", int(x.shape[0])))
        self._go("hc_mix_kernel", (mixed.shape[1] // 32, -(-int(x.shape[0]) // 128)), 256, [lo, w_up, x, rs, w_norm, mixed, int(x.shape[0])], dyn=3 * (128 + 128) * 32 * 2)

    def hc_prompt_fold(self, part, lo, inj_out, half):
        rows, lr = lo.shape
        assert half is (lo.dtype == torch.float16)
        self._go("hc_fold_kernelILb%dE" % half, (-(-rows * (lr // 4 + 1) // 256), 1), 256, [part, lo, inj_out, rows])


host = R.host
_as_served = R._as_served


@pytest.fixture
def both(host, monkeypatch):
    """The sister kernels and these behind the driver; a fresh verdict on both ways."""
    mod = DownOnHost(_ptx((R.HS, R.LR)) if H._nvcc() and H._tvm_includes() else "")
    monkeypatch.setattr(KD, "_jit_hc_prompt_down_module", lambda n, lr: mod if (n, lr) == (R.HS, R.LR) else pytest.fail(f"module for {n}, {lr}"))
    monkeypatch.setattr(KD, "unfit", lambda *a: None)
    monkeypatch.setattr(KD, "_sms", lambda: 7)
    for k, v in (("ok", None), ("why", ""), ("launches", 0), ("largest", 0.0), ("asked", 0)):
        monkeypatch.setattr(P.OneState, k, v)
    monkeypatch.delenv(P.ONE_ENV, raising=False)
    host.down = mod
    return host


@needs_nvcc
def test_the_self_test_passes_on_the_real_module_and_nothing_normed_is_kept(both, monkeypatch):
    gr = R._gr(True, monkeypatch=monkeypatch)
    ok, why = P.selftest(gr, R.CPU, rows=(65, 150), ways=((P.ONE,),))
    assert ok, why
    assert {c[3] for c in both.down.calls if c[0] == "down"} == {True, False} and not [c for c in both.calls if c[0] in ("read", "mix")]     # in place and beside; never the old kernels
    print(why)


@needs_nvcc
@pytest.mark.parametrize("name", ["scale", "dots", "stream", "product"])
def test_the_self_test_refuses_a_wrong_kernel(both, monkeypatch, name):
    gr, real = R._gr(True, monkeypatch=monkeypatch), KD.down_into

    def wrong(x, x_out, half, wn, wi, wd, eps, rs, part, lo, inj, sms=None):
        real(x, x_out, half, wn, wi, wd, eps, rs, part, lo, inj, sms)
        if name == "scale":
            rs[:, 2] *= 1.01
        elif name == "dots":
            inj[-1, 3] *= 1.01
        elif name == "stream":
            x_out[-1, -1] += 1.0 if half is not None else 0.0                                      # (without a half nothing is written)
        else:
            lo.mul_(1.01)

    assert P._selftest_one(gr, R.CPU, rows=(70,)) == ""
    monkeypatch.setattr(KD, "down_into", wrong)
    why = P._selftest_one(gr, R.CPU, rows=(70,))
    assert {"scale": "scales", "dots": "dots", "stream": "stream", "product": "down product"}[name] in why, why
    monkeypatch.setattr(P, "selftest", lambda *a, **k: pytest.fail("a kernel that is wrong by itself is not looked at any further"))
    P._decide_one(gr, R.CPU)
    assert P.OneState.ok is False and why.split(": ")[1][:20] in P.OneState.why


@needs_nvcc
def test_the_boot_judges_it_beside_the_other_way_and_a_pass_takes_the_fastest(both, monkeypatch, caplog):
    gr = R._gr(True, monkeypatch=monkeypatch)
    x, _bo = P._stream(gr, 80, R.CPU, 3)
    monkeypatch.setattr(P, "selftest", lambda g, d, ways=((0,),), _real=P.selftest: _real(g, d, rows=(66,), ways=ways))
    monkeypatch.setattr(P, "_selftest_one", lambda g, d, _real=P._selftest_one: _real(g, d, rows=(66,)))
    monkeypatch.setattr(P, "timing", lambda g, d: ([P.Cell(80, 3.0, 2.0, 0, 1.0), P.Cell(400, 3.0, 1.0, 0, 2.0)], "80: in one; 400: apart"))
    monkeypatch.setattr(P, "_formb_peer", lambda: False)
    with caplog.at_level(logging.INFO):
        mixed, res = P.read(gr, x, None)
    assert P.PromptState.ok and P.OneState.ok and P.OneState.launches == 1 and any(P.ONE_TAG in r.getMessage() and "PASSED" in r.getMessage() for r in caplog.records)
    apart, res2 = P.run(gr, x, None, 0)
    assert torch.allclose(mixed.float(), apart.float(), rtol=2.0 ** -5, atol=2.0 ** -7) and torch.allclose(res.inj, res2.inj, rtol=1e-4, atol=1e-4)
    monkeypatch.setattr(P, "run", lambda g, y, pend, block=0: block)
    x2, _ = P._stream(gr, 390, R.CPU, 3)
    assert P.read(gr, x, None) == P.ONE and P.read(gr, x2, None) == 0                              # the fastest at the nearest width
    monkeypatch.setenv(P.ONE_ENV, "0")                                                             # the switch file, in the running server
    assert P.read(gr, x, None) == 0
    monkeypatch.delenv(P.ONE_ENV)
    monkeypatch.setattr(P.PromptState, "cells", [P.Cell(80, 1.5, 2.0, 0, 1.0)])
    assert P.read(gr, x, None) == P.ONE                                                            # the other way loses to today's chain, this one does not
    monkeypatch.setattr(P.PromptState, "cells", [P.Cell(80, 1.5, 2.0, 0, 1.7)])
    assert P.read(gr, x, None) is None


def test_zero_at_the_boot_keeps_it_off_the_card(both, monkeypatch, caplog):
    gr = R._gr(True, monkeypatch=monkeypatch)
    monkeypatch.setenv(P.ONE_ENV, "0")
    monkeypatch.setattr(P, "selftest", lambda *a, **k: pytest.fail("looked at"))
    with caplog.at_level(logging.INFO):
        P._decide_one(gr, R.CPU)
    assert P.OneState.ok is False and "=0 at the boot" in caplog.text
    monkeypatch.delenv(P.ONE_ENV)
    monkeypatch.setattr(P.PromptState, "ok", True)
    monkeypatch.setattr(P.PromptState, "cells", [P.Cell(80, 3.0, 2.0, 0, 1.0)])
    monkeypatch.setattr(P, "run", lambda g, y, pend, block=0: block)
    assert P.read(gr, P._stream(gr, 80, R.CPU, 3)[0], None) == 0                                   # the switch file cannot turn on what nobody has judged
    monkeypatch.setattr(P, "_selftest_one", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no memory")))
    P._decide_one(gr, R.CPU)
    assert P.OneState.ok is False and "could not be judged" in caplog.text


def test_the_timing_measures_it_as_a_way_of_its_own(both, monkeypatch):
    from flliper.srt.layers import formhp_card_timer as T

    gr = R._gr(True, monkeypatch=monkeypatch)
    monkeypatch.setattr(P, "BLOCKS", (0, 256))
    R._timed(monkeypatch, card := R.FakeCard(), lambda n: 100.0 + n, lambda n, b: {0: 0.5, 256: 0.6, P.ONE: 0.4}[b] * n + (0 if b != P.ONE else 40.0))
    monkeypatch.setattr(P.OneState, "ok", True)
    rows, hot = [], [1.0]

    def in_a_row(ways, c):
        """What :func:`sustained_us` would say: each way's own time, the one kernel's times ``hot``."""
        assert c is card and len(ways) == 2
        out = []
        for w in ways:
            t0 = c.t
            w()
            out.append(c.t - t0)
        rows.append((out[0], out[1] * hot[0]))
        return list(rows[-1])

    monkeypatch.setattr(T, "sustained_us", in_a_row)
    cells, said = P.timing(gr, R.CPU, widths=(300, 1000), card=card, room=1 << 40)
    assert [(c.rows, c.new, c.block, c.one) for c in cells] == [(300, True, 0, False), (1000, True, 0, True)], said
    assert "in one 0.440 (without a pause 0.440 against 0.500)" in said and "-> IN ONE" in said and len(rows) == 2
    # alone it wins, in a row under the power limit it does not (card probe 23.12.: 0.908 against 0.840 ms): it does not serve
    hot[0] = 1.25
    cells, said = P.timing(gr, R.CPU, widths=(1000,), card=card, room=1 << 40)
    assert not cells[0].one and cells[0].one_us == pytest.approx(550.0) and cells[0].new and "IN ONE" not in said, said
    monkeypatch.setattr(T, "sustained_us", lambda ways, c: [500.0, None])            # no burst was long enough: not judged, it does not serve
    cells, said = P.timing(gr, R.CPU, widths=(1000,), card=card, room=1 << 40)
    assert cells[0].one_us is None and not cells[0].one and cells[0].new
    monkeypatch.setattr(T, "sustained_us", lambda *a: pytest.fail("a kernel that did not pass is not raced"))
    monkeypatch.setattr(P.OneState, "ok", False)
    cells, said = P.timing(gr, R.CPU, widths=(1000,), card=card, room=1 << 40)
    assert cells[0].one_us is None and not cells[0].one and "in one" not in said


def test_a_unit_in_the_gate_is_no_wrong_stream_and_a_wrong_gate_is():
    """The card's exp is not the interpreter's (the probe of 23.12.: "off by 2.29 half units, 0.99997 of it equal"): a gate one or two FP32 units off passes, one 2^-12 off does not."""
    gen = torch.Generator().manual_seed(77)
    n = 640
    x = (torch.randn((300, 4 * n), generator=gen) * torch.exp(torch.randn((300, 1), generator=gen))).to(torch.bfloat16)
    bo, inj = (torch.randn((300, n), generator=gen) * 0.5).to(torch.bfloat16), torch.randn((300, 4), generator=gen) * 6.0
    w = dict(w_norm=torch.zeros(4 * n, dtype=torch.bfloat16), w_inject=torch.ones((4, 4 * n), dtype=torch.bfloat16) * 0.01, w_down=(torch.randn((64, 4 * n), generator=gen) * 0.05).to(torch.bfloat16))
    want = KD.down_reference(x, bo, inj, w["w_norm"], w["w_inject"], w["w_down"], EPS)

    def said(rel, half=want):
        gate = 2.0 * torch.sigmoid(inj.double() / 4) * (1.0 + rel)
        return judged((x.double().view(300, 4, n) + bo.double()[:, None] * gate[:, :, None]).float().to(torch.bfloat16).view(300, 4 * n), half)

    def judged(y, half=want):
        """A card that wrote ``y`` and is right about everything behind it."""
        g = KD.down_reference(y, None, None, w["w_norm"], w["w_inject"], w["w_down"], EPS)
        return KD.judge(half, y, g.rs, g.lo.to(torch.float16), g.inj.float())

    assert said(0.0) == "" and said(2.0 ** -23) == "" and said(-(2.0 ** -22)) == ""
    assert "the stream is off" in said(2.0 ** -12) and "the stream is off" in said(2.0 ** -22, want._replace(xterms=None))
    # one value of a row, its largest, rounded the other way (the probe of 23.12.: "the scales are off by 9.53e-06"): the scale moves by that value's share, and the card is right
    y = want.x.clone()
    for t in range(y.shape[0]):
        k = int(want.x[t].float().abs().argmax())
        y[t, k] = (y[t, k].double() * (1.0 + 2.0 ** -8)).float().to(torch.bfloat16)
    assert not torch.equal(y, want.x) and judged(y) == ""
    assert "the scales are off" in judged(y, want._replace(behind=None))
    bad = KD.down_reference(y, None, None, w["w_norm"], w["w_inject"], w["w_down"], EPS)
    assert "the scales are off" in KD.judge(want, y, bad.rs * (1.0 + 2.0 ** -16), bad.lo.to(torch.float16), bad.inj.float())


@needs_nvcc
@pytest.mark.parametrize("seed", range(4))
def test_a_card_whose_exp_and_square_root_are_units_off_passes_every_check_of_the_start(both, monkeypatch, seed):
    """Both checks a boot (and the card probe) runs, on kernels whose approximate instructions are off as a card's may be: two probes had failed on the check, not on the kernel."""
    from flliper.test import ptx_emulator as E

    gr = R._gr(True, seed=seed, monkeypatch=monkeypatch)
    monkeypatch.setattr(E, "APPROX", np.random.default_rng(seed))
    assert P._selftest_one(gr, R.CPU, rows=(65, 300)) == ""
    ok, why = P.selftest(gr, R.CPU, rows=(65, 150), ways=((P.ONE,),))
    assert ok, why


@needs_nvcc
def test_at_the_models_own_shape_too(monkeypatch):
    from flliper.test import ptx_emulator as E

    c = H._case(MODEL, 65, seed=5)
    monkeypatch.setattr(E, "APPROX", np.random.default_rng(5))
    for lo_t in (torch.bfloat16, torch.float16):
        got = _down(_ptx(MODEL), c, 170, lo_t=lo_t)
        want = KD.down_reference(c["x"], c["bo"], c["inj"], c["w_norm"], c["w_inject"], c["w_down"], EPS)
        assert not torch.equal(got[0], want.x), "nothing was rounded the other way: this case says nothing"
        assert KD.judge(want, *got) == ""          # (what the old check says depends on WHICH value was rounded: test_a_unit_in_the_gate_.. takes the one that matters)


# ---- the mix adds a gate's products in ONE 16-bit sum: may it, with these weights (the check stands whatever becomes of the kernel) -------------------------------
def _partial_sums(gr, x):
    """The largest sum the card can meet at each gate while it adds that gate's products in ANY order, in FP64: all of one sign first."""
    n, wd, wu = int(gr.hidden_size), gr.input_mix_weight_down.weight.double(), gr.input_mix_weight_up.weight.double()
    v = x.double() * (1.0 + P._norm_w(gr).reshape(-1).double())
    rs = torch.rsqrt(x.double().unflatten(-1, (4, n)).pow(2).mean(-1) + float(gr.hc_norm.variance_epsilon)).repeat_interleave(n, -1)
    d = (v * rs) @ wd.t() / 4
    p = (d * torch.sigmoid(d))[:, None, :] * wu[None]                                                       # [rows, gates, LR]
    return torch.maximum(p.clamp_min(0).sum(-1), (-p).clamp_min(0).sum(-1))


def _sized_for_overflow(gr, times=40.0):
    """``gr`` with gates so large that the figure is ``times`` what FP16 holds."""
    gr.input_mix_weight_up.weight.mul_(times * P.FP16_MOST / P.largest_sum(gr))
    return gr


@pytest.mark.parametrize("counts, least", [((), 0.05), ((3,), 0.95), ((3, 5), 0.4)], ids=["the mixer as built", "one low-rank row counts", "two of opposite signs"])
def test_no_row_gets_past_the_largest_sum_the_weights_allow(monkeypatch, counts, least):
    """Rows as the model has them, and rows made for one gate: every stream along the low-rank rows that gate weighs most. None gets past the figure. How near the made ones come: along all LR low-rank rows
    at once a stream lies by 1 / sqrt(LR) at most, and half of them count (the others add to the other sign's sum); where one low-rank row alone counts, the figure is met. Two that weigh the same with
    opposite signs: a row can meet the first without the second, so the figure may not let them cancel."""
    gr = R._gr(True, monkeypatch=monkeypatch)
    wd, wu = gr.input_mix_weight_down.weight, gr.input_mix_weight_up.weight
    if counts:
        others = torch.tensor([row not in counts for row in range(int(wd.shape[0]))])
        wd[others], wu[:, others] = 0.0, 0.0
        for row in counts[1:]:
            wu[:, row] = -wu[:, counts[0]]
        wd.mul_(1e4)                                                                                           # silu(d / 4) is d / 4 there
        wu.mul_(8.0)                                                                                           # a gate's sum is the figure then, not the low-rank value itself
    n, most = int(gr.hidden_size), P.largest_sum(gr)
    x, _bo = P._stream(gr, 200, R.CPU, 3)
    assert float(_partial_sums(gr, x).max()) <= most
    wn = P._norm_w(gr).reshape(-1).double()
    gates, near = torch.arange(0, 4 * n), 0.0
    for sign in (1.0, -1.0):
        for part in gates.split(64):
            made = ((sign * wu.double()[part]).clamp_min(0) @ wd.double()) * (1.0 + wn)
            for size in (1.0, 1e3, 1e-2):                                                                      # (the norm takes a row's size away)
                got = _partial_sums(gr, (made * size).to(torch.bfloat16))
                assert float(got.max()) <= most
                near = max(near, float(got.max()) / most)
    print("the nearest row reaches", round(near, 3), "of it")
    assert near > least
    big = P.largest_sum(_sized_for_overflow(gr))
    assert big > P.FP16_MOST and max(float(_partial_sums(gr, (wu.double()[part].clamp_min(0) @ wd.double() * (1.0 + wn)).to(torch.bfloat16)).max()) for part in gates.split(64)) > P.FP16_MOST, "with weights this large a row does overflow"


@needs_nvcc
def test_a_mixer_that_could_overflow_keeps_its_32_bit_sums_and_only_that_one(both, monkeypatch, caplog):
    fine, large = R._gr(True, monkeypatch=monkeypatch), _sized_for_overflow(R._gr(True, seed=1, monkeypatch=monkeypatch))
    monkeypatch.setattr(P.PromptState, "ok", True)
    monkeypatch.setattr(P.OneState, "ok", True)
    monkeypatch.setattr(P.PromptState, "cells", [P.Cell(80, 3.0, 2.0, 0, 1.0)])
    monkeypatch.setattr(P, "run", lambda g, y, pend, block=0: block)
    asked, real = [], P.largest_sum
    monkeypatch.setattr(P, "largest_sum", lambda g: (asked.append(g), real(g))[1])
    x, _bo = P._stream(fine, 80, R.CPU, 3)
    with caplog.at_level(logging.INFO):
        assert [P.read(g, x, None) for g in (fine, large, fine, large, fine)] == [P.ONE, 0, P.ONE, 0, P.ONE]
    assert asked == [fine, large], "each mixer once: the question waits for the card"
    said = [r.getMessage() for r in caplog.records if "OFF for the mixer" in r.getMessage()]
    assert len(said) == 1 and "FP16 ends at 65504" in said[0] and "layers.0.attn_hyper_connection" in said[0]
    assert P.OneState.asked == 2 and P.OneState.largest > P.FP16_MOST


@needs_nvcc
def test_the_start_does_not_even_try_it_with_such_weights(both, monkeypatch, caplog):
    gr = _sized_for_overflow(R._gr(True, monkeypatch=monkeypatch))
    monkeypatch.setattr(P, "_selftest_one", lambda *a, **k: pytest.fail("tried"))
    with caplog.at_level(logging.INFO):
        P._decide_one(gr, R.CPU)
    assert P.OneState.ok is False and "FP16 ends at 65504" in P.OneState.why and "OFF" in caplog.text


@pytest.mark.parametrize("name", ["not a number", "not a number in the last stream", "no answer"])
def test_what_is_not_known_is_not_safe(monkeypatch, caplog, name):
    gr = R._gr(True, monkeypatch=monkeypatch)
    if name.startswith("not a number"):
        gr.input_mix_weight_up.weight[-3 if "last" in name else 3, 5] = float("nan")
    else:
        monkeypatch.setattr(P, "_norm_w", lambda g: (_ for _ in ()).throw(RuntimeError("no memory")))
    with caplog.at_level(logging.INFO):
        assert P.sums_fit(gr) is False and P.sums_fit(gr) is False
    assert "32-bit sums" in caplog.text


def test_the_calls_are_the_launchers():
    import inspect

    from flliper.srt import formhp_pf2b_switches as S
    from flliper.srt.environ import envs

    src = (pathlib.Path(KD.__file__).parent / "csrc" / "hc" / "hc_prompt_down.cuh").read_text(encoding="utf-8")
    for fn in ("hc_prompt_down", "hc_prompt_fold", "hc_prompt_mix"):
        decl = re.search(r"\nvoid %s\((.*?)\) \{" % fn, src, re.S).group(1)
        assert [p.split()[-1] for p in decl.split(",")] == list(inspect.signature(getattr(DownOnHost, fn)).parameters)[1:], fn
    assert P.ONE_ENV in S.NAMES and envs.FLLIPER_FORMHP_HC_DOWN.get() is True
    # the driver refuses a launch with more than 48 KB of shared memory whose kernel did not ask for it (v100, bench of 22.12.); no emulator sees that
    for w in ("true", "false"):
        assert src.index(f"cudaFuncSetAttribute(hd::hc_down_kernel<{w}>, cudaFuncAttributeMaxDynamicSharedMemorySize, hd::SMEM)") < src.index(f"hd::hc_down_kernel<{w}><<<")


def test_what_the_kernel_cannot_serve_is_named(monkeypatch):
    cuda = torch.device("cuda", 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda d=None: (12, 0))
    assert KD.unfit(cuda, 4, 2560, 320) is None and KD.smem_bytes(320) == 95424 <= KD.SMEM_LIMIT
    assert "CUDA only" in KD.unfit(torch.device("cpu"), 4, 2560, 320) and "8 streams" in KD.unfit(cuda, 8, 2560, 320)
    assert "rank 384" in KD.unfit(cuda, 4, 2560, 384) and "rank 300" in KD.unfit(cuda, 4, 2560, 300)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda d=None: (8, 6))
    assert "12.0" in KD.unfit(cuda, 4, 2560, 320)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
