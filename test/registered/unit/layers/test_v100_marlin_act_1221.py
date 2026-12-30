"""v100 A1: Mistral Large 5's routed-expert
activation relu(c tanh(x / c))^2 (the clamp rounded to the activation dtype before the square) runs in the FIRST Marlin GEMM's epilogue
(jit_kernel/csrc/gemm/marlin_moe/marlin_template.h marlin_act_clamped_relu2, ``act_kind`` 1 through MARLIN_KERNEL_PARAMS / marlin_mm /
moe_wna16_marlin_gemm) and writes the second cache directly -- no first-cache round trip, no separate kernel (fused_marlin_moe,
FLLIPER_ML5_MARLIN_ACT, default on). The epilogue against the separate kernel is checked ON THE CARD at its first eager call (MARLIN-ACT
CHECK: the same GEMM again without the activation, the separate kernel in place, the served lanes judged by the tolerance contract).

  * the epilogue's op sequence is the Triton kernel's (IEEE division, tanhf, the rounding before the square, a relu that keeps a NaN);
  * fused_marlin_moe takes the epilogue only for the non-gated clamped relu2 on a card without atomic partial sums, writes the second
    cache, skips the separate kernel, checks once a card; the switch off = the separate kernel; the wrapper hands the two values on;
  * the first-call check judges by the tolerance contract (no bit identity): equal -> OK once a card, the bit-equal
    values and the steps of the others named; one value a bf16 step apart -> OK, named; MUTANTS O(1) off, a wrong activation (no square), a
    non-finite value on one side -> raises by name; a NaN on both sides is equal; unserved lanes (id -1, ids beyond the slots) not compared;
  * the COMPILE PROBE: the Marlin MoE module builds for sm_120 and sm_86 (the 3080 peers run the same epilogue).
"""
from __future__ import annotations

import contextlib
import os
import pathlib
import re
import shutil
import subprocess
import tempfile
import types
from unittest import mock

import sys

import pytest
import torch

try:
    import sgl_kernel  # noqa: F401
except ImportError:  # a CPU container without the wheel: the module imports moe_sum_reduce at import time (called only on a card)
    _stub = types.ModuleType("sgl_kernel")
    _stub.moe_sum_reduce = None
    sys.modules["sgl_kernel"] = _stub

from flliper.srt.layers.moe.fused_moe_triton import fused_marlin_moe as FM  # noqa: E402

CSRC = pathlib.Path(FM.__file__).resolve().parents[4] / "jit_kernel" / "csrc" / "gemm" / "marlin_moe"


def _check_placement(tpl: str) -> None:
    """nemochonk-1222 (A1 fix; device prof_kalt0131 against 0026: the up GEMM x1.6 with the activation in the write lambda, which only the
    thread_n_blocks / 4 warps that hold the reduced tile run). The activation must sit in the global write loop, where EVERY thread of the
    block writes its 8 values of the tile: once, on the int4 read from the shared reorder, all 4 value pairs through the helper. It must not
    sit in the write lambda any more."""
    lam = re.search(r"auto write = \[&\]\(int idx, float c0, float c1, FragS& s, FragS& b_bias\) \{(.*?)\n    \};", tpl, re.S)
    assert lam, "the write lambda"
    assert "marlin_act_clamped_relu2" not in lam.group(1), "the activation is still in the few-warp write lambda"
    loop = re.search(r"\} else if \(act_kind == 1 && last\) \{(.*?)\n        \} else \{\n          C\[true_idx\] = sh_red\[c_sh_rd\];", tpl, re.S)
    assert loop, "the activation in the all-thread global write loop"
    body = loop.group(1)
    assert "int4 v = sh_red[c_sh_rd];" in body and "C[true_idx] = v;" in body
    assert "for (int a = 0; a < 4; a++) {" in body and body.count("marlin_act_clamped_relu2<Dtype>(") == 2
    assert tpl.count("marlin_act_clamped_relu2<Dtype>(") == 2                     # applied in exactly one place


def test_mutant_the_activation_back_in_the_write_lambda_is_caught():
    tpl = (CSRC / "marlin_template.h").read_text()
    old = "      // v100 A1: the activation is NOT applied here -- see the global write loop below (nemochonk-1222 A1 fix)\n"
    assert tpl.count(old) == 1
    back = ("      if (act_kind == 1 && last) {\n        res = Dtype::nums2num2(\n"
            "            Dtype::float2num(marlin_act_clamped_relu2<Dtype>(Dtype::num2float(res.x), act_clamp)),\n"
            "            Dtype::float2num(marlin_act_clamped_relu2<Dtype>(Dtype::num2float(res.y), act_clamp)));\n      }\n")
    with pytest.raises(AssertionError, match="few-warp write lambda"):
        _check_placement(tpl.replace(old, back))


def test_the_epilogue_is_the_separate_kernels_op_sequence():
    tpl = (CSRC / "marlin_template.h").read_text()
    m = re.search(r"__device__ __forceinline__ float marlin_act_clamped_relu2\(float x, float c\) \{(.*?)\n\}", tpl, re.S)
    assert m, "the helper"
    body = m.group(1)
    assert "tanhf(__fdiv_rn(x, c))" in body                                     # IEEE division, libdevice's tanh (the kernel's div_rn / tanh)
    assert "Dtype::num2float(Dtype::float2num(c * t))" in body                   # the clamp rounded to the dtype BEFORE the square
    assert "r = r < 0.0f ? 0.0f : r;" in body and "return r * r;" in body         # relu keeping a NaN, the square in float32
    assert "} else if (act_kind == 1 && last) {" in tpl                          # only on the final value, the non-atomic write
    assert "int act_kind," in tpl and "float act_clamp) {" in tpl
    _check_placement(tpl)
    kh = (CSRC / "kernel.h").read_text()
    assert "bool epilogue_sync, int act_kind," in kh and "float act_clamp" in kh
    cuh = (CSRC / "moe_wna16_marlin.cuh").read_text()
    assert "marlin_moe_epilogue_sync(), act_kind, act_clamp);" in cuh
    assert 'RuntimeCheck(act_kind == 0 || (!use_atomic_add && !mul_topk_weights)' in cuh


def test_the_first_call_check_judges_the_served_lanes_by_the_tolerance_contract(caplog):
    """No bit identity -- a CUDA epilogue against a Triton kernel may round a value one bf16 step apart;
    the check stops only on a violation of the tolerance contract and names the bit-equal values and the steps of the others."""
    import logging

    FM._MARLIN_ACT_CHECKED.clear()
    g = torch.Generator().manual_seed(1)
    x = (torch.randn(12, 64, generator=g) * 20.0).to(torch.bfloat16)            # the first GEMM's product, 4 tokens x top-3
    x[5, 7] = float("nan")
    ref = FM.clamped_relu2_rounded(x.float(), 16.0).to(torch.bfloat16)          # what the separate kernel gives
    ids = torch.tensor([[0, 1, 2], [3, -1, 4], [5, 6, 7], [2, 9, 1]])           # one unserved lane (row 4), one beyond the slots (row 10)

    def run(fused, raw):
        with mock.patch("flliper.kernels.ops.activation.clamped_relu2.clamped_relu2_out",
                        lambda a, out, c, round_first=True: out.copy_(FM.clamped_relu2_rounded(a.float(), c).to(out.dtype))):
            pick = FM._marlin_act_reference(raw, ids, 16.0, 8)
            FM._marlin_act_check(fused, pick)

    with caplog.at_level(logging.INFO):
        run(ref.clone(), x.clone())
    assert "MARLIN-ACT CHECK OK" in caplog.text and ("cpu", None) in FM._MARLIN_ACT_CHECKED
    n_served = 10 * 64
    assert f"{n_served} of {n_served} values bit-equal" in caplog.text, caplog.text
    FM._MARLIN_ACT_CHECKED.clear()
    junk = ref.clone()
    junk[4] = 123.0                                                             # an unserved lane: the GEMMs never store it
    junk[10] = -7.0                                                             # an id beyond the slots: never stored either
    run(junk, x.clone())
    # one value one bf16 step apart (FMA contraction / tanhf): within the contract, named
    FM._MARLIN_ACT_CHECKED.clear()
    caplog.clear()
    step = ref.clone()
    big = int(torch.nonzero(ref[2] > 1.0)[0])
    step.view(torch.int16)[2, big] += 1
    with caplog.at_level(logging.INFO):
        run(step, x.clone())
    assert f"{n_served - 1} of {n_served} values bit-equal, the rest up to 1.0 bf16 steps" in caplog.text, caplog.text
    # MUTANTS: O(1) off; a wrong activation (no square); a non-finite value on one side
    for name, bad in (("o1", ref + torch.where(ref.isfinite(), torch.ones_like(ref) * 3.0, torch.zeros_like(ref))),
                      ("no_square", torch.relu(16.0 * torch.tanh(x.float() / 16.0)).to(torch.bfloat16)),
                      ("inf", ref.clone().index_put_((torch.tensor([0]), torch.tensor([0])), torch.tensor(float("inf"), dtype=torch.bfloat16)))):
        FM._MARLIN_ACT_CHECKED.clear()
        with pytest.raises(RuntimeError, match="MARLIN-ACT CHECK: the clamped relu2 in the first Marlin GEMM's epilogue against"):
            run(bad.to(torch.bfloat16), x.clone())
        assert not FM._MARLIN_ACT_CHECKED, name


def test_a_call_that_serves_no_lane_in_its_head_is_still_checked_and_one_serving_none_checks_later(caplog):
    """nemochonk-1222 (device 36df9d3a16): the 3080s' first call
    served none of their experts in its first lanes, the check compared nothing and the card counted as checked. The check now takes the
    first served lanes of the WHOLE call; a call that serves none leaves the card unchecked for its next eager call."""
    import logging

    g = torch.Generator().manual_seed(2)
    rows = FM.MARLIN_ACT_CHECK_ROWS + 40
    x = (torch.randn(rows, 16, generator=g) * 20.0).to(torch.bfloat16)
    ref = FM.clamped_relu2_rounded(x.float(), 16.0).to(torch.bfloat16)
    ids = torch.full((rows,), -1)
    ids[-30:] = 3                                                               # served only far behind the head of the call

    def run(fused, raw, ids):
        with mock.patch("flliper.kernels.ops.activation.clamped_relu2.clamped_relu2_out",
                        lambda a, out, c, round_first=True: out.copy_(FM.clamped_relu2_rounded(a.float(), c).to(out.dtype))):
            pick = FM._marlin_act_reference(raw, ids, 16.0, 8)
            if pick is not None:
                FM._marlin_act_check(fused, pick)

    FM._MARLIN_ACT_CHECKED.clear()
    with caplog.at_level(logging.INFO):
        run(ref.clone(), x.clone(), torch.full((rows,), -1))                   # no served lane at all
    assert "serves none of its" in caplog.text and not FM._MARLIN_ACT_CHECKED   # not checked: the next call checks
    caplog.clear()
    with caplog.at_level(logging.INFO):
        run(ref.clone(), x.clone(), ids)
    assert f"{30 * 16} of {30 * 16} values bit-equal" in caplog.text and "30 served lanes of" in caplog.text, caplog.text
    assert ("cpu", None) in FM._MARLIN_ACT_CHECKED
    # MUTANT: the old head-only selection -- a wrong activation behind the head is now caught
    FM._MARLIN_ACT_CHECKED.clear()
    bad = ref.clone()
    bad[-30:] = bad[-30:] + 3.0
    with pytest.raises(RuntimeError, match="MARLIN-ACT CHECK"):
        run(bad, x.clone(), ids)
    assert not FM._MARLIN_ACT_CHECKED


def _fake_gemm(x, clamp, bump=None):
    """A first GEMM without a card: ``run(c, act)`` writes the product ``x`` (act False) or the epilogue's activation of it (act True,
    optionally one value moved by ``bump`` bf16 steps / an O(1) offset) into ``c`` and returns ``c``; the calls are recorded."""
    calls = []

    def run(c, act):
        calls.append((c.data_ptr(), bool(act)))
        if act:
            y = FM.clamped_relu2_rounded(x.float(), clamp).to(c.dtype)
            if bump is not None:
                bump(y)
            c.copy_(y)
        else:
            c.copy_(x)
        return c

    return run, calls


def test_the_check_runs_the_reference_first_in_the_second_cache_and_compares_for_real(caplog):
    """nemochonk-1222 (A1 check fix): the call site assigned the first GEMM's result -- the SECOND cache, with the activation in its epilogue --
    to intermediate_cache1, so the check's raw GEMM overwrote the second cache and MARLIN-ACT CHECK compared that buffer with itself (device
    22.12.: every card "N of N values bit-equal"). Now the REFERENCE runs first (the same GEMM without the epilogue into the second cache, the
    separate kernel on a gather of its served lanes), the epilogue's GEMM over it, then the comparison -- and no first cache is needed
    (cache13 = cache3 alone, marlin_cache_numels). One value one bf16 step off must show up in the OK line: a real comparison."""
    import logging

    g = torch.Generator().manual_seed(3)
    x = (torch.randn(12, 64, generator=g) * 20.0).to(torch.bfloat16)
    ids = torch.tensor([[0, 1, 2], [3, -1, 4], [5, 6, 7], [2, 9, 1]])
    patch = mock.patch("flliper.kernels.ops.activation.clamped_relu2.clamped_relu2_out",
                       lambda a, out, c, round_first=True: out.copy_(FM.clamped_relu2_rounded(a.float(), c).to(out.dtype)))

    def one_step(y):
        big = int(torch.nonzero(y[2] > 1.0)[0])
        y.view(torch.int16)[2, big] += 1

    FM._MARLIN_ACT_CHECKED.clear()
    c2 = torch.empty_like(x)
    run, calls = _fake_gemm(x, 16.0, one_step)
    with patch, caplog.at_level(logging.INFO):
        got = FM._first_gemm(run, None, c2, True, (ids, 16.0, 8))
    assert got is None                                                   # no first cache with the epilogue
    assert calls == [(c2.data_ptr(), False), (c2.data_ptr(), True)]      # the reference first, the epilogue's GEMM over it
    n = 10 * 64
    assert f"{n - 1} of {n} values bit-equal, the rest up to 1.0 bf16 steps" in caplog.text, caplog.text
    want = FM.clamped_relu2_rounded(x.float(), 16.0).to(torch.bfloat16)
    one_step(want)
    assert torch.equal(c2, want)                                         # the served output = the epilogue's (the reference is gone)
    # a checked card: one GEMM, no reference
    caplog.clear()
    run, calls = _fake_gemm(x, 16.0)
    FM._first_gemm(run, None, c2, True, None)
    assert calls == [(c2.data_ptr(), True)]
    # without the epilogue: the product into the first cache, returned
    c1 = torch.empty_like(x)
    run, calls = _fake_gemm(x, 16.0)
    assert FM._first_gemm(run, c1, c2, False, None) is c1 and calls == [(c1.data_ptr(), False)] and torch.equal(c1, x)
    # MUTANT: an O(1) wrong epilogue is caught (the old self-comparison passed everything)
    FM._MARLIN_ACT_CHECKED.clear()
    run, _ = _fake_gemm(x, 16.0, lambda y: y.add_(3.0))
    with patch, pytest.raises(RuntimeError, match="MARLIN-ACT CHECK: the clamped relu2 in the first Marlin GEMM's epilogue against"):
        FM._first_gemm(run, None, c2, True, (ids, 16.0, 8))
    assert not FM._MARLIN_ACT_CHECKED
    # MUTANT: the reference inside the buffer it is compared with is refused by name
    served = torch.tensor([0, 1])
    with pytest.raises(RuntimeError, match="share one buffer"):
        FM._marlin_act_check(c2, (served, c2[:2], 12))
    src = pathlib.Path(FM.__file__).read_text()
    assert "    intermediate_cache1 = _first_gemm(\n        _gemm1, intermediate_cache1, intermediate_cache2, act_in_gemm," in src
    assert "    intermediate_cache1 = moe_wna16_marlin_gemm(\n        hidden_states,\n        intermediate_cache2 if act_in_gemm" not in src


def test_cache13_holds_cache3_alone_with_the_epilogue_and_the_peer_scratch_follows(monkeypatch):
    """nemochonk-1222 (main): with the activation in the
    first GEMM's epilogue cache13 only holds the second GEMM's output. Mistral Large 5 at a 2048-row sub-chunk (K 768, N 4096, top-10):
    cache13 160 -> 30 MiB a call. The peer's HELD scratch is sized by the same rule from the boot's kind and the arena's scale format --
    before, every peer scratch was sized for a GATED kind (device fa1ac3b105: "FORMHP-PEER-PFBOOK held ... hidden=768 inter=4096 mib=480.0"),
    now 190 MiB; the plan's peer post 489.4 -> 199.4 MiB."""
    from flliper.srt import formhp_plan as fp
    from flliper.srt.layers.moe import formhp_peer_scratch as ps

    mib = 2 ** 20
    n13, n2 = FM.marlin_cache_numels(2048, 10, 768, 4096, 4096, True)
    assert (n13 * 2 / mib, n2 * 2 / mib) == (30.0, 160.0)
    assert FM.marlin_cache_numels(2048, 10, 768, 4096, 4096, False)[0] * 2 / mib == 160.0
    assert FM.marlin_cache_numels(2048, 10, 2560, 640, 1280, False)[0] == 2048 * 10 * 2560     # the gated seed unchanged
    # the predicate: only the non-gated clamped relu2, a card, no atomic adds, gemm1_n == N, the switch on
    monkeypatch.delenv("FLLIPER_ML5_MARLIN_ACT", raising=False)
    assert FM.marlin_act_epilogue("clamped_relu2", False, 16.0, True, False, 4096, 4096)
    for args in (("silu", True, None, True, False, 8192, 4096), ("clamped_relu2", False, 16.0, False, False, 4096, 4096),
                 ("clamped_relu2", False, 16.0, True, True, 4096, 4096), ("clamped_relu2", False, None, True, False, 4096, 4096)):
        assert not FM.marlin_act_epilogue(*args), args
    monkeypatch.setenv("FLLIPER_ML5_MARLIN_ACT", "0")
    assert not FM.marlin_act_epilogue("clamped_relu2", False, 16.0, True, False, 4096, 4096)
    monkeypatch.delenv("FLLIPER_ML5_MARLIN_ACT", raising=False)

    # the peer scratch's plan: Mistral's kind words + an MXFP4 arena (E8M0 scales, no zero points); no device = the plan's view
    words = {"is_gated": False, "activation": "clamped_relu2", "clamp_limit": 16.0}
    monkeypatch.setattr("flliper.srt.expfmt.entry.current_kernel_words", lambda: dict(words))
    e8m0 = torch.float8_e8m0fnu

    class Blk:
        s13 = torch.empty(1, dtype=e8m0)
        s2 = torch.empty(1, dtype=e8m0)
        z13 = z2 = None
        w2 = torch.empty(1, 256, 1, dtype=torch.int32)

    class Arenas:
        blocks = {3: Blk()}

    class Experts:
        arenas = Arenas()

    monkeypatch.setattr(ps, "_marlin_packed", lambda blk: True)
    assert ps.planned_marlin_call(Experts(), device=None) == (False, True)
    assert ps.scratch_bytes(2048, 10, 768, 4096, 2, False, True) / mib == 190.0
    assert abs(fp.peer_prefill_transient_mib(2048, 10, 768, 4096, 512, gated=False, act_epilogue=True) - 199.4) < 0.05
    assert abs(fp.peer_prefill_transient_mib(2048, 10, 768, 4096, 512) - 489.4) < 0.05           # the old (gated) price, for comparison
    # MUTANT: a scale format with atomic adds (non-MXFP4, no seat in hand) books the first cache -- the plan never books less than held
    class Bf16Blk(Blk):
        s13 = torch.empty(1, dtype=torch.bfloat16)
        s2 = torch.empty(1, dtype=torch.bfloat16)

    Arenas.blocks = {3: Bf16Blk()}
    assert ps.planned_marlin_call(Experts(), device=None) == (False, False)
    # the gated kind (no words): the seed's sizing, unchanged
    words.clear()
    assert ps.planned_marlin_call(None, device=None) == (True, False)
    assert ps.scratch_bytes(2048, 10, 2560, 640) == (2048 * 10 * 2560 + 2048 * 10 * 640) * 2


def test_fused_marlin_moe_takes_the_epilogue_only_where_it_holds(monkeypatch):
    """The decision and the plumbing (no card: the GEMM is a recorder; the activation kernel too)."""
    calls = []

    def gemm(a, c, *args, **kw):
        calls.append(dict(c=c, act_kind=kw.get("act_kind", 0), act_clamp=kw.get("act_clamp", 0.0), size_n=kw["size_n"]))
        return c

    seps = []
    # fused_marlin_moe imports the GEMM only under ``if _is_cuda`` (module level): a box without a visible card has no attribute to replace
    # (build machine: AttributeError ... has no attribute 'moe_wna16_marlin_gemm')
    monkeypatch.setattr(FM, "moe_wna16_marlin_gemm", gemm, raising=False)
    monkeypatch.setattr("flliper.kernels.ops.activation.clamped_relu2.clamped_relu2_out", lambda a, out, c, round_first=True: seps.append(c))
    monkeypatch.setattr(FM, "_marlin_act_unchecked", lambda x: False)
    src = pathlib.Path(FM.__file__).read_text()                               # fused_marlin_moe is a registered op: its file
    assert ("act_in_gemm = marlin_act_epilogue(activation, is_gated, clamp_limit, hidden_states.is_cuda, use_atomic_add, gemm1_n, N)"
            in src)
    assert "numel13, numel2 = marlin_cache_numels(M, topk_ids.shape[1], K, N, gemm1_n, act_in_gemm)" in src
    assert "**(dict(act_kind=1, act_clamp=float(clamp_limit)) if act else {})" in src and "if act_in_gemm:\n            pass" in src
    monkeypatch.delenv("FLLIPER_ML5_MARLIN_ACT", raising=False)
    assert FM.marlin_act_on()
    monkeypatch.setenv("FLLIPER_ML5_MARLIN_ACT", "0")
    assert not FM.marlin_act_on()


def test_the_wrapper_hands_the_activation_on(monkeypatch):
    from flliper.jit_kernel import moe_wna16_marlin as W

    seen = {}

    class Mod:
        def moe_wna16_marlin_gemm(self, *args):
            seen["tail"] = args[-3:]

    monkeypatch.setattr(W, "_jit_moe_wna16_marlin_module", lambda dtype: Mod())
    monkeypatch.setattr(W, "_log_marlin_switches", lambda device: None)
    t = torch.zeros(4, 8)
    qt = types.SimpleNamespace(id=7)
    W.moe_wna16_marlin_gemm(t.bfloat16(), torch.zeros(8, 16).bfloat16(), torch.zeros(1), None, torch.zeros(1, 1), None, None, None, None,
                            torch.zeros(1, dtype=torch.int32), torch.zeros(8, dtype=torch.int32), torch.zeros(1, dtype=torch.int32),
                            torch.zeros(1, dtype=torch.int32), torch.zeros(4, 2), 8, 2, False, False, qt, 4, 16, 8,
                            act_kind=1, act_clamp=16.0)
    assert seen["tail"][1:] == (1, 16.0)
    W.moe_wna16_marlin_gemm(t.bfloat16(), torch.zeros(8, 16).bfloat16(), torch.zeros(1), None, torch.zeros(1, 1), None, None, None, None,
                            torch.zeros(1, dtype=torch.int32), torch.zeros(8, dtype=torch.int32), torch.zeros(1, dtype=torch.int32),
                            torch.zeros(1, dtype=torch.int32), torch.zeros(4, 2), 8, 2, False, False, qt, 4, 16, 8)
    assert seen["tail"][1:] == (0, 0.0)


# ------------------------------------------------------------------------------------------------- the compile probe (no device)
def _nvcc():
    for c in (shutil.which("nvcc"), os.path.join(os.environ.get("CUDA_HOME", ""), "bin", "nvcc"), "/usr/local/cuda/bin/nvcc"):
        if c and os.path.isfile(c):
            return c
    return None


class _Stop(Exception):
    pass


def _plan(arch):
    import tvm_ffi.cpp as cpp

    from flliper.jit_kernel import moe_wna16_marlin as W
    from flliper.jit_kernel import utils as ju

    got = {}

    def fake(name, **kw):
        got["name"] = name
        got.update(kw)
        raise _Stop()

    fn = getattr(W._jit_moe_wna16_marlin_module, "__wrapped__", W._jit_moe_wna16_marlin_module)
    with tempfile.TemporaryDirectory(prefix="a1-tvm-") as cache, mock.patch.dict(os.environ, {"TVM_FFI_CACHE_DIR": cache}), \
            mock.patch.object(cpp, "load_inline", fake), ju.override_jit_cuda_arch(*arch):
        with contextlib.suppress(_Stop):
            fn(torch.bfloat16)
    return got


@pytest.mark.skipif(_nvcc() is None, reason="needs nvcc (compile only, no device)")
@pytest.mark.parametrize("arch", [(12, 0), (8, 6)], ids=["sm120", "sm86"])
def test_the_marlin_moe_module_builds(arch):
    import tvm_ffi.libinfo as li

    p = _plan(arch)
    assert "cuda_sources" in p, "load_jit never reached the compiler"
    incs = [li.find_include_path(), li.find_dlpack_include_path()] + list(p.get("extra_include_paths", []))
    with tempfile.TemporaryDirectory(prefix="a1-nvcc-") as d:
        cu = pathlib.Path(d) / "cuda.cu"
        cu.write_text("\n".join(p["cuda_sources"]) + "\n", encoding="utf-8")
        cmd = [_nvcc(), "-c", str(cu), "-o", str(pathlib.Path(d) / "cuda.o"), "-Xcompiler", "-fPIC", f"-arch=sm_{arch[0]}{arch[1]}"] + \
            list(p.get("extra_cuda_cflags", [])) + ["-I" + str(pathlib.Path(i).resolve()) for i in incs]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=5400)
    assert r.returncode == 0, (r.stdout + r.stderr)[-4000:]
