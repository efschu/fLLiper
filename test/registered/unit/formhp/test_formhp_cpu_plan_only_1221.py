# SPDX-License-Identifier: Apache-2.0
"""cauto
(plan_only über eine ContextVar, nur in launch_view, die Zeile nennt den angenommenen Kern). Pinned: planned_tier_kernel()
is the decision after a PASSED self-test for every CPU kernel word (nvfp4 w4a16, int4 w4a16_i4, gguf, grouped, grouped q4way) under
w4a16 and q8 arithmetic -- a refusal without a self-test included; it runs no self-test, loads no library and caches nothing; inside
plan_only() tier_kernel() answers it, outside the decision self-tests and caches as before; launch_view enters plan_only and leaves
nothing behind; the FORMHP-CHUNK-AUTO note names the planned kernel as untested.
MUTANTS caught: tier_kernel without the plan_only branch, planned_tier_kernel mapping grouped to the W4A16 kernel. CPU only."""
from __future__ import annotations

import inspect
import os
import textwrap
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import formhp_chunk_auto as ca  # noqa: E402
from flliper.srt.layers.moe import formhp_cpu_nvfp4_avx2 as k  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

CASES = [(w, q4, a) for w in ("w4a16", "w4a16_i4", "gguf-ggml", "grouped") for q4 in ((False, True) if w == "grouped" else (False,))
         for a in ("w4a16", "q8")]


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for v in ("FLLIPER_FORMHP_CPU_ARITH", "FLLIPER_FORMHP_CPU_W4A16", "FLLIPER_FORMHP_CPU_KERNEL"):
        monkeypatch.delenv(v, raising=False)
    k._reset_tier_kernel_for_tests()
    yield
    k._reset_tier_kernel_for_tests()


def _stub(monkeypatch, word, q4way, arith, calls):
    """The decision's inputs and self-tests, stubbed: the format word, the q4 way, the arithmetic; every self-test PASSES and counts."""
    from flliper.srt import formhp_expert_format as ef
    from flliper.srt.expfmt.kernel_impl import grouped_cpu as gcpu

    monkeypatch.setattr(k, "_expert_format_name", lambda: f"fmt-{word}-{q4way}")
    monkeypatch.setattr(k, "_cpu_word", lambda fmt_name=None: word)
    monkeypatch.setattr(ef, "current", lambda: types.SimpleNamespace(name=word, descriptor="d"))
    monkeypatch.setattr(gcpu, "q4way_active", lambda d: bool(q4way))

    def ok(tag):
        def f(*a, **kw):
            calls.append(tag)
            return True, "stub ok"
        return f

    monkeypatch.setattr(gcpu, "selftest", ok("grouped"))
    monkeypatch.setattr(gcpu, "q4_selftest", ok("q4"))
    monkeypatch.setattr(gcpu, "q4_fmt_word", lambda d: 0)
    monkeypatch.setattr(k, "w4a16_selftest", ok("w4a16"))
    monkeypatch.setattr(k, "w4a16_i4_selftest", ok("i4"))

    def reg(name):
        calls.append("register")
        return k.KERNEL_EXT

    monkeypatch.setattr(k, "register_ext_kernel", reg)
    if arith == "q8":
        monkeypatch.setenv("FLLIPER_FORMHP_CPU_ARITH", "q8")


def _answer(fn):
    try:
        return fn()
    except k.FormhpCpuInt4Unavailable:
        return "refused"


def _planned_is_the_decision(monkeypatch, word, q4way, arith) -> None:
    calls = []
    _stub(monkeypatch, word, q4way, arith, calls)
    planned = _answer(k.planned_tier_kernel)
    assert calls == [] and k._TIER_KERNEL is None and k._TIER_FMT is None and k._TIER_ERR is None   # no self-test, no cache
    k._reset_tier_kernel_for_tests()
    decided = _answer(lambda: k._tier_kernel_decide(k._expert_format_name()))
    assert planned == decided, (word, q4way, arith, planned, decided)


@pytest.mark.parametrize("word,q4way,arith", CASES)
def test_the_planned_kernel_is_the_decision_after_a_passed_selftest(monkeypatch, word, q4way, arith):
    _planned_is_the_decision(monkeypatch, word, q4way, arith)


def test_plan_only_answers_without_selftest_and_outside_the_decision_tests_and_caches(monkeypatch):
    calls = []
    _stub(monkeypatch, "w4a16", False, "w4a16", calls)
    with k.plan_only():
        assert k.tier_kernel() == k.KERNEL_W4A16 and k.tier_kernel() == k.KERNEL_W4A16
    assert calls == [] and k._TIER_KERNEL is None
    assert k.tier_kernel() == k.KERNEL_W4A16 and calls == ["w4a16"] and k._TIER_KERNEL == k.KERNEL_W4A16
    assert k.tier_kernel() == k.KERNEL_W4A16 and calls == ["w4a16"]                  # cached: one self-test a process
    with k.plan_only():
        assert k.tier_kernel() == k.KERNEL_W4A16 and calls == ["w4a16"]             # a decision taken is the plan's answer


def test_the_launch_view_plans_without_selftest_and_names_the_kernel(monkeypatch):
    calls = []
    _stub(monkeypatch, "grouped", False, "w4a16", calls)
    assert not k._PLAN_ONLY.get()
    with ca.launch_view(types.SimpleNamespace(model_path="/m")):
        assert k._PLAN_ONLY.get() and k.tier_kernel() == k.KERNEL_EXT
    assert not k._PLAN_ONLY.get() and calls == [] and k._TIER_KERNEL is None
    note = ca.planned_kernel_note()
    assert note.startswith("cpu_kernel=ext/grouped (plan_only, untested") and calls == []


def _mut(mod, fn, old, new):
    src = textwrap.dedent(inspect.getsource(fn))
    assert src.count(old) == 1, old
    ns = dict(mod.__dict__)
    exec(src.replace(old, new), ns)
    return ns[fn.__name__]


def test_mutant_tier_kernel_without_the_plan_only_branch_is_caught(monkeypatch):
    monkeypatch.setattr(k, "tier_kernel", _mut(k, k.tier_kernel, "if _PLAN_ONLY.get():", "if False:"))
    with pytest.raises(AssertionError):
        test_plan_only_answers_without_selftest_and_outside_the_decision_tests_and_caches(monkeypatch)


def test_mutant_grouped_planned_as_w4a16_is_caught(monkeypatch):
    monkeypatch.setattr(k, "planned_tier_kernel", _mut(k, k.planned_tier_kernel,
                                                       "return KERNEL_W4A16 if gcpu.q4way_active(_ef.current().descriptor) else KERNEL_EXT",
                                                       "return KERNEL_W4A16"))
    with pytest.raises(AssertionError):
        _planned_is_the_decision(monkeypatch, "grouped", False, "w4a16")
