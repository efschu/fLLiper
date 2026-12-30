# SPDX-License-Identifier: Apache-2.0
"""The start's look at the expert chain of a card (formhp_exprec.attach_card): where there is nothing to judge, the card + phase runs Marlin and the start goes on.

It said "selftest=FAILED(no arena block to test on)", "(library has no code for this card)" or "(nvcc not found)" and stopped the start, as it has to for a wrong result. Nothing had been computed. Held here: every such reason is said
once, as what it is, and no expert goes through the chain afterwards; a wrong result stops the start as before, and so does every error out of the test itself.

The chain is off by default (every phase is w4a16 on Marlin): each case switches it on for one phase."""
from __future__ import annotations

import logging
import subprocess
import types

import pytest
import torch

from flliper.srt.layers.moe import formhp_exprec as xp

DEV = "cuda:0"


def _block(**other):
    """What an arena's block shows the chain: two experts of 128 x 64, on the card."""
    t = lambda dtype=torch.int32: types.SimpleNamespace(is_contiguous=lambda: True, device=torch.device(DEV), dtype=dtype)
    return types.SimpleNamespace(**{**dict(num_experts=2, hidden=128, inter=64, w13=t(), s13=t(), w2=t(), s2=t(), gs13=t(torch.bfloat16), gs2=t(torch.bfloat16)), **other})


@pytest.fixture
def start(monkeypatch, tmp_path):
    """``start(block, sup=1, ran=...)`` -> what attach_card returns on a 5090 whose decode is switched to w4a8."""
    for n in [*xp.ENV.values(), xp.MASTER_ENV, xp.W16_KERNEL_ENV, xp.PF_FP4_ENV, xp.ON_FAIL_ENV, xp.ARENA_5090_PREFILL_ENV]:
        monkeypatch.delenv(n, raising=False)
    monkeypatch.setenv(xp.ENV[(xp.CARD_5090, xp.DECODE)], xp.W4A8)
    monkeypatch.setenv("FLLIPER_FORMHP_EXPREC_LIB_DIR", str(tmp_path))
    monkeypatch.setattr(xp, "card_of", lambda dev: xp.CARD_5090)
    monkeypatch.setattr(xp, "_capturing", lambda: False)
    for name, fresh in (("_FAILED", {}), ("_FAILED_SAID", set()), ("_IN_FORCE", {}), ("_LIB", None)):
        monkeypatch.setattr(xp, name, fresh)
    ran = []

    def go(block, sup=1, test=lambda *a, **k: (True, "ok", {})):
        if sup is not None:
            monkeypatch.setattr(xp, "lib", lambda: types.SimpleNamespace(formhp_exprec_device_supported=lambda i: sup))
        monkeypatch.setattr(xp, "selftest", lambda *a, **k: ran.append(a) or test(*a, **k))
        return xp.attach_card(types.SimpleNamespace(blocks={} if block is None else {0: block}), DEV, "host", emit=lambda s: None)

    go.ran = ran
    return go


def _decide():
    with xp.phase_scope(xp.DECODE):
        return xp.decide(types.SimpleNamespace(device=torch.device(DEV), shape=(8, 128)))


def _no_tool(monkeypatch, missing):
    monkeypatch.delenv("NVCC", raising=False)
    monkeypatch.setattr(xp.shutil, "which", lambda name: None if name == missing else "/usr/bin/" + name)
    real = xp.os.path.exists
    monkeypatch.setattr(xp.os.path, "exists", lambda p: False if str(p).endswith("nvcc") else real(p))


CASES = {
    "a card without experts": (dict(block=None), "no arena block to test on", logging.WARNING),
    "a library for other cards": (dict(block=_block(), sup=0), "the library has no code for this card (supported=0)", logging.WARNING),
    "rows that are no multiple of 64": (dict(block=_block(hidden=100)), "not made for these weights: hidden 100 / inter 64 not multiples of 64", logging.WARNING),
    "scales of another kind": (dict(block=_block(gs2=types.SimpleNamespace(is_contiguous=lambda: True, device=torch.device(DEV), dtype=torch.float32))), "Marlin global scales are not bf16", logging.WARNING),
    "no make on this machine": (dict(block=_block(), sup=None), "no library: make not found", logging.WARNING),
    "no nvcc on this machine": (dict(block=_block(), sup=None), "no library: nvcc not found", logging.WARNING),
    "a library that does not build": (dict(block=_block(), sup=None), "no library: build failed", logging.ERROR),
}


@pytest.mark.parametrize("on_fail", ["abort", "w4a16"])
@pytest.mark.parametrize("case", CASES)
def test_nothing_to_judge_is_said_once_and_the_card_runs_marlin(start, monkeypatch, caplog, case, on_fail):
    """MUTANTS (as it was: ExprecSelftestFailed; the reason is not kept: decide() still sends the experts through the chain; the reason counts as a failed test: an ERROR about a failed self-test with the first call)."""
    how, why, level = CASES[case]
    monkeypatch.setenv(xp.ON_FAIL_ENV, on_fail)
    if "make" in why or "nvcc" in why:
        _no_tool(monkeypatch, "make" if "make" in why else "nvcc")
    if "build" in why:
        monkeypatch.setenv("NVCC", "/usr/bin/nvcc")
        monkeypatch.setattr(xp.shutil, "which", lambda name: "/usr/bin/" + name)
        monkeypatch.setattr(xp.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 2, "", "formhp_exprec_kernels.cu(7): error: nothing I know"))
    with caplog.at_level(logging.INFO, logger=xp.logger.name):
        res = start(**how)
        assert _decide() is None and _decide() is None, "no expert goes through a chain nobody has looked at"
    assert res == {xp.DECODE: xp.W4A16, xp.PREFILL: xp.W4A16} and not start.ran, "nothing was computed"
    assert xp._IN_FORCE[0][xp.DECODE] == (xp.W4A16, "marlin")
    said = [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert [r.levelno for r in said] == [level] and "FAILED" not in said[0].getMessage()
    assert f"phase={xp.DECODE} arith=w4a8 selftest=NOT APPLICABLE(" in said[0].getMessage() and why in said[0].getMessage()


def _broke_off(*a, **k):
    raise xp.ExprecUnavailable("run refused: workspace too small")


FAILURES = {
    "a wrong result": lambda *a, **k: (False, "vs float64 oracle rel_rms 0.4", {}),
    "a run the library refuses": _broke_off,
    "an error of the card": lambda *a, **k: (_ for _ in ()).throw(RuntimeError("CUDA error: an illegal memory access was encountered")),
}


@pytest.mark.parametrize("what", FAILURES)
def test_a_test_that_ran_and_did_not_pass_stops_the_start_as_before(start, monkeypatch, caplog, what):
    """MUTANT (every ExprecUnavailable is a kernel that does not fit): the refused run goes on with Marlin and nobody hears of it."""
    with pytest.raises(xp.ExprecSelftestFailed, match=r"phase=decode arith=w4a8 selftest=FAILED\("):
        start(_block(), test=FAILURES[what])
    assert len(start.ran) == 1
    monkeypatch.setenv(xp.ON_FAIL_ENV, "w4a16")
    with caplog.at_level(logging.ERROR, logger=xp.logger.name):
        assert start(_block(), test=FAILURES[what])[xp.DECODE] == xp.W4A16 and _decide() is None
    assert any("selftest=FAILED(" in r.getMessage() for r in caplog.records)


def test_a_passed_test_puts_the_chain_in_force(start):
    assert start(_block())[xp.DECODE] == xp.W4A8 and len(start.ran) == 1
    assert xp._IN_FORCE[0][xp.DECODE] == (xp.W4A8, "exprec") and _decide().arith == xp.W4A8


def test_an_error_nobody_named_is_no_reason_of_its_own(start, monkeypatch):
    """What goes wrong while it is asked whether the chain fits is a failed look, not a kernel that does not fit."""
    monkeypatch.setattr(xp, "lib", lambda: (_ for _ in ()).throw(OSError("libcudart.so.13: cannot open shared object file")))
    with pytest.raises(xp.ExprecSelftestFailed, match="OSError: libcudart"):
        start(_block(), sup=None)
