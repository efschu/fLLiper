# SPDX-License-Identifier: Apache-2.0
"""formhp-zca16-1029: the Q1 conditions on wip/formhp-cpuw4a16-1029 (Q1-cpuw4a16-1131d9447.md). CPU only.

MUSS 1 -- one expf (formhp_det_exp.h) on all three sides of the CPU tier's SwiGLU:
  * the zero-copy assist's host build (formhp_zc_sim, -ffp-contract=off) and the AVX2 door (its own flags, contraction allowed) give the
    same bits over 400k inputs + every edge; both equal an EXACT IEEE emulation of the formula (Fractions: fmaf / multiply / rint rounded
    once each) -- which is what any IEEE device computes (the GPU parity script pins it on the cards: [det-exp] eq 1.0);
  * the header is part of both libraries' cache keys; max error <= 1 ulp against exp in float64.
MUSS 3 -- the host writes each card's assist arithmetic into zc_ctl before the board goes active; a 3080 captures with the environment's
  arithmetic, never runs the CPU self-test, and goes READY only with exactly its word (mismatch / no word = OFF, named, never READY);
  the codes are open (a16 | a8 | a4), a4 is not computable by the assist (OFF).
MUSS 4 -- a failed W4A16 self-test raises (no Q8 fall-back); the door's pool self-test failing stops too (SOLL 1); tier_kernel decides
  once under a lock (SOLL 4); the cost store keys carry the arithmetic (SOLL 2).
"""

from __future__ import annotations

import ctypes
import os
import threading
from fractions import Fraction

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest
import torch

import test_formhp_zc3_1027 as z3
from flliper.srt import formhp_tier_cost as tc
from flliper.srt.layers.moe import formhp_cpu_nvfp4_avx2 as A
from flliper.srt.layers.moe import formhp_zc as Z
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=120, suite="base-a-test-cpu")

N_EMBD, TOPK = z3.N_EMBD, z3.TOPK


# ---------------------------------------------------------------------------------------------------------------------- MUSS 1
def _f32(fr: Fraction) -> float:
    """``fr`` rounded ONCE to the nearest float32 (ties to even); normal range only (the formula's intermediates are)."""
    if fr == 0:
        return 0.0
    sign = -1 if fr < 0 else 1
    a = abs(fr)
    e = a.numerator.bit_length() - a.denominator.bit_length()
    if Fraction(2) ** e > a:
        e -= 1
    m = a / Fraction(2) ** (e - 23)  # in [2^23, 2^24)
    q, r = divmod(m.numerator, m.denominator)
    if 2 * r > m.denominator or (2 * r == m.denominator and q & 1):
        q += 1
    return float(np.float32(sign * q * 2.0 ** (e - 23)))


def _fma(a, b, c):
    return _f32(Fraction(float(a)) * Fraction(float(b)) + Fraction(float(c)))


def _mul(a, b):
    return _f32(Fraction(float(a)) * Fraction(float(b)))


def det_expf_emulated(x: float) -> float:
    """formhp_det_expf, every operation rounded once by IEEE rules (what an IEEE device computes)."""
    x = float(np.float32(x))
    if x != x:
        return x
    if x > float(np.float32(88.72283935546875)):
        return float("inf")
    if x < float(np.float32(-87.33654022216797)):
        return 0.0
    n = float(np.rint(np.float32(_mul(x, np.float32(1.44269504088896341)))))
    r = _fma(-n, np.float32(0.693359375), x)
    r = _fma(-n, np.float32(-2.12194440e-4), r)
    p = float(np.float32(1.9875691500e-4))
    for c in (1.3981999507e-3, 8.3334519073e-3, 4.1665795894e-2, 1.6666665459e-1, 5.0000001201e-1):
        p = _fma(p, r, np.float32(c))
    r2 = _mul(r, r)
    y = _fma(p, r2, r)
    y = _f32(Fraction(y) + 1)
    ni = int(n)
    if ni > 127:
        y = _mul(y, 2.0)
        ni -= 1
    return _mul(y, 2.0 ** ni)


@pytest.fixture(scope="module")
def libs():
    S = Z.sim_lib()
    S.formhp_zc_sim_det_expf.argtypes = [ctypes.c_float]
    S.formhp_zc_sim_det_expf.restype = ctypes.c_float
    D = A.lib()
    D.formhp_door_det_expf.argtypes = [ctypes.c_float]
    D.formhp_door_det_expf.restype = ctypes.c_float
    return S, D


EDGES = [-87.33654, -87.3365, -87.33655, 88.72283, 88.72284, 88.7228, 0.0, -0.0, 1e-30, -1e-30, 0.34657359, -0.34657359, 1.0, -1.0,
         10.0, -10.0, 44.0, -44.0, 87.0, -87.0, float("inf"), float("-inf")]


def test_host_build_and_door_give_the_same_bits(libs):
    S, D = libs
    rng = np.random.default_rng(1029)
    xs = np.concatenate([rng.normal(0, 3, 200000), rng.uniform(-90, 90, 200000), EDGES]).astype(np.float32)
    a = np.array([S.formhp_zc_sim_det_expf(float(v)) for v in xs], np.float32)
    b = np.array([D.formhp_door_det_expf(float(v)) for v in xs], np.float32)
    assert np.array_equal(a.view(np.uint32), b.view(np.uint32))
    nan = np.float32(np.nan)
    assert np.isnan(S.formhp_zc_sim_det_expf(float(nan))) and np.isnan(D.formhp_door_det_expf(float(nan)))
    ref = np.exp(xs.astype(np.float64))
    fin = np.isfinite(ref) & (ref > 1.2e-38) & (ref < 3.4e38)
    ulp = np.abs(a[fin].astype(np.float64) - ref[fin]) / np.spacing(ref[fin].astype(np.float32)).astype(np.float64)
    assert ulp.max() <= 1.0


def test_host_build_equals_the_exact_ieee_emulation(libs):
    """The device computes the same IEEE operations: equal to the emulation = equal to every IEEE implementation (the GPU parity
    script checks the cards themselves)."""
    S, _ = libs
    rng = np.random.default_rng(7)
    xs = np.concatenate([rng.normal(0, 3, 1500), rng.uniform(-88, 88, 1500), EDGES]).astype(np.float32)
    for v in xs:
        got = np.float32(S.formhp_zc_sim_det_expf(float(v)))
        want = np.float32(det_expf_emulated(float(v)))
        assert got.view(np.uint32) == want.view(np.uint32), (float(v), float(got), float(want))


def test_the_header_is_in_both_cache_keys_and_every_swiglu_uses_it():
    here = os.path.dirname(Z.__file__)
    hdr = os.path.join(here, "formhp_csrc", "formhp_det_exp.h")
    assert hdr in Z.SOURCES and hdr in Z.SIM_SOURCES and hdr in A.CSRC_DEPS
    door = open(os.path.join(here, "csrc", "formhp_nvfp4_avx2.cpp")).read()
    assert door.count("(g / (1.f + formhp_det_expf(-g))) * u") == 3 and "std::exp(-g)" not in door
    math = open(os.path.join(here, "formhp_csrc", "formhp_zc_math.cuh")).read()
    code = "\n".join(l.split("//")[0] for l in math.splitlines())  # comments may name the old forms
    assert math.count("return formhp_det_expf(x);") == 2 and "exp((double)" not in code.replace(" ", "")
    assert "std::exp(x)" not in code


# ---------------------------------------------------------------------------------------------------------------------- MUSS 3
def _peer(sh, monkeypatch, w4a16="1"):
    monkeypatch.setenv("FLLIPER_FORMHP_CPU_W4A16", w4a16)
    return Z.PeerZc(sh, device="cpu", seat=0, hidden=N_EMBD, top_k=TOPK, max_rows=8, ptr_fn=lambda p: p)


def test_publish_writes_every_cards_arithmetic_and_the_codes_are_open():
    import types

    sh = types.SimpleNamespace(zc_ctl=np.zeros(16, np.int64))
    out = Z.publish_zc_arith(sh, host_a16=True)
    assert out == {"host": 16, "seat0": 16, "seat1": 16}
    assert int(sh.zc_ctl[Z.ZC_CTL_ARITH_HOST]) == 16 and int(sh.zc_ctl[Z.ZC_CTL_ARITH_SEAT]) == 16
    assert int(sh.zc_ctl[Z.ZC_CTL_ARITH_SEAT + 1]) == 16
    assert {Z.ZC_ARITH_A16, Z.ZC_ARITH_A8, Z.ZC_ARITH_A4} == {16, 8, 4} and Z.ZC_ARITH_A4 not in Z.ZC_ARITH_SUPPORTED
    assert Z.ZC_CTL_ARITH_SEAT + 1 < 16 and Z.ZC_CTL_ARITH_HOST not in (0, 1, 2, 3, 4, 5)  # no overlap with READY / rows / compute


def test_a_peer_never_runs_the_cpu_self_test(monkeypatch):
    arenas, sh, zc, *_ = z3._world(ready=(False, False))
    called = []
    monkeypatch.setattr(A, "tier_kernel", lambda: called.append(1) or A.KERNEL_W4A16)
    pz = _peer(sh, monkeypatch)
    assert pz.a16 == 1 and pz.arith == Z.ZC_ARITH_A16 and called == []


@pytest.mark.parametrize("host_word,env,ready", [(16, "1", "selftest"), (8, "1", False), (0, "1", False), (4, "1", False),
                                                  (16, "0", False)])
def test_ready_only_with_exactly_the_hosts_word(monkeypatch, host_word, env, ready):
    """A peer whose lib() is broken can no longer become a Q8 card: its arithmetic is the environment's and the host's word must match."""
    arenas, sh, zc, *_ = z3._world(ready=(False, False))
    sh.zc_ctl[Z.ZC_CTL_ARITH_SEAT] = host_word
    pz = _peer(sh, monkeypatch, w4a16=env)
    reached = []
    monkeypatch.setattr(Z, "peer_selftest", lambda p, sim=None: (reached.append(1), (False, "stub: stop after the arithmetic gate"))[1])
    assert pz.activate() is False and not pz.ready and int(sh.zc_ctl[0]) == 0
    if ready == "selftest":
        assert reached == [1] and "stub" in pz.failed  # passed the arithmetic gate, stopped at the (stubbed) card test
    else:
        assert reached == [] and "arithmetic mismatch" in pz.failed and Z.arith_name(host_word) in pz.failed


# ---------------------------------------------------------------------------------------------------------------------- MUSS 4, SOLL
def test_a_failed_w4a16_selftest_raises_never_q8(monkeypatch):
    A._reset_tier_kernel_for_tests()
    monkeypatch.setenv("FLLIPER_FORMHP_CPU_W4A16", "1")
    monkeypatch.setattr(A, "w4a16_selftest", lambda: (False, "stub broken build"))
    try:
        with pytest.raises(A.FormhpW4A16Failed, match="stub broken build"):
            A.tier_kernel()
        assert A._TIER_KERNEL is None  # nothing cached: every caller stops, none gets Q8
    finally:
        A._reset_tier_kernel_for_tests()


def test_tier_kernel_decides_once_under_a_lock(monkeypatch):
    A._reset_tier_kernel_for_tests()
    monkeypatch.setenv("FLLIPER_FORMHP_CPU_W4A16", "1")
    calls = []
    gate = threading.Event()

    def slow():
        calls.append(1)
        gate.wait(2.0)
        return True, "stub"

    monkeypatch.setattr(A, "w4a16_selftest", slow)
    try:
        out = []
        ths = [threading.Thread(target=lambda: out.append(A.tier_kernel())) for _ in range(4)]
        for t in ths:
            t.start()
        gate.set()
        for t in ths:
            t.join(5)
        assert calls == [1] and out == [A.KERNEL_W4A16] * 4
    finally:
        A._reset_tier_kernel_for_tests()


def test_pool_selftest_failure_stops_the_door():
    src = open(os.path.join(os.path.dirname(Z.__file__), "formhp_door_runtime.py")).read()
    i = src.index("pool selftest=FAILED")
    assert "raise _k16.FormhpW4A16Failed" in src[i:i + 900]


def test_cost_store_key_carries_the_arithmetic(monkeypatch):
    assert tc.key_of("fp", [1, 2], "cpu") == "fp/1+2MiB/cpu"  # old form without arith
    assert tc.key_of("fp", [1, 2], "cpu", "w4a16") != tc.key_of("fp", [1, 2], "cpu", "q8_0")
    monkeypatch.setattr(A, "tier_is_w4a16", lambda: True)
    assert tc.cpu_arith() == "w4a16"
    monkeypatch.setattr(A, "tier_is_w4a16", lambda: (_ for _ in ()).throw(A.FormhpW4A16Failed("x")))
    assert tc.cpu_arith() == ""


# ---------------------------------------------------------------------------------------------------------------------- the switch
@pytest.mark.parametrize("env,legacy,want", [(None, None, "w4a16"), ("w4a16", None, "w4a16"), ("q8", None, "q8"), ("int8", None, "q8"),
                                             ("q8_0", None, "q8"), (None, "0", "q8"), ("w4a16", "0", "w4a16")])
def test_cpu_arith_switch(monkeypatch, env, legacy, want):
    """FLLIPER_FORMHP_CPU_ARITH = w4a16 | q8: both selectable, default w4a16; an explicit w4a16 wins over the
    legacy W4A16=0; the 3080s' assist follows the same word."""
    for k_, v_ in (("FLLIPER_FORMHP_CPU_ARITH", env), ("FLLIPER_FORMHP_CPU_W4A16", legacy)):
        if v_ is None:
            monkeypatch.delenv(k_, raising=False)
        else:
            monkeypatch.setenv(k_, v_)
    assert A.requested_arith()[0] == want
    assert Z.env_arith() == (Z.ZC_ARITH_A16 if want == "w4a16" else Z.ZC_ARITH_A8)
    A._reset_tier_kernel_for_tests()
    monkeypatch.setattr(A, "w4a16_selftest", lambda: (True, "stub"))
    try:
        assert A.tier_kernel() == (A.KERNEL_W4A16 if want == "w4a16" else A.KERNEL_Q8_FAST)
    finally:
        A._reset_tier_kernel_for_tests()


def test_cpu_arith_typo_is_refused_and_a_failed_w4a16_never_becomes_q8(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_CPU_ARITH", "w4a61")
    with pytest.raises(ValueError, match="w4a61"):
        A.requested_arith()
    monkeypatch.setenv("FLLIPER_FORMHP_CPU_ARITH", "w4a16")
    A._reset_tier_kernel_for_tests()
    monkeypatch.setattr(A, "w4a16_selftest", lambda: (False, "broken"))
    try:
        with pytest.raises(A.FormhpW4A16Failed):
            A.tier_kernel()
    finally:
        A._reset_tier_kernel_for_tests()
