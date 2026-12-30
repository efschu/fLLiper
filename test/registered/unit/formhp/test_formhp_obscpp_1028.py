# SPDX-License-Identifier: Apache-2.0
"""formhp-obscpp-1028: the swap cascade's decode drain (CascadeExecutor.observe_rows) as ONE plan-library call. CPU only.

py-spy formb169 TP0 bs1 (1b67d81a2, pyspy_tp0_bs1_169, DSTEP wall 18.83 ms a round): after_replay ->
_consume -> counts_all 1.05 ms a round on the scheduler thread, of it observe_rows 0.85 ms -- ~20 numpy passes over [48, 512]
(heat, block, since_move, heat_fresh, heat_fresh_dec, the tier bincount), _fresh_decay's gather/scatter 0.20 ms and the
per-layer seed_threshold loop. A decode drain (no prompt row) is now one ctypes call with the GIL released.

Pinned (CPU, plain pytest):
  * repro: a decode drain makes exactly one native call -- before: none (the numpy passes);
  * native == numpy bit for bit over a sequence of drains: every usage array, tier_lookups, the tuner's decode counters,
    exposure / since / win / obs, fresh timestamps unseen and seen, a drain narrower than E and shallower than L, and a
    prompt drain (which takes the numpy path: its cosine blend);
  * FLLIPER_FORMHP_OBSERVE_CPP=0 = the numpy passes.
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

import test_formhp_hostrunde_1027 as H  # noqa: E402
from flliper.srt.layers.moe import formhp_plan_cpp as pc  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

FIELDS = ("heat", "block", "since_move", "heat_fresh", "heat_fresh_dec", "_fresh_t", "_t_prev", "exposure_s", "since",
          "win", "obs")


def _ex(seed=3):
    ex = H._noisy_executor(seed)
    t = {"now": 100.0}
    ex.clock = lambda: t["now"]
    ex._t = t
    return ex


def _drains(ex, seed=5):
    rng = np.random.default_rng(seed)
    L, E = ex.L, ex.E
    out = []
    for i in range(6):
        R = np.floor(rng.gamma(0.5, 2.0, size=(L, E)))
        if i == 2:
            R = R[: L - 5, : E - 7]  # shallower and narrower than the executor
        if i == 4:
            R = R.copy()
            R[3] += 5000.0  # a prompt row: above any threshold
        out.append((100.0 + 0.37 * (i + 1), R))
    return out


def _state(ex):
    st = {f: np.array(getattr(ex, f), copy=True) for f in FIELDS}
    st["tier_lookups"] = dict(ex.tier_lookups)
    st["tuner"] = (ex.tuner.decode_lookups, ex.tuner.decode_windows)
    st["seeds"] = ex.seeds
    return st


def _same(a, b):
    for k in a:
        if isinstance(a[k], np.ndarray):
            if not (a[k].shape == b[k].shape and np.array_equal(a[k], b[k], equal_nan=True)):
                return k
        elif a[k] != b[k]:
            return k
    return None


def test_repro_formb169_a_decode_drain_is_one_native_call(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_OBSERVE_CPP", "1")
    assert pc.enabled()
    real = pc.lib().formhp_observe_rows
    calls = []
    monkeypatch.setattr(pc, "lib", lambda: type("L", (), {"formhp_observe_rows": staticmethod(
        lambda *a: (calls.append(a[0]), real(*a))[1])})())
    ex = _ex()
    R = np.floor(np.random.default_rng(1).gamma(0.5, 2.0, size=(ex.L, ex.E)))
    ex.observe_rows(R)
    assert calls == [ex.L]  # before: no native call -- the numpy passes on the scheduler thread


def test_native_equals_numpy_bit_for_bit_over_a_drain_sequence(monkeypatch):
    a, b = _ex(), _ex()
    for (t, R) in _drains(a):
        a._t["now"] = b._t["now"] = t
        monkeypatch.setenv("FLLIPER_FORMHP_OBSERVE_CPP", "0")
        a.observe_rows(R)
        monkeypatch.setenv("FLLIPER_FORMHP_OBSERVE_CPP", "1")
        b.observe_rows(R)
        diff = _same(_state(a), _state(b))
        assert diff is None, (t, diff)
    assert a.seeds == b.seeds and a.seeds > 0  # the prompt drain ran its blend on both


def test_switch_off_makes_no_native_call(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_OBSERVE_CPP", "0")
    monkeypatch.setattr(pc, "lib", lambda: (_ for _ in ()).throw(AssertionError("native call with the switch off")))
    ex = _ex()
    ex.observe_rows(np.ones((ex.L, ex.E)))
    assert int(ex.win[0]) == 1


@pytest.mark.parametrize("cpp", ["0", "1"])
def test_a_counted_tier_that_holds_no_expert_is_counted_as_zero(monkeypatch, cpp):
    """FINDING boot X3A13 (formhp-exl3-1121, 21.11.): ``IndexError: index 5 is out of bounds for axis 1 with size 5`` in
    ``_observe_rows_native`` -- the per-tier table was sized by the highest OCCUPIED tier. With EXL3 all experts fit on the faster cards;
    the buffer swap emptied the slowest card, and the first decode drain after it killed the scheduler. A tier the executor counts but
    that holds no expert gets 0 lookups; everything else is as with it occupied elsewhere (native == numpy stays pinned above)."""
    monkeypatch.setenv("FLLIPER_FORMHP_OBSERVE_CPP", cpp)
    ex = _ex()
    assert max(int(t) for t in ex.tier_lookups) == 3 and int(np.asarray(ex.tables.tier_of).max()) == 3   # this rig: host, two 3080s, CPU
    ex.tier_lookups[4] = 0                                   # the real rig counts its two V100s as tiers 4 and 5 ...
    ex.tier_lookups[5] = 0                                   # ... and after the buffer swap neither held an expert
    before = dict(ex.tier_lookups)
    R = np.floor(np.random.default_rng(2).gamma(0.5, 2.0, size=(ex.L, ex.E)))
    ex.observe_rows(R)                                       # before: IndexError (the table had 4 columns)
    assert ex.tier_lookups[4] == 0 and ex.tier_lookups[5] == 0
    assert sum(ex.tier_lookups.values()) - sum(before.values()) == int(R.sum())
    assert ex._observe_tier_k(np.zeros((0, 0), np.uint8)) == 6 and ex._observe_tier_k(np.full((2, 2), 7, np.uint8)) == 8
