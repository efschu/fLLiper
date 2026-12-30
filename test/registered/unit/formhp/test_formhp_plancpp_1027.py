# SPDX-License-Identifier: Apache-2.0
"""formhp-plancpp-1027: the C++ per-layer swap plan equals the Python rule (plan_lfu_layer) item for item.

py-spy formb124 TP0: 40 % of the scheduler thread's GIL time was the swap plan. CPU only; g++ builds the library.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest

from flliper.srt.layers.moe import formhp_plan_cpp as pc
from flliper.srt.layers.moe import formhp_swap_cascade as sc
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")


def _key(it):
    if isinstance(it, sc.SwapChain):
        h0, h1 = it.hops
        return ("chain", h0.promote, h0.demote, h0.promote_from, h0.demote_from, h0.gain,
                h1.promote, h1.demote, h1.promote_from, h1.demote_from, h1.gain, it.gain)
    return ("pair", it.promote, it.demote, it.promote_from, it.demote_from, it.gain)


def _world(rng, E=128, host=40, peer=24):
    tier = np.full(E, 3, dtype=np.int64)
    perm = rng.permutation(E)
    tier[perm[:host]] = 0
    tier[perm[host:host + peer]] = 1
    tier[perm[host + peer:host + 2 * peer]] = 2
    u = rng.gamma(0.6, 4.0, size=E)
    u[rng.random(E) < 0.15] = 0.0
    u = np.round(u, 2)  # ties exercise the id tie-break
    return u, tier


@pytest.mark.parametrize("seed", range(40))
@pytest.mark.parametrize("step", ["all", "host", "peers"])
def test_cpp_plan_equals_python(seed, step):
    assert pc.enabled(), pc._BROKEN
    rng = np.random.default_rng(seed)
    u, tier = _world(rng)
    s = sc.CascadeSettings()
    pinned = frozenset(rng.choice(len(u), size=int(rng.integers(0, 6)), replace=False).tolist()) or None
    excl = set(rng.choice(len(u), size=int(rng.integers(0, 4)), replace=False).tolist()) or None
    revset = set(rng.choice(len(u), size=10, replace=False).tolist())
    rev = (lambda e, d: d == -1 and e in revset) if seed % 2 else None
    boost = 1.0 + float(rng.integers(0, 3))
    bw = {1: 1.0, 2: float(rng.choice([1.0, 0.5, 2.0]))}
    kw = dict(tier_class=sc.DEFAULT_TIER_CLASS, class_pairs=sc.ALL_CLASS_PAIRS, pinned=pinned, reversing=rev,
              gap_boost=boost, peer_bw=bw, step=step, exclude=excl)
    g_py, g_cpp = {}, {}
    a = sc.plan_lfu_layer(u, tier, s, gated=g_py, **kw)
    b = pc.plan_lfu_layer_cpp(u, tier, s, gated=g_cpp, **kw)
    assert [_key(x) for x in a] == [_key(x) for x in b]
    assert {k: g_py.get(k, 0) for k in ("gap", "pingpong", "chain")} == {k: g_cpp.get(k, 0) for k in ("gap", "pingpong", "chain")}


def test_rev_arrays_equal_callable():
    rng = np.random.default_rng(7)
    u, tier = _world(rng)
    s = sc.CascadeSettings()
    revset = set(range(0, 128, 5))
    rev = lambda e, d: d == -1 and e in revset  # noqa: E731
    rdn = np.asarray([e in revset for e in range(128)], dtype=np.uint8)
    kw = dict(tier_class=sc.DEFAULT_TIER_CLASS, class_pairs=sc.ALL_CLASS_PAIRS, gap_boost=2.0)
    a = pc.plan_lfu_layer_cpp(u, tier, s, reversing=rev, **kw)
    b = pc.plan_lfu_layer_cpp(u, tier, s, rev_dn=rdn, rev_up=np.zeros(128, np.uint8), **kw)
    assert [_key(x) for x in a] == [_key(x) for x in b]


def test_reversing_arrays_equal_reversing_fn():
    import types

    from flliper.srt.layers.moe.formhp_swap_tune import ROUTES

    rng = np.random.default_rng(3)
    E = 64
    ex = types.SimpleNamespace(
        last_dir=[rng.integers(-1, 2, size=E)], last_route=[rng.integers(-1, len(ROUTES), size=E)],
        since_move=[rng.random(E) * 10.0])
    gaps = {r: float(rng.random() * 8.0) for r in ROUTES}
    fn = sc.CascadeExecutor.reversing_fn(ex, 0, gaps)
    up, dn = sc.CascadeExecutor.reversing_arrays(ex, 0, gaps)
    assert dn.tolist() == [int(fn(e, -1)) for e in range(E)]
    assert up.tolist() == [int(fn(e, +1)) for e in range(E)]


def test_switch_default_on():
    from flliper.srt.environ import envs

    assert envs.FLLIPER_FORMHP_PLAN_CPP.get()


def _prog_key(p):
    sw = p.swap
    return (int(p.layer), int(sw.promote), int(sw.demote), int(sw.promote_from), int(sw.demote_from), float(sw.gain),
            tuple(p.new_promote), tuple(p.new_demote), p.path)


@pytest.mark.parametrize("seed", range(12))
def test_whole_plan_cpp_batch_equals_python(seed, monkeypatch):
    import copy

    import test_formhp_swap_lfu_1026 as lf

    rng = np.random.default_rng(100 + seed)
    L = 6
    ex = lf.lexec(lf.tables(L), lf.lsettings())
    ex.heat[:] = np.round(rng.gamma(0.6, 4.0, size=ex.heat.shape), 2)
    ex2 = copy.deepcopy(ex)
    monkeypatch.setenv("FLLIPER_FORMHP_PLAN_CPP", "0")
    a = ex.plan_programs()
    monkeypatch.setenv("FLLIPER_FORMHP_PLAN_CPP", "1")
    b = ex2.plan_programs()
    assert [_prog_key(p) for p in a[0]] == [_prog_key(p) for p in b[0]]
    assert a[1] == b[1] and a[3] == b[3]
    assert {k: ex.gated.get(k, 0) for k in ("gap", "pingpong", "chain", "cap")} == \
        {k: ex2.gated.get(k, 0) for k in ("gap", "pingpong", "chain", "cap")}
