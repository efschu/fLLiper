"""formhp-zcpeer-back-1028: a 3080 that fell out of the ZC plan comes back.

formb143 (6c27ba5a8, LANG bs6) and formb145: FORMHP-ZC base_ms host/peer1/peer2 0.000 / 0.30-0.33 / 0.30-0.33, the
3080s 0 experts in every plan for the rest of the boot (formb129, best LANG: 48-241 a round each). A stage the last plan gave nothing
measured its full compute as base (no assist to be net of), base_by_rows kept it without aging, and nothing ever gave the 3080 a share
to measure again. Checked:

* a sample of a stage without a share lowers its base, never raises it; such a base ages toward its seed every plan;
* while the CPU door binds (GRAPHCLOCK door_binds >= half the layers) a READY 3080 with no share takes a probe of
  FLLIPER_FORMHP_ZC_PEER_PROBE_ROWS experts a layer from the DOOR's count -- the 5090's rows never fall below the plan's;
* within a few plans the dropped 3080 is back in the min-max share; without door binding no probe is planned;
* a stage WITH a share follows its measurement as before (zc3 / zcbase / zcpeer unchanged).
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402,F401

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from test_formhp_zc3_1027 import BS6_DOOR, _world  # noqa: E402

from flliper.srt.layers.moe import formhp_zc as Z  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

L = 2
PEERS = (Z.OWNER_PEER1, Z.OWNER_PEER2)


def _seg(peer_ms: float, host_ms: float, door_binds: int):
    """A GRAPHCLOCK sample (ms per layer); the 3080s' compute over the seat legs (no board word in this world)."""
    return {"host_tier": host_ms * 1e6 * L, "legs": {"seat0": [peer_ms * 1e3] * L, "seat1": [peer_ms * 1e3] * L},
            "door_binds": door_binds}


def _peer_counts(zc):
    return [c.get(Z.OWNER_PEER1, 0) + c.get(Z.OWNER_PEER2, 0) for c in zc.last_counts]


def _check_host_rows_are_the_plans(zc):
    """The 5090's rows = min(its min-max count, z_max) -- the probe never takes from it."""
    for l in range(L):
        n = int(sum(zc.last_counts[l].values()))
        c, _f = Z.plan_owners(n, zc.model)
        assert int((zc.owner_h[l] == Z.OWNER_HOST).sum()) >= min(int(c[Z.OWNER_HOST]), zc.z_max), (zc.last_counts[l], c)


def _drop_the_peers(zc, heat, tier, cpu_row, door_binds):
    """formb143: the 3080s measured busy while they had a share (base up), the next plan gives them nothing."""
    zc.last_rows = 48
    zc.plan(heat, tier, cpu_row, tier_cpu=3, rows=48, door=BS6_DOOR)
    assert all(p > 0 for p in _peer_counts(zc))
    for _ in range(40):
        zc.observe_clock(_seg(peer_ms=3.0, host_ms=0.0, door_binds=door_binds), L)
    zc.plan(heat, tier, cpu_row, tier_cpu=3, rows=48, door=BS6_DOOR)


def test_a_dropped_3080_is_back_within_a_few_plans_while_the_door_binds():
    _a, _sh, zc, tier, cpu_row, heat = _world(R=16)
    _drop_the_peers(zc, heat, tier, cpu_row, door_binds=L)
    back_at = None
    for n in range(1, 9):
        # formb143 between two plans: the 3080 measures its full compute 0.32 ms a layer, the door binds in every layer
        for _ in range(4):
            zc.observe_clock(_seg(peer_ms=0.32, host_ms=0.0, door_binds=L), L)
        zc.plan(heat, tier, cpu_row, tier_cpu=3, rows=48, door=BS6_DOOR)
        _check_host_rows_are_the_plans(zc)
        assert all(p > 0 for p in _peer_counts(zc)), (n, zc.last_counts)  # the probe at least, every plan
        if all(p > 2 * Z._env_int("FLLIPER_FORMHP_ZC_PEER_PROBE_ROWS", 1) for p in _peer_counts(zc)):
            back_at = n
            break
    assert back_at is not None, (zc.last_counts, zc.base_by_rows)
    assert zc.stats["owned_peer"] > 0
    assert "probes=" in zc.line() and "door_bind=1.00" in zc.line()


def test_no_probe_while_the_door_does_not_bind():
    _a, _sh, zc, tier, cpu_row, heat = _world(R=16)
    _drop_the_peers(zc, heat, tier, cpu_row, door_binds=0)
    assert _peer_counts(zc) == [0, 0], zc.last_counts
    assert zc.probes == 0


def test_a_sample_without_a_share_never_raises_the_base_and_the_base_ages_to_the_seed():
    _a, _sh, zc, tier, cpu_row, heat = _world(R=16)
    _drop_the_peers(zc, heat, tier, cpu_row, door_binds=0)
    high = zc.base_by_rows[48][Z.OWNER_PEER1]
    assert high > 0.5  # measured while it had a share
    for _ in range(10):
        zc.observe_clock(_seg(peer_ms=5.0, host_ms=0.0, door_binds=0), L)  # unshared: may not raise it
    assert zc.base_by_rows[48][Z.OWNER_PEER1] <= high + 1e-9
    seed = Z.MEASURED_PEER_BASE_MS
    before = zc.base_by_rows[48][Z.OWNER_PEER1]
    zc.plan(heat, tier, cpu_row, tier_cpu=3, rows=48, door=BS6_DOOR)
    after = zc.base_by_rows[48][Z.OWNER_PEER1]
    assert abs(after - (before + 0.25 * (seed - before))) < 1e-9, (before, after, seed)


def test_the_probe_takes_from_the_door_never_from_the_5090():
    _a, _sh, zc, tier, cpu_row, heat = _world(R=16)
    zc.door_bind_frac = 1.0
    c0 = {Z.OWNER_CPU: 10, Z.OWNER_HOST: 4, Z.OWNER_PEER1: 0, Z.OWNER_PEER2: 3}
    zc.model.available[Z.OWNER_PEER1] = zc.model.available[Z.OWNER_PEER2] = True
    c, _f = zc._probe_peers(c0, zc.model.finish_ms(c0), 1)
    assert c == {Z.OWNER_CPU: 9, Z.OWNER_HOST: 4, Z.OWNER_PEER1: 1, Z.OWNER_PEER2: 3}
    zc.model.available[Z.OWNER_PEER1] = False  # not READY: nothing
    c, _f = zc._probe_peers(c0, zc.model.finish_ms(c0), 1)
    assert c == c0


def test_a_dropped_5090_is_probed_back_while_the_door_binds():
    """formhp-zchost-1028 (formb152 LANG: host 0 a round, base_ms host/peer1/peer2 0.156/0.000/0.039): the 5090 without a share
    takes the probe from the door's count, first in the tier order, and is back in the min-max share within a few plans."""
    _a, _sh, zc, tier, cpu_row, heat = _world(R=16)
    zc.door_bind_frac = 1.0
    c0 = {Z.OWNER_CPU: 10, Z.OWNER_HOST: 0, Z.OWNER_PEER1: 3, Z.OWNER_PEER2: 3}
    zc.model.available[Z.OWNER_PEER1] = zc.model.available[Z.OWNER_PEER2] = True
    c, _f = zc._probe_peers(c0, zc.model.finish_ms(c0), 1)
    assert c == {Z.OWNER_CPU: 9, Z.OWNER_HOST: 1, Z.OWNER_PEER1: 3, Z.OWNER_PEER2: 3}
    # the formb152 state: the 3080s net of their assist at ~0, the 5090 at its full host_tier -- the min-max gives it nothing
    zc.last_rows = 48
    zc.plan(heat, tier, cpu_row, tier_cpu=3, rows=48, door=BS6_DOOR)
    for _ in range(40):
        zc.observe_clock(_seg(peer_ms=0.0, host_ms=0.0, door_binds=L), L)
    zc.base_by_rows[48][Z.OWNER_HOST] = 0.156
    zc._shared_stages = {Z.OWNER_PEER1, Z.OWNER_PEER2}
    zc.plan(heat, tier, cpu_row, tier_cpu=3, rows=48, door=BS6_DOOR)
    assert all(c.get(Z.OWNER_HOST, 0) >= 1 for c in zc.last_counts if c), zc.last_counts
    assert int((zc.owner_h == Z.OWNER_HOST).sum()) >= 1
    back_at = None
    for n in range(1, 9):
        # with its probe share the 5090 measures host_tier net of the modelled assist, like the 3080s
        for _ in range(4):
            zc.observe_clock(_seg(peer_ms=0.0, host_ms=0.13, door_binds=L), L)
        zc.plan(heat, tier, cpu_row, tier_cpu=3, rows=48, door=BS6_DOOR)
        if all(c.get(Z.OWNER_HOST, 0) > 1 for c in zc.last_counts if c):
            back_at = n
            break
    assert back_at is not None, (zc.last_counts, zc.base_by_rows)


def test_no_5090_probe_while_the_door_does_not_bind():
    _a, _sh, zc, tier, cpu_row, heat = _world(R=16)
    zc.door_bind_frac = 0.0
    zc.last_rows = 48
    zc.plan(heat, tier, cpu_row, tier_cpu=3, rows=48, door=BS6_DOOR)
    for _ in range(40):
        zc.observe_clock(_seg(peer_ms=0.0, host_ms=0.0, door_binds=0), L)
    zc.base_by_rows[48][Z.OWNER_HOST] = 5.0
    zc._shared_stages = {Z.OWNER_PEER1, Z.OWNER_PEER2}
    zc.probes = 0
    zc.plan(heat, tier, cpu_row, tier_cpu=3, rows=48, door=BS6_DOOR)
    assert zc.probes == 0
