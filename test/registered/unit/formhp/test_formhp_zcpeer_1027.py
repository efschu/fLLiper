# SPDX-License-Identifier: Apache-2.0
"""formhp-zcpeer-1027: the ZC plan's existing load of a 3080 is its measured COMPUTE per layer, not the seat leg.

formb120 bs6: FORMHP-PEERGRAPH compute_layer_us 0.33 ms, wait_layer_us 0.54 ms (the 3080 idle most of a layer); the plan took the
seat leg (request stored -> partial seen, 0.43 ms; formb121 up to 1.16 ms) as its base against the 5090's 0.02 and handed the 3080s
0 cold experts (cpu/host/peer1/peer2 = 806/485/0/0). Pinned (CPU only):
  * a peer publishes its compute median onto zc_ctl; the host's observe_clock takes it instead of the seat legs;
  * no published value (or the switch off): the seat legs as before.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import types

import numpy as np
import pytest

from flliper.srt.layers.moe import formhp_zc as Z
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_ZC_PEER_COMPUTE_BASE", raising=False)
    yield
    Z.set_share(None)


def _host(share):
    h = types.SimpleNamespace(last_rows=48, share=share, model=types.SimpleNamespace(alpha=1.0), stats={})
    h._assist_ms = lambda st: 0.0
    h._peer_compute_ms = types.MethodType(Z.ZcHost._peer_compute_ms, h)
    h.observe_clock = types.MethodType(Z.ZcHost.observe_clock, h)
    return h


def _seg():
    # host_tier 0.96 ms a layer (ns over 48 layers), seat legs 430 / 440 us
    return {"host_tier": 0.96e6 * 48, "legs": {"seat0": [430.0] * 48, "seat1": [440.0] * 48}}


def test_published_peer_compute_is_the_base_not_the_seat_leg():
    share = types.SimpleNamespace(zc_ctl=np.zeros(16, np.int64))
    Z.set_share(share)
    assert Z.publish_peer_compute(0, 325.6) and Z.publish_peer_compute(1, 330.0)
    h = _host(share)
    h.observe_clock(_seg(), 48)
    tab = h.base_by_rows[48]
    assert tab[Z.OWNER_PEER1] == pytest.approx(0.3256) and tab[Z.OWNER_PEER2] == pytest.approx(0.330)
    assert tab[Z.OWNER_HOST] == pytest.approx(0.96)


def test_no_published_value_or_switch_off_keeps_the_seat_legs(monkeypatch):
    share = types.SimpleNamespace(zc_ctl=np.zeros(16, np.int64))
    h = _host(share)
    h.observe_clock(_seg(), 48)
    assert h.base_by_rows[48][Z.OWNER_PEER1] == pytest.approx(0.430)
    share.zc_ctl[Z.ZC_CTL_PEER_COMPUTE] = 325600
    share.zc_ctl[Z.ZC_CTL_PEER_COMPUTE + 1] = 330000
    monkeypatch.setenv("FLLIPER_FORMHP_ZC_PEER_COMPUTE_BASE", "0")
    h2 = _host(share)
    h2.observe_clock(_seg(), 48)
    assert h2.base_by_rows[48][Z.OWNER_PEER2] == pytest.approx(0.440)


def test_default_on_and_publish_without_board_is_a_no_op():
    from flliper.srt.environ import envs

    assert envs.FLLIPER_FORMHP_ZC_PEER_COMPUTE_BASE.get()
    Z.set_share(None)
    assert not Z.publish_peer_compute(0, 300.0)
