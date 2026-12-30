# SPDX-License-Identifier: Apache-2.0
"""formhp-ackrel-1028: an idle pre-armed peer round is released when a table record waits for its ack.

Repro of formb168 (boot ``..._57376eae9d_1028_212617``, bench): 6 of 8 chunk rooms were refused
"ElasticRefused: the last table record is not acked by both peers yet" (/ :23 / :30 ...): the hand-back's fill published a
COMMIT while the 3080s' next round was already armed, the armed layer-0 spin watches only the request flag, and the record was
applied + acked only when the NEXT request arrived -- so the long request that came in between ran its first pass narrow (1280-1984
rows, ~0.85-0.95 s each). Here: a COMMIT published while both peers sit armed and idle must be acked WITHOUT another forward, on both
drivers (the Python pre-arm and the C++ loop); with FLLIPER_FORMHP_PEER_ACK_RELEASE=0 it waits for the next request (the old way).
CPU world (the simulated kernels block in their spin like the device).
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

import test_formhp_construct_wp11b as cw  # noqa: E402
import test_formhp_peerloop_1027 as pl  # noqa: E402
import test_formhp_peerpipe_1026 as pp  # noqa: E402
from test_formhp_peerpipe_1026 import fabric_window_pointers, psim, world  # noqa: E402,F401


def _publish_while_armed(w):
    driver = w.world.host.driver
    for _ in range(6):
        cw._skewed_round(w)
        rep = driver.step()  # a COMMIT published while the peers' next round is already armed (no request yet)
        if rep is not None and rep.programs:
            return rep
    return None


def _acked_within(parts, s):
    t0 = time.monotonic()
    while time.monotonic() - t0 < s:
        if parts.control.acked():
            return True
        time.sleep(0.005)
    return parts.control.acked()


@pytest.mark.parametrize("mode", ["py", "cpp"])
def test_a_commit_published_while_armed_and_idle_is_acked_without_a_request(psim, world, fabric_window_pointers, mode):
    w = world(swap_cfg=cw.hot_cfg())
    grs = pp.attach_prearmed(psim, w) if mode == "py" else pl.attach_cpp(psim, w)
    parts = w.world.host
    w.forward(3)
    w.forward(3)  # every peer is armed for the next round
    rep = _publish_while_armed(w)
    assert rep is not None and rep.programs
    assert _acked_within(parts, 2.0), "the COMMIT waited in the armed peers for the next request (formb168: 'not acked yet')"
    w.forward(3)  # the next rounds stay exact, the maps agree
    w.forward(3)
    assert parts.control.acked() and cw._maps_equal(w)
    for gr in grs.values():
        assert getattr(gr, "ack_releases", 0) >= 1, gr.soft_declines
        assert gr.arm_worthwhile()  # an early release is not a ctrl_rate observation
    assert not w.world.errors
    if mode == "cpp":
        pl._stop(w, grs)
    w.close()


def test_switch_off_keeps_the_record_waiting_for_the_request(psim, world, fabric_window_pointers, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PEER_ACK_RELEASE", "0")
    w = world(swap_cfg=cw.hot_cfg())
    grs = pp.attach_prearmed(psim, w)
    parts = w.world.host
    w.forward(3)
    w.forward(3)
    rep = _publish_while_armed(w)
    assert rep is not None and rep.programs
    assert not _acked_within(parts, 0.3)
    w.forward(3)
    w.forward(3)
    assert parts.control.acked() and cw._maps_equal(w)
    assert all(getattr(gr, "ack_releases", 0) == 0 for gr in grs.values())
    w.close()
