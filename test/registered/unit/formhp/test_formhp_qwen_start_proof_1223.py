# SPDX-License-Identifier: Apache-2.0
"""qwen-uebertrag-1223: what the next start runs of the changes since its last good one (92787686a3), called on objects their own constructors built.

Before every start a test for each changed function that runs in it, with the real class -- a stand-in cost the 95B a start (842b40d0ee). start_beleg.py named these gaps:
the three rules of the peer room (experts' f20c432bb1) had only been run on drivers made by ``__new__``, and the partner scratch's own look into the kernels' module not at all."""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

import test_formhp_swap_cascade_1026 as CS  # noqa: E402
import test_formhp_vramboss_s4d_1109 as S4  # noqa: E402
from flliper.srt.layers.moe import formhp_bufswap_exec as BX  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as sc  # noqa: E402

built, ctl = CS.built, S4.ctl
pytestmark = CS.pytestmark


class Exchange:
    """The buffer-swap executor's three words the rules use."""

    def __init__(self, busy=False):
        self.busy, self.pf2b_hold, self.said = busy, None, []

    def idle_for_pf2b(self):
        return not self.busy

    def hold_for_pf2b(self, on, why=""):
        self.pf2b_hold = why if on else None
        self.said.append((bool(on), why))


@pytest.fixture
def drv(built, tmp_path, monkeypatch):
    for k in (sc.PEER_ROOM_BUFSWAP_ENV, sc.PEER_ROOM_NO_CPU_DST_ENV):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("FLLIPER_FORMHP_PEER_RELAY", "0")
    world, engine, _col, _g, _c = CS._world(built, tmp_path, background=False)
    d = world.host.driver
    assert type(d) is sc.CascadeSwapDriver and "executor" in d.__dict__
    yield d
    world.close()
    d.close()
    engine.close()


def test_the_idle_boundary_of_a_start_without_a_room(drv):
    """Every idle boundary beside the exchange, from the first one on: no room asked for, nothing done, nothing raised."""
    assert drv.__dict__.get("_bufswap") is None
    for _ in range(3):
        assert drv._peer_room_plan_now() is False
        drv._peer_room_hold_end()
    drv._bufswap = bx = Exchange()
    assert drv._peer_room_plan_now() is False and bx.said == [] and not drv.skips.get("peer_room_bufswap_errors")


def test_a_hold_without_a_room_ends_at_the_next_boundary(drv):
    drv._bufswap = bx = Exchange()
    bx.pf2b_hold = BX.PEER_ROOM_HOLD
    assert drv._peer_room_plan_now() is False
    assert bx.pf2b_hold is None and bx.said == [(False, "peer room over")] and not drv.skips.get("peer_room_bufswap_errors")
    bx.pf2b_hold = "an episode"                                       # an episode's hold is the episode's
    drv._peer_room_hold_end()
    assert bx.pf2b_hold == "an episode"


def test_a_room_of_a_wide_pass_on_the_really_built_driver(drv, ctl, monkeypatch):
    """The warm phases' wide passes ask a 3080 for room: the request, its plan, and what happens when the tail's experts have no partner home -- it fails by name and nothing stands still."""
    S4._attach(drv, ctl)
    jobs = []
    monkeypatch.setattr(sc.CascadeSwapDriver, "_launch_peer_moves", lambda self, moves, kind: jobs.append((kind, len(moves))) or True)
    drv._bufswap = bx = Exchange()
    layers = range(int(drv.executor.tables.tier_of.shape[0]))
    drv.peer_room_request(1, {int(l): 0 for l in layers}, 100.0)
    state = (drv._peer_room_req.get(1) or {}).get("state")
    ok = drv._peer_room_plan_now()
    assert not drv.skips.get("peer_room_bufswap_errors"), drv.skips
    if state == "want-out" and drv.skips.get("peer_room_cpu_dst"):
        assert ok is False and jobs == [] and 1 not in drv._peer_room_req and bx.pf2b_hold is None and bx.said == []
    else:
        # this small world: the plan ran through and named its end ("peer-out-short": the tail's experts are held)
        assert ok is True and len(jobs) == 1 and jobs[0][0].startswith(("peer-out:1:", "peer-out-short:1:"))


def test_hopeless_is_asked_with_the_real_books(drv, ctl):
    S4._attach(drv, ctl)
    drv.peer_room_request(1, {0: 0}, 50.0)
    gpu, cpu = [(0, 1, 1, 0, 2, 0)], [(0, 1, 1, 0, sc.TIER_CPU, 0)]
    assert drv._peer_room_hopeless(gpu, "peer-out:1:1") is False
    assert drv._peer_room_hopeless(cpu, "peer-back:1:1") is False
    assert drv._peer_room_hopeless(gpu + cpu, "peer-out:1:1") is True and drv.skips["peer_room_cpu_dst"] == 1 and 1 not in drv._peer_room_req


def test_the_partner_scratch_finds_the_kernels_own_module():
    """formhp_peer_scratch._fm: a rank that holds its card asks the call's own module; it has to load, and to have the word asked for."""
    from flliper.srt.layers.moe import formhp_peer_scratch as ps

    m = ps._fm()
    assert m.__name__.endswith("fused_marlin_moe") and callable(m.marlin_use_atomic_add)
