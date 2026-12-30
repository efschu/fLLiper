# SPDX-License-Identifier: Apache-2.0
"""formhp-peerrtt-1027: the peer round trip of the captured Form B decode window. CPU only.

Pinned here:
  * the pre-arm only while it pays: a pre-armed round that meets a pending control record DECLINES and its armed graph drains (~3 ms of the
    host's layer-0 peer wait) -- ``FormhpPeerGraphRuntime`` keeps an EWMA of "a record was pending at the round start", arms only while it is
    below ``FLLIPER_FORMHP_PEER_PREARM_CTRL_MAX``, feeds it from the pre-armed AND the classic rounds, and re-arms by itself in a quiet stretch;
  * the classic arm's pointer check: the tier-map pointers every round, the full walk every ``POINTER_CHECK_EVERY``-th round;
  * both clocks sample by the PROTOCOL round number (host + peers describe the same rounds, ``sample_rounds=``), the peer line carries the
    decline drain (``ctrl_drain_ms``), the host line the layer-0 / tail split of the peer wait.
"""

from __future__ import annotations

import os
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

import pytest
import torch

import formhp_wp11_kit as kit  # noqa: F401  (the fixtures below need the kit on the path)
import test_formhp_construct_wp11b as cw
from flliper.srt import formhp_graphclock as gc
from flliper.srt import formhp_peer_graph as pg
from flliper.test.ci.ci_register import register_cpu_ci

# fixtures + harness of the pre-arm tests (real kernel bodies on the host simulation, real peers)
from test_formhp_graphclock_1026 import _table  # noqa: E402
from test_formhp_peerpipe_1026 import attach_prearmed, fabric_window_pointers, psim, world  # noqa: E402,F401

register_cpu_ci(est_time=90, suite="base-a-test-cpu")


def _wait(cond, timeout=3.0):
    t0 = time.monotonic()
    while not cond() and time.monotonic() - t0 < timeout:
        time.sleep(0.005)
    return cond()


def _publish_while_armed(w, driver):
    """A control record published while the peers' next round is already armed (the cascade's per-round record)."""
    rep = None
    for _ in range(6):
        cw._skewed_round(w)
        rep = driver.step()
        if rep is not None and rep.programs:
            return rep
    raise AssertionError("the cascade driver never published a record")


# ----------------------------------------------------------------------------------------------------------------------------------
# the pre-arm only while it pays
# ----------------------------------------------------------------------------------------------------------------------------------
def test_ctrl_default_is_below_the_break_even_and_on():
    from flliper.srt.environ import envs

    assert 0.0 < float(envs.FLLIPER_FORMHP_PEER_PREARM_CTRL_MAX.get()) <= 0.25
    assert envs.FLLIPER_FORMHP_PEER_PREARM.get() is True  # the pre-arm itself stays ON; the policy only decides per round


def test_a_declined_round_stops_arming_and_a_quiet_stretch_arms_again(psim, world, fabric_window_pointers, monkeypatch):
    # formhp-ackrel-1028: this pins the decline AT THE REQUEST (a record that comes with the request); an idle armed peer now
    # acks a record published between requests at once (FLLIPER_FORMHP_PEER_ACK_RELEASE, test_formhp_ackrel_1028) -- off here
    monkeypatch.setenv("FLLIPER_FORMHP_PEER_ACK_RELEASE", "0")
    w = world(swap_cfg=cw.hot_cfg())
    grs = attach_prearmed(psim, w)
    w.forward(3)
    w.forward(3)  # armed
    for gr in grs.values():
        _wait(lambda: gr.prearmed >= 1)  # the peer counts a round after its graph is done, a moment after the host's forward returned
        assert gr.arm_worthwhile() and gr.prearmed >= 1, (gr.ctrl_rate, gr.prearmed)
    _publish_while_armed(w, w.world.host.driver)
    w.forward(3)  # the armed graph meets the record: decline (counted), classic replay serves it
    w.forward(3)
    for r, gr in grs.items():
        assert gr.soft_declines["ctrl"] >= 1, gr.soft_declines
        assert gr.ctrl_rate > 0.0
    decl = {r: g.soft_declines["ctrl"] for r, g in grs.items()}
    # one decline from a quiet history lifts the EWMA to 0.125: above the default 0.10, so the next rounds are classic ...
    for gr in grs.values():
        gr.ctrl_rate = pg.CTRL_ALPHA  # exactly one decline, nothing since
        assert not gr.arm_worthwhile()
    base = {r: g.prearmed for r, g in grs.items()}
    w.forward(3)
    for r, gr in grs.items():
        assert gr.arm_skipped >= 1 and gr.prearmed == base[r], (gr.arm_skipped, gr.prearmed, base[r])
    # ... and every record-free classic round decays it: within a handful of rounds the peers arm again
    for _ in range(8):
        w.forward(3)
        if all(g.prearmed > base[r] for r, g in grs.items()):
            break
    for r, gr in grs.items():
        assert gr.prearmed > base[r], (gr.ctrl_rate, gr.arm_skipped, gr.prearmed)
        assert gr.soft_declines["ctrl"] == decl[r], "a quiet stretch must not decline again"
    assert not w.world.errors and cw._maps_equal(w)
    w.close()


def test_records_in_most_rounds_keep_the_peer_classic_and_exact(psim, world, fabric_window_pointers):
    w = world()
    grs = attach_prearmed(psim, w)
    for gr in grs.values():  # before the first round: the peers arm right after it, so the rate must be in place already
        gr.ctrl_rate = 0.7  # the formb69 regime: a record with ~77 % of the rounds
    w.forward(3)
    base = {r: g.prearmed for r, g in grs.items()}
    for _ in range(4):
        w.forward(3)
    for r, gr in grs.items():
        assert gr.prearmed == base[r] and gr.arm_skipped >= 4, (gr.prearmed, gr.arm_skipped)
        assert gr.soft_declines["ctrl"] == 0 and not gr.errors and gr.peer._cursor.broken is None
        assert gr.ctrl_rate < 0.7  # record-free classic rounds feed the EWMA too
    assert not w.world.errors


def test_ctrl_max_one_arms_every_round_the_old_behaviour(psim, world, fabric_window_pointers):
    w = world()
    grs = attach_prearmed(psim, w)
    for gr in grs.values():
        gr.ctrl_max, gr.ctrl_rate = 1.0 + 1e-9, 0.99
    w.forward(3)
    base = {r: g.prearmed for r, g in grs.items()}
    for _ in range(3):
        w.forward(3)
    for r, gr in grs.items():
        assert gr.prearmed >= base[r] + 2 and gr.arm_skipped == 0, (gr.prearmed, gr.arm_skipped)
    assert not w.world.errors


def test_ctrl_max_zero_never_arms_but_serves_exactly(psim, world, fabric_window_pointers):
    w = world()
    grs = attach_prearmed(psim, w)
    for gr in grs.values():
        gr.ctrl_max = 0.0
    for _ in range(4):
        w.forward(3)
    for gr in grs.values():
        assert gr.prearmed == 0 and gr.replays >= 3 and not gr.errors
    assert not w.world.errors


def test_one_decline_is_one_observation(psim, world, fabric_window_pointers, monkeypatch):
    """The decline counts itself; the classic wait loop that applies the same record must not count it a second time."""
    # formhp-ackrel-1028: this pins the decline AT THE REQUEST (a record that comes with the request); an idle armed peer now
    # acks a record published between requests at once (FLLIPER_FORMHP_PEER_ACK_RELEASE, test_formhp_ackrel_1028) -- off here
    monkeypatch.setenv("FLLIPER_FORMHP_PEER_ACK_RELEASE", "0")
    w = world(swap_cfg=cw.hot_cfg())
    grs = attach_prearmed(psim, w)
    w.forward(3)
    w.forward(3)
    before = {r: g.ctrl_rate for r, g in grs.items()}
    assert all(v == 0.0 for v in before.values())
    _publish_while_armed(w, w.world.host.driver)
    w.forward(3)  # decline -> classic
    for gr in grs.values():
        # one decline from 0.0 is exactly CTRL_ALPHA; the classic round that followed would have made it ~0.234 if it had counted again
        assert gr.ctrl_rate == pytest.approx(pg.CTRL_ALPHA, abs=1e-9), gr.ctrl_rate
        assert gr._ctrl_noted is False
    assert not w.world.errors
    w.close()


# ----------------------------------------------------------------------------------------------------------------------------------
# the classic arm's pointer check
# ----------------------------------------------------------------------------------------------------------------------------------
def test_pointer_check_walks_every_tensor_once_per_window_of_rounds_and_after_a_record(psim, world, fabric_window_pointers):
    w = world()
    gr = next(iter(attach_prearmed(psim, w).values()))
    gr.capture_graphs = True
    gr._ptrs = gr._pointers()
    walks = []
    real = gr._pointers
    gr._pointers = lambda: (walks.append(1), real())[1]
    gr._ptr_checks = 0
    for _ in range(2 * pg.POINTER_CHECK_EVERY + 1):
        gr.check_unmoved()
    assert len(walks) == 3, len(walks)  # calls 1, 65, 129
    walks.clear()
    gr.note_ctrl(True)  # a record touched the tables: the next arm walks them all
    gr.check_unmoved()
    assert len(walks) == 1
    gr.check_unmoved()
    assert len(walks) == 1


def test_pointer_check_still_names_a_rebound_tier_map_at_once(psim, world, fabric_window_pointers):
    w = world()
    gr = next(iter(attach_prearmed(psim, w).values()))
    gr.capture_graphs = True
    gr._ptrs = gr._pointers()
    gr._ptr_checks = 5  # a cheap round
    tm = gr.peer.tier_map
    tm.tier_of = tm.tier_of.clone()
    with pytest.raises(pg.FormhpPeerGraphRefused, match="re-bound"):
        gr.check_unmoved()


# ----------------------------------------------------------------------------------------------------------------------------------
# clocks: same-round sampling, the drain, the layer-0 / tail split
# ----------------------------------------------------------------------------------------------------------------------------------
def _stamp_peer(clk, *, layers=3, step=400_000):
    tt = 1_000_000
    for l in range(layers):
        row = clk.trace[l]
        row[pg.T_WAIT_ENTER] = tt
        row[pg.T_WAIT_OK] = tt + 270_000
        row[pg.T_COPY_END] = tt + 274_000
        row[pg.T_STORE_ENTER] = tt + 359_000
        row[pg.T_REQ_STORED] = tt + 370_000
        tt += step


def test_peer_clock_samples_by_the_protocol_round_not_by_its_own_attempts():
    lines = []
    clk = pg.PeerGraphClock(3, "cpu", rank=1, seat=0, every=4, per_line=2, emit=lines.append)
    seen = []
    for rno in (3, 4, 4, 5, 8):  # round 4 is attempted twice (an armed decline, then the classic relaunch): both are the same round
        clk.before(rno)
        seen.append(clk._sampling)
    assert seen == [False, True, True, False, True]
    clk.before(None)  # old callers: the attempt counter
    assert clk._sampling == (clk.rounds % 4 == 0)


def test_decline_drain_and_sample_rounds_are_in_the_peer_line():
    lines = []
    clk = pg.PeerGraphClock(3, "cpu", rank=1, seat=0, every=4, per_line=2, emit=lines.append)
    clk.arm_skipped, clk.ctrl_rate = 7, 0.62
    clk.before(4)  # the armed attempt: layer 0 passed, the other layers drain with abort stamps (WAIT_ENTER only)
    _stamp_peer(clk)
    clk.after_decline("ctrl")
    assert clk._drains == [pytest.approx(0.8)] and clk._decline_samples == 1
    assert clk._sampling is False  # the declined attempt is not read a second time
    for i, rno in enumerate((4, 8)):
        clk.before(rno)
        _stamp_peer(clk)
        clk.after(rows=8, wall_s=0.0012, arm_s=0.0003, replays=i + 1, eager_rounds=0)
    assert len(lines) == 1, lines
    line = lines[0]
    assert "ctrl_drain_ms=0.80/0.80 drain_n=1" in line and "sample_rounds=4,8" in line
    assert "arm_skipped=7 ctrl_rate=0.62" in line
    assert clk._drains == []  # emitted once


def test_decline_of_an_unsampled_attempt_costs_nothing():
    clk = pg.PeerGraphClock(3, "cpu", rank=1, seat=0, every=4, per_line=2, emit=lambda _l: None)
    clk.before(5)
    clk.after_decline("ctrl")
    assert clk._drains == [] and clk._decline_samples == 0


def test_host_clock_samples_by_the_protocol_round_and_names_the_rounds():
    lines = []
    clk = gc.FormhpGraphClock(3, "cpu", every=16, per_line=2, rank=0, emit=lines.append)
    X, D = _table(3)
    clk.xchg_trace.copy_(X)
    clk.door_trace.copy_(D)
    sampled = []
    for rno in (15, 16, 17, 32, 33):  # the replay counter would have sampled replays 0 and 16 of this list: here it is the round that decides
        clk.before_replay(rno)
        sampled.append(clk._ev0 is not None)
        clk.after_replay()
    assert sampled == [False, True, False, True, False]
    assert len(lines) == 1, lines
    kv = gc.parse_clock_line(lines[0])
    assert kv["sample_rounds"] == "16,32"


def test_host_clock_without_a_round_keeps_the_replay_counter():
    clk = gc.FormhpGraphClock(3, "cpu", every=2, per_line=2, rank=0, emit=lambda _l: None)
    got = []
    for _ in range(4):
        clk.before_replay()
        got.append(clk._ev0 is not None)
        clk.after_replay()
    assert got == [True, False, True, False]


def test_host_line_splits_the_peer_wait_into_layer_0_and_the_rest():
    lines = []
    clk = gc.FormhpGraphClock(4, "cpu", every=1, per_line=1, rank=0, emit=lines.append)
    X, D = _table(4, rtt_peer=500_000)
    clk.xchg_trace.copy_(X)
    clk.door_trace.copy_(D)
    clk.before_replay(0)
    clk.after_replay()
    kv = gc.parse_clock_line(lines[0])
    assert kv["pw_l0_us"] == "446.0/446.0" and kv["pw_rest_layer_us"] == "446.0/446.0"
    assert kv["pw_gt100us_layers"] == "4.0" and kv["pw_gt500us_layers"] == "0.0"


def test_host_line_counts_the_rounds_that_began_late_apart_for_either_way_of_the_loads(monkeypatch):
    """ds41-1229: since the switch was turned (FLLIPER_FORMHP_LOAD_TURNS, in the running server)."""
    monkeypatch.delenv("FLLIPER_FORMHP_LOAD_TURNS", raising=False)
    lines = []
    clk = gc.FormhpGraphClock(4, "cpu", every=1, per_line=2, rank=0, emit=lines.append)

    def rounds(*rtt):
        for n in rtt:
            X, D = _table(4, rtt_peer=n)
            clk.xchg_trace.copy_(X)
            clk.door_trace.copy_(D)
            clk.before_replay(0)
            clk.after_replay()
        return gc.parse_clock_line(lines[-1])

    kv = rounds(500_000, 1_500_000)
    assert (kv["pw_l0_gt1ms"], kv["load_turns"]) == ("1/2", "1")
    assert rounds(1_500_000, 1_500_000)["pw_l0_gt1ms"] == "3/4"
    monkeypatch.setenv("FLLIPER_FORMHP_LOAD_TURNS", "0")
    kv = rounds(500_000, 500_000)
    assert (kv["pw_l0_gt1ms"], kv["load_turns"]) == ("0/2", "0")


def test_segments_carry_the_peer_wait_per_layer():
    X, D = _table(5, rtt_peer=300_000)
    seg = gc.segments_from_trace(X, D, 5)
    assert len(seg["peer_wait_l"]) == 5 and sum(seg["peer_wait_l"]) == seg["peer_wait"]
