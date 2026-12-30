# SPDX-License-Identifier: Apache-2.0
"""v100-1225 (FORMHP-RECORD-ROUND): a switch between two rounds does not reach a V100 before the round that is launched already.

The record of a switch goes onto the compute stream, behind the round that is on the cards. That holds for a partner whose window is its own memory. A V100's window lies in the host's memory, and what the host has in its own is
stored there at once: it overtook the launched round, and a V100 that had not begun it computed it by the new table, everybody else by the old one.

The world is test_formhp_flip_record_stream_1222's: the real host runtime and two real partner runtimes on their threads, the real control channel, exact sums. One partner is a 3080 (what the driver sends reaches it behind the
round), the other a V100 (at once: the real transport's word on that is the first case). The switch is the driver's own ``_flip_local_and_send``."""
from __future__ import annotations

import os
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

import test_formhp_blind_arm_1225 as BA  # noqa: E402
from test_formhp_flip_record_stream_1222 import _env, fabric_window_pointers, sim, world  # noqa: E402, F401
from flliper.srt.formhp_placement import TIER_PEER1, TIER_PEER2  # noqa: E402
from flliper.srt.layers.moe import formhp_control as FC  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as SC  # noqa: E402
from flliper.srt.layers.moe import formhp_transport as TR  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=60, suite="base-a-test-cpu")
FR = BA.FR
D = SC.CascadeSwapDriver


def test_what_the_host_has_in_its_memory_is_in_a_v100s_window_at_once():
    """The transport of a V100's seat, asked itself: neither the record nor its flag waits for anything."""
    lay = types.SimpleNamespace(window_bytes=256, total=768, span=lambda rank, off, n: (rank * 256 + off, rank * 256 + off + n))
    win = types.SimpleNamespace(layout=lay, tensor=torch.zeros(768, dtype=torch.uint8), pinned=False)
    win.view = lambda rank, off=0, n=256: win.tensor[rank * 256 + off:rank * 256 + off + n]
    host = TR.HostStagedExchangeTransport(win, 0)
    rec = torch.arange(32, dtype=torch.uint8)
    host.stage(rec)
    host.put(2, rec.data_ptr(), 32, 64)
    host.set_flag(2, 0, 7)
    assert torch.equal(win.view(2, 64, 32), rec) and int(win.view(2, 0, 4).view(torch.uint32)) == 7
    assert host.stats["direct_flags"] == 1 and host.stats["async_puts"] == 0


class Between:
    """The tick in front of round R+1 while round R is launched: the driver switches. What it puts on the compute stream (the 5090's table, the 3080's record) happens behind R, the V100's record now."""

    def __init__(self, f, monkeypatch, v100=2):
        self.f, self.later, self.v100, self.on = f, [], v100, False
        ex = f.hc.ex
        for name in ("_put_payload", "_write_flag"):
            real = getattr(ex, name)

            def put(peer, *a, _real=real, **k):
                if self.on and int(peer) != self.v100:
                    a = tuple(x.clone() if isinstance(x, torch.Tensor) else x for x in a)
                    self.later.append(lambda: _real(peer, *a, **k))
                else:
                    _real(peer, *a, **k)

            monkeypatch.setattr(ex, name, put)
        edit, digest = FC.apply_cells, FC.tier_map_digest
        monkeypatch.setattr(SC, "apply_cells", lambda tm, cells, non_blocking=False: self.later.append(lambda: edit(tm, cells)))
        monkeypatch.setattr(SC, "tier_map_digest", lambda tm, prefer_host=False: digest(tm, extra=np.asarray(self.cells, np.int64)))
        monkeypatch.setattr(FC, "flag_in_host_memory", lambda _ex, peer: int(peer) == self.v100, raising=False)
        if v100 is not None:
            f.hc.lazy_seats = frozenset({sorted(ex.geometry.peers).index(v100)})
        d = self.d = D.__new__(D)
        tm = f.tm
        d.live_map, d.control, d.seat_of_tier = tm, f.hc, {TIER_PEER1: 0, TIER_PEER2: 1}
        d.executor = types.SimpleNamespace(tables=types.SimpleNamespace(tier_of=tm.tier_of.numpy().astype(np.int64), slot_of=tm.slot_of.numpy().astype(np.int64), cpu_row=tm.cpu_row.numpy().astype(np.int64)))
        d.commit_ev_stats, d._commit_pending = {}, []
        d._replay_tick, d._events_ok, d._note_record = True, lambda: True, lambda: None

    def switch(self, tier, pick=0, launched=1):
        """``launched`` rounds are on their way: the round the driver is about to launch comes behind them (on the device a launch moves the count on, here a round's end does)."""
        self.d.host = types.SimpleNamespace(round_no=int(self.f.host.round_no) + launched)
        self.cells, tm = self.f.cells(tier=tier, pick=pick), self.f.tm
        moves = [(l, e, int(tm.tier_of[l, e]), int(tm.slot_of[l, e]), to, row) for l, e, to, row, _r in self.cells.tolist()]
        job = types.SimpleNamespace(id=1, ring=True, ring_cells=self.cells, moves=moves, programs=[], bufswap=True)
        self.on = True
        try:
            D._flip_local_and_send(self.d, job)
        finally:
            self.on = False

    def through(self):
        """The compute stream is past round R."""
        for fn in self.later:
            fn()
        self.later = []


@pytest.mark.parametrize("tier", [TIER_PEER2, TIER_PEER1])
def test_a_switch_while_a_round_is_launched_leaves_that_round_to_the_old_table_on_every_card(sim, world, fabric_window_pointers, monkeypatch, tier):  # noqa: F811
    """The V100's experts (TIER_PEER2) and, for the sake of completeness, the 3080's."""
    f = BA._flip(world, sim)
    b = Between(f, monkeypatch)
    for i in range(3):
        FR._armed(f)
        res = f.round(3, at={0: lambda: b.switch(tier)}, check=False)        # sent before the cards got the first request of the round that is launched
        assert not res.bad, f"switch {i}: {len(res.bad)} of 4 layers of the launched round were summed with two tables"
        b.through()
        f.spoil_vacated()
        assert not f.round(3).bad                                            # the round behind it: the new table, everywhere
        f.settled(i + 1)
    assert b.d.commit_ev_stats["dated"] == 3
    f.w.close()


def test_mutant_without_the_round_the_v100_is_ahead(sim, world, fabric_window_pointers, monkeypatch):  # noqa: F811
    """The error itself: the record as it was sent."""
    f = BA._flip(world, sim)
    b = Between(f, monkeypatch)
    monkeypatch.setattr(D, "_send_dated", lambda self, cells, fp, job: self.control.send(cells, fp, kind=FC.KIND_COMMIT, job=job.id))
    FR._armed(f)
    assert f.round(3, at={0: lambda: b.switch(TIER_PEER2)}, check=False).bad
    b.through()
    assert not f.round(3, check=False).bad                                   # one round later they agree again: nobody says a word
    f.settled(1)
    f.w.close()


def test_with_no_round_launched_every_card_takes_it_over_at_once(sim, world, fabric_window_pointers, monkeypatch):  # noqa: F811
    """The round it names is the one the cards are armed for: no card waits for a request to take it over."""
    f = BA._flip(world, sim)
    b = Between(f, monkeypatch)
    for i in range(2):
        FR._armed(f)
        b.switch(TIER_PEER2 if i else TIER_PEER1, launched=0)
        b.through()
        f.settled(i + 1)
        assert not f.round(3).bad
    f.w.close()


@pytest.mark.parametrize("why", ["no V100", "round 0", "stamps off", "forbidden", "a card without rounds", "lanes"])
def test_the_record_goes_out_without_a_round_where_nobody_needs_or_reads_one(monkeypatch, why):
    st = FR._Streams()
    st.patch(monkeypatch)
    d = FR._driver(st)
    if why != "no V100":
        d.control.lazy_seats = frozenset({2})
    d._replay_tick = False
    if why == "round 0":
        d.host.round_no = 0
    elif why == "stamps off":
        monkeypatch.setenv("FLLIPER_FORMHP_ROUND_STAMP", "0")
    elif why == "forbidden":
        d.control.stamp_forbidden = "lockstep"
    elif why == "a card without rounds":
        d.control.peers_stamp_ok = False
    elif why == "lanes":
        d.control.gate = lambda: None
    FR._flip(d)
    assert d.sent == [(0, False)] and "dated" not in d.commit_ev_stats
