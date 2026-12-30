# SPDX-License-Identifier: Apache-2.0
"""v100-1225: the lent experts come home in the middle of a decode RUN while the 3080s compute experts out of host RAM.

A return that is ready inside a RUN goes out beside the rounds: the record to the cards at once, the 5090's own table one or two round heads later (formhp_handback_nopause). As long as a partner card has nothing to do with an
expert in host RAM that is nobody's business: before and after, it is not the card's. With the zero-copy share (formhp_zc) it is: the 5090 takes a row a 3080 owns out of the request to the CPU, and the 3080 that has taken the
record over finds the expert on the 5090 -- for those rounds nobody computes him.

Two worlds. ``Rounds`` runs the real return (the real loop step, executor, post words and engine op of test_formhp_handbacknopause_1108) beside the real board (ZcHost and the shared file of test_formhp_zc3_1027) and counts for
every round, layer and expert who computes him. ``test_sums_*`` runs the two orders of table and record through the real host runtime and two real 3080 runtimes: exact sums."""
from __future__ import annotations

import os
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

import test_formhp_blind_arm_1225 as BA  # noqa: E402
import test_formhp_handbacknopause_1108 as HB  # noqa: E402
import test_formhp_zc3_1027 as Z3  # noqa: E402
from test_formhp_flip_record_stream_1222 import _env, fabric_window_pointers, sim, world  # noqa: E402, F401
from test_formhp_handbacknopause_1108 import _reset, mapthread  # noqa: E402, F401
from flliper.srt import formhp_handback_nopause as NP  # noqa: E402
from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST, TIER_PEER1, TIER_PEER2  # noqa: E402
from flliper.srt.layers.moe import formhp_control as FC  # noqa: E402
from flliper.srt.layers.moe import formhp_zc as Z  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=90, suite="base-a-test-cpu")
RS, GT, kit, cw = HB.RS, HB.GT, BA.FR.kit, BA.FR.cw


@pytest.fixture(autouse=True)
def _no_share():
    Z.install(None)
    yield
    Z.install(None)


# ------------------------------------------------------------------------------------------------------------------------------- who computes whom
class Rounds:
    def __init__(self, monkeypatch, share=True):
        t = self.t = HB._world(monkeypatch)
        w = self.w = t.w
        t.drv.post_stamp_horizon = lambda margin=1: int(t.drv.consumed.value) + 1 + int(margin)      # (RunDriver's: from the next round the engine has not launched. One is launched that no card has begun)
        self.sent, self.taken = [], 0
        w.ex.publish = w.ex.publish_fast = w.ex.publish_after = lambda cells: self.sent.append(np.array(cells, np.int64).reshape(-1, 5))
        self.card = types.SimpleNamespace(tier=w.live.tier_of.numpy().copy(), row=w.live.cpu_row.numpy().copy())
        _a, self.sh, self.zc, *_ = Z3._world(L=w.L, R=9)
        if share:
            self.zc.plan(np.asarray(w.heat), np.asarray(w.mirror.tier_of), np.asarray(w.mirror.cpu_row), tier_cpu=TIER_CPU, rows=48, door=Z3.BS6_DOOR)
        self.lent = {(l, r) for l in range(w.L) for r in w.ex.lent[l].values()}
        self.of_a_card = {x for x in self.lent if int(self.zc.owner_h[x]) in Z.ZC_PEER_OWNERS}
        Z.install(self.zc)

    def round(self, n):
        """Round ``n``: the engine passes its head (a post that is due goes out there), every card has taken over what was sent by then. -> [(layer, expert, how often he is computed)] where it is not once"""
        live, card = self.w.live, self.card
        self.t.drv.head(n)
        for cells in self.sent[self.taken:]:
            for l, e, tier, _slot, row in cells.tolist():
                card.tier[l, e], card.row[l, e] = tier, row
        self.taken = len(self.sent)
        self.zc.announce(n)
        bad = []
        for l in range(self.w.L):
            here = np.where(live.tier_of[l].numpy() == TIER_CPU, live.cpu_row[l].numpy(), -1).astype(np.int32)[None]
            there = np.where(card.tier[l] == TIER_CPU, card.row[l], -1).astype(np.int32)[None]
            door, own = (x.numpy() for x in self.zc.split(l, torch.from_numpy(here)))
            k = (live.tier_of[l].numpy() == TIER_HOST).astype(int) + (door[0] >= 0) + (own[0] >= 0) + np.isin(card.tier[l], (TIER_PEER1, TIER_PEER2))
            for me in (Z.OWNER_PEER1, Z.OWNER_PEER2):
                k = k + (Z.peer_split_reference(self.sh.zc_ring, self.sh.zc_owner, n, l, there, me)[0] >= 0)
            bad += [(l, int(e), int(k[e])) for e in np.nonzero(k != 1)[0]]
        self.t.drv.consumed.value = n + 1
        return bad

    def step(self):
        assert RS.loop_step(self.t.sched) is True

    def home(self):
        return GT._host_count(self.w) == [6, 6] and self.w.ex._handback is None and (self.w.ex.__dict__.get("last_handback") or {}).get("lent_back") == 6


def test_a_return_inside_a_run_leaves_no_expert_of_a_3080_uncomputed(mapthread, monkeypatch):  # noqa: F811
    r = Rounds(monkeypatch)
    assert r.of_a_card == r.lent and len(r.lent) == 6                         # the hottest experts in host RAM are the lent ones: the 3080s compute them
    assert [r.round(n) for n in (98, 99)] == [[]] * 2
    HB._to_ready_land(r.t)
    r.step()                                                                 # the copies are through, the RUN goes on: where does the return land?
    wrong = {n: r.round(n) for n in (100, 101)}
    assert wrong == {100: [], 101: []}, f"(layer, expert, computed so many times) by round: {wrong}"
    assert r.t.drv.pauses == 1 and not r.sent                                 # .. at the round boundary it asked for, with nothing sent before
    r.t.drv.pause.at = 103                                                   # the engine waits in front of round 102
    r.step()
    assert r.t.drv.resumed == [102] and r.home() and len(r.sent) == 1
    assert [r.round(n) for n in (102, 103, 104)] == [[]] * 3
    assert NP.STATS["fallback"] == {Z.PARTNER_ROWS_WHY: 1}


def test_a_return_no_3080_computes_goes_beside_the_rounds_as_before(mapthread, monkeypatch):  # noqa: F811
    """Without a zero-copy share, or with every lent row the CPU's: the cards are a round ahead with their table and nobody is computed twice or not at all."""
    r = Rounds(monkeypatch, share=False)
    assert not r.of_a_card
    assert r.round(99) == []
    HB._to_ready_land(r.t)
    r.step()
    assert r.t.drv.pauses == 0 and len(r.sent) == 1 and int(r.t.drv.post.done) < int(r.t.drv.post.seq)
    assert r.round(100) == [] and GT._host_count(r.w) == [3, 3]               # the cards have the new table, the 5090 the old one
    assert r.round(101) == [] and GT._host_count(r.w) == [6, 6]
    r.step()
    assert r.home() and r.t.drv.pauses == 0 and r.round(102) == []


def test_mutant_the_return_goes_beside_the_rounds_whoever_computes_its_rows(mapthread, monkeypatch):  # noqa: F811
    """The error itself: for a round the 5090 leaves the experts to the 3080s, which have them on the 5090 already."""
    monkeypatch.setattr(Z, "partner_rows", lambda rows: 0)
    r = Rounds(monkeypatch)
    assert r.round(99) == []
    HB._to_ready_land(r.t)
    r.step()
    assert r.t.drv.pauses == 0
    assert sorted(r.round(100)) == [(l, e, 0) for l in range(2) for e in (1, 3, 5)]
    assert r.round(101) == []


def test_a_land_that_comes_behind_its_commit_asks_for_itself(mapthread, monkeypatch):  # noqa: F811
    """The rows were mapped (and that posted) while the record channel was taken; the land comes alone, and by now its rows are a card's."""
    r = Rounds(monkeypatch, share=False)
    HB._to_ready_land(r.t)
    busy = ["the last table record is not acked by both peers yet"]
    r.w.ex.ready_nowait = lambda: busy[0] if busy else None
    r.step()
    assert r.w.ex.__dict__.get("_mapup") is None and r.w.ex._fill_job is not None and not r.sent and r.t.drv.pauses == 0
    w = r.w
    r.zc.plan(np.asarray(w.heat), np.asarray(w.mirror.tier_of), np.asarray(w.mirror.cpu_row), tier_cpu=TIER_CPU, rows=48, door=Z3.BS6_DOOR)
    busy.clear()
    assert [r.round(n) for n in (100, 101)] == [[]] * 2                       # (its commit's post is through)
    for _ in range(3):
        r.step()
    assert r.t.drv.pauses == 1 and not r.sent
    r.t.drv.pause.at = 103
    r.step()
    assert r.home() and r.t.drv.resumed == [102]
    assert [r.round(n) for n in (102, 103)] == [[]] * 2


def test_it_is_their_rows_that_count_not_the_experts_numbers(mapthread, monkeypatch):  # noqa: F811
    r = Rounds(monkeypatch, share=False)
    for l in range(r.w.L):
        r.zc.owner_h[l, [1, 3, 5]] = Z.OWNER_PEER1                            # rows with the numbers of the lent experts: another expert's, or nobody's
    r.zc._push_tables()
    r.zc.peers_ready()
    r.zc._switch_board()
    assert r.round(99) == []
    HB._to_ready_land(r.t)
    r.step()
    assert r.t.drv.pauses == 0 and len(r.sent) == 1
    assert [r.round(n) for n in (100, 101)] == [[]] * 2


def test_whose_rows_they_are_is_asked_of_the_table_in_force(monkeypatch):
    assert Z.partner_rows([(0, 1)]) == 0                                     # no share in this process
    _a, _sh, zc, tier, row, heat = Z3._world(R=8)
    Z.install(zc)
    assert Z.partner_rows([(0, 1), (1, 7)]) == 0                             # nothing planned yet
    zc.plan(heat, tier, row, tier_cpu=TIER_CPU, rows=48, door=Z3.BS6_DOOR)
    mine = [(l, r) for l in range(2) for r in range(8) if int(zc.owner_h[l, r]) in Z.ZC_PEER_OWNERS]
    rest = [(l, r) for l in range(2) for r in range(8) if (l, r) not in mine]
    assert mine and Z.partner_rows(mine) == len(mine) and Z.partner_rows(rest) == 0 and Z.partner_rows(mine[:1] + rest) == 1
    assert Z.partner_rows([(0, -1), (0, 99), (7, 0)]) == 0                   # (no row, rows and layers the table does not know: the CPU's)
    zc.enabled = False
    assert Z.partner_rows(mine) == 0


# ------------------------------------------------------------------------------------------------------------------------------- exact sums
class Share:
    """A 3080's zero-copy share over the kit's exact experts: which rows are its own says the board, by the round the card is in (formhp_zc.peer_split_reference)."""

    ready, failed, fold_ok = True, None, False

    def __init__(self, board, cpu, me):
        self.board, self.cpu, self.me, self.n = board, cpu, me, 0

    def layer(self, layer, h, cpu_slots, w, partial, round_t):
        s = cpu_slots.cpu().numpy()
        mine = Z.peer_split_reference(self.board.zc_ring, self.board.zc_owner, int(round_t.reshape(-1)[0]), layer, s, self.me)
        for t, k in np.argwhere(mine >= 0).tolist():
            partial[t] += (w[t, k].float() * self.cpu.apply(layer, int(mine[t, k]), h[t:t + 1])[0]).to(partial.dtype)
            self.n += 1

    def apply_eager(self, layer, round_no, h, cpu_slots, w, partial):
        part = partial.float().contiguous()
        self.layer(layer, h, cpu_slots, w, part, torch.tensor([int(round_no)]))
        return part


def _shared(world, lib, monkeypatch, owned=True):  # noqa: F811
    """The world of two real cards; the experts in host RAM belong to them (``owned``) or to the CPU."""
    cpu, made = {}, {}
    real = cw.fc.construct_in_process

    def construct(boot, **kw):
        engine = kw["cpu_engine"]

        def split(layer, x, rows, w):
            door, own = made["zc"].split(layer, rows.to(torch.int32)) if made else (rows, torch.full_like(rows, -1))
            assert int((own >= 0).sum()) == 0
            return engine(layer, x, door.to(rows.dtype), w)

        kw["cpu_engine"] = split
        return real(boot, **kw)

    monkeypatch.setattr(cw.fc, "construct_in_process", construct)
    prearmed = BA.FR.pp.attach_prearmed

    def attach(lib_, w, **kw):
        _a, sh, zc, *_ = Z3._world(L=kit.L, R=8)
        made["zc"], cpu["arena"] = zc, w.arenas[TIER_CPU]
        for i, (_r, peer) in enumerate(sorted(w.world.peers.items())):
            peer.zc = Share(sh, cpu["arena"], Z.OWNER_PEER1 + i)
        grs = prearmed(lib_, w, **kw)
        for gr in grs.values():
            def both(layer, ids, _g=gr, _one=gr.classify):
                tm = _g.peer.tier_map
                lanes = torch.full((4, *ids.shape), -1, dtype=torch.int32)
                lanes[_g.peer.my_tier] = _one(layer, ids)
                cls = tm.classify(layer, ids.long(), check=False)
                lanes[TIER_CPU] = torch.where(cls.masks[TIER_CPU], cls.cpu_row.to(torch.int32), lanes[TIER_CPU])
                return lanes

            gr.classify_all = both
        return grs

    monkeypatch.setattr(BA.FR.pp, "attach_prearmed", attach)
    f = BA._flip(world, lib, tick_s=5.0)
    zc = made["zc"]
    round_ = f.round

    def announced(T, at=None, check=True):
        zc.announce(int(f.host.round_no), live=True)
        return round_(T, at=at, check=check)

    f.round = announced
    if owned:
        zc.owner_h[:, :3] = np.array([Z.OWNER_PEER1, Z.OWNER_PEER2, Z.OWNER_PEER1])
        zc._push_tables()
        zc.peers_ready()
        zc._switch_board()
        assert not f.round(3).bad and not f.round(3).bad
        assert sum(p.zc.n for p in f.w.world.peers.values()) > 0              # they really compute them
    f.zc = zc
    return f


def _home(f):
    """One expert a layer out of host RAM into a free row of the 5090 -> the record's cells"""
    cells = []
    for l in range(kit.L):
        e = next(x for x in range(kit.E) if int(f.tm.tier_of[l, x]) == TIER_CPU)
        n = f.next_row = f.next_row + 1
        f.w.arenas[TIER_HOST].rows[(l, n)] = f.w.arenas[TIER_CPU].rows[(l, int(f.tm.cpu_row[l, e]))]
        cells.append((l, e, TIER_HOST, n, -1))
    f.pending = np.asarray(cells, np.int32)
    return f.pending


def _send(f, cells):
    f.hc.send(cells, FC.tier_map_digest(f.tm, extra=np.asarray(cells, np.int64)))


@pytest.mark.parametrize("owned", [False, True])
def test_sums_with_the_record_a_round_ahead_of_the_5090s_table(sim, world, fabric_window_pointers, monkeypatch, owned):  # noqa: F811
    """What goes out beside the rounds. The CPU's experts: exact, also in the round in between. The 3080s': that round lacks them -- and no other."""
    f = _shared(world, sim, monkeypatch, owned)
    for i in range(2):
        BA.FR._armed(f)
        _send(f, _home(f))
        between = f.round(3, check=False)
        f.edit()
        assert bool(between.bad) == owned
        assert not f.round(3).bad
        f.settled(i + 1)
    f.w.close()


def test_sums_with_record_and_table_at_one_boundary(sim, world, fabric_window_pointers, monkeypatch):  # noqa: F811
    """What a return at the RUN's pause does, and the way the 3080s' experts go now."""
    f = _shared(world, sim, monkeypatch)
    for i in range(3):
        BA.FR._armed(f)
        _send(f, _home(f))
        f.edit()
        assert not f.round(3).bad and not f.round(3).bad
        f.settled(i + 1)
    f.w.close()
