# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-xput-1123: the stage cards EXCHANGE the experts of each other's layers card -> card (ROWS XPUT), at the begin and at the end. CPU only.

Plan 0a item 5 ("TAUSCH statt Ueberschreiben: Marlin-Karten tauschen per P2P ... auch 3080 <-> 3080").
Before: an expert of a stage card's layer that the OTHER 3080 held came from the form ring, and
the row it overwrote was read back from the ring at the end (Z1B90: 1236 of the 4608 experts of a 3080's block lie on the other 3080). Now the holder
writes it over BAR1 and gets it back over BAR1.

Pinned on a two-card toy with real bytes: where every expert lies after the placement, that the end restores every live row byte for byte, that the ring
is asked for none of the exchanged rows, that a refused XPUT falls back to the ring with the same end state, and the cell format of the record.
"""
from __future__ import annotations

import os
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import formhp_peer_rows as PR  # noqa: E402
from flliper.srt import formhp_pf2b_lbpool as LB  # noqa: E402
from flliper.srt import formhp_pf2b_lbswap as LS  # noqa: E402
from flliper.srt import formhp_pf2b_xfer as X  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_direct as SD  # noqa: E402

L, E, ROWS, REC = 6, 6, 4, 8
HOST, T1, T2, CPU_T = 0, 1, 2, 9
STAGE = {1: [2], 2: [3]}                      # card 1 computes layer 2, card 2 layer 3; the 5090 the rest
TIER_OF_CARD = {1: T1, 2: T2}
SEAT = {1: 0, 2: 1}


def _v(l, e):
    return 10 + l * E + e


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.setenv(LS.WORK_MIB_ENV, "0")
    del LS.OUT[:]
    del LS.RETURNING[:]
    yield
    del LS.OUT[:]
    del LS.RETURNING[:]


class _Rows:
    """formhp_peer_rows as the host sees it, executing an XPUT at once on the toy cards (the real cell format on the way)."""
    OP_LEND, OP_RETURN, OP_LEND_ROOM, OP_XPUT = PR.OP_LEND, PR.OP_RETURN, PR.OP_LEND_ROOM, PR.OP_XPUT
    HOST_NOT_LENDABLE: dict = {}
    xput_runs_of = staticmethod(PR.xput_runs_of)

    def __init__(self, blocks, refuse=()):
        self.blocks, self.refuse, self.n = blocks, list(refuse), 0
        self.sent, self.xputs, self.out = [], [], {}

    def enabled(self):
        return True

    def host_send(self, control, live_map, tier, kept, op, *, driver=None, dense_rows_by_layer=None, layerbound=False):
        self.n += 1
        self.sent.append((int(op), int(tier)))
        self.out[self.n] = True
        return None, self.n

    def host_send_xput(self, control, live_map, tier, runs):
        self.n += 1
        cells = PR.xput_cells(tier, runs)                 # through the wire format and back
        got = PR.xput_decode(cells[cells[:, 2] == tier])
        card = {v: k for k, v in TIER_OF_CARD.items()}[int(tier)]
        phase = "back" if any(x[0] == card and x[1] == "place" for x in self.xputs) else "place"
        ok = (card, phase) not in self.refuse
        if ok:
            # read every source first: a record is ONE job (no row of it is both source and destination -- asserted)
            src_rows = {(sl, sr + k) for sl, sr, n, _ds, _dl, _dr in got for k in range(n)}
            for sl, sr, n, ds, dl, dr in got:
                dst_card = {v: k for k, v in SEAT.items()}[ds]
                for k in range(n):
                    assert not (dst_card == card and (dl, dr + k) in src_rows)
                    self.blocks[dst_card][dl].w[dr + k].copy_(self.blocks[card][sl].w[sr + k])
        self.xputs.append((card, phase, sum(r[2] for r in got), ok))
        self.out[self.n] = ok
        return None, self.n

    def host_result(self, control, job, tier, op, *, driver=None, card=None):
        return self.out.get(int(job), True)


def _rig(*, peer_seats=(0, 1), refuse=()):
    tier = np.zeros((L, E), np.int64)
    slot = np.full((L, E), -1, np.int64)
    blocks = {c: {l: SimpleNamespace(w=torch.zeros(ROWS, REC, dtype=torch.uint8)) for l in range(L)} for c in (1, 2)}
    host_blocks = {l: SimpleNamespace(w=torch.zeros(8, REC, dtype=torch.uint8)) for l in range(L)}
    slot_of = {1: {}, 2: {}}
    for l in range(L):
        for e, (c, row) in {0: (1, 0), 1: (1, 1), 2: (2, 0), 3: (2, 1)}.items():
            tier[l, e], slot[l, e] = TIER_OF_CARD[c], row
            blocks[c][l].w[row].fill_(_v(l, e))
            slot_of[c][(l, e)] = row
        tier[l, 4], slot[l, 4] = HOST, l
        host_blocks[l].w[l].fill_(_v(l, 4))
        tier[l, 5] = CPU_T
    rows = _Rows(blocks, refuse)
    crossed, ring = [], []

    def write_cross(seat, job, items, hb):
        card = {v: k for k, v in SEAT.items()}[seat]
        for sl, e, s_, dl, dr in items:
            blocks[card][dl].w[dr].copy_(hb[sl].w[s_])
            crossed.append((card, sl, e))
        return REC * len(items)

    def start_dense(puts, srcs):
        for d in puts:
            flat = blocks[d.card][d.layer].w.view(-1)
            flat[d.byte_off: d.byte_off + d.nbytes].copy_(srcs[d.key].view(-1)[: d.nbytes])
        return "t"

    ops = SimpleNamespace(start_dense=start_dense, done=lambda t: True, commit_ready=lambda: None, lender=None)
    arenas = [X.CardArena(card=c, tier=TIER_OF_CARD[c], fields={l: {"w": X.Field(0, REC, ROWS)} for l in range(L)}, slot_of=dict(slot_of[c])) for c in (1, 2)]
    src = torch.arange(12, dtype=torch.uint8) + 200
    ing = dict(lanes=SimpleNamespace(write_cross=write_cross, peer_seats=list(peer_seats), peer_why="" if peer_seats else "the probe did not pass"),
               control=object(), live_map=SimpleNamespace(host_tables=lambda: (tier, slot)), tiers=dict(TIER_OF_CARD), seat_of=dict(SEAT),
               host_blocks=host_blocks, host_tier=HOST, driver=None, rows_api=rows, tp_world=3, arenas_fn=lambda ranks: arenas,
               dense_need_fn=lambda by: ({1: [("k1", 12)], 2: [("k2", 12)]}, {"k1": src, "k2": src}), ops_fn=lambda: ops, dense_align=4,
               quiet=lambda flag: None)
    sw = LS.LayerSwap(STAGE, ing, episode=7)

    def fill_ring(jobs, what, t_end):
        for c, items in jobs:
            for l, e, dl, dr in items:
                blocks[int(c.card)][dl].w[dr].fill_(_v(l, e))
                ring.append((what.split("(")[0], int(c.card), l, e, dl, dr))

    sw._fill_ring = fill_ring
    before = {c: [blocks[c][l].w.clone() for l in range(L)] for c in (1, 2)}
    return SimpleNamespace(sw=sw, blocks=blocks, rows=rows, crossed=crossed, ring=ring, before=before, tier=tier, slot=slot)


def _live_same(g):
    return all(torch.equal(g.blocks[c][l].w[row], g.before[c][l][row]) for c in (1, 2) for l in range(L) for row in (0, 1))


def _pool_ok(g):
    for cp in g.sw.plan.cards:
        for l, e, p, row in cp.pool:
            assert g.blocks[cp.card][p].w[row].tolist() == [_v(l, e)] * REC, f"card {cp.card}: pool row ({p}, {row}) does not carry expert ({l}, {e})"


def test_the_other_3080s_experts_come_card_to_card_and_only_the_cpu_tiers_from_the_ring():
    g = _rig()
    g.sw.place()
    _pool_ok(g)
    c1, c2 = g.sw.plan.cards
    assert sorted((l, e) for l, e, *_ in c1.peer) == [(2, 2), (2, 3)] and sorted((l, e) for l, e, *_ in c2.peer) == [(3, 0), (3, 1)]
    assert [(l, e, sc, sr) for l, e, _p, _r, sc, sr in sorted(c1.peer)] == [(2, 2, 2, 0), (2, 3, 2, 1)]       # card 2 holds them in its rows 0 / 1 of layer 2
    assert [x[:3] for x in g.rows.xputs] == [(1, "place", 2), (2, "place", 2)]                              # each holder wrote, one record per card
    assert sorted(g.crossed) == [(1, 2, 4), (2, 3, 4)]                                                      # the 5090's experts: its own cross write, as before
    assert sorted(x[1:4] for x in g.ring) == [(1, 2, 5), (2, 3, 5)]                                         # the ring gave ONLY what no Marlin card holds
    assert g.sw.clock["peer_moves"] == 4 and g.sw.clock["ring_moves"] == 2 and g.sw.peer_done == {1: True, 2: True}


def test_an_exchanged_expert_never_lands_in_a_row_of_the_other_cards_stage_layer():
    g = _rig()
    g.sw.place()
    for cp, other in zip(g.sw.plan.cards, (STAGE[2], STAGE[1])):
        assert cp.peer and all(pl not in other for _l, _e, pl, _r, _sc, _sr in cp.peer)                     # only rows of the 5090's layers
        assert all(pl not in other for pl in cp.pool_layers)                                                # and the pool layers are taken from those first


def test_the_end_writes_the_exchanged_experts_back_card_to_card_and_the_ring_restores_only_the_rest():
    g = _rig()
    g.sw.place()
    n_ring_place = len(g.ring)
    g.sw.request_end()
    assert _live_same(g) and not g.sw.out
    assert [x[:3] for x in g.rows.xputs[2:]] == [(1, "back", 2), (2, "back", 2)]                             # each stage card wrote the other's experts home
    back = [x for x in g.ring[n_ring_place:]]
    assert all(x[0] == "BACK" for x in back)
    home = {(1, 3, 0), (1, 3, 1), (2, 2, 0), (2, 2, 1)}                                                     # (card, layer, row) of the exchanged experts' own rows
    assert not home & {(c, dl, dr) for _w, c, _l, _e, dl, dr in back}, "the ring was asked for a row that came back card -> card"
    assert g.sw.clock["back_peer"] == 4 and g.sw.clock["back_ring"] == len(back) > 0


def test_a_refused_exchange_at_the_begin_takes_the_ring_for_those_rows_both_ways_and_ends_the_same():
    g = _rig(refuse=[(2, "place")])                                                                         # card 2's write to card 1 is NACKed
    g.sw.place()
    _pool_ok(g)                                                                                             # card 1 has its experts anyway: from the ring
    assert g.sw.peer_done == {1: True, 2: False}
    assert sorted(x[2:4] for x in g.ring if x[1] == 1) == [(2, 2), (2, 3), (2, 5)]
    n = len(g.ring)
    g.sw.request_end()
    assert _live_same(g)
    assert [x[:2] for x in g.rows.xputs if x[1] == "back"] == [(2, "back")]                                  # only what came card -> card goes back that way
    assert {(2, 2, 0), (2, 2, 1)} <= {(c, dl, dr) for _w, c, _l, _e, dl, dr in g.ring[n:]}                   # card 2's own rows of layer 2: from the ring


def test_a_refused_exchange_at_the_end_is_restored_from_the_ring():
    g = _rig(refuse=[(1, "back")])
    g.sw.place()
    n = len(g.ring)
    g.sw.request_end()
    assert _live_same(g)
    assert {(2, 2, 0), (2, 2, 1)} <= {(c, dl, dr) for _w, c, _l, _e, dl, dr in g.ring[n:]}                   # card 1 could not write them home: the ring does
    assert not {(1, 3, 0), (1, 3, 1)} & {(c, dl, dr) for _w, c, _l, _e, dl, dr in g.ring[n:]}                # card 2 could: the ring is not asked


def test_without_the_pair_path_nothing_is_exchanged_and_the_line_says_why(caplog):
    g = _rig(peer_seats=())
    with caplog.at_level("INFO"):
        g.sw.place()
    _pool_ok(g)
    assert g.rows.xputs == [] and all(not cp.peer for cp in g.sw.plan.cards)
    assert sorted(x[1:4] for x in g.ring) == [(1, 2, 2), (1, 2, 3), (1, 2, 5), (2, 3, 0), (2, 3, 1), (2, 3, 5)]
    assert "no 3080<->3080: no 3080 <-> 3080 path for seat(s) [0, 1] (the probe did not pass)" in caplog.text
    g.sw.request_end()
    assert _live_same(g)


def test_the_switch_is_on_by_default_and_off_means_the_ring(monkeypatch):
    assert LS.peer_swap_on() is True
    monkeypatch.setenv(LS.PEER_SWAP_ENV, "0")
    g = _rig()
    g.sw.place()
    assert g.rows.xputs == [] and g.sw.peer_why == f"{LS.PEER_SWAP_ENV}=0"


def test_a_table_that_changed_during_the_episode_is_restored_from_the_ring_not_from_the_other_card():
    g = _rig()
    g.sw.place()
    g.tier[2, 2], g.tier[2, 5], g.slot[2, 5] = CPU_T, T2, 0            # card 2's row 0 of layer 2 now belongs to expert 5 (a table changed: the cascade was not held)
    n = len(g.ring)
    g.sw.request_end()
    assert (2, 2, 5, 2, 0) in {x[1:] for x in g.ring[n:]}              # the row gets the expert the tables name NOW, from the ring
    assert g.blocks[2][2].w[0].tolist() == [_v(2, 5)] * REC


# -- the record ------------------------------------------------------------------------------------------------------------------------------------------

def test_runs_merge_consecutive_rows_and_the_cells_round_trip():
    items = [(3, 10 + k, 1, 7, 40 + k) for k in range(5)] + [(3, 20, 1, 7, 99), (4, 0, 0, 2, 0)]
    runs = PR.xput_runs_of(items)
    assert runs == [(3, 10, 5, 1, 7, 40), (3, 20, 1, 1, 7, 99), (4, 0, 1, 0, 2, 0)]
    cells = PR.xput_cells(2, runs)
    assert cells.dtype == np.int32 and cells.shape == (3, 5) and (cells[:, 2] == 2).all() and (cells[:, 4] == PR.XPUT_MAGIC).all()
    assert PR.xput_decode(cells) == runs
    big = PR.xput_runs_of([(47, k, 1, 30, 6000 + k) for k in range(145)])
    assert big == [(47, 0, 145, 1, 30, 6000)] and PR.xput_decode(PR.xput_cells(1, big)) == big
    with pytest.raises(ValueError, match="outside the cell's words"):
        PR.xput_cells(1, [(300, 0, 1, 0, 0, 0)])
    with pytest.raises(ValueError, match="no XPUT cell"):
        PR.xput_decode(np.asarray([[2, -2, 1, 0, 3]], np.int32))        # a LEND cell is never read as an XPUT


def test_the_peer_applies_only_its_tiers_cells_and_answers_a_missing_executor_by_name(monkeypatch):
    got = []
    cells = np.concatenate([PR.xput_cells(1, [(3, 0, 2, 1, 5, 8)]), PR.xput_cells(2, [(2, 4, 1, 0, 6, 1)])])
    job = PR.OP_XPUT | (5 << 2)
    monkeypatch.setitem(PR._XPUT, "fn", None)
    r = PR.apply(cells, job, None, 1)
    assert r.nack and "no 3080 <-> 3080 executor" in r.nack and r.detail[1] == PR.NACK_XPUT_NO_PATH
    monkeypatch.setitem(PR._XPUT, "fn", lambda runs, j, data=None: (got.append((runs, j)) or 1234, ""))
    r = PR.apply(cells, job, None, 1)
    assert r.nack is None and r.cells == 1 and got == [([(3, 0, 2, 1, 5, 8)], job)]            # tier 2's cell is the other card's
    assert PR.apply(cells, job, None, 4).cells == 0 and len(got) == 1                          # a card the record does not name: acked unchanged
    monkeypatch.setitem(PR._XPUT, "fn", lambda runs, j, data=None: (None, "the moves path did not take the cross write"))
    r = PR.apply(cells, job, None, 2)
    assert r.nack and "was not done" in r.nack and r.detail[1] == PR.NACK_XPUT_FAILED
    monkeypatch.setitem(PR._XPUT, "fn", lambda runs, j, data=None: (_ for _ in ()).throw(RuntimeError("boom")))
    assert "RuntimeError: boom" in PR.apply(cells, job, None, 2).nack                          # never a dead peer loop


def test_the_3080s_executor_is_the_lanes_cross_write_with_its_own_blocks(monkeypatch):
    calls = []

    class _Lanes:
        peer_seats = [1]
        peer_why = ""

        def write_cross(self, seat, job, items, blocks):
            calls.append((seat, job, list(items), sorted(blocks)))
            return None if seat == 9 else 100 * len(items)

    from flliper.srt.layers.quantization import nvfp4_expert_layouts as nl

    monkeypatch.setattr(nl.MarlinExpertBlock, "from_layer", classmethod(lambda cls, layer, fmt=None: ("block", layer)))
    moe = [(100 + i, SimpleNamespace(experts=f"L{i}")) for i in range(3)]
    fn = SD.peer_xput(_Lanes(), moe)
    assert fn([(2, 5, 3, 1, 0, 40)], 77) == (300, "")
    assert calls == [(1, 77, [(2, -1, 5, 0, 40), (2, -1, 6, 0, 41), (2, -1, 7, 0, 42)], [0, 1, 2])]
    assert fn([(2, 5, 1, 0, 0, 40)], 78)[0] is None and "seat 0 is no peer seat" in fn([(2, 5, 1, 0, 0, 40)], 78)[1]
    lanes = _Lanes()
    lanes.peer_seats = []
    lanes.peer_why = "the moves probe did not pass on rank(s) [2]"
    assert SD.peer_xput(lanes, moe)([(2, 5, 1, 1, 0, 40)], 1) == (None, "no 3080 <-> 3080 path on this card (the moves probe did not pass on rank(s) [2])")


def test_plan_card_without_peer_sources_is_the_plan_it_was():
    T = np.zeros((4, 4), np.int64)
    T[:, :2] = 1
    HS = np.tile(np.arange(4), (4, 1))
    slot_of = {(l, e): e for l in range(4) for e in (0, 1)}
    a = LB.plan_card(1, 1, {l: 4 for l in range(4)}, slot_of, [1], T, HS, None, host_tier=0)
    b = LB.plan_card(1, 1, {l: 4 for l in range(4)}, slot_of, [1], T, HS, None, host_tier=0, peer_src={}, peer_layers=())
    assert (a.pool, a.p2p, a.ring, a.back, a.pool_layers, a.lent) == (b.pool, b.p2p, b.ring, b.back, b.pool_layers, b.lent) and a.peer == b.peer == []
