# SPDX-License-Identifier: Apache-2.0
"""FORMHP-RAM-SHARE with FORMHP-SEATROWS: whoever is ordered to compute an expert out of host RAM has the row it is asked for in.

Start of 30.12., DeepSeek-V4.1 with EXL3 experts: 111 rounds without an order were right, the first ones with orders were not. An order goes to a partner with an expert of its own anywhere in the layer; the 5090's put sent a
partner only the rows with an expert of its OWN, went by the tier table for that, and the table says "host RAM" of such an expert and not who computes it. The partner computed over zeros, and nobody read the answer.

CPU only: the 5090's real window (formhp_graph_window) over the real put and tail in the host simulation, four partners with the real wait and put (test_v100_tail_shared_1224), the orders by the deal's own twin; every sum has
to hold every expert once."""
from __future__ import annotations

import logging
import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

import test_formhp_qwen_seat_rows_1223 as T  # noqa: E402
import test_formhp_ram_seats_1226 as M  # noqa: E402
import test_v100_tail_shared_1224 as S  # noqa: E402
from flliper.srt import formhp_topology as topo  # noqa: E402
from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST, peer_tier  # noqa: E402
from flliper.srt.layers.formhp_tolerance import tol_pair  # noqa: E402
from flliper.srt.layers.moe import formhp_door as D  # noqa: E402
from flliper.srt.layers.moe import formhp_graph_ops as ops  # noqa: E402
from flliper.srt.layers.moe import formhp_ram_share as RS  # noqa: E402
from flliper.srt.layers.moe import formhp_seat_rows as SR  # noqa: E402
from flliper.srt.layers.moe import formhp_zc as Z  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402
from test_formhp_peergraph_1026 import world  # noqa: E402,F401
from test_v100_tail_shared_1224 import _env, graph, sim  # noqa: E402,F401

register_cpu_ci(est_time=90, suite="base-a-test-cpu")

ALL = (0, 1, 2, 3)
#: the kit's twelve experts by who has them: two each of the 5090 and the seats 0 and 1, one of each V100, four in host RAM
HOME = [TIER_HOST] * 2 + [peer_tier(0)] * 2 + [peer_tier(1)] * 2 + [peer_tier(2), peer_tier(3)] + [TIER_CPU] * 4
RAM = (8, 9, 10, 11)
#: lookups of a row: one expert in host RAM beside every other home, alone in the row but for that one; two and three of them in a row; the same in other lanes
ROWS = [(8, 0, 1), (8, 2, 3), (8, 4, 5), (8, 6, 6), (8, 7, 7), (0, 9, 1), (2, 9, 3), (4, 9, 5), (6, 6, 9), (7, 7, 9), (10, 11, 0), (10, 2, 11), (4, 10, 11), (6, 8, 9), (7, 10, 8), (8, 9, 10), (11, 11, 11), (0, 2, 4), (6, 7, 0),
        (3, 5, 7), (1, 1, 1), (2, 2, 2), (5, 5, 5), (0, 6, 11)]


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for k in (RS.ENV, RS.ENV_MAX, "FLLIPER_FORMHP_ZC"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(SR, "_HOST", None)
    RS.install(None)
    yield
    RS.install(None)


class Cards(S.Host):
    """The partners' turn and the processor's, with the experts in host RAM: a partner takes what the request orders from it (:func:`RS.take_reference`) out of the rows it HAS. The 5090's own experts add nothing here."""

    def partial(self, layer, h, slots, weights):
        return torch.zeros(h.shape, dtype=torch.float32)

    def out_of_ram(self, h, rows, w):
        return h.float() * (torch.where(rows >= 0, self.rig.gain[rows.clamp(min=0).long()], 0.0) * w).sum(dim=1, keepdim=True)

    def turn(self, layer):
        r, real = self.rig, self.rig.partial

        def partial(l, s, h, ids, w):
            part = real(l, s, h, ids, w).float()
            if s < RS.SEATS:
                there = (ids >= 0) & (r.tier[l][ids.clamp(min=0).long()] == TIER_CPU)
                mine, back, _word = RS.take_reference(torch.where(there, ids, -1).numpy(), w.numpy(), s, 4, self.no)
                part = part + self.out_of_ram(h, torch.from_numpy(mine), torch.from_numpy(back))
            return part.to(torch.bfloat16)

        r.partial = partial
        try:
            super().turn(layer)
        finally:
            del r.partial
        at = r.lay.resp_slot_off(D.door_seq(self.no, layer, r.shape[2]))
        h, rows, w = self.door
        r.door[at: at + r.rows * r.shape[0] * 4].view(torch.float32).view(r.rows, -1).copy_(self.out_of_ram(h, rows, w))


def _server(graph, monkeypatch, built=True):
    """A 5090 and four partners as the start leaves them, the share attached behind the window (formhp_graph_wiring), experts in host RAM asked for in every kind of row."""
    w = graph(beside=False)
    rig, m, (H, K, L, E) = w.rig, w.rt.tier_map, w.rig.shape
    assert E == len(HOME) and K == 3
    for l in range(L):
        rig.tier[l] = torch.tensor(HOME, dtype=torch.uint8)
        m.slot_of[l], m.cpu_row[l] = torch.arange(E).to(m.slot_of.dtype), torch.arange(E).to(m.cpu_row.dtype)         # (an expert's row in host RAM = its number)
        rig.ids[l] = torch.tensor(ROWS[l:] + ROWS[:l], dtype=torch.int32)
    rig.w = (0.1 + rig.w).to(torch.bfloat16).float()                                                                     # (what the window is handed)
    cards = Cards(rig, w.log)
    monkeypatch.setattr(w.rt, "host_experts", cards)
    w.host, w.sent, put = cards, [], rig.be.put_door_submit

    def submit(layer, h, ids, weights, door, door_w, *a, **kw):
        cards.door = h.clone(), door.clone(), door_w.clone()
        w.sent.append((layer, ids.clone(), weights.clone()))
        return put(layer, h, ids, weights, door, door_w, *a, **kw)

    monkeypatch.setattr(rig.be, "put_door_submit", submit)
    board = types.SimpleNamespace(L=L, R=64, active=True, ram_taken=np.zeros((RS.SEATS, RS.RING, L), dtype=np.int64), ram_ctl=np.zeros((RS.SEATS, RS.CTL), dtype=np.int64), offs=np.zeros((L, 64, 2), dtype=np.int64),
                                  rows_here=lambda: np.ones((L, 64), dtype=bool))
    monkeypatch.setattr(RS, "wanted", lambda: built)
    monkeypatch.setattr(RS, "why_not", lambda: "" if built else "planted")
    monkeypatch.setattr(RS, "_attach_own", lambda *a, **kw: None)
    monkeypatch.setattr(RS.HostShare, "selftest", lambda self: "passed (the kernels: test_formhp_ram_share_1225)")
    monkeypatch.setattr(RS.HostShare, "_deal", lambda self, l, ids, wt, slots, tiers, ok, take, seat, rnd: tuple(
        torch.from_numpy(np.ascontiguousarray(x)) for x in RS.deal_reference(slots.numpy(), wt.numpy(), ids.numpy(), tiers.numpy(), ok.numpy(), take.numpy(), int(seat), self.z, int(rnd))[:2]))
    monkeypatch.setattr(Z, "_SHARE", board)
    w.share = RS.attach_host(w.g, device="cpu", geometry=types.SimpleNamespace(layers_per_round=L, top_k=K, hidden_size=H), experts=E, tier_of=m.tier_of)
    assert (w.share is not None) is built
    if built:
        w.share.cpu_ok, w.g.window.zc = True, w.share
    assert [rig.arm_partner(s) for s in ALL] == [True] * 4
    return w


def _orders(w, ready, most):
    """What the next rounds deal: up to ``most`` experts a layer to the seats of ``ready`` in turn."""
    w.share.ready = tuple(s in ready for s in range(RS.SEATS))
    w.share.ok.fill_(1)
    w.share.tables = [[min(n, most) for n in range(RS.MOST + 1)] for _ in range(RS.SEATS)]
    w.share._send()


def _round(w, no):
    """One round, right or not -> {seat: rows it was ordered to compute in without an expert of its own there}. The window hands on BF16, so that is what is compared: its rounding alone is eight times what the tolerance
    allows two FP32 sums. That this hides no expert: ``w.seen`` = the sum without what was ordered in those rows is refused; ``w.off`` = the most any row's weight is off, ``w.least`` = the least a single lookup adds
    (every expert here gives a multiple of its row, so a row's sum tells the weight that went into it)."""
    rig, (H, K, L, E) = w.rig, w.rig.shape
    w.sent.clear()
    got = S._run(w, no, None)
    assert got.dtype == torch.bfloat16
    ram = torch.where(rig.ids >= min(RAM), rig.ids, -1)
    want = torch.stack([sum(rig.partial(l, s, rig.h[l], rig.ids[l], rig.w[l]).float() for s in ALL) + w.host.out_of_ram(rig.h[l], ram[l], rig.w[l]) for l in range(L)])
    bare, lacks = {s: 0 for s in range(RS.SEATS)}, torch.zeros_like(want)
    for l, ids, sent in w.sent:
        bits = sent.view(torch.int32)
        for s in range(RS.SEATS):
            mine = (bits < 0) & ((bits & 3) == s)
            own = (rig.tier[l][ids.long()] == peer_tier(s)).any(dim=1)
            bare[s] += int((mine.any(dim=1) & ~own).sum())
            lacks[l] += w.host.out_of_ram(rig.h[l], torch.where(mine & ~own[:, None], ram[l], -1), rig.w[l])
    home = torch.stack([rig.tier[l][rig.ids[l].long()] for l in range(L)])
    adds = torch.where(home != TIER_HOST, rig.w * rig.gain[rig.ids.long()], 0.0)                          # (the 5090's own experts add nothing in this rig)
    h = rig.h.float()
    weighs = (got.float() * h).sum(-1) / (h * h).sum(-1)
    w.off, w.least = float((weighs - adds.sum(-1)).abs().max()), float(adds[adds > 0].min())
    ref = want.to(torch.bfloat16)
    ok, w.why, _off = tol_pair(ref, got)
    w.seen = not tol_pair(ref, (want - lacks).to(torch.bfloat16))[0]
    w.want, w.got = want, got
    assert not ok or w.off < w.least / 4, (w.off, w.least)
    return ok, bare


# -- the finding -----------------------------------------------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("most", [1, 2, 4])
@pytest.mark.parametrize("ready", [(0,), (1,), (0, 1)])
def test_a_card_that_is_ordered_to_compute_has_the_row(graph, monkeypatch, caplog, ready, most):  # noqa: F811
    """Rows with one, two and three experts in host RAM, beside experts of every other card or none; what is not ordered the processor computes."""
    caplog.set_level(logging.INFO)
    w = _server(graph, monkeypatch)
    assert _round(w, 1) == (True, {0: 0, 1: 0}) and not w.seen, f"without an order nothing was ever wrong: {w.why}"
    _orders(w, ready, most)
    for no in (2, 3):
        right, bare = _round(w, no)
        assert all((bare[s] > 0) is (s in ready) for s in range(RS.SEATS)) and w.seen, (bare, w.seen)
        assert right, f"round {no}: an expert in host RAM is in nobody's sum (ordered in rows without another one of that seat: {bare}): {w.why}; a row lacks up to {w.off:.3f}, the least lookup adds {w.least:.3f}"
    said = [r.getMessage() for r in caplog.records if "get every row in this start" in r.getMessage()]
    assert len(said) == 1 and said[0].startswith("FORMHP-SEATROWS seats 0,1 (3080a, 3080b)") and "FORMHP-RAM-SHARE is on" in said[0] and said[0].endswith("only their own rows: seats 2,3")
    assert w.rig.be.seat_rows.seats == (2, 3)


def test_it_may_be_turned_off_and_on_again_and_the_rows_stay(graph, monkeypatch, caplog):  # noqa: F811
    """A start with it on: whatever the switch file says of it later, or of the rows, a seat that can be ordered from gets every one."""
    w = _server(graph, monkeypatch)
    rows, no = w.rig.be.seat_rows, 1
    for on in ("1", "0", "1"):
        monkeypatch.setenv(RS.ENV, on)
        for word, seats in (("auto", (2, 3)), ("0", ()), ("0,1", ()), ("0,1,2,3", (2, 3)), ("auto", (2, 3))):
            monkeypatch.setenv(SR.ENV, word)
            rows.tick()
            _orders(w, (0, 1), 4)
            right, bare = _round(w, no)
            assert rows.seats == seats and right and all((n > 0) is (on == "1") for n in bare.values()), (on, word, rows.seats, right, bare)
            no += 1


def test_a_start_with_0_keeps_the_rows_and_never_deals(graph, monkeypatch, caplog):  # noqa: F811
    """The 422B's own: built as before (its round, its memory, the processor's measured time), every partner gets its own rows alone, and 1 in the switch file changes nothing before the next start."""
    caplog.set_level(logging.INFO)
    monkeypatch.setenv(RS.ENV, "0")
    w = _server(graph, monkeypatch)
    assert "switched off for this start" in caplog.text and "acts from the next start on" in caplog.text and "get every row in this start" not in caplog.text
    for no, on in enumerate(("0", "1", "1", "0", "1"), start=1):
        monkeypatch.setenv(RS.ENV, on)
        w.rig.be.seat_rows.tick()
        _orders(w, (0, 1), 4)
        assert _round(w, no) == (True, {0: 0, 1: 0}) and w.rig.be.seat_rows.seats == ALL, (no, on)
        assert not any(bool((sent.view(torch.int32) < 0).any()) for _l, _ids, sent in w.sent), "an order went out"
    assert caplog.text.count("stays off: this start began with FLLIPER_FORMHP_RAM_SHARE=0") == 1


def test_where_it_is_not_built_everybody_gets_his_own_rows(graph, monkeypatch, caplog):  # noqa: F811
    caplog.set_level(logging.INFO)
    w = _server(graph, monkeypatch, built=False)
    assert w.rig.be.seat_rows.seats == ALL and _round(w, 1) == (True, {0: 0, 1: 0})
    assert "get every row in this start" not in caplog.text


@pytest.mark.parametrize("start, seats", [("1", (2, 3)), ("0", ALL)])
def test_a_window_that_is_bound_behind_it_knows_it_too(graph, monkeypatch, start, seats):  # noqa: F811
    monkeypatch.setenv(RS.ENV, start)
    _server(graph, monkeypatch)
    again = graph(beside=False)
    assert again.rig.be.seat_rows is SR._HOST and again.rig.be.seat_rows.seats == seats


def test_a_share_that_cannot_have_the_rows_is_not_built(graph, monkeypatch, caplog):  # noqa: F811
    """The driver refuses the word: no order may go out."""
    def refused(seats):
        raise RuntimeError("planted: the driver refused")

    monkeypatch.setattr(SR, "may_be_ordered", refused)
    monkeypatch.setattr(RS, "wanted", lambda: True)
    w = graph(beside=False)
    H, K, L, E = w.rig.shape
    monkeypatch.setattr(Z, "_SHARE", types.SimpleNamespace(L=L, R=64, ram_ctl=np.zeros((RS.SEATS, RS.CTL), dtype=np.int64)))
    monkeypatch.setattr(RS.HostShare, "selftest", lambda self: "passed")
    assert RS.attach_host(w.g, device="cpu", geometry=types.SimpleNamespace(layers_per_round=L, top_k=K, hidden_size=H), experts=E, tier_of=w.rt.tier_map.tier_of) is None and RS.installed() is None
    assert "planted: the driver refused -- the processor computes every expert in host RAM" in caplog.text


def test_a_word_the_driver_refused_is_asked_for_again(monkeypatch):
    """A second try does not take the first one's refusal for the word."""
    rc = [999]
    host = SR.HostRows(types.SimpleNamespace(formhp_xchg_seatrows_config=lambda m, s: rc[0]), topo.parse_peer_cards(T.CARDS, 4), ALL, "cpu")
    monkeypatch.setattr(SR, "_HOST", host)
    for _ in range(2):
        with pytest.raises(Exception, match="999"):
            SR.may_be_ordered(range(RS.SEATS))
        assert host.whole == () and host.seats == ALL
    rc[0] = 0
    SR.may_be_ordered(range(RS.SEATS))
    assert host.whole == (0, 1) and host.seats == (2, 3)


def test_a_rule_that_fails_behind_its_self_test_is_taken_back(monkeypatch, caplog):
    """The self-test ends with every seat's rows left out. If the driver then refuses the word of this start, nobody is there to give a seat all rows later: the word and the arming go back."""
    words, arms = [], []
    monkeypatch.setattr(SR, "bind", lambda lib: None)
    lib = types.SimpleNamespace(formhp_xchg_seatrows_config=lambda m, s: words.append(m) or (999 if len(words) == 2 else 0), formhp_xchg_seatrows_arm=lambda on, s: arms.append(on) or 0,
                                formhp_xchg_seatrows_reset=lambda s: 0)
    be = types.SimpleNamespace(n_peers=4, put_grid=True, put_grid_why="", tail=True, tail_why="", lib=lib, put_grid_keep=-1, stream_fn=lambda: 0, max_rows=48)
    cards = topo.parse_peer_cards(T.CARDS, 4)
    assert SR.arm_host(be, "cpu", experts=12, cards=cards, selftest=lambda: (lib.formhp_xchg_seatrows_config(0b1111, 0) == 0, "planted")) is None and SR._HOST is None
    assert words == [0b1111, 0b1111, 0] and arms == [1, 0] and "every row travels" in caplog.text


# -- every card, and the other way to an expert in host RAM ----------------------------------------------------------------------------------------------------------------------------
def test_it_goes_by_the_seat_and_not_by_the_card(monkeypatch):
    """Two V100s alone stand on seats 0 and 1, and could be ordered from. The fixed table (FORMHP-ZC) leaves a V100 its rule: the put's word counts its experts in host RAM."""
    word = []
    lib = types.SimpleNamespace(formhp_xchg_seatrows_config=lambda m, s: word.append(m) or 0)
    v100 = "name={n},kernel=sm70_nvfp4_fp16,dtype=fp16,link=11.1,prefill=1,pull=0,lane_d=0,swaps=1,vram=16144,bdf=0000:1{b}:00.0"
    cards = topo.parse_peer_cards(";".join(v100.format(n=n, b=b) for n, b in (("v100a", 1), ("v100b", 4))), 2)
    host = SR.HostRows(lib, cards, (0, 1), "cpu")
    monkeypatch.setattr(SR, "_HOST", host)
    SR.owns_ram_experts(0b11)
    assert host.seats == (0, 1) and word == []
    SR.may_be_ordered(range(RS.SEATS))
    assert host.seats == () and word == [0]
    host.set((0, 1))
    assert host.seats == () and word == [0, 0]


@pytest.mark.parametrize("seat", ALL)
def test_a_card_with_experts_of_the_fixed_table_has_their_rows(sim, monkeypatch, seat):  # noqa: F811
    """FORMHP-ZC, for every partner with the processor beside it: a 3080 gets every row again, a V100 its own ones and those with an expert it reads out of host RAM. In all layers but the last it has no other expert."""
    monkeypatch.setattr(ops, "_RAM_SEATS", 0)
    host = SR.HostRows(sim, topo.parse_peer_cards(T.CARDS, 4), (), "cpu")
    monkeypatch.setattr(SR, "_HOST", host)
    w = M.World(sim, 24, (M.CPU, Z.owner_of_seat(seat)), empty=(seat,))
    try:
        assert sim.formhp_xchg_seatrows_arm(1, None) == 0
        host.set(ALL)
        ops.ask_ram_seats(1 << seat, lib=sim, stream=0)
        assert host.seats == (ALL if seat > 1 else tuple(s for s in ALL if s != seat))
        for no in (1, 2, 3):
            assert tol_pair(w.round(no), w.want())[0] and w.every_lookup_once(), no
    finally:
        M._ask(sim, 0)
        assert sim.formhp_xchg_seatrows_config(0, None) == 0
