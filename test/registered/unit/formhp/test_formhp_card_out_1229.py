# SPDX-License-Identifier: Apache-2.0
"""FORMHP-CARD-OUT: a partner card leaves the group and comes back while rounds run (layers/moe/formhp_card_out, the SEATS record of formhp_control).

Two worlds. THE GROUP: the real round loops of the host and of three partner cards over the real exchange, each with a table of its own: every pass's sum is the dense reference's, whoever is away. THE LINE: the 5090's rounds are launched ahead and
stand in a line, as on its stream; what is told to it stands there with them. A change is made at every place there is, and a word that comes too early, too late or for another round is found out."""
from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import itertools
import threading
import time
from types import SimpleNamespace as NS

import formhp_wp11_kit as kit
import numpy as np
import pytest
import test_formhp_exchange_1025 as wp4
import torch

from flliper.srt import formhp_worker_forward as fw
from flliper.srt.formhp_placement import NO_ROW, NO_SLOT, peer_tier
from flliper.srt.layers.moe import formhp_card_out as O
from flliper.srt.layers.moe import formhp_control as FC
from flliper.srt.layers.moe.formhp_exchange import FormhpExchangeGeometry, FormhpExchangeV2, FormhpShapeMismatch
from flliper.srt.layers.moe.formhp_tier_map import ExpertTierMap

L, E = kit.L, kit.E
CARDS = (1, 2, 3)
TIER = {r: peer_tier(r - 1) for r in CARDS}
HOLDS = {fw.TIER_HOST: 3, TIER[1]: 2, TIER[2]: 2, TIER[3]: 2}


@pytest.fixture(autouse=True)
def _nobody_is_parked(monkeypatch):
    monkeypatch.setattr(FC, "TORN", [])
    for some in (O.ON_PARK, O.ON_RETURN, O.ERRANDS):
        some.clear()
    O._PARKED.clear()
    yield
    O._PARKED.clear()


def tables():
    rng = np.random.default_rng(5)
    tier, slot, row = np.full((L, E), fw.TIER_CPU, np.uint8), np.full((L, E), NO_SLOT, np.int16), np.full((L, E), NO_ROW, np.int32)
    for l in range(L):
        order, at = rng.permutation(E), 0
        for t, n in HOLDS.items():
            tier[l, order[at: at + n]], slot[l, order[at: at + n]] = t, np.arange(n)
            at += n
        row[l, order[at:]] = np.arange(E - at)
    return tier, slot, row


def a_map(tabs):
    return ExpertTierMap(*(torch.from_numpy(t.copy()) for t in tabs), device="cpu", n_peers=3)


def geometry():
    base = dict(host_rank=0, peers=CARDS, hidden_size=kit.H, top_k=kit.K, dtype_bytes=2, max_decode_rows=4, prefill_sub_chunk_rows=8, buffer_depth=2, layers_per_round=L, window_bytes=1)
    probe = FormhpExchangeGeometry(**base)
    base["window_bytes"] = max(probe.required_host_window_bytes, probe.required_peer_window_bytes)
    return FC.geometry_with_control(FormhpExchangeGeometry(**base), 64)


def exchanges(geo):
    fabric = wp4.FakeFabric()
    ex = {}
    for r in (0, *CARDS):
        ex[r] = FormhpExchangeV2(wp4.PutTransport(fabric, r), geo, r, dtype=wp4.DT, counter_start=0)
        fabric.register(r, ex[r].window)
    return fabric, ex


def cells_to(tmap, l, e, tier):
    """The cell that gives the expert to ``tier``, in a row nobody has there."""
    t, s, r = (x.numpy() for x in tmap.host_tables())
    if tier == fw.TIER_CPU:
        return l, e, tier, NO_SLOT, next(i for i in itertools.count() if i not in set(r[l][t[l] == tier].tolist()))
    return l, e, tier, next(i for i in itertools.count() if i not in set(s[l][t[l] == tier].tolist())), NO_ROW


def until(cond, seconds=20.0, what=""):
    end = time.monotonic() + seconds
    while not cond():
        assert time.monotonic() < end, what or "it did not come"
        time.sleep(0.0005)


# ---- the group ---------------------------------------------------------------------------------------------------------------------------------------
class Group:
    """``able`` False: a server whose cards stay for good, without a word of this."""

    def __init__(self, tmp_path, able=True):
        self.geo, self.W, tabs = geometry(), kit.make_weights("exact"), tables()
        self.fabric, self.ex = exchanges(self.geo)
        self.maps = {r: a_map(tabs) for r in (0, *CARDS)}
        self.asked, self.stop, self.errors, self.threads = {r: 0 for r in CARDS}, threading.Event(), [], []
        self.slow = {r: 0.0 for r in CARDS}                  # (s a card takes for a layer)
        self.ctl = FC.HostControl(self.ex[0], 64)
        self.ctl.attach_map(self.maps[0])
        cold = lambda l, h, s, w: fw.reference_masked_partial(self._of(0, fw.TIER_CPU), l, h, s, w)  # noqa: E731
        self.host = fw.FormhpHostRuntime(self.ex[0], self.maps[0], fw.ReferenceTierExperts(self._of(0, fw.TIER_HOST)), cpu_tier=_Cpu(cold), cold_wave=cold, overflow_threshold=1 << 30)
        self.ctl.round_fn = lambda: int(self.host.round_no)
        self.host.after_layer0 = lambda: self.ctl.verify(block=False)
        self.word, self.words = 0, []
        self.path = str(tmp_path / "board")
        self.seats = O.HostSeats(self.ctl, self.maps[0], self._gone, tier_of_seat=peer_tier, path=self.path) if able else None
        self.peers = {}
        for r in CARDS:
            ctl = FC.PeerControl(self.ex[r], self.maps[r], 64)
            p = self.peers[r] = fw.FormhpPeerRuntime(self.ex[r], self.maps[r], TIER[r], self._counted(r), control=ctl, deadline_s=5.0, idle_poll_s=0.0002)
            p.card_out = O.PeerSeat(p, path=self.path) if able else None
            self._spawn(lambda p=p: p.serve_forever(self.stop.is_set))

    def _gone(self, mask):
        self.word = mask
        self.words.append((int(self.host.round_no), mask))

    def _of(self, rank, tier):
        def apply(l, place, x):
            t, s, r = (v[l] for v in self.maps[rank].host_tables())
            e = torch.nonzero((t == tier) & ((r if tier == fw.TIER_CPU else s) == place)).reshape(-1)
            assert len(e) == 1, f"rank {rank}: nobody, or several, in place {place} of tier {tier}, layer {l}"
            return kit.expert_forward(self.W.wgu[l, int(e)], self.W.wd[l, int(e)], x, "exact")

        return apply

    def _counted(self, r):
        inner = fw.ReferenceTierExperts(self._of(r, TIER[r]))

        def fn(l, h, slots, w):
            self.asked[r] += int((slots >= 0).sum())
            time.sleep(self.slow[r])
            return inner(l, h, slots, w)

        return fn

    def _spawn(self, fn):
        def run():
            try:
                fn()
            except BaseException as exc:  # noqa: BLE001
                self.errors.append(exc)

        self.threads.append(threading.Thread(target=run, daemon=True))
        self.threads[-1].start()

    def rounds(self, *widths):
        for T in widths:
            r = int(self.host.round_no)
            for l in range(L):
                h, (ids, w) = kit.make_h(r, l, T), kit.make_route(r, l, T)
                out = self.host.moe_forward(l, h, ids, w, shared_out=kit.shared_out(self.W, h))
                assert torch.equal(out.float(), kit.dense_reference(self.W, l, h, ids, w).to(kit.DT).float()), (r, l, T)
            assert not self.errors, self.errors

    def move(self, *cells):
        """A table change, as the exchange makes one."""
        until(self.ctl.acked)
        self.ctl.verify(block=False)
        some = np.array(cells, np.int32)
        FC.apply_cells(self.maps[0], some)
        self.ctl.send(some, FC.tier_map_digest(self.maps[0]))

    def empty(self, r):
        t = self.maps[0].host_tables()[0].numpy()
        for l, e in zip(*np.nonzero(t == TIER[r])):
            self.move(cells_to(self.maps[0], int(l), int(e), fw.TIER_CPU))

    def give(self, r, n=1):
        for l in range(L):
            for _ in range(n):
                t = self.maps[0].host_tables()[0][l].numpy()
                self.move(cells_to(self.maps[0], l, int(np.flatnonzero(t == fw.TIER_CPU)[0]), TIER[r]))

    def tell(self, call, widths=(2,)):
        """Asked at every boundary, with rounds between, until it is no longer open."""
        end = time.monotonic() + 20
        while True:
            said, why = call()
            if said != "open":
                return said, why
            assert time.monotonic() < end, why
            self.rounds(*widths)

    def out(self, r, widths=(2,)):
        self.empty(r)
        self.rounds(*widths)
        assert self.tell(lambda: self.seats.ask_to_leave(r - 1), widths) == ("ready", "")
        until(self.ctl.acked)
        assert self.seats.leave_now(r - 1) == (True, "")

    def back(self, r, widths=(2,)):
        until(self.ctl.acked)
        self.ctl.verify(block=False)
        assert self.tell(lambda: self.seats.ask_to_join(r - 1), widths) == ("ready", "")
        assert self.seats.join_now(r - 1) == (True, "")

    def close(self):
        self.stop.set()
        for t in self.threads:
            t.join(10.0)
        assert not self.errors, self.errors


class _Cpu(fw.CpuTier):
    max_rows = 4

    def __init__(self, fn):
        self.fn = fn

    def submit(self, round_no, layer, h, slots, weights):
        return self.fn(layer, h, slots, weights)

    def collect(self, ticket):
        return ticket


@pytest.fixture
def group(tmp_path):
    g = Group(tmp_path)
    yield g
    g.stop.set()
    for t in g.threads:
        t.join(10.0)


@pytest.mark.parametrize("r", CARDS)
def test_a_card_goes_and_comes_back_and_every_sum_is_right(group, r):
    group.rounds(1, 3, 4, 20)
    assert group.asked[r] > 0
    group.out(r)
    until(lambda: group.seats.parked(r - 1)[0])
    puts, asked = len(group.fabric.puts), group.asked[r]
    group.rounds(1, 4, 20, 9, 2)
    group.give(CARDS[r % 3])                                 # (the table goes on changing without it)
    group.rounds(3, 20)
    assert group.asked[r] == asked and not any(dst == r for _src, dst, _off, _n in group.fabric.puts[puts:]), "nobody asks a parked card, and nobody writes into its window"
    assert group.ctl.away == {r - 1} and group.word == 1 << (r - 1)
    group.back(r)
    assert group.ctl.away == frozenset() and group.word == 0
    group.rounds(2, 20)
    group.give(r)
    group.rounds(*[4] * 6, 20)
    assert group.asked[r] > asked, "it has experts again and computes them"
    assert group.maps[r].fingerprint() == group.maps[0].fingerprint() if hasattr(group.maps[r], "fingerprint") else FC.tier_map_digest(group.maps[r]) == FC.tier_map_digest(group.maps[0])
    group.close()


def test_two_cards_go_one_behind_the_other_and_the_last_one_stays(group):
    for r in (3, 1):
        group.out(r)
        until(lambda r=r: group.seats.parked(r - 1)[0])
        group.rounds(3, 20)
    said, why = group.seats.ask_to_leave(1)
    assert said == "refused" and "last partner" in why
    group.back(1)
    group.rounds(3, 20)
    group.back(3)
    group.give(1), group.give(3)
    group.rounds(4, 20, 4)
    assert group.ctl.away == frozenset() and group.word == 0
    group.close()


def test_the_host_changes_its_mind_and_a_card_that_is_not_empty_stays(group):
    group.rounds(2)
    assert group.tell(lambda: group.seats.ask_to_leave(1))[0] == "ready" and group.peers[2].card_out.leaving
    group.rounds(3)
    until(group.ctl.acked)
    ok, why = group.seats.leave_now(1)
    assert not ok and f"{L * HOLDS[TIER[2]]} experts still belong to it" in why and group.words == []
    group.rounds(4, 20)
    assert group.seats.stay(1)
    group.rounds(2, 2)
    until(lambda: not group.peers[2].card_out.leaving)
    group.empty(2)
    group.rounds(2)
    assert group.tell(lambda: group.seats.ask_to_leave(1))[0] == "ready"
    until(group.ctl.acked)
    group.seats.busy = lambda seat: "a lent row"
    assert group.seats.leave_now(1) == (False, "seat 1 is not empty: a lent row")
    group.seats.busy = lambda seat: ""
    group.seats.gone = lambda mask: "the kernels would not"
    assert group.seats.leave_now(1) == (False, "the kernels would not") and group.ctl.away == frozenset()
    group.rounds(4, 20)
    group.close()


def test_a_card_that_cannot_leave_says_why_and_nothing_else_happens(group):
    group.peers[3].card_out._why_not = lambda: "it has something of its own to do"
    said, why = group.tell(lambda: group.seats.ask_to_leave(2))
    assert (said, why) == ("refused", "it has something of its own to do") and not group.ctl.nacks
    group.rounds(4, 20)
    group.peers[3].control.seat_record = None
    assert group.tell(lambda: group.seats.ask_to_leave(2))[0] == "refused"
    group.rounds(4)
    group.close()


def test_a_card_on_which_something_still_runs_is_out_and_keeps_its_memory(group):
    O.ON_PARK.append(lambda: (_ for _ in ()).throw(RuntimeError("a copy is under way")))
    group.out(2)
    until(lambda: "a copy is under way" in group.seats.parked(1)[1])
    group.rounds(4, 20)
    assert not group.seats.parked(1)[0] and O.parked() and not group.peers[2].card_out.rests
    group.close()


def test_a_card_that_cannot_rest_computes_again(group, monkeypatch):
    """Nobody has anything of a card that keeps its memory and computes nothing."""
    busy = lambda: (_ for _ in ()).throw(RuntimeError("a copy is under way"))                              # noqa: E731
    O.ON_PARK.append(busy)
    assert not group.seats.stands(1)
    group.out(2)
    until(lambda: "a copy is under way" in group.seats.parked(1)[1])
    assert group.seats.stands(1)
    real = O.PeerSeat._take_over
    monkeypatch.setattr(O.PeerSeat, "_take_over", lambda self, *a: (_ for _ in ()).throw(RuntimeError("no room")))
    said, why = group.tell(lambda: group.seats.ask_to_join(1))
    assert said == "refused" and "no room" in why and group.ctl.held == "" and not group.seats.parked(1)[0], "that came to nothing: it has not parked by it, and its memory stays"
    group.rounds(4, 20)
    monkeypatch.setattr(O.PeerSeat, "_take_over", real)
    n = group.asked[2]
    group.back(2)
    group.give(2)
    group.rounds(4, 20)
    assert group.asked[2] > n and not O.parked() and group.ctl.away == frozenset()
    O.ON_PARK.remove(busy)
    group.out(2)
    until(lambda: group.seats.parked(1)[0])
    group.back(2)
    group.rounds(4, 20)
    group.close()


def test_a_card_that_rests_after_all_while_it_is_asked_back_says_so(group, monkeypatch):
    """The host saw it busy and asks it back; it has come to rest by then, and cannot come back. Nobody else would tell him: its memory could not be had until the next start."""
    monkeypatch.setattr(O, "AGAIN_S", 0.05)
    left, real = [True], O.PeerSeat._take_over

    def busy():
        if left[0]:
            raise RuntimeError("a copy is under way")

    O.ON_PARK.append(busy)
    group.out(2)
    until(lambda: "a copy is under way" in group.seats.parked(1)[1])
    left[0] = False
    until(lambda: group.peers[2].card_out.rests)             # (and the host has not looked since)
    monkeypatch.setattr(O.PeerSeat, "_take_over", lambda self, *a: (_ for _ in ()).throw(RuntimeError("no room")))
    said, why = group.tell(lambda: group.seats.ask_to_join(1))
    assert said == "refused" and "no room" in why and group.seats.state[1] == "leaving"
    until(lambda: group.seats.parked(1)[0])
    monkeypatch.setattr(O.PeerSeat, "_take_over", real)
    group.back(2)
    group.give(2)
    group.rounds(4, 20)
    group.close()


def _left_in_the_middle(group, tell):
    """A round in which card 2 is asked for the first layer and for no other one; ``tell()`` in between."""
    group.empty(2)
    group.rounds(2)
    assert group.tell(lambda: group.seats.ask_to_leave(1)) == ("ready", "")
    until(group.ctl.acked)
    group.peers[2].deadline_s = 0.3
    r = int(group.host.round_no)
    group.ctl.round_fn = lambda: r + 1                       # (the round that is launched next)
    for l in range(L):
        if l == 1:
            tell()
        h, (ids, w) = kit.make_h(r, l, 2), kit.make_route(r, l, 2)
        out = group.host.moe_forward(l, h, ids, w, shared_out=kit.shared_out(group.W, h))
        assert torch.equal(out.float(), kit.dense_reference(group.W, l, h, ids, w).to(kit.DT).float())
    group.ctl.round_fn = lambda: int(group.host.round_no)


def test_a_card_that_waits_in_a_round_that_goes_on_without_it_does_not_take_the_server_with_it(group):
    """Whatever left it there: the host has told it off, so nobody waits for it. It gives up its round and parks; its memory can be had."""
    assert L > 1
    _left_in_the_middle(group, lambda: group.seats.leave_now(1))
    assert not group.seats.stands(1), "it stands in the middle of its last round"
    until(lambda: group.seats.parked(1)[0])
    assert "broke off, FormhpPeerDeadline" in group.peers[2].card_out.broke and not group.errors
    group.rounds(4, 20)
    group.give(1)
    group.rounds(2)
    said, why = group.tell(lambda: group.seats.ask_to_join(1))
    assert said == "refused" and "computes again after the next start" in why, "what a round that broke off has left there is nobody's to say"
    group.rounds(4, 20)
    assert group.seats.parked(1)[0]
    group.close()


def test_a_card_that_is_still_wanted_ends_the_server_when_its_round_does(group):
    """The host is silent, and has told nobody off: then something else is wrong."""
    _left_in_the_middle(group, lambda: group.ex[0].set_away([2]))
    until(lambda: group.errors)
    assert "FormhpPeerDeadline" in type(group.errors[0]).__name__ and not group.peers[2].card_out.broke
    group.errors.clear()
    group.close()


@pytest.mark.parametrize("times", (1, 3))
def test_a_card_that_could_not_rest_tries_again(group, monkeypatch, caplog, times):
    """.. and a moment's wait is no error in the log."""
    monkeypatch.setattr(O, "AGAIN_S", 0.05)
    left = [times]

    def busy():
        left[0] -= 1
        if left[0] >= 0:
            raise RuntimeError("a copy is under way")

    O.ON_PARK.append(busy)
    group.out(2)
    until(lambda: "a copy is under way" in group.seats.parked(1)[1] or left[0] < 0)
    group.rounds(4, 20)
    until(lambda: group.seats.parked(1)[0])
    assert left[0] == -1 and group.peers[2].card_out.rests and group.seats.board.reason(1) == ""
    assert [r.levelname for r in caplog.records if "a copy is under way" in r.getMessage()] == ["WARNING", "ERROR"][: times]
    group.back(2)
    group.give(2)
    group.rounds(4, 20)
    group.close()


def test_a_record_that_breaks_off_leaves_both_sides_with_the_same_cards(group, monkeypatch):
    group.empty(2)
    group.rounds(2)
    until(group.ctl.acked)
    group.ctl.verify(block=False)
    with monkeypatch.context() as broken:
        broken.setattr(group.ctl, "send", lambda *a, **k: (_ for _ in ()).throw(OSError("no such link")))
        assert group.seats.ask_to_leave(1) == ("open", "OSError: no such link") and not group.seats.state
    assert group.tell(lambda: group.seats.ask_to_leave(1))[0] == "ready"
    until(group.ctl.acked)
    with monkeypatch.context() as broken:
        broken.setattr(group.ctl, "send", lambda *a, **k: (_ for _ in ()).throw(OSError("no such link")))
        assert not group.seats.stay(1) and group.seats.state[1] == "ready"
    with monkeypatch.context() as broken:                    # nothing has gone out: the card stays, and the 5090 is told so
        broken.setattr(group.ctl, "send", lambda *a, **k: (_ for _ in ()).throw(OSError("no such link")))
        assert group.seats.leave_now(1) == (False, "OSError: no such link")
    assert [m for _r, m in group.words] == [2, 0] and group.ctl.away == frozenset()
    group.rounds(4, 20)
    until(group.ctl.acked)
    put = group.ctl._put_out
    with monkeypatch.context() as broken:                    # the cards have it already: the rounds go on without the one it names
        broken.setattr(group.ctl, "_put_out", lambda *a, **k: (put(*a, **k), (_ for _ in ()).throw(OSError("broken off")))[0])
        assert group.seats.leave_now(1) == (True, "")
    assert group.word == 2 and group.ctl.away == {1}
    group.rounds(4, 20)
    until(lambda: group.seats.parked(1)[0])
    group.back(2)
    group.rounds(4, 20)
    group.close()


def test_a_card_whose_answers_are_fetched_has_that_word_set_anew_too(group):
    g, ex = group.geo, group.ex[2]
    assert g.pull_depth >= 1
    group.out(2)
    until(lambda: group.seats.parked(1)[0])
    ex.pull = True
    until(group.ctl.acked)
    group.ctl.verify(block=False)
    assert group.tell(lambda: group.seats.ask_to_join(1))[0] == "ready"
    at = int(group.seats.board.words[1][O.H_ROUND])
    words = [int(ex.window[o: o + 4].view(torch.uint32)) for o in (g.peer_out_consumed_flag(k) for k in range(g.pull_depth))]
    assert words == [ex._pull_use(at - 1, L - 1, 0)] * g.pull_depth
    ex.pull = False
    assert group.seats.join_now(1)[0]
    group.rounds(4, 20)
    group.close()


def test_a_card_that_does_not_take_the_table_over_stays_out_and_records_go_on(group, monkeypatch):
    group.out(2)
    until(lambda: group.seats.parked(1)[0])
    monkeypatch.setattr(O, "TABLE_S", 0.05)
    real = O.PeerSeat._take_over
    monkeypatch.setattr(O.PeerSeat, "_take_over", lambda self, *a: (time.sleep(0.2), real(self, *a)))
    said, why = group.tell(lambda: group.seats.ask_to_join(1))
    assert said == "refused" and "has not taken the table over" in why and group.ctl.held == ""
    group.give(1)
    group.rounds(4, 20)
    time.sleep(0.3)                                          # (its late answer is to a question nobody asks any more)
    group.rounds(2)
    monkeypatch.setattr(O.PeerSeat, "_take_over", lambda self, *a: (_ for _ in ()).throw(RuntimeError("no room")))
    monkeypatch.setattr(O, "TABLE_S", 5.0)
    said, why = group.tell(lambda: group.seats.ask_to_join(1))
    assert said == "refused" and "no room" in why
    monkeypatch.setattr(O.PeerSeat, "_take_over", real)
    group.back(2)
    group.give(2)
    group.rounds(4, 20)
    group.close()


def test_a_table_that_is_not_the_hosts_brings_nobody_back(group, monkeypatch):
    group.out(2)
    until(lambda: group.seats.parked(1)[0])
    real = O.whole_table

    def other(tmap):
        cells = real(tmap)
        a, b = np.flatnonzero(cells[:, 2] == fw.TIER_CPU)[:2]
        cells[[a, b], 4] = cells[[b, a], 4]                  # (two experts in each other's rows of the RAM)
        return cells

    monkeypatch.setattr(O, "whole_table", other)
    said, why = group.tell(lambda: group.seats.ask_to_join(1))
    assert said == "refused" and "its table is" in why and group.ctl.held == ""
    group.rounds(4, 20)
    monkeypatch.setattr(O, "whole_table", real)
    group.back(2)
    group.rounds(4, 20)
    group.close()


def test_a_record_that_goes_out_meanwhile_ends_the_way_back_and_not_the_server(group):
    group.out(2)
    until(lambda: group.seats.parked(1)[0])
    until(group.ctl.acked)
    group.ctl.verify(block=False)
    assert group.seats.ask_to_join(1)[0] == "open" and "whole table" in group.ctl.preflight(1)
    group.give(1)                                            # (whoever sends without asking first)
    said, why = group.tell(lambda: group.seats.ask_to_join(1))
    assert said == "refused" and "went out while" in why
    group.rounds(4, 20)
    group.back(2)
    group.rounds(4, 20)
    group.close()


#: rounds after which a word of a window that was left alone looks newer than the one that is waited for, and a little more
LONG = (1 << 31) // (L * 64) + 1000


def _later(group, rounds, away):
    """So many rounds have gone by, for everybody who had a part in them."""
    now = int(group.host.round_no) + rounds
    until(group.ctl.acked)
    group.ctl.verify(block=False)
    with_part = [r for r in CARDS if r != away]
    time.sleep(0.02)
    for r in with_part:
        g, ex = group.geo, group.ex[r]
        O._set_words(ex, [f(k) for k in range(g.buffer_depth) for f in (g.peer_req_arrive_flag, g.peer_part_consumed_flag)], O._last_use(ex, now))
        O._set_words(group.ex[0], [g.host_part_arrive_flag(r - 1, k) for k in range(g.buffer_depth)], O._last_use(ex, now))
        group.peers[r]._cursor.round = now
    O._set_words(group.ex[0], [group.geo.host_req_consumed_flag(k) for k in range(group.geo.buffer_depth)], O._last_use(group.ex[0], now))
    group.host._cursor.round = now


@pytest.mark.parametrize("reset", [True, False])
def test_a_card_may_be_away_for_as_long_as_it_likes(group, monkeypatch, reset):
    """The words that count with the rounds are compared modulo 2^32: hours later an old one would be taken for a new request, or for an answer that a slow card has not given yet. (Without the reset this very test fails.)"""
    group.rounds(4, 20, 4)
    group.out(2)
    until(lambda: group.seats.parked(1)[0])
    _later(group, LONG, 2)
    group.rounds(4, 20)
    if not reset:
        monkeypatch.setattr(O, "_set_words", lambda *a: None)
    group.back(2)
    time.sleep(0.1)                                          # (it looks for its first request before there is one)
    group.slow[2] = 0.01
    if reset:
        group.rounds(4, 20)
        group.give(2)
        group.rounds(*[4] * 6, 20)
        group.close()
        return
    noticed = ""
    try:                                                     # (another sum, a torn header, a broken epoch: whatever the old bytes make of it)
        group.rounds(*[4] * 3)
        group.give(2)
        group.rounds(*[4] * 6, 20)
    except Exception as exc:  # noqa: BLE001
        noticed = f"{type(exc).__name__}: {exc}"
    time.sleep(0.05)
    assert noticed or group.errors, "the old words were taken for nothing: then this test shows nothing"


def test_no_kernel_is_launched_ahead_of_a_request_once_the_card_is_ready(group):
    p, armed = group.peers[2], []
    p.graph = NS(prearm_ok=True, serve_round_prearmed=lambda stop: armed.append(int(p._cursor.round)) or "classic", serve_round=lambda: None, note_ctrl_classic=lambda *_a: None)
    group.rounds(2, 2)
    until(lambda: armed)
    group.empty(2)
    group.rounds(2)
    assert group.tell(lambda: group.seats.ask_to_leave(1))[0] == "ready"
    n = len(armed)
    group.rounds(2, 2, 2)
    assert len(armed) == n
    until(group.ctl.acked)
    assert group.seats.leave_now(1)[0]
    until(lambda: group.seats.parked(1)[0])
    group.rounds(2)
    group.back(2)
    group.rounds(2, 2)
    until(lambda: len(armed) > n)
    group.close()


def test_an_errand_is_done_between_two_rounds_and_nothing_waits_on_the_card_meanwhile(group):
    """What only the round loop's own thread may do, a step at a time, on a card in the group and on a parked one."""
    p, armed, done = group.peers[2], [], []
    me = {}
    p.graph = NS(prearm_ok=True, serve_round_prearmed=lambda stop: armed.append(len(done)) or "classic", serve_round=lambda: None, note_ctrl_classic=lambda *_a: None)
    todo = [0]

    def turn():
        if threading.get_ident() != me["2"]:                 # (all cards of this world live in one process)
            return False
        assert p._cursor.next_layer == 0
        time.sleep(0.004)                                    # (long enough for a request to come meanwhile)
        done.append(int(p._cursor.round))
        todo[0] -= 1
        return todo[0] > 0

    me["2"] = group.threads[1].ident
    O.ERRANDS.append((lambda: todo[0] > 0 and threading.get_ident() == me["2"], turn))
    group.rounds(2, 2)
    todo[0] = 60
    group.rounds(*[4, 2] * 6)
    until(lambda: todo[0] == 0)
    assert len(done) == 60 and len(set(done)) > 4, "rounds were served between the steps"
    assert not [n for n in armed if 0 < n < 60], "nothing is launched ahead while an errand is open"
    group.out(2)
    until(lambda: group.seats.parked(1)[0])
    todo[0] = 3
    until(lambda: todo[0] == 0)
    O.ERRANDS.append((lambda: True, lambda: (_ for _ in ()).throw(RuntimeError("no such view"))))
    group.rounds(4, 20)
    group.back(2)
    group.rounds(4, 20)
    group.close()


def test_a_parked_card_names_no_copy_any_more_and_its_loads_get_through(group, monkeypatch):
    """A 3080 keeps a word for every expert whose bytes stay in his row when he moves to the 5090: with its memory gone he would be made a home without his bytes."""
    from flliper.srt.layers.moe import formhp_bufswap_peer as BP

    class Data:
        def __init__(self):
            self._shadow, self._shadow_at, self.lives = {(0, 5): 1, (2, 7): 0}, {(0, 1): 5, (2, 0): 7, (3, 1): 9}, set()

        def shadow_slots(self):
            return dict(self._shadow)

        def discard(self, l, e):
            if (l, e) in self.lives:
                return False
            del self._shadow_at[l, self._shadow.pop((l, e))]
            return True

    d, looked = Data(), []

    def at_round():                                          # (the round loop calls it at every boundary; these two loads take until the card is on its way out)
        looked.append(O.parked())
        if O.parked():
            ld.loader.inflight.pop()

    ld = NS(loader=NS(inflight=[1, 2]), at_round=at_round)
    monkeypatch.setitem(BP._PEER, id(d), ld)
    group.empty(2)
    group.rounds(2)
    until(group.ctl.acked)
    group.peers[2].control.data = d
    group.out(2)
    until(lambda: group.seats.parked(1)[0])
    assert looked[-2:] == [True, True] and looked.count(True) == 2 and not ld.loader.inflight and not d._shadow and not d._shadow_at
    group.rounds(4)
    d._shadow, d._shadow_at, d.lives = {(0, 5): 1}, {(0, 1): 5}, {(0, 5)}
    with pytest.raises(Exception, match="layer 0 expert 5 lives on this card"):
        BP.lay_down(d)
    ld.loader.inflight, ld.at_round = [1], lambda: None
    with pytest.raises(Exception, match="1 loads into this card have not ended"):
        BP.lay_down(d, seconds=0.02)
    group.peers[2].control.data = None
    group.back(2)
    group.rounds(4)
    group.close()


def test_a_card_rests_only_when_no_piece_of_a_prompt_has_its_rows_any_more(group, monkeypatch):
    """The host has given a part up that did not answer, and its thread is still at it. MUTANT (nobody asks for it): the card is parked, its memory goes, and the part's last kernels write there."""
    from flliper.srt.layers.moe import formhp_lent_stage as LS

    monkeypatch.setattr(O, "AGAIN_S", 0.05)
    stage = NS(lock=threading.Lock(), taken=True)
    monkeypatch.setitem(LS.HERE, "stage", stage)
    group.empty(2)
    group.rounds(2)
    until(group.ctl.acked)
    group.peers[2].control.data = NS(mailbox=None)
    group.out(2)
    until(lambda: "still has the rows it lends" in group.seats.parked(1)[1])
    group.rounds(4)
    assert not group.seats.parked(1)[0] and not group.peers[2].card_out.rests
    stage.taken = False
    until(lambda: group.seats.parked(1)[0])
    group.peers[2].control.data = None
    group.back(2)
    group.rounds(4)
    group.close()


def test_the_lane_s_thread_does_not_touch_a_card_that_parks_while_it_stands_at_the_lock(monkeypatch):
    """It has seen the card in the group and waits for the lock; the card is laid down under that lock meanwhile."""
    from flliper.srt.layers.moe import formhp_bufswap_peer as BP

    monkeypatch.setattr(BP, "_PEER_LOCK", threading.Lock()), monkeypatch.setenv("FLLIPER_FORMHP_BUFSWAP_PEER_THREAD", "1")
    seen = []
    ld = NS(loader=NS(inflight=[], next_seq=1, seat=1, max_issue=8, board=NS(head=lambda _s: 1)), at_round=lambda: seen.append(O.parked()), _stop=False)
    BP._start_poller(ld)
    try:
        for _ in range(60):
            until(lambda n=len(seen): len(seen) > n)
            with BP._PEER_LOCK:                              # (as the card's own thread lays it down)
                time.sleep(0.0005)                           # (by now the lane's thread stands at the lock)
                O._PARKED.set()
            time.sleep(0.001)
            O._PARKED.clear()
            if True in seen:
                break
        assert True not in seen
    finally:
        ld._stop = True
        ld._poller.join(5.0)


def test_the_exchange_keeps_one_partner():
    ex = exchanges(geometry())[1][0]
    ex.set_away([2])
    assert ex.prefill_peers == (1, 3) and ex._seat_pairs(False) == ex._seat_pairs(True) == [(0, 1), (2, 3)] and fw._window_peers(ex, 2, 1) == [1, 3]
    ex.set_away([])
    assert ex.prefill_peers == CARDS and ex._seat_pairs(False) == [(0, 1), (1, 2), (2, 3)]
    for bad in ([1, 2, 3], [7]):
        with pytest.raises(FormhpShapeMismatch):
            ex.set_away(bad)


# ---- the line ----------------------------------------------------------------------------------------------------------------------------------------
class Line:
    """The 5090's stream: rounds, table edits and the word stand in it in the order they were given, and nothing of them has happened before its turn. The partner cards are threads with the real control and the real PeerSeat; their windows lie
    where a record gets to at once, in front of rounds that were launched before it."""

    def __init__(self, tmp_path, early=False):
        self.geo, tabs = geometry(), tables()
        self.fabric, self.ex = exchanges(self.geo)
        self.maps = {r: a_map(tabs) for r in (0, *CARDS)}
        self.card, self.mask = a_map(tabs), 0                # what the 5090's kernels read: its table, the word
        self.early, self.q, self.next, self.done, self.bad = early, [], 0, 0, []
        self.ctl = FC.HostControl(self.ex[0], 64)
        self.ctl.attach_map(self.maps[0])
        self.ctl.round_fn = lambda: self.next
        self.path = str(tmp_path / "board")
        self.seats = O.HostSeats(self.ctl, self.maps[0], self._gone, tier_of_seat=peer_tier, path=self.path)
        self.lock, self.requests, self.answers, self.stop = threading.Condition(), {r: set() for r in CARDS}, {}, False
        self.rt = {}
        for r in CARDS:
            rt = self.rt[r] = NS(control=FC.PeerControl(self.ex[r], self.maps[r], 64), tier_map=self.maps[r], exchange=self.ex[r], _cursor=NS(round=0), lanes=None, device=torch.device("cpu"))
            rt.control.round_fn = lambda rt=rt: rt._cursor.round
            rt.card_out = O.PeerSeat(rt, path=self.path)
        self.threads = [threading.Thread(target=self._partner, args=(r,), daemon=True) for r in CARDS]
        for t in self.threads:
            t.start()

    def _gone(self, mask):
        if self.early:
            self.mask = mask                                 # (written at once, beside the stream)
        else:
            self.q.append(lambda: setattr(self, "mask", mask))

    def _partner(self, r):
        rt = self.rt[r]
        while not self.stop:
            rt.control.serving_round = rt._cursor.round
            rt.control.apply_pending()
            if rt.card_out.due():
                if not rt.card_out.park(lambda: self.stop):
                    return
                continue
            n = rt._cursor.round
            if (n in self.requests[r]):
                rt.control.apply_pending()                   # (the record that was there before the request)
                t = rt.tier_map.host_tables()[0].numpy()
                with self.lock:
                    self.answers[r, n] = t == TIER[r]
                    rt._cursor.round = n + 1
                    self.lock.notify_all()
            else:
                time.sleep(0.0002)

    def _round(self, n):
        mask = self.mask
        there = [r for r in CARDS if not mask >> (r - 1) & 1]
        t = self.card.host_tables()[0].numpy()
        for r in there:
            self.requests[r].add(n)
        with self.lock:
            if not self.lock.wait_for(lambda: all((r, n) in self.answers for r in there), 3.0):
                self.bad.append(f"round {n} waits for {[r for r in there if (r, n) not in self.answers]}")
                self.done += 1
                return
        by = ((t == fw.TIER_HOST) | (t == fw.TIER_CPU)).astype(int) + sum(self.answers[r, n].astype(int) for r in there)
        if (by != 1).any():
            self.bad.append(f"round {n}: {int((by != 1).sum())} experts are computed by nobody or twice")
        for r in there:
            other = t == TIER[r]
            if (other != self.answers[r, n]).any():
                self.bad.append(f"round {n}: card {r} computes by another table")
        self.done += 1

    # -- the host
    def launch(self):
        self.q.append(lambda n=self.next: self._round(n))
        self.next += 1

    def step(self, n=1):
        for _ in range(n):
            if self.q:
                self.q.pop(0)()

    def drain(self):
        while self.q:
            self.step()

    def ahead(self, n):
        """So many rounds stand on the card that have not begun."""
        while self.next - self.done < n:
            self.launch()
        while self.next - self.done > n:
            self.step()

    def move(self, cells):
        some = np.array(cells, np.int32)
        self.answered()
        FC.apply_cells(self.maps[0], some)
        self.q.append(lambda: FC.apply_cells(self.card, some))
        self.ctl.send(some, FC.tier_map_digest(self.maps[0]))

    def answered(self):
        """Rounds go by until every card has answered the last record (one of a round answers when that round comes)."""
        end = time.monotonic() + 20
        while not self.ctl.acked_nowait():
            assert time.monotonic() < end and not self.bad, self.bad
            self.launch(), self.step(2)
            time.sleep(0.0005)
        self.ctl.verify(block=False)

    def all_of(self, r):
        t = self.maps[0].host_tables()[0].numpy()
        return [(int(l), int(e)) for l, e in zip(*np.nonzero(t == TIER[r]))]

    def close(self):
        self.stop = True
        for t in self.threads:
            t.join(10.0)


@pytest.fixture
def line(tmp_path):
    made = []

    def make(**k):
        made.append(Line(tmp_path, **k))
        return made[-1]

    yield make
    for x in made:
        x.close()


def _goes(x, r, ahead, begun, wait_s=3.0):
    """Card ``r`` goes: its experts move out while ``ahead`` rounds stand on the 5090, of which the first entry or two have ``begun``. -> has it parked?"""
    x.ahead(ahead)
    for l, e in x.all_of(r):
        x.move([cells_to(x.maps[0], l, e, fw.TIER_CPU)])
        x.ahead(ahead)
    x.answered()
    while (said := x.seats.ask_to_leave(r - 1))[0] == "open":
        x.launch(), x.step(1), time.sleep(0.0003)
    assert said[0] == "ready"
    x.answered()
    x.ahead(ahead)
    ok, why = x.seats.leave_now(r - 1)
    assert ok, why
    for _ in range(2):
        x.launch()
    x.step(begun)
    x.launch()
    x.drain()
    end = time.monotonic() + wait_s
    while not x.seats.parked(r - 1)[0] and time.monotonic() < end and not x.bad:
        x.launch(), x.drain(), time.sleep(0.001)
    return x.seats.parked(r - 1)[0]


def _comes(x, r, ahead, begun):
    x.answered()
    x.ahead(ahead)
    while (said := x.seats.ask_to_join(r - 1))[0] == "open":
        if x.next < x.done + ahead + 3:
            x.launch()
        x.step(1), time.sleep(0.0003)
    assert said[0] == "ready", said
    x.ahead(ahead)
    ok, why = x.seats.join_now(r - 1)
    assert ok, why
    for _ in range(2):
        x.launch()
    x.step(begun)
    x.launch()


@pytest.mark.parametrize("ahead", [0, 1, 2, 3])
@pytest.mark.parametrize("begun", [0, 1, 2, 3])
def test_a_change_at_every_place_of_rounds_that_are_on_their_way(line, ahead, begun):
    x = line()
    x.ahead(2)
    assert _goes(x, 2, ahead, begun), x.bad
    x.move([cells_to(x.maps[0], 0, int(np.flatnonzero(x.maps[0].host_tables()[0][0].numpy() == fw.TIER_CPU)[0]), TIER[1])])
    x.ahead(2)
    _comes(x, 2, ahead, begun)
    for l in range(L):
        x.move([cells_to(x.maps[0], l, int(np.flatnonzero(x.maps[0].host_tables()[0][l].numpy() == fw.TIER_CPU)[0]), TIER[2])])
        x.ahead(2)
    x.answered()
    x.launch(), x.drain()
    assert not x.bad and x.answers[2, x.next - 1].sum() == L
    served = sorted(n for r, n in x.answers if r == 2)
    gap = [n for a, b in zip(served, served[1:]) for n in range(a + 1, b)]
    assert gap and gap == list(range(gap[0], gap[-1] + 1)) and gap[0] > 0, "one stretch without the card, and every round in front of it and behind it with it"


@pytest.mark.parametrize("ahead", [1, 2, 3])
def test_a_word_that_does_not_wait_for_its_place_is_found_out(line, ahead):
    """Written beside the stream it holds for rounds that were launched before it: on the way out one of them leaves the card out, which waits for it and never parks; on the way back one of them asks a card that has been told of a later round."""
    x = line(early=True)
    x.ahead(2)
    assert not _goes(x, 2, ahead, 0, wait_s=1.0)
    assert x.rt[2]._cursor.round < x.seats.of[1]["round"], "it still waits for a round that was launched with it"
    y = line()
    y.ahead(2)
    assert _goes(y, 2, ahead, 0)
    y.early = True
    _comes(y, 2, ahead, 0)
    y.drain()
    assert y.bad and "waits for [2]" in y.bad[0]


def test_a_card_that_still_has_a_share_is_missed_in_the_sum(line):
    """What the world is for: told off without having been emptied, the card's experts are computed by nobody, and it is said."""
    x = line()
    x.ahead(2)
    x._gone(1 << 1)
    x.launch(), x.drain()
    assert any("computed by nobody" in b for b in x.bad)


# ---- the record --------------------------------------------------------------------------------------------------------------------------------------
def test_the_table_as_cells_is_the_table():
    m, n = a_map(tables()), a_map(tuple(np.zeros_like(t) for t in tables()))
    n = ExpertTierMap(torch.full((L, E), fw.TIER_CPU, dtype=torch.uint8), torch.full((L, E), NO_SLOT, dtype=torch.int16), torch.arange(E, dtype=torch.int32).expand(L, E).clone(), device="cpu", n_peers=3)
    FC.apply_cells(n, O.whole_table(m))
    assert FC.tier_map_digest(m) == FC.tier_map_digest(n) and (n.host_cpu_rows() == m.host_cpu_rows()).all()


def test_a_board_of_another_shape_is_refused(tmp_path):
    O.Board(str(tmp_path / "b"), 3, 48, make=True)
    b = O.Board(str(tmp_path / "b"), 3, 48)
    b.reason(1, "x" * 1000)
    assert b.reason(1) == "x" * (O.WHY - 1) and b.reason(0) == ""
    with pytest.raises(RuntimeError, match="are expected"):
        O.Board(str(tmp_path / "b"), 4, 48)


def test_a_server_whose_kernels_know_no_missing_seat_keeps_its_cards(group):
    group.seats.gone = None
    said, why = group.seats.ask_to_leave(1)
    assert said == "refused" and "know no missing seat" in why and group.ctl.n_sent == 0
    group.rounds(4, 20)
    group.close()
