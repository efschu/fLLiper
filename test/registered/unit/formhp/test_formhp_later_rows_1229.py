# SPDX-License-Identifier: Apache-2.0
"""FORMHP-LATER-ROWS and FORMHP-CARD-ORDERS: rows of the shared file that get their memory while the server runs, asked of every process and given back only when every process has let go. Real files, real pages, real
processes; the cards' drivers are lists."""
from __future__ import annotations

import ctypes
import fcntl
import json
import mmap
import multiprocessing as mp
import os
import sys
import threading
import time
from types import SimpleNamespace as NS

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest

from flliper.srt import formhp_card_orders as CO
from flliper.srt.layers.moe import formhp_later_rows as LR
from flliper.srt.layers.moe import formhp_peer_cold as PC
from flliper.srt.layers.moe.formhp_cpu_nvfp4_avx2 import ExpertGGML
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=120, suite="base-a-test-cpu")

GU, DN = (96, 1000), (48, 700)                               # (rows of 96 064 + 33 600 bytes: neither a page nor a multiple of one)
L, E, HOST, P1, V1, CPU = 3, 24, 0, 1, 4, 3
AHEAD = {P1: {0: 6, 1: 6, 2: 5}, V1: {0: 4, 1: 0, 2: 4}}


def _tables():
    """Every layer: 4 on the host's card, the partners by AHEAD, the rest in RAM."""
    T = np.full((L, E), CPU, np.int8)
    for l in range(L):
        T[l, :4], a = HOST, 4
        for t, n in AHEAD.items():
            T[l, a: a + n[l]] = t
            a += n[l]
    R = np.full((L, E), -1, np.int32)
    for l in range(L):
        e = np.flatnonzero(T[l] == CPU)
        R[l, e] = np.arange(e.size)
    return NS(tier_of=T, cpu_row=R)


def _cpu(t):
    import torch

    return {l: [ExpertGGML(torch.full(GU, e % 251, dtype=torch.uint8), torch.full(DN, (e + 7) % 251, dtype=torch.uint8), 1.0, 1.0, 1.0) for e in np.flatnonzero(t.tier_of[l] == CPU)] for l in range(L)}


def _more(t, cpu):
    return LR.rows_more({l: len(v) for l, v in cpu.items()}, LR.experts_of(t, (P1, V1)), E)


class Alone:
    rank, world = 0, 5

    def gather(self, x):
        return [x]

    def barrier(self):
        pass


@pytest.fixture
def shared(monkeypatch):
    t = _tables()
    cpu = _cpu(t)
    make = os.memfd_create                                   # (the file has no name: a second end stays open for the other processes of a test)
    monkeypatch.setattr(os, "memfd_create", lambda name: FD.append(make(name)) or os.dup(FD[-1]))
    share, why = PC.open_cold_share(Alone(), cpu, pin=False, later=lambda: _more(t, cpu))
    assert share is not None, why
    PC.relocate_into_share(share, cpu, threads=2)
    share.publish(cpu)
    yield t, cpu, share
    PC.SHARE["share"] = None
    LR._HELD.clear()
    os.close(FD.pop())


FD = []


def _there(share, at, n):
    """Bytes of this stretch that have pages."""
    vec = (ctypes.c_ubyte * (n // mmap.PAGESIZE))()
    assert ctypes.CDLL(None).mincore(ctypes.c_void_p(share.base_ptr() + at), ctypes.c_size_t(n), vec) == 0
    return mmap.PAGESIZE * sum(v & 1 for v in vec)


def _all_areas(share):
    return [r for c in share.layout["later"] for r in LR.ranges_of_area(share.layout, c)]


class Driver:
    """A card's: what it has registered, and how much it takes."""

    def __init__(self, room=1 << 40, keeps=()):
        self.have, self.room, self.keeps, self.calls = {}, room, set(keeps), []

    def hooks(self):
        return {"register": self.register, "free": lambda: self.room - sum(self.have.values()), "unregister": self.unregister, "known": lambda a, n: a in self.have}

    def register(self, a, n):
        self.calls.append((a, n))
        self.have[a] = n
        return True

    def unregister(self, a):
        if len(self.have) not in self.keeps:
            self.have.pop(a, None)


# ---- the file --------------------------------------------------------------------------------------------------------------------------------------------
def test_what_the_start_fills_is_what_it_was():
    """The areas change nothing in front of them: rows, places, registrations."""
    t = _tables()
    cpu = _cpu(t)
    plain, more = PC.ColdShare.layout_for(cpu, n_cards=5), PC.ColdShare.layout_for(cpu, n_cards=5, later=_more(t, cpu))
    assert "later" not in plain and "map_size" not in plain
    assert [v[1:] for v in plain["regions"].values()] == [v[1:] for v in more["regions"].values()]
    assert more["map_size"] > more["size"] and more["rows"] > plain["rows"]
    assert PC.pin_ranges(more)[0] == [(0, more["size"])] and all(a + n <= more["size"] for a, n in PC.share_cuts(more))
    assert PC.ColdShare.layout_for(cpu, n_cards=5, later=None) == plain and PC.ColdShare.layout_for(cpu, n_cards=5, later={}) == plain


def test_an_area_holds_every_expert_the_card_was_born_with_and_two_more():
    t = _tables()
    cpu = _cpu(t)
    more = _more(t, cpu)
    assert more == {P1: {l: AHEAD[P1][l] + LR.SPARE for l in range(L)}, V1: {l: n + LR.SPARE for l, n in AHEAD[V1].items() if n}}
    lay = PC.ColdShare.layout_for(cpu, n_cards=5, later=more)
    some = sorted((at, at + n * LR.step_of(lay, l)) for c in lay["later"].values() for l, (at, n) in c.items())
    assert some[0][0] >= lay["size"] and some[-1][1] <= lay["map_size"] and all(a[1] <= b[0] for a, b in zip(some, some[1:])) and all(a % LR.HUGE == 0 for a, _b in some)
    # the processor's tables have a place an expert of the layer, no more
    assert LR.rows_for({"later": {P1: {0: (0, 9), 1: (0, 7), 2: (0, 6)}}}, P1, {0: 6, 1: 6, 2: 6, 3: 6, 4: 0}) == {0: 8, 1: 7, 2: 6, 3: 6}, "two more than experts, as far as the area goes"
    assert LR.rows_more({0: 20}, {1: {0: 3}}, 24) == {1: {0: 4}} and LR.rows_more({0: 20}, {1: {0: 4}}, 24) == {1: {0: 4}} and LR.rows_more({0: 20}, {1: {0: 5}}, 24) == {}


def test_the_areas_take_no_ram_until_somebody_asks(shared):
    _t, _c, share = shared
    assert all(_there(share, at, n) == 0 for at, n in _all_areas(share))


def test_a_start_whose_areas_cannot_be_reckoned_goes_on_without(monkeypatch, caplog):
    monkeypatch.setattr(LR, "wanted", lambda _m: True)
    assert LR.at_start(NS(tier_of=None), {}, "/m") is None and "no areas in this start" in caplog.text
    monkeypatch.setattr(LR, "wanted", lambda _m: False)
    assert LR.at_start(_tables(), _cpu(_tables()), "/m") is None


def test_which_model(tmp_path, monkeypatch):
    from flliper.srt import formhp_expert_format as EF

    (tmp_path / "config.json").write_text('{"architectures": ["DeepseekV41ForCausalLM"]}')
    monkeypatch.setattr(EF, "current", lambda: NS(name="gguf"))
    assert LR.wanted(str(tmp_path))
    monkeypatch.setenv(LR.ENV, "0")
    assert not LR.wanted(str(tmp_path))
    monkeypatch.delenv(LR.ENV)
    monkeypatch.setattr(EF, "current", lambda: NS(name="exl3"))
    assert not LR.wanted(str(tmp_path))
    monkeypatch.setattr(EF, "current", lambda: NS(name="gguf"))
    (tmp_path / "config.json").write_text('{"architectures": ["MistralLarge5ForCausalLM"]}')
    assert not LR.wanted(str(tmp_path)) and not LR.wanted("") and not LR.wanted(str(tmp_path / "nowhere"))


# ---- one process -----------------------------------------------------------------------------------------------------------------------------------------
def _later(shared, **k):
    t, cpu, share = shared
    return LR.LaterRows(share, cpu, {}, note=lambda n: None, **k), {l: n for l, n in AHEAD[P1].items()}


def test_pages_come_and_go(shared):
    later, need = _later(shared)
    share = shared[2]
    told = []
    later.bring(P1, need, told=told.append)
    some = LR.ranges(share.layout, P1, need)
    assert all(_there(share, at, n) == n for at, n in some) and told[-1] == 1.0 and told == sorted(told)
    assert sum(_there(share, at, n) for at, n in _all_areas(share)) == sum(n for _a, n in some), "the card's other rows, and the other card's area, have none"
    assert later.back(P1) == sum(n for _a, n in some)
    assert all(_there(share, at, n) == 0 for at, n in _all_areas(share)) and later.there == {}
    later.bring(P1, need)                                    # .. and again
    later.back(P1)


def test_too_little_ram_leaves_nothing_behind(shared):
    share = shared[2]
    says = iter([1 << 40])
    later, need = _later(shared, free=lambda: next(says, 0), threads=1)      # (there is enough for the first step, then somebody else has it)
    with pytest.raises(LR.Short, match="0.0 GiB of RAM are left"):
        later.bring(P1, need)
    assert later.there == {} and all(_there(share, at, n) == 0 for at, n in _all_areas(share))


def test_who_changes_his_mind_gets_the_pages_back(shared):
    share, asked = shared[2], []
    later, need = _later(shared, threads=1)
    with pytest.raises(LR.Stopped):
        later.bring(P1, need, stop=lambda: asked.append(1) or len(asked) > 1)
    assert later.there == {} and all(_there(share, at, n) == 0 for at, n in _all_areas(share))


def test_the_rows_belong_to_the_cpu_tier_when_they_are_opened(shared):
    import torch

    t, cpu, share = shared
    later, need = _later(shared)
    was = {l: len(cpu[l]) for l in cpu}
    later.bring(P1, need)
    assert later.rows(P1, need) == sum(need.values())
    for l in cpu:
        at, most = share.layout["later"][P1][l]
        assert len(cpu[l]) == was[l] + most and later.claims[l] == set(range(was[l] + need[l], was[l] + most)), "the area's last rows have no pages: nobody may come into them"
        row = cpu[l][was[l] + need[l] - 1]
        assert row._reserve and not row._filled and row._row_pinned and row._pin_settled and row._arena_pinned, "whoever fills it registers nothing more"
        row.gu.fill_(9)
        row.down.fill_(8)
        got = share.expert_view(l, was[l] + need[l] - 1)
        assert torch.equal(got.gu, row.gu) and torch.equal(got.down, row.down), "a partner card finds the row by the board"
        assert int(row.gu.data_ptr()) - share.base_ptr() == int(share.offs[l, was[l] + need[l] - 1, 0])
    later.close(P1)
    assert all(later.claims[l] >= set(later.index[P1][l]) for l in cpu)
    later.reopen(P1)
    assert all(not later.claims[l] & set(later.index[P1][l][: need[l]]) for l in cpu)
    # a second time the same rows, no new ones
    later.close(P1)
    later.forget(P1, shared[0], CPU, {0: {was[0]: 5, 0: 1}})
    later.back(P1)
    later.bring(P1, need)
    later.rows(P1, need)
    assert {l: len(cpu[l]) for l in cpu} == {l: was[l] + share.layout["later"][P1][l][1] for l in cpu} and not cpu[0][was[0]]._filled


def test_who_lives_in_the_area_is_found(shared):
    t, cpu, share = shared
    later, need = _later(shared)
    later.bring(P1, need)
    later.rows(P1, need)
    assert later.left(P1, t, CPU) == []
    e = int(np.flatnonzero(t.tier_of[1] == P1)[0])
    t.tier_of[1, e], t.cpu_row[1, e] = CPU, later.index[P1][1][2]
    assert later.left(P1, t, CPU) == [(1, e, later.index[P1][1][2])]
    holder = {1: {later.index[P1][1][2]: e, 0: 3}}
    with pytest.raises(RuntimeError, match="1 experts live in the rows"):
        later.forget(P1, t, CPU, holder)
    with pytest.raises(RuntimeError, match="forgotten first"):           # (the net under it: no process is asked, no page goes)
        LR.give(later, P1, None, ())
    assert holder[1][later.index[P1][1][2]] == e and later.there[P1]
    t.tier_of[1, e], t.cpu_row[1, e] = P1, -1
    later.forget(P1, t, CPU, holder)
    assert holder == {1: {0: 3}}


def test_the_cards_way_out_and_home_over_the_rows_themselves(shared):
    """``CardEmpty`` and these rows, both the server's own (test_formhp_card_empty_1229 has the exchange, and rows of its own): who may come in, who lives there, and that nothing goes while somebody does."""
    from types import SimpleNamespace as NS

    from flliper.srt.layers.moe import formhp_card_empty as CE

    t, cpu, _share = shared
    later, need = _later(shared)
    board = NS(n_seats=2, cap=4, next_seq=lambda s: 1, answered=lambda s, q: True)
    drv = NS(executor=NS(tables=t), seat_of_tier={P1: 0}, holder={}, pinned_cpu_rows=later.claims, _bufswap=NS(board=board, flights=[], switched=[], leaving=[]), set_peer_row_bound=lambda tier, b: bounds.append(b))
    bounds = []
    later.bring(P1, need)
    later.rows(P1, need)
    c = CE.CardEmpty(drv, P1, later)
    c.out()
    assert later.passing == {l: set(later.index[P1][l][:n]) for l, n in need.items()} and set(bounds[0].values()) == {0}
    assert all(set(range(len(cpu[l]))) - set(later.claims.get(l, ())) >= set(later.index[P1][l][:n]) for l, n in need.items()), "open for them"
    at = {l: list(rows) for l, rows in later.index[P1].items()}
    moved = [(l, int(e)) for l in range(t.tier_of.shape[0]) for e in np.flatnonzero(t.tier_of[l] == P1)]
    for l, e in moved:
        t.tier_of[l, e], t.cpu_row[l, e] = CPU, at[l].pop(0)
    assert c.names() == [] and c.rest() == len(moved) and c.ram_named() == [f"{len(moved)} experts live in the RAM they borrowed"]
    c.back()
    assert bounds[-1] is None and all(set(later.index[P1][l]) <= set(later.claims[l]) for l in need) and drv.cpu_first_from == (P1, {l: frozenset(r) for l, r in later.index[P1].items()})
    here = LR.passing(NS(cpu_rows_passing=later.passing), t.tier_of, t.cpu_row, CPU)
    assert sorted(zip(*np.nonzero(here))) == sorted(moved), "still rows that go: nobody takes one along as his way back"
    for l, e in moved[:-1]:
        t.tier_of[l, e], t.cpu_row[l, e] = P1, -1
    assert c.rest() == 1
    with pytest.raises(RuntimeError, match="1 experts live"):
        later.forget(P1, t, CPU, drv.holder)
    t.tier_of[moved[-1]], t.cpu_row[moved[-1]] = P1, -1
    assert c.ram_named() == []
    later.forget(P1, t, CPU, drv.holder)
    assert not later.passing and LR.passing(NS(cpu_rows_passing=later.passing), t.tier_of, t.cpu_row, CPU) is None
    c.through()
    assert drv.cpu_first_from is None and later.back(P1) > 0


def test_who_lives_in_a_row_that_goes():
    p, T, R = LR.Passing(), np.full((3, 6), CPU, np.uint8), np.array([[0, 1, 2, 3, 9, -1]] * 3, np.int16)
    T[1, 2] = P1                                             # (his row is somebody's copy, or nobody's)
    p.note(1, [2, 3], True), p.note(2, [9], True), p.note(1, [1], True)
    assert np.argwhere(p.there(T, R, CPU)).tolist() == [[1, 1], [1, 3], [2, 4]]
    p.note(2, [9], False)
    assert np.argwhere(p.there(T, R, CPU)).tolist() == [[1, 1], [1, 3]] and 2 not in p
    p.note(1, [1, 2, 3, 4], False)
    assert not p


def test_more_experts_than_the_area_has_rows_is_said_in_front(shared):
    later, need = _later(shared)
    assert later.fits(P1, need) == "" and "layer 1 has 99 experts" in later.fits(P1, {1: 99}) and later.fits(V1, {1: 1}) != ""
    with pytest.raises(ValueError):
        LR.ranges(shared[2].layout, P1, {0: 99})


# ---- a process and its driver ----------------------------------------------------------------------------------------------------------------------------
def test_a_driver_with_room_for_a_part_gets_whole_layers(shared, caplog):
    share, need = shared[2], AHEAD[P1]
    some = LR.ranges(share.layout, P1, need)
    d = Driver(room=some[0][1] + some[1][1] + 100)
    got = LR.hold(share, P1, need, d.register, d.hooks()["free"])
    assert got["bytes"] == some[0][1] + some[1][1] and got["of"] == sum(n for _a, n in some) and "room for" in got["why"] and "own buffer" in caplog.text
    d.room = 1 << 40
    assert LR.hold(share, P1, need, d.register, d.hooks()["free"])["why"] == "" and len(d.calls) == len(some), "what it has it is not asked for again"
    assert LR.let_go(share, P1, unregister=d.unregister, known=lambda a, n: a in d.have)["bytes"] == sum(n for _a, n in some) and not d.have


def test_the_driver_is_told_of_a_few_whole_rows_at_a_time(shared, monkeypatch):
    share = shared[2]
    step = LR.step_of(share.layout, 0)
    monkeypatch.setattr(LR, "KNOWN", 2 * step + 5)
    some = LR.ranges(share.layout, P1, {0: 5})
    at = share.layout["later"][P1][0][0]
    assert some == [(at, 2 * step), (at + 2 * step, 2 * step), (at + 4 * step, step)] and step % LR.PAGE == 0
    d, asked = Driver(), []
    LR.hold(share, P1, {0: 5}, d.register, d.hooks()["free"])
    assert LR.let_go(share, P1, lambda: asked.append(len(d.have)), unregister=d.unregister, known=lambda a, n: a in d.have)["bytes"] == 5 * step
    assert asked == [3, 2, 1, 0], "whatever a kernel waits for is handed over in front of every one"


def test_a_driver_that_keeps_one_is_no_yes(shared):
    share = shared[2]
    d = Driver(keeps=(2,))
    LR.hold(share, P1, AHEAD[P1], d.register, d.hooks()["free"])
    with pytest.raises(RuntimeError, match="still holds"):
        LR.let_go(share, P1, unregister=d.unregister, known=lambda a, n: a in d.have)
    d.keeps = set()
    LR.let_go(share, P1, unregister=d.unregister, known=lambda a, n: a in d.have)
    assert not d.have


def test_the_ram_is_asked_for_before_anything_is_touched(monkeypatch):
    g = 2**30
    monkeypatch.delenv(LR.ENV_KEEP, raising=False)
    assert LR.too_little(14 * g, 0, lambda: 22 * g)["why"] == ""
    no = LR.too_little(14 * g, 0, lambda: 21 * g)
    assert no["why"] == "it takes 14.0 GiB of RAM, 21.0 are free and 8.0 are to stay free" and (no["ram_needed_mib"], no["available_mib"], no["keep_free_mib"]) == (14 << 10, 21 << 10, 8 << 10)
    assert LR.too_little(14 * g, 9 * g, lambda: 13 * g)["why"] == "", "what the server gives back itself counts"
    monkeypatch.setenv(LR.ENV_KEEP, "0.5")
    assert LR.too_little(14 * g, 0, lambda: 15 * g)["why"] == ""


# ---- orders ----------------------------------------------------------------------------------------------------------------------------------------------
def test_an_order_is_done_once_and_answered(tmp_path):
    p = {1: CO.path_of(str(tmp_path), 77, 1)}
    (tmp_path / "formhp-card-77-1.order").write_text('{"n": 9, "what": "old", "more": {}}')
    host, did = CO.Orders(p), []
    card = CO.Hands(p[1], {"add": lambda a, b: did.append((a, b)) or a + b, "bad": lambda: 1 / 0})
    assert not card.look(), "what an earlier host asked for is nobody's"
    n = host.send(1, "add", a=2, b=3)
    assert host.answer(1, n) is None
    with pytest.raises(RuntimeError, match="not answered"):
        host.send(1, "add", a=1, b=1)
    assert card.look() and not card.look() and did == [(2, 3)] and host.answer(1, n)["got"] == 5
    n = host.send(1, "bad")
    assert card.look() and not host.answer(1, n)["ok"] and "ZeroDivisionError" in host.answer(1, n)["why"]
    n = host.send(1, "never heard of")
    assert card.look() and "does not know" in host.answer(1, n)["why"]
    host.close()
    assert os.listdir(tmp_path) == []


def test_the_next_server_does_nothing_it_was_not_asked_for(shared, tmp_path, monkeypatch):
    """In a container the host has the same process number at every start. The cards stand by before the host sends anything, and what lies there then is the last order of the server before; its plan is this one's."""
    share = shared[2]
    monkeypatch.setenv("FLLIPER_FORMHP_SHM_DIR", str(tmp_path))
    monkeypatch.setattr(CO, "HERE", {})
    monkeypatch.setattr(CO, "_LIVES", {})
    now = CO.server_of(share.layout)
    old = CO.server_of({**share.layout, "born": share.layout["born"] - 10**9})
    assert old.split("-")[0] == now.split("-")[0] == str(os.getpid()) and old != now
    last = json.dumps({"n": 23, "what": LR.HOLD, "more": {"card": P1, "need": {str(l): n for l, n in AHEAD[P1].items()}}})
    (tmp_path / f"formhp-card-{old}-1.order").write_text(last)
    (tmp_path / f"formhp-card-{old}-1.answer").write_text('{"n": 22, "ok": true, "why": "", "got": null}')
    d, was_d = Driver(), Driver()
    me = CO.serve(share, 1, {**LR.hands(share, d.hooks())[0], "card_memory": lambda: "here"}, None)
    was = CO.Hands(str(tmp_path / f"formhp-card-{old}-1"), {**LR.hands(share, was_d.hooks())[0], "card_memory": lambda: "here"})
    try:
        time.sleep(3 * CO.LOOK_S)
        assert d.calls == [] and me.done == 0, "nobody does it"
        assert CO.move_in(str(tmp_path), now) == 2
        host = CO.Orders({1: CO.path_of(str(tmp_path), now, 1)})
        assert host.all((1,), "card_memory", 5.0)[1]["got"] == "here" and d.calls == [], "and the first one of this server's is heard"
        # as it was: the card looks where the server before has left it, does it, and takes the new ones, from 1 on, for done long ago
        (tmp_path / f"formhp-card-{old}-1.order").write_text(last)
        assert was.look() and was_d.calls and was.done == 23
        CO.Orders({1: was.path}).send(1, "card_memory")
        assert not was.look()
    finally:
        me.stop = True


def test_only_what_servers_that_are_gone_have_left_is_cleared_away(tmp_path, monkeypatch):
    monkeypatch.setattr(CO, "_LIVES", {})
    pid, here = os.getpid(), str(tmp_path)
    names = lambda who: [f"formhp-card-{who}-1.order", f"formhp-card-{who}-1.answer"]                              # noqa: E731
    for who in (f"{pid}-a", f"{pid}-b", "4711-c", pid, 4712):
        for name in names(who):
            (tmp_path / name).write_text("{}")
    for name in (f"formhp-card-{pid}-a.lives", f"formhp-card-{pid}-a-1.order.12.34", "formhp-card-out-d81d25d7f82b680e", "formhp-cards.state"):
        (tmp_path / name).write_text("")
    other = open(tmp_path / f"formhp-card-{pid}-b.lives", "w")                                                    # (a server that is there, with this very number: in another container)
    fcntl.flock(other, fcntl.LOCK_EX)
    assert CO.move_in(here, f"{pid}-d") == 4 + 2 + 2
    left = {f"formhp-card-{pid}-d.lives", f"formhp-card-{pid}-b.lives", "formhp-card-out-d81d25d7f82b680e", "formhp-cards.state", *names(f"{pid}-b"), *names(4712)}
    assert set(os.listdir(here)) == left, "a number alone, and not this process's: nobody can say whose that is"
    assert CO.move_in(here, f"{pid}-d") == 0
    other.close()
    assert CO.move_in(here, f"{pid}-d") == 3
    CO._LIVES.pop(f"{pid}-d").close()


def test_no_answer_is_no_yes(tmp_path):
    p = {r: CO.path_of(str(tmp_path), 1, r) for r in (1, 2)}
    host = CO.Orders(p)
    card = CO.Hands(p[1], {"x": lambda: "done"}).start()
    said = host.all((1, 2), "x", 0.3)
    card.stop = True
    assert said[1]["ok"] and said[1]["got"] == "done" and not said[2]["ok"] and "no answer" in said[2]["why"]
    assert "not answered" in host.all((2,), "x", 0.1)[2]["why"], "he may still be at it: nothing new goes to him"


def test_a_cards_thread_learns_new_orders_while_it_runs(tmp_path, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SHM_DIR", str(tmp_path))
    monkeypatch.setattr(CO, "HERE", {})
    share = NS(layout={"later": {1: {}}, "host_pid": 42, "born": 255})
    assert CO.serve(NS(layout={}), 1, {}, None) is None, "a file without areas: no card leaves, no thread"
    me = CO.serve(share, 1, {"a": lambda: 1}, None)
    try:
        host = CO.Orders({1: CO.path_of(str(tmp_path), "42-ff", 1)})
        assert host.all((1,), "a", 5.0)[1]["got"] == 1 and not host.all((1,), "b", 5.0)[1]["ok"]
        CO.add({"b": lambda: 2})
        assert host.all((1,), "b", 5.0)[1]["got"] == 2 and CO.serve(share, 1, {}, None) is me
    finally:
        me.stop = True


def test_what_needs_an_empty_card_is_the_round_loops_a_step_a_round(tmp_path, monkeypatch):
    """The thread beside the rounds may not do it: a kernel launched ahead waits on the card, and the driver for the card."""
    monkeypatch.setattr(CO, "HERE", {})
    p, did = {1: CO.path_of(str(tmp_path), 3, 1)}, []

    def steps(n):
        for i in range(n):
            did.append((i, threading.current_thread().name))
            yield
        return {"done": n}

    host = CO.Orders(p, wake=lambda: did.append("woken"))
    assert not CO.due() and not CO.turn(), "a card without orders"
    me = CO.HERE["hands"] = CO.Hands(p[1], {}, between={"off": steps, "bad": lambda: 1 / 0, "one": lambda: 5}).start()
    try:
        n = host.send(1, "off", n=3)
        for _ in range(400):
            if CO.due():
                break
            time.sleep(0.005)
        assert CO.due() and did == ["woken"] and host.answer(1, n) is None, "it waits for the loop"
        assert [CO.turn() for _ in range(4)] == [True, True, True, False] and not CO.due() and not CO.turn()
        assert did[1:] == [(i, threading.current_thread().name) for i in range(3)] and host.answer(1, n)["got"] == {"done": 3}
        for what, ok in (("bad", False), ("one", True)):
            n = host.send(1, what)
            for _ in range(400):
                if CO.due():
                    break
                time.sleep(0.005)
            assert not CO.turn() and host.answer(1, n)["ok"] == ok
        did.clear()
        assert not host.all((1,), "off", 0.2, n=1)[1]["ok"] and did.count("woken") >= 3, "a loop that sleeps is woken again"
    finally:
        me.stop = True


# ---- several processes -----------------------------------------------------------------------------------------------------------------------------------
def _partner(share_path, layout, orders_path, refuses, pipe):
    """A card's process: it maps the host's file, keeps a driver's list, writes a row when it is told to."""
    mm = PC._map_file(share_path, PC._file_size(layout))
    share = PC.ColdShare(mm, layout, path=share_path, keep=mm)
    d = Driver(keeps=refuses)

    def write(at, n, value):
        assert any(a <= share.base_ptr() + at and share.base_ptr() + at + n <= a + k for a, k in d.have.items()), "a row its driver does not know"
        share.flat[at: at + n].fill_(value)

    do, between = LR.hands(share, d.hooks())
    card = CO.Hands(orders_path, {**do, "write": write, "yields": lambda: d.keeps.clear()}, between=between).start()
    pipe.send("up")
    while not pipe.poll(0.002):                              # (the round loop: a step between two rounds)
        card.turn()
    card.stop = True


@pytest.fixture
def cards(shared, tmp_path):
    share, ctx, live = shared[2], mp.get_context("spawn"), []

    def up(refuses={}):
        paths = {r: CO.path_of(str(tmp_path), os.getpid(), r) for r in (1, 4)}
        host = CO.Orders(paths)
        for r in paths:
            a, b = ctx.Pipe()
            p = ctx.Process(target=_partner, args=(f"/proc/{os.getpid()}/fd/{FD[-1]}", share.layout, paths[r], tuple(refuses.get(r, ())), b), daemon=True)
            p.start()
            assert a.recv() == "up"
            live.append((p, a))
        return host

    yield up
    for p, a in live:
        a.send("down")
        p.join(10)


def _filled(later, share, host, need, value=77):
    """Card 1's process writes the first row of its area, the host reads it."""
    l = 0
    at = int(share.offs[l, later.index[P1][l][0], 0])
    assert host.all((1,), "write", 20.0, at=at, n=GU[0] * GU[1], value=value)[1]["ok"]
    row = later.cpu[l][later.index[P1][l][0]]
    assert int(row.gu.min()) == int(row.gu.max()) == value
    return row


def test_every_process_has_the_area_and_it_goes_when_all_have_let_go(shared, cards):
    share = shared[2]
    later, need = _later(shared)
    host, mine = cards(), Driver()
    got = LR.take(later, P1, need, host, (1, 4), wait_s=30.0, driver=mine.hooks())
    of = LR.nbytes(share.layout, P1, need)
    assert got["host"]["bytes"] == got[1]["bytes"] == got[4]["bytes"] == of
    later.rows(P1, need)
    _filled(later, share, host, need)
    later.close(P1)
    later.forget(P1, shared[0], CPU)
    assert LR.give(later, P1, host, (1, 4), wait_s=30.0, driver=mine.hooks()) == of
    assert not mine.have and all(_there(share, at, n) == 0 for at, n in _all_areas(share))
    row = later.cpu[0][later.index[P1][0][0]]
    LR.take(later, P1, need, host, (1, 4), wait_s=30.0, driver=mine.hooks())
    assert int(row.gu.max()) == 0, "new pages"
    later.rows(P1, need)
    _filled(later, share, host, need, 78)


def test_one_process_that_does_not_let_go_keeps_the_memory_for_all(shared, cards):
    """Without the answers the pages would be gone: that card would write into pages of its own, and the processor would read zeros."""
    share = shared[2]
    later, need = _later(shared)
    host, mine = cards({4: (2,)}), Driver()
    LR.take(later, P1, need, host, (1, 4), wait_s=30.0, driver=mine.hooks())
    later.rows(P1, need)
    row = _filled(later, share, host, need)
    with pytest.raises(RuntimeError, match="forgotten first"):
        LR.give(later, P1, host, (1, 4), wait_s=30.0, driver=mine.hooks())
    later.forget(P1, shared[0], CPU)
    with pytest.raises(RuntimeError, match="card 4 has not let go"):
        LR.give(later, P1, host, (1, 4), wait_s=30.0, driver=mine.hooks())
    assert int(row.gu.min()) == 77 and all(_there(share, at, n) == n for at, n in LR.ranges(share.layout, P1, need)), "nothing went"
    assert host.all((4,), "yields", 20.0)[4]["ok"]
    assert LR.give(later, P1, host, (1, 4), wait_s=30.0, driver=mine.hooks()) > 0, "asked again it goes"


def test_a_card_that_does_not_answer_the_first_question_leaves_nothing_behind(shared, tmp_path):
    share = shared[2]
    later, need = _later(shared)
    host, mine = CO.Orders({1: CO.path_of(str(tmp_path), 5, 1)}), Driver()
    with pytest.raises(RuntimeError, match="no answer.*RAM is not back"):
        LR.take(later, P1, need, host, (1,), wait_s=0.2, driver=mine.hooks())
    assert later.there[P1] and not mine.have, "the pages stay: that card may have them registered by now"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
