# SPDX-License-Identifier: Apache-2.0
"""nemochonk-422b-1225 (FORMHP-PARTNER-LEND): the partner cards' lent rows hold experts in a decode and a prefill's staging in a prompt (formhp_partner_lend on the host, layers/moe/formhp_lent_stage on a card).

The world is the one of test_formhp_ram_rule_1225 -- the real executor, lane board, loaders, refill and flip rules over five stand-in cards, every row with the name of the expert whose bytes lie in it -- with
lent rows behind the buffer rows of three cards. Each card has its OWN map here, which follows the host's records; the slow V100's only when it looks. After every step each expert is looked up where the host has
him AND where every card has him."""

from __future__ import annotations

import os
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch
from test_formhp_ram_rule_1225 import (C, CARDS, E_, H, KS, L_, P1, P2, SEAT, V1, V2, World, _clean, _lookups, name_of)  # noqa: F401

from flliper.srt import formhp_partner_lend as PL
from flliper.srt.layers.moe import formhp_bufswap_exec as BX
from flliper.srt.layers.moe import formhp_bufswap_lanes as LN
from flliper.srt.layers.moe import formhp_lent_stage as LS
from flliper.srt.layers.moe import formhp_peer_cold as PC
from flliper.srt.layers.moe import formhp_promo as PM
from flliper.srt.layers.moe import formhp_swap_cascade as SC
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

N = 4                                                             # lent rows a cell
TAILS = {P1: (0, 1), P2: (2, 0), V2: (1, 2)}
GARBAGE = -7


class Clock:
    """The host's clock while it waits for the cards. It goes on by what the host sleeps between two looks, so that a machine with much to do is not a card that is late. (Not where the cards are threads.)"""

    monotonic = staticmethod(time.monotonic)

    def __init__(self, mp):
        self.now = 0.0
        mp.setattr(PL, "time", self)

    def perf_counter(self):
        return self.now

    def sleep(self, s):
        self.now += s


class Card(LS.LentStage):
    """A card's side: its own map, its lent rows (views of the world's rows), its inbox."""

    def __init__(self, w, t, tails):
        areas = []
        for l, (first, n) in sorted(tails.items()):
            row = torch.from_numpy(w.cards[(l, t)]).view(torch.uint8)
            areas.append(LS.Area(l, first, n, row[first * 4:(first + n) * 4], torch.zeros(n * 4, dtype=torch.uint8), {"w13": torch.from_numpy(w.cards[(l, t)])[first:first + n]}))
        import threading

        super().__init__(t, areas, gu=4, down=4, bufs=2, lock=threading.Lock())
        self.w, self.T, self.S, self.mail, self.late = w, w.tables.tier_of.copy(), w.tables.slot_of.copy(), [], False
        self.data = NS(_shadow={})
        self.row = w.stats[1 + SEAT[t]]
        self.publish = self._say
        self.seed(self.T, self.S)
        self._say()

    def _say(self):
        self.row[PC.ST_CAP] = self.cap if self.vacant() else 1
        self.row[PC.ST_PV_LENT_N] = self.n["rounds"]
        self.row[PC.ST_PV_POOL] = self.mine_mib() + (1.0 if self.vacant() else 0.0)

    def apply(self):
        """Its round boundary: the records it has not taken yet, in their order."""
        for cells in self.mail:
            for l, e, t, s, _r in cells:
                self.T[l][e], self.S[l][e] = t, s
                if t == self.tier:
                    self.data._shadow.pop((l, e), None)
            self.note_cells(cells)
        self.mail.clear()

    def stage_pass(self, experts):
        """A prefill pass on this card: two windows, each stages in the lent rows if they are its own. -> did it."""
        self.apply()                                                # (a record published before the pass is applied before its first window)
        did = 0
        for _ in range(2):
            got = self.raw(min(experts, self.cap), (4,), (4,))
            if got is not None:
                got[0].view(torch.int32).fill_(GARBAGE)
                did += 1
        self.leave()
        return did == 2


class Lent(World):
    def __init__(self, mp, tails=TAILS, **kw):
        super().__init__(mp, KS, E_, np.tile(np.arange(E_, 0, -1, dtype=np.float64), (L_, 1)), **kw)
        by = {}
        for t, ls in tails.items():
            for l in ls:
                first = self.caps[(l, t)]
                self.caps[(l, t)] = first + N
                self.cards[(l, t)] = np.concatenate([self.cards[(l, t)], np.zeros(N, np.int32)])
                by.setdefault(t, {})[l] = (first, N)
        self.stats = np.zeros((5, PC.N_ST))
        self.on_card = {t: Card(self, t, v) for t, v in by.items()}
        self.by = by
        for p, t in zip(self.peers, SEAT):
            c = self.on_card.get(t)
            if c is not None:
                c.tie(p)
                p.booked = lambda cmd, c=c: c.data._shadow.__setitem__((cmd.layer, cmd.expert), cmd.dst_row) if cmd.ring_id != LN.RING_RAM_OUT else None
        self.lend = PL.PartnerLend(self.d, by, stats=lambda t: self.stats[1 + SEAT[t]])
        mp.setitem(PL._ST, "lend", self.lend)
        mp.setattr(PL, "QUIET_S", 0.0)
        mp.setattr(PL, "AGAIN_S", 0.0)
        mp.setattr(PL, "FILL_S", 1.0)
        self.d.__dict__.update(_vacated=None, _vacated_late={})
        self.d.control = NS(late_expert_open=self._open, lazy_seats=frozenset({SEAT[V2]}), n_sent=0, acked_nowait=lambda: True, layout=NS(max_cells=1024))
        self.flips = []

    def _open(self, seat, l, e):
        c = self.on_card.get({v: k for k, v in SEAT.items()}[int(seat)])
        return c is not None and any((int(l), int(e)) in {(m[0], m[1]) for m in cells} for cells in c.mail)

    def boundary(self):
        """A round's end: an open flip goes out and is in the host's tables, the cards take it over (the late one when it looks), their lanes run."""
        d = self.d
        if d.job is not None:
            SC.CascadeSwapDriver._bufswap_inflight_tick(d)
            job, T, S, C_ = d.job, self.tables.tier_of, self.tables.slot_of, self.tables.cpu_row
            cells = np.asarray(job.ring_cells, np.int64).tolist()
            for l, e, t, s, r in cells:
                T[l][e], S[l][e], C_[l][e] = t, s, r
            for own in (False, True):
                for l, e, st, sa, dt, da in job.moves:
                    row = int(da) if own and int(dt) == C else int(sa) if not own and int(st) == C else -1
                    if row >= 0:
                        d.holder.setdefault(int(l), {})[row] = int(e)
            d.control.n_sent += 1
            SC.CascadeSwapDriver._note_vacated(d, job)
            d.job, d.state = None, d.IDLE
            PL.note_moves(job.moves)
            self.flips.append(list(job.moves))
            for c in self.on_card.values():
                c.mail.append(cells)
                if not c.late:
                    c.apply()
        else:
            SC.CascadeSwapDriver._advance(d)
        for p in self.peers:
            p.poll()

    def round(self, R, waits=False, rows=0):
        """One decode round with the scheduler's tick in front of it."""
        PL.tick(waits, lambda: rows, True)
        self.d._replay_tick = True
        self.boundary()
        self.d._replay_tick = False
        for c in self.on_card.values():
            c.late or c.apply()
        PM.feed(self.ex, np.asarray(R, np.float64), self.L, self.E, None)
        self.bx.after_launch()
        for p in self.peers:
            p.poll()
        self.check()

    def prompt(self, rows, passes=1, experts=N - 1):
        """A prompt of so many passes: the hooks' calls, the cards stage. -> the tiers that staged in their lent rows, a pass each."""
        out = []
        for _ in range(passes):
            PL.tick(True, lambda: rows, False)
            PL.before_prefill(rows, self.boundary)
            out.append({t for t, c in self.on_card.items() if c.stage_pass(experts)})
            for p in self.peers:
                p.poll()
            self.check()
        return out

    def check(self):
        super().check()
        flat, cpu = self.flat, self.d.store.cpu
        for t, c in self.on_card.items():                           # the experts of every card's own map
            for l in range(self.L):
                for e in np.flatnonzero(c.T[l] == t):
                    got = self.cards[(l, t)][c.S[l, e]]
                    assert got == name_of(l, e), f"card {t} looks for layer {l} expert {e} in its row {c.S[l, e]}: {got}"
        homes = {}
        for (t, l), b in self.lend.book.items():                     # who lives in a lent row has his RAM row, with his bytes, and nobody else has it
            for e, (r, h) in b.items():
                assert int(self.tables.tier_of[l, e]) == t and int(self.tables.slot_of[l, e]) == r
                assert cpu[l][h].gu.numpy()[:4].view(np.int32)[0] == name_of(l, e), f"the RAM row {h} of layer {l} expert {e} holds another one"
                assert homes.setdefault((l, h), e) == e
        T, R = np.asarray(self.tables.tier_of), np.asarray(self.tables.cpu_row)
        for l in range(self.L):
            assert not {h for (l_, h) in homes if l_ == l} & {int(x) for x in R[l][T[l] == C]}
        assert flat is self.flat

    def lent(self):
        return {(t, l): [int(e) for e in b] for (t, l), b in self.lend.book.items()}


@pytest.fixture
def world(monkeypatch):
    for k in (PL.ENV_FILL, PL.ENV_ROWS, PL.ENV_RING, PL.ENV):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(PL, "WAIT_S", 60.0)                          # (the tests that have a card that is late say how long it is waited for)
    w = Lent(monkeypatch)
    w.clock = Clock(monkeypatch)
    return w


FULL = N * sum(len(v) for v in TAILS.values())


def _decode(w, rng, hot, rounds, **kw):
    for _ in range(rounds):
        w.round(_lookups(rng, hot), **kw)


# ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- the decode
def test_a_decode_fills_the_lent_rows_with_the_most_used_experts_of_the_ram(world):
    w, rng = world, np.random.default_rng(1)
    hot = np.arange(24, 44)
    _decode(w, rng, hot, 60)
    assert w.lend.experts() == FULL and all(len(v) == N for v in w.lent().values())
    assert all(int(c.row[PC.ST_PV_POOL]) == 0 and not c.vacant() for c in w.on_card.values())
    T = np.asarray(w.tables.tier_of)
    # 28 places a layer and the lent rows of it; the topic's 20 experts have a place, what is left goes to the next ones
    assert (T[:, hot] == C).sum() == 0, (T[:, hot] == C).sum(axis=1)
    assert w.lend.n["fills"] <= 3 * len(w.lend.cells) and w.lend.n["strays"] == w.lend.n["overwritten"] == w.lend.n["unasked"] == 0


def test_the_other_cards_rows_are_filled_again_whether_a_card_gets_away_or_not(world):
    """While somebody lives in the rows of a card that is to leave, everybody goes home and nobody comes: for as long as it takes, and no longer than whoever asks waits (``returns``)."""
    w, rng, hot = world, np.random.default_rng(1), np.arange(24, 44)
    _decode(w, rng, hot, 60)
    live = lambda: {t: sum(len(w.lend.book[c]) for c in w.lend.cells if c[0] == t) for t in w.lend.tiers}          # noqa: E731
    full, flip = live(), w.d.bufswap_flip
    w.d.bufswap_flip = lambda moves: False                   # (the exchange has other things to do, for good)
    for _ in range(20):
        assert not w.lend.leaves(P1)
        _decode(w, rng, hot, 1)
    w.lend.returns(P1)                                       # (whoever asked has given up)
    w.d.bufswap_flip = flip
    assert not w.d.__dict__.get("in_line"), "and nobody stands in the driver's line for it"
    _decode(w, rng, hot, 60)
    assert live() == full
    n, least = 0, dict(full)
    while not w.lend.leaves(P1):
        _decode(w, rng, hot, 1)
        n, least = n + 1, {t: min(k, live()[t]) for t, k in least.items()}
        assert n < 10
    assert all(k >= full[t] - 1 for t, k in least.items() if t != P1), f"the others' experts stay where they are: {least} of {full}"
    _decode(w, rng, hot, 60)
    assert not w.d.__dict__.get("in_line")
    assert live() == {t: 0 if t == P1 else k for t, k in full.items()}, "the others' rows are full while it is out"


def test_who_is_to_leave_goes_in_front_of_the_exchanges_next_switch(world, monkeypatch):
    """The exchange has a switch under way whenever the scheduler looks, as behind the loads of a decode: the flip home goes out where the driver ends one and would begin the next."""
    w, rng, hot, real = world, np.random.default_rng(1), np.arange(24, 44), PL.tick
    _decode(w, rng, hot, 60)

    def tick(*a):
        free = w.d.job is None
        if free:
            w.d.job = NS(id=-99, moves=[])
        try:
            return real(*a)
        finally:
            if free:
                w.d.job = None

    monkeypatch.setattr(PL, "tick", tick)
    n = 0
    while not w.lend.leaves(P1):
        _decode(w, rng, hot, 1)
        n += 1
        assert n < 10
    _decode(w, rng, hot, 5)
    assert not w.d.__dict__.get("in_line"), "and stands there no longer than that"


def test_nobody_comes_out_of_a_ram_row_that_goes_again(world):
    """Another card is out of the running server (formhp_later_rows): its rows in RAM go when it comes back, and whoever lives in a lent row goes home onto the one he came from."""
    from flliper.srt.layers.moe import formhp_later_rows as LA

    w, rng, hot = world, np.random.default_rng(1), np.arange(24, 44)
    T, R = np.asarray(w.tables.tier_of), np.asarray(w.tables.cpu_row)
    p = w.d.cpu_rows_passing = LA.Passing()
    for l in range(L_):
        p.note(l, sorted(int(R[l, e]) for e in range(E_) if int(T[l, e]) == C)[::2], True)
    _decode(w, rng, hot, 60)
    back = {(l, r) for (t, l), rows in w.lend.reserved().items() if t == C for r in rows}
    assert w.lend.experts() == FULL and len(back) == FULL and not back & {(l, r) for l, rows in p.items() for r in rows}


def test_nobody_else_takes_a_lent_row_nor_the_ram_row_behind_it(world):
    """A free lent row is no spare of the card's, the exchange counts the card as full as it was, and it moves nobody out of one."""
    w, rng = world, np.random.default_rng(2)
    bx, d = w.bx, w.d
    for (t, l), rows in w.lend.rows.items():
        assert not set(d._spares(l, t)) & set(rows) and len(d._spares(l, t)) == 1
    T, S = np.asarray(w.tables.tier_of), np.asarray(w.tables.slot_of)
    assert (bx._ram_free(T, S, bx.reserved(), [P1, P2, V1, V2]) == 1).all()
    _decode(w, rng, np.arange(24, 44), 60)
    assert (bx._ram_free(np.asarray(w.tables.tier_of), S, bx.reserved(), [P1, P2, V1, V2]) <= 1).all()
    mv = np.ones((L_, E_), bool)
    PL.fix(mv)
    assert (~mv).sum() == FULL and all(not mv[l, e] for (_t, l), es in w.lent().items() for e in es)
    before = w.lent()
    _decode(w, rng, np.arange(4, 24), 60)                           # a new topic: the exchange works on, the lent experts stay (they go with the next long prompt)
    assert w.lent() == before
    for l in range(L_):
        behind = {h for (t, l_), b in w.lend.book.items() if l_ == l for _r, h in b.values()}
        assert not behind & set(d._spares(l, C)) or behind <= bx.reserved()[(C, l)]


# ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- a prompt
def test_a_long_prompt_takes_the_rows_once_and_the_decode_behind_it_fills_them_once(world):
    w, rng = world, np.random.default_rng(3)
    _decode(w, rng, np.arange(24, 44), 40)
    n0, f0 = len(w.flips), w.lend.n["fills"]
    got = w.prompt(4096, passes=4)
    assert got == [{P1, P2, V2}] * 4                                # every pass, from the first one
    assert w.lend.experts() == 0 and w.lend.n["flips"] == 1 and w.lend.n["fills"] == f0      # one flip for the whole prompt, nothing in between
    home = [m for f in w.flips[n0:] for m in f if m[3] in w.lend.rows.get((m[2], m[0]), ())]
    assert len(home) == FULL and all(m[4] == C for m in home)
    assert all((w.cards[(l, t)][list(w.lend.rows[(t, l)])] == GARBAGE).sum() == N - 1 for t, l in w.lend.cells)      # (the rows do hold the staging's bytes)
    _decode(w, rng, np.arange(24, 44), 20)
    assert w.lend.experts() == FULL and w.lend.n["filled"] == 2 * FULL and w.lend.n["backs"] == 1


def test_a_short_prompt_leaves_them_and_runs_with_the_small_ring(world, monkeypatch):
    w, rng = world, np.random.default_rng(4)
    _decode(w, rng, np.arange(24, 44), 40)
    before = w.lent()
    assert w.prompt(200) == [set()] and w.lent() == before
    assert all(c.why.endswith("experts live there") and c.row[PC.ST_CAP] == 1 for c in w.on_card.values())
    monkeypatch.setenv(PL.ENV_ROWS, "100")                          # the switch file, while the server runs
    assert w.prompt(200) == [{P1, P2, V2}]


def test_the_rows_stay_empty_with_the_fill_switched_off_and_the_prefill_keeps_them(world, monkeypatch):
    w, rng = world, np.random.default_rng(5)
    _decode(w, rng, np.arange(24, 44), 40)
    monkeypatch.setenv(PL.ENV_FILL, "0")
    _decode(w, rng, np.arange(24, 44), 10)
    assert w.lend.experts() == 0 and w.prompt(4096) == [{P1, P2, V2}] and w.lend.n["backs"] == 0       # nobody lived there: no wait
    monkeypatch.setenv(PL.ENV_FILL, "1")
    _decode(w, rng, np.arange(24, 44), 20)
    assert w.lend.experts() == FULL


def test_behind_an_answer_without_one_of_its_experts_they_go_home_and_stay_empty(world, caplog):
    """v100-1225: the word of formhp_answer_guard. A prompt goes on staging in the rows."""
    w, rng = world, np.random.default_rng(5)
    _decode(w, rng, np.arange(24, 44), 40)
    assert w.lend.experts() == FULL
    with caplog.at_level("ERROR"):
        w.lend.stop("FORMHP-WRONG-READ #1")
    _decode(w, rng, np.arange(24, 44), 20)
    assert w.lend.experts() == 0 and w.prompt(4096) == [{P1, P2, V2}] and f"OFF until the next start (FORMHP-WRONG-READ #1): {FULL} experts go home" in caplog.text
    _decode(w, rng, np.arange(24, 44), 20)
    assert w.lend.experts() == 0


# ------------------------------------------------------------------------------------------------------------------------------------------------------------------- whose are the rows: the card's own map
def _late(w, on=True):
    w.on_card[V2].late = on


def test_a_card_that_answers_late_stages_only_when_it_has_the_flip(world, monkeypatch):
    """The x4 V100 takes a record when it looks. Until then its rounds look the experts up in the rows; the host's map says they are free. MUTANT (below): staged by the host's word, its own map reads garbage."""
    w, rng = world, np.random.default_rng(6)
    _decode(w, rng, np.arange(24, 44), 40)
    from flliper.srt import formhp_peerwake as PW

    monkeypatch.setattr(PL, "WAIT_S", 0.05)
    monkeypatch.setattr(PL, "REWAKE_S", 0.02)
    rung = []
    monkeypatch.setattr(PW, "ring_ctrl", lambda: rung.append(w.d.job) or 0)
    _late(w)
    c, seen = w.on_card[V2], []
    t0 = w.clock.now
    PL.tick(True, lambda: 4096, False)
    PL.before_prefill(4096, w.boundary)
    assert 0.05 <= w.clock.now - t0 < 0.052 and w.lend.n["late"] == 1 and c.mail     # the time is over, the pass goes: no error, no longer wait
    assert rung == [None, None]                                      # it was rung for after 20 ms and after 40, though no record is open any more
    assert (np.asarray(w.tables.tier_of) == V2).sum() < (c.T == V2).sum()            # the host has them at home, the card not
    for t, k in w.on_card.items():
        if t != V2:
            seen.append(k.stage_pass(N - 1))
    assert seen == [True, True] and c.row[PC.ST_PV_POOL] == 0 and c.row[PC.ST_CAP] == 1      # what the host may give it is the small ring
    assert c.raw(1, (4,), (4,)) is None and c.why.endswith("experts live there")
    w.check()                                                        # its own map still finds everybody
    c.leave()
    c.apply()                                                        # now it looks
    assert c.row[PC.ST_PV_POOL] > 0 and c.row[PC.ST_CAP] == c.cap
    assert w.prompt(4096) == [{P1, P2, V2}]                          # the prompt's next pass has its rows


def test_without_the_cards_own_look_the_late_card_computes_with_garbage(world, monkeypatch):
    """The lock is what keeps it: the same run with a card that believes the host."""
    w, rng = world, np.random.default_rng(6)
    _decode(w, rng, np.arange(24, 44), 40)
    monkeypatch.setattr(PL, "WAIT_S", 1.0)                           # (the host has them at home by then, also on a machine with much to do)
    _late(w)
    PL.before_prefill(4096, w.boundary)
    c = w.on_card[V2]
    monkeypatch.setattr(c, "_why_not", lambda: "")
    c.raw(N - 1, (4,), (4,))[0].view(torch.int32).fill_(GARBAGE)
    with pytest.raises(AssertionError, match="looks for layer"):
        w.check()


def test_a_late_card_gets_no_expert_before_it_has_given_the_rows_up(world, monkeypatch):
    """Filled again only when the card itself says the rows are its own: a load that overtook the flip would be refused, and one refusal sends all loads of that card over the record ring for good."""
    w, rng = world, np.random.default_rng(7)
    _decode(w, rng, np.arange(24, 44), 40)
    monkeypatch.setattr(PL, "WAIT_S", 0.05)
    _late(w)
    PL.before_prefill(4096, w.boundary)
    w.taken.clear()
    _decode(w, rng, np.arange(24, 44), 15)
    rows = {(t, l, r) for (t, l), rs in w.lend.rows.items() for r in rs}
    assert not [x for x in w.taken if x[0] == V2 and x in rows] and [x for x in w.taken if x[0] == P1 and x in rows]
    _late(w, False)
    _decode(w, rng, np.arange(24, 44), 15)
    assert w.lend.experts() == FULL


def test_a_card_that_is_always_late_is_not_waited_for_for_ever(world, monkeypatch):
    w, rng = world, np.random.default_rng(8)
    monkeypatch.setattr(PL, "WAIT_S", 0.05)
    took = []
    for _ in range(PL.LATE_MAX + 2):
        _late(w, False)
        _decode(w, rng, np.arange(24, 44), 25)
        assert w.lend.experts() == FULL
        _late(w)
        t0 = w.clock.now
        PL.before_prefill(4096, w.boundary)
        took.append(w.clock.now - t0)
    assert min(took[: PL.LATE_MAX]) >= 0.05 and max(took[PL.LATE_MAX:]) < 0.05


def test_an_exchange_that_does_not_come_through_costs_the_wait_and_the_pass_runs(world, monkeypatch):
    """The driver keeps another job: no flip in time. Every card finds its experts and stages in its small ring; the rows go home later."""
    w, rng = world, np.random.default_rng(9)
    _decode(w, rng, np.arange(24, 44), 40)
    monkeypatch.setattr(PL, "WAIT_S", 0.05)
    other = NS(id=999, moves=(), ring_cells=[])
    w.d.job, w.d.state = other, w.d.COMMITTING
    assert PL.before_prefill(4096, lambda: None) == "late" and w.lend.experts() == FULL
    assert [c.stage_pass(2) for c in w.on_card.values()] == [False] * 3
    w.check()
    w.d.job, w.d.state = None, w.d.IDLE
    assert w.prompt(4096) == [{P1, P2, V2}]


class _Always:
    """An exchange with something landed at every boundary: the driver is free only between two of its switches."""

    def __init__(self, d):
        self.d, self.n, self.real = d, 0, d._bufswap

    def __getattr__(self, name):
        return getattr(self.real, name)

    def tick(self):
        if self.d.job is None:
            self.n += 1
            self.d.job, self.d.state = NS(id=1000 + self.n, moves=(), ring_cells=[], bufswap=True, flip_dst={}, flip_cpu=[]), self.d.COMMITTING


@pytest.mark.parametrize("first", ["the scheduler's tick", "the pass"])
def test_the_flip_a_prompt_waits_for_goes_out_before_the_exchanges_next_one(world, monkeypatch, first):
    """One wake of the driver ends a job and begins the next one: whoever looks from outside finds it busy every time. The rows were not home in time, and the cards staged in their small rings."""
    w, rng = world, np.random.default_rng(9)
    _decode(w, rng, np.arange(24, 44), 40)
    assert w.lend.experts() == FULL
    busy = _Always(w.d)
    monkeypatch.setitem(w.d.__dict__, "_bufswap", busy)
    monkeypatch.setattr(PL, "WAIT_S", 0.15)
    busy.tick()

    def wake():
        w.boundary()
        if w.d.job is None:
            w.boundary()

    if first == "the scheduler's tick":
        assert PL.tick(True, lambda: 4096, False) == "busy" and w.d.in_line
    n = busy.n
    assert PL.before_prefill(4096, wake) == "back" and w.lend.experts() == 0
    assert busy.n - n <= 2 and not w.d.in_line and w.d.skips["in_line"] == 1        # the exchange has the driver again right behind it, and nobody is left in the line
    assert {t for t, c in w.on_card.items() if c.stage_pass(N - 1)} == {P1, P2, V2}
    w.check()


class _Queue(_Always):
    """An exchange with so many switches left to do."""

    def __init__(self, d, ids):
        super().__init__(d)
        self.ids, self.done, self.wakes = list(ids), [], 0

    def tick(self):
        if self.d.job is None and self.ids:
            self.d.job, self.d.state = NS(id=self.ids.pop(0), moves=(), ring_cells=[], bufswap=True, flip_dst={}, flip_cpu=[]), self.d.COMMITTING

    def wake(self, w):
        """The driver's: the job under way ends, the next one begins."""
        self.wakes += 1
        if self.d.job is not None:
            now = self.d.job
            w.boundary()
            assert self.d.job is None
            self.done.append((now.id, self.wakes))
        w.boundary()


@pytest.mark.parametrize("asked", [0, 1, 3])
def test_the_exchange_loses_no_switch_and_its_last_one_is_one_job_later(world, monkeypatch, asked):
    """The prompt's flip goes between two switches that are through: the one under way when the prompt comes ends as it would have, none is ended for it, none is left out, and they keep their order."""
    w, rng = world, np.random.default_rng(9)
    _decode(w, rng, np.arange(24, 44), 40)
    while w.d.job is not None:                      # (on a loaded box the exchange's last switch may still be under way)
        w.boundary()
    ids = range(1000, 1006)

    def run(prompt):
        q = _Queue(w.d, ids)
        monkeypatch.setitem(w.d.__dict__, "_bufswap", q)
        q.tick()
        while q.wakes < 12:
            if prompt and q.wakes == asked:
                assert PL.tick(True, lambda: 4096, False) == "busy"
            q.wake(w)
        monkeypatch.setitem(w.d.__dict__, "_bufswap", q.real)
        return q.done

    alone = run(False)
    assert alone == [(i, 1 + k) for k, i in enumerate(ids)] and w.lend.experts() == FULL
    beside = run(True)
    theirs = [(i, at) for i, at in beside if i in ids]
    assert [i for i, _at in theirs] == list(ids) and len(beside) == len(ids) + 1 and w.lend.experts() == 0
    assert [at - was for (_i, at), (_j, was) in zip(theirs, alone)] == [0] * (asked + 1) + [1] * (5 - asked)
    w.check()


def test_nobody_stands_in_line_once_the_prompt_is_gone(world, monkeypatch):
    w, rng = world, np.random.default_rng(9)
    _decode(w, rng, np.arange(24, 44), 40)
    w.d.job, w.d.state = NS(id=999, moves=(), ring_cells=[]), w.d.COMMITTING
    assert PL.tick(True, lambda: 4096, True) == "busy" and len(w.d.in_line) == 1
    assert PL.tick(True, lambda: 4096, True) == "busy" and len(w.d.in_line) == 1    # (once, however often it is asked)
    PL.tick(False, lambda: 0, True)
    assert w.d.in_line == [] and w.lend.experts() == FULL


def test_somebody_in_line_that_fails_is_asked_no_more(world, caplog):
    d, asked = world.d, []

    def fails():
        asked.append(1)
        raise ValueError("no")

    d.in_line = [fails, lambda: asked.append(2) or True, lambda: asked.append(3) or True]
    assert SC.CascadeSwapDriver._first_in_line(d) and asked == [1, 2] and len(d.in_line) == 2 and "a switch in line failed: ValueError: no" in caplog.text


def test_a_card_whose_side_does_not_stand_is_left_as_it_is(world):
    """It never says that the rows are its own (its attach failed: it stages in the free memory): nobody is sent there, no prompt waits for it."""
    w, rng = world, np.random.default_rng(13)
    w.on_card[P2].publish = None
    w.stats[1 + SEAT[P2], PC.ST_PV_POOL] = 0.0
    _decode(w, rng, np.arange(24, 44), 40)
    assert {t for (t, _l), es in w.lent().items() if es} == {P1, V2} and all(len(es) in (0, N) for es in w.lent().values())
    t0 = w.clock.now
    assert w.prompt(4096) == [{P1, P2, V2}] and w.clock.now - t0 < 0.1 and w.lend.n["late"] == 0


def test_a_wide_pass_is_planned_with_the_rows_as_the_cards_own(world, monkeypatch):
    """The width is decided before the flip is through, the pass runs behind it. MUTANT (the board as it is): the small ring and 120 MiB carry some 800 of the 6 144 rows."""
    from flliper.srt import formhp_peer_vram as PV

    w, rng = world, np.random.default_rng(14)
    monkeypatch.setitem(PV._H, "share", NS(stats=w.stats))
    monkeypatch.setitem(PV._H, "ratio", {c: 1.0 for c in range(5)})
    monkeypatch.setattr(PV, "nvml_free_mib", lambda card: None)
    monkeypatch.setattr(PV, "plan_line_mib", lambda: 1024)
    for c in w.on_card.values():                                     # the figures of a 3080 on the device (nacht60), 520 MiB free beside a full arena
        c.row[[PC.ST_PV_FREE, PC.ST_PV_A, PC.ST_PV_AMAX, PC.ST_PV_B, PC.ST_PV_SUB, PC.ST_PV_SBLOB]] = 520.0, 9.0, 35.0, 0.0265, 2048, 15.86
        c.mib, c.built = 617.0, 38

        def say(c=c):
            c.row[PC.ST_CAP], c.row[PC.ST_PV_POOL] = (38, 617.0) if c.vacant() else (4, 0.0)

        c.publish = say
        say()
    w.stats[1 + SEAT[V1], PC.ST_PV_FREE] = 0.0                        # (this one has published nothing)
    assert PV.cap_rows(6144, 64)[0] == 6144
    _decode(w, rng, np.arange(24, 44), 40)
    assert w.lend.experts() == FULL and PV.cap_rows(6144, 64)[0] == 6144
    assert PV.cap_rows(400, 64)[0] == 400                            # a short pass leaves them: planned on the small ring, which carries it
    monkeypatch.setenv("FLLIPER_FORMHP_PEER_SHORT_HALF", "0")        # (the line alone; what a card below it runs all the same: test_v100_short_rows_1226)
    assert PV.cap_rows(6144, 64)[0] == 6144
    with monkeypatch.context() as m:
        m.setattr(PL, "of_pass", lambda card, rows: None)
        assert PV.cap_rows(6144, 64)[0] < 1000
    w.lend.missed[P1] = PL.LATE_MAX                                  # a card that never makes it in time is planned as it stands: one expert a window (31 MiB above the line), and the whole pass beside it
    assert PL.of_pass(1 + SEAT[P1], 6144) == (1.0, 0.0) and PV.cap_rows(6144, 64)[0] == 6144


def test_the_schedulers_own_ends_reach_it(world, monkeypatch):
    """Tick (a prompt waits: the flip goes out), the last safe point before the pass (it is waited for), the ticks of the decode behind it (filled)."""
    from flliper.srt import formhp_scheduler_hooks as SH
    from flliper.srt.model_executor.forward_batch_info import ForwardMode

    w, rng = world, np.random.default_rng(15)
    _decode(w, rng, np.arange(24, 44), 40)
    for _ in range(20):                                              # the exchange opens an order of its own in every second round and closes it in the next: one round more or less, and this test found it open
        if w.d.job is None:
            break
        _decode(w, rng, np.arange(24, 44), 1)
    monkeypatch.setattr(SH, "_lend_pass_ask", lambda sched: (None, 4096))
    w.d.idle_tick = lambda **kw: w.boundary()
    sched = NS(waiting_queue=[NS()], chunked_req=None, last_batch=NS(forward_mode=ForwardMode.DECODE), max_running_requests=2, running_batch=NS(reqs=[NS(), NS()]))
    for _ in range(3):
        SH.chain_tick_without_executor(sched)
    assert w.d.job is None and w.lend.experts() == FULL              # both seats are decoding: the prompt is not read before one of them has ended
    sched.running_batch.reqs.pop()
    SH.chain_tick_without_executor(sched)
    assert w.d.job is not None and w.lend.job is not None and w.lend.experts() == FULL
    SH.handback_pre_run(sched, NS(forward_mode=ForwardMode.DECODE, extend_num_tokens=0))
    assert w.lend.experts() == FULL                                  # another seat's round: nothing is waited for
    SH.handback_pre_run(sched, NS(forward_mode=ForwardMode.EXTEND, extend_num_tokens=4096, reqs=()))
    assert w.lend.experts() == 0 and w.lend.n["backs"] == 1 and all(c.stage_pass(2) for c in w.on_card.values())
    sched.waiting_queue, sched.chunked_req = [], NS()
    for _ in range(3):
        SH.chain_tick_without_executor(sched)
        assert not w.lend.flying()                                   # the chain goes on
    sched.chunked_req = None
    SH.chain_tick_without_executor(sched)
    SH.chain_tick_without_executor(sched)
    assert w.lend.flying()


def test_every_committed_job_goes_through_the_book(world, monkeypatch):
    """The real end of a commit (flip or copies, whoever planned it): the book has the move before anything else can ask."""
    class Stop(Exception):
        pass

    def stop(self, job):
        raise Stop

    w = world
    t, l = w.lend.cells[0]
    r = w.lend.rows[(t, l)].start
    w.lend.look()
    monkeypatch.setattr(SC.CascadeSwapDriver, "_shadow_stale_homes", stop)
    with pytest.raises(Stop):
        SC.CascadeSwapDriver._commit_finish(w.d, NS(id=1, moves=[(l, 40, C, 9, t, r)], flip=True, ring=False))
    assert w.lend.book[(t, l)] == {40: (r, 9)}


def test_the_minutes_line_has_every_figure(world, caplog):
    w, rng = world, np.random.default_rng(16)
    _decode(w, rng, np.arange(24, 44), 40)
    w.prompt(4096)
    w.lend.said_t = -1e9
    with caplog.at_level("INFO"):
        PL.tick(False, int, False)
        assert "STAND" not in caplog.text                             # a decode's line
        PL.tick(False, int, True)
        PL.tick(False, int, True)
    line = [r.getMessage() for r in caplog.records if " STAND " in r.getMessage()]
    assert len(line) == 1 and f"tier {P1}: 0 of {2 * N} rows hold experts" in line[0] and "1 prefill rounds staged there" in line[0]
    assert "1 time(s) home before a prompt of more than 400 rows" in line[0] and f"with {FULL} experts" in line[0]


# --------------------------------------------------------------------------------------------------------------------------------------------------------------------------- loads and staging, one at a time
def _order(w, t, l, r, e, rid=LN.RING_RAM_IN):
    """The host orders the card to load expert ``e`` out of his RAM row into row ``r``."""
    off = int(PC.SHARE["share"].offs[l, int(w.tables.cpu_row[l, e]), 0]) if rid != LN.RING_MARLIN else (l * E_ + e) * 16
    return w.board.post(SEAT[t], [(l, e, r, rid, off, 16, 0)])[0]


@pytest.mark.parametrize("rid", [LN.RING_RAM_IN, LN.RING_P2P_IN, LN.RING_MARLIN])
def test_no_staging_beside_a_load_and_no_load_beside_a_staging(world, rid):
    """Whoever carries the bytes. Ordered, under way, landed and not switched: the round stages elsewhere. While it stages, the load waits, and lands behind it."""
    w = world
    c, p = w.on_card[P1], w.peers[SEAT[P1]]
    p.rings[LN.RING_P2P_IN] = w.flat
    l = TAILS[P1][0]
    r, e = c.rows[l].start + 1, 40
    hold = [False]
    land = p.land
    p.land = lambda *a: (land(*a), NS(query=lambda: hold[0]))[1]
    q = _order(w, P1, l, r, e, rid)
    assert not c.enter() and "ordered" in c.why
    c.leave()
    p.poll()
    assert not c.enter() and "under way" in c.why
    c.leave()
    hold[0] = True
    p.poll()
    assert w.board.status(SEAT[P1], q)[0] == LN.DONE and not c.enter() and "waits there for his switch" in c.why
    c.leave()
    c.data._shadow.clear()                                           # switched, and gone home again
    assert c.enter() and c.staging
    q = _order(w, P1, l, r, e, rid)
    other = _order(w, P1, l, 0, 41, rid)                             # (the lane keeps its order: what stands behind it waits as well)
    p.poll()
    assert w.board.status(SEAT[P1], q)[0] == LN.PENDING and c.n["held"] == 1 and c.n["guard"] == 3
    c.raw(N - 1, (4,), (4,))[0].view(torch.int32).fill_(GARBAGE)
    gone = [False]
    c.leave()
    c.left = NS(query=lambda: gone[0])                               # the pass's last launch is still on the card
    p.poll()
    assert w.board.status(SEAT[P1], q)[0] == LN.PENDING
    gone[0] = True
    p.poll()
    p.poll()
    assert w.board.status(SEAT[P1], q)[0] == w.board.status(SEAT[P1], other)[0] == LN.DONE
    assert w.cards[(l, P1)][r] == name_of(l, e)


def test_a_copy_that_a_prefill_staged_over_is_never_switched_to(world, monkeypatch, caplog):
    """The other side's test (test_formhp_lend_lost_1225) with a staging in between: the copy is done, the row is free by every table, its bytes are another window's. The card's lock is off here (it would have
    refused); the host's own look has to be enough. MUTANT (no _drop_staged): switched, and nobody says a word."""
    w, rng = world, np.random.default_rng(10)
    monkeypatch.setattr(LS.LentStage, "_why_not", lambda self: "")
    bx = w.bx
    PL.tick(False, int, True)                                        # the fill has gone out
    mine = [f for f in w.lend.flying() if f.moves[0][4] == P1]
    assert mine
    for p in w.peers:
        p.poll(), p.poll()
    c = w.on_card[P1]
    assert c.stage_pass(N - 1)
    f = mine[0]
    assert bx._all_free(f.moves) is True and bx._state(f) == "ready"
    n = len(f.moves)
    with caplog.at_level("ERROR"):
        assert bx.switch([f]) == 0
    assert "staged a prefill in their rows" in caplog.text and f not in bx.flights and BX.STATS["partner_lost_groups"] == 1 and w.d.job is None
    rest = [g for g in w.lend.flying() if g.moves[0][4] == P2]
    assert rest and bx.switch(rest) == sum(len(g.moves) for g in rest)              # the card that did not stage: switched
    c.data._shadow.clear()
    BX.STATS["failed_groups"] = 0
    _decode(w, rng, np.arange(24, 44), 30)
    assert w.lend.experts() == FULL and n == N                       # loaded again


def test_a_load_ordered_while_the_card_decides_to_stage_is_good_when_it_has_landed(world, monkeypatch, caplog):
    """The card has looked at its lane and found nothing; before it says that it stages, the host orders. The load waits for the pass and lands behind it. RED before: the host had read the card's count with the
    order, one too few, and threw the whole group away as staged over."""
    w, c, look = world, world.on_card[P1], LS.LentStage._why_not

    def then_the_host(self):
        why = look(self)
        if self is c and not w.lend.flying():
            assert not why and not c.staging
            PL.tick(False, int, True)
            assert [f for f in w.lend.flying() if f.moves[0][4] == P1]
        return why

    monkeypatch.setattr(LS.LentStage, "_why_not", then_the_host)
    assert c.enter() and c.row[PC.ST_PV_LENT_N] == 1
    mine = [f for f in w.lend.flying() if f.moves[0][4] == P1]
    w.peers[SEAT[P1]].poll()
    assert c.n["held"] and [w.bx._state(f) for f in mine] == ["wait"] * len(mine)
    c.raw(N - 1, (4,), (4,))[0].view(torch.int32).fill_(GARBAGE)
    c.leave()
    for p in w.peers:
        p.poll(), p.poll()
    assert [w.bx._state(f) for f in mine] == ["ready"] * len(mine)
    with caplog.at_level("ERROR"):
        assert w.bx.switch([mine[0]]) == len(mine[0].moves) == N
    assert not [r for r in caplog.records if r.levelname == "ERROR"] and not BX.STATS.get("partner_lost_groups")
    w.boundary()
    w.check()
    assert w.lend.experts() == N


def test_a_prompt_in_the_middle_of_a_fill_waits_for_the_loads_and_sends_them_home(world, caplog):
    """Landed copies are switched first and go home with the others -- the card would not stage over them, and none stays behind unswitched."""
    w, rng = world, np.random.default_rng(11)
    w.round(_lookups(rng, np.arange(24, 44)))
    assert w.lend.flying() and w.lend.experts() < FULL
    on_the_way = sum(len(f.moves) for f in w.lend.flying())
    with caplog.at_level("INFO"):
        assert w.prompt(4096, passes=2) == [{P1, P2, V2}] * 2
    back = [r.getMessage() for r in caplog.records if " BACK " in r.getMessage()]
    assert len(back) == 1 and f"BACK {FULL} experts are home" in back[0] and f"{on_the_way} of them were still on their way there when it came" in back[0] and w.lend.n["backs_in_a_fill"] == 1
    assert w.lend.experts() == 0 and not w.lend.flying() and not any(c.data._shadow for c in w.on_card.values())


def test_a_job_that_brings_somebody_there_is_waited_for(world):
    w = world
    t, l = w.lend.cells[0]
    r = w.lend.rows[(t, l)].start
    w.d.job = NS(id=5, moves=[(l, 40, C, int(w.tables.cpu_row[l, 40]), t, r)], ring_cells=[])
    assert w.lend.back_step() == "wait"
    w.d.job.moves = [(l, 40, C, 3, t, 0)]
    assert w.lend.back_step() == "done"


def test_a_long_run_of_topics_prompts_and_a_late_card(world, monkeypatch):
    """600 rounds, 40 prompts of every length, the slow card late half of the time; every row is looked up after every step."""
    w, rng = world, np.random.default_rng(12)
    monkeypatch.setattr(PL, "WAIT_S", 0.01)
    staged = 0
    for i in range(40):
        lo = int(rng.integers(0, E_ - 20))
        _decode(w, rng, np.arange(lo, lo + 20), int(rng.integers(1, 30)))
        _late(w, bool(rng.integers(0, 2)))
        for got in w.prompt(int(rng.choice([1, 150, 399, 500, 4096])), passes=int(rng.integers(1, 4))):
            staged += len(got)
        if rng.integers(0, 2):
            w.on_card[V2].apply()
    _late(w, False)
    _decode(w, rng, np.arange(24, 44), 30)
    n = w.lend.n
    assert w.lend.experts() == FULL and staged > 60 and not (n["strays"] or n["overwritten"] or n["unasked"] or BX.STATS.get("partner_lost_groups"))


# --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- the book
def test_somebody_who_came_from_elsewhere_or_lost_his_ram_row_is_named_and_never_flipped(world, caplog):
    w = world
    t, l = w.lend.cells[0]
    r = w.lend.rows[(t, l)].start
    w.lend.open.update(w.lend.tiers)
    with caplog.at_level("ERROR"):
        w.lend.note_moves([(l, 1, H, 1, t, r)])
        assert "not from the RAM" in caplog.text and w.lend.stray == {(t, l): {1: r}} and w.lend.back_step() == "done"
        w.lend.note_moves([(l, 40, C, 7, t, r + 1)])
        assert w.lend.book[(t, l)] == {40: (r + 1, 7)} and 7 in w.lend.reserved()[(C, l)]
        w.lend.note_moves([(l, 41, P2, 2, C, 7)])
        assert "took the RAM row 7 of expert 40" in caplog.text and w.lend.stray[(t, l)] == {1: r, 40: r + 1} and not w.lend.book[(t, l)]
        w.lend.open.clear()
        w.lend.note_moves([(l, 42, C, 8, t, r + 2)])
        assert "whose rows were its own to stage in" in caplog.text
    mv = np.ones((L_, E_), bool)
    w.lend.fix(mv)
    assert not mv[l, [1, 40, 42]].any() and mv.sum() == mv.size - 3
    assert set(w.lend.reserved()[(t, l)]) == {r + 3}
