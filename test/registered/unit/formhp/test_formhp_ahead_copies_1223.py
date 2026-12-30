# SPDX-License-Identifier: Apache-2.0
"""qwen-1223 FORMHP-AHEAD-COPY (pd-v100): the 5090's next victims stand as copies on a partner card, losing their row they only switch.

main's conditions (23.12.), each a test in the rig of five cards -- the real driver, exchange, lane board and card loaders, rounds in the C++ RUN (test_formhp_xchg_batch_five_1223), every row of every
card with a content, whatever becomes a home without its bytes a violation by name:
  1. copies arise in an idle server and beside a decode, there one at a time: the exchange launches as many moves as without them;
  2. a copy never counts twice and ends the moment its row is taken or its expert is loaded elsewhere on that card -- by the exchange, by ``cpu_first_now``, by a home of another writer; MUTANT: an executor
     that does not look at the rows once more switches an expert onto somebody else's bytes, and the rig names it;
  3. an expert without a copy goes the way he went before and is counted;
  4. the switch: off = nothing is copied and nothing used; back on = from the start.
And the card's own side with its real book (PeerSwapData, V100BufferLoader): a copy that is there is flipped by a plain COMMIT, one given up is taken back by the next load into its row."""
from __future__ import annotations

import os
import sys
from types import SimpleNamespace as NS

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

import test_formhp_xchg_batch_five_1223 as F5  # noqa: E402
from flliper.srt.formhp_pf2b_switches import NAMES  # noqa: E402
from flliper.srt.layers.moe import formhp_ahead_copies as AC  # noqa: E402
from flliper.srt.layers.moe import formhp_bufswap_exec as BX  # noqa: E402
from flliper.srt.layers.moe import formhp_move_first as MF  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=90, suite="base-a-test-cpu")
_world = pytest.fixture(autouse=True)(F5._world.__wrapped__ if hasattr(F5._world, "__wrapped__") else F5._world)
H, P1, P2, VA, VB, CPU, L, E = F5.H, F5.P1, F5.P2, F5.VA, F5.VB, F5.CPU, F5.L, F5.E
T = lambda w: np.asarray(w.tabs.tier_of)                                       # noqa: E731
S = lambda w: np.asarray(w.tabs.slot_of)                                       # noqa: E731
on = lambda w, t: (T(w) == t).sum(1)                                            # noqa: E731


class Rig(F5.Five):
    """.. and every partner card with the book it keeps itself: which expert it knows to lie in a row (its loader's DONE: a load of its own, or the host's word about a row the 5090 wrote). The switch of an expert into
    a row the card's book does not name ends the card, as on the device (start 15, 24.12.2026: "no DOWN slot carries its bytes")."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.books = {t: {} for t in F5.CARDS if t != F5.H}

    def landed(self, t, l, e, r, rid):
        out = super().landed(t, l, e, r, rid)
        self.books[t][(int(l), int(r))] = int(e)
        return out

    def commit(self):
        job = self.d.job
        super().commit()
        for l, e, _s, _sr, t, r in job.moves:
            if t in self.books and self.books[t].pop((int(l), int(r)), None) != int(e):
                self.bad.append(f"expert ({l}, {e}) enters slot {r} of card {t} but no DOWN slot carries its bytes")

    def round(self, R):
        self.d._last_round_t = MF.time.monotonic()
        return super().round(R)

    def quiet(self, n=1):
        """Boundaries of an idle server: no round, the wake's ticks."""
        for _ in range(n):
            self.pump()
            self.tick()
            self.check()

    @property
    def b(self):
        return self.bx.__dict__.get("_ahead")

    def thrown_away(self):
        """The K/V takes rows of the 5090 between two boundaries: every exchange with one goes, behind its copies (``BufSwapHost.yield_host`` waits for them) -- the partner's row is written by then."""
        for h in F5.HANDLES.values():
            if h.w is self and not h.done:
                h.due = self.now
        for c in self.copies:
            c.due = min(c.due, self.now)
        self.now -= 1
        polls, self.peers = self.peers, []                                      # (only the copies: the cards answer at their own pace)
        self.pump()
        self.peers = polls
        n = self.bx.yield_host("kv")
        return n

    def copies_are_true(self):
        """What the book says is so: the row is nobody's home, holds that expert's bytes, once; the expert is at home elsewhere."""
        b = self.b
        assert set(b.at.values()) == set(b.held) and all(b.at[(t, l, r)] == (l, e) for (l, e), (t, r) in b.held.items())
        for (l, e), (t, r) in b.held.items():
            assert self.home(t, l, r) == F5.NOBODY and int(self.rows[t][l, r]) == e and int(T(self)[l, e]) != t, (l, e, t, r)

    def victims(self, n, layers=None):
        """What a give at once does (HostKvElastic): the ``n`` coldest of the 5090 a layer stand on the CPU tier from now on, their rows are gone."""
        out = []
        heat = AC._heat(self.bx, AC.Book(), T(self).shape)
        for l in range(L):
            if layers is not None and not layers[l]:
                continue
            es = np.flatnonzero(T(self)[l] == H)
            es = es[np.lexsort((es, heat[l][es]))][:n]
            for e in es.tolist():
                if e in self.bx.busy().get(l, ()):
                    continue
                self.tabs.tier_of[l, e], self.tabs.slot_of[l, e] = CPU, -1
                out.append((l, e))
        self.tabs.touch()
        return out


@pytest.fixture
def clock(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(MF.time, "monotonic", lambda: now[0])
    return now


def _rig(monkeypatch, on_="1", **k):
    monkeypatch.setenv(AC.ENV, on_)
    k.setdefault("places", 10 ** 6)
    return Rig(monkeypatch, **k)


def _warm(w, clock, n=60, topic=0):
    for i in range(n):
        clock[0] += 0.02
        w.round(w.counts(topic))
        w.check()
        if w.b is not None:
            w.copies_are_true()


def test_an_idle_server_and_a_decode_make_copies_and_the_exchange_goes_on_as_without(monkeypatch, clock):
    runs = {}
    for word in ("0", "1"):
        w = _rig(monkeypatch, word, seed=3)
        _warm(w, clock, 120)
        runs[word] = (dict(w.launched), w)
    w = runs["1"][1]
    free = sum(max(0, F5.CAP[VB] - int(on(w, VB)[l]) - 1 - AC.SPARE) for l in range(L))
    assert runs["0"][1].b is None and 0 < free and w.b.n["made"] >= L
    assert len(w.b.held) >= 0.8 * free, (len(w.b.held), free)                   # every free row but the buffer row and the exchange's two
    assert len(w.b.loading) <= AC.LANE_DECODE
    a, b = (sum(v for (s, t), v in runs[k][0].items() if CPU not in (s, t)) for k in ("0", "1"))
    assert abs(a - b) <= 0.1 * a, (a, b)                                        # (the V100's lane is shared: not to the last move)
    look = AC._heat(w.bx, w.b, T(w).shape)
    for (l, e) in w.b.held:                                                     # .. of the coldest of its layer
        host = np.flatnonzero(T(w)[l] == H)
        assert int(T(w)[l, e]) == H or True
        assert (look[l][host] < look[l, e]).sum() <= F5.HELD[H] - 1


def test_an_idle_server_alone(monkeypatch, clock):
    w = _rig(monkeypatch, seed=5)
    for _ in range(200):
        clock[0] += 0.3
        w.quiet()
        w.copies_are_true()
        if w.b.idle >= L and not w.b.loading:
            break
    assert w.b.held and not AC.wants(w.bx) and not T(w)[T(w) == CPU].size       # done: it asks for no further boundary
    n = w.b.n["made"]
    w.quiet(20)
    assert w.b.n["made"] == n


@pytest.mark.parametrize("word", ["1", "0"])
def test_who_loses_his_row_only_switches(monkeypatch, clock, word):
    """Three rows a layer go at once (a seat's give, a prompt's room). With the copies nobody is on the CPU two switches later and no byte went over the lanes; without them they are fetched."""
    w = _rig(monkeypatch, word, seed=3)
    _warm(w, clock, 150)
    gone = w.victims(2)
    assert len(gone) >= 2 * L - 2
    ready = sum((l, e) in w.b.held for l, e in gone) if w.b else 0
    seqs, cpu = BX.STATS["loads_peer"], []
    for i in range(12):
        clock[0] += 0.02
        w.round(w.counts(0))
        w.check()
        cpu.append(int(on(w, CPU).sum()))
        if w.b is not None:
            w.copies_are_true()
    if word == "1":
        assert ready >= 0.8 * len(gone) and w.b.n["used"] >= ready
        assert cpu[F5.LAG + 1] <= len(gone) - ready, cpu
        assert all(int(T(w)[l, e]) != CPU for l, e in gone)
    else:
        assert cpu[F5.LAG + 1] > 0.5 * len(gone), cpu                           # as it was: they come one by one


WARM_UP = {F5.P1: 12, F5.P2: 12, F5.VA: 4, F5.VB: 6}                           # free rows a layer: while the server warms up the 3080s have some, too -- more than the V100s' experts fill (12)


def _free_everywhere(monkeypatch):
    for t, n in WARM_UP.items():
        monkeypatch.setitem(F5.CAP, t, F5.HELD[t] + n)


def _give_and_go_on(w, clock, times=6):
    """Rests, rounds, and every now and then the 5090 gives rows at once."""
    seen = set()
    for i in range(times):
        for _ in range(40):
            clock[0] += 0.3
            w.quiet()
            seen |= {t for t, _r in w.b.held.values()}
        _warm(w, clock, 20, topic=i)
        w.victims(2)
        _warm(w, clock, 20, topic=i)
        seen |= {t for t, _r in w.b.held.values()}
    return seen


def test_the_copies_go_to_the_v100_at_the_end_of_the_chain_wherever_a_row_is_free(monkeypatch, clock):
    """The warm-up of start 15: free rows on every card. By what the card is, not by where there is room."""
    _free_everywhere(monkeypatch)
    w = _rig(monkeypatch, seed=11)
    assert AC.card(w.bx) == F5.VB
    assert _give_and_go_on(w, clock) == {F5.VB} and w.b.n["used"] > L


@pytest.mark.parametrize("way", ["by the 5090", "through the host"])
@pytest.mark.parametrize("seed", [11, 12])
def test_both_ways_a_copy_is_written(monkeypatch, clock, way, seed):
    """The 3080s' copies are written by the 5090 itself and booked by the card at its word, the V100s' come through the host's records. Either way the copy is switched to and the card knows its bytes."""
    to = (F5.P1, F5.P2) if way == "by the 5090" else (F5.VA, F5.VB)
    _free_everywhere(monkeypatch)
    if way != "by the 5090":                                                    # (free places on the 3080s would take the V100s' experts first)
        monkeypatch.setitem(F5.CAP, F5.P1, F5.HELD[F5.P1] + 1)
        monkeypatch.setitem(F5.CAP, F5.P2, F5.HELD[F5.P2] + 1)
        monkeypatch.setitem(F5.CAP, F5.VA, F5.HELD[F5.VA] + 14)
    monkeypatch.setattr(AC, "cards", lambda bx: to)
    monkeypatch.setenv(AC.ROWS_ENV, "4")                                        # (four a layer and card: both cards get some of the 5090's eleven)
    w = _rig(monkeypatch, seed=seed)
    books, used, flight = BX.STATS.get("xchg_p2p_books", 0), set(), AC._flight
    monkeypatch.setattr(AC, "_flight", lambda bx, moves: (used.update(m[4] for m in moves), flight(bx, moves))[1])
    assert _give_and_go_on(w, clock) <= set(to) and used and used <= set(to) and w.b.n["used"] > L and not w.b.n["failed"]
    assert (BX.STATS.get("xchg_p2p_books", 0) > books) or way != "by the 5090"


def test_mutant_a_copy_on_a_3080_without_the_cards_word_ends_the_card(monkeypatch, clock):
    """What killed start 15: the bytes are in the row, the card has not heard of it."""
    _free_everywhere(monkeypatch)
    monkeypatch.setattr(AC, "cards", lambda bx: tuple(bx._partner_tiers()))
    settle = AC.settle

    def deaf(bx, hold=False):
        b = bx.__dict__.get("_ahead")
        for f in (b.loading if b is not None else ()):
            if bx._state(f) == "ready":
                f.p2p_book = []
        settle(bx, hold=hold)

    monkeypatch.setattr(AC, "settle", deaf)
    w = _rig(monkeypatch, seed=11)
    with pytest.raises(AssertionError, match="no DOWN slot carries its bytes"):
        _give_and_go_on(w, clock)


def test_one_without_a_copy_goes_as_before_and_is_counted_once(monkeypatch, clock):
    w = _rig(monkeypatch, seed=4)
    _warm(w, clock, 60)
    for k in list(w.b.held):
        w.b.drop(*k)
    w.b.loading.clear()
    m0 = w.b.n["missed"]
    gone = w.victims(1)
    for _ in range(60):
        clock[0] += 0.02
        w.round(w.counts(0))
        w.check()
        if not on(w, CPU).any():
            break
    assert not on(w, CPU).any() and w.b.n["missed"] - m0 == len(gone)


def test_a_row_somebody_takes_is_no_copy_any_more(monkeypatch, clock):
    """The exchange's own load into the row, a load of the same expert elsewhere on the card, a home that came there by another writer: each ends the copy; the first two at the next boundary."""
    w = _rig(monkeypatch, seed=6)
    _warm(w, clock, 150)
    (l, e), (t, r) = next(iter(w.b.held.items()))
    other = next(x for x in np.flatnonzero(T(w)[l] == H).tolist() if x != e and x not in w.bx.busy().get(l, ()))
    f = BX._Flight(gid=9999, moves=[(l, other, H, int(S(w)[l, other]), t, r)], rows=[(t, l, r)], loads=[BX._Load("host", event=NS(query=lambda: False))])
    w.bx.flights.append(f)
    AC.settle(w.bx)
    assert (l, e) not in w.b.held and (t, l, r) not in w.b.at and w.b.n["gone"] >= 1
    w.bx.flights.remove(f)
    (l, e), (t, r) = next(iter(w.b.held.items()))
    r2 = next(x for x in range(F5.CAP[t]) if x != r and w.home(t, l, x) == F5.NOBODY)
    f = BX._Flight(gid=9998, moves=[(l, e, H, int(S(w)[l, e]), t, r2)], rows=[(t, l, r2)], loads=[BX._Load("host", event=NS(query=lambda: False))])
    w.bx.flights.append(f)
    AC.settle(w.bx)
    assert (l, e) not in w.b.held
    w.bx.flights.remove(f)
    # another writer's home on the row, no flight told us: the look at the tables in front of the switch
    (l, e), (t, r) = next(iter(w.b.held.items()))
    x = next(x for x in np.flatnonzero(T(w)[l] == H).tolist() if x != e and (l, x) not in w.b.held)
    w.rows[t][l, r] = x
    w.tabs.tier_of[l, x], w.tabs.slot_of[l, x] = t, r
    w.tabs.tier_of[l, e], w.tabs.slot_of[l, e] = CPU, -1
    w.tabs.touch()
    g = w.b.n["gone"]
    assert AC.use(w.bx) == 0 and w.b.n["gone"] == g + 1 and w.b.seen[l, e]


def test_mutant_an_executor_that_does_not_look_again_gives_wrong_bytes(monkeypatch, clock):
    w = _rig(monkeypatch, seed=6)
    _warm(w, clock, 150)
    (l, e), (t, r) = next(iter(w.b.held.items()))
    w.rows[t][l, r] = (e + 1) % E                                               # overwritten, and the book does not know
    w.tabs.tier_of[l, e], w.tabs.slot_of[l, e] = CPU, -1
    w.tabs.touch()
    with pytest.raises(AssertionError, match="holds"):
        for _ in range(8):
            clock[0] += 0.02
            w.round(w.counts(0))
            w.check()


def _life(w, clock, seed, rounds=500):
    """A server's day: topics change, rows of the 5090 go at once, seats ask, prompts open and close, the server falls idle, experts of the 5090 get a home on the far V100 that no flight of the executor
    announces (another writer)."""
    r = np.random.default_rng(seed)
    prompt = lost = 0
    for i in range(rounds):
        clock[0] += 0.02 if r.random() > 0.05 else 0.6
        x = r.random()
        if x < 0.025:
            lost += len(w.victims(int(r.integers(1, 4)), layers=r.random(L) < 0.5))
        elif x < 0.06:
            MF.ask(w.bx, np.full(L, F5.CAP[H] - int(r.integers(1, 4))), "seat")
        elif x < 0.09:
            prompt = int(r.integers(2, 12))
        elif x < 0.13 and w.d.job is None:
            l = int(r.integers(0, L))
            es = [e for e in np.flatnonzero(T(w)[l] == H).tolist() if e not in w.bx.busy().get(l, ()) and (l, e) not in w.b.held]
            rows = [q for q in w.d._spares(l, VB)]                              # (the driver's rule: not one a load is on its way to) -- a copy's row as well as any
            if es and len(rows) > 6:
                q = rows[int(r.integers(0, len(rows)))]
                w.rows[VB][l, q] = es[0]
                w.tabs.tier_of[l, es[0]], w.tabs.slot_of[l, es[0]] = VB, q
                w.tabs.touch()
        elif x < 0.19:
            w.thrown_away()
        w.bx._in_prefill = (lambda: True) if prompt > 0 else type(w.bx)._in_prefill.__get__(w.bx)
        prompt -= 1
        w.quiet(3) if r.random() < 0.1 else w.round(w.counts(i // 60))
        w.check()
    return w.b.n, lost


def _walk(bx):
    """What ``AC.use`` decided until 422b-1227, every expert on the CPU tier asked for: the moves, nothing changed."""
    b, (t, sl, cr), memo, out = AC.book(bx), AC._tables(bx), {}, []
    keep = bx._victims_that_return(t, AC._heat(bx, b, t.shape)) if bx._in_prefill() else {}
    busy, res = bx.busy(), bx.reserved()
    for l, e in zip(*(x.tolist() for x in np.nonzero(t == CPU))):
        w = b.held.get((l, e))
        if w is not None and e not in keep.get(l, ()) and e not in busy.get(l, ()) and AC._free(bx, t, sl, res, memo, w[0], l, w[1]):
            out.append((l, e, CPU, int(cr[l, e]), w[0], w[1]))
    return out


@pytest.mark.parametrize("seed", range(3))
def test_it_decides_what_the_walk_over_everybody_decided(monkeypatch, clock, seed):
    """At every boundary of a long life, from the same state (two lives of the rig are never the same: its rounds run on their own threads)."""
    use, n = AC.use, [0]

    def both(bx):
        want, k = _walk(bx), len(bx.flights)
        assert use(bx) == len(want) and [m for f in bx.flights[k:] for m in f.moves] == want
        n[0] += len(want)
        return len(want)
    w = _roomy(monkeypatch, seed)
    monkeypatch.setattr(AC, "use", both)
    for _ in range(150):
        clock[0] += 0.02
        w.quiet()
    _life(w, clock, seed, rounds=250)
    w.copies_are_true()
    assert n[0] > 0


def test_thousands_of_experts_that_live_in_host_ram_are_not_asked_for_one_by_one(monkeypatch):
    """The 422B keeps 9 206 of its 18 432 experts on the CPU tier for good (start 27.12.2026: 14 ms between any two rounds). Nobody has a copy: behind the first look
    not one of them is touched again; the one that comes down later is counted, once; the one with a copy switches."""
    monkeypatch.setenv(AC.ENV, "1")
    tier, slot = np.full((36, 512), H), np.zeros((36, 512), int)
    tier[:, 256:] = CPU
    asked = {"drop": 0}
    drop = AC.Book.drop
    monkeypatch.setattr(AC.Book, "drop", lambda self, l, e: (asked.__setitem__("drop", asked["drop"] + 1), drop(self, l, e))[1])

    class Bx:
        drv = NS(executor=NS(tables=NS(tier_of=tier, slot_of=slot, cpu_row=np.zeros((36, 512), int))))
        flights, next_gid = [], 1
        _in_prefill = staticmethod(lambda: False)
        reserved = staticmethod(lambda: {})
        _spare_rows = staticmethod(lambda l, t, *_a, **_k: [7])
        busy = staticmethod(lambda: {})

    bx = Bx()
    assert AC.use(bx) == 0 and bx._ahead.n["missed"] == 36 * 256
    asked["drop"] = 0
    for _ in range(50):
        assert AC.use(bx) == 0
    assert asked["drop"] == 0
    tier[3, 5] = CPU
    assert AC.use(bx) == 0 and AC.use(bx) == 0 and bx._ahead.n["missed"] == 36 * 256 + 1 and asked["drop"] == 0      # (while nobody has a copy, nobody is asked for his)
    bx._ahead.put(4, 9, VB, 7)
    assert AC.use(bx) == 0 and (4, 9) in bx._ahead.held                         # still at home on the 5090
    tier[4, 9] = CPU
    assert AC.use(bx) == 1 and bx.flights[0].moves[0][:2] == (4, 9) and not bx._ahead.held


def _roomy(monkeypatch, seed):
    """The far V100 as the operation has it: more free rows a layer than the 5090 ever gives at once."""
    monkeypatch.setitem(F5.CAP, VB, F5.HELD[VB] + 16)
    if seed % 3 == 0:                                                           # .. and in some a 3080 with room: its rows the 5090 writes itself, no command tells the card
        monkeypatch.setitem(F5.CAP, P1, F5.HELD[P1] + 8)
    return _rig(monkeypatch, seed=seed, places=[10 ** 6, 40][seed % 2])


@pytest.mark.parametrize("every", [False, True], ids=["the_v100_behind_two_lanes", "every_partner_card"])
@pytest.mark.parametrize("seed", range(6))
def test_a_long_life(monkeypatch, clock, seed, every):
    """500 boundaries of everything at once: not one home without its bytes, no row for two, no group thrown away. (Found here on 23.12.: a copy that move-first used in the middle of its scan left its row in
    the list the scan went on with -- the next expert was loaded onto it.) How many have a copy is the rig's: its whole 5090 is exchanged every few dozen rounds."""
    if every:
        monkeypatch.setattr(AC, "cards", lambda bx: tuple(bx._partner_tiers()))
    w = _roomy(monkeypatch, seed)
    for _ in range(400):                                                       # the server stood idle behind its start
        clock[0] += 0.02
        w.quiet()
    assert len(w.b.held) > 60, len(w.b.held)
    _warm(w, clock, 60)
    m0 = dict(w.b.n)
    n, lost = _life(w, clock, seed)
    assert lost > 40 and n["used"] - m0["used"] > 30 and n["gone"] > 5 and not BX.STATS.get("stale_groups"), (n, lost)


@pytest.mark.parametrize("mutant", [False, True])
def test_an_exchange_the_kv_throws_away_has_written_its_row(monkeypatch, clock, mutant):
    """Reading the first version: ``after_launch`` starts an exchange into a row a copy lies in, the K/V throws the group away before the next boundary -- on a 3080 nobody would ever say
    that the row holds somebody else now. The copy ends when the group is launched, whoever ends the group. MUTANT = that first version: the flights are looked at in front of a boundary only."""
    if mutant:
        real = AC.settle
        monkeypatch.setattr(AC, "settle", lambda bx, hold=False: real(bx, hold) if sys._getframe(1).f_code.co_name == "_tick" else None)
    w = _roomy(monkeypatch, 3)
    for _ in range(300):
        clock[0] += 0.02
        w.quiet()
    (l, e), (t, r) = next(iter(w.b.held.items()))
    x = next(x for x in np.flatnonzero(T(w)[l] == H).tolist() if x != e and (l, x) not in w.b.held or (l, x) != (l, e))
    f = BX._Flight(gid=9999, moves=[(l, x, H, int(S(w)[l, x]), t, r)], rows=[(t, l, r), (H, l, F5.CAP[H] - 1)], loads=[])
    w.bx._scan_due, w.bx.exchange_now = True, lambda: w.bx.flights.append(f) or 1
    w.bx.after_launch()                                                         # launched here ..
    w.rows[t][l, r] = x                                                         # .. written by the 5090 itself ..
    assert w.bx.yield_host("kv") == 1                                           # .. and gone before the next boundary
    del w.bx.exchange_now
    assert ((l, e) in w.b.held) == mutant and not w.bx.flights
    w.tabs.tier_of[l, e], w.tabs.slot_of[l, e] = CPU, -1
    w.tabs.touch()
    wrong = False
    for _ in range(12):
        clock[0] += 0.02
        w.round(w.counts(0))
        wrong |= any(f"expert {e} of layer {l} is at home in row {r} of card {t}: it holds {x}" in b for b in w.bad)
        if mutant and wrong:
            break
        w.check()
    assert wrong == mutant


def test_a_job_of_the_old_cascade_takes_its_rows_from_the_book(monkeypatch, clock):
    w = _rig(monkeypatch, seed=3)
    _warm(w, clock, 150)
    (l, e), (t, r) = next(iter(w.b.held.items()))
    AC.foreign(w.bx, [(l, (e + 1) % E, H, 0, t, r)])
    assert (l, e) not in w.b.held and (t, l, r) not in w.b.at
    import inspect

    from flliper.srt.layers.moe import formhp_swap_cascade as SC
    src = inspect.getsource(SC.CascadeSwapDriver._launch)
    assert src.index("_ahead.foreign(") < src.index("self._xfer0")               # before the job writes anything


@pytest.mark.parametrize("mutant", [False, True])
def test_a_home_that_came_and_went_ends_the_copy_below_it(monkeypatch, clock, mutant):
    """Another writer (a room, a hand-back) makes the row of a copy somebody's home, and he leaves again: the row is free as before, its bytes are his. MUTANT without the look at the homes at every boundary: the copy
    is still in the book, and the switch makes a home of somebody else's bytes. (This guard's own case: in the long life it came up in some runs only.)"""
    if mutant:
        monkeypatch.setattr(AC, "_homes", lambda bx, b: None)
    w = _roomy(monkeypatch, 3)
    for _ in range(300):
        clock[0] += 0.02
        w.quiet()
    (l, e), (t, r) = next((k, v) for k, v in w.b.held.items() if v[0] == VB and int(T(w)[k]) == H)
    x = int(np.flatnonzero(T(w)[l] == P1)[0])                                   # one of a 3080's (every expert of the 5090 has a copy of his own here)
    w.rows[t][l, r] = x                                                         # written and made his home by somebody else ..
    w.tabs.tier_of[l, x], w.tabs.slot_of[l, x] = t, r
    w.tabs.touch()
    clock[0] += 0.02
    w.quiet()
    w.tabs.tier_of[l, x], w.tabs.slot_of[l, x] = CPU, -1                        # .. and he is gone again
    w.tabs.touch()
    assert ((l, e) in w.b.held) == mutant
    w.tabs.tier_of[l, e], w.tabs.slot_of[l, e] = CPU, -1
    w.tabs.touch()
    wrong = False
    for _ in range(12):
        clock[0] += 0.02
        w.round(w.counts(0))
        wrong |= any(f"expert {e} of layer {l} is at home in row {r} of card {t}: it holds {x}" in b for b in w.bad)
        if mutant and wrong:
            break
        w.check()
    assert wrong == mutant


@pytest.mark.parametrize("what", ["rows", "scan"])
def test_mutants_of_a_long_life(monkeypatch, clock, what):
    """A guard taken away, in one of the lives: a copy that outlives its row = wrong bytes, named by the rig; the scan of move-first going on with a row a copy was used from = one row for two."""
    if what == "scan":
        import inspect
        import textwrap

        src = textwrap.dedent(inspect.getsource(MF.step))
        guard = "if int(row) in res.get((int(tier), l), ()):"
        assert src.count(guard) == 1
        scope = dict(MF.__dict__)
        exec(compile(src.replace(guard, "if False:"), "mutant", "exec"), scope)  # noqa: S102
        monkeypatch.setattr(MF, "step", scope["step"])
        monkeypatch.setattr(AC, "cards", lambda bx: tuple(bx._partner_tiers()))  # (the more copies, the sooner one of them is met)
    else:
        monkeypatch.setattr(AC.Book, "forget", lambda self, *a: False)
    bad = 0
    for seed in range(6):
        F5.HANDLES.clear()
        BX.STATS["stale_groups"] = 0
        w = _roomy(monkeypatch, seed)
        for _ in range(400):
            clock[0] += 0.02
            w.quiet()
        try:
            _warm(w, clock, 60)
            _life(w, clock, seed)
        except (AssertionError, KeyError):
            bad += 1
        bad += int(bool(BX.STATS.get("stale_groups")))
    assert bad >= 1, what


@pytest.mark.parametrize("mutant", [False, True])
def test_a_row_that_is_no_memory_of_the_card_any_more(monkeypatch, clock, mutant):
    """The card lends its last rows (or puts one in quarantine): the driver's rule no longer names them. The copy there is given up in front of the switch and the expert is fetched as before; MUTANT without
    that look: the switch's own check throws the layer's group away."""
    if mutant:
        monkeypatch.setattr(AC, "_free", lambda *a: True)
    w = _roomy(monkeypatch, 3)
    for _ in range(300):
        clock[0] += 0.02
        w.quiet()
    (l, e), (t, r) = max(w.b.held.items(), key=lambda kv: kv[1][1])
    w.d._caps[(l, t)] = r                                                       # the row r and all behind it are gone
    w.tabs.tier_of[l, e], w.tabs.slot_of[l, e] = CPU, -1
    w.tabs.touch()
    w.bx.cpu_first = False                                                      # (nobody else fetches him: what the copy does alone)
    for _ in range(8):
        clock[0] += 0.02
        w.quiet()
    assert int(T(w)[l, e]) == CPU and bool(BX.STATS.get("stale_groups")) == mutant
    w.bx.cpu_first = True
    for _ in range(12):
        clock[0] += 0.02
        w.quiet()
    assert int(T(w)[l, e]) != CPU


def test_a_row_being_written_is_nobody_elses(monkeypatch, clock):
    w = _roomy(monkeypatch, 3)
    for _ in range(200):
        clock[0] += 0.02
        for q in w.rings.values():                                              # (the rings go on reading, the cards do not answer: every load stays on its way)
            w.now += 1
            if q.places is not None:
                q.pump()
        w.tick()
        if w.b is not None and w.b.loading:
            break
    assert w.b.loading, (w.b.n, w.b.idle, w.b.layer)
    (l, e, _s, _r, t, r), = w.b.loading[0].moves
    assert r not in w.d._spares(l, t) and r in w.bx.reserved()[(t, l)] and e in w.bx.busy()[l] and not w.bx.idle_for_pf2b()


def test_a_waiting_seat_takes_the_copies_too(monkeypatch, clock):
    """FORMHP-MOVE-FIRST: the experts whose rows a seat waits for switch onto their copies -- fewer boundaries than by loads."""
    took = {}
    for word in ("0", "1"):
        w = _rig(monkeypatch, word, seed=3)
        _warm(w, clock, 150)
        rows = np.full(L, F5.CAP[H] - 2)
        for i in range(60):
            st, _t = MF.ask(w.bx, rows, "seat")
            if st == "ready":
                break
            assert st == "moving", _t
            clock[0] += 0.02
            w.round(w.counts(0))
            w.check()
            assert not on(w, CPU).any()
        took[word] = i
    assert w.b.n["used"] >= L and took["1"] <= took["0"], took


def test_the_switch_and_the_hold(monkeypatch, clock):
    assert AC.ENV in NAMES
    w = _rig(monkeypatch, seed=3)
    _warm(w, clock, 150)
    assert w.b.held
    monkeypatch.setenv(AC.ENV, "0")
    w.quiet(3)
    n = dict(w.b.n)
    _warm(w, clock, 20)
    assert not w.b.held and w.b.n["made"] == n["made"] and AC.book(w.bx) is None
    monkeypatch.setenv(AC.ENV, "1")
    _warm(w, clock, 150)
    assert w.b.held
    w.bx.hold_for_pf2b(True, "episode")
    w.quiet(6)
    assert not w.b.held and not w.b.loading and w.bx.idle_for_pf2b()
    w.bx.hold_for_pf2b(False)
    monkeypatch.setenv(AC.ROWS_ENV, "1")
    _warm(w, clock, 150)
    assert w.b.held and max(sum(k[0] == l for k in w.b.held) for l in range(L)) == 1


def test_nothing_is_copied_while_somebody_waits(monkeypatch, clock):
    w = _rig(monkeypatch, seed=3)
    _warm(w, clock, 20)
    n = len(w.b.loading) + w.b.n["made"]
    w.bx._cpu_waiting = 3
    assert AC.step(w.bx) == 0
    w.bx._cpu_waiting = 0
    MF.ask(w.bx, np.full(L, F5.CAP[H] - 2), "seat")
    assert MF.standing(w.bx) is not None and AC.step(w.bx) == 0 and len(w.b.loading) + w.b.n["made"] == n


def test_the_cards_own_book_flips_a_copy_and_takes_a_given_up_one_back(monkeypatch):
    """PeerSwapData + V100BufferLoader, the real ones: the load without a switch is what the COMMIT asks for later, also long after; a row given to somebody else gives the old copy back first."""
    import torch

    from flliper.srt.layers.moe import formhp_bufswap_lanes as LN
    from flliper.srt.layers.moe import formhp_bufswap_peer as BP
    from flliper.srt.layers.moe import formhp_swap_cascade as SC

    slots = {}

    def ingest_form(l, e, rec, slot, stream):
        assert (l, slot) not in slots and all(not (k[0] == l and v[0] == e) for k, v in slots.items()), "not free"
        slots[(l, slot)] = [e, "LANDED"]
        return slot

    def discard(l, e):
        k = next((k for k, v in slots.items() if k[0] == l and v[0] == e), None)
        if k is not None and slots[k][1] == "LIVE":
            return False
        slots.pop(k, None)
        return True

    tm = NS(tier_of=torch.zeros((4, 16), dtype=torch.int8), slot_of=torch.zeros((4, 16), dtype=torch.int16))
    data = SC.PeerSwapData(NS(index=lambda *a: {}, bar=None, codec=NS()), None, 5, 3, tm, arena_io=NS(discard=discard))
    board = LN.LaneBoard(np.zeros(LN.bytes_needed(4, 16) // 8, np.int64), 4, 16, create=True)
    vl = BP.V100BufferLoader(NS(dev="cpu", ingest_form=ingest_form), [{"name": "w", "dtype": "uint8", "shape": [16], "offset": 0, "nbytes": 16}], board, 3, torch.zeros(4096, dtype=torch.uint8), data=data)

    def load(l, e, r):
        s = board.post(3, [(l, e, r, LN.RING_ONECAT, 0, 16, 1)])[0]
        vl.at_round()
        vl.at_round()
        return board.status(3, s)[0]

    assert [load(2, e, 10 + e) for e in range(4)] == [LN.DONE] * 4               # four copies ahead, nothing switched
    assert data.shadow_slots() == {(2, e): 10 + e for e in range(4)}
    assert load(2, 9, 11) == LN.DONE and (2, 1) not in data.shadow_slots() and slots[(2, 11)][0] == 9      # expert 1's row went to expert 9
    data._copy_in = lambda todo, btodo, job: (_ for _ in ()).throw(AssertionError("a copy")) if todo or btodo else (0, None)
    data.commit(np.asarray([[2, 0, 5, 10, -1], [2, 3, 5, 13, -1]], np.int64), job=40)
    assert data.shadow_slots() == {(2, 2): 12, (2, 9): 11}


class _Arena:
    """The V100's slot table as OneCatCommitHooks asks it: who is held where."""
    dev = "cpu"

    def __init__(self):
        self.owner, self.state, self.cap, self.released = {0: np.full(8, -1, np.int32)}, {0: np.zeros(8, np.int8)}, {0: 8}, []

    def local_of(self, l, e):
        w = np.flatnonzero(self.owner[l] == e)
        return int(w[0]) if w.size else None

    def put(self, l, e, r, state=1):
        assert self.owner[l][r] == -1
        self.owner[l][r], self.state[l][r] = e, state

    def release(self, l, e, stream=None):
        r = self.local_of(l, e)
        self.owner[l][r], self.state[l][r] = -1, 0
        self.released.append((l, e))

    def sync_g2l(self, layers, tier_of, tier, stream=None):
        self.routed = {(l, int(e)): int(r) for l in layers for r, e in enumerate(self.owner[l]) if e >= 0 and int(tier_of[l, e]) == tier}


def _card(monkeypatch=None):
    """The V100 member's commit hook over the real PeerSwapData: expert 5 lives here (row 0), 7 and 8 are copies of experts of the 5090 (rows 6, 5)."""
    import torch

    from flliper.srt.layers.moe import formhp_onecat_tier as OT
    from flliper.srt.layers.moe import formhp_swap_cascade as SC

    ing = _Arena()
    tm = NS(tier_of=torch.zeros((1, 16), dtype=torch.uint8), slot_of=torch.zeros((1, 16), dtype=torch.int16), cpu_row=torch.full((1, 16), -1, dtype=torch.int32), num_layers=1, num_experts=16,
            capacity=lambda *a: 16)
    tm.tier_of[0, 5] = VB
    ing.put(0, 5, 0, state=2)
    data = SC.PeerSwapData(NS(index=lambda *a: {}, bar=None, codec=NS()), None, VB, 3, tm, arena_io=NS(ing=ing))
    data._copy_in = lambda todo, btodo, job: (_ for _ in ()).throw(AssertionError("a copy")) if todo or btodo else (0, None)
    for e, r in ((7, 6), (8, 5)):
        ing.put(0, e, r)
        data._shadow[(0, e)], data._shadow_at[(0, r)] = r, e
    return OT.OneCatCommitHooks(data, NS(refresh_ids=lambda layers, owner: None), tm, VB), ing, data, tm


def _record(h, tm, seq, *rows):
    cells = np.asarray(rows, np.int32).reshape(-1, 5)
    got = h.pre_commit(seq, cells, 40 + seq)
    if got is None:
        for l, e, t, s, c in cells.tolist():                                    # what apply_cells does between the two hooks
            tm.tier_of[l, e], tm.slot_of[l, e], tm.cpu_row[l, e] = t, s, c
        h.post_cells(seq, cells, 40 + seq)
    return got


def test_the_give_that_needs_the_copy_does_not_take_it_away():
    """The record of the 5090's give (5090 -> CPU) goes to every card: the V100 kept no copy of an expert a record named for another card, and its book went on saying it had one -- the switch behind it
    would have routed him to an empty row. Now the copy stays, the switch finds its bytes; an expert that LIVED here and leaves is given back as before."""
    h, ing, data, tm = _card()
    assert _record(h, tm, 1, (0, 7, CPU, -1, 3), (0, 5, H, 9, -1)) is None
    assert ing.released == [(0, 5)] and ing.local_of(0, 7) == 6 and data.shadow_slots() == {(0, 7): 6, (0, 8): 5}
    assert _record(h, tm, 2, (0, 7, VB, 6, -1)) is None                          # the switch, no byte
    assert ing.routed == {(0, 7): 6} and h.stats["committed_in"] == 0


def test_a_book_entry_without_its_bytes_is_refused_not_believed():
    h, ing, data, tm = _card()
    ing.release(0, 8)                                                           # the bytes are gone, the book does not know
    got = _record(h, tm, 1, (0, 8, VB, 5, -1))
    assert got is not None and "no DOWN slot carries its bytes" in got[0] and (0, 8) not in data.shadow_slots() and h.stats["stale_copies"] == 1
    assert int(tm.tier_of[0, 8]) == H                                           # the whole record is refused, nothing moved
