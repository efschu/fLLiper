# SPDX-License-Identifier: Apache-2.0
"""FORMHP-PD, the host's lead of a pipeline (``formhp_pd_line``): against the service's own toy cards (``pd_stage_toy_1228``: whole numbers, so a prompt's answer is right or wrong), in threads."""

import contextlib
import json
import random
import threading
import time
import types

import pytest
import torch

import pd_stage_toy_1228 as T
from flliper.srt import formhp_pd_line as L
from flliper.srt import formhp_pd_stage as S
from flliper.srt.formhp_pd_supply import CardClock

pytestmark = pytest.mark.filterwarnings("ignore")


# ---- the pieces of a prompt
@pytest.mark.parametrize("first, whole, width, unit, tail", [(0, 100962, 25088, 2, 2549), (0, 357503, 25088, 2, 2549), (512, 100963, 25000, 2, 2549), (0, 25001, 25000, 2, 2549), (30000, 1000000, 24576, 2, 2549),
                                                             (0, 7, 3, 1, 0), (4, 5, 8, 4, 1)])
def test_pieces_cover_the_prompt_in_order(first, whole, width, unit, tail):
    pieces = L.split(first, whole, width, unit, tail)
    assert pieces[0][0] == first and sum(n for _a, n, _t in pieces) == whole - first
    assert all(a + n == b for (a, n, _t), (b, _m, _u) in zip(pieces, pieces[1:]))
    assert all(0 < n <= width for _a, n, _t in pieces) and all(n % unit == 0 for _a, n, _t in pieces[:-1])
    assert [t for _a, _n, t in pieces] == [0] * (len(pieces) - 1) + [tail] and pieces[-1][1] >= tail
    long = [n for _a, n, _t in pieces]
    assert max(long) - min(long) <= 2 * unit                                                  # (one about as long as the other)
    assert (len(pieces) - 1) * (width // unit * unit) < whole - first + unit                  # (no more of them than it takes)


def test_what_cannot_be_cut_is_no_pieces():
    assert L.split(5, 5, 100) == () == L.split(0, 100, 10, 2, 11) == L.split(0, 50, 100, 1, 60)


# ---- the toy
class Link(T.Link):
    """The host's end: it fetches into memory of its own, and says when what it has put is over there. ``late`` = that takes so long."""
    late, most, on_way = 0.0, 0, []

    def get(self, piece, segment, seconds, into=None):
        p, parts, ev = super().get(piece, segment, seconds)
        own = into(p)
        for name, t in parts.items():
            own[name].copy_(t)
        return p, own, ev

    def put(self, p, parts, after=None, seconds=30.0):
        super().put(p, parts, after, seconds)
        Link.on_way.append(((p.piece, p.segment), time.monotonic() + self.late))
        Link.most = max(Link.most, len(Link.on_way))

    def sent(self, piece, segment):
        Link.on_way = [(q, t) for q, t in Link.on_way if q != (piece, segment) or t > time.monotonic()]
        return all(q != (piece, segment) for q, _t in Link.on_way)

    def done(self, piece, segment, after=()):
        super().done(piece, segment, after)


class Waiting(Link):
    """... that takes a piece at once and hands it over when there is a place for it, as the real one does (``formhp_pd_link.Link.put``): one piece at a time."""

    def __init__(self, *a):
        super().__init__(*a)
        self.under = None

    def put(self, p, parts, after=None, seconds=30.0):
        if self.under is not None:
            self.under[1].join(seconds)
            if self.under[1].is_alive():
                raise TimeoutError(f"piece {self.under[0]} still waits for a place")
        self.under = (p.piece, p.segment), threading.Thread(target=T.Link.put, args=(self, p, parts), daemon=True)
        self.under[1].start()

    def sent(self, piece, segment):
        return self.under is None or self.under[0] != (piece, segment) or not self.under[1].is_alive()

    def close(self, seconds=30.0):                           # (the last piece is over there: whether the card has computed it is no matter of the sender's)
        if self.under is not None:
            self.under[1].join(seconds)
            assert not self.under[1].is_alive()


def host_links(places, script, order):
    """The host's ends of all links of its own segments."""
    cut = order.plan.cut
    return {i: host_links.kind(T.Places(places), i, order.prompt, T.Script(script), 0, cut[i - 1].rank) for s, seg in enumerate(cut) if seg.rank == 0 for i in (s, s + 1) if 0 < i < len(cut)}


host_links.kind = Link


class Home:
    """The model's stage on the host's card: the toy's blocks; the state is what is through, one piece behind the other."""

    def __init__(self):
        self.came, self.fail, self.cut = None, None, None

    def begin(self, st, cut):
        self.came, self.cut = {}, cut

    def feed(self, p, h):
        return {"h": h}

    def run(self, seg, p, parts, supply):
        h, home = parts["h"], {}
        for b in range(seg.first, seg.end):
            if self.fail and self.fail[:2] == (p.piece, b):
                raise self.fail[2]
            supply.lay(b)
            h.mul_(31).add_(b + torch.arange(p.first, p.first + p.n)[:, None])
            supply.add(b, h)
            home[f"sum.{b}"] = h.sum()[None] % T.MOD
        self.came.setdefault(p.piece, {}).update(home)
        return {"h": h}, home

    def arrived(self, piece, home):
        self.came.setdefault(piece, {}).update((k, t.clone()) for k, t in home.items())

    def commit(self, st, p):
        got = self.came.pop(p.piece)
        assert st.pos == p.first and sorted(got) == sorted(f"sum.{b}" for b in range(self.cut[-1].end))
        st.pos, st.sums = p.first + p.n, st.sums + [{int(k[4:]): int(t) for k, t in got.items()}]

    def drop(self):
        self.came = None


class Supply(T.Supply):
    def __init__(self, tools):
        super().__init__(tools)
        self.clock = CardClock(None)
        self.now, self.begun, self.kernel = None, [], None

    def begin(self, blocks):
        super().begin(blocks)
        self.begun.append(tuple(blocks))


class World:
    """All partner cards as threads of this process, and the line on the host's."""

    def __init__(self, tmp, ranks=(1, 2, 3, 4), slow=0.0, hold=1, seconds=20.0):
        self.places, self.script, self.path = str(tmp / "places"), tmp / "script", tmp / "board"
        T.Places(self.places, 8)
        self.board = S.Board.create(str(self.path), 5)
        self.path = f"{self.path}"
        self.cards = [T.card(self.path, self.places, str(self.script), r, slow, seed=r) for r in ranks]
        self.rest = []
        self.tools = T.Tools(self.places, 0, str(self.script))
        self.tools.begins = self.tools.ends = None
        self.stages, self.home, self.supply = S.Stages(self.board, self.rest.append), Home(), Supply(self.tools)
        self.line = L.Line(self.home, self.stages, self.links, self.supply, hold=hold, seconds=seconds, packet=S._Packet)
        self.before, self.behind = [], []

    def links(self, order):
        while not self.stages.stands():                      # (a toy card empties its place when it opens: whatever came sooner would be lost there. A real link keeps it)
            time.sleep(1e-4)
        self.tools.room(order, ())                           # (the places in front of the host's own segments are empty again)
        self.made = host_links(self.places, str(self.script), order)
        return self.made

    def wrong(self, *lines):
        self.script.write_text(json.dumps(lines))

    def run(self, o, st=None):
        st = st or types.SimpleNamespace(pos=o.pieces[0][0], sums=[])
        self.before, self.behind = [], []
        left = self.line.prompt(o, st, lambda p: (T.streams(o, p.piece),), lambda p: self.before.append((p.piece, st.pos)), lambda p: self.behind.append((p.piece, st.pos)))
        return st, left

    def end(self):
        for c in self.cards:
            assert c.end(5.0)


@pytest.fixture
def world(tmp_path):
    Link.late, Link.most, Link.on_way = 0.0, 0, []
    made = []

    def make(**k):
        made.append(World(tmp_path, **k))
        return made[-1]

    yield make
    for w in made:
        w.end()


def _right(o, st, left):
    want = T.answer(o)
    assert st.sums == [s for _h, s in want] and st.pos == sum(p[1] for p in o.pieces) + o.pieces[0][0]
    assert torch.equal(left["h"], want[-1][0])


def test_the_first_and_last_pieces_may_be_narrower():
    """While they run through the cards most of these have nothing to compute: ``ramp``."""
    rng = random.Random(3)
    for _ in range(400):
        whole, unit, width, tail = rng.randrange(1, 90000), rng.choice((1, 2, 4)), rng.randrange(600, 33024), rng.choice((0, 0, 50, 400))
        plain, ramp = L.split(8, 8 + whole, width, unit, tail), L.split(8, 8 + whole, width, unit, tail, True)
        for pieces in (plain, ramp):
            if pieces:
                assert [a for a, _n, _t in pieces] == [8 + sum(n for _a, n, _t in pieces[:i]) for i in range(len(pieces))] and sum(n for _a, n, _t in pieces) == whole
                assert all(0 < n <= width for _a, n, _t in pieces) and all(n % unit == 0 for _a, n, _t in pieces[:-1]) and [t for _a, _n, t in pieces] == [0] * (len(pieces) - 1) + [tail] and pieces[-1][1] >= tail
        if len(ramp) > len(L.FRONT) + len(L.BACK) and whole > 100 * unit * len(ramp):
            n = [x[1] for x in ramp]
            mid = max(n)
            assert all(abs(x / mid - f) < 0.03 for x, f in zip(n, L.FRONT)) and all(abs(x / mid - f) < 0.03 for x, f in zip(n[::-1], L.BACK)) and min(n[len(L.FRONT): -len(L.BACK)]) > 0.97 * mid
        assert not plain or len(ramp) >= len(plain) or not ramp


def test_a_prompt_through_all_cards_is_the_one_a_single_card_computes(world):
    w = world()
    for n, pieces in enumerate((6, 1, 9), 1):
        o = T.order(n, pieces)
        st, left = w.run(o)
        _right(o, st, left)
        assert w.before == [(k, 40 * k) for k in range(pieces)] and w.behind == [(k, 40 * (k + 1)) for k in range(pieces)]             # (the keeper of prompts hears of every piece, in front and behind)
        assert w.line.report.failed == "" and w.line.links == {}
        assert sorted((t.piece, t.segment) for t in w.line.turns) == sorted((k, s) for k in range(pieces) for s in (0, 3, 6))
    assert [len(b) for b in w.supply.begun] == [10 * n for n in (6, 1, 9)] and w.supply.begun[1] == (0, 1, 2, 8, 14, 15, 16, 17, 18, 19)              # (begun once a prompt, for all of the host's turns)
    assert w.supply.todo is None
    assert w.rest == [True, False] * 3                                                       # (no round while a prompt runs)
    assert w.line.count == {"prompts": 3, "pieces": 16, "tokens": 640, "given up": 0}
    assert "[0, 3): waited" in w.line.text() and "[14, 20)" in w.line.text()


def test_a_prompt_without_an_end_leaves_nothing(world):
    w, o = world(), T.order(1, 3, tail=0)
    st, left = w.run(o)
    assert left is None and st.pos == 120


@pytest.mark.parametrize("what", ["boom", "oom"])
@pytest.mark.parametrize("rank, piece, block", [(3, 0, 3), (1, 5, 7), (4, 2, 9), (2, 5, 12)])
def test_a_card_that_fails_leaves_the_state_behind_the_last_whole_piece(world, rank, piece, block, what):
    w, o = world(), T.order(1, 8)
    w.wrong(["block", rank, 1, piece * 100 + block, what, 0])
    with pytest.raises(L.LineFailed) as got:
        w.run(o, st := types.SimpleNamespace(pos=0, sums=[]))
    assert f"card {rank}" in str(got.value) and got.value.oom == (what == "oom") and got.value.again == (what == "oom")
    want = T.answer(o)
    assert st.sums == [s for _h, s in want[: len(st.sums)]] and st.pos == 40 * len(st.sums) and len(st.sums) <= piece
    assert w.line.links == {} and w.home.came is None and w.rest == [True, False]
    if what == "oom":                                        # (the next prompt may be tried)
        w.wrong()
        st, left = w.run(o2 := T.order(2, 4))
        _right(o2, st, left)
    else:
        with pytest.raises(L.LineFailed):
            w.run(T.order(2, 4))


@pytest.mark.parametrize("piece, block", [(0, 1), (3, 8), (4, 19)])
def test_the_hosts_own_failure_is_heard_by_every_card(world, piece, block):
    w, o = world(), T.order(1, 7)
    w.home.fail = (piece, block, torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 1 GiB"))
    with pytest.raises(L.LineFailed) as got:
        w.run(o, st := types.SimpleNamespace(pos=0, sums=[]))
    assert got.value.oom and got.value.again and "OutOfMemoryError" in str(got.value) and len(st.sums) <= piece
    assert all(int(w.board.words[r][S.STATE]) == S.FREE for r in (1, 2, 3, 4)) and w.line.report.silent == []
    w.home.fail = None
    st, left = w.run(o2 := T.order(2, 5))
    _right(o2, st, left)
    w.home.fail = (1, 14, RuntimeError("WRONG SUM"))
    with pytest.raises(L.LineFailed) as got:
        w.run(T.order(3, 5))
    assert not got.value.again and not got.value.oom


def test_a_piece_counts_when_the_kernel_has_looked_at_it(world):
    """What the card counted is held against the host's numbers in front of every piece's end; a wrong one ends the prompt there, and nothing of that piece is in the state."""
    w, o, asked = world(), T.order(1, 6), []

    def settle():
        asked.append(len(w.before))
        if len(asked) == 4:
            raise RuntimeError("WRONG ROW COUNTS")

    w.supply.kernel = types.SimpleNamespace(settle=settle)
    with pytest.raises(L.LineFailed) as got:
        w.run(o, st := types.SimpleNamespace(pos=0, sums=[]))
    assert asked == [0, 1, 2, 3] and st.pos == 120 and "WRONG ROW COUNTS" in str(got.value) and not got.value.again
    assert st.sums == [s for _h, s in T.answer(o)[:3]]


@pytest.mark.parametrize("ends", ["right", "wrong"])
def test_a_piece_counts_when_its_bytes_have_been_compared(world, ends):
    """A link hands a piece out behind copies that are still under way; what they brought is looked at afterwards. The state waits for that."""
    w, o, stood = world(seconds=5.0), T.order(1, 4), []

    class Hung(dict):
        looks, off = 0, ""

        @property
        def unsure(self):
            if len(stood) == 2 and not self.off:
                Hung.looks += 1
                if Hung.looks > 20 and ends == "wrong":
                    self.off = "card 0: the bytes that came are not those that were sent"
                    return 0
                return int(Hung.looks <= 20)
            return 0

    plain = w.line._links
    w.line._links = lambda order: Hung(plain(order))
    st = types.SimpleNamespace(pos=0, sums=stood)
    if ends == "right":
        w.line.prompt(o, st, lambda p: (T.streams(o, p.piece),), lambda p: stood.append(p.piece))
        assert stood[:2] and Hung.looks > 20
        return
    with pytest.raises(L.LineFailed) as got:
        w.line.prompt(o, st, lambda p: (T.streams(o, p.piece),), lambda p: stood.append(p.piece))
    assert "the bytes that came" in str(got.value) and st.pos == 80


def test_no_more_pieces_than_allowed_are_on_their_way(world):
    Link.late = 0.02
    w, o = world(), T.order(1, 8)
    st, left = w.run(o)
    _right(o, st, left)
    assert Link.most <= 2                                    # (one that waits, and the one just put)
    Link.most, w.line.hold = 0, 0
    st, left = w.run(o2 := T.order(2, 8))
    _right(o2, st, left)
    assert Link.most == 1


def test_a_link_is_closed_behind_its_last_piece(world, monkeypatch):
    """Not at the prompt's end: another card's room may hang on it."""
    w, o, at = world(), T.order(1, 6), []
    close = Link.close
    monkeypatch.setattr(Link, "close", lambda self, *a, **k: (at.append((self.s, w.home.came is not None and len(w.behind))), close(self, *a, **k))[1])
    w.run(o)
    first = {s: n for s, n in reversed(at)}
    assert first[1] is not False and first[1] < 6 and first[4] < 6, at                         # (both links that lead away from the host, while pieces are still under way)


def test_a_prompt_nobody_waits_for_ends_between_two_steps(world, monkeypatch):
    monkeypatch.setattr(L, "ASK_S", 0.0)
    w, o = world(), T.order(1, 8)
    st = types.SimpleNamespace(pos=0, sums=[])
    with pytest.raises(L.AskerGone) as got:
        w.line.prompt(o, st, lambda p: (T.streams(o, p.piece),), gone=lambda: len(st.sums) == 3)
    assert st.pos == 120 and got.value.again and w.rest == [True, False] and w.line.links == {}
    st, left = w.run(o2 := T.order(2, 4))
    _right(o2, st, left)


def test_a_card_that_keeps_its_room_ends_the_server(world):
    """No round may follow on it: what its tables name is not there."""
    w, o = world(), T.order(1, 4)
    close = w.stages.close
    w.stages.close = lambda *a, **k: close(*a, **k)._replace(lost=(3,))
    with pytest.raises(L.CardLost) as got:
        w.run(o)
    assert "card(s) [3]" in str(got.value) and not isinstance(got.value, L.LineFailed)


def test_a_link_that_never_gets_rid_of_a_piece_does_not_hold_the_server(world):
    Link.late = 1e9
    w, o = world(seconds=0.4), T.order(1, 8)
    t0 = time.monotonic()
    with pytest.raises(L.LineFailed) as got:
        w.run(o)
    assert "on its way" in str(got.value) and time.monotonic() - t0 < 10


def test_the_wrong_piece_is_not_computed(world):
    w, o, plain = world(), T.order(1, 5), Link.get

    def other(self, piece, segment, seconds, into=None):
        p, parts, ev = plain(self, piece, segment, seconds, into)
        return (p._replace(first=p.first + 1) if piece == 2 else p), parts, ev

    Link.get = other
    try:
        with pytest.raises(L.LineFailed) as got:
            w.run(o, st := types.SimpleNamespace(pos=0, sums=[]))
    finally:
        Link.get = plain
    assert "piece 2 for segment 3 should be" in str(got.value) and st.pos <= 80


def test_nothing_of_the_line_stays_behind_a_prompt(world):
    w = world()
    before = threading.active_count()
    for n in (1, 2):
        w.run(T.order(n, 4))
    assert threading.active_count() == before and w.line.out == [] and w.line._kept == [] and w.supply.todo is None


def test_the_first_rows_of_a_piece_are_enough_to_begin(world, monkeypatch):
    """Where a link says which rows are there behind which event, the card waits for the first ones and the model gets the others' events; what goes home of the piece lies in front of them."""
    w, o, waited, given = world(), T.order(1, 3), [], []
    w.home.comes = ()
    run = w.home.run
    w.home.run = lambda seg, p, parts, supply: (given.append((p.piece, seg.first, list(w.home.comes))), setattr(w.home, "comes", ()), run(seg, p, parts, supply))[2]
    plain = Link.get
    monkeypatch.setattr(Link, "get", lambda self, *a, **k: (*plain(self, *a, **k)[:2], "last"))
    monkeypatch.setattr(Link, "rows", lambda self, k, s: [(16, f"first {k}"), (32, f"more {k}"), (40, "last")], raising=False)
    monkeypatch.setattr(Link, "done", lambda self, k, s, after=(): T.Link.done(self, k, s))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _c=None: types.SimpleNamespace(wait_event=waited.append))
    st, left = w.run(o)
    _right(o, st, left)
    assert waited == ["first 0", "first 1", "first 0", "first 2", "first 1", "first 2"] or sorted(waited) == sorted(["first 0", "first 1", "first 2"] * 2)
    assert all(some == ([] if first == 0 else [(32, f"more {k}"), (40, "last")]) for k, first, some in given)


def test_the_beat_is_told_of_a_prompt_that_breaks_off_too(world, caplog):
    """From when to when every card computed which piece, on one clock: where the pipeline stands still is read off that line."""
    caplog.set_level("INFO")
    w, o = world(), T.order(1, 3)
    st, left = w.run(o)
    said = [r.getMessage() for r in caplog.records if "s from its beginning" in r.getMessage()]
    assert len(said) == 1
    cards = dict(x.split(": ", 1) for x in said[0].split("s from its beginning: ")[1].split("; "))
    assert set(cards) == {f"card {r}" for r in range(5)}
    for r in range(5):
        spans = [x.split(" ")[-1].split("-") for x in cards[f"card {r}"].split(", ") if "-" in x]
        assert len(spans) == 3 * sum(s.rank == r for s in o.plan.cut) and all(0 <= float(a) <= float(b) for a, b in spans), cards


def test_the_state_moves_on_outside_the_pieces_memory(world):
    """What a piece is computed in goes when the prompt is through. The state and whoever writes of it outlive the prompt: whatever is allocated in there for them would hold that memory (6 GiB) until the server ends."""
    w, o, here, seen = world(), T.order(1, 3), [], []

    @contextlib.contextmanager
    def inside():
        here.append(1)
        try:
            yield
        finally:
            here.pop()

    told = lambda _p: seen.append(("told", len(here)))                                        # noqa: E731
    w.line.inside = inside
    for name in ("feed", "run", "commit", "begin"):
        setattr(w.home, name, lambda *a, _call=getattr(w.home, name), _name=name, **k: (seen.append((_name, len(here))), _call(*a, **k))[1])
    w.line.prompt(o, types.SimpleNamespace(pos=o.pieces[0][0], sums=[]), lambda p: (T.streams(o, p.piece),), told, told)
    assert {n for n, d in seen if d} == {"feed", "run", "begin"} and {n for n, d in seen if not d} == {"commit", "told"} and not here


LONG, SHORT = "0:3 3:2 4:3 0:1 2:4 0:2 1:3 0:2", "0:3 3:2 4:2 0:2 2:3 0:3 1:3 0:2"


@pytest.mark.parametrize("cut", [LONG, SHORT, "0:3 3:1 1:4 0:1 4:1 2:4 0:6"])
@pytest.mark.parametrize("places", [1, 2])
def test_the_real_cuts_with_every_lag(world, monkeypatch, cut, places):
    """The cuts the server uses, with one place a card and with two: whatever lag the plan's walk lets through, the cards do not stand still, and what comes out is right (a lag it does not is one they would stand still
    with)."""
    from flliper.srt import formhp_pd_plan as P
    from flliper.srt.formhp_pd_tools import cut_of

    monkeypatch.setattr(T.Link, "per", places), monkeypatch.setattr(host_links, "kind", Waiting)
    segs, w, prompt = cut_of(cut), world(slow=0.0004, seconds=30.0), 0
    chains, n = sum(x.rank != 0 and y.rank == 0 for x, y in zip(segs, segs[1:])), 7
    for lag in range(1 << chains):
        try:
            P.flow(segs, [[1.0] * len(segs)] * n, [0.1] * len(segs), places=places, lag=lag)
        except RuntimeError:
            assert lag and places == 1, (cut, places, lag)
            continue
        prompt += 1
        o = T.order(prompt, n, p=P.Plan(segs, 40, 0.0, {"lag": float(lag), "places": float(places)}))
        st, left = w.run(o)
        _right(o, st, left)
    assert prompt >= (1 << chains if places > 1 else 1) and w.line.count["given up"] == 0


@pytest.mark.parametrize("exc, again", [(TimeoutError("not after 60 s"), True), (RuntimeError("WRONG SUM"), False), (RuntimeError("CUDA error: an illegal memory access was encountered"), False), (OSError(5, "read error"), False)])
def test_whoever_was_too_slow_once_is_asked_again(exc, again):
    """This prompt goes another way, the next one may be tried. An error of any other kind is a defect."""
    host = types.SimpleNamespace(stages=types.SimpleNamespace(check=lambda: None), order=types.SimpleNamespace(prompt=3))
    card = types.SimpleNamespace(noted=lambda: None, service=types.SimpleNamespace(_wrong=lambda _n: None, rank=1, board=None), lost=False, off=None, at="piece 0", order=host.order, cut=())
    got = L.Line._why(host, exc)
    assert (got.again, got.oom) == (again, False) and S._Prompt._why(card, exc).again is again
