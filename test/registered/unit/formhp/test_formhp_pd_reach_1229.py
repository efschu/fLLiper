# SPDX-License-Identifier: Apache-2.0
"""FORMHP-PD-LINK over the arenas as the start opens them: ``formhp_card_paths.open_paths`` itself on five ranks, with the V100s' arenas open to the main card or not and with their landing areas, whose places it counts among
their layers. What a process takes for another card's memory has to be that memory, whatever else stands in the tables beside it."""
import ctypes
import threading
from types import SimpleNamespace as NS

import pytest
import torch
import test_formhp_pd_link_1228 as LT
from test_formhp_card_direct_1228 import CD, CPU, L as LAYERS, _any_rate, _at, _cards, _open  # noqa: F401
from test_formhp_pd_link_1228 import Slow, small  # noqa: F401

from flliper.srt import formhp_pd_link as L
from flliper.srt import formhp_pd_room as R
from flliper.srt import formhp_pd_tools as TOOLS
from flliper.srt.formhp_pd_plan import Segment
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

RANKS = [1, 2, 3, 4]


def neighbours(rank, paths, libs, monkeypatch):
    """What every process hands to its station: the program's own function over what the start has left in that process."""
    from flliper.srt import formhp_pf2b_boot as boot
    from flliper.srt.layers.moe import formhp_bufswap_peer as BP
    from flliper.srt.layers.moe import formhp_lent_stage as LS

    with monkeypatch.context() as mp:
        mp.setattr(boot, "host_cascade", lambda: NS(mailbox=NS(bar=NS(paths=paths))))
        mp.setattr(BP, "card_paths", lambda _data: paths), mp.setitem(LS.HERE, "data", None), mp.setitem(LS.HERE, "mods", libs.get(rank))
        return TOOLS._neighbours(rank)


@pytest.fixture
def started(monkeypatch, _any_rate):  # noqa: F811
    """``started(open)`` -> ([a station of every card], {card: {layer: its arena}}, [the paths of every rank]); ``open``: the main card maps the V100s' arenas."""
    made = []

    def make(whole):
        monkeypatch.setenv(CD.ENV_ARENA, str(int(whole)))
        paths, libs, _w = _open(monkeypatch)
        for p in paths:                                      # (this machine's copies have whatever pace they have: the pairs are the start's, their rates the cards')
            p.gbps, p.writes = dict.fromkeys(p.gbps, 12.4), dict.fromkeys(p.writes, 12.0)
        board = torch.zeros(L.Board.nbytes(5, 8, L.RAM_PLACES) + 4096, dtype=torch.uint8)
        board = board[-int(board.data_ptr()) % 4096:]
        for r in range(5):
            near, own, ranks = neighbours(r, paths[r], libs, monkeypatch)
            assert near is paths[r] and ranks == RANKS and sorted(own) == (list(range(LAYERS)) if r else [])
            st, word = Slow(r, 0.0), (ctypes.c_int * 1)()
            s = L.Station(L.Board(board, (5, 8, L.RAM_PLACES) if not r else None), r, L.card_reach(near, own, ranks), L.ways(near, ranks), st, st.copy, ctypes.addressof(word))
            s.word_ = word
            made.append(s)
        return made[-5:], {r: {l: m._formhp_direct_arena for l, m in lib.items()} for r, lib in libs.items() if r}, paths

    yield make
    for s in made:
        s.stop = True


@pytest.mark.parametrize("whole", [True, False])
def test_a_card_finds_another_ones_bytes_where_that_one_says_they_are(started, whole):
    """MUTANT (every entry of the tables is a range of the arena): a V100 shows its layers, the main card has the places of the landing area in front of them, and the first piece that goes there ends the pipeline."""
    stations, arenas, paths = started(whole)
    said = L.unseen(stations[0].table, 5)
    assert (said == "") is whole and (whole or "card(s) [3, 4]" in said and "cards [1, 2]" in said and "slower" in said)
    places = [l for l in paths[0].layouts[2] if l < 0]
    assert len(places) == LAYERS * paths[0].station.geo.n and all(l >= 0 for p in paths[1:] for some in p.layouts.values() for l in some), "the tables are not the start's"
    sees = {(r, o) for r in range(5) for o in stations[r].reach.far if stations[r].reach.far[o]}
    assert ({(0, 3), (0, 4)} <= sees) is whole and {(0, 1), (0, 2), (3, 1), (3, 4), (4, 3)} <= sees
    asked = {pair for s in stations for pair in s.table.reads | s.table.writes if pair[1]}
    assert asked <= sees and ({(0, 3), (0, 4)} <= asked) is whole                              # (whoever is to copy there has the way)
    for r, o in sorted(sees):
        reach = stations[r].reach
        assert len(reach.far[o]) == LAYERS
        for l, a in arenas[o].items():
            at, size = int(a.handle[0]), int(a.handle[2])
            for off, n in ((0, 64), (size // 2, 4096), (size - 100, 100), (0, size)):
                assert reach.runs(o, at + off, n) == [(at + off, n)], (r, o, l)                # (one process here: the same address)
        with pytest.raises(RuntimeError, match="not in this card's reach"):
            reach.runs(o, 4096, 64)


def test_a_piece_may_lie_over_the_border_of_two_layers_of_a_v100(started):
    stations, arenas, _p = started(True)
    a, b = arenas[3][0], arenas[3][1]
    end = int(a.handle[0]) + int(a.handle[2])
    assert end == int(b.handle[0]) and stations[0].reach.runs(3, end - 300, 1000) == [(end - 300, 300), (end, 700)]


class Card:
    """A card of ``test_formhp_pd_link_1228.drive``, its places in its arena: a V100's over a border of two layers."""

    def __init__(self, station, arenas):
        self.station, self.streams, self.c = station, station.streams, station.card
        self.t = torch.zeros(4, dtype=torch.uint8)
        self.arenas = arenas.get(self.c)
        self.odd = bool(self.c)                              # (a few rows of every piece it makes in memory nobody else sees)

    def room(self, cut, k=1):
        if not self.c:
            return None
        at, size = ([int(a.handle[i]) for a in self.arenas.values()] for i in (0, 2))
        n = min(size[0], 352 << 10)
        some = [_at(at[1] - n // 2 - 1024, n), _at(at[2] - n // 2 - 1024, n)] if self.c >= 3 else [_at(at[0], n), _at(at[1], n)]
        win = self.win = L.window_bytes(NS(cut=cut), self.c, self.station.table)
        first = at[2] + (n if self.c >= 3 else 0)
        assert first + win <= at[2] + size[2]
        return {"streams": some[:k], **({"window": _at(first, win)} if win else {})}


def through(stations, arenas, cut):
    """-> (the cards, what is left at home, who failed and why, the hand-overs)"""
    segments, got, errors = [Segment(s.rank, s.first, s.end) for s in TOOLS.cut_of(cut)], {}, []

    def body(card):
        try:
            got[card.c] = LT.drive(card, segments, 1, 4, places=2)
        except BaseException as exc:  # noqa: BLE001
            errors.append((card.c, f"{type(exc).__name__}: {exc}"))

    cards = [Card(s, arenas) for s in stations]
    ts = [threading.Thread(target=body, args=(c,)) for c in cards]
    [t.start() for t in ts], [t.join(60) for t in ts]
    assert not any(t.is_alive() for t in ts), errors
    return cards, got, errors, segments


@pytest.mark.parametrize("whole", [True, False])
@pytest.mark.parametrize("cut", ["0:3 2:3 4:2 0:1 3:3 0:3 1:4 0:1", "0:3 3:2 4:3 0:1 2:4 0:2 1:3 0:2", "0:3 1:3 3:2 0:1 4:3 2:3 0:5"])
def test_pieces_go_through_every_card_over_what_the_start_has_opened(started, small, cut, whole, caplog):  # noqa: F811
    """Bytes of its own for every piece, computed by every card in its place; what comes home is right. The cuts are the ones prompts are sent through."""
    stations, arenas, _p = started(whole)
    with caplog.at_level("INFO"):
        cards, got, errors, segments = through(stations, arenas, cut)
    assert not errors, errors
    LT.right(got[0], segments, 1, 4)
    ways = dict(zip(((a.rank, b.rank) for a, b in zip(segments, segments[1:])), stations[0].table.of([(a.rank, b.rank) for a, b in zip(segments, segments[1:])], range(5))))
    for (a, b), (way, w) in ways.items():
        if whole:
            assert way != L.RAM, (a, b)                      # (from card to card, every one of them)
        if way == L.RAM:
            continue
        assert w <= 0 or cards[w].win > 0, (a, b, w)         # (whose window a hand-over goes through, his room has one: now a V100's, too)
        assert stations[0].table.name(NS(src=a, dst=b, way=way)) == ("nvidia" if {a, b} == {3, 4} else "barlink"), (a, b)
    said = "\n".join(caplog.messages)                        # (every card says which way its pieces went, and that both ends of every copy were compared)
    assert all(f"{a.rank} -> {b.rank} (" in said and f"from card {a.rank} 4 packets, both ends of all" in said for a, b in zip(segments, segments[1:]))
    if whole:
        assert any(w in (3, 4) for _way, w in ways.values())


def test_a_window_in_a_v100s_room_is_named(started, small, caplog):  # noqa: F811
    """A few rows of a card's own making go beside a pull through a window: now that the main card sees the V100s, through their own."""
    stations, arenas, _p = started(True)
    with caplog.at_level("INFO"):
        _c, _g, errors, _s = through(stations, arenas, "0:3 1:3 4:2 0:1 3:3 0:8")
    assert not errors, errors
    named = [m for m in caplog.messages if "places of the window in card" in m]
    assert any("in card 4's room" in m for m in named), named


@pytest.mark.parametrize("which", [0, 1])
def test_one_half_of_a_copy_that_lands_elsewhere_is_seen(started, small, which):  # noqa: F811
    """A copy over the border of two layers of a V100 goes in two halves, each by an address of its own. MUTANT (its last bytes alone are compared): the first half may lie anywhere, and the next card computes with it."""
    stations, arenas, _p = started(True)
    border, copy, hit = {int(a.handle[0]) for a in arenas[3].values()}, stations[0].copy, []

    def wrong(to, at, n):
        if n > L.SEAM and (to if which else to + n) in border and not hit:
            hit.append(n)
        else:
            copy(to, at, n)

    stations[0].copy = wrong
    _cards_, got, errors, _s = through(stations, arenas, "0:3 3:2 4:3 0:1 2:4 0:2 1:3 0:2")
    assert hit and 0 not in got and errors and all("other bytes" in why for _c, why in errors), errors


def test_the_guests_places_are_as_large_as_an_expert_of_the_arena(started, monkeypatch):
    """``formhp_pd_room._guests`` asks the same tables what an expert of a card's layers takes."""
    from flliper.srt.distributed.device_communicators import barlink_bar1 as bb

    _s, _a, paths = started(True)
    monkeypatch.setattr(R, "row_fields", lambda: ("w13", "w2")), monkeypatch.setattr(bb, "_Cuda", lambda: NS(memcpy_async=None)), monkeypatch.setattr(R, "words_path", lambda: "/tmp/words-reach")
    monkeypatch.setattr(torch.cuda, "Stream", lambda _d: NS(cuda_stream=0, synchronize=lambda: None))
    g = R._guests(NS(mailbox=NS(bar=NS(paths=paths[0], layouts={0: {}, 1: {}}))), CPU, 5)
    for card in RANKS:
        assert sorted(g.layers(card)) == list(range(LAYERS)) and g.reaches(card)
        per = {sum(g.fields(card, l).values()) for l in g.layers(card)}
        assert per == {sum(int(paths[0].layouts[card - 1][0][f][0]) for f in ("w13", "w2"))}
