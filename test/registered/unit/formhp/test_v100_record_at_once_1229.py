# SPDX-License-Identifier: Apache-2.0
"""What a table record costs a V100 whose rows are the checkpoint's bytes (GGUF, EXL3), and that it says what it said before.

Between two rounds a V100 writes down who comes and who goes; the 5090 stands in layer 0 of the next round until it has. On the device that was 1.3 ms a record while code was written (a 3080: 0.1 ms), most of it
words to the card one after the other: its map read back twice, two copies that were waited for, one more for every layer, an event for everybody who leaves. Now a record is one copy a table, behind the caller,
and one event for all who leave (every other form as it was measured). Two cards hear the same records here, one goes the new way and its twin the way before (``FLLIPER_FORMHP_V100_ROWS_AT_ONCE=0``); and who lies in a wrong row has to be named by both."""
from __future__ import annotations

import contextlib
import os
from types import SimpleNamespace as NS

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import formhp_pin_fallback as PF  # noqa: E402
from flliper.srt.layers.moe import formhp_arena_1cat_raw as RAW  # noqa: E402
from flliper.srt.layers.moe import formhp_control as FC  # noqa: E402
from flliper.srt.layers.moe import formhp_onecat_tier as OT  # noqa: E402
from flliper.srt.layers.moe import formhp_tier_map as TM  # noqa: E402
from flliper.srt.layers.moe import formhp_v100_copies as VC  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=25, suite="base-a-test-cpu")
ENV = "FLLIPER_FORMHP_V100_ROWS_AT_ONCE"
FORMS = ("gguf", "exl3")
HOST, P1, CPU, MINE, LAYERS, EXPERTS, HOMES = 0, 1, 3, 4, 12, 96, 7
CAP = {l: 10 + l % 3 for l in range(LAYERS)}


class Lib:
    """A V100's experts as its arena asks for them; with ``memory`` a row has some only while somebody lives in it."""

    def __init__(self, memory, fmt):
        self.dev, self.H, self.I, self.E, self.fmt, self.selection, self.ckpt = torch.device("cpu"), 1, 1, EXPERTS, fmt, None, None
        self.layers, self.li, self.cap, self.gone = list(range(LAYERS)), {l: l for l in range(LAYERS)}, dict(CAP), []
        self.experts = {l: list(range(HOMES)) for l in self.layers}
        self.g2l = torch.full((LAYERS, EXPERTS), -1, dtype=torch.int32)
        self.g2l[:, :HOMES] = torch.arange(HOMES, dtype=torch.int32)
        if memory:
            self.claim_slot = lambda l, r: None
            self.release_slot = lambda l, r: self.gone.append((l, r))
            self.release_slots = self._release

    def _release(self, l, rows, fence=None):
        if fence is not None:
            fence.synchronize()
        self.gone += [(l, r) for r in rows]

    def read_slot(self, l, r):
        return {}


class Card:
    """The card's side of the records: the arena, the hook, both tables, its map."""

    def __init__(self, memory=False, fmt="gguf"):
        self.lib = Lib(memory, fmt)
        self.ing = RAW.V100RawIngest(self.lib, log=None)
        tier = torch.full((LAYERS, EXPERTS), CPU, dtype=torch.uint8)
        tier[:, :HOMES] = MINE
        slot = torch.full((LAYERS, EXPERTS), -1, dtype=torch.int16)
        slot[:, :HOMES] = torch.arange(HOMES, dtype=torch.int16)
        row = torch.where(tier == CPU, torch.arange(EXPERTS, dtype=torch.int32), torch.tensor(-1, dtype=torch.int32))
        self.map, self.seq, self.said = TM.ExpertTierMap(tier, slot, row, device="cpu", n_peers=4), 0, []
        self.data = NS(io=NS(ing=self.ing), commit=self.commit)
        self.pass_ = OT.OneCatTierExperts(self.lib, decode_max_tokens=8)
        self.hooks = OT.OneCatCommitHooks(self.data, self.pass_, self.map, MINE, log=self.said.append)

    def commit(self, cells, job):
        """The record brings the bytes of those who do not lie here yet (``PeerSwapData.commit``)."""
        for l, e, _t, r, _c in np.asarray(cells).tolist():
            if self.ing.local_of(l, e) is not None:
                raise FC.FormhpControlError(f"layer {l} expert {e}: no DOWN slot carries its bytes")
            self.ing.land_from(l, e, lambda _f: None, slot=r)

    def record(self, rows):
        cells = np.asarray(rows, np.int32).reshape(-1, 5)
        self.seq += 1
        got = self.hooks.pre_commit(self.seq, cells, 50 + self.seq)
        if got is None:
            FC.apply_cells(self.map, cells)
            self.hooks.post_cells(self.seq, cells, 50 + self.seq)
        return got

    def load(self, l, e, r):
        """The lane brings a copy, its record comes later."""
        self.ing.land_from(l, e, lambda _f: None, slot=r)
        self.data.__dict__.setdefault("_shadow", {})[(l, e)] = r
        self.data.__dict__.setdefault("_shadow_at", {})[(l, r)] = e

    def all(self):
        """Everything a record writes."""
        return dict(g2l=self.lib.g2l.tolist(), ids={l: t.tolist() for l, t in self.pass_._id_table.items()}, owner={l: o.tolist() for l, o in self.ing.owner.items()},
                    state={l: s.tolist() for l, s in self.ing.state.items()}, experts={l: list(e) for l, e in self.lib.experts.items()}, stats=dict(self.hooks.stats),
                    given=self.ing.stats["release"], gone=sorted(self.lib.gone), written=self.ing._g2l_host.tolist(),
                    book=(dict(self.data.__dict__.get("_shadow", {})), dict(self.data.__dict__.get("_shadow_at", {}))))


@pytest.fixture(autouse=True)
def small(monkeypatch):
    monkeypatch.setattr(RAW, "make_codec", lambda *_a: NS(nbytes=1))


@pytest.fixture
def both(monkeypatch):
    def do(cards, fn):
        out = []
        for card, way in zip(cards, "10"):
            monkeypatch.setenv(ENV, way)
            out.append(fn(card))
        assert out[0] == out[1], "the two ways answer differently"
        return out[0]

    return do


class Book:
    """The host's own tables of this card, and records as an exchange sends them: several experts of many layers, most cells are other cards'."""

    def __init__(self, seed):
        self.rng, self.at = np.random.default_rng(seed), {(l, r): r for l in range(LAYERS) for r in range(HOMES)}

    def record(self):
        """-> (loads in front of it, its cells)"""
        rng, cells, loads = self.rng, [], []
        for l in rng.permutation(LAYERS)[:int(rng.integers(1, 9))].tolist():
            here = {r: e for (k, r), e in self.at.items() if k == l}
            free, away = [r for r in range(CAP[l]) if r not in here], [e for e in range(EXPERTS) if e not in here.values()]
            new = rng.choice(away, 6, replace=False).tolist()
            for r in rng.permutation(free)[:int(rng.integers(0, 4))].tolist():
                e = new.pop()
                if rng.random() < 0.7:                                               # (.. or the record itself brings him)
                    loads.append((l, e, r))
                cells.append((l, e, MINE, r, -1))
                self.at[(l, r)] = e
            for r in rng.permutation(sorted(here))[:int(rng.integers(0, 4))].tolist():
                e = self.at.pop((l, r))
                cells.append((l, e, *((HOST, 60, -1) if rng.random() < 0.5 else (CPU, -1, e))))
            cells += [(l, new.pop(), P1, 20, -1) for _ in range(int(rng.integers(0, 3)))]
        return loads, [cells[i] for i in rng.permutation(len(cells))]


@pytest.mark.parametrize("memory", [False, True], ids=["rows that stay", "rows whose memory goes"])
@pytest.mark.parametrize("seed, fmt", [(n, FORMS[n % 2]) for n in range(4)])
def test_everything_a_record_writes_is_what_the_way_before_writes(both, seed, fmt, memory):
    cards, book, most = (Card(memory, fmt), Card(memory, fmt)), Book(seed), 0
    for n in range(80):
        loads, cells = book.record()
        for x in loads:
            both(cards, lambda c: c.load(*x))
        if not cells:
            continue
        assert both(cards, lambda c: c.record(cells)) is None
        a, b = (c.all() for c in cards)
        assert a == b, f"record {n}: {[k for k in a if a[k] != b[k]]}"
        g, ids, homes = np.array(a["g2l"]), a["ids"], {(l, r): e for l in range(LAYERS) for r, e in enumerate(a["owner"][l]) if e >= 0}
        assert homes == book.at and g.tolist() == a["written"]                                     # .. and what the host's own book says
        assert {(int(l), int(g[l, e])): int(e) for l, e in zip(*np.nonzero(g >= 0))} == book.at and all(ids[l][r] == e for (l, r), e in book.at.items())
        most = max(most, sum(1 for _l, _e, t, _r, _c in cells if t != MINE))
    assert most >= 8 and a["stats"]["released"] > 100 and a["stats"]["committed_in"] > 20 and not cards[0].said


MANY = [(2, 40, MINE, 7, -1), (2, 41, MINE, 8, -1), (2, 3, HOST, 60, -1), (5, 50, MINE, 7, -1), (5, 1, CPU, -1, 1), (5, 2, CPU, -1, 2), (9, 30, MINE, 8, -1), (9, 60, P1, 20, -1)]


def _swap(c, l, a, b):
    own = c.ing.owner[l]
    own[a], own[b] = int(own[b]), int(own[a])


def _wrong(monkeypatch, spoil, fmt="gguf"):
    """A record of several experts in three layers; ``spoil(card)`` once everything is written, in front of the look at the rows. -> what is said, the same on both ways"""
    got = []
    for way in "10":
        c, mended = Card(fmt=fmt), []
        was = c.pass_.refresh_ids
        with monkeypatch.context() as m:
            m.setenv(ENV, way)
            m.setattr(VC, "mend", lambda _h, why, **_k: mended.append(why))
            m.setattr(c.pass_, "refresh_ids", lambda *a: (was(*a), spoil(c))[0])
            try:
                said = c.record(MANY)
            except OT.OneCatTierError as exc:
                said = str(exc)
        got.append((said, c.said, mended, c.hooks.stats.get("missing", 0)))
    assert got[0] == got[1], "one way sees what the other does not"
    return got[0]


@pytest.mark.parametrize("fmt", FORMS)
def test_a_record_of_many_with_everybody_in_his_row_is_quiet(monkeypatch, fmt):
    assert _wrong(monkeypatch, lambda c: None, fmt) == (None, [], [], 0)


@pytest.mark.parametrize("l, a, b, who", [(2, 7, 8, "2 expert(s) to rows of this card without their bytes: (2, 40) -> row 7, lies in 8, (2, 41) -> row 8, lies in 7"),
                                          (5, 7, 4, "1 expert(s) to rows of this card without their bytes: (5, 50) -> row 7, lies in 4"),
                                          (9, 8, 0, "1 expert(s) to rows of this card without their bytes: (9, 30) -> row 8, lies in 0")])
def test_an_expert_the_record_brings_and_who_lies_in_somebody_elses_row_ends_it(monkeypatch, l, a, b, who):
    for fmt in FORMS:
        said, _log, mended, _n = _wrong(monkeypatch, lambda c: _swap(c, l, a, b), fmt)
        assert who in said and not mended


@pytest.mark.parametrize("fmt", FORMS)
def test_two_who_live_here_and_lie_in_each_others_rows_are_named_and_read_again(monkeypatch, fmt):
    said, log, mended, n = _wrong(monkeypatch, lambda c: (_swap(c, 9, 0, 6), _swap(c, 5, 3, 5)), fmt)
    assert said is None and mended == ["record 1"] and n == 4
    assert "(5, 3) -> row 3, lies in 5, (5, 5) -> row 5, lies in 3, (9, 0) -> row 0, lies in 6, (9, 6) -> row 6, lies in 0" in log[0]


def test_copies_in_each_others_rows_before_the_record_comes(monkeypatch):
    """Two copies the lane has put into each other's rows: the record names the rows they should lie in. Their bytes do not come with it, so it is refused whole and nothing is written, on both ways."""
    monkeypatch.setattr(VC, "bring", lambda *_a: False)
    got = []
    for way in "10":
        monkeypatch.setenv(ENV, way)
        c = Card()
        c.load(2, 40, 8), c.load(2, 41, 7), c.load(5, 50, 7), c.load(9, 30, 8)
        was = c.all()
        got.append(c.record(MANY))
        assert c.all() == {**was, "stats": {**was["stats"], "refused": 1}}
    assert got[0] == got[1] and "layer 2 expert 40: no DOWN slot carries its bytes" in got[0][0]


def test_where_everybody_lies_is_what_the_loop_says():
    """:func:`formhp_v100_copies.places`: every state a row can have, rows without a name, an expert in two rows (the last counts), layers that are not on the card."""
    for seed in range(60):
        rng = np.random.default_rng(seed)
        ing = NS(owner={}, state={})
        for l in rng.choice(20, 6, replace=False).tolist():
            n = int(rng.integers(1, 30))
            ing.owner[l], ing.state[l] = rng.integers(-1, EXPERTS, n).astype(np.int32), rng.integers(0, 5, n).astype(np.int8)
        ls = rng.permutation(20)[:int(rng.integers(0, 21))].tolist()
        want = np.full((len(ls), EXPERTS), -1, np.int32)
        for i, l in enumerate(ls):
            for r, e in enumerate(ing.owner[l].tolist() if l in ing.owner else ()):
                if e >= 0 and int(ing.state[l][r]) != VC.FREE:
                    want[i, e] = r
        got = VC.places(ing, ls, EXPERTS)
        assert got.dtype == np.int32 and np.array_equal(got, want)


# ---- the words to the card --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("fmt", FORMS)
def test_a_record_is_one_copy_a_table_and_the_map_is_not_read_off_the_card(monkeypatch, fmt):
    monkeypatch.setenv(ENV, "1")
    c, n, copy, cells = Card(fmt=fmt), [], torch.Tensor.copy_, np.asarray(MANY, np.int32)
    c.load(2, 40, 7), c.load(2, 41, 8), c.load(5, 50, 7), c.load(9, 30, 8)

    def step(fn):
        with monkeypatch.context() as m:
            m.setattr(torch.Tensor, "copy_", lambda self, *a, **k: (n.append(int(self.numel())), copy(self, *a, **k))[1])
            m.setattr(c.map, "tier_of", NS(detach=lambda: pytest.fail("the map is read off the card")))
            fn()

    step(lambda: c.hooks.pre_commit(1, cells, 7))
    assert n == []
    FC.apply_cells(c.map, cells)
    step(lambda: c.hooks.post_cells(1, cells, 7))
    assert n == [8 * EXPERTS, sum(CAP[l] for l in range(2, 10))]                                    # layers 2 to 9 of either table


def test_the_copy_is_out_of_page_locked_memory_and_waited_for_where_there_is_none(monkeypatch):
    """CUDA promises nothing about pageable memory behind a copy that is not waited for (:func:`formhp_pin_fallback.pinned`)."""
    rows, got = np.arange(12, dtype=np.int32).reshape(3, 4), []
    card = NS(is_cuda=True, copy_=lambda t, non_blocking: got.append((t, non_blocking)))
    monkeypatch.setattr(PF, "pin_or_pageable", lambda t, where: t.clone())
    VC.onto_card(card, rows)
    rows[:] = -7                                                                                   # (the books go on at once)
    assert got[0][1] is True and got[0][0].tolist() == np.arange(12).reshape(3, 4).tolist()
    monkeypatch.setattr(PF, "pin_or_pageable", lambda t, where: t)
    VC.onto_card(card, rows)
    assert got[1][1] is False and got[1][0].tolist() == rows.tolist()


def test_another_form_of_experts_goes_as_it_was_measured(monkeypatch):
    """Rows a card makes of the checkpoint's bytes: the same tables behind the same record, by a copy a layer, an event an expert and the card's own map."""
    monkeypatch.setenv(ENV, "1")
    new, was, one, read = Card(), Card(fmt="int4"), [], []
    detach = torch.Tensor.detach
    monkeypatch.setattr(new.ing, "release", lambda *a, **k: pytest.fail("one after the other"))
    monkeypatch.setattr(was.ing, "release", lambda *a, _was=was.ing.release, **k: (one.append(a), _was(*a, **k))[1])
    for c in (new, was):
        c.load(2, 40, 7), c.load(2, 41, 8), c.load(5, 50, 7), c.load(9, 30, 8)
        with monkeypatch.context() as m:
            m.setattr(torch.Tensor, "detach", lambda self: (read.append(self is c.map.tier_of), detach(self))[1])
            assert c.record(MANY) is None
        assert any(read) == (c is was)
        read.clear()
    assert one == [(2, 3), (5, 1), (5, 2)] and was.ing.onto_card is None and was.all() == new.all()


class _Mark:
    all = []

    def __init__(self):
        self.on, self.waited = None, 0
        _Mark.all.append(self)

    def record(self, st):
        self.on = st

    def synchronize(self):
        self.waited += 1

    def query(self):
        return False


@pytest.mark.parametrize("memory", [False, True], ids=["rows that stay", "rows whose memory goes"])
def test_one_event_stands_behind_everybody_who_leaves(monkeypatch, memory):
    """The next load into a row a record has given up waits for it; the row's memory does not go before it, nor before a copy out of the row is through."""
    monkeypatch.setattr(torch.cuda, "Event", _Mark)
    monkeypatch.setattr(torch.cuda, "stream", lambda *_a: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *_a: "rounds")
    monkeypatch.setenv(ENV, "1")
    _Mark.all = []
    c = Card(memory)
    c.ing.dev, out, who, tier = torch.device("cuda", 0), _Mark(), [(2, 3), (5, 1), (5, 2), (9, 6)], c.map.tier_of.numpy().copy()
    c.ing.reading(5, 1, out)
    for l, e in who:
        tier[l, e] = HOST
    c.ing.sync_g2l([2, 5, 9], tier, MINE, stream="rounds")
    c.ing.release_all(who, stream="rounds")
    ev, = [m for m in _Mark.all if m is not out]
    assert ev.on == "rounds" and all(c.ing._fence[k] is ev for k in who) and set(c.ing._fence) == set(who)
    assert all(int(c.ing.state[l][r]) == RAW.FREE and int(c.ing.owner[l][r]) == -1 for l, r in who) and c.ing.stats["release"] == 4
    assert c.lib.experts[2] == [0, 1, 2, -1, 4, 5, 6] and c.lib.experts[9] == [0, 1, 2, 3, 4, 5]
    assert (out.waited, ev.waited, sorted(c.lib.gone)) == ((1, 3, who) if memory else (0, 0, []))   # (three layers: each asks for the memory of its own rows)


def test_nobody_of_a_layer_leaves_when_one_of_them_does_not_lie_there():
    c = Card()
    was = c.all()
    with pytest.raises(RAW.V100IngestError, match="layer 5 expert 77: not held"):
        c.ing.release_many(5, [1, 77])
    assert c.all() == was
    c.ing.release_all([])
    assert c.all() == was


def test_the_tables_of_all_layers_lie_in_one_piece_and_each_keeps_its_place(monkeypatch):
    monkeypatch.setenv(ENV, "1")
    lib = NS(experts={7: [3, 1], 2: [5], 30: []}, dev=torch.device("cpu"), cap={7: 4, 2: 1, 30: 2}, fmt="gguf")
    ad = OT.OneCatTierExperts(lib, decode_max_tokens=8)
    assert ad._ids.tolist() == [5, 3, 1, -1, -1, -1, -1] and list(ad._id_table) == [2, 7, 30]
    base = ad._ids.data_ptr()
    assert [(t.data_ptr() - base) // 4 for t in ad._id_table.values()] == [0, 1, 5]
    ad.refresh_ids([30, 2], {30: np.array([9, -1], np.int32), 2: np.array([6], np.int32), 7: np.array([0, 0], np.int32)})
    assert {l: t.tolist() for l, t in ad._id_table.items()} == {2: [6], 7: [3, 1, -1, -1], 30: [9, -1]}, "a layer the record does not name stays as it was"
    assert ad.ids_of(7, torch.tensor([[1, 0, -1]])).tolist() == [[1, 3, -1]]
    assert OT.OneCatTierExperts(NS(experts={}, dev=torch.device("cpu")), decode_max_tokens=8)._id_table == {}
