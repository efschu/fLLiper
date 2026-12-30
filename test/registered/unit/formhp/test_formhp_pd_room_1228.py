# SPDX-License-Identifier: Apache-2.0
"""FORMHP-PD, the room of a stage on a partner card (formhp_pd_room): the experts of the last layers make room for a prompt and are all home again behind it, whatever happens in between. CPU: arenas in host memory
as a card's process has them, a checkpoint of the model's names on a disk, the card's real books."""

import itertools
import os
import threading
import time
from types import SimpleNamespace as NS

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest
import torch
from safetensors.torch import save_file
from test_formhp_vramledger_1029 import FakeMem, _booking, _store  # noqa: F401  (the real books over a card that is not there)

from flliper.srt import formhp_pd_room as R
from flliper.srt import formhp_vram_ledger as vl
from flliper.srt.expfmt.kernel_impl import exl3_arena as XA
from flliper.srt.formhp_pd_plan import Plan, Segment
from flliper.srt.layers.moe import formhp_bufswap_lanes as LN
from flliper.srt.layers.moe import formhp_card_paths as CP
from flliper.srt.layers.moe import formhp_lent_stage as LS
from flliper.srt.layers.moe import formhp_swap_direct as sd
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

H, I, K, E, L, MINE = 256, 128, 2.5, 12, 10, 1
GRANULE, KIB = 64 << 10, 1 << 10
SHAPES = XA.field_shapes(H, I, K, K, 2)
LENT = {0: 3, 9: 3}                                          # {layer: lent rows}, one in a layer below, one in a layer that gives way first
PLAN = Plan((Segment(0, 0, 2), Segment(1, 2, 3), Segment(0, 3, 4)), 1024)


@pytest.fixture(scope="module")
def ckpt(tmp_path_factory):
    """(dir, {(layer, expert): {field: bytes}}): two files, the names of DeepSeek-V4.1."""
    d, g, rows = tmp_path_factory.mktemp("ckpt"), torch.Generator().manual_seed(7), {}
    files = [{}, {}]
    for l, e in itertools.product(range(L), range(E)):
        t = {f: torch.randint(0, 256, (int(np.prod(s)) * torch.empty((), dtype=dt).element_size(),), generator=g, dtype=torch.uint8) for f, (s, dt) in SHAPES.items()}
        rows[(l, e)] = t
        half = lambda f, k: t[f].view(2, -1)[k].clone()  # noqa: E731
        for w, k in (("w1", 0), ("w3", 1)):
            files[l % 2].update({f"layers.{l}.ffn.experts.{e}.{w}.trellis": half("w13", k), f"layers.{l}.ffn.experts.{e}.{w}.suh": half("su13", k), f"layers.{l}.ffn.experts.{e}.{w}.svh": half("sv13", k)})
        files[l % 2].update({f"layers.{l}.ffn.experts.{e}.w2.trellis": t["w2"].clone(), f"layers.{l}.ffn.experts.{e}.w2.suh": t["su2"].clone(), f"layers.{l}.ffn.experts.{e}.w2.svh": t["sv2"].clone()})
    for i, f in enumerate(files):
        save_file(f, str(d / f"model-{i}.safetensors"))
    return str(d), rows


class Board:
    def __init__(self):
        self.cmds = []

    def head(self, seat):
        return len(self.cmds)

    def read(self, seat, q):
        return self.cmds[q - 1]


class Rig:
    """One partner card. ``lives[layer]`` = {row: expert}; every layer has at least one row nobody lives in. ``shapes(layer)`` = {field: (its shape, dtype)} of a row there."""

    def __init__(self, ckpt, *, v100=False, lent=LENT, threads=3, monkeypatch, shapes=lambda l: SHAPES):
        folder, self.bytes = ckpt
        self.fields = tuple(shapes(0))
        monkeypatch.setattr(sd, "_field_params", lambda: tuple((f, f) for f in self.fields))                        # (the format of the experts, without a boot)
        n = {l: 5 + l % 3 for l in range(L)}
        self.rows = {l: n[l] + 1 + lent.get(l, 0) for l in range(L)}
        size = 64 * GRANULE * L
        raw = torch.zeros(size + GRANULE, dtype=torch.uint8)
        base, at = -(-int(raw.data_ptr()) // GRANULE) * GRANULE, [0]
        self.raw = raw

        def alloc(want):
            full, off = -(-want // GRANULE) * GRANULE, base + at[0] - int(raw.data_ptr())
            at[0] += full
            return (base + at[0] - full, 0, full), raw[off: off + full]

        specs = lambda l: [(f, (self.rows[l], *s), dt) for f, (s, dt) in shapes(l).items()]  # noqa: E731
        self.mods = CP.born_library(range(L), specs, world=5, alloc=alloc)
        g = torch.Generator().manual_seed(3)
        raw.copy_(torch.randint(0, 256, raw.shape, generator=g, dtype=torch.uint8))
        self.lives = {l: {r: int(e) for r, e in enumerate(torch.randperm(E, generator=g)[: n[l]].tolist())} for l in range(L)}
        self.layers = {l: R.Layer(l, int(m._formhp_direct_arena.handle[0]), int(m._formhp_direct_arena.handle[2]), dict(m._formhp_direct_arena.layout.fields)) for l, m in self.mods.items()}
        for l, some in self.lives.items():
            for r, e in some.items():
                for f in self.fields:
                    self.row(l, r, f).copy_(self.bytes[(l, e)][f])
        self.T, self.S = torch.full((L, E), 3), torch.full((L, E), -1)
        for l, some in self.lives.items():
            for r, e in some.items():
                self.T[l, e], self.S[l, e] = MINE, r
        self.board = Board()
        self.lane = NS(inflight=[], next_seq=1, board=self.board, seat=0, hold=None)
        self.data = NS(_shadow={}, _shadow_at={}, _bytes=None)
        self.ing = None
        if v100:
            state = {l: np.array([2 if r in self.lives[l] else 0 for r in range(self.rows[l])], np.int8) for l in range(L)}
            self.ing = NS(state=state, x=NS(vmm=None))
            self.data._bytes = Look()
        tails = {l: (self.rows[l] - k, k) for l, k in lent.items()}
        self.lock = threading.Lock()
        self.stage = LS.LentStage(MINE, LS.areas_of(self.mods, tails, [(f, f) for f in self.fields]), gu=1, down=1, bufs=2, lock=self.lock) if lent else None
        self.book = vl.CardLedger(card=1, role="peer", rank=1, nvml_total_mib=20480, booking=_booking(), key="k", boot="b", mem=FakeMem(total_mib=20055))
        self.book.book("experts", 17991, "load")
        self.book.book("everything else", 2082, "load")
        monkeypatch.setattr(self.book, "_scope_avail_mib", lambda name: self.avail)
        monkeypatch.setitem(vl._CARD, "ledger", self.book)
        self.avail = 130.0
        self.card = R.Card(rank=1, device="cpu", layers=self.layers, live=self.live, home=R.Home(R.Checkpoint(folder), "cpu", threads), lock=self.lock, stage=self.stage, lane=lambda: self.lane, data=self.data, ing=self.ing)
        self.before, self.booked = raw.clone(), self.book.booked_mib()

    def live(self, l):
        e = (self.T[l] == MINE).nonzero().reshape(-1)
        return sorted(zip(self.S[l][e].tolist(), e.tolist()))

    def row(self, l, r, f):
        off, per, _n = self.layers[l].fields[f]
        return R.view(self.layers[l].ptr + off + r * per, per, "cpu")

    def all_home(self):
        """Every expert's row holds the checkpoint's bytes."""
        return all(torch.equal(self.row(l, r, f), self.bytes[(l, e)][f]) for l, some in self.lives.items() for r, e in some.items() for f in self.fields)

    def as_ever(self):
        """Nothing is booked, marked or held any more, and nobody is missing."""
        assert self.all_home() and self.book.scopes == {} and self.book.booked_mib() == self.booked and self.card.out is None and not self.lock.locked()
        assert self.lane.hold is None and (self.stage is None or not self.stage.taken)
        if self.ing is not None:
            assert all(int(s[r]) == (2 if r in self.lives[l] else 0) for l, s in self.ing.state.items() for r in range(self.rows[l])) and self.data._bytes.next_home() == "somebody"
        return True


class Look:
    def next_home(self):
        return "somebody"


@pytest.fixture()
def rig(ckpt, monkeypatch):
    return lambda **k: Rig(ckpt, monkeypatch=monkeypatch, **k)


def sizes(width):
    return {"streams": width * 160, "work": width * 60, "ring": 40 * KIB, "weights": 90 * KIB, "kernel": 30 * KIB}


def scribble(room):
    """The stage computes: every byte of its regions is something else."""
    for i, name in enumerate(sorted(room.laid.places)):
        room[name].fill_(17 + i)


# ---- where things lie
def test_the_last_layers_give_way_and_the_regions_lie_beside_each_other(rig):
    w = rig()
    room = R.rooms(PLAN, sizes, 1, here=w.card)
    got = room.laid
    assert got.layers == tuple(range(L - 1, L - 1 - len(got.layers), -1)) and min(got.layers) >= 4               # (the cut ends at block 4: nobody below is asked)
    spans = sorted((r.ptr, r.end) for r in got.places.values())
    assert all(a[1] <= b[0] for a, b in zip(spans, spans[1:])) and all(room[n].numel() >= v for n, v in sizes(1024).items())
    ok = [(w.layers[l].ptr, w.layers[l].ptr + w.layers[l].nbytes) for l in got.layers] + [(r.ptr, r.end) for l in got.lent for r in w.card.lent()[l]]
    assert all(any(a <= lo and hi <= b for a, b in R.joined([R.Run(a, b - a) for a, b in ok]) and [(r.ptr, r.end) for r in R.joined([R.Run(a, b - a) for a, b in ok])]) for lo, hi in spans)
    fewer = [l for l in got.layers[:-1]]
    assert R.lay(w.layers, fewer, w.card.lent(), sizes(1024)) is None                                             # one layer less does not hold them
    R.give_back(room)
    assert w.as_ever()


def test_a_region_larger_than_any_layer(rig):
    w = rig()
    big = 3 * max(a.nbytes for a in w.layers.values())
    room = R.rooms(PLAN, {"streams": big}, 1, here=w.card)
    assert room["streams"].numel() == big and len(room.spans("streams")) >= 3
    room["streams"].copy_((torch.arange(big) * 7919 >> 5).to(torch.uint8))
    there = {l: 1 << 40 | l << 30 for l in w.layers}                                                              # (another card has every layer somewhere else)
    assert [n for _p, n in R.reach(lambda l, f, s: there[l], room.spans("streams"))] == [n for _l, _o, n in room.spans("streams")]
    assert sum(n for _l, _o, n in room.spans("streams", 100, big - 300)) == big - 300
    for at, n in ((0, big), (4096, big - 8192), (70001, 123)):                                                    # what another card writes there is what this one reads
        assert torch.equal(torch.cat([R.view(w.layers[l].ptr + off, k, "cpu") for l, off, k in room.spans("streams", at, n)]), room["streams"][at: at + n])
    room.back()
    assert w.as_ever()


# ---- there and back
@pytest.mark.parametrize("v100", [False, True])
def test_nobody_is_lost(rig, v100):
    w = rig(v100=v100)
    for turn in range(2):                                    # (a second prompt finds what the first one found)
        room = R.rooms(PLAN, sizes, 1, here=w.card)
        gone = {(l, r) for l in room.laid.layers for r in w.lives[l]}
        assert room.experts == len(gone) > 0 and w.book.scopes and w.stage.taken
        assert w.book.booked_mib() == pytest.approx(w.booked + R.SMALL_CAP / 2**20)                               # what the experts give is what the stage takes
        scribble(room)
        assert not w.all_home()
        assert all(torch.equal(w.row(l, r, f), w.bytes[(l, e)][f]) for l, some in w.lives.items() for r, e in some.items() if (l, r) not in gone for f in XA.FIELDS)     # nobody else is touched
        if v100:
            assert all(int(s) == 3 for l in room.laid.layers for s in w.ing.state[l]) and w.data._bytes.next_home() is None
        owes = room.owes                                     # (what the card says it will read: its time goes by it)
        R.give_back(room)
        assert owes == round(room.home["gib"] * 2**30) == R.row_bytes(w.layers[0]) * (len(gone) - len(room.kept)) and room.owes == 0
        assert room.home["experts"] == len(gone) and room.home["kept"] == len(room.kept) and (room.home["gib"] > 0) == (len(gone) > len(room.kept))
        assert w.as_ever()
        R.give_back(room), R.give_back(None)
        assert w.as_ever()


def test_an_arena_whose_memory_comes_and_goes_gives_no_room(monkeypatch):
    """With the straight ways off a V100's rows have memory only while somebody lives in them. No room, no line, and nobody asks this card's giver for a row (formhp_pd_store.partner_store reads them on a stream of its own,
    which no release waits for). RED when such an arena passes."""
    fixed = NS(handle=(4096, 0, 8192), layout=NS(fields={f: (0, 8, 1) for f in R.row_fields()}), buf=torch.zeros(1))
    mods = {0: NS(_formhp_direct_arena=fixed), 1: NS(_formhp_direct_arena=None)}
    monkeypatch.setattr(LS, "HERE", {"mods": mods, "map": NS(host_tables=lambda: ()), "data": NS(), "tier": 4})
    with pytest.raises(R.RoomRefused, match="layer 1: the arena was not born in one allocation"):
        R._made(3)


def test_a_v100s_rows_are_asked_for_their_states_at_every_room(rig):
    """MUTANT (asked once, when the card first gives a room): what was not there yet stays unknown, and no row is ever marked as out."""
    w = rig(v100=True)
    there, w.card.ing = [None], None

    def states():
        if there[0] is None:
            raise R.RoomRefused("the states of this V100's rows are not to be had (yet)")
        return there[0]

    w.card.states = states
    with pytest.raises(R.RoomRefused, match="not to be had"):
        R.rooms(PLAN, sizes, 1, here=w.card)
    assert w.as_ever()
    there[0] = w.ing
    room = R.rooms(PLAN, sizes, 1, here=w.card)
    assert all(int(s) == R.Card.OUT for l in room.laid.layers for s in w.ing.state[l])
    scribble(room), room.back()
    assert w.as_ever() and all(int(s) != R.Card.OUT for l in w.ing.state for s in w.ing.state[l][: 5])


def test_who_finds_an_empty_row_waits_on_the_card_and_then_in_ram(rig):
    w = rig()
    a = w.layers[0]
    ram = torch.zeros(4 * R.row_bytes(a), dtype=torch.uint8)
    w.card.spots = lambda: [R.Spots("RAM", [R.flat(int(ram.data_ptr()) + i * R.row_bytes(a), a) for i in range(4)])]
    room = R.rooms(PLAN, {"streams": sum(w.layers[l].nbytes for l in range(5, L)) - GRANULE}, 1, here=w.card)
    assert room.laid.layers == (9, 8, 7, 6, 5)
    kinds = [shelf.kind for shelf, _i in room.kept.values()]
    assert kinds == ["this card"] * 5 + ["RAM"] * 4                                                               # the empty row of each layer below, then RAM
    assert [l for l, _r, _e in room.kept] == sorted(l for l, _r, _e in room.kept) and next(iter(room.kept))[0] == 5              # those the prompt's end asks for first
    scribble(room)
    w.card.home.source.parts, gone = Watched(w.card.home.source.parts), room.experts
    watched = w.card.home.source.parts
    room.back()
    assert w.as_ever() and room.home["kept"] == 9.0 and len(watched.asked) == gone - 9 + 1                 # (+ 1: the buffers' size is asked with the first one)
    assert not {(l, e) for l, _r, e in room.kept} & set(watched.asked[1:])


class Watched:
    def __init__(self, plain):
        self.plain, self.asked, self.lock = plain, [], threading.Lock()

    def __call__(self, l, e, fields):
        with self.lock:
            self.asked.append((l, e))
        return self.plain(l, e, fields)


# ---- guests on the host's card
class HostCard:
    """The host's side beside a rig: his thread, his memory, the exchange's ring in RAM."""

    def __init__(self, w, places, ring=0):
        self.words = R.Words(np.zeros(R.Words.size(3), np.int64), 3)
        self.per = R.row_bytes(w.layers[0])
        self.memory = torch.zeros(places * self.per, dtype=torch.uint8) if places else None
        self.ram = torch.zeros(ring * (self.per + 512), dtype=torch.uint8)
        self.store = Ring(ring, self.per + 512) if ring else None
        self.moves, self.fails = [], ""

        def move(runs):
            self.moves.append(runs)
            if self.fails == ("fetch" if len(self.moves) % 2 else "bring"):
                raise RuntimeError("the switch does not answer")
            for to, at, n in runs:
                R.view(to, n, "cpu").copy_(R.view(at, n, "cpu"))

        self.g = R.Guests(self.words, lambda card, l, f, row: R.row_at(w.layers[l], row)[f], lambda card, l: {f: p for f, (_o, p, _n) in w.layers[l].fields.items()}, move)
        w.card.spots = lambda: R.offers(self.words, 1, int(self.ram.data_ptr()) if ring else None)

    def open(self):
        return self.g.open([1], self.memory, self.per, self.store)

    def end(self):
        self.g.shut()
        self.g.stop = True
        self.g.thread.join(5)
        return not self.g.thread.is_alive()


class Ring:
    """The exchange's ring as its store keeps it: some places free, the others with records, one in use."""

    def __init__(self, n, stride):
        import collections

        self.n_slots, self.stride, self.lock, self.inflight = n, stride, threading.Lock(), {}
        self.free_slots, self.lru = [n - 1, n - 2], collections.OrderedDict(((0, i), i) for i in range(n - 2))

    def _victim(self):
        assert self.lock.locked()
        return self.free_slots.pop() if self.free_slots else self.lru.popitem(last=False)[1]


MANY = lambda w: {"streams": sum(w.layers[l].nbytes for l in range(5, L)) - GRANULE}  # noqa: E731


@pytest.mark.parametrize("v100", [False, True])
def test_guests_wait_on_the_hosts_card_and_in_the_ring(rig, v100, caplog):
    w = rig(v100=v100)
    h = HostCard(w, 7, 10)
    for turn in range(2):
        assert h.open() == (7, 6)                            # (the ring keeps four places)
        room = R.rooms(PLAN, MANY(w), 1, here=w.card)
        assert [s.kind for s, _i in room.kept.values()] == ["this card"] * 5 + ["the host's card"] * 7 + ["RAM"] * 6
        scribble(room)
        room.back()
        assert w.as_ever() and room.home["kept"] == 18.0
        h.g.shut()
        assert int(h.words.head[R._OPEN]) == 0 and h.g.memory is None and sorted([*h.store.free_slots, *h.store.lru.values()]) == list(range(10))
    assert h.g.count == {"fetched": 14, "brought": 14, "refused": 0} and h.end()
    assert "not as they were" not in caplog.text             # (everybody came with his own bytes: nobody had to be read again)
    room = R.rooms(PLAN, MANY(w), 1, here=w.card)            # (nobody is offered anything any more)
    assert {s.kind for s, _i in room.kept.values()} == {"this card"}
    scribble(room), room.back()
    assert w.as_ever()


@pytest.mark.parametrize("fails", ["fetch", "bring", "closed", "anew"])
def test_a_guest_who_does_not_come_back_is_read(rig, fails, caplog):
    w = rig()
    h = HostCard(w, 7, 10)
    h.open()
    h.fails = fails
    room = R.rooms(PLAN, MANY(w), 1, here=w.card)
    guests = sum(s.kind == "the host's card" for s, _i in room.kept.values())
    assert guests == (0 if fails == "fetch" else 7)
    scribble(room)
    if fails in ("closed", "anew"):
        h.g.shut()                                           # (and what lay in his places is somebody else's)
        h.memory.fill_(9), h.ram.fill_(9)
        if fails == "anew":
            h.open()
    room.back()
    assert w.as_ever() and room.home["kept"] == {"fetch": 11.0, "bring": 11.0, "closed": 5.0, "anew": 5.0}[fails]
    assert fails == "fetch" or "did not come back" in caplog.text
    assert "not as they were" not in caplog.text             # (nobody took the wrong bytes for his own first)
    assert h.end()


@pytest.mark.parametrize("ends", [True, False])
def test_the_host_says_that_he_cannot_once_nothing_is_under_way(rig, monkeypatch, ends):
    """MUTANT (he says so at once): the card reads its experts into rows the host's copies are still on their way to."""
    monkeypatch.setattr(R, "BRING_S", 0.5)
    w, seen = rig(), []
    h = HostCard(w, 7)

    def settle():
        me = h.words.card[1]
        seen.append(int(me[R._ASK]) - (int(me[R._SAID]) >> 2))
        if not ends:
            raise RuntimeError("the card does not answer")

    h.g.settle, h.fails = settle, "bring"
    h.open()
    room = R.rooms(PLAN, MANY(w), 1, here=w.card)
    scribble(room)
    if ends:
        room.back()
        assert w.as_ever() and room.home["kept"] == 5.0
    else:                                                    # (nobody knows: these rows are nobody's, and he is not asked the same again and again)
        with pytest.raises(R.RoomLost, match="has not said"):
            room.back()
        assert w.card.off
    assert seen == [1] and len(h.moves) == 2 and h.end()


def test_a_host_who_says_nothing_may_still_write(rig, monkeypatch):
    monkeypatch.setattr(R, "BRING_S", 0.1), monkeypatch.setattr(R, "FETCH_S", 0.1)
    w = rig()
    h = HostCard(w, 7)
    h.open()
    room = R.rooms(PLAN, MANY(w), 1, here=w.card)
    h.g.stop = True
    h.g.thread.join(5)
    with pytest.raises(R.RoomLost, match="has not said"):
        room.back()
    assert w.book.scopes == {} and w.card.off
    w2 = rig()                                               # (one who does not even fetch: nobody waits with him)
    h2 = HostCard(w2, 7)
    h2.open()
    h2.g.stop = True
    h2.g.thread.join(5)
    room = R.rooms(PLAN, MANY(w2), 1, here=w2.card)
    assert {s.kind for s, _i in room.kept.values()} == {"this card"}
    scribble(room), room.back()
    assert w2.as_ever()


def there(w, h, m):
    """The bytes of a moved expert, read as another card would: {field: bytes}, None = he stands in the checkpoint alone."""
    a = w.layers[0]
    at = {R.IN_ROW: lambda: R.row_at(w.layers[m.a], m.b), R.WITH_HOST: lambda: R.flat(int(h.memory.data_ptr()) + m.a * h.per, a), R.IN_RING: lambda: R.flat(int(h.ram.data_ptr()) + m.a, a), R.IN_FILE: lambda: None}[m.what]()
    return None if at is None else {f: R.view(p, a.fields[f][1], "cpu") for f, p in at.items()}


def test_experts_another_card_asks_for_are_found_where_they_wait(rig):
    """A model whose pieces run through every layer: a card keeps those it computes, and says where the others are."""
    w = rig()
    h = HostCard(w, 7, 10)
    h.open()
    cut = Plan((Segment(0, 0, 6), Segment(1, 6, 12), Segment(2, 12, 16), Segment(0, 16, 20)), 1024)                # (two blocks a layer, the second one has none)
    of = lambda b: () if b % 2 else (b // 2,)  # noqa: E731
    assert R.giving(cut, range(L)) == [] and R.giving(cut, range(L), 1, of) == [9, 8, 2, 1, 0, 7, 6] and R.giving(PLAN, range(L)) == [9, 8, 7, 6, 5, 4]
    with pytest.raises(R.RoomRefused):
        R.rooms(cut, MANY(w), 1, here=w.card, of=of)         # (nobody said that the others go by its word)
    with pytest.raises(OSError):
        R.rooms(cut, {"streams": GRANULE}, 1, here=w.card, of=of, tell=lambda m: (_ for _ in ()).throw(OSError("the depot is gone")))
    assert w.as_ever()
    told = []
    room = R.rooms(cut, {"streams": w.layers[8].nbytes + w.layers[9].nbytes - GRANULE, "ring": w.layers[2].nbytes // 2 // 4096 * 4096}, 1, here=w.card, of=of, tell=told.append)
    assert told == [room.moved()] and not set(room.laid.layers) & {3, 4, 5} and set(room.laid.layers) == {9, 8, 2}
    scribble(room)
    said = room.moved()
    assert sorted((m.layer, m.expert) for m in said) == sorted((l, e) for l in room.laid.layers for e in w.lives[l].values())
    guests = h.g.arena(SHAPES)                                # (what the host's kernels and his sender read)
    assert all(torch.equal(guests[f][m.a].contiguous().view(-1).view(torch.uint8), w.bytes[(m.layer, m.expert)][f]) and guests[f][m.a].is_contiguous() for m in said if m.what == R.WITH_HOST for f in XA.FIELDS)
    assert {m.what for m in said} == {R.IN_ROW, R.WITH_HOST, R.IN_RING} and all(torch.equal(t, w.bytes[(m.layer, m.expert)][f]) for m in said for f, t in there(w, h, m).items())
    room.back()
    assert w.as_ever() and room.moved() == [] and h.end()


def test_what_the_host_has_is_shared_among_cards(rig):
    w = rig()
    h = HostCard(w, 7, 10)
    assert h.g.open([1, 2], h.memory, h.per, h.store) == (7, 6)
    two, me = R.offers(h.words, 2, int(h.ram.data_ptr())), R.offers(h.words, 1, int(h.ram.data_ptr()))
    names = [s.name(i) if isinstance(s, R.Shelf) else s.names[i] for some in (me, two) for s, n in zip(some, (3 if some is me else 4, 3)) for i in range(n)]
    assert sorted(a for what, a, _b in names if what == R.WITH_HOST) == list(range(7)) and len({a for what, a, _b in names if what == R.IN_RING}) == 6
    room = R.rooms(PLAN, MANY(w), 1, here=w.card)
    said = [m for m in room.moved() if m.what != R.IN_FILE]
    assert len(said) == 5 + 3 + 3 and all(torch.equal(t, w.bytes[(m.layer, m.expert)][f]) for m in said for f, t in there(w, h, m).items())
    scribble(room), room.back()
    assert w.as_ever()
    # (a card whose arena the host cannot copy from has its share of the ring alone, the others have all of his memory)
    for near, places in (([2], [0, 7]), ([], [0, 0]), (None, [3, 4])):
        assert h.g.open([1, 2], h.memory, h.per, h.store, near) == (sum(places), 6)
        assert [int(h.words.card[c][R._PLACES]) for c in (1, 2)] == places and [int(h.words.card[c][R._RAM]) for c in (1, 2)] == [3, 3]
        assert (h.g.memory is None) == (near == []) and int(h.words.card[2][R._FIRST]) == (3 if near is None else 0)
    assert h.end()


@pytest.mark.parametrize("cards, sees, near", [((1, 3, 4, 2), {1, 2, 3, 4}, 2), ((1, 3, 4, 2), {1, 4}, 4), ((3, 1, 4), {1, 2}, 1), ((3, 4), set(), None)])
def test_who_is_through_last_leaves_his_experts(monkeypatch, cards, sees, near):
    """A V100's rows nobody else reads: is one the last, the places on the host's card are for the last one of the others."""
    asked = []
    g = NS(fields=lambda c, l: {"w13": 100, "w2": 28}, layers=lambda c: {5: None}, reaches=lambda c: c in sees, open=lambda *a: asked.append(a) or (1, 1))
    monkeypatch.setitem(R._HOST, "guests", g)
    plan, drv = Plan(tuple(Segment(r, i, i + 1) for i, r in enumerate((0, *cards, 0))), 1024), NS(_bufswap=NS(rings={0: "ring"}))
    assert R.guests_open(plan, "spare", drv, "cpu") == R.guests_open(plan, "spare", drv, "cpu", everybody=True) == (1, 1)
    assert asked == [([cards[-1]], "spare", 128, "ring", [near] if near else []), (sorted(cards), "spare", 128, "ring", sorted(set(cards) & sees))]
    monkeypatch.setenv(R.ENV_GUESTS, "0")
    assert R.guests_most() == 0 and R.guests_open(plan, "spare", drv, "cpu") == (0, 0) and len(asked) == 2


@pytest.mark.parametrize("lent", [{0: 9, 1: 9}, {}])
@pytest.mark.parametrize("v100", [False, True])
def test_a_region_other_cards_still_use_stands_longer(rig, lent, v100):
    w = rig(lent=lent, v100=v100)
    relay = 3 * R.row_bytes(w.layers[0])
    room = R.rooms(PLAN, {**sizes(1024), "relay": relay}, 1, here=w.card, stays=("relay",))
    assert (w.card.lent() == {}) or {l for l, _o, _n in room.spans("relay")} <= {0, 1}                               # in the lent rows, where there are any
    scribble(room)
    R.give_back(room, keep=("relay",))
    stay = {l for l, _o, _n in room.spans("relay")} & set(room.laid.layers)
    assert all(torch.equal(w.row(l, r, f), w.bytes[(l, e)][f]) for l, some in w.lives.items() if l not in stay for r, e in some.items() for f in XA.FIELDS)
    assert bool((room["relay"] == room["relay"][0]).all()) and w.card.out is room and (w.stage is None or w.stage.taken) and w.book.booked_mib() == pytest.approx(w.booked + R.SMALL_CAP / 2**20)
    assert w.book.scopes[R.USED] == pytest.approx(room.mib) and room.mib < 1.0
    with pytest.raises(RuntimeError, match="given back"):
        room["streams"]
    with pytest.raises(R.RoomRefused, match="still stands"):
        R.rooms(PLAN, sizes, 1, here=w.card)
    R.give_back(room)
    assert w.as_ever()


# ---- what goes wrong
@pytest.mark.parametrize("where", ["books", "sums", "shelve", "room"])
def test_a_taking_that_breaks_off_leaves_everything_as_it_was(rig, monkeypatch, where):
    w = rig(v100=True)
    if where == "books":
        w.avail = 10.0
    elif where == "sums":
        monkeypatch.setattr(R, "sums", lambda *a: 1 / 0)
    elif where == "shelve":
        w.card.home.copy = lambda *a: 1 / 0
    big = {"streams": 1 << 40} if where == "room" else sizes
    with pytest.raises(ZeroDivisionError if where in ("sums", "shelve") else R.RoomRefused):
        R.rooms(PLAN, big, 1, here=w.card)
    monkeypatch.undo() if where == "sums" else None
    assert w.all_home() and w.book.scopes == {} and w.card.out is None and not w.stage.taken and w.lane.hold is None and all(3 not in s for s in w.ing.state.values())


def test_a_stage_that_is_given_up_in_the_middle(rig):
    w = rig()
    with pytest.raises(RuntimeError, match="the card before does not answer"):
        room = R.rooms(PLAN, sizes, 1, here=w.card)
        try:
            room.tensor("streams", (8, 16), torch.float16).fill_(1.0)
            raise RuntimeError("the card before does not answer")
        finally:
            R.give_back(room)
    assert w.as_ever()
    with pytest.raises(RuntimeError, match="given back"):
        room["streams"]


def test_a_place_in_memory_that_was_written_over_is_read_back(rig, caplog):
    w = rig()
    room = R.rooms(PLAN, sizes, 1, here=w.card)
    (_l, _r, _e), (shelf, i) = next(iter(room.kept.items()))
    R.view(shelf.at[i]["w2"], 64, "cpu").fill_(0)
    room.back()
    assert w.as_ever() and "are not as they were" in caplog.text


def test_an_expert_that_does_not_come_home_is_said_and_the_card_gives_no_room_again(rig):
    w = rig(lent={})
    room = R.rooms(PLAN, {"streams": sum(w.layers[l].nbytes for l in range(5, L)) - GRANULE}, 1, here=w.card)
    scribble(room)
    lost = next((l, r, e) for l in room.away for r, e in room.away[l] if (l, r, e) not in room.kept)
    plain = w.card.home._read

    def read(block, p, at):
        if any(p == q for q in w.card.home.source.parts(lost[0], lost[2], w.layers[lost[0]].fields)):
            raise OSError("the disk does not answer")
        return plain(block, p, at)

    w.card.home._read = read
    with pytest.raises(R.RoomLost, match="1 expert"):
        room.back()
    assert w.book.scopes == {} and w.card.out is None
    assert all(torch.equal(w.row(l, r, f), w.bytes[(l, e)][f]) for l, some in w.lives.items() for r, e in some.items() if (l, r, e) != lost for f in XA.FIELDS)
    with pytest.raises(R.RoomRefused, match="did not come home"):
        R.rooms(PLAN, sizes, 1, here=w.card)


def test_a_room_that_is_too_small_says_how_wide_a_piece_may_be(rig):
    w = rig()
    wide = lambda n: {"streams": n * 4000, "work": n * 700, "ring": 50 * KIB}  # noqa: E731
    with pytest.raises(R.RoomRefused, match="tokens would fit") as e:
        R.rooms(Plan(PLAN.cut, 8192), wide, 1, here=w.card)
    n = e.value.width
    assert 0 < n < 8192 and n % 512 == 0 and w.as_ever()
    with pytest.raises(R.RoomRefused):
        R.rooms(Plan(PLAN.cut, n + 512), wide, 1, here=w.card)
    room = R.rooms(Plan(PLAN.cut, n), wide, 1, here=w.card)
    with pytest.raises(R.RoomRefused, match="still stands"):
        R.rooms(PLAN, sizes, 1, here=w.card)
    scribble(room), room.back()
    assert w.as_ever()


class Segments:
    """In the place of torch's pool: what it has taken from the allocator goes back when it goes itself, not before."""

    def __init__(self, lib):
        self.lib, self.mine, self.live = lib, [], False

    def take(self, n):
        p = self.lib.fhpr_malloc(n, 0, None)
        self.mine += [p] if p else []
        return p

    def snapshot(self, **_k):
        return [{"blocks": [{"state": "active_allocated" if self.live else "inactive"}]} for _p in self.mine]

    def __del__(self):
        assert not self.live
        for p in self.mine:
            self.lib.fhpr_free(p, 0, 0, None)


def test_what_torch_takes_lies_in_the_room_and_is_gone_before_the_experts_come(rig, monkeypatch, tmp_path):
    monkeypatch.setenv("FLLIPER_CACHE_DIR", str(tmp_path))
    w = rig()
    pool = R.Pool()
    monkeypatch.setattr(torch.cuda, "MemPool", lambda _a: Segments(pool.alias.lib))
    monkeypatch.setattr(torch._C, "_cuda_clearCublasWorkspaces", lambda: None, raising=False)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda *_a, **_k: None)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda *_a: 100 << 20)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda *_a, **_k: 104 << 20)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda *_a, **_k: 0)
    for turn in range(3):
        at, n = int(w.raw.data_ptr()), 8 << 20
        pool.stand_in([R.Run(at, n)])
        assert pool.took == {}
        p = pool.pool.take(5 << 20)
        assert at <= p < at + n and not pool.pool.take(6 << 20)                                                  # what does not fit is refused, not taken from the card
        pool.pool.live = turn == 1
        if turn == 1:
            assert pool.left() == 5 << 20 and len(pool.kept) == 1                                                 # (a tensor is still in it: the pool stays, and says so)
            with pytest.raises(R.RoomRefused, match="earlier stage"):
                pool.stand_in([R.Run(at, n)])
            pool.kept.pop().live = False
        else:
            assert pool.left() == 0 and pool.pool is None and pool.left() == 0
        assert pool.took == {"work_mib": 8, "work_taken_mib": 5, "work_tensors_mib": 4, "work_piece_mib": 6, "work_fails": 1}      # (read before the next room's ranges clear them)


@pytest.mark.parametrize("none", [False, True])
def test_torch_gets_the_working_memory_in_one_piece(monkeypatch, tmp_path, none):
    """A private pool's free pieces go back to nobody: asked tensor by tensor, 76 MiB were free in pieces of up to 40 when 64 were asked for."""
    import contextlib

    monkeypatch.setenv("FLLIPER_CACHE_DIR", str(tmp_path))
    pool, asked, said, empty = R.Pool(), [], [], torch.empty
    monkeypatch.setattr(torch.cuda, "MemPool", lambda _a: Segments(pool.alias.lib))
    monkeypatch.setattr(torch.cuda, "use_mem_pool", lambda p, _d: contextlib.nullcontext(said.append(p)))
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda *_a, **_k: said.append("watch"))

    def one(n, **kw):
        asked.append(n)
        if none:
            raise torch.cuda.OutOfMemoryError("nothing")
        return empty(1, **kw)

    monkeypatch.setattr(torch, "empty", one)
    mib = 1 << 20
    pool.stand_in([R.Run(1 << 30, 600 * mib), R.Run((1 << 30) + 600 * mib, 401 * mib + 4096), R.Run(1 << 33, 16 * mib), R.Run(1 << 34, mib)])
    assert asked == [] and said == ["watch"]
    for _ in range(2):
        with pool.inside("cpu"):
            assert asked == [936 * mib, 14 * mib]                                                                 # (in whole pieces of 2 MiB; 64 MiB of a large region stay for another stream, an eighth of a small one)
    assert said == ["watch", pool.pool, "watch", pool.pool]                                                       # (the tensors are counted from there on)
    pool.stand_in([R.Run(1 << 30, 16 * mib)])
    with pool.inside("cpu"):
        assert asked[2:] == [14 * mib]


@pytest.mark.parametrize("nbytes, moves", [(2 * KIB, False), (400 * KIB, True)])
def test_the_working_memory_is_empty_before_anybody_comes_and_the_card_says_what_it_took(rig, caplog, nbytes, moves):
    """MUTANT (asked only where experts come home): a small stage lies in the lent rows alone, torch's pieces stay there and the next room is refused."""
    w, asked = rig(), []
    figures = {"work_mib": 8.0, "work_taken_mib": 5.0, "work_tensors_mib": 4.0, "work_piece_mib": 6.0, "work_fails": 1.0}
    w.card.pool = type("Pool", (), {"pool": None, "took": figures, "stand_in": lambda _s, _r: None, "left": lambda _s: asked.append(bool(w.all_home())) or 0})()
    room = R.rooms(PLAN, {"streams": nbytes, "work": nbytes}, 1, here=w.card)
    assert bool(room.experts) == moves
    scribble(room)
    with caplog.at_level("INFO"):
        room.back(), room.back()
    assert asked == [not moves] and w.as_ever()
    assert [r.getMessage() for r in caplog.records if "work: at most" in r.getMessage()] == [
        "FORMHP-PD ROOM card 1: work: at most 5 of 8 MiB, 4 of them tensors; the largest piece torch has asked for so far 6 MiB; asked in vain 1 time(s)"]


@pytest.mark.parametrize("lent", [LENT, {}])
def test_whoever_plans_sees_the_room_the_card_gives(rig, lent, monkeypatch):
    monkeypatch.setattr(R, "born", lambda rows, world, _b=R.born: _b(rows, world, GRANULE))
    w = rig(lent=lent)
    rows = {l: {f: (per, n) for f, (_off, per, n) in a.fields.items()} for l, a in w.layers.items()}
    wide = lambda n: {"streams": n * 160, "work": n * 60, "ring": 40 * KIB}  # noqa: E731
    seen = R.outlook(rows, {l: range(w.rows[l] - k, w.rows[l]) for l, k in lent.items()}, 4, wide, 1024)
    room = R.rooms(PLAN, wide, 1, here=w.card)
    assert (seen.width, seen.experts) == (1024, room.experts) and seen.gib * 2**30 == pytest.approx((room.experts - len(room.kept)) * R.row_bytes(w.layers[0]))
    room.back()
    assert w.as_ever()
    most = R.outlook(rows, {}, 4, wide, 1 << 20).width
    assert 0 < most < 1 << 20 and R.outlook(rows, {}, 4, lambda n: {"streams": 1 << 40}, 1024) == (0, 0, 0.0)


def test_the_sums_copy_nothing(rig, monkeypatch):
    """A copy of a layer is 400 MiB on the device, a card in the middle of a prompt has 200."""
    w = rig()
    plain = torch.Tensor.reshape
    monkeypatch.setattr(torch.Tensor, "reshape", lambda t, *a: pytest.fail("reshape may copy") if t.numel() > 4096 else plain(t, *a))
    R.sums(w.layers[6], "cpu")


# ---- who else is there
def test_a_layer_somebody_is_on_his_way_into_does_not_give_way(rig, monkeypatch):
    monkeypatch.setattr(R, "BUSY_S", 0.02)
    w = rig(lent={})
    cmd = lambda l, ring: LN.Cmd(1, l, 0, 0, ring, 0, 0, 0)  # noqa: E731
    w.board.cmds = [cmd(9, LN.RING_RAM_IN), cmd(8, LN.RING_LANDING)]                                              # (one is loaded into layer 9; layer 8 only sends one)
    w.data._coming = {(7, 3): 0}
    room = R.rooms(PLAN, {"streams": GRANULE}, 1, here=w.card)
    assert room.laid.layers == (8,)
    assert w.lane.hold(cmd(2, LN.RING_RAM_IN)) and not w.lane.hold(cmd(2, LN.RING_LANDING))                       # no load while the room stands, but experts are sent
    room.back()
    assert w.as_ever()


def left_behind(w, layers, other_bytes=()):
    """In the empty row of each of ``layers`` a copy whose group the host has dropped: whole, in the card's book, and no table names it. -> {(layer, expert): row}"""
    for l in layers:
        r, e = len(w.lives[l]), next(e for e in range(E) if e not in w.lives[l].values())
        w.data._shadow[(l, e)], w.data._shadow_at[(l, r)] = r, e
        for f in w.fields:
            w.row(l, r, f).copy_(w.bytes[(l, e)][f])
            w.row(l, r, f)[:1] ^= int(l in other_bytes)
        if w.ing is not None:
            w.ing.state[l][r] = 1                            # (LANDED)
    return dict(w.data._shadow)


def lies_there(w, copies):
    return [all(torch.equal(w.row(l, r, f), w.bytes[(l, e)][f]) for f in w.fields) for (l, e), r in sorted(copies.items())]


@pytest.mark.parametrize("v100", [False, True])
def test_copies_nobody_switches_any_more_are_no_reason_to_refuse(rig, monkeypatch, caplog, v100):
    """Seven answers under way, and the exchange comes to rest for a long prompt: what has landed is dropped by the host, and stays in the cards' rows and books. RED before (DeepSeek-V4.1, UD-IQ1_S): "a landed expert waits
    for his switch" in 5 of 20 layers of one card and 8 of the other, and the prompt was refused, five times. The copies move out and back as whoever lives there, and the book holds as before. MUTANT (the rows are taken for
    empty ones): the switch that may still come makes the stage's bytes an expert's home."""
    monkeypatch.setattr(R, "BUSY_S", 0.02)
    w = rig(lent={}, v100=v100)
    w.data._shadow_at = {}
    copies = left_behind(w, (2, 4, 5, 6, 8, 9))              # (layer 2 is below the cut: its empty row is a place where somebody could wait)
    asked = {"streams": w.card.most(range(4, L)) - GRANULE}
    with caplog.at_level("INFO"):
        room = R.rooms(PLAN, asked, 1, here=w.card)
    assert room.laid.layers == (9, 8, 7, 6, 5, 4) and len(room.copies) == 5 and "5 of them copies no table names" in caplog.text
    assert room.experts == sum(len(w.lives[l]) for l in range(4, L)) + 5
    assert {(m.layer, m.expert) for m in room.moved()} == {(l, e) for l in range(4, L) for e in w.lives[l].values()}        # (whoever asks for one of the others finds him where the tables say)
    scribble(room)
    assert not all(lies_there(w, copies)) and w.data._shadow == copies
    room.back()
    assert all(lies_there(w, copies)) and w.data._shadow == copies and w.data._shadow_at == {(l, r): e for (l, e), r in copies.items()} and not room.spoilt and not w.card.off
    if v100:
        assert all(int(w.ing.state[l][r]) == 1 for (l, _e), r in copies.items())
        for (l, _e), r in copies.items():
            w.ing.state[l][r] = 0
    assert w.as_ever()


@pytest.mark.parametrize("v100", [False, True])
def test_a_copy_that_comes_back_with_other_bytes_is_never_a_home(rig, caplog, v100):
    """Its row has other bytes than before: the copy was no good, or the checkpoint's bytes came wrong. The expert himself lives where the tables say, so nothing is lost: the copy leaves the book, and a switch that names it finds
    none. Whoever lives here by the tables and comes back so is lost, as ever. MUTANTS: the word stays in the book; the card gives no room any more."""
    w = rig(lent={}, v100=v100)
    w.data._shadow_at, gone = {}, []
    if v100:
        w.data.discard = lambda l, e: gone.append((l, e)) or w.ing.state[l].__setitem__(w.data._shadow[(l, e)], 0) or True
    copies = left_behind(w, (6, 8, 9), other_bytes=(9,))
    good = {k: r for k, r in copies.items() if k[0] != 9}
    bad = next(k for k in copies if k[0] == 9)
    w.data._shadow[(8, next(e for e in range(E) if (8, e) not in copies and e not in w.lives[8].values()))] = copies[next(k for k in copies if k[0] == 8)]         # (two experts in one row: one of the words is wrong)
    with caplog.at_level("INFO"):
        room = R.rooms(PLAN, {"streams": w.card.most(range(4, L)) - GRANULE}, 1, here=w.card)
        scribble(room)
        room.back()
    assert w.data._shadow == good and w.data._shadow_at == {(l, r): e for (l, e), r in good.items()} and all(lies_there(w, good))
    assert (9, copies[bad], bad[1]) in room.spoilt and "1 copies no table names did not come back" in caplog.text and "a V100 reads them again" in caplog.text and not w.card.off
    if v100:
        assert bad in gone and int(w.ing.state[9][copies[bad]]) == 0
        for (l, _e), r in good.items():
            w.ing.state[l][r] = 0
    assert w.as_ever()
    R.rooms(PLAN, {"streams": GRANULE}, 1, here=w.card).back()


@pytest.mark.parametrize("who, lost", [("his own, whole", False), ("his own, other bytes", True), ("another one's", False)])
def test_a_copy_whose_row_becomes_a_home_meanwhile_is_no_copy(rig, who, lost):
    """Nothing switches while a room stands. If something did all the same, the one who lives there now would compute with what came back. MUTANT (who was a copy when he moved out): he counts as home, with other bytes."""
    w = rig(lent={})
    copies = left_behind(w, (9,), other_bytes=(9,) if lost else ())
    ((l, e), r), = copies.items()
    room = R.rooms(PLAN, {"streams": w.card.most(range(4, L)) - GRANULE}, 1, here=w.card)
    scribble(room)
    lives = e if who.startswith("his") else next(x for x in range(E) if x != e and x not in w.lives[l].values())
    w.T[l, lives], w.S[l, lives] = MINE, r
    if lost:
        with pytest.raises(R.RoomLost, match="1 expert"):
            room.back()
        assert w.card.off and (l, r, e) not in room.spoilt
        return
    room.back()
    assert not w.card.off and all(torch.equal(w.row(l, r, f), w.bytes[(l, lives)][f]) for f in w.fields)
    assert w.data._shadow == ({} if lives != e else copies)


def test_a_copy_nobody_can_forget_ends_the_card(rig):
    """The word would stay, over bytes that are not the expert's."""
    w = rig(lent={})
    w.data._shadow_at = {}
    left_behind(w, (9,), other_bytes=(9,))
    w.data.discard = lambda *_a: 1 / 0
    room = R.rooms(PLAN, {"streams": w.card.most(range(4, L)) - GRANULE}, 1, here=w.card)
    scribble(room)
    with pytest.raises(R.RoomLost):
        room.back()
    assert w.card.off and w.all_home() and not w.lock.locked()


def test_a_refusal_says_how_much_room_the_other_layers_have(rig, monkeypatch):
    """"9059 MiB do not fit into 15 layers (9062 MiB)" named the room of all twenty."""
    monkeypatch.setattr(R, "BUSY_S", 0.02)
    w = rig(lent={})
    w.data._coming = {(9, 3): 5, (5, 3): 5}
    asked, rest = w.card.most(range(4, L)) - GRANULE, sum(w.layers[l].nbytes for l in (4, 6, 7, 8))
    with pytest.raises(R.RoomRefused, match=f"{asked / 2**20:.0f} MiB do not fit into the {rest / 2**20:.0f} MiB of 4 layers of card 1; 2 of 6 are left out: .*a copy is on its way"):
        R.rooms(PLAN, {"streams": asked}, 1, here=w.card)
    assert w.as_ever()
    wide = lambda n: {"streams": n * asked // 8192}                                          # noqa: E731
    with pytest.raises(R.RoomRefused, match="tokens would fit") as e:
        R.rooms(Plan(PLAN.cut, 8192), wide, 1, here=w.card)
    n = e.value.width                                        # (and how wide a piece may be in those that are left, not in all)
    assert 0 < n * asked // 8192 <= rest < asked and w.as_ever()
    R.rooms(Plan(PLAN.cut, n), wide, 1, here=w.card).back()
    assert w.as_ever()


def test_lent_rows_with_experts_in_them_are_left_alone(rig):
    w = rig()
    w.stage._take(0, 5, w.stage.areas[0].first)
    room = R.rooms(PLAN, sizes, 1, here=w.card)
    assert not room.stage and not room.laid.lent and 9 not in room.laid.layers and not w.stage.taken
    room.back()
    assert w.as_ever()


def test_the_sums_see_one_byte_and_two_rows_that_changed_places(rig):
    w = rig(lent={})
    a = w.layers[7]
    was = R.sums(a, "cpu")
    for f in XA.FIELDS:
        b = w.row(7, 1, f)
        b[5] ^= 1
        now = R.sums(a, "cpu")
        assert now[1] != was[1] and now[0] == was[0] and now[2:] == was[2:]
        b[5] ^= 1
    x, y = w.row(7, 0, "w13").clone(), w.row(7, 1, "w13").clone()
    w.row(7, 0, "w13").copy_(y), w.row(7, 1, "w13").copy_(x)
    assert R.sums(a, "cpu")[0] != was[0]


def test_the_host_stops_who_looks_at_the_rows_and_says_what_it_took(monkeypatch):
    from flliper.srt.layers.moe import formhp_live_audit as LA

    busy, polls = [{3: {1}}], []
    drv = NS(_bufswap=NS(busy=lambda: busy[0]), job=None)
    assert R.host_open(drv, seconds=0.01) != "" and not LA.rows_foreign()
    assert R.host_open(drv, lambda: (polls.append(1), busy.__setitem__(0, {})), 1.0) == "" and polls and LA.rows_foreign()
    R.host_close(), R.host_close()
    assert not LA.rows_foreign()
    line = R.told({1: {"gib": 2.0, "seconds": 1.0, "at": 100.0, "kept": 30.0}, 3: {}, 2: {"gib": 1.0, "seconds": 0.5, "at": 101.25, "kept": 5.0}}, 101.0)
    assert "3.00 GiB in 2.25 s (1.33 GiB/s), 0.25 s of it behind the prompt's last piece" in line and "35 experts had waited in memory" in line


# ---- one place for the streams on every partner card: the order of the turns
CUT = (0, 3, 1, 0, 4, 2, 0)                                  # the ranks of the segments


def stuck(order, pieces, waits):
    """Every way the five cards can run past one another. A card does its turns one behind the other: fetch, compute in the place the piece came to, hand on. A partner card has ONE place, free once the next card has
    the piece; home (rank 0) has none, it fetches out of the partner's place, and ``waits`` pieces of its own may be on their way out (0: handing on comes back once the piece is there)."""
    ranks, last = sorted(order), len(CUT) - 1
    steps = {r: [(k, p, s) for p, s in order[r] for k in ("get", "put")] for r in ranks}
    end, start = tuple(len(steps[r]) for r in ranks), ((0,) * len(ranks), (), frozenset(), frozenset())
    seen, todo = {start}, [start]
    while todo:
        pos, out, full, there = todo.pop()
        taken, go = {s for _p, s in full}, []
        if out and out[0][1] not in taken:
            go.append((pos, out[1:], full | {out[0]}, there | {out[0]}))
        for i, r in enumerate(ranks):
            if pos[i] == end[i]:
                continue
            (k, p, s), on = steps[r][pos[i]], pos[:i] + (pos[i] + 1,) + pos[i + 1:]
            to = (p, s + 1)
            if k == "get":
                if s == 0:
                    go.append((on, out, full, there))
                elif (p, s) in there:
                    go.append((on, out, full - {(p, s - 1)} if r == 0 else full, there - {(p, s)}))
            elif s == last:
                go.append((on, out, full, there))
            elif r == 0:
                if waits and len(out) < waits:
                    go.append((on, (*out, to), full, there))
                elif not waits and s + 1 not in taken:
                    go.append((on, out, full | {to}, there | {to}))
            elif CUT[s + 1] == 0:
                go.append((on, out, full, there | {to}))
            elif s + 1 not in taken:
                go.append((on, out, (full - {(p, s)}) | {to}, there | {to}))
        if not go and pos != end:
            return True
        todo += [n for n in go if n not in seen]
        seen.update(go)
    return False


def by(beat):
    return lambda pieces: {r: sorted(((p, s) for p in range(pieces) for s, q in enumerate(CUT) if q == r), key=beat) for r in set(CUT)}


PARTNERS = [sum(r != 0 for r in CUT[:s]) for s in range(len(CUT))]


@pytest.mark.parametrize("waits", [0, 1])
def test_one_place_is_enough_if_the_furthest_piece_goes_first(waits):
    good, shallow, old = by(lambda t: (t[0] + PARTNERS[t[1]], -t[1])), by(lambda t: (t[0] + PARTNERS[t[1]], (t[1] != 3, t[1]))), by(lambda t: (t[0] + t[1], -t[1]))
    assert not any(stuck(good(n), n, waits) for n in range(1, 9))
    assert stuck(shallow(6), 6, waits) and stuck(old(6), 6, waits)                                                # another order inside a beat, or beats that count home's segments, stand still


def test_the_service_computes_in_that_order():
    ST = pytest.importorskip("flliper.srt.formhp_pd_stage")
    cut = tuple(Segment(r, i, i + 1) for i, r in enumerate(CUT))
    order = {r: [tuple(t) for t in ST.turns(cut, 8, r)] for r in set(CUT)}
    assert not stuck(order, 8, 0) and not stuck(order, 8, 1)


def test_the_readers_are_as_many_as_the_switch_says(monkeypatch):
    monkeypatch.setenv(R.ENV_READERS, "5")
    assert R.readers() == 5
    monkeypatch.setenv(R.ENV_READERS, "x")
    assert R.readers() == R.READERS
    assert time.monotonic() > 0


# ---- RAM for the length of a prompt ----------------------------------------------------------------------------------------------------------------------
def on_a_shelf(w, tmp_path, places):
    a = w.layers[0]
    s = R.InRam(str(tmp_path / "shelf"), 1, w.card.home, lambda: places * (-(-R.row_bytes(a) // R.PAGE) * R.PAGE) + 100)
    w.card.ram = lambda: [s]
    return s


@pytest.mark.parametrize("places", [6, 1000])
def test_experts_wait_in_ram_nobody_uses_and_others_find_them_there(rig, tmp_path, monkeypatch, places):
    w = rig()
    s = on_a_shelf(w, tmp_path, places)
    monkeypatch.setattr(R, "shelf_path", lambda _rank: s.path)
    monkeypatch.setattr(R, "_SHELVES", {})
    told = []
    room = R.rooms(PLAN, MANY(w), 1, here=w.card, tell=told.extend)
    scribble(room)
    here = [m for m in told if m.what == R.IN_SHELF]
    there = [m for m in told if m.what == R.IN_FILE]
    assert len(here) == min(places, len(here) + len(there)) and bool(there) == (places == 6) and {m.b for m in here} == {1}
    a = w.layers[0]
    for m in here:                                           # (another card's process: by number, no address of this one)
        got = bytearray(R.row_bytes(a))
        R.from_shelf(1, m.a, got)
        assert bytes(got) == b"".join(w.bytes[(m.layer, m.expert)][f].numpy().tobytes() for f in R.row_fields())
    room.back()
    assert w.as_ever() and room.home["kept"] == len(room.kept) and (tmp_path / "shelf").stat().st_size == 0
    with pytest.raises(OSError, match="empty"):              # (whoever is late reads nothing instead of somebody else)
        R.from_shelf(1, here[0].a, bytearray(R.row_bytes(a)))
    room = R.rooms(PLAN, MANY(w), 1, here=w.card)            # (nobody asks for them: they are read back while others compute, the opening does not wait for the RAM)
    assert R.IN_SHELF not in {m.what for m in room.moved()} and R.IN_FILE in {m.what for m in room.moved()}
    scribble(room), room.back()
    assert w.as_ever()


def test_ram_that_runs_out_or_is_gone_costs_a_reading_and_no_expert(rig, tmp_path, monkeypatch, caplog):
    w, real = rig(), os.pwrite
    s = on_a_shelf(w, tmp_path, 1000)

    def full(fd, data, at):
        if at >= 5 * s.step:
            raise OSError(28, "No space left on device")
        return real(fd, bytes(data)[:1000], at)              # (a short write is no error)

    monkeypatch.setattr(os, "pwrite", full)
    room = R.rooms(PLAN, MANY(w), 1, here=w.card, tell=lambda _moved: None)
    on = [i for shelf, i in room.kept.values() if shelf is s]
    assert sorted(on) == list(range(5)) and "found no place in RAM" in caplog.text
    scribble(room)
    os.truncate(s.path, 3 * s.step)                          # (two of the five are gone)
    room.back()
    assert w.as_ever() and room.home["kept"] == len(room.kept) - 2


def test_the_shelf_takes_what_nobody_uses_and_every_card_what_it_needs(rig, monkeypatch, caplog):
    """MUTANT (each card an equal part): one has places left over and another one reads experts back."""
    import tempfile

    from flliper.srt import formhp_room_copy as RC

    w, gib = rig(), 1 << 30
    step = -(-R.row_bytes(w.layers[0]) // R.PAGE) * R.PAGE
    who = [(w.layers[l], r, e) for l in range(5) for r, e in sorted(w.lives[l].items())]
    with tempfile.TemporaryDirectory(dir="/dev/shm") as d:
        monkeypatch.setenv("FLLIPER_FORMHP_SHM_DIR", d)
        for k in (R.ENV_SHELF, R.ENV_LEAVES):
            monkeypatch.delenv(k, raising=False)
        monkeypatch.setattr(os, "statvfs", lambda _p: NS(f_bavail=100 * gib // 4096, f_frsize=4096))
        monkeypatch.setattr(RC, "_mem_avail_mib", lambda: 10 * step / 2**20)
        cards = [R.shelf(NS(rank=r, home=w.card.home))[0] for r in (1, 2, 3)]
        assert [s.path.startswith(d) and s.path.endswith(f"-shelf-{r}") for r, s in zip((1, 2, 3), cards)] == [True] * 3
        with caplog.at_level("INFO"):
            assert cards[0].put(who[:7]) == 7 and "7 of 7 experts take" in caplog.text                            # all it needs, not a third
        assert R.shelf_free(cards[1].path) == 10 * step      # (its pages are there: whoever reads what is free does not see them any more)
        os.truncate(cards[0].path, 12 * step)                # (a card that has claimed twelve places and filled seven of them)
        assert R.shelf_free(cards[1].path) == 5 * step and R.shelf_free(cards[0].path) == 10 * step
        assert cards[1].put(who[7:15]) == 5 and cards[2].put(who[15:]) == 5
        for a, r, _e in who[:12]:
            for f in XA.FIELDS:
                w.row(a.layer, r, f).fill_(3)
        assert cards[0].back(list(enumerate(who[:7]))) == [] and cards[1].back(list(enumerate(who[7:12]))) == [] and w.all_home()
        for s in cards:
            s.close()
        assert [os.stat(s.path).st_size for s in cards] == [0] * 3 and R.shelf_free(cards[1].path) == 10 * step
        monkeypatch.setenv(R.ENV_LEAVES, str(4 * step / gib))
        assert R.shelf_free(cards[1].path) == 6 * step       # (somebody wants some of it kept)
        monkeypatch.setenv(R.ENV_LEAVES, "1")
        assert R.shelf_free(cards[1].path) == 0 == cards[1].put(who[:2])
        monkeypatch.delenv(R.ENV_LEAVES)
        monkeypatch.setattr(os, "statvfs", lambda _p: NS(f_bavail=3 * step // 512, f_frsize=512))
        assert R.shelf_free(cards[1].path) == 3 * step
        monkeypatch.setenv(R.ENV_SHELF, "0")
        assert R.shelf(w.card) == []
        for s in cards:
            s.close()
