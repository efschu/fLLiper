# SPDX-License-Identifier: Apache-2.0
"""FORMHP-PD, the pipeline put together (``formhp_pd_tools``): every call into the parts fits the part's own signature, what a card takes it gives back, in the order that keeps experts from being written over. The parts
themselves have tests of their own; here they are played."""

import contextlib
import inspect
import logging
import types

import pytest
import torch
from test_deepseek_v41_lead_1228 import CUT, toy  # noqa: F401
from test_deepseek_v41_step_1227 import first_of_equals, torch_forms  # noqa: F401

from flliper.srt import formhp_pd_exl3 as X
from flliper.srt import formhp_pd_link as L
from flliper.srt import formhp_pd_room as R
from flliper.srt import formhp_pd_stage as S
from flliper.srt import formhp_pd_store as ST
from flliper.srt import formhp_pd_tools as TOOLS
from flliper.srt.formhp_pd_plan import Plan
from flliper.srt.models import deepseek_v41 as D
from flliper.srt.models import deepseek_v41_pd as PD
from flliper.srt.models import deepseek_v41_stage as M


def fits(real, answer, said, name):
    """In a part's place: takes what the part takes, notes it, gives ``answer(**arguments)``."""
    sig = inspect.signature(real)

    def call(*a, **k):
        b = sig.bind(*a, **k)
        b.apply_defaults()
        said.append(name)
        return answer(**b.arguments)

    return call


class Room(dict):
    def __init__(self, sizes, said):
        super().__init__({k: torch.zeros(int(n), dtype=torch.uint8) for k, n in sizes.items()})
        self.sizes, self.said = sizes, said

    def work(self):
        self.said.append("in the room")
        return contextlib.nullcontext()


class Kernel:
    bytes = 1 << 10

    def __init__(self, said):
        self.said, self.known = said, []

    def __getattr__(self, name):
        if name in ("open", "close"):
            return lambda: self.said.append(f"kernel {name}")
        if name in ("know", "forget"):
            return lambda block: (self.known.append if name == "know" else self.known.remove)(block)
        raise AttributeError(name)


@pytest.fixture
def parts(toy, monkeypatch):  # noqa: F811
    text, _emb, _w = toy
    c, said = text.cfg, []

    def bring(_blocks, _device, _place):
        own = D.V41Text(c, text.lin, text.get, M._nobody, "cpu", None)
        own.back = text.back
        return own

    kind = TOOLS.Kind(lambda: M.Stage(c, bring), c.hidden, c.inter, c.experts, max(c.kv_sources), cut=CUT)
    kernel, head, world = Kernel(said), [0] * 16, types.SimpleNamespace()
    store = types.SimpleNamespace(ring=None, own=lambda b: f"own {b}", depot=types.SimpleNamespace(head=head), bytes=(40, 24))
    store.open_ring = fits(ST.StageStore.open_ring, lambda self, slots, memory, clear: (setattr(store, "ring", f"ring of {slots} in {int(memory.numel())}"), setattr(world, "clear", clear)), said, "ring")
    store.open_ring = (lambda f: lambda *a, **k: f(store, *a, **k))(store.open_ring)
    store.close_ring = lambda: (said.append("ring back"), setattr(store, "ring", None))
    here = types.SimpleNamespace(store=store, done=lambda: store.ring is None or store.close_ring(), place=fits(ST.Here.place, lambda self, room, blocks, pieces, know, soon: setattr(world, "soon", soon) or said.append(f"place {pieces}"), said, "place"))
    here.place = (lambda f: lambda *a, **k: f(here, *a, **k))(here.place)
    hung = type("Hung", (dict,), {"clear_": 2, "untouched": lambda self: setattr(self, "clear_", self.clear_ - 1) or self.clear_ < 0})()
    world.__dict__.update(said=said, kernel=kernel, store=store, head=head, hung=hung, kind=kind, sizes=[])

    def rooms(plan, sizes, rank, here, alone, stays, of, tell, late):
        got = sizes(int(plan.width))
        world.sizes.append(got)
        world.late = late
        assert rank == 1 and callable(alone)
        return Room(got, said)

    monkeypatch.setattr(R, "rooms", fits(R.rooms, rooms, said, "room"))
    monkeypatch.setattr(R, "give_back", fits(R.give_back, lambda room, **_k: None, said, "room back"))
    monkeypatch.setattr(ST, "stage_here", fits(ST.stage_here, lambda blocks, alone: setattr(world, "alone", alone) or here, said, "store"))
    monkeypatch.setattr(L, "links", fits(L.links, lambda plan, rank, rooms, shared, run, home, pieces: setattr(world, "pieces", pieces) or hung, said, "links"))
    monkeypatch.setattr(L, "ways", fits(L.ways, lambda **_k: "ways", said, "ways"))
    monkeypatch.setattr(L, "window_bytes", fits(L.window_bytes, lambda plan, card, table, home: 512, said, "window"))
    monkeypatch.setattr(TOOLS, "station_of", lambda rank, device: "station")
    monkeypatch.setattr(TOOLS, "_neighbours", lambda rank: (None, {}, []))
    monkeypatch.setattr(TOOLS.CardTools, "_expert_bytes", staticmethod(lambda blocks: 64))
    monkeypatch.setattr(X, "Together", fits(X.Together, lambda device, hidden, inter, shards: kernel, said, "kernel"))
    return world


def order(prompt=7, cut=CUT, n=120, pieces=3, place=1.0):
    return S.StageOrder(Plan(TOOLS.cut_of(cut), n, 0.0, {"place": place}), n, 6, prompt, tuple((n * k, n, 69 if k == pieces - 1 else 0) for k in range(pieces)))


def test_a_prompt_on_a_partner_card(parts):
    """In the order the service calls: what stays (the tables of a kernel's places) is made outside the room, the room goes back when nobody copies into it any more."""
    w, t, o = parts, TOOLS.CardTools(parts.kind, 1, "cpu"), order()
    w.head[ST.OPEN] = 7
    room = t.room(o, [4], contextlib.nullcontext)
    assert w.kernel.known == [w.store.ring, "own 4"] and "in the room" not in w.said and w.alone is False
    sizes = w.sizes[0]
    assert set(sizes) == {"weights", "tables", "streams", "ring", "work", "window"} and sizes["ring"] == 6 * 64 and sizes["window"] == 512 and all(v >= 0 for v in sizes.values())
    assert sizes["streams"] >= 120 * M.token_bytes(t.model.cfg) - 120 * 4 * t.model.cfg.index_topk
    with t.inside(room):
        links = t.links(o, room)
        model = t.weights(o, [4], room)
        supply = t.supply(o, [4], room)
    assert links is w.hung and model is t.model and model.state is not None and supply.turns * supply.wave <= 6 and supply.wave <= TOOLS.WAVE
    assert w.soon is False                                   # (a piece comes to another partner card first)
    assert w.pieces == 3                                     # (a card that lends a window knows when the last one is through)
    supply.close(), model.close()
    assert t.owes(types.SimpleNamespace(owes=7)) == 7
    t.give_back(room)
    t.leave()
    assert w.kernel.known == ["own 4"] and w.hung.clear_ < 0                                  # (the ring's tables are forgotten, its own stay)
    order_of = [x for x in w.said if x in ("room", "store", "ring", "place 3", "links", "kernel open", "kernel close", "ring back", "room back")]
    assert order_of == ["room", "store", "ring", "place 3", "links", "kernel open", "kernel close", "ring back", "room back"]
    assert w.said.index("kernel") < w.said.index("room back") and w.said.count("kernel") == 1


def layers_of(card, live, n=12, each=1 << 30):
    """A card of ``n`` layers with ``live`` experts in each."""
    a = {l: R.Layer(l, l * each, each, {"w13": (0, 40, 8), "w2": (512, 24, 8)}) for l in range(n)}
    return types.SimpleNamespace(rank=card, layers=a, live=lambda l: [(r, r) for r in range(live)], lent=lambda: {}, stock=types.SimpleNamespace(nbytes=1 << 30))


def test_the_experts_of_its_blocks_stay_with_a_card(parts, monkeypatch):
    """The host's word for a prompt: the ring has a slot more for everyone of them who does not stand here, those are cleared behind the opening, and the supply sends for all of them at once."""
    monkeypatch.setattr(TOOLS.CardTools, "_expert_parts", staticmethod(lambda blocks: (40, 24)))
    c = layers_of(1, 2)
    monkeypatch.setattr(R, "card", lambda rank: c)
    w, t, o = parts, TOOLS.CardTools(parts.kind, 1, "cpu"), order(place=0.0)
    o = o._replace(plan=Plan(o.plan.cut, o.plan.width, 0.0, {"stay": 1.0}))
    w.head[ST.OPEN] = 7
    room = t.room(o, [4], contextlib.nullcontext)
    n = w.kind.experts - 2
    assert t.stay == n and w.sizes[0]["ring"] == (6 + n) * 64 and w.store.ring.startswith(f"ring of {6 + n} ") and callable(w.late.when) and w.late.name == "ring"
    assert w.late.when(0, 1) == 0 and w.late.when(6 * 40, 7 * 40) == 6                        # (the slots that turn are needed at once)
    with t.inside(room):
        s = t.supply(o, [4], room)
    assert s.places == (6, n) and s.turns * s.wave <= 6
    s.close(), t.give_back(room)
    t.room(order(place=0.0), [4], contextlib.nullcontext)                                     # (the next prompt's word is another one)
    assert t.stay == 0 and w.sizes[1]["ring"] == 6 * 64 and w.late is None and w.clear is None
    t.give_back(None)
    alone = S.StageOrder(Plan(TOOLS.cut_of("1:1"), 64, 0.0, {"stay": 1.0}), 64, 6, 1, ((0, 64, 0), (64, 64, 8)))
    t.room(alone, [4], contextlib.nullcontext)
    assert t.stay == 0                                       # (nobody has said in a rehearsal who stands where)


def test_a_card_says_what_it_has_to_give(parts, monkeypatch, tmp_path):
    """By its own sizes, for every run of blocks: the host reckons with them for any width, any prompt."""
    monkeypatch.setenv("FLLIPER_FORMHP_SHM_DIR", str(tmp_path)), monkeypatch.setenv(TOOLS.ENV_PLACES, "2"), monkeypatch.setenv(TOOLS.ENV_STAY, "0")
    monkeypatch.setattr(TOOLS.CardTools, "_expert_parts", staticmethod(lambda blocks: (40, 24)))
    c, t = layers_of(1, 2), TOOLS.CardTools(parts.kind, 1, "cpu")
    monkeypatch.setattr(R, "card", lambda rank: c)
    t.begins()
    got = TOOLS.gives(1)
    last = parts.kind.blocks
    assert got.stock == 1 << 30 and [a[1] for a in got.above] == [2 * 64] * (12 - last) and TOOLS.gives(2) is None and f"1:{last}" not in got.stage
    others = [TOOLS.Segment(r, last - 1, last - 1) for r in sorted({s.rank for s in TOOLS.cut_of(CUT)} - {0, 1})]
    for (a, e), n, tokens, before in (((2, 4), 12288, 200_000, 0), ((4, 5), 20480, 500_000, 40_960), ((3, 6), 9216, 90_112, 8192)):
        cut = (TOOLS.Segment(0, 0, a), TOOLS.Segment(1, a, e), *others, TOOLS.Segment(0, e, last))
        o = S.StageOrder(Plan(cut, n, 0.0, {"places": 2.0}), n, 0, 1, ((before, n, 0), (tokens - n, n, 1)))
        real = sum(t.sizes(o, range(a, e), n, window=TOOLS.WINDOW).values())
        assert abs(got.needs([TOOLS.Segment(1, a, e)], n, tokens, before) - real) <= real // 50 + 8192, (a, e)
    c.stock.nbytes = 5
    t._say(c, sorted(c.layers)[last:])
    assert TOOLS.gives(1).stock == 5
    # somebody turns the switch while the server runs: behind the first prompt that says so the card tells its sizes for so many places
    parts.head[ST.OPEN] = 7
    before, o = TOOLS.gives(1).stage, order(place=0.0)
    room = t.room(o, [4], contextlib.nullcontext)
    t.give_back(room), t.leave()
    now = TOOLS.gives(1).stage
    assert t.places == 1 and sorted(now) == sorted(before) and all(now[k][1] < before[k][1] for k in now) and sorted(t.said) == [1, 2]


def test_a_card_that_fails_in_the_middle_of_its_sizes_has_said_nothing(parts, monkeypatch, tmp_path, caplog):
    """MUTANT (what there was stands for the whole): the runs that are missing would read as "does not fit" ever after."""
    monkeypatch.setenv("FLLIPER_FORMHP_SHM_DIR", str(tmp_path)), monkeypatch.setenv(TOOLS.ENV_STAY, "0")
    monkeypatch.setattr(TOOLS.CardTools, "_expert_parts", staticmethod(lambda blocks: (40, 24)))
    c, t, n = layers_of(1, 2), TOOLS.CardTools(parts.kind, 1, "cpu"), []
    monkeypatch.setattr(R, "card", lambda rank: c)
    sizes = t.sizes
    t.sizes = lambda *a, **k: sizes(*a, **k) if n.append(1) or len(n) != 30 else (_ for _ in ()).throw(RuntimeError("not now"))
    with caplog.at_level(logging.WARNING):
        t.begins()
    assert "not now" in caplog.text and TOOLS.gives(1) is None and not t.said
    t.begins()
    assert len(TOOLS.gives(1).stage) > 10


def test_a_room_that_cannot_be_used_goes_back_at_once(parts):
    """The host has not said where the experts stand now: by older tables a card would read somebody else."""
    t = TOOLS.CardTools(parts.kind, 1, "cpu")
    parts.head[ST.OPEN] = 6
    with pytest.raises(RuntimeError, match="has not said"):
        t.room(order(7), [4], contextlib.nullcontext)
    assert parts.said[-1] == "room back" and t.here is None
    alone = S.StageOrder(Plan(TOOLS.cut_of("1:1"), 64), 64, 6, 1, ((0, 64, 0), (64, 64, 8)))
    t.room(alone, [4], contextlib.nullcontext)                                                # (a rehearsal has no host, and says so to the store)
    assert parts.alone is True


def test_whoever_moved_in_goes_home_in_front_of_the_room(parts):
    """Also where the prompt broke off before a supply was made: the way home needs the ring, which lies in the room."""
    t = TOOLS.CardTools(parts.kind, 1, "cpu")
    parts.head[ST.OPEN] = 7
    room = t.room(order(), [4], contextlib.nullcontext)
    t.give_back(room)
    assert parts.said[-2:] == ["ring back", "room back"] and t.here is None and "place 3" in parts.said
    parts.said.clear()
    t.give_back(t.room(order(place=0.0), [4], contextlib.nullcontext))                        # (the host's word for a prompt: nobody moves in)
    assert "ring back" in parts.said and not any(str(x).startswith("place") for x in parts.said)


def test_an_opening_that_breaks_off_sends_everybody_home(parts, monkeypatch):
    t = TOOLS.CardTools(parts.kind, 1, "cpu")
    parts.head[ST.OPEN] = 7
    here = ST.stage_here([4], alone=False)
    place, done = here.place, here.done

    def breaks(*a, **k):
        place(*a, **k)
        raise RuntimeError("no more link")

    here.place = breaks
    with pytest.raises(RuntimeError, match="no more link"):
        t.room(order(), [4], contextlib.nullcontext)
    assert parts.said[-2:] == ["ring back", "room back"]

    def lost():
        done()
        raise LookupError("somebody is not back")

    here.done = lost
    with pytest.raises(LookupError):                         # (what the service calls a lost card)
        t.room(order(), [4], contextlib.nullcontext)
    assert t.here is None and parts.said[-1] == "ring back"


def test_a_room_somebody_still_writes_into_stays(parts, monkeypatch):
    monkeypatch.setattr(TOOLS, "TOUCH_S", 0.02)
    t = TOOLS.CardTools(parts.kind, 1, "cpu")
    parts.head[ST.OPEN] = 7
    room = t.room(order(), [4], contextlib.nullcontext)
    t.links(order(), room)
    parts.hung.clear_ = 1 << 30
    with pytest.raises(RuntimeError, match="still copies"):
        t.give_back(room)
    assert "room back" not in parts.said


def test_only_what_the_card_computes_is_rehearsed(parts, monkeypatch):
    monkeypatch.delenv(TOOLS.ENV_CUT, raising=False)
    assert TOOLS.CardTools(parts.kind, 1, "cpu").probes() == [(4, 5)]                          # (block 4 is what the cut gives card 1: one that reads, no source and no search)
    monkeypatch.setenv(TOOLS.ENV_CUT, "0:2 1:4 0:5")
    assert TOOLS.CardTools(parts.kind, 1, "cpu").probes() == [(2, 3), (3, 4)]
    assert TOOLS.CardTools(parts.kind, 4, "cpu").probes()                                      # (a card without a part in it stands by for another cut)


def test_the_hosts_line(parts, monkeypatch):
    """Its parts are made once, the depot in front of the board: a card that finds the board finds the depot."""
    from flliper.srt import formhp_peerwake as PW

    w, rung = parts, []
    monkeypatch.setattr(ST, "host_depot", fits(ST.host_depot, lambda **k: w.said.append(k) or "depot", w.said, "depot"))
    monkeypatch.setattr(ST, "host_store", fits(ST.host_store, lambda device, own, blocks: types.SimpleNamespace(store=w.store), w.said, "host store"))
    monkeypatch.setattr(S, "Board", types.SimpleNamespace(create=fits(S.Board.create, lambda **_k: w.said.append("board") or "board", w.said, "board made")))
    monkeypatch.setattr(PW, "ring_idle", lambda: rung.append("idle")), monkeypatch.setattr(PW, "ring_busy", lambda: rung.append("busy"))
    h = TOOLS.host_line("home", w.kind, "cpu", lambda b: b, range(3), 64, 32, checkpoint="folder", rows=range(5))
    assert h.checkpoint == "folder"
    assert h.depot == "depot" and h.kernel is w.kernel and h.line.home == "home" and h.line.supply.wave == 32 and h.line.stages is h.stages
    assert w.kernel.known == ["own 0", "own 1", "own 2", "own 3", "own 4"] and w.said.index("depot") < w.said.index("board made")
    h.stages.rest(True), h.stages.rest(False)
    assert rung == ["idle", "busy"]
    assert h.line._links(order()) is w.hung


def test_which_models_have_stages(tmp_path):
    assert TOOLS.kind_of(str(tmp_path)) is None
    (tmp_path / "config.json").write_text('{"architectures": ["SomethingElse"]}')
    assert TOOLS.kind_of(str(tmp_path)) is None
    assert TOOLS.level() == 1 and PD.CUT.count(":") == 7


def test_no_prompt_goes_through_all_cards_where_a_decode_may_compute_beside_it(monkeypatch, caplog):
    """RED before: with FLLIPER_FORMHP_PREFILL_FIRST=0 the pipeline took prompts, and a decode beside one reads experts that have made room for it. Every model's lead asks here in front of a prompt, every partner card at the boot."""
    first, beside = "FLLIPER_FORMHP_PREFILL_FIRST", "FLLIPER_FORMHP_PDCONC"
    for name in (TOOLS.ENV, first, beside):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(TOOLS, "_SAID", [], raising=False)
    with caplog.at_level(logging.WARNING):
        assert TOOLS.level() == 1 and not caplog.records, "as it comes a prompt is computed alone"
        monkeypatch.setenv(first, "0")
        for asked in ("0", "1", "2"):
            monkeypatch.setenv(TOOLS.ENV, asked)
            assert TOOLS.level() == 0
        assert [first in r.getMessage() for r in caplog.records] == [True], "said once, with the switch's name"
        monkeypatch.setenv(beside, "0")
        assert TOOLS.level() == 2, "nobody decodes beside a prompt then either"
        monkeypatch.delenv(beside), monkeypatch.setenv(first, "1")
        assert TOOLS.level() == 2, "asked anew every time"
    assert len(caplog.records) == 1


def test_a_partner_card_has_no_stage_where_a_decode_may_compute_beside_a_prompt(tmp_path, monkeypatch):
    asked = []
    monkeypatch.setattr(TOOLS, "kind_of", lambda folder: asked.append(folder) or "a kind"), monkeypatch.setattr(S, "wanted", lambda _make, _rank: None)
    monkeypatch.setenv(TOOLS.ENV, "1")
    assert TOOLS.wanted_here(str(tmp_path), 1, "cpu") and len(asked) == 1
    monkeypatch.setenv("FLLIPER_FORMHP_PREFILL_FIRST", "0")
    assert not TOOLS.wanted_here(str(tmp_path), 1, "cpu") and len(asked) == 1
