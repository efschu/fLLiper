# SPDX-License-Identifier: Apache-2.0
"""A grow of the K/V (or a room for a prompt) takes places from the 5090's experts: the coldest go to host RAM, those of the tail move onto their places, and then the table is
edited. The moves go through a buffer on the card. It is taken once, for all layers, before the first place is written (``HostKvElastic._moves_ready``): a card without room for it is
a refusal, and nothing has moved. Taken move by move it could be refused halfway, and the places written by then held other experts than the table said. CPU only."""
from __future__ import annotations

import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

import test_formhp_kv_elastic_1026 as kt  # noqa: E402
from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.srt.layers.moe.formhp_swaps import TierTables  # noqa: E402
from flliper.srt.layers.moe.formhp_tier_map import ExpertTierMap  # noqa: E402
from flliper.srt.pdflip import d_seat_vram as V  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

H, C = ke.TIER_HOST, ke.TIER_CPU
FIELDS = ("w13", "w2", "s13", "s2", "gs13", "gs2")
LAYERS, SLOTS, LOW, BOOT = 3, 40, 20, 1000                    # a grow to HIGH leaves LOW of a layer's SLOTS places: 20 experts leave, the 20 behind them move up
HIGH = BOOT + 10 * (SLOTS - LOW) * 100 * LAYERS                # (one byte per ten tokens, 100 bytes a place)


@pytest.fixture(autouse=True)
def _reset():
    ke.set_boot_tokens(None)
    ke.install(None)
    yield
    ke.set_boot_tokens(None)
    ke.install(None)


class Store(kt.FakeStore):
    """The fields of a place are of different widths, every one holds its expert's own number."""

    def __init__(self):
        super().__init__(LAYERS, SLOTS, 2 * SLOTS)
        for l in range(LAYERS):
            self.host.blocks[l] = types.SimpleNamespace(**{f: torch.full((SLOTS, n), 1000.0 * l) + torch.arange(SLOTS)[:, None] + 1 for f, n in zip(FIELDS, (9, 4, 3, 2, 1, 1))})
            for e in range(SLOTS):
                self.cpu[l][e].v, self.cpu[l][SLOTS + e].v = float(SLOTS + e), float(e)      # the experts of host RAM, and a copy of every one of the card

    def write(self, tier, l, addr, staged):
        if tier == C:
            self.cpu[l][addr].v = float(getattr(staged, "v", staged)) - 1000 * l - 1
        else:
            super().write(tier, l, addr, staged)


def world():
    """Per layer: experts 0..SLOTS-1 on the 5090, place = number, the later the hotter; as many again in host RAM."""
    tier = np.repeat(np.array([[H] * SLOTS + [C] * SLOTS], np.uint8), LAYERS, 0)
    slot = np.repeat(np.array([list(range(SLOTS)) + [-1] * SLOTS], np.int16), LAYERS, 0)
    row = np.repeat(np.array([[-1] * SLOTS + list(range(SLOTS))], np.int32), LAYERS, 0)
    heat = np.repeat(np.array([list(range(1, SLOTS + 1)) + [0] * SLOTS], np.float64), LAYERS, 0)
    live = ExpertTierMap(torch.from_numpy(tier.copy()), torch.from_numpy(slot.copy()), torch.from_numpy(row.copy()))
    arena = ke.ArenaRows([ke._RowTensor(l, "w13", 0x1000 * (l + 1), V.RowTensorGeom(f"L{l}.w13", SLOTS, SLOTS, 100, SLOTS * 100), True) for l in range(LAYERS)],
                         SLOTS, 100, kt.FakeSpans())
    arena.freed = lambda k: (SLOTS - k) * 100 * LAYERS
    kv = types.SimpleNamespace(at=[], need=lambda tokens, boot: (tokens - boot) // 10, mapped=lambda tokens: tokens // 10)
    kv.map = lambda tokens: kv.at.append(tokens) or 0
    store, pub = Store(), []
    ex = ke.HostKvElastic(live_map=live, mirror=TierTables(tier.copy(), slot.copy(), row.copy()), heat=lambda: heat, store=store, publish=lambda cells: pub.append(np.array(cells)),
                          ready=lambda: None, arena=arena, kv=kv, boot_tokens=BOOT, holder={l: ke.row_holders(tier[l], row[l], {SLOTS + e: e for e in range(SLOTS)}) for l in range(LAYERS)},
                          background=False)
    return types.SimpleNamespace(ex=ex, live=live, store=store, pub=pub, heat=heat)


def wrong(w):
    """The experts whose bytes are not where the table says, of both memories: (layer, expert)."""
    bad = []
    for l in range(LAYERS):
        for e in range(2 * SLOTS):
            if int(w.live.tier_of[l][e]) not in (H, C):
                continue                                       # (on a partner card)
            at = int(w.live.slot_of[l][e]) if int(w.live.tier_of[l][e]) == H else int(w.live.cpu_row[l][e])
            have = ([float(x) for f in FIELDS for x in getattr(w.store.host.blocks[l], f)[at].reshape(-1)] if int(w.live.tier_of[l][e]) == H
                    else [float(w.store.cpu[l][at].v) + 1000 * l + 1])
            if set(have) != {1000.0 * l + e + 1}:
                bad.append((l, e))
    return bad


def picture(w):
    ex = w.ex
    return ([getattr(b, f).clone() for b in w.store.host.blocks.values() for f in FIELDS], [t.clone() for t in (w.live.tier_of, w.live.slot_of, w.live.cpu_row)],
            [np.array(x) for x in (ex.mirror.tier_of, ex.mirror.slot_of, ex.mirror.cpu_row)], {l: dict(h) for l, h in ex.holder.items()}, {l: dict(d) for l, d in ex.lent.items()},
            [[r.v for r in rows] for rows in w.store.cpu.values()], (ex.k, ex.tokens, ex.transient, len(w.pub), list(ex.kv.at), len(ex.arena.spans.calls)))


def same(a, b):
    return all(torch.equal(x, y) for i in (0, 1) for x, y in zip(a[i], b[i])) and all(np.array_equal(x, y) for x, y in zip(a[2], b[2])) and a[3:] == b[3:]


class Card:
    """A card with room for so many more buffers; whoever asks behind that gets torch's answer."""

    def __init__(self, monkeypatch, room):
        self.room, self.sizes = room, []
        select, empty = torch.Tensor.index_select, torch.empty

        def take(n):
            if self.room <= 0:
                raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 30.00 MiB")
            self.room -= 1
            self.sizes.append(int(n))

        def _select(t, dim, index):
            take(int(index.numel()) * int(t[0].numel()) * t.element_size())
            return select(t, dim, index)

        def _empty(*size, **kw):
            if kw.get("dtype") is torch.uint8:
                take(size[0])
            return empty(*size, **kw)

        monkeypatch.setattr(torch.Tensor, "index_select", _select)
        monkeypatch.setattr(torch, "empty", _empty)


@pytest.mark.parametrize("room", (0, 1, 5, 14))
def test_wherever_the_card_runs_out_every_expert_is_where_the_table_says(monkeypatch, room):
    w = world()
    before = picture(w)
    Card(monkeypatch, room)
    try:
        w.ex.grow(HIGH)
    except Exception as exc:  # noqa: BLE001 -- the callers of a grow take whatever it raises for a refusal and go on
        assert isinstance(exc, ke.ElasticRefused) and "nothing has moved" in str(exc), repr(exc)
        assert same(before, picture(w))
    assert wrong(w) == []


def test_one_buffer_for_all_layers_and_none_without_a_move(monkeypatch):
    w = world()
    card = Card(monkeypatch, 99)
    ch = w.ex.grow(HIGH)
    assert (ch.k_to, ch.demoted, ch.moved) == (LOW, 20 * LAYERS, 20 * LAYERS) and wrong(w) == []
    assert card.sizes == [ke.MOVE_SLICE * 9 * 4]              # 16 experts of the widest field, once
    w = world()
    w.heat[:] = w.heat[:, ::-1].copy()
    w.heat[:, :SLOTS] = np.arange(SLOTS, 0, -1)               # the tail is the coldest: it leaves, nobody moves
    card.sizes.clear()
    ch = w.ex.grow(HIGH)
    assert (ch.demoted, ch.moved) == (20 * LAYERS, 0) and card.sizes == [] and wrong(w) == []


def test_the_scheduler_goes_on_and_asks_again(monkeypatch):
    w = world()
    ke.install(w.ex)
    monkeypatch.setattr(V, "_engage_kv_cap", lambda alloc, tokens, page: tokens)
    monkeypatch.setattr(V, "max_live_page", lambda alloc: 0)
    monkeypatch.setattr(ke, "resolved_stage_tokens", lambda env=None: (BOOT, HIGH))
    s = kt._sched(waiting_tokens=(HIGH - 500,))
    before = picture(w)
    with monkeypatch.context() as m:
        Card(m, 8)
        ke.scheduler_tick(s)
        if w.ex.tokens != HIGH:                                # (a buffer per move: the eighth is in the second layer)
            assert same(before, picture(w))
        Card(m, 0)
    assert getattr(s, "_formhp_kvelastic_broken", None) is None and wrong(w) == []
    w = world()
    ke.install(w.ex)
    s = kt._sched(waiting_tokens=(HIGH - 500,))
    with monkeypatch.context() as m:
        Card(m, 0)
        ke.scheduler_tick(s)
    assert w.ex.tokens == BOOT and getattr(s, "_formhp_kvelastic_broken", None) is None and "nothing has moved" in w.ex.last_refusal
    ke.scheduler_tick(s)
    assert w.ex.tokens == HIGH and wrong(w) == []


def test_a_room_that_is_refused_leaves_the_room_as_it_was(monkeypatch):
    w = world()
    before = picture(w)
    with monkeypatch.context() as m:
        Card(m, 0)
        with pytest.raises(ke.ElasticRefused, match="nothing has moved"):
            w.ex.set_transient(20 * 100 * LAYERS)
    assert same(before, picture(w))
    assert w.ex.set_transient(20 * 100 * LAYERS).moved == 20 * LAYERS and w.ex.k == LOW and wrong(w) == []


def converter(kind):
    """The three ways an expert's bytes go down into a row: one by one through the host, a list, or into the row as they come."""
    if kind == "host":
        return None

    def down(blk, slots):
        return [types.SimpleNamespace(v=float(blk.w13[s, 0]), gu=torch.zeros(1), down=torch.zeros(1)) for s in slots]

    mv = types.SimpleNamespace(mode="gpu", batch=2, cpu_to_marlin_stacked=lambda rows: None, slots_to_cpu=down)
    if kind == "into":
        mv.slots_to_cpu_into = lambda blk, slots, sink: [sink(i, g) for i, g in enumerate(down(blk, slots))] and None
    return mv


@pytest.mark.parametrize("kind", ("host", "list", "into"))
def test_a_row_that_was_written_for_a_refused_grow_is_not_the_one_befores(monkeypatch, kind):
    """X went from host RAM to a partner card, his row is free and still says X. A grow writes another expert into it and is refused. X comes to the 5090 and has to leave it again."""
    monkeypatch.setattr(ke, "grow_standby_band", lambda: 1.0)      # the coldest leaves, copy or no copy
    w = world()
    w.store.mover = converter(kind)
    ex, x, row, y = w.ex, 2 * SLOTS - 1, SLOTS - 1, SLOTS - 1
    maps = [(t.numpy(), np.asarray(m)) for t, m in ((w.live.tier_of, ex.mirror.tier_of), (w.live.slot_of, ex.mirror.slot_of), (w.live.cpu_row, ex.mirror.cpu_row))]

    def put(e, tier, slot, cpu_row):
        for pair, v in zip(maps, (tier, slot, cpu_row)):
            for m in pair:
                m[0][e] = v

    put(x, kt.P1, 5, -1)
    del ex.holder[0][SLOTS]                                    # expert 0, the first to leave, has no copy: he is written into the first free row
    assert ex.holder[0][row] == x
    with monkeypatch.context() as m:
        Card(m, 0)
        with pytest.raises(Exception, match="nothing has moved|out of memory"):
            ex.grow(HIGH)
    assert w.store.cpu[0][row].v == 0.0
    put(y, kt.P1, 5, -1)
    put(x, H, SLOTS - 1, -1)
    for f in FIELDS:
        getattr(w.store.host.blocks[0], f)[SLOTS - 1] = x + 1
    w.heat[0, x] = 0.5                                         # the coldest of the card now
    assert wrong(w) == []
    ex.grow(HIGH)
    assert int(w.live.tier_of[0][x]) == C and wrong(w) == []
    assert [(l, r, e) for l, h in ex.holder.items() for r, e in h.items() if w.store.cpu[l][r].v != e] == []


def test_the_buffer_is_booked_with_the_other_side_posts(monkeypatch):
    w = world()
    assert cf.moves_bytes() == 0 and w.ex.move_buffer_bytes() == 0                     # no executor; no card
    ke.install(w.ex)
    base = cf.side_transient_bytes()[0]
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    want = ke.MOVE_SLICE * 9 * 4
    assert w.ex.move_buffer_bytes() == want and cf.side_transient_bytes()[0] - base == want
    monkeypatch.setattr(w.ex, "_move_buffer", 48 << 20, raising=False)
    assert cf._ahead_text(cf.side_transient_bytes()[0]).endswith("+ moves 48")


def test_the_moves_are_those_of_one_by_one(monkeypatch):
    """Two slices and a rest, fields of every width, a float32 sidecar: byte for byte what a loop of single copies makes."""
    def run(at_once):
        monkeypatch.setattr(ke, "handback_async_on", lambda: at_once)
        blk = types.SimpleNamespace(gs13_f32=torch.arange(100, dtype=torch.float32), gs2_f32=torch.arange(100, 200, dtype=torch.float32)[:, None],
                                    **{f: (torch.arange(100 * n).reshape(100, n) * 3 % 251).to(dt) for f, n, dt in zip(FIELDS, (17, 8, 5, 3, 1, 1), (torch.uint8, torch.int16, torch.float32) * 2)})
        ex = types.SimpleNamespace(store=types.SimpleNamespace(host=types.SimpleNamespace(blocks={0: blk, 1: blk})), _move_sources_guard=lambda l, mv: None)
        ex._move = types.MethodType(ke.HostKvElastic._move, ex) if not at_once else lambda *a: pytest.fail("every field of this form goes in pieces")
        ke.HostKvElastic._move_many(ex, 0, [(e, 99 - e, e) for e in range(37)])
        return {f: getattr(blk, f).clone() for f in FIELDS + ("gs13_f32", "gs2_f32")}

    a, b = run(True), run(False)
    assert all(torch.equal(a[f], b[f]) for f in a) and float(a["gs13_f32"][0]) == 99.0
