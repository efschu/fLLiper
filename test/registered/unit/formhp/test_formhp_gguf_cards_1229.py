# SPDX-License-Identifier: Apache-2.0
"""GGUF experts change cards without the host's RAM: every pair of the 5090, two 3080s and two V100s, in layers whose experts have three different sizes (UD-IQ1_S), by the real loaders, lane board, landing areas and
exchange over stand-in cards. RED before: a 3080 asked the other card for the ggml types of a row, which no card hands out (``KeyError: 'tt'``), and went over the RAM."""

from __future__ import annotations

import functools
import os
import sys
from types import SimpleNamespace as NS

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402
import test_formhp_card_alike_1228 as TA  # noqa: E402             (the exchange over stand-in cards)
import test_formhp_card_direct_1228 as TD  # noqa: E402            (the cards' memory, pins, cuIpc, and ranks as threads)
import test_formhp_gguf_exchange_1229 as GX  # noqa: E402          (UD-IQ1_S's three kinds of layers)
import test_formhp_v100_formats_1107 as FT  # noqa: E402
import test_formhp_v100_land_block_1116 as T16  # noqa: E402
import torch  # noqa: E402

from flliper.srt import expfmt as EF  # noqa: E402
from flliper.srt.expfmt.formats import gguf as fg  # noqa: E402
from flliper.srt.expfmt.kernel_impl.gguf_arena import GgufArenaBlock  # noqa: E402
from flliper.srt.layers.moe import formhp_arena_1cat_raw as RAW  # noqa: E402
from flliper.srt.layers.moe import formhp_bufswap_exec as BX  # noqa: E402
from flliper.srt.layers.moe import formhp_bufswap_lanes as LN  # noqa: E402
from flliper.srt.layers.moe import formhp_bufswap_peer as BP  # noqa: E402
from flliper.srt.layers.moe import formhp_card_direct as CD  # noqa: E402
from flliper.srt.layers.moe import formhp_card_paths as CP  # noqa: E402
from flliper.srt.layers.moe import formhp_onecat_tier as OT  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_direct as sd  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

CPU, H, I, K, N, L = torch.device("cpu"), 512, 256, 2, 3, 3      # rows a layer and card (the last one is free), layers
E = 5 * (N - 1)
_memory, quiet = pytest.fixture(autouse=True)(getattr(TD._cards, "__wrapped__", TD._cards)), TA.quiet
rb = fg.gt.row_bytes


def home(rank, j):
    return (N - 1) * rank + j


def bytes_of(bank, l, e):
    """An expert as the checkpoint has him, by the fields of a card's row."""
    g, u, d = (torch.from_numpy(bank[l][p][e].copy()) for p in ("gate", "up", "down"))
    return {"w13": torch.cat([g, u]), "w2": d}


@pytest.fixture
def world(tmp_path, monkeypatch, quiet, _memory):
    """The five cards behind their start. ``mods[rank]`` = {layer: its rows}, ``libs[rank]`` = a V100's library, ``paths[rank]``, ``lanes[rank]``."""
    d, bank = FT._mk_dir(tmp_path, GX.TYPES, H, I, E, K)
    monkeypatch.delenv("FLLIPER_FORMHP_EXPERT_FORMAT", raising=False)
    EF.set_current(EF.FORMATS["gguf"])
    fg.set_boot_checkpoint(d)
    monkeypatch.setattr(sd, "_fmt", lambda: EF.FORMATS["gguf"])
    monkeypatch.setattr(sd, "born_world", lambda: 5)
    for k, v in (("L", L), ("N", N), ("E", E)):
        monkeypatch.setattr(TA, k, v)
    names, keep, mods, libs = dict(sd._field_params()), [], {}, {}

    def alloc(size):
        keep.append(torch.zeros(size, dtype=torch.uint8))
        return (int(keep[-1].data_ptr()), 0, size), keep[-1]

    for r in range(3):
        mods[r] = CP.born_library(range(L), lambda l: [("w13", (N, 2 * I, rb(int(GX.TYPES[l][0].value), H)), torch.uint8), ("w2", (N, H, rb(int(GX.TYPES[l][2].value), I)), torch.uint8)], world=5, alloc=alloc)
        for l in range(L):
            for j in range(N - 1):
                for f, t in bytes_of(bank, l, home(r, j)).items():
                    getattr(mods[r][l], names[f])[j].copy_(t)
    monkeypatch.setattr(FT.XG.V100ExpertsGguf, "BORN_ON", ("cpu",))
    real, blocks = CD.allocator, {}
    for r, bdf in TD.BDF.items():
        monkeypatch.setattr(CD, "allocator", functools.partial(real, device=CPU, driver=TD._Pin(bdf, tuple(TD.BDF.values()))))
        libs[r] = FT.XG.V100ExpertsGguf(d, {l: [home(r, j) for j in range(N - 1)] for l in range(L)}, CPU, selection=FT.F.select_for_checkpoint(d), ops=FT.GgmlOpsRef(), log=lambda s: None, spare=1)
        blocks[r], mods[r] = CD._BLOCK[0], libs[r].born
    monkeypatch.setattr(CD, "allocator", real)
    monkeypatch.setattr(TD, "_plain", lambda seed: mods[0 if seed == 9 else seed])                     # (the ranks' rows, as TD._open asks for them)
    monkeypatch.setattr(TD, "_arena", lambda bdf, r: (mods[r], blocks[r]))
    paths, _libs, w = TD._open(monkeypatch)
    w.tls.r = 0
    c = NS(paths=paths, mods=mods, libs=libs, lanes={r: p.lanes for r, p in enumerate(paths)}, w=w, bank=bank, dir=d)
    yield c
    EF.set_current(None)
    fg.set_boot_checkpoint(None)


def row(c, rank, l, j):
    return c.libs[rank].read_slot(l, j) if rank > 2 else CP._rows_of(c.mods[rank][l], j)


def holds(c, rank, l, j, e):
    want = bytes_of(c.bank, l, e)
    got = row(c, rank, l, j)
    return set(got) == set(want) and all(torch.equal(got[f], t) for f, t in want.items())


def as_blocks(c):
    """The arenas of the 5090 and the 3080s as their tiers have them: with the types of every row."""
    names = dict(sd._field_params())
    return lambda mod: next(GgufArenaBlock(w13=getattr(mod, names["w13"]), w2=getattr(mod, names["w2"]), t1=int(tt[0].value), t3=int(tt[1].value), t2=int(tt[2].value))
                            for r in range(3) for l, tt in enumerate(GX.TYPES) if c.mods[r][l] is mod)


def test_every_pair_of_cards_has_a_way_and_the_landing_area_fits_the_largest(world):
    p = world.paths[0]
    assert CP.over_ram(p, 4) == {}, CP.over_ram(p, 4)
    assert {(a, b): p.way(a, b)[0] for a in range(-1, 4) for b in range(-1, 4) if a != b and {a, b} <= {2, 3}} == {(2, 3): "nvidia", (3, 2): "nvidia"}
    geo, size = p.station.geo, [sum(int(t.numel()) for t in bytes_of(world.bank, l, 0).values()) for l in range(L)]
    assert len(set(size)) == L and geo.stride >= max(size) and [sum(b for _o, b in geo.off[l][0].values()) for l in range(L)] == size
    assert all(set(world.mods[r][l]._formhp_direct_arena.layout.fields) >= {"w13", "w2"} for r in range(5) for l in range(L))


@pytest.fixture
def exchange(world, monkeypatch):
    monkeypatch.setattr(TA, "block", as_blocks(world))
    eng, ings = TA.Engine(monkeypatch), {r: RAW.V100RawIngest(x, log=None) for r, x in world.libs.items()}

    def v100(board):
        return [BP.V100PayloadLoader(ings[r], board, r - 1, torch.zeros(8, dtype=torch.uint8), data=NS(_shadow={}, _shadow_at={}, seat=r - 1, mailbox=NS(bar=world.lanes[r]))) for r in (3, 4)]

    with T16._streams():
        bx, loaders = TA.host(world, v100=v100)
        bx.v100_ring = LN.RING_MARLIN                          # (one form everywhere, as the start says it)
        yield NS(c=world, bx=bx, loaders=loaders, ings=ings, eng=eng)


@pytest.mark.parametrize("l", range(L), ids=["6.6 MiB's", "7.3 MiB's", "8.7 MiB's"])
def test_an_expert_goes_from_every_card_to_every_other_with_his_own_bytes(exchange, l):
    x, c = exchange, exchange.c
    neighbours = {r: [home(r, j) for j in range(N - 1)] for r in range(5)}
    for to in range(5):
        for source in range(5):
            if to == source:
                continue
            e = home(source, 1)
            assert TA.launch(x.bx, (e, source, 1, to, N - 1), l=l) is not None, (to, source, x.bx._launch_miss)
            assert TA.rounds(x.bx, x.loaders) is not None, (to, source, [f.moves for f in x.bx.flights])
            assert holds(c, to, l, N - 1, e) and all(holds(c, r, k, j, neighbours[r][j]) for r in range(5) for k in range(L) for j in range(N - 1)), (to, source)
            assert not TA.ram(), "over the host's RAM"
            if to > 0:
                data = x.loaders[to - 1].data
                assert data._shadow == {(l, e): N - 1}
                data._shadow.clear(), data._shadow_at.clear()
            if to > 2:
                x.ings[to].owner[l][N - 1], x.ings[to].state[l][N - 1] = -1, RAW.FREE
            for t in row(c, to, l, N - 1).values():
                t.zero_()
            x.bx.flights = []
    assert not BX.STATS.get("launch_dst_refused")


def test_behind_the_rows_of_a_v100_stays_zero_what_its_kernels_read_there(world):
    """The cards have checked their ways by then: they write a pattern behind the last field."""
    for lib in world.libs.values():
        for l in range(L):
            arena = lib.born[l]._formhp_direct_arena
            for f, (rows, cols, t) in lib.fields_of(l).items():
                n = lib.G.guard_tail_bytes(t, cols)
                assert (n > 0) == (f == "w2")                  # (H is a whole number of the kernels' steps, I is not)
                end = int(lib.f[f][l].data_ptr()) + int(lib.f[f][l].numel()) - int(arena.buf.data_ptr())
                assert not arena.buf[end: end + n].any() and arena.layout.check_off >= end + n


def test_the_dry_landing_of_a_start_takes_an_expert_smaller_than_its_buffers(world):
    """``formhp_onecat_tier.build_onecat_swap_data``: the buffers are the mailbox's, as large as the largest layer's expert, and the first layer with a free row is one of the smallest."""
    lib, seen = world.libs[3], {}
    was = {(l, j): {f: t.clone() for f, t in lib.read_slot(l, j).items()} for l in range(L) for j in range(N - 1)}
    nb = RAW.payload_nbytes(lib.selection, world.dir)
    assert nb == RAW.V100RawIngest(lib, log=None).codec.nbytes > sum(int(t.numel()) for t in lib.read_slot(0, 0).values()) + 1000
    data = OT.build_onecat_swap_data(lib, NS(codec=NS(nbytes=nb)), 4, 2, object(), profile=NS(name="sm70", arena_io=lambda **kw: seen.update(kw) or NS(ing=kw["ingest"], form=None)),
                                     stream_factory=lambda dev: None, swap_data_cls=lambda mb, arenas, tier, seat, tmap, arena_io=None: NS(io=arena_io), log=lambda s: None)
    assert isinstance(data.io.ing, RAW.V100RawIngest) and (seen["fmt"], seen["mb_mode"], int(seen["buf_down"].numel()), int(seen["buf_up"].numel())) == ("gguf", "payload", nb, nb)
    assert all(torch.equal(t, was[l, j][f]) for l, j in was for f, t in lib.read_slot(l, j).items()) and data.io.ing.free_slots(0) == [N - 1]


@pytest.mark.parametrize("wide,down,rows", [(512, 256, 16), (256, 256, 4), (256, 512, 3)], ids=["w2 fills whole pages", "both fields need it", "w13 alone"])
def test_a_shared_arena_computes_what_one_of_its_own_does(tmp_path, monkeypatch, wide, down, rows):
    """MUTANT (no zeros of its own behind a field): the next field's first expert, or the cards' check pattern, begins where the kernel reads on."""
    d, bank = FT._mk_dir(tmp_path, [(GX.ONE, GX.ONE, GX.ONE), (GX.TWO, GX.TWO, GX.TWO)], wide, down, 18, K)
    held = {0: list(range(rows - 1)), 1: [3, 1]}
    make = lambda: FT.XG.V100ExpertsGguf(d, held, CPU, selection=FT.F.select_for_checkpoint(d), ops=FT.GgmlOpsRef(), log=lambda s: None, spare={0: 1, 1: 0})  # noqa: E731
    own = make()
    monkeypatch.setattr(sd, "_fmt", lambda: EF.FORMATS["gguf"])
    monkeypatch.setattr(sd, "born_world", lambda: 5)
    monkeypatch.setattr(FT.XG.V100ExpertsGguf, "BORN_ON", ("cpu",))
    monkeypatch.setattr(CD, "allocator", functools.partial(CD.allocator, device=CPU, driver=TD._Pin(TD.BDF[3])))
    x = make()
    assert own.born is None and x.born is not None
    for l in x.layers:
        lay, buf = x.born[l]._formhp_direct_arena.layout, x.born[l]._formhp_direct_arena.buf
        buf[lay.check_off:] = 0xFF                              # (what the cards check their ways with)
        for f, (_r, cols, t) in x.fields_of(l).items():
            off, per, n = lay.fields[f]
            tail = x.G.guard_tail_bytes(t, cols)
            assert bool(tail) == (cols % 512 != 0) and not buf[off + per * n: off + per * n + tail].any()
        if wide == 512 and l == 0:
            assert lay.fields["w2"][1] * rows % 4096 == 0 and lay.fields["w2_tail"][0] == lay.fields["w2"][0] + lay.fields["w2"][1] * rows
        gen = torch.Generator().manual_seed(l)
        for T in (1, 5):
            h, w = torch.randn(T, wide, generator=gen).bfloat16(), torch.rand(T, K, generator=gen)
            ids = torch.stack([torch.randperm(18, generator=gen)[:K] for _ in range(T)])
            assert torch.equal(x.partial(l, h, ids, w), own.partial(l, h, ids, w)) and torch.equal(x.decode_into(x.work_for(T), l, h, ids, w), own.decode_into(own.work_for(T), l, h, ids, w))
        for s, e in enumerate(held[l]):
            assert all(torch.equal(t, own.read_slot(l, s)[f]) for f, t in x.read_slot(l, s).items()) and holds(NS(libs={3: x}, bank=bank), 3, l, s, e)
