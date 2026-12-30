"""nemochonk-422b-1223: every card reads every other card's expert slots (formhp_card_paths) -- pairs, the pull, the loaders, the executor's routes. CPU."""
import ctypes
import os
import sys
import threading
from types import SimpleNamespace as NS

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pytest
import torch

from flliper.srt.expfmt import entry as E
from flliper.srt.layers.moe import formhp_bufswap_exec as BX
from flliper.srt.layers.moe import formhp_bufswap_lanes as LN
from flliper.srt.layers.moe import formhp_bufswap_peer as BP
from flliper.srt.layers.moe import formhp_card_paths as CP
from flliper.srt.layers.moe import formhp_swap_direct as sd

FIELDS = {"w13": (24,), "w2": (16,), "su13": (4,), "sv13": (4,), "su2": (2,), "sv2": (2,)}
N, L = 5, 2


@pytest.fixture(autouse=True)
def _exl3(monkeypatch):
    monkeypatch.setattr(sd, "_fmt", lambda: E.entry_named("exl3"))


def _lib(seed):
    bufs = []

    def alloc(size):
        t = torch.zeros(size, dtype=torch.uint8)
        bufs.append(t)
        return (int(t.data_ptr()), 0, size), t

    m = CP.born_library(range(L), lambda _l: [(f, (N,) + s, torch.int16) for f, s in FIELDS.items()], world=5, alloc=alloc)
    g = torch.Generator().manual_seed(seed)
    for l in m:
        for t in m[l].views.values():
            t.copy_(torch.randint(-9999, 9999, t.shape, generator=g, dtype=torch.int32).to(torch.int16))
    return m


def test_the_library_is_born_in_one_allocation_a_layer_under_the_modules_names():
    m = _lib(1)
    for l in range(L):
        a = m[l]._formhp_direct_arena
        assert sd._born_intact(m[l], l, a) == "" and set(a.layout.fields) == set(FIELDS) and a.layout.size - a.layout.check_off >= 5 * sd.CHECK_SLOT
        lay, why = sd.adopt_born(m[l], l, a)
        assert why == "" and lay.expert_bytes == 2 * sum(s[0] for s in FIELDS.values())


class _World:
    def __init__(self, n):
        self.b, self.box, self.tls = threading.Barrier(n, timeout=20), [None] * n, threading.local()

    def gather(self, _g, obj):
        self.box[self.tls.r] = obj
        self.b.wait()
        out = list(self.box)
        self.b.wait()
        return out


def _open(monkeypatch, *, garble=None, refuse_m=False):
    """Five ranks (5090, two 3080s, two V100s) as threads; the stand-in BAR1 is the other rank's tensor."""
    from flliper.srt.distributed.device_communicators import barlink_bar1 as bb
    from flliper.srt.distributed.device_communicators import barlink_user_region as ur

    w, libs = _World(5), {r: _lib(r) for r in range(1, 5)}
    monkeypatch.setattr(sd, "_gather", w.gather)

    class Cuda:
        def memcpy_async(self, d, s, n, _st):
            ctypes.memmove(int(d), int(s), int(n))
            if garble is not None and w.tls.r == garble:
                ctypes.memset(int(d), 0x5A, 1)

    monkeypatch.setattr(bb, "_Cuda", Cuda)
    reg = lambda opt: NS(opt_sources=list(opt), ptr=lambda r, i: int(libs[r][i]._formhp_direct_arena.buf.data_ptr()))

    def opened(_g, _d, _own, *, sources, name, group="", report=None, optional_sources=()):
        w.gather(None, None)
        return None if (refuse_m and name.endswith("-m")) else reg(optional_sources)

    monkeypatch.setattr(ur, "open_adopted_regions", opened)
    out, errs = [None] * 5, []

    def body(r):
        w.tls.r = r
        try:
            out[r] = CP.open_paths(None, torch.device("cpu"), NS(region=reg([1, 2]) if r < 3 else reg([])), rank=r, host_rank=0, peers=[1, 2, 3, 4], members=[3, 4],
                                   world=5, mods=libs.get(r, {}))
        except BaseException as exc:  # noqa: BLE001
            errs.append((r, exc))
            w.b.abort()

    ts = [threading.Thread(target=body, args=(r,)) for r in range(5)]
    [t.start() for t in ts], [t.join(40) for t in ts]
    assert not errs, errs
    return out, libs, w


def test_every_directed_pair_is_checked_and_a_pull_brings_the_other_cards_row(monkeypatch):
    out, libs, w = _open(monkeypatch)
    want = {(a, b) for a in (-1, 0, 1, 2, 3) for b in range(4) if a != b}
    assert all(set(p.gbps) == want for p in out)
    for reader, source in ((1, 0), (3, 1), (0, 2), (2, 3)):                         # 3080 <- 3080, V100 <- 3080, 3080 <- V100, V100 <- V100
        w.tls.r = reader + 1
        rows = {f: torch.zeros(s, dtype=torch.int16) for f, s in FIELDS.items()}
        out[reader + 1].pull(source, 1, 3, rows)
        assert all(torch.equal(rows[f], libs[source + 1][1].views[f][3]) for f in FIELDS)
    with pytest.raises(sd.SeatLaneError):
        out[1].pull(1, 0, N, rows)


def test_a_reader_whose_bytes_are_wrong_has_no_pair_and_the_others_keep_theirs(monkeypatch):
    out, _l, _w = _open(monkeypatch, garble=2)                                       # rank 2 = seat 1
    assert all(a != 1 for a, _b in out[0].gbps) and (0, 1) in out[0].gbps and (3, 0) in out[0].gbps


def test_v100s_that_cannot_map_the_3080s_still_give_their_rows(monkeypatch):
    out, _l, _w = _open(monkeypatch, refuse_m=True)
    g = out[0].gbps
    assert (2, 0) not in g and (3, 1) not in g and (0, 2) in g and (3, 2) in g and (-1, 3) in g


def test_out_of_the_slow_card_ram_is_the_source_into_it_the_cards_are():
    p = CP.CardPaths(None, None, None, -1)
    p.gbps = {(-1, 0): 24.0, (-1, 2): 11.1, (-1, 3): 1.6, (2, 0): 11.0, (2, 3): 1.6, (3, 0): 1.6, (3, 2): 1.6}
    assert p.ok(-1, 0) and p.ok(-1, 2) and not p.ok(-1, 3) and not p.ok(2, 3) and p.ok(3, 0) and p.ok(3, 2) and not p.ok(0, 3)
    p.off.add((3, 0))
    assert not p.ok(3, 0)
    lanes, ex = NS(paths=p, has_seat=lambda s: s in (0, 1)), object.__new__(BX.BufSwapHost)
    p.layouts, ex.v100 = {s: {} for s in range(4)}, {4, 5}
    seat = {1: 0, 2: 1, 4: 2, 5: 3}
    assert ex._p2p_route(0, 4, seat, lanes) is None, "it reads that card's rows, but the check of its writes has not passed"
    p.writes = {(-1, 2): 11.0, (-1, 3): 1.6}
    assert ex._p2p_route(0, 4, seat, lanes) == (2, True) and ex._p2p_route(4, 0, seat, lanes) == (2, False)
    assert ex._p2p_route(0, 5, seat, lanes) == (3, True) and ex._p2p_route(5, 0, seat, lanes) is None
    assert ex._p2p_route(0, 1, seat, lanes) == (0, True) and ex._p2p_route(3, 4, seat, lanes) is None
    assert ex._pull_route(1, 4, seat, lanes) == 0 and ex._pull_route(5, 4, seat, lanes) is None and ex._pull_route(3, 4, seat, lanes) is None
    assert ex._pull_route(0, 4, seat, lanes) is None and ex._pull_route(1, 4, seat, NS()) is None


def test_the_v100s_loader_pulls_and_books_and_a_failed_pull_is_named(monkeypatch):
    lib, calls = _lib(7), []

    def pull(seat, layer, row, rows):
        if row == 4:
            raise sd.SeatLaneError(seat, "gone")
        calls.append((seat, layer, row))
        for t in rows.values():
            t.fill_(77)

    data = NS(_shadow={}, _shadow_at={}, mailbox=NS(bar=NS(paths=NS(pull=pull))))
    landed = []

    def land_from(l, e, put, *, slot, stream=None):
        put({f: lib[l].views[f][slot] for f in FIELDS})
        landed.append((l, e, slot))

    board = LN.LaneBoard(np.zeros(LN.bytes_needed(1, 8) // 8, np.int64), 1, 8, create=True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    ld = BP.V100PayloadLoader(NS(dev=None, land_from=land_from), board, 0, torch.zeros(8, dtype=torch.uint8), data=data)
    keep = lib[1].views["w13"][3].clone()
    seqs = board.post(0, [(1, 9, 2, LN.RING_P2P_IN, CP.pack_source(1, 3), 0, 0), (1, 8, 3, LN.RING_P2P_BOOK, 0, 0, 0),
                          (0, 6, 1, LN.RING_P2P_IN, CP.pack_source(1, 4), 0, 0)])
    ld.at_round(), ld.at_round()
    assert [board.status(0, s)[0] for s in seqs] == [LN.DONE, LN.DONE, LN.FAIL]
    assert calls == [(1, 1, 3)] and landed == [(1, 9, 2), (1, 8, 3)]
    assert bool((lib[1].views["w13"][2] == 77).all()) and torch.equal(lib[1].views["w13"][3], keep)


def test_the_log_says_how_fast_every_pair_was(monkeypatch):
    """The totals of all lanes say nothing of a slow pair, and a V100's copies were in none of them."""
    lanes = object.__new__(sd.DirectLanes)
    lanes.xfer, lanes.layouts = {}, {0: {}, 1: {}}
    lanes.paths, lanes.rate = NS(layouts={0: {}, 1: {}, 2: {}, 3: {}}), {"up": [0, 0, 0, 0], "down": [0, 0, 0, 0]}
    note = lambda seat, down, b, ns: lanes.cross_note(seat, down, torch.device("cpu"), {"bytes": b, "device_ns": ns})  # noqa: E731
    assert [note(0, False, 5_000_000_000, 200_000_000), note(0, False, 1_500_000_000, 60_000_000), note(3, False, 685_000_000, 50_000_000), note(2, True, 27_400_000, 2_000_000), note(1, True, 9, -1)][0] == 5_000_000_000
    bx = object.__new__(BX.BufSwapHost)
    bx.drv = NS(mailbox=NS(bar=lanes))
    assert bx.rates_text() == " xchg_rates=seat0>5090:25.0GB/s/6.5GB,5090>seat2:13.7GB/s/0.0GB,seat3>5090:13.7GB/s/0.7GB"
    assert bx.rates_text() == " xchg_rates=-", "since the last line"
    bx.drv = NS(mailbox=None)
    assert bx.rates_text() == ""
