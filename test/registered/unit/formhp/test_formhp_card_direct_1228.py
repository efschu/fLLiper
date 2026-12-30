"""v100-direkt-1228: a V100's arena in one allocation, open to the 5090 and the 3080s over barlink and to the other V100 over the NVIDIA driver (formhp_card_direct). CPU, stand-in drivers."""
import ctypes as C
import functools
import logging
import os
import sys
import threading
from types import SimpleNamespace as NS

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pytest
import torch

from flliper.srt import formhp_pf2b_epreg as EPR
from flliper.srt.entrypoints import foreign_rank as fr
from flliper.srt.entrypoints import foreign_rank_cards as fc
from flliper.srt.expfmt import entry as E
from flliper.srt.layers.moe import formhp_bufswap_exec as BX
from flliper.srt.layers.moe import formhp_card_direct as CD
from flliper.srt.layers.moe import formhp_card_paths as CP
from flliper.srt.layers.moe import formhp_swap_direct as sd

FIELDS = {"w13": (24,), "w2": (16,), "su13": (4,), "sv13": (4,), "su2": (2,), "sv2": (2,)}
N, L, CPU = 5, 3, torch.device("cpu")
SPECS = [(f, (N,) + s, torch.int16) for f, s in FIELDS.items()]
MEM = {}                                                    # bdf -> (address, bytes, the array): the stand-in cards, what each allocated last
HELD = []                                                   # .. and everything before it


def _at(address, n, _device=None):
    return torch.from_numpy(np.ctypeslib.as_array((C.c_uint8 * int(n)).from_address(int(address))))


class _Libcuda:
    """cuMemAlloc and cuIpc of one process; ``sees`` = the cards it has in CUDA_VISIBLE_DEVICES."""

    def __init__(self, bdf, sees):
        self.bdf, self.sees = bdf, sees
        self.cuIpcOpenMemHandle_v2 = lambda p, h, flags: self._open(p, h, flags)

    def cuMemAlloc_v2(self, p, n):
        a = np.zeros(int(n.value) + (2 << 20), np.uint8)
        base = -(-a.ctypes.data // (2 << 20)) * (2 << 20)
        MEM[self.bdf] = (base, int(n.value), a)
        HELD.append(a)
        p._obj.value = base
        return 0

    def cuIpcGetMemHandle(self, h, base):
        C.memmove(h, self.bdf.encode().ljust(64, b"\0"), 64)
        return 0

    def _open(self, p, h, flags):
        bdf = bytes(h.reserved).rstrip(b"\0").decode()
        if bdf not in self.sees or flags != 1:
            return 101
        p._obj.value = MEM[bdf][0]
        return 0


class _Pin(EPR.PinDriver):
    def __init__(self, bdf="", sees=()):
        super().__init__(own_bdf=bdf, cuda=_Libcuda(bdf, sees or (bdf,)), open_ctl=lambda: 7)


class _Barlink:
    """The 595 side: a pin of a V100 mapped by its place in that card's BAR1."""

    def map(self, bdf, off, n):
        base, size, _a = MEM[bdf]
        assert 0 <= off and off + n <= size
        return NS(dev_ptr=base + off)

    def unmap(self, m):
        pass


@pytest.fixture(autouse=True)
def _cards(monkeypatch):
    MEM.clear()
    monkeypatch.setattr(CD, "Block", functools.partial(CD.Block, view=_at))
    CD._BLOCK.clear(), CD._REFUSED.clear()
    monkeypatch.setattr(sd, "_fmt", lambda: E.entry_named("exl3"))
    monkeypatch.setattr(EPR, "bar1_pin", lambda fd, p, n, bdf, ioctl=None: {"handle": p, "bar1_offset": p - MEM[bdf][0]})
    monkeypatch.setattr(EPR, "bar1_unpin", lambda fd, h, ioctl=None: None)


def _arena(bdf, seed, sees=(), **pin):
    """A V100's library in one block -> ({layer: stand-in}, the block). Without a word on ``pin``: as the start decides."""
    alloc = CD.allocator([sd.born_layout(SPECS, world=5).size] * L, CPU, driver=_Pin(bdf, sees), **pin)
    m, b = CP.born_library(range(L), lambda _l: SPECS, world=5, alloc=alloc), CD._BLOCK[0]
    return _filled(m, seed), b


def _filled(m, seed):
    g = torch.Generator().manual_seed(seed)
    for l in m:
        for t in m[l].views.values():
            t.copy_(torch.randint(-9999, 9999, t.shape, generator=g, dtype=torch.int32).to(torch.int16))
    return m


def _plain(seed):
    keep = []

    def alloc(size):
        t = torch.zeros(size, dtype=torch.uint8)
        keep.append(t)
        return (int(t.data_ptr()), 0, size), t

    return _filled(CP.born_library(range(L), lambda _l: SPECS, world=5, alloc=alloc), seed)


def test_the_arena_is_one_piece_and_every_layer_lies_behind_the_one_before():
    assert not _arena("0000:14:00.0", 1)[1].pins, "an arena is not pinned: nobody maps it"
    m, b = _arena("0000:14:00.0", 1, pin=True)
    a = [m[l]._formhp_direct_arena for l in range(L)]
    assert b.why == "" and len(b.pins) == L and [x.handle[0] for x in a] == [b.base + i * (2 << 20) for i in range(L)]
    assert all(sd._born_intact(m[l], l, a[l]) == "" for l in range(L))
    o = CD.offered(a)
    assert o["pins"] == [i * (2 << 20) for i in range(L)] and o["bdf"] == "0000:14:00.0" and len(o["ipc"]) == 64
    assert CD.offered(a[:2]) is None                         # another set of layers is not what was pinned
    with pytest.raises(ValueError):
        b.alloc(1)


def test_an_owner_that_fails_at_its_offer_tells_the_others_instead_of_leaving_them_at_the_gather(monkeypatch):
    m, b = _arena("0000:14:00.0", 1)
    monkeypatch.setattr(b.drv, "bdf", lambda _d: 1 / 0)
    o = CD.offered([m[l]._formhp_direct_arena for l in range(L)])
    assert "ZeroDivisionError" in o["why"] and o["check"] == []
    for way in (lambda: CD.over_barlink(3, o, _Barlink()), lambda: CD.over_nvidia(3, o, CPU, _Pin("0000:11:00.0"))):
        with pytest.raises(RuntimeError, match="ZeroDivisionError"):
            way()


def test_a_bar1_that_takes_only_a_part_gives_all_of_it_back_and_says_how_much(monkeypatch):
    back, n = [], []

    def pin(fd, p, size, bdf, ioctl=None):
        n.append(p)
        if len(n) == 3:
            raise EPR.PinError("NV_ESC_NVV_BAR1_PIN status 81")
        return {"handle": p, "bar1_offset": 0}

    monkeypatch.setattr(EPR, "bar1_pin", pin)
    monkeypatch.setattr(EPR, "bar1_unpin", lambda fd, h, ioctl=None: back.append(h))
    _m, b = _arena("0000:14:00.0", 1, pin=True)
    assert b.pins == [] and back == n[:2] and "BAR1 took 4 of 6 MiB" in b.why and "status 81" in b.why


class _World:
    def __init__(self, n):
        self.b, self.box, self.tls = threading.Barrier(n, timeout=30), [None] * n, threading.local()

    def gather(self, _g, obj):
        self.box[self.tls.r] = obj
        self.b.wait()
        out = list(self.box)
        self.b.wait()
        return out


BDF = {3: "0000:14:00.0", 4: "0000:11:00.0"}


def _open(monkeypatch, *, sees_both=True, lose=None, fails=None, blind=None):
    """Five ranks as threads: the 5090, two 3080s, two V100s. ``lose`` = (writer, owner): what that rank writes there does not arrive; ``fails`` = (writer, owner, error): it raises. ``blind`` = (owner, error):
    his look at what the others wrote does."""
    from flliper.srt.distributed.device_communicators import barlink_bar1 as bb
    from flliper.srt.distributed.device_communicators import barlink_user_region as ur

    w, libs, blocks = _World(5), {r: _plain(r) for r in (1, 2)}, {}
    for r, bdf in BDF.items():
        libs[r], blocks[r] = _arena(bdf, r)
    monkeypatch.setattr(sd, "_gather", w.gather)
    monkeypatch.setattr(EPR, "CudaDriver", _Barlink)
    monkeypatch.setattr(EPR, "PinDriver", lambda: _Pin(BDF[w.tls.r], tuple(BDF.values()) if sees_both else (BDF[w.tls.r],)))
    monkeypatch.setattr(CD, "offered", lambda arenas: dict(blocks[w.tls.r].offer(), check=[int(a.layout.check_off) for a in arenas]))

    class Cuda:
        def memcpy_async(self, d, s, n, _st):
            there = lambda x: x is not None and w.tls.r == x[0] and n == ur.USER_REGION_CHECK_SLOT and 0 <= int(d) - MEM[BDF[x[1]]][0] < MEM[BDF[x[1]]][1]   # noqa: E731
            if there(lose):
                return
            if there(fails):
                raise fails[2]
            C.memmove(int(d), int(s), int(n))

    def pattern(writer, owner, n, was=ur.user_region_check_pattern):
        if blind is not None and w.tls.r == owner == blind[0]:
            raise blind[1]
        return was(writer, owner, n)

    monkeypatch.setattr(bb, "_Cuda", Cuda), monkeypatch.setattr(ur, "user_region_check_pattern", pattern)
    reg = lambda opt: NS(opt_sources=list(opt), ptr=lambda r, i: int(libs[r][i]._formhp_direct_arena.buf.data_ptr()))   # noqa: E731
    asked = []

    def adopted(_g, _d, _own, *, sources, name, group="", report=None, optional_sources=()):
        asked.append(name)
        return reg(optional_sources)

    monkeypatch.setattr(ur, "open_adopted_regions", adopted)
    out, errs = [None] * 5, []

    def body(r):
        w.tls.r = r
        try:
            lanes = NS(region=reg([1, 2]) if r < 3 else reg([]), has_seat=lambda s: s in (0, 1))
            out[r] = CP.open_paths(None, CPU, lanes, rank=r, host_rank=0, peers=[1, 2, 3, 4], members=[3, 4], world=5, mods=libs.get(r) or _plain(9))
        except BaseException as exc:  # noqa: BLE001
            errs.append((r, exc))
            w.b.abort()

    ts = [threading.Thread(target=body, args=(r,)) for r in range(5)]
    [t.start() for t in ts], [t.join(60) for t in ts]
    assert not errs, errs
    assert "formhp-arena-v" not in asked                    # nobody asks a V100 for a dma-buf
    return out, libs, w


@pytest.fixture
def _any_rate(monkeypatch):
    monkeypatch.setattr(CP, "MIN_SHARE", 0.0)                # (the stand-in's rates say nothing)


def test_the_v100s_do_it_themselves(monkeypatch, _any_rate):
    out, libs, w = _open(monkeypatch)
    assert all(set(p.gbps) == set(out[0].gbps) and p.writes == out[0].writes for p in out) and {(2, 0), (2, 1), (3, 0), (3, 1)} == set(out[0].writes)
    for reader, source in ((2, 3), (3, 2), (2, 0)):           # V100 <- V100 both ways, V100 <- 3080
        w.tls.r = reader + 1
        rows = {f: torch.zeros(s, dtype=torch.int16) for f, s in FIELDS.items()}
        out[reader + 1].pull(source, 2, 3, rows)
        assert all(torch.equal(rows[f], libs[source + 1][2].views[f][3]) for f in FIELDS)
    for r in (3, 4):                                          # the check areas are clean again
        for l in range(L):
            a = libs[r][l]._formhp_direct_arena
            assert not a.buf[a.layout.check_off: a.layout.check_off + 5 * (64 << 10)].any()


def test_without_a_word_nobody_maps_a_whole_arena_and_the_5090_goes_by_the_landing_areas(monkeypatch, caplog, _any_rate):
    """A card registers 127 GiB at the most: both V100s' arenas on top of the experts in RAM and the 3080s' arenas left the 5090 without 22.5 GiB of the former, and the first prompt stood still."""
    pinned, was, mapped = [], EPR.bar1_pin, []
    monkeypatch.setattr(EPR, "bar1_pin", lambda fd, p, n, bdf, ioctl=None: pinned.append(n) or was(fd, p, n, bdf))
    monkeypatch.setattr(_Barlink, "map", lambda self, bdf, off, n, was=_Barlink.map: mapped.append(n) or was(self, bdf, off, n))
    with caplog.at_level(logging.INFO):
        out, libs, w = _open(monkeypatch)
    p = out[0]
    assert pinned == [2 << 20] * 2 and mapped == [2 << 20] * 2, "two landing areas, mapped by the 5090 alone"
    assert {(2, 3), (3, 2), (2, 0), (3, 1)} <= set(p.gbps) and not any(b in (2, 3) for a, b in p.gbps if a < 2)
    assert CP.over_ram(p, 4) == {} and any("none over the host's RAM" in r.getMessage() for r in caplog.records)
    assert set(p.station.gbps) == {(-1, 2), (-1, 3), (2, -1), (3, -1)} and all(set(q.station.gbps) == set(p.station.gbps) for q in out)
    assert p.way(2, -1)[0] == p.way(-1, 3)[0] == p.way(0, 2)[0] == "barlink" and p.way(2, 3)[0] == "nvidia"
    lanes, ex = NS(paths=p, has_seat=lambda s: s in (0, 1)), object.__new__(BX.BufSwapHost)
    ex.v100, seat, cards, ex.board = {4, 5}, {1: 0, 2: 1, 4: 2, 5: 3}, (0, 1, 2, 4, 5), NS(own_seat=4)
    assert all(ex.straight(a, b, seat, lanes) for a in cards for b in cards if a != b)
    assert [ex._station_route(a, b, seat, lanes) for a, b in ((0, 4), (5, 0), (4, 1), (4, 5))] == [(2, -1), (-1, 3), None, None]
    ex.board = NS(own_seat=-1)
    assert ex._station_route(0, 4, seat, lanes) is None, "without a line of the 5090's own on the lane board a V100 cannot wait for its engine"
    # the 5090's engine sees a place as a layer of its own with one row; the V100 lays its row there as it is
    at, st = p.station.geo.at(1, 1), out[3].station
    assert set(p.layouts[2]) == set(p.station.geo.layouts()) | set(range(L)) and min(p.layouts[2]) < 0 and p.layouts[2][at]["w2"] == (32, 1)
    w.tls.r = 3
    st.put(2, 1, 1, {f: libs[3][1].views[f][2] for f in FIELDS})
    assert all(torch.equal(_at(p._far(2, at, f, 0), 2 * int(np.prod(s))), libs[3][1].views[f][2].view(torch.uint8)) for f, s in FIELDS.items())
    assert not st.own[st.geo.check:].any(), "the check of the pairs leaves the area as it was"


def test_a_v100_whose_landing_area_does_not_stand_is_named_pair_by_pair(monkeypatch, caplog, _any_rate):
    was = EPR.bar1_pin

    def pin(fd, p, n, bdf, ioctl=None):
        if bdf == BDF[4]:
            raise EPR.PinError("NV_ESC_NVV_BAR1_PIN status 81")
        return was(fd, p, n, bdf)

    monkeypatch.setattr(EPR, "bar1_pin", pin)
    with caplog.at_level(logging.INFO):
        out, _l, _w = _open(monkeypatch)
    assert set(CP.over_ram(out[0], 4)) == {(-1, 3), (3, -1)}
    said = [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR]
    assert len(said) == 2 and all("5090" in m and "seat 3" in m and "status 81" in m for m in said), said


def test_a_v100_that_sees_only_itself_loses_the_other_v100_by_name_and_nothing_else(monkeypatch, caplog, _any_rate):
    with caplog.at_level(logging.WARNING):
        out, _l, _w = _open(monkeypatch, sees_both=False)
    assert set(CP.over_ram(out[0], 4)) == {(2, 3), (3, 2)} and out[0].way(-1, 2) and out[0].way(0, 3)
    said = [r.getMessage() for r in caplog.records if "goes over the host's RAM" in r.getMessage()]
    assert len(said) == 2 and all("V100" in m and "CUDA_VISIBLE_DEVICES" in m for m in said)


def test_a_pair_whose_bytes_do_not_arrive_does_not_stand(monkeypatch, _any_rate):
    out, _l, _w = _open(monkeypatch, lose=(0, 3))
    assert all(set(CP.over_ram(p, 4)) == {(-1, 2), (2, -1)} and all("did not arrive" in x for x in CP.over_ram(p, 4).values()) for p in out)


DEAD, FULL = "CUDA error: an illegal memory access was encountered", "CUDA error: out of memory"


@pytest.mark.parametrize("says", [DEAD, FULL])
@pytest.mark.parametrize("where", ["the way to a V100", "the look at what the others wrote"])
def test_an_opening_that_ends_the_context_is_named_and_the_other_ways_stand(monkeypatch, caplog, _any_rate, where, says):
    """It is the pair's matter as ever, and nobody is left at a gather. But a context that is gone is said where it was seen first: the next call of that process raises the same somewhere else."""
    from flliper.srt.distributed.device_communicators import barlink_abort_gate as gate

    gate.clear_poison_record()
    try:
        error = torch.AcceleratorError(says) if hasattr(torch, "AcceleratorError") else RuntimeError(says)
        with caplog.at_level(logging.ERROR):
            out, _l, _w = _open(monkeypatch, **({"fails": (0, 3, error)} if where.startswith("the way") else {"blind": (3, error)}))
        lost = [set(CP.over_ram(p, 4)) for p in out]
        assert lost == lost[:1] * 5 and {(-1, 2), (2, -1)} <= lost[0] and all(2 in pair for pair in lost[0]), lost[0]        # (seat 2 = the V100 of rank 3)
        assert out[0].way(-1, 3) and out[0].way(3, -1) and out[0].way(0, 3)
        first, said = gate.poison_record(), [r.getMessage() for r in caplog.records if "CUDA-POISON" in r.getMessage()]
        if says == DEAD:
            assert first["source"] == f"formhp_card_direct, {where}" and len(said) == 1 and first["source"] in said[0]
        else:
            assert first is None and said == []
    finally:
        gate.clear_poison_record()


def test_the_value_that_mapped_whole_arenas_is_like_any_other_that_is_not_0(monkeypatch, _any_rate):
    """FLLIPER_FORMHP_V100_DIRECT=2 had the 5090 and the 3080s map both arenas; it asked neither whether the check of the writes had passed nor whether the pair rests."""
    monkeypatch.setenv(CD.ENV, "2")
    mapped = []
    monkeypatch.setattr(_Barlink, "map", lambda self, bdf, off, n, was=_Barlink.map: mapped.append(n) or was(self, bdf, off, n))
    out, _l, _w = _open(monkeypatch)
    assert mapped == [2 << 20] * 2 and out[0].way(2, -1) and (-1, 2) not in out[0].gbps


# ------------------------------------------------------------------------------------------------ the 5090 maps them where it has room
def _maps(monkeypatch, fails=None):
    """What the 5090 maps and gives back, layer by layer; ``fails`` = the how manieth map is refused."""
    mapped, back = [], []

    def map_(self, bdf, off, n, was=_Barlink.map):
        if fails is not None and len(mapped) == fails:
            raise RuntimeError("cuMemHostRegister(bar1 0000:14:00.0): CUresult 2 out of memory")
        mapped.append((bdf, off))
        return was(self, bdf, off, n)

    monkeypatch.setattr(_Barlink, "map", map_), monkeypatch.setattr(_Barlink, "unmap", lambda self, m: back.append(m))
    return mapped, back


def test_with_room_the_5090_reads_and_writes_the_v100s_rows_themselves(monkeypatch, caplog, _any_rate):
    monkeypatch.setenv(CD.ENV_ARENA, "1")
    mapped, _back = _maps(monkeypatch)
    with caplog.at_level(logging.INFO):
        out, libs, w = _open(monkeypatch)
    p = out[0]
    assert mapped[: 2 * L] == [(BDF[r], i * (2 << 20)) for r in (3, 4) for i in range(L)] and len(mapped) == 2 * L + 2, "both arenas and two landing areas, by the 5090 alone"
    assert {(-1, 2), (-1, 3)} <= set(p.gbps) and {(-1, 2), (-1, 3)} <= set(p.writes) and not any(b in (2, 3) for a, b in p.gbps if a in (0, 1))
    assert all(q.gbps == p.gbps and q.writes == p.writes for q in out) and CP.over_ram(p, 4) == {}
    w.tls.r = 0
    for seat, layer, slot in ((2, 0, 1), (2, 2, 4), (3, 1, 0)):
        rows = {f: torch.zeros(s, dtype=torch.int16) for f, s in FIELDS.items()}
        p.pull(seat, layer, slot, rows)
        assert all(torch.equal(rows[f], libs[seat + 1][layer].views[f][slot]) for f in FIELDS)
        p.push(seat, layer, 3, rows)                         # .. and into a row of his
        assert all(torch.equal(libs[seat + 1][layer].views[f][3], libs[seat + 1][layer].views[f][slot]) for f in FIELDS)
        runs = p.runs(seat, layer, slot, {f: (int(t.data_ptr()), 2 * t.numel()) for f, t in rows.items()})
        assert [_at(at, n).tolist() for _to, at, n in runs] == [rows[f].view(torch.uint8).tolist() for f in rows]
    lanes, ex = NS(paths=p, has_seat=lambda s: s in (0, 1)), object.__new__(BX.BufSwapHost)
    ex.v100, seat = {4, 5}, {1: 0, 2: 1, 4: 2, 5: 3}
    assert [ex._p2p_route(a, b, seat, lanes) for a, b in ((4, 0), (5, 0), (0, 4), (0, 5), (4, 1))] == [(2, False), (3, False), (2, True), (3, True), None]
    said = [r.getMessage() for r in caplog.records]
    assert sum("open to the 5090 and the other V100" in m for m in said) == 2 and any("the V100s' arenas find their place" in m for m in said)


@pytest.mark.parametrize("gib, coming, fits", [("0.012", 0, True), ("0.011", 0, False), ("0.022", 10 << 20, True), ("0.021", 10 << 20, False)])
def test_without_room_it_goes_by_the_landing_areas_and_says_so(monkeypatch, caplog, _any_rate, gib, coming, fits):
    """Both arenas are 12 MiB here. What the 5090 has still to register comes first: it cannot do without the experts in RAM."""
    monkeypatch.setenv(CD.ENV_ARENA, "1")
    monkeypatch.setenv("FLLIPER_FORMHP_REGISTER_LIMIT_GIB", gib)
    mapped, _back = _maps(monkeypatch)
    monkeypatch.setattr(CP, "open_paths", functools.partial(CP.open_paths, coming=coming))
    with caplog.at_level(logging.INFO):
        out, _libs, _w = _open(monkeypatch)
    p = out[0]
    assert len(mapped) == (2 * L if fits else 0) + 2 and ((-1, 2) in p.gbps) is fits and CP.over_ram(p, 4) == {} and p.way(-1, 2)[0] == p.way(3, -1)[0] == "barlink"
    if not fits:
        assert "there is no room for them" in p.why[(-1, 2)] and "0.0 registered" in p.why[(-1, 3)] and any("do NOT find their place" in r.getMessage() for r in caplog.records)
        assert not [r for r in caplog.records if r.levelno >= logging.ERROR], "no loss: the way before stands"


def test_a_landing_area_is_mapped_by_whoever_asks_however_little_room_there_is(monkeypatch):
    """The same opening serves the landing areas (formhp_card_station): the Qwen's 3080s need them, and some MiB are no arena."""
    asked = []
    monkeypatch.setattr(CD, "no_room", lambda offers, coming=0: asked.append(1) or "no room")
    monkeypatch.setattr(sd, "_gather", lambda _g, obj: [obj] * 5)
    offers = {3: {"pins": [0], "sizes": [2 << 20], "at": [0], "why": "", "check": [], "bdf": BDF[3], "ipc": None, "ipc_why": ""}}
    way = lambda w, o: CD.Reach(w, [0])   # noqa: E731
    for rank in (0, 1, 2):
        got, why = CD.open_direct(None, CPU, offers, (), rank=rank, members=[3, 4], world=5, cuda=None, ways=(way, way))
        assert list(got) == [3] and why == {} and not asked
        got, why = CD.open_direct(None, CPU, offers, (), rank=rank, members=[3, 4], world=5, cuda=None, ways=(way, way), whole=True)
        assert got == {} and why[(rank, 3)] == (CD.NOT_MAPPED[False] if rank else "no room") and len(asked) == (0 if rank else 1)
        asked.clear()


def test_a_driver_that_refuses_in_the_middle_gets_everything_back(monkeypatch, _any_rate):
    """The arithmetic can be wrong: the first arena goes back whole, the second is tried, and that pair stands."""
    monkeypatch.setenv(CD.ENV_ARENA, "1")
    mapped, back = _maps(monkeypatch, fails=2)

    def once(self, bdf, off, n, was=_Barlink.map, seen=[]):                      # noqa: B006
        if len(mapped) == 2 and not seen:
            seen.append(1)
            return was(self, bdf, off, n)
        mapped.append((bdf, off))
        return NS(dev_ptr=MEM[bdf][0] + off)

    monkeypatch.setattr(_Barlink, "map", once)
    out, _libs, _w = _open(monkeypatch)
    assert len(back) == 2 and "out of memory" in out[0].why[(-1, 2)] and (-1, 2) not in out[0].gbps and (-1, 3) in out[0].gbps
    assert CP.over_ram(out[0], 4) == {} and out[0].station.ok(-1, 2), "its experts go by the landing area as before"


def test_whose_arenas_are_open(monkeypatch):
    from flliper.srt import formhp_plan as FP
    from flliper.srt import formhp_vram_ledger as VL

    monkeypatch.setenv("FLLIPER_FORMHP_PEER_SIDE_MIB", "peer:0,v100:-1150")
    for name, said, want in (("gguf", None, True), ("exl3", None, False), ("nvfp4", None, False), ("gguf", "0", False), ("exl3", "1", True)):
        monkeypatch.setattr(sd, "_fmt", lambda n=name: E.entry_named(n))
        monkeypatch.delenv(CD.ENV_ARENA, raising=False)
        if said is not None:
            monkeypatch.setenv(CD.ENV_ARENA, said)
        assert CD.wanted() is want, (name, said)
        assert CD.tables_mib([16144, 16144]) == (64 if want else 0)              # 8 B a page of 4 KiB
        monkeypatch.setattr(VL, "_foreign_cards", lambda: frozenset((3, 4)))
        assert VL.arena_tables_post_mib([32607, 20480, 20480, 16144, 16144]) == ({VL.ARENA_TABLES_ITEM: 64} if want else {})
        posts = FP.v100_member_posts_mib("v100a", 8, 16144)                      # .. and on the V100, beside a figure that was measured without it
        assert posts.get(FP.V100_ARENA_ITEM) == (32.0 if want else None) and posts[FP.PEER_SIDE_MEASURED_ITEM] == -1150.0
    assert (VL._TERM_PHASE[VL.ARENA_TABLES_ITEM], VL._TERM_PHASE[FP.V100_ARENA_ITEM]) == ("capture", "load")
    monkeypatch.setattr(sd, "_fmt", lambda: E.entry_named("exl3"))
    monkeypatch.delenv(CD.ENV_ARENA)
    assert not _arena("0000:14:00.0", 1)[1].pins
    monkeypatch.setenv(CD.ENV_ARENA, "1")
    assert len(_arena("0000:14:00.0", 1)[1].pins) == L
    monkeypatch.setenv(CD.ENV, "0")
    assert not CD.wanted()


# ------------------------------------------------------------------------------------------------ which cards a V100's process sees
SMI = ("0, GPU-fa000011-0000-4000-8000-000000000011, 00000000:11:00.0, 16384, 0, Tesla V100-SXM2-16GB\n"
       "1, GPU-ba000014-0000-4000-8000-000000000014, 00000000:14:00.0, 16384, 0, Tesla V100-SXM2-16GB\n")
U11, U14 = "GPU-fa000011-0000-4000-8000-000000000011", "GPU-ba000014-0000-4000-8000-000000000014"


def _seen(environ, ranks=((3, "0000:14:00.0"), (4, "0000:11:00.0"))):
    specs = [fr.ForeignRankSpec(tp_rank=r, python="/py", wrapper="/w", entry="/e", bdf=b) for r, b in ranks]
    fc_specs = fc.resolve_specs(specs, environ=environ)
    return [fr.child_env(s, {})["CUDA_VISIBLE_DEVICES"] for s in fc_specs]


def test_a_v100s_process_sees_both_and_its_own_first(monkeypatch):
    monkeypatch.setattr(fc, "query_cards", lambda *_a: fc.parse_smi(SMI))
    assert _seen({}) == [f"{U14},{U11}", f"{U11},{U14}"]
    assert _seen({"FLLIPER_FORMHP_V100_DIRECT": "0"}) == [U14, U11]
    assert _seen({}, ((3, "0000:14:00.0"),)) == [U14]        # a card that serves nobody here is not shown
