# SPDX-License-Identifier: Apache-2.0
"""v100-direkt-qwen-1228: cards whose expert rows are the same bytes change experts row to row with EVERY format -- the two 3080s of the Nano (no V100 at all), the two beside V100s that hold their experts in a form of
their own (Qwen) -- and whatever goes between two cards over the host's RAM is named with its reason, pair by pair. Before: "not opened (the expert rows differ from card to card) -- partner cards swap over RAM", for all
of them. CPU: stand-in cards with NVFP4's rows in their memory, the real loaders, lane board, plan of the 5090's engine."""
import ctypes as C
import logging
import os
import sys
import threading
import zlib
from types import SimpleNamespace as NS

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pytest
import test_formhp_card_direct_1228 as TD                   # ranks as threads
import torch

from flliper.srt.expfmt import entry as EN
from flliper.srt.layers.moe import formhp_buffer_swap as BS
from flliper.srt.layers.moe import formhp_bufswap_exec as BX
from flliper.srt.layers.moe import formhp_bufswap_lanes as LN
from flliper.srt.layers.moe import formhp_bufswap_peer as BP
from flliper.srt.layers.moe import formhp_card_paths as CP
from flliper.srt.layers.moe import formhp_swap_cascade as SC
from flliper.srt.layers.moe import formhp_swap_direct as sd
from flliper.srt.layers.moe import formhp_swap_engine as se
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

CPU, E, L, N = torch.device("cpu"), 512, 2, 3                # experts; layers, rows a layer and card (the last one is free)
SPECS = [("w13", (N, 160, 2560), torch.int32), ("w2", (N, 40, 5120), torch.int32), ("s13", (N, 160, 1280), torch.float8_e4m3fn), ("s2", (N, 40, 2560), torch.float8_e4m3fn)]
SEAT = {1: 0, 2: 1, 4: 2, 5: 3}                              # tier -> seat


def module(rows, *, born):
    """{layer: the expert module} of a 5090 or a 3080 (``born``: its arena in exportable allocations). ``rows(layer, row)`` = the fields of who lies there; the last row is free."""
    names, keep = dict(sd._field_params()), []

    def alloc(size):
        keep.append(torch.zeros(size, dtype=torch.uint8))
        return (int(keep[-1].data_ptr()), 0, size), keep[-1]

    mods = CP.born_library(range(L), lambda _l: SPECS, world=5, alloc=alloc) if born else {
        l: NS(**{names[f]: torch.zeros(s, dtype=torch.uint8 if dt == torch.float8_e4m3fn else dt).view(dt) for f, s, dt in SPECS}) for l in range(L)}
    for l, m in mods.items():
        for f in ("gs13", "gs2"):
            setattr(m, names[f], torch.zeros(N, 1, dtype=torch.bfloat16))
        if born:
            assert sd.adopt_born(m, l, m._formhp_direct_arena)[1] == ""
        for j in range(N - 1):
            for f, t in rows(l, j).items():
                getattr(m, names[f])[j].copy_(t.view(getattr(m, names[f])[j].shape))
    return mods


def block(mod):
    return NS(**{f: getattr(mod, name) for f, name in sd._field_params()})


class Cards:
    """The 5090 (rank 0), two 3080s and ``members`` more after their start, a thread a rank: ``mods[rank]``, ``lanes[rank]``, ``paths[rank]``. ``fail(rank, to, from, bytes)`` = that copy is lost;
    ``trip(rank)`` is called whenever a card is asked to do something, and may raise."""

    def __init__(self, mp, rows, *, members=(), fail=None, trip=lambda r: None, more=lambda r: {}):
        from flliper.srt.distributed.device_communicators import barlink_bar1 as bb
        from flliper.srt.distributed.device_communicators import barlink_user_region as ur

        n = 3 + len(members)
        self.mods = {r: module(lambda l, j, r=r: rows(r, l, j), born=r > 0) for r in range(3)}
        w = self.w = TD._World(n)

        class Cuda:
            def memcpy_async(self, d, s, k, _st):
                trip(w.tls.r)
                if fail is None or not fail(w.tls.r, int(d), int(s), int(k)):
                    C.memmove(int(d), int(s), int(k))

        mp.setattr(sd, "_fmt", lambda: EN.entry_named("nvfp4"))
        mp.setattr(sd, "_gather", w.gather)
        mp.setattr(sd, "bytes_checksum", lambda t: trip(w.tls.r) or (zlib.crc32(t.contiguous().numpy()), int(t.numel())))      # (the real one is made for a card: a second an expert here)
        mp.setattr(sd, "_cur_sync", lambda _d: trip(w.tls.r))
        mp.setattr(bb, "_Cuda", Cuda)
        mp.setattr(ur, "open_adopted_regions", lambda *_a, **_k: pytest.fail("a V100's driver takes 3 ms a MiB to map a 3080's arena: nobody asks it to"))
        reg = NS(opt_sources=[1, 2], ptr=lambda r, i: int(self.mods[r][i]._formhp_direct_arena.buf.data_ptr()))
        self.lanes = {r: NS(region=reg if r < 3 else None, has_seat=lambda s: s in (0, 1)) for r in range(n)}
        self.paths, errs = [None] * n, []

        def body(r):
            w.tls.r = r
            try:
                self.paths[r] = CP.open_paths(None, CPU, self.lanes[r], rank=r, host_rank=0, peers=list(range(1, n)), members=list(members), world=n, mods=self.mods.get(r, {}), **more(r))
            except BaseException as exc:  # noqa: BLE001
                errs.append((r, exc))
                w.b.abort()

        ts = [threading.Thread(target=body, args=(r,)) for r in range(n)]
        [t.start() for t in ts], [t.join(120) for t in ts]
        assert not errs, errs
        w.tls.r = 0

    def row(self, rank, l, j):
        return CP._rows_of(self.mods[rank][l], j)


def line(at):
    """An answer on the lane board: [number, 1 done / 2 failed, when, word]."""
    return (C.c_int64 * 4).from_address(int(at))


class Engine:
    """The 5090's copy engine: the moves job as formhp_swap_direct has planned it, done when it is asked. One that is tied to the lane board waits until its lines are answered, and says on its own that it is through:
    then, too, when nobody asks, but the engine's thread looks (:meth:`look`)."""
    now = None

    def __init__(self, mp):
        self.jobs, self.n, self.take, self.asleep, self.beside, self.wait_s = {}, 0, True, False, [], None
        Engine.now = self
        mp.setattr(se, "async_call_back", self.back)
        for k, v in (("submit_moves_async", self.submit), ("async_done", self.done), ("async_wait", lambda h: self.done(h)), ("async_info", lambda h: {"bytes": 1}), ("async_release", lambda h: None)):
            mp.setattr(se, k, v)

    def submit(self, dev, host, fields, moves, *, after=(), tell=None, beside=False, wait_s=None, **_k):
        if not self.take:
            return None
        self.n += 1
        self.beside.append(beside)
        self.wait_s = wait_s
        self.jobs[self.n] = [fields.copy(), moves.copy(), list(after), tell]
        return self.n

    def waits(self, h):
        return any(line(at)[0] < seq for at, seq in self.jobs[h][2] or ())

    def back(self, h):
        if not self.waits(h):
            return False
        self.jobs[h][1:3] = [], None
        return True

    def look(self):
        for h in [] if self.asleep else list(self.jobs):
            self.done(h)

    def done(self, h):
        if self.jobs[h][2] is None:
            return False                                   # called back
        if self.waits(h):
            return None
        for m in self.jobs[h][1]:
            for f in self.jobs[h][0]:
                if f["group"] == m["group"]:
                    assert 0 <= m["src_slot"] < f["src_slots"] and 0 <= m["dst_slot"] < f["dst_slots"]
                    C.memmove(int(f["dst_base"]) + int(m["dst_slot"]) * int(f["dst_stride"]), int(f["src_base"]) + int(m["src_slot"]) * int(f["src_stride"]), int(f["per"]))
        self.jobs[h][1] = []
        if self.jobs[h][3] is not None:
            (at, seq), self.jobs[h][3] = self.jobs[h][3], None
            line(at)[1], line(at)[0] = LN.DONE, seq
        return True


def host(c, cap=16, v100=lambda board: []):
    """The exchange's launch and collect over the cards ``c``: the real one, with the real loader on every partner's lane (``v100(board)`` = the V100s')."""
    p = c.paths[0]
    names = {s: {l: {f: (int(t.numel()) * t.element_size(), N) for f, t in CP._rows_of(c.mods[s + 1][l], 0).items()} for l in range(L)} for s in (0, 1)}
    direct, word = sd.DirectLanes(names, write=None, read=None, fence=None), torch.zeros(1, dtype=torch.int32)
    far = lambda s, l, f, j: int(getattr(c.mods[s + 1][l], dict(sd._field_params())[f]).data_ptr()) + j * names[s][l][f][0]  # noqa: E731
    direct.paths, direct.word = p, word
    direct.ptr = lambda s, l, f, j: p._far(s, l, f, j) if direct._member(s) else far(s, l, f, j)
    direct.fence_src, direct.fence_ptr = (lambda s: p._far(s, min(p.layouts[s]), "w13", 0) if direct._member(s) else far(s, 0, "w13", 0)), int(word.data_ptr())
    p.lanes = direct
    seats = len(c.paths) - 1
    board = LN.LaneBoard(np.zeros(LN.bytes_needed(seats + 1, cap) // 8, np.int64), seats + 1, cap, create=True, own=True)
    drv = NS(mailbox=NS(bar=direct), store=NS(host=NS(blocks={l: block(c.mods[0][l]) for l in range(L)})), seat_of_tier={t: s for t, s in SEAT.items() if s < seats},
             executor=NS(tables=NS(tier_of=np.full((L, E), 9), cpu_row=np.full((L, E), -1))), holder=None)
    bx = BX.BufSwapHost(drv, board, {}, v100_tiers=[t for t, s in SEAT.items() if 1 < s < seats], host_land=lambda *a: pytest.fail("a record out of the host's RAM"))
    loaders = []
    for r in (1, 2):
        data = NS(_shadow={}, _shadow_at={}, _flip_ev=None, seat=r - 1, mailbox=NS(codec=None, bar=c.lanes[r]), arenas=NS(blocks={l: block(c.mods[r][l]) for l in range(L)}))
        loaders.append(BP.PeerBufferLoader(data, board, r - 1, torch.zeros(8, dtype=torch.uint8), stream=None))
    return bx, loaders + list(v100(board))


def launch(bx, *moves, l=1):
    """``moves`` = (expert, from card, row, to card, row); cards = ranks."""
    f = bx._launch(BS.Group(layer=l, moves=[BS.Move(l, *m) for m in moves]), [0, 1, 2, 4, 5], np.full((L, E), -1))
    if f is not None:
        bx.flights.append(f)
    return f


def polled(loaders, n=1):
    """The cards' lanes and the thread of the 5090's engine look ``n`` times, the host does not."""
    for _ in range(n):
        for ld in loaders:
            ld.at_round()
        if Engine.now is not None:
            Engine.now.look()


def rounds(bx, loaders, n=6, polls=3):
    """-> after how many boundaries the group was ready (None: it was not)"""
    for i in range(n):
        bx._p2p_flush()
        for _ in range(polls):
            polled(loaders)
        if bx.collect():
            return i + 1
    return None


def ram():
    """Who went over the host's RAM from one card to another."""
    return {k: v for k, v in BX.STATS.items() if k.startswith("over_ram_") and v}


@pytest.fixture
def quiet(monkeypatch):
    """The stand-ins' rates say nothing, the scale gate has nothing to say about them, the counters begin at 0."""
    monkeypatch.setattr(CP, "MIN_SHARE", 0.0)
    monkeypatch.setattr(SC, "tensor_rows_scale_gate", lambda rows, what: 1)
    for k, v in list(BX.STATS.items()):
        BX.STATS[k] = type(v)() if isinstance(v, (int, float)) else v


# --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def _some(r, l, j):
    """An expert like no other one."""
    g = torch.Generator().manual_seed(100 * r + 10 * l + j)
    out = {f: torch.randint(0, 256, (int(np.prod(s[1:])) * torch.empty((), dtype=dt).element_size(),), generator=g, dtype=torch.uint8) for f, s, dt in SPECS}
    return dict({f: t.view(dt) for (f, t), (_f, _s, dt) in zip(out.items(), SPECS)}, gs13=torch.tensor([1.5 + r], dtype=torch.bfloat16), gs2=torch.tensor([2.5 + j], dtype=torch.bfloat16))


def _is(got, want):
    return all(torch.equal(t.reshape(-1).view(torch.uint8), want[f].reshape(-1).view(torch.uint8)) for f, t in got.items())


def test_two_3080s_change_experts_row_to_row_also_without_a_v100(monkeypatch, caplog, quiet):
    """The Nano: a 5090 and two 3080s."""
    eng = Engine(monkeypatch)
    with caplog.at_level(logging.INFO):
        c = Cards(monkeypatch, _some)
    p, said = c.paths[0], [r.getMessage() for r in caplog.records]
    assert set(p.gbps) == {(-1, 0), (-1, 1), (0, 1), (1, 0)} and CP.over_ram(p, 2) == {} and all(q.gbps == p.gbps for q in c.paths)
    assert any("every card swaps with every other one card to card, none over the host's RAM" in m for m in said) and any("3080 (seat 0) <- 3080 (seat 1) barlink" in m for m in said)
    assert not any(r.levelno >= logging.WARNING for r in caplog.records) and not any("over RAM" in m for m in said)
    bx, loaders = host(c)
    f = launch(bx, (10, 1, 0, 2, N - 1), (11, 2, 1, 1, N - 1))
    assert f is not None and [x.ring_id for x in f.loads] == [LN.RING_P2P_IN] * 2, "MUTANT (a pull is no way card to card): \"no direct way\", and the two never change an expert"
    assert rounds(bx, loaders) == 1 and _is(c.row(2, 1, N - 1), _some(1, 1, 0)) and _is(c.row(1, 1, N - 1), _some(2, 1, 1)) and not eng.n and not ram()


def test_beside_v100s_with_a_form_of_their_own_the_3080s_do_so_too_and_every_other_pair_says_why(monkeypatch, caplog, quiet):
    with caplog.at_level(logging.INFO):
        c = Cards(monkeypatch, _some, members=(3, 4))
    p = c.paths[0]
    assert p.way(0, 1)[0] == p.way(1, 0)[0] == p.way(-1, 0)[0] == p.way(1, -1)[0] == "barlink"
    bad = {(a, b) for a in range(-1, 4) for b in range(-1, 4) if a != b and {a, b} & {2, 3}}
    assert set(CP.over_ram(p, 4)) == bad and len(bad) == 14
    said = [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR]
    assert len(said) == 14 and all("goes over the host's RAM: " in m and len(m.split("RAM: ")[1]) > 10 for m in said), said
    assert sum("5090 <- V100 (seat 2)" in m for m in said) == sum("V100 (seat 3) <- V100 (seat 2)" in m for m in said) == 1
    assert not any("none over the host's RAM" in r.getMessage() for r in caplog.records)


def whoever_fails(monkeypatch, start, ranks, parts=(0.0, 0.5, 0.95)):
    """``start(mp, trip)`` -> Cards. From some call on everything one card is asked to do fails, as on a stream that is broken: every rank comes out of the start all the same (a rank that leaves lets the others stand at
    the gather: BrokenBarrierError), what has nothing to do with that card stands, and what does not stand has a reason. MUTANT: any try of the start taken away."""
    calls = [0] * ranks

    def count(r):
        calls[r] += 1

    with monkeypatch.context() as mp:
        start(mp, count)
    for r in range(ranks):
        for part in parts:
            left = [int(part * calls[r])]

            def trip(who, r=r, left=left):
                if who == r:
                    left[0] -= 1
                    if left[0] < 0:
                        raise RuntimeError("CUDA error: unspecified launch failure")

            with monkeypatch.context() as mp:
                c = start(mp, trip)
            p = c.paths[1 if r == 0 else 0]
            for a in range(-1, ranks - 1):
                for b in range(-1, ranks - 1):
                    if a != b:
                        assert p.way(a, b) or r - 1 in (a, b) and len(p.reason(a, b)) > 10, (r, part, a, b, p.reason(a, b))


def test_whoever_fails_wherever_in_the_start_nobody_waits_for_him(monkeypatch, quiet):
    whoever_fails(monkeypatch, lambda mp, trip: Cards(mp, _some, trip=trip), 3)


def test_without_the_paths_every_pair_says_so(monkeypatch, caplog, quiet):
    monkeypatch.setenv("FLLIPER_FORMHP_CARD_PATHS", "0")
    with caplog.at_level(logging.INFO):
        c = Cards(monkeypatch, _some)
    said = [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR]
    assert c.paths == [None] * 3 and len(said) == 2 and all("seat 0" in m and "seat 1" in m and "FLLIPER_FORMHP_CARD_PATHS=0" in m for m in said), said


def test_a_pair_that_fails_rests_and_every_expert_that_goes_over_the_ram_meanwhile_is_counted(monkeypatch, caplog, quiet):
    c = Cards(monkeypatch, _some)
    bx, loaders = host(c)
    p, was = c.paths[2], c.paths[2]._copy
    p._copy = lambda *_a: 1 / 0
    with caplog.at_level(logging.WARNING):
        assert launch(bx, (10, 1, 0, 2, N - 1)) is not None and rounds(bx, loaders, 2) is None and not bx.flights
    assert c.paths[0].way(1, 0) is None and c.paths[0].way(0, 1) and "rests" in c.paths[0].reason(1, 0) and any("WAY OFF" in r.getMessage() for r in caplog.records)
    with caplog.at_level(logging.ERROR):
        bx._over_ram(1, 2, SEAT), bx._over_ram(1, 2, SEAT), bx._over_ram(3, 2, SEAT)
    assert ram() == {"over_ram_seat0>seat1": 2} and sum("over_ram_seat0>seat1: an expert goes over the host's RAM" in r.getMessage() and "rests" in r.getMessage() for r in caplog.records) == 1
    p._copy = was
    bx._ways_off = {k: (0.0, off) for k, (_at, off) in bx._ways_off.items()}                          # (its rest is over)
    assert launch(bx, (10, 1, 0, 2, N - 1)) is not None and rounds(bx, loaders) == 1 and c.paths[0].way(1, 0) and _is(c.row(2, 1, N - 1), _some(1, 1, 0))
