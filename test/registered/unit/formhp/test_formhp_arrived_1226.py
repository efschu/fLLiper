# SPDX-License-Identifier: Apache-2.0
"""FORMHP-ARRIVED: a partner card finds out for itself whether a decode request is complete behind its flag.

CPU only, on the REAL kernel bodies (formhp_xchg_kernels.cu over the host simulation):
  * requests whose flag comes first and whose bytes follow in any order: without the proof the numbers of an older request come out and nobody notices; with it every request comes out whole and the late
    ones are counted, through the plain wait, the armed one and the one with the classify folded in;
  * a request behind an eager round (or a prefill, or a round that ended early) is not looked at and says so; its answer lays the marks over everything they ever covered, and over nothing else;
  * a request that never becomes whole ends its round by name, answers nothing, and the next round is served; every value a request can have passes;
  * a request without rows (a partner with nothing to compute in the layer) is none that is late: whole rounds behind the host's own put, with layers that leave this partner out;
  * the switch turned all the time; the self-test of the start, five planted faults, who is armed, the counters' lines, the switch lists."""
from __future__ import annotations

import ctypes
import logging
import os
import pathlib
import random
import re
import sys
import threading
import time
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402
import torch  # noqa: E402

import test_formhp_qwen_seat_rows_1223 as B  # noqa: E402
import test_formhp_ram_seats_1226 as R  # noqa: E402
from flliper.srt import formhp_peer_graph as pg  # noqa: E402
from flliper.srt.layers.moe import formhp_arrived as A  # noqa: E402
from flliper.srt.layers.moe import formhp_graph_ops as ops  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=150, suite="base-a-test-cpu")

HID, TOPK, ROWS, LAYERS = B.HID, B.TOPK, B.ROWS, B.LAYERS
CSRC = pathlib.Path(ops.CSRC_DIR)
THREADS = 32
i32, u32, u64, vp = ctypes.c_int32, ctypes.c_uint32, ctypes.c_uint64, ctypes.c_void_p
HDR, SLOT, FLAG = 16, 64, 0
#: how long behind the flag the rest of a request is written. A machine under load may start the kernel later than that: the request is whole when it looks, and is sent once more with the next pause
AFTER_S = (0.03, 0.15, 0.6, 2.5)


def _lib(d, src=None):
    lib = B._build(d, src=src)
    lib.formhp_sim_peer_arm_wait.argtypes = [pg.PeerEndpointC, vp, vp, vp, i32, i32, vp, vp, i32]
    assert A.bind(lib) is None
    return lib


@pytest.fixture(scope="module")
def sim(tmp_path_factory):
    return _lib(str(tmp_path_factory.mktemp("arrived")))


@pytest.fixture(autouse=True)
def _as_it_was(request, monkeypatch):
    monkeypatch.setattr(A, "_PARTNER", None)
    monkeypatch.delenv(A.ENV, raising=False)
    yield
    if "sim" in request.fixturenames:
        lib = request.getfixturevalue("sim")
        assert lib.formhp_xchg_arrived_config(0, None) == 0 and lib.formhp_xchg_arrived_reset(None) == 0


def _bytes(rows: int) -> int:
    return HDR + rows * (HID * 2 + TOPK * 8)


class Card:
    """One partner in this process: its window (requests come in), the host's (answers go out), its state. Requests are numbered through like the exchange's."""

    def __init__(self, lib, *, on=True, deadline_ns=3_000_000_000, first=9):
        self.lib, self.gen, self.window, self.on, self.again = lib, torch.Generator().manual_seed(1226), first, on, 0
        self._own, self._host = torch.zeros(SLOT + _bytes(ROWS) + 512, dtype=torch.uint8), torch.zeros(SLOT + HDR + ROWS * HID * 2 + 512, dtype=torch.uint8)
        self.state = torch.zeros(64, dtype=torch.int64)
        ep = B._peer_ep()
        ep.own_win, ep.host_win = self._up(self._own), self._up(self._host)
        ep.d_state, ep.trace, ep.abort_mirror, ep.deadline_ns = int(self.state.data_ptr()), 0, 0, deadline_ns
        self.ep = ep
        self.own = self._own[int(ep.own_win) - self._own.data_ptr():]
        self.host = self._host[int(ep.host_win) - self._host.data_ptr():]
        assert lib.formhp_xchg_arrived_reset(None) == 0 and lib.formhp_xchg_arrived_config(int(on), None) == 0
        p = u64()
        assert lib.formhp_xchg_arrived_stats_ptr(ctypes.byref(p)) == 0
        self.words = (ctypes.c_int64 * A.STATS).from_address(p.value)

    @staticmethod
    def _up(t):
        return (int(t.data_ptr()) + 255) // 256 * 256

    def request(self, rows, h=None, ids=None, w=None, header=None):
        req = torch.zeros(_bytes(rows), dtype=torch.uint8)
        req[:16].view(torch.int32).copy_(torch.tensor(header or [self.window, 0, 1, rows], dtype=torch.int32))
        io = HDR + rows * HID * 2
        req[HDR: io].view(torch.int16).copy_((torch.randn(rows * HID, generator=self.gen).to(torch.bfloat16).view(torch.int16) if h is None else h))
        req[io: io + rows * TOPK * 4].view(torch.int32).copy_(torch.randint(0, B.E, (rows * TOPK,), generator=self.gen, dtype=torch.int32) if ids is None else ids)
        req[io + rows * TOPK * 4:].view(torch.int32).copy_(torch.rand(rows * TOPK, generator=self.gen).view(torch.int32) if w is None else w)
        return req

    def flag(self):
        u32.from_address(int(self.ep.own_win) + FLAG).value = (int(self.ep.counter_base) + self.window * int(self.ep.max_uses_per_window) + 1) & 0xFFFFFFFF

    def write(self, req, order=None, pause=0.0):
        """The request's 16-byte pieces in this order."""
        dst, src, n = int(self.ep.own_win) + SLOT, int(req.data_ptr()), int(req.numel())
        for k in (range((n + 15) // 16) if order is None else order):
            ctypes.memmove(dst + 16 * k, src + 16 * k, min(16, n - 16 * k))
            if pause:
                time.sleep(pause)

    def wait(self, rows, kind="plain"):
        layer = self.window % LAYERS
        self.state[pg.ST_ROUND] = self.window // LAYERS
        h, ids, w = torch.zeros(rows, HID, dtype=torch.bfloat16), torch.zeros(rows, TOPK, dtype=torch.int32), torch.zeros(rows, TOPK, dtype=torch.float32)
        a = (self.ep, h.data_ptr(), ids.data_ptr(), w.data_ptr(), rows, layer)
        self.kept = (h, ids, w)                                                 # the put behind it reads there which rows were sent (a card's buffers are its own for good)
        if kind == "plain":
            self.lib.formhp_sim_peer_wait(*a, THREADS)
        elif kind == "armed":
            self.lib.formhp_sim_peer_arm_wait(*a, None, None, THREADS)
        else:
            self.cls = _Classify(rows)
            self.lib.formhp_sim_peer_wait_cls(self.ep, self.cls.c, *a[1:], THREADS)
        return torch.cat([x.view(torch.uint8).view(-1) for x in (h, ids, w)])

    def put(self, rows):
        part = torch.randn(rows, HID, generator=self.gen).to(torch.bfloat16)
        self.lib.formhp_sim_peer_put(self.ep, part.data_ptr(), rows, self.window % LAYERS, THREADS)
        return part

    def served(self, rows):
        self.put(rows)
        self.window += 1

    def behind(self, once, tries=AFTER_S):
        """``once(after_s)``: a request whose rest is written ``after_s`` behind its flag. -> its answer, of the first one at which the kernel looked before the rest was there; ``again`` counts the others."""
        for i, after in enumerate(tries):
            was = self.counted()["late"]
            got = once(after)
            if self.counted()["late"] > was or (not self.on and not got):
                break
            self.again += i + 1 < len(tries)
        return got

    def serve(self, rows, late=None, kind="plain", tries=AFTER_S, **kw):
        """One request and its answer; ``late``: the pieces that are written only after the flag, a moment later. Did it come out as it was sent?"""
        def once(after):
            req = self.request(rows, **kw)
            n = (int(req.numel()) + 15) // 16
            self.write(req, [k for k in range(n) if k not in (late or ())])
            self.flag()
            t = threading.Timer(after, self.write, (req, sorted(late or (), key=lambda _k: random.random())))
            t.start()
            got = self.wait(rows, kind)
            t.join()
            self.served(rows)
            return torch.equal(got, req[HDR:])

        return self.behind(once, tries) if late else once(0.0)

    def counted(self):
        s = [int(x) for x in self.words]
        return {"looked": s[A.LOOKED], "blind": s[A.BLIND], "late": s[A.LATE], "pieces": s[A.PIECES], "gave_up": s[A.GAVE_UP]}


class _Classify:
    def __init__(self, rows):
        n = rows * TOPK
        self.tier, self.slot, self.row = torch.randint(0, 4, (LAYERS, B.E), dtype=torch.uint8), torch.arange(LAYERS * B.E, dtype=torch.int16).view(LAYERS, B.E), torch.zeros(LAYERS, B.E, dtype=torch.int32)
        self.tier_out, self.slot_out, self.row_out = torch.zeros(n, dtype=torch.uint8), torch.zeros(n, dtype=torch.int16), torch.zeros(n, dtype=torch.int32)
        self.by, self.counts, self.err, self.wts = torch.zeros(4, n, dtype=torch.int32), torch.zeros(B.E, dtype=torch.int32), torch.zeros(1, dtype=torch.int32), torch.zeros(n)
        c = pg.PeerClassifyC()
        for name, t in (("tier_of", self.tier), ("slot_of", self.slot), ("cpu_row", self.row), ("tier_out", self.tier_out), ("slot_out", self.slot_out), ("row_out", self.row_out), ("by_tier", self.by),
                        ("counts", self.counts), ("err", self.err), ("wts_out", self.wts)):
            setattr(c, name, int(t.data_ptr()))
        c.num_experts, c.num_layers, c.my_tier, c.n_tiers = B.E, LAYERS, 1, 0
        self.c = c


def _some(rng, rows, k):
    n = (_bytes(rows) + 15) // 16
    return set(rng.sample(range(n), min(k, n)))


# -- what it is for ------------------------------------------------------------------------------------------------------------------------------------------------------------
def test_without_the_proof_numbers_of_an_older_request_come_out_and_nothing_says_so(sim):
    c = Card(sim, on=False)
    assert c.serve(8)
    rng, wrong = random.Random(1), 0
    for _ in range(12):
        wrong += not c.serve(8, late=_some(rng, 8, 6) - {0})
    assert wrong == 12 and int(c.state[pg.ST_ABORT]) == 0 and not any(c.counted().values())


@pytest.mark.parametrize("kind", ["plain", "armed", "folded"])
def test_a_request_whose_bytes_come_behind_its_flag_comes_out_whole_and_is_counted(sim, kind):
    c, rng, late, most = Card(sim), random.Random(2), 0, 0
    assert c.serve(ROWS, kind=kind) and c.counted() == dict(looked=0, blind=1, late=0, pieces=0, gave_up=0)
    for i in range(40):
        rows = rng.choice((1, 3, 8, ROWS))
        if i % 3 == 0:
            assert c.serve(rows, kind=kind), i
            continue
        gone = _some(rng, rows, rng.choice((1, 2, 9, 10_000)))
        assert c.serve(rows, late=gone, kind=kind), (i, rows, sorted(gone)[:5])
        assert int(c.state[pg.ST_ABORT]) == 0
        late += 1
        if kind == "folded":
            assert int(c.cls.err) == 0 and int(c.cls.counts.sum()) == rows * TOPK
        n_h = 1 + rows * HID // 8                                                                    # behind the header and h: ids and weights, four words to a piece
        most += sum(1 if k < n_h else min(4, (_bytes(rows) - 16 * k) // 4) for k in gone)
    got = c.counted()
    assert late // 2 < got.pop("pieces") <= most                                                       # (what came between the flag and the first look was there in time)
    assert got == dict(looked=40 + c.again, blind=1, late=late, gave_up=0)
    assert 0 < int(c.words[A.MAX_NS]) < 3_000_000_000 and int(c.words[A.LAST]) & 0xFFFFFFFF < c.window


def test_every_piece_of_a_request_is_looked_at(sim):
    """One piece late at a time, each of a small request's."""
    c = Card(sim)
    assert c.serve(3)
    n = (_bytes(3) + 15) // 16
    for k in range(n):
        assert c.serve(3, late={k}), k
    got = c.counted()
    assert got["late"] == n and got["looked"] == n + c.again and got["gave_up"] == 0


# -- which requests can be looked at ------------------------------------------------------------------------------------------------------------------------------------------------
def test_marks_lie_where_the_last_answer_laid_them_and_nowhere_else(sim):
    c = Card(sim)
    mark = torch.tensor([ops._i32(A.PATTERN)], dtype=torch.int32)

    def covered():
        words = c.own[SLOT: SLOT + (_bytes(ROWS) + 15) // 16 * 16].view(torch.int32)
        there = words == mark
        n = int(there.long().cumprod(0).sum())
        assert not bool(there[n:].any())
        return n * 4

    assert c.serve(8) and covered() == _bytes(8)
    assert c.serve(3) and covered() == _bytes(8)                                                       # what the wider one before it laid is still there
    assert c.serve(20) and covered() == _bytes(20) and c.counted()["blind"] == 2                        # more rows than ever: nothing lay there
    assert c.serve(20, late={5, 200}) and c.counted()["late"] == 1
    c.own[SLOT: SLOT + _bytes(ROWS)].random_(0, 255)                                                    # a prefill writes far over it ...
    c.window += 3                                                                                      # ... and takes numbers
    assert c.serve(4) and c.counted()["blind"] == 3
    assert bool((c.own[SLOT: SLOT + _bytes(20)].view(torch.int32) == mark).all())                       # everything they ever covered, though this request was small
    assert c.serve(20, late={7}) and c.counted() == dict(looked=3 + c.again, blind=3, late=2, pieces=1 + 4 + 1, gave_up=0)      # (piece 200 is four weights)
    tail = c.own[SLOT + _bytes(20):]
    assert int((tail[: tail.numel() // 4 * 4].view(torch.int32) == mark).sum()) == 0


def test_a_request_behind_a_round_that_ended_early_is_not_looked_at(sim):
    c = Card(sim)
    assert c.serve(8) and c.serve(8)
    c.state[pg.ST_ABORT] = 0x0101                                                                      # the round ends in this layer: neither wait nor put does anything
    req = c.request(8)
    c.write(req)
    c.flag()
    assert int(c.wait(8).count_nonzero()) == 0
    before = c.host.clone()
    c.put(8)
    assert torch.equal(c.host, before)
    c.state[pg.ST_ABORT] = 0
    c.window += 1
    was = c.counted()
    assert c.serve(8) and c.counted()["blind"] == was["blind"] + 1 and c.counted()["looked"] == was["looked"]
    assert c.serve(8, late={1, 2}) and c.counted()["late"] == 1


def test_a_request_that_never_becomes_whole_ends_its_round_by_name(sim):
    for piece in (0, 3, (_bytes(8) + 15) // 16 - 1):                                                    # the header, h, the last weights
        c = Card(sim, deadline_ns=300_000_000)
        assert c.serve(8)
        req = c.request(8)
        c.write(req, [k for k in range((_bytes(8) + 15) // 16) if k != piece])
        c.flag()
        t0 = time.monotonic()
        got = c.wait(8)
        assert time.monotonic() - t0 < 5.0 and int(got.count_nonzero()) == 0
        said = pg.describe_abort(int(c.state[pg.ST_ABORT])) if callable(getattr(pg, "describe_abort", None)) else ""
        assert int(c.state[pg.ST_ABORT]) >> 56 == 4, said                                                # FORMHP_ABORT_PROTOCOL
        before = c.host.clone()
        c.put(8)
        assert torch.equal(c.host, before) and c.counted()["gave_up"] == 1 and c.counted()["late"] == 1
        c.state[pg.ST_ABORT] = 0
        c.window += 1
        assert c.serve(8) and c.serve(8, late={4})


def test_every_value_a_request_can_have_passes(sim):
    """Not a numbers' look but a pattern's: NaN of the card, infinities, the word that says a row was not sent, a masked lane, the largest id."""
    from flliper.srt.layers.moe import formhp_seat_rows as SR

    c = Card(sim)
    assert c.serve(4)
    n, k = 4 * HID, 4 * TOPK
    for bits in (0x7FFF, 0x7FC0, 0x7F80, -128, 0x7FA4, 0x7FA6, -1):
        assert c.serve(4, h=torch.full((n,), bits, dtype=torch.int16), ids=torch.full((k,), -1, dtype=torch.int32), w=torch.full((k,), SR.NOT_SENT, dtype=torch.int32)), hex(bits & 0xFFFF)
    for w in (0x7FFFFFFF, 0x7FC00000, 0x7F800000, ops._i32(0xFF800000), ops._i32(0xFFFFFFFF)):
        assert c.serve(4, w=torch.full((k,), w, dtype=torch.int32), ids=torch.full((k,), 2 ** 31 - 1, dtype=torch.int32)), hex(w & 0xFFFFFFFF)
    assert c.counted() == dict(looked=12, blind=1, late=0, pieces=0, gave_up=0)


def test_a_number_that_looks_like_the_mark_is_no_late_header(sim):
    """The header's first word counts requests and takes every value, this one too."""
    c = Card(sim, first=A.PATTERN - 2)
    for _ in range(5):
        assert c.serve(2)
    assert c.counted() == dict(looked=4, blind=1, late=0, pieces=0, gave_up=0) and int(c.state[pg.ST_ABORT]) == 0


def test_a_header_of_which_only_a_part_is_there_is_not_one(sim):
    """Any three of its words behind the flag, the fourth a moment later: never taken for the header of another request."""
    c = Card(sim)
    assert c.serve(2)
    for word in range(4):
        def once(after, word=word):
            req = c.request(2)
            c.write(req, range(1, (_bytes(2) + 15) // 16))
            at = int(c.ep.own_win) + SLOT
            for k in range(4):
                if k != word:
                    ctypes.memmove(at + 4 * k, int(req.data_ptr()) + 4 * k, 4)
            c.flag()
            t = threading.Timer(after, ctypes.memmove, (at + 4 * word, int(req.data_ptr()) + 4 * word, 4))
            t.start()
            got = c.wait(2)
            t.join()
            c.served(2)
            return torch.equal(got, req[HDR:]) and int(c.state[pg.ST_ABORT]) == 0

        assert c.behind(once), word
    assert c.counted() == dict(looked=4 + c.again, blind=1, late=4, pieces=4, gave_up=0)


def test_an_armed_wait_still_declines_a_request_that_is_not_its_own(sim):
    """Another row count, a prefill's piece: declined as before, also where the header came late; the right wait then takes the same request."""
    c = Card(sim)
    assert c.serve(8, kind="armed")
    for rows, header, code in ((3, None, pg.SOFT_ROWS), (8, [c.window + 1, 1, 4, 8], pg.SOFT_CHUNKS)):
        req = c.request(rows, header=header)
        c.write(req, range(1, (_bytes(rows) + 15) // 16))
        c.flag()
        t = threading.Timer(0.03, c.write, (req, [0]))
        t.start()
        c.wait(8, "armed")
        t.join()
        word = int(c.state[pg.ST_ABORT])
        assert pg.soft_code(word) == code if hasattr(pg, "soft_code") else (word >> 48) & 0xFF == code, hex(word)
        c.state[pg.ST_ABORT] = 0
        if header is None:
            assert torch.equal(c.wait(rows, "plain"), req[HDR:])
            c.put(rows)
        c.window += 1
    assert c.counted()["gave_up"] == 0


def test_the_switch_turned_all_the_time_loses_nothing(sim):
    """The switch file's thread writes the word at any moment, also in the middle of a kernel: complete requests come out right, none is taken for a late one."""
    c, stop, turns, rng = Card(sim), threading.Event(), [0], random.Random(5)

    def turn():
        while not stop.is_set():
            turns[0] += 1
            sim.formhp_xchg_arrived_config(turns[0] % 2, None)
            time.sleep(0.0002)

    t = threading.Thread(target=turn, daemon=True)
    t.start()
    try:
        for i in range(150):
            assert c.serve(rng.choice((1, 8, ROWS))), i
    finally:
        stop.set()
        t.join()
    got = c.counted()
    assert turns[0] > 100 and got["late"] == got["gave_up"] == 0 and got["blind"] > 0


# -- requests without rows -----------------------------------------------------------------------------------------------------------------------------------------------------------------
def test_a_request_without_rows_is_not_late(sim):
    """Its ids and weights are looked at like any other's; the word that says so may come late itself."""
    c = Card(sim)
    assert c.serve(8)
    n, first = (_bytes(8) + 15) // 16, 1 + 8 * HID // 8                                                      # the pieces of ids and weights begin at `first`
    for late, late_pieces in ((set(), 0), ({first, n - 1}, 8), ({1}, None), ({1, n - 1}, None), (set(), 0)):
        def once(after, late=late, late_pieces=late_pieces):
            req = c.request(8)
            io = HDR + 8 * HID * 2
            req[HDR: io] = 0
            req[HDR: HDR + 16].view(torch.int32).fill_(ops._i32(A.NO_ROWS))
            was, empty = c.counted(), int(c.words[A.EMPTY])
            c.write(req, [k for k in range(n) if k not in late and (k < 2 or k >= first)])
            c.flag()
            t = threading.Timer(after, c.write, (req, sorted(late)))
            t.start()
            t0 = time.monotonic()
            got = c.wait(8)
            assert time.monotonic() - t0 < after + 2.0
            t.join()
            req[HDR: HDR + 16] = 0
            assert torch.equal(got, req[HDR:]) and int(c.state[pg.ST_ABORT]) == 0, late
            now = c.counted()
            assert int(c.words[A.EMPTY]) == empty + 1 and now["looked"] == was["looked"] + 1 and now["gave_up"] == 0
            if late_pieces is not None and now["late"] > was["late"]:
                assert now["pieces"] - was["pieces"] == late_pieces, late
            c.served(8)
            return True

        assert c.behind(once) if late_pieces else once(0.03)
    assert c.serve(8, late={2, 3})                                                                          # and one with rows behind it is looked at as ever


class _World(R.World):
    """Whole rounds behind the 5090's own put; the first partner looks at every byte (one card a process: the others leave the words alone)."""

    def partner(self, s, layer, knows):
        real = self.lib
        assert real.formhp_xchg_arrived_config(int(s == 0), None) == 0
        try:
            super().partner(s, layer, knows)
        finally:
            assert real.formhp_xchg_arrived_config(0, None) == 0


@pytest.mark.parametrize("grid", [True, False])
@pytest.mark.parametrize("empty,ram", [((0,), 0b11), ((0,), 0), ((), 0b11), ((0, 1), 0b11)])
def test_whole_rounds_with_layers_that_leave_the_partner_out(sim, grid, empty, ram):
    w = _World(sim, 24, (R.SEAT0, R.SEAT1) if ram else (R.CPU,), empty=empty)
    if not ram:
        w.tier[w.tier == R.TIER_CPU] = 0
    R._ask(sim, ram)
    try:
        assert sim.formhp_xchg_arrived_reset(None) == 0
        t0 = time.monotonic()
        for no in range(1, 5):
            assert B.tol_pair(w.round(no, seats=(), knows=False, grid=grid), w.want())[0], no                          # (a 3080 fetches every row)
        assert time.monotonic() - t0 < 60.0
        p = u64()
        assert sim.formhp_xchg_arrived_stats_ptr(ctypes.byref(p)) == 0
        s = [int(x) for x in (ctypes.c_int64 * A.STATS).from_address(p.value)]
        assert s[A.BLIND] == 1 and s[A.LOOKED] == 4 * LAYERS - 1 and s[A.LATE] == s[A.PIECES] == s[A.GAVE_UP] == 0
        left_out = sum(not (bool((w.tier[l][w.ids[l].long()] == 1).any()) or (ram and bool((w.tier[l][w.ids[l].long()] == R.TIER_CPU).any()))) for l in range(LAYERS - 1))
        assert s[A.EMPTY] == 4 * left_out - (left_out > 0 and not (w.tier[0][w.ids[0].long()] == 1).any() and not ram)     # (the very first request is not looked at)
        assert (left_out > 0) == (bool(empty) and not ram)
    finally:
        R._ask(sim, 0)


def test_a_round_the_host_ends_is_left_at_once_for_the_hosts_reason(sim):
    c = Card(sim, deadline_ns=20_000_000_000)
    assert c.serve(8)
    mirror = torch.zeros(1, dtype=torch.int64)
    c.ep.abort_mirror = int(mirror.data_ptr())
    req = c.request(8)
    c.write(req, range(5))
    c.flag()
    word = (5 << 56) | 7
    t = threading.Timer(0.03, lambda: mirror.fill_(word))
    t.start()
    t0 = time.monotonic()
    got = c.wait(8)
    t.join()
    assert time.monotonic() - t0 < 5.0 and int(got.count_nonzero()) == 0 and int(c.state[pg.ST_ABORT]) == word and c.counted()["gave_up"] == 0


def test_the_armed_wait_hands_on_that_it_stands_alone():
    """An arm that is its graph's only wait must never lower a standing request (formhp_peerwait_drain_next), also where it gives up on a late one."""
    code = (CSRC / "formhp_xchg_kernels.cu").read_text(encoding="utf-8")
    assert code.count("formhp_peer_copy_request(ep, h_out, ids_out, w_out, n_rows, layer, s_skip, s_use, s_look, solo);") == 1
    rest = code[code.index("void formhp_arrived_rest("): code.index("// The put's part.")]
    assert "formhp_peerwait_drain_next(ep, layer, use, solo != 0);" in rest


# -- the start ----------------------------------------------------------------------------------------------------------------------------------------------------------------------
def _side(lib, wait=None, grid=None):
    """What a partner's ``arm_partner`` is given: its kernels, on the simulated card."""
    names = ("arrived_config", "arrived_reset", "arrived_stats_ptr", "arrived_abi")
    L = types.SimpleNamespace(**{f"formhp_xchg_{k}": getattr(lib, f"formhp_xchg_{k}") for k in names})
    L.formhp_xchg_launch_peer_wait = wait or (lambda e, h, ids, w, rows, layer, st: lib.formhp_sim_peer_wait(e, h, ids, w, rows, layer, THREADS))

    def rc(v, what, layer):
        assert v in (0, None), (what, v)

    return types.SimpleNamespace(lib=L, stream_fn=lambda: 0, grid_ctl=grid, _rc=rc, put_one_ep=lambda e, part, rows, layer: lib.formhp_sim_peer_put(e, part.data_ptr(), rows, layer, THREADS))


def _tested(lib, src_bf16=1, part_bytes=2, max_rows=ROWS, during=None):
    p = A.Arrived(_side(lib), rank=1, seat=0, device="cpu")
    return p.test(B._peer_ep(part_bytes, src_bf16), max_rows=max_rows, during=during)


@pytest.mark.parametrize("src_bf16,part_bytes,max_rows", [(1, 2, ROWS), (0, 4, ROWS), (0, 2, 8), (1, 2, 1)])
def test_the_self_test_of_the_start_passes(sim, src_bf16, part_bytes, max_rows):
    ok, why = _tested(sim, src_bf16, part_bytes, max_rows)
    assert ok, why
    assert re.search(r"^5 requests with [1-9]\d* places behind their flag came out whole, 3 without rows as zeros \(longest wait \d+ us\), without the proof they come out with holes", why), why
    assert not any(int(x) for x in Card(sim, on=False).words)


FAULTS = {
    "the wait does not look": ("if (look >= FORMHP_LOOK_ON) {", "if (look > 99) {", r"a hole|counted 0"),
    "no rows are taken for late ones": ("hv != 0u && formhp_is_no_h(formhp_ld_cv_v4(src)) ? 1 : 0", "hv == 0u && formhp_is_no_h(formhp_ld_cv_v4(src)) ? 1 : 0", r"the round ended"),
    "the put lays nothing": ("for (uint32_t i = t; i < n; i += nt) formhp_st_wt_v4(slot + 16ull * i, m);", "for (uint32_t i = t; i < n && slot == nullptr; i += nt) formhp_st_wt_v4(slot + 16ull * i, m);",
                             r"wrong byte|counted 0"),
    "the last piece is never laid": ("const uint32_t n = (uint32_t) (lay / 16ull), t", "const uint32_t n = (uint32_t) (lay / 16ull) - 1u, t", r"wrong byte|counted"),
    "a late weight is not fetched again": ("            w_out[i] = __uint_as_float(b);\n            left =", "            left =", r"a hole"),
    "a row of requests with a gap counts as unbroken": ("a.seq == (FORMHP_ARRIVED_VALID | (formhp_u64) (uint32_t) (seq - 1u))", "(a.seq | seq) != 0ull", None),
}


@pytest.mark.parametrize("fault", sorted(FAULTS))
def test_a_planted_fault_is_found(tmp_path, fault):
    a, b, said = FAULTS[fault]
    src = (CSRC / "formhp_xchg_kernels.cu").read_text(encoding="utf-8")
    assert src.count(a) == 1, (fault, src.count(a))
    lib = _lib(str(tmp_path), src=src.replace(a, b))
    if said is not None:
        ok, why = _tested(lib)
        assert not ok and re.search(said, why), why
        return
    c = Card(lib)                                                                                      # not the start's to find: its requests follow each other
    assert c.serve(8)
    c.own[SLOT: SLOT + _bytes(ROWS)].random_(0, 255)
    c.window += 3
    assert not c.serve(8, late={3}, tries=(0.6,)) and c.counted()["looked"] == 1 and c.counted()["blind"] == 1


def test_who_is_armed(sim, monkeypatch, caplog):
    kw = dict(seat=0, rank=1, max_rows=ROWS, device="cpu")
    with caplog.at_level(logging.INFO, logger=A.logger.name):
        assert not A.arm_partner(_side(sim), B._peer_ep(), near=False, ordering=0, **kw) and "in the host's memory" in caplog.records[-1].getMessage()
        assert not A.arm_partner(_side(sim), B._peer_ep(), near=True, ordering=100, **kw) and "in their order" in caplog.records[-1].getMessage()
        assert A.state() == {} and all(r.levelno == logging.INFO for r in caplog.records)
        old = _side(sim)
        del old.lib.formhp_xchg_arrived_config
        for side, said in ((_side(sim, grid=object()), "grid put"), (old, "has no FORMHP-ARRIVED calls")):  # they need it and cannot have it: an error, and every minute again
            assert not A.arm_partner(side, B._peer_ep(), near=True, ordering=0, **kw)
            line = caplog.records[-1]
            assert line.levelno == logging.ERROR and said in line.getMessage() and "NOBODY LOOKS" in line.getMessage() and said in A.state()["why"] and A.state()["on"] is False
        for ordering in (0, None):
            assert A.arm_partner(_side(sim), B._peer_ep(), near=True, ordering=ordering, **kw)
            line = caplog.records[-1].getMessage()
            assert line.startswith("FORMHP-ARRIVED ON rank 1 seat 0") and "self-test PASSED" in line and A.state()["on"] is True
        monkeypatch.setenv(A.ENV, "0")                                                                   # off at the start: tested all the same, so the switch file can turn it on
        assert A.arm_partner(_side(sim), B._peer_ep(), near=True, ordering=0, **kw) and "off by FLLIPER_FORMHP_ARRIVED=0" in caplog.records[-1].getMessage() and A.state()["on"] is False
        monkeypatch.delenv(A.ENV)

        def blind(e, h, ids, w, rows, layer, st):
            sim.formhp_sim_peer_wait(e, h, ids, w, rows, layer, THREADS)
            ctypes.memset(h, 0x11, 16)

        assert not A.arm_partner(_side(sim, wait=blind), B._peer_ep(), near=True, ordering=0, **kw)
        assert caplog.records[-1].levelno == logging.ERROR and "NOBODY LOOKS" in caplog.records[-1].getMessage() and A.state()["on"] is False

        def dies(*_a):
            raise RuntimeError("no launch")

        assert not A.arm_partner(_side(sim, wait=dies), B._peer_ep(), near=True, ordering=0, **kw) and "no launch" in caplog.records[-1].getMessage() and "no launch" in A.state()["why"]
        said, first = A._PARTNER, len(caplog.records)                                                     # requests come and nobody looks: said again every minute, not once
        A.partner_tick()
        assert len(caplog.records) == first
        for no in (2, 3):
            line = said.tick(now=said.told_at + A.EVERY_S + 1.0)
            assert line.startswith("FORMHP-ARRIVED NOT ARMED rank 1 seat 0") and f"said {no} times" in line and caplog.records[-1].levelno == logging.ERROR
        monkeypatch.setenv(A.ENV, "0")                                                                    # nobody is to look: nothing to say
        assert said.tick(now=said.told_at + A.EVERY_S + 1.0) is None
        monkeypatch.delenv(A.ENV)
        assert said.tick(now=said.told_at + A.EVERY_S + 1.0) is not None


def test_a_partner_is_armed_from_its_own_graph_and_nothing_it_lacks_ends_its_start(sim, monkeypatch, caplog):
    from flliper.srt.layers.moe import formhp_peer_order as po

    monkeypatch.setattr(po, "writes_ordering", lambda ordinal: 0)
    graph = types.SimpleNamespace(kernels=_side(sim), ep=B._peer_ep(), seat=0, max_rows=ROWS)
    peer = types.SimpleNamespace(exchange=types.SimpleNamespace(window=types.SimpleNamespace(is_cuda=True)))
    with caplog.at_level(logging.INFO, logger=A.logger.name):
        assert A.arm_for(graph, peer, rank=1, device="cpu") and A.state()["on"] is True
        peer.exchange.window.is_cuda = False
        assert not A.arm_for(graph, peer, rank=3, device="cpu") and "in the host's memory" in caplog.records[-1].getMessage()
        assert not A.arm_for(graph, types.SimpleNamespace(), rank=1, device="cpu") and "AttributeError" in caplog.records[-1].getMessage()


def test_places_that_were_there_before_the_kernel_looked_are_tried_again_and_later(sim):
    """A machine with other work: the first places come before the wait has begun. That is no verdict on the proof; the same request goes again with more time, and what never counts still fails."""
    asked = []

    def early(launch, fill, after_s):
        asked.append(after_s)
        if after_s < 0.03:
            fill()
            return launch()
        return A.threading_during(launch, fill, after_s)

    ok, why = _tested(sim, during=early)
    assert ok, why
    assert asked.count(0.0005) == asked.count(0.004) == asked.count(0.03) == 5 and max(asked) < 1.0
    ok, why = _tested(sim, during=lambda launch, fill, after_s: (fill(), launch()))
    assert not ok and "places were late, counted 0 in 0 request(s)" in why


def test_what_the_card_counted_is_said_at_once_when_something_was_late_and_once_a_minute_otherwise(sim, monkeypatch, caplog):
    with caplog.at_level(logging.INFO, logger=A.logger.name):
        assert A.arm_partner(_side(sim), B._peer_ep(), near=True, ordering=0, seat=0, rank=1, max_rows=ROWS, device="cpu")
        p, n = A._PARTNER, len(caplog.records)
        A.partner_tick()
        assert len(caplog.records) == n                                                                  # nothing served, nothing said
        c = Card(sim)
        assert c.serve(8) and c.serve(8)
        assert p.tick(now=p.told_at + 1.0) is None
        line = p.tick(now=p.told_at + A.EVERY_S + 1.0)
        assert line == "FORMHP-ARRIVED rank 1 seat 0: looked=1 blind=1 late=0 pieces=0 longest_us=0.0 gave_up=0 empty=0" and caplog.records[-1].levelno == logging.INFO
        assert p.tick(now=p.told_at + A.EVERY_S + 1.0) is None                                             # nothing new: not again
        assert c.serve(8, late={2, 3, 4})
        line = p.tick(now=p.told_at + 0.1)
        assert line.startswith("FORMHP-ARRIVED LATE rank 1 seat 0: 1 request(s) with 3 place(s) missing behind their flag, the last one number 11; waited for, the numbers are right | since the start: looked=2")
        assert caplog.records[-1].levelno == logging.WARNING
        monkeypatch.setenv(A.ENV, "0")
        A.partner_tick()
        assert "now goes by the flag alone (FLLIPER_FORMHP_ARRIVED=0)" in caplog.records[-1].getMessage() and p.on is False
        was = c.counted()
        assert c.serve(8) and c.counted() == was
        monkeypatch.setenv(A.ENV, "1")
        A.partner_tick()
        assert p.on is True and c.serve(8) and c.counted()["blind"] == was["blind"] + 1
        monkeypatch.setattr(p, "_fetch", lambda: 1 / 0)
        A.partner_tick()                                                                                  # never into the round
        assert "could not be read" in caplog.records[-1].getMessage()


def test_the_switch_is_on_every_list_and_the_partner_arms_it_ahead_of_the_capture():
    import inspect

    from flliper.srt import formhp_model_switches as ms
    from flliper.srt import formhp_pf2b_switches as sw
    from flliper.srt.environ import envs

    assert A.ENV in sw.NAMES and envs.FLLIPER_FORMHP_ARRIVED.get() is True and A.enabled({}) and not A.enabled({A.ENV: "0"})
    assert not any(A.ENV in values for values in ms.DEFAULTS.values()), "on for every model"
    a = inspect.getsource(pg.attach_peer_graph)
    assert a.index("_seatrows.arm_partner(gr.kernels") < a.index("_arrived.arm_for(gr, peer, rank=rank, device=dev)") < a.index("        gr.capture()\n")
    assert "_arrived.partner_tick()" in inspect.getsource(pg)


def test_one_thread_of_a_kernel_reads_the_word_the_switch_turns():
    """Threads that read two values would meet at different barriers."""
    code = re.sub(r"//[^\n]*", "", (CSRC / "formhp_xchg_kernels.cu").read_text(encoding="utf-8"))
    at = [x.strip() for x in code.splitlines() if re.search(r"\bg_formhp_arrived\b", x)]
    assert at == ["__device__ uint32_t g_formhp_arrived;", "a.on = *(volatile uint32_t*) &g_formhp_arrived;", "return FORMHP_SEATROWS_SET(g_formhp_arrived, &v, sizeof v);"]
    asks = [m.start() for m in re.finditer(r"formhp_arrived_ask\(\)", code)][1:]
    assert len(asks) == 3 and all("if (threadIdx.x == 0) {" in code[code.rfind("__shared__ uint32_t s_", 0, k) if code.rfind("__shared__ uint32_t s_", 0, k) > code.rfind("formhp_peer_wait_core(", 0, k)
                                                                   else code.rfind("formhp_peer_wait_core(", 0, k): k] for k in asks)
