# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1224 FORMHP-SEND-WINDOW (layers/moe/formhp_send_window.py): a prefill window's requests to the partners in calls for whole ranges.

1. whole rounds: the REAL host runtime, partner threads with their flag loop and the exchange over the in-process fabric (the rig of the wavefront tests), against the same round request by
   request: one to four ranges, one to eight chunks over two slots, with the answers collected by whole windows and chunk by chunk;
2. the exchange alone: every byte of every partner's window against the way through Python, a seat of hit rows included; what a request waits for; a stream that stands still; what goes back;
3. the library: its self-test, the ring of the words, the CUDA build; the routes' answers; the switch.

The library's CPU build runs a thread per seat as the seat's stream: the requests leave while the host's thread goes on, as on a card."""

from __future__ import annotations

import ctypes
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))

import formhp_wp11_kit as kit
import test_formhp_exchange_1025 as wp4
import test_formhp_pfovl_1026 as ovl
import test_formhp_pfpipe_1027 as pipe
from flliper.srt import formhp_worker_forward as fw
from flliper.srt.layers.moe import formhp_collect_window as CW
from flliper.srt.layers.moe import formhp_exchange as FX
from flliper.srt.layers.moe import formhp_pfcpp
from flliper.srt.layers.moe import formhp_prefill_compact as P
from flliper.srt.layers.moe import formhp_send_window as SW
from flliper.srt.layers.moe import formhp_transport as ft
from flliper.srt.layers.moe.formhp_exchange import FormhpExchangeGeometry, FormhpExchangeV2, plan_chunks
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=120, suite="stage-a-test-cpu")

rig_factory = ovl.rig_factory
CPU = torch.device("cpu")


@pytest.fixture(scope="module", autouse=True)
def _libs():
    formhp_pfcpp.prepare(("cpu",), wait=True)
    CW.prepare(("cpu",), wait=True)
    SW.prepare(("cpu",), wait=True)
    assert SW.lib("cpu") is not None, SW._LOADER.failed
    yield


@pytest.fixture(autouse=True)
def _way(monkeypatch):
    monkeypatch.setenv(SW.ENV, "1")
    monkeypatch.setattr(FormhpExchangeV2, "DC_ALLOW_CPU", True)
    monkeypatch.setenv("FLLIPER_FORMHP_SE5_DEVCOLLECT_MIN_ROWS", "0")
    monkeypatch.setattr(wp4.PutTransport, "flag_word", lambda self, dst, off: (int(self.fabric.windows[dst].data_ptr()) + int(off), False), raising=False)
    monkeypatch.setattr(wp4.PutTransport, "send_route", lambda self, dst: ft.SendRoute(int(self.fabric.windows[dst].data_ptr()), None, False), raising=False)


# ---------------------------------------------------------------------------------------------------------------------
# 1. whole rounds
# ---------------------------------------------------------------------------------------------------------------------
def _round(rig_factory, monkeypatch, T, run, whole, on=True, seed=3):
    """One round; -> (its output, the host's exchange, how many requests left one by one)."""
    monkeypatch.setenv(SW.ENV, "1" if on else "0")
    monkeypatch.setenv(CW.ENV, "1" if whole else "0")
    r, single = rig_factory(), []
    real = r.ex[0].place_request_chunk
    r.ex[0].place_request_chunk = lambda *a, **k: (single.append(a[5:7]), real(*a, **k))[1]
    y = run(r, ovl.make_toy(r), ovl.tokens(T, seed))
    r.close()
    fw.check_flag_agreement(r.traces[0], {kit.P1: r.traces[kit.P1], kit.P2: r.traces[kit.P2]}, kit.L, depth=2)
    return y, r, single


SEQUENTIAL = lambda r, toy, x: ovl.sequential(r, toy, x, [0])[0]  # noqa: E731


@pytest.mark.parametrize("whole", [True, False])
@pytest.mark.parametrize("T", [8, 16, 21, 40, 61])
def test_a_round_of_one_range(rig_factory, monkeypatch, T, whole):
    want, _r, alone = _round(rig_factory, monkeypatch, T, SEQUENTIAL, whole, on=False)
    got, r, single = _round(rig_factory, monkeypatch, T, SEQUENTIAL, whole)
    n = -(-T // 8)
    assert torch.equal(got, want) and len(alone) == 2 * n * kit.L
    sw = r.ex[0]._sw
    first = n if whole else min(n, 2)                # the first ``depth`` = 2 chunks of a window; all of them where the answers are queued with them
    assert sw.stats["requests"] == 2 * first * kit.L and len(single) == 2 * (n - first) * kit.L
    assert sw.stats["calls"] == kit.L, "one call a window"


@pytest.mark.parametrize("whole", [True, False])
@pytest.mark.parametrize("T,cuts", [(16, [8]), (21, [8]), (32, [8, 16]), (40, [8, 24]), (40, [24]), (40, [8, 16, 24]), (64, [16, 32, 48]), (61, [16, 32]), (24, [8, 16])])
def test_a_round_of_several_ranges(rig_factory, monkeypatch, T, cuts, whole):
    run = lambda r, toy, x: pipe.wavefront_k(r, toy, x, cuts)[0]  # noqa: E731
    want, _r, alone = _round(rig_factory, monkeypatch, T, run, whole, on=False)
    got, r, single = _round(rig_factory, monkeypatch, T, run, whole)
    assert torch.equal(got, want)
    sw, n = r.ex[0]._sw, -(-T // 8)
    assert sw.stats["requests"] + len(single) == len(alone) == 2 * n * kit.L
    if whole:
        assert not single and sw.stats["calls"] <= kit.L * (len(cuts) + 1), "a call a range"
        ln = [x for x in r.lines if "mode=wavefront" in x]
        assert len(ln) == 1 and " deferred_puts=0 " in ln[0], ln        # an early range's requests go out where it opens the window
    else:
        assert all(k >= 2 for _layer, k in single)                      # only those a partner's answer has to make room for


@pytest.mark.parametrize("slow", [1, 2])
def test_a_partner_that_lags_reads_every_request_before_the_next_one_lies_on_it(rig_factory, monkeypatch, slow):
    """Eight chunks over two slots, one partner far behind: a request into a used slot has to stand behind that partner's answer, not behind the quicker one's."""
    lag = {kit.P1: slow == 1, kit.P2: slow == 2}
    real = FormhpExchangeV2.send_partial
    monkeypatch.setattr(FormhpExchangeV2, "send_partial", lambda self, *a, **k: (time.sleep(0.004 if lag.get(self.rank) else 0.0), real(self, *a, **k))[1])
    run = lambda r, toy, x: pipe.wavefront_k(r, toy, x, [16, 32, 48])[0]  # noqa: E731
    want, _r, _a = _round(rig_factory, monkeypatch, 64, run, True, on=False)
    got, r, single = _round(rig_factory, monkeypatch, 64, run, True)
    assert torch.equal(got, want) and not single
    assert r.ex[0]._dc()["xwc"]["dev_ordered"] >= 2 * kit.L * 6          # chunks 2 .. 7 of every window, two seats


def test_the_switch_turns_between_two_rounds(rig_factory, monkeypatch):
    r = rig_factory()
    toy = ovl.make_toy(r)
    seen = []
    for on in ("1", "0", "1"):
        monkeypatch.setenv(SW.ENV, on)
        ref, x = rig_factory(), ovl.tokens(24, 9)
        ref.ex[0].send_window_begin = lambda *a, **k: None
        y = ovl.sequential(r, toy, x, [0], round_no=len(seen))[0] if "round_no" in ovl.sequential.__code__.co_varnames else ovl.sequential(r, toy, x, [0])[0]
        assert torch.equal(y, ovl.sequential(ref, ovl.make_toy(ref), x, [0])[0])
        ref.close()
        seen.append(r.ex[0]._sw.stats["requests"])
    r.close()
    assert seen[0] > 0 and seen[1] == seen[0] and seen[2] == 2 * seen[0]


# ---------------------------------------------------------------------------------------------------------------------
# 2. the exchange alone
# ---------------------------------------------------------------------------------------------------------------------
H, K, E, SUB, DEPTH, PEERS = 16, 2, 12, 8, 2, (1, 2, 3)
TIER = (torch.arange(E) % 4).to(torch.uint8)


def _geo():
    base = dict(host_rank=0, peers=PEERS, hidden_size=H, top_k=K, dtype_bytes=2, max_decode_rows=4, prefill_sub_chunk_rows=SUB, buffer_depth=DEPTH, layers_per_round=4, window_bytes=1)
    probe = FormhpExchangeGeometry(**base)
    base["window_bytes"] = max(probe.required_host_window_bytes, probe.required_peer_window_bytes)
    return FormhpExchangeGeometry(**base)


class World:
    """A host and three partners; rank 2 takes only rows with a place on tier 3 where ``compact``."""

    def __init__(self, T, compact=False, seed=5):
        self.geo, self.fab = _geo(), ft.InProcessFabric()
        self.exs = {r: FormhpExchangeV2(ft.FabricTransport(self.fab, r), self.geo, r, dtype=torch.bfloat16) for r in (0, *PEERS)}
        self.host, self.T, self.plan = self.exs[0], T, plan_chunks(T, SUB)
        if compact:
            self.host.set_compact_peers({2: 3}, tier_source=lambda: types.SimpleNamespace(tier_of=[TIER] * 4))
        g = torch.Generator().manual_seed(seed)
        self.h = torch.randn(T, H, generator=g).to(torch.bfloat16)
        self.ids = torch.randint(-1, E, (T, K), generator=g, dtype=torch.int32)
        self.w = torch.rand(T, K, generator=g)
        self.own = {2: (torch.where(self.ids == 5, torch.tensor(-1, dtype=torch.int32), self.ids), self.w * 2)}      # a relieved seat: its own ids and weights

    def rows_of(self, a=0, b=None, own=False):
        return lambda p: tuple(t[a:b] for t in (self.own.get(p, (self.ids, self.w)) if own else (self.ids, self.w)))

    def by_python(self, rnd, layer, k0, k1, own=False):
        for k in range(k0, k1):
            s, c = list(self.plan)[k]
            for p in PEERS:
                ids, w = self.rows_of(s, s + c, own)(p)
                self.host.place_request_chunk(p, self.h[s: s + c], ids, w, rnd, layer, k, self.plan.n_chunks, credit_known=True)

    def by_call(self, rnd, layer, k0, k1, own=False, **kw):
        sw = self.host.send_window_begin(rnd, self.plan, CPU, {})
        assert sw is not None
        a, b = k0 * SUB, min(self.T, k1 * SUB)
        sw.put(rnd, layer, PEERS, k0, k1, self.plan.n_chunks, self.h[a:b], self.rows_of(a, b, own), None, **kw)
        return sw

    def settle(self):
        """Every request that was queued has run (the seats' threads are joined)."""
        self.host._sw.hd.close()

    def windows(self):
        return {p: self.fab.windows[p].clone() for p in PEERS}


@pytest.mark.parametrize("compact", [False, True])
@pytest.mark.parametrize("own", [False, True])
@pytest.mark.parametrize("T, k0, k1", [(5, 0, 1), (8, 0, 1), (13, 0, 2), (16, 0, 2), (16, 1, 2), (30, 0, 1), (30, 1, 2)])
def test_every_byte_of_every_window_is_that_of_the_way_through_python(T, k0, k1, own, compact):
    a, b = World(T, compact), World(T, compact)
    a.by_python(3, 2, k0, k1, own)
    b.by_call(3, 2, k0, k1, own)
    b.settle()
    for p, want in a.windows().items():
        assert torch.equal(b.fab.windows[p], want), p
    if compact:                                                                              # the collect finds the same row lists
        seat = a.geo.seat_of(2)
        for k in range(k0, k1):
            key = (FX.seq_of(3, 2, 4), k, seat)
            (ra, na), (rb, nb) = a.host._compact_puts[key], b.host._compact_puts[key]
            assert torch.equal(ra, rb) and int(na) == int(nb) == int(b.host._compact_ndev[key][0]) == int(a.host._compact_ndev[key][0])
        assert set(a.host._compact_puts) == set(b.host._compact_puts) == set(b.host._compact_ndev)


def test_a_seat_that_sits_the_round_out_is_not_asked():
    w = World(8)
    before = w.fab.windows[2].clone()
    sw = w.host.send_window_begin(0, w.plan, CPU, {})
    sw.put(0, 0, (1, 3), 0, 1, 1, w.h, w.rows_of(), None)
    w.settle()
    assert torch.equal(w.fab.windows[2], before) and not torch.equal(w.fab.windows[1], before)


def test_a_later_chunk_waits_for_that_seats_answer_and_a_seat_of_hit_rows_is_collected(monkeypatch):
    """Five chunks over two slots in one call; the answers are queued with them. Rank 3 answers late: its slot keeps the request until then, the other seats' go on."""
    monkeypatch.setenv(CW.ENV, "1")
    w = World(40, compact=True)
    assert w.host.collect_window_begin(0, w.plan, CPU)
    w.by_call(0, 1, 0, 5)
    g = w.geo
    seq, use = FX.seq_of(0, 1, 4), w.host._use(0, 1, 0)
    flag = lambda p, slot: int(w.fab.windows[p][g.peer_req_arrive_flag(slot): g.peer_req_arrive_flag(slot) + 4].view(torch.int32))  # noqa: E731
    head = lambda p, slot: w.fab.windows[p][g.peer_req_slot(slot): g.peer_req_slot(slot) + 16].view(torch.int32).tolist()  # noqa: E731

    def until(what, s=5.0):
        t0 = time.monotonic()
        while not what():
            assert time.monotonic() - t0 < s, "never"
            time.sleep(0.001)

    part, total = {}, torch.zeros(40, H)
    tier_hit = P.rows_hit(TIER, w.ids, 3)

    def answer(p, k):
        a, c = k * SUB, w.plan.counts[k]
        x = part[p, k] = torch.randint(-8, 9, (c, H)).float()
        if p == 2:
            order, n = P.compact_plan(tier_hit[a: a + c])
            total[a + order[: int(n)]] += x[: int(n)]
            w.exs[p].send_partial_compact(x[: int(n)], 0, 1, k, 5, c, deadline_s=5.0)
        else:
            total[a: a + c] += x
            w.exs[p].send_partial(x, 0, 1, k, 5, deadline_s=5.0)

    for p in PEERS:
        until(lambda: flag(p, 1) == use)                                        # chunks 0 and 1 are there
        assert head(p, 0)[:3] == [seq, 0, 5] and head(p, 1)[:3] == [seq, 1, 5]
    for p in (1, 2):
        for k in range(5):
            until(lambda: flag(p, k % 2) == use + k // 2)
            answer(p, k)
    time.sleep(0.05)
    assert head(3, 0)[:3] == [seq, 0, 5] and flag(3, 0) == use, "rank 3 has not answered chunk 0: chunk 2 may not lie on it"
    for k in range(5):
        until(lambda: flag(3, k % 2) == use + k // 2)
        assert head(3, k % 2)[1] == k
        answer(3, k)
    got = torch.zeros(40, H)
    w.host.collect_window_add(0, 1, got, 4)
    assert torch.equal(got, total) and w.host._sw.stats["calls"] == 2            # the row lists first: the answers' links read them
    w.host.devcollect_round_end()


def test_an_early_range_stands_behind_the_window_before(monkeypatch):
    """What FormhpHostRuntime names for one of the first chunks: the last occupant of its slot in the window that is still out."""
    monkeypatch.setenv(CW.ENV, "1")
    w = World(8)
    g, use = w.geo, w.host._use(0, 1, 0)
    assert w.host.collect_window_begin(0, w.plan, CPU)
    w.by_call(0, 0, 0, 1)
    w.host.collect_window_queue(0, 0, 1)
    w.by_call(0, 1, 0, 1, behind={0: (0, 0, 0)})
    word = lambda p: int(w.fab.windows[p][g.peer_req_arrive_flag(0): g.peer_req_arrive_flag(0) + 4].view(torch.int32))  # noqa: E731
    time.sleep(0.05)
    assert all(word(p) == w.host._use(0, 0, 0) for p in PEERS), "window 1's request lies on one that nobody has answered"
    w.exs[1].send_partial(torch.zeros(8, H), 0, 0, 0, 1, deadline_s=5.0)
    t0 = time.monotonic()
    while word(1) != use:
        assert time.monotonic() - t0 < 5.0
    assert word(2) != use and word(3) != use
    for p in (2, 3):
        w.exs[p].send_partial(torch.zeros(8, H), 0, 0, 0, 1, deadline_s=5.0)
    w.settle()
    assert all(word(p) == use for p in PEERS)
    w.host._cw._forget()


@pytest.mark.parametrize("n, ring", [(1, 16), (2, 32)])
def test_a_stream_that_stands_still_is_named_and_nothing_is_written_over(monkeypatch, n, ring):
    """The ring of the words is as long as a pass is wide: a stream that never moves is met sixteen segments later -- nothing of that call is queued, it is asked again, then named.
    ``n`` = 2: the first segment is left half full, because the next call's two requests do not fit into what is left of it; its event has to stand all the same."""
    w, gate = World(8 * n), threading.Event()
    w.host._send_window().tested[("cpu", -1, False)] = ""                              # (the self-test sends two chunks at once: more than a segment of this ring)
    monkeypatch.setattr(SW, "RING", ring)
    monkeypatch.setattr(SW, "BUSY_S", 0.05)
    sw = w.host.send_window_begin(0, w.plan, CPU, {})
    put = lambda layer, k1, *a: sw.put(0, layer, PEERS, 0, k1, n, w.h[: k1 * SUB], w.rows_of(0, k1 * SUB), None, *a)  # noqa: E731
    wait = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p)(lambda _h, _t, _s: 0 if gate.wait(20.0) else 1)
    order = (ctypes.c_int64 * 3)(1, 1, 1)
    real = sw._order
    sw._order = lambda *a: (setattr(sw._p, "order_fn", ctypes.cast(wait, ctypes.c_void_p).value), order)[1]
    put(0, 1, {0: (0, 0, 0)})                                                   # every seat's stream stops in front of this request
    sw._order = real
    for layer in range(15):
        put(layer % 4, n)
    with pytest.raises(FX.FormhpTransportUnusable, match=rf"layer 3: the requests of chunks 0 to {n - 1} were refused at seat 0, chunk -1 \(code 1004"):
        put(3, n)
    assert sw.stats["busy"] > 1 and sw.stats["requests"] == (1 + 15 * n) * 3
    gate.set()
    t0 = time.monotonic()
    while True:                                                                 # the streams move again: the same call goes through
        try:
            put(3, n)
            break
        except FX.FormhpTransportUnusable:
            assert time.monotonic() - t0 < 5.0
    w.settle()


@pytest.mark.parametrize("which", ["send", "collect"])
@pytest.mark.parametrize("text, rows, takes", [("0", 8, False), ("1", 61, True), ("16", 8, True), ("16", 16, True), ("16", 21, False), ("off", 8, False), ("", 61, True), ("nonsense", 61, True)])
def test_either_switch_can_hold_for_short_passes_alone(monkeypatch, caplog, which, text, rows, takes):
    """A short pass is limited by the host's thread, a wide one is not: a number above 1 is the most rows of a pass that goes in one call."""
    caplog.set_level("INFO")
    w, mod = World(rows), SW if which == "send" else CW
    monkeypatch.setenv(mod.ENV, text)
    got = w.host.send_window_begin(0, w.plan, CPU, {}) is not None if which == "send" else w.host.collect_window_begin(0, w.plan, CPU)
    assert bool(got) is takes
    said = [r.getMessage() for r in caplog.records if mod.MARK in r.getMessage() and " OFF for a round" in r.getMessage()]
    if text == "16" and not takes:
        assert len(said) == 1 and f"more than 16 rows ({mod.ENV})" in said[0]
    elif takes:
        assert not said
    if which == "collect" and takes:
        w.host.devcollect_round_end()


def test_what_does_not_fit_goes_one_by_one_and_is_named_once(monkeypatch, caplog):
    caplog.set_level("INFO")
    w = World(8, compact=True)
    ask = lambda rnd, plan=w.plan: w.host.send_window_begin(rnd, plan, CPU, {})  # noqa: E731
    monkeypatch.setenv(SW.ENV, "0")
    assert ask(0) is None and ask(1) is None
    monkeypatch.setenv(SW.ENV, "1")
    w.host.compact_cold_of = lambda *a: None
    assert ask(2) is None
    w.host.compact_cold_of = None
    monkeypatch.setattr(w.host.transport, "send_route", lambda dst: None if dst == 3 else ft.SendRoute(int(w.fab.windows[dst].data_ptr()), None, False))
    assert ask(3) is None
    monkeypatch.undo()
    monkeypatch.setenv(SW.ENV, "1")                                             # the undo took the fixture's too, and the server's own value is 0 until the way has run on the cards
    assert ask(4, plan_chunks(4, SUB)) is None                                  # a decode window
    monkeypatch.setattr(SW, "selftest", lambda lb, dev, hits: "bytes differ")
    assert ask(5) is None
    text = [r.getMessage() for r in caplog.records if SW.MARK in r.getMessage() and " OFF for a round" in r.getMessage()]
    for i, why in enumerate((f"switch {SW.ENV}=0", "cold experts as well", "seat 2 (rank 3): its route names no address", "a decode window", "the self-test failed: bytes differ")):
        assert why in text[i], text
    assert len(text) == 5, "each reason once"
    with pytest.raises(RuntimeError, match="round 5 does not send this way"):
        w.host._sw.put(5, 0, PEERS, 0, 1, 1, w.h, w.rows_of(), None)


def test_the_time_of_a_call_stands_in_the_sections_of_the_way_through_python(monkeypatch):
    """FORMHP-PFPY compares both ways: the requests under put_xfer, the answers that were queued on the way under coll_other."""
    monkeypatch.setenv(CW.ENV, "1")
    w, seen = World(24), {}
    w.host.pfpy = types.SimpleNamespace(add=lambda k, ms: seen.__setitem__(k, seen.get(k, 0.0) + ms), note_cpp=lambda k: seen.__setitem__(k, 1))
    real = w.host.collect_window_queue
    monkeypatch.setattr(w.host, "collect_window_queue", lambda *a: (time.sleep(0.02), real(*a))[1])
    assert w.host.collect_window_begin(0, w.plan, CPU)
    t0 = time.perf_counter()
    w.by_call(0, 0, 0, 3)
    ms = (time.perf_counter() - t0) * 1e3
    assert seen["put_range"] == 1 and 20.0 <= seen["coll_other"] < ms and 0.0 < seen["put_xfer"] < ms - 19.0
    for k in range(3):
        for p in PEERS:
            w.exs[p].send_partial(torch.zeros(8, H), 0, 0, k, 3, deadline_s=5.0)
    w.host.collect_window_add(0, 0, torch.zeros(24, H), 2)
    w.host.devcollect_round_end()


def test_a_moved_window_is_opened_anew_and_an_open_one_is_kept():
    w = World(8)
    a = w.by_call(0, 0, 0, 1).hd
    assert w.by_call(1, 0, 0, 1).hd is a
    w.fab.windows[2] = torch.zeros_like(w.fab.windows[2])
    sw = w.by_call(2, 0, 0, 1)
    assert sw.hd is not a and int(w.exs[2].window.sum()) != 0
    w.settle()
    assert bool(w.fab.windows[2].any())


# ---------------------------------------------------------------------------------------------------------------------
# 3. the library, the routes, the switch
# ---------------------------------------------------------------------------------------------------------------------
def test_the_self_test_and_its_line():
    assert SW.selftest(SW.lib("cpu"), CPU) == SW.selftest(SW.lib("cpu"), CPU, hits=False) == ""
    w = World(8)
    assert w.host._send_window().outlook(CPU) == f"{SW.MARK} BOOT on rank=0 why=-"
    assert w.host.send_window_outlook(None) == ""


def test_the_self_test_sees_a_wrong_byte(monkeypatch):
    real = P.pack_reference
    monkeypatch.setattr(P, "pack_reference", lambda *a: real(*a).index_fill(0, torch.tensor([20]), 1))
    assert "seat 1 chunk 0: the slot's bytes differ" in SW.selftest(SW.lib("cpu"), CPU)


@pytest.mark.skipif(not (os.path.exists("/usr/local/cuda/bin/nvcc") or shutil.which("nvcc")), reason="no CUDA compiler here")
def test_the_cuda_library_builds(tmp_path):
    nvcc = "/usr/local/cuda/bin/nvcc" if os.path.exists("/usr/local/cuda/bin/nvcc") else shutil.which("nvcc")
    so = str(tmp_path / "libsend.so")
    r = subprocess.run(["make", "-C", formhp_pfcpp.CSRC_DIR, "-f", "formhp_send.mk", f"NVCC={nvcc}", f"SND_SO={so}", so], capture_output=True, text=True)
    assert r.returncode == 0, (r.stdout + r.stderr)[-2000:]
    lb = ctypes.CDLL(so)
    buf = (ctypes.c_uint64 * 7)()
    assert lb.formhp_snd_abi(buf, 7) == 7 and tuple(buf) == (SW.ABI_VERSION, ctypes.sizeof(SW.SeatC), ctypes.sizeof(SW.OpenC), ctypes.sizeof(SW.PutC), SW.OpenC.words_host.offset,
                                                              SW.PutC.order.offset, 1)


def test_the_python_side_has_the_librarys_numbers():
    with open(os.path.join(formhp_pfcpp.CSRC_DIR, "formhp_send.h"), encoding="utf-8") as f:
        c = dict(re.findall(r"#define FORMHP_SND_(\w+) (\d+)u?", f.read()))
    assert (int(c["ABI_VERSION"]), int(c["MAX_SEATS"]), int(c["MAX_DEPTH"]), int(c["WORDS"]), int(c["SEGMENTS"])) == (SW.ABI_VERSION, SW.MAX_SEATS, SW.MAX_DEPTH, SW.WORDS, SW.SEGMENTS)
    assert (int(c["ALL"]), int(c["HITS"]), int(c["HEADER_BYTES"])) == (SW.ALL, SW.HITS, FX.HEADER_BYTES) and SW.RING % SW.SEGMENTS == 0


def test_a_3080s_route_names_the_addresses_of_its_own_put():
    """Bar1ExchangeTransport.put_parts with a flag and what it tells a sender: base, fence and stream are the same."""
    t = object.__new__(ft.Bar1ExchangeTransport)
    region = types.SimpleNamespace(peers={2: types.SimpleNamespace(dev_ptr=0x1000)}, fence_word=torch.zeros(1), closed=False)
    t.bar1, t.device, t.stream, t._fence, t._fence_dirty = region, torch.device("cpu"), None, object(), {2: True}
    t._pf_target = lambda dst: ("cuda", region, region.peers[dst], 7, 0) if dst == 2 else None
    rt = t.send_route(2)
    assert (rt.base, rt.stream, rt.fence, rt.sent) == (0x1000, None, True, None) and t.graph_window_ptr(2) == 0x1000
    assert t._fence_dirty[2] is True and t.send_route(3) is None                # somebody's payload still waits for its fence: that is not this route's to forget
    routed = object.__new__(ft.RoutedExchangeTransport)
    routed.routes = {2: t, 5: object()}
    assert routed.send_route(2).base == 0x1000 and routed.send_route(5) is None and routed.send_route(9) is None


def test_a_v100s_route_sends_on_its_own_stream():
    from flliper.srt.layers.moe import formhp_v100_host as V

    cls = next(c for c in vars(V).values() if isinstance(c, type) and "send_route" in vars(c))
    t = object.__new__(cls)
    t.pf_sim, t.dev_ptr, t.fence_on, t._dirty, t._stream = False, 0x4000, True, True, "stream"
    t._ring_ready = lambda: True
    rt, before = t.send_route(4), dict(t._pfs)
    assert (rt.base, rt.stream, rt.fence) == (0x4000, "stream", True)
    rt.sent(3)
    assert t._dirty is True and t._pfs["ring_puts"] == before["ring_puts"] + 3 and t._pfs["fences"] == before["fences"] + 3
    t._pfs.update(before)
    t._ring_ready = lambda: False
    assert t.send_route(4) is None


def test_the_switch_stands_where_a_switch_has_to():
    from flliper.srt import formhp_model_switches as MS
    from flliper.srt import formhp_pf2b_switches as sw
    from flliper.srt.environ import envs

    assert SW.ENV in sw.NAMES and envs.FLLIPER_FORMHP_SEND_WINDOW.default == "1"
    assert all(d.get(SW.ENV, "0") == "0" for d in MS.DEFAULTS.values()), "off only until it has run on a model's cards"
