# SPDX-License-Identifier: Apache-2.0
"""formhp-xwincredit-1109 (F-A + F-B): the request-slot credit PER SEAT across what the card has only QUEUED.

230v7x9 died 09.11.: with S-E5 DEVCOLLECT a chunk is "collected" once its collect is QUEUED on the seat chains; the wavefront's early put of the
next window (and the window's own put of chunk k + depth) went into the request slot of the slowest seat (V100 rank 4) before that seat had READ the
previous occupant: ``request header (seq 2408224, chunk 0) at round 50171 layer 15 chunk 4, expected seq 2408223 chunk 4``.

CPU model (``FormhpExchangeV2.DC_ALLOW_CPU``, real exchange objects over the in-process fabric, four seats, depth 2, n = 5 chunks). The CPU build of the
stream ops would WAIT in the calling thread -- no queued-only state to be wrong about -- so the chain's ``link`` is replaced by a deferred one: the link
returns at once, a small CARD thread fires its arrival event (and writes its credit) once the seat's arrive flag is in -- the card's behaviour. The
event's ``wait`` blocks the calling thread (thread = stream) and is what ``dc_order_after_read`` queues on the put stream on a card. A seat
(rank 4, the "V100") reads its requests late.

Pinned: no seat ever sees another header than the one it awaits (in-window put of chunk k + depth, and the next window's early chunk 0 through the
REAL ``_pfo_flush_body``); the mutants (no edge) are caught; ``_pfo_slot_state`` says "dev" for a slot whose last occupant is only queued; a window
whose links are pending keeps its slot state; F-B: a dead seat other than the counterparty is named at once and its pending waits are released."""

from __future__ import annotations

import os
import sys
import threading
import time
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))

from flliper.srt import formhp_devorder as D
from flliper.srt import formhp_worker_forward as fw
from flliper.srt.layers.moe import formhp_exchange as FX
from flliper.srt.layers.moe import formhp_pfcpp
from flliper.srt.layers.moe import formhp_transport as ft
from flliper.srt.layers.moe.formhp_exchange import FormhpExchangeGeometry, FormhpExchangeV2, plan_chunks
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

H, K = 16, 2
PEERS = (1, 2, 3, 4)
SLOW = 4
N = 5                      # chunks of a window (the crash: 8239 / 9201 rows = 5 chunks of 2048; live ring depth 4, FLLIPER_FORMHP_PF_XCHG_DEPTH)
#: (ring depth, chunks): the two live deaths (depth 4, n 5: chunk 4 shares slot 0 with chunk 0 of the next layer), n 8 = two laps of depth 4,
#: depth 2 = the DEFAULT_BUFFER_DEPTH fallback
SHAPES = [(2, 5), (4, 5), (4, 8)]
LAYER = 2
ROUND = 0
LAG = 0.12                 # the slow seat reads each request this late


@pytest.fixture(scope="module", autouse=True)
def _cpu_lib():
    from flliper.srt.layers.moe import formhp_send_window as SW

    formhp_pfcpp.prepare(("cpu",), wait=True)
    SW.prepare(("cpu",), wait=True)      # (here: built inside a test, the slow seat would have answered by then)
    if not formhp_pfcpp.se5_available("cpu"):
        pytest.skip(f"cpu stream ops unavailable: {formhp_pfcpp._FAILED.get('cpu')}")
    yield


@pytest.fixture(autouse=True)
def _allow_cpu(monkeypatch):
    monkeypatch.setattr(FormhpExchangeV2, "DC_ALLOW_CPU", True)
    monkeypatch.setenv("FLLIPER_FORMHP_SE5_DEVCOLLECT", "1")


def _world(peers=PEERS, depth=2):
    base = dict(host_rank=0, peers=tuple(peers), hidden_size=H, top_k=K, dtype_bytes=2, max_decode_rows=4,
                prefill_sub_chunk_rows=8, buffer_depth=depth, layers_per_round=4, window_bytes=1)
    probe = FormhpExchangeGeometry(**base)
    base["window_bytes"] = max(probe.required_host_window_bytes, probe.required_peer_window_bytes)
    geo = FormhpExchangeGeometry(**base)
    fab = ft.InProcessFabric()
    exs = {r: FormhpExchangeV2(ft.FabricTransport(fab, r), geo, r, dtype=torch.bfloat16) for r in (0, *peers)}
    _KEEP.append((fab, exs))   # the card thread writes credits to raw window addresses: the windows outlive the test function's frame (see ``card``)
    return geo, exs


# ---------------------------------------------------------------------------------------------------------------------------- the card model
_KEEP: list = []
class VEvent:
    """torch.cuda.Event's surface the exchange uses: query() and wait(stream) (here the thread is the stream)."""

    def __init__(self):
        self.e = threading.Event()

    def query(self):
        return self.e.is_set()

    def synchronize(self):
        self.e.wait()

    def wait(self, stream=None):
        if not self.e.wait(10.0):
            raise AssertionError("the card never ran the link this put waits for")


class Card:
    """Runs each deferred link once its flag word is in: credit written, arrival + done fired (the card stream's WAIT -> LAND -> CREDIT -> event)."""

    def __init__(self):
        self.items = []
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.th = threading.Thread(target=self._run, daemon=True)

    def add(self, ln, credit):
        with self.lock:
            self.items.append((ln, credit))

    def _run(self):
        while not self.stop.is_set():
            with self.lock:
                items = list(self.items)
            for ln, credit in items:
                if ln.done.query():
                    continue
                if ((int(ln.flag.view[0]) - ln.want) & 0xFFFFFFFF) < (1 << 31):
                    if isinstance(credit, tuple):
                        w, v = credit
                        formhp_pfcpp.stream_write_u32(w.addr, v, None, device=False, kind="cpu")
                    elif credit is not None:
                        credit()
                    ln.arrival.e.set()
                    ln.done.e.set()
            time.sleep(0.001)

    def __enter__(self):
        self.th.start()
        return self

    def __exit__(self, *a):
        self.stop.set()
        self.th.join(2.0)


@pytest.fixture
def card(monkeypatch):
    c = Card()

    def link(self, flag, want, *, land=None, credit=None, peer=None, label=""):
        ln = D.Link(flag=flag, want=int(want), peer=peer, label=label)
        ln.arrival, ln.done = VEvent(), VEvent()
        c.add(ln, credit)
        if land is not None:
            land()          # reads whatever the slot holds NOW: the data is not what this test is about, the ORDER of the puts is
        self.links.append(ln)
        self.modes["model"] = self.modes.get("model", 0) + 1
        return ln

    monkeypatch.setattr(D.DevOrderChain, "link", link)
    with c:
        yield c
    _KEEP.clear()      # only after the card thread was joined: no raw-address write into a freed window


# ---------------------------------------------------------------------------------------------------------------------------- the seats
def _req(rows=8):
    return (torch.zeros((rows, H), dtype=torch.bfloat16), torch.zeros((rows, K), dtype=torch.int32), torch.ones((rows, K), dtype=torch.float32))


class Seats:
    """Four peer threads. Each reads request k of its windows, answers with its partial; the SLOW seat waits LAG before each read. Any exception
    (the V100's ``request header ... expected ...``) is kept."""

    def __init__(self, exs, windows, n_chunks=N, lag=LAG):
        self.n = n_chunks
        self.errors = []
        self.done = {}
        self.ths = []
        for p in PEERS:
            t = threading.Thread(target=self._run, args=(exs[p], p, windows, lag if p == SLOW else 0.0), daemon=True)
            self.ths.append(t)
            t.start()

    def _run(self, ex, p, windows, lag):
        try:
            for layer, chunks in windows:
                for k in chunks:
                    if lag:
                        time.sleep(lag)
                    ex.await_request(ROUND, layer, k, deadline_s=8.0)
                    ex.send_partial(torch.full((8, H), float(p)), ROUND, layer, k, self.n, deadline_s=8.0)
                    self.done[(p, layer, k)] = True
        except BaseException as exc:  # noqa: BLE001
            self.errors.append((p, type(exc).__name__, str(exc)[:160]))

    def join(self, t=12.0):
        for th in self.ths:
            th.join(t)
        return self.errors


# ---------------------------------------------------------------------------------------------------------------------------- IN-WINDOW
@pytest.mark.parametrize("depth,n", SHAPES, ids=[f"depth{d}-n{n}" for d, n in SHAPES])
@pytest.mark.parametrize("mutant", [False, True], ids=["credit", "mutant-no-edge"])
def test_in_window_a_put_of_chunk_k_plus_depth_never_overwrites_the_slowest_seats_unread_slot(monkeypatch, card, mutant, depth, n):
    geo, exs = _world(depth=depth)
    host = exs[0]
    if mutant:
        monkeypatch.setattr(FormhpExchangeV2, "dc_order_after_read", lambda self, *a, **k: False)
    plan = plan_chunks(n * 8, 8)
    total = torch.zeros(n * 8, H)
    seats = Seats(exs, [(LAYER, range(n))], n)
    h, ids, w = _req()
    for k in range(min(depth, n)):
        for p in PEERS:
            host.place_request_chunk(p, h, ids, w, ROUND, LAYER, k, n, deadline_s=8.0)
    err = None
    try:
        for k in range(n):
            host.collect_chunk(ROUND, LAYER, k, plan, total, deadline_s=8.0)     # QUEUED on the card model, returns at once
            if k + depth < n:
                for p in PEERS:   # the blocking window path: the shared consumed word is the credit it had
                    host.place_request_chunk(p, h, ids, w, ROUND, LAYER, k + depth, n, deadline_s=8.0)
    except BaseException as exc:  # noqa: BLE001
        err = exc
    errors = seats.join()
    if n <= depth:
        return   # no chunk shares a slot inside the window (nothing to pin; the shapes above all have n > depth)
    if mutant:
        assert any(e[0] == SLOW and "Header" in e[1] for e in errors), f"the mutant must be caught (the overwrite of the slow seat): {errors}"
    else:
        assert err is None and errors == [], f"{err!r} {errors}"
        x = host._dc()["xwc"]
        assert x.get("dev_ordered", 0) >= 1
        assert x.get("held", {}).get(geo.seat_of(SLOW), 0) >= 1, f"the slow seat was never held: {x}"


# ---------------------------------------------------------------------------------------------------------------------------- CROSS-WINDOW (the crash)
def _rt(ex):
    rt = fw.FormhpHostRuntime.__new__(fw.FormhpHostRuntime)
    rt.__dict__.update(exchange=ex, pfovl=None, deadline_s=8.0, _rec=lambda *a: None, _pfo_next=None, _pfo_coll=None, _pfo_flushing=False,
                       _put_stream_for=lambda h, p: None)
    return rt


def _next_window(rt, layer, n, k_pre):
    from flliper.srt.formhp_pf_overlap import RangePart

    h, ids, w = _req(8 * k_pre)
    part = RangePart(r=0, start=0, n=8 * k_pre, k0=0, k1=k_pre, h=None, ids=None, w=None, shared=None, h_wire=h, ids32=ids, w32=w, rows_ready=True)
    sp = types.SimpleNamespace(early=True, placed=0, k_pre=k_pre, bounds=lambda: [(8 * i, 8) for i in range(n)], part_of_chunk=lambda k: part,
                               round_no=ROUND, layer=layer, seq=layer, plan=plan_chunks(8 * n, 8), parts=[part], t_put_end=0.0,
                               t_first_collect=0.0)
    rt._pfo_next = sp
    return sp


@pytest.mark.parametrize("depth,n", SHAPES, ids=[f"depth{d}-n{n}" for d, n in SHAPES])
@pytest.mark.parametrize("mutant", [False, True], ids=["credit", "mutant-credit-k-below-depth-removed"])
@pytest.mark.parametrize("calls", [False, True], ids=["one-by-one", "in-one-call"])
def test_cross_window_the_early_chunks_wait_for_the_slowest_seats_read_of_the_last_occupants(monkeypatch, card, mutant, depth, n, calls):
    """230v7x9 round 50171 / 7xa round 45598: depth 4, n 5 -- window L's chunk 4 holds slot 0 (chunk 0 of L + 1 shares it and never waits for credit);
    it is collected (QUEUED); window L + 1's chunk 0 goes into slot 0 at once. The in-window puts here are the eager path's (a put only after the
    seat's partial of k - depth arrived: safe), so the ONLY hazard is the window boundary. n 8 = two laps of depth 4: every early chunk 0..3 follows
    the last occupant 4..7 of its slot."""
    geo, exs = _world(depth=depth)
    host = exs[0]
    plan = plan_chunks(n * 8, 8)
    total = torch.zeros(n * 8, H)
    rt = _rt(host)
    k_pre = min(depth, n)       # range A's early chunks: every slot of the next window's first lap
    if mutant:   # the credit for chunk k < depth removed: the slot is "free" whenever it is collected, as before
        monkeypatch.setattr(FormhpExchangeV2, "dc_slot_pending", lambda self, *a, **k: [])
    seats = Seats(exs, [(LAYER, range(n)), (LAYER + 1, range(k_pre))], n)
    h, ids, w = _req()
    placed = {p: 0 for p in PEERS}

    def eager():
        for p in PEERS:
            while placed[p] < n and (placed[p] < depth or host.put_ready(p, ROUND, LAYER, placed[p])):
                host.place_request_chunk(p, h, ids, w, ROUND, LAYER, placed[p], n, deadline_s=8.0, credit_known=True)
                placed[p] += 1

    eager()
    for k in range(n):
        t_end = time.monotonic() + 8.0
        while any(placed[p] <= k for p in PEERS) and time.monotonic() < t_end:
            eager()
            time.sleep(0.001)
        host.collect_chunk(ROUND, LAYER, k, plan, total, deadline_s=8.0)       # queued
        eager()
    while any(placed[p] < n for p in PEERS):
        eager()
        time.sleep(0.001)
    rt._pfo_coll = (ROUND, LAYER, n, n - 1)                                     # what _pfo_after_collect books after the last collect
    sp = _next_window(rt, LAYER + 1, n, k_pre)
    monkeypatch.setenv("FLLIPER_FORMHP_SEND_WINDOW", str(int(calls)))           # nemochonk-1224: the early requests one by one, or all of them in one call
    put = fw.FormhpHostRuntime._pfo_flush_body(rt, sp, False)                   # the REAL early flush of window L+1's first lap
    assert put == k_pre and (host._sw.stats["requests"] == k_pre * len(PEERS) if calls else host._sw is None or not host._sw.on)
    errors = seats.join()
    if mutant:
        assert any(e[0] == SLOW and "Header" in e[1] for e in errors), f"the mutant must be caught: {errors}"
    else:
        assert errors == [], errors
        assert all(seats.done[(p, LAYER + 1, k)] for p in PEERS for k in range(k_pre))
        x = host._dc()["xwc"]
        assert x.get("held", {}).get(geo.seat_of(SLOW), 0) >= 1, f"the slow seat was never held: {x}"


def test_the_xwin_credit_line_names_what_the_credit_did(card, caplog):
    from flliper.srt import feature_effect as fe0

    fe0.reset_for_tests()
    geo, exs = _world()
    host = exs[0]
    host._dc()["xwc"] = {"checked": 6, "dev_ordered": 3, "read_known": 3, "host_checked": 2, "overwrites_prevented": 2, "held": {3: 2}}
    with caplog.at_level("INFO"):
        line = host._xwin_credit_line(50171)
    assert line.startswith("FORMHP-XWIN-CREDIT rank=0 round=50171 checked=6 dev_ordered=3 read_known=3 host_checked=2 ")
    assert "held_by_seat={3/rank4:2}" in line and line.endswith("overwrites_prevented=2")   # seat 3 = rank 4 (A4: the rank is printed)
    assert any("FORMHP-XWIN-CREDIT" in r.getMessage() for r in caplog.records)
    assert host._xwin_credit_line(50172) == ""      # deltas: nothing new, nothing said
    from flliper.srt import feature_effect as fe

    f = fe._FEATURES.get("xwin-credit-devcollect")
    assert f is not None and f.counters.get("overwrites_prevented") == 2 and f.counters.get("held_seat3") == 2
    ln = fe.line_for(f, 60.0)
    assert ln is not None and "name=xwin-credit-devcollect" in ln and "overwrites_prevented=2" in ln and "held_by_seat={3:2}" in ln


# ---------------------------------------------------------------------------------------------------------------------------- _pfo_slot_state
def _state_rt(n, last, pending, *, arrived=(), have_pending_api=True, depth=2):
    geo = types.SimpleNamespace(buffer_depth=depth, pull_depth=5, peers=(1, 2, 3, 4))
    seen = []

    def dc_slot_pending(peers, r, l, j):
        seen.append((tuple(peers), r, l, j))
        return [p for p in peers if p in pending]

    ex = types.SimpleNamespace(geometry=geo, pull=False, xwin_credit=True, partial_arrived=lambda p, r, l, j: p in arrived)
    if have_pending_api:
        ex.dc_slot_pending = dc_slot_pending
    return types.SimpleNamespace(exchange=ex, _pfo_coll=(7, 3, n, last)), seen


@pytest.mark.parametrize("depth,n,last,k,pending,want", [
    (2, 5, 4, 0, (4,), "dev"),    # slot 0 last held by chunk 4, collected = queued, seat 4's link has not run -> not "free"
    (2, 5, 4, 0, (), "free"),     # every link ran
    (2, 5, 4, 1, (3, 4), "dev"),  # slot 1 last held by chunk 3
    (4, 5, 4, 0, (4,), "dev"),    # THE CRASH (live ring depth 4): chunk 4 shares slot 0 with chunk 0 of the next layer, which waits for no credit
    (4, 5, 4, 0, (), "free"),
    (4, 5, 4, 2, (4,), "dev"),    # slot 2 last held by chunk 2
    (4, 8, 7, 3, (4,), "dev"),    # n 8: two laps, slot 3 last held by chunk 7
    (4, 8, 7, 0, (1, 2), "dev"),
])
def test_slot_state_collected_is_not_free_while_a_seats_link_is_pending(depth, n, last, k, pending, want):
    rt, seen = _state_rt(n, last, pending, depth=depth)
    assert fw.FormhpHostRuntime._pfo_slot_state(rt, k) == want
    j = max(j for j in range(n) if j % depth == k % depth)
    assert seen and seen[0][1:] == (7, 3, j) and seen[0][0] == (1, 2, 3, 4)   # the evidence asked for is the slot's LAST occupant, every prefill seat


def test_slot_state_of_a_chunk_not_collected_yet_still_needs_the_real_arrival():
    rt, _seen = _state_rt(5, 2, (4,))                         # slot 1's last occupant (chunk 3) is not collected: the xwin rule, the host's own evidence
    assert fw.FormhpHostRuntime._pfo_slot_state(rt, 1) is None
    rt2, _seen = _state_rt(5, 2, (), arrived=(1, 2, 3, 4))
    assert fw.FormhpHostRuntime._pfo_slot_state(rt2, 1) == "xwin"


def test_slot_state_without_the_device_collect_is_what_it_was():
    rt, seen = _state_rt(5, 4, (4,), have_pending_api=False)
    assert fw.FormhpHostRuntime._pfo_slot_state(rt, 0) == "free" and seen == []
    rt._pfo_coll = None
    assert fw.FormhpHostRuntime._pfo_slot_state(rt, 0) == "free"


def test_window_collected_keeps_the_slot_state_while_a_link_is_pending_and_drops_it_after():
    pend = {"v": True}
    ex = types.SimpleNamespace(dc_window_pending=lambda r, l: pend["v"])
    rt = types.SimpleNamespace(exchange=ex, _pfo_coll=(1, 2, 3, 1), _pfo_next=None, pfovl=None)
    plan = types.SimpleNamespace(n_chunks=5)
    fw.FormhpHostRuntime._pfo_window_collected(rt, 1, 2, plan, 0.0)
    assert rt._pfo_coll == (1, 2, 5, 4), "the slot state of a window with pending links must survive its collect (not None = 'nothing outstanding')"
    pend["v"] = False
    fw.FormhpHostRuntime._pfo_window_collected(rt, 1, 2, plan, 0.0)
    assert rt._pfo_coll is None
    rt.exchange = types.SimpleNamespace()   # an exchange without the device collect
    rt._pfo_coll = (1, 2, 3, 1)
    fw.FormhpHostRuntime._pfo_window_collected(rt, 1, 2, plan, 0.0)
    assert rt._pfo_coll is None


# ---------------------------------------------------------------------------------------------------------------------------- F-B
class _Liveness:
    def __init__(self, dead=()):
        self.dead = set(dead)
        self.asked = []

    def __call__(self, rank):
        self.asked.append(rank)
        return f"process {rank} gone" if rank in self.dead else None


@pytest.mark.parametrize("mutant", [False, True], ids=["all-seats", "mutant-counterparty-only"])
def test_f_b_a_dead_seat_other_than_the_counterparty_is_named_at_once(monkeypatch, card, mutant):
    """230v7x9: V100 rank 4 died, the host spun on a credit of rank 1 (alive) and raised a deadline naming rank 1 ten seconds later."""
    geo, exs = _world()
    host = exs[0]
    host.liveness = _Liveness(dead={4})
    if mutant:
        monkeypatch.setattr(FormhpExchangeV2, "_gone_in_window", lambda self, live, c: (c, live(c)) if live(c) is not None else None)
    h, ids, w = _req()
    t0 = time.monotonic()
    exc_t = FX.FormhpPeerDeadline if mutant else FX.FormhpPeerGone
    with pytest.raises((FX.FormhpPeerGone, FX.FormhpPeerDeadline)) as ei:
        host.place_request_chunk(1, h, ids, w, ROUND, LAYER, 2, N, deadline_s=1.0)   # credit wait on rank 1 (nobody reads chunk 0)
    dt = time.monotonic() - t0
    assert isinstance(ei.value, exc_t)
    if mutant:
        assert dt >= 0.9 and ei.value.counterparty == 1, "the old behaviour: a late deadline on the wrong rank"
    else:
        assert dt < 0.5, f"named after {dt:.2f} s"
        assert ei.value.counterparty == 4 and "rank 4 is gone" in str(ei.value)


def test_f_b_a_dead_seats_pending_devcollect_waits_are_released_at_once(card):
    geo, exs = _world()
    host = exs[0]
    host.liveness = _Liveness(dead={4})
    ch = host._dc_chain(geo.seat_of(4), torch.device("cpu"))
    win = torch.zeros(4, dtype=torch.int32)
    ln = D.Link(flag=D.Word(win[0:1]), want=7, peer=4, label="15:4:3")
    ln.arrival, ln.done = VEvent(), VEvent()
    card.add(ln, None)
    ch.links.append(ln)                 # a wait for the dead seat's partial, queued on its chain
    h, ids, w = _req()
    with pytest.raises(FX.FormhpPeerGone) as ei:
        host.place_request_chunk(1, h, ids, w, ROUND, LAYER, 2, N, deadline_s=2.0)
    assert ei.value.counterparty == 4
    assert ln.released and int(win[0]) == 7, "the dead seat's awaited word was written by the host: the card's stream runs on"
    assert ln.done.e.wait(2.0), "the released wait must run dry on the card"


def test_f_b_a_peer_asks_only_its_host(card):
    geo, exs = _world()
    live = _Liveness(dead={3})
    assert exs[1]._gone_in_window(live, 0) is None and live.asked == [0]     # a peer: not the other seats
    assert exs[0]._gone_in_window(live, 1) == (3, "process 3 gone")           # the host: the counterparty first, then the seats


# ---------------------------------------------------------------------------------------------------------------------------- A1 (review)
@pytest.mark.parametrize("mutant", [False, True], ids=["release-all", "mutant-no-release"])
@pytest.mark.parametrize("path", ["cpp", "python"])
def test_a1_a_silent_but_alive_seat_releases_every_chains_pending_waits_before_the_deadline(monkeypatch, card, mutant, path):
    """A seat that is silent but ALIVE on the detach board ends in FormhpPeerDeadline; the memop waits have no timeout, so before the raise every
    pending DEVCOLLECT wait of every chain must be released (what devorder._Scan does at "silent")."""
    geo, exs = _world()
    host = exs[0]
    host.liveness = _Liveness(dead=())
    if path == "python":
        monkeypatch.setattr(FX.FormhpExchangeV2, "_pf_on", lambda self: False)
    if mutant:
        monkeypatch.setattr(FormhpExchangeV2, "_dc_release_all", lambda self, why: 0)
    wins = {}
    for peer in (3, 4):
        ch = host._dc_chain(geo.seat_of(peer), torch.device("cpu"))
        win = torch.zeros(4, dtype=torch.int32)
        ln = D.Link(flag=D.Word(win[0:1]), want=9, peer=peer, label=f"15:4:{peer}")
        ln.arrival, ln.done = VEvent(), VEvent()
        card.add(ln, None)
        ch.links.append(ln)
        wins[peer] = (win, ln)
    h, ids, w = _req()
    with pytest.raises(FX.FormhpPeerDeadline):
        host.place_request_chunk(1, h, ids, w, ROUND, LAYER, 2, N, deadline_s=0.3)   # credit wait on a seat that never answers
    for peer, (win, ln) in wins.items():
        if mutant:
            assert not ln.released and int(win[0]) == 0
        else:
            assert ln.released and int(win[0]) == 9, f"chain of rank {peer} was not released"
            assert ln.done.e.wait(2.0)


# ---------------------------------------------------------------------------------------------------------------------------- A3 (review)
class FStream:
    def __init__(self, name):
        self.name = name


@pytest.fixture
def streams(monkeypatch, card):
    """torch.cuda.current_stream / stream replaced by a context stack; VEvent.wait writes the stream it ran on. An event with ``nowait`` returns
    at once (and stays "pending" for query()): the modelled card does not have to run the link for the stream test."""
    import contextlib

    stack = [FStream("compute")]
    waits = []

    @contextlib.contextmanager
    def on(st):
        stack.append(st)
        try:
            yield
        finally:
            stack.pop()

    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a, **k: stack[-1])
    monkeypatch.setattr(torch.cuda, "stream", on)
    orig = VEvent.wait

    def wait(self, stream=None):
        waits.append((stream or stack[-1]).name)
        if getattr(self, "nowait", False):
            return None
        return orig(self, stream)

    monkeypatch.setattr(VEvent, "wait", wait)
    return types.SimpleNamespace(waits=waits, on=on, top=lambda: stack[-1].name, put={p: FStream(f"put{p}") for p in PEERS})


def _pending_link(host, geo, peer, round_no, layer, chunk):
    """A queued, not yet run DEVCOLLECT link of (peer, chunk): query() False, wait() records the stream and returns."""
    ln = D.Link(flag=D.Word(torch.zeros(1, dtype=torch.int32)), want=1, peer=peer, label="t")
    ln.arrival, ln.done = VEvent(), VEvent()
    ln.arrival.nowait = True
    host._dc()["slot_links"][(geo.seat_of(peer), chunk % geo.buffer_depth)] = (round_no, layer, chunk, ln)
    return ln


def test_a3_the_blocking_path_edge_runs_on_the_put_stream_of_the_seat(streams):
    """``_put_one`` wraps place_request_chunk in torch.cuda.stream(put stream of the seat) and the credit edge sits INSIDE place_request_chunk:
    it waits on the stream that is current there. Pinned with the real place_request_chunk (credit spin short-circuited by a consumed word)."""
    geo, exs = _world(depth=2)
    host = exs[0]
    _pending_link(host, geo, SLOW, ROUND, LAYER, 0)
    # chunk 2 of the window follows chunk 0 on slot 0: its put (k >= depth, credit_known False) orders after the seat's link of chunk 0
    host._write_flag(0, geo.host_req_consumed_flag(0), host._use(ROUND, LAYER, 2) - 1)   # the shared consumed word is in: no spin
    h, ids, w = _req()
    with streams.on(streams.put[SLOW]):
        host.place_request_chunk(SLOW, h, ids, w, ROUND, LAYER, 2, N, deadline_s=1.0)
    assert streams.waits == ["put4"], streams.waits


def test_a_put_whose_wait_stands_on_the_card_leaves_the_thread_alone(streams, monkeypatch):
    """ds41-1227: two slots a partner, three sub-chunks (start 33: 335 to 480 ms of a pass in this spin, 0.1 with four slots). Chunk 2 follows chunk 0 on slot 0. With the seat's answer to chunk 0 queued on
    the card its put stream waits for exactly that, and the thread puts and goes on; without one it waits for the slot's word itself, as before."""
    geo, exs = _world(depth=2)
    host, spun = exs[0], []
    monkeypatch.setattr(host, "_spin_flag", lambda *a, **k: spun.append((k["counterparty"], k["kind"])))
    h, ids, w = _req()
    for peer in PEERS:
        _pending_link(host, geo, peer, ROUND, LAYER, 0)
        with streams.on(streams.put[peer]):
            host.place_request_chunk(peer, h, ids, w, ROUND, LAYER, 2, 3, deadline_s=1.0)
    assert not spun and streams.waits == [f"put{p}" for p in PEERS]
    host._dc()["slot_links"].clear()
    host.place_request_chunk(SLOW, h, ids, w, ROUND, LAYER, 2, 3, deadline_s=1.0)
    assert spun == [(SLOW, "credit")] and len(streams.waits) == len(PEERS)


def _flush_world(streams, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SEND_WINDOW", "0")    # the requests one by one, each under the stream context of its seat (in one call: test_formhp_send_window_1224)
    geo, exs = _world(depth=4)
    host = exs[0]
    rt = _rt(host)
    rt._put_stream_for = lambda hh, p: streams.put[p]
    for peer in PEERS:
        _pending_link(host, geo, peer, ROUND, LAYER, 4)      # n 5, depth 4: chunk 4 holds slot 0, chunk 0 of the next window follows it
    rt._pfo_coll = (ROUND, LAYER, N, N - 1)                  # collected = queued
    sp = _next_window(rt, LAYER + 1, N, 1)
    seen = []
    # the puts themselves are not under test: the transport leg is stubbed, the real _pfo_flush_body and its stream contexts run
    host.place_request_chunk = lambda peer, *a, **k: seen.append((peer, streams.top()))
    return host, rt, sp, seen


def test_a3_pfo_flush_body_orders_each_seat_on_its_own_put_stream(streams, monkeypatch):
    host, rt, sp, seen = _flush_world(streams, monkeypatch)
    assert fw.FormhpHostRuntime._pfo_flush_body(rt, sp, False) == 1
    assert sorted(streams.waits) == ["put1", "put2", "put3", "put4"], streams.waits     # one edge per seat, each on ITS put stream
    assert sorted(seen) == [(p, f"put{p}") for p in PEERS]


def test_a3_mutant_the_edge_outside_the_put_stream_context_is_caught(streams, monkeypatch):
    import inspect
    import textwrap

    src = textwrap.dedent(inspect.getsource(fw.FormhpHostRuntime._pfo_flush_body))
    lines = src.splitlines(True)
    i = next(n for n, ln in enumerate(lines) if "if hold_win is not None:" in ln)
    edge = lines[i:i + 2]                       # the comment-carrying `if` and the call
    del lines[i:i + 2]
    j = next(n for n, ln in enumerate(lines) if "with (torch.cuda.stream(streams[peer])" in ln)
    ind = lines[j][:len(lines[j]) - len(lines[j].lstrip())]
    lines[j:j] = [ind + edge[0].lstrip(), ind + "    " + edge[1].lstrip()]   # now BEFORE the with
    ns = dict(fw.__dict__)
    exec("".join(lines), ns)
    host, rt, sp, seen = _flush_world(streams, monkeypatch)
    assert ns["_pfo_flush_body"](rt, sp, False) == 1
    assert sorted(streams.waits) == ["compute"] * 4, f"the mutant must wait on the compute stream: {streams.waits}"
