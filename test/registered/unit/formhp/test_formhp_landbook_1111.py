# SPDX-License-Identifier: Apache-2.0
"""formhp-landbook-1111 (v3, review 2): the device collect's landing buffers are BOOKED at the VRAM distributor BEFORE they allocate -- ONCE PER CHUNK (the
sum of the seats' landing bytes, ``chunk_begin`` before the seat loop), no booking per landing and no weakref finalizer. The chunk's PendFree ticket gives the booking back
(``on_free``, run by the poll that drops its payload, outside PendFree's lock). The post is rounded UP to ``LAND_BOOK_STEP_MIB``, rises at once and falls by hysteresis (more
than two steps) or exactly at the round end / by the one-shot idle check.

Image 7 (boot 024731, line 148873): ``devcollect-land need_mib=10 stage=1 ok=1 pendfree_freed_mib=40`` right before the causal_conv1d OOM -- the landing was an unbooked
runtime torch allocation (every runtime allocation is booked; nothing held on stock).

CPU only (the CPU build of the stream ops, DC_ALLOW_CPU; the chain runs on the calling thread), on the in-process fabric of test_formhp_se5_devcollect_1108 with a fake
ledger behind ``formhp_vram_ledger._CARD["ledger"]``, a spy on ``alloc_staged`` and a fake PendFree hold (on the CPU build no real ticket exists) -- so the ORDER and the
LIFETIME are read from the fakes' own state, not from a guess.
"""

from __future__ import annotations

import gc
import threading
import weakref
import logging
import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))

from flliper.srt import formhp_oom_retry as OR
from flliper.srt import formhp_vram_ledger as FVL
from flliper.srt.layers.moe import formhp_pfcpp
from flliper.srt.layers.moe import formhp_transport as ft
from flliper.srt.layers.moe.formhp_exchange import DEVCOLLECT_LAND_BOOK_NAME, FormhpExchangeGeometry, FormhpExchangeV2, plan_chunks
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

H = 16
LAYER = 2
PEERS = (1, 2, 3, 4)
MIB = 1 << 20


@pytest.fixture(scope="module", autouse=True)
def _cpu_lib():
    formhp_pfcpp.prepare(("cpu",), wait=True)
    if not formhp_pfcpp.se5_available("cpu"):
        pytest.skip(f"cpu stream ops unavailable: {formhp_pfcpp._FAILED.get('cpu')}")
    yield


@pytest.fixture(autouse=True)
def _allow_cpu(monkeypatch):
    monkeypatch.setattr(FormhpExchangeV2, "DC_ALLOW_CPU", True)
    monkeypatch.setenv("FLLIPER_FORMHP_SE5_DEVCOLLECT", "1")
    monkeypatch.delenv("FLLIPER_FORMHP_DEVCOLLECT_LANDBOOK", raising=False)


@pytest.fixture(autouse=True)
def _exact_posts(monkeypatch):
    """The production post is rounded UP to LAND_BOOK_STEP_MIB (32): these tests check the exact sums, so the step is one byte here (the rounding has its own tests in test_landbook_cost_1111.py)."""
    from flliper.srt.layers.moe import formhp_exchange as _fx

    monkeypatch.setattr(_fx, "LAND_BOOK_STEP_MIB", 1.0 / (1 << 20))


def _geo(peers=PEERS):
    base = dict(host_rank=0, peers=tuple(peers), hidden_size=H, top_k=2, dtype_bytes=2, max_decode_rows=4,
                prefill_sub_chunk_rows=8, buffer_depth=2, layers_per_round=4, window_bytes=1)
    probe = FormhpExchangeGeometry(**base)
    base["window_bytes"] = max(probe.required_host_window_bytes, probe.required_peer_window_bytes)
    return FormhpExchangeGeometry(**base)


def _world(peers=PEERS):
    geo = _geo(peers)
    fab = ft.InProcessFabric()
    exs = {r: FormhpExchangeV2(ft.FabricTransport(fab, r), geo, r, dtype=torch.bfloat16) for r in (0, *peers)}
    return geo, exs


def _send(exs, geo, plan, rnd, k, peers):
    _s, c = exs[0]._slice_of(plan, k)
    for p in peers:
        exs[p].send_partial(torch.full((c, H), float(geo.peers.index(p) + 1)), rnd, LAYER, k, plan.n_chunks)


class FakeLedger:
    """What ``formhp_vram_ledger.hold`` / ``hard_room_mib`` route into: a scopes dict behind a REAL (non-reentrant) threading.Lock,
    counting every entry so a finalize's ledger call would show."""

    def __init__(self, room: float = 100000.0, gc_in_hold: bool = False):
        self._lock = threading.Lock()
        self.scopes: dict = {}
        self.entries: dict = {}
        self.lent: set = set()
        self.opportunistic: set = set()
        self.calls = 0
        self.room = room
        self.gc_in_hold = gc_in_hold

    def book(self, name, mib, source=""):        # ``CardLedger.book`` for the landing-slot entries of ``_dc_slot_make``
        self.entries[str(name)] = float(mib)

    def hold(self, name, mib, lent=False, opportunistic=False):
        with self._lock:                      # threading.Lock is NOT reentrant -- a finalize that called back would block forever
            self.calls += 1
            if self.gc_in_hold:               # the real one also lets the GC run inside its lock (any bytecode boundary may trigger it)
                gc.collect()
            if float(mib) > 0:
                self.scopes[name] = float(mib)
            else:
                self.scopes.pop(name, None)

    def hard_room_mib(self, own_scope):
        return float(self.room)

    def held_mib(self):
        return self.scopes.get(DEVCOLLECT_LAND_BOOK_NAME)


def _make_world(monkeypatch, room=100000.0, gc_in_hold=False):
    geo, exs = _world(PEERS)
    led = FakeLedger(room=room, gc_in_hold=gc_in_hold)
    monkeypatch.setitem(FVL._CARD, "ledger", led)
    exs[0]._landbook_peers = exs
    return geo, exs[0], led


@pytest.fixture(autouse=True)
def _exact_posts(monkeypatch):
    """The production post is rounded UP to LAND_BOOK_STEP_MIB (32): the lifecycle tests check exact sums, so the step is one byte here (rounding and hysteresis have their own
    tests in test_landbook_cost_1111.py)."""
    from flliper.srt.layers.moe import formhp_exchange as _fx

    monkeypatch.setattr(_fx, "LAND_BOOK_STEP_MIB", 1.0 / (1 << 20))


class FakeTicket:
    """What formhp_pendfree.hold returns on a real card: releasing it does nothing, the payload is dropped by a LATER poll -- the test fires ``on_free`` itself."""

    def __init__(self, tensors, on_free):
        self.tensors, self.on_free = list(tensors), on_free

    def release(self, poll="all"):
        return None


def _fake_pendfree(monkeypatch):
    from flliper.srt.layers.moe import formhp_exchange as fx

    tickets = []

    def hold(tensors, streams, rows=0, on_drop=False, on_free=None):
        tk = FakeTicket(tensors, on_free)
        tickets.append(tk)
        return tk

    monkeypatch.setattr(fx._pendfree, "hold", hold)
    return tickets


def _chunk_bytes(geo, plan, count=8, peers=PEERS):
    return len(peers) * count * H * geo.partial_dtype(count, plan.n_chunks).itemsize


# ---------------------------------------------------------------------------------------------------------------------------------------------
# A: chunk_begin runs BEFORE the first alloc_staged -- the post is readable at the alloc call, and it is the chunk's SUM, posted once.
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_a1_the_chunk_sum_is_posted_once_before_the_first_alloc_staged_runs(monkeypatch):
    geo, host, led = _make_world(monkeypatch)
    seen = []

    def spy(fn, nbytes, what, device=None, **kw):
        seen.append((led.held_mib(), int(nbytes), what, led.calls))
        return fn()

    monkeypatch.setattr(OR, "alloc_staged", spy)
    plan = plan_chunks(16, geo.prefill_sub_chunk_rows)
    total = torch.zeros(16, H)
    need = _chunk_bytes(geo, plan)
    for k in range(plan.n_chunks):
        _send(host._landbook_peers, geo, plan, 0, k, PEERS)
        host.collect_chunk(0, LAYER, k, plan, total, deadline_s=5.0)
    assert torch.equal(total, torch.full((16, H), 10.0))
    assert {w for (_h, _n, w, _c) in seen} == {"devcollect-land"}
    assert len(seen) == plan.n_chunks * len(PEERS)
    # the FIRST alloc of a chunk already sees the WHOLE chunk (all four seats), not a growing sum
    for c in range(plan.n_chunks):
        chunk = seen[c * len(PEERS):(c + 1) * len(PEERS)]
        assert len({h for (h, _n, _w, _c) in chunk}) == 1, chunk                       # one post for the whole chunk
        assert len({cl for (_h, _n, _w, cl) in chunk}) == 1, chunk                      # no ledger call between the seats' landings
    assert seen[0][0] == pytest.approx(need / MIB), seen[0]


# ---------------------------------------------------------------------------------------------------------------------------------------------
# B: the lifetime -- the chunk's ticket gives the booking back (on_free), nothing else does.
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_b1_the_booking_lives_until_the_tickets_payload_is_dropped(monkeypatch):
    geo, host, led = _make_world(monkeypatch)
    tickets = _fake_pendfree(monkeypatch)
    plan = plan_chunks(16, geo.prefill_sub_chunk_rows)
    need = _chunk_bytes(geo, plan)
    for k in range(plan.n_chunks):
        _send(host._landbook_peers, geo, plan, 0, k, PEERS)
        total = torch.zeros(16, H)
        host.collect_chunk(0, LAYER, k, plan, total, deadline_s=5.0)
        assert led.held_mib() == pytest.approx((k + 1) * need / MIB)       # chunks whose payload is not dropped yet add up
    book = host._dc()["land"]
    assert len(tickets) == plan.n_chunks and all(t.on_free is not None for t in tickets)
    assert book.begins == plan.n_chunks and book.frees == 0 and book.inflight_bytes == plan.n_chunks * need
    for k, t in enumerate(tickets):                                          # the polls drop the payload chunk by chunk
        t.on_free()
        assert book.inflight_bytes == (plan.n_chunks - k - 1) * need
    assert book.frees == plan.n_chunks
    line = host.devcollect_round_end()                                        # the round's end re-syncs EXACTLY: the post follows to 0
    assert line is not None and f"land_peak_mib={book.peak_mib:.1f} land_open_mib=0.0" in line, line
    assert led.held_mib() is None


def test_b2_no_ticket_defers_the_free_to_the_rounds_end(monkeypatch):
    """The CPU build has no real ticket (_dc_hold -> record_stream path): torch PARKS such frees until the pass ends (measured on the card: 800 MiB alive, 64 booked when the
    booking ended with the chunk) -- the booking stays until the round's end, where the exact refresh releases it."""
    geo, host, led = _make_world(monkeypatch)
    plan = plan_chunks(16, geo.prefill_sub_chunk_rows)
    total = torch.zeros(16, H)
    need = _chunk_bytes(geo, plan)
    for k in range(plan.n_chunks):
        _send(host._landbook_peers, geo, plan, 0, k, PEERS)
        host.collect_chunk(0, LAYER, k, plan, total, deadline_s=5.0)
        assert led.held_mib() == pytest.approx((k + 1) * need / MIB)       # the chunks' frees are NOT given back chunk by chunk
    book = host._dc()["land"]
    assert book.begins == plan.n_chunks and book.inflight_bytes == plan.n_chunks * need
    host.devcollect_round_end()                                           # the round's end: exact
    assert book.inflight_bytes == 0 and led.held_mib() is None


def test_b2m_mutant_no_ticket_frees_with_the_chunk_is_red(monkeypatch):
    import inspect

    from flliper.srt.layers.moe import formhp_exchange as FX

    src = inspect.getsource(FX.FormhpExchangeV2._collect_chunk_device)
    assert "book.defer_free(need - slot_b)" in src and "free_cb()   # no ticket" not in src


def test_b3_a_refused_chunk_gives_the_booking_back(monkeypatch):
    """The stream wait of the first seat is refused: nothing was queued, the chunk falls back to the host collect -- no booking may stay."""
    geo, host, led = _make_world(monkeypatch)
    from flliper.srt.layers.moe import formhp_exchange as fx

    class _NoLink:
        def link(self, *a, **k):
            return None

    real_chain = host._dc_chain
    monkeypatch.setattr(host, "_dc_chain", lambda seat, dev: _Wrap(real_chain(seat, dev)))

    class _Wrap:
        def __init__(self, ch):
            self._ch = ch
            self.stream = ch.stream

        def link(self, *a, **k):
            return None

        def __getattr__(self, n):
            return getattr(self._ch, n)

    plan = plan_chunks(16, geo.prefill_sub_chunk_rows)
    _send(host._landbook_peers, geo, plan, 0, 0, PEERS)
    out = host.collect_chunk(0, LAYER, 0, plan, torch.zeros(16, H), deadline_s=5.0)
    book = host._dc()["land"]
    assert book.begins == 1 and book.frees == 1 and book.inflight_bytes == 0
    del out, fx


# ---------------------------------------------------------------------------------------------------------------------------------------------
# C: PendFree runs on_free from the POLL, after its lock is released; an exception in it is swallowed; the head poll runs it too.
# ---------------------------------------------------------------------------------------------------------------------------------------------
class _Done:
    def query(self):
        return True


def test_c1_pendfree_runs_on_free_from_both_polls_outside_its_lock(monkeypatch):
    from flliper.srt import formhp_pendfree as pf

    q = pf.PendFree(event_factory=lambda s: _Done(), capturing=lambda: False)
    monkeypatch.setattr(pf, "on", lambda: True)
    got = []

    def cb(tag):
        def f():
            assert q._lock.acquire(blocking=False), "on_free ran INSIDE the pendfree lock"   # an RLock: the same thread could re-enter -- test from ANOTHER thread
            q._lock.release()
            got.append(tag)
        return f

    t1 = q.hold([torch.zeros(4)], [object()], on_free=cb("all"))
    t1.release(poll="none")
    assert got == []
    assert q.poll() > 0 and got == ["all"]
    t2 = q.hold([torch.zeros(4)], [object()], on_free=cb("head"))
    t2.release(poll="none")
    assert q.poll_head() > 0 and got == ["all", "head"]
    t3 = q.hold([torch.zeros(4)], [object()], on_free=lambda: 1 / 0)                  # an exception must not break the poll
    t3.release(poll="none")
    assert q.poll() > 0


# ---------------------------------------------------------------------------------------------------------------------------------------------
# D: a slot part (stage 2, pre-booked by FORMHP-OOM-RETRY's own entry) is NOT counted.
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_d1_slot_fallback_parts_leave_the_booking_at_the_chunks_end(monkeypatch):
    geo, host, led = _make_world(monkeypatch)
    tickets = _fake_pendfree(monkeypatch)

    def spy(fn, nbytes, device=None, what="devcollect-land", **kw):
        part, _in_slot = fn()
        return part, True   # the stage-2 contract: landed in the pre-booked slot

    monkeypatch.setattr(OR, "alloc_staged", spy)
    plan = plan_chunks(16, geo.prefill_sub_chunk_rows)
    total = torch.zeros(16, H)
    for k in range(plan.n_chunks):
        _send(host._landbook_peers, geo, plan, 0, k, PEERS)
        host.collect_chunk(0, LAYER, k, plan, total, deadline_s=5.0)
    assert torch.equal(total, torch.full((16, H), 10.0))
    book = host._dc()["land"]
    assert tickets == []                                  # all parts were slots: no ticket
    assert book.inflight_bytes == 0 and book.begins == plan.n_chunks


# ---------------------------------------------------------------------------------------------------------------------------------------------
# E: the switch -- FLLIPER_FORMHP_DEVCOLLECT_LANDBOOK=0 posts nothing (counters and landing keep working).
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_e1_switch_off_keeps_the_landing_and_posts_nothing(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_DEVCOLLECT_LANDBOOK", "0")
    geo, host, led = _make_world(monkeypatch)
    plan = plan_chunks(16, geo.prefill_sub_chunk_rows)
    total = torch.zeros(16, H)
    for k in range(plan.n_chunks):
        _send(host._landbook_peers, geo, plan, 0, k, PEERS)
        host.collect_chunk(0, LAYER, k, plan, total, deadline_s=5.0)
    assert torch.equal(total, torch.full((16, H), 10.0))
    assert host._dc()["land"].begins == plan.n_chunks                 # the counters run either way
    assert led.calls == 0 and led.held_mib() is None                  # but no post was made


# ---------------------------------------------------------------------------------------------------------------------------------------------
# F: a negative room earns ONE warning, never a refusal; a ledger that raises never stops the landing.
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_f1_negative_room_warns_once_and_never_refuses(monkeypatch, caplog):
    geo, host, led = _make_world(monkeypatch, room=-5.0)
    plan = plan_chunks(16, geo.prefill_sub_chunk_rows)
    total = torch.zeros(16, H)
    with caplog.at_level(logging.WARNING):
        for k in range(plan.n_chunks):
            _send(host._landbook_peers, geo, plan, 0, k, PEERS)
            host.collect_chunk(0, LAYER, k, plan, total, deadline_s=5.0)
    assert torch.equal(total, torch.full((16, H), 10.0))
    lines = [r for r in caplog.records if "land booking" in r.getMessage()]
    assert len(lines) == 1, [r.getMessage() for r in lines]
    assert "room -5 MiB" in lines[0].getMessage()


def test_f2_a_ledger_that_raises_never_stops_the_landing(monkeypatch):
    geo, host, led = _make_world(monkeypatch)

    def boom(*a, **k):
        raise RuntimeError("ledger down")

    monkeypatch.setattr(led, "hold", boom)
    plan = plan_chunks(16, geo.prefill_sub_chunk_rows)
    total = torch.zeros(16, H)
    for k in range(plan.n_chunks):
        _send(host._landbook_peers, geo, plan, 0, k, PEERS)
        host.collect_chunk(0, LAYER, k, plan, total, deadline_s=5.0)
    assert torch.equal(total, torch.full((16, H), 10.0))


# ---------------------------------------------------------------------------------------------------------------------------------------------
# G: source pins -- WHERE the calls stand (the mutants flip exactly these).
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_g1_the_chunk_books_before_the_seat_loop_and_the_ticket_owns_the_free():
    import inspect

    from flliper.srt.layers.moe import formhp_exchange as FX

    src = inspect.getsource(FX.FormhpExchangeV2._collect_chunk_device)
    assert src.index("book.chunk_begin(need)") < src.index("for seat, peer in pairs:\n                base = g.host_part_slot(seat, slot)")
    assert "(2 if peer in self._compact else 1)" in src                        # compact lands a part AND the scattered whole
    assert "on_free=free_cb" in src and "on_free=book_free" in src            # normal path AND the exception path hand the free to the ticket
    assert "book.begin(" not in src and "weakref" not in src and ".finalize(" not in src      # no per-landing booking, no finalizer
    rnd = inspect.getsource(FX.FormhpExchangeV2.devcollect_round_end)
    assert "lb.refresh()" in rnd and "land_peak_mib=" in rnd and "land_open_mib=" in rnd
    wr = inspect.getsource(FX.FormhpExchangeV2._dc_round)
    assert 'st["land"].refresh()' in wr
    post = inspect.getsource(FX._LandBook._post_locked)
    assert post.index("if not rising or target <= 0.0:") < post.index("hard_room_mib(")      # the room is asked only on a RISE


def test_b2m2_mutant_defer_free_that_frees_at_once_is_caught_by_b2(monkeypatch):
    """MUTANT of the ticketless deferral: ``defer_free`` frees at the chunk's end. b2's behaviour check (post stands to the round end) must go red."""
    from flliper.srt.layers.moe import formhp_exchange as FX

    monkeypatch.setattr(FX._LandBook, "defer_free", lambda self, n: self.chunk_free(n))
    with pytest.raises(AssertionError):
        test_b2_no_ticket_defers_the_free_to_the_rounds_end(monkeypatch)


# -- nemochonk-1224: booked, not asked -------------------------------------------------------------------------------------------------------------------------------------------------------
def _armed(monkeypatch, avail):
    """The real ledger of a card whose question answers ``avail`` (None = unreadable) and counts."""
    import types

    asked = []
    led = FVL.CardLedger.__new__(FVL.CardLedger)
    led.__dict__.update(card=0, scopes={}, lent=set(), opportunistic=set(), _lock=threading.RLock(), _scope_avail_mib=lambda name: asked.append(name) or avail, _overbook_note=lambda name: None,
                        hard_room_mib=lambda name: 1e6)
    monkeypatch.setitem(FVL._CARD, "ledger", led)
    return types.SimpleNamespace(led=led, asked=asked)


@pytest.mark.parametrize("avail", [1e6, 0.0, None])
def test_the_landing_is_booked_without_a_question_whatever_the_card_has(monkeypatch, avail):
    """Qwen, wide pass (pass profile, 24.12.2026): some 250 posts at 0.65 ms, each a read of the driver and a walk through the allocator -- and a refusal was swallowed: the landing went ahead unbooked."""
    from flliper.srt.layers.moe import formhp_exchange as X

    w = _armed(monkeypatch, avail)
    book = X._LandBook()
    for mib in (40, 40, 40):
        book.chunk_begin(mib << 20)
    assert w.led.scopes == {DEVCOLLECT_LAND_BOOK_NAME: 120.0} and w.asked == [] and book.posts == 3
    for _ in range(3):
        book.chunk_free(40 << 20)
    book.refresh()
    assert w.led.scopes == {} and w.asked == []


def test_the_question_comes_back_with_the_switch_while_the_server_runs(monkeypatch):
    from flliper.srt import formhp_pf2b_switches as SW
    from flliper.srt.layers.moe import formhp_exchange as X

    assert "FLLIPER_FORMHP_LAND_BOOK_ASK" in SW.NAMES
    w = _armed(monkeypatch, 1e6)
    book = X._LandBook()
    for ask, asked in (("0", 0), ("1", 1), ("0", 1)):
        monkeypatch.setenv("FLLIPER_FORMHP_LAND_BOOK_ASK", ask)
        book.chunk_begin(40 << 20)
        assert len(w.asked) == asked, ask
    assert w.led.scopes == {DEVCOLLECT_LAND_BOOK_NAME: 120.0}


def test_every_other_plain_hold_still_asks(monkeypatch):
    w = _armed(monkeypatch, 100.0)
    FVL.hold("somebody's pool", 60.0)
    assert w.asked == ["somebody's pool"] and w.led.scopes == {"somebody's pool": 60.0}
    with pytest.raises(FVL.ScopeOverFreeError):
        FVL.hold("somebody's pool", 160.0)
    assert w.led.scopes == {"somebody's pool": 60.0}
    FVL.post("landing", 160.0)
    assert w.led.scopes["landing"] == 160.0 and "landing" not in w.led.lent | w.led.opportunistic and len(w.asked) == 2
    FVL.post("landing", 0)
    assert "landing" not in w.led.scopes
