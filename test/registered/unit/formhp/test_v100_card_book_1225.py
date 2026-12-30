# SPDX-License-Identifier: Apache-2.0
"""Who reads or writes a block of the card after it was given back? The streamed experts are computed in the ring they landed in (FLLIPER_FORMHP_COLD_VIEWS) and a payload on its way into the host window is
free as soon as its copy ran (FLLIPER_FORMHP_STAGED_KEEP): both know their blocks by address only -- the kernel from a table of pointers, the copy engine from the call --, so nothing in Python holds them.

A simulated card with one queue a stream and a book of its memory. A block belongs to the next tenant as soon as its last tensor is gone, in the order of the queue it was taken on, as torch's allocator hands
it out; from then on it holds other bytes, and whoever still uses the old address is entered. Every test runs in the two worst orders the events allow: all copies as early and the computing as late as may be,
and the other way round. The classes are the server's."""
from __future__ import annotations

import collections
import contextlib
import ctypes
import os
import types
import weakref

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from test_v100_cold_views_1225 import EXPERTS, LAYERS, LIVE, _tier, cold  # noqa: E402,F401
from flliper.srt.expfmt.formats import exl3 as FX  # noqa: E402
from flliper.srt.expfmt.kernel_impl import exl3_arena as XA  # noqa: E402
from flliper.srt.layers.moe import formhp_cold_stream as CS  # noqa: E402
from flliper.srt.layers.moe import formhp_routed_ring as RR  # noqa: E402
from flliper.srt.layers.moe import formhp_transport as ft  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

NP = {torch.int16: np.int16, torch.float16: np.float16, torch.uint8: np.uint8}


class Card:
    """A queue a stream. The queues of ``first`` run as soon as what they wait for is over, the others only when one of those waits for them, and only as far as that."""

    def __init__(self, first):
        self.first, self.queues, self.over, self.here, self.deaf = first, {}, set(), None, False

    def stream(self, name):
        s = types.SimpleNamespace(name=name, cuda_stream=len(self.queues) + 1, device=torch.device("cpu"))
        self.queues[name] = collections.deque()
        s.wait_event = lambda ev: self.push(name, ("wait", ev))
        s.wait_stream = lambda other: None if self.deaf else s.wait_event(self.event(other))
        s.synchronize = lambda: self.run(name)
        return s

    def event(self, stream=None):
        ev = types.SimpleNamespace(at=None)

        def record(st=None):
            ev.at = (st or self.here).name
            self.push(ev.at, ("mark", ev))

        ev.record, ev.query, ev.synchronize = record, lambda: id(ev) in self.over, lambda: ev.at and self.run(ev.at, until=ev)
        if stream is not None:
            record(stream)
        return ev

    def push(self, name, op):
        self.queues[name].append(op)
        for n in list(self.queues):
            if n in self.first:
                self.run(n)

    def run(self, name, until=None):
        q = self.queues[name]
        while q and (until is None or id(until) not in self.over):
            kind, x = q[0]
            if kind == "wait" and x.at is not None and id(x) not in self.over:
                assert x.at != name, "a queue waits for itself"
                self.run(x.at, until=x)
                assert id(x) in self.over, "two queues wait for each other"
            q.popleft()
            if kind == "mark":
                self.over.add(id(x))
                self.keep = getattr(self, "keep", []) + [x]            # (an id is an event's as long as the event lives)
            elif kind == "do":
                x()

    def finish(self):
        while any(self.queues.values()):
            for n in list(self.queues):
                self.run(n)


class Book:
    """The card's memory, by address."""

    def __init__(self, card):
        self.card, self.blocks, self.wrong, self.uses = card, [], [], 0

    def empty(self, shape, dtype=torch.uint8, queue=None):
        n = int(np.prod(shape)) * torch.empty(0, dtype=dtype).element_size()
        buf = np.full(max(1, n), 0xEE, dtype=np.uint8)
        t = torch.from_numpy(buf)[:n].view(dtype).reshape(tuple(shape))
        b = types.SimpleNamespace(at=buf.ctypes.data, n=n, buf=buf, gone=False)
        self.blocks.append(b)
        queue = queue or self.card.here.name
        weakref.finalize(t.untyped_storage(), lambda: self.card.push(queue, ("do", lambda: self._next(b))))
        return t

    @staticmethod
    def _next(b):
        b.gone = True
        b.buf[:] = 0x5A

    def use(self, at, n, who):
        b = next((b for b in self.blocks if b.at <= at < b.at + max(1, b.n)), None)
        assert b is not None and at + n <= b.at + b.n, f"{who}: an address of nobody"
        self.uses += 1
        if b.gone:
            self.wrong.append(who)


# ------------------------------------------------------------------------------------------------------------ the ring
class _Torch:
    """``torch`` as the cold stream sees it, its buffers from the book."""

    def __init__(self, book):
        self._book = book

    def __getattr__(self, name):
        return getattr(torch, name)

    def empty(self, shape, dtype=torch.uint8, device=None):
        return self._book.empty(tuple(shape), dtype)


@pytest.fixture(params=["copies early", "computing early"])
def card(request, cold, monkeypatch):  # noqa: F811
    c = Card(("copy", "side") if request.param == "copies early" else ("compute",))
    book = Book(c)
    compute = c.here = c.stream("compute")
    names = iter(("copy", "side"))

    @contextlib.contextmanager
    def on(stream):
        was, c.here = c.here, stream or c.here
        try:
            yield
        finally:
            c.here = was

    def copy_rows(dst, src, non_blocking=False):
        jobs = [(d.data_ptr(), int(d.numel()), s.contiguous().view(torch.uint8)) for d, s in zip(dst, src)]
        name = c.here.name

        def run():
            for at, n, s in jobs:
                book.use(at, n, f"{name}: a copy writes")
                ctypes.memmove(at, s.data_ptr(), n)

        c.push(name, ("do", run))

    parts = []

    def tier(mb, h, local, w):
        """The kernel: addresses, shapes and strides, nothing of Python's."""
        assert c.here is compute
        f = {n: (t.data_ptr(), tuple(t.shape), tuple(t.stride()), t.dtype) for n, t in ((n, getattr(mb, n)) for n in XA.FIELDS)}
        at, h, local, w = h.storage_offset() // int(h.shape[1]), h.clone(), local.clone(), w.clone()

        def run():
            got = {}
            for n, (p, shape, stride, dt) in f.items():
                size = NP[dt]().itemsize
                for slot in torch.unique(local[local >= 0]).tolist():
                    book.use(p + slot * stride[0] * size, int(np.prod(shape[1:])) * size, f"compute reads {n}")
                flat = np.ctypeslib.as_array((ctypes.c_uint8 * (((shape[0] - 1) * stride[0] + int(np.prod(shape[1:]))) * size)).from_address(p)).view(NP[dt])
                got[n] = torch.from_numpy(np.lib.stride_tricks.as_strided(flat, shape, [s * size for s in stride]).copy())
            parts.append((at, _tier(XA.Exl3ArenaBlock(codebook=XA.codebook_name(FX.boot_codebook()), **got), h, local, w)))

        c.push("compute", ("do", run))
        return torch.zeros(int(h.shape[0]), int(h.shape[1]))

    def simulated(m):
        m.setattr(CS, "torch", _Torch(book))
        m.setattr(RR, "torch", _Torch(book))                          # (the buffers of a routed pass)
        m.setattr(CS, "_slot_buf", lambda name, n, shape, device: book.empty((n, *shape)))
        m.setattr(torch.cuda, "current_stream", lambda device=None: c.here)
        m.setattr(torch.cuda, "stream", on)
        m.setattr(torch.cuda, "Stream", lambda device=None: c.stream(next(names)))
        m.setattr(torch.cuda, "Event", lambda *a, **k: c.event())
        m.setattr(torch, "_foreach_copy_", copy_rows)
        m.setattr(CS, "_foreach_on", lambda: True)
        m.setattr(CS, "_ring_room_bytes", lambda *a: None)
        m.setattr(CS, "_plan_handoff_take", lambda *a: None)          # (the tables of a layer planned ahead: on the host here)
        m.setattr(CS.GpuStreamColdWave, "_to_device", lambda self, t: t.clone())

    def run(calls, make=cold.make, between=None):
        cs, ends = make(tier), []
        with monkeypatch.context() as m:
            simulated(m)
            cs.cuda, cs._copy_stream = True, torch.cuda.Stream()
            for i, (a, k) in enumerate(calls):
                cs(*a, **k)
                c.push("compute", ("do", lambda: ends.append(len(parts))))
                if between is not None:
                    between(cs, i)
            cs.end_round()
            c.finish()
        got = []
        for a, b in zip([0] + ends[:-1], ends):
            out = torch.zeros_like(calls[len(got)][0][1])
            for s, p in parts[a:b]:
                out[s:s + p.shape[0]] += p
            got.append(out)
        return cs, got

    return types.SimpleNamespace(run=run, book=book, card=c)


def _same(got, calls, cs):
    for i, ((a, k), g) in enumerate(zip(calls, got)):
        assert torch.equal(g, cs(*a, **k)), f"call {i}"


def test_a_pass_through_the_ring(cold, card):  # noqa: F811
    """Four layers through three groups of two, then four more in a new ring: every group is written several times, and the first ring is given back while its last layer may still be computed."""
    calls = [((l, *cold.window(l)), {}) for l in range(LAYERS)] * 2
    cs, got = card.run(calls)
    _same(got, calls, cold.make())
    assert card.book.wrong == [] and card.book.uses > 200
    assert cs.stats["prefetch_hits"] >= 12 and cs.stats["grouped_calls"] == 4 and cs.stats["waves"] == 2 * (2 + 5 + 3 + 5)
    assert sum(b.gone for b in card.book.blocks) == len(card.book.blocks) == 4            # two rings of two tensors, both given back


def test_the_second_call_of_a_layer(cold, card):  # noqa: F811
    """Its own two buffers, given back when the call returns: nothing it queued has run by then."""
    more = [2, 3, 5, 6, 8, 9]
    calls = [((1, *cold.window(1)), {}), ((1, *cold.window(1, rows=more)), {"rows": more}), ((2, *cold.window(2)), {}), ((2, *cold.window(2)), {"rows": [4]})]
    cs, got = card.run(calls)
    _same(got, calls, cold.make())
    assert card.book.wrong == [] and cs.stats["side_calls"] == 2 and cs.stats["side_waves"] == 4


def test_a_routed_pass(cold, card, monkeypatch):  # noqa: F811
    monkeypatch.setattr(CS._pfl, "wave_slots", lambda wave: 2)

    def routed(*a, **k):
        cs = cold.make(*a, **k)
        cs.stream_all_min = 1 << 30
        return cs

    calls = [((l, *cold.window(l)), {}) for l in range(LAYERS)]
    cs, got = card.run(calls, make=routed)
    _same(got, calls, routed())
    assert card.book.wrong == [] and cs.stats["grouped_calls"] == 0 and cs._ring is None


@pytest.mark.parametrize("deaf", [False, True])
def test_a_ring_that_goes_while_copies_are_on_their_way(cold, card, deaf):  # noqa: F811
    """The round ends behind layer 1, the experts of layer 2 are on the link. The computing queue waits for the copies before the ring goes (``end_round``); were it deaf, the next tenant would be in the ring
    when they land, and the book says so."""
    def end(cs, i):
        if i == 1:
            assert cs._ahead
            card.card.deaf = deaf
            cs.end_round()
            card.card.deaf = False

    calls = [((l, *cold.window(l)), {}) for l in (0, 1, 2)]
    cs, got = card.run(calls, between=end)
    if deaf and "compute" in card.card.first:
        assert card.book.wrong and set(card.book.wrong) == {"copy: a copy writes"}
    else:
        assert card.book.wrong == []
    _same(got, calls, cold.make())


# ------------------------------------------------------------------------------------------------------------ the payload
class Payload:
    """A packed payload on the card: a tensor of the book that says where it is."""

    def __init__(self, t):
        self.t, self.device, self.marked = t, types.SimpleNamespace(type="cuda"), 0

    def numel(self):
        return self.t.numel()

    def element_size(self):
        return 1

    def data_ptr(self):
        return self.t.data_ptr()

    def reshape(self, *_):
        return self

    def view(self, *_):
        return self

    def record_stream(self, stream):
        self.marked += 1


def _windows(monkeypatch, first, windows=6, seats=2, chunks=2, n=96):
    """``windows`` layers of a pass: every chunk's payload is packed on the put stream of its seat, copied by the transport, and the layer's partials are waited for before the next one is put."""
    c = Card(first)
    book = Book(c)
    host = torch.zeros(windows * seats * chunks * n, dtype=torch.uint8)
    win = types.SimpleNamespace(tensor=host, pinned=True, layout=types.SimpleNamespace(span=lambda dst, off, k: (off, off + k)))
    t = ft.HostStagedExchangeTransport(win, rank=0, device=None)
    puts = [c.stream(f"put {s}") for s in range(seats)]
    t.stream = c.stream("transport")
    want = torch.zeros_like(host)

    def copy(dst, src, k, handle):
        def run():
            book.use(src, k, "the copy into the host window reads")
            ctypes.memmove(dst, src, k)

        c.push("transport", ("do", run))
        return True

    monkeypatch.setattr(ft, "_memcpy_async", copy)
    monkeypatch.setattr(torch.cuda, "Event", lambda *a, **k: c.event())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: c.here)
    off, peak = 0, 0
    for w in range(windows):
        for s in range(seats):                              # two seats on lines of their own, one transport
            c.here = puts[s]
            for k in range(chunks):
                p = Payload(book.empty((n,)))
                value = 1 + (off // n) % 80
                at, buf = p.data_ptr(), book.blocks[-1]
                c.push(c.here.name, ("do", lambda buf=buf, at=at, value=value: (book.use(at, n, "the pack writes"), buf.buf.fill(value))))
                want[off:off + n] = value
                t.stage(p)
                t.put(1, p.data_ptr(), n, off)
                t.stage(None)
                assert p.marked == 0
                del p
                off += n
        peak = max(peak, sum(not b.gone for b in book.blocks))
        t.stream.synchronize()                              # (the seats answered: their rows had arrived)
    t.sync()
    c.finish()
    return types.SimpleNamespace(host=host, want=want, book=book, peak=peak, t=t, per=seats * chunks)


@pytest.mark.parametrize("first", [("put 0", "put 1"), ("transport",), ("put 0", "put 1", "transport")], ids=["packing early", "copying early", "both early"])
def test_a_payload_goes_when_its_copy_ran_and_not_before(monkeypatch, first):
    r = _windows(monkeypatch, first)
    assert r.book.wrong == [] and torch.equal(r.host, r.want)
    assert all(b.gone for b in r.book.blocks) and len(r.book.blocks) == 6 * r.per
    assert r.peak <= 2 * r.per                              # the window that is being put and the one before it


def test_the_book_finds_a_payload_nobody_held(monkeypatch):
    put = ft.HostStagedExchangeTransport._reap
    monkeypatch.setattr(ft.HostStagedExchangeTransport, "_reap", lambda self: (self.__dict__.update(_inflight=[]), put(self))[1])       # let go without asking the event
    r = _windows(monkeypatch, ("put 0", "put 1"))
    assert r.book.wrong and not torch.equal(r.host, r.want)
