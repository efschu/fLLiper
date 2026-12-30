"""formhp-oom7w-1108: the V100 ring's sources are protected for the route stream by a pendfree hold, not by record_stream.

230v7w died on the 5090 (TP0): the kept pass pool held 2794 MiB = 1373 allocated + 1337 "pending free" + 83 free while the pass
was priced at 1290 MiB. The pending blocks were 43 x (20 MiB + 10 MiB + 2 x 480 KiB + 2 x 80 KiB) -- one window's request payload per layer
(h_wire of T = 4096 rows, range A's early copy of 2048 rows, ids32 / w32). ``V100Window.put_parts`` (aede05df3) record_stream'd them onto the
V100 route stream; torch < 2.13 parks such frees for the whole pass while the pass pool routes (formhp_pendfree's module note). The tests:

* the parts carry no stream use (the OOM direction: a record_stream here IS the 1337 MiB);
* they stay referenced until the route stream passed the release event recorded after the ring call (the other direction: never reused early);
* put_batch the same; pendfree switched off = record_stream as before, counted.
CPU box: host memory is the window, the CPU build of the ring executes the call (as test_formhp_pf1_v100flag_1107)."""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="stage-a-test-cpu")

import ctypes
import gc
import weakref

import pytest
import torch

from flliper.srt import formhp_pendfree as PFREE
from flliper.srt.layers.moe import formhp_pfcpp as PC
from flliper.srt.layers.moe import formhp_v100_host as vh

PC.prepare(("cpu",), wait=True)  # the CPU build of the ring: a refused ring call would make every test below pass or fail for the wrong reason


class _MockCuda:
    def register_io(self, address, length):
        pass

    def dev_ptr(self, host_address):
        return host_address

    def memcpy_async(self, dst, src, n, stream):
        ctypes.memmove(dst, src, n)

    def memcpy(self, dst, src, n):
        ctypes.memmove(dst, src, n)

    def unregister(self, address):
        return True

    def sync(self):
        pass


class _Mapped:
    def __init__(self, n):
        self.buf = ctypes.create_string_buffer(n)
        self.address = ctypes.addressof(self.buf)

    def close(self):
        pass


class _Stream:
    """The route stream: what pendfree records its release event on."""

    def __init__(self, name="route"):
        self.name = name


class _Ev:
    """A release event: ``query()`` is True once the test lets the route stream pass it."""

    def __init__(self, stream):
        self.stream = stream
        self.passed = False

    def query(self):
        return self.passed


def _mapping(size=1 << 16):
    m = _Mapped(size)
    rw = {"kind": "bar1", "bdf": "0000:14:00.0", "bar1_offset": 0, "size": size, "runs": 1}
    r = vh.PeerBar1Mapping.map(rw, cuda=_MockCuda(), mapper=lambda path, length, offset: m, stream=None, pf_sim=True)
    r.ring_on, r.fence_on = True, True
    r._stream = _Stream()  # a CUDA route has its own stream; the sim route has none, so the protection would not run at all
    return r


@pytest.fixture
def events():
    made = []

    def factory(stream):
        e = _Ev(stream)
        made.append(e)
        return e

    PC.reset_for_tests()
    PC.prepare(("cpu",), wait=True)
    assert PC.lib("cpu") is not None
    for k in vh.PF1_STATS:
        vh.PF1_STATS[k] = 0
    for k in vh.LANE_PF_STATS:
        vh.LANE_PF_STATS[k] = 0
    for k in vh.ROUTE_PROTECT:
        vh.ROUTE_PROTECT[k] = 0
    PFREE._PF = PFREE.PendFree(event_factory=factory, capturing=lambda: False)
    yield made
    PFREE.reset_for_tests()
    PC.reset_for_tests()


@pytest.fixture
def spy(monkeypatch):
    calls = []

    def record_stream(self, stream):  # the allocator's stream use: on a card this parks the free for the whole routed pass
        calls.append((tuple(self.shape), stream))

    monkeypatch.setattr(torch.Tensor, "record_stream", record_stream, raising=False)
    return calls


def _payload(rows, seed=0):
    g = torch.Generator().manual_seed(seed)
    h = torch.randn((rows, 16), generator=g).to(torch.bfloat16)
    ids = torch.randint(0, 99, (rows, 4), generator=g, dtype=torch.int32)
    w = torch.rand((rows, 4), generator=g)
    return h, ids, w


def test_put_parts_puts_no_stream_use_on_the_payload(events, spy):
    """The OOM direction: a record_stream onto the route stream is what kept 1337 MiB of payload as pending free in the kept pool."""
    r = _mapping()
    h, ids, w = _payload(8)
    assert r.put_parts(3, 0, (7, 0, 2, 8), (h, ids, w), flag=(2048, 1))
    assert vh.PF1_STATS["ring_puts"] == 1                 # the ring took it (no Python fallback)
    assert spy == []
    assert vh.ROUTE_PROTECT == {"pendfree": 1, "record_stream": 0}
    assert len(events) == 1 and events[0].stream is r._stream   # ONE release event, on the route stream, after the ring call


def test_put_parts_keeps_the_payload_until_the_route_stream_passed(events, spy):
    """Never earlier than record_stream: the blocks stay referenced until the route stream passed the release event."""
    r = _mapping()
    h, ids, w = _payload(8)
    refs = [weakref.ref(t) for t in (h, ids, w)]
    assert r.put_parts(3, 0, (7, 0, 2, 8), (h, ids, w))
    del h, ids, w
    gc.collect()
    PFREE.get().poll()
    assert all(x() is not None for x in refs)           # the route stream may still read them
    assert PFREE.get().queued_bytes() == 8 * 16 * 2 + 8 * 4 * 4 + 8 * 4 * 4
    events[0].passed = True
    PFREE.window_entry(1)                               # the next prefill window entry polls
    gc.collect()
    assert all(x() is None for x in refs)               # back to their pool, without a stream use
    assert PFREE.get().queued_bytes() == 0


def test_put_batch_puts_no_stream_use_and_holds_until_passed(events, spy):
    r = _mapping()
    payload = torch.arange(64, dtype=torch.uint8)
    ref = weakref.ref(payload)
    assert r.put_batch(0, payload, flags=[(1024, 1)])
    assert vh.LANE_PF_STATS["ring_puts"] + vh.PF1_STATS["ring_puts"] == 1   # the ring took it
    assert spy == [] and vh.ROUTE_PROTECT["pendfree"] == 1
    del payload
    gc.collect()
    PFREE.get().poll()
    assert ref() is not None
    for e in events:
        e.passed = True
    PFREE.get().poll()
    gc.collect()
    assert ref() is None


def test_pendfree_off_keeps_record_stream_and_counts_it(events, spy, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PENDFREE", "0")
    monkeypatch.setattr(PFREE, "on", lambda: False)
    r = _mapping()
    h, ids, w = _payload(4)
    assert r.put_parts(3, 0, (7, 0, 2, 4), (h, ids, w))
    assert [s for _shape, s in spy] == [r._stream] * 3
    assert vh.ROUTE_PROTECT == {"pendfree": 0, "record_stream": 1}


def test_route_protect_without_stream_or_tensors_does_nothing(events, spy):
    vh._route_protect((), _Stream())
    vh._route_protect((torch.zeros(2),), None)
    assert spy == [] and events == [] and vh.ROUTE_PROTECT == {"pendfree": 0, "record_stream": 0}


def test_no_record_stream_left_on_the_v100_request_route():
    """Source guard: the ring's two put paths go through _route_protect (a later edit that restores a bare record_stream re-opens 230v7w)."""
    import inspect

    for fn in (vh.PeerBar1Mapping.put_parts, vh.PeerBar1Mapping.put_batch):
        src = inspect.getsource(fn)
        assert "_route_protect(" in src
        assert ".record_stream(" not in src


def _ring_calls():
    return int(PC.stats["puts"]) + int(PC.stats["flags"])


@pytest.fixture
def ordered_events():
    """review oom7w (danger direction: reuse too early): each release event notes how many ring calls were queued when it was recorded."""
    made = []

    def factory(stream):
        e = _Ev(stream)
        e.ring_calls_before = _ring_calls()
        made.append(e)
        return e

    PC.reset_for_tests()
    PC.prepare(("cpu",), wait=True)
    assert PC.lib("cpu") is not None
    for k in vh.ROUTE_PROTECT:
        vh.ROUTE_PROTECT[k] = 0
    PFREE._PF = PFREE.PendFree(event_factory=factory, capturing=lambda: False)
    yield made
    PFREE.reset_for_tests()
    PC.reset_for_tests()


def test_put_parts_release_event_is_recorded_behind_every_ring_call(ordered_events, spy):
    """The release event lies on the route stream BEHIND the copies that read the parts: no ring call of this put after it (an event before the
    copies would let the pool hand the blocks out while the route stream still reads them)."""
    r = _mapping()
    h, ids, w = _payload(8)
    c0 = _ring_calls()
    assert r.put_parts(3, 0, (7, 0, 2, 8), (h, ids, w), flag=(2048, 1))
    c1 = _ring_calls()
    assert c1 > c0 and len(ordered_events) == 1
    assert ordered_events[0].stream is r._stream and ordered_events[0].ring_calls_before == c1


def test_put_batch_release_event_is_recorded_behind_payload_flags_and_closing_fence(ordered_events, spy):
    r = _mapping()
    payload = torch.arange(64, dtype=torch.uint8)
    c0 = _ring_calls()
    assert r.put_batch(0, payload, flags=[(1024, 1), (1028, 1), (1032, 1)])
    c1 = _ring_calls()
    assert c1 - c0 >= 1 + 3 and len(ordered_events) == 1    # payload + every flag (+ the closing fence) went through the ring
    assert ordered_events[0].stream is r._stream and ordered_events[0].ring_calls_before == c1


def test_route_protect_under_a_capture_falls_back_to_record_stream(ordered_events, spy):
    """A capture running: pendfree declines (no event inside the capture), the allocator's record_stream protects as before -- never neither."""
    PFREE._PF = PFREE.PendFree(event_factory=lambda st: _Ev(st), capturing=lambda: True)
    st = _Stream()
    t = torch.zeros(4)
    vh._route_protect((t,), st)
    assert spy == [((4,), st)] and vh.ROUTE_PROTECT == {"pendfree": 0, "record_stream": 1}
