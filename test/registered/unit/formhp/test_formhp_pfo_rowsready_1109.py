# SPDX-License-Identifier: Apache-2.0
"""formhp-routerids-1109: an early range's put is ordered after the PRODUCER of its wire rows, from every context it is issued in.

Live (230v7w2, ``boot_weg2_dkrnfnvfp4bbar1sw311090635_da9a7761c7_1109_063603.D.log`` 137755-137843): round 42836, wavefront, 15166 rows,
ranges 4096/6144/4926 (sub-chunks 2048, depth 4: range 0 = chunks 0-1, range 1 = chunks 2-4, owner = 5-7), host put_credit_ms 76 (credit
spins that waited), idle puts every round. Both 3080s raised ``TierMapError: 20480 router ids outside 0..511`` = exactly ONE 2048-row chunk
x top-k 10, while the host's own range verdict of the same rows (ids_full = cat of the ranges' router ids) was clean.

The chain: the owner's window puts chunk k >= depth with ``place_until`` -> ``_put_one`` -> ``with torch.cuda.stream(put stream)`` ->
``place_request_chunk`` -> credit ``_spin_flag`` -> ``ex.idle`` -> ``_pfo_idle_flush`` -> ``_pfo_flush_body`` of the NEXT window. A part
whose own flush at its hand-off found no free slot (rows_ready False) gets its first put here, and the old code recorded its "rows ready"
event on ``torch.cuda.current_stream()`` -- the PUT stream of that credit spin. The put streams then waited for a put stream, not for the
compute stream, where the range's router + wire conversion were still queued: the DMA read the chunk's bytes before they were written.

The stream model below orders work only through events (``wait_event`` on a recorded position), as CUDA does; a put whose stream has no
dependency on the compute stream at or after the producer's position is a RACE (the danger direction: garbage ids / rows at the 3080s).
Red on the old code (event at the flush), red on the mutant that drops the wait; green with the producer event of ``_pfo_add_part``.

CPU only, plain pytest, never -n.
"""

from __future__ import annotations

import contextlib
import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import formhp_pendfree as pfr  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

SUB, DEPTH, K = 2048, 4, 10
T = 15166                       # round 42836
BOUNDS = [0, 4096, 10240, T]    # range_rows=4096/6144/4926


class _St:
    """A CUDA stream double: ``tail`` = ops queued; ``deps`` = (stream, position) pairs this stream waited for (wait_event)."""

    def __init__(self, name):
        self.name, self.tail, self.deps = name, 0, []

    def enqueue(self):
        self.tail += 1
        return self.tail

    def wait_event(self, ev):
        self.deps.append((ev.st, ev.pos))

    def ordered_after(self, st, pos) -> bool:
        return st is self and self.tail >= pos or any(s is st and p >= pos for s, p in self.deps)


COMP = _St("compute")
_CUR = {"st": None}


def _current(*_a, **_k):
    return _CUR["st"] if _CUR["st"] is not None else COMP


@contextlib.contextmanager
def _on(st):
    prev, _CUR["st"] = _CUR["st"], st
    try:
        yield
    finally:
        _CUR["st"] = prev


class _Ev:
    def __init__(self, *a, **k):
        self.st, self.pos = None, 0

    def record(self, st=None):
        self.st = st if st is not None else _current()
        self.pos = self.st.tail

    def query(self):
        return True


class _W:
    """A device tensor double: ``made`` = (stream, position) of the kernel that writes it. ``to`` / ``contiguous`` queue that kernel on the
    CURRENT stream (as the wire conversion does on the range's compute stream); a slice reads the same bytes."""

    is_cuda = True
    device = "cuda:0"

    def __init__(self, rows, made=None):
        self.shape = (rows, K)
        self.made = made

    def to(self, *_a, **_k):
        st = _current()
        return _W(self.shape[0], (st, st.enqueue()))

    def contiguous(self):
        return self

    def __getitem__(self, _sl):
        return self

    def numel(self):
        return self.shape[0] * K

    def element_size(self):
        return 4


@pytest.fixture
def chain(monkeypatch):
    COMP.__init__("compute")
    _CUR["st"] = None
    monkeypatch.setattr(torch.cuda, "Event", _Ev)
    monkeypatch.setattr(torch.cuda, "current_stream", _current)
    monkeypatch.setattr(torch.cuda, "stream", _on)
    pfr._PF = pfr.PendFree(event_factory=lambda st: _Ev(), capturing=lambda: False)
    from flliper.srt import formhp_pf_overlap as _pfo
    from flliper.srt import formhp_worker_forward as wf
    from flliper.srt.layers.moe.formhp_exchange import plan_chunks

    puts = {1: _St("put1"), 2: _St("put2")}
    races, placed = [], []

    def place(peer, h, ids, w, round_no, layer, k, n, **_kw):
        st = _current()
        for t in (h, ids, w):
            if t.made is not None and not st.ordered_after(*t.made):
                races.append((peer, layer, k, st.name))
        st.enqueue()
        placed.append((peer, layer, k))

    geo = types.SimpleNamespace(buffer_depth=DEPTH, peers=[1, 2], prefill_sub_chunk_rows=SUB, seat_of=lambda peer: int(peer) - 1)
    ex = types.SimpleNamespace(geometry=geo, put_ready=lambda *a: True, place_request_chunk=place, dtype=torch.bfloat16)
    rt = wf.FormhpHostRuntime.__new__(wf.FormhpHostRuntime)
    rt.__dict__.update(exchange=ex, pfovl=None, deadline_s=1.0, _rec=lambda *a: None, _pfo_next=None, _pfo_coll=None,
                       _pfo_flushing=False, _put_stream_for=lambda h, p: puts[p])
    slot_free = {"v": None}
    rt._pfo_slot_state = lambda k: slot_free["v"]
    sp = _pfo.SplitWindow(wf=types.SimpleNamespace(bounds=BOUNDS), layer=6, round_no=42836, seq=0, T=T, m=0, k_a=0,
                          plan=plan_chunks(T, SUB))
    sp.early = True
    yield types.SimpleNamespace(wf=wf, rt=rt, sp=sp, puts=puts, races=races, placed=placed, slot_free=slot_free)
    pfr.reset_for_tests()


def _ranges_hand_off(c):
    """Range 0 opens window 6 (its dense + router of layer 6 queued on the compute stream, then the wire conversion), range 1 extends it; at
    both hand-offs the slots are still held by window 5's chunks 4..7 (no early put, rows_ready stays False)."""
    for r in (0, 1):
        n = BOUNDS[r + 1] - BOUNDS[r]
        COMP.enqueue()                                     # the range's router of layer 6
        c.wf.FormhpHostRuntime._pfo_add_part(c.rt, c.sp, r, BOUNDS, _W(n), _W(n), _W(n), None)
        c.wf.FormhpHostRuntime._pfo_flush(c.rt, c.sp)
    assert c.placed == [] and not any(p.rows_ready for p in c.sp.parts)
    c.rt._pfo_next = c.sp
    c.rt._pfo_coll = (42836, 5, 8, 2)                      # the owner collects window 5: chunk 2 done, chunks 4..7 hold the slots


def test_idle_flush_inside_a_credit_spin_puts_after_the_producer(chain):
    """MUSS (230v7w2 round 42836): the owner's place_until spins on chunk 6's credit for 3080a INSIDE put stream put1; window 5's chunk 4 is
    in at both 3080s (xwin), so the idle flush puts window 6's chunk 0 from there. Every put stream must wait for the compute stream past
    the range's wire conversion -- the old event on put1 ordered nothing."""
    c = chain
    _ranges_hand_off(c)
    c.slot_free["v"] = "xwin"
    with torch.cuda.stream(c.puts[1]):                     # place_until -> _put_one(3080a) -> place_request_chunk -> credit spin
        c.wf.FormhpHostRuntime._pfo_idle_flush(c.rt)       # -> ex.idle -> _idle -> _pfo_idle_flush
    assert c.placed, "the idle flush put nothing: the chain did not run"
    assert {k for _p, _l, k in c.placed} >= {0}
    assert c.races == [], f"early puts read rows before their producer: {c.races}"


def test_flush_from_the_collect_path_stays_ordered_too(chain):
    """The flush after a collect (compute stream current): ordered as before (no regression of the common path)."""
    c = chain
    _ranges_hand_off(c)
    c.slot_free["v"] = "free"
    c.wf.FormhpHostRuntime._pfo_idle_flush(c.rt)
    assert c.placed and c.races == []


def test_the_producer_event_is_taken_where_the_wire_rows_are_made(chain):
    """The event belongs to the compute stream at the conversion's position, whatever stream is current at the first put."""
    c = chain
    _ranges_hand_off(c)
    for p in c.sp.parts:
        assert p.ready_ev is not None and p.ready_ev.st is COMP and p.ready_ev.pos >= p.ids32.made[1]


def test_a_part_without_a_producer_event_is_refused_by_name(chain):
    """A part made outside _pfo_add_part (no producer event) never goes out unordered: named FormhpForwardError, nothing put."""
    c = chain
    _ranges_hand_off(c)
    for p in c.sp.parts:
        p.ready_ev = None
    c.slot_free["v"] = "xwin"
    with pytest.raises(c.wf.FormhpForwardError, match="producer event"):
        with torch.cuda.stream(c.puts[1]):
            c.wf.FormhpHostRuntime._pfo_idle_flush(c.rt)
    assert c.placed == []


def test_window_idle_runs_on_the_compute_stream_inside_a_put_spin(chain):
    """Review 1109 (sibling of the same chain): ``ex.idle`` called from a put's credit spin (current = put stream) runs the early flush AND the
    cold pump's plan-ahead (H2D + casts on the CURRENT stream) on the window's compute stream; the put stream is current again afterwards."""
    c = chain
    seen = []
    idle = c.wf._window_idle(lambda: seen.append(("eager", _current().name)), lambda: seen.append(("flush", _current().name)),
                             lambda capped: seen.append(("pump", _current().name, capped)), COMP)
    with torch.cuda.stream(c.puts[1]):                     # _put_one -> place_request_chunk -> credit spin -> ex.idle
        idle()
        assert _current() is c.puts[1]
    assert seen == [("eager", "compute"), ("flush", "compute"), ("pump", "compute", True)]


def test_window_idle_off_a_card_keeps_the_current_context(chain):
    """No stream (CPU window): the idle work runs in the caller's context, the parts that are off are skipped."""
    seen = []
    idle = chain.wf._window_idle(None, None, lambda capped: seen.append((_current().name, capped)), None)
    with torch.cuda.stream(chain.puts[2]):
        idle()
    assert seen == [("put2", True)]
