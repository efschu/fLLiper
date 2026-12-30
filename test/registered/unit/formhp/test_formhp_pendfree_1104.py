# SPDX-License-Identifier: Apache-2.0
"""formhp-pendfree-1104: the prefill put payload released in stream order (formhp_pendfree) instead of record_stream.

Live repro (230bq ``boot_weg2_dkrnfnvfp4bbar1sw311041630_3b28d66798_1104_163041.D.log``, FORMHP-PF-LAYERMEM, all 48 window entries): pending
grows linearly over the layers of every put pass and never falls inside it -- sequential 2255 rows: pending_last 534 MiB (5283 B/row/layer); wavefront
11031 rows (a_rows 6144): pending_first 56, pending_last 4146 MiB (8272 B/row/layer). Model: torch 2.11 under a pool route (formhp_pfpool's
``_cuda_beginAllocateCurrentStreamToPool``) parks every freed block with a stream use until the route ends (CUDACachingAllocator v2.11.0
``free`` -> ``deferred_blocks``, ``malloc`` skips ``process_events``). The fake allocator below implements exactly that, and a free of a block
WITHOUT a stream use while a put stream still has to read it counts as a RACE (the danger direction: the payload overwritten before its put is done
-> a wrong request at the 3080 -> a wrong token).

Red before: ``FLLIPER_FORMHP_PENDFREE=0`` is the old path (record_stream) -- the bound tests fail with it, the repro tests reproduce the live figures.

CPU only, plain pytest, never -n.
"""

from __future__ import annotations

import inspect
import os
import sys
import weakref

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

from flliper.srt import formhp_pendfree as pfr  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

MIB = float(1 << 20)
H, K = 2560, 10                         # Qwen3.8-Flash-Next config: hidden 2560, top-k 10 (FORMHP-PEER-PFBOOK hidden=2560 top_k=10)
ROW_B = 2 * H + 4 * K + 4 * K          # h_wire bf16 + ids32 + w32 = 5200 B per row
SUB = 2048                              # prefill sub-chunk rows (chunks per window = ceil(T / SUB))
LAYERS = 48


class _Stream:
    def __init__(self, name):
        self.name = name
        self.tail = 0        # ops enqueued
        self.done = 0        # ops the device finished

    def enqueue(self) -> int:
        self.tail += 1
        return self.tail

    def advance(self, n=None):
        self.done = self.tail if n is None else min(self.tail, self.done + int(n))


class _Event:
    def __init__(self, st):
        self.st, self.pos = st, st.tail

    def query(self):
        return self.st.done >= self.pos


class _Alloc:
    """torch 2.11 under a pool route: a freed block with a stream use is parked until the route ends; without one it is reusable at once."""

    def __init__(self):
        self.route = True
        self.allocated = 0
        self.parked = 0
        self.races = 0

    def free(self, info):
        self.allocated -= info["n"]
        if info["uses"]:
            if self.route:
                self.parked += info["n"]            # deferred_blocks: no event, no reuse until endAllocateToPool
            return
        for st, pos in info["reads"]:
            if st.done < pos:
                self.races += 1                     # reusable now, but a put stream still has to read it
                return

    def end_route(self):
        self.route = False
        self.parked = 0


class _T:
    def __init__(self, alloc, nbytes):
        self.info = {"n": int(nbytes), "uses": set(), "reads": []}
        alloc.allocated += int(nbytes)
        weakref.finalize(self, alloc.free, self.info)

    def numel(self):
        return self.info["n"]

    def element_size(self):
        return 1

    def record_stream(self, st):
        self.info["uses"].add(st)


def _put(st, tensors):
    pos = st.enqueue()
    for t in tensors:
        t.info["reads"].append((st, pos))


@pytest.fixture
def fresh(monkeypatch):
    # the switch is left as the environment sets it: FLLIPER_FORMHP_PENDFREE=0 runs this file against the old path (the red check)
    pfr.reset_for_tests()
    pfr._PF = pfr.PendFree(event_factory=_Event, capturing=lambda: False)
    yield pfr._PF
    pfr.reset_for_tests()


def _payload(alloc, rows):
    return (_T(alloc, rows * 2 * H), _T(alloc, rows * 4 * K), _T(alloc, rows * 4 * K))


def _pass(T, a_rows=0, lag=False):
    """One prefill pass of LAYERS put windows through the worker's real site (``_hold_put_payload`` + the window's release, range A's release at
    its window open). ``lag``: the device runs behind -- at each window entry the put streams finish only HALF of what is queued (the safety case);
    else the dataflow of the live path (a window's collect needs its peers' partials, i.e. its puts done, before the window ends).
    Returns (pending + payload still queued at each window entry in MiB, races, finalized)."""
    from flliper.srt import formhp_worker_forward as wf

    alloc = _Alloc()
    streams = [_Stream("put1"), _Stream("put2")]
    readings = []
    part_tk = None
    for layer in range(LAYERS):
        if lag:
            for st in streams:
                st.advance(max(1, (st.tail - st.done) // 2))
        pfr.window_entry(layer)                                  # the window's entry (before FORMHP-PF-LAYERMEM)
        readings.append((alloc.parked + pfr.get().queued_bytes()) / MIB)
        if part_tk is not None:                                  # _pfo_window_open: range A's early copy is done
            pfr.release(part_tk)
            part_tk = None
        h, ids, w = _payload(alloc, T)
        tk = wf._hold_put_payload((h, ids, w), set(streams), T)
        for _k in range(-(-(T - a_rows) // SUB)):                 # the window's own puts (range A's chunks went early)
            for st in streams:
                _put(st, (h, ids, w))
        if not lag:
            for st in streams:
                st.advance()                                     # the collects: every partial arrived, so every put was read
        pfr.release(tk)                                          # the finally of the window loop
        del h, ids, w, tk
        if a_rows and layer + 1 < LAYERS:                        # range A of layer + 1: its early copy and early puts (in this window's spins)
            ph, pi, pw = _payload(alloc, a_rows)
            part_tk = wf._hold_put_payload((ph, pi, pw), set(streams), 0)
            for _k in range(-(-a_rows // SUB)):
                for st in streams:
                    _put(st, (ph, pi, pw))
            del ph, pi, pw
    for st in streams:
        st.advance()
    pfr.get().poll()
    alloc.end_route()
    return readings, alloc.races, int(pfr.get().stats["finalized"])


# ---- live repro: the old path (record_stream) reproduces 230bq, the new one stays at the physics -----------------------------------------------
def test_live_repro_old_path_sequential_2255_rows(fresh, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PENDFREE", "0")
    r, races, _f = _pass(2255)
    assert races == 0
    assert r[0] == 0.0 and r[-1] == pytest.approx(534.0, rel=0.03), r[-1]          # live 534 MiB; model 47 x 5200 x 2255 = 525.6
    assert all(b >= a for a, b in zip(r, r[1:]))                                    # never falls inside the pass (host_lead shape)


def test_live_repro_old_path_wavefront_11031_rows(fresh, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PENDFREE", "0")
    r, races, _f = _pass(11031, a_rows=6144)
    assert races == 0
    assert r[-1] - r[0] == pytest.approx(4146.0 - 56.0, rel=0.03), r[-1]            # live rise 4090 MiB; 47 x 5200 x (11031 + 6144) = 4003
    assert (r[-1] - r[0]) * MIB / 47 / 11031 == pytest.approx(8272, rel=0.03)       # 8.1 KB per row and layer: the window + range A's copy


@pytest.mark.parametrize("T,a_rows", [(2255, 0), (11031, 6144), (11584, 6144)])
def test_pendfree_bounds_the_pending_to_one_window(fresh, T, a_rows):
    """RED with FLLIPER_FORMHP_PENDFREE=0 (0.37 MiB/row); green: pending + queued payload per row at every entry <= 0.02 (the FEATURE-EFFECT Soll)."""
    r, races, finalized = _pass(T, a_rows=a_rows)
    assert races == 0 and finalized == 0
    assert max(r) * MIB / T <= ROW_B * 1.01, max(r)             # at most one window's payload in flight (here 0: the puts were read)
    assert max(r) / T <= 0.02


def test_pendfree_with_a_lagging_device_never_races_and_stays_bounded(fresh):
    """The safety case: the put streams finish only half of their queue per window. Nothing freed before its puts were read; the queue stays at a
    few windows (never the whole pass)."""
    r, races, _f = _pass(11031, a_rows=6144, lag=True)
    assert races == 0
    assert max(r) / 11031 < 0.376 / 4, max(r)


def test_old_path_with_a_lagging_device_never_races_either(fresh, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PENDFREE", "0")
    _r, races, _f = _pass(4096, lag=True)
    assert races == 0


# ---- the ticket: release point, finalizer, capture, switch -------------------------------------------------------------------------------------
def test_an_unreleased_ticket_releases_from_its_finalizer_and_frees_after_the_puts(fresh):
    alloc = _Alloc()
    st = _Stream("put")
    h = _T(alloc, 1000)
    tk = pfr.hold((h,), [st], rows=1)
    _put(st, (h,))
    del h
    del tk                                        # an exception unwound the window: no release()
    assert pfr.get().stats["finalized"] == 1
    assert alloc.allocated == 1000 and alloc.races == 0         # still held: its put is not read yet
    st.advance()
    pfr.get().poll()
    assert alloc.allocated == 0 and alloc.races == 0


def test_release_is_idempotent_and_frees_only_after_every_stream(fresh):
    alloc = _Alloc()
    s1, s2 = _Stream("a"), _Stream("b")
    h = _T(alloc, 4096)
    tk = pfr.hold((h,), [s1, s2], rows=1)
    _put(s1, (h,))
    _put(s2, (h,))
    del h
    tk.release()
    tk.release()
    s1.advance()
    pfr.get().poll()
    assert alloc.allocated == 4096                 # s2 has not read it yet
    s2.advance()
    pfr.get().poll()
    assert alloc.allocated == 0 and alloc.races == 0
    assert pfr.get().stats["released"] == 1 and pfr.get().stats["freed"] == 1


def test_capture_and_switch_off_take_the_record_stream_path(fresh, monkeypatch):
    from flliper.srt import formhp_worker_forward as wf

    alloc = _Alloc()
    st = _Stream("put")
    h = _T(alloc, 10)
    pfr._PF = pfr.PendFree(event_factory=_Event, capturing=lambda: True)
    assert wf._hold_put_payload((h,), [st], 1) is None and st in h.info["uses"]
    pfr._PF = pfr.PendFree(event_factory=_Event, capturing=lambda: False)
    monkeypatch.setenv("FLLIPER_FORMHP_PENDFREE", "0")
    h2 = _T(alloc, 10)
    assert wf._hold_put_payload((h2,), [st], 1) is None and st in h2.info["uses"]
    monkeypatch.delenv("FLLIPER_FORMHP_PENDFREE")
    h3 = _T(alloc, 10)
    assert wf._hold_put_payload((h3,), [st], 1) is not None and not h3.info["uses"]


def test_the_switch_defaults_on():
    from flliper.srt.environ import envs

    assert envs.FLLIPER_FORMHP_PENDFREE.get() is True


# ---- wiring in the worker (CPU tests never reach the put streams: h.is_cuda) ------------------------------------------------------------------
def test_the_window_holds_releases_and_reclaims():
    from flliper.srt import formhp_worker_forward as wf

    # the window's body moved to _window_body (_window is a thin wrapper over it since 5671a9f52 / S5e): the pins follow the code
    src = inspect.getsource(wf.FormhpHostRuntime._window_body)
    assert "_held, _by = (h_wire, ids32, w32), set(put_streams.values())" in src and "pend_tk = _hold_put_payload(_held, _by, T)" in src
    # nemochonk-1224 (FORMHP-SEND-WINDOW): requests that leave in calls go out on the routes' own streams too, and read the relieved seats' masked rows
    assert "for iw in (rlf.wire.values() if rlf is not None else ())" in src and "_by | set(snd.streams.values())" in src
    i_loop = src.index("for k, (s, c) in (() if whole else enumerate(bounds)):")
    i_rel = src.rindex("_pendfree.release(pend_tk)")
    assert i_rel > i_loop and "finally:" in src[i_loop:i_rel]          # after every put of the window, on every exit
    # nemochonk-1223 (FORMHP-COLLECT-WINDOW): a round that queues every request at the window's start lets go right behind the last of them
    assert src.index("while placed < plan.n_chunks:") < src.index("_pendfree.release(pend_tk)") < i_loop
    assert src.index("_pendfree.window_entry(int(layer))") < src.index("_plm.note_layer(")


def test_range_a_early_copy_is_held_and_released_at_its_window_open():
    from flliper.srt import formhp_worker_forward as wf

    body = inspect.getsource(wf.FormhpHostRuntime._pfo_hold_rows)
    hold = body[body.index("part.pendfree = _hold_put_payload((part.h_wire, part.ids32, part.w32"):]     # (q9: the masked rows of the relieved seats are held with them)
    assert "streams, 0)" in hold[:300] and "for iw in (part.wire or {}).values()" in hold[:300]
    one, ranges = (inspect.getsource(getattr(wf.FormhpHostRuntime, n)) for n in ("_pfo_flush_body", "_pfo_put_range"))
    assert "_pfo_hold_rows(self, part, set(streams.values()))" in one
    assert "_pfo_hold_rows(self, part, set(streams.values()) | set(snd.streams.values()))" in ranges     # nemochonk-1224: both ways' streams, whichever goes first
    op = inspect.getsource(wf.FormhpHostRuntime._pfo_window_open)
    assert "sp.k_pre = sp.placed" in op and op.index("sp.k_pre = sp.placed") < op.index("_pendfree.release(tk)")


# ---- FEATURE-EFFECT pendfree ---------------------------------------------------------------------------------------------------------------------
def test_feature_effect_line_pendfree(fresh):
    from flliper.srt import feature_effect as fe
    from flliper.srt import feature_effect_lines as fel

    fe.reset_for_tests()
    pfr.get().payload_b_per_row = float(ROW_B)
    pfr.note_pass_profile(11031, {"pend_max": 4146.0, "pend_last": 4146.0, "full": 1.0})        # 230bq before: 0.376 MiB/row
    f = fe._FEATURES[fel.PF]
    ev = fe.evaluate(f, 60.0)
    assert ev["verdict"] == "IMPL_GAP" and ev["physics"] == pytest.approx(ROW_B / MIB), ev
    fe.reset_for_tests()
    pfr.note_pass_profile(11031, {"pend_max": 0.0, "pend_last": 0.0, "full": 1.0})
    ev = fe.evaluate(fe._FEATURES[fel.PF], 60.0)
    assert ev["verdict"] == "OK", ev
    line = fe.line_for(fe._FEATURES[fel.PF], 60.0)
    assert "name=pendfree" in line and "target=0.02" in line and "before_230bq=0.376" in line, line


def test_feature_effect_ignores_lower_bound_profiles(fresh):
    from flliper.srt import feature_effect as fe
    from flliper.srt import feature_effect_lines as fel

    fe.reset_for_tests()
    pfr.note_pass_profile(11031, {"pend_max": 9999.0, "pend_last": 0.0, "full": 0.0})          # formhp-statsus 3-point profile
    assert fel.PF not in fe._FEATURES or not fe._FEATURES[fel.PF].samples.get("metric")


def test_decode_windows_reclaim_the_last_prefill_payload_but_never_under_a_capture(fresh):
    alloc = _Alloc()
    st = _Stream("put")
    h = _T(alloc, 777)
    tk = pfr.hold((h,), [st], rows=1)
    _put(st, (h,))
    del h
    tk.release()                                  # the pass's last window: its put not yet read at the release poll
    assert alloc.allocated == 777
    st.advance()
    pfr._PF._capturing = lambda: True
    pfr.poll_if_queued()                          # a decode window under a graph capture: no event query
    assert alloc.allocated == 777
    pfr._PF._capturing = lambda: False
    pfr.poll_if_queued()                          # the next decode window
    assert alloc.allocated == 0 and alloc.races == 0
    from flliper.srt import formhp_worker_forward as wf

    # same follow as above: the decode-window poll lives in _window_body since the S5e split
    assert "_pendfree.poll_if_queued()" in inspect.getsource(wf.FormhpHostRuntime._window_body)


# ---- formhp-pendfree-fix-1104 (review pendfree-review-1104.md) ---------------------------------------------------------------------------------
import contextlib  # noqa: E402
import types  # noqa: E402

_CUR = {"st": None}


class _CudaEv:
    def record(self, st=None):
        pass


@contextlib.contextmanager
def _on_stream(st):
    prev, _CUR["st"] = _CUR["st"], st
    try:
        yield
    finally:
        _CUR["st"] = prev


def _fake_cuda(monkeypatch):
    import torch

    monkeypatch.setattr(torch.cuda, "Event", _CudaEv)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a, **k: _Stream("cur"))
    monkeypatch.setattr(torch.cuda, "stream", _on_stream)


class _DevT(_T):
    device = "cuda:0"
    is_cuda = True
    shape = (1,)
    dtype = None

    def __getitem__(self, _sl):
        return self                                  # a slice reads the same block


def _waitable(st):
    st.wait_event = lambda ev: None
    return st


def test_range_a_early_payload_stays_held_through_its_early_puts_until_the_window_opens(fresh, monkeypatch):
    """MUSS (review mutant B: Range-A-Release directly after its hold, before the early puts -- survived all 7 files): the REAL
    _pfo_flush_body puts range A's chunks over put-stream doubles whose events retire only when the device advances; until
    _pfo_window_open nothing of the part may be released or freed, and after it only once the put streams passed every early put."""
    from flliper.srt import formhp_pf_overlap as _pfo
    from flliper.srt import formhp_worker_forward as wf

    _fake_cuda(monkeypatch)
    alloc = _Alloc()
    streams = {1: _waitable(_Stream("put1")), 2: _waitable(_Stream("put2"))}
    part = _pfo.RangePart(r=0, start=0, n=4096, k0=0, k1=2, h=None, ids=None, w=None, shared=None,
                          h_wire=_DevT(alloc, 4096 * 2 * H), ids32=_DevT(alloc, 4096 * 4 * K), w32=_DevT(alloc, 4096 * 4 * K),
                          ready_ev=_CudaEv())   # formhp-routerids-1109: the producer event _pfo_add_part takes

    def place(peer, h, ids, w, *a, **k):
        _put(_CUR["st"], (h, ids, w))

    geo = types.SimpleNamespace(buffer_depth=4, peers=[1, 2], prefill_sub_chunk_rows=SUB, seat_of=lambda p: p - 1)
    ex = types.SimpleNamespace(geometry=geo, put_ready=lambda *a: True, place_request_chunk=place)
    rt = types.SimpleNamespace(exchange=ex, _pfo_slot_state=lambda k: "free", _put_stream_for=lambda h, p: streams[p], pfovl=None,
                               deadline_s=1.0, _rec=lambda *a: None, _pfo_next=None, _pfo_coll=None, _pfo_flushing=False,
                               _seat_rows_open=lambda *a, **k: None)      # f38d53b29a: a compact seat's rows are found for the whole range first; neither of these two is one
    sp = types.SimpleNamespace(early=True, placed=0, k_pre=2, bounds=lambda: [(0, SUB), (SUB, SUB)], part_of_chunk=lambda k: part,
                               round_no=1, layer=5, seq=7, plan=types.SimpleNamespace(n_chunks=4), parts=[part], t_put_end=0.0,
                               t_first_collect=0.0)
    rt._pfo_next = sp
    n = wf.FormhpHostRuntime._pfo_flush_body(rt, sp, False)
    assert n == 2 and all(st.tail == 2 for st in streams.values())               # 2 early chunks to each peer
    pf = pfr.get()
    pf.poll()
    assert len(pf._open) == 1 and pf.stats["released"] == 0 and pf.stats["freed"] == 0, pf.stats   # mutant B: released at hold, freed here
    for st in streams.values():
        st.advance(1)                                                               # the device read chunk 0 only
    pf.poll()
    assert pf.stats["freed"] == 0
    wf.FormhpHostRuntime._pfo_window_open(rt, 5, 1, 2 * SUB, sp)                   # the window opens: no early put of the part follows
    assert part.pendfree is None and pf.stats["released"] == 1 and len(pf._open) == 0
    pf.poll()
    assert pf.stats["freed"] == 0                                                   # chunk 1 not read yet on either stream
    streams[1].advance()
    pf.poll()
    assert pf.stats["freed"] == 0                                                   # every stream, not one
    streams[2].advance()
    pf.poll()
    assert pf.stats["freed"] == 1
    part.h_wire = part.ids32 = part.w32 = None
    assert alloc.allocated == 0 and alloc.races == 0


def test_release_never_queries_events_on_a_capturing_thread(fresh):
    """SOLL 2: a finalizer release in the GC of a recording thread queries no event (and, v2, records none: deferred to the next poll)."""
    queries = {"n": 0}

    class _QEv(_Event):
        def query(self):
            queries["n"] += 1
            return super().query()

    pfr._PF = pfr.PendFree(event_factory=_QEv, capturing=lambda: True)
    pf = pfr._PF
    pf._capturing = lambda: False
    alloc = _Alloc()
    st = _Stream("put")
    h = _T(alloc, 64)
    tk = pf.hold((h,), [st], rows=1)
    del h
    pf._capturing = lambda: True
    del tk                                                                          # finalizer while "capturing"
    assert pf.stats["finalized"] == 1 and queries["n"] == 0 and pf.stats.get("poll_skipped_capture") == 1
    pf._capturing = lambda: False
    st.advance()
    pfr.poll_if_queued()
    assert alloc.allocated == 0 and queries["n"] == 1


def _hyb_fakes(monkeypatch, alloc, side):
    from flliper.srt import formhp_capture_gate as cg

    class _Pinned:
        def copy_(self, src, non_blocking=False):
            _put(_CUR["st"], (src,))

    _fake_cuda(monkeypatch)
    monkeypatch.setattr(cg, "pinned_empty", lambda shape, dtype, tag: _Pinned())


def test_pfhyb_begin_holds_the_sources_until_the_side_stream_copied_them(fresh, monkeypatch):
    """SOLL 1 (230bq: 5 passes with pfhyb drops kept h_wire record_stream'd -> parked to the pass end): begin() reads cpu_slots / cpu_w /
    h_wire on the side stream by three copies; they are held (no record_stream) and freed only after the side stream ran the copies."""
    from flliper.srt.layers.moe import formhp_pfhyb as hy

    alloc = _Alloc()
    side = _waitable(_Stream("side"))
    _hyb_fakes(monkeypatch, alloc, side)
    io = hy.ResidualIO()
    io._stream = side
    slots, w, hw = _DevT(alloc, 100), _DevT(alloc, 100), _DevT(alloc, 5120)
    handle = io.begin(slots, w, hw)
    assert handle[0] == "cuda" and side.tail == 3
    assert not slots.info["uses"] and not hw.info["uses"]                          # no record_stream: nothing parked under the pool route
    del slots, w, hw
    pf = pfr.get()
    pf.poll()
    assert alloc.allocated == 5320 and alloc.races == 0                             # the copies are queued, not run
    side.advance()
    pf.poll()
    assert alloc.allocated == 0 and alloc.races == 0
    assert pf.stats["released"] == 1


def test_pfhyb_begin_switched_off_keeps_record_stream(fresh, monkeypatch):
    from flliper.srt.layers.moe import formhp_pfhyb as hy

    monkeypatch.setenv("FLLIPER_FORMHP_PENDFREE", "0")
    alloc = _Alloc()
    side = _waitable(_Stream("side"))
    _hyb_fakes(monkeypatch, alloc, side)
    io = hy.ResidualIO()
    io._stream = side
    hw = _DevT(alloc, 5120)
    io.begin(_DevT(alloc, 1), _DevT(alloc, 1), hw)
    assert side in hw.info["uses"]


def test_a_drop_released_ticket_frees_after_the_consumer_passed_the_drop(fresh):
    """SOLL 1 (pfhyb upload): the compact partial's part / tok are read on cur until the partial is dropped -- its ticket (on_drop) records
    the event on cur at the drop, the moment record_stream's event would be recorded."""
    alloc = _Alloc()
    cur = _Stream("cur")
    p, i = _T(alloc, 4000), _T(alloc, 80)
    owner = types.SimpleNamespace()
    owner.pendfree = pfr.hold((p, i), (cur,), rows=0, on_drop=True)
    _put(cur, (p, i))                                                               # add_into on cur
    del p, i
    del owner                                                                       # the window drops the partial
    pf = pfr.get()
    assert pf.stats.get("dropped") == 1 and pf.stats["finalized"] == 0
    assert alloc.allocated == 4080
    cur.advance()
    pf.poll()
    assert alloc.allocated == 0 and alloc.races == 0


def test_pfhyb_upload_holds_on_cur_with_a_drop_ticket():
    from flliper.srt.layers.moe import formhp_pfhyb as hy

    src = inspect.getsource(hy)
    assert "pend_tk = _pendfree.hold((p_dev, i_dev), (cur,), rows=0, on_drop=True)" in src and "cp.pendfree = pend_tk" in src
    assert "pend_tk = _pendfree.hold((cpu_slots, cpu_w, h_wire), (side,), rows=0)" in src


class _HostSrc:
    """A host-side CPU part / token list for ResidualIO.upload: ``.to(dtype)`` / ``.contiguous()`` / ``.pin_memory()`` stay host-side, the
    ``.to(device, non_blocking=True)`` upload makes the DEVICE tensor (a block of the allocator double)."""

    def __init__(self, alloc, nbytes):
        self.alloc, self.nbytes = alloc, int(nbytes)

    def to(self, *a, **k):
        if k.get("non_blocking"):
            return _DevT(self.alloc, self.nbytes)
        return self

    is_cuda = False

    def is_pinned(self):
        return True

    def contiguous(self):
        return self

    def pin_memory(self):
        return self


def _upload_fakes(monkeypatch, cur):
    import torch

    _fake_cuda(monkeypatch)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a, **k: cur)


def test_pfhyb_upload_ticket_stays_open_while_the_compact_partial_lives(fresh, monkeypatch):
    """MUSS (review mutant U: ``_pendfree.release(pend_tk)`` right after ``cp.pendfree = pend_tk`` in upload -- survived every pendfree / pfhyb
    file): the REAL ResidualIO.upload hands out a CompactPartial whose part / tok are read on cur by the window's adds; the ticket stays OPEN
    (nothing released, nothing freed) while the partial lives, and frees only after cur passed the reads queued before the drop."""
    from flliper.srt.layers.moe import formhp_pfhyb as hy

    alloc = _Alloc()
    cur = _waitable(_Stream("cur"))
    side = _waitable(_Stream("side"))
    _upload_fakes(monkeypatch, cur)
    io = hy.ResidualIO()
    io._stream = side
    cp = io.upload(_HostSrc(alloc, 4096), _HostSrc(alloc, 64), 128, 8, "cuda:0")
    assert isinstance(cp, hy.CompactPartial) and cp.pendfree is not None
    assert not cp.part.info["uses"] and not cp.tok.info["uses"]                    # no record_stream (nothing parked under the route)
    pf = pfr.get()
    assert len(pf._open) == 1 and pf.stats["released"] == 0 and pf.stats.get("dropped", 0) == 0   # mutant U: released at upload
    _put(cur, (cp.part, cp.tok))                                                    # range_added / add_into on cur
    cur.advance()                                                                   # even with the device past these reads ...
    pf.poll()
    assert len(pf._open) == 1 and pf.stats["freed"] == 0                            # ... the partial still lives: held
    _put(cur, (cp.part, cp.tok))                                                    # a later add of the same partial
    del cp                                                                          # the window drops the partial
    assert pf.stats.get("dropped") == 1 and len(pf._open) == 0
    pf.poll()
    assert alloc.allocated == 4160                                                  # cur has not run the last add yet
    cur.advance()
    pf.poll()
    assert alloc.allocated == 0 and alloc.races == 0


def test_a_release_inside_a_capture_records_its_events_only_after_it(fresh):
    """SOLL (cycle-GC corner, v2): a drop released on a recording thread records NO event there (it could land in the graph and a never
    recorded event answers query() True); the next poll outside the capture records it -- later, never earlier -- and frees only after the
    stream passed it."""
    pf = pfr.get()
    cap = {"on": False}
    pf._capturing = lambda: cap["on"]
    recorded = []
    real = pf._event

    def ev(st):
        recorded.append(st.tail)
        return real(st)

    pf._event = ev
    alloc = _Alloc()
    cur = _Stream("cur")
    p = _T(alloc, 512)
    owner = types.SimpleNamespace(pendfree=pfr.hold((p,), (cur,), rows=0, on_drop=True))
    _put(cur, (p,))
    del p
    cap["on"] = True
    del owner                                                                       # the GC of a recording thread drops it
    assert recorded == [] and pf.stats.get("record_deferred_capture") == 1
    pf.poll()                                                                       # still capturing: kept, not recorded, not freed
    assert recorded == [] and alloc.allocated == 512
    cap["on"] = False
    cur.enqueue()                                                                   # more work on cur after the capture
    pf.poll()                                                                       # outside: recorded NOW (behind every queued read)
    assert recorded == [cur.tail] and alloc.allocated == 512
    cur.advance()
    pf.poll()
    assert alloc.allocated == 0 and alloc.races == 0


# pfchunk-1109: release(poll="head") stops at the first entry the streams have not passed (one event query in the steady state, not one per queued
# entry); poll="none" does not poll; the default stays the full poll. Never frees earlier than the full poll, only later.
def test_release_poll_head_stops_at_the_first_pending_entry_and_the_default_polls_everything(fresh):
    alloc = _Alloc()
    s = _Stream("a")
    queries = []

    class _CountEv(_Event):
        def query(self):
            queries.append(1)
            return super().query()

    fresh._event = _CountEv
    tks = []
    for _ in range(6):
        h = _T(alloc, 1024)
        tk = pfr.hold((h,), [s], rows=1)
        _put(s, (h,))
        del h
        tk.release(poll="none")                      # queued, not polled (the event stands at this put)
        tks.append(tk)
    assert len(queries) == 0 and alloc.allocated == 6 * 1024
    s.advance(2)                                     # the device passed the first two entries
    h = _T(alloc, 1024)
    tk = pfr.hold((h,), [s], rows=1)
    _put(s, (h,))
    del h
    queries.clear()
    tk.release(poll="head")
    # 2 entries done (2 queries) + the third pending (1 query) -- the four behind it are not asked
    assert len(queries) == 3 and alloc.allocated == 5 * 1024, (len(queries), alloc.allocated)
    assert fresh.stats["head_polls"] == 1
    queries.clear()
    pfr.get().poll()                                 # the full poll asks every queued entry until its own first pending event
    assert len(queries) == 5 and alloc.races == 0, len(queries)


# review pfchunk-1109 A2: poll_head with two streams. The head waits on stream B, an entry behind it on stream A is done: the head poll frees nothing
# (later, never earlier), the full poll frees A. A head released under a capture (events None) ends the head poll without a query.
def test_poll_head_with_two_streams_frees_nothing_behind_a_pending_head_and_the_full_poll_does(fresh):
    alloc = _Alloc()
    sa, sb = _Stream("a"), _Stream("b")
    hb, ha = _T(alloc, 2048), _T(alloc, 1024)
    tkb = pfr.hold((hb,), [sb], rows=1)
    _put(sb, (hb,))
    tka = pfr.hold((ha,), [sa], rows=1)
    _put(sa, (ha,))
    del hb, ha
    tkb.release(poll="none")      # the head: stream B has not reached it
    tka.release(poll="none")
    sa.advance()                  # A passed its entry, B did not
    assert pfr.get().poll_head() == 0 and alloc.allocated == 3072
    assert pfr.get().stats["head_polls"] == 1
    assert pfr.get().poll() == 1024 and alloc.allocated == 2048 and alloc.races == 0   # the full poll frees A's entry behind the pending head
    sb.advance()
    assert pfr.get().poll_head() == 2048 and alloc.allocated == 0


def test_poll_head_stops_at_a_head_released_under_a_capture_and_records_it_after_it(fresh):
    alloc = _Alloc()
    s = _Stream("a")
    state = {"cap": True}
    fresh._capturing = lambda: state["cap"]
    h = _T(alloc, 1024)
    state["cap"] = False
    tk = pfr.hold((h,), [s], rows=1)
    _put(s, (h,))
    del h
    state["cap"] = True
    tk.release(poll="none")                          # released while a capture runs: events are deferred (None)
    assert fresh._queue[0].events is None
    assert pfr.get().poll_head() == 0 and fresh._queue[0].events is None   # still capturing: break, nothing recorded, nothing queried
    state["cap"] = False
    assert pfr.get().poll_head() == 0 and fresh._queue[0].events is not None   # recorded now (after the capture) -- at the stream's tail, not yet passed
    s.advance()
    assert pfr.get().poll_head() == 1024 and alloc.allocated == 0
