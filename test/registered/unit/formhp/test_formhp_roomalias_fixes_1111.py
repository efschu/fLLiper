# SPDX-License-Identifier: Apache-2.0
"""formhp-roomalias-1111 fixes (review B2-B6 + A7 on the room alias), pure host, no CUDA.

Pinned (the .so is built from formhp_peer_rows.ALLOC_SRC with gcc under the alias' own name, like the alloc file; the fake
torch / fake alias modules follow the patterns of test_formhp_roomalias_pfpool_1111.py and test_formhp_roomalias_chunkfit_1111.py):
  (a) fhpr_remove / RoomAlias.remove: a cut over a registered range WITHOUT a live block -> 0 and total sinks; a LIVE block
      cutting the area -> EBUSY (16) and NOTHING changed; a live block OUTSIDE the cut area -> 0 (the gain over the
      all-or-nothing reset); a middle cut SPLITS the range into its two sides (a 3-MiB block lands on the right side); a cut
      that reaches past the registered parts removes just those parts, rc 0; called DIRECTLY on the lib (no wrapper pre-check),
      fhpr_remove itself answers 16 with the table untouched when a live block cuts the area, and 0 when it sits outside.
  (b) fhpr_free_usable / usable_bytes: two free gaps 4 MiB + 40 MiB, minblock 16 MiB -> only the 40; the minblock default is
      fhpr_maxreq (kept across frees); maxreq 0 -> the 64 MiB default.
  (c) B2: one kept PLAIN pool -> active_pool_is_alias False -> chunk_fit._alias_free_bytes() == 0 although the alias ledger
      reports free bytes; all-alias kept pools -> True; no kept pool -> the alias' registered bytes decide; drop_plain_kept_pools
      releases only while NO pass runs; _new_pool marks every pool's ART (pool_kinds).
  (d) B3: usable counts WHOLE gaps only -- three 8-MiB-shaped holes at maxreq 100 MiB count 0 while total-minus-live says 24 MiB;
      chunk_fit reads the usable figure.
  (e) B4: the hh.measure call of _haus_ask gets live_free_mib = driver-free + the unused alias hold, and _vm.abgleich the SAME
      figure (a fake household + a fake mapper that record their arguments).
  (f) B6: fence_wait waits on every recorded pass-end event (synchronize called), empties the list, False on timeout, True when
      empty; _fence_note records on the CURRENT stream and keeps at most FENCE_KEEP entries; the REAL route exits
      (_stream_routed / _routed over a fake torch with the stream API trio) put that event in _FENCE and call record() with the
      current stream -- without the finally's note the list stays empty and the test is red.
  (g) B5: note_event bumps the epoch; with ArenaRows.alias_return_blocked() True (fake arena) the give-back pre-estimate does NOT
      count the held cells' return for free (it is shortened by the returning bytes); no method -> unchanged.
"""
from __future__ import annotations

import ctypes
import os
import threading
import sys
import time
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=60, suite="stage-a-test-cpu")

from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
from flliper.srt import formhp_pfpool as pp  # noqa: E402
from flliper.srt import formhp_room_alias as ra  # noqa: E402
from flliper.srt import formhp_vram_mapper as vm  # noqa: E402

MIB = 1 << 20


@pytest.fixture(autouse=True)
def _first_fit(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_ROOM_ALIAS_TOPDOWN", "0")   # formhp-alias-busy-1112: this file pins the FIRST-FIT-from-the-bottom placement (the bisect form); the top-down default is in test_formhp_alias_busy_1112


def _alias(tmp_path):
    """Build the .so into tmp_path (its own cache dir -> its own C statics per test) and wrap it in a RoomAlias."""
    path, how = ra.build_allocator(str(tmp_path))
    assert path is not None, how
    return ra.RoomAlias(path)


def _buf(nbytes):
    b = ctypes.create_string_buffer(nbytes)
    base = ctypes.cast(b, ctypes.c_void_p).value
    return b, (base + 511) & ~511  # the C up() aligns every range start to 512


def _alias_module(monkeypatch, *, enabled=True, total=4096, free_mib=700, usable_mib=700):
    """The alias ledger as a fake module (bound in sys.modules AND on the package: ``from flliper.srt import name`` reads the
    parent attribute first when an earlier file already imported the real module)."""
    mod = types.ModuleType("flliper.srt.formhp_room_alias")
    mod.enabled = lambda: bool(enabled)
    mod.total_bytes = lambda: int(total)
    mod.free_bytes = lambda: int(free_mib * MIB)
    mod.usable_bytes = lambda minblock=None: int(usable_mib * MIB)
    monkeypatch.setitem(sys.modules, "flliper.srt.formhp_room_alias", mod)
    pkg = sys.modules.get("flliper.srt")
    if pkg is not None:
        monkeypatch.setattr(pkg, "formhp_room_alias", mod, raising=False)
    return mod


# ----------------------------------------------------------------------------- (a) fhpr_remove -------------------------------------------------
def test_remove_cuts_splits_and_answers_busy(tmp_path):
    buf, a0 = _buf(16 * MIB)
    a = _alias(tmp_path)
    assert a.set_ranges([(a0, 8 * MIB)]) == 0
    assert a.total_bytes() == 8 * MIB
    p = a.lib.fhpr_malloc(1 * MIB, 0, None)  # live block [a0, a0+1M)
    assert a.remove([(a0, 2 * MIB)]) == ra.EBUSY == 16  # the block cuts the area: busy
    assert a.total_bytes() == 8 * MIB                   # NOTHING changed while busy
    a.lib.fhpr_free(p, 1 * MIB, 0, None)
    assert a.remove([(a0 + 2 * MIB, 2 * MIB)]) == 0     # middle cut, no live block: ok
    assert a.total_bytes() == 6 * MIB                   # the range lost exactly the cut 2 MiB
    assert a.lib.fhpr_malloc(3 * MIB, 0, None) == a0 + 4 * MIB  # the RIGHT side carries it: the range really split
    assert a.live_blocks() == 1


def test_remove_outside_and_past_the_registered_parts(tmp_path):
    buf, a0 = _buf(16 * MIB)
    a = _alias(tmp_path)
    assert a.set_ranges([(a0, 12 * MIB)]) == 0
    assert a.lib.fhpr_malloc(2 * MIB, 0, None) == a0  # live block [a0, a0+2M) OUTSIDE the later cut
    assert a.remove([(a0 + 4 * MIB, 1 * MIB)]) == 0   # the live block does not cut this area -> remove proceeds
    assert a.total_bytes() == 11 * MIB and a.live_blocks() == 1
    assert a.remove([(a0 + 10 * MIB, 4 * MIB)]) == 0  # reaches past the registered end: remove JUST the registered part
    # registered parts now: [0,4) + [5,12); the cut [10,14) meets them only over [10,12) -> exactly 2 MiB go, rc stays 0
    assert a.total_bytes() == 9 * MIB


# ----------------------------------------------------------------------------- (b) fhpr_free_usable --------------------------------------------
def test_free_usable_counts_only_whole_gaps_and_the_maxreq_default(tmp_path):
    buf, a0 = _buf(52 * MIB)
    a = _alias(tmp_path)
    assert a.set_ranges([(a0, 52 * MIB)]) == 0
    p1 = a.lib.fhpr_malloc(4 * MIB, 0, None)    # [0,4)
    p2 = a.lib.fhpr_malloc(40 * MIB, 0, None)   # [4,44)
    p3 = a.lib.fhpr_malloc(4 * MIB, 0, None)    # [44,48)
    assert (p1, p2, p3) == (a0, a0 + 4 * MIB, a0 + 44 * MIB)
    a.lib.fhpr_free(p2, 40 * MIB, 0, None)      # holes: [4,44) = 40 MiB and the tail [48,52) = 4 MiB
    assert int(a.lib.fhpr_free_usable(16 * MIB)) == 40 * MIB  # only the WHOLE 40-MiB gap reaches 16 MiB
    assert int(a.lib.fhpr_free_usable(4 * MIB)) == 44 * MIB   # both gaps when both clear 4 MiB
    assert a.maxreq_bytes() == 40 * MIB                        # fhpr_maxreq: the largest SINGLE request kept across the frees
    assert a.usable_bytes() == 40 * MIB                        # minblock default = maxreq
    assert a.usable_bytes(41 * MIB) == 0                       # nothing clears 41 MiB


def test_usable_default_is_64_mib_without_a_request(tmp_path):
    buf, a0 = _buf(8 * MIB)
    a = _alias(tmp_path)
    assert a.set_ranges([(a0, 8 * MIB)]) == 0
    assert a.maxreq_bytes() == 0                               # no request yet
    assert a.usable_bytes() == 0                               # default minblock 64 MiB: the 8-MiB gap is too small
    assert a.usable_bytes(1 * MIB) == 8 * MIB                  # explicit minblock counts the whole gap


# ----------------------------------------------------------------------------- (c) B2: pool ARTs and the gate ----------------------------------
def _clean_pools():
    pp._KEPT.clear()
    pp._KIND.clear()
    del pp._FENCE[:]
    pp._FENCE_WAITER["on"] = False   # B2: the single-waiter flag is process state too


def _until(pred, budget=2.0):
    """bounded observation of the helper thread (event-driven finish; no sleeps, no timer in the product path)."""
    t0 = time.monotonic()
    while time.monotonic() - t0 < budget:
        if pred():
            return True
    return False


class _Pool:
    n = 0

    def __init__(self):
        _Pool.n += 1
        self.id = (0, 2000 + _Pool.n)


def _fake_torch():
    return types.SimpleNamespace(cuda=types.SimpleNamespace(MemPool=_Pool, Event=None, current_stream=lambda: None))


def test_new_pool_marks_the_kind_of_every_pool(monkeypatch):
    _clean_pools()
    fake = _fake_torch()
    calls = {"make": 0}
    alias_pool = _Pool()
    mod = types.ModuleType("flliper.srt.formhp_room_alias")
    mod.enabled = lambda: True
    mod.total_bytes = lambda: 4096
    mod.get = lambda create=True: types.SimpleNamespace(make_pool=lambda: (calls.__setitem__("make", calls["make"] + 1), alias_pool)[1])
    monkeypatch.setitem(sys.modules, "flliper.srt.formhp_room_alias", mod)
    pkg = sys.modules.get("flliper.srt")
    if pkg is not None:
        monkeypatch.setattr(pkg, "formhp_room_alias", mod, raising=False)
    pool = pp._new_pool(fake)
    assert pool is alias_pool
    pp._KEPT["pass"] = pool
    assert pp.pool_kinds() == ["alias"]
    assert pp.active_pool_is_alias() is True
    # the stock route marks plain: with the alias off, the next pool is a plain MemPool
    mod.enabled = lambda: False
    stock = pp._new_pool(fake)
    assert isinstance(stock, _Pool) and stock is not alias_pool
    pp._KEPT["host"] = stock
    assert sorted(pp.pool_kinds()) == ["alias", "plain"]
    assert pp.active_pool_is_alias() is False  # one plain kept pool: the pass room does not ride the alias


def test_alias_gate_and_drop_plain(monkeypatch):
    _clean_pools()
    monkeypatch.delenv("FLLIPER_FORMHP_ROOM_ALIAS", raising=False)
    _alias_module(monkeypatch, enabled=True, total=4096, free_mib=700, usable_mib=700)
    # one PLAIN kept pool: the gate says no, CHUNK-FIT counts nothing although the ledger reports bytes
    plain = _Pool()
    pp._KEPT["pass"] = plain
    pp._KIND[id(plain)] = "plain"
    assert pp.active_pool_is_alias() is False
    assert cf._alias_free_bytes() == 0
    # ALL kept pools alias: the gate opens and the usable figure rides along
    pp._KEPT.clear()
    ap = _Pool()
    pp._KEPT["pass"] = ap
    pp._KIND[id(ap)] = "alias"
    assert pp.active_pool_is_alias() is True
    assert cf._alias_free_bytes() == 700 * MIB
    # no kept pool yet: the alias' registered bytes decide (the NEXT pool rides the alias)
    pp._KEPT.clear()
    pp._KIND.clear()
    assert pp.active_pool_is_alias() is True
    # drop_plain_kept_pools: never during a pass, and only plain pools trigger it
    pp._PASS["active"] = True
    pp._KEPT["pass"] = plain
    pp._KIND[id(plain)] = "plain"
    assert pp.drop_plain_kept_pools("t") == 0
    assert plain in pp._KEPT.values()
    pp._PASS["active"] = False
    monkeypatch.setitem(sys.modules, "flliper.srt.formhp_kvstream", types.SimpleNamespace(
        stage_release_all=lambda *a, **k: None, releasable_holder_bytes=lambda: 0, kept_credited_bytes=lambda: 0))
    assert pp.drop_plain_kept_pools("t") >= 0
    assert plain not in pp._KEPT.values()  # the plain pool is gone
    pp._PASS.update(active=False, pools=[], rows=0, stream=0, thread=0)


# ----------------------------------------------------------------------------- (d) B3: usable, not the sum ------------------------------
def test_chunk_fit_counts_usable_gaps_not_the_sum(tmp_path, monkeypatch):
    buf, a0 = _buf(140 * MIB)
    a = _alias(tmp_path)
    assert a.set_ranges([(a0, 140 * MIB)]) == 0
    p_big = a.lib.fhpr_malloc(100 * MIB, 0, None)   # [0,100) stays LIVE
    assert p_big == a0
    p_m1 = a.lib.fhpr_malloc(8 * MIB, 0, None)      # [100,108)
    p_m2 = a.lib.fhpr_malloc(8 * MIB, 0, None)      # [108,116)
    p_m3 = a.lib.fhpr_malloc(8 * MIB, 0, None)      # [116,124)
    assert (p_m1, p_m2, p_m3) == (a0 + 100 * MIB, a0 + 108 * MIB, a0 + 116 * MIB)
    a.lib.fhpr_free(p_m2, 8 * MIB, 0, None)         # hole [108,116) = 8 MiB between two live blocks
    assert a.maxreq_bytes() == 100 * MIB            # a 100-MiB block was the biggest single request
    assert a.free_bytes() == 24 * MIB               # total-minus-live: 8-MiB hole + 16-MiB tail -> "24 MiB free"
    assert a.usable_bytes() == 0                    # B3: NO whole gap reaches 100 MiB -> no new block fits
    monkeypatch.delenv("FLLIPER_FORMHP_ROOM_ALIAS", raising=False)
    monkeypatch.setitem(ra._SINGLETON, "obj", a)     # the module-level readers use the singleton
    pp._KEPT.clear()
    pp._KIND.clear()
    assert ra.total_bytes() == 140 * MIB             # the gate sees registered bytes: the alias is up
    assert cf._alias_free_bytes() == 0               # the usable figure (0), NOT the 24 MiB sum
    monkeypatch.setitem(ra._SINGLETON, "obj", None)


# ----------------------------------------------------------------------------- (e) B4: live_free carries the unused hold ------------------
def test_haus_ask_live_free_includes_the_unused_alias_hold(monkeypatch):
    _clean_pools()
    monkeypatch.delenv("FLLIPER_FORMHP_ROOM_ALIAS", raising=False)
    _alias_module(monkeypatch, enabled=True, total=4096, free_mib=700, usable_mib=700)
    seen = {}
    abg = []
    monkeypatch.setattr(vm, "frei", lambda card=0, why="": 300.0, raising=False)
    monkeypatch.setattr(vm, "abgleich", lambda card=0, why="", *, free_mib=None, now=None: abg.append(float(free_mib)), raising=False)
    hh = types.SimpleNamespace(measure=lambda **kw: seen.update(kw), pass_start=lambda ask: "GRANT")
    arena = types.SimpleNamespace(mapped=lambda k: int(k) * MIB, slots_boot=8, alias_returning_bytes=lambda k: 0)
    ex = types.SimpleNamespace(k=4, arena=arena)
    f = cf.ChunkFit(16384, 64)
    f._avail = 1200 * MIB
    f._haus_move_mib = 4.0
    out = f._haus_ask(hh, ex, held=100 * MIB, need_bytes=50 * MIB, rows=64)
    assert out == "GRANT"
    assert abs(float(seen["live_free_mib"]) - 1000.0) < 0.01, seen.get("live_free_mib")  # driver 300 + unused alias hold 700
    assert abg and abs(abg[0] - 1000.0) < 0.01, abg                                        # the reconcile sees the SAME figure
    # with the alias off the figure stays the plain driver reading
    _alias_module(monkeypatch, enabled=False)
    seen.clear()
    del abg[:]
    f._haus_ask(hh, ex, held=100 * MIB, need_bytes=50 * MIB, rows=64)
    assert abs(float(seen["live_free_mib"]) - 300.0) < 0.01
    assert abg == [300.0]


# ----------------------------------------------------------------------------- (f) B6: the pass-end fence ---------------------------
class _Ev:
    def __init__(self, log, nap=0.0, boom=False):
        self.log, self.nap, self.boom = log, nap, boom

    def synchronize(self):
        self.log.append("sync")
        if self.boom:
            raise RuntimeError("no cuda")
        if self.nap:
            time.sleep(self.nap)


def _record_ev_cls(log):
    """Fake for torch.cuda.Event: like the real class it is CONSTRUCTED WITHOUT ARGUMENTS (``torch.cuda.Event()`` in
    _fence_note), then ``record(stream)`` is called."""

    class _Made:
        def __init__(self):
            self.log = log

        def record(self, stream):
            self.log.append(("record", stream))

    return _Made


def test_fence_note_records_on_the_current_stream_and_caps(monkeypatch):
    _clean_pools()
    log = []
    fake = types.SimpleNamespace(cuda=types.SimpleNamespace(Event=_record_ev_cls(log), current_stream=lambda: "STREAM"))
    monkeypatch.setitem(sys.modules, "torch", fake)
    pp._fence_note()
    assert log == [("record", "STREAM")]
    assert len(pp._FENCE) == 1
    for _ in range(9):
        pp._fence_note()
    assert len(pp._FENCE) == pp.FENCE_KEEP  # max FENCE_KEEP entries, the oldest fall away


def test_fence_wait_refuses_at_once_and_one_waiter_drains(monkeypatch):
    """B2/A2: an OPEN pass-end event refuses the hand-back RIGHT away on the round path (no join); ONE helper thread
    synchronizes it out and wakes through note_event AFTER the synchronization -- finished events leave _FENCE, open ones
    stay until synced."""
    _clean_pools()
    log = []
    ra_fake = types.ModuleType("flliper.srt.formhp_room_alias")
    ra_fake.note_event = lambda why: log.append(("wake", why))
    monkeypatch.setitem(sys.modules, "flliper.srt.formhp_room_alias", ra_fake)
    pkg = sys.modules.get("flliper.srt")
    if pkg is not None:
        monkeypatch.setattr(pkg, "formhp_room_alias", ra_fake, raising=False)
    assert pp.fence_wait(5.0) is True  # no events at all: quiet
    pp._FENCE.extend([_Ev(log), _Ev(log)])
    t0 = time.monotonic()
    assert pp.fence_wait(5.0) is False          # open events: named refusal RIGHT away
    assert time.monotonic() - t0 < 0.05         # the round path never blocks on the join seam
    assert _until(lambda: len(log) >= 3 and pp._FENCE == [] and pp._FENCE_WAITER["on"] is False)
    assert log[:2] == ["sync", "sync"]          # synced out BEFORE the wake, in order
    assert log[2] == ("wake", "fence-quiet")
    assert pp.fence_wait(5.0) is True           # quiet again
    pp._FENCE.append(_Ev(log, boom=True))       # an unreadable event reads as quiet, never an exception
    assert pp.fence_wait(5.0) is False
    assert _until(lambda: pp._FENCE == [] and pp._FENCE_WAITER["on"] is False)
    assert pp.fence_wait(5.0) is True


# ----------------------------------------------------------------------------- (g) B5: the epoch event and the blocked latch ----------
def _route_fakes(log):
    """A torch for the two REAL route context managers: the stream API trio on ``_C``, a non-default current_stream, Event()
    with record(stream) on the CURRENT stream, MemPool, use_mem_pool -- everything :func:`formhp_pfpool._stream_routed` /
    :func:`formhp_pfpool._routed` touch on a host pass, nothing more."""

    class _Pool:
        n = 0

        def __init__(self):
            _Pool.n += 1
            self.id = ("pool", _Pool.n)

    class _Ev:
        def __init__(self):
            self.stream = None

        def record(self, stream):
            self.stream = stream
            log.append(("record", getattr(stream, "cuda_stream", None)))

    class _Ctx:
        def __enter__(self):
            log.append(("ctx_enter",))
            return self

        def __exit__(self, *exc):
            log.append(("ctx_exit",))
            return False

    class _C:
        def _cuda_beginAllocateCurrentStreamToPool(self, dev, pid):
            log.append(("begin", dev, pid))

        def _cuda_endAllocateToPool(self, dev, pid):
            log.append(("end", dev, pid))

        def _cuda_releasePool(self, dev, pid):
            log.append(("release", dev, pid))

    cuda = types.SimpleNamespace(
        MemPool=_Pool, Event=_Ev,
        is_available=lambda: True,
        is_current_stream_capturing=lambda: False,
        current_device=lambda: 0,
        current_stream=lambda: types.SimpleNamespace(cuda_stream=0x77),
        use_mem_pool=lambda pool: _Ctx(),
    )
    return types.SimpleNamespace(cuda=cuda, _C=_C())


def test_the_stream_routed_pass_records_the_fence_on_its_exit(monkeypatch):
    _clean_pools()
    monkeypatch.delenv("FLLIPER_FORMHP_PFPOOL_SHARED", raising=False)
    log = []
    fake = _route_fakes(log)
    monkeypatch.setitem(sys.modules, "torch", fake)
    _alias_module(monkeypatch, enabled=False)  # stock pool route: the fence is about the PASS END, not the pool's ART
    pp._POOL_STREAM["h"] = None
    with pp._stream_routed() as pool:
        assert pool is not None and isinstance(pool, fake.cuda.MemPool)
        assert pp._FENCE == []  # while the pass runs, nothing is recorded yet
    # the finally of the REAL context manager recorded the pass-end event of the CURRENT stream:
    assert len(pp._FENCE) == 1
    assert pp._FENCE[0].stream.cuda_stream == 0x77
    assert ("record", 0x77) in log
    # and the route itself ran (a broken fake would fall into the except and still record -- so check the route too):
    assert ("begin", 0, pool.id) in log and ("end", 0, pool.id) in log and ("release", 0, pool.id) in log
    assert pp._KEPT["pass"] is pool and pp.pool_kinds() == ["plain"]


def test_the_routed_thread_pass_records_the_fence_on_its_exit(monkeypatch):
    _clean_pools()
    log = []
    fake = _route_fakes(log)
    monkeypatch.setitem(sys.modules, "torch", fake)
    _alias_module(monkeypatch, enabled=False)
    with pp._routed("host", key="host") as pool:
        assert pool is not None and pp._KEPT["host"] is pool
        assert pp._FENCE == []
    assert len(pp._FENCE) == 1
    assert pp._FENCE[0].stream.cuda_stream == 0x77
    assert ("record", 0x77) in log
    assert ("ctx_enter",) in log and ("ctx_exit",) in log
    assert pp.pool_kinds() == ["plain"]


def test_fhpr_remove_answers_busy_in_the_c_layer_itself(tmp_path):
    """The EBUSY of fhpr_remove WITHOUT the Python wrapper's fhpr_live_in pre-check: the C layer itself must refuse a cut a
    live block cuts (16, table untouched) and proceed when the block sits outside the area."""
    buf, a0 = _buf(12 * MIB)
    a = _alias(tmp_path)
    lib = a.lib
    lib.fhpr_remove.argtypes = [ctypes.c_size_t, ctypes.c_size_t]
    lib.fhpr_remove.restype = ctypes.c_int
    lib.fhpr_live_in.argtypes = [ctypes.c_size_t, ctypes.c_size_t]
    lib.fhpr_live_in.restype = ctypes.c_int
    assert a.set_ranges([(a0, 12 * MIB)]) == 0
    p = lib.fhpr_malloc(2 * MIB, 0, None)  # live block [a0, a0+2M)
    assert p == a0 and int(lib.fhpr_live_in(a0 + MIB, MIB)) == 1
    assert int(lib.fhpr_remove(a0 + MIB, MIB)) == ra.EBUSY == 16  # the block cuts the area -> busy in C
    assert int(lib.fhpr_total()) == 12 * MIB                      # busy means NOTHING changed, not just the code
    assert int(lib.fhpr_remove(a0 + 4 * MIB, MIB)) == 0           # outside the live block -> the cut runs
    assert int(lib.fhpr_total()) == 11 * MIB                      # only the second cut counts
    assert int(lib.fhpr_blocks()) == 1 and buf


def test_note_event_bumps_the_epoch(monkeypatch):
    ra.reset_for_tests()
    e0 = ra.epoch()
    assert ra.note_event("stage-buffers-freed") is None
    assert ra.epoch() == e0 + 1
    assert ra._EV["why"] == "stage-buffers-freed"


def test_alias_return_blocked_guards_the_pre_estimate(monkeypatch):
    class A:
        def alias_return_blocked(self):
            return True

        def alias_returning_bytes(self, k):
            return 40 * MIB

    ex = types.SimpleNamespace(k=8, arena=A())
    monkeypatch.setitem(sys.modules, "flliper.srt.formhp_kv_elastic", types.SimpleNamespace(installed=lambda: ex))
    assert cf._alias_return_blocked(ex) is True
    # the estimate shortens by the returning bytes -- the held cells do NOT count for free while the latch is busy
    assert cf._alias_est_adjust(100 * MIB, ex) == 60 * MIB
    # a latch that answers False (quiet again): today's untouched estimate
    A.alias_return_blocked = lambda self: False
    assert cf._alias_est_adjust(100 * MIB, ex) == 100 * MIB
    # no arena / no method: like today, the estimate stays untouched and nothing raises
    assert cf._alias_return_blocked(types.SimpleNamespace(k=8, arena=None)) is False
    assert cf._alias_return_blocked(None) is False
    assert cf._alias_return_blocked(types.SimpleNamespace(arena=types.SimpleNamespace())) is False
    assert cf._alias_est_adjust(100 * MIB, types.SimpleNamespace(k=1, arena=None)) == 100 * MIB


# ----------------------------------------------------------------------------- (h) A2: fence_wait is nonblocking first -----------------------
class _QEv:
    """Fake torch.cuda.Event WITH the query seam: query() answers from a list of bools, synchronize() consumes one answer."""

    def __init__(self, answers):
        self.answers = list(answers)
        self.syncs = 0

    def query(self):
        return bool(self.answers[min(self.syncs, len(self.answers) - 1)])

    def synchronize(self):
        self.syncs += 1


def test_a2_query_first_refuses_at_once_and_one_waiter_drains_the_rest():
    """A2 with the query seam: the QUIET event leaves the list unsynchronized; an OPEN one refuses the call right away and
    stays until the single waiter synchronized it out."""
    import threading as _th

    _clean_pools()
    gate = _th.Event()
    ready = _QEv([True])

    class _Stuck(_QEv):
        """An event that is still open across its ``synchronize()``; the gate parks the helper INSIDE that synchronize, so
        the list state right after the refusing call is observed while the waiter provably has not finished its one event
        (the sibling test below uses the same seam). Without the gate the helper -- a real thread -- drains the list in the
        window between the refusal and the assertion, which says nothing about the product."""

        def synchronize(self):
            self.syncs += 1
            gate.wait(2.0)

    stuck = _Stuck([False, False])
    pp._FENCE.extend([ready, stuck])
    assert pp.fence_wait(0.05) is False          # stuck still open: named refusal, no join over the budget
    assert stuck in pp._FENCE and ready not in pp._FENCE   # ONLY the finished event left the list
    assert stuck in pp._FENCE                    # the OPEN one stays until the waiter synced it
    assert _until(lambda: stuck.syncs >= 1)      # the single waiter synchronizes it out
    gate.set()                                   # let the waiter finish its one event
    assert _until(lambda: pp._FENCE == [] and pp._FENCE_WAITER["on"] is False)
    assert pp.fence_wait(5.0) is True            # quiet now: the list drained
    assert ready.syncs == 0                      # the quiet event was never synchronized -- query answered it


def test_a2_double_call_starts_only_one_waiter():
    """B2: while the helper thread runs, further fence_wait calls refuse without starting a second thread."""
    import threading as _th

    _clean_pools()
    gate = _th.Event()
    seen = []

    class _Slow:
        def query(self):
            return False

        def synchronize(self):
            gate.wait(2.0)
            seen.append("sync")

    pp._FENCE.append(_Slow())
    assert pp.fence_wait(5.0) is False           # refused right away, the waiter starts waiting it out
    assert pp.fence_wait(5.0) is False           # second call beside the running one
    assert sum(1 for t in _th.enumerate() if t.name == "pfpool-fence") == 1
    gate.set()
    assert _until(lambda: seen == ["sync"] and pp._FENCE == [] and pp._FENCE_WAITER["on"] is False)


# ----------------------------------------------------------------------------- (i) A5: fhpr_remove_many is one atomic batch ----------
def test_a5_remove_many_cuts_the_whole_batch_or_nothing(tmp_path):
    buf, a0 = _buf(24 * MIB)
    a = _alias(tmp_path)
    lib = a.lib
    lib.fhpr_remove_many.argtypes = [ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t), ctypes.c_int]
    lib.fhpr_remove_many.restype = ctypes.c_int
    assert a.set_ranges([(a0, 4 * MIB), (a0 + 8 * MIB, 4 * MIB)]) == 0     # two ranges, a 4 MiB gap between
    assert a.total_bytes() == 8 * MIB
    p = lib.fhpr_malloc(2 * MIB, 0, None)                                  # live block [a0, a0+2M) in the FIRST range
    assert p == a0
    # one live block cuts ONE piece -> the WHOLE batch refuses, NOTHING is cut (one mutex, census first)
    assert int(lib.fhpr_remove_many((ctypes.c_size_t * 2)(a0 + 1 * MIB, a0 + 9 * MIB),
                                    (ctypes.c_size_t * 2)(1 * MIB, 1 * MIB), 2)) == ra.EBUSY == 16
    assert a.total_bytes() == 8 * MIB                                      # untouched while busy
    lib.fhpr_free(p, 2 * MIB, 0, None)
    assert int(lib.fhpr_remove_many((ctypes.c_size_t * 2)(a0 + 1 * MIB, a0 + 9 * MIB),
                                    (ctypes.c_size_t * 2)(1 * MIB, 1 * MIB), 2)) == 0
    assert a.total_bytes() == 6 * MIB                                      # BOTH pieces left the table together
    assert int(lib.fhpr_malloc(1 * MIB, 0, None)) == a0                    # the first piece's hole carries the next block
    assert buf


# ----------------------------------------------------------------------------- (j) B5(2): holder release kicks the SIDE trim ----
def test_b4_holder_release_marks_the_event_not_a_second_post(monkeypatch):
    """B4: the holder-free marks the EVENT for the latch; the trim itself rides the REAL hand-back request's phase 1 (which
    runs beside the latch since B1) -- a second post would only overwrite its one pending slot."""
    posts, empties = [], []

    def _fake(name, **attrs):
        m = types.ModuleType(name)
        for k, v in attrs.items():
            setattr(m, k, v)
        monkeypatch.setitem(sys.modules, name, m)
        import flliper.srt as pkg
        monkeypatch.setattr(pkg, name.rsplit(".", 1)[-1], m, raising=False)
        return m

    ex = types.SimpleNamespace(arena=types.SimpleNamespace(alias_return_blocked=lambda: True))
    _fake("flliper.srt.formhp_kvstream", stage_release_all=lambda why, keep_credited=False: 7 * MIB)
    _fake("flliper.srt.formhp_handback_side", available=lambda: True, post=lambda req: posts.append(dict(req)),
          starved=lambda: False, take=lambda: None, pending=lambda: False)
    _fake("flliper.srt.formhp_kv_elastic", installed=lambda: ex)
    _fake("torch", cuda=types.SimpleNamespace(empty_cache=lambda: empties.append(1)))
    marks = []
    ra_fake = types.ModuleType("flliper.srt.formhp_room_alias")
    ra_fake.note_event = lambda why: marks.append(why)
    monkeypatch.setitem(sys.modules, "flliper.srt.formhp_room_alias", ra_fake)
    pkg2 = sys.modules.get("flliper.srt")
    if pkg2 is not None:
        monkeypatch.setattr(pkg2, "formhp_room_alias", ra_fake, raising=False)
    # a REAL hand-back request already sits in the side job's one pending slot -- it must stay untouched
    posts.append({"why": "prefill-done"})
    pp._release_stage_buffers("formhp-review6-t", keep_credited=True)
    assert posts == [{"why": "prefill-done"}]              # NO overwrite, NO alias-latch post: phase 1 keeps its request
    assert marks == ["stage-buffers-freed"]                # the holder-free itself still marks the event for the latch
    assert empties == []                                   # the round path stayed quiet (the trim belongs to phase 1)
    # no latch: same -- one event, no extra post
    posts.clear()
    marks.clear()
    ex.arena = types.SimpleNamespace(alias_return_blocked=lambda: False)
    pp._release_stage_buffers("formhp-review6-t")
    assert posts == [] and marks == ["stage-buffers-freed"]
    # nothing freed: the event still rides the note (the epoch is what lifts the latch), no post either way
    posts.clear()
    marks.clear()
    sys.modules["flliper.srt.formhp_kvstream"].stage_release_all = lambda why, keep_credited=False: 0
    ex.arena = types.SimpleNamespace(alias_return_blocked=lambda: True)
    pp._release_stage_buffers("formhp-review6-t")
    assert posts == []


# ----------------------------------------------------------------------------- (k) A1: the busy latch skips the give-back ------
def test_a1_a_busy_latch_skips_only_the_map_back(monkeypatch):
    """B1 (review 1112): beside a busy latch ONLY the map-back is skipped -- phase 1 (the lend's pool release + the cache
    trim) runs exactly like without the latch; the trim is what MOVES the epoch that lifts the latch."""
    from test_formhp_alloccache_1028 import _card as _ac

    f, ex, calls, _gc = _ac(monkeypatch, free0_mib=2769, held_mib=3036, gc_before_mib=1314, gc_after_mib=660, resident_mib=700)
    f._room_retry_t = 0.0
    ex.arena = types.SimpleNamespace(alias_return_blocked=lambda: True)
    gb = []
    orig = ex.give_back_fit
    ex.give_back_fit = lambda want, budget: (gb.append(1), orig(want, budget))[1]
    rel = []
    monkeypatch.setattr(pp, "release", lambda why: rel.append(why), raising=False)
    held0 = int(ex.transient)
    f.room(16384, 0, decode_live=False, long_queued=False)
    assert calls["empty"] >= 1                             # phase 1 ran: the cache trim, like without the latch
    assert rel == ["prefill-done"]                         # the lend's kept pools went with it (cause in _PFREL_CAUSES)
    assert gb == []                                        # map-back skipped THIS decision: no budget, no fit
    assert int(ex.transient) == held0                      # the held cells stay until the epoch moved
    f._room_retry_t = 0.0
    ex.arena.alias_return_blocked = lambda: False          # quiet again (the epoch moved): the map-back runs as before
    f.room(16384, 0, decode_live=False, long_queued=False)
    assert gb and calls["empty"] >= 1 and int(ex.transient) < held0


# ----------------------------------------------------------------------------- (l) A3: a busy alias skips the PARTIAL retry --
class _DoneFut:
    def __init__(self, res):
        self._res = res

    def done(self):
        return True

    def result(self):
        return self._res


def _retry_ns(arena, calls):
    ch = types.SimpleNamespace(direction="shrink", arena_mib=0.0, parts={}, note="", ms=0.0)
    ns = types.SimpleNamespace(
        arena=arena, k=3, kv=None, gdn=None, tokens=1000, store=None, transient=0, room_owed=False,
        counters={"mapup_refused": 0}, surplus={"refused": 0, "refused_on_map": 0},
        _k_cache=types.SimpleNamespace(clear=lambda: None), _ceil_retry=0, _rcf_seen=0, _pipe=None,
        mapup_busy=lambda: None, want_fill=lambda *_: None, fill_free=lambda: None, _done=lambda *_: None,
        _fill_settle=lambda *_: None, _ahead_line=lambda *_: None, _mapup_want_fill=lambda *_a: None,
        _shrink_mapup_async=lambda toks, kk, *a: calls.append((int(toks), int(kk))),
        _refused_mapup_partial=lambda m: (5, 1, 1, 0.0))
    ns._mapup = {"k_to": 6, "tokens_to": 1000, "fut": _DoneFut((ke_rc(), 1.0, 1.0)), "t_submit": 0.0, "ch": ch,
                 "a0": 300, "pipe": None, "ceiling_from": None}
    return ns


def ke_rc():
    from flliper.srt import formhp_kv_elastic as _k

    return _k.ROOM_REFUSED_RC


def _retry_arena(alias_mod_attrs):
    import flliper.srt as pkg
    from flliper.srt import formhp_kv_elastic as _k
    holder = {"added": [], "removed": [], "busy": alias_mod_attrs["busy"]}

    class Alias:
        def remove(self, ranges):
            holder["removed"].append([tuple(r) for r in ranges])
            return 0 if not holder["busy"] else ra.EBUSY

        def add(self, ranges):
            holder["added"].append([tuple(r) for r in ranges])
            return 0

        def maxreq_bytes(self):
            return 0

    alias = Alias()
    am = types.ModuleType("flliper.srt.formhp_room_alias")
    am.enabled = lambda: True
    am.get = lambda create=True: alias
    am.epoch = lambda: 0
    pm = types.ModuleType("flliper.srt.formhp_pfpool")
    pm.fence_wait = lambda timeout_s=5.0: True
    pm.release = lambda why: 0
    pm.drop_plain_kept_pools = lambda why: 0
    pm.kept_free_bytes = lambda: 0

    class _Q:
        def __init__(self):
            self.calls = []

        def set_spans(self, ptr, spans, now):
            self.calls.append((int(ptr), tuple(tuple(s) for s in spans)))
            return 0

    return holder, am, pm, _Q(), _k, pkg


def test_a3_busy_alias_skips_the_partial_retry_and_names_it(monkeypatch):
    holder, am, pm, spans, _k, pkg = _retry_arena({"busy": True})
    monkeypatch.setitem(sys.modules, "flliper.srt.formhp_room_alias", am)
    monkeypatch.setattr(pkg, "formhp_room_alias", am, raising=False)
    monkeypatch.setitem(sys.modules, "flliper.srt.formhp_pfpool", pm)
    monkeypatch.setattr(pkg, "formhp_pfpool", pm, raising=False)
    arena = _k.ArenaRows([_k._RowTensor(0, "w13", 0x1000, V_Geom(), True)], 6, 100, spans)
    arena.rows_on = 3
    arena._alias_hold = {0x1000: ((300, 600),)}
    calls = []
    ns = _retry_ns(arena, calls)
    assert _k.HostKvElastic.mapup_finish(ns, fill=False) is None
    assert calls == []                                        # refused -> NO re-submission this round
    assert pp_marked_busy(ke_stats())
    # quiet alias again: the retry goes out after the epoch moved (fresh arena: no stale latch)
    holder["busy"] = False
    arena2 = _k.ArenaRows([_k._RowTensor(0, "w13", 0x1000, V_Geom(), True)], 6, 100, spans)
    arena2.rows_on = 3
    arena2._alias_hold = {0x1000: ((300, 600),)}
    calls2 = []
    ns2 = _retry_ns(arena2, calls2)
    assert _k.HostKvElastic.mapup_finish(ns2, fill=False) is None
    assert calls2 == [(1000, 5)]                              # the retry ran, quieted for level 5
    assert holder["removed"][-1] == [(0x1000 + 300, 200)]     # level 5 covers the area (300,500) again


def ke_stats():
    from flliper.srt import formhp_kv_elastic as _k

    return _k.MAPUP_STATS


def pp_marked_busy(st):
    return int(st.get("alias_busy", 0)) >= 1


def V_Geom():
    from flliper.srt.pdflip import d_seat_vram as _v

    return _v.RowTensorGeom("L0.w13", 6, 6, 100, 600)
