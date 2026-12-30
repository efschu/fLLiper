"""formhp-auditfence-1126 (277): the live audit's pick reads a 5090 arena slot under the fence ``ArenaRows.set_rows`` holds while it takes rows.

Z1D64 (470320cf92): "Fatal Python error: Segmentation fault" in a native thread, the live audit's thread inside the swap engine's
"h2c_gather" of one 5090 slot, in the second of a room lend's unmap. The audit discarded a RESULT a map edit overtook; its READ was fenced by
nothing. Read from the code and the log's timing, not proven at the device (one fault in 160 D logs)."""
from __future__ import annotations

import inspect
import os
import sys
import threading
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import pytest  # noqa: E402

from flliper.srt import formhp_kv_elastic as KE  # noqa: E402
from flliper.srt.layers.moe import formhp_live_audit as LA  # noqa: E402


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv(KE.ARENA_TAKE_FENCE_ENV, raising=False)
    for k in KE.TAKE_FENCE_STATS:
        monkeypatch.setitem(KE.TAKE_FENCE_STATS, k, 0)
    assert not KE.ARENA_TAKE_LOCK.locked()
    yield
    assert not KE.ARENA_TAKE_LOCK.locked(), "a test left the fence held"


def test_277_a_taking_set_rows_holds_the_fence_and_a_reader_waits_or_skips():
    with KE.arena_take_fence(False) as held:                       # a map-up takes nothing: no fence
        assert held is False and not KE.ARENA_TAKE_LOCK.locked()
    with KE.arena_take_fence(True) as held:
        assert held is True and KE.ARENA_TAKE_LOCK.locked()
        with KE.arena_read_fence(0.01) as ok:                       # a reader's pick while rows go: it does not read
            assert ok is False
    with KE.arena_read_fence(0.01) as ok:
        assert ok is True and KE.ARENA_TAKE_LOCK.locked()
    assert KE.TAKE_FENCE_STATS["takes"] == 1 and KE.TAKE_FENCE_STATS["waited"] == 0


def test_277_the_take_waits_for_a_pick_in_flight_and_never_hangs_the_scheduler_thread(monkeypatch):
    lines = []
    monkeypatch.setattr(KE.logger, "warning", lambda fmt, *a: lines.append(fmt % a))
    go, done = threading.Event(), threading.Event()

    def pick():
        with KE.arena_read_fence(1.0) as ok:
            assert ok
            go.set()
            done.wait(2.0)

    th = threading.Thread(target=pick)
    th.start()
    assert go.wait(2.0)
    threading.Timer(0.05, done.set).start()                       # the pick ends 50 ms later: the take waits for exactly that
    with KE.arena_take_fence(True) as held:
        assert held is True and done.is_set()
    th.join(2.0)
    assert KE.TAKE_FENCE_STATS["waited"] == 1 and KE.TAKE_FENCE_STATS["unfenced"] == 0 and KE.TAKE_FENCE_STATS["wait_ms_max"] >= 30.0
    # a reader that does not let go: named, the take goes on as before (counted) -- never a hang
    monkeypatch.setattr(KE, "ARENA_TAKE_WAIT_S", 0.05)
    KE.ARENA_TAKE_LOCK.acquire()
    try:
        with KE.arena_take_fence(True) as held:
            assert held is False
    finally:
        KE.ARENA_TAKE_LOCK.release()
    assert KE.TAKE_FENCE_STATS["unfenced"] == 1 and len(lines) == 1 and "UNFENCED" in lines[0] and KE.ARENA_TAKE_FENCE_ENV in lines[0]


def test_277_the_switch_off_is_the_form_before(monkeypatch):
    monkeypatch.setenv(KE.ARENA_TAKE_FENCE_ENV, "0")
    with KE.arena_take_fence(True) as held:
        assert held is False and not KE.ARENA_TAKE_LOCK.locked()
    KE.ARENA_TAKE_LOCK.acquire()
    try:
        with KE.arena_read_fence(0.0) as ok:
            assert ok is True                                       # reads as before, whatever holds the lock
    finally:
        KE.ARENA_TAKE_LOCK.release()
    assert KE.TAKE_FENCE_STATS["takes"] == 0


def test_277_set_rows_fences_from_the_device_fence_to_the_last_page():
    src = inspect.getsource(KE.ArenaRows.set_rows)
    i = src.index("with arena_take_fence(bool(taking)):")
    assert i < src.index("hook(int(k))") < src.index("ArenaRows.apply_plans(self, k)") < src.index("ArenaRows.commit_rows(self, k)")
    for inside in ("hook(int(k))", "ArenaRows.apply_plans(self, k)", "ArenaRows.commit_rows(self, k)"):
        line = next(x for x in src.split("\n") if inside in x)
        assert line.startswith(" " * 12), inside                   # inside the with block


def _audit(monkeypatch, version_of):
    a = LA.LiveAudit.__new__(LA.LiveAudit)
    a.drv = types.SimpleNamespace(mover=None, live_map=types.SimpleNamespace(version=7))
    a._stream, a.audits, a.seen, a.last = None, 0, {}, None
    monkeypatch.setattr(LA, "tiers_of", lambda drv: (("host", 0),))
    monkeypatch.setattr(LA, "_fe", lambda: None)
    monkeypatch.setitem(sys.modules, "flliper.srt.layers.moe.formhp_nan_response", types.SimpleNamespace(confirmed=lambda *a_, **k: None))
    seen = []

    def compare(t, l, e, home):
        seen.append((l, e, home, KE.ARENA_TAKE_LOCK.locked()))
        version_of(a, len(seen))
        return "equal", ""

    a._compare = compare
    return a, seen


def test_277_a_pick_reads_under_the_fence_and_a_moved_map_ends_the_audit(monkeypatch):
    picks = [("host", 0, 3, 10 + i, 80 + i) for i in range(5)]

    def moves_after_two(a, n):
        if n == 2:
            a.drv.live_map.version = 8                              # a room lend edited the map (its unmap follows)

    a, seen = _audit(monkeypatch, moves_after_two)
    a._run(picks, 7)
    assert [s[1] for s in seen] == [10, 11], "no read behind the map edit: the homes of the picks may be going"
    assert all(s[3] for s in seen), "every read under the fence"
    assert a.last["map_moved"] is True and a.last["res"]["host"] == {"checked": 2, "differ": 0, "skipped": 1}
    assert a.moved_stops == 1
    # a map that stands: every pick is read
    a, seen = _audit(monkeypatch, lambda a_, n: None)
    a._run(picks, 7)
    assert len(seen) == 5 and a.last["map_moved"] is False and a.last["res"]["host"]["checked"] == 5


def test_277_a_pick_that_meets_a_take_does_not_read(monkeypatch):
    picks = [("host", 0, 3, 10, 80)]
    a, seen = _audit(monkeypatch, lambda a_, n: None)
    real = KE.arena_read_fence
    monkeypatch.setattr(KE, "arena_read_fence", lambda wait_s=2.0: real(0.01))
    KE.ARENA_TAKE_LOCK.acquire()                                   # set_rows is taking rows
    try:
        a._run(picks, 7)
    finally:
        KE.ARENA_TAKE_LOCK.release()
    assert seen == [] and a.last["res"]["host"] == {"checked": 0, "differ": 0, "skipped": 1} and a.fence_skips == 1


# -- formhp-auditrows-1126 (278): no audit of live homes while a layer-bound episode holds rows ------------------------------------------------
from flliper.srt import formhp_pf2b_lbswap as LS  # noqa: E402


@pytest.fixture()
def _lb(monkeypatch):
    monkeypatch.setattr(LS, "OUT", [])
    monkeypatch.setitem(LS._PLACING, "n", 0)
    monkeypatch.setitem(LS._PLACING, "gen", 0)
    for k in LS.READERS_CLEAR_STATS:
        monkeypatch.setitem(LS.READERS_CLEAR_STATS, k, 0)
    yield LS


def _swap(body):
    s = LS.LayerSwap.__new__(LS.LayerSwap)
    s.placed = s.begun = False
    s.episode = 51
    s._place_begin_rows = body
    return s


def test_278_rows_are_foreign_from_the_placements_begin_to_the_put_backs_end(_lb):
    assert LS.rows_foreign() is False and LA.rows_foreign() is False and LA.placements_begun() == 0
    seen = []

    def body():
        seen.append((LS.rows_foreign(), LA.rows_foreign(), LS.placements_begun(), KE.ARENA_TAKE_LOCK.locked()))
        LS.OUT.append("the swap")                                   # the ROWS LEND was acked: the swap is out

    _swap(body).place_begin()
    assert seen == [(True, True, 1, False)], "foreign BEFORE the first row is lent; the readers' fence was taken and given back"
    assert LS._PLACING["n"] == 0 and LS.rows_foreign() is True, "out: foreign until the put-back"
    LS.OUT.clear()
    assert LS.rows_foreign() is False and LA.placements_begun() == 1
    # a placement that is refused leaves nothing behind
    def refused():
        raise LS.LayerSwapRefused("ROWS LEND refused")

    with pytest.raises(LS.LayerSwapRefused):
        _swap(refused).place_begin()
    assert LS._PLACING["n"] == 0 and LS.rows_foreign() is False and LS.placements_begun() == 2
    # a swap that is placed already: nothing
    s = _swap(body)
    s.begun = True
    s.place_begin()
    assert LS.placements_begun() == 2


def test_278_the_placement_waits_for_a_pick_in_flight(_lb, monkeypatch):
    go, done = threading.Event(), threading.Event()

    def pick():
        with KE.arena_read_fence(1.0) as ok:
            assert ok
            go.set()
            done.wait(2.0)

    th = threading.Thread(target=pick)
    th.start()
    assert go.wait(2.0)
    threading.Timer(0.06, done.set).start()
    order = []
    _swap(lambda: order.append(done.is_set())).place_begin()
    th.join(2.0)
    assert order == [True], "the first row is lent only after the pick's read ended"
    assert LS.READERS_CLEAR_STATS["waited"] == 1 and LS.READERS_CLEAR_STATS["not_clear"] == 0
    # a reader that does not let go: the placement goes on (named), never a hang
    monkeypatch.setattr(KE, "ARENA_TAKE_WAIT_S", 0.05)
    KE.ARENA_TAKE_LOCK.acquire()
    try:
        _swap(lambda: order.append("went")).place_begin()
    finally:
        KE.ARENA_TAKE_LOCK.release()
    assert order[-1] == "went" and LS.READERS_CLEAR_STATS["not_clear"] == 1


def test_278_no_audit_starts_and_a_running_one_stops_without_a_finding(_lb, monkeypatch):
    """Z1D66: "audit=119 ... peer2=16/4/0 ... findings=4" in the second of "SWITCH place episode=51" -- pool rows under an unchanged map."""
    # no start while an episode holds rows; the interval is not spent
    a = LA.LiveAudit.__new__(LA.LiveAudit)
    a.due = lambda now: True
    a.t_last = 5.0
    LS.OUT.append("the swap")
    assert a.maybe_start(now=100.0, background=False) is False and a.t_last == 5.0 and a.rows_out_waits == 1
    LS.OUT.clear()
    # a placement begins after the second pick: no read behind it, every result discarded, no FINDING, no rescue
    picks = [("peer2", 2, 4 + i, 257 + i, 88 + i) for i in range(5)]
    errors, infos, rescued = [], [], []
    monkeypatch.setattr(LA.logger, "error", lambda fmt, *x: errors.append(fmt % x))
    monkeypatch.setattr(LA.logger, "info", lambda fmt, *x: infos.append(fmt % x))

    def places_after_two(a_, n):
        if n == 2:
            LS._PLACING["gen"] += 1
            LS.OUT.append("the swap")

    a, seen = _audit(monkeypatch, places_after_two)
    monkeypatch.setitem(sys.modules, "flliper.srt.layers.moe.formhp_nan_response", types.SimpleNamespace(confirmed=lambda *x, **k: rescued.append(x)))
    a._compare = (lambda inner: (lambda t, l, e, home: ("differ", "bytes_equal=False") if inner(t, l, e, home) else None))(a._compare)
    monkeypatch.setattr(LA, "tiers_of", lambda drv: (("peer2", 2),))
    a._run(picks, 7)
    assert [s[1] for s in seen] == [257, 258], "no read of a row the placement may have overwritten"
    assert a.last["rows_out"] is True and a.last["map_moved"] is True and a.rows_out_audits == 1
    assert errors == [] and rescued == [] and a.seen == {}, "two 'differ' read before the placement are discarded with the rest: nothing named"
    assert any("rows_out=1" in x and "2 finding(s) NOT named" in x for x in infos)
    LS.OUT.clear()
    # a placement that began AND ended during the audit (the put-back wrote rows): discarded by the count
    a, seen = _audit(monkeypatch, lambda a_, n: LS._PLACING.__setitem__("gen", LS._PLACING["gen"] + 1) if n == 5 else None)
    monkeypatch.setattr(LA, "tiers_of", lambda drv: (("peer2", 2),))
    a._run(picks, 7)
    assert len(seen) == 5 and a.last["rows_out"] is True
    # no placement: the audit is the one of before
    a, seen = _audit(monkeypatch, lambda a_, n: None)
    monkeypatch.setattr(LA, "tiers_of", lambda drv: (("peer2", 2),))
    a._run(picks, 7)
    assert len(seen) == 5 and a.last["rows_out"] is False and a.last["map_moved"] is False
