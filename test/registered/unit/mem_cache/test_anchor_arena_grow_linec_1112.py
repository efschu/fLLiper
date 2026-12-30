# SPDX-License-Identifier: Apache-2.0
"""formhp-linec-1112: the mamba anchor arena grows by stage, on the event 'a backup was refused by a full anchor arena' (hf7a: 64 slots x 110 MiB, the tree held 63-64 of them, 108 of 198 cap losses saw it full).

arena.c: the file is laid out for slots_max (sparse), ``slots`` is the ACTIVE bound every loop reads, ``arena_grow`` moves it with one release store, ``arena_shrink`` only gives back a whole END range of FREE slots.
Python: ShmArena.grow / shrink / punch_hole, ArenaMambaPoolHost.grow_to / shrink_stage (one pin call per stage), the policy module anchor_arena_grow (event only, single-user only, booking before the pages are touched)."""
import os
import types

import pytest
import torch

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(__file__)

from flliper.srt.mem_cache import anchor_arena_grow as aag
from flliper.srt.mem_cache.pool_host import arena_mamba_pool as amp
from flliper.srt.mem_cache.pool_host.arena_mamba_pool import ArenaMambaPoolHost
from flliper.srt.mem_cache.storage.file.hicache_arena import ShmArena, capacity

SLOT = 4096


@pytest.fixture
def arena(tmp_path):
    a = ShmArena(str(tmp_path / "arena-4096.bin"), SLOT, 4, 12)
    yield a
    a.close()


def _fill(a, n, prefix="k"):
    got = a.claim_slots([f"{prefix}{i}" for i in range(n)], [SLOT] * n)
    return got


def test_the_active_count_is_the_bound_and_a_grow_makes_the_parked_slots_claimable(arena):
    assert (arena.slots, arena.slots_max, capacity(arena)) == (4, 12, 12)
    got = _fill(arena, 4)
    assert [st for _, st, _ in got] == [0, 0, 0, 0]
    assert _fill(arena, 1, "x")[0][1] == 4, "FULL at the active bound: status 4 (no free slot)"
    assert arena.grow(8) == 8 and arena.slots == 8
    more = _fill(arena, 4, "y")
    assert [st for _, st, _ in more] == [0, 0, 0, 0] and sorted(s for s, _, _ in more) == [4, 5, 6, 7], "the grown slots are the parked ones, claimable at once"
    assert _fill(arena, 1, "z")[0][1] == 4, "full again at 8"
    assert arena.grow(100) == 12, "never above slots_max"
    assert arena.grow(5) == 12, "grow never shrinks"
    arena.slot_view(got[0][0], SLOT)[:4] = b"KEEP"
    assert arena.grow(12) == 12 and bytes(arena.slot_view(got[0][0], SLOT)[:4]) == b"KEEP", "the old slots are untouched by a grow"


def test_a_late_attacher_sees_the_grown_count_and_a_different_geometry_is_refused(tmp_path, arena):
    arena.grow(8)
    b = ShmArena(arena.path, SLOT, 4, 12)                  # opened with the BOOT count: the header's active count wins
    assert b.slots == 8 and b.slots_max == 12
    b.close()
    with pytest.raises(RuntimeError):
        ShmArena(arena.path, SLOT, 4, 16)                  # another slots_max = another arena


def test_shrink_gives_back_only_a_whole_free_end_range_and_a_regrow_is_clean(arena):
    arena.grow(8)
    keep = _fill(arena, 4, "a")                            # slots 0..3
    tail = _fill(arena, 4, "b")                            # slots 4..7
    assert arena.shrink(4) == 8, "the end range holds claimed slots: nothing changes"
    arena.free_slots([s for s, _, _ in tail])
    assert arena.shrink(4) == 4 and arena.slots == 4
    assert _fill(arena, 1, "c")[0][1] == 4, "the range is parked again: the arena is full at 4"
    assert arena.grow(8) == 8
    again = _fill(arena, 4, "d")
    assert [st for _, st, _ in again] == [0, 0, 0, 0] and all(g >= 0 for _, _, g in again), "the re-activated slots are clean FREE slots"
    assert arena.find_slots(["b0"])[0][1] == 0, "no key of the old tenants survived"
    del keep


def test_punch_hole_returns_the_pages_of_an_end_range(arena):
    arena.grow(8)
    for s, _, _ in _fill(arena, 8, "p"):
        arena.slot_view(s, SLOT)[:] = b"Z" * SLOT
    try:
        arena.punch_hole(4, 8)
    except OSError as exc:                                 # a filesystem without PUNCH_HOLE: named, not a test failure
        pytest.skip(f"fallocate(PUNCH_HOLE) unsupported here: {exc}")
    assert bytes(arena.slot_view(5, SLOT)[:4]) == b"\0\0\0\0" and bytes(arena.slot_view(1, SLOT)[:4]) == b"ZZZZ"


class _Pool:
    """just the fields grow_begin / grow_commit / shrink_begin / shrink_poll read (the real bind needs a model); the methods are the real ones"""

    grow_begin = ArenaMambaPoolHost.grow_begin
    grow_commit = ArenaMambaPoolHost.grow_commit
    grow_blocking = ArenaMambaPoolHost.grow_blocking
    shrink_begin = ArenaMambaPoolHost.shrink_begin
    shrink_poll = ArenaMambaPoolHost.shrink_poll
    _GROW_CHUNK = ArenaMambaPoolHost._GROW_CHUNK

    def __init__(self, arena, pin=False):
        self.arena, self.arena_slots, self._pin = arena, int(arena.slots), pin
        self._pin_base, self._pin_bytes = 1 << 40, int(arena.slot_bytes)
        self._pinned = torch.zeros(int(arena.slots_max), dtype=torch.bool)
        self._pinned[:int(arena.slots)] = True


@pytest.fixture(autouse=True)
def _detached_host(monkeypatch):
    """The Form B host after the peer detach: the only single-user form (review A4)."""
    from flliper.srt import formhp_detach as fd

    monkeypatch.setattr(fd, "host_is_detached", lambda: True)


class _Cudart:
    """cudaHostRegister / Unregister that record the order and the arena's active count AT the call; rc per call is scriptable."""

    def __init__(self, arena, reg_rc=None, unreg_rc=None):
        self.arena, self.reg_rc, self.unreg_rc = arena, list(reg_rc or []), list(unreg_rc or [])
        self.calls = []

    def cudaHostRegister(self, ptr, n, flags):
        self.calls.append(("reg", ptr, n, int(self.arena.slots)))
        return self.reg_rc.pop(0) if self.reg_rc else 0

    def cudaHostUnregister(self, ptr):
        self.calls.append(("unreg", ptr))
        return self.unreg_rc.pop(0) if self.unreg_rc else 0


class _AlwaysPass:
    def clear(self):
        pass

    def wait(self, timeout=None):
        return True

    def set(self):
        pass


def _pinned_pool(arena, monkeypatch, **kw):
    rt = _Cudart(arena, **kw)
    monkeypatch.setattr(torch.cuda, "cudart", lambda: rt)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "set_device", lambda d: None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setenv("FLLIPER_HICACHE_ARENA_GROW_CHUNK_BYTES", str(2 * SLOT))
    monkeypatch.setattr(ArenaMambaPoolHost, "_PASS_EV", _AlwaysPass())       # the scheduler passes are not under test here (see the pacing test)
    monkeypatch.setattr(amp, "prefault_range", lambda addr, n: True)
    return _Pool(arena, pin=True), rt


def _finish_shrink(p, polls=6):
    """shrink_poll in its two steps (review S1: the unregister + punch run on the side thread): poll, wait for the thread, poll again."""
    for _ in range(polls):
        r = p.shrink_poll()
        if r is not None:
            return r
        job = p.__dict__.get("_shrink_job")
        if job is not None and job.get("thread") is not None:
            job["thread"].join(5)
    return None


def _join(p):
    t = p._grow_job["thread"]
    t.join(5)
    assert not t.is_alive()


def test_the_pool_grows_by_stage_pins_only_the_new_slots_and_shrinks_the_last_stage_when_free(arena):
    p = _Pool(arena)
    assert p.grow_blocking(8) == 8 and p.arena_slots == 8 and bool(p._pinned[:8].all()) and not bool(p._pinned[8:].any())
    assert p.grow_blocking(12) == 12 and p._grow_stages == [(4, 8, []), (8, 12, [])]
    tail = _fill(arena, 12, "m")
    assert p.shrink_begin() is False and p.arena_slots == 12, "the last stage holds claimed slots: unchanged"
    arena.free_slots([s for s, _, _ in tail if s >= 8])
    assert p.shrink_begin() is True and p.arena_slots == 8
    assert _finish_shrink(p) == ("shrunk", 12, 8) and not bool(p._pinned[8:].any()) and p._grow_stages == [(4, 8, [])]
    assert p.shrink_begin() is False, "stage (4, 8) still holds claimed slots"


def test_review_a1_a2_the_pages_are_registered_on_a_side_thread_BEFORE_the_arena_is_activated(arena, monkeypatch):
    p, rt = _pinned_pool(arena, monkeypatch)
    assert p.grow_begin(8) is True and arena.slots == 4, "begin activates nothing"
    _join(p)
    assert [c[0] for c in rt.calls] == ["reg"] * 4, rt.calls          # no layout known: one piece per slot, 4 new slots
    assert all(c[3] == 4 for c in rt.calls), "every registration happened while the new slots were still PARKED: no claim can meet an active slot that is not pinned"
    assert arena.slots == 4 and p.arena_slots == 4 and not bool(p._pinned[4:8].any()), "registered but not yet committed"
    assert p.grow_commit() == (4, 8, True, None) and arena.slots == 8 and p.arena_slots == 8 and bool(p._pinned[:8].all())
    assert len(p._grow_stages[0][2]) == 4, "the pieces are kept for the shrink"


def test_review_a1_the_growth_does_not_run_on_the_calling_thread(arena, monkeypatch):
    import threading

    p, rt = _pinned_pool(arena, monkeypatch)
    seen = []
    orig = rt.cudaHostRegister
    rt.cudaHostRegister = lambda ptr, n, f: (seen.append(threading.current_thread().name), orig(ptr, n, f))[1]
    p.grow_begin(8)
    _join(p)
    assert seen and all(n == "arena-grow-register" for n in seen), seen


def test_review_a2_already_registered_is_an_error_the_finished_slots_stand_and_the_incomplete_one_is_given_back(arena, monkeypatch):
    p, rt = _pinned_pool(arena, monkeypatch, reg_rc=[0, 712])
    p.grow_begin(8)
    _join(p)
    before, new, finished, err = p.grow_commit()
    assert (before, new, finished) == (4, 5, True) and "712" in err
    assert arena.slots == 5 and p.arena_slots == 5 and bool(p._pinned[4]) and not bool(p._pinned[5:8].any()) and not p.__dict__.get("_grow_job")
    assert [c[0] for c in rt.calls] == ["reg", "reg"], "slot 4 registered whole, slot 5's first piece was refused: nothing of slot 5 to give back"


def test_review_a2b_a_failed_unregister_returns_no_pages_and_a_whole_stage_is_reactivated(arena, monkeypatch):
    p, rt = _pinned_pool(arena, monkeypatch, unreg_rc=[717])
    p.grow_begin(8)
    _join(p)
    p.grow_commit()
    assert p.shrink_begin() is True and p.arena_slots == 4
    punched = []
    monkeypatch.setattr(type(arena), "punch_hole", lambda self, lo, hi: punched.append((lo, hi)))
    res = _finish_shrink(p)
    assert res[0] == "kept" and punched == [] and arena.slots == 8 and p.arena_slots == 8 and bool(p._pinned[4:8].all()), res
    assert p._grow_stages[0][0:2] == (4, 8) and len(p._grow_stages[0][2]) == 4, "nothing was unregistered: the stage is whole, still registered"


def test_review_a5_the_shrink_waits_for_the_events_of_the_streams(arena, monkeypatch):
    p, rt = _pinned_pool(arena, monkeypatch)
    p.grow_begin(8)
    _join(p)
    p.grow_commit()

    class _Ev:
        def __init__(self):
            self.done = False

        def record(self, st):
            pass

        def query(self):
            return self.done

    evs = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a: "cur")
    monkeypatch.setattr(torch.cuda, "Event", lambda: (evs.append(_Ev()), evs[-1])[1])
    n_before = len(rt.calls)
    assert p.shrink_begin(["load", "write", None]) is True and len(evs) == 3, "one event on the current, the load and the write stream"
    assert p.shrink_poll() is None and len(rt.calls) == n_before, "events pending: no unregister, no punch"
    for e in evs:
        e.done = True
    assert _finish_shrink(p) == ("shrunk", 8, 4) and [c[0] for c in rt.calls[n_before:]] == ["unreg"] * 4


def test_the_policy_starts_one_step_on_the_event_books_before_the_pages_and_poll_activates_it(arena, monkeypatch):
    booked = []
    import flliper.srt.formhp_plan as fpl

    monkeypatch.setattr(fpl, "note_l2_arena", lambda path, nb, *a, **k: booked.append(int(nb)), raising=False)
    monkeypatch.setenv(aag.ENV_STEP, "4")
    p = _Pool(arena)
    pool_calls = []
    orig = p.grow_begin
    p.grow_begin = lambda n: (pool_calls.append(("begin", len(booked))), orig(n))[1]       # how many bookings stood BEFORE the pages were touched
    tree = types.SimpleNamespace(tp_world_size=1, pp_size=1, _pdflip_mamba_pool=lambda: p)
    assert aag.request_grow(tree, "test") is True and arena.slots == 4, "started: nothing is active yet"
    assert pool_calls == [("begin", 1)] and booked[0] >= 8 * SLOT, "the host post moved BEFORE the registration began"
    assert aag.request_grow(tree, "test") is True and pool_calls == [("begin", 1)], "one step at a time: a second refusal rides on the running one"
    assert aag.poll(tree) == 1 and arena.slots == 8 and p.arena_slots == 8
    assert tree.__dict__["_cap_secure_gen"] == 1, "the waiting backups are asked again (the secure-first generation moved)"
    assert aag.request_grow(tree, "test") is True and aag.poll(tree) == 1 and arena.slots == 12
    assert aag.request_grow(tree, "test") is False, "at the ceiling: a refused backup stays refused"


def test_review_a6_a_failed_growth_takes_its_booking_back(arena, monkeypatch):
    booked = []
    import flliper.srt.formhp_plan as fpl

    monkeypatch.setattr(fpl, "note_l2_arena", lambda path, nb, *a, **k: booked.append(int(nb)), raising=False)
    p, rt = _pinned_pool(arena, monkeypatch, reg_rc=[712])
    tree = types.SimpleNamespace(tp_world_size=1, pp_size=1, _pdflip_mamba_pool=lambda: p)
    assert aag.request_grow(tree, "t") is True and len(booked) == 1
    _join(p)
    assert aag.poll(tree) == 1 and arena.slots == 4
    assert len(booked) == 2 and booked[1] < booked[0], "the booking went back to the active size"
    assert aag.STATS["failed"] >= 1


def test_review_a4_only_the_detached_host_is_single_user(arena, monkeypatch):
    from flliper.srt import formhp_detach as fd

    monkeypatch.setattr(fd, "host_is_detached", lambda: False)
    p = _Pool(arena)
    tree = types.SimpleNamespace(tp_world_size=1, pp_size=1, _pdflip_mamba_pool=lambda: p)
    assert aag.single_user(tree) is False and aag.request_grow(tree, "t") is False and arena.slots == 4, "a TP=1 Form A / D process at the same arena directory is not provably alone"
    monkeypatch.setattr(fd, "host_is_detached", lambda: True)
    assert aag.single_user(tree) is True
    assert aag.single_user(types.SimpleNamespace(tp_world_size=3, pp_size=1)) is False


def test_the_policy_is_off_with_several_users_and_with_the_switch_off(arena, monkeypatch):
    p = _Pool(arena)
    multi = types.SimpleNamespace(tp_world_size=3, pp_size=1, _pdflip_mamba_pool=lambda: p)
    assert aag.request_grow(multi, "test") is False and arena.slots == 4, "an un-detached TP group: no rank decides alone"
    single = types.SimpleNamespace(tp_world_size=1, pp_size=1, _pdflip_mamba_pool=lambda: p)
    monkeypatch.setenv(aag.ENV, "0")                                                    # MUTANT: growth off = the old fixed arena
    assert aag.request_grow(single, "test") is False and arena.slots == 4
    assert aag.slots_max_for(64) == 64
    monkeypatch.delenv(aag.ENV)
    assert aag.slots_max_for(64) == 128 and aag.step_slots(64) == 32 and aag.step_slots(96) == 48
    monkeypatch.setenv(aag.ENV_MAX, "100")
    assert aag.slots_max_for(64) == 100


def test_maybe_shrink_returns_the_free_last_stage_after_its_events_and_releases_the_booking(arena, monkeypatch):
    import flliper.srt.formhp_plan as fpl

    booked = []
    monkeypatch.setattr(fpl, "note_l2_arena", lambda path, nb, *a, **k: booked.append(int(nb)), raising=False)
    p = _Pool(arena)
    tree = types.SimpleNamespace(tp_world_size=1, pp_size=1, _pdflip_mamba_pool=lambda: p)
    monkeypatch.setenv(aag.ENV_STEP, "4")
    aag.request_grow(tree, "t")
    aag.poll(tree)
    assert arena.slots == 8
    live = _fill(arena, 3, "l")
    assert aag.maybe_shrink(tree) is True and arena.slots == 4
    n = 0
    for _ in range(6):
        n += aag.poll(tree)
        sj = p.__dict__.get("_shrink_job")
        if sj is None:
            break
        if sj.get("thread") is not None:
            sj["thread"].join(5)
    assert n == 1 and booked[-1] < booked[0], "the live anchors (3) do not reach into the stage (4..7): it goes back, the booking falls"
    aag.request_grow(tree, "t")
    aag.poll(tree)
    _fill(arena, 4, "n")                                                                # now the stage holds claimed slots
    assert aag.maybe_shrink(tree) is False and arena.slots == 8
    del live


def test_review_s1_unregister_and_punch_run_on_the_side_thread_never_on_the_scheduler_thread(arena, monkeypatch):
    """MUTANT 'unregister in the drain' would put ``cudaHostUnregister`` / ``punch_hole`` on the polling (scheduler) thread: both are recorded with their thread."""
    import threading

    p, rt = _pinned_pool(arena, monkeypatch)
    p.grow_begin(8)
    _join(p)
    p.grow_commit()
    threads = []
    orig_u = rt.cudaHostUnregister
    rt.cudaHostUnregister = lambda ptr: (threads.append(("unreg", threading.current_thread().name)), orig_u(ptr))[1]
    orig_p = type(arena).punch_hole
    monkeypatch.setattr(type(arena), "punch_hole", lambda self, lo, hi: (threads.append(("punch", threading.current_thread().name)), orig_p(self, lo, hi))[1])
    assert p.shrink_begin() is True
    assert p.shrink_poll() is None, "step 1 (no events pending): the work is handed to the side thread, the drain returns at once"
    assert _finish_shrink(p) == ("shrunk", 8, 4)
    assert threads and all(name == "arena-grow-register" for _k, name in threads), threads
    assert {k for k, _n in threads} == {"unreg", "punch"}


def test_review_m1_the_decode_window_line_compares_the_pass_intervals_in_the_window_with_the_window_before(arena, monkeypatch, caplog):
    import logging
    import time

    caplog.set_level(logging.INFO, "flliper.srt.mem_cache.anchor_arena_grow")
    monkeypatch.setattr(aag, "_PASS", {"last": None, "ring": __import__("collections").deque(maxlen=256), "win": None, "base": None, "kind": None, "t0": 0.0})
    for _ in range(5):
        aag.note_pass()
        time.sleep(0.002)
    aag.window_open("grow")
    for _ in range(3):
        aag.note_pass()
        time.sleep(0.004)
    aag.window_close("activated")
    line = [m for m in caplog.messages if "ARENA-GROW-DECODE-WINDOW" in m]
    assert line and "kind=grow" in line[0] and "in_window[n=3" in line[0] and "before[n=4" in line[0], line


@pytest.fixture
def big_arena(tmp_path):
    a = ShmArena(str(tmp_path / "arena-65536.bin"), 65536, 4, 8)
    yield a
    a.close()


def _gate_env(monkeypatch, rt):
    monkeypatch.setattr(torch.cuda, "cudart", lambda: rt)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "set_device", lambda d: None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


def test_hf7d_a_registration_is_a_whole_slot_whatever_the_old_chunk_variable_asks(big_arena, monkeypatch):
    """the dma state load copies runs of touching extents straight from the registered arena; a registration boundary inside a slot made such a copy fail ('invalid argument', hf7d). A registration is a WHOLE slot, gap-free."""
    a = big_arena
    rt = _Cudart(a)
    _gate_env(monkeypatch, rt)
    monkeypatch.setenv("FLLIPER_HICACHE_ARENA_GROW_CHUNK_BYTES", "1000")          # an old setting: harmless
    monkeypatch.setattr(ArenaMambaPoolHost, "_PASS_EV", _AlwaysPass())
    monkeypatch.setattr(amp, "prefault_range", lambda addr, n: True)
    p = _Pool(a, pin=True)
    p.grow_begin(8)
    _join(p)
    regs = [(c[1], c[2]) for c in rt.calls if c[0] == "reg"]
    assert regs == [(p._pin_base + s_ * 65536, 65536) for s_ in range(4, 8)], regs


def test_hf7d_a_slot_is_active_when_it_is_registered_whole_and_the_stage_goes_on_slot_by_slot(big_arena, monkeypatch):
    """review A2: one slot per scheduler pass; slot 4 is activated at the drain that finds it registered while the thread is already on slot 5."""
    import threading
    import time

    a = big_arena
    rt = _Cudart(a)
    _gate_env(monkeypatch, rt)
    ev = threading.Event()
    monkeypatch.setattr(ArenaMambaPoolHost, "_PASS_EV", ev)
    monkeypatch.setattr(amp, "prefault_range", lambda addr, n: True)
    p = _Pool(a, pin=True)
    p.grow_begin(6)                                                     # slots 4 and 5

    def wait_calls(k):
        for _ in range(300):
            if len(rt.calls) >= k:
                return
            time.sleep(0.01)
        raise AssertionError((k, len(rt.calls)))

    wait_calls(1)
    time.sleep(0.05)
    assert p.grow_commit()[:3] == (4, 5, False) and a.slots == 5 and bool(p._pinned[4]) and not bool(p._pinned[5]), "slot 4 registered whole: active; slot 5 not yet"
    ev.set()
    wait_calls(2)
    ev.set()
    _join(p)
    assert p.grow_commit()[:3] == (5, 6, True) and a.slots == 6 and bool(p._pinned[5])
    assert len(p._grow_stages[0][2]) == 2


def test_hf7d_a_failed_registration_keeps_the_finished_slots(big_arena, monkeypatch):
    a = big_arena
    rt = _Cudart(a, reg_rc=[0, 712])                                    # slot 4 whole, slot 5 refused
    _gate_env(monkeypatch, rt)
    monkeypatch.setattr(ArenaMambaPoolHost, "_PASS_EV", _AlwaysPass())
    monkeypatch.setattr(amp, "prefault_range", lambda addr, n: True)
    p = _Pool(a, pin=True)
    p.grow_begin(7)
    _join(p)
    before, new, finished, err = p.grow_commit()
    assert (before, new, finished) == (4, 5, True) and "712" in err and a.slots == 5
    assert len(p._grow_stages[0][2]) == 1 and not [c for c in rt.calls if c[0] == "unreg"]


def test_hf7d_every_slot_is_populated_before_its_registration_outside_the_driver_call(big_arena, monkeypatch):
    """the pages are allocated, zeroed and mapped by MADV_POPULATE_WRITE on the side thread BEFORE ``cudaHostRegister`` of the slot (no GIL, no driver lock); a refused populate is counted, the registration goes on."""
    import threading

    a = big_arena
    log = []
    rt = _Cudart(a)
    orig = rt.cudaHostRegister
    rt.cudaHostRegister = lambda ptr, n, f: (log.append(("reg", ptr, n, threading.current_thread().name)), orig(ptr, n, f))[1]
    _gate_env(monkeypatch, rt)
    monkeypatch.setattr(ArenaMambaPoolHost, "_PASS_EV", _AlwaysPass())
    fails = iter([True, False, True, True])
    monkeypatch.setattr(amp, "prefault_range", lambda addr, n: (log.append(("pop", addr, n, threading.current_thread().name)), next(fails))[1])
    p = _Pool(a, pin=True)
    p.grow_begin(8)
    _join(p)
    assert [k for k, *_ in log] == ["pop", "reg"] * 4, log
    assert all(name == "arena-grow-register" for *_k, name in log)
    for (k1, a1, n1, _t1), (k2, a2, n2, _t2) in zip(log[0::2], log[1::2]):
        assert (a1, n1) == (a2, n2), "the populated range is the registered slot"
    assert p._grow_job["prefault_fail"] == 1 and len(p._grow_job["pop_ms"]) == 4
    assert p.grow_commit()[:3] == (4, 8, True)


def test_hf7d_prefault_range_calls_madvise_populate_write_page_rounded(monkeypatch):
    calls = []

    class _Libc:
        def madvise(self, addr, n, adv):
            calls.append((addr.value, n.value, adv))
            return 0

    monkeypatch.setattr(amp, "_LIBC", [_Libc()])
    assert amp.prefault_range(4096 * 10 + 100, 5000) is True
    assert calls == [(4096 * 10, 4096 * 2, 23)], calls                  # [40960+100, +5000) rounds to pages 10..11 -- MADV_POPULATE_WRITE = 23


def test_hf7d_the_registration_takes_one_chunk_per_scheduler_pass(arena, monkeypatch):
    """hf7d window: 221 back-to-back registrations starved the scheduler (decode step p50 541 ms against 53 ms). The side thread waits for the next drain pass after each chunk."""
    import threading
    import time

    rt = _Cudart(arena)
    monkeypatch.setattr(torch.cuda, "cudart", lambda: rt)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "set_device", lambda d: None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setenv("FLLIPER_HICACHE_ARENA_GROW_CHUNK_BYTES", str(SLOT))
    monkeypatch.setattr(ArenaMambaPoolHost, "_PASS_EV", threading.Event())
    monkeypatch.setattr(amp, "prefault_range", lambda addr, n: True)
    p = _Pool(arena, pin=True)
    p.grow_begin(8)                                                   # 4 new slots, one registration each
    time.sleep(0.15)
    assert len(rt.calls) == 1, "first chunk registered, the thread now waits for a pass"
    for k in range(2, 5):
        ArenaMambaPoolHost.note_scheduler_pass()
        for _ in range(100):
            if len(rt.calls) >= k:
                break
            time.sleep(0.01)
        assert len(rt.calls) == k
        time.sleep(0.05)
        assert len(rt.calls) == k, "one chunk per pass, not more"
    ArenaMambaPoolHost.note_scheduler_pass()
    _join(p)
    assert p.grow_commit()[:3] == (4, 8, True)
