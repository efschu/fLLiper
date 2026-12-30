# SPDX-License-Identifier: Apache-2.0
"""V2 (architekt-review-1110 4.3): the SEAT MATRIX on the CPU -- ``formhp_seats`` (boot capture of the graph rungs, ``BigPools``, engage, pause / resume, the warm hold) with a
FAKE saver for 8, 9, 16 and 32 seats. Obligatory before a boot with 16 seats (7xc5c3 / 7xc5c4 died of exactly the paths that no CPU test walked with a ladder above 8).

The fake saver is the STATE MACHINE of ``pdflip/tms_csrc/core.cpp`` as a host model (per allocation ACTIVE / PAUSED; ``pause`` skips a PAUSED allocation; ``resume`` skips an
ACTIVE one; a resume the card refuses rolls the tag back to PAUSED and returns the CUresult, ``tms_resume_rc`` / the void ``tms_resume`` exits). A call that the C++ would answer
with ``exit(1)`` is recorded as a VIOLATION and fails the test: the matrix walks every path and asserts there is none. (The C++ itself is not compiled here -- it needs the CUDA
driver headers; this is the rule it implements, pinned from its source, core.cpp:773 / :942.)"""
from __future__ import annotations

import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

import test_formhp_seats_dyn_1109 as D  # noqa: E402
from test_formhp_seats_dyn_1109 import FakeBoss, FakeOps, Fence, SyncExecutor, _alloc, _clean, _zp  # noqa: E402,F401  (fixture)
from flliper.srt import formhp_seats as FS  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

MIB = 1 << 20
RUNG_MIB = 300


class CoreModelSaver:
    """core.cpp's TorchMemorySaver as a state machine: tags -> allocations (ACTIVE / PAUSED). ``violations`` = what the C++ answers with exit(1)."""

    def __init__(self, free_mib=10_000):
        self.allocs = {}        # tag -> list of states
        self.violations, self.calls = [], []
        self.free_mib = free_mib
        self.refuse_next = False

    def born(self, tag, n=2):
        self.allocs.setdefault(tag, []).extend(["ACTIVE"] * n)

    def tag_bytes(self, tag):
        return len(self.allocs.get(tag, [])) * RUNG_MIB // 2 * MIB

    def pause(self, tag):
        self.calls.append(("pause", tag))
        a = self.allocs.get(tag, [])
        for i, st in enumerate(a):
            if st == "PAUSED":
                continue            # core.cpp: an allocation already PAUSED is skipped (idempotent, 10.11. 7xc5c3)
            a[i] = "PAUSED"

    def resume_rc(self, tag):
        self.calls.append(("resume", tag))
        a = self.allocs.get(tag, [])
        need = sum(1 for st in a if st == "PAUSED") * RUNG_MIB // 2
        if self.refuse_next or need > self.free_mib:
            self.refuse_next = False
            return 2               # CUDA_ERROR_OUT_OF_MEMORY: nothing of the tag stays mapped (rolled back)
        for i, st in enumerate(a):
            if st == "PAUSED":
                a[i] = "ACTIVE"
        self.free_mib -= need
        return 0

    def resume(self, tag):
        rc = self.resume_rc(tag)
        if rc != 0:
            self.violations.append(f"tms_resume failed rc={rc} tag={tag} (void ABI: exiting)")
            raise SystemExit(1)

    def state(self, tag):
        return tuple(self.allocs.get(tag, ()))


def _args(monkeypatch, cap):

    ladder = list(FS.default_ladder(cap))
    monkeypatch.setattr("flliper.srt.runtime_context.get_server_args", lambda: types.SimpleNamespace(cuda_graph_bs_decode=ladder, max_running_requests=cap, enable_memory_saver=True))
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    monkeypatch.setenv("FLLIPER_PDFLIP_GROUP", "D")
    FS.reset_for_tests()
    return ladder


def _boot_capture(ladder, saver):
    """The backend's capture: the rungs ABOVE the small pool largest first; every rung is born mapped, the rungs above the shape being captured are paused at once
    (``pause_big_rungs_above``), the last at the session's end (``finish_big_capture``); a SECOND runner (the draft) captures into the same tags afterwards."""
    big = sorted((b for b in ladder if b > FS.small_bs()), reverse=True)
    for sz in big:
        FS.pause_big_rungs_above(sz)
        sv = saver(sz)
        sv.born(FS.rung_tag(sz))
        FS.register_big_rung(sv, sz)
    FS.finish_big_capture()
    for sz in big:                   # the draft runner's capture into the same tags (idempotent per allocation)
        FS.pause_big_rungs_above(sz)
    FS.finish_big_capture()
    return big


def _runtime(cap, boss, saver_for, warm=False):
    zp = _zp(cap=cap)
    log = []
    alloc = _alloc(size=220, hot=zp.a_cap)
    ex = SyncExecutor()

    class BigOps(FakeOps):
        def apply_big(self, job):
            bp = FS.big_pool()
            return bp.execute(job.graph_map, job.graph_release, take_owed=(job.kind == "unmap"), live=job.seats) if bp is not None else 0

    ops = BigOps(log)
    ops.alloc, ops.zp = alloc, zp
    rt = FS.SeatRuntime(zp, alloc, FS.SeatMapper(ops, lambda: ex, notify=lambda k: None), per_pair_mib={0: 220.0}, boss=boss, fence=lambda: Fence(log))
    FS.install(rt)
    return rt, log


@pytest.mark.parametrize("cap", [8, 9, 16, 32])
def test_boot_capture_pauses_every_big_rung_once_and_the_ladder_is_gapless(monkeypatch, cap):
    ladder = _args(monkeypatch, cap)
    savers = {}
    big = _boot_capture(ladder, lambda sz: savers.setdefault(sz, CoreModelSaver()))
    assert ladder[-1] == cap
    assert big == sorted((b for b in ladder if b > 8), reverse=True)
    for sz in big:
        assert savers[sz].state(FS.rung_tag(sz)) == ("PAUSED", "PAUSED"), (cap, sz)
        assert not savers[sz].violations
    bp = FS.big_pool()
    assert (bp is None) if not big else (bp is not None and not bp.mapped() and not bp.rung(big[0]).mapped())
    ok, why = FS.buckets_ok(ladder, cap)
    assert ok, why


@pytest.mark.parametrize("cap", [8, 9, 16, 32])
def test_engage_want_to_cap_and_back_never_makes_the_saver_exit(monkeypatch, cap):
    ladder = _args(monkeypatch, cap)
    savers = {}
    big = _boot_capture(ladder, lambda sz: savers.setdefault(sz, CoreModelSaver()))
    boss = FakeBoss()
    rt, log = _runtime(cap, boss, savers)
    rt.engage(0)
    rt.tick(0)
    assert rt.granted <= 2
    # the seats rise to the cap in steps (an arrival wave), each step an admission + a map job
    for n in range(2, cap + 1, max(1, cap // 4)):
        rt.want(n)
        rt.tick(n)
    rt.want(cap)
    rt.tick(cap)
    assert rt.granted == cap, (cap, rt.granted, boss.asks[-1:] if boss.asks else None)
    for sz in big:
        if sz <= cap:
            assert FS.big_pool().rung(sz).mapped() or sz > FS.padded_bucket(cap, ladder)
    # the batch of `cap` replays a mapped graph (the guard)
    FS.guard(None, types.SimpleNamespace(reqs=list(range(cap))))
    # the requests end: the seats fall back, the rungs go back to PAUSED
    for _ in range(cap):
        rt.note_request_end()
        rt.tick(max(0, cap - 1))
    rt.tick(0)
    rt.tick(0)
    assert all(not s.violations for s in savers.values()), [s.violations for s in savers.values()]
    for sz in big:
        assert FS.big_pool().rung(sz).pauses >= 1


@pytest.mark.parametrize("cap", [9, 16, 32])
def test_a_second_pause_or_resume_of_a_rung_is_a_noop_not_an_exit(monkeypatch, cap):
    ladder = _args(monkeypatch, cap)
    savers = {}
    big = _boot_capture(ladder, lambda sz: savers.setdefault(sz, CoreModelSaver()))
    r = FS.big_pool().rung(big[-1])
    sv = savers[big[-1]]
    assert r.pause() == 0 and r.pause_after_capture() == 0       # already paused: no second saver pause (7xc5c3)
    r.resume()
    assert r.resume() == 0 and sv.state(FS.rung_tag(r.size)) == ("ACTIVE", "ACTIVE")
    r.pause()
    r.adapter.born(FS.rung_tag(r.size), 1)                       # a draft runner captured one more allocation into the (paused) tag
    r.pause_after_capture()
    assert not sv.violations


@pytest.mark.parametrize("cap", [9, 16, 32])
def test_a_card_that_refuses_the_resume_is_a_refusal_not_an_exit(monkeypatch, cap):
    """7xc5c4 f7189ca0b2: ``tms_resume failed rc=2 tag=seat_graphs_big16 (void ABI: exiting)``. The rc form (bigresume-1110) keeps the rank alive: the rung stays PAUSED."""
    ladder = _args(monkeypatch, cap)
    savers = {}
    big = _boot_capture(ladder, lambda sz: savers.setdefault(sz, CoreModelSaver()))
    rung = FS.big_pool().rung(big[0])
    sv = savers[big[0]]
    sv.refuse_next = True
    sv.resume_rc_calls = 0
    rung.adapter = sv
    with pytest.raises((FS.BigRungRefused, SystemExit)) as ei:
        rung.resume()
    assert ei.type is FS.BigRungRefused, "the saver would exit the rank (void ABI) -- the adapter must hand the rc back"
    assert rung.state == "paused" and sv.state(FS.rung_tag(big[0])) == ("PAUSED", "PAUSED") and not sv.violations


def test_the_void_abi_adapter_is_the_violation_the_matrix_catches(monkeypatch):
    """MUTANT: an adapter without ``resume_rc`` (the void ABI) -- the model saver records the exit(1) as a violation."""
    ladder = _args(monkeypatch, 16)
    sv = CoreModelSaver()
    big = _boot_capture(ladder, lambda sz: sv if sz == 16 else CoreModelSaver())
    sv.refuse_next = True
    plain = types.SimpleNamespace(pause=sv.pause, resume=sv.resume, tag_bytes=sv.tag_bytes)     # no resume_rc
    FS.big_pool().rung(16).adapter = plain
    with pytest.raises((SystemExit, FS.BigRungRefused)):
        FS.big_pool().rung(16).resume()
    assert sv.violations, "the void ABI exit was not recorded: the matrix could not see the 7xc5c4 death"


@pytest.mark.parametrize("cap", [16, 32])
def test_warm_hold_engage_with_the_big_pools_installed_does_not_raise(monkeypatch, cap):
    """7xc5c4 f7189ca0b2: ``engage failed (AttributeError: 'BigPools' object has no attribute 'state')`` in the warm hold. The matrix walks the hold WITH a ladder above 8."""
    import test_formhp_seathold_1110 as SH

    ladder = _args(monkeypatch, cap)
    savers = {}
    _boot_capture(ladder, lambda sz: savers.setdefault(sz, CoreModelSaver()))
    boss = FakeBoss()
    zp = _zp(cap=cap)
    log = []
    a = _alloc(size=zp.a_cap + zp.track_ids + 8, hot=zp.a_cap)
    ex_thread = SyncExecutor()
    ops = FakeOps(log)
    ops.alloc, ops.zp = a, zp
    rt = FS.SeatRuntime(zp, a, FS.SeatMapper(ops, lambda: ex_thread, notify=lambda k: log.append(("wake", k))), per_pair_mib={0: 704.0}, boss=boss, fence=lambda: Fence(log))
    rt.hold_ex = SH.FakeEx(log)
    rt.driver_free = lambda: 60000.0
    FS.install(rt)
    FS._WARM["pending"] = True
    rt.engage(0)                      # must not raise (the bug: AttributeError on BigPools.state)
    rt.tick(0)
    assert rt.granted >= 2
    FS._WARM.update(pending=False, over=False, peak=0)
    assert all(not s.violations for s in savers.values())


# ---------------------------------------------------------------------------------------------------- architekt-review 3.3: the seat state lives ONLY in the account
def test_a_rungs_state_is_the_accounts_not_a_second_copy(monkeypatch):
    import ast
    import inspect

    cls = ast.parse(inspect.getsource(FS)).body
    big = next(n for n in cls if isinstance(n, ast.ClassDef) and n.name == "BigPool")
    writes = [n for n in ast.walk(big) if isinstance(n, ast.Assign) and any(isinstance(t, ast.Attribute) and t.attr == "state" and isinstance(t.value, ast.Name) and t.value.id == "self"
                                                                           for t in n.targets)]
    assert not writes, "BigPool writes self.state: a second copy of the account's truth"
    ladder = _args(monkeypatch, 16)
    savers = {}
    big_sizes = _boot_capture(ladder, lambda sz: savers.setdefault(sz, CoreModelSaver()))
    r = FS.big_pool().rung(big_sizes[0])
    assert r.state == "paused" and FS._account().mapped[r.size] is False
    FS._account().report_state(r.size, True)             # the account flips (the Hauptverteiler's book) -- the executor's view follows at once
    assert r.state == "mapped" and r.mapped() is True
    FS._account().report_state(r.size, False)
    assert r.state == "paused" and FS.big_pool().any_paused()


def test_mutant_a_private_executor_state_would_diverge_from_the_account(monkeypatch):
    """MUTANT: the executor keeps its own flag (the old form). After the account flips, the private copy still says "paused" -- the equality asserted above is red."""
    ladder = _args(monkeypatch, 16)
    big_sizes = _boot_capture(ladder, lambda sz: CoreModelSaver())
    r = FS.big_pool().rung(big_sizes[0])
    private = r.state                                    # a copy taken once, as the old attribute was
    FS._account().report_state(r.size, True)
    assert private != r.state, "the premise of the mutant: a private copy diverges"
