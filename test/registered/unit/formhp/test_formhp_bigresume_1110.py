# SPDX-License-Identifier: Apache-2.0
"""formhp-bigresume-1110 (7xc5c4 f7189ca0b2, seats=16): the resume of a graph rung is a BOOKING at the Hauptverteiler (CPU only, plain pytest, never -n).

The boot died twice in a row:
  (1) ``FORMHP-SEATS: engage failed (AttributeError: 'BigPools' object has no attribute 'state')`` -- ``SeatRuntime._hold_try_body`` read ``.state`` / ``.needs()`` on the SET of rung
      executors; the warm hold now asks the Hauptverteiler's rung plan (``graph_plan_map``) and its map job carries the rungs (``job.graph_map``);
  (2) the fallback of that failure resumed every rung with no booking: ``WEG2-TMS-RESUME cuMemCreate FAILED rc=2 ... tms_resume failed rc=2 tag=seat_graphs_big16 (void ABI: exiting)``,
      33 MiB driver-free, TP0 gone. Pinned now:
  * a rung's resume asks the Hauptverteiler for its MiB first (``graph_resume_book``: the driver's live free less the hard floor, read at the event); a full card -> the grown rows /
    the coldest experts (arena seat place, ``set_seat_hold``) are made free BEFORE the saver maps; the line ``BIGPOOL ev=resume ... granted_by=haus live_free=.. victims=..`` names it;
  * no room -> a NAMED refusal (``BigRungRefused``), the rung stays paused, the saver is never called, nothing exits; on the map thread (where the arena may not be changed) the book only
    verifies;
  * the saver's rc: ``adapter.resume_rc`` returns the CUresult (the hook rolled the tag back); rc != 0 -> ``BigRungRefused``, not the void ABI's exit(1);
  * the admission that finds the card short for a map with rungs asks the Hauptverteiler for the room before the job.
Mutant: a resume WITHOUT the ask maps into the full card (the test body is red against it).
"""

from __future__ import annotations

import logging
import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

import test_formhp_seats_dyn_1109 as D  # noqa: E402
from flliper.srt import formhp_seats as FS  # noqa: E402
from flliper.srt import formhp_vram_haus as H  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=8, suite="base-a-test-cpu")

MIB = 1 << 20
RUNG_MIB = 1500


@pytest.fixture(autouse=True)
def _clean():
    FS.reset_for_tests()
    H.reset_for_tests()
    FS._WARM.update(pending=False, over=False, peak=0)
    yield
    FS._ON_MAP.on = False
    FS._WARM.update(pending=False, over=False, peak=0)
    FS.install(None)
    FS.reset_for_tests()
    H.reset_for_tests()


class Card:
    """The physical card as the test sees it: ``free`` MiB (the driver's free), moved by the saver (a map takes bytes) and by the arena (a hold gives bytes)."""

    def __init__(self, free):
        self.free = float(free)
        self.log = []

    def live_cap(self, card=0):        # the Hauptverteiler's reading: live free less the hard floor
        return max(0.0, self.free - H.NEAR_OOM_MIB)


class Saver:
    """The torch_memory_saver adapter: ``resume`` maps (takes the card's bytes) or, with ``rc``, answers like ``tms_resume_rc``; ``resume_rc`` is only there when ``with_rc``."""

    def __init__(self, card, nbytes=RUNG_MIB * MIB, rc=0, with_rc=False):
        self.card, self.n, self.rc, self.calls = card, nbytes, rc, []
        if with_rc:
            self.resume_rc = self._resume_rc

    def tag_bytes(self, tag):
        return self.n

    def pause(self, tag):
        self.calls.append(("pause", tag))
        self.card.free += self.n / MIB

    def resume(self, tag):
        # the void ABI: a map beside a full card exits the rank (here: a SystemExit the test must never see)
        if self.card.free < self.n / MIB:
            raise SystemExit(1)
        self.card.free -= self.n / MIB
        self.card.log.append(("resume", tag))
        self.calls.append(("resume", tag))

    def _resume_rc(self, tag):
        self.calls.append(("resume_rc", tag))
        if self.rc != 0:
            return self.rc
        self.card.free -= self.n / MIB
        self.card.log.append(("resume", tag))
        return 0


class RoomEx:
    """The arena's side: ``set_seat_hold`` gives bytes to the card (cold experts dropped to their RAM copy), recorded in the card's order log."""

    def __init__(self, card, refuse=False):
        self.card, self.refuse, self.seat_hold, self.calls = card, refuse, 0, []
        self.v100_room = types.SimpleNamespace(ticks=0, _room_verdict_gen=0, records_sent=0, control=None)

    def mapup_busy(self):
        return None

    def set_seat_hold(self, nbytes):
        self.calls.append(int(nbytes))
        self.card.log.append(("hold", int(nbytes)))
        if self.refuse and nbytes > self.seat_hold:
            raise RuntimeError("ElasticRefused: no host slot count frees the place")
        self.card.free += (int(nbytes) - self.seat_hold) / MIB
        self.seat_hold = int(nbytes)


def _boss(card):
    b = H.Hauptverteiler()
    b.live_cap_mib = card.live_cap
    return b


def _runtime(card, *, boss=None, cap=16, rungs=(10, 12, 16), saver=None, ex_refuse=False, pair_mib=220.0):
    zp = D._zp(cap=cap)
    log = []
    a = D._alloc(size=220, hot=zp.a_cap)
    ex_thread = D.SyncExecutor()

    class BigOps(D.FakeOps):
        def apply_big(self, job):
            bp = FS.big_pool()
            return bp.execute(job.graph_map, job.graph_release, take_owed=(job.kind == "unmap"), live=job.seats) if bp is not None else 0

    ops = BigOps(log)
    ops.alloc, ops.zp = a, zp
    saver = saver if saver is not None else Saver(card)
    pool = FS.BigPools([FS.BigPool(saver, size=r) for r in rungs])
    FS.install_big_pool(pool)
    for r in pool.rungs.values():
        r.boss = boss
        r.pause()                                   # paused at the capture: the rung's MiB are measured, the card's free grew by them
    mapper = FS.SeatMapper(ops, lambda: ex_thread, notify=lambda k: log.append(("wake", k)))
    rt = FS.SeatRuntime(zp, a, mapper, per_pair_mib={0: pair_mib}, boss=D.FakeBoss(), fence=lambda: D.Fence(log))
    rt.hold_ex = RoomEx(card, refuse=ex_refuse)
    rt.driver_free = lambda: card.free
    FS.install(rt)
    return rt, pool, saver, log


# ---------------------------------------------------------------------------------------------------------------------------------------------
# (a) the warm hold reads the rung PLAN, not .state of the set
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_the_warm_hold_with_rungs_asks_the_plan_not_state_of_the_set_and_its_job_resumes_the_rungs(caplog):
    card = Card(40000.0)
    rt, pool, saver, log = _runtime(card)
    FS._WARM["pending"] = True
    with caplog.at_level(logging.INFO, logger=FS.logger.name):
        rt.engage(0)                                   # 7xc5c4: AttributeError: 'BigPools' object has no attribute 'state' -- here it must hold and map
        rt.tick(0)
    assert not hasattr(pool, "state"), "the set of rung executors has no state of its own (the premise of the 7xc5c4 error)"
    assert rt.granted == 16, "the hold mapped every pair up to the cap"
    assert [c for c in saver.calls if c[0] == "resume"] == [("resume", FS.rung_tag(r)) for r in (10, 12, 16)], "the hold's job carries the plan's rungs"
    assert all(r.mapped() for r in pool.rungs.values())
    need_pairs = rt.zp.pairs
    assert rt._hold_mib == pytest.approx(220.0 * need_pairs + 3 * RUNG_MIB), "the arena gave the pairs' AND the rungs' place"
    assert rt._hold_bp_mib == 3 * RUNG_MIB
    msgs = [r.getMessage() for r in caplog.records]
    assert any("HOLD warmup held=" in m for m in msgs) and not any("engage failed" in m for m in msgs)


# ---------------------------------------------------------------------------------------------------------------------------------------------
# (b) the resume is a booking: the room first, the map after
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_a_full_card_the_resume_asks_the_victims_are_dropped_and_only_then_the_saver_maps(caplog):
    card = Card(1700.0)                                 # live cap 1300 MiB (1700 - 400) < the rung's 1500
    bos = _boss(card)
    rt, pool, saver, log = _runtime(card, boss=bos, rungs=(10,))
    card.free = 1700.0
    card.log.clear()
    saver.calls.clear()
    with caplog.at_level(logging.INFO, logger=FS.logger.name):
        got = pool.rung(10).resume(live=10)
    assert got == RUNG_MIB * MIB and pool.rung(10).mapped()
    order = [e[0] for e in card.log]
    assert order == ["hold", "resume"], f"the victims go first, the map after: {card.log}"
    assert card.log[0][1] == int((RUNG_MIB - 1300) * MIB), "exactly the lack (rung MiB - live cap) is asked of the arena"
    line = next(r.getMessage() for r in caplog.records if "BIGPOOL ev=resume " in r.getMessage())
    assert "granted_by=haus" in line and "live_free=1500" in line and "victims=200" in line, line
    assert rt._hold_graph_mib == pytest.approx(200.0) and rt._hold_mib == pytest.approx(200.0)
    assert bos.counters["graph_resume_book"] == 1 and bos.counters["graph_resume_ok"] == 1


def test_a_card_with_room_is_granted_without_victims_and_the_arena_is_not_touched():
    card = Card(5000.0)
    bos = _boss(card)
    rt, pool, saver, log = _runtime(card, boss=bos, rungs=(10,))
    card.free = 5000.0
    card.log.clear()
    pool.rung(10).resume(live=10)
    assert [e[0] for e in card.log] == ["resume"] and rt.hold_ex.calls == []


def test_without_room_the_resume_is_refused_named_nothing_is_mapped_and_nothing_exits(caplog):
    card = Card(600.0)                                  # live cap 200 MiB; the arena cannot give the place either
    bos = _boss(card)
    rt, pool, saver, log = _runtime(card, boss=bos, rungs=(10,), ex_refuse=True)
    card.free = 600.0
    saver.calls.clear()
    card.log.clear()
    with caplog.at_level(logging.INFO, logger=FS.logger.name):
        with pytest.raises(FS.BigRungRefused, match="REFUSED by the Hauptverteiler"):
            pool.rung(10).resume(live=10)              # (SystemExit would escape pytest.raises: the void ABI is never reached)
    r = pool.rung(10)
    assert r.state == "paused" and not r.mapped() and r.refusals == 1
    assert [c for c in saver.calls if c[0].startswith("resume")] == [], "the saver was never asked"
    refused = next(x.getMessage() for x in caplog.records if "ev=resume_refused" in x.getMessage())
    assert "granted_by=haus" in refused and "live_free=200" in refused
    assert bos.counters["graph_resume_refused"] == 1
    assert rt._hold_mib == 0.0, "a refused room left no hold behind"


def test_on_the_map_thread_the_book_only_verifies_the_arena_is_not_changed():
    card = Card(1700.0)
    bos = _boss(card)
    rt, pool, saver, log = _runtime(card, boss=bos, rungs=(10,))
    card.free = 1700.0
    card.log.clear()
    FS._ON_MAP.on = True
    with pytest.raises(FS.BigRungRefused, match="on the map thread nothing is made free"):
        pool.rung(10).resume(live=10)
    assert rt.hold_ex.calls == [] and pool.rung(10).state == "paused"


def test_mutant_a_resume_without_the_ask_maps_into_the_full_card(monkeypatch):
    """MUTANT: ``BigPool.resume`` goes straight to the saver (the 7xc5c4 behaviour). The previous tests' assertions are red against it."""
    card = Card(1700.0)
    bos = _boss(card)
    rt, pool, saver, log = _runtime(card, boss=bos, rungs=(10,))
    card.free = 1700.0
    card.log.clear()

    def no_ask(self, live=None):
        if self.state != "paused":
            return 0
        self._saver_resume()
        self._flip("resumed", "resume", 0.0, live=live)
        return self.bytes

    monkeypatch.setattr(FS.BigPool, "resume", no_ask)
    pool.rung(10).resume(live=10)
    assert [e[0] for e in card.log] == ["resume"], "the mutant maps with no hold: the order test is red"
    assert bos.counters.get("graph_resume_book", 0) == 0, "and the Hauptverteiler never heard of it"
    with pytest.raises(AssertionError):
        assert [e[0] for e in card.log] == ["hold", "resume"]


# ---------------------------------------------------------------------------------------------------------------------------------------------
# (c) the saver's rc instead of the void ABI's exit
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_the_savers_rc_two_is_a_named_refusal_not_an_exit():
    card = Card(40000.0)
    saver = Saver(card, rc=2, with_rc=True)
    bp = FS.BigPool(saver, size=10)
    bp.boss = _boss(card)
    bp.pause()
    with pytest.raises(FS.BigRungRefused, match="saver rc=2 \\(out of memory\\).*PAUSED again"):
        bp.resume(live=10)
    assert bp.state == "paused" and bp.refusals == 1 and ("resume_rc", FS.rung_tag(10)) in saver.calls
    assert ("resume", FS.rung_tag(10)) not in saver.calls, "the void resume (exit) is not used where the caller can take a code"
    saver.rc = 0
    assert bp.resume(live=10) == RUNG_MIB * MIB and bp.mapped()


def test_the_real_adapters_resume_rc_returns_the_hooks_code_and_keeps_the_void_abi_without_the_symbol(monkeypatch):
    from flliper.srt.utils import torch_memory_saver_adapter as A

    ad = object.__new__(A._TorchMemorySaverAdapterReal)
    monkeypatch.setattr(A, "_p_layer_stream_owns", lambda tag: False)
    seen = []
    monkeypatch.setattr(A, "_tms_resume_rc_fn", lambda: (lambda b: (seen.append(b), 2)[1]))
    assert ad.resume_rc("seat_graphs_big16") == 2 and seen == [b"seat_graphs_big16"]
    voids = []
    monkeypatch.setattr(A, "_tms_resume_rc_fn", lambda: None)
    monkeypatch.setattr(A._TorchMemorySaverAdapterReal, "resume", lambda self, tag: voids.append(tag))
    assert ad.resume_rc("t") == 0 and voids == ["t"], "a stock hook without tms_resume_rc: the old void behaviour, named"
    assert A._TorchMemorySaverAdapterNoop().resume_rc("t") == 0


# ---------------------------------------------------------------------------------------------------------------------------------------------
# the admission: a short card is asked for the room BEFORE the map job
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_the_admission_short_of_room_for_a_rung_asks_the_hauptverteiler_before_the_job(caplog):
    card = Card(40000.0)
    bos = _boss(card)

    class RoomBoss(D.FakeBoss):
        def graph_plan_map(self, n_seats, why=""):
            return H.GRAPHS.plan_map(n_seats)

        def graph_plan_release(self, n_seats, why=""):
            return H.GRAPHS.plan_release(n_seats)

        def graph_resume_book(self, size, mib, why="", room_fn=None):
            return bos.graph_resume_book(size, mib, why, room_fn)

    rt, pool, saver, log = _runtime(card, boss=bos, rungs=(10,), cap=16)
    rt.boss = RoomBoss()
    rt.engage(0)
    rt.tick(0)
    assert rt.granted <= 8
    card.free = 1000.0 + 440.0                         # short: the pair (220 MiB each) + the rung (1500) do not fit beside the 400 floor
    card.log.clear()
    with caplog.at_level(logging.INFO, logger=FS.logger.name):
        rt.want(10)
        rt.tick(10)
        assert rt.granted == 8 and card.log == [], "the ladder maps what the card pays at once, no room is made for that (formhp-sitze2-1111)"
        rt.want(10)                                    # the admission asks for the rest at its next event
        rt.tick(10)
    assert rt.granted == 10 and pool.rung(10).mapped(), [m.getMessage() for m in caplog.records][-6:]
    assert card.log[0][0] == "hold" and ("resume", FS.rung_tag(10)) in card.log, f"the room before the map: {card.log}"
    assert card.log.index(next(e for e in card.log if e[0] == "hold")) < card.log.index(("resume", FS.rung_tag(10)))


def test_the_map_thread_never_shrinks_the_ceiling(monkeypatch):
    """The grown rows are given back only where the caller may change the arena (room_fn given): a ``shrink_ceiling`` on the map thread would run a stage grow beside the scheduler."""
    card = Card(1700.0)
    bos = _boss(card)
    calls = []
    ex = types.SimpleNamespace(arena=types.SimpleNamespace(k_cap=9, slots_boot=3), shrink_ceiling=lambda mib: calls.append(mib) or (0.0, "stub"))
    bos.surplus_exec = ex
    H._CARDS[0] = H.Haushalt(0, 32607.0)
    try:
        rt, pool, saver, log = _runtime(card, boss=bos, rungs=(10,))
        card.free = 1700.0
        FS._ON_MAP.on = True
        with pytest.raises(FS.BigRungRefused):
            pool.rung(10).resume(live=10)
        assert calls == [], "shrink_ceiling was called on the map thread"
        FS._ON_MAP.on = False
        pool.rung(10).resume(live=10)
        assert calls, "on the scheduler thread the grown rows are asked first"
    finally:
        H._CARDS.pop(0, None)


def test_a_room_made_for_a_map_that_then_waits_goes_back():
    """The admission made the room, the second physical check still refuses (the ledger floor is larger): the hold is released at once, the request waits for an event."""
    card = Card(40000.0)
    bos = _boss(card)

    class RoomBoss(D.FakeBoss):
        def graph_plan_map(self, n_seats, why=""):
            return H.GRAPHS.plan_map(n_seats)

        def graph_plan_release(self, n_seats, why=""):
            return H.GRAPHS.plan_release(n_seats)

        def graph_resume_book(self, size, mib, why="", room_fn=None):
            return bos.graph_resume_book(size, mib, why, room_fn)

    rt, pool, saver, log = _runtime(card, boss=bos, rungs=(10,), cap=16)
    rt.boss = RoomBoss()
    rt.engage(0)
    rt.tick(0)
    card.free = 1000.0 + 440.0
    rt.driver_free = lambda: card.free - 5000.0       # the ledger's floor line stays unmet even after the room
    rt.want(10)
    assert rt.granted <= 8 and not pool.rung(10).mapped()
    assert any(e[0] == "hold" and e[1] > 0 for e in card.log), "the room was made"
    assert rt.hold_ex.seat_hold == 0 and rt._hold_mib == 0.0, "and given back when the map waited"
