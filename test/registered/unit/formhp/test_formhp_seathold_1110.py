# SPDX-License-Identifier: Apache-2.0
"""formhp-seathold-1110: the decode seats HELD for the boot's warm phases, with their place given by the arena (CPU only, plain pytest, never -n).

7xc3c: in the CXXWARM HOLD the experts' arena stood 15 slots/layer (1902 MiB) above its plan -- the place the plan booked for the seats 3-8 -- so
bs 7/8 were physically impossible (240 of 240 seat asks refused at the limit, 37 request-end shrinks, three CATCHUPs of 8.3 min for nothing). Pinned:
  * ``HostKvElastic.seat_hold``: the arena gives slots for it through the grow / shrink paths, in ITS OWN field -- ``transient`` / ``room_in_use`` stay 0 (no room, no double count);
    the level arithmetic (``k_for`` / ``need_bytes``) pays it; unpayable = refused, field restored;
  * engage during the warm phases: ``set_seat_hold`` FIRST, the driver's free read AFTER it, the household books the seats (rule ``warm-hold``), then ONE map job up to the cap;
    below the hard floor: not mapped, the hold given back, named; no ``set_seat_hold`` / refusal: the engage stands as before (seats 7/8 stay unreachable);
  * no per-request shrink while the hold stands; the first FOREIGN rid at the intake ends it (warm phases', health probes' and warm-up rids do not), then the seats shrink to the ones
    in use and the arena's hold follows what is still mapped (``set_seat_hold`` down) -- an event, no clock; mutants: shrink in the hold, end not triggered;
  * CATCHUP skips batch sizes above the seats ever granted; ``status`` carries ``seats_peak``;
  * the household: rule ``warm-hold``, the post "seats held for warmup" is a display post of card 0 and never part of the room.
"""

from __future__ import annotations

import logging
import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

import test_formhp_growlane_1107 as GL  # noqa: E402
import test_formhp_kv_elastic_1026 as K26  # noqa: E402
import test_formhp_seats_dyn_1109 as D  # noqa: E402
from flliper.srt import formhp_cxxwarm as CW  # noqa: E402
from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.srt import formhp_seats as FS  # noqa: E402
from flliper.srt import formhp_v100_room as vr  # noqa: E402
from flliper.srt import formhp_vram_haus as H  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=8, suite="base-a-test-cpu")

MIB = 1 << 20


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_LEND_NOCPU", raising=False)
    vr.reset_for_tests()
    for k in list(ke.LEND_NOCPU):
        ke.LEND_NOCPU[k] = {} if isinstance(ke.LEND_NOCPU[k], dict) else 0
    FS._WARM.update(pending=False, over=False, peak=0)
    yield
    FS._WARM.update(pending=False, over=False, peak=0)
    FS.install(None)
    H.reset_for_tests()
    vr.reset_for_tests()


# ---------------------------------------------------------------------------------------------------------------------------------------------
# the arena: seat_hold is a post of the need, not a room
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_seat_hold_gives_slots_in_its_own_field_not_as_a_room():
    w = K26._world()                       # 6 slots/layer, 100 B a row, 2 layers: freed(k) = (6-k) * 200
    ex = w.ex
    assert ex.k == 6 and ex.transient == 0 and ex.seat_hold == 0
    ch = ex.set_seat_hold(300)             # 300 B of seat place: 2 slots/layer (400 B freed) -> k = 4
    assert ex.k == 4 and ch is not None and ch.k_to == 4
    assert ex.seat_hold == 300 and ex.transient == 0, "NOT a room: transient (room_mib / room_in_use / pass_start) never sees it"
    assert ke.room_in_use(ex) is False
    assert ex.need_bytes() == 300 and ex.k_for(ex.tokens) == 4, "the level arithmetic pays it (it is part of the need)"
    assert int(w.ex.arena.rows_on) == 4


def test_a_room_beside_the_hold_stacks_on_it_and_the_give_back_never_maps_over_the_held_place(monkeypatch):
    monkeypatch.setattr(ke, "room_hold_s", lambda: 0.0)   # the room's own stabilization window is not under test (a seat hold never meets it)
    w = K26._world()
    ex = w.ex
    ex.set_seat_hold(300)
    assert ex.k == 4
    ex.set_transient(200)                  # a chunk room of 200 B more: 1 more slot per layer
    assert ex.k == 3 and ex.transient == 200 and ex.seat_hold == 300
    ex.set_transient(0)                    # the room goes home: the rows come back only down to the hold's level
    assert ex.k == 4 and ex.transient == 0 and ex.seat_hold == 300


def test_seat_hold_back_to_zero_maps_the_rows_again_and_a_refused_hold_restores_the_field():
    w = K26._world()
    ex = w.ex
    ex.set_seat_hold(300)
    ex.set_seat_hold(0)
    assert ex.k == 6 and ex.seat_hold == 0
    with pytest.raises(ke.ElasticRefused):
        ex.set_seat_hold(10_000)           # more than every slot can free
    assert ex.seat_hold == 0 and ex.k == 6, "the field is restored"
    w.state["busy"] = "the swap cascade is staging_down"
    with pytest.raises(ke.ElasticRefused):
        ex.set_seat_hold(300)
    assert ex.seat_hold == 0 and ex.k == 6


def test_mutant_a_hold_folded_into_the_room_is_caught():
    """MUTANT: the hold lands in ``transient`` -- the room mirror would count the seats' bytes as a pass's room (the double count). The test body is red against it."""
    w = K26._world()
    ex = w.ex
    ex.set_seat_hold(300)
    mutant_transient = ex.seat_hold            # what a folded implementation would show
    with pytest.raises(AssertionError):
        assert mutant_transient == ex.transient, "unreachable in the real code"
    assert ex.transient == 0


# ---------------------------------------------------------------------------------------------------------------------------------------------
# the runtime: engage during the warm phases
# ---------------------------------------------------------------------------------------------------------------------------------------------
class FakeEx:
    """The arena's side as the runtime sees it: ``set_seat_hold`` recorded into the shared order log."""

    LANE = "KV-AHEAD: 40 room victim(s) are moving to free partner places over the lane (a foreign cascade job 3 in flight)"

    def __init__(self, log, refuse=False, open_n=0, open_text=None, free_mib=None, max_hold=None, stale=False, refuse_shrink=False, free_none_after_calls=None):
        self.log, self.calls, self.refuse = log, [], refuse
        self.seat_hold = 0
        self.free_none_after_calls = free_none_after_calls    # hp7: the driver's free goes unreadable from the Nth arena order on (None = never)
        # formhp-holdpartial-1111 (review B1/B2): the arena's side of the driver's free. ``free_mib`` = the driver's free while the FIRST accepted hold stands; the arena that takes rows back
        # on a shrink makes it fall by the difference (``stale``: a read that lags, e.g. a map-up still on its way). ``max_hold`` = the biggest place the host slots can pay (bytes).
        self.free_mib, self.max_hold, self.stale, self.p_first, self.refuse_shrink = free_mib, max_hold, stale, None, refuse_shrink
        self.v100_room = types.SimpleNamespace(ticks=0, _room_verdict_gen=0, records_sent=0, control=None)   # the cascade driver's progress words
        self.busy_calls = 0
        self.open_n = open_n                    # the first N grows are refused for the lane (an open question)
        self.open_text = open_text or self.LANE

    def mapup_busy(self):
        self.busy_calls += 1                    # the real one counts a refusal at EVERY call: the signature must never call it
        return None

    def set_seat_hold(self, nbytes):
        self.calls.append(int(nbytes))
        self.log.append(("hold", int(nbytes)))
        if self.refuse and nbytes > 0:
            raise ke.ElasticRefused("no host slot count frees the place")
        if nbytes > 0 and self.open_n > 0:
            self.open_n -= 1
            raise ke.ElasticRefused(self.open_text)
        if self.max_hold is not None and nbytes > self.max_hold:
            raise ke.ElasticRefused(f"no host slot count frees {int(nbytes) >> 20} MiB of seat place beside the KV stage")
        if self.refuse_shrink and 0 < nbytes < self.seat_hold:
            raise ke.ElasticRefused("no host slot count pays the smaller place (test)")
        if self.p_first is None and nbytes > 0:
            self.p_first = int(nbytes)
        self.seat_hold = int(nbytes)

    def free_now(self):
        if self.free_mib is None:
            return None
        if self.free_none_after_calls is not None and len(self.calls) >= self.free_none_after_calls:
            return None                                       # hp7: the free read goes unreadable once N arena orders are in the log
        if self.stale or self.p_first is None:
            return float(self.free_mib)
        return float(self.free_mib) - (self.p_first - self.seat_hold) / float(1 << 20)   # a shrink gave rows back to the arena: that much VRAM is taken again


def _rt_warm(*, free_mib=2000.0, refuse=False, with_ex=True, pending=True, boss=None, open_n=0, open_text=None, sig=None, max_hold=None, stale=False, refuse_shrink=False, free_none_after_calls=None):
    zp = D._zp(cap=8)
    log = []
    a = D._alloc(size=40, hot=zp.a_cap)
    ex_thread = D.SyncExecutor()
    ops = D.FakeOps(log)
    ops.alloc, ops.zp = a, zp
    mapper = FS.SeatMapper(ops, lambda: ex_thread, notify=lambda k: log.append(("wake", k)))
    boss = D.FakeBoss() if boss is None else boss
    rt = FS.SeatRuntime(zp, a, mapper, per_pair_mib={0: 704.0}, boss=boss, fence=lambda: D.Fence(log))
    fex = FakeEx(log, refuse=refuse, open_n=open_n, open_text=open_text, free_mib=free_mib, max_hold=max_hold, stale=stale, refuse_shrink=refuse_shrink, free_none_after_calls=free_none_after_calls)
    if with_ex:
        rt.hold_ex = fex
    if sig is not None:
        rt.hold_sig = lambda: sig[0]
    rt.driver_free = (lambda: fex.free_now()) if free_mib is not None else (lambda: free_mib)
    FS.install(rt)
    FS._WARM["pending"] = pending
    rt.engage(0)
    rt.tick(0)
    return rt, a, log, fex, boss


def test_engage_in_the_warm_phases_holds_first_then_maps_every_pair_to_the_cap(caplog):
    with caplog.at_level(logging.INFO, logger=FS.logger.name):
        rt, a, log, fex, boss = _rt_warm(free_mib=6000.0)
    zp = rt.zp
    pairs = zp.pairs
    assert rt.granted == zp.cap_seats == 8, "the warm phases bs 7/8 find their seats"
    order = [e for e in log if e[0] in ("hold", "map", "unmap")]
    i_hold = order.index(next(e for e in order if e[0] == "hold"))
    maps = [i for i, e in enumerate(order) if e[0] == "map"]
    assert maps and i_hold < min(maps), "the arena gave the place BEFORE the first pair was mapped"
    need_pairs = pairs - 0
    assert fex.calls[0] == int(704.0 * need_pairs * MIB) and fex.seat_hold == fex.calls[0]
    ask = boss.asks[-1]
    assert ask.hold is True and ask.n_want == 8 and ask.mib == {0: 704.0 * need_pairs}
    assert rt._hold_mib == 704.0 * need_pairs and FS.warm_pending() is True
    assert any(r.getMessage().startswith("FORMHP-SEATS HOLD warmup held=") and "released_at=-" in r.getMessage() for r in caplog.records)
    assert rt.want(8) == 8 and len(boss.asks) == 1, "no seat_book at the phases: the seats are there"


def test_the_physical_limit_below_the_hard_floor_is_not_mapped_and_named(caplog):
    with caplog.at_level(logging.INFO, logger=FS.logger.name):
        rt, a, log, fex, boss = _rt_warm(free_mib=300.0)   # the driver's free after the arena gave the place: less than the pairs + the 400 floor
    assert rt.granted == 2 and not [e for e in log if e[0] == "map"], "nothing mapped"
    assert fex.calls[0] > 0 and fex.calls[-1] == 0 and fex.seat_hold == 0, "the arena's hold is given back"
    assert FS.warm_pending() is False and rt._hold_mib == 0.0, "the engage stands as before: the seats follow the demand"
    assert any("HOLD warmup NOT held" in r.getMessage() and "hard floor" in r.getMessage() for r in caplog.records)
    assert not boss.asks, "no seat was booked for a hold that was not mapped"


def test_the_free_that_just_leaves_the_floor_is_enough(monkeypatch):
    need = 704.0 * D._zp(cap=8).pairs
    rt, *_ = _rt_warm(free_mib=need + H.NEAR_OOM_MIB)
    assert rt.granted == 8
    monkeypatch.setenv("FLLIPER_FORMHP_SEATS_HOLD_PARTIAL", "0")   # formhp-holdpartial-1111: the all-or-nothing form is the switch-off path
    FS._WARM.update(pending=False, over=False, peak=0)
    rt2, *_ = _rt_warm(free_mib=need + H.NEAR_OOM_MIB - 1.0)
    assert rt2.granted == 2


def test_no_seat_hold_on_the_executor_the_engage_stands_as_before_and_seats_7_8_are_unreachable(caplog):
    """MUTANT of the arena side (no ``set_seat_hold``): nothing is held, nothing is mapped, bs 7/8 stay unreachable (as in 7xc3c)."""
    with caplog.at_level(logging.INFO, logger=FS.logger.name):
        rt, a, log, fex, boss = _rt_warm(with_ex=False)
    # (no executor installed under KE.installed() in a unit test: the lookup answers None)
    assert rt.granted == 2 and FS.warm_pending() is False and not fex.calls
    assert any("no KVELASTIC executor with set_seat_hold" in r.getMessage() for r in caplog.records)
    refused, *_ = _rt_warm(refuse=True)
    assert refused.granted == 2 and FS.warm_pending() is False


def test_hold_off_by_switch_or_outside_the_warm_phases_is_the_old_engage(monkeypatch):
    monkeypatch.setattr(CW, "enabled", lambda: True)
    rt, a, log, fex, boss = _rt_warm(pending=False)
    assert rt.granted == 2 and not fex.calls and rt._hold_mib == 0.0
    monkeypatch.setenv("FLLIPER_FORMHP_SEATS_HOLD_WARMUP", "0")
    sched = types.SimpleNamespace(server_args=types.SimpleNamespace(speculative_algorithm="DFLASH"))
    assert FS._warm_expected(sched) is False
    monkeypatch.setenv("FLLIPER_FORMHP_SEATS_HOLD_WARMUP", "1")
    assert FS._warm_expected(sched) is True
    monkeypatch.delenv("FLLIPER_FORMHP_DRAFTER", raising=False)
    eagle = types.SimpleNamespace(server_args=types.SimpleNamespace(speculative_algorithm="EAGLE"))
    assert FS._warm_expected(eagle) is False                             # an EAGLE drafter the boot stage does not warm
    # qwen-mtp-1224: the boot warms the MTP drafter's keys too (formhp_cxxwarm.drafter_kind), for 1 .. max requests -- its phases need the seats as much
    monkeypatch.setenv("FLLIPER_FORMHP_DRAFTER", "mtp")
    assert CW.drafter_kind(eagle.server_args) == "mtp" and FS._warm_expected(eagle) is True
    assert FS._warm_expected(types.SimpleNamespace(server_args=types.SimpleNamespace(speculative_algorithm="NEXTN"))) is True
    FS._WARM["over"] = True
    assert FS._warm_expected(sched) is False


# ---------------------------------------------------------------------------------------------------------------------------------------------
# no shrink in the hold; the first foreign rid ends it
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_no_request_end_shrink_while_the_hold_stands():
    rt, a, log, fex, boss = _rt_warm(free_mib=6000.0)
    n0 = len(boss.returns)
    log.clear()
    for _ in range(5):                                   # the 37 request-end shrinks of 7xc3c
        rt.note_request_end()
        rt.tick(0)
    assert rt.granted == 8 and len(boss.returns) == n0 and not [e for e in log if e[0] == "unmap"]
    assert rt._end_flag is True, "the end stays remembered: the shrink comes at the hold's end"


def test_mutant_shrinking_inside_the_hold_is_caught(monkeypatch):
    """MUTANT: ``tick`` ignores the hold (the old per-request shrink). The previous test's assertion is red against it."""
    rt, a, log, fex, boss = _rt_warm(free_mib=6000.0)
    FS._WARM["pending"] = False                       # what a tick that ignores the flag sees
    rt.note_request_end()
    rt.tick(0)
    FS._WARM["pending"] = True
    with pytest.raises(AssertionError):
        assert rt.granted == 8, "a request end shrank the held seats"


def test_a_foreign_rid_ends_the_hold_warm_health_and_warmup_rids_do_not(caplog):
    rt, a, log, fex, boss = _rt_warm(free_mib=6000.0)
    for rid in ("formhp-cxxwarm-growbs-greedy-bs8-0", "HEALTH_CHECK_abc", "boot-warmup-1"):
        FS.note_request_in(rid)
        assert FS.warm_pending() is True, rid
    with caplog.at_level(logging.INFO, logger=FS.logger.name):
        FS.note_request_in("agent-7f3")
    assert FS.warm_pending() is False and FS._WARM["over"] is True and rt._end_flag is True
    assert any("HOLD warmup released_at=foreign_rid rid=agent-7f3" in r.getMessage() for r in caplog.records)
    held = fex.seat_hold
    rt.tick(1)                                          # the next tick: the seats shrink to the ones in use (1 live)
    rt.tick(1)                                          # the unmap's end is read
    assert rt.granted < 8 and rt.mapped_pairs < rt.zp.pairs, "the seats shrank"
    assert fex.seat_hold < held, "the arena's hold followed what is mapped"
    assert fex.calls[-1] == fex.seat_hold
    assert [r for r in boss.returns if r[1] == "warm_end"], "the shrink's cause is named warm_end"


def test_the_hold_follows_what_stays_mapped_never_below_it(caplog):
    """A shrink that strands a pair (a live state): the arena keeps the place of the pairs still mapped above the engage's pairs (the arena maps rows into FREE bytes only)."""
    rt, a, log, fex, boss = _rt_warm(free_mib=6000.0)
    held_pairs = rt.mapped_pairs - rt._hold_base_pairs
    assert held_pairs == rt.zp.pairs
    FS.note_request_in("agent-1")
    rt.mapped_pairs = rt._cap_pairs = rt.zp.pairs - 1    # as if one pair is gone (the unmap job's result), one still mapped above the base
    rt.mapped_pairs = max(rt.mapped_pairs, 1)
    rt._hold_release_step("request_end")
    want = 704.0 * (rt.mapped_pairs - rt._hold_base_pairs)
    assert fex.seat_hold == int(want * MIB) and rt._hold_mib == want
    rt._hold_release_step("request_end")                 # asked again: nothing to move
    assert fex.calls[-1] == int(want * MIB)


def test_mutant_the_end_is_never_triggered_is_caught(monkeypatch):
    rt, a, log, fex, boss = _rt_warm(free_mib=6000.0)
    monkeypatch.setattr(FS, "note_request_in", lambda rid: None)    # the intake never tells
    FS.note_request_in("agent-9")
    rt.note_request_end()
    rt.tick(1)
    with pytest.raises(AssertionError):
        assert FS.warm_pending() is False, "the hold ended"
    assert rt.granted == 8


def test_the_first_foreign_rid_is_remembered_also_without_a_hold_and_a_late_engage_never_holds(monkeypatch):
    """Review N4: ``_warm_expected`` only until the first foreign rid -- an unusually late engage after foreign load must not hold."""
    monkeypatch.setattr(CW, "enabled", lambda: True)
    sched = types.SimpleNamespace(server_args=types.SimpleNamespace(speculative_algorithm="DFLASH"))
    FS._WARM["pending"] = False
    FS.note_request_in("formhp-cxxwarm-x")
    FS.note_request_in("HEALTH_CHECK_1")
    assert FS._WARM["over"] is False and FS._warm_expected(sched) is True
    FS.note_request_in("agent-1")
    assert FS._WARM["over"] is True and FS._warm_expected(sched) is False
    FS.note_request_in("anything")           # one dict read from here on
    assert FS._WARM["pending"] is False


def test_the_scheduler_intake_calls_it():
    import inspect

    from flliper.srt.managers import scheduler as S

    src = inspect.getsource(S.Scheduler.handle_generate_request)
    assert "note_request_in(recv_req.rid)" in src and src.index("note_request_in") < src.index("_handle_generate_request_impl")


# ---------------------------------------------------------------------------------------------------------------------------------------------
# CATCHUP and status
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_catchup_skips_batch_sizes_whose_seats_were_never_granted():
    warm = [("tail", "bs6/track=True/interval=256/narrow"), ("tail", "bs7/track=True/interval=256"), ("prep", "bs8/block8/x"),
            ("tail", "bs8/track=True/interval=256/narrow/sampling=selacc")]
    keep, skipped = CW.skip_ungranted(warm, {"seats_peak": 6})
    assert [k for _kind, k in keep] == ["bs6/track=True/interval=256/narrow"] and skipped == [7, 8]
    keep, skipped = CW.skip_ungranted(warm, {"seats_peak": 8})
    assert keep == warm and skipped == []
    keep, skipped = CW.skip_ungranted(warm, {"seats_peak": 0})
    assert keep == warm and skipped == [], "peak unknown: nothing skipped"
    assert CW.skip_ungranted(warm, None) == (warm, [])


def test_status_carries_the_seats_peak():
    FS._WARM["peak"] = 8
    assert CW.status(types.SimpleNamespace())["seats_peak"] == 8
    FS._WARM["peak"] = 0
    assert CW.status(types.SimpleNamespace())["seats_peak"] == 0


def test_the_run_loop_logs_the_skip_and_does_not_run_the_phases(monkeypatch, caplog):
    src = __import__("inspect").getsource(CW._run)
    assert "skip_ungranted(warm, st_c)" in src and "CATCHUP skipped bs" in src


def test_the_map_peak_is_tracked_by_the_runtime():
    rt, a, log, fex, boss = _rt_warm(free_mib=6000.0)
    assert FS.seats_peak() == 8


# ---------------------------------------------------------------------------------------------------------------------------------------------
# the household
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_the_household_books_the_hold_as_the_seats_own_bytes_never_as_a_room():
    H.reset_for_tests()
    h = H.arm(0, 32607.0)
    h.measure(free_mib=1200.0, src={"frei": "test"}, move_ms_per_slot=0.0)
    boss = H.BOSS
    boss._seat_mib.clear()
    room0 = h.snapshot.room_mib()
    g = boss.seat_book(H.SeatAsk(n_live=0, n_want=8, mib={0: 2112.0}, why="warm hold", base=6, hold=True))
    assert g.ok and g.rule == "warm-hold" and "seats held for warmup" in g.reason and boss.seat_booked_mib(0) == 2112.0
    boss.seat_hold_note(2112.0, "engage")
    live = boss.brief_table()["0"]["live"] if hasattr(boss, "brief_table") else None
    assert boss._seat_held_mib == 2112.0 and h.snapshot.room_mib() == room0, "the room mirror never changed"
    boss.seat_hold_note(0.0, "foreign_rid")
    assert boss._seat_held_mib == 0.0
    assert live is None or "seats_held_for_warmup" in live


def test_the_labels_say_chunk_fit_avail_where_it_is_not_nvml():
    import inspect

    src = inspect.getsource(H.Hauptverteiler._seat_explore_hold)
    assert "chunk-fit avail" in src and "NVML {" not in src and "NVML-Messung" not in src, "no NVML measurement claimed in the refusal / booking texts"


# ---------------------------------------------------------------------------------------------------------------------------------------------
# V1a: the hold is a room-like lend (lane, nocpu, partner places first)
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_v1a_the_grow_holds_the_lane_for_a_seat_hold_like_for_a_room():
    import inspect

    assert '"seat-hold"' in inspect.getsource(ke.HostKvElastic._grow).split("grow_lane_on()")[0].splitlines()[-1], "the lane condition names the seat hold"
    d, ex = GL._stub(room_floor=0)
    ex.room_ctx = None
    msg = ex._lane_hold(200, "seat-hold")
    assert msg and msg.startswith(ke.AHEAD_REFUSAL) and ke.LANE_REFUSAL_MARK in msg, "waits for the room job instead of running over the CPU tier"
    assert ex._lane_wait["nocpu"] is True and ke.LEND_NOCPU["waits"] == 1, "nocpu: partner places first, the move is never braked"
    d2, ex2 = GL._stub(room_floor=0)
    ex2.room_ctx = None
    ex2._lane_hold(200, "stage")
    assert not (ex2.__dict__.get("_lane_wait") or {}).get("nocpu"), "(a stage grow is the other rule)"


def test_v1a_demoted_to_the_cpu_is_zero_while_partner_places_are_free_after_the_commit_the_grow_runs():
    d, ex = GL._stub(room_floor=0)
    ex.room_ctx = None
    assert ex._lane_hold(200, "seat-hold"), "held while the victims have free partner places"
    t = d.executor.tables
    for l, vs in ex.vic.items():                           # the room job committed: every victim sits on a partner place
        for e in vs:
            t.tier_of[l][e] = GL.T4
    vr.STATS["out_jobs"] += 1
    vr.STATS["out_launched"] += 1
    vr.STATS["out_moves"] += sum(len(v) for v in ex.vic.values())
    assert ex._lane_hold(200, "seat-hold") is None, "the grow runs: no host victim is left to demote to the CPU tier"
    assert ke.LEND_NOCPU["moved"] == 4


def test_v1a_no_free_place_goes_to_the_cpu_tier_named_physics():
    d, ex = GL._stub(room_floor=0, spare=())                 # no free partner place at all: the only way to the CPU tier, named
    ex.room_ctx = None
    assert ex._lane_hold(200, "seat-hold") is None and ex._lane_note[0] == "physics", "the grow runs over the CPU tier, named physics"


def test_v1a_mutant_without_the_lane_is_caught():
    """MUTANT = the old condition (stage / room only): a seat hold grows without ``_lane_hold`` and its victims go straight to the CPU tier. The check is the source condition."""
    import inspect

    src = inspect.getsource(ke.HostKvElastic._grow)
    assert 'why in ("stage", "room", "seat-hold")' in src
    mutant = src.replace('why in ("stage", "room", "seat-hold")', 'why in ("stage", "room")')
    assert '"seat-hold"' not in mutant.split("grow_lane_on()")[0], "the mutant has no lane for a seat hold"
    assert 'str(why) == "seat-hold"' in inspect.getsource(ke.HostKvElastic._lane_hold_wait)   # 7xc5c: formhp-roomoom-1110 split _lane_hold into the wrapper + _lane_hold_wait (the seat-hold rule lives in the wait)


# ---------------------------------------------------------------------------------------------------------------------------------------------
# V1b: a lane / busy refusal is an open question, asked again at the event
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_v1b_a_lane_refusal_leaves_the_question_open_and_the_next_event_asks_again(caplog):
    sig = [(0, 0, False)]
    with caplog.at_level(logging.INFO, logger=FS.logger.name):
        rt, a, log, fex, boss = _rt_warm(free_mib=6000.0, open_n=1, sig=sig)
    assert rt._hold_ask is True and FS.warm_pending() is True and rt.granted == 2 and not boss.asks, "not a failure: nothing mapped, nothing booked, the hold stands as a question"
    assert any("HOLD warmup OPEN" in r.getMessage() for r in caplog.records) and not any("NOT held" in r.getMessage() for r in caplog.records)
    assert rt.pending() is False, "no event moved: no clock, no poll"
    rt.tick(0)
    assert rt.granted == 2 and len(fex.calls) == 1
    sig[0] = (1, 0, False)                               # a lane commit (formhp_v100_room.STATS['out_jobs'])
    assert rt.pending() is True
    with caplog.at_level(logging.INFO, logger=FS.logger.name):
        rt.tick(0)
    assert rt.granted == 8 and rt._hold_ask is False and rt._hold_mib > 0, "the hold stands now"
    assert fex.calls[0] == fex.calls[1] > 0, "the same place asked again"
    assert any("HOLD warmup asked again" in r.getMessage() for r in caplog.records)
    assert any("HOLD warmup held=" in r.getMessage() and "asks=1" in r.getMessage() for r in caplog.records)


def test_v1b_a_map_up_finishing_is_an_event_too_and_every_refusal_is_asked_again():
    sig = [(0, 0, True)]
    rt, a, log, fex, boss = _rt_warm(free_mib=6000.0, open_n=2, sig=sig,
                                     open_text="a map-up to 41 rows runs on the map thread (committed at the next round boundary)")
    assert rt._hold_ask is True
    sig[0] = (0, 1, False)                               # the map-up finished
    rt.tick(0)
    assert rt._hold_ask is True and rt.granted == 2, "refused a second time: the question stays open"
    sig[0] = (1, 1, False)
    rt.tick(0)
    assert rt.granted == 8 and rt._hold_ask is False and len(fex.calls) == 3


def test_v1b_a_final_refusal_physics_is_named_not_asked_again(caplog):
    with caplog.at_level(logging.INFO, logger=FS.logger.name):
        rt, a, log, fex, boss = _rt_warm(free_mib=6000.0, refuse=True)
    assert rt._hold_ask is False and FS.warm_pending() is False and rt.granted == 2
    assert any("NOT held" in r.getMessage() and "final" in r.getMessage() for r in caplog.records)


def test_v1b_the_hold_end_closes_an_open_question_named(caplog):
    rt, a, log, fex, boss = _rt_warm(free_mib=6000.0, open_n=5, sig=[(0, 0, False)])
    assert rt._hold_ask is True
    with caplog.at_level(logging.INFO, logger=FS.logger.name):
        FS.note_request_in("agent-1")
    assert rt._hold_ask is False and FS.warm_pending() is False and rt.granted == 2
    assert any("NOT held" in r.getMessage() and "warm phases ended before the arena could place it" in r.getMessage() for r in caplog.records)
    assert rt.pending() is False


def test_v1b_mutant_a_refusal_as_a_failure_is_caught(monkeypatch):
    """MUTANT: every refusal is final (the first version: one try at the engage). The first V1b test's assertion is red against it."""
    monkeypatch.setattr(FS.SeatRuntime, "_hold_retryable", staticmethod(lambda exc: False))
    monkeypatch.setenv("FLLIPER_FORMHP_SEATS_HOLD_PARTIAL", "0")   # formhp-holdpartial-1111: with partial on a final refusal of the full place is followed by a smaller ask
    rt, a, log, fex, boss = _rt_warm(free_mib=6000.0, open_n=1, sig=[(0, 0, False)])
    with pytest.raises(AssertionError):
        assert rt._hold_ask is True, "the question stayed open"
    assert FS.warm_pending() is False and rt.granted == 2


def test_v1b_the_seat_job_in_flight_defers_the_question():
    rt, a, log, fex, boss = _rt_warm(free_mib=6000.0, open_n=1, sig=[(0, 0, False)])
    rt.inflight = object()
    rt._hold_ask = False
    rt._hold_try(first=False)
    assert rt._hold_ask is True and len(fex.calls) == 1, "asked again after the job's event, no second grow beside it"
    rt.inflight = None


def test_n3_the_release_line_names_held_for_s(caplog):
    rt, a, log, fex, boss = _rt_warm(free_mib=6000.0)
    with caplog.at_level(logging.INFO, logger=FS.logger.name):
        FS.note_request_in("agent-7")
    assert any("released_at=foreign_rid" in r.getMessage() and "held_for_s=" in r.getMessage() for r in caplog.records)


# ---------------------------------------------------------------------------------------------------------------------------------------------
# V2: the event set of the open question is wide enough (the lane's target lives 5 s, the stall nets tick with the cascade)
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_v2_without_a_commit_the_hold_asks_again_at_the_cascades_ticks():
    rt, a, log, fex, boss = _rt_warm(free_mib=6000.0, open_n=1)            # the REAL signature (no seam)
    assert rt._hold_ask is True and rt.granted == 2 and rt.pending() is False, "nothing moved yet"
    fex.v100_room.ticks += ke.LANE_JOB_TICKS                                 # 256 cascade ticks, no committed room job
    assert rt.pending() is True
    rt.tick(0)
    assert rt.granted == 8 and rt._hold_ask is False and len(fex.calls) == 2, "asked again at the 256th tick (the stall nets run at a retry)"


def test_v2_the_verdict_generation_and_the_record_signature_are_events_too():
    rt, a, log, fex, boss = _rt_warm(free_mib=6000.0, open_n=2)
    fex.v100_room._room_verdict_gen += 1
    assert rt.pending() is True
    rt.tick(0)
    assert rt._hold_ask is True and rt.granted == 2, "refused again: the question stays open"
    fex.v100_room.records_sent += 1
    assert rt.pending() is True
    rt.tick(0)
    assert rt.granted == 8


def test_v2_the_end_of_the_seat_job_a_question_waits_behind_is_an_event():
    rt, a, log, fex, boss = _rt_warm(free_mib=6000.0, open_n=1)
    rt._hold_ask = False
    rt.inflight = object()                                                   # a normal seat job is in flight: the question is deferred
    rt._hold_try(first=False)
    assert rt._hold_ask is True and len(fex.calls) == 1
    assert rt.pending() is False
    rt.inflight = None
    rt._job_done_n += 1                                                      # the job was read (``_done``)
    assert rt.pending() is True
    rt.tick(0)
    assert rt.granted == 8


def test_v2_the_signature_never_calls_mapup_busy_and_reads_the_map_up_in_flight_directly():
    rt, a, log, fex, boss = _rt_warm(free_mib=6000.0, open_n=1)
    s0 = rt._hold_sig_now()
    for _ in range(5):
        rt._hold_sig_now()
        rt.pending()
    assert fex.busy_calls == 0, "mapup_busy() would raise counters['mapup_refused'] at every call"
    fex._mapup = {"fut": None}                                               # a map-up in flight
    assert rt._hold_sig_now() != s0


def test_v3_fewer_than_256_ticks_without_a_lane_event_ask_nothing_256_ask_exactly_once():
    rt, a, log, fex, boss = _rt_warm(free_mib=6000.0, open_n=3)
    n0 = len(fex.calls)
    for _ in range(ke.LANE_JOB_TICKS - 1):
        fex.v100_room.ticks += 1                                             # a round boundary / an idle step each
        assert rt.pending() is False
        rt.tick(0)
    assert len(fex.calls) == n0 and rt._hold_asks == 0, "no poll in an event's clothes: no retry below one stall-net step"
    fex.v100_room.ticks += 1                                                 # the 256th
    assert rt.pending() is True
    rt.tick(0)
    assert len(fex.calls) == n0 + 1 and rt._hold_asks == 1, "exactly one retry"
    assert rt._hold_ask is True and rt.pending() is False, "refused again: the question stands, nothing more until the next step"
    for _ in range(ke.LANE_JOB_TICKS - 1):
        fex.v100_room.ticks += 1
        rt.tick(0)
    assert rt._hold_asks == 1
    fex.v100_room.ticks += 1
    rt.tick(0)
    assert rt._hold_asks == 2


def test_v3_the_lane_target_falling_away_is_exactly_one_event():
    rt, a, log, fex, boss = _rt_warm(free_mib=6000.0, open_n=2)
    fex._ahead = {"lane_wait": True}                                         # the lane's target stands (set by the refused grow)
    rt._hold_sig = rt._hold_sig_now()                                        # (as the question was asked with the target standing)
    assert rt.pending() is False
    fex._ahead = {}                                                          # urgent_until ran out / ahead_tick let it go
    assert rt.pending() is True
    rt.tick(0)
    assert rt._hold_asks == 1 and len(fex.calls) == 2, "the engage's ask and exactly one retry (refused again: open_n=2)"
    n = len(fex.calls)
    rt.tick(0)
    rt.tick(0)
    assert len(fex.calls) == n, "one ask for the tip, none while nothing moves"


def test_v3_the_info_lines_are_written_the_1st_and_every_64th(caplog):
    with caplog.at_level(logging.INFO, logger=FS.logger.name):
        rt, a, log, fex, boss = _rt_warm(free_mib=6000.0, open_n=1000)
        for i in range(130):
            fex.v100_room._room_verdict_gen += 1
            rt.tick(0)
    opens = [r.getMessage() for r in caplog.records if "HOLD warmup OPEN" in r.getMessage()]
    asks = [r.getMessage() for r in caplog.records if "HOLD warmup asked again" in r.getMessage()]
    assert rt._hold_asks == 130 and len(asks) == 3 and "ask 1)" in asks[0] and "ask 64)" in asks[1] and "ask 128)" in asks[2]
    assert len(opens) == 3 and "open 1," in opens[0] and "open 64," in opens[1] and "open 128," in opens[2]


def test_v3_mutant_raw_ticks_are_caught(monkeypatch):
    """MUTANT = ``drv.ticks`` raw in the signature (the V2 form: a round-clock poll in an event's clothes). A single tick must not be an event; red against it."""
    orig = FS.SeatRuntime._hold_sig_now

    def raw(self):
        t = orig(self)
        ex = self._seat_ex()
        return None if t is None else (t[0], t[1], t[2], int(ex.v100_room.ticks)) + tuple(t[4:])

    monkeypatch.setattr(FS.SeatRuntime, "_hold_sig_now", raw)
    rt, a, log, fex, boss = _rt_warm(free_mib=6000.0, open_n=3)
    fex.v100_room.ticks += 1
    with pytest.raises(AssertionError):
        assert rt.pending() is False, "a single tick must not be an event"


# ---------------------------------------------------------------------------------------------------------------------------------------------
# formhp-bootfix-1110 (1): 7xc5 (9165f2a639) "HOLD warmup NOT held ... no host slot count frees 2112 MiB of seat place" -- the ask ran while the
# 12224-row warm chunk's room (11721 MiB) was LENT; room + hold together are no slot count's place, the room alone is. That is a wait for the room's hand-back, not physics.
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_bootfix_a_hold_that_only_the_lent_room_blocks_is_a_wait_for_the_hand_back_not_physics(monkeypatch):
    monkeypatch.setattr(ke, "room_hold_s", lambda: 0.0)   # the room's own stabilization window is not under test
    w = K26._world()                       # freed(k) = (6-k) * 200, every slot gone = 1200 B
    ex = w.ex
    ex.set_transient(1000)                 # a lent chunk room: 5 slots/layer
    assert ex.transient == 1000 and ex.k == 1
    with pytest.raises(ke.ElasticRefused) as ei:
        ex.set_seat_hold(300)              # 1000 + 300 > 1200: no slot count pays both
    t = str(ei.value)
    assert "chunk room" in t and "hand-back" in t, t
    assert FS.SeatRuntime._hold_retryable(ei.value) is True, "an open question for the room's hand-back, never final"
    assert ex.seat_hold == 0 and ex.transient == 1000 and ex.k == 1, "the field is restored, the room stands untouched"
    ex.set_transient(0)                    # the room goes home
    ex.set_seat_hold(300)
    assert ex.seat_hold == 300 and ex.k == 4, "the same ask is paid once the room is back"


def test_bootfix_a_hold_that_no_slot_count_pays_even_without_the_room_stays_final_physics():
    w = K26._world()
    ex = w.ex
    ex.set_transient(200)
    with pytest.raises(ke.ElasticRefused) as ei:
        ex.set_seat_hold(10_000)           # more than every slot can free, room or not
    assert "no host slot count" in str(ei.value)
    assert FS.SeatRuntime._hold_retryable(ei.value) is False
    assert ex.seat_hold == 0 and ex.transient == 200


def test_bootfix_the_room_handed_back_is_an_event_of_the_open_hold_question():
    rt, a, log, fex, boss = _rt_warm(free_mib=6000.0, open_n=1)             # the REAL signature (no seam)
    assert rt._hold_ask is True and rt.pending() is False
    fex.transient = 11721 * MIB                                              # a chunk room lent while the question stands: not an event of its own ...
    assert rt.pending() is True, "... the room's size moving IS one (lend and hand-back)"
    rt.tick(0)
    assert rt._hold_ask is False and rt.granted == 8, "asked again, held"


def test_bootfix_mutant_final_refusal_with_the_room_lent_is_caught(monkeypatch):
    """MUTANT = the old ``set_seat_hold``: every unpayable ask raises the final physics text, room lent or not. The first bootfix test is red against it."""
    orig = ke.HostKvElastic.set_seat_hold

    def old(self, nbytes):
        try:
            return orig(self, nbytes)
        except ke.ElasticRefused as exc:
            if "hand-back" in str(exc):
                raise ke.ElasticRefused(f"no host slot count frees {int(nbytes) >> 20} MiB of seat place beside the KV stage")
            raise

    monkeypatch.setattr(ke.HostKvElastic, "set_seat_hold", old)
    w = K26._world()
    w.ex.set_transient(1000)
    with pytest.raises(ke.ElasticRefused) as ei:
        w.ex.set_seat_hold(300)
    with pytest.raises(AssertionError):
        assert FS.SeatRuntime._hold_retryable(ei.value) is True


def test_bootfix_mutant_a_signature_without_the_room_is_caught(monkeypatch):
    """MUTANT = the signature of before (no room size): the lend / hand-back is no event and the question sleeps until the next lane event. Red against it."""
    orig = FS.SeatRuntime._hold_sig_now
    monkeypatch.setattr(FS.SeatRuntime, "_hold_sig_now", lambda self: (lambda t: None if t is None else t[:-1])(orig(self)))
    rt, a, log, fex, boss = _rt_warm(free_mib=6000.0, open_n=1)
    fex.transient = 11721 * MIB
    with pytest.raises(AssertionError):
        assert rt.pending() is True


# ---------------------------------------------------------------------------------------------------------------------------------------------
# formhp-holdpartial-1111: the cap's seats do not fit the card (32 seats on the 5090) -> hold the most pairs that fit, not none
# ---------------------------------------------------------------------------------------------------------------------------------------------
PAIR = 704.0


def _fresh_warm_state():
    FS._WARM.update(pending=False, over=False, peak=0)


def test_hp1_the_arena_that_refuses_the_full_place_for_good_is_asked_for_fewer_pairs(caplog, monkeypatch):
    """B3: "no host slot count frees ..." is final for THAT place -- the partial hold starts at the arena's ask, with a falling pair count."""
    monkeypatch.delenv("FLLIPER_FORMHP_SEATS_HOLD_PARTIAL", raising=False)
    zp = D._zp(cap=8)
    assert zp.pairs == 3
    with caplog.at_level(logging.INFO, logger=FS.logger.name):
        rt, a, log, fex, boss = _rt_warm(free_mib=6000.0, max_hold=int(PAIR * 2 * MIB))      # the host slots can pay two pairs, not three
    assert fex.calls[:2] == [int(PAIR * 3 * MIB), int(PAIR * 2 * MIB)], "the full place was asked first, refused, then two pairs"
    assert rt.granted == zp.seats_for_pairs(2) < zp.cap_seats and fex.seat_hold == int(PAIR * 2 * MIB)
    assert rt._hold_mib == PAIR * 2 and FS.warm_pending() is True and rt._hold_partial_n == 1
    ask = boss.asks[-1]
    assert ask.hold is True and ask.mib == {0: PAIR * 2} and ask.n_want == zp.seats_for_pairs(2)
    assert [e for e in log if e[0] == "map"], "the pairs were mapped"
    assert any("HOLD warmup PARTIAL: 2 of 3 pair(s)" in r.getMessage() and "refused by the arena" in r.getMessage() for r in caplog.records)
    assert not any("NOT held" in r.getMessage() for r in caplog.records)
    _fresh_warm_state()


def test_hp2_not_even_one_pair_payable_is_the_final_not_held(caplog, monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_SEATS_HOLD_PARTIAL", raising=False)
    with caplog.at_level(logging.INFO, logger=FS.logger.name):
        rt, a, log, fex, boss = _rt_warm(free_mib=6000.0, max_hold=int(PAIR * MIB) - 1)
    assert rt.granted == 2 and not [e for e in log if e[0] == "map"] and fex.seat_hold == 0 and not boss.asks
    assert any("NOT held" in r.getMessage() and "final" in r.getMessage() for r in caplog.records)
    _fresh_warm_state()


def test_hp3_the_switch_off_is_all_or_nothing(monkeypatch, caplog):
    monkeypatch.setenv("FLLIPER_FORMHP_SEATS_HOLD_PARTIAL", "0")
    with caplog.at_level(logging.INFO, logger=FS.logger.name):
        rt, a, log, fex, boss = _rt_warm(free_mib=6000.0, max_hold=int(PAIR * 2 * MIB))
    assert rt.granted == 2 and fex.seat_hold == 0 and not boss.asks and fex.calls == [int(PAIR * 3 * MIB)]
    assert any("NOT held" in r.getMessage() for r in caplog.records)
    _fresh_warm_state()


@pytest.mark.parametrize("stale", [False, True])
def test_hp4_a_shrink_makes_the_arena_take_rows_back_so_a_short_card_stays_short(monkeypatch, caplog, stale):
    """B1/B2: the free read after the arena gave the FULL place is X. A smaller hold gives rows back (free falls by the difference), so the cards that cannot carry the full place do
    not suddenly carry a smaller one. ``stale`` = the read lags (a map-up on its way): the earlier read less the difference is used. With the early break of formhp-holdpartial-1111
    the loop already ends at the FIRST candidate here (free misses the floor by more than the pairs a smaller place would give back), so both stale forms leave exactly one arena ask
    plus the give-back -- the lag correction only matters where the loop keeps going, and the first read is the same in both forms."""
    monkeypatch.delenv("FLLIPER_FORMHP_SEATS_HOLD_PARTIAL", raising=False)
    X = PAIR * 2 + H.NEAR_OOM_MIB                          # two pairs and the floor: not three
    with caplog.at_level(logging.INFO, logger=FS.logger.name):
        rt, a, log, fex, boss = _rt_warm(free_mib=X, stale=stale)
    assert fex.calls[0] == int(PAIR * 3 * MIB) and len(fex.calls) >= 2, "the biggest place was asked, then the place given back (early break: [2112, 0]; older forms kept the smaller places in between)"
    assert rt.granted == 2 and not [e for e in log if e[0] == "map"] and not boss.asks, "nothing was mapped: the old logic held two pairs here"
    assert fex.seat_hold == 0 and any("NOT held" in r.getMessage() and "hard floor" in r.getMessage() for r in caplog.records)
    _fresh_warm_state()


def test_hp5_a_refused_smaller_place_after_a_free_rejection_ends_not_held(monkeypatch, caplog):
    monkeypatch.delenv("FLLIPER_FORMHP_SEATS_HOLD_PARTIAL", raising=False)
    with caplog.at_level(logging.INFO, logger=FS.logger.name):
        rt, a, log, fex, boss = _rt_warm(free_mib=PAIR * 2 + H.NEAR_OOM_MIB, refuse_shrink=True)
    assert rt.granted == 2 and fex.seat_hold == 0 and not [e for e in log if e[0] == "map"]
    assert any("NOT held" in r.getMessage() for r in caplog.records)
    _fresh_warm_state()


def test_hp6_the_chosen_candidate_is_planned_once_through_the_boss_and_the_tries_read_the_pure_plan(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_SEATS_HOLD_PARTIAL", raising=False)
    plans, boss_plans = [], []

    class Acct:
        def plan_map(self, seats):
            plans.append(int(seats))
            return (16,), 100.0

    monkeypatch.setattr(FS, "big_pool", lambda: object())
    monkeypatch.setattr(FS, "_account", lambda: Acct())
    real_gb = FS.graph_boss

    class GB:
        def __init__(self, boss):
            self._real = real_gb(boss)

        def graph_plan_map(self, seats, why=""):
            boss_plans.append((int(seats), why))
            return (16,), 100.0

        def __getattr__(self, k):
            return getattr(self._real, k)

    monkeypatch.setattr(FS, "graph_boss", lambda boss: GB(boss))
    rt, a, log, fex, boss = _rt_warm(free_mib=9000.0, max_hold=int((PAIR * 2 + 100) * MIB))   # three pairs + the rung (2212 MiB) are refused, two pairs + the rung (1508) are payable
    zp = rt.zp
    assert plans == [zp.seats_for_pairs(3), zp.seats_for_pairs(2)], "each try planned purely"
    assert boss_plans == [(zp.seats_for_pairs(2), "warm hold")], "one Hauptverteiler line, for the chosen seat count"
    _fresh_warm_state()


def test_hp7_a_final_refusal_then_an_unreadable_free_gives_the_held_place_back(caplog, monkeypatch):
    """Review: candidate A (the cap's three pairs) is refused FOR GOOD by the arena, candidate B's place IS given, but the driver's free reads None after it -- B's place must not
    stay held without seats: the give-back follows the arena's hold alone, never the free read."""
    monkeypatch.delenv("FLLIPER_FORMHP_SEATS_HOLD_PARTIAL", raising=False)   # the partial candidates are ON (Vorgabe AN)
    zp = D._zp(cap=8)
    assert zp.pairs == 3
    with caplog.at_level(logging.INFO, logger=FS.logger.name):
        rt, a, log, fex, boss = _rt_warm(free_mib=6000.0, max_hold=int(PAIR * 2 * MIB), free_none_after_calls=2)   # A refused for good; B's hold is the 2nd order, its free read answers None
    assert fex.calls[:2] == [int(PAIR * 3 * MIB), int(PAIR * 2 * MIB)], "the refused full place, then the smaller one the arena gave"
    assert rt.granted == zp.seats_for_pairs(0) == 2 and FS.warm_pending() is False, "nothing held: the seats follow the demand"
    assert fex.seat_hold == 0 and fex.calls[-1] == 0, "the arena's place of B is given back although the free went unreadable"
    assert not [e for e in log if e[0] == "map"] and not boss.asks, "nothing mapped, nothing booked for a hold that is not held"
    assert any("NOT held" in r.getMessage() for r in caplog.records)
    _fresh_warm_state()


def test_hp8_a_free_below_the_floor_for_the_biggest_candidate_ends_the_trying_at_once(caplog, monkeypatch):
    """Early break: the first candidate is refused on the FREE value and `free - hold` already misses the floor -- a smaller place gives rows back, which makes the free no better --
    so the loop stops after exactly ONE arena ask and gives the place back; the smaller candidates cannot pass either."""
    monkeypatch.delenv("FLLIPER_FORMHP_SEATS_HOLD_PARTIAL", raising=False)   # candidates ON: without the early break a second ask would follow
    with caplog.at_level(logging.INFO, logger=FS.logger.name):
        rt, a, log, fex, boss = _rt_warm(free_mib=PAIR * 2 + H.NEAR_OOM_MIB)   # two pairs and the floor: three pairs miss it by one whole pair
    assert fex.calls == [int(PAIR * 3 * MIB), 0], "exactly one ask at the biggest place, then the give-back"
    assert rt.granted == 2 and FS.warm_pending() is False, "nothing held"
    assert not [e for e in log if e[0] == "map"] and not boss.asks
    assert any("NOT held" in r.getMessage() and "hard floor" in r.getMessage() for r in caplog.records)
    _fresh_warm_state()


def test_holdmapped_pairs_the_warm_requests_mapped_themselves_stay_for_the_warm_phases(caplog):
    """formhp-holdmapped-1121 (the boot defect of 20./21.11.): the first hold question waits for the lane; meanwhile the warm phases' own requests map every pair
    through the ordinary book; the retry finds nothing to place. Before: 'HOLD warmup NOT held (every pair is mapped already: nothing to hold)' cleared the warm
    flag, the pairs were unmapped at the next request end and the next bs8 phase timed out ('seats not granted after 182 s'). Now the mapped pairs stay."""
    sig = [0]
    rt, a, log, fex, boss = _rt_warm(free_mib=6000.0, open_n=1, sig=sig)
    assert rt._hold_ask and FS._WARM["pending"], "the first question is open (the arena waits for an event)"
    got = rt.want(8)                                      # a warm phase's requests arrive: the ordinary book maps every pair
    rt.tick(8)
    assert max(got, rt.granted) == 8, (got, rt.granted)
    sig[0] = 1                                            # the event the open question waited for
    with caplog.at_level("INFO"):
        rt.tick(8)
    assert FS._WARM["pending"] is True and not rt._hold_ask, "nothing to place -- but the warm phases keep what is mapped"
    assert any("every pair is mapped already" in r.getMessage() and "STAY" in r.getMessage() for r in caplog.records)
    assert not any("NOT held" in r.getMessage() for r in caplog.records)
    n0 = len(boss.returns)
    log.clear()
    for _ in range(4):                                    # the request ends between the warm phases
        rt.note_request_end()
        rt.tick(0)
    assert rt.granted == 8 and len(boss.returns) == n0 and not [e for e in log if e[0] == "unmap"]
    FS.note_request_in("a-foreign-rid")                   # the warm phases are over: the seats follow the demand again
    assert FS._WARM["pending"] is False
