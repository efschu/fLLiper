"""formhp-flipguard-1102: the host's table flip never stands without its COMMIT record. 230am (..._d7150c436d_1102_231444 TP0:
'FORMHP-SWAP DISABLED (state staging_up, job 1): FormhpPublishBusy ... @ send <- _commit_flip', then both peers FormhpTierMapDivergence
after table record 2): _commit_flip flipped the host map BEFORE send, send refused, the peers never saw the edit.

Pinned: (A) send's refusal checks run BEFORE the flip (HostControl.preflight) -- a refusal edits nothing; (B) a refusal raised inside
send after the flip restores the host tables + live map exactly; (C) HostTablePublisher.publish asks the preflight before its edit."""

from __future__ import annotations

import dataclasses
import logging
import threading
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from flliper.srt.layers.moe import formhp_control as ctl
from flliper.srt.layers.moe import formhp_swap_cascade as sc


class _Rec:
    def __init__(self):
        self.calls = []


@pytest.fixture
def fake(monkeypatch):
    rec = _Rec()

    def _apply_cells(m, cells, non_blocking=False):
        rec.calls.append(("apply_cells", np.asarray(cells, np.int64).tolist()))

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(sc, "apply_cells", _apply_cells)
    monkeypatch.setattr(sc, "tier_map_digest", lambda m, prefer_host=False: b"\0" * 8)
    return rec


def _driver(rec, *, preflight=None, send_raises=None):
    d = object.__new__(sc.CascadeSwapDriver)

    def _send(cells, dig, kind=None, job=None):
        rec.calls.append(("send", kind))
        if send_raises is not None:
            raise send_raises

    d.control = SimpleNamespace(acked=lambda: True, send=_send, preflight=(lambda n: preflight))
    d.settings = dataclasses.replace(sc.CascadeSettings(background=False, summary_every_s=0.0, tune_every_s=0.0))
    d.live_map = SimpleNamespace(tier_of=SimpleNamespace(device=SimpleNamespace(type="cpu")))
    L, E = 2, 8
    tables = SimpleNamespace(tier_of=np.full((L, E), 1, np.int64), slot_of=np.arange(L * E).reshape(L, E),
                             cpu_row=np.full((L, E), -1, np.int64))
    d.executor = SimpleNamespace(tables=tables, apply_edits=lambda progs: rec.calls.append(("apply_edits",)), tuner=None)
    d.store = SimpleNamespace(cpu={}, door_register=None)
    d.state = d.STAGING_UP
    d.disabled = None
    d.skips = {"publish_busy": 0}
    d._commit_pending = None
    d.commit_ev_stats = {"ev1": 0, "sync1": 0, "ev2": 0, "sync2": 0, "fences": 0, "fence_ms": 0.0}
    d.holder = None
    d.flip_totals = {"jobs": 0, "ring_jobs": 0, "moves": 0, "zero_copy": 0, "flip_ms_max": 0.0}
    d._commit_finish = lambda job: rec.calls.append(("finish",))
    d._note_record = lambda: rec.calls.append(("note_record",))
    d._flush = False
    job = sc._Job(1, [], {}, 0, 0)
    job.ring = True
    job.ring_cells = np.array([[0, 3, 0, 5, -1], [1, 4, 2, 7, 9]], np.int64)
    job.flip_cpu = []
    job.moves = []
    job.zero_copy = []
    d.job = job
    return d, job, tables


def test_A_a_refused_preflight_edits_nothing(fake):
    d, job, tables = _driver(fake, preflight="table record 1 is not acked by every peer yet")
    before = (tables.tier_of.copy(), tables.slot_of.copy(), tables.cpu_row.copy())
    d._commit_flip()
    assert d.skips["publish_busy"] == 1 and fake.calls == []
    assert all(np.array_equal(a, b) for a, b in zip(before, (tables.tier_of, tables.slot_of, tables.cpu_row)))


def test_B_230am_send_refusal_after_the_flip_restores_the_host_map(fake, caplog):
    d, job, tables = _driver(fake, preflight=None, send_raises=ctl.FormhpPublishBusy("table record 1 is not acked"))
    before = (tables.tier_of.copy(), tables.slot_of.copy(), tables.cpu_row.copy())
    u0 = sc.FLIPGUARD_STATS["undone"]
    with caplog.at_level(logging.WARNING, logger=sc.logger.name), pytest.raises(ctl.FormhpPublishBusy):
        d._commit_flip()
    assert ("send", ctl.KIND_COMMIT) in fake.calls
    assert all(np.array_equal(a, b) for a, b in zip(before, (tables.tier_of, tables.slot_of, tables.cpu_row)))
    applied = [c for c in fake.calls if c[0] == "apply_cells"]
    assert len(applied) == 2 and applied[-1][1] == [[0, 3, 1, 3, -1], [1, 4, 1, 12, -1]]   # the old cells back on the live map
    assert sc.FLIPGUARD_STATS["undone"] == u0 + 1 and "FLIPGUARD" in caplog.text
    assert ("finish",) not in fake.calls and ("note_record",) not in fake.calls   # only after a sent COMMIT


def test_B_a_sent_commit_keeps_the_flip(fake):
    d, job, tables = _driver(fake, preflight=None)
    d._commit_flip()
    assert int(tables.tier_of[0][3]) == 0 and int(tables.slot_of[1][4]) == 7 and int(tables.cpu_row[1][4]) == 9
    assert ("finish",) in fake.calls and ("note_record",) in fake.calls


def test_C_publisher_asks_the_preflight_before_the_live_map_edit(monkeypatch):
    calls = []
    monkeypatch.setattr(ctl, "apply_cells", lambda m, c: calls.append("apply_cells"))
    monkeypatch.setattr(ctl, "cells_of_programs", lambda progs: np.zeros((len(progs), 5), np.int32))
    control = SimpleNamespace(n_sent=3, preflight=lambda n: "lane gate: a round is open", send=lambda *a, **k: calls.append("send"))
    pub = ctl.HostTablePublisher(SimpleNamespace(), control)
    with pytest.raises(ctl.FormhpPublishBusy):
        pub.publish([SimpleNamespace()])
    assert calls == []


def test_preflight_names_each_refusal():
    hc = object.__new__(ctl.HostControl)
    hc.n_sent, hc.counter_base = 1, 0
    hc.layout = SimpleNamespace(n_peers=1, ack_flag=lambda seat: 0, max_cells=4)
    hc.ex = SimpleNamespace(_read_u32=lambda off: 1)
    hc.gate = None
    assert hc.preflight(2) is None
    assert "capacity" in hc.preflight(5)
    hc.gate = lambda: "a round is open"
    assert hc.preflight(2).startswith("lane gate")
    hc.gate = None
    hc.ex = SimpleNamespace(_read_u32=lambda off: 0)
    assert "not acked" in hc.preflight(2)


# ------------------------------------------------------------------------------------------------- v2 (review 85, 1103)
def _part_driver(rec, *, preflight=None, send_raises=None, pre=None, max_cells=64):
    """A ``_commit_part`` exchange on the old way (no spare home): e1 (CPU row 9) -> host slot 5, e2 (host slot 5) -> CPU row 9.
    ``slot_bytes`` / ``row_bytes`` = which expert's weights each host slot / CPU row physically holds."""
    d, job, tables = _driver(rec, preflight=preflight, send_raises=send_raises)
    H, C = sc.TIER_HOST, sc.TIER_CPU
    tables.tier_of[0][1], tables.slot_of[0][1], tables.cpu_row[0][1] = C, -1, 9   # e1 on the CPU
    tables.tier_of[0][2], tables.slot_of[0][2], tables.cpu_row[0][2] = H, 5, -1   # e2 on the 5090
    slot_bytes, row_bytes = {(0, 5): 2}, {(0, 9): 1}
    cells = np.array([[0, 1, H, 5, -1], [0, 2, C, -1, 9]], np.int64)

    def _apply_edits(progs):
        rec.calls.append(("apply_edits",))
        for l, e, t, s_, r in cells.tolist():
            tables.tier_of[l][e], tables.slot_of[l][e], tables.cpu_row[l][e] = t, s_, r

    def _write(dst, l, addr, st):
        rec.calls.append(("write", int(dst), int(addr)))
        (slot_bytes if int(dst) == H else row_bytes)[(int(l), int(addr))] = st[1]

    d.executor.apply_edits = _apply_edits
    d.store = SimpleNamespace(cpu={}, door_register=None, write=_write)
    d.control.layout = SimpleNamespace(max_cells=max_cells)
    d.state = d.COMMITTING
    d._prerow_take = lambda job: pre
    d._prerow_await_acked = lambda: None
    d._everything = lambda job=None: True
    d._part_rounds = lambda *a, **k: 1
    d._events_ok = lambda: False
    moves = [(0, 1, C, 9, H, 5), (0, 2, H, 5, C, 9)]   # (layer, expert, src tier, src addr, dst tier, dst addr)
    d._select_part = lambda job, everything, min_pos=None, rounds=1: ({0}, moves, 1)
    d._part_fixed_s = 0.0
    d._land_rate = 0.0
    d._in_commit = False
    job.ring = False
    job.programs = [object()]
    job.commit_parts = [([0], [])]
    job.commit_pos = 0
    job.dev_land = []
    job.staged = [(H, 0, 5, ({"w": torch.zeros(1)}, 1)), (C, 0, 9, ({"w": torch.zeros(1)}, 2))]
    return d, job, tables, cells, slot_bytes, row_bytes


def _consistent(tables, slot_bytes, row_bytes):
    """Every expert the host map routes reads its OWN weights."""
    for e in (1, 2):
        t = int(tables.tier_of[0][e])
        held = slot_bytes.get((0, int(tables.slot_of[0][e]))) if t == sc.TIER_HOST else row_bytes.get((0, int(tables.cpu_row[0][e])))
        if held != e:
            return False
    return True


@pytest.fixture
def part_cells(monkeypatch):
    holder = {}
    monkeypatch.setattr(sc, "cells_of_programs", lambda progs: holder["cells"])
    return holder


def test_A1_a_refusal_after_the_landings_never_undoes_onto_overwritten_homes(fake, part_cells):
    """Review 85 A1 (RED on flipguard v1): _commit_part landed e1's bytes in host slot 5 and e2's in CPU row 9 BEFORE the flip;
    send refused (a lane gone fatal between preflight and send); v1's undo put e2 back on slot 5 -- which holds e1 -- silently, every
    rank agreeing. v2: no undo after a landing, the refusal stays the loud error (the host map matches the bytes it routes)."""
    d, job, tables, cells, slot_bytes, row_bytes = _part_driver(
        fake, preflight=None, send_raises=ctl.FormhpPublishMidRound("lanes fatal: peer gone"))
    part_cells["cells"] = cells
    with pytest.raises(ctl.FormhpControlError):
        d._commit_part()
    assert ("write", sc.TIER_HOST, 5) in fake.calls and ("send", ctl.KIND_COMMIT) in fake.calls
    assert _consistent(tables, slot_bytes, row_bytes), (tables.tier_of[0][:3], tables.slot_of[0][:3], slot_bytes)


def test_A2_the_part_preflights_its_real_cells_before_any_landing(fake, part_cells):
    """Review 85 A2: the preflight runs with the part's own cell count BEFORE a landing: a gate refusal skips the boundary with
    nothing written; a capacity overflow is a named error with nothing written (was: a bare FormhpControlError from send AFTER the
    landings and the host flip)."""
    d, job, tables, cells, slot_bytes, row_bytes = _part_driver(fake, preflight="lane gate: lane P has a round open")
    part_cells["cells"] = cells
    d._commit_part()
    assert fake.calls == [] and d.skips["publish_busy"] == 1 and job.commit_pos == 0
    seen = []
    d, job, tables, cells, slot_bytes, row_bytes = _part_driver(fake, preflight=None, max_cells=1)
    d.control.preflight = lambda n: (seen.append(n), None if n <= 1 else f"{n} cells exceed the control capacity 1")[1]
    part_cells["cells"] = cells
    fake.calls.clear()
    with pytest.raises(ctl.FormhpControlError, match="capacity"):
        d._commit_part()
    assert seen == [2] and fake.calls == [] and _consistent(tables, slot_bytes, row_bytes)


def test_A2_a_copied_part_asks_the_whole_preflight_not_only_the_ack(fake, part_cells):
    """Review 85 A2: the post-wait already copied this part's CPU rows -- it cannot be skipped; a lane gate refusal there (only
    a fatal lane: the tick holds the lanes' lock and skips while a lane is open) is a named error BEFORE the landings, never a send
    refusal after them."""
    d, job, tables, cells, slot_bytes, row_bytes = _part_driver(fake, preflight="lane gate: lanes fatal: peer gone",
                                                                pre=(1, frozenset()))
    part_cells["cells"] = cells
    with pytest.raises(ctl.FormhpControlError, match="lane gate"):
        d._commit_part()
    assert fake.calls == []


# ------------------------------------------------------------------------------------- 1103b (delta review of 7495a663e)
def _disable_ready(d):
    d._plan_cancel = lambda: None
    d._in_commit = getattr(d, "_in_commit", False)
    return d


def test_1103b_a_torn_commit_is_fatal_past_disable(fake, part_cells):
    """MED: the A1 refusal after the landings used to end in _disable (cascade off, placement kept) -- the peers would learn of
    the missing record only at the next record from someone else. Now _disable raises FormhpCommitTorn past itself."""
    d, job, tables, cells, slot_bytes, row_bytes = _part_driver(
        fake, preflight=None, send_raises=ctl.FormhpPublishMidRound("lane P has a round open (idle path)"))
    part_cells["cells"] = cells
    _disable_ready(d)
    t0 = sc.FLIPGUARD_STATS.get("torn", 0)
    with pytest.raises(ctl.FormhpPublishMidRound) as ei:
        d._commit_part()
    assert d._commit_dirty is True
    with pytest.raises(ctl.FormhpCommitTorn):
        d._disable(ei.value)
    assert sc.FLIPGUARD_STATS["torn"] == t0 + 1 and d._commit_dirty is False


def test_1103b_a_skipped_or_sent_part_is_not_torn(fake, part_cells):
    d, job, tables, cells, slot_bytes, row_bytes = _part_driver(fake, preflight="lane gate: lane P has a round open")
    part_cells["cells"] = cells
    _disable_ready(d)
    d._commit_part()                                   # skipped before any write
    assert not getattr(d, "_commit_dirty", False)
    d._disable(ctl.FormhpControlError("something later"))   # an ordinary disable: no escalation
    d2, job2, *_rest = _part_driver(fake, preflight=None)
    part_cells["cells"] = _rest[1]
    d2._commit_part()                                  # sent: whole again
    assert d2._commit_dirty is False


def test_1103b_a_started_postwait_copy_counts_as_torn(fake):
    """LOW: the post-wait wrote CPU rows the old map still routes (no write_cpu_finish yet); a disable then is torn too."""
    d, job, tables = _driver(fake)
    _disable_ready(d)
    d._prerow = (job, 0, 1, frozenset(), SimpleNamespace(result=lambda timeout=None: 0.0))
    d._prerow_stats = lambda: {"dropped": 0}
    with pytest.raises(ctl.FormhpCommitTorn):
        d._disable(ctl.FormhpControlError("FORMHP-POSTWAIT: the control is not acked"))


def test_1103b_the_idle_advance_holds_the_lanes_lock():
    """Reviewer: scheduler_idle_tick -> idle_tick -> _advance -> _commit_part ran outside lanes.lock (only host.next_layer and
    _side_pause guarded it) -- a lane-P begin() of the side thread could land between preflight and send."""
    held = []

    class _Lock:
        n = 0

        def acquire(self):
            _Lock.n += 1

        def release(self):
            _Lock.n -= 1

        def __enter__(self):
            self.acquire()

        def __exit__(self, *a):
            self.release()

    d = object.__new__(sc.CascadeSwapDriver)
    d.disabled = None
    d.executor = SimpleNamespace(tuner=None)
    d.settings = SimpleNamespace(seed_round_s=0.0)
    d._last_round_t = 0.0
    d.host = SimpleNamespace(next_layer=0, lanes=SimpleNamespace(lock=_Lock()))
    d.idle_ticks = d.ticks = 0
    d._tick_ev = threading.Event()
    d.device = "cpu"
    d.state = d.IDLE
    d.backlog, d._last_took = 0, 0
    d._advance = lambda: held.append(_Lock.n)
    d.idle_tick()
    assert held == [1]


def test_1103c_the_idle_hook_lets_a_torn_commit_through(monkeypatch):
    """Delta review (A) MUST: scheduler_idle_tick ("never raises") caught ``except Exception`` and logged a WARNING -- the torn
    COMMIT raised by _disable inside idle_tick died there, the cascade already off. Driven through scheduler_idle_tick itself."""
    class _D:
        def idle_tick(self, running=False):
            raise ctl.FormhpCommitTorn("COMMIT torn after an in-place write (job 7)")

    monkeypatch.setattr(sc, "_INSTALLED", _D())
    with pytest.raises(ctl.FormhpCommitTorn):
        sc.scheduler_idle_tick(SimpleNamespace(running_batch=None))

    class _E:
        def idle_tick(self, running=False):
            raise RuntimeError("an ordinary failure")

    monkeypatch.setattr(sc, "_INSTALLED", _E())
    assert sc.scheduler_idle_tick(SimpleNamespace(running_batch=None)) is False   # the old warning path for everything else


def test_1103c_the_idle_path_end_to_end_raises_the_torn_commit(fake, part_cells, monkeypatch):
    """The A1 refusal after the landings, reached through idle_tick -> _advance -> _commit_part -> _disable, out of
    scheduler_idle_tick."""
    d, job, tables, cells, slot_bytes, row_bytes = _part_driver(
        fake, preflight=None, send_raises=ctl.FormhpPublishMidRound("lane P has a round open (idle path)"))
    part_cells["cells"] = cells
    _disable_ready(d)
    d.executor.tuner = None
    d.settings = SimpleNamespace(seed_round_s=0.0)
    d._last_round_t = 0.0
    d.host = SimpleNamespace(next_layer=0)
    d.idle_ticks = d.ticks = 0
    d._tick_ev = threading.Event()
    d.device = "cpu"
    d.backlog, d._last_took = 0, 0
    d._advance = lambda: d._commit_part()
    monkeypatch.setattr(sc, "_INSTALLED", d)
    with pytest.raises(ctl.FormhpCommitTorn):
        sc.scheduler_idle_tick(SimpleNamespace(running_batch=None))


def test_1103c_a_raising_note_record_after_the_send_is_not_torn(fake, part_cells):
    d, job, tables, cells, slot_bytes, row_bytes = _part_driver(fake, preflight=None)
    part_cells["cells"] = cells
    _disable_ready(d)

    def _boom():
        raise RuntimeError("instrument")

    d._note_record = _boom
    with pytest.raises(RuntimeError):
        d._commit_part()
    assert d._commit_dirty is False
    d._disable(RuntimeError("instrument"))            # the record went out: an ordinary disable, no false COMMIT-TORN


# -- a switch of the exchange that breaks at any line of it, after half of its rows as well -------------------------------------------------------------------------------------
class _Broken(RuntimeError):
    pass


def _switch(rec, n_moves=6):
    """A job of the exchange with ``n_moves`` experts: each one's row before, and the one he is switched to."""
    d, job, tables = _driver(rec)
    job.id, job.bufswap, job.flip, job.programs = 7, True, True, []
    job.moves = [(i % 2, i, 1, int(tables.slot_of[i % 2][i]), 0, 40 + i) for i in range(n_moves)]
    tables.tier_of[1][7], tables.slot_of[1][7], tables.cpu_row[1][7], d.holder = sc.TIER_CPU, -1, 3, {1: {5: 6}}
    job.moves.append((1, 7, sc.TIER_CPU, 3, 0, 50))        # (one out of the RAM: his row there keeps his bytes)
    for row, e in ((40, 5), (39, 6)):                      # (a copy of expert 5 lies in the row expert 0 is switched to, one of expert 6 beside it)
        d.executor._shadow_state = sc._shadow.book_of(d.executor)
        d.executor._shadow_state.shadow.add(0, 0, row, e), d.executor._shadow_state.shadow.mark_ready(0, 0, row)
    job.ring_cells = np.array([[l, e, dt, da, -1] for l, e, _st, _sa, dt, da in job.moves], np.int64)
    real = d.control.send

    def send(*a, **k):
        d.control.n_sent += 1                              # (HostControl counts its record in front of the first put)
        return real(*a, **k)
    d.control.n_sent, d.control.send = 0, send
    _disable_ready(d)
    return d, job, tables


def _lines(what, at=None):
    """Runs ``what()``; raises :class:`_Broken` at the ``at``-th line of the switch. -> how many there were."""
    import sys

    n, mine = [0], {getattr(sc.CascadeSwapDriver, f).__code__ for f in ("_commit_flip", "_flip_local_and_send", "_flip_snapshot", "_note_vacated", "_note_holders", "_commit_flip_after")}

    def line(frame, event, arg):
        if event == "line":
            n[0] += 1
            if n[0] == at:
                raise _Broken(f"at line {frame.f_lineno} of {frame.f_code.co_name}")
        return line

    old = sys.gettrace()
    sys.settrace(lambda frame, event, arg: line if frame.f_code in mine else None)
    try:
        what()
    finally:
        sys.settrace(old)
    return n[0]


def test_a_switch_that_breaks_at_any_line_is_whole_or_not_at_all(fake, caplog, monkeypatch):
    """MUTANTS (as before): an exception after half of the rows put them back, one in a count behind the record left them switched, and either way the exchange was off until the next start."""
    from flliper.srt import formhp_lend_rows as LR
    from flliper.srt import formhp_partner_lend as PL

    told = []
    monkeypatch.setattr(LR, "note_moves", lambda m: told.append(("5090", list(m))))
    monkeypatch.setattr(PL, "note_moves", lambda m: told.append(("partners", list(m))))
    d, _job, _tables = _switch(fake)
    total = _lines(d._commit_flip)
    assert total > 60 and ("send", ctl.KIND_COMMIT) in fake.calls
    front = half = behind = 0
    for at in range(1, total + 1):
        fake.calls.clear(), told.clear()
        d, job, tables = _switch(fake)
        old = [x.copy() for x in (tables.tier_of, tables.slot_of, tables.cpu_row)]
        seen, real = [], sc.CascadeSwapDriver._flip_undo
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(sc.CascadeSwapDriver, "_flip_undo", lambda self, *a: (seen.append(int((tables.tier_of != old[0]).sum())), real(self, *a))[1])
            try:
                _lines(d._commit_flip, at)
            except _Broken as exc:
                d._disable(exc)
        new = [x.copy() for x in old]
        for l, e, _st, _sa, dt, da in job.moves:
            new[0][l][e], new[1][l][e], new[2][l][e] = dt, da, -1
        out = ("send", ctl.KIND_COMMIT) in fake.calls
        got = (tables.tier_of, tables.slot_of, tables.cpu_row)
        assert all(np.array_equal(a, b) for a, b in zip(got, new if out else old)), (at, "a part of the experts was switched")
        if not out:
            front += 1
            half += any(0 < k < len(job.moves) for k in seen)
        if not out and seen:
            assert d.disabled is None and d.job is None and d.state == d.IDLE and not d._in_commit, at
            _d2, again, _t = _switch(fake)
            d.job, d.state = again, d.STAGING_UP
            d._commit_flip()
            assert ("send", ctl.KIND_COMMIT) in fake.calls and int(tables.tier_of[0][0]) == 0, "the next switch goes out"
        if out:
            behind += 1
            assert d.disabled is None and d.job is None and d.state == d.IDLE and not d._in_commit, (at, d.disabled)
            assert d._vacated == (1, {(st, l, sa) for l, _e, st, sa, _dt, _da in job.moves if st == 1}) and d.holder == {1: {5: 6, 3: 7}}, at
            assert told == [("5090", job.moves), ("partners", job.moves)], at
            assert d.executor._shadow_state.shadow.homes_of(0, 0) == {39: 6}, (at, "expert 0 lives in row 40 now, and somebody would be switched there as if a copy of expert 5 still lay in it")
    assert front > 30 and half >= 4 and behind > 20, (front, half, behind)
    assert "is taken back whole" in caplog.text and "a count behind it failed" in caplog.text


def test_a_book_that_cannot_be_written_a_job_that_carries_bytes_and_a_torn_record_end_the_exchange_as_before(fake, monkeypatch):
    for what in ("the book", "bytes", "torn", "a room's"):
        d, job, _tables = _switch(fake)
        job.fg_sent = True
        exc = sc.FormhpCommitTorn("x") if what == "torn" else RuntimeError("x")
        with monkeypatch.context() as mp:
            if what == "the book":
                mp.setattr(sc.CascadeSwapDriver, "_note_vacated", lambda self, job: 1 / 0)
            elif what == "bytes":
                job.bufswap = False
            elif what == "a room's":
                job.room = "out"
            assert not d._out_closed(exc) and d.job is job, what
    d, job, _tables = _switch(fake)
    job.fg_sent = True
    assert d._out_closed(RuntimeError("x")) and d.job is None


def test_switches_that_fail_one_after_the_other_are_said_once_a_minute(fake, caplog, monkeypatch):
    """The exchange goes on trying, so somebody has to hear that nobody changes places: which cards, and why. One that goes out ends the run."""
    d, _job, _tables = _switch(fake)
    now = [1000.0]
    monkeypatch.setattr(sc.time, "monotonic", lambda: now[0])

    def fail(times):
        for _ in range(times):
            _d, job, _t = _switch(fake)
            d.job, job.undone = job, True
            assert d._undone_drop(ctl.FormhpPublishBusy("no lane")) and d.job is None and d.disabled is None
            now[0] += 0.03

    def said():
        got = [r.getMessage() for r in caplog.records if "UNDONE-RUN" in r.getMessage()]
        caplog.clear()
        return got
    fail(9)
    assert not said()
    _d, d.job, _t = _switch(fake)
    d.state = d.STAGING_UP
    d._commit_flip()
    assert ("send", ctl.KIND_COMMIT) in fake.calls
    d.job, d.state = None, d.IDLE
    fail(9)
    assert not said(), "a record has gone out between them"
    fail(200)
    (one,) = said()
    assert " 10 switches running " in one and "no lane" in one and all(sc._tname(t) in one for t in (0, 1, sc.TIER_CPU)) and "layers [0, 1]" in one
    now[0] += 60.0
    fail(5)
    assert len(said()) == 1 and d.skips["undone_drop"] == 223


def test_a_switch_whose_record_may_be_at_a_card_is_not_dropped_as_if_nothing_had_happened(fake):
    d, job, _tables = _switch(fake)
    job.undone, d._commit_dirty = True, True
    assert not d._undone_drop(RuntimeError("x")) and d.job is job
    d._commit_dirty, job.undone = False, False
    assert not d._undone_drop(RuntimeError("x")) and d.job is job
