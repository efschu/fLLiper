# SPDX-License-Identifier: Apache-2.0
"""formhp-surplus-1109 F2 (CPU only): the measured surplus over the plan line goes to expert rows at the Hauptverteiler's events."""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

import types

import pytest


@pytest.fixture(autouse=True)
def _refill_old_two_arm_rule(monkeypatch):
    """formhp-hotfix-1111: these pins keep the old two-arm refill rule (plan line AND floor); the hard-line rule is pinned in test_formhp_refill_1111."""
    monkeypatch.setenv("FLLIPER_FORMHP_REFILL_HARD_LINE", "0")

from flliper.srt import formhp_kv_elastic as ke
from flliper.srt import formhp_vram_haus as VH
from flliper.srt import formhp_va_head as VAH
from flliper.srt.layers.moe.formhp_swaps import TierTables  # noqa: F401

MIB = 1 << 20


# ---- F2: the Hauptverteiler ----------------------------------------------------------------------------------------------------------------
class FakeCeiling:
    """The KV elastic's ceiling interface: what ``_grow_experts`` reads and calls."""

    def __init__(self, level_mib=126.6, transient=0, k_cap=101, k_max=130, busy=None, refuse=None, kv_top_unmapped_mib=0.0):
        self.arena = types.SimpleNamespace(k_cap=k_cap, k_max=k_max, slots_boot=k_cap)
        self.transient = transient
        self._lv, self._busy, self.refuse, self._held = level_mib, busy, refuse, kv_top_unmapped_mib
        self.grown, self.given = [], []

    def ceiling_room_mib(self):
        return (self.arena.k_max - self.arena.k_cap) * self._lv

    def level_mib(self):
        return self._lv

    def mapup_busy(self):
        return self._busy

    def kv_top_unmapped_bytes(self):
        return int(self._held * MIB)

    def grow_ceiling(self, mib):
        self.grown.append(float(mib))
        if self.refuse:
            return 0.0, self.refuse
        n = min(int(mib // self._lv), self.arena.k_max - self.arena.k_cap)
        if n <= 0:
            return 0.0, "under one level"
        self.arena.k_cap += n
        return n * self._lv, f"ceiling +{n}"

    def shrink_ceiling(self, mib):
        n = min(int(-(-mib // self._lv)), self.arena.k_cap - self.arena.slots_boot)
        self.given.append(float(mib))
        self.arena.k_cap -= n
        return n * self._lv, f"ceiling -{n}"


class SeatRt:
    """A seat runtime as the household sees it: its permanent subscriber ``_waiter`` and the two facts the refill reads (``_blocked_n``, ``map_pending``)."""

    def __init__(self, blocked=0, serving=False):
        self._blocked_n, self._serving = blocked, serving

    def _waiter(self, card):
        return 0.0

    def map_pending(self):
        return self._serving


def probe(avail, line=0.0, waits=False):
    """The surplus event's ONE measurement (``formhp_chunk_fit.measure_event_avail``): driver-free less CHUNK-FIT's books."""
    return lambda: {"avail_mib": float(avail), "line_mib": float(line), "prefill_waits": bool(waits), "note": "test"}


@pytest.fixture
def boss(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_SURPLUS_EXPERTS", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_PF2B_REST", raising=False)
    from flliper.srt import formhp_chunk_fit as _CF
    del _CF._ACTIVE_FIT[:]   # formhp-qmvram-refill-1111: no stale fit's pending price leaks into the reservation
    VH.reset_for_tests()
    VH._LOG.keep_lines = 300
    VH._LOG.lines.clear()
    b = VH.BOSS
    b.surplus_probe = None
    yield b
    del _CF._ACTIVE_FIT[:]
    VH.reset_for_tests()


def _acct(free=3000.0, card=0):
    h = VH.arm(card, 32607.0)
    h.measure(free_mib=free, src={"frei": "test"})
    return h


def _log():
    return "\n".join(VH._LOG.lines)


def test_f2_the_switches_are_registered_default_on():
    from flliper.srt.environ import envs

    assert envs.FLLIPER_FORMHP_SURPLUS_EXPERTS.get() is True and VH.surplus_on() and envs.FLLIPER_FORMHP_VA_HEADROOM.get() is True and VAH.enabled()


def test_f2_a_measured_surplus_over_the_plan_line_grows_the_ceiling_in_whole_levels(boss):
    h = _acct(900.0)                                   # the mirror says NOTHING is free: it is not the basis
    ex = boss.surplus_exec = FakeCeiling()
    boss.surplus_probe = probe(3000.0)
    out = boss.surplus_event("pass_end", why="prefill-done")
    assert out["surplus"] == pytest.approx(3000 - 1024) and ex.grown == [pytest.approx(1976.0)]
    assert ex.arena.k_cap == 101 + 15 and out["grown"] == pytest.approx(15 * 126.6)
    text = _log()
    assert "ev=surplus_to_experts" in text and "quelle=pass_end" in text and "k_cap=101->116" in text and "entscheidung=gewachsen" in text and "frei=3000" in text
    assert h.snapshot.free_mib == 900.0, "a derived figure was written into the mirror as a measurement (review R3)"
    boss.surplus_probe = probe(3000.0 - 15 * 126.6)    # the next event MEASURES again: nothing over the line is left
    # formhp-qmvram-refill-1111: under one level is empty (pre-check refuses before grow_ceiling, no retry) -> one call total.
    assert boss.surplus_event("pass_end")["grown"] == 0.0 and len(ex.grown) == 1 and ex.arena.k_cap == 116
    e = boss.surplus_effect()
    assert e["surplus_to_experts_mib"] == pytest.approx(15 * 126.6) and e["ceiling_grows"] == 15 and e["k_cap"] == 116 and e["rows_va"] == 29


def test_f2_the_mirror_is_never_the_basis_a_fresh_mirror_with_a_stale_truth_grows_nothing(boss):
    _acct(5000.0)                                      # fresh, and far too high (7xb2: 6901 read before the map-up, 2701 real)
    ex = boss.surplus_exec = FakeCeiling()
    boss.surplus_probe = probe(1100.0)
    # formhp-qmvram-refill-1111: 76 MiB over the line is under one level -> "under one level counts as empty" again
    # (the pre-check refuses before grow_ceiling, no retry). The mirror's stale 5000 was never the basis; the reason is named.
    assert boss.surplus_event("pass_end")["grown"] == 0.0 and ex.grown == []
    assert "kein Überschuss über der Linie" in _log()


def test_f2_without_a_measurement_nothing_grows(boss):
    _acct(5000.0)
    ex = boss.surplus_exec = FakeCeiling()
    boss.surplus_probe = lambda: None
    assert boss.surplus_event("pass_end")["grown"] == 0.0 and ex.grown == [] and "keine Messung am Ereignis" in _log()


# formhp-qmvram-refill-1111 (condition 4): parametrized over BOTH source kinds -- the blockade is STATE-based now,
# not source-based, so a return event (room_landed) and a non-return event (mapup-commit) behave identically. The
# prefill_waits deferral is lifted (the refill reserves _pend/transient instead; see test_formhp_refill_1111.py).
@pytest.mark.parametrize("src", ["room_landed", "mapup-commit"])
@pytest.mark.parametrize("what", ["pass_in_use", "room_standing", "room_lent", "seat_waiter", "seat_serving", "wait_episode", "map_busy", "no_headroom", "handback_open", "fill_running"])
def test_f2_nothing_grows_while_something_else_owns_the_bytes_M2(boss, what, src):
    h = _acct(3000.0)
    ex = boss.surplus_exec = FakeCeiling()
    boss.surplus_probe = probe(3000.0)
    if what == "pass_in_use":
        h.state = VH.IN_USE
    elif what == "room_standing":
        h.state = VH.STANDING
    elif what == "room_lent":
        ex.transient = 3000 * MIB    # the room owns the whole free over the line -> reserved, nothing grows
    elif what == "seat_waiter":
        boss.seat_waiters.append(SeatRt(blocked=2)._waiter)   # formhp-verein-1111: a waiter that REALLY waits (a refused ask, _blocked_n > 0)
    elif what == "seat_serving":
        boss.seat_waiters.append(SeatRt(serving=True)._waiter)   # a seat map job in flight
    elif what == "wait_episode":
        h._wait_ep = {"kind": "x", "t0": 0.0, "n": 1, "waited": 0, "said": None}
    elif what == "map_busy":
        ex._busy = "a map-up to 104 rows runs on the map thread"
    elif what == "handback_open":
        ex._handback = {"t0": 0.0}
    elif what == "fill_running":
        ex._fill_job = {"x": 1}
    elif what == "no_headroom":
        ex.arena.k_max = ex.arena.k_cap
    out = boss.surplus_event(src)
    assert out["grown"] == 0.0 and ex.grown == []
    assert "entscheidung=nicht gewachsen" in _log()
    # room_lent is reserved to <= 0 (empty, surplus_idle); no_headroom and the running-map guards are idle too; the
    # state/guard refusals (pass_in_use, room_standing, seat_waiter, wait_episode) are real refusals.
    idle = what in ("no_headroom", "room_lent", "map_busy", "handback_open", "fill_running")
    assert boss.counters.get("surplus_idle" if idle else "surplus_refused", 0) == 1


def test_f2_the_line_is_the_plan_line_or_the_driver_room_floor_line_whichever_is_higher_not_twice(boss):
    _acct(3000.0)
    ex = boss.surplus_exec = FakeCeiling()
    boss.surplus_probe = probe(2000.0, line=1800.0)    # the map thread holds a mapping to 1800 MiB free (floor + the open need): over the plan line 1024 but not over this
    out = boss.surplus_event("pass_end")
    # formhp-verein-1111: the floor arm binds (200 over the 1800 line) and carries the map thread's 64-MiB async margin -> 136 asked, one level
    assert out["surplus"] == pytest.approx(200.0) and ex.arena.k_cap == 102 and ex.grown == [pytest.approx(136.0)]
    ex2 = boss.surplus_exec = FakeCeiling()
    boss.surplus_probe = probe(2000.0, line=400.0)     # the plan line stands
    assert boss.surplus_event("pass_end")["surplus"] == pytest.approx(976.0)


def test_f2_the_surplus_is_counted_against_the_line_not_the_hard_floor_M3(boss):
    _acct(3000.0)
    ex = boss.surplus_exec = FakeCeiling()
    boss.surplus_probe = probe(1400.0)
    out = boss.surplus_event("pass_end")
    assert out["surplus"] == pytest.approx(376.0) and ex.arena.k_cap == 101 + 2
    boss.surplus_probe = probe(1100.0)
    ex2 = boss.surplus_exec = FakeCeiling()
    # formhp-qmvram-refill-1111: under one level is empty again (pre-check, no grow_ceiling call).
    assert boss.surplus_event("pass_end")["grown"] == 0.0 and ex2.grown == []


def test_f2_the_plans_kv_top_not_yet_used_is_not_grown_into(boss):
    _acct(3000.0)
    ex = boss.surplus_exec = FakeCeiling(kv_top_unmapped_mib=765.0)
    boss.surplus_probe = probe(2000.0)
    out = boss.surplus_event("pass_end")
    assert out["surplus"] == pytest.approx(2000 - 1024 - 765)


def test_f2_the_events_are_the_triggers_redistribute_room_landed_and_the_pass_end_but_no_dead_hooks(boss):
    h = _acct(3000.0)
    ex = boss.surplus_exec = FakeCeiling()
    boss.surplus_probe = probe(3000.0)
    boss.victim_return = lambda card, mib: mib
    boss.redistribute([0], "sitz-rueckgabe", returned_mib={0: 100.0})
    assert ex.grown and "quelle=redistribute:sitz-rueckgabe" in _log()
    # formhp-qmvram-refill-1111 (condition 2): the refill fires at the return's COMPLETION (room_landed), NOT at
    # pass_end before the return (that raced the give-back -> OOM). pass_end no longer triggers the surplus.
    h_pe = _acct(3000.0)
    ex_pe = boss.surplus_exec = FakeCeiling()
    h_pe.pass_end(False, why="prefill-done")
    assert ex_pe.grown == []                                   # pass_end does not refill before the return
    for name, fire in (("room_landed", lambda hh: hh.room_landed(0.0)),):
        h2 = _acct(3000.0)
        ex2 = boss.surplus_exec = FakeCeiling()
        VH._LOG.lines.clear()
        fire(h2)
        assert ex2.grown and f"quelle={name}" in _log(), name
    # swap_commit / request_end have no caller in operation: they are no sources (review R8)
    for fire in (lambda hh: hh.swap_commit(partner_free_places=3), lambda hh: hh.request_end()):
        h3 = _acct(3000.0)
        ex3 = boss.surplus_exec = FakeCeiling()
        fire(h3)
        assert ex3.grown == []


def test_f2_the_switch_off_leaves_the_bytes_free(boss, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SURPLUS_EXPERTS", "0")
    _acct(3000.0)
    ex = boss.surplus_exec = FakeCeiling()
    boss.surplus_probe = probe(3000.0)
    assert boss.surplus_event("pass_end") is None and ex.grown == []


def test_f2_a_refused_grow_is_named_counted_and_asks_again_at_the_next_event(boss):
    _acct(3000.0)
    ex = boss.surplus_exec = FakeCeiling(refuse="ElasticRefused: the last table record is not acked by both peers yet")
    boss.surplus_probe = probe(3000.0)
    assert boss.surplus_event("pass_end")["grown"] == 0.0
    assert "not acked" in _log() and boss.surplus_effect()["grow_refused"] == 1
    ex.refuse = None
    # formhp-qmvram-refill-1111: an ack refusal is NOT size-dependent -> no retry (one call per event), the next event grows.
    assert boss.surplus_event("room_landed")["grown"] > 0.0 and len(ex.grown) == 2


def test_f2_a_seat_takes_the_grown_rows_back_before_map_failed_the_mirror_is_not_written(boss):
    h = _acct(3000.0)
    ex = boss.surplus_exec = FakeCeiling()
    boss.surplus_probe = probe(3000.0)
    boss.surplus_event("pass_end")
    assert ex.arena.k_cap == 116
    boss.surplus_probe = probe(1100.0)                  # the seat's event measurement: 76 MiB over the plan line
    ask = VH.SeatAsk(mib={0: 400.0}, n_want=7, n_live=6, base=8, why="test")
    g = boss.seat_book(ask)
    assert ex.given and ex.arena.k_cap < 116 and g.ok and "entscheidung=abgegeben" in _log()
    assert h.snapshot.free_mib == 3000.0, "the give wrote a derived figure into the mirror as a measurement"
    assert boss.surplus_effect()["given_mib"] > 0 and boss.surplus_effect()["ceiling_shrinks"] >= 1


def test_f2_a_grow_lent_to_a_pass_is_counted_grown_then_lent(boss):
    h = _acct(3000.0)
    ex = boss.surplus_exec = FakeCeiling()
    boss.surplus_probe = probe(3000.0)
    boss.surplus_event("pass_end")
    g = types.SimpleNamespace(ok=True, room_delta_mib=500.0)
    boss.note_lent_over_ceiling(h, g)
    assert boss.surplus_effect()["grown_then_lent_mib"] == pytest.approx(500.0)


# ---- the one measurement (chunk_fit) ---------------------------------------------------------------------------------------------------------
def test_review_r4_the_avail_arithmetic_is_one_pure_function_decide_and_the_event_share():
    import inspect

    from flliper.srt import formhp_chunk_fit as cf

    assert cf.avail_bytes(3000 * MIB, 500 * MIB, 700 * MIB, 200 * MIB) == 2600 * MIB and cf.avail_bytes(10, 0, 100, 0) == 0
    assert cf.books_bytes(1, 2, 3, 4, 5) == 15
    src = inspect.getsource(cf.ChunkFit.decide)
    # formhp-roomalias-1111: ``free`` + the lent cells the pass can take directly
    assert "avail_bytes(int(free) + _alias_free_bytes(), general, books, pool_book)" in src and "books_bytes(fill, ahead, stage, reserve, side_round)" in src, "decide does its own arithmetic again"
    assert "avail_bytes(" in inspect.getsource(cf.measure_event_avail) and "books_bytes(" in inspect.getsource(cf.measure_event_avail)


def test_review_r3_r4_the_event_measurement_is_driver_free_less_the_books_never_the_cache(monkeypatch):
    from flliper.srt import formhp_chunk_fit as cf

    tc = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: True, mem_get_info=lambda *a: (3000 * MIB, 32111 * MIB)))
    monkeypatch.setattr(cf, "fill_transient_bytes", lambda: 84 * MIB)
    monkeypatch.setattr(cf, "side_transient_bytes", lambda: (15 * MIB, 299 * MIB))
    monkeypatch.setattr(cf, "user_reserve_bytes", lambda: 512 * MIB)
    monkeypatch.setattr(cf, "_drvroom_line_bytes", lambda: 1800 * MIB)
    cf.note_prefill_waiting(True)
    try:
        m = cf.measure_event_avail(tc)
    finally:
        cf.note_prefill_waiting(False)
    assert m["free_mib"] == 3000 and m["books_mib"] == 84 + 15 + 299 + 512 and m["avail_mib"] == 3000 - (84 + 15 + 299 + 512)
    assert m["line_mib"] == 1800 and m["prefill_waits"] is True
    assert cf.measure_event_avail(types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: False))) is None


# ---- the AST guards: nothing in the round path, no timer / sleep / poll in the new code -------------------------------------------------------
def test_f2_no_round_path_module_reaches_the_ceiling_and_the_new_code_has_no_timer_sleep_poll_M4():
    import ast
    import inspect
    import re
    import textwrap

    for mod in ("formhp_round_loop", "formhp_worker_forward", "formhp_graph_window", "formhp_scheduler_hooks"):
        try:
            m = __import__(f"flliper.srt.{mod}", fromlist=["x"])
        except Exception:
            continue
        src = inspect.getsource(m)
        assert "grow_ceiling" not in src and "_grow_experts" not in src and "surplus_event" not in src, mod
    from flliper.srt import formhp_chunk_fit as cf

    funcs = [VH.Hauptverteiler._grow_experts, VH.Hauptverteiler.surplus_event, VH.Hauptverteiler._give_ceiling, VH.Hauptverteiler.surplus_effect, VH.default_surplus_probe,
             ke.HostKvElastic.grow_ceiling, ke.HostKvElastic.shrink_ceiling, ke.HostKvElastic.kv_top_unmapped_bytes, ke.ArenaRows.set_k_cap, VAH.unmap_tail, VAH.rows_for,
             cf.measure_event_avail, cf.avail_bytes, cf.books_bytes]
    for f in funcs:
        tree = ast.parse(textwrap.dedent(inspect.getsource(f)))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                name = ast.unparse(node.func)
                assert not re.search(r"(^|\.)(Timer|sleep|Thread|poll|wait)$", name), (f.__qualname__, name)
    src = inspect.getsource(VH)
    # formhp-qmvram-refill-1111: pass_end no longer calls surplus_event (the refill fires at room_landed / handback-closed,
    # not before the return). vram_haus triggers: room_landed + redistribute (+ the def); handback-closed arrives via
    # surplus_notify (checked below), rebook from pf2b_boot.
    assert src.count("surplus_event(") >= 3 and "surplus_event(\"rebook\"" in inspect.getsource(__import__("flliper.srt.formhp_pf2b_boot", fromlist=["x"]))
    assert "surplus_notify(\"mapup-commit\")" in inspect.getsource(ke.HostKvElastic._mapup_land)
    # delta D1: the call chain from the RUN (handback_serve* -> handback_check -> _handback_log / mapup_finish) reaches the household ONLY through surplus_notify / surplus_deliver -- the
    # static M4 above could not see it. No method of HostKvElastic but those two may call the household's entry (an AST walk over the class)
    tree = ast.parse(inspect.getsource(ke))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "HostKvElastic")
    callers = set()
    for fn in cls.body:
        if isinstance(fn, ast.FunctionDef):
            for node in ast.walk(fn):
                if isinstance(node, ast.Call) and ast.unparse(node.func) == "_vramhaus_surplus":
                    callers.add(fn.name)
    assert callers == {"surplus_notify", "surplus_deliver"}, callers
    for name in ("handback_serve", "handback_serve_nopause"):
        assert "_in_serve" in inspect.getsource(getattr(ke.HostKvElastic, name)), name


# ---- delta review A1 / A3 / A8 ------------------------------------------------------------------------------------------------------------------
def test_delta_a1_the_seat_plans_the_give_on_the_measurement_not_the_mirror(boss):
    """F2 does not write the mirror: after a growth the mirror still shows the bytes the ceiling took. The seat must MEASURE at its event, or it books "fits into the free VRAM", asks no
    shrink_ceiling and finds the driver empty (DRVROOM REFUSED / MAP FAILED)."""
    h = _acct(3000.0)                                   # fresh, and stale in substance: F2 below takes ~1.9 GiB of it
    ex = boss.surplus_exec = FakeCeiling()
    boss.surplus_probe = probe(3000.0)
    boss.surplus_event("pass_end")
    assert ex.arena.k_cap == 116 and h.snapshot.free_mib == 3000.0
    boss.surplus_probe = probe(1100.0)                  # the measurement at the seat's event: 76 MiB over the plan line
    g = boss.seat_book(VH.SeatAsk(mib={0: 400.0}, n_want=7, n_live=6, base=8, why="test"))
    assert ex.given and ex.arena.k_cap < 116 and g.ok and "entscheidung=abgegeben" in _log()
    assert h.snapshot.free_mib == 3000.0


def test_delta_a1_without_a_measurement_the_seat_keeps_the_mirror_path(boss):
    h = _acct(3000.0)
    ex = boss.surplus_exec = FakeCeiling()
    boss.surplus_probe = lambda: None
    g = boss.seat_book(VH.SeatAsk(mib={0: 400.0}, n_want=7, n_live=6, base=8, why="test"))
    assert g.ok and not ex.given and g.rule == "free"


def test_delta_a3_the_user_reserve_is_held_once_each_arm_against_its_own_line():
    reserve = 4096.0
    # driver-free 14000, books = fill 84 + ahead 15 + stage 0 + reserve 4096; the floor line = reserve + 400 + 128 = 4624
    m = {"avail_mib": 14000 - 84 - 15 - reserve, "free_mib": 14000.0, "books_mib": 84 + 15 + reserve, "reserve_mib": reserve, "line_mib": reserve + 528}
    got = VH.line_margin_mib(m, 1024.0)
    assert got == pytest.approx(min(14000 - 99 - reserve - 1024, 14000 - 99 - (reserve + 528))), got
    assert got == pytest.approx(14000 - 99 - reserve - 1024)       # the plan arm: the reserve once (was ~8.6 GiB kept free for a 4 GiB reserve)
    old = max(1024.0, reserve + 528.0)                               # the double count: avail - max(plan, floor line)
    assert (m["avail_mib"] - old) < got - 3000
    # a probe that names no books / reserve is read as avail only: max(plan, line)
    assert VH.line_margin_mib({"avail_mib": 2000.0, "line_mib": 1800.0}, 1024.0) == pytest.approx(200.0)


def test_delta_a3_through_the_event_a_big_reserve_does_not_swallow_the_surplus(boss):
    _acct(3000.0)
    ex = boss.surplus_exec = FakeCeiling()
    reserve = 4096.0
    boss.surplus_probe = lambda: {"avail_mib": 14000 - 99 - reserve, "free_mib": 14000.0, "books_mib": 99 + reserve, "reserve_mib": reserve, "line_mib": reserve + 528,
                                  "prefill_waits": False, "note": "t"}
    out = boss.surplus_event("pass_end")
    assert out["surplus"] == pytest.approx(14000 - 99 - reserve - 1024)


def test_delta_a8_the_main_figure_is_card_0_the_peers_are_keys(boss):
    h0 = _acct(1200.0)                                  # 176 over the plan line
    h1 = VH.arm(1, 20480.0)
    h1.measure(free_mib=1700.0, src={"frei": "test"})   # a 3080: 676 over
    e = boss.surplus_effect()
    assert e["free_above_plan_mib"] == pytest.approx(176.0)
    assert e["free_above_plan_c1_p50"] == pytest.approx(676.0)


# ---- delta 2: D2 refusal marks the event due, A5 "a prefill can START", dauer_ms / arms in the line ----------------------------------------------------
@pytest.mark.parametrize("what", ["map_busy", "handback_open", "fill_running"])
def test_delta_d2_a_blocker_marks_the_event_due_on_the_executor(boss, what):
    _acct(3000.0)
    ex = boss.surplus_exec = FakeCeiling()
    boss.surplus_probe = probe(3000.0)
    if what == "map_busy":
        ex._busy = "a map-up runs"
    elif what == "handback_open":
        ex._handback = {"t0": 0.0}
    else:
        ex._fill_job = {"x": 1}
    boss.surplus_event("room_landed")
    assert ex._surplus_due == "room_landed" and ex.grown == []
    boss.surplus_event("nachgeholt:redistribute:x")
    assert ex._surplus_due == "redistribute:x", "the prefix must not pile up"


def test_delta_a5_the_startable_fact_is_asked_at_the_event_from_the_registering_thread_only(monkeypatch):
    import threading

    from flliper.srt import formhp_chunk_fit as cf

    cf.note_prefill_waiting(True)                       # the queue is NOT empty
    asked = []
    try:
        assert cf.prefill_startable_now() == (True, False), "no callback: the old flag, not known"
        cf.set_prefill_startable(lambda: asked.append(1) or False)    # nothing can start (every seat taken)
        assert cf.prefill_startable_now() == (False, True) and asked == [1]
        got = []
        t = threading.Thread(target=lambda: got.append(cf.prefill_startable_now()))
        t.start()
        t.join()
        assert got == [(True, False)] and asked == [1], "asked from a foreign thread"
        cf.set_prefill_startable(lambda: True)
        assert cf.prefill_startable_now() == (True, True)
        cf.set_prefill_startable(lambda: 1 / 0)
        assert cf.prefill_startable_now() == (True, False)
    finally:
        cf.set_prefill_startable(None)
        cf.note_prefill_waiting(False)


def test_delta_a5_a_full_queue_without_a_seat_grows_a_startable_prefill_defers_each_with_its_own_counter(boss):
    _acct(3000.0)
    ex = boss.surplus_exec = FakeCeiling()
    base = {"avail_mib": 3000.0, "line_mib": 0.0, "note": "t", "queue_waits": True, "startable_known": True}
    boss.surplus_probe = lambda: dict(base, prefill_waits=False)
    out = boss.surplus_event("mapup-commit")
    assert out["grown"] > 0 and boss.counters.get("surplus_queue_no_seat") == 1 and "warteschlange=voll-ohne-sitz" in _log()
    ex2 = boss.surplus_exec = FakeCeiling()
    boss.surplus_probe = lambda: dict(base, prefill_waits=True)
    # formhp-qmvram-refill-1111 (review BLOCK): the prefill_waits deferral is LIFTED -- a waiting prefill no longer leaves
    # the bytes idle (the refill reserves _pend/transient instead, and the next pass re-lends). It still grows; the
    # observability counter stays. No _pend/transient here -> the full surplus grows.
    assert boss.surplus_event("mapup-commit")["grown"] > 0.0 and ex2.grown
    assert boss.counters.get("surplus_idle_prefill_starts") == 1


def test_delta_a5_the_boot_registers_the_fact_once_no_hook_per_round():
    import inspect

    from flliper.srt import formhp_scheduler_hooks as hooks

    src = inspect.getsource(hooks)
    assert src.count("CF.set_prefill_startable(") == 1
    i = src.index("CF.set_prefill_startable(")
    assert "prefill_can_start(self)" in src[i:i + 300]
    assert "set_prefill_startable" not in inspect.getsource(hooks.handback_tick), "registered per round"


def test_delta_d1_the_line_names_its_duration_and_both_arms(boss):
    _acct(3000.0)
    boss.surplus_exec = FakeCeiling()
    reserve = 512.0
    boss.surplus_probe = lambda: {"avail_mib": 4000.0 - reserve, "free_mib": 4000.0, "books_mib": reserve, "reserve_mib": reserve, "line_mib": reserve + 528,
                                  "prefill_waits": False, "note": "t"}
    boss.surplus_event("pass_end")
    line = [l for l in VH._LOG.lines if "entscheidung=gewachsen" in l][-1]
    assert "dauer_ms=" in line and "arm_plan=" in line and "arm_floor=" in line and "reserve=512" in line and "floor_line=1040" in line, line
    boss.surplus_probe = probe(1100.0)
    VH._LOG.lines.clear()
    boss.surplus_event("pass_end")
    assert "dauer_ms=" in _log()


def test_delta_a8_rest_no_fresh_card_0_no_main_figure(boss):
    VH.arm(1, 20480.0).measure(free_mib=1700.0, src={"frei": "t"})
    e = boss.surplus_effect()
    assert "free_above_plan_mib" not in e and "free_above_plan_c1_p50" in e
