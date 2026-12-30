# SPDX-License-Identifier: Apache-2.0
"""formhp-vramhaus-1108 FORMHP-VRAMHAUS: ONE VRAM household per card.

One place decides about the VRAM (08.11.), and it never makes a decode or a prefill stand still for something that has nothing to do
with it. Pinned (CPU only):
  * the room = measured need - free above the plan line - the held pool's measured free bytes (signed: a surplus goes back), whole slots, <= ceiling;
  * 230v7u (cold-freevram-1108): the second grow of 4440 MiB on a credit of 14 of 4210 MiB does not happen -- the pool's measured free bytes count;
  * pass end: the room stands only for an admitted next pass and only until the next scheduler event; a decode batch / an event without a pass /
    a request end give it back; no price, no seed, no clock;
  * victims: partner VRAM places first, the CPU only for the rest; the prefill waits only when victims go to partner places;
  * NEVER BLOCKS (mutants): a hung measurement holding the mirror's lock, a hung log handler -- decisions return at once; the round path never imports
    the household;
  * wiring: ChunkFit.room in household mode (no LONGREST ceiling, no Paket-S / Pass-Hold / linger), handback_tick's pass end, the gate's decode break
    (also with the gate switch off); the switch 0 restores the old deciders.
"""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import ast
import logging
import os
import pathlib
import re
import threading
import time
import types

import pytest

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.srt import formhp_lendack as la  # noqa: E402
from flliper.srt import formhp_pdconc as pdc  # noqa: E402
from flliper.srt import formhp_pfpool as pp  # noqa: E402
from flliper.srt import formhp_scheduler_hooks as hooks  # noqa: E402
from flliper.srt import formhp_vram_haus as vh  # noqa: E402

#: conftest: this module tests the household (the others pin the fallback)
VRAMHAUS_ON = True
MIB = 1 << 20
SRT = pathlib.Path(vh.__file__).resolve().parent


class _Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def _sink():
    s = vh._LineSink()
    s.keep_lines = 200
    return s


def _haus(free=1200.0, room=0.0, pool=0.0, slot=48.0, ceiling=18000.0, partner=0, plan=1024.0, hard=400.0):
    clk = _Clock()
    h = vh.Haushalt(0, 32607, plan_line_mib=plan, hard_floor_mib=hard, clock=clk, sink=_sink())
    h.measure(free_mib=free, owners={vh.ROOM: room, vh.EXPERTS: 20000.0}, pool_free_mib=pool, slot_mib=slot, room_ceiling_mib=ceiling,
              partner_free_places=partner)   # partner=None: not measured (S1 production)
    return h, clk


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMHAUS", "1")
    vh.reset_for_tests()
    hooks._HAUS_EV.update(n=0, force=False)
    cf._CHAIN.update(open=False, t0=None, listeners=[], r0=None, ends_run=0)
    la.reset_for_tests()
    cf.LONGREST_EP.clear()
    cf.LONGREST_EP["on"] = False
    yield
    vh.reset_for_tests()
    cf.LONGREST_EP.clear()
    cf.LONGREST_EP["on"] = False


# ---------------------------------------------------------------------------------------------------------------------------------------------
# 1. the core rule
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_room_is_the_measured_need_less_free_and_pool_in_whole_slots():
    h, _ = _haus(free=1200.0, pool=300.0, slot=48.0)
    g = h.pass_start(vh.Ask("chunk-room", need_mib=5000.0, rows=16384))
    lack = 5000.0 - (1200.0 - 1024.0) - 300.0
    assert g.ok and g.room_target_mib >= lack and g.room_target_mib - lack < 48.0, g
    assert g.room_target_mib % 48.0 == 0 and g.lend_slots == int(g.room_target_mib // 48.0)
    assert h.snapshot.owners[vh.ROOM] == g.room_target_mib
    assert any("ev=pass_start" in ln and "vorher=" in ln and "nachher=" in ln and "frei=" in ln and "grund=" in ln for ln in h.sink.lines)


def test_surplus_goes_back_at_the_pass_start():
    h, _ = _haus(free=1024.0 + 6000.0, room=5686.0)  # the room's rows are in the free reading
    g = h.pass_start(vh.Ask("chunk-room", need_mib=1253.0, rows=15680))
    assert g.room_delta_mib < 0 and g.room_target_mib <= 5686.0 - (6000.0 - 1253.0) + 48.0, g
    assert "surplus" in g.reason


def test_230v7u_second_grow_does_not_happen_when_the_pool_free_bytes_count():
    # Room 5686 MiB lent, the held pass pool has 4210 MiB free (expandable: the passes ran in it with grow 0), a 15680-row pass needs 5208 + 255
    h, _ = _haus(free=1024.0 + 1485.0, room=5686.0, pool=4210.0)
    g = h.pass_start(vh.Ask("chunk-room", need_mib=5208.0 + 255.0, rows=15680))
    assert g.room_delta_mib <= 0.0, g  # the old packed credit (14 MiB) lent +4440 MiB here
    # the same pass with the packed credit's 14 MiB grows -- the direction the household removes
    h2, _ = _haus(free=1024.0 + 1485.0, room=5686.0, pool=14.0)
    assert h2.pass_start(vh.Ask("chunk-room", need_mib=5208.0 + 255.0, rows=15680)).room_delta_mib > 3000.0


def test_ceiling_bounds_the_room_and_the_plan_line_is_never_planned_into():
    h, _ = _haus(free=1024.0 + 0.0 + 500.0, ceiling=1000.0, slot=0.0)
    g = h.pass_start(vh.Ask("chunk-room", need_mib=2000.0))
    assert g.room_target_mib == 1000.0 and "ceiling" in g.reason
    h2, _ = _haus(free=1024.0, ceiling=1000.0, slot=0.0)  # nothing above the plan line, 624 MiB between plan line and hard floor
    g2 = h2.pass_start(vh.Ask("chunk-room", need_mib=1500.0, min_mib=1500.0))
    # Planned to the 1-GB line -- the band to the hard floor is for runtime surprises, a decision does not take it
    assert g2.from_free_mib == 0.0 and not g2.ok and g2.covered_mib == pytest.approx(1000.0) and "not planned into" in g2.reason


def test_stale_free_reading_counts_no_free():
    h, clk = _haus(free=9000.0, slot=0.0)
    clk.t += vh.FREE_FRESH_S + 1.0
    g = h.pass_start(vh.Ask("chunk-room", need_mib=1000.0))
    assert g.room_target_mib == 1000.0 and "stale" in g.reason


def test_victims_go_to_partner_places_first_and_only_the_rest_to_cpu():
    h, _ = _haus(free=1024.0, slot=100.0, partner=5)
    h.measure(move_ms_per_slot=2.0)
    g = h.pass_start(vh.Ask("chunk-room", need_mib=1000.0))
    assert g.lend_slots == 10 and g.to_partner == 5 and g.to_cpu == 5
    assert g.wait == vh.WAIT_VICTIMS and g.max_wait_ms == 10.0
    h2, _ = _haus(free=1024.0, slot=100.0, partner=0)
    g2 = h2.pass_start(vh.Ask("chunk-room", need_mib=1000.0))
    assert g2.to_cpu == 10 and g2.wait == vh.WAIT_NONE and "no free VRAM place" in g2.reason


def test_unmeasured_partner_places_claim_no_cpu_victims():
    h, _ = _haus(free=1024.0, slot=100.0, partner=None)
    g = h.pass_start(vh.Ask("chunk-room", need_mib=1000.0))
    assert g.lend_slots == 10 and g.to_partner == 0 and g.to_cpu == 0 and g.wait == vh.WAIT_NONE
    assert "not measured (S2)" in g.reason and any("opfer KE (S2)" in ln for ln in h.sink.lines)


# ---------------------------------------------------------------------------------------------------------------------------------------------
# 2. the pass end
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_pass_end_without_an_admitted_next_pass_gives_everything_back():
    h, _ = _haus(room=6091.0)
    r = h.pass_end(False, event=1, why="kein Prefill wartet")
    assert r.give_mib == 6091.0 and not r.stand and h.snapshot.owners[vh.ROOM] == 0.0


def test_pass_end_stands_only_until_the_next_event_and_the_next_pass_consumes_it():
    h, clk = _haus(room=6091.0)
    assert h.pass_end(True, event=1).stand and h.standing()
    clk.t += 0.05
    h.pass_start(vh.Ask("chunk-room", need_mib=100.0))  # the next pass came: the stand is consumed (re-sized)
    assert not h.standing() and h.counters.get("stand_consumed") == 1
    assert h.effect()["held_after_end_mib_s_per_min"] > 0.0


def test_a_stand_with_no_pass_until_the_next_event_goes_back():
    h, clk = _haus(room=6091.0)
    assert h.pass_end(True, event=7).stand
    clk.t += 76.0  # 230v7u: the room stood 76 s -- here the event count decides, never the clock
    r = h.pass_end(True, event=8)
    assert not r.stand and r.give_mib == 6091.0 and "kein Pass" in r.reason


def test_a_sized_pass_consumes_the_stand_even_when_room_returns_before_asking():
    h, _ = _haus(room=3000.0)
    h.pass_end(True, event=1)
    h.note_pass()   # chunk_fit_width sized the admitted pass (room() returned early: it fits)
    assert not h.standing() and h.counters.get("stand_consumed") == 1
    r = h.pass_end(True, event=2)   # the tick after that pass: a fresh decision, not "no pass came"
    assert r.stand and "kein Pass" not in r.reason


def test_decode_break_and_request_end_give_a_standing_room_back():
    h, _ = _haus(room=3000.0)
    h.pass_end(True, event=1)
    r = h.decode_break()
    assert not r.stand and r.give_mib == 3000.0 and h.counters.get("decode_break") == 1
    h2, _ = _haus(room=3000.0)
    h2.pass_end(True, event=1)
    assert h2.request_end(aborted=True).give_mib == 3000.0


def test_a_repeated_give_while_the_return_runs_is_counted_not_logged_and_credits_once():
    h, _ = _haus(room=3000.0)
    e0 = h.snapshot.owners[vh.EXPERTS]
    h.pass_end(False, event=1, room_mib=3000.0)
    n = len(h.sink.lines)
    h.pass_end(False, event=2, room_mib=2500.0)   # the return still runs: transient > 0 at the next tick
    assert len(h.sink.lines) == n and h.counters.get("give_repeat") == 1
    assert h.snapshot.owners[vh.EXPERTS] == e0 + 3000.0


def test_no_price_seed_or_clock_in_the_return_rule():
    """The household's return rule reads no decode cold share, no hold price, no TTL (the removed deciders' inputs)."""
    src = (SRT / "formhp_vram_haus.py").read_text()
    tree = ast.parse(src)
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} | {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    for bad in ("decode_cold_frac", "ROOM_DECODE_COLD_FRAC", "hold_round_price", "ROOM_COST_TTL_S", "room_cost_ms_per_mib", "longrest_want"):
        assert bad not in names, bad


# ---------------------------------------------------------------------------------------------------------------------------------------------
# 3. never blocks (hard condition, mutants)
# ---------------------------------------------------------------------------------------------------------------------------------------------
def _run_with_deadline(fn, deadline_s=1.0):
    out = {}
    t = threading.Thread(target=lambda: out.setdefault("r", fn()), daemon=True)
    t.start()
    t.join(deadline_s)
    return (not t.is_alive()), out.get("r")


def test_decisions_never_wait_for_a_hung_measurement_holding_the_mirror_lock():
    h, _ = _haus(free=1200.0, room=2000.0)
    assert h._lock.acquire()  # a measurement hung inside the lock (the mirror cannot be swapped)
    try:
        done, g = _run_with_deadline(lambda: h.pass_start(vh.Ask("chunk-room", need_mib=3000.0)))
        assert done and g is not None and g.ok, "pass_start waited for the household's lock"
        done2, r = _run_with_deadline(lambda: h.pass_end(False, event=1, room_mib=2000.0))
        assert done2 and r.give_mib == 2000.0
        done3, ok = _run_with_deadline(lambda: h.measure(free_mib=5.0))
        assert done3 and ok is False   # the measurement is dropped, never the decision
        assert h.stale_answers == 2
    finally:
        h._lock.release()


def test_mutant_a_blocking_lock_in_pass_start_is_caught(monkeypatch):
    """The test above must catch a decision that takes the lock blocking (the danger direction: a hung household stalls the prefill)."""
    h, _ = _haus(free=1200.0)
    monkeypatch.setattr(h, "_decide_lock", lambda: h._lock.acquire(timeout=3.0) or True)   # the mutant: waits for the lock
    assert h._lock.acquire()
    try:
        done, _ = _run_with_deadline(lambda: h.pass_start(vh.Ask("chunk-room", need_mib=3000.0)), deadline_s=0.5)
        assert not done, "the mutant did not block -- the never-blocks test would not see a blocking decision"
    finally:
        h._lock.release()


def test_hung_log_handler_never_blocks_a_decision():
    gate = threading.Event()

    class _Hang(logging.Handler):
        def emit(self, record):
            gate.wait(5.0)

    lg = logging.getLogger(vh.__name__)
    hd = _Hang()
    lg.addHandler(hd)
    old = lg.level
    lg.setLevel(logging.INFO)
    try:
        sink = vh._LineSink()
        h = vh.Haushalt(0, 32607, sink=sink)
        h.measure(free_mib=1200.0, slot_mib=48.0, room_ceiling_mib=18000.0)
        t0 = time.perf_counter()
        for _ in range(sink.MAX_PENDING + 50):
            h.pass_start(vh.Ask("chunk-room", need_mib=100.0))
        assert time.perf_counter() - t0 < 10.0
        assert sink.dropped > 0   # bounded: a hung handler costs dropped lines, never a decision
    finally:
        gate.set()
        lg.removeHandler(hd)
        lg.setLevel(old)


ROUND_PATH = ("formhp_dstep.py", "formhp_round_run.py", "formhp_round_run_sched.py", "formhp_graph_window.py", "formhp_round_gate.py",
              "formhp_round_side.py", "formhp_round_transient.py", "formhp_roundgap.py", "formhp_handback_nopause.py")


def test_round_path_never_imports_the_household():
    seen = 0
    for name in ROUND_PATH:
        p = SRT / name if (SRT / name).exists() else SRT / "speculative" / name   # the RUN files live under speculative/
        if not p.exists():
            continue
        seen += 1
        # formhp-vramhaus-1108 S2-B: the RUN planner may READ the ring flag (``_RING``) by module lookup; it never asks the household anything
        bad = [ln for ln in p.read_text().splitlines()
               if "formhp_vram_haus" in ln and "_RING" not in ln and "sys.modules.get" not in ln and not ln.lstrip().startswith("#")]
        assert not bad, f"{name} reaches the household: the decode must never call it ({bad[:2]})"
        txt = p.read_text()
        assert not re.search(r"formhp_vram_haus[^\n]*\.(get|pass_start|pass_end|measure|room_refused)\(", txt), name
    assert seen >= 6, f"only {seen} round-path files found"
    tree = ast.parse((SRT / "formhp_vram_haus.py").read_text())
    mods = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    mods |= {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
    assert "torch" not in mods and not any(m and "formhp_kv_elastic" in m for m in mods), mods  # no device, no executor


# ---------------------------------------------------------------------------------------------------------------------------------------------
# 4. FEATURE-EFFECT feed
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_free_cold_counts_only_free_beside_decode_rounds_with_a_lent_room():
    h, clk = _haus()
    h.note_idle(6000.0, 100, True)
    clk.t += 1.0
    h.note_idle(6000.0, 100, True)        # no decode round ran: nothing
    clk.t += 1.0
    h.note_idle(6000.0, 130, False)       # decode ran, nothing lent: nothing
    clk.t += 1.0
    h.note_idle(6000.0, 160, True)        # decode beside a lent room with 6 GiB free above the line
    assert h.fe_free_cold_mib_s == pytest.approx(6000.0)


def test_effect_line_registers_and_observes(monkeypatch):
    seen = []
    from flliper.srt import feature_effect_lines as fel

    monkeypatch.setattr(fel, "vram_haushalt", lambda eff: seen.append(eff))
    h, clk = _haus()
    assert vh.effect_tick(h, clk.t) and not vh.effect_tick(h, clk.t + 1.0) and vh.effect_tick(h, clk.t + vh.EFFECT_PERIOD_S + 1)
    assert len(seen) == 2 and "free_cold_mib_s_per_min" in seen[0] and "held_after_end_mib_s_per_min" in seen[0]


# ---------------------------------------------------------------------------------------------------------------------------------------------
# 5. wiring: ChunkFit.room
# ---------------------------------------------------------------------------------------------------------------------------------------------
class _Arena:
    slots_boot = 175

    def mapped(self, k):
        return int(k) * 127 * MIB


class _Ex:
    def __init__(self, transient_mib=0):
        self.transient = int(transient_mib) * MIB
        self.k = 125
        self.arena = _Arena()
        self.room_owed = False
        self.sets = []
        self.room_wait = None
        self._handback = None

    def set_transient(self, n):
        self.transient = int(n)
        self.sets.append(int(n))
        return types.SimpleNamespace(ms=120.0, note="")

    def give_back_fit(self, want, budget):
        return max(int(want), int(self.transient) - max(0, int(budget)))


def _need(rows, *a, **k):
    return int((0.30 * int(rows) + 200.0) * MIB)


def _room_fit(monkeypatch, transient_mib=0, avail_mib=1170, pool_free_mib=0):
    import sys

    torch_stub = types.SimpleNamespace(cuda=types.SimpleNamespace(synchronize=lambda: None, empty_cache=lambda: None,
                                                         is_available=lambda: False))  # no card: the give-back is not driver-bound
    monkeypatch.setitem(sys.modules, "torch", torch_stub)
    ex = _Ex(transient_mib)
    monkeypatch.setattr(ke, "installed", lambda: ex)
    monkeypatch.setattr(cf, "_effective_raw", lambda rows, *a, **k: _need(rows))
    monkeypatch.setattr(cf, "_kv_staging", lambda rows: 0)
    monkeypatch.setattr(cf, "effective_need_bytes", lambda rows, *a, **k: _need(rows))
    monkeypatch.setattr(cf, "room_min_saved_chunks", lambda: 2)
    monkeypatch.setattr(pp, "haus_usable_free_bytes", lambda: (int(pool_free_mib) * MIB, ""))
    monkeypatch.setattr(pp, "credit_evidence", lambda rows: (None, 0))
    monkeypatch.setattr(cf, "_pool_credit", lambda rows: int(pool_free_mib) * MIB)   # review B1: the room takes the width decision's credit
    monkeypatch.setattr(pdc, "room_cap_bytes", lambda ex, decode_live, remaining, held: None)
    f = cf.ChunkFit(16384, 64)
    f._avail = int(avail_mib) * MIB
    monkeypatch.setattr(f, "_room_ratchet_target", lambda t, r: t)
    return f, ex


def test_room_lends_the_measured_lack_not_the_longrest_ceiling(monkeypatch):
    f, ex = _room_fit(monkeypatch)
    f.room(64, 40000, decode_live=False, long_queued=True, long_rest=40000)
    lack = _need(16384) - (f._avail - cf.plan_line_mib() * MIB)
    slot = 127 * MIB
    assert lack <= ex.transient < lack + slot, (ex.transient // MIB, lack // MIB)
    assert ex.transient < cf.room_ceiling_bytes(ex) // 2      # LONGREST lent the ceiling (85 % of the arena)
    assert not cf.longrest_active()
    h = vh.get(0)
    assert h is not None and h.snapshot.owners[vh.ROOM] == ex.transient / MIB   # the landed room is the household's ROOM owner


def test_room_counts_the_held_pool_free_bytes(monkeypatch):
    f, ex = _room_fit(monkeypatch, pool_free_mib=3000)
    f.room(64, 40000, decode_live=False, long_queued=True, long_rest=40000)
    lack = _need(16384) - (f._avail - cf.plan_line_mib() * MIB) - 3000 * MIB
    assert lack <= ex.transient < lack + 127 * MIB


def test_give_back_at_prefill_done_has_no_hold_and_no_linger(monkeypatch):
    f, ex = _room_fit(monkeypatch, transient_mib=6091, avail_mib=4261)
    called = {"beside": 0, "pass": 0}
    monkeypatch.setattr(f, "_hold_beside", lambda *a, **k: called.__setitem__("beside", called["beside"] + 1) or True)
    monkeypatch.setattr(f, "_pass_hold", lambda *a, **k: (called.__setitem__("pass", called["pass"] + 1) or (True, 0)))
    monkeypatch.setattr(cf, "room_linger_s", lambda: 60.0)
    f._room_need_t = f.clock()
    f.room(f.cap, 0, decode_live=True, long_queued=True)
    assert called == {"beside": 0, "pass": 0}
    assert ex.transient < 6091 * MIB   # given back (the 230v7u "HOLD ON beside decoding seats" kept 6091 MiB here)


def test_switch_off_restores_the_old_deciders(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMHAUS", "0")
    f, ex = _room_fit(monkeypatch, transient_mib=6091, avail_mib=4261)
    called = {"beside": 0}
    monkeypatch.setattr(f, "_hold_beside", lambda *a, **k: called.__setitem__("beside", called["beside"] + 1) or True)
    monkeypatch.setattr(f, "_hold_long_queued", lambda lq: True)
    f.room(f.cap, 0, decode_live=True, long_queued=True)
    assert vh.get(0) is None
    assert called["beside"] == 1 and ex.transient == 6091 * MIB   # the old Paket-S hold decided (held)


def _fake_pool(monkeypatch, segs):
    monkeypatch.setattr(pp, "_KEPT", {"pass": object()})
    monkeypatch.setattr(pp, "_pool_snapshot", lambda p: segs)


def _seg(free_mib, segment_type="large", expandable=False):
    return {"segment_type": segment_type, "is_expandable": expandable, "total_size": (free_mib + 10) * MIB,
            "blocks": [{"state": "inactive", "size": free_mib * MIB}, {"state": "active_allocated", "size": 10 * MIB}]}


def test_pool_free_counts_large_blocks_only_and_expandable_only_while_usable(monkeypatch):
    """review-coldfree-1108 F1/F3: free bytes torch cannot serve to a pass are no pool free (the OOM direction of an over-credit)."""
    from flliper.srt import formhp_expandable as fx

    _fake_pool(monkeypatch, [_seg(1000), _seg(4210, expandable=True), _seg(3, segment_type="small")])
    monkeypatch.setitem(fx.STATE, "tried", True)
    monkeypatch.setitem(fx.STATE, "active", True)
    monkeypatch.setitem(fx.STATE, "suspended", 0)
    b, note = pp.haus_usable_free_bytes()
    assert b == (1000 + 4210) * MIB and "small pool 3 MiB" in note
    monkeypatch.setitem(fx.STATE, "suspended", 1)          # a saver region runs: torch skips expandable blocks
    b, note = pp.haus_usable_free_bytes()
    assert b == 1000 * MIB and "not usable" in note
    monkeypatch.setitem(fx.STATE, "suspended", 0)
    monkeypatch.setitem(fx.STATE, "active", False)        # the re-enable after a saver region failed: left off
    b, note = pp.haus_usable_free_bytes()
    assert b == 1000 * MIB and "not usable" in note
    monkeypatch.setitem(fx.STATE, "tried", False)         # formhp never switched it (env-configured allocator): usable
    assert pp.haus_usable_free_bytes()[0] == (1000 + 4210) * MIB


def test_room_takes_the_width_credit_with_the_measured_creep_off(monkeypatch):
    # review B1: the creep comes off inside pfpool.kept_credit (usable_credit "crept") -- the room takes that credit, as the width decision does
    f, ex = _room_fit(monkeypatch)
    monkeypatch.setattr(pp, "haus_usable_free_bytes", lambda: (3000 * MIB, ""))
    monkeypatch.setattr(cf, "_pool_credit", lambda rows: (3000 - 944) * MIB)   # 1703 PASS 229: real extra need, taken off by kept_credit
    f.room(64, 40000, decode_live=False, long_queued=True, long_rest=40000)
    lack = _need(16384) - (f._avail - cf.plan_line_mib() * MIB) - (3000 - 944) * MIB
    assert lack <= ex.transient < lack + 127 * MIB


# ---------------------------------------------------------------------------------------------------------------------------------------------
# 6. wiring: handback_tick's pass end, the gate's decode break
# ---------------------------------------------------------------------------------------------------------------------------------------------
class _TickFit:
    cap = 16384

    def __init__(self):
        self.rooms = []

    def room(self, cap, rows, **kw):
        self.rooms.append((cap, rows, kw))


def _tick_setup(monkeypatch, n_short=1, rounds=100, waiting=True, episode=False):
    # the S1 one-event rule = FLLIPER_FORMHP_VRAMHAUS_EPISODE=0 (the episode rule is pinned in test_formhp_vramhaus_episode_1109)
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMHAUS_EPISODE", "1" if episode else "0")
    monkeypatch.setattr(hooks, "_side_pause", lambda *_a, **_k: False)
    monkeypatch.setattr(hooks, "_longrest_holds", lambda: False)
    monkeypatch.setattr(hooks, "_after_room", lambda *_a, **_k: None)
    monkeypatch.setattr(hooks, "_foreign_lazy_on", lambda: False)
    monkeypatch.setattr(hooks, "decode_waits", lambda _s: True)
    fit = _TickFit()
    s = types.SimpleNamespace(_formhp_chunk_fit=fit, waiting_queue=[object()] if waiting else [], chunked_req=None, last_batch=None,
                              _cxxrun=types.SimpleNamespace(rounds=rounds))
    ex = types.SimpleNamespace(lendack_drv=None, transient=6091 * MIB, _handback=None, _owed_tail=None, starts=[])
    ex.handback_start = lambda why: ex.starts.append(why)
    ex.handback_mark_end = lambda: None
    seen = {"short": n_short}
    monkeypatch.setattr(hooks, "long_prefill_waiting", lambda self, gate=None, tick=False, min_rows=None: 0 if min_rows is None else seen["short"])
    cf.note_prefill_chain_open(hooks._run_rounds(s))
    h = vh.arm(0, 32607)
    h.measure(owners={vh.ROOM: 6091.0}, free_mib=2000.0)
    return s, ex, fit, seen, h


def test_tick_stands_for_an_admitted_next_pass_then_gives_back_at_the_next_event(monkeypatch):
    s, ex, fit, seen, h = _tick_setup(monkeypatch)
    hooks._HAUS_EV["n"] = 1
    did = hooks.handback_tick(s, ex)
    assert did.startswith("held: vramhaus") and fit.rooms == [] and h.standing()
    hooks._HAUS_EV["n"] = 2   # the next round tick, no pass came in between
    did2 = hooks.handback_tick(s, ex)
    assert did2 == "give-back" and fit.rooms and fit.rooms[-1][1] == 0 and ex.starts == ["prefill-done"]


def test_tick_gives_back_without_an_admitted_pass_even_while_a_short_request_waits_in_a_decoded_chain(monkeypatch):
    s, ex, fit, seen, h = _tick_setup(monkeypatch, n_short=0)
    hooks._HAUS_EV["n"] = 1
    assert hooks.handback_tick(s, ex) == "give-back"
    s2, ex2, fit2, _, h2 = _tick_setup(monkeypatch, n_short=1)
    s2._cxxrun.rounds = 101   # the decode RUN consumed a round since the chain opened (formhp-peerrtt-1108's chain end)
    hooks._HAUS_EV["n"] = 3
    assert hooks.handback_tick(s2, ex2) == "give-back"


def test_gate_decode_break_gives_a_standing_room_back_before_the_launch_also_with_the_gate_switch_off(monkeypatch):
    s, ex, fit, seen, h = _tick_setup(monkeypatch)
    hooks._HAUS_EV["n"] = 1
    hooks.handback_tick(s, ex)
    assert h.standing()
    monkeypatch.setattr(ke, "installed", lambda: ex)
    monkeypatch.setattr(ke, "handback_gate_on", lambda: False)
    monkeypatch.setattr(hooks, "_long_forward", lambda b: False)    # a decode / verify batch
    did = hooks._handback_gate_body(s, object())
    assert did == "give-back" and fit.rooms and h.counters.get("decode_break") == 1 and not h.standing()


def test_tick_switch_off_is_the_old_chainhold(monkeypatch):
    s, ex, fit, seen, h = _tick_setup(monkeypatch)
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMHAUS", "0")
    monkeypatch.setattr(hooks, "decode_waits", lambda _s: False)
    hooks._CHAINHOLD_SW.clear()
    did = hooks.handback_tick(s, ex)
    assert did.startswith("held: prefill chain open")   # the old CHAINHOLD decided


# ---------------------------------------------------------------------------------------------------------------------------------------------
# 7. review-vramhaus-s1-1108 (Fix-Commit desk/formhp-vramhaus-rv-1108)
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_review_b1_room_and_width_take_the_same_pool_credit(monkeypatch):
    """B1 (hoch, Prefill schmal): CHUNK-FIT's width decision subtracts ``_pool_credit`` (pfpool.kept_credit: shared pass pool only, capped at the pass's
    pool share, package R packing). A room sized with a different (larger) pool term is too small for the width: decide's re-fit stays narrow. 230v7u:
    every kept pool's free bytes 4210 MiB vs the width credit 14 MiB -> ~4.2 GiB too little room."""
    f, ex = _room_fit(monkeypatch)
    monkeypatch.setattr(pp, "haus_usable_free_bytes", lambda: (4210 * MIB, ""))
    monkeypatch.setattr(cf, "_pool_credit", lambda rows: 14 * MIB)
    monkeypatch.setattr(cf, "effective_need_bytes", lambda rows, *a, **k: max(0, _need(rows) - 14 * MIB))
    f.room(64, 40000, decode_live=False, long_queued=True, long_rest=40000)
    budget_after = f._avail + ex.transient - cf.plan_line_mib() * MIB      # decide's budget after the lend landed
    assert cf.effective_need_bytes(16384) <= budget_after, (ex.transient // MIB, cf.effective_need_bytes(16384) // MIB, budget_after // MIB)
    assert ex.transient - (cf.effective_need_bytes(16384) - (f._avail - cf.plan_line_mib() * MIB)) < 127 * MIB   # and not more than one slot over


def _gate_setup(monkeypatch, gate_on=True):
    s, ex, fit, seen, h = _tick_setup(monkeypatch)
    hooks._HAUS_EV["n"] = 1
    hooks.handback_tick(s, ex)
    assert h.standing()
    ex._handback = {"gate_t0": None}   # the return of an earlier give-back is still open (the stand kept its rest)
    steps = []

    def _gate(room_step=None, **_k):
        steps.append(room_step())
        return None

    ex.handback_gate = _gate
    monkeypatch.setattr(ke, "installed", lambda: ex)
    monkeypatch.setattr(ke, "handback_gate_on", lambda: gate_on)
    monkeypatch.setattr(hooks, "_long_forward", lambda b: False)    # a decode / verify batch
    return s, ex, fit, h, steps


def test_review_b2_decode_batch_breaks_a_standing_room_also_with_a_return_open(monkeypatch):
    """B2 (hoch, Decode wartet): with a return open the gate's room_step re-stood the room (pass_end saw the admitted prefill, not the launching decode):
    room() never ran, the return never advanced, the gate waited up to handback_gate_ms. Every handback_tick of the gate is a decode break."""
    s, ex, fit, h, steps = _gate_setup(monkeypatch, gate_on=True)
    hooks._handback_gate_body(s, object())
    assert not h.standing(), "the room still stands while a decode batch launches"
    assert fit.rooms and fit.rooms[-1][1] == 0, "room() never drove the return"
    assert steps and all(not str(x).startswith("held: vramhaus") for x in steps), steps
    assert h.counters.get("decode_break") == 1   # counted once per broken stand, not per room_step


def test_review_b2_gate_switch_off_with_a_return_open_still_breaks(monkeypatch):
    s, ex, fit, h, steps = _gate_setup(monkeypatch, gate_on=False)
    hooks._handback_gate_body(s, object())
    assert not h.standing() and fit.rooms and fit.rooms[-1][1] == 0


def test_review_b3_a_ceiling_cut_lend_below_the_plan_line_is_never_refused():
    """B3 (mittel, OOM-Richtung): free below the plan line and the ceiling cutting the lend -- the 'min does not fit' refusal with min 0 lent NOTHING,
    the pass then ran at the minimum width on a card below the plan line. Lending frees VRAM: the part under the ceiling is always lent."""
    h, _ = _haus(free=0.0, ceiling=500.0, slot=0.0)
    g = h.pass_start(vh.Ask("chunk-room", need_mib=300.0))
    assert g.ok and g.room_delta_mib == 500.0, g


def test_review_b4_line_sink_bound_is_the_real_queue_depth():
    """B4 (niedrig, Instrument): the bound read a non-atomic counter two threads update; a drifted counter silenced every later line."""
    s = vh._LineSink()
    s.pending = 10 ** 6      # a drifted counter (lost decrements)
    s.emit("x")
    assert s.dropped == 0


def test_review_b2_the_rest_of_a_give_back_never_stands_again_without_a_pass(monkeypatch):
    """B2 root cause: handback_pre_run's room_step after the gate (and any tick that sees a newly admitted prefill) re-stood the rest of a give-back."""
    s, ex, fit, seen, h = _tick_setup(monkeypatch, n_short=0)
    hooks._HAUS_EV["n"] = 1
    assert hooks.handback_tick(s, ex) == "give-back"          # nothing admitted: back
    seen["short"] = 1                                          # a request arrives while the return still runs (transient > 0)
    hooks._HAUS_EV["n"] = 2
    assert hooks.handback_tick(s, ex) == "give-back" and not h.standing()   # room() drives the return on
    assert len(fit.rooms) == 2
    h.note_pass()                                              # a pass came: its pass end may stand again
    hooks._HAUS_EV["n"] = 3
    assert hooks.handback_tick(s, ex).startswith("held: vramhaus") and h.standing()


# ---------------------------------------------------------------------------------------------------------------------------------------------------
# formhp-pfroom2-1113 (PR2B3): NO DECODE CAP ON THE PREFILL ROOM.
#  Prefill and decode run one after the other; during the prefill the decode stands, the room is as
# large as the chunk needs; the decode then starts at once and the experts come back beside it. The roomcapdec-1112 tests that pinned the cap (A2 decode_in_chain chain fact, room_cap_bytes
# force, ASK CUT, room_capped_by_decode, review B1-B3; hf7d3 "grant room 254->11460") are replaced by these: the same scenarios now pin the ABSENCE of the cap.
# The older pdconc cap (formhp-pdconc-1029: only with FLLIPER_FORMHP_PDCONC=1 AND prefill-first OFF = a real concurrent decode) is not Form B's and stays; it is pinned by test_formhp_pdconc_1029.
# ---------------------------------------------------------------------------------------------------------------------------------------------------

_REAL_CAP_BYTES = pdc.room_cap_bytes     # the real function, taken before any test replaces it


def _record_ask(monkeypatch, f):
    asks = []
    orig = f._haus_ask

    def spy(hh, ex, held, need_bytes, rows, credit_rows=None, rows_fit=None):
        g = orig(hh, ex, held, need_bytes, rows, credit_rows=credit_rows, rows_fit=rows_fit)
        asks.append((int(rows), int(need_bytes), float(g.room_target_mib)))
        return g

    monkeypatch.setattr(f, "_haus_ask", spy)
    return asks


class _CapArena(_Arena):
    """175 slots x 48 layers, one slot on every layer = 127 MiB (the harness' mapped(1)); a stage = one slot of all layers."""

    def __init__(self):
        self.layer_rows = {l: 175 for l in range(48)}

    def rows_of(self, l, k):
        return int(k)

    def freed(self, k):
        return (175 - int(k)) * 127 * MIB


_OLD_CAP_MIB = 25 * 127 + 127     # what the removed roomcapdec cap allowed at most (25 whole stages of the 1216-row Basalt cap + a slot): ~3.3 GB


def _image_env_fit(monkeypatch, transient_mib):
    """The image's environment (PDCONC=0, prefill-first at its default ON) with the REAL room_cap_bytes (no stand-in)."""
    monkeypatch.setenv("FLLIPER_FORMHP_PDCONC", "0")
    monkeypatch.delenv("FLLIPER_FORMHP_PREFILL_FIRST", raising=False)
    assert pdc.on() is False
    f, ex = _room_fit(monkeypatch, transient_mib=transient_mib)
    monkeypatch.setattr(pdc, "room_cap_bytes", _REAL_CAP_BYTES)                 # NO stand-in
    for a in ("kv", "gdn"):
        setattr(ex, a, None)
    ex.tokens = ex.boot_tokens = 0
    ex.arena = _CapArena()
    return f, ex


def _room_without_decode(monkeypatch, transient_mib):
    """The room the same pass gets with no decode fact at all (chain without a decode round, decode_live False)."""
    monkeypatch.setitem(cf._CHAIN, "open", False)
    f, ex = _image_env_fit(monkeypatch, transient_mib=transient_mib)
    f.room(64, 19376, decode_live=False, long_queued=True, long_rest=19376)
    return ex.transient


def test_a_decode_round_in_the_chain_does_not_cap_the_room_hf7d3_254_to_the_measured_lack(monkeypatch):
    """hf7d3: pass_end 'a decode round ran in the chain', then the room of the next prefill asked 254 -> 11460 MiB. The decode stands during a prefill: the room is what the chunk needs."""
    f, ex = _image_env_fit(monkeypatch, transient_mib=254)
    cf.note_prefill_chain(True, True)                                           # a decode round ran in this chain (the former chain fact)
    asks = _record_ask(monkeypatch, f)
    f.room(64, 19376, decode_live=False, long_queued=True, long_rest=19376)
    assert asks, "the household was not asked"
    rows, need, room_target = asks[0]
    assert rows >= 16384 and room_target > _OLD_CAP_MIB, (rows, room_target)    # the ask is the chunk's own width and need, not cut to the old Basalt cap
    assert ex.transient // MIB > _OLD_CAP_MIB, ex.transient // MIB
    assert ex.transient == _room_without_decode(monkeypatch, 254), (ex.transient // MIB)   # the room a pass WITHOUT any decode fact gets: a decode changes nothing
    assert "room_capped_by_decode" not in f.last_room_cap[1] and "ask_cut_by_decode" not in f.last_room_cap[1]


def test_a_live_decode_does_not_cap_the_room_in_the_image_environment(monkeypatch):
    f, ex = _image_env_fit(monkeypatch, transient_mib=254)
    asks = _record_ask(monkeypatch, f)
    f.room(64, 19376, decode_live=True, long_queued=True, long_rest=19376)
    assert asks and asks[0][2] > _OLD_CAP_MIB and ex.transient // MIB > _OLD_CAP_MIB
    assert ex.transient == _room_without_decode(monkeypatch, 254)
    assert "by_decode" not in f.last_room_cap[1]


def test_a_held_room_is_not_cut_to_a_decode_cap_either(monkeypatch):
    f, ex = _image_env_fit(monkeypatch, transient_mib=3365)                     # hf7e: held 3365 MiB (above the old cap 3175)
    cf.note_prefill_chain(True, True)
    f.room(64, 19376, decode_live=False, long_queued=True, long_rest=19376)
    assert ex.transient >= 3365 * MIB                                           # the loan it has is kept (never shrunk by a cap)
    assert ex.transient == _room_without_decode(monkeypatch, 3365)
    assert "by_decode" not in f.last_room_cap[1]


def test_the_ask_width_is_not_cut_by_a_decode(monkeypatch):
    """The household is asked for the width the room CEILING pays (formhp-roomneed-1110), never for a width a decode cap pays."""
    f, ex = _image_env_fit(monkeypatch, transient_mib=254)
    cf.note_prefill_chain(True, True)
    seen = []
    orig = f._haus_run_rows
    monkeypatch.setattr(f, "_haus_run_rows", lambda *a, **k: (seen.append(k), orig(*a, **k))[1])
    f.room(64, 19376, decode_live=True, long_queued=True, long_rest=19376)
    assert seen and all(not k for k in seen), seen                              # no room_cap_b keyword (the parameter is gone)
    assert "room_cap_b" not in __import__("inspect").signature(cf.ChunkFit._haus_run_rows).parameters


def test_the_decode_cap_machinery_is_gone_from_the_code():
    import inspect

    from flliper.srt import environ as env

    assert "force" not in inspect.signature(pdc.room_cap_bytes).parameters      # Review B1: the force path is gone
    assert not hasattr(cf, "decode_in_chain") and "decoded_last" not in cf._CHAIN   # A2 chain fact
    assert "decode_present" not in inspect.signature(cf.note_prefill_chain).parameters   # Review B2/B3
    assert not hasattr(hooks, "_decode_present")
    assert not hasattr(env.Envs, "FLLIPER_FORMHP_ROOM_CAP_DECODE_CHAIN")
    src = inspect.getsource(cf)
    for word in ("room_capped_by_decode", "ask_cut_by_decode", "FLLIPER_FORMHP_ROOM_CAP_DECODE_CHAIN", "room_ask_cut", "_dchain"):
        assert word not in src, word
    assert "FLLIPER_FORMHP_ROOM_CAP_DECODE_CHAIN" not in inspect.getsource(env)


def test_the_prefill_chain_still_ends_as_before_without_the_chain_fact(monkeypatch):
    """The chain's own events (formhp-ringback6 / peerrtt) are untouched: a decode round or no waiting prefill ends it and calls the listeners once."""
    monkeypatch.setitem(cf._CHAIN, "open", False)
    monkeypatch.setitem(cf._CHAIN, "listeners", [])
    hits = []
    cf._CHAIN["listeners"].append(lambda: hits.append(1))
    assert cf.note_prefill_chain(True, False) is False and cf.prefill_chain_open()      # a prefill waits: the chain opens
    assert cf.note_prefill_chain(True, True) is True and hits == [1] and not cf.prefill_chain_open()   # a decode round ended it


def test_181_a_plain_room_is_not_counted_on_top_of_the_free_bytes_of_a_pf2b_ask(monkeypatch):
    """Z1C84 (b7b6b0c441): "need=10131 ... vorher={room:7680,pool:460,...} frei=3457 entscheidung=grant room 7680->7680 (+0) frei
    2433 pool 460 ... grund=fits" with "alias_held=0 MiB" -- the room's bytes WERE the 3457 MiB free; the wide pass ran out of memory, the
    server was gone. The net sizing takes only the alias-HELD part of the room off the lack of a PF2b ask."""
    import types

    monkeypatch.delenv("FLLIPER_FORMHP_PF2B_PHYS_ROOM", raising=False)
    held = [None]
    arena = types.SimpleNamespace(alias_held_bytes=lambda: int(held[0]) << 20)

    def decide(inside=True, need=7315.0):
        vh.reset_for_tests()
        h, _ = _haus(free=1024.0 + 2433.0, room=7680.0, pool=460.0, slot=768.0)
        vh.BOSS.surplus_exec = types.SimpleNamespace(arena=arena) if held[0] is not None else types.SimpleNamespace(arena=None)
        h.state = vh.STANDING                                  # a room that stands between the passes of a chain: F5-1's net sizing applies
        return h.pass_start(vh.Ask("chunk-room", need_mib=need, rows=16384, inside_room=inside))

    g = decide()                                               # unknown hold: the sizing of before (the whole room is taken off) -- a surplus
    assert g.room_target_mib == 4608.0 and g.room_delta_mib < 0, g
    held[0] = 0                                                # a plain room: the lack is the room's GROWTH
    g = decide()
    assert g.room_target_mib == 12288.0 and g.room_delta_mib == 12288.0 - 7680.0 and "7680 MiB of the room are plain" in g.reason, g
    held[0] = 3000                                             # partly held
    assert decide().room_target_mib == 9216.0                  # 7680 - 3000 + 4422 = 9102 -> whole slots
    held[0] = 7680                                             # all of it held: exactly the sizing of before
    assert decide().room_target_mib == 4608.0
    held[0] = 0
    assert decide(inside=False).room_target_mib == 4608.0, "today's asks (no PF2b booking) keep F5-1 as it is"
    # a need the free bytes and the pool more than cover: only what is truly over goes back (2433 + 460 - 2000 = 893 -> one slot), not the room less the need
    assert decide(need=2000.0).room_target_mib == 6912.0
    monkeypatch.setenv("FLLIPER_FORMHP_PF2B_PHYS_ROOM", "0")
    assert decide().room_target_mib == 4608.0
    vh.reset_for_tests()


def test_219_a_later_pass_of_one_pf2b_episode_does_not_ask_again_for_what_the_pass_before_it_ran_with(monkeypatch):
    """Z1D21 (49f8edf515), the SECOND stage pass of a 125k episode: "ev=pass_start ... need=6743(measured) rows=13696 ...
    vorher={room:6912,pool:4271,experts:8112,pass:6742} ... frei=1149 entscheidung=grant room 6912->9984 (+3072) frei 125 pool 4271 slots 4 ...
    zuege=1165", "KVELASTIC grow ... slots_per_layer=81->57 ... demoted=1143", "5090 at the episode's end: ... resident=26 (0 %)" -- pass 0 had
    just run with 6742 MiB in that 6912 MiB room. The ask says what the episode already holds (``covered_mib``); only what the need is MORE is asked."""
    import types

    monkeypatch.delenv("FLLIPER_FORMHP_PF2B_PHYS_ROOM", raising=False)
    arena = types.SimpleNamespace(alias_held_bytes=lambda: 0)          # a plain room, as on the device ("0 MiB alias-held")

    def decide(covered=0.0, need=6743.0, free=1149.0, state=None):
        vh.reset_for_tests()
        h, _ = _haus(free=free, room=6912.0, pool=4271.0, slot=768.0)
        vh.BOSS.surplus_exec = types.SimpleNamespace(arena=arena)
        h.state = vh.IN_USE if state is None else state
        return h.pass_start(vh.Ask("chunk-room", need_mib=need, rows=13696, inside_room=True, covered_mib=covered))

    g = decide()                                                        # the device's decision, pinned: the whole need a second time
    assert g.room_target_mib == 9984.0 and g.room_delta_mib == 3072.0, g
    g = decide(covered=6742.0)                                          # (219) the pass before RAN with 6742 MiB in this room
    assert g.room_target_mib == 6912.0 and g.room_delta_mib == 0.0 and "RAN with 6742 MiB" in g.reason and g.lend_slots == 0, g
    assert decide(covered=6742.0, state=vh.STANDING).room_target_mib == 6912.0
    # a need that is MORE than what ran: only the difference is asked, of the free bytes first (6743 - 5000 - 125 above the plan line = 1618 -> whole slots)
    g = decide(covered=5000.0)
    assert g.room_target_mib == 6912.0 + 3 * 768.0, g
    g = decide(covered=6742.0, need=7900.0)                             # 1158 more, 125 of it free -> 1033 -> two slots
    assert g.room_target_mib == 6912.0 + 2 * 768.0, g
    # never a give-back by this rule, and no change where the card had the bytes anyway
    assert decide(covered=9999.0).room_delta_mib == 0.0
    big = decide(free=1024.0 + 6000.0)
    assert decide(covered=6742.0, free=1024.0 + 6000.0).room_target_mib == big.room_target_mib
    # an ask outside an episode's later pass carries nothing: as before
    vh.reset_for_tests()
    h, _ = _haus(free=1149.0, room=6912.0, pool=4271.0, slot=768.0)
    vh.BOSS.surplus_exec = types.SimpleNamespace(arena=arena)
    h.state = vh.IN_USE
    assert h.pass_start(vh.Ask("chunk-room", need_mib=6743.0, rows=13696, inside_room=True)).room_target_mib == 9984.0


def test_222a_todays_pass_grows_the_room_to_the_prepared_episodes_need_at_most(monkeypatch):
    """Z1D25 (3581f3568d), a 206k request, the PF2b attempt in ``lendopen``: "ev=pass_start consumer=chunk-room need=9923(measured) rows=15936 ...
    vorher={room:7680,...} ... grant room 7680->12590 (+4910) ... zuege=1748 warte=victims-moved" at every pass of today's path -- 1748 experts to the
    partner cards whose rows the attempt's LEND was binding; the READY came 24 s late ("PREP lendopen 28128 ms"). The ask names the room the episode
    will need (``room_cap_mib``, its last sized need); today's pass gets no more room than that and runs narrower."""
    import types

    monkeypatch.delenv("FLLIPER_FORMHP_PF2B_PHYS_ROOM", raising=False)
    arena = types.SimpleNamespace(alias_held_bytes=lambda: 0)

    def decide(cap=0.0, room=7680.0, need=9923.0, free=1200.0):
        vh.reset_for_tests()
        h, _ = _haus(free=free, room=room, pool=0.0, slot=768.0)
        vh.BOSS.surplus_exec = types.SimpleNamespace(arena=arena)
        h.state = vh.STANDING
        return h.pass_start(vh.Ask("chunk-room", need_mib=need, rows=15936, room_cap_mib=cap))

    g0 = decide()                                                       # as before: the room grows for today's width
    assert g0.room_delta_mib > 0.0 and g0.room_target_mib > 7680.0, g0
    g = decide(cap=6806.0)                                              # the episode's need is BELOW the standing room: not one slot more
    assert g.room_target_mib == 7680.0 and g.room_delta_mib == 0.0 and g.lend_slots == 0 and "an episode is being prepared" in g.reason, g
    g = decide(cap=9216.0)                                              # ... above it: up to it, never past it
    assert 7680.0 <= g.room_target_mib <= 9216.0 and g.room_target_mib < g0.room_target_mib, (g, g0)
    g = decide(cap=6806.0, room=0.0)                                    # the request's first pass, no room yet: the episode's need, not today's 16k rows
    assert 0.0 < g.room_target_mib <= 6912.0, g
    # a card that has the bytes anyway asks no room: the cap changes nothing
    assert decide(cap=6806.0, free=1024.0 + 12000.0).room_target_mib == decide(free=1024.0 + 12000.0).room_target_mib
