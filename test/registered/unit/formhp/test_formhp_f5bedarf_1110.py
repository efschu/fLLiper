# SPDX-License-Identifier: Apache-2.0
"""formhp-f5bedarf-1110 (CPU only): F5-1 net sizing of a STANDING room at the pass start, F5-2 stand trim at the pass end, FEATURE-EFFECT ``f5-bedarf``.

7xc3c: the pass start added the need to a room that already stands (NVML free lacks its bytes): "room 3442, need=1385 (rows 1216), frei=1131 -> grant room
3442->5104 (+1662), opfer partner=2 zuege=645". T1-T6 of the design; the mutants run the SAME assertions against a source-patched copy of the module and must be red.
"""
from __future__ import annotations

import os
import random
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import formhp_vram_haus as vh  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

SLOT = 831.0
#: the old formula's grant for the case with 831 MiB slots: room 3442 + (need 1385 - free_plan 107) = 4720 -> 6 slots (the live line said +1662 with its own slot size)
OLD_T = 6 * SLOT


class _Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def _sink(mod):
    s = mod._LineSink()
    s.keep_lines = 200
    return s


def _acct(mod, *, free, room, need_state="standing", pool=0.0, last_target=None, experts=9000.0, ceiling=20000.0, places=2000, clock=None):
    """The 5090's account with a lent room of ``room`` MiB, measured ``free`` and, for ``standing``, a pass end that left it standing."""
    mod.reset_for_tests()
    c = clock or _Clock()
    a = mod.arm(0, 32607, plan_line_mib=1024.0, hard_floor_mib=656.0, clock=c, sink=_sink(mod))
    a.measure(free_mib=free, owners={mod.ROOM: room, mod.EXPERTS: experts}, slot_mib=SLOT, room_ceiling_mib=ceiling, partner_free_places=places, pool_free_mib=pool)
    if need_state == "standing":
        assert a.pass_end(True, event=1, room_mib=room).stand and a.state == mod.STANDING
    elif need_state == "in_use":
        a.note_pass()
        a.state = mod.IN_USE
    if last_target is not None:
        a._last_target = last_target
    return a


def _t1(mod):
    """T1: the case."""
    a = _acct(mod, free=1131.0, room=3442.0)
    g = a.pass_start(mod.Ask("chunk-room", 1385.0, rows=1216))
    assert g.room_delta_mib < 0 and g.lend_slots == 0 and g.to_partner == 0, g
    assert g.room_target_mib == pytest.approx(1662.0), g       # ceil((1385 - 107) / 831) * 831
    assert "surplus" in g.reason and "F5-1" in g.reason


def _t3_in_use(mod):
    """T3a: a room that a pass holds (IN_USE) is no standing room: the old formula (room + need - free - pool)."""
    a = _acct(mod, free=1131.0, room=3442.0, need_state="in_use")
    g = a.pass_start(mod.Ask("chunk-room", 1385.0, rows=1216))
    assert g.room_target_mib == pytest.approx(OLD_T) and g.lend_slots == 2, g


def _t3_gave(mod):
    """T3b: a room that is going back (``_gave``) with the state still STANDING: old formula."""
    a = _acct(mod, free=1131.0, room=3442.0)
    a._gave = True
    g = a.pass_start(mod.Ask("chunk-room", 1385.0, rows=1216))
    assert g.room_target_mib == pytest.approx(OLD_T), g


def _t4(mod, seed=1110, n=400):
    """T4: never below the measured need minus the REAL free over the plan line minus the pool; never < 0; stale free counts 0."""
    rnd = random.Random(seed)
    for _ in range(n):
        need = rnd.uniform(1.0, 6000.0)
        free = rnd.uniform(200.0, 9000.0)
        pool = rnd.choice([0.0, 0.0, rnd.uniform(0.0, 900.0)])
        room = SLOT * rnd.randint(1, 8)
        stale = rnd.random() < 0.25
        a = _acct(mod, free=free, room=room, pool=pool)
        if stale:
            a.clock.t += mod.FREE_FRESH_S + 1.0
        g = a.pass_start(mod.Ask("chunk-room", need, rows=100))
        fp = 0.0 if stale else (free - 1024.0)
        assert g.room_target_mib >= max(0.0, need - max(0.0, fp) - pool) - 1e-6, (need, free, pool, room, stale, g)
        assert g.room_target_mib >= 0.0
        if stale:
            assert g.room_target_mib >= max(0.0, need - pool) - 1e-6   # stale: free_plan = 0, more is lent (OOM-safe direction)


def _t5(mod):
    """T5: the pass end that stands trims to the last net target; the repeat is said once."""
    a = _acct(mod, free=1131.0, room=5104.0, need_state="in_use", last_target=1662.0)
    r = a.pass_end(True, event=2, room_mib=5104.0)
    assert r.stand and r.give_mib == pytest.approx(5104.0 - 1662.0), r
    assert a.snapshot.room_mib() == pytest.approx(1662.0) and a.state == mod.STANDING
    n = len(a.sink.lines)
    r2 = a.pass_end(True, event=2, room_mib=5104.0)            # not landed yet: the same pair
    assert r2.stand and r2.give_mib == pytest.approx(r.give_mib)
    assert len(a.sink.lines) == n, "the repeat said its line again"
    assert a.counters.get("stand_trim") == 1 and a.counters.get("stand_trim_repeat") == 1
    assert a.counters.get("stand_trim_mib") == 3442
    # experts get the mirror's surplus back (no double credit)
    assert a.snapshot.owners[mod.EXPERTS] == pytest.approx(9000.0 + 3442.0)


# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_t1_standing_room_covers_the_need_the_surplus_goes_back():
    _t1(vh)


def test_t2_no_room_is_byte_identical_to_the_old_formula(monkeypatch):
    """T2: room 0 (and the switch off): every grant field equals the old formula's; the old formula is the switch-off arm."""
    rnd = random.Random(7)
    for _ in range(200):
        need, free = rnd.uniform(0.0, 6000.0), rnd.uniform(200.0, 9000.0)
        pool = rnd.choice([0.0, rnd.uniform(0.0, 900.0)])
        monkeypatch.setenv("FLLIPER_FORMHP_HAUS_ROOM_NET", "1")
        a = _acct(vh, free=free, room=0.0, need_state="idle", pool=pool)
        g_on = a.pass_start(vh.Ask("chunk-room", need, rows=100))
        monkeypatch.setenv("FLLIPER_FORMHP_HAUS_ROOM_NET", "0")
        b = _acct(vh, free=free, room=0.0, need_state="idle", pool=pool)
        g_off = b.pass_start(vh.Ask("chunk-room", need, rows=100))
        assert g_on == g_off
    # a STANDING room with the switch off is the old formula too (the case lends again)
    a = _acct(vh, free=1131.0, room=3442.0)
    g = a.pass_start(vh.Ask("chunk-room", 1385.0, rows=1216))
    assert g.room_target_mib == pytest.approx(OLD_T) and g.lend_slots == 2


def test_t3_a_room_in_use_or_going_back_keeps_the_old_formula():
    _t3_in_use(vh)
    _t3_gave(vh)


def test_t4_the_target_never_drops_below_the_measured_need_over_real_free():
    _t4(vh)


def test_t4b_a_standing_room_below_the_net_need_lends_only_the_rest():
    a = _acct(vh, free=1100.0, room=SLOT)     # free_plan 76, net need 3000 - 76 = 2924 -> 4 slots (3324); room 831 -> +2493
    g = a.pass_start(vh.Ask("chunk-room", 3000.0, rows=2000))
    assert g.room_target_mib == pytest.approx(4 * SLOT) and g.room_delta_mib == pytest.approx(3 * SLOT) and g.lend_slots == 3, g


def test_t5_stand_trim_at_the_pass_end_with_one_repeat_cell():
    _t5(vh)


def test_t5b_no_trim_within_one_slot_none_without_a_grant_none_when_off(monkeypatch):
    a = _acct(vh, free=1131.0, room=1662.0 + SLOT - 1.0, need_state="in_use", last_target=1662.0)
    assert a.pass_end(True, event=2, room_mib=1662.0 + SLOT - 1.0).give_mib == 0.0      # less than one slot above: stays
    a = _acct(vh, free=1131.0, room=5104.0, need_state="in_use", last_target=None)
    assert a.pass_end(True, event=2, room_mib=5104.0).give_mib == 0.0                  # no grant yet: nothing to trim to
    monkeypatch.setenv("FLLIPER_FORMHP_HAUS_STAND_TRIM", "0")
    a = _acct(vh, free=1131.0, room=5104.0, need_state="in_use", last_target=1662.0)
    r = a.pass_end(True, event=2, room_mib=5104.0)
    assert r.stand and r.give_mib == 0.0 and a.counters.get("stand_trim") is None


def test_t5c_a_new_pass_start_makes_the_next_trim_a_new_one():
    a = _acct(vh, free=1131.0, room=5104.0, need_state="in_use", last_target=1662.0)
    assert a.pass_end(True, event=2, room_mib=5104.0).give_mib > 0
    a.pass_start(vh.Ask("chunk-room", 1385.0, rows=1216))
    a.pass_end(True, event=3, room_mib=5104.0)
    assert a.counters.get("stand_trim") == 2


def test_t5d_the_whole_return_at_a_decode_batch_and_the_unstanding_return_stay():
    """The whole return at a decode batch (decode_return_on) and a pass end that does not stand (``give = room``) are not touched by the trim."""
    a = _acct(vh, free=1131.0, room=5104.0, need_state="in_use", last_target=1662.0)
    r = a.decode_break(room_mib=5104.0)
    assert not r.stand and r.give_mib == pytest.approx(5104.0)
    b = _acct(vh, free=1131.0, room=5104.0, need_state="in_use", last_target=1662.0)
    r = b.pass_end(False, event=2, room_mib=5104.0)
    assert not r.stand and r.give_mib == pytest.approx(5104.0)


def test_t5e_an_open_chain_keeps_standing_after_the_trim():
    a = _acct(vh, free=1131.0, room=5104.0, need_state="in_use", last_target=1662.0)
    for d in ("out", "back"):   # the measured return + re-lend (without it the episode's bound is one event)
        a._reloc_ms[d] = [1346.0 if d == "back" else 9627.0]
    r = a.pass_end(True, event=2, room_mib=5104.0, episode_open=True)
    assert r.stand and r.give_mib > 0 and a.state == vh.STANDING
    # the episode's ticks stay O(1): no second line, no second trim
    n = len(a.sink.lines)
    r = a.pass_end(True, event=2, room_mib=5104.0, episode_open=True)
    assert r.stand and len(a.sink.lines) == n


def test_t6_the_effect_line_and_the_switches_default_on(monkeypatch):
    for k in ("FLLIPER_FORMHP_HAUS_ROOM_NET", "FLLIPER_FORMHP_HAUS_STAND_TRIM"):
        monkeypatch.delenv(k, raising=False)
    assert vh.room_net_on() and vh.stand_trim_on()
    from flliper.srt.environ import envs

    assert envs.FLLIPER_FORMHP_HAUS_ROOM_NET.get() is True and envs.FLLIPER_FORMHP_HAUS_STAND_TRIM.get() is True
    a = _acct(vh, free=1131.0, room=3442.0)
    a.pass_start(vh.Ask("chunk-room", 1385.0, rows=1216))
    a.pass_end(True, event=2, room_mib=3442.0)
    e = vh.BOSS.f5_effect()
    assert e["net"] == 1 and e["surplus_back_n"] == 1 and e["surplus_back_mib"] == 3442 - 1662
    assert e["saved_mib"] == int(OLD_T - 3442.0) and e["saved_slots"] == 2 and e["covered_total"] == 1 and e["covered_lent"] == 0
    assert e["target_over_need_p50"] == pytest.approx(1662.0 / 1385.0) and e["room_net_on"] == 1.0 and e["stand_trim_on"] == 1.0
    from flliper.srt import feature_effect_lines as fel

    seen = []
    import flliper.srt.feature_effect_lines as _m

    monkeypatch.setattr(_m.fe, "register", lambda name, *a, **kw: seen.append(name))
    monkeypatch.setattr(_m.fe, "observe", lambda *a, **kw: None)
    monkeypatch.setattr(_m.fe, "_FEATURES", {})
    fel.f5_bedarf(e)
    assert seen == ["f5-bedarf"]
    # the Hauptverteiler's background fold feeds it
    calls = []
    monkeypatch.setattr(fel, "f5_bedarf", lambda eff: calls.append(dict(eff)))
    monkeypatch.setattr(fel, "vram_boss", lambda eff: None)
    monkeypatch.setattr(fel, "pf2b_rest", lambda eff: None)
    monkeypatch.setattr(fel, "surplus_experts", lambda eff: None)
    vh.BOSS._fe_last = None
    vh.BOSS.effect_tick(now=1e9)
    assert calls and "target_over_need_p50" in calls[0]


def test_the_covered_but_lent_case_is_counted_with_the_old_formula(monkeypatch):
    """The 7xc3c figure ("the room covers the need, yet more was lent" 218 of 242) is what the switch-off arm still shows."""
    monkeypatch.setenv("FLLIPER_FORMHP_HAUS_ROOM_NET", "0")
    a = _acct(vh, free=1131.0, room=3442.0)
    a.pass_start(vh.Ask("chunk-room", 1385.0, rows=1216))
    e = vh.BOSS.f5_effect()
    assert e["covered_total"] == 1 and e["covered_lent"] == 1 and e["covered_lent_mib"] == int(OLD_T - 3442.0) and e["saved_mib"] == 0


# ---------------------------------------------------------------------------------------------------------------------------------------------
# mutants: the same assertions against a source-patched copy of the module -- every one must be red
# ---------------------------------------------------------------------------------------------------------------------------------------------
def _mutant(name: str, old: str, new: str) -> types.ModuleType:
    with open(vh.__file__, encoding="utf-8") as f:
        src = f.read()
    assert src.count(old) == 1, (name, src.count(old))
    mod = types.ModuleType(f"formhp_vram_haus_mut_{name}")
    mod.__file__ = vh.__file__
    sys.modules[mod.__name__] = mod
    try:
        exec(compile(src.replace(old, new), vh.__file__, "exec"), mod.__dict__)
    except BaseException:
        sys.modules.pop(mod.__name__, None)
        raise
    return mod


def _red(mod, *tests):
    for t in tests:
        try:
            t(mod)
        except AssertionError:
            continue
        pytest.fail(f"mutant survived: {t.__name__}")


def test_mutant_t1_the_room_is_left_in_the_lack():
    """T1 mutant: without the ``- room`` the lack is the old one: +1662 again."""
    m = _mutant("t1", "lack = (lack_old - room) if net else lack_old", "lack = lack_old")
    try:
        _red(m, _t1)
    finally:
        sys.modules.pop(m.__name__, None)


def test_mutant_t3_standing_condition_gone():
    # the line as it stands since pf5l3g (14.11.: "... or inside", the PF2b extra inside the room in use)
    m = _mutant("t3", "net = room_net_on() and room > 0.0 and ((a.state == STANDING and not a._gave) or inside)",
                "net = room_net_on() and room > 0.0")
    try:
        _red(m, _t3_in_use)
    finally:
        sys.modules.pop(m.__name__, None)


def test_mutant_t3_gave_condition_gone():
    m = _mutant("t3g", "((a.state == STANDING and not a._gave) or inside)", "((a.state == STANDING) or inside)")
    try:
        _red(m, _t3_gave)
    finally:
        sys.modules.pop(m.__name__, None)


def test_mutant_t4_plan_line_not_deducted():
    """T4 mutant: ``free_mib`` instead of ``free_above_plan``: the 1-GB plan line is planned into."""
    m = _mutant("t4", "free_plan = s.free_above_plan() if fresh else 0.0", "free_plan = s.free_mib if fresh else 0.0")
    try:
        _red(m, _t4)
    finally:
        sys.modules.pop(m.__name__, None)


def test_mutant_t4_stale_free_counted():
    m = _mutant("t4s", "free_plan = s.free_above_plan() if fresh else 0.0", "free_plan = s.free_above_plan()")
    try:
        _red(m, _t4)
    finally:
        sys.modules.pop(m.__name__, None)


def test_mutant_t5_the_whole_room_stands():
    """T5 mutant: ``give = 0`` while standing (no trim)."""
    m = _mutant("t5", "if stand and stand_trim_on():", "if False and stand and stand_trim_on():")
    try:
        _red(m, _t5)
    finally:
        sys.modules.pop(m.__name__, None)


def test_mutant_t5_no_repeat_cell():
    m = _mutant("t5r", "if a._stand_trim_said == key:", "if False:")
    try:
        _red(m, _t5)
    finally:
        sys.modules.pop(m.__name__, None)
