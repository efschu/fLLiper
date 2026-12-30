# SPDX-License-Identifier: Apache-2.0
"""formhp-vramboss-s4-1109 S4: where the prefill room comes from -- the Hauptverteiler decides by what the CARDS carry.

  S4a  a pass must fit on EVERY card: the 5090 never lends for a width a peer (3080) cuts anyway -- room() prices the lend at
       min(target, the width the narrowest peer carries); switch FLLIPER_FORMHP_VRAMBOSS_WIDTH=0 = the target as before;
  S4b  the 5090's episode rule lives in the Hauptverteiler (``tick``), the hook only gathers the facts;
  S4c  the cost verdict on a peer room (measured price only, unmeasured = no peer room);
  S4d  the peer room in the normal prefill path (allocator spill, board column ST_PV_POOL).
"""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import ast
import inspect
import os
import pathlib
import sys
import types

import numpy as np
import pytest

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.srt import formhp_lendack as la  # noqa: E402
from flliper.srt import formhp_pdconc as pdc  # noqa: E402
from flliper.srt import formhp_peer_vram as pv  # noqa: E402
from flliper.srt import formhp_pfpool as pp  # noqa: E402
from flliper.srt import formhp_scheduler_hooks as hooks  # noqa: E402
from flliper.srt import formhp_vram_haus as vh  # noqa: E402
from flliper.srt.layers.moe import formhp_peer_cold as PC  # noqa: E402


@pytest.fixture
def plan_first(monkeypatch):
    """formhp-a3width-1110 (b): these tests state the plan-FIRST arithmetic of formhp-peervram-1102 (a peer is planned to the plan line, the hard line only when the plan
    line gives < 1 page). Since (b) the plan line is soft at run time by default (FLLIPER_FORMHP_PEER_SOFT_PLAN, test_formhp_a3width_1110.py states that rule); the switch off
    is the bisect form these tests keep pinning."""
    monkeypatch.setenv("FLLIPER_FORMHP_PEER_SOFT_PLAN", "0")

#: conftest: this module tests the household
VRAMHAUS_ON = True
MIB = 1 << 20


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMHAUS", "1")
    vh.reset_for_tests()
    vh._LOG.keep_lines = 400
    vh._LOG.lines.clear()
    hooks._HAUS_EV.update(n=0, force=False)
    cf._CHAIN.update(open=False, t0=None, listeners=[], r0=None, ends_run=0)
    la.reset_for_tests()
    cf.LONGREST_EP.clear()
    cf.LONGREST_EP["on"] = False
    pv.detach_host()
    yield
    vh.reset_for_tests()
    vh._LOG.lines.clear()
    cf.LONGREST_EP.clear()
    cf.LONGREST_EP["on"] = False
    pv.detach_host()


def _lines(ev):
    return [ln for ln in vh._LOG.lines if f"ev={ev}" in ln and ln.startswith(vh.BOSS_MARK)]


# ---------------------------------------------------------------------------------------------------------------------------------------------
# ChunkFit.room in household mode (the pattern of test_formhp_vramhaus_1108)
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
    torch_stub = types.SimpleNamespace(cuda=types.SimpleNamespace(synchronize=lambda: None, empty_cache=lambda: None, is_available=lambda: False))
    monkeypatch.setitem(sys.modules, "torch", torch_stub)
    ex = _Ex(transient_mib)
    monkeypatch.setattr(ke, "installed", lambda: ex)
    monkeypatch.setattr(cf, "_effective_raw", lambda rows, *a, **k: _need(rows))
    monkeypatch.setattr(cf, "_kv_staging", lambda rows: 0)
    monkeypatch.setattr(cf, "effective_need_bytes", lambda rows, *a, **k: _need(rows))
    monkeypatch.setattr(cf, "room_min_saved_chunks", lambda: 2)
    monkeypatch.setattr(pp, "haus_usable_free_bytes", lambda: (int(pool_free_mib) * MIB, ""))
    monkeypatch.setattr(pp, "credit_evidence", lambda rows: (None, 0))
    monkeypatch.setattr(cf, "_pool_credit", lambda rows: int(pool_free_mib) * MIB)
    monkeypatch.setattr(pdc, "room_cap_bytes", lambda ex, decode_live, remaining, held: None)
    f = cf.ChunkFit(16384, 64)
    f._avail = int(avail_mib) * MIB
    monkeypatch.setattr(f, "_room_ratchet_target", lambda t, r: t)
    return f, ex


def _peer_widths(monkeypatch, w_by_card):
    """The peer board's widths as ``formhp_peer_vram.widths`` returns them (the scan itself is pinned by test 4)."""
    def widths(rows, page, plan_mib=None, hard_mib=None):
        return {int(c): {"w": float(min(int(rows), int(w))), "a": 300.0, "b": 0.5, "stage": 0.0, "knee": 0.0, "have": 1500.0, "budget": 400.0,
                         "plan": 1024.0, "free": 1200.0, "ret": 300.0, "hard": 0.0, "measured": 1.0} for c, w in w_by_card.items()}
    monkeypatch.setattr(pv, "widths", widths)


def _count_need_rows(monkeypatch, f):
    asked = []
    orig = f._haus_need_bytes

    def spy(rows):
        asked.append(int(rows))
        return orig(rows)
    monkeypatch.setattr(f, "_haus_need_bytes", spy)
    return asked


# ---------------------------------------------------------------------------------------------------------------------------------------------
# S4a
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_s4a_host_room_priced_at_the_peer_width(monkeypatch):
    f, ex = _room_fit(monkeypatch)
    _peer_widths(monkeypatch, {1: 2048, 2: 8192})
    asked = _count_need_rows(monkeypatch, f)
    f.room(64, 40000, decode_live=False, long_queued=True, long_rest=40000)
    assert asked and max(asked) <= 2048 + 64, asked           # RED today: the 5090 priced the 16384-row target
    lack = _need(2048) - (f._avail - cf.plan_line_mib() * MIB)
    assert lack <= ex.transient < lack + 127 * MIB, (ex.transient // MIB, lack // MIB)
    ln = _lines("plan_width")
    assert len(ln) == 1 and "S4a" in ln[0] and "target=16384" in ln[0] and "breite 2048" in ln[0] and "karten_vorher=" in ln[0], ln
    assert "peer 1 binds at 2048" in ln[0]
    e = vh.BOSS.effect()
    assert e["width_host_capped"] == 1.0
    assert e["width_lend_saved_mib"] == pytest.approx((_need(16384) - _need(2048)) / MIB, abs=1.0)


def test_s4a_same_decision_prints_one_line_and_counts_the_rest(monkeypatch):
    f, ex = _room_fit(monkeypatch)
    _peer_widths(monkeypatch, {1: 2048})
    f.room(64, 40000, decode_live=False, long_queued=True, long_rest=40000)
    f.room(64, 38000, decode_live=False, long_queued=True, long_rest=38000)
    assert len(_lines("plan_width")) == 1
    assert vh.BOSS.counters.get("plan_width_same", 0) == 1 and vh.BOSS.effect()["width_host_capped"] == 2.0


def test_s4a_no_peer_binding_keeps_the_household_rule(monkeypatch):
    f, ex = _room_fit(monkeypatch)
    _peer_widths(monkeypatch, {1: 16384, 2: 16384})
    asked = _count_need_rows(monkeypatch, f)
    f.room(64, 40000, decode_live=False, long_queued=True, long_rest=40000)
    assert asked and max(asked) == 16384
    assert not _lines("plan_width")
    lack = _need(16384) - (f._avail - cf.plan_line_mib() * MIB)
    assert lack <= ex.transient < lack + 127 * MIB
    assert vh.BOSS.effect()["width_host_capped"] == 0.0


def test_s4a_no_peer_board_keeps_the_household_rule(monkeypatch):
    f, ex = _room_fit(monkeypatch)                     # no board attached: widths() = {}
    asked = _count_need_rows(monkeypatch, f)
    f.room(64, 40000, decode_live=False, long_queued=True, long_rest=40000)
    assert asked and max(asked) == 16384 and not _lines("plan_width")


def test_s4a_switch_off(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMBOSS_WIDTH", "0")
    f, ex = _room_fit(monkeypatch)
    _peer_widths(monkeypatch, {1: 2048})
    asked = _count_need_rows(monkeypatch, f)
    f.room(64, 40000, decode_live=False, long_queued=True, long_rest=40000)
    assert asked and max(asked) == 16384 and not _lines("plan_width")
    assert vh.BOSS.effect()["width_host_capped"] == 0.0


def test_s4a_boss_switch_off_is_no_global_decision(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMBOSS", "0")
    f, ex = _room_fit(monkeypatch)
    _peer_widths(monkeypatch, {1: 2048})
    asked = _count_need_rows(monkeypatch, f)
    f.room(64, 40000, decode_live=False, long_queued=True, long_rest=40000)
    assert asked and max(asked) == 16384


def test_s4a_peer_fit_switch_off_means_no_peer_width(monkeypatch):
    """The peer width switch (FLLIPER_FORMHP_PEER_VRAM_FIT=0) takes the peers out of the fit; the 5090 then prices the target as before."""
    monkeypatch.setenv("FLLIPER_FORMHP_PEER_VRAM_FIT", "0")
    f, ex = _room_fit(monkeypatch)
    _peer_widths(monkeypatch, {1: 2048})
    asked = _count_need_rows(monkeypatch, f)
    f.room(64, 40000, decode_live=False, long_queued=True, long_rest=40000)
    assert asked and max(asked) == 16384


def test_s4a_plan_width_is_pure_arithmetic_over_its_arguments():
    pw = vh.BOSS.plan_width(16384, 60000, 1024, 64, {1: {"w": 4096.0}, 2: {"w": 2048.0}})
    assert pw.w == 2048 and pw.binding == 2 and pw.room_mib == {} and "S4a" in pw.why
    pw2 = vh.BOSS.plan_width(1024, 60000, 512, 64, {1: {"w": 4096.0}})
    assert pw2.w == 1024 and pw2.binding is None
    pw3 = vh.BOSS.plan_width(1024, 60000, 512, 64, {})
    assert pw3.w == 1024 and pw3.binding is None
    with pytest.raises(Exception):
        pw.w = 1                                       # frozen


def test_s4a_busy_lock_answers_without_booking(monkeypatch):
    assert vh.BOSS.lock.acquire()
    try:
        pw = vh.BOSS.plan_width(16384, 60000, 1024, 64, {1: {"w": 2048.0}})
        assert pw.w == 2048                            # the answer is arithmetic; only the books are skipped
    finally:
        vh.BOSS.lock.release()
    assert vh.BOSS.effect()["width_host_capped"] == 0.0


def _board(monkeypatch):
    monkeypatch.setattr(pv, "model_price", lambda: (0.0, 0.0))
    monkeypatch.setenv("FLLIPER_FORMHP_CHUNK_PLAN_LINE_MIB", "1024")
    b = types.SimpleNamespace(stats=np.zeros((3, PC.N_ST), dtype=np.float64))
    pv.attach_host(b)
    return b


@pytest.mark.usefixtures("plan_first")
def test_widths_refactor_same_as_cap_rows(monkeypatch):
    b = _board(monkeypatch)
    # card 1: measured price, 2800 MiB above nothing -> carries a width; card 2: more room
    b.stats[1, PC.ST_PV_FREE], b.stats[1, PC.ST_PV_RET], b.stats[1, PC.ST_PV_A], b.stats[1, PC.ST_PV_B] = 400.0, 2400.0, 340.0, 0.5
    b.stats[2, PC.ST_PV_FREE], b.stats[2, PC.ST_PV_RET], b.stats[2, PC.ST_PV_A], b.stats[2, PC.ST_PV_B] = 900.0, 4000.0, 340.0, 0.5
    w = pv.widths(8192, 64)
    assert set(w) == {1, 2}
    assert w[1]["w"] == int((400 + 2400 - 1024 - w[1]["a"]) / 0.5) // 64 * 64 and w[1]["measured"] == 1.0 and w[1]["hard"] == 0.0
    rows, _note, binding = pv.cap_rows(8192, 64)
    assert rows == min(int(8192), min(int(x["w"]) for x in w.values())) and binding == "peer1"
    # a card with no free published is not in it (as in cap_rows)
    b.stats[2, PC.ST_PV_FREE] = 0.0
    assert set(pv.widths(8192, 64)) == {1}
    # no board: nothing
    pv.detach_host()
    assert pv.widths(8192, 64) == {} and pv.cap_rows(8192, 64) == (8192, "", None)


# ---------------------------------------------------------------------------------------------------------------------------------------------
# S4b: the 5090's episode rule is the Hauptverteiler's (``tick``)
# ---------------------------------------------------------------------------------------------------------------------------------------------
class _Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def _sink():
    s = vh._LineSink()
    s.keep_lines = 400
    return s


def _acct5090(arm=False):
    clk = _Clock()
    kw = dict(plan_line_mib=1024.0, hard_floor_mib=656.0, clock=clk, sink=_sink())
    h = vh.arm(0, 32607, **kw) if arm else vh.Haushalt(0, 32607, **kw)
    h.measure(free_mib=8427.0, owners={vh.ROOM: 10441.0, vh.EXPERTS: 11544.0}, slot_mib=1068.0, room_ceiling_mib=10441.0, partner_free_places=2000)
    h.note_relocation(job_id=1, room="back", to_v100=0, to_peer=0, to_cpu=0, moves=752, job_ms=1346.0, rounds=37)
    h.note_relocation(job_id=2, room="out", to_v100=298, to_peer=0, to_cpu=0, moves=298, job_ms=9627.0, rounds=230)
    h.pass_start(vh.Ask("chunk-room", 3010.0, rows=5568))
    return h


def _old_formula(h, f):
    """The hook's rule as it stood in handback_tick before S4b (formhp_scheduler_hooks :646-658 of 33899c231), evaluated on an account."""
    ep = bool(f.prefill_waits) and vh.episode_on() and not f.kv_blocked
    if f.kv_blocked and f.prefill_waits:
        h._count("episode_kv_break")
    if f.decode_batch:
        return h.decode_break(room_mib=f.room_mib, episode_open=ep)
    return h.pass_end(bool(f.next_admitted), event=f.event, why=f.why, room_mib=f.room_mib, episode_open=ep)


@pytest.mark.parametrize("pfw", [False, True])
@pytest.mark.parametrize("kvb", [False, True])
@pytest.mark.parametrize("dec", [False, True])
@pytest.mark.parametrize("nxt", [0, 2])
def test_s4b_tick_replays_the_hook_rule(pfw, kvb, dec, nxt):
    f = vh.TickFacts(room_mib=10441.0, prefill_waits=pfw, chain_decoded=False, next_admitted=nxt, kv_blocked=kvb, decode_batch=dec, event=3,
                     why="test")
    new, ref = _acct5090(), _acct5090()
    got = new.tick(f)
    want = _old_formula(ref, f)
    assert (got.give_mib, got.stand) == (want.give_mib, want.stand), (got, want)
    assert new.counters.get("episode_kv_break", 0) == ref.counters.get("episode_kv_break", 0)
    assert new.snapshot.room_mib() == ref.snapshot.room_mib() and new.standing() == ref.standing()


def test_s4b_hooks_have_no_episode_predicate():
    src = inspect.getsource(hooks.handback_tick)
    tree = ast.parse(src)
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)]
    names = {getattr(n.func, "id", None) or getattr(n.func, "attr", None) for n in calls}
    assert "_haus_episode_on" not in names, "the hook still evaluates the episode predicate"
    assert "tick" in names
    assert "decode_break" not in names and "pass_end" not in names      # the hook no longer picks the branch either


def test_s4b_episode_end_returns_peer_room_in_the_same_decision():
    h = _acct5090(arm=True)
    vh.BOSS._peer_room[1] = {"kept": {}, "mib": 1800.0, "job": 7, "state": "lent"}
    called = []
    vh.BOSS.peer_room_executor = lambda c, why: called.append(c) or True
    vh._LOG.lines.clear()
    r = h.tick(vh.TickFacts(room_mib=10441.0, prefill_waits=False, chain_decoded=False, next_admitted=0, kv_blocked=False, decode_batch=False,
                            event=4, why="kein Prefill wartet"))
    assert not r.stand and r.give_mib > 0
    assert called == [1] and 1 not in vh.BOSS._peer_room
    ln = _lines("episode_end")
    assert len(ln) == 1 and "k0 " in ln[0] and "k1 1800 MiB" in ln[0] and "karten_vorher=" in ln[0] and "karten_nachher=" in ln[0], ln
    assert len(_lines("peer_room_return")) == 1
    assert vh.BOSS.effect()["episode_end_cross"] == 1.0 and vh.BOSS.effect()["episode_end"] == 0.0   # B9: the cross-card return has its own key


def test_s4b_a_standing_episode_keeps_the_peer_room():
    h = _acct5090(arm=True)
    vh.BOSS._peer_room[1] = {"kept": {}, "mib": 1800.0, "job": 7, "state": "lent"}
    called = []
    vh.BOSS.peer_room_executor = lambda c, why: called.append(c) or True
    r = h.tick(vh.TickFacts(room_mib=10441.0, prefill_waits=True, chain_decoded=False, next_admitted=1, kv_blocked=False, decode_batch=False,
                            event=4, why="1 Anfrage(n)"))
    assert r.stand and not called and 1 in vh.BOSS._peer_room and not _lines("episode_end")


def test_s4b_tick_switch_off_keeps_the_rule_without_the_cross_card_return(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMBOSS_TICK", "0")
    h = _acct5090(arm=True)
    vh.BOSS._peer_room[1] = {"kept": {}, "mib": 1800.0, "job": 7, "state": "lent"}
    called = []
    vh.BOSS.peer_room_executor = lambda c, why: called.append(c) or True
    r = h.tick(vh.TickFacts(room_mib=10441.0, prefill_waits=False, chain_decoded=False, next_admitted=0, kv_blocked=False, decode_batch=False,
                            event=4, why="kein Prefill wartet"))
    assert not r.stand and r.give_mib > 0 and not called and 1 in vh.BOSS._peer_room


def test_s4b_peer_room_return_nack_keeps_the_entry():
    h = _acct5090(arm=True)
    vh.BOSS._peer_room[1] = {"kept": {}, "mib": 900.0, "job": 7, "state": "lent"}
    vh.BOSS.peer_room_executor = lambda c, why: False
    assert vh.BOSS.peer_room_return(1, "test") == 0.0 and 1 in vh.BOSS._peer_room
    assert "NACK" in _lines("peer_room_return")[0]
    assert vh.BOSS.peer_room_return(2, "test") == 0.0                    # no room on card 2


def test_s4b_the_account_facade_is_one_forwarding_statement():
    src = inspect.getsource(vh.Haushalt.tick)
    fn = ast.parse("class X:\n" + src).body[0].body[0]
    body = [n for n in fn.body if not (isinstance(n, ast.Expr) and isinstance(getattr(n, "value", None), ast.Constant))]
    assert len(body) == 1 and "BOSS.tick" in ast.unparse(body[0])


def test_s4b_the_hook_alias_reads_the_boss_switch(monkeypatch):
    assert hooks._haus_episode_on() is True
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMHAUS_EPISODE", "0")
    assert hooks._haus_episode_on() is False and vh.episode_on() is False


# ---------------------------------------------------------------------------------------------------------------------------------------------
# S4c: the cost verdict on a room on a peer card (measured numbers only)
# ---------------------------------------------------------------------------------------------------------------------------------------------
def _boss_measured(passes=True, dests=True, move_mib=24.0):
    """The host account with a measured pass line (F 190 ms, p 0.05 ms/row) and a measured relocation line to the V100 (card 3: 100 ms + 8 ms/move)."""
    h = vh.arm(0, 32607, plan_line_mib=1024.0, hard_floor_mib=656.0, clock=_Clock(), sink=_sink())
    h.measure(free_mib=1100.0, owners={vh.ROOM: 0.0, vh.EXPERTS: 11544.0}, slot_mib=1068.0, room_ceiling_mib=10441.0, move_mib=move_mib)
    if passes:
        for rows in (512, 1024, 2048, 4096, 8192):
            h.note_prefill_pass(rows, 190.0 + 0.05 * rows)
    if dests:
        for m in (50, 100, 150):
            vh.BOSS.note_dests({"4": m}, 100.0 + 8.0 * m)          # tier 4 = card 3
    return h


def _peer_view(w=2048, a=300.0, b=0.29297, have=1924.0, plan=1024.0):
    return {"w": float(w), "a": a, "b": b, "stage": 0.0, "knee": 0.0, "have": have, "plan": plan}


def _room_info(lend_ok=True, ceiling=4000.0, places=500):
    return {1: {"lend_ok": lend_ok, "ceiling_mib": ceiling, "targets": [(3, places)]}}


def test_s4c_pass_line_needs_measured_spread():
    h = _boss_measured(passes=False)
    assert vh.BOSS.pass_line() is None
    for rows in (512, 1024):
        h.note_prefill_pass(rows, 190.0 + 0.05 * rows)
    assert vh.BOSS.pass_line() is None                      # two passes: not measured
    h.note_prefill_pass(2048, 190.0 + 0.05 * 2048)
    f, p = vh.BOSS.pass_line()
    assert f == pytest.approx(190.0, abs=0.5) and p == pytest.approx(0.05, abs=1e-3)


def test_s4c_peer_room_chosen_when_gain_beats_price():
    _boss_measured()
    pw = vh.BOSS.plan_width(8192, 60000, 1024, 64, {1: _peer_view()}, rooms=_room_info())
    assert pw.w == 8192 and pw.binding == 1 and pw.room_mib[1] == pytest.approx(1800.0, abs=2.0), pw
    moves = -(-1800 // 24)                                          # 75 victims
    out = 100.0 + 8.0 * moves
    assert pw.price_ms[1] == pytest.approx(out, rel=0.02)           # D3 (s4d N4): the victims all fit the V100 -- they STAY there, no way home to price; no cold term measured
    assert pw.gain_ms == pytest.approx((30 - 8) * 190.0, rel=0.01)
    assert "lohnt" in pw.why and "Gewinn" in pw.why and "Preis" in pw.why and "S4c" in pw.why
    ln = _lines("plan_width")
    assert len(ln) == 1 and "breite 8192" in ln[0] and "raum={1:" in ln[0]
    e = vh.BOSS.effect()
    assert e["plan_width_gain_ms"] > 0 and e["plan_width_price_ms"] > 0


def test_s4c_price_beats_gain_stays_at_peer_width():
    _boss_measured()
    pw = vh.BOSS.plan_width(8192, 3000, 1024, 64, {1: _peer_view()}, rooms=_room_info())
    assert pw.w == 2048 and not pw.room_mib and pw.binding == 1 and "lohnt nicht" in pw.why


def test_s4c_an_unmeasured_price_does_not_bind_the_host_to_a_peers_width():
    # formhp-a3width-1110 (b-1): the pass line unmeasured (a COLD start) no longer binds the host to the peer's width for the whole prefill (the cold-start trap: no wide pass ->
    # no pass line -> no wide pass); that case is stated in test_formhp_a3width_1110.py. qwen-sitzraum-1223: nor does an unmeasured destination price beside a MEASURED pass line -- only a lend
    # makes it (device 23.12.: the first 72k prompt in pieces of 1 024 rows, 29.9 s). It is named and counts 0.
    _boss_measured(passes=False)
    pw = vh.BOSS.plan_width(8192, 60000, 1024, 64, {1: _peer_view()}, rooms=_room_info())
    assert pw.w == 8192 and pw.room_mib and "Kaltstart" in pw.why
    vh.reset_for_tests()
    _boss_measured(dests=False)
    pw = vh.BOSS.plan_width(8192, 60000, 1024, 64, {1: _peer_view()}, rooms=_room_info())
    assert pw.w == 8192 and pw.room_mib and "Preis der Opfer von Karte 1 ungemessen (0)" in pw.why


def test_s4c_not_lendable_peer():
    _boss_measured()
    pw = vh.BOSS.plan_width(8192, 60000, 1024, 64, {1: _peer_view()}, rooms=_room_info(lend_ok=False))
    assert pw.w == 2048 and not pw.room_mib and "nicht leihbar" in pw.why
    pw = vh.BOSS.plan_width(8192, 60000, 1024, 64, {1: _peer_view()}, rooms=_room_info(ceiling=100.0))
    assert not pw.room_mib and "leihbar" in pw.why


def test_s4c_no_mechanism_means_no_peer_room():
    _boss_measured()
    pw = vh.BOSS.plan_width(8192, 60000, 1024, 64, {1: _peer_view()}, rooms=None)
    assert pw.w == 2048 and not pw.room_mib and "S4d fehlt" in pw.why


def test_s4c_peer_room_switch_off(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMBOSS_PEER_ROOM", "0")
    _boss_measured()
    pw = vh.BOSS.plan_width(8192, 60000, 1024, 64, {1: _peer_view()}, rooms=_room_info())
    assert pw.w == 2048 and not pw.room_mib and "Schalter" in pw.why


def test_s4c_the_cold_term_counts_the_measured_decode_penalty():
    _boss_measured()
    vh.BOSS._eff_lent[:] = [30.0, 30.0]                          # eff round beside a lent room 30 ms
    vh.BOSS._eff_free[:] = [20.0, 20.0]                          # without 20 ms
    vh.BOSS.note_episode_rounds(100, same_episode=False)
    vh.BOSS.note_episode_rounds(104, same_episode=True)          # D = 4 rounds per pass
    pw = vh.BOSS.plan_width(8192, 60000, 1024, 64, {1: _peer_view()}, rooms=_room_info())
    cold = 10.0 * 4 * 8                                          # 10 ms x D4 x 8 passes at 8192 rows
    moves = -(-1800 // 24)
    assert pw.price_ms[1] == pytest.approx((100.0 + 8.0 * moves) + cold, rel=0.02)   # D3: the V100 victims stay (no way-home term); the cold term goes on


def test_s4c_cpu_last_for_peer_victims():
    # tiers 3 = CPU, 4/5 = the V100s (cards 3/4), 1 = the peer itself
    assert vh.BOSS.target_order((3, 4, 5, 1), src_card=1) == (4, 5, 3)
    assert vh.BOSS.target_order((4, 5, 3), src_card=1) == (4, 5, 3)
    assert vh.BOSS.target_order((3, 4), src_card=2) == (4, 3)


def test_s4c_target_order_of_the_host_is_unchanged():
    assert vh.BOSS.target_order((4, 5)) == (4, 5)
    assert vh.BOSS.target_order((4,)) == (4,)


def test_s4c_room_passes_the_rooms_of_the_mechanism(monkeypatch):
    """ChunkFit hands the mechanism's peer-room info to the verdict (None while formhp_peer_rows has none)."""
    assert cf._peer_room_info() is None
    from flliper.srt import formhp_peer_rows as pr

    monkeypatch.setattr(pr, "peer_room_info", lambda: {1: {"lend_ok": True, "ceiling_mib": 1.0, "targets": []}}, raising=False)
    assert cf._peer_room_info() == {1: {"lend_ok": True, "ceiling_mib": 1.0, "targets": []}}


# ---------------------------------------------------------------------------------------------------------------------------------------------
# S4d: the mechanism of a peer room in the normal prefill path
# ---------------------------------------------------------------------------------------------------------------------------------------------
from flliper.srt import formhp_peer_rows as pr  # noqa: E402
from flliper.srt import formhp_v100_room as vr  # noqa: E402


def _tables(layers=2, experts=8):
    tier_of = np.zeros((layers, experts), np.int64)
    slot_of = np.full((layers, experts), -1, np.int64)
    return tier_of, slot_of


def test_peer_room_moves_empties_the_tail_hottest_first_then_targets_then_cpu():
    """S4d.1: the victims of a peer room are the experts of the peer tier at/above the rows its layer keeps; each goes to the first tier with a free home
    (the Hauptverteiler's order, the CPU last); a victim without a home stays out of the list. NO move inside the 3080 (compaction): the cascade has no
    3080 -> 3080 data path (``_build_items``) -- deviation from the design text, recorded in the umsetzung note."""
    tier_of, slot_of = _tables()
    for l, (kept, slots) in enumerate(((3, 6), (2, 5))):
        for e in range(slots):
            tier_of[l][e], slot_of[l][e] = 1, e                      # experts 0..slots-1 on the peer (tier 1) in slots 0..slots-1
    vic = vr.peer_room_victims(tier_of, slot_of, 1, {0: 3, 1: 2})
    assert vic == {0: [3, 4, 5], 1: [2, 3, 4]}
    heat = np.zeros((2, 8))
    heat[0][5], heat[0][3], heat[1][2] = 9.0, 5.0, 7.0               # layer 0: e5 hottest then e3, e4 cold; layer 1: e2 hot
    homes = {(0, 4): [10, 11], (1, 4): [20]}                           # V100 tier 4: two free homes in layer 0, one in layer 1
    cpu = {0: [0, 1, 2, 3], 1: [0, 1, 2, 3]}
    spares = lambda l, t: list(homes.get((l, t), [])) if t == 4 else list(cpu[l]) if t == 3 else []   # noqa: E731
    moves = vr.peer_room_moves(tier_of, slot_of, 1, {0: 3, 1: 2}, heat, (4, 3), spares, {4: 10, 3: 10})
    got = {(l, e): (dt, da) for l, e, st, sa, dt, da in moves}
    assert len(moves) == 6 and all(m[2] == 1 for m in moves) and all(m[4] != 1 for m in moves)
    assert got[(0, 5)] == (4, 10) and got[(0, 3)] == (4, 11) and got[(1, 2)] == (4, 20)        # hottest first onto the V100's free homes
    assert got[(0, 4)][0] == 3 and got[(1, 3)][0] == 3 and got[(1, 4)][0] == 3                  # the rest to the CPU, last
    # a mailbox cap of 2 on every tier: two moves land, the others have no home -> a short list (the room cannot be emptied)
    short = vr.peer_room_moves(tier_of, slot_of, 1, {0: 3, 1: 2}, heat, (4, 3), spares, {4: 1, 3: 1})
    # (s4d F4: a tier whose JOB share is used up while it still has free homes leaves the victim for the next job -- the CPU takes nothing a partner home could: 1 move lands here)
    assert len(short) == 1 < sum(len(v) for v in vic.values()) and all(m[4] == 4 for m in short)
    # a (layer, tier) under a NACK hold takes none
    held = vr.peer_room_moves(tier_of, slot_of, 1, {0: 3}, heat, (4, 3), spares, {4: 10, 3: 10}, held=lambda l, t: t == 4)
    assert all(m[4] == 3 for m in held)


def _stub_cuda(tmp_path):
    """A libcudart stand-in (cudaMalloc / cudaFree over malloc / free), loaded RTLD_GLOBAL so the allocator's dlsym finds it."""
    import ctypes
    import subprocess

    src = tmp_path / "stubcuda.c"
    src.write_text("#include <stdlib.h>\nint cudaMalloc(void** p, size_t n){ *p = malloc(n); return *p ? 0 : 2; }\nint cudaFree(void* p){ free(p); return 0; }\n"
                   "static int frees = 0;\n")
    so = tmp_path / "libstubcuda.so"
    subprocess.run(["gcc", "-shared", "-fPIC", "-o", str(so), str(src)], check=True)
    return ctypes.CDLL(str(so), mode=ctypes.RTLD_GLOBAL)


def test_spill_allocator_tails_first_then_cudamalloc(tmp_path):
    import ctypes
    import shutil

    if shutil.which("gcc") is None:
        pytest.skip("no gcc on this test host")
    stub = _stub_cuda(tmp_path)
    path, how = pr.build_allocator(str(tmp_path))
    assert path is not None, how
    lib = pr._load(path)
    # (a process that already holds a real libcudart resolves cudaMalloc to THAT one with dlsym: the test pins the entry points through the seam)
    lib.fhpr_set_cuda.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.fhpr_set_cuda(ctypes.cast(stub.cudaMalloc, ctypes.c_void_p), ctypes.cast(stub.cudaFree, ctypes.c_void_p))
    for fn in (lib.fhpr_malloc, lib.fhpr_malloc_spill):
        fn.restype = ctypes.c_void_p
        fn.argtypes = [ctypes.c_ssize_t, ctypes.c_int, ctypes.c_void_p]
    lib.fhpr_free.argtypes = [ctypes.c_void_p, ctypes.c_ssize_t, ctypes.c_int, ctypes.c_void_p]
    base = 1 << 30                                              # fake device addresses for the tails (arithmetic only)
    assert lib.fhpr_add(base, 4096)
    a = lib.fhpr_malloc_spill(3000, 0, None)                      # fits the tail
    assert a == base and lib.fhpr_spills() == 0 and lib.fhpr_live() == 3072
    b = lib.fhpr_malloc_spill(3000, 0, None)                      # the tail is full: cudaMalloc
    assert b is not None and b != base and lib.fhpr_spills() == 1 and lib.fhpr_spill_live() == 3072 and lib.fhpr_spill_blocks() == 1
    assert lib.fhpr_fails() == 0
    lib.fhpr_free(b, 3000, 0, None)                               # the overflow block goes back through cudaFree
    assert lib.fhpr_spill_live() == 0 and lib.fhpr_spill_blocks() == 0 and lib.fhpr_spill_peak() == 3072 and lib.fhpr_live() == 3072
    lib.fhpr_free(a, 3000, 0, None)
    assert lib.fhpr_live() == 0 and lib.fhpr_reset() == 1
    # PF2b's entry keeps NO overflow (S5b-P condition 1): NULL, counted as a failure
    assert lib.fhpr_add(base, 4096)
    assert lib.fhpr_malloc(3000, 0, None) == base and lib.fhpr_malloc(3000, 0, None) is None and lib.fhpr_fails() == 1 and lib.fhpr_spills() == 1


def test_stage_pool_spill_has_its_own_pool_and_pf2b_keeps_no_overflow(monkeypatch):
    pr.reset_for_tests()
    made = []

    class _L:
        def fhpr_live(self):
            return 0

    pr._ST.update(lent={0: 3}, lib=_L(), path="/x.so")
    f1 = lambda: made.append("pf2b") or "P1"      # noqa: E731
    f2 = lambda: made.append("spill") or "P2"     # noqa: E731
    assert pr.stage_pool(mempool_factory=f1, use_pool=lambda p: p) == "P1"
    assert pr.stage_pool(mempool_factory=f2, use_pool=lambda p: p, spill=True) == "P2"
    assert pr.stage_pool(mempool_factory=f1, use_pool=lambda p: p) == "P1" and made == ["pf2b", "spill"]     # each pool made once
    pr._ST.update(lent={})
    with pytest.raises(pr.StageRefused):
        pr.stage_pool(spill=True)
    pr.reset_for_tests()


def test_the_round_enters_the_room_pool_only_in_room_mode(monkeypatch):
    pr.reset_for_tests()
    entered = []

    class _CM:
        def __enter__(self):
            entered.append("in")

        def __exit__(self, *a):
            entered.append("out")

    monkeypatch.setattr(pr, "stage_pool", lambda **kw: _CM() if kw.get("spill") else None)
    pr._ST.update(lent={0: 3}, lib=object(), path="/x.so")
    assert PC._enter_room_pool() is None and entered == []         # PF2b's LEND (room_mode False): the normal allocator, as before
    pr._ST["room_mode"] = True
    cm = PC._enter_room_pool()
    assert cm is not None and entered == ["in"]
    PC._exit_room_pool(cm)
    assert entered == ["in", "out"]
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMBOSS_PEER_ROOM", "0")
    assert PC._enter_room_pool() is None
    pr.reset_for_tests()


def test_op_lend_room_sets_the_room_mode_and_return_clears_it():
    pr.reset_for_tests()

    class _Lib:
        def __init__(self):
            self.live = 0

        def fhpr_reset(self):
            return 1

        def fhpr_add(self, b, n):
            return 1

        def fhpr_live(self):
            return self.live

        def fhpr_peak(self):
            return 0

        def fhpr_fails(self):
            return 0

        def fhpr_total(self):
            return 4096

    class _TM:
        def host_tables(self):
            return np.full((1, 8), 0), np.full((1, 8), -1)

    class _Lay:
        fields = {"w": (0, 100, 10)}

    pr.register_geometry({0: (1 << 30, _Lay())}, 1, lib=_Lib(), path="/x.so")
    cells = pr.rows_cells(1, {0: 3})
    assert pr.apply(cells, pr.OP_LEND | 4, _TM(), 1).nack is None and not pr._ST["room_mode"]          # PF2b's LEND
    # review-vramboss-s4-1109 B1: PF2b's lent tails are NOT the normal round's pool -- the board must not publish them to the host's width fit
    assert pr._ST["lent"] and pr.pool_free_mib() == 0.0
    assert pr.apply(cells, pr.OP_RETURN | 8, _TM(), 1, drop_pool=lambda: None).nack is None
    assert pr.apply(cells, pr.OP_LEND_ROOM | 12, _TM(), 1).nack is None and pr._ST["room_mode"] and pr.pool_free_mib() > 0.0
    assert pr.apply(cells, pr.OP_RETURN | 16, _TM(), 1, drop_pool=lambda: None).nack is None and not pr._ST["room_mode"] and pr.pool_free_mib() == 0.0
    pr.reset_for_tests()


def test_board_column_pool_layout(monkeypatch):
    """S4d.4: ST_PV_POOL is the last column; N_ST 31 -> 32 changes the row stride on the board of host + two peers (3 x 32 x 8 = 768 B, _pad64-stable: the
    offsets BEHIND the stats do not shift for a board of up to seven cards -- only the row stride, which every rank reads through N_ST), so VERSION 3 -> 5,
    VERSION_NPEER 4 -> 6 and header[5] = N_ST fail a rank of another layout by name."""
    # (s4d N1: + ST_PV_PUB_T = 32, N_ST 33, VERSION 6 / VERSION_NPEER 7; the offsets behind the stats move with the row stride -- header[5] = N_ST fails a rank of another layout by name)
    assert PC.N_ST == 35 and PC.ST_PV_PUB_T == 32 and PC.ST_PV_UUID == 33 and PC.ST_PV_POOL == 31 and PC.ST_PV_STG_BOUND == 30 and PC.VERSION == 7 and PC.VERSION_NPEER == 9
    sh = PC.create_local({"layers": 2, "rows": 8, "gu_shape": (1,), "down_shape": (1,), "size": 4 << 20, "expert_bytes": 64})
    sh.publish({})
    assert sh.stats.shape == (3, PC.N_ST) and int(sh.header[5]) == PC.N_ST == 35 and sh.header_mismatch() == ""
    sh.header[5] = 33                                              # a rank built with the old stats width
    assert "stats width" in sh.header_mismatch()
    sh.header[5] = PC.N_ST
    sh.stats[1, PC.ST_PV_POOL] = 640.0
    sh.stats[1, PC.ST_PV_FREE], sh.stats[1, PC.ST_PV_RET] = 100.0, 200.0
    pv.attach_host(sh)
    v = pv.view(1)
    assert v["pool"] == 640.0 and v["free"] == 100.0
    pv.detach_host()


@pytest.mark.usefixtures("plan_first")
def test_the_pool_counts_in_the_peer_width(monkeypatch):
    b = _board(monkeypatch)
    b.stats[1, PC.ST_PV_FREE], b.stats[1, PC.ST_PV_RET], b.stats[1, PC.ST_PV_A], b.stats[1, PC.ST_PV_B] = 400.0, 600.0, 340.0, 0.5
    w_no_pool = pv.widths(8192, 64)[1]
    b.stats[1, PC.ST_PV_POOL] = 1500.0
    w_pool = pv.widths(8192, 64)[1]
    assert w_pool["pool"] == 1500.0 and w_pool["have"] == w_no_pool["have"] + 1500.0
    assert w_pool["w"] == min(8192, int((400 + 600 + 1500 - 1024 - 340) / 0.5) // 64 * 64) and w_pool["w"] > w_no_pool["w"]
    assert pv.cap_rows(8192, 64)[0] == w_pool["w"]


def test_the_peer_publishes_its_pool_at_the_round_start(monkeypatch):
    class _Cuda:
        def mem_get_info(self, *a):
            return 3000 * MIB, 20480 * MIB

        def memory_reserved(self, *a):
            return 900 * MIB

        def memory_allocated(self, *a):
            return 345 * MIB

    b = types.SimpleNamespace(stats=np.zeros((3, PC.N_ST), dtype=np.float64))
    pv.attach_peer(b, 1, "cpu")
    pv.MEM["cuda"] = _Cuda()
    monkeypatch.setattr(pr, "pool_free_mib", lambda: 777.0)
    try:
        assert pv.round_start(now=100.0) is not None
        assert b.stats[1, PC.ST_PV_POOL] == 777.0
    finally:
        pv.detach_peer()
        pv.MEM["cuda"] = None


def test_peer_room_lend_return_events():
    """S4d.2/5: the book follows the events -- start (starter) -> ``out``; ACK -> ``lent``; the episode's end returns it (executor; a NACK keeps the entry for the
    next event); a refusing starter books nothing."""
    h = _acct5090(arm=True)
    started = []
    vh.BOSS.peer_room_starter = lambda c, kept, mib: started.append((c, kept, mib)) or None
    assert vh.BOSS.peer_room_lend(1, {0: 3, 1: 2}, 1800.0, "test") and vh.BOSS._peer_room[1]["state"] == "out" and started == [(1, {0: 3, 1: 2}, 1800.0)]
    assert vh.BOSS.peer_room_lend(1, {0: 3}, 1800.0)                  # a second ask while it stands: no second start
    assert len(started) == 1
    vh.BOSS._ep_open = True                                           # (s4d P2a: a room that lands after its episode ended goes straight back; here the episode is open)
    vh.BOSS.peer_room_landed(1, True)
    assert vh.BOSS._peer_room[1]["state"] == "lent" and vh.BOSS.effect()["peer_room_lends"] == 1.0 and vh.BOSS.effect()["peer_room_mib"] == 1800.0
    ln = _lines("peer_room_lend")
    assert len(ln) == 1 and "gesendet" in ln[0] and "karten_vorher=" in ln[0]
    # the return: the first ask is refused by the pool (live > 0) -> the entry stays, the next event asks again
    answers = [False, True]
    vh.BOSS.peer_room_executor = lambda c, why: answers.pop(0)
    assert vh.BOSS.peer_room_return(1, "e1") == 0.0 and 1 in vh.BOSS._peer_room
    assert "NACK" in _lines("peer_room_return")[-1]
    assert vh.BOSS.peer_room_return(1, "e2") == 1800.0 and 1 not in vh.BOSS._peer_room
    # a NACK of the LEND: the entry goes, counted
    vh.BOSS.peer_room_lend(2, {0: 3}, 500.0)
    vh.BOSS.peer_room_landed(2, False, "ROWS LEND refused")
    assert 2 not in vh.BOSS._peer_room and vh.BOSS.effect()["peer_room_nacks"] == 1.0
    # a starter that refuses books nothing
    vh.BOSS.peer_room_starter = lambda c, kept, mib: "kein freies Heim"
    assert not vh.BOSS.peer_room_lend(1, {0: 3}, 500.0) and 1 not in vh.BOSS._peer_room and vh.BOSS.effect()["peer_room_nacks"] == 2.0
    # no starter at all (the mechanism is not wired): nothing booked, the line says so
    vh.BOSS.peer_room_starter = None
    assert not vh.BOSS.peer_room_lend(1, {0: 3}, 500.0) and "Mechanismus S4d fehlt" in _lines("peer_room_lend")[-1]


def test_the_rows_lender_for_rows_sends_the_room_record():
    from flliper.srt import formhp_pf2b_xfer as xf

    sent = []

    class _Api:
        OP_LEND, OP_RETURN, OP_LEND_ROOM = 1, 2, 3
        HOST_NOT_LENDABLE = {}

        @staticmethod
        def enabled():
            return True

        @staticmethod
        def host_send(control, live_map, tier, rows, op, **kw):
            sent.append((tier, dict(rows), op))
            return None, 7

        @staticmethod
        def host_result(control, job, tier, op, **kw):
            return True

    lender = xf.RowsLender.for_rows(control=object(), live_map=object(), rows={1: (1, {0: 3, 1: 2}, {})}, rows_api=_Api)
    assert lender.lend() is None
    assert sent == [(1, {0: 3, 1: 2}, 3)]                              # OP_LEND_ROOM, not PF2b's OP_LEND
    assert lender.lend_result() is True


def test_widths_carries_the_pool_and_the_hauptverteiler_does_not_count_it_twice():
    pw = vh.BOSS.plan_width(8192, 60000, 1024, 64, {1: dict(_peer_view(), pool=500.0, have=2424.0)}, rooms=None)
    assert pw.w == 2048 and pw.binding == 1



# ---------------------------------------------------------------------------------------------------------------------------------------------
# review-vramboss-s4-1109 (B1-B4): fixes of the review, red before the fix commits
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_b2_s4a_never_shrinks_a_held_room_when_the_peer_narrows(monkeypatch):
    """B2: the peer's width moves with its free MiB from pass to pass. S4a caps a LEND at it; it must not SHRINK the room an episode holds (give back at a
    narrow peer, re-lend at the next wider one = the per-pass churn the episode rule removed)."""
    f, ex = _room_fit(monkeypatch)
    _peer_widths(monkeypatch, {1: 8192})
    f.room(64, 40000, decode_live=False, long_queued=True, long_rest=40000)
    held = int(ex.transient)
    assert held > 0
    f._avail = (1170 * MIB) + held                     # the card now holds the lent room (free includes the room's lent rows)
    _peer_widths(monkeypatch, {1: 2048})                # the peer narrows for the next pass
    vh.BOSS._ep_peer_w = 0                              # (s4d N1: the episode floor would keep the room FIRST, ``width_floor_lifts``; this pins the B2 fallback without it)
    f.room(64, 38000, decode_live=False, long_queued=True, long_rest=38000)
    assert int(ex.transient) == held, (ex.transient // MIB, held // MIB)
    assert vh.BOSS.counters.get("width_held_kept", 0) == 1


def test_b3_the_decide_counts_a_pass_s4a_made_narrower_than_the_peer_allows(monkeypatch):
    f = cf.ChunkFit(16384, 64)
    _peer_widths(monkeypatch, {1: 8192})
    f._s4a_cut = (2048, 16384)
    f._s4a_look(2048, 2048, pv)                         # the peer did not cut and carries 8192 now: 6144 rows lost
    assert vh.BOSS.counters.get("width_s4a_narrower", 0) == 1 and vh.BOSS.counters.get("width_s4a_narrower_rows", 0) == 6144
    assert f._s4a_cut is None
    f._s4a_cut = (2048, 16384)
    f._s4a_look(4096, 2048, pv)                         # the peer cut the pass itself: S4a cost nothing
    f._s4a_look(2048, 2048, pv)                         # one look per cut pass
    assert vh.BOSS.counters.get("width_s4a_narrower", 0) == 1
    e = vh.BOSS.effect()
    assert e["width_s4a_narrower"] == 1.0 and e["width_s4a_narrower_rows"] == 6144.0 and "width_held_kept" in e


def test_b3_the_room_sets_the_cut_and_the_hand_back_tick_keeps_it(monkeypatch):
    f, ex = _room_fit(monkeypatch)
    _peer_widths(monkeypatch, {1: 2048})
    f.room(64, 40000, decode_live=False, long_queued=True, long_rest=40000)
    assert f._s4a_cut == (2048, 16384)
    f.room(f.cap, 0, decode_live=False, long_queued=True)  # the hand-back tick between the room and the next decide
    assert f._s4a_cut == (2048, 16384)


def test_b5_victim_cost_takes_the_cpu_last_whatever_the_list_order():
    for m in (20, 40, 80):
        vh.BOSS.note_dests({"5": m}, 2.0 * m + 10.0, "out")      # card 4 (a V100)
        vh.BOSS.note_dests({"cpu": m}, 9.0 * m + 50.0, "out")    # the CPU
    got = vh.BOSS._victim_cost(30, [(-1, 0), (4, 30)])          # the CPU listed first: the V100's 30 free places still take all 30
    assert got is not None and got[0] == pytest.approx(2.0 * 30 + 10.0, rel=0.02) and "CPU" not in got[1]
    got = vh.BOSS._victim_cost(50, [(-1, 0), (4, 30)])          # only the rest goes to the CPU
    assert got is not None and got[0] == pytest.approx((2.0 * 30 + 10.0) + (9.0 * 20 + 50.0), rel=0.02)


# S4-Nachtrag N1 (formhp-vramboss-s4d-1109): the floor of the 5090 room's width inside an episode
#   w_eff = min(target, max(w_peer now, the episode's widest peer width, the width the held room carries))
# ---------------------------------------------------------------------------------------------------------------------------------------------
def _pw(w_peer, host_fit, held, target=16384, rest=40000):
    return vh.BOSS.plan_width(target, rest, host_fit, 64, {1: {"w": float(w_peer)}}, held=held)


def test_n1_t1_episode_with_a_peer_dip_prices_the_room_at_the_episode_max_and_regrows_nothing():
    """Three pass starts of one episode, w_peer 4096 -> 2048 -> 4096, the room held. RED before N1: the second pass priced 2048 (the room shrank), the third
    had to grow it again."""
    p1 = _pw(4096, 64, held=0)                       # pass 1: no room held yet -> the peer's width (S4a)
    assert p1.w == 4096 and vh.BOSS._ep_peer_w == 4096
    p2 = _pw(2048, 4096, held=1)                     # pass 2: the peer dipped; the held room carries 4096
    assert p2.w == 4096 and p2.binding == 1 and "floor: the episode's widest 4096 (held 4096)" in p2.why, p2
    p3 = _pw(4096, 4096, held=1)                     # pass 3: the peer is back, nothing to grow
    assert p3.w == 4096
    e = vh.BOSS.effect()
    assert e["width_floor_lifts"] == 1.0 and e["width_regrow_in_episode"] == 0.0, e
    ln = _lines("plan_width")
    assert any("floor: the episode's widest 4096" in x and "breite 4096" in x for x in ln), ln


def test_n1_t1b_room_prices_the_floor_not_the_dip(monkeypatch):
    f, ex = _room_fit(monkeypatch)
    asked = _count_need_rows(monkeypatch, f)
    _peer_widths(monkeypatch, {1: 4096})
    f.room(64, 40000, decode_live=False, long_queued=True, long_rest=40000)           # pass 1: priced at 4096 (+ page)
    assert asked and max(asked) <= 4096 + 64 and ex.transient > 0
    asked.clear()
    _peer_widths(monkeypatch, {1: 2048})                                               # pass 2: the peer dipped, the room is held for 4096
    f.room(4096, 36000, decode_live=False, long_queued=True, long_rest=36000)
    assert asked and max(asked) >= 4096 and max(asked) <= 4096 + 64, asked            # RED before N1: 2048 (+ page)
    assert vh.BOSS.effect()["width_floor_lifts"] == 1.0


def test_n1_t2_the_floor_ends_with_the_episode():
    _pw(4096, 64, held=0)
    assert vh.BOSS._ep_peer_w == 4096
    h = _acct5090(arm=True)
    r = h.tick(vh.TickFacts(room_mib=10441.0, prefill_waits=False, chain_decoded=False, next_admitted=0, kv_blocked=False, decode_batch=False,
                            event=9, why="kein Prefill wartet"))
    assert not r.stand and r.give_mib > 0 and vh.BOSS._ep_peer_w == 0               # the return without stand ends it
    p = _pw(2048, 4096, held=1)                                                        # the next pass prices the peer's width (a held room of another history: floor from w_held only)
    assert vh.BOSS._ep_peer_w == 2048 and p.w == 4096                                  # w_held is the held room's own width -- not an old episode's max
    vh.BOSS._ep_peer_w = 8192
    vh.BOSS.episode_end("pf2b episode end", accounts={})
    assert vh.BOSS._ep_peer_w == 0                                                     # episode_end resets it too


def test_n1_t3_no_held_room_at_the_pass_start_means_no_floor_from_an_old_episode():
    vh.BOSS._ep_peer_w = 8192                                                          # left over from an older episode
    p = _pw(2048, 4096, held=0)
    assert p.w == 2048 and vh.BOSS._ep_peer_w == 2048 and "Untergrenze" not in p.why
    assert vh.BOSS.effect()["width_floor_lifts"] == 0.0


def test_n1_a_wider_peer_inside_the_episode_with_a_smaller_room_counts_as_regrow():
    _pw(2048, 64, held=0)
    p = _pw(4096, 2048, held=1)                                                        # the peer widened: the room held for 2048 must grow for 4096
    assert p.w == 4096
    assert vh.BOSS.effect()["width_regrow_in_episode"] == 1.0                          # the after-effect (a) of N1, target ~0


def test_n1_the_floor_never_exceeds_the_target():
    _pw(8192, 64, held=0)
    p = vh.BOSS.plan_width(4096, 40000, 4096, 64, {1: {"w": 2048.0}}, held=1)
    assert p.w == 4096 and p.binding == 1                                              # min(target, ...)
    p2 = vh.BOSS.plan_width(4096, 40000, 4096, 64, {1: {"w": 4096.0}}, held=1)
    assert p2.w == 4096 and p2.binding is None                                         # the peer carries the target: nothing to cap


def test_n1_t4_decode_break_does_not_trim_below_the_room_of_the_floor_width(monkeypatch):
    """F3 beside the floor: the last grant (``_last_target``) is the one of the pass priced at w_eff, so the decode-break trim keeps the room for w_eff."""
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMHAUS_DECODE_RETURN", "0")   # 7xc: with F5 (decode return, default on, desk/formhp-7xb5-1109) a decode batch gives EVERYTHING back; this test pins the trim rule (F3) = the switch off
    def run(width):
        h = _acct5090(arm=True)
        need = (0.30 * width + 200.0)
        g = h.pass_start(vh.Ask("chunk-room", need, rows=width))
        r = h.decode_break(room_mib=10441.0, episode_open=True)
        return g, r, h._last_target
    _pw(4096, 64, held=0)
    w_eff = _pw(2048, 4096, held=1).w
    assert w_eff == 4096
    g_floor, r_floor, lt_floor = run(w_eff)
    g_dip, r_dip, lt_dip = run(2048)                                                    # what a pass priced at the dip would have granted
    assert lt_floor is not None and lt_dip is not None and lt_floor > lt_dip
    assert r_floor.stand and (10441.0 - r_floor.give_mib) == pytest.approx(lt_floor, abs=1.0)   # the trim leaves the room of the floor width
    assert (10441.0 - r_floor.give_mib) > (10441.0 - r_dip.give_mib)


def test_n1_switch_off_keeps_the_target_priced_room_of_s4a(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMBOSS_WIDTH", "0")
    f, ex = _room_fit(monkeypatch)
    _peer_widths(monkeypatch, {1: 2048})
    asked = _count_need_rows(monkeypatch, f)
    f.room(4096, 40000, decode_live=False, long_queued=True, long_rest=40000)
    assert asked and max(asked) == 16384 and vh.BOSS.effect()["width_floor_lifts"] == 0.0


def test_n1_a_decode_break_that_ends_the_episode_resets_the_floor_too(monkeypatch):
    """Review (Gegenprüfung s4d): the reset sits in the ``pass_end`` wrapper, which EVERY ending path of ``decode_break`` calls (a trim keeps the episode and resets nothing)."""
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMHAUS_DECODE_RETURN", "0")   # 7xc: the TRIM below is the F3 rule; F5 (default on) would give everything back
    _pw(4096, 64, held=0)
    assert vh.BOSS._ep_peer_w == 4096
    h = _acct5090(arm=True)
    r = h.decode_break(room_mib=10441.0, episode_open=False)                              # a decode batch with no open episode: the room goes back, nothing stands
    assert not r.stand and r.give_mib > 0 and vh.BOSS._ep_peer_w == 0
    _pw(4096, 64, held=0)
    h2 = _acct5090(arm=True)
    h2.pass_start(vh.Ask("chunk-room", 9000.0, rows=2048))                                 # a grant of ~1.6 GiB beside the 10 GiB room: the surplus above it is the trim
    r2 = h2.decode_break(room_mib=10441.0, episode_open=True)                               # a TRIM: the episode stands -> the floor stays
    assert r2.stand and vh.BOSS._ep_peer_w == 4096


def test_n1_the_episode_floor_keeps_the_held_room_before_the_b2_fallback_has_to(monkeypatch):
    """The same scene as B2 with the N1 floor in place (7xb integration): the peer narrows, the room the episode holds is priced at the episode's widest peer width
    -- the room stays (``width_floor_lifts``), and B2's ``width_held_kept`` has nothing left to keep."""
    f, ex = _room_fit(monkeypatch)
    _peer_widths(monkeypatch, {1: 8192})
    f.room(64, 40000, decode_live=False, long_queued=True, long_rest=40000)
    held = int(ex.transient)
    f._avail = (1170 * MIB) + held
    _peer_widths(monkeypatch, {1: 2048})
    f.room(64, 38000, decode_live=False, long_queued=True, long_rest=38000)
    assert int(ex.transient) == held
    assert vh.BOSS.counters.get("width_floor_lifts", 0) == 1 and vh.BOSS.counters.get("width_held_kept", 0) == 0
