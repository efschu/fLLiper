# SPDX-License-Identifier: Apache-2.0
"""formhp-vramboss-1109 HAUPTVERTEILER: ONE decider for the VRAM of all cards.

Pinned (CPU only):
  S1  one object, ONE lock (every card's account shares it), one decision path (the account's event methods only forward; the rules live in the
      Hauptverteiler), accounts of every card from real measurements (plan posts + ledger + mirror), the all-card column on every decision line, the
      ON line once, a KONTO line per card, FEATURE-EFFECT vram-boss; switch 0 = a lock per card;
  S2  the relocation targets ordered by the measured price per target card (link order while one is unmeasured, a card below its hard floor last),
      the cascade asks it at the room job's plan; PF2b stages of every card booked in ONE decision (all or nothing: nothing booked on a refusal);
  S3  every stage card's room back in ONE decision at the PF2b episode end (one line, every card before / after).
"""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import ast
import inspect
import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import formhp_pf2b_book as pb  # noqa: E402
from flliper.srt import formhp_vram_haus as vh  # noqa: E402

#: conftest: the household's own tests run with the household ON
VRAMHAUS_ON = True


class _Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def _sink():
    s = vh._LineSink()
    s.keep_lines = 200
    return s


def setup_function(_f):
    vh.reset_for_tests()
    pb._COVER.clear()
    pb._HOST_EXTRA["mib"] = 0.0


def _acct(card, free, clock, total=20480.0, plan=1024.0, hard=400.0):
    h = vh.arm(card, total, plan_line_mib=plan, hard_floor_mib=hard, clock=clock, sink=_sink())
    h.measure(free_mib=free, src={"frei": "test"})
    return h


# ---------------------------------------------------------------------------------------------------------------------------------------------
# S1: one object, one lock, one decision path
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_every_account_shares_the_one_lock():
    c = _Clock()
    a0, a1, a3 = _acct(0, 9000, c, total=32607), _acct(1, 3000, c), _acct(3, 5000, c, total=16144)
    assert a0._lock is vh.BOSS.lock and a1._lock is vh.BOSS.lock and a3._lock is vh.BOSS.lock


def test_switch_off_gives_each_card_its_own_lock(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMBOSS", "0")
    c = _Clock()
    a0, a1 = _acct(0, 9000, c), _acct(1, 3000, c)
    assert a0._lock is not vh.BOSS.lock and a1._lock is not a0._lock


def test_accounts_have_no_decision_body_of_their_own():
    """An account's event methods are one forwarding statement each (the rules live in the Hauptverteiler)."""
    for name in ("pass_start", "pass_end", "decode_break", "note_pass", "request_end", "room_refused", "episode_keeps"):
        src = inspect.getsource(getattr(vh.Haushalt, name))
        fn = ast.parse("class X:\n" + src).body[0].body[0]
        body = [n for n in fn.body if not (isinstance(n, ast.Expr) and isinstance(getattr(n, "value", None), ast.Constant))]
        assert len(body) == 1, name
        assert "BOSS." + name in ast.unparse(body[0]), name
        assert hasattr(vh.Hauptverteiler, name), name


def test_the_decision_goes_through_the_boss(monkeypatch):
    c = _Clock()
    a0 = _acct(0, 9000, c)
    seen = []
    monkeypatch.setattr(vh.BOSS, "pass_start", lambda a, ask, **kw: seen.append((a.snapshot.card, ask.consumer)) or "G")
    assert a0.pass_start(vh.Ask("chunk-room", 100.0)) == "G"
    assert seen == [(0, "chunk-room")]


def test_a_busy_lock_held_for_another_card_answers_without_booking():
    """Condition 4 with ONE lock: a measurement of the V100 account hung inside the lock -- the 5090's decision still returns at once (from the mirror),
    books nothing and is counted."""
    c = _Clock()
    a0 = _acct(0, 9000, c, total=32607)
    _acct(3, 5000, c, total=16144)
    assert vh.BOSS.lock.acquire()
    try:
        g = a0.pass_start(vh.Ask("chunk-room", 2000.0))
        assert g.ok and a0.stale_answers == 1
        assert vh.PASS not in a0.snapshot.owners          # nothing booked
    finally:
        vh.BOSS.lock.release()
    a0.pass_start(vh.Ask("chunk-room", 2000.0))
    assert a0.snapshot.owners.get(vh.PASS) == 2000.0


def test_behaviour_unchanged_room_arithmetic():
    """S1 is 1:1: need 6000, free 3024 above a 1024 plan line, slot 1000, ceiling 12000 -> room 0 -> 3000 (3 slots), surplus back at the next start."""
    c = _Clock()
    a0 = _acct(0, 4048, c, total=32607)
    a0.measure(slot_mib=1000.0, room_ceiling_mib=12000.0, owners={vh.EXPERTS: 20000.0})
    g = a0.pass_start(vh.Ask("chunk-room", 6000.0))
    assert g.ok and g.room_target_mib == 3000.0 and g.lend_slots == 3 and g.room_delta_mib == 3000.0
    a0.measure(free_mib=4048.0 + 3000.0)
    g2 = a0.pass_start(vh.Ask("chunk-room", 1000.0))
    assert g2.room_delta_mib < 0                              # a surplus goes back
    r = a0.pass_end(False, why="Kette zu")
    assert not r.stand


def test_decision_lines_carry_every_card():
    c = _Clock()
    a0 = _acct(0, 9000, c, total=32607)
    _acct(1, 3000, c)
    _acct(3, 5100, c, total=16144)
    a0.pass_start(vh.Ask("chunk-room", 100.0))
    ln = a0.sink.lines[-1]
    # every card AND, since the host sub-account (formhp-hostkonto-1111), the host RAM account rides in the same braces
    assert "ev=pass_start" in ln and " karten={0:f9000,1:f3000,3:f5100 host:0.0G}" in ln
    host = vh.BOSS.host
    assert host is not None, "the Hauptverteiler carries the host sub-account"
    host.book("kv_host", 3 * 2 ** 30, "test: the host post shows in the decision line")
    try:
        a0.pass_start(vh.Ask("chunk-room", 100.0))
        assert " host:3.0G}" in a0.sink.lines[-1], a0.sink.lines[-1]
    finally:
        host.book("kv_host", -3 * 2 ** 30, "test: back", notify=False)


def test_on_line_once_and_a_konto_line_per_card(monkeypatch):
    monkeypatch.setattr(vh._LOG, "keep_lines", 200)
    vh._LOG.lines.clear()
    c = _Clock()
    _acct(0, 9000, c, total=32607)
    _acct(1, 3000, c)
    armed = [ln for ln in vh._LOG.lines if ln.startswith("FORMHP-VRAMBOSS ARMED")]
    assert len(armed) == 1 and "EIN Lock" in armed[0]
    assert any(ln.startswith("FORMHP-VRAMBOSS KONTO card=0 armed") for ln in vh._LOG.lines)
    assert any(ln.startswith("FORMHP-VRAMBOSS KONTO card=1 armed") for ln in vh._LOG.lines)


def _plan_and_boot(monkeypatch):
    b = lambda tot, res, role: types.SimpleNamespace(total_mib=tot, user_reserve_mib=res, floor_mib=res + 400, role=role)  # noqa: E731
    E = lambda n, m: types.SimpleNamespace(name=n, mib=float(m))  # noqa: E731
    posts = {0: [E("dense", 9000), E("experts", 12000), E("kv pool", 4000), E("runtime: cuda context", 800)],
             1: [E("dense", 2000), E("experts", 14000), E("runtime: cold ring", 300)],
             2: [E("dense", 2000), E("experts", 14000)],
             3: [E("experts", 12000), E("runtime: idle", 500)],
             4: [E("experts", 12000)]}
    led = types.SimpleNamespace(plan=lambda: types.SimpleNamespace(cards=[b(32607, 2048, "host"), b(20480, 0, "peer"), b(20480, 0, "peer"),
                                                                        b(16144, 0, "v100"), b(16144, 0, "v100")]),
                                current=lambda: None, entries_for_card=lambda boot, card: posts.get(int(card), []))
    monkeypatch.setitem(sys.modules, "flliper.srt.formhp_vram_ledger", led)
    monkeypatch.setitem(sys.modules, "flliper.srt.formhp_construct", types.SimpleNamespace(get_process_boot=lambda: ("BOOT", "host")))


def test_accounts_of_all_five_cards_from_plan_and_measurement(monkeypatch):
    _plan_and_boot(monkeypatch)
    c = _Clock()
    a0 = _acct(0, 9000, c, total=32607)
    a0.measure(owners={vh.ROOM: 2000.0})
    _acct(1, 3000, c)
    k = vh.BOSS.konten()
    assert sorted(k) == [0, 1, 2, 3, 4]                       # every card of the plan, armed or not
    assert k[0]["posten"] == {"dense": 9000.0, "experten": 12000.0, "kv": 4000.0, "laufzeit": 800.0}
    assert k[0]["reserve"] == 2048.0 and k[0]["boden"] == 2448.0 and k[0]["frei"] == 9000.0 and k[0]["live"][vh.ROOM] == 2000.0
    assert k[1]["frei"] == 3000.0 and k[1]["posten"]["experten"] == 14000.0
    assert "frei" not in k[3] and k[3]["total"] == 16144.0     # not armed yet: no measured free claimed
    assert "boot plan" in k[2]["quelle"] and "plan ledger" in k[2]["quelle"]


def test_first_measurement_says_the_konto_once_and_folds_the_effect(monkeypatch):
    monkeypatch.setattr(vh._LOG, "keep_lines", 200)
    from flliper.srt import feature_effect_lines as fel

    seen = []
    monkeypatch.setattr(fel, "vram_boss", lambda e: seen.append(dict(e)))
    c = _Clock()
    _acct(0, 9000, c, total=32607)
    _acct(1, 300, c, hard=400.0)                           # below its hard floor
    vh._LOG.lines.clear()
    assert vh.BOSS.effect_tick(now=c.t)
    assert sum(1 for ln in vh._LOG.lines if "KONTO card=0 erste Messung" in ln) == 1
    assert not vh.BOSS.effect_tick(now=c.t + 1)              # rate-limited
    assert vh.BOSS.effect_tick(now=c.t + 11)
    assert sum(1 for ln in vh._LOG.lines if "KONTO card=0 erste Messung" in ln) == 1
    e = seen[-1]
    assert e["cards"] == 2 and e["free_above_plan_mib"] == 9000 - 1024 and e["cards_below_hard"] == 1 and e["cards_below_plan"] == 1


# ---------------------------------------------------------------------------------------------------------------------------------------------
# S2: relocation targets by measured price; PF2b stages of every card in one decision
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_card_of_tier_and_dest():
    assert [vh.card_of_tier(t) for t in (0, 1, 2, 3, 4, 5)] == [0, 1, 2, None, 3, 4]
    assert vh.card_of_dest("cpu") == -1 and vh.card_of_dest("peer2") == 2 and vh.card_of_dest("5") == 4 and vh.card_of_dest("3") is None


def test_target_order_keeps_the_link_order_while_a_target_is_unmeasured(monkeypatch):
    monkeypatch.setattr(vh._LOG, "keep_lines", 200)
    for _ in range(3):
        vh.BOSS.note_dests({"5": 64}, 200.0, "out")         # card 4 measured, card 3 not
    assert vh.BOSS.target_order((4, 5)) == (4, 5)
    assert any("ev=target_order" in ln and "Link-Reihenfolge" in ln for ln in vh._LOG.lines)


def test_target_order_by_measured_price_per_card(monkeypatch):
    monkeypatch.setattr(vh._LOG, "keep_lines", 200)
    for m in (32, 64, 96):
        vh.BOSS.note_dests({"4": m, "5": m}, 10.0 * m + 10.0 * m / 4.0 * 0 + 6.0 * m, "out")   # a MIXED job (R7): it prices neither card
    assert vh.BOSS.dest_cost(3, 64) is None and vh.BOSS.dest_cost(4, 64) is None
    # per-card lines from jobs of ONE card: card 4 (tier 5) gets cheaper jobs of its own
    for m in (32, 64, 96):
        vh.BOSS.note_dests({"5": m}, 2.0 * m, "out")
        vh.BOSS.note_dests({"4": m}, 20.0 * m, "out")
    assert vh.BOSS.dest_cost(4, 64) < vh.BOSS.dest_cost(3, 64)
    n0 = vh.BOSS.counters.get("target_reordered", 0)
    assert vh.BOSS.target_order((4, 5), moves=64) == (5, 4)
    assert vh.BOSS.counters.get("target_reordered", 0) == n0 + 1
    lines = [ln for ln in vh._LOG.lines if "ev=target_order" in ln]
    assert lines and "(geändert)" in lines[-1] and "gemessener Preis je Zielkarte" in lines[-1]
    vh.BOSS.target_order((4, 5), moves=64)                     # same choice again: no second line
    assert len([ln for ln in vh._LOG.lines if "ev=target_order" in ln]) == len(lines)


def test_target_below_its_hard_floor_goes_last():
    c = _Clock()
    for m in (32, 64, 96):
        vh.BOSS.note_dests({"5": m}, 2.0 * m, "out")
        vh.BOSS.note_dests({"4": m}, 20.0 * m, "out")
    _acct(4, 300.0, c, total=16144)                           # the cheap card is below its hard floor (physical)
    assert vh.BOSS.target_order((4, 5), moves=64) == (4, 5)


def test_target_order_switch_off(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMBOSS", "0")
    for m in (32, 64, 96):
        vh.BOSS.note_dests({"5": m}, 2.0 * m, "out")
        vh.BOSS.note_dests({"4": m}, 20.0 * m, "out")
    assert vh.BOSS.target_order((4, 5), moves=64) == (4, 5)


def test_cascade_room_moves_take_the_boss_order(monkeypatch):
    from flliper.srt.layers.moe import formhp_swap_cascade as sc

    monkeypatch.setattr(vh.BOSS, "target_order", lambda tiers, moves=0: tuple(reversed(tiers)))
    assert sc._boss_target_order((4, 5)) == (5, 4)
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMHAUS", "0")
    assert sc._boss_target_order((4, 5)) == (4, 5)
    # formhp-opferkette-1110: the Hauptverteiler's measured order now decides INSIDE the 3080 stage of the lend chain (a tie-break; the stage order is fixed)
    src = inspect.getsource(sc.CascadeSwapDriver.lend_chain)
    assert "_boss_target_order(t3, drv=self)" in src   # (s4d F3: + the driver, for the link price's inputs)
    assert "chain = CascadeSwapDriver.lend_chain(self)" in inspect.getsource(sc.CascadeSwapDriver._plan_room_v100)


def test_relocation_feeds_the_price_per_destination_card():
    c = _Clock()
    a0 = _acct(0, 9000, c, total=32607)
    a0.note_relocation(job_id=7, room="out", to_v100=60, to_peer=0, to_cpu=4, moves=64, job_ms=320.0, rounds=2, dests={"4": 40, "5": 20, "cpu": 4})
    # R7: this job has three destinations -- MIXED: its parts are an upper bound (the whole job ms), never a price line
    assert not vh.BOSS._dest_jobs and vh.BOSS._dest_mixed[3] == [(40, 320.0)] and vh.BOSS._dest_mixed[4] == [(20, 320.0)] and vh.BOSS._dest_mixed[-1] == [(4, 320.0)]
    assert vh.BOSS.last_targets == {3: 40, 4: 20, -1: 4}
    a0.note_relocation(job_id=8, room="out", to_v100=30, to_peer=0, to_cpu=0, moves=30, job_ms=240.0, rounds=2, dests={"4": 30})
    assert vh.BOSS._dest_jobs[3] == [(30, 240.0)]                                    # a job with ONE destination prices its card


def test_pf2b_stages_all_or_nothing_in_one_decision(monkeypatch):
    monkeypatch.setattr(vh._LOG, "keep_lines", 200)
    c = _Clock()
    a1, a3 = _acct(1, 5000.0, c), _acct(3, 1500.0, c, total=16144)
    get = {1: a1, 3: a3}.get
    b = pb.begin({1: 3000.0, 3: 3000.0}, 0.0, rows=4096, haus_get=get)
    assert not b.ok and "card 3" in b.reason
    # nothing was booked on card 1 and nothing given back (before: card 1 booked, then returned one by one)
    assert vh.PASS not in a1.snapshot.owners and not any("ev=pass_start" in ln for ln in a1.sink.lines)
    assert not any("ev=pass_end" in ln for ln in a1.sink.lines)
    assert pb._COVER.get(3) is not None and 1 not in pb._COVER
    ln = [x for x in vh._LOG.lines if "ev=book_episode" in x][-1]
    assert "nicht gebucht (keine Karte)" in ln and "karten_vorher=" in ln and "karten_nachher=" in ln
    a3.measure(free_mib=6000.0)
    b2 = pb.begin({1: 3000.0, 3: 3000.0}, 0.0, rows=4096, haus_get=get)
    assert b2.ok and a1.snapshot.owners.get(vh.PASS) == 3000.0 and a3.snapshot.owners.get(vh.PASS) == 3000.0
    assert "gebucht (alle Karten)" in [x for x in vh._LOG.lines if "ev=book_episode" in x][-1]


def test_pf2b_joint_booking_switch_off_is_the_per_card_loop(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMBOSS", "0")
    c = _Clock()
    a1, a3 = _acct(1, 5000.0, c), _acct(3, 1500.0, c, total=16144)
    b = pb.begin({1: 3000.0, 3: 3000.0}, 0.0, rows=4096, haus_get={1: a1, 3: a3}.get)
    assert not b.ok
    assert any("ev=pass_start" in ln for ln in a1.sink.lines)   # the old loop booked card 1 first (then gave back what it lent: nothing here)
    assert a1.snapshot.owners.get(vh.PASS) == 3000.0              # ... and its mirror keeps the pass booking of an episode that never ran


# ---------------------------------------------------------------------------------------------------------------------------------------------
# S3: global return
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_pf2b_episode_end_returns_every_stage_card_in_one_decision(monkeypatch):
    monkeypatch.setattr(vh._LOG, "keep_lines", 200)
    c = _Clock()
    a1, a3 = _acct(1, 5000.0, c), _acct(3, 6000.0, c, total=16144)
    get = {1: a1, 3: a3}.get
    b = pb.begin({1: 3000.0, 3: 3000.0}, 0.0, rows=4096, haus_get=get)
    assert b.ok
    for a in (a1, a3):   # each stage card lent a room for its stage (the consumer's landed grow)
        a.room_landed(1000.0)
    n0 = vh.BOSS.counters.get("episode_end", 0)
    pb.end(b, haus_get=get)
    assert vh.BOSS.counters["episode_end"] == n0 + 1 and vh.BOSS.counters["episode_end_cards"] >= 2
    assert a1.snapshot.room_mib() == 0.0 and a3.snapshot.room_mib() == 0.0
    ln = [x for x in vh._LOG.lines if "ev=episode_end" in x][-1]
    assert "zurück k1 1000 MiB, k3 1000 MiB" in ln and "grund=pf2b episode end" in ln


def test_episode_end_default_takes_every_account_with_a_room():
    c = _Clock()
    a0, a1 = _acct(0, 9000.0, c, total=32607), _acct(1, 5000.0, c)
    a0.room_landed(2000.0)
    out = vh.BOSS.episode_end("test")
    assert out[0].give_mib == 2000.0 and out[1].give_mib == 0.0


# ---------------------------------------------------------------------------------------------------------------------------------------------
# PF2b regions as an episode lend and the EFF-GUARD --------------------------------------------------------------------------------------------------------------------------------------------
# -
def test_pf2b_regions_lent_per_episode_and_returned(monkeypatch):
    _plan_and_boot(monkeypatch)
    monkeypatch.setattr(vh._LOG, "keep_lines", 200)
    c = _Clock()
    a1, a3 = _acct(1, 5000.0, c), _acct(3, 6000.0, c, total=16144)
    ok, grants, why = vh.BOSS.regions_lend(7, {1: (a1, 1200.0), 3: (a3, 900.0)}, rows=4096)
    assert ok and grants[1].ok and grants[3].ok
    k = vh.BOSS.konten()
    assert k[1]["posten"][vh.PF2B_REG] == 1200.0 and k[3]["posten"][vh.PF2B_REG] == 900.0
    assert any("ev=regions_lend episode=7 regionen={1:1200,3:900}" in ln and "geliehen" in ln for ln in vh._LOG.lines)
    a1.room_landed(1000.0)
    out = vh.BOSS.regions_return(7)
    assert out[1].give_mib == 1000.0 and vh.PF2B_REG not in vh.BOSS.konten()[1]["posten"]
    assert vh.BOSS.regions_return(7) == {}                     # once


def test_pf2b_regions_refused_book_nothing():
    c = _Clock()
    a1, a3 = _acct(1, 5000.0, c), _acct(3, 1200.0, c, total=16144)
    ok, _g, why = vh.BOSS.regions_lend(8, {1: (a1, 1200.0), 3: (a3, 900.0)})
    assert not ok and "card 3" in why and vh.BOSS.regions_mib(1) == 0.0 and vh.PASS not in a1.snapshot.owners


def _windows(monkeypatch, lent_ms, free_ms, n=4):
    """Feed n DSTEP windows beside a lent room and n without one through the ledger's note_idle path."""
    ds = types.SimpleNamespace(EFF_ROUND={"windows": 0, "last": None})
    monkeypatch.setitem(sys.modules, "flliper.srt.formhp_dstep", ds)
    c = _Clock()
    a0 = vh._CARDS.get(0) or _acct(0, 9000.0, c, total=32607)
    t = [2000.0]

    def sample(lent):
        t[0] += 0.25
        a0.note_idle(0.0, 0, lent, t=t[0])

    sample(False)
    for lent, ms in [(True, lent_ms)] * n + [(False, free_ms)] * n:
        for _ in range(5):
            sample(lent)
        ds.EFF_ROUND["windows"] += 1
        ds.EFF_ROUND["last"] = ms
        sample(lent)
    return a0


def test_effguard_files_windows_by_room_state(monkeypatch):
    _windows(monkeypatch, 31.0, 28.0)
    assert len(vh.BOSS._eff_lent) == 4 and len(vh.BOSS._eff_free) == 4
    worse, why = vh.BOSS._eff_verdict
    assert worse is True and "31.00 ms gegen ohne Raum 28.00 ms" in why


@pytest.fixture(autouse=True)
def _f5_pin(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMHAUS_DECODE_RETURN", "0")   # formhp-7xb5-1109 F5: this file pins the EPISODE-DECODE rules (the room stands / trims beside a decode batch); the F5 rule is test_formhp_vramhaus_f5_1109.py
    yield


def _standing_episode(a0, clock):
    a0.measure(slot_mib=1000.0, room_ceiling_mib=12000.0, owners={vh.EXPERTS: 20000.0}, free_mib=2000.0)
    a0.pass_start(vh.Ask("chunk-room", 4000.0))
    a0.room_landed(3000.0)
    for d in ("out", "back"):   # a measured re-lend so the episode may stand
        a0._reloc_ms[d] = [500.0]
    r = a0.pass_end(True, event=1, episode_open=True)
    assert r.stand and a0.standing()


def test_effguard_breaks_the_episode_at_a_decode_batch_when_worse(monkeypatch):
    a0 = _windows(monkeypatch, 31.0, 28.0)
    _standing_episode(a0, a0.clock)
    r = a0.decode_break(room_mib=3000.0, episode_open=True)
    assert not r.stand and r.give_mib == 3000.0 and vh.BOSS.counters.get("episode_eff_break") == 1
    assert "worse: the room goes back, the decode has its experts" in a0.sink.lines[-1]


def test_effguard_keeps_the_episode_when_not_worse_or_not_measured(monkeypatch):
    a0 = _windows(monkeypatch, 27.0, 28.0)
    _standing_episode(a0, a0.clock)
    assert a0.decode_break(room_mib=3000.0, episode_open=True).stand
    vh.reset_for_tests()
    a1 = _windows(monkeypatch, 31.0, 28.0, n=3)                  # 3 < 4 windows: not measured -> the episode rule
    _standing_episode(a1, a1.clock)
    assert a1.decode_break(room_mib=3000.0, episode_open=True).stand


def test_effguard_switch_off(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMBOSS_EFFGUARD", "0")
    a0 = _windows(monkeypatch, 31.0, 28.0)
    _standing_episode(a0, a0.clock)
    assert a0.decode_break(room_mib=3000.0, episode_open=True).stand


# ---------------------------------------------------------------------------------------------------------------------------------------------
# review-vramboss-1109 (unabhängiger Review): R1-R5
# ---------------------------------------------------------------------------------------------------------------------------------------------
def _trim_setup():
    c = _Clock()
    s = _sink()
    a0 = vh.arm(0, 32607, plan_line_mib=1024.0, hard_floor_mib=656.0, clock=c, sink=s)
    a0.measure(free_mib=1197.0, owners={vh.ROOM: 0.0, vh.EXPERTS: 11544.0}, slot_mib=1068.0, room_ceiling_mib=10441.0, partner_free_places=2000)
    for d in ("out", "back"):
        a0._reloc_ms[d] = [1346.0 if d == "back" else 9627.0]
    a0.measure(free_mib=8427.0, owners={vh.ROOM: 10441.0})
    g = a0.pass_start(vh.Ask("chunk-room", 3010.0, rows=5568))
    assert a0.pass_end(True, event=1, room_mib=10441.0, episode_open=True).stand
    return a0, c, g


def test_r2_a_trim_that_has_not_landed_is_said_once_and_counted():
    """R2: the trim's give-back has not landed (retry wait / deferred release / the gate's room_step): every decode batch asks again -- before, one
    FORMHP-VRAMHAUS line per decode batch. Its repeats are counted, said once; a new grant makes the next trim a new one."""
    a0, c, g = _trim_setup()
    r1 = a0.decode_break(room_mib=10441.0, episode_open=True)
    n = len(a0.sink.lines)
    for _ in range(5):
        c.t += 0.05
        r = a0.decode_break(room_mib=10441.0, episode_open=True)   # still 10441 held
        assert r.stand and abs(r.give_mib - r1.give_mib) < 1e-6
    assert len(a0.sink.lines) == n, "a repeated trim said its line again"
    assert a0.counters.get("episode_decode_trim") == 1 and a0.counters.get("episode_decode_trim_repeat") == 5
    # formhp-f5bedarf-1110 F5-1: the room STANDS here, so the next pass start sizes it NET (need - free over the plan line): with the fixture's 8427 MiB free (a reading from before
    # the first trim) that is 0 and the whole room goes back. The reading of a real second pass is the one after the trim landed: little free over the plan line.
    a0.measure(free_mib=1197.0)
    a0.pass_start(vh.Ask("chunk-room", 3010.0, rows=5568))       # a new grant
    a0.pass_end(True, event=2, room_mib=10441.0, episode_open=True)
    a0.decode_break(room_mib=10441.0, episode_open=True)
    assert a0.counters.get("episode_decode_trim") == 2


def test_r1_the_trim_never_ends_the_pf2b_episode():
    """R1: ChunkFit.room(cap, 0, haus_keep_bytes=...) is the F3 trim (the episode stands); 0 rows < ROOM_MIN_ROWS made it a prefill-done for the
    PF2b gate hook -> pf2b_gate.episode_end at every trim, the next pass booked every stage card again. The hook runs only without haus_keep_bytes."""
    from flliper.srt import formhp_chunk_fit as cf

    import textwrap

    tree = ast.parse(textwrap.dedent(inspect.getsource(cf.ChunkFit.room)))
    guards = []
    for node in ast.walk(tree):
        if isinstance(node, ast.If):
            for sub in node.body:
                for call in ast.walk(sub):
                    if isinstance(call, ast.Call) and getattr(call.func, "id", "") == "_pf2b_haus_episode":
                        guards.append(ast.unparse(node.test))
    assert guards and all("haus_keep_bytes is None" in g for g in guards), guards


def test_r3_effguard_compares_windows_at_the_same_load_only(monkeypatch):
    """R3: a lent room stands during long prefills -- more seats, more verify rows, a longer effective round by load alone. Windows beside a room at
    rows=54 against windows without one at rows=9 must not say "worse"; at the same load they do (beyond the spread of the windows without a room)."""
    ds = types.SimpleNamespace(EFF_ROUND={"windows": 0, "last": None, "rows": 0})
    monkeypatch.setitem(sys.modules, "flliper.srt.formhp_dstep", ds)
    c = _Clock()
    a0 = _acct(0, 9000.0, c, total=32607)
    t = [2000.0]

    def window(lent, ms, rows):
        for _ in range(6):
            t[0] += 0.25
            a0.note_idle(0.0, 0, lent, t=t[0])
        ds.EFF_ROUND.update(windows=ds.EFF_ROUND["windows"] + 1, last=ms, rows=rows)
        t[0] += 0.25
        a0.note_idle(0.0, 0, lent, t=t[0])

    a0.note_idle(0.0, 0, False, t=t[0])
    for _ in range(4):
        window(False, 20.0, 9)     # light load, no room
    for _ in range(4):
        window(True, 35.0, 54)     # heavy load (6 seats), room lent
    worse, why = vh.BOSS._eff_verdict
    assert worse is None and "rows=54" in why, why    # no windows without a room at rows=54: not measured -> the episode rule
    for ms in (33.0, 36.0, 34.0, 35.5):
        window(False, ms, 54)      # same load without a room: the spread covers 35 -> not worse
    assert vh.BOSS._eff_verdict[0] is False, vh.BOSS._eff_verdict
    for _ in range(4):
        window(True, 40.0, 54)     # beside a room clearly beyond the spread
    assert vh.BOSS._eff_verdict[0] is True


def test_r4_partner_arming_never_takes_the_one_lock_blocking():
    """R4: the 3080 / V100 arming published lend_ok under a blocking `with h._lock` -- the Hauptverteiler's ONE lock since S1. Arming while the lock
    is held elsewhere must not wait (it would block the scheduler thread at a V100's first ask) and lend_ok is right from construction."""
    import threading

    vh._V100[3] = {"read": lambda: ((vh.V100_VRAM_TAG << 56) | 5000, __import__("time").monotonic_ns()), "total": 16144.0, "label": "v100a",
                   "plan": 0.0}
    got = vh.BOSS.lock.acquire(blocking=False)
    assert got
    done = []
    th = threading.Thread(target=lambda: done.append(vh._v100_refresh(3)))
    th.start()
    th.join(2.0)
    vh.BOSS.lock.release()
    assert done and done[0] is not None, "the V100 arming waited on the one lock"
    assert done[0].snapshot.lend_ok is False
    src = inspect.getsource(vh)
    assert "with h._lock:" not in src


def test_r5_book_episode_dry_and_booking_read_one_clock_per_card(monkeypatch):
    """R5: the dry pass and the booking pass read the account clock separately -- a free reading at the freshness edge was 'ok' dry and refused when
    booked (a card booked refused inside an 'all granted' decision). Both passes use one reading per card."""
    c = _Clock()
    a1 = _acct(1, 9000.0, c)
    a1._snap = vh.replace(a1._snap, lend_ok=False)
    seen = []
    real = vh.Hauptverteiler.pass_start

    def spy(a, ask, **kw):
        seen.append(kw.get("now"))
        c.t += 1.0   # the clock moves between the passes
        return real(vh.BOSS, a, ask, **kw)

    # the instance (an earlier test's monkeypatch on vh.BOSS leaves an instance attribute behind that shadows the class)
    monkeypatch.setattr(vh.BOSS, "pass_start", spy)
    ok, grants, _ = vh.BOSS.book_episode({1: (a1, vh.Ask("pf2b-stage", 2000.0, min_mib=2000.0))})
    assert ok and grants[1].ok and len(seen) == 2 and seen[0] == seen[1] is not None


def test_r5_book_episode_says_when_the_lock_was_busy():
    c = _Clock()
    a1 = _acct(1, 9000.0, c)
    assert vh.BOSS.lock.acquire(blocking=False)
    try:
        ok, _g, _w = vh.BOSS.book_episode({1: (a1, vh.Ask("pf2b-stage", 2000.0, min_mib=2000.0))})
    finally:
        vh.BOSS.lock.release()
    assert ok and vh.BOSS.counters.get("book_unlocked") == 1
    assert vh.PASS not in a1.snapshot.owners           # nothing booked under a busy lock
def test_t5e_a_kept_region_closes_the_cards_pass_share_and_is_counted_once(monkeypatch):
    """end2-v3 review P6 / T5e: after KEPT on a card the account's pass room of that region is 0, the Konto shows PF2B_KEPT = M (assignment item) and
    PF2B_REG without M, ``regions_mib`` is the LENT part only; the NEXT lend on the card goes through and decides from the MEASURED free (which no
    longer contains M), never from a total minus the Posten."""
    _plan_and_boot(monkeypatch)
    c = _Clock()
    a1 = _acct(1, 5000.0, c)
    ok, _g, _w = vh.BOSS.regions_lend(7, {1: (a1, 1200.0)}, rows=4096)
    assert ok
    a1.room_landed(1000.0)
    assert a1.snapshot.room_mib() == 1000.0
    obj = object()
    vh.BOSS.keep_region(7, 1, 1200.0, "fence failed", obj)
    assert a1.snapshot.room_mib() == 0.0                                                   # M16 / P6.2: the pass share is closed
    k = vh.BOSS.konten()[1]
    assert k["posten"][vh.PF2B_KEPT] == 1200.0 and vh.PF2B_REG not in k["posten"] and k["live"][vh.PF2B_KEPT] == 1200.0
    assert vh.BOSS.regions_mib(1) == 0.0 and vh.BOSS.kept_mib(1) == 1200.0                 # each once (P6.1)
    assert vh.BOSS.kept_regions()[-1].obj is obj
    assert vh.BOSS.regions_return(7) == {}                                                 # the kept card is not in the episode any more
    a1.measure(free_mib=3800.0, src={"frei": "test"})                                      # the MEASURED free: 5000 - 1200 (M is physically held)
    ok2, _g2, why2 = vh.BOSS.regions_lend(8, {1: (a1, 1200.0)}, rows=4096)
    assert ok2, why2                                                                       # the next lend on the card goes through
    k2 = vh.BOSS.konten()[1]
    assert k2["posten"][vh.PF2B_REG] == 1200.0 and k2["posten"][vh.PF2B_KEPT] == 1200.0     # lent and kept side by side, never merged
    vh.BOSS.regions_return(8)
    assert vh.BOSS.kept_mib(1) == 1200.0                                                   # never given back
    vh.BOSS._kept_regions.clear()
