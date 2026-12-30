# SPDX-License-Identifier: Apache-2.0
"""formhp-bossfe-1109 INSTRUMENT DEFECT (boot 230v7xa 696afd444: after 40 min NO ``FEATURE-EFFECT name=vram-boss`` line, no
``vram-haushalt-k<N>`` line, no ``cascade-wake`` line, ``KONTO erste Messung`` only for the cards with a measured free).

Cause: ``feature_effect_lines.vram_boss`` / ``vram_haushalt_card`` / ``cascade_wake`` registered with ``target=None`` (``fe.register`` does ``float(target)``:
TypeError) and swallowed it (``except Exception: pass``). Every earlier test monkeypatched the line function away, so the real registration never ran.

Pinned (CPU only, the REAL feature_effect, five realistic accounts: 0 = 5090, 1/2 = 3080 mirrors, 3/4 = V100 mirrors):
  1  the three lines register and fold through the real ``fe`` (a window close prints ``name=vram-boss``);
  2  an instrument exception is named ONCE per boot (``FORMHP-VRAMBOSS INSTRUMENT-ERROR where=... exc=...``), never silent;
  3  KONTO: ``erste Messung`` = the first measured free (the mirror's source, not a 5-s freshness); a card never measured gets ONE named ``ungemessen`` line
     with its source and why (3080 without a board = no PEERCOLD share; V100 with a stale heartbeat)."""

from __future__ import annotations

import os
import sys
import time
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import feature_effect as fe  # noqa: E402
from flliper.srt import feature_effect_lines as fel  # noqa: E402
from flliper.srt import formhp_vram_haus as vh  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


class _Src:
    def __init__(self, free=0, fresh=True):
        from flliper.srt.layers.moe import formhp_v100_peer as P  # noqa: F401  (python -I peer: the layout is pinned by its own test)

        self.free = free
        self.fresh = fresh

    def __call__(self):
        w = (vh.V100_VRAM_TAG << 56) | (7 << 48) | (0 << 32) | (42 << 16) | int(self.free)
        return w, (time.monotonic_ns() if self.fresh else 1)


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMHAUS", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMBOSS", "1")
    monkeypatch.delenv("FLLIPER_FORMHP_VRAMHAUS_V100", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_VRAMHAUS_PEER", raising=False)
    monkeypatch.setattr(vh._LOG, "keep_lines", 400)
    vh.reset_for_tests()
    fe.reset_for_tests()
    vh._LOG.lines.clear()
    saved = sys.modules.get("flliper.srt.formhp_peer_vram")
    yield
    if saved is not None:
        sys.modules["flliper.srt.formhp_peer_vram"] = saved
    else:
        sys.modules.pop("flliper.srt.formhp_peer_vram", None)
    vh.reset_for_tests()
    fe.reset_for_tests()


def _age(sec):
    """The accounts / registrations are older by ``sec`` (the 3080 / V100 households run on the real monotonic clock)."""
    for k in list(vh.BOSS.armed_at):
        vh.BOSS.armed_at[k] -= sec


def _five(c, board="full", v100_fresh=True):
    """0 = 5090 (measured), 1/2 = 3080 mirrors (board row full / empty (0 free, 0 rounds) / no board), 3/4 = V100 mirrors."""
    h0 = vh.arm(0, 32607.0, plan_line_mib=1024.0, hard_floor_mib=784.0, clock=c, sink=vh._LOG)
    h0.measure(free_mib=3470.0, src={"frei": "CHUNK-FIT avail"})
    rows = {"full": {"free": 1683.0, "ret": 0.0, "rounds": 3.0}, "empty": {"free": 0.0, "ret": 0.0, "rounds": 0.0}, "none": None}
    sys.modules["flliper.srt.formhp_peer_vram"] = types.SimpleNamespace(view=lambda card: rows[board])
    vh.register_peers([1, 2], why="test boot")
    for card in (3, 4):
        vh.register_v100(card, _Src(free=1557, fresh=v100_fresh), total_mib=14500.0, label=f"v100-{card}")
        vh.get(card)
    return h0


def _fe_lines():
    return fe.tick(now=fe._clock() + 10_000.0)


# ---------------------------------------------------------------------------------------------------------------------------------------------
# 1. the real registration
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_vram_boss_effect_line_registers_and_prints_with_five_cards():
    c = _Clock()
    _five(c)
    assert vh.BOSS.effect_tick(now=c.t)
    assert "vram-boss" in fe._FEATURES, "the real fe.register must accept the line (target is a float)"
    lines = [ln for ln in _fe_lines() if "name=vram-boss" in ln]
    assert len(lines) == 1 and "metric=free_above_plan_mib" in lines[0] and "verdict=MEASURED" in lines[0], lines
    assert "verdict=OK" not in lines[0] and "cards_below_hard=0" in lines[0] and "cards=5" in lines[0] and "eff_worse=-1" in lines[0], lines


def test_partner_card_line_registers_through_the_real_fe():
    c = _Clock()
    _five(c)
    assert vh.partner_effect_tick(now=c.t) >= 4
    assert all(f"vram-haushalt-k{k}" in fe._FEATURES for k in (1, 2, 3, 4))


def test_cascade_wake_registers_through_the_real_fe():
    fel.cascade_wake({"wakes_per_min": 3.0, "skipped_per_min": 10.0})
    assert "cascade-wake" in fe._FEATURES


# ---------------------------------------------------------------------------------------------------------------------------------------------
# 2. an instrument exception is named once per boot
# ---------------------------------------------------------------------------------------------------------------------------------------------
def _errs():
    return [ln for ln in vh._LOG.lines if "INSTRUMENT-ERROR" in ln]


def test_effect_exception_is_named_once_per_boot(monkeypatch):
    c = _Clock()
    _five(c)

    def boom():
        raise RuntimeError("effect exploded")

    monkeypatch.setattr(vh.BOSS, "effect", boom)
    vh.BOSS.effect_tick(now=c.t)
    vh.BOSS.effect_tick(now=c.t + 11)
    e = _errs()
    assert len(e) == 1, e
    assert e[0].startswith("FORMHP-VRAMBOSS INSTRUMENT-ERROR where=Hauptverteiler.effect_tick exc=RuntimeError") and "effect exploded" in e[0]
    vh.reset_for_tests()                                           # a new boot names it again
    vh._LOG.lines.clear()
    monkeypatch.setattr(vh.BOSS, "effect", boom)
    vh.BOSS.effect_tick(now=c.t)
    assert len(_errs()) == 1


def test_line_function_exception_is_named_once(monkeypatch):
    def boom(*a, **k):
        raise ValueError("register broke")

    monkeypatch.setattr(fe, "register", boom)
    fel.vram_boss({"cards": 5.0})
    fel.vram_boss({"cards": 5.0})
    fel.vram_haushalt_card(1, {"free_mib": 1.0})
    e = _errs()
    assert sorted(x.split(" exc=")[0] for x in e) == ["FORMHP-VRAMBOSS INSTRUMENT-ERROR where=feature_effect_lines.vram_boss",
                                                      "FORMHP-VRAMBOSS INSTRUMENT-ERROR where=feature_effect_lines.vram_haushalt_card"], e
    assert all("ValueError" in x and "register broke" in x for x in e)


def test_konto_exception_is_named_once(monkeypatch):
    def boom():
        raise KeyError("konten broke")

    monkeypatch.setattr(vh.BOSS, "konten", boom)
    vh.BOSS.konto_line(0, "x")
    vh.BOSS.konto_line(0, "x")
    e = _errs()
    assert len(e) == 1 and "where=Hauptverteiler.konto_line" in e[0]


# ---------------------------------------------------------------------------------------------------------------------------------------------
# 3. KONTO first measurement for the partner cards
# ---------------------------------------------------------------------------------------------------------------------------------------------
def _konto(card, what):
    return [ln for ln in vh._LOG.lines if f"KONTO card={card} {what}" in ln]


def test_every_measured_partner_card_gets_its_first_measurement_line():
    c = _Clock()
    _five(c)
    vh._LOG.lines.clear()
    assert vh.BOSS.effect_tick(now=c.t)
    for card in range(5):
        assert len(_konto(card, "erste Messung")) == 1, (card, vh._LOG.lines)
    assert "peer board free + trimmable" in _konto(1, "erste Messung")[0] and "V100 board word 7" in _konto(3, "erste Messung")[0]
    vh.BOSS.effect_tick(now=c.t + 11)
    assert all(len(_konto(card, "erste Messung")) == 1 for card in range(5)), "once per card and boot"


def test_first_measurement_is_the_first_reading_not_a_5s_freshness():
    c = _Clock()
    h0 = _five(c)
    c.t += 60.0                                           # every reading older than FREE_FRESH_S when the tick comes
    vh._LOG.lines.clear()
    assert vh.BOSS.effect_tick(now=c.t)
    assert len(_konto(0, "erste Messung")) == 1 and ", alt" in _konto(0, "erste Messung")[0] and h0.snapshot.free_mib == 3470.0


def test_unmeasured_3080_without_a_board_is_named_once_with_its_reason():
    c = _Clock()
    _five(c, board="none")
    vh._LOG.lines.clear()
    vh.BOSS.effect_tick(now=c.t)
    assert not _konto(1, "ungemessen"), "not before the grace time"
    _age(vh.KONTO_UNMEASURED_S + 1)
    vh.BOSS.effect_tick(now=c.t + 11)
    vh.BOSS.effect_tick(now=c.t + 22)
    for card in (1, 2):
        ln = _konto(card, "ungemessen")
        assert len(ln) == 1, (card, vh._LOG.lines)
        assert "Peer-Board fehlt" in ln[0] and "posten=" in ln[0] and "frei=noch nicht gemessen" in ln[0]
    assert not _konto(1, "erste Messung")


def test_unmeasured_3080_with_an_empty_board_row_and_a_stale_v100_are_named():
    c = _Clock()
    _five(c, board="empty", v100_fresh=False)
    _age(vh.KONTO_UNMEASURED_S + 1)
    vh._LOG.lines.clear()
    vh.BOSS.effect_tick(now=c.t)
    assert "Board-Zeile unveröffentlicht" in _konto(1, "ungemessen")[0]
    assert "V100-Herzschlag" in _konto(3, "ungemessen")[0]


# ---------------------------------------------------------------------------------------------------------------------------------------------
# 4. review A1/A2: the verdicts (no OK without a hit target), the fields on the line
# ---------------------------------------------------------------------------------------------------------------------------------------------
def _line(name):
    ls = [ln for ln in _fe_lines() if f"name={name} " in ln]
    assert len(ls) == 1, ls
    return ls[0]


def _boss_eff(**kw):
    e = {"cards": 5.0, "cards_fresh": 5.0, "free_above_plan_mib": 3000.0, "cards_below_hard": 0.0, "cards_below_plan": 0.0, "eff_worse": 0.0}
    e.update(kw)
    return e


def test_vram_boss_verdicts_and_fields():
    fel.vram_boss(_boss_eff())
    ln = _line("vram-boss")
    assert "verdict=MEASURED" in ln and "verdict=OK" not in ln
    for k in ("cards_below_hard=0", "book_refused=0", "regions_refused=0", "stale_answers=0", "eff_lent_ms=", "eff_worse=0", "episode_end=",
              "episode_decode_trim=", "target_order=", "regions_return="):
        assert k in ln, (k, ln)
    fe.reset_for_tests()
    fel.vram_boss(_boss_eff(cards_below_hard=1.0, book_refused=2.0))
    ln = _line("vram-boss")
    assert "verdict=HARM" in ln and "cards_below_hard=1" in ln and "book_refused=2" in ln
    fe.reset_for_tests()
    fel.vram_boss(_boss_eff(eff_worse=1.0, eff_lent_ms=12.0, eff_free_ms=10.0))
    ln = _line("vram-boss")
    assert "verdict=HARM" in ln and "EFF-GUARD" in ln and "eff_lent_ms=12" in ln
    fe.reset_for_tests()
    fel.vram_boss(_boss_eff(eff_worse=-1.0))                      # EFF-GUARD not measured: no harm claimed, no OK either
    assert "verdict=MEASURED" in _line("vram-boss")


def test_hauptverteiler_effect_carries_the_eff_guard_verdict():
    c = _Clock()
    _five(c)
    assert vh.BOSS.effect()["eff_worse"] == -1.0
    vh.BOSS._eff_verdict = (True, "x")
    assert vh.BOSS.effect()["eff_worse"] == 1.0
    vh.BOSS._eff_verdict = (False, "x")
    assert vh.BOSS.effect()["eff_worse"] == 0.0


def test_cascade_wake_verdicts_and_fields():
    fel.cascade_wake({"wakes_per_min": 30.0, "skipped_per_min": 970.0, "progress_per_min": 4.0, "timer_fires": 2.0, "fallback": 0.0})
    ln = _line("cascade-wake")
    assert "verdict=OK" in ln and "saved_share=0.97" in ln and "fallback=0" in ln and "skipped_per_min=970" in ln and "timer_fires=2" in ln, ln
    fe.reset_for_tests()
    fel.cascade_wake({"wakes_per_min": 30.0, "skipped_per_min": 970.0, "fallback": 1.0})
    ln = _line("cascade-wake")
    assert "verdict=IMPL_GAP" in ln and "fallback=1" in ln
    fe.reset_for_tests()
    fel.cascade_wake({"wakes_per_min": 0.0, "skipped_per_min": 970.0, "progress_per_min": 0.0, "fallback": 0.0})   # review A4: an idle cascade
    ln = _line("cascade-wake")
    assert "verdict=MEASURED" in ln and "verdict=OK" not in ln, ln
    fe.reset_for_tests()
    fel.cascade_wake({"wakes_per_min": 30.0, "skipped_per_min": 970.0, "progress_per_min": 0.0, "fallback": 0.0})   # woken, but nothing carried
    assert "verdict=MEASURED" in _line("cascade-wake")
    fe.reset_for_tests()
    fel.cascade_wake({"wakes_per_min": 30.0, "skipped_per_min": 970.0, "progress_per_min": 4.0, "stalls": 1.0})      # a stall beats everything
    ln = _line("cascade-wake")
    assert "verdict=HARM" in ln and "STALL" in ln and "stalls=1" in ln
    fe.reset_for_tests()
    fel.cascade_wake({"wakes_per_min": 30.0, "skipped_per_min": 0.0, "fallback": 0.0})   # no saving measured: never OK
    ln = _line("cascade-wake")
    assert "verdict=MEASURED" in ln and "verdict=OK" not in ln


def test_partner_card_verdicts_and_fields():
    base = {"free_mib": 1557.0, "asks": 3.0, "grants": 2.0, "refusals": 1.0, "stale_answers": 0.0, "lend_ok": 0.0}
    fel.vram_haushalt_card(3, dict(base, v100=1.0, fresh=1.0, swap_mib=42.0, stage_mib=0.0))
    ln = _line("vram-haushalt-k3")
    assert "verdict=MEASURED" in ln and "refusals=1" in ln and "asks=3" in ln and "swap_mib=42" in ln and "fresh=1" in ln, ln
    fe.reset_for_tests()
    fel.vram_haushalt_card(4, dict(base, v100=1.0, fresh=0.0))
    assert "verdict=NO_DATA" in _line("vram-haushalt-k4")
    fe.reset_for_tests()
    fel.vram_haushalt_card(1, dict(base, free_mib=0.0))             # a 3080 mirror that never measured
    assert "verdict=NO_DATA" in _line("vram-haushalt-k1")
    fe.reset_for_tests()
    fel.vram_haushalt_card(1, dict(base))
    assert "verdict=MEASURED" in _line("vram-haushalt-k1")


def test_register_runs_once_per_line(monkeypatch):
    calls = []
    real = fe.register
    monkeypatch.setattr(fe, "register", lambda *a, **k: calls.append(a[0]) or real(*a, **k))
    for _ in range(3):
        fel.vram_boss(_boss_eff())
        fel.cascade_wake({"wakes_per_min": 1.0})
    assert calls == ["vram-boss", "cascade-wake"]


# ---------------------------------------------------------------------------------------------------------------------------------------------
# 5. review A3 / B1 / E2-E4: the remaining silent places are named; a failed KONTO line is retried
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_ledger_haus_note_names_its_error_once():
    from flliper.srt import formhp_vram_ledger as vl

    c = _Clock()
    h0 = _five(c)

    def boom(*a, **k):
        raise RuntimeError("note_idle exploded")

    h0.note_idle = boom
    led = vl.CardLedger.__new__(vl.CardLedger)
    led.role, led.card = "host", 0
    led.runtime_line_mib = lambda: 1024.0
    s = types.SimpleNamespace(free=4096 * vl.MIB)
    vh._LOG.lines.clear()
    led._haus_note(s, 1.0)
    led._haus_note(s, 2.0)
    e = _errs()
    assert len(e) == 1 and "where=ledger._haus_note exc=RuntimeError" in e[0] and "note_idle exploded" in e[0], e


def test_konto_said_only_after_the_line_was_made(monkeypatch):
    c = _Clock()
    _five(c)
    real = vh.BOSS.konten
    state = {"n": 0}

    def flaky():
        state["n"] += 1
        if state["n"] <= 5:                                        # the first tick: every card's konten() fails
            raise RuntimeError("konten failed once")
        return real()

    monkeypatch.setattr(vh.BOSS, "konten", flaky)
    vh._LOG.lines.clear()
    vh.BOSS.effect_tick(now=c.t)
    assert not vh.BOSS.konto_said and not _konto(0, "erste Messung")
    vh.BOSS.effect_tick(now=c.t + 11)                              # retried: now every card has its line
    assert vh.BOSS.konto_said == {0, 1, 2, 3, 4} and all(len(_konto(k, "erste Messung")) == 1 for k in range(5))


def test_note_round_sample_and_get_name_their_errors(monkeypatch):
    c = _Clock()
    _five(c)
    sys.modules["flliper.srt.formhp_dstep"] = types.SimpleNamespace(EFF_ROUND={"windows": 1, "last": 5.0, "rows": "x"})
    try:
        vh.BOSS._effs.update(w=0, n=0, l=0)
        vh._LOG.lines.clear()
        vh.BOSS.note_round_sample(True)
        vh.BOSS.note_round_sample(True)                            # w differs: files, int("x") raises
    finally:
        sys.modules.pop("flliper.srt.formhp_dstep", None)
    assert any("where=Hauptverteiler.note_round_sample" in ln for ln in vh._LOG.lines)
    vh._V100[3]["read"] = lambda: (_ for _ in ()).throw(OSError("slot read failed"))
    vh._LOG.lines.clear()
    assert vh.get(3) is None and vh.get(3) is None
    assert len([ln for ln in vh._LOG.lines if "where=get.v100" in ln]) == 1


def test_cascade_wake_effect_tick_names_its_error_once(monkeypatch, caplog):
    from flliper.srt.layers.moe import formhp_cascade_wake as cw

    cw.reset_for_tests()
    monkeypatch.setattr(cw, "effect", lambda t=None: (_ for _ in ()).throw(KeyError("missing")))
    import logging

    with caplog.at_level(logging.WARNING):
        cw.effect_tick(now=1e9)
        cw.effect_tick(now=2e9)
    msgs = [r.getMessage() for r in caplog.records if "INSTRUMENT-ERROR where=cascade_wake.effect_tick" in r.getMessage()]
    assert len(msgs) == 1 and "KeyError" in msgs[0]
    cw.reset_for_tests()


# ---------------------------------------------------------------------------------------------------------------------------------------------
# 6. review A4 / E8 / T4 / T5
# ---------------------------------------------------------------------------------------------------------------------------------------------
def _cw():
    from flliper.srt.layers.moe import formhp_cascade_wake as cw

    cw.reset_for_tests()
    cw._S["fe_t"] = 1e12
    return cw


def _step_busy(cw, now):
    """One event, one scheduler step that ends busy without progress (waits for an outside event)."""
    d = types.SimpleNamespace(state="staging", job=None, jobs_done=0, _last_round_t=0.0, host=None)
    cw._S["fe_t"] = 1e12                                               # the step's own fold stays out of the test's windows
    cw.notify("staged")
    return cw.step(None, d, False, lambda running=False: True, 0.0, now=now)


def test_effect_is_the_windows_delta_not_the_boot_rate():
    cw = _cw()
    t0 = float(cw._S["t0"])
    cw._S.update(wakes=60, skipped=600, progress=30)
    e1 = cw.effect(now=t0 + 60.0)
    assert round(e1["wakes_per_min"]) == 60 and round(e1["skipped_per_min"]) == 600 and round(e1["window_s"]) == 60
    cw._S.update(wakes=62, skipped=600, progress=30)
    e2 = cw.effect(now=t0 + 120.0)
    assert round(e2["wakes_per_min"]) == 2 and e2["skipped_per_min"] == 0 and e2["progress_per_min"] == 0   # the next window only
    cw.reset_for_tests()


def test_stall_is_counted_off_the_scheduler_thread_and_makes_the_line_harm():
    cw = _cw()
    assert _step_busy(cw, 100.0) and cw._S["waiting_t"] == 100.0
    assert not cw.stall_check(now=100.0 + cw.STALL_S - 1)               # not long enough
    assert cw.stall_check(now=100.0 + cw.STALL_S + 1) and cw._S["stalls"] == 1
    assert not cw.stall_check(now=100.0 + cw.STALL_S + 50), "one count per waiting episode"
    e = cw.effect(now=float(cw._S["t0"]) + 60.0)
    assert e["stalls"] == 1.0
    fel.cascade_wake(e)
    assert "verdict=HARM" in _line("cascade-wake")
    cw.reset_for_tests()


def test_no_stall_while_an_event_is_pending_a_deadline_is_armed_or_the_cascade_was_woken():
    cw = _cw()
    _step_busy(cw, 100.0)
    cw.notify("ack")                                                   # an event is pending: the loop takes it
    assert not cw.stall_check(now=1000.0)
    cw.take()
    cw._S["timer"] = object()                                          # a one-shot deadline stands
    assert not cw.stall_check(now=1000.0)
    cw._S["timer"] = None
    assert cw.stall_check(now=1000.0)                                  # nothing: a lost event
    cw.reset_for_tests()
    _step_busy(cw, 100.0)
    d = types.SimpleNamespace(state="idle", job=None, jobs_done=0, _last_round_t=0.0, host=None)
    cw.notify("ack")
    cw.step(None, d, False, lambda running=False: False, 0.0, now=200.0)   # woken and idle: no waiting episode
    assert cw._S["waiting_t"] is None and not cw.stall_check(now=10_000.0)
    cw.reset_for_tests()


def test_install_hangs_the_stall_check_on_the_side_collector():
    cw = _cw()
    cw.install(None)
    assert cw._collect in fe._COLLECTORS
    cw.reset_for_tests()


def test_late_first_measurement_of_a_v100_after_ungemessen_is_said():
    """review T4: ``ungemessen`` (stale heartbeat), then the heartbeat returns: ``erste Messung`` still comes, once."""
    c = _Clock()
    _five(c, v100_fresh=False)
    _age(vh.KONTO_UNMEASURED_S + 1)
    vh._LOG.lines.clear()
    vh.BOSS.effect_tick(now=c.t)
    assert len(_konto(3, "ungemessen")) == 1 and not _konto(3, "erste Messung")
    vh._V100[3]["read"] = _Src(free=1557, fresh=True)
    vh.get(3)
    vh.BOSS.effect_tick(now=c.t + 11)
    vh.BOSS.effect_tick(now=c.t + 22)
    assert len(_konto(3, "erste Messung")) == 1 and len(_konto(3, "ungemessen")) == 1
    assert "V100 board word 7" in _konto(3, "erste Messung")[0]


def test_unmeasured_host_card_names_chunk_fit_as_its_source():
    """review T5: card 0's free comes from CHUNK-FIT avail: that is the reason of its ``ungemessen`` line, not a general one."""
    c = _Clock()
    vh.arm(0, 32607.0, plan_line_mib=1024.0, hard_floor_mib=784.0, clock=c, sink=vh._LOG)
    vh.BOSS.armed_at[0] = c.t - vh.KONTO_UNMEASURED_S - 1
    vh._LOG.lines.clear()
    vh.BOSS.effect_tick(now=c.t)
    ln = _konto(0, "ungemessen")
    assert len(ln) == 1 and "CHUNK-FIT avail" in ln[0] and "frei=noch nicht gemessen" in ln[0], vh._LOG.lines
