"""formhp-roomkeep-1103 (strand 4): ONE hold rule for the chunk room -- formhp-roomholdwin-1101's priced lend (hold window,
after-refill class, width gain) with the decode branch finished, roomkeep v1's linger dropped (review 86 (1)(2)).

RED on the worktree WIP (fa861408e + roomholdwin): ``room(64, 90000, decoding=True)`` raised UnboundLocalError ('want') --
the decode-priced branch set only ``cause`` (test_formhp_chunk_fit_1026::test_repro_formb69). Beside a decode the room, grown OR
held, stays only while the MEASURED decode balance pays it; unmeasured = the old decode-protect give-back."""

from __future__ import annotations

import types

import pytest

import test_formhp_chunk_fit_1026 as C
from flliper.srt import formhp_chunk_fit as cf

MiB = cf.MIB


@pytest.fixture(autouse=True)
def _cold(monkeypatch):
    monkeypatch.setitem(cf.DECODE_COLD, "lent", [0.0, 0])
    monkeypatch.setitem(cf.DECODE_COLD, "free", [0.0, 0])
    monkeypatch.setitem(cf.DECODE_COLD, "after", [0.0, 0])
    monkeypatch.setitem(cf._HOLD_AFTER, "left", 0)


def _rig(monkeypatch):
    from flliper.srt import formhp_kv_elastic as KE

    calls = []

    class Ex:
        transient = 0
        k = 124
        arena = types.SimpleNamespace(mapped=lambda k: 40000 * MiB, slots_boot=132)

        def set_transient(self, n):
            calls.append(n // MiB)
            self.transient = n

    ex = Ex()
    monkeypatch.setattr(KE, "installed", lambda: ex)
    monkeypatch.setattr(cf, "plan_need_bytes", C.plan)
    fit = cf.ChunkFit(16384, 64)
    fit._avail = 3000 * MiB
    fit.room(64, 90000)               # a prefill alone: the room is lent
    assert calls and calls[-1] > 0
    return fit, ex, calls


def test_decoding_gives_the_room_back_and_raises_nothing(monkeypatch):
    """RED on the WIP (UnboundLocalError 'want'); review delta review (A): ``decoding`` is the blanket give-back again, switch on or off
    -- the production decode facts come through decode_live (DECODE BALANCE on grows, handback_tick for a held room)."""
    for v in ("1", "0"):
        monkeypatch.setenv("FLLIPER_FORMHP_ROOM_HOLD_COST", v)
        fit, ex, calls = _rig(monkeypatch)
        fit.room(64, 90000, decoding=True)
        assert ex.transient == 0 and calls[-1] == 0


def test_the_balance_has_no_width_gain():
    """Review delta review (C) + review of 6f994ed2e (4): the width gain counted the fixed part twice -- gone, not only unused."""
    import inspect

    assert not hasattr(cf, "width_gain_ms") and "gain_ms" not in inspect.signature(cf.ChunkFit.room_balance).parameters

def test_ttl_said_exists_from_the_start():
    assert cf.ChunkFit(16384, 64)._ttl_said is False


def test_no_second_hold_rule_the_v1_linger_is_gone():
    import inspect

    assert not hasattr(cf, "room_keep_small_on")
    src = inspect.getsource(cf.ChunkFit.room)
    assert "room_keep_small_on" not in src and "decode_priced" not in src


# ------------------------------------------------------------------------------------------- FEATURE-EFFECT room-churn v2
@pytest.fixture
def _fe(monkeypatch):
    from flliper.srt import feature_effect as fe
    from flliper.srt import formhp_room_churn_effect as rc

    monkeypatch.setenv(rc.ENV, "1")
    monkeypatch.setenv("FLLIPER_FEATURE_EFFECT", "1")
    t = {"now": 1000.0}
    monkeypatch.setattr(fe, "_clock", lambda: t["now"])
    fe.reset_for_tests()
    rc.reset_for_tests()
    fe.tick()
    yield fe, rc, t
    fe.reset_for_tests()


def _line(fe, rc, t):
    t["now"] += fe.window_s() + 1.0
    lines = [ln for ln in fe.tick() if f"name={rc.NAME} " in ln]
    assert len(lines) == 1, lines
    return lines[0]


def test_room_churn_prices_each_pass_and_counts_changes_per_small_pass(_fe):
    """Review 86 (4): the metric is the room ms per PASS (230an: grow 150 + give-back 120 around one 64-row pass), the changes
    per small pass are their own field, a refused grow costs time but is no change."""
    fe, rc, t = _fe
    rc.note_change("grow", 150.0)
    rc.note_change("grow", 4.0, ok=False)      # a refused try: its ms counts, no change
    rc.note_pass(64)                           # pass 1: 154 ms, 1 change
    rc.note_change("giveback", 120.0)
    rc.note_change("grow", 160.0)
    rc.note_pass(128)                          # pass 2: 280 ms, 2 changes
    rc.note_pass(4096)                         # a long pass with no change: 0 ms, not in the small class
    ln = _line(fe, rc, t)
    assert "metric=room_ms_per_prefill_pass_on_the_scheduler_thread" in ln and "verdict=IMPL_GAP" in ln
    assert "passes=3 small_passes=2 changes_per_small_pass_mean=1.50" in ln
    assert "grows=2 givebacks=1 refused=1" in ln


def test_the_chunk_fit_hooks_feed_the_line(monkeypatch, _fe):
    fe, rc, t = _fe
    fit, ex, calls = _rig(monkeypatch)        # one lend landed through room()
    assert rc._PEND["changes"] == 1 and rc._PEND["ms"] >= 0.0
    fit.note_forward(7, 64)
    assert rc._PEND["changes"] == 0


# ------------------------------------------------------------------------------------------- 1103b (review of 6f994ed2e)
def test_1103b_the_cold_classes_are_disjoint(monkeypatch):
    """(2): a hold-after round is 'after' only -- it used to land in 'free' too and raise the no-lend baseline."""
    from flliper.srt import formhp_kv_elastic as KE

    monkeypatch.setattr(KE, "installed", lambda: None)
    monkeypatch.setitem(cf._HOLD_AFTER, "left", 2)
    for _ in range(3):
        cf.note_round_cold(500, decode=True)
    assert cf.DECODE_COLD["after"][1] == 2 and cf.DECODE_COLD["free"][1] == 1


def test_1103b_a_held_round_drops_the_prefill_forwards_of_the_lend():
    """(1): 10 decode rounds in a 1670-ms lend span that held 500 ms of prefill forwards -> 117 ms a round (was 167)."""
    fit = cf.ChunkFit(16384, 64)
    fit.clock = lambda: 100.0
    fit._note_lend(types.SimpleNamespace(ms=20.0, converted=0))
    cf.DECODE_COLD["lent"][1] += 10
    cf.note_prefill_round(1000, 500.0)               # a prefill forward while the room is lent
    hb = {"ms": 700.0, "ms_total": 1170.0, "t0": 100.5, "shrink_ms": 1.0, "fill_ms": 14.0, "lent_mib": 1831.0, "interrupted": False}
    fit._fold_handback(types.SimpleNamespace(last_handback=hb, room_copy=None))
    assert abs(fit.hold_round_ms - 117.0) < 1e-6


def test_1103b_the_fallback_of_the_hold_class_is_named():
    """(3): until the 'after' class holds DECODE_COLD_MIN_ROUNDS rounds the hold term is priced by decode_cold_frac -- the line says so."""
    txt = cf.decode_cold_text()
    assert "hold_cold_frac=" in txt and "fallback decode_cold_frac" in txt
