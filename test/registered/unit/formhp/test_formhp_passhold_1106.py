"""formhp-passhold-1106: the room the small agent passes lend stays held over consecutive passes beside decoding seats.

Finding: a small pass (median 211 tokens on an 85k cached prefix) paid grow 91 ms and a give-back on the scheduler thread,
because the Paket-S break-even (gap EMA 5-12 s against a 0.5-0.7 s window) gave the room back after every pass. The hold is released only when the decode
needs the space (named: kv-stage / near-oom / no-passes / decode-idle), each counted."""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import test_formhp_handback_1027 as HB  # noqa: E402

from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

MIB = 1 << 20
GAP_MS = 5000.0   # 230dy: agent passes 3-12 s apart, far over the Paket-S window


@pytest.fixture(autouse=True)
def _reset():
    for k in ("holds", "kept_decisions", "passes_served", "passes_regrow", "passes_unheld"):
        cf.ROOM_PASSHOLD[k] = 0
    for k in ("kept_mib", "hold_ms", "partial_mib", "grow_ms_regrow", "grow_ms_unheld", "decide_us"):
        cf.ROOM_PASSHOLD[k] = 0.0
    cf.ROOM_PASSHOLD["released"] = {}
    cf.ROOM_PASSHOLD["decides"] = 0
    cf.ROOM_PASSHOLD["said_t"] = -1e9
    cf.ROOM_PASSHOLD["declined_cost"] = 0
    saved = ({k: list(v) for k, v in cf.DECODE_COLD.items()}, {k: list(v) for k, v in cf.DECODE_DOOR.items()})
    cf.PASSHOLD_ON["on"] = False
    yield
    for k, v in saved[0].items():
        cf.DECODE_COLD[k][:] = v
    for k, v in saved[1].items():
        cf.DECODE_DOOR[k][:] = v
    cf.PASSHOLD_ON["on"] = False


def _cadence(f, small_mib=1500, gaps=(GAP_MS,) * 3, frac=0.01, grow_ms=91.0):
    """The small passes' lends, the measured cadence AND both measured sides of the trade a hold needs (the Paket-S break-even itself says 'give back':
    5 s gaps). Default trade: the decode's extra cold share 1 % (5 s gap -> 50 ms) against 91 ms of grow a served pass saves."""
    f._ph_gaps = list(gaps)
    f._ph_small = [small_mib * MIB]
    cf.DECODE_COLD["free"][:] = [500.0, 64]
    cf.DECODE_COLD["lent"][:] = [500.0 * (1.0 + frac), 64]
    cf.ROOM_PASSHOLD["passes_unheld"] = 5
    cf.ROOM_PASSHOLD["grow_ms_unheld"] = 5 * float(grow_ms)


def test_the_break_even_alone_gives_back_the_room_after_a_pass(monkeypatch):
    f, ex = HB._held(monkeypatch)
    f._s_gap_ms, f._s_gaps = GAP_MS, 3
    f.room(16384, 0, decode_live=True, long_queued=False)
    assert ex.transient < 2000 * MIB   # the 230dy behaviour: back after every pass


def test_the_small_passes_room_stays_over_consecutive_passes(monkeypatch):
    f, ex = HB._held(monkeypatch)
    _cadence(f, small_mib=2000)
    for i in range(4):   # four prefill-done decisions in a row (every round tick asks), each inside the idle bound
        f.clock = lambda i=i: f._ph_idle_t0 + 1.0 if f._ph_idle_t0 is not None else 1e6
        f.room(16384, 0, decode_live=True, long_queued=False)
        assert ex.transient == 2000 * MIB
    assert int(cf.ROOM_PASSHOLD["holds"]) == 1 and int(cf.ROOM_PASSHOLD["kept_decisions"]) == 4
    # a pass arrives: the gap is measured, the pass is served against the hold
    f._ph_pass(f.clock(), ex.transient)
    assert f._ph_pass_held is True and len(f._ph_gaps) == 4
    f.last_room_grow = False
    f.passhold_pass_done(192, 0.0)
    assert int(cf.ROOM_PASSHOLD["passes_served"]) == 1


def test_a_pass_that_grew_inside_the_hold_is_counted_apart(monkeypatch):
    f, ex = HB._held(monkeypatch)
    _cadence(f, small_mib=2000)
    f.room(16384, 0, decode_live=True, long_queued=False)
    f._ph_pass(f.clock(), ex.transient)
    f.last_room_grow = True
    f.passhold_pass_done(192, 40.0)
    assert int(cf.ROOM_PASSHOLD["passes_regrow"]) == 1 and cf.ROOM_PASSHOLD["grow_ms_regrow"] == pytest.approx(40.0)
    f._ph_t0 = None   # no hold: the unheld baseline
    n0, g0 = int(cf.ROOM_PASSHOLD["passes_unheld"]), float(cf.ROOM_PASSHOLD["grow_ms_unheld"])
    f._ph_pass(f.clock(), 0)
    f.last_room_grow = True
    f.passhold_pass_done(192, 90.0)
    assert int(cf.ROOM_PASSHOLD["passes_unheld"]) == n0 + 1 and cf.ROOM_PASSHOLD["grow_ms_unheld"] == pytest.approx(g0 + 90.0)


def test_only_the_surplus_above_the_small_passes_lend_goes_back(monkeypatch):
    f, ex = HB._held(monkeypatch)     # 2000 MiB held, the small passes lent 800
    _cadence(f, small_mib=800)
    f.room(16384, 0, decode_live=True, long_queued=False)
    assert 800 * MIB <= ex.transient < 2000 * MIB, ex.transient // MIB
    assert cf.ROOM_PASSHOLD["partial_mib"] > 0


def _released(monkeypatch, reason, mutate, pays=True):
    f, ex = HB._held(monkeypatch)
    _cadence(f, small_mib=2000)
    f.room(16384, 0, decode_live=True, long_queued=False)
    assert ex.transient == 2000 * MIB and f._ph_t0 is not None
    mutate(f, ex)
    f.room(16384, 0, decode_live=True, long_queued=False)
    if pays:   # (near-OOM: the card has nothing to pay the rows back with -- the release is the hold's end, the give-back waits for the card)
        assert ex.transient < 2000 * MIB, ex.transient // MIB
    assert cf.ROOM_PASSHOLD["released"].get(reason) == 1, cf.ROOM_PASSHOLD["released"]
    assert f._ph_t0 is None


def test_release_when_the_passes_are_no_longer_consecutive(monkeypatch):
    def late(f, ex):
        f.clock = lambda: f._ph_idle_t0 + (cf.PASSHOLD_GAP_MULT * GAP_MS / 1000.0) + 1.0   # past 3 x the median gap
    _released(monkeypatch, "no-passes", late)


def test_release_when_a_kv_grow_was_refused_beside_the_lent_room(monkeypatch):
    def kv(f, ex):
        ex.counters["kv_blocked_by_room"] = 1
    _released(monkeypatch, "kv-stage", kv)


def test_release_near_oom(monkeypatch):
    torch = pytest.importorskip("torch")

    def oom(f, ex):
        f._ph_probe_t = -1e9
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(cf, "_driver_free", lambda t: (100 * MIB, 32 * 1024 * MIB))
    _released(monkeypatch, "near-oom", oom, pays=False)


def test_release_when_no_decode_is_live_any_more(monkeypatch):
    f, ex = HB._held(monkeypatch)
    _cadence(f, small_mib=2000)
    f.room(16384, 0, decode_live=True, long_queued=False)
    assert f._ph_t0 is not None
    f.room(16384, 0, decode_live=False, long_queued=False)
    assert cf.ROOM_PASSHOLD["released"].get("decode-idle") == 1 and f._ph_t0 is None


def test_no_hold_before_the_cadence_and_the_small_lends_are_measured(monkeypatch):
    f, ex = HB._held(monkeypatch)
    f._ph_small = [2000 * MIB]
    f._ph_gaps = [GAP_MS, GAP_MS]    # two gaps: not measured yet
    f.room(16384, 0, decode_live=True, long_queued=False)
    assert ex.transient < 2000 * MIB
    f, ex = HB._held(monkeypatch)
    f._ph_gaps = [GAP_MS] * 3        # no small pass ever lent
    f.room(16384, 0, decode_live=True, long_queued=False)
    assert ex.transient < 2000 * MIB


def test_switch_off_gives_back(monkeypatch):
    monkeypatch.setattr(cf, "room_passhold_on", lambda: False)
    f, ex = HB._held(monkeypatch)
    _cadence(f, small_mib=2000)
    f.room(16384, 0, decode_live=True, long_queued=False)
    assert ex.transient < 2000 * MIB


def test_danger_a_hold_forever_mutant_goes_red(monkeypatch):
    """Danger: a room held through an idle phase (no passes any more). The mutant that never releases on the idle bound fails the release test."""
    real = cf.ChunkFit._pass_hold

    def forever(self, now, held, want, ex):
        self._ph_idle_t0 = float(now)    # the idle clock never runs out
        return real(self, now, held, want, ex)

    monkeypatch.setattr(cf.ChunkFit, "_pass_hold", forever)
    with pytest.raises(AssertionError):
        test_release_when_the_passes_are_no_longer_consecutive(monkeypatch)


def test_the_standing_line_names_the_counters(monkeypatch, caplog):
    import logging

    f, ex = HB._held(monkeypatch)
    _cadence(f, small_mib=2000)
    with caplog.at_level(logging.INFO, logger=cf.logger.name):
        f.room(16384, 0, decode_live=True, long_queued=False)
    txt = " ".join(r.getMessage() for r in caplog.records)
    assert "FORMHP-ROOM-PASSHOLD HOLD ON" in txt and "passes_served=" in txt and "released=" in txt and "kv-stage / near-oom / no-passes" in txt


def test_no_hold_until_both_sides_are_measured(monkeypatch):
    f, ex = HB._held(monkeypatch)
    _cadence(f, small_mib=2000)
    cf.DECODE_COLD["lent"][:] = [0.0, 0]          # the decode's cold share with the room lent is not measured
    f.room(16384, 0, decode_live=True, long_queued=False)
    assert ex.transient < 2000 * MIB and int(cf.ROOM_PASSHOLD["holds"]) == 0
    f, ex = HB._held(monkeypatch)
    _cadence(f, small_mib=2000)
    cf.ROOM_PASSHOLD["passes_unheld"] = 2         # the grow ms per unheld pass: too few passes
    f.room(16384, 0, decode_live=True, long_queued=False)
    assert ex.transient < 2000 * MIB and int(cf.ROOM_PASSHOLD["holds"]) == 0


def test_a_hold_whose_measured_decode_price_exceeds_the_gain_does_not_start(monkeypatch):
    """The danger direction (230ea/kartenzeit-bs6: the room is host expert slots; held beside the decode they cost cold experts): 32 % extra
    cold over a 5 s gap = 1.6 s against 91 ms of grow saved per pass -> declined, counted, named."""
    f, ex = HB._held(monkeypatch)
    _cadence(f, small_mib=2000, frac=0.32)
    f.room(16384, 0, decode_live=True, long_queued=False)
    assert ex.transient < 2000 * MIB and int(cf.ROOM_PASSHOLD["holds"]) == 0 and int(cf.ROOM_PASSHOLD["declined_cost"]) >= 1


def test_a_running_hold_is_released_when_the_price_overtakes_the_gain(monkeypatch):
    def pricey(f, ex):
        cf.DECODE_COLD["held"][:] = [500.0 * 1.5, 64]   # the rounds of THIS hold measure +50 % cold
        f.clock = lambda: f._ph_t0 + 2.0                 # 2 s held with no served pass: price 1000 ms > gain 0
    _released(monkeypatch, "decode-cost", pricey)


def test_a_hold_that_served_enough_passes_stays(monkeypatch):
    f, ex = HB._held(monkeypatch)
    _cadence(f, small_mib=2000)
    f.room(16384, 0, decode_live=True, long_queued=False)
    assert f._ph_t0 is not None
    cf.ROOM_PASSHOLD["passes_served"] = int(cf.ROOM_PASSHOLD["passes_served"]) + 3   # 3 x 91 ms saved
    cf.DECODE_COLD["held"][:] = [500.0 * 1.05, 64]                                    # +5 % cold over 2 s = 100 ms < 273 ms
    f.clock = lambda: f._ph_t0 + 2.0
    f._ph_idle_t0 = f.clock() - 1.0
    f.room(16384, 0, decode_live=True, long_queued=False)
    assert ex.transient == 2000 * MIB and f._ph_t0 is not None


def test_held_rounds_are_booked_apart_and_the_line_names_cold_and_door_held_against_free(monkeypatch, caplog):
    import logging

    f, ex = HB._held(monkeypatch)
    _cadence(f, small_mib=2000)
    with caplog.at_level(logging.INFO, logger=cf.logger.name):
        f.room(16384, 0, decode_live=True, long_queued=False)
    assert cf.PASSHOLD_ON["on"] is True
    monkeypatch.setattr("flliper.srt.formhp_kv_elastic.room_in_use", lambda e: True)
    cf.DECODE_COLD["held"][:] = [0.0, 0]
    cf.note_round_cold(640, decode=True)
    cf.note_round_door(3.5)
    assert cf.DECODE_COLD["held"][1] == 1 and cf.DECODE_COLD["held"][0] == 640.0 and cf.DECODE_DOOR["held"][0] == 3.5
    with caplog.at_level(logging.INFO, logger=cf.logger.name):
        f._ph_say(f.clock(), force=True)
    txt = " ".join(r.getMessage() for r in caplog.records[-1:])
    assert "cold/round held=640(n=1)" in txt and "door_wait ms/round held=3.50" in txt and "decode-cost" in txt


def test_the_decision_costs_microseconds(monkeypatch):
    f, ex = HB._held(monkeypatch)
    _cadence(f, small_mib=2000)
    d0, n0 = float(cf.ROOM_PASSHOLD["decide_us"]), int(cf.ROOM_PASSHOLD["decides"])
    for _ in range(200):
        f._pass_hold(f.clock(), 2000 * MIB, 0, ex)
    per = (float(cf.ROOM_PASSHOLD["decide_us"]) - d0) / (int(cf.ROOM_PASSHOLD["decides"]) - n0)
    assert per < 200.0, per


# -- review s51-s54 M4 / L1 / L2 ------------------------------------------------------------------------------------------------------------
def test_m4_a_kv_refusal_from_before_the_first_hold_does_not_end_it_at_once(monkeypatch):
    f, ex = HB._held(monkeypatch)
    _cadence(f, small_mib=2000)
    ex.counters["kv_blocked_by_room"] = 5            # a boot with history: refusals long before this hold
    f.room(16384, 0, decode_live=True, long_queued=False)
    assert ex.transient == 2000 * MIB and f._ph_t0 is not None and not cf.ROOM_PASSHOLD["released"].get("kv-stage")
    ex.counters["kv_blocked_by_room"] = 6            # a NEW refusal beside the hold ends it
    f.room(16384, 0, decode_live=True, long_queued=False)
    assert cf.ROOM_PASSHOLD["released"].get("kv-stage") == 1


def test_m4_the_zero_baseline_mutant_goes_red(monkeypatch):
    real = cf.ChunkFit._pass_hold

    def zero_base(self, now, held, want, ex):
        self._ph_kv_init = True                      # the old behaviour: the baseline stays 0
        return real(self, now, held, want, ex)

    monkeypatch.setattr(cf.ChunkFit, "_pass_hold", zero_base)
    with pytest.raises(AssertionError):
        test_m4_a_kv_refusal_from_before_the_first_hold_does_not_end_it_at_once(monkeypatch)


def test_l1_an_unreadable_driver_is_named_once_and_counted(monkeypatch, caplog):
    import logging

    torch = pytest.importorskip("torch")
    f, ex = HB._held(monkeypatch)
    _cadence(f, small_mib=2000)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    def boom(t):
        raise RuntimeError("no driver")

    monkeypatch.setattr(cf, "_driver_free", boom)
    f._ph_probe_t = -1e9
    with caplog.at_level(logging.WARNING, logger=cf.logger.name):
        f.room(16384, 0, decode_live=True, long_queued=False)
        f._ph_probe_t = -1e9
        f.room(16384, 0, decode_live=True, long_queued=False)
    assert sum("near-OOM probe could not read the driver" in r.getMessage() for r in caplog.records) == 1
    assert int(cf.ROOM_PASSHOLD.get("probe_err", 0)) >= 2
    assert ex.transient == 2000 * MIB            # no release for a failing probe, but it is named and counted


def test_l3_the_zc_batch_gate_names_a_failing_guard_once(monkeypatch, caplog):
    import logging

    from flliper.srt import formhp_capture_gate as cg
    from flliper.srt.layers.moe import formhp_zc as zc

    monkeypatch.setattr(cg, "gate_on", lambda: (_ for _ in ()).throw(RuntimeError("gate broken")))
    zc._BATCH_GATE_ERR.clear()
    with caplog.at_level(logging.WARNING, logger=zc.logger.name):
        with zc._batch_gate("a"):
            pass
        with zc._batch_gate("b"):
            pass
    assert sum("capture-gate guard of a rewrite batch" in r.getMessage() for r in caplog.records) == 1 and zc._BATCH_GATE_ERR["n"] == 2
