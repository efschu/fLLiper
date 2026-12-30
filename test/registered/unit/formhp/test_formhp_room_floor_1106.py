# SPDX-License-Identifier: Apache-2.0
"""§83 FORMHP-ROOM-FLOOR (plan-1106 item 3, step 1): a floor under the long-rest lend by the MEASURED decode price.

Evidence (boot 230ed): after the restart the prefix cache is empty, the long-rest room lends to the plan_lend ceiling
(12087 MiB), slots/layer fall 88-131 -> 12-24, card time ~100 ms for minutes 1-7. The lend now stops where the prefill gain still outweighs the decode's
measured extra cold price (same trade as §57 / decode_balance). Without measurements the ceiling stands as before.

Danger direction: the prefill too narrow (throughput collapses) -> the lend never drops below the old 0.25-of-arena cap, a free price keeps the ceiling,
a missing measurement keeps the ceiling; mutants below. CPU only, plain pytest, never -n."""

from __future__ import annotations

import logging
import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

from flliper.srt import feature_effect_lines as fel  # noqa: E402,F401
from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.srt import formhp_pdconc as pdc  # noqa: E402
from flliper.srt import formhp_room_floor as rf  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

MIB = 1 << 20


def _red(check, *args) -> None:
    with pytest.raises(AssertionError):
        check(*args)


class _Arena:
    slots_boot = 175

    def mapped(self, k):
        return int(k) * 127 * MIB  # arena 22225 MiB; ceiling 18891 MiB (85 %), old cap 5556 MiB (25 %)


class _Ex:
    def __init__(self, transient_mib=0):
        self.transient = int(transient_mib) * MIB
        self.k = 74
        self.arena = _Arena()
        self.room_owed = False
        self.sets = []
        self.room_wait = None

    def set_transient(self, n):
        self.transient = int(n)
        self.sets.append(int(n))
        return types.SimpleNamespace(ms=120.0, note="")

    def give_back_fit(self, want, budget):
        return max(int(want), int(self.transient) - max(0, int(budget)))


def _need(rows, *a, **k):
    """1.0 MiB per row: a 16384-row chunk lacks ~16 GiB, so the lend runs to the ceiling unless a floor stops it."""
    return int((1.0 * int(rows) + 200.0) * MIB)


@pytest.fixture(autouse=True)
def _world(monkeypatch, tmp_path):
    cf.LONGREST_EP.clear()
    cf.LONGREST_EP["on"] = False
    for k in list(cf.LONGREST_STATS):
        cf.LONGREST_STATS[k] = 0
    cf._FLOOR_LAST.clear()
    monkeypatch.setenv("FLLIPER_FORMHP_ROOM_PRICE_FILE", str(tmp_path / "room-price.json"))
    monkeypatch.delenv("FLLIPER_FORMHP_ROOM_FLOOR", raising=False)
    rf._POINTS.clear()
    rf._LOADED.clear()
    monkeypatch.setattr(cf, "WIDE_PASSES", [])
    monkeypatch.setattr(cf, "PREFILL_ROUNDS", [(t, 546.0 + 0.389 * t) for t in (64, 200, 500, 900, 1500, 2500, 4000, 6500)])
    monkeypatch.setattr(cf, "room_min_saved_chunks", lambda: 2)
    monkeypatch.setattr(cf, "effective_need_bytes", _need)
    monkeypatch.setattr(cf, "decode_cold_frac", lambda: 1.0)
    monkeypatch.setattr(pdc, "room_cap_bytes", lambda ex, decode_live, remaining, held: None)
    monkeypatch.setattr(pdc, "lend_time_factor", lambda remaining: 1.0)
    monkeypatch.delenv("FLLIPER_FORMHP_ROOM_LONGREST", raising=False)
    yield
    cf.LONGREST_EP.clear()
    cf.LONGREST_EP["on"] = False
    cf._FLOOR_LAST.clear()
    rf._POINTS.clear()
    rf._LOADED.clear()


def _fit(monkeypatch, transient_mib=0, avail_mib=146):
    ex = _Ex(transient_mib)
    monkeypatch.setattr(ke, "installed", lambda: ex)
    f = cf.ChunkFit(16384, 64)
    f._avail = avail_mib * MIB
    monkeypatch.setattr(f, "_room_ratchet_target", lambda t, r: t)
    return f, ex


def _key():
    return rf.key_of(_Arena().mapped(_Arena.slots_boot) // MIB)


def _points(*pts):
    rf._POINTS[_key()] = [(float(a), float(b), int(c)) for a, b, c in pts]
    rf._LOADED[_key()] = rf.store_path()


def _ceiling():
    return cf.room_ceiling_bytes(_Ex())


def _old():
    return int(cf.ROOM_MAX_ARENA_FRAC * _Arena().mapped(_Arena.slots_boot))


# ---------------------------------------------------------------------------------------------------------------------------------------------
# 1. the price curve: measured only, monotone, pessimistic beyond the deepest point
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_no_point_is_no_price():
    assert rf.extra_at([], 5000.0) is None


def test_curve_is_linear_through_the_origin_and_clamped():
    pts = [(10000.0, 0.5, 40)]
    assert rf.extra_at(pts, 0.0) == 0.0
    assert rf.extra_at(pts, 5000.0) == pytest.approx(0.25)
    assert rf.extra_at(pts, 10000.0) == pytest.approx(0.5)
    assert rf.extra_at([(10000.0, 5.0, 40)], 10000.0) == rf.EXTRA_MAX   # a share is bounded by the decode time it can take


def test_beyond_the_deepest_point_the_steepest_slope_continues():
    pts = [(4000.0, 0.04, 30), (8000.0, 0.40, 30)]   # slope 0.01/GiB-ish then 0.09 per 1000 MiB: the steep one goes on
    assert rf.extra_at(pts, 8000.0) == pytest.approx(0.40)
    assert rf.extra_at(pts, 9000.0) == pytest.approx(0.40 + 0.09 * 1.0)
    assert rf.extra_at(pts, 9000.0) > rf.extra_at(pts, 8000.0)


def test_a_deeper_lend_never_costs_less_pav():
    pts = [(4000.0, 0.30, 30), (8000.0, 0.10, 30)]   # noisy: the deeper point measured lower
    k = rf.extra_curve(pts)
    assert all(y1 >= y0 for (x0, y0), (x1, y1) in zip(k, k[1:])), k
    assert rf.extra_at(pts, 8000.0) == pytest.approx(0.20)   # pooled by the rounds


# ---------------------------------------------------------------------------------------------------------------------------------------------
# 2. the choice
# ---------------------------------------------------------------------------------------------------------------------------------------------
def _choose(pts, held=0, rem=22988, per_row=1.0, line=(546.0, 0.389), ceiling=18891 * MIB, old=5556 * MIB, tf=1.0):
    def width(lend):  # 1 MiB per row above 200 MiB, the chunk's page 64, at most 16384
        return int(max(64, min(16384, (int(lend) // MIB - 200) / per_row)) // 64 * 64)

    return rf.choose_cap(held=held, ceiling=ceiling, old=old, rem=rem, width_for_lend=width, line_for_width=lambda w: line, pts=pts,
                         time_factor=tf)


def test_without_points_the_ceiling_stands():
    ch = _choose([])
    assert not ch.decided and ch.cap == 18891 * MIB and "not measured" in ch.reason


def test_without_a_line_the_ceiling_stands():
    ch = rf.choose_cap(held=0, ceiling=18891 * MIB, old=5556 * MIB, rem=22988, width_for_lend=lambda l: 4096, line_for_width=lambda w: None,
                       pts=[(10000.0, 0.5, 40)])
    assert not ch.decided and ch.cap == 18891 * MIB and "line not measured" in ch.reason


def test_a_free_decode_keeps_the_ceiling():
    ch = _choose([(10000.0, 0.0, 40)])
    assert ch.decided and ch.cap == 18891 * MIB and ch.price_ms == 0.0


def test_an_expensive_decode_stops_the_lend_above_the_old_cap_but_never_below_it():
    ch = _choose([(10000.0, 1.0, 40)])   # a 10 GiB lend costs the whole decode: the cheapest lend is the narrowest allowed
    assert ch.decided and ch.cap == 5556 * MIB, ch.cap // MIB
    assert ch.cap >= 5556 * MIB


def test_a_mid_price_lands_between_and_a_dearer_price_never_lends_more():
    caps = []
    for extra in (0.0, 0.05, 0.15, 0.4, 1.0):
        ch = _choose([(10000.0, extra, 40)])
        caps.append(ch.cap)
        assert 5556 * MIB <= ch.cap <= 18891 * MIB
    assert caps == sorted(caps, reverse=True), [c // MIB for c in caps]
    assert caps[0] == 18891 * MIB and caps[-1] == 5556 * MIB and len(set(caps)) >= 3, [c // MIB for c in caps]


def test_the_reason_names_gain_price_and_the_ceiling_alternative():
    ch = _choose([(10000.0, 0.15, 40)])
    assert "priced:" in ch.reason and "gain" in ch.reason and "ceiling" in ch.reason and ch.gain_ms >= 0.0 and ch.price_ms >= 0.0
    assert ch.total_ms <= ch.prefill_ceiling_ms + ch.price_ceiling_ms + 1e-6   # never worse than the ceiling by its own model


def test_a_held_room_is_never_cut_below_what_is_held():
    ch = _choose([(5000.0, 1.0, 40)], held=9000 * MIB)
    assert ch.cap >= 9000 * MIB


def test_slots_for_lend_is_the_level_the_lend_leaves():
    a = _Arena()
    assert rf.slots_for_lend(a, 0) == 175
    assert rf.slots_for_lend(a, 127 * 10 * MIB) == 165
    assert rf.slots_for_lend(a, 18891 * MIB) == 175 - 148   # freed(27) = 148 x 127 = 18796 <= 18891 < 149 x 127
    assert rf.slots_for_lend(a, 10 ** 15) == 1


# ---------------------------------------------------------------------------------------------------------------------------------------------
# 3. the store: points survive a restart, thin windows are no points
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_points_persist_across_a_restart(tmp_path):
    p = str(tmp_path / "x.json")
    assert rf.record("arena22016MiB", 9000.0, 0.31, 120, path=p)
    assert rf.record("arena22016MiB", 4000.0, 0.05, 60, path=p)
    rf._POINTS.clear()
    rf._LOADED.clear()
    got = rf.points("arena22016MiB", p)
    assert [(a, round(b, 2), c) for a, b, c in got] == [(9000.0, 0.31, 120), (4000.0, 0.05, 60)]
    assert rf.points("arena999MiB", p) == []   # another arena geometry has its own curve


def test_a_thin_window_is_no_point(tmp_path):
    p = str(tmp_path / "x.json")
    assert not rf.record("k", 9000.0, 0.31, rf.MIN_EPISODE_ROUNDS - 1, path=p)
    assert not os.path.exists(p)


def test_the_store_keeps_the_newest(tmp_path):
    p = str(tmp_path / "x.json")
    for i in range(rf.POINTS_KEEP + 5):
        rf.record("k", 1000.0 + i, 0.1, 30, path=p)
    rf._POINTS.clear()
    rf._LOADED.clear()
    got = rf.points("k", p)
    assert len(got) == rf.POINTS_KEEP and got[-1][0] == 1000.0 + rf.POINTS_KEEP + 4


# ---------------------------------------------------------------------------------------------------------------------------------------------
# 4. in the room: decode live + measured price = a cut lend with its line; every missing piece = the ceiling
# ---------------------------------------------------------------------------------------------------------------------------------------------
def _long_rest(monkeypatch, decode_live=True):
    f, ex = _fit(monkeypatch)
    f.room(64, 22988, decode_live=decode_live, long_queued=False, long_rest=22988)
    return f, ex


def test_in_the_room_a_measured_price_cuts_the_lend_and_logs_the_floor(monkeypatch, caplog):
    _points((10000, 0.4, 60))
    with caplog.at_level(logging.INFO, logger=cf.logger.name):
        f, ex = _long_rest(monkeypatch)
    assert _old() <= ex.transient < _ceiling(), (ex.transient // MIB, _old() // MIB, _ceiling() // MIB)
    assert "FORMHP-ROOM-FLOOR floor_slots_per_layer=" in caplog.text and "reason=priced:" in caplog.text and "gain=" in caplog.text
    assert "price=" in caplog.text and "decided=1" in caplog.text
    assert "decode-price floor" in f.last_room_cap[1] and f.last_room_cap[0] < _ceiling()
    assert f._floor_memo[1].cap >= ex.transient


def test_in_the_room_no_point_keeps_the_ceiling_lend(monkeypatch):
    f, ex = _long_rest(monkeypatch)
    assert ex.transient == cf.room_ceiling_bytes(ex) or ex.transient >= int(0.8 * _ceiling()), ex.transient // MIB
    assert "Basalt plan_lend ceiling" in f.last_room_cap[1]


def test_in_the_room_no_decode_seats_no_price_no_floor(monkeypatch):
    _points((10000, 1.0, 60))
    f, ex = _long_rest(monkeypatch, decode_live=False)
    assert ex.transient >= int(0.8 * _ceiling()) and "Basalt plan_lend ceiling" in f.last_room_cap[1]
    assert getattr(f, "_floor_memo", None) is None


def test_in_the_room_switch_off_is_the_ceiling(monkeypatch):
    _points((10000, 1.0, 60))
    monkeypatch.setenv("FLLIPER_FORMHP_ROOM_FLOOR", "0")
    f, ex = _long_rest(monkeypatch)
    assert ex.transient >= int(0.8 * _ceiling())


def test_the_floor_is_decided_once_per_episode_not_per_pass(monkeypatch, caplog):
    _points((10000, 0.4, 60))
    with caplog.at_level(logging.INFO, logger=cf.logger.name):
        f, ex = _long_rest(monkeypatch)
        held = ex.transient
        f.sample = (8192, 3000 * MIB)
        f._avail = held + 2000 * MIB
        f.room(16384, 6589, decode_live=True, long_queued=False, long_rest=6589)
    assert caplog.text.count("FORMHP-ROOM-FLOOR floor_slots_per_layer=") <= 2, caplog.text.count("FORMHP-ROOM-FLOOR floor_slots_per_layer=")


# ---------------------------------------------------------------------------------------------------------------------------------------------
# 5. the episode end learns the point and compares prediction with measurement
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_episode_end_books_a_price_point_at_the_mean_lend(monkeypatch):
    ex = _Ex(8000)
    monkeypatch.setattr(ke, "installed", lambda: ex)
    monkeypatch.setattr(ke, "room_in_use", lambda e: True)
    monkeypatch.setattr(cf, "DECODE_COLD", {k: list(v) for k, v in cf.DECODE_COLD.items()})   # restored after the test (module state)
    cf.DECODE_COLD["free"][:] = [500.0, 100]
    cf.LONGREST_EP.clear()
    cf.LONGREST_EP.update({"on": True, "free0": 500.0, "lent0": 0.0, "dec_rounds": 0, "dec_cold": 0})
    for i in range(40):
        ex.transient = (6000 if i < 20 else 10000) * MIB
        cf.note_round_cold(750, decode=True)   # 750 vs 500 free = +50 %
    ep = dict(cf.LONGREST_EP)
    assert ep["dec_rounds"] == 40 and ep["dec_lent_sum"] == (20 * 6000 + 20 * 10000) * MIB
    txt = cf._floor_episode_end(ep, 40, 0.5)
    assert "point kept (mean lent 8000 MiB, extra 0.50, 40 rounds" in txt, txt
    assert rf.points(_key())[-1][:2] == (8000.0, 0.5)


def test_episode_end_without_free_cold_is_no_point(monkeypatch):
    monkeypatch.setattr(ke, "installed", lambda: _Ex())
    txt = cf._floor_episode_end({"dec_lent_sum": 0}, 0, None)
    assert "no point" in txt and rf.points(_key()) == []


# ---------------------------------------------------------------------------------------------------------------------------------------------
# 6. mutants (danger: prefill too narrow, an optimistic extrapolation, a price that is ignored)
# ---------------------------------------------------------------------------------------------------------------------------------------------
def _check_never_below_the_old_cap_and_ceiling_when_free():
    assert _choose([(10000.0, 1.0, 40)]).cap == 5556 * MIB
    assert _choose([(10000.0, 0.0, 40)]).cap == 18891 * MIB


def test_danger_never_narrower_than_the_old_cap():
    _check_never_below_the_old_cap_and_ceiling_when_free()


def test_danger_mutant_no_old_cap_floor_goes_red(monkeypatch):
    orig = rf.choose_cap
    monkeypatch.setattr(rf, "choose_cap", lambda **kw: orig(**dict(kw, old=0, held=0)))
    _red(_check_never_below_the_old_cap_and_ceiling_when_free)


def _check_pessimistic_extrapolation():
    pts = [(4000.0, 0.04, 30), (8000.0, 0.40, 30)]
    assert rf.extra_at(pts, 12000.0) > 0.40


def test_danger_pessimistic_extrapolation():
    _check_pessimistic_extrapolation()


def test_danger_mutant_flat_extrapolation_goes_red(monkeypatch):
    orig = rf.extra_at
    monkeypatch.setattr(rf, "extra_at", lambda pts, x: orig(pts, min(float(x), max(p[0] for p in pts))))
    _red(_check_pessimistic_extrapolation)


def _check_price_cuts_the_lend():
    assert _choose([(10000.0, 0.4, 40)]).cap < 18891 * MIB


def test_danger_price_cuts_the_lend():
    _check_price_cuts_the_lend()


def test_danger_mutant_price_ignored_goes_red(monkeypatch):
    monkeypatch.setattr(rf, "extra_at", lambda pts, x: 0.0)
    _red(_check_price_cuts_the_lend)


def test_danger_mutant_the_room_ignores_the_floor_goes_red(monkeypatch):
    def check():
        _points((10000, 0.4, 60))
        f, ex = _long_rest(monkeypatch)
        assert ex.transient < 12000 * MIB   # the price (0.4 at 10 GiB) lands the lend near 6 GiB; the unfloored lend is the chunk's lack, ~16 GiB

    monkeypatch.setattr(cf.ChunkFit, "_room_floor_cap", lambda self, *a, **k: None)
    _red(check)
