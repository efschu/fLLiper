# SPDX-License-Identifier: Apache-2.0
"""formhp-roomoom-1110 (CPU only): the OOM of the 5090 in the running boot (7xc4d d15fc67a6), and a room of 5 GB that is there within milliseconds.

Boot facts (boot_weg2_dkrnfnvfp4bbar1sw311100834_d15fc67a69_1110_083441.D.log, TP0):
  driver-free 1623 MiB -> 53 MiB (CHUNK-FIT "avail=512 MiB (free 53 + cache 2470 - graph-private 1058)", the cache on other streams / in fragments);
  pass_start need=3194 rows=5568 frei=512 -> grant room 0->4515 (5 slots of 903 MiB), victims 395 "moving to free partner places over the lane" -> ElasticRefused;
  "Pass wartet ... 0 von 1163 ms" "schmaler Pass ... Obergrenze 1163 ms überschritten": the 64-row pass (need 585 MiB) ran with avail=0 MiB, driver-free 27 MiB ->
  OutOfMemoryError in the forward (tried 108 MiB, 87.75 MiB free), the scheduler dead; before it L3-STATE-FINITE's optional 64 MiB check had OOMed at 27.75 MiB free.
Fixes: (1) a grant never counts on more FREE than the driver's live free (mem_get_info at the event) less the hard floor; the narrow pass that does not fit is held (bounded) and
never run into the OOM; (2) a ROOM grow's victims are discarded to their existing copy at once (``FLLIPER_FORMHP_ROOM_DISCARD``), the lane wait is lifted; (3) ROOM-GRANTED span;
(c) the optional L3-STATE-FINITE scratch arms only beside the near-OOM floor. Mutants: each assertion group is run against the broken variant and must be red.
"""
from __future__ import annotations

import os
import random
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import test_formhp_growlane_1107 as G  # noqa: E402  (the elastic stub + the autouse fixture's world)
from flliper.srt import formhp_kv_elastic as KE  # noqa: E402
from flliper.srt import formhp_scheduler_hooks as hooks  # noqa: E402
from flliper.srt import formhp_vram_haus as vh  # noqa: E402
from flliper.srt.mem_cache import state_finite as sf  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_clean = G._clean  # the fixture (autouse in the growlane file) is imported by name so pytest applies it here
SLOT = 903.0


class _Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


@pytest.fixture(autouse=True)
def _roomoom_clean(monkeypatch, _clean):
    for e in ("FLLIPER_FORMHP_ROOM_DISCARD", "FLLIPER_FORMHP_VRAMHAUS_PHYS_HOLD_MS", "FLLIPER_FORMHP_STATE_FINITE_VRAM_GUARD", "FLLIPER_FORMHP_LEND_NOCPU"):
        monkeypatch.delenv(e, raising=False)
    vh.reset_for_tests()
    yield
    vh.reset_for_tests()
    hooks.HAUS_HOLD["active"] = False


def _acct(*, avail, live, experts=10725.0, clock=None):
    """The 5090's account at the planning event: avail = CHUNK-FIT's figure, live = the driver's free bytes read at the event."""
    s = vh._LineSink()
    s.keep_lines = 200
    c = clock or _Clock()
    a = vh.Haushalt(0, 32607, plan_line_mib=1024.0, hard_floor_mib=400.0, clock=c, sink=s)
    a.measure(free_mib=avail, live_free_mib=live, owners={vh.ROOM: 0.0, vh.EXPERTS: experts, vh.POOL: 0.0}, slot_mib=SLOT, room_ceiling_mib=11501.0,
              partner_free_places=2000)
    return a, c, s


# ---------------------------------------------------------------------------------------------------- (1) the grant never counts on more free than live - floor
def _t_replay_grant(mod=vh):
    """T1: the 7xc4d case (need 3194, avail 512, victims 395 not landed): the grant 0 -> 4515 (5 slots) is the household's own sizing, and what it counts as FREE never exceeds the
    driver's live free less the floor."""
    a, _c, _s = _acct(avail=512.0, live=53.0)
    g = a.pass_start(mod.Ask("chunk-room", 3194.0, rows=5568))
    assert g.room_target_mib == pytest.approx(5 * SLOT) and g.lend_slots == 5 and g.to_partner == 5, g
    assert g.from_free_mib <= max(0.0, 53.0 - 400.0) + 1e-6, g


def _t_cap_binds():
    """T2: avail 2400 (driver-free 53 + cache) with the plan line 1024: the free part would be 1376 MiB; the live driver-free 53 MiB carries none of it -> the lend covers the
    whole need (a bigger room; the experts free it), the line names the cap."""
    a, _c, _s = _acct(avail=2400.0, live=53.0)
    g = a.pass_start(vh.Ask("chunk-room", 3194.0, rows=5568))
    assert g.from_free_mib == 0.0, g
    assert "live driver-free 53 MiB" in g.reason and "caps the free part" in g.reason, g.reason
    assert g.room_target_mib >= 3194.0, g       # nothing counted on the cache: the room covers the need


def _t_cap_property():
    """T3 (property): for any (avail, live) the free part a grant counts is <= max(0, live - hard floor)."""
    rng = random.Random(1110)
    for _ in range(300):
        avail = rng.uniform(0.0, 12000.0)
        live = rng.uniform(0.0, 12000.0)
        need = rng.uniform(100.0, 9000.0)
        a, _c, _s = _acct(avail=avail, live=live)
        g = a.pass_start(vh.Ask("chunk-room", need, rows=1024))
        assert g.from_free_mib <= max(0.0, live - 400.0) + 1e-6, (avail, live, need, g)


def test_replay_7xc4d_grant_counts_no_free_beyond_the_driver():
    _t_replay_grant()


def test_the_cap_binds_when_the_cache_is_not_free_vram():
    _t_cap_binds()


def test_property_the_free_part_never_exceeds_live_free_minus_floor():
    _t_cap_property()


def test_unread_live_free_means_no_cap_the_grant_as_before():
    a, _c, _s = _acct(avail=2400.0, live=None)
    g = a.pass_start(vh.Ask("chunk-room", 3194.0, rows=5568))
    assert g.from_free_mib == pytest.approx(2400.0 - 1024.0), g


def test_mutant_live_cap_removed_is_red(monkeypatch):
    """Mutant "map beyond the live free": the cap off (the live reading ignored) -> T2 / T3 must fail."""
    orig = vh.Haushalt.measure

    def blind(self, *a, **kw):
        kw.pop("live_free_mib", None)
        return orig(self, *a, **kw)

    monkeypatch.setattr(vh.Haushalt, "measure", blind)
    for t in (_t_cap_binds, _t_cap_property):
        with pytest.raises(AssertionError):
            t()


# ---------------------------------------------------------------------------------------------------- the physical line: a pass that does not fit is held, never run
def test_physical_fit_the_7xc4d_numbers_and_a_healthy_card():
    ok, why = vh.physical_fit(0.0, 585.0, 27.0)
    assert not ok and "avail 0 MiB < the pass's price 585 MiB" in why
    assert vh.physical_fit(1024.0, 598.0, 1623.0) == (True, "fits")
    assert vh.physical_fit(585.0, 585.0, None)[0] is True                        # exactly the price, driver read not available: fits
    assert vh.physical_fit(600.0, 585.0, 30.0)[0] is False                       # driver-free under the floor and no 400 MiB beside the price
    assert vh.physical_fit(1100.0, 585.0, 30.0)[0] is True                       # the cache carries the pass AND leaves the floor: runs


def _victims_haus():
    s = vh._LineSink()
    s.keep_lines = 200
    clk = _Clock()
    h = vh.Haushalt(0, 32607, plan_line_mib=1024.0, hard_floor_mib=400.0, clock=clk, sink=s)
    h.measure(free_mib=0.0, live_free_mib=27.0, owners={vh.ROOM: 0.0, vh.EXPERTS: 10725.0}, slot_mib=SLOT, room_ceiling_mib=11501.0, partner_free_places=2000, move_ms_per_slot=2.22)
    h.wait_spans["victims"] = [1163.0] * 4
    for _ in range(vh.WAIT_MIN_SAMPLES):
        h.note_prefill_pass(64, 70.0)
    return h, clk


def _t_phys_hold():
    """T4: the wait's bound (1163 ms) is over -> the old answer was "schmaler Pass" (the OOM). With the narrow pass not fitting, the pass is held until the physical bound; past it
    it runs (a hold never stops the prefill for good)."""
    h, clk = _victims_haus()
    short = vh.physical_fit(0.0, 585.0, 27.0)[1]
    w0, _b0, _why0 = h.room_refused("victims", True, rest_rows=5509, victims=395, phys_short=short)
    assert w0
    clk.t += 1.34                                   # 1340 ms since the first refusal: "gemessene Obergrenze 1163 ms überschritten" in the boot
    w1, b1, why1 = h.room_refused("victims", True, rest_rows=5509, victims=395, phys_short=short)
    assert w1, why1
    assert "passt nicht auf die Karte" in why1 and b1 >= vh.phys_hold_ms()
    clk.t += 2.0                                    # 3340 ms: past the physical bound
    w2, _b2, why2 = h.room_refused("victims", True, rest_rows=5509, victims=395, phys_short=short)
    assert not w2 and "läuft" in why2


def test_a_pass_that_does_not_fit_is_held_until_the_physical_bound_then_runs():
    _t_phys_hold()


def test_a_pass_that_fits_gets_the_old_answer_narrow():
    h, clk = _victims_haus()
    h.room_refused("victims", True, rest_rows=5509, victims=395, phys_short=None)
    clk.t += 1.34
    w, _b, why = h.room_refused("victims", True, rest_rows=5509, victims=395, phys_short=None)
    assert not w and "Obergrenze" in why


def test_phys_hold_off_switch_zero(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMHAUS_PHYS_HOLD_MS", "0")
    h, clk = _victims_haus()
    short = vh.physical_fit(0.0, 585.0, 27.0)[1]
    h.room_refused("victims", True, rest_rows=5509, victims=395, phys_short=short)
    clk.t += 1.34
    w, _b, _why = h.room_refused("victims", True, rest_rows=5509, victims=395, phys_short=short)
    assert not w


def test_mutant_run_before_the_room_landed_is_red():
    """Mutant "the pass maps / runs before the victims left": ``phys_short`` ignored (the narrow pass runs at the bound as in the boot) -> T4 must fail."""
    orig = vh.Hauptverteiler.room_refused

    def ignore(self, a, kind, decode_live, t=None, rest_rows=0, victims=0, phys_short=None):
        return orig(self, a, kind, decode_live, t=t, rest_rows=rest_rows, victims=victims, phys_short=None)

    vh.Hauptverteiler.room_refused, saved = ignore, orig
    try:
        with pytest.raises(AssertionError):
            _t_phys_hold()
    finally:
        vh.Hauptverteiler.room_refused = saved


def test_the_hook_reads_the_figures_at_the_event_and_hands_them_to_the_household():
    src = open(hooks.__file__).read()
    assert "phys_short=_haus_phys_short(fit, m)" in src and "mem_get_info" in src[src.index("def _haus_phys_short"):src.index("def haus_room_wait")]
    fit = type("F", (), {"page": 64, "_avail": 0, "_haus_need_raw": lambda self, rows: 585 << 20})()
    why = hooks._haus_phys_short(fit, vh)
    assert why is not None and "585" in why
    fit2 = type("F", (), {"page": 64, "_avail": 4000 << 20, "_haus_need_raw": lambda self, rows: 585 << 20})()
    assert hooks._haus_phys_short(fit2, vh) is None
    assert hooks._haus_phys_short(None, vh) is None


# ---------------------------------------------------------------------------------------------------- (2) victims are discarded, the lane wait is lifted
def _t_discard():
    """T5: the same room ask that the default lane hold refused ("395 room victim(s) are moving to free partner places over the lane") runs now: _lane_hold -> None, named."""
    d, ex = G._stub()
    msg = ex._lane_hold(200, "room")
    assert msg is None, msg
    assert ex.counters.get("room_discard") == 1
    assert ex._lane_note[0] == "discard" and "no wait for the lane" in ex._lane_note[1]
    assert ex._ahead is not None            # the room job keeps its target: the hottest victims move to partner places beside the grow, in the background


def test_discard_the_room_grow_runs_now():
    _t_discard()


def test_the_stage_grow_and_the_seat_hold_keep_the_lane_hold():
    d, ex = G._stub()
    assert ex._lane_hold(200, "stage") is not None
    d2, ex2 = G._stub()
    assert ex2._lane_hold(200, "seat-hold") is not None


def test_discard_off_is_the_old_lane_hold_bisect_path(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_ROOM_DISCARD", "0")
    d, ex = G._stub()
    msg = ex._lane_hold(200, "room")
    assert msg and "moving" in msg or "victim(s)" in msg
    assert "room_discard" not in ex.counters


def test_mutant_copy_before_free_is_red(monkeypatch):
    """Mutant "copy before free": the room grow waits for the lane's copy again (the discard switch off) -> T5 must fail."""
    monkeypatch.setattr(KE, "room_discard_on", lambda: False)
    with pytest.raises(AssertionError):
        _t_discard()


def test_the_switch_is_registered_and_on():
    from flliper.srt.environ import envs

    assert KE.room_discard_on() is True and envs.FLLIPER_FORMHP_ROOM_DISCARD.get() is True
    assert envs.FLLIPER_FORMHP_VRAMHAUS_PHYS_HOLD_MS.get() == 3000.0 and envs.FLLIPER_FORMHP_STATE_FINITE_VRAM_GUARD.get() is True


# ---------------------------------------------------------------------------------------------------- (3) ROOM-GRANTED span
def test_room_granted_span_is_measured_from_the_first_ask_to_the_landing():
    vh.reset_for_tests()
    clk, sink = _Clock(), vh._LineSink()
    sink.keep_lines = 200
    a = vh.arm(0, 32607, plan_line_mib=1024.0, hard_floor_mib=400.0, clock=clk, sink=sink)
    a.measure(free_mib=512.0, live_free_mib=53.0, owners={vh.ROOM: 0.0, vh.EXPERTS: 10725.0, vh.POOL: 0.0}, slot_mib=SLOT, room_ceiling_mib=11501.0, partner_free_places=2000)
    a.pass_start(vh.Ask("chunk-room", 3194.0, rows=5568))
    clk.t += 0.004
    a.pass_start(vh.Ask("chunk-room", 3194.0, rows=5568))       # asked again before it landed: the span keeps the FIRST ask
    clk.t += 0.006
    a.room_landed(4515.0)
    assert a._granted_spans == [pytest.approx(10.0, abs=0.01)]
    assert any("ev=room_granted" in l and "span_ms=10.0" in l and "Ziel p90 < 50 ms" in l for l in sink.lines)
    e = vh.granted_effect()
    assert e["n"] == 1.0 and e["p90_ms"] == pytest.approx(10.0, abs=0.01)


# ---------------------------------------------------------------------------------------------------- (c) the optional L3-STATE-FINITE scratch
def test_scratch_ok_keeps_the_near_oom_floor():
    assert sf.scratch_ok(27 << 20, 60 << 20) is False                      # the boot: 27.75 MiB free, 60 MiB slab
    assert sf.scratch_ok(600 << 20, 128 << 20) is True                     # 472 MiB left >= 400
    assert sf.scratch_ok(520 << 20, 128 << 20) is False                    # 392 MiB left < 400


def test_check_before_d2h_does_not_arm_under_the_floor(monkeypatch):
    torch = pytest.importorskip("torch")
    calls = {"counts": 0}
    monkeypatch.setattr(sf, "on", lambda: True)
    monkeypatch.setattr(sf, "_vram_guard_ok", lambda *a: False)
    monkeypatch.setattr(sf, "_counts", lambda *a: calls.__setitem__("counts", calls["counts"] + 1))
    pool = type("P", (), {"__dict__": {}})()
    t = torch.zeros((2, 4, 3))
    assert sf.check_before_d2h(pool, t, t, [0], torch.tensor([0])) is False
    assert calls["counts"] == 0, "a scratch was allocated although the guard said no"
    assert sf._OPS.get("guard_skips", 0) >= 1


def test_guard_passes_on_a_cpu_tensor_and_with_the_switch_off(monkeypatch):
    torch = pytest.importorskip("torch")
    t = torch.zeros((2, 4, 3))
    assert sf._vram_guard_ok(t, t, torch.tensor([0])) is True              # not a CUDA tensor: nothing to guard
    monkeypatch.setenv("FLLIPER_FORMHP_STATE_FINITE_VRAM_GUARD", "0")
    assert sf._vram_guard_ok(t, t, torch.tensor([0])) is True


# ---------------------------------------------------------------------------------------------------- step 1b: every allocation path reads the live free at its event
def _seat_world():
    vh.reset_for_tests()
    clk, sink = _Clock(), vh._LineSink()
    sink.keep_lines = 200
    a = vh.arm(0, 32607, plan_line_mib=1024.0, hard_floor_mib=400.0, clock=clk, sink=sink)
    a.measure(free_mib=5000.0, live_free_mib=5000.0, owners={vh.ROOM: 0.0, vh.EXPERTS: 10725.0}, slot_mib=SLOT, room_ceiling_mib=11501.0, partner_free_places=2000)
    return a, clk


def _t_seat_live_cap(monkeypatch):
    """T6: the mirror says 5000 MiB free (3976 over the plan line); the driver reads 700 MiB free at the seat event -> 300 MiB over the floor: a 900 MiB seat is NOT booked as
    "fits in the free VRAM"."""
    a, _clk = _seat_world()
    monkeypatch.setattr(vh.nvml_probe_target if hasattr(vh, "nvml_probe_target") else vh.BOSS, "live_cap_mib", lambda card=0: 300.0, raising=False)
    g = vh.BOSS.seat_book(vh.SeatAsk(n_live=6, n_want=7, mib={0: 900.0}, base=6))
    assert g.rule != "free", g
    g2 = vh.BOSS.seat_book(vh.SeatAsk(n_live=6, n_want=7, mib={0: 200.0}, base=6))
    assert g2.rule == "free", g2     # 200 <= 300: fits above the floor


def test_seat_book_never_counts_beyond_the_live_free_minus_floor(monkeypatch):
    _t_seat_live_cap(monkeypatch)


def test_mutant_seat_grant_from_the_book_is_red(monkeypatch):
    """Mutant "grant from the booking": the live reading is not taken (None) -> T6 must fail."""
    def blind(m):
        orig = vh.BOSS.live_cap_mib
        monkeypatch.setattr(vh.BOSS, "live_cap_mib", lambda card=0: None)
        return orig

    class _M:
        def setattr(self, obj, name, val, raising=True):
            monkeypatch.setattr(obj, name, (lambda card=0: None) if name == "live_cap_mib" else val, raising=False)

    with pytest.raises(AssertionError):
        _t_seat_live_cap(_M())


def test_live_cap_mib_is_free_minus_floor_never_negative(monkeypatch):
    a, _clk = _seat_world()
    from flliper.srt import formhp_peer_vram as pv

    monkeypatch.setattr(pv, "nvml_free_mib", lambda card: 650.0)
    assert vh.BOSS.live_cap_mib(0) == 250.0
    monkeypatch.setattr(pv, "nvml_free_mib", lambda card: 100.0)
    assert vh.BOSS.live_cap_mib(0) == 0.0
    monkeypatch.setattr(pv, "nvml_free_mib", lambda card: None)
    assert vh.BOSS.live_cap_mib(0) is None       # no torch / no driver on the test box: not readable


# ---------------------------------------------------------------------------------------------------- step 2: ROOM-RETURN span (give-back start -> arena mapped again)
def _t_return_span():
    """T7: the executor's hand-back close feeds the household with the span give-back start -> every lent row back; the line carries the target."""
    vh.reset_for_tests()
    sink = vh._LineSink()
    sink.keep_lines = 200
    a = vh.arm(0, 32607, plan_line_mib=1024.0, hard_floor_mib=400.0, clock=_Clock(), sink=sink)
    ex = type("E", (), {"_handback_log_body": lambda self, t, **kw: {"ms": 12.0, "ms_total": 31.5, "lent_rows": 5, "why": "prefill-done", "map_ms": 9.0, "copy_ms": 20.0, "land_ms": 1.5},
                        "surplus_notify": lambda self, *x: None, "_handback_log": KE.HostKvElastic._handback_log})()
    ex._handback_log(1.0)
    assert a._returned_spans == [31.5]
    assert any("ev=room_return" in l and "span_ms=31.5" in l and "map_ms=9.0 copy_ms=20.0 commit_ms=1.5" in l and "Ziel p90 < 50 ms" in l for l in sink.lines)
    e = vh.granted_effect()
    assert e["return_n"] == 1.0 and e["return_p90_ms"] == 31.5


def test_return_span_reaches_the_household_at_the_handback_close(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMHAUS", "1")
    _t_return_span()


def test_interrupted_close_is_no_return_span(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMHAUS", "1")
    vh.reset_for_tests()
    a = vh.arm(0, 32607, plan_line_mib=1024.0, hard_floor_mib=400.0, clock=_Clock(), sink=vh._LineSink())
    ex = type("E", (), {"_handback_log_body": lambda self, t, **kw: {"ms": 1.0, "ms_total": 2.0},
                        "surplus_notify": lambda self, *x: None, "_handback_log": KE.HostKvElastic._handback_log})()
    ex._handback_log(1.0, interrupted="lend")
    assert a._returned_spans == []


def test_mutant_return_not_fed_is_red(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMHAUS", "1")
    monkeypatch.setattr(vh.Haushalt, "note_returned", lambda self, *a, **k: None)
    with pytest.raises(AssertionError):
        _t_return_span()


# ---------------------------------------------------------------------------------------------------- the graph capture's place is a boot item (bootfix 090623Z)
def test_the_draft_verify_graph_is_booked_at_its_capture_need_before_the_experts_place():
    from flliper.srt import formhp_plan as fp

    assert fp.DRAFT_VERIFY_GRAPH_MIB >= 256, "the capture allocates 256 MiB (OutOfMemoryError: Tried to allocate 256.00 MiB at 155.81 MiB free)"
    assert fp.HOST_POST_POOL_ITEMS_MIB["draft verify graph"] == fp.DRAFT_VERIFY_GRAPH_MIB
    assert fp.host_post_pool_items_mib()["draft verify graph"] == fp.DRAFT_VERIFY_GRAPH_MIB   # the item the pool budget AND the slot plan leave free
    assert fp.host_post_pool_reserve_mib() >= sum(fp.HOST_POST_POOL_ITEMS_MIB.values())


# ---------------------------------------------------------------------------------------------------- the live cap holds for EVERY card (3080 via uuid_h/NVML, V100 via vramask)
from flliper.srt import formhp_peer_vram as pv  # noqa: E402
from flliper.srt import formhp_peer_vramask as v100nv  # noqa: E402

BOARD = {"free": 1125.0, "ret": 0.0, "pub_t": 0.0, "rounds": 10.0}


def _peer_acct(monkeypatch, nv_free, *, clock=None):
    """card 1 (a 3080): the household refreshed at the planning event with NVML's free = ``nv_free`` (None = NVML cannot answer, the peer's board figure is all there is)."""
    vh.reset_for_tests()
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMHAUS", "1")
    monkeypatch.setattr(pv, "view", lambda card: dict(BOARD))
    monkeypatch.setattr(pv, "nvml_free_mib", lambda card: nv_free)
    h = vh._peer_refresh(1)
    h.measure(owners={vh.ROOM: 0.0, vh.EXPERTS: 9000.0}, slot_mib=SLOT, room_ceiling_mib=9000.0, partner_free_places=2000, plan_line_mib=1024.0, hard_floor_mib=400.0)
    return h


def _t_peer_cap(monkeypatch):
    """T8: the 3080's NVML reads 700 MiB free at the event (the board says 1125, the allocator cache the peer could trim 0): the free part of a 3000 MiB ask is capped at
    700 - 400 = 300 MiB over... never above live - floor; the line names it."""
    h = _peer_acct(monkeypatch, 700.0)
    assert h.snapshot.live_free_mib == 700.0
    g = h.pass_start(vh.Ask("pf2b-regions", 3000.0, rows=1024))
    assert g.from_free_mib <= max(0.0, 700.0 - 400.0) + 1e-6, g
    h2 = _peer_acct(monkeypatch, 5000.0)
    g2 = h2.pass_start(vh.Ask("pf2b-regions", 3000.0, rows=1024))
    assert g2.from_free_mib > 300.0, g2     # a card that really has the room is not capped by it


def test_every_peer_card_is_capped_at_live_minus_floor(monkeypatch):
    _t_peer_cap(monkeypatch)


def test_mutant_cap_only_card_0_is_red(monkeypatch):
    """Mutant "only card 0": the peer refresh does not hand the live figure to the account -> T8 must fail."""
    orig = vh.Haushalt.measure

    def only0(self, *a, **kw):
        if int(self.snapshot.card) != 0:
            kw.pop("live_free_mib", None)
        return orig(self, *a, **kw)

    monkeypatch.setattr(vh.Haushalt, "measure", only0)
    with pytest.raises(AssertionError):
        _t_peer_cap(monkeypatch)


def test_a_peer_without_a_live_reading_counts_no_free_and_names_it(monkeypatch):
    h = _peer_acct(monkeypatch, None)               # NVML cannot answer: only the peer's published board
    assert h.snapshot.live_free_mib == -1.0
    g = h.pass_start(vh.Ask("pf2b-regions", 3000.0, rows=1024))
    assert g.from_free_mib == 0.0 and "no live free reading" in g.reason, g


def test_a_live_reading_older_than_the_event_counts_no_free(monkeypatch):
    h = _peer_acct(monkeypatch, 5000.0)
    clk = h.clock
    assert vh.BOSS.pass_start(h, vh.Ask("pf2b-regions", 100.0, rows=64), dry=True).from_free_mib > 0.0
    t0 = clk()
    old = vh.FREE_FRESH_S + 1.0
    h.clock = lambda: t0 + old                     # the mirror is not renewed: the reading is now older than FREE_FRESH_S
    g = vh.BOSS.pass_start(h, vh.Ask("pf2b-regions", 100.0, rows=64), dry=True)
    assert g.from_free_mib == 0.0 and "s old" in g.reason, g


def test_v100_live_figure_comes_from_the_vramask_ask_at_the_event(monkeypatch):
    vh.reset_for_tests()
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMHAUS", "1")
    import time as _t

    word = {"w": None}
    from flliper.srt.layers.moe import formhp_v100_peer as _unused  # noqa: F401  (import-free peer: the word is packed by the host's own layout)
    pk = __import__("test_formhp_vramhaus_v100_1109").P.pack_vram
    vh.register_v100(3, lambda: (pk(9000, 512, 0, 1), _t.monotonic_ns()), total_mib=16384.0, bdf="0000:14:00.0")
    monkeypatch.setattr(v100nv, "ask_reading", lambda bdf, alive=None: {"free": 800.0, "total": 16384.0, "age_ms": 4.0, "t_ns": 1, "t_recv_ns": 2})
    h = vh._v100_refresh(3, ask=True)
    assert h.snapshot.live_free_mib == 800.0 and h.v100["free_src"] == "nvml"
    assert vh.BOSS.live_cap_mib(3) == pytest.approx(800.0 - h.snapshot.hard_floor_mib)
    # the ask gave nothing: the board word (a REPORTED value) is no live reading -> the cap is 0, named
    monkeypatch.setattr(v100nv, "ask_reading", lambda bdf, alive=None: None)
    h = vh._v100_refresh(3, ask=True)
    assert h.snapshot.live_free_mib == -1.0 and h.v100["free_src"] == "none"   # the board word is no longer a planning figure: the household marks its source "none"
    assert vh.BOSS.live_cap_mib(3) == 0.0


# ---------------------------------------------------------------------------------------------------- step 3b: a partner card's idle surplus is measured and refused BY NAME
def _partner_world(monkeypatch, card, live):
    vh.reset_for_tests()
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMHAUS", "1")
    monkeypatch.setattr(pv, "view", lambda c: dict(BOARD))
    monkeypatch.setattr(pv, "nvml_free_mib", lambda c: live)
    return vh._peer_refresh(card)


def test_3b_a_3080_with_idle_vram_is_named_not_silent(monkeypatch):
    h = _partner_world(monkeypatch, 1, 3000.0)
    out = vh.BOSS._grow_experts(1, "pass_end", "")
    assert out["grown"] == 0.0 and out["surplus"] == pytest.approx(3000.0 - h.snapshot.plan_line_mib)
    assert vh.BOSS.counters.get("surplus_peer_refused") == 1
    assert vh.BOSS.surplus_effect()["peer_idle_mib_c1"] == pytest.approx(out["surplus"])
    assert vh.BOSS._surplus_said_by_card[1].startswith("peer1:") and vh.BOSS._surplus_said is None


def test_3b_a_v100_is_named_arena_not_vmm(monkeypatch):
    vh.reset_for_tests()
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMHAUS", "1")
    import time as _t

    pk = __import__("test_formhp_vramhaus_v100_1109").P.pack_vram
    vh.register_v100(3, lambda: (pk(9000, 512, 0, 1), _t.monotonic_ns()), total_mib=16384.0, bdf="0000:14:00.0")
    monkeypatch.setattr(v100nv, "ask_reading", lambda bdf, alive=None: {"free": 6000.0, "total": 16384.0, "age_ms": 2.0, "t_ns": 1, "t_recv_ns": 2})
    vh._v100_refresh(3, ask=True)
    lines = []
    monkeypatch.setattr(vh._LOG, "emit", lambda line, level=20: lines.append(line))
    out = vh.BOSS._grow_experts(3, "redistribute", "")
    assert out["grown"] == 0.0 and out["surplus"] > 4000.0
    assert any("arena not VMM" in l and "card=3" in l for l in lines), lines


def test_3b_no_live_reading_names_nothing(monkeypatch):
    _partner_world(monkeypatch, 1, None)
    out = vh.BOSS._grow_experts(1, "pass_end", "")
    assert out["surplus"] == 0.0 and not vh.BOSS.counters.get("surplus_peer_refused")


def test_3b_the_event_visits_every_partner(monkeypatch):
    _partner_world(monkeypatch, 1, 3000.0)
    seen = []
    monkeypatch.setattr(vh.BOSS, "_grow_experts", lambda card, source, why: (seen.append(card), {"surplus": 0.0, "grown": 0.0})[1])
    monkeypatch.setenv("FLLIPER_FORMHP_SURPLUS_EXPERTS", "1")
    vh.BOSS.surplus_event("pass_end")
    assert seen[0] == 0 and 1 in seen


def test_review_one_say_key_per_card_no_flood(monkeypatch):
    _partner_world(monkeypatch, 1, 3000.0)
    lines = []
    monkeypatch.setattr(vh._LOG, "emit", lambda line, level=20: lines.append(line))
    vh.BOSS._surplus_say("zero", "k0", card=0)
    vh.BOSS._surplus_say("one", "k1", card=1)
    for _ in range(5):                      # the events alternate: 5090, partner, 5090, partner ...
        vh.BOSS._surplus_say("zero", "k0", card=0)
        vh.BOSS._surplus_say("one", "k1", card=1)
    assert lines == ["zero", "one"], lines


def test_review_partner_visits_are_not_events_of_the_5090(monkeypatch):
    _partner_world(monkeypatch, 1, 3000.0)
    n0 = vh.BOSS._surplus["events"]
    vh.BOSS._grow_experts(1, "pass_end", "")
    assert vh.BOSS._surplus["events"] == n0
