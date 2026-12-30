# SPDX-License-Identifier: Apache-2.0
"""formhp-vramhaus-1108 S2 rebuilt (review-vramhaus-s1-1108 S2-A/B/C/D, A10): the physical wait through the landing bell.

 Pinned (CPU only):
  * A10 / S2-A, the REAL path: ChunkFit.room with a refused LAND ack -> haus_room_wait -> the lend lands (ChunkFit.room again) -> the span is measured;
    after 4 spans the next refusal holds the prefill (HAUS_HOLD), haus_wait_pending holds it WITHOUT decide / grow until a ring (ack) lets one through;
  * pass_start's mirror no longer hides the rise (the old bug: owners[ROOM] = target written ahead);
  * S2-B: a vramhaus arm of the landing bell is rung only by a vramhaus ring; a plain arm filters it; a ring between the pass and the arm asks at once; the
    seat event of a RUN with a held head arms instead of asking (source pin); the RUN's grant is capped at the hold's deadline;
  * S2-C: a kind change keeps the episode's t0 (one total bound per prefill);
  * S2-D: the deadline or a ring end the hold once; a chunked continuation is never held;
  * the ack producer rings once per record.
"""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import os
import pathlib
import sys
import types

import pytest

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
from flliper.srt import formhp_dstep as dstep  # noqa: E402
from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.srt import formhp_pdconc as pdc  # noqa: E402
from flliper.srt import formhp_pfpool as pp  # noqa: E402
from flliper.srt import formhp_scheduler_hooks as hooks  # noqa: E402
from flliper.srt import formhp_vram_haus as vh  # noqa: E402
from flliper.srt.layers.moe import formhp_control as fc  # noqa: E402
from flliper.srt.speculative import formhp_round_run_sched as rs  # noqa: E402

VRAMHAUS_ON = True
MIB = 1 << 20
LAND = ("the last table record is not acked by both peers yet (LAND record 136 sent 1651 ms ago, unacked seat(s) [3]; lendack on refused=22 "
        "(COMMIT 0 PREPARE 0 LAND 22)")


class _Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


class _Arena:
    slots_boot = 175

    def mapped(self, k):
        return int(k) * 127 * MIB


class _Ex:
    def __init__(self):
        self.transient = 0
        self.k = 125
        self.arena = _Arena()
        self.room_owed = False
        self.room_wait = None
        self._handback = None
        self.refuse = False

    def set_transient(self, n):
        if self.refuse and int(n) > int(self.transient):
            raise ke.ElasticRefused(LAND)
        self.transient = int(n)
        return types.SimpleNamespace(ms=120.0, note="")

    def give_back_fit(self, want, budget):
        return max(int(want), int(self.transient) - max(0, int(budget)))


def _need(rows, *a, **k):
    return int((0.30 * int(rows) + 200.0) * MIB)


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMHAUS", "1")
    vh.reset_for_tests()
    hooks.HAUS_HOLD.update(active=False, deadline=0.0, clock=None, kind="")
    for k in hooks.HAUS_WAIT:
        hooks.HAUS_WAIT[k] = 0
    rs._LAND["arm"] = None
    cf.LONGREST_EP.clear()
    cf.LONGREST_EP["on"] = False
    yield
    vh.reset_for_tests()
    hooks.HAUS_HOLD.update(active=False, deadline=0.0, clock=None, kind="")
    rs._LAND["arm"] = None


def _real_path(monkeypatch):
    torch_stub = types.SimpleNamespace(cuda=types.SimpleNamespace(synchronize=lambda: None, empty_cache=lambda: None, is_available=lambda: False))
    monkeypatch.setitem(sys.modules, "torch", torch_stub)
    ex = _Ex()
    monkeypatch.setattr(ke, "installed", lambda: ex)
    monkeypatch.setattr(cf, "_effective_raw", lambda rows, *a, **k: _need(rows))
    monkeypatch.setattr(cf, "_kv_staging", lambda rows: 0)
    monkeypatch.setattr(cf, "effective_need_bytes", lambda rows, *a, **k: _need(rows))
    monkeypatch.setattr(cf, "_pool_credit", lambda rows: 0)
    monkeypatch.setattr(cf, "room_min_saved_chunks", lambda: 2)
    monkeypatch.setattr(pdc, "room_cap_bytes", lambda ex, decode_live, remaining, held: None)
    clk = _Clock()
    vh.arm(0, 32607, plan_line_mib=float(cf.plan_line_mib()), hard_floor_mib=400.0, clock=clk)
    f = cf.ChunkFit(16384, 64)
    f._avail = 1170 * MIB
    monkeypatch.setattr(f, "_room_ratchet_target", lambda t, r: t)
    s = types.SimpleNamespace(_formhp_chunk_fit=f, chunked_req=None,
                              running_batch=types.SimpleNamespace(reqs=[object()], is_empty=lambda: False))
    return f, ex, clk, s


def test_real_path_measures_the_span_then_holds_and_a_ring_lets_one_try_through(monkeypatch):
    f, ex, clk, s = _real_path(monkeypatch)
    h = vh.get(0)
    for _ in range(vh.WAIT_MIN_SAMPLES):
        ex.refuse = True
        f.room(64, 40000, decode_live=True, long_queued=True, long_rest=40000)      # refused: LAND unacked
        assert f.haus_refusal and "LAND record" in f.haus_refusal
        assert hooks.haus_room_wait(s) is False                                    # no bound measured yet: the narrow pass runs
        clk.t += 1.5
        ex.refuse = False
        f.room(64, 40000, decode_live=True, long_queued=True, long_rest=40000)      # the lend lands -> room_landed through _ledger_room
        assert ex.transient > 0
        f.room(f.cap, 0, decode_live=False, long_queued=False)                      # the real give-back
        assert ex.transient == 0
        clk.t += 10.0
    assert h.wait_spans.get("ack-land") == [pytest.approx(1500.0)] * vh.WAIT_MIN_SAMPLES   # S2-A: measured through the real path
    ex.refuse = True
    f.room(64, 40000, decode_live=True, long_queued=True, long_rest=40000)
    assert hooks.haus_room_wait(s) is True and hooks.HAUS_HOLD["active"]
    assert hooks.haus_wait_pending(s) is True and hooks.HAUS_WAIT["early"] == 1     # S2-D: held without decide / grow
    clk.t += 0.2
    vh.ring("ack")                                                                  # the record acked
    assert hooks.haus_wait_pending(s) is False and hooks.HAUS_WAIT["rung"] == 1     # one decide + grow goes through
    assert not hooks.HAUS_HOLD["active"]


def test_pass_start_mirror_no_longer_hides_the_rise():
    clk = _Clock()
    h = vh.Haushalt(0, 32607, clock=clk, sink=vh._LineSink())
    h.measure(free_mib=1100.0, slot_mib=127.0, room_ceiling_mib=18000.0)
    h.room_refused("ack-land", True)
    clk.t += 0.9
    g = h.pass_start(vh.Ask("chunk-room", 3000.0))            # writes owners[ROOM] = target ahead (the old bug's trigger)
    h.room_landed(g.room_target_mib)                          # the same value landing is the rise
    assert h.wait_spans.get("ack-land") == [pytest.approx(900.0)]


def test_kind_change_keeps_the_episodes_t0():
    clk = _Clock()
    h = vh.Haushalt(0, 32607, clock=clk, sink=vh._LineSink())
    h.room_refused("ack-land", True)
    clk.t += 1.0
    h.room_refused("mapup", True)
    assert h._wait_ep["kind"] == "mapup" and h._wait_ep["t0"] == 1000.0


def test_hold_ends_at_the_deadline_and_never_holds_a_chunked_continuation():
    clk = _Clock()
    hooks.HAUS_HOLD.update(active=True, deadline=1000.5, clock=clk, kind="ack-land")
    s = types.SimpleNamespace(chunked_req=None)
    assert hooks.haus_wait_pending(s) is True
    clk.t = 1000.6
    assert hooks.haus_wait_pending(s) is False and hooks.HAUS_WAIT["expired"] == 1
    hooks.HAUS_HOLD.update(active=True, deadline=2000.0, clock=clk)
    assert hooks.haus_wait_pending(types.SimpleNamespace(chunked_req=object())) is False and not hooks.HAUS_HOLD["active"]


# ---------------------------------------------------------------------------------------------------------------------------------------------
# the landing bell (S2-B)
# ---------------------------------------------------------------------------------------------------------------------------------------------
class _Drv:
    def __init__(self):
        self.asks = []

    def request(self, why):
        self.asks.append(why)


def _st():
    return types.SimpleNamespace(land_arm=None, land_arms=0, rounds=5, land_window=0)


def test_vramhaus_arm_rings_only_on_a_vramhaus_ring():
    d = _Drv()
    st = _st()
    rs._land_arm(st, types.SimpleNamespace(), d, [types.SimpleNamespace(rid="r1")], vh=True)
    assert rs._LAND["arm"] is not None and d.asks == []
    assert rs.note_landing("prefetch", rid="other") is False and d.asks == []
    assert vh.ring("mapup") is True and d.asks == ["new_request"]              # the map-up landed: the RUN ends at the next round start
    d2, st2 = _Drv(), _st()
    rs._land_arm(st2, types.SimpleNamespace(), d2, [types.SimpleNamespace(rid="r2")], vh=False)
    assert rs.note_landing("vramhaus") is False and d2.asks == []               # a plain arm: filtered
    rs._LAND["arm"] = None


def test_ring_between_the_pass_and_the_arm_asks_at_once():
    vh.ring("victims")
    d, st = _Drv(), _st()
    rs._land_arm(st, types.SimpleNamespace(), d, [], vh=True)
    assert d.asks == ["new_request"] and st.land_window == 1 and rs._LAND["arm"] is None


def test_seat_event_with_a_held_head_arms_instead_of_asking():
    src = pathlib.Path(rs.__file__).read_text()
    i_held = src.index("if ev is not None and _haus_held():")
    i_ask = src.index('_ask(st, drv, "seat")', i_held)
    assert i_held < i_ask and "_land_arm(st, sched, drv, wq, vh=True)" in src[i_held:i_ask]


def test_grant_is_capped_at_the_holds_deadline(monkeypatch):
    clk = _Clock()
    hooks.HAUS_HOLD.update(active=True, deadline=1000.3, clock=clk, kind="ack-land")
    monkeypatch.setitem(dstep.EFF_ROUND, "ms", 30.0)
    assert rs._haus_grant(256) == 10                       # 300 ms / 30 ms per round
    hooks.HAUS_HOLD["active"] = False
    assert rs._haus_grant(256) == 256


def test_ack_producer_rings_once_per_record():
    ctl = types.SimpleNamespace(n_sent=3)
    n0 = vh._RING["n"]
    fc.HostControl._ring_acked(ctl)
    fc.HostControl._ring_acked(ctl)
    assert vh._RING["n"] == n0 + 1 and vh._RING["kind"] == "ack"
    ctl.n_sent = 4
    fc.HostControl._ring_acked(ctl)
    assert vh._RING["n"] == n0 + 2


def test_effect_has_lend_over_need_and_narrow_share():
    clk = _Clock()
    h = vh.Haushalt(0, 32607, clock=clk, sink=vh._LineSink())
    h.measure(free_mib=1024.0, slot_mib=0.0)
    h.pass_start(vh.Ask("chunk-room", 1000.0))
    for rows in (64, 64, 4096, 2048):
        h.note_prefill_pass(rows, 200.0)
    e = h.effect()
    assert e["lend_over_need_p50"] == pytest.approx(1.0) and e["narrow_share"] == pytest.approx(0.5)


# ---------------------------------------------------------------------------------------------------------------------------------------------
# review-vramhaus-s1-1108 Nachtrag (90bac74ac): lost wake-ups and foreign rings
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_review_w1_a_ring_between_the_arms_mark_check_and_its_publish_is_not_lost():
    """W1: _land_arm reads _RING["rung"] and publishes the arm under _LAND_LOCK; ring() marks first, then note_landing. The unlocked fast path in note_landing
    returned False when the ring fell between the arm's check and its publish -- the hold sat until its deadline although the event came."""
    import threading

    hooks.HAUS_HOLD.update(active=True, deadline=1e18, clock=None, kind="ack-land")
    vh.ring_reset()
    d, st = _Drv(), _st()
    real = vh._RING
    ring_t = {}

    class _Racing(dict):
        def __getitem__(self, k):
            v = dict.__getitem__(self, k)
            if k == "rung" and "t" not in ring_t:
                # the producer thread rings right after the arm read the mark (still inside _land_arm's lock)
                t = threading.Thread(target=lambda: ring_t.setdefault("r", vh.ring("ack")), daemon=True)
                ring_t["t"] = t
                t.start()
                t.join(0.3)
            return v

    vh._RING = _Racing(real)
    try:
        rs._land_arm(st, types.SimpleNamespace(), d, [types.SimpleNamespace(rid="r1")], vh=True)
        ring_t["t"].join(2.0)
    finally:
        real.update(dict(vh._RING))
        vh._RING = real
    assert d.asks == ["new_request"], "the ring between the mark check and the publish was lost (the RUN runs to the deadline)"
    rs._LAND["arm"] = None


def test_review_w2_a_ring_during_the_attempt_survives_the_hold(monkeypatch):
    """W2: haus_room_wait reset the ring AFTER the refused grow -- an ack / map-up landing between the refusal (inside chunk_fit_width) and the hold was
    erased, the hold sat until its deadline. The ring window opens at the attempt (haus_wait_pending), the hold keeps its matching rings."""
    f, ex, clk, s = _real_path(monkeypatch)
    for _ in range(vh.WAIT_MIN_SAMPLES):
        ex.refuse = True
        f.room(64, 40000, decode_live=True, long_queued=True, long_rest=40000)
        hooks.haus_room_wait(s)
        clk.t += 1.5
        ex.refuse = False
        f.room(64, 40000, decode_live=True, long_queued=True, long_rest=40000)
        f.room(f.cap, 0, decode_live=False, long_queued=False)
        clk.t += 10.0
    assert hooks.haus_wait_pending(s) is False        # the attempt starts (no hold)
    ex.refuse = True
    f.room(64, 40000, decode_live=True, long_queued=True, long_rest=40000)      # refused
    vh.ring("ack")                                                              # the record acks right now -- before the hold decision
    assert hooks.haus_room_wait(s) is True
    assert hooks.haus_wait_pending(s) is False and hooks.HAUS_WAIT["rung"] == 1, "the ring of the attempt window was erased"


def test_review_w3_a_foreign_ring_does_not_wake_a_hold():
    """W3: a hold for a map-up is not ended by an unrelated record's ack (one decide + grow and a RUN end for nothing); its own kind ends it."""
    clk = _Clock()
    hooks.HAUS_HOLD.update(active=True, deadline=clk.t + 5.0, clock=clk, kind="mapup")
    vh.ring_reset()
    d, st = _Drv(), _st()
    rs._land_arm(st, types.SimpleNamespace(), d, [types.SimpleNamespace(rid="r1")], vh=True)
    s = types.SimpleNamespace(chunked_req=None)
    assert vh.ring("ack") is False and d.asks == []
    assert hooks.haus_wait_pending(s) is True                                     # still held
    assert vh.ring("mapup") is True and d.asks == ["new_request"]
    assert hooks.haus_wait_pending(s) is False
    rs._LAND["arm"] = None


def test_wait_switch_off_never_holds_and_lifts_a_standing_hold(monkeypatch):
    """Notweg FLLIPER_FORMHP_VRAMHAUS_WAIT=0: haus_room_wait never holds, a standing hold is lifted at once."""
    clk = _Clock()
    hooks.HAUS_HOLD.update(active=True, deadline=2000.0, clock=clk, kind="ack-land")
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMHAUS_WAIT", "0")
    assert hooks.haus_wait_pending(types.SimpleNamespace(chunked_req=None)) is False and not hooks.HAUS_HOLD["active"]
    s = types.SimpleNamespace(_formhp_chunk_fit=types.SimpleNamespace(haus_refusal="ElasticRefused: " + LAND, haus_refusal_rest=4488), chunked_req=None,
                              running_batch=types.SimpleNamespace(reqs=[object()], is_empty=lambda: False))
    vh.arm(0, 32607)
    assert hooks.haus_room_wait(s) is False and not hooks.HAUS_HOLD["active"]


def test_a13_grant_falls_back_to_the_open_dstep_window_and_is_named_without_one(monkeypatch):
    """review A13: no effective round measured yet -> the median round of the open DSTEP window caps the grant; nothing measured -> uncapped, counted."""
    clk = _Clock()
    hooks.HAUS_HOLD.update(active=True, deadline=1000.3, clock=clk, kind="ack-land")
    monkeypatch.setitem(dstep.EFF_ROUND, "ms", None)
    monkeypatch.setattr(dstep, "_ACTIVE", types.SimpleNamespace(_wall=[30.0, 29.0, 31.0]))
    assert rs._haus_grant(256) == 10
    monkeypatch.setattr(dstep, "_ACTIVE", None)
    assert rs._haus_grant(256) == 256 and hooks.HAUS_WAIT.get("grant_uncapped", 0) >= 1


def test_a14_effect_carries_the_waits_own_counts():
    hooks.HAUS_WAIT.update(held=3, early=7, rung=2, expired=1)
    h = vh.Haushalt(0, 32607, clock=_Clock(), sink=vh._LineSink())
    e = h.effect()
    assert (e["wait_hold_held"], e["wait_hold_early"], e["wait_hold_rung"], e["wait_hold_expired"]) == (3.0, 7.0, 2.0, 1.0)
    assert "ring_foreign" in e


def test_a12_per_round_fallback_arms_instead_of_asking_for_a_held_head():
    src = pathlib.Path(rs.__file__).read_text()
    i = src.index("review A12 (seat events off")
    j = src.index('_ask(st, drv, "seat")', i)
    assert "_land_arm(st, sched, drv, wq, vh=True)" in src[i:j] and src.rfind("if _haus_held():", 0, i) > src.rfind("if _seat_free(sched, st):", 0, i)


def test_cold_start_victims_wait_is_bounded_by_the_measured_relocation_rate():
    """(7x2 boot -> narrow pass): before any span the relocation rate
    measured at the room job commits (note_relocation) x the lend's partner victims bounds the wait; waiting only if that beats the narrow passes."""
    clk = _Clock()
    h = vh.Haushalt(0, 32607, clock=clk, sink=vh._LineSink())
    h.measure(free_mib=1024.0, slot_mib=127.0, room_ceiling_mib=18000.0, partner_free_places=20)
    h.pass_start(vh.Ask("chunk-room", 127.0 * 10))                       # 10 slots, all to partner places
    assert h._last_to_partner == 10
    w, _, why = h.room_refused("victims", True, rest_rows=4488)
    assert not w and "noch nicht gemessen" in why                         # no relocation measured yet: narrow as before
    h._close_wait(granted=False)
    h.note_relocation(job_id=1, room="out", to_v100=100, to_peer=0, to_cpu=0, moves=100, job_ms=5000.0, rounds=30)   # 50 ms per slot
    w, bound, why = h.room_refused("victims", True, rest_rows=4488)
    assert w and bound == pytest.approx(500.0) and "Verlagerungsrate gemessen" in why
    h._close_wait(granted=False)
    for _ in range(8):
        h.note_prefill_pass(64, 100.0)
    w, _, why = h.room_refused("victims", True, rest_rows=128)           # 2 narrow passes = 200 ms < 500 ms relocation: narrow is faster
    assert not w and "im Median" in why
