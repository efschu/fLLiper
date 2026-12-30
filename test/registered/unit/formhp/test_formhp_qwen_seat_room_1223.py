"""qwen-sitzraum-1223: a request that waits for a decode seat gets it -- the room comes from the coldest experts of the 5090, they go to free places on the partner cards, and who waits asks again.

Device, 23.12.2026 (2639e5248a): eight short requests at once, six seats open, 702 MiB for the last pair. Asked four times: 59 MiB free over the hard floor (the experts' map-up
runs: nothing given), 0 MiB (the same), 0 MiB -- in this very answer the experts HAD given 868 MiB, the figure was the one from before --, then nobody asked for 17 s, then 701 MiB: one short.
Two requests waited 19 s (SCHEDULER_RULES R2: at once).

The Hauptverteiler (``formhp_vram_haus.BOSS``), the seat runtime, the 5090's arena with its tables (``HostKvElastic``), the scheduler's admission gate, the decode run's step and the exchange
with its lanes are the real ones; the card's memory is what the arena and the open seats leave, the clock is the test's.
"""

from __future__ import annotations

import importlib.util
import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest

from flliper.srt import formhp_kv_elastic as ke
from flliper.srt import formhp_peer_vram as pv
from flliper.srt import formhp_seats as fs
from flliper.srt import formhp_vram_haus as vh
from flliper.srt import formhp_vram_ledger as vl
from flliper.srt.managers import scheduler as sm
from flliper.srt.speculative import formhp_round_run_sched as rs
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")
MIB, PAIR, LEVEL, FLOOR = 1 << 20, 702.0, 260.0, 400.0


def _load(name, *rel):
    here = os.path.dirname(os.path.abspath(__file__))
    if here not in sys.path:
        sys.path.insert(0, here)
    spec = importlib.util.spec_from_file_location(name, os.path.join(here, *rel))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


SE = _load("_seat_room_arena", "test_formhp_surplus_experts_1109.py")
SD = _load("_seat_room_seats", "test_formhp_seats_dyn_1109.py")


class _World:
    """The 5090 with six open seats. ``free()`` = what its driver would call free; ``over`` = MiB over the hard floor at the start; ``grown`` = levels the experts stand above their plan."""

    def __init__(self, monkeypatch, over, grown=3, places=40, level=LEVEL):
        monkeypatch.setattr(SE, "RB", int(level / 2 * MIB))
        monkeypatch.setattr(SE, "G", int(level / 2 * MIB))
        self.w = SE._world()
        ex = self.ex = self.w.ex
        if grown:
            assert ex.grow_ceiling(grown * level)[0] > 0
            ex.land()
        self.places = {l: places for l in range(self.w.L)}
        monkeypatch.setattr(ke, "_places_to_live_in", lambda drv: dict(self.places))                    # the free homes on the partner cards, layer by layer
        self.busy = None
        monkeypatch.setattr(ex, "mapup_busy", lambda: self.busy)
        self.rest, self.rt = 0.0, None
        vh.reset_for_tests()
        boss = self.boss = vh.BOSS
        monkeypatch.setattr(boss, "surplus_exec", ex)
        monkeypatch.setattr(boss, "surplus_probe", lambda: {"avail_mib": self.free(), "line_mib": FLOOR, "prefill_waits": False, "note": "test"})
        monkeypatch.setattr(fs.SeatRuntime, "_phys_floor_mib", staticmethod(lambda: FLOOR))
        monkeypatch.setattr(vl, "open_need_beyond_room_mib", lambda: 0.0)
        monkeypatch.setattr(pv, "nvml_free_mib", lambda card: self.free() if self.rest else None)
        zp, log = SD._zp(cap=8), []
        alloc = SD._alloc(size=40, hot=zp.a_cap)
        ops = SD.FakeOps(log)
        ops.alloc, ops.zp = alloc, zp
        thread = SD.SyncExecutor()
        rt = fs.SeatRuntime(zp, alloc, fs.SeatMapper(ops, lambda: thread, notify=lambda k: None), per_pair_mib={0: PAIR}, boss=boss, fence=lambda: SD.Fence(log))
        rt.hold_ex, rt.driver_free = ex, self.free
        fs.install(rt)
        monkeypatch.setattr(boss, "seat_waiters", [rt._waiter])                                         # (``formhp_seats.build_host``'s own registration)
        rt.engage(0)
        rt.tick(0)
        rt.mapped_pairs = rt._cap_pairs = 2
        self.rt = rt
        self.rest = FLOOR + over - self.free()
        vh.arm(0, 32607.0).measure(free_mib=self.free(), src={"frei": "test"})
        self.t = 100.0
        monkeypatch.setattr(fs, "time", types.SimpleNamespace(monotonic=lambda: self.t, perf_counter=lambda: self.t))
        assert rt.granted == 6

    def free(self):
        return self.rest - self.ex.arena.mapped(int(self.ex.k)) / MIB - PAIR * (self.rt.mapped_pairs if self.rt is not None else 2)

    def tiers(self):
        return np.array(self.w.mirror.tier_of)

    def want(self, n=8):
        """The admission's ask, as ``Scheduler.get_num_allocatable_reqs`` makes it, and the map thread's answer."""
        self.rt.live = 6
        self.rt.want(n)
        self.rt.tick(6, need=n)
        return self.rt.granted


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_SEAT_REASK_S", raising=False)
    monkeypatch.setitem(ke._INSTALLED, "ex", ke._INSTALLED["ex"])                         # the worlds install their arena: put back what stood there
    yield
    fs.reset_for_tests()
    vh.reset_for_tests()


def _down(before, after):
    """{layer: experts that left the 5090}"""
    return {l: sorted(np.flatnonzero((before[l] == ke.TIER_HOST) & (after[l] != ke.TIER_HOST)).tolist()) for l in range(before.shape[0])}


# ---------------------------------------------------------------------------------------------------------------------------- the device's second, asked again
def test_the_device_second_the_seat_opens_two_seconds_after_the_requests_came(monkeypatch):
    w = _World(monkeypatch, over=59.0)
    w.busy = "FORMHP-KVELASTIC: a map-up to 101 rows runs on the map thread (committed at the next round boundary)"
    assert w.want() == 6 and w.rt._blocked_n == 8                                  # 59 MiB: nothing given
    w.rest -= 59.0
    asks = w.boss.counters["seat_book"]
    w.t += 0.3
    assert w.want() == 6 and w.boss.counters["seat_book"] == asks                  # 0 MiB, asked a moment ago: the cheap answer
    w.t += 0.8
    assert w.want() == 6 and w.boss.counters["seat_book"] == asks + 1              # a second is over: asked again, the map-up still runs
    w.busy = None
    w.t += 1.0
    assert w.free() == pytest.approx(FLOOR)                                        # not one free MiB over the floor -- the experts have to give
    assert w.want() == 8 and w.rt._blocked_n == 0 and w.free() >= FLOOR            # ... and in the same answer the seats open


def test_what_the_experts_gave_counts_in_the_same_answer(monkeypatch):
    w = _World(monkeypatch, over=0.0)
    g = w.boss.seat_book(w.rt._ask(8, {0: PAIR}, "admission: 8 seats wanted, 6 granted"))
    assert g.ok and g.rule == "erkundung" and "780 MiB über dem Boden" in g.reason, g.reason      # three levels of 260 MiB, measured after the give


def test_one_missing_mib_is_no_refusal(monkeypatch):
    w = _World(monkeypatch, over=701.0, grown=0)                                   # the experts stand at their plan: nothing "above" it to give
    k0, before = w.ex.k, w.tiers()
    assert w.want() == 8
    assert w.ex.k == k0 - 1 and w.free() >= FLOOR                                  # one row of every layer, the seat pair's own place
    assert {l: len(v) for l, v in _down(before, w.tiers()).items()} == {0: 1, 1: 1}
    assert w.rt._hold_mib > 0


# ------------------------------------------------------------------------------------------------------------------------------------- who goes, and where to
def test_the_coldest_of_every_layer_go_the_same_number_each(monkeypatch):
    w = _World(monkeypatch, over=0.0)
    before = w.tiers()
    host = {l: np.flatnonzero(before[l] == ke.TIER_HOST).tolist() for l in range(w.w.L)}
    assert w.want() == 8
    for l, gone in _down(before, w.tiers()).items():
        assert len(gone) == 3 and gone == sorted(sorted(host[l], key=lambda e: (w.w.heat[l][e], e))[:3]), (l, gone)


def test_without_a_free_partner_place_the_seat_waits_and_no_expert_leaves(monkeypatch, caplog):
    w = _World(monkeypatch, over=0.0, places=40)
    w.places[1] = 2                                                               # layer 1: three would have to go, two find a place
    before, cap = w.tiers(), w.ex.arena.k_cap
    caplog.set_level("INFO", logger=fs.logger.name)
    assert w.want() == 6
    assert (w.tiers() == before).all() and w.ex.arena.k_cap == cap                # nothing moved for a seat that does not come
    assert "1 der verdrängten Experten hätten keinen freien Platz auf einer Partnerkarte, die CPU bekommt keinen" in caplog.text
    w.places[1] = 3
    w.t += 1.1
    assert w.want() == 8                                                          # a place came free: the next ask, a second later


def test_experts_that_wait_on_the_cpu_already_count_for_the_places(monkeypatch):
    w = _World(monkeypatch, over=0.0, grown=1)
    cpu = int(np.count_nonzero(w.tiers()[0] == ke.TIER_CPU))
    assert cpu > 0
    w.places = {0: 3 + cpu, 1: 40}
    assert w.ex.victims_without_place(PAIR) == 0
    w.places[0] -= 1
    assert w.ex.victims_without_place(PAIR) == 1


def test_the_row_every_card_keeps_empty_for_its_exchange_is_no_place():
    drv = types.SimpleNamespace(room_places_by_layer=lambda lend: {(0, 1): 1, (0, 4): 1, (0, 5): 42, (1, 5): 3})
    assert ke._places_to_live_in(drv) == {0: 41, 1: 2} and ke._places_to_live_in(None) is None


def test_the_displaced_land_on_the_partner_cards_the_slow_v100_included(monkeypatch):
    """The exchange's own rig (its driver, its lanes): one more expert of every layer goes down for a seat; a few boundaries later the CPU tier is empty."""
    CF = _load("_seat_room_exchange", "test_formhp_cpufirst_ringskip_1129.py")
    rig = CF._rig(monkeypatch)
    T = lambda: np.array(rig.w.mirror.tier_of)
    before = T()
    a, k = rig.ex.arena, int(rig.ex.k)
    rig.ex.set_seat_hold(int(a.mapped(k) - a.mapped(k - 2)))                      # the seat's place: two rows of every layer, the first is the exchange's empty one
    gone = {l: v for l, v in _down(before, T()).items() if v}
    assert gone and all(len(v) == 1 for v in gone.values()), gone
    assert all(int(T()[l][e]) == ke.TIER_CPU for l, v in gone.items() for e in v)                    # its copy in the RAM serves at once ...
    n = 0
    while CF._cpu(rig) and n < 60:
        rig.boundary()
        n += 1
    where = {int(T()[l][e]) for l, v in gone.items() for e in v}
    assert not CF._cpu(rig) and where <= {ke.TIER_PEER1, ke.TIER_PEER2} and ke.TIER_PEER2 in set(T().ravel().tolist()), (n, where)   # ... and it goes to a card (tier 2 = the rig's V100)
    rig.finish()


def test_the_place_goes_back_when_the_seats_close(monkeypatch):
    w = _World(monkeypatch, over=701.0, grown=0)
    k0 = w.ex.k
    assert w.want() == 8 and w.ex.k == k0 - 1
    w.rt.note_request_end()
    for _ in range(4):
        w.rt.tick(2, need=2)
    assert w.rt.granted < 8 and w.ex.seat_hold == 0 and w.ex.k >= k0                                 # the experts have their row again, and what the closed seats left besides


# ------------------------------------------------------------------------------------------------------------------------------- a prompt pass in the same moment
def _ledger(monkeypatch, **scopes):
    """The card's books with these scopes open (``formhp_vram_ledger`` reads them; the names are its own)."""
    import threading

    led = types.SimpleNamespace(_lock=threading.Lock(), scopes=dict(scopes), lent={k for k in scopes if k.startswith(vl.ROOM_SCOPE_PREFIX)})
    monkeypatch.setitem(vl._CARD, "ledger", led)
    return led


def test_a_seat_does_not_take_the_room_of_an_open_prompt_pass(monkeypatch, caplog):
    """23.12.: 1528 MiB lent to a pass that needs 383 -- a seat pair was mapped in between, 251 MiB stayed at the pass's peak."""
    w = _World(monkeypatch, over=1000.0, grown=0)
    before = w.tiers()
    led = _ledger(monkeypatch, **{vl.PREFILL_CHUNK_SCOPE_PREFIX + " (FORMHP-CHUNK-FIT need)": 383.0, vl.ROOM_SCOPE_PREFIX: 900.0})
    caplog.set_level("INFO", logger=fs.logger.name)
    assert vl.open_need_in_room_mib() == 383.0
    ok, why = w.rt._phys_fits(PAIR)
    assert ok is False and "+ 383 MiB of the room lent to the open prompt pass" in why                 # 1000 - 702 = 298 over the floor, the pass takes 383 of it
    assert w.want() == 6 and w.free() - 383.0 >= FLOOR and (w.tiers() == before).all()                 # the pass keeps its bytes, no expert goes for the seat meanwhile
    led.scopes.clear()                                                                                 # the pass is over
    w.t += 1.1
    assert w.want() == 8 and w.free() >= FLOOR


def test_a_prompt_pass_does_not_count_the_pages_a_seat_is_about_to_get(monkeypatch):
    from flliper.srt import formhp_chunk_fit as cf

    w = _World(monkeypatch, over=2000.0, grown=0)
    for name in ("fill_transient_bytes", "user_reserve_bytes", "ceiling_mapup_pending_bytes", "_alias_free_bytes"):
        monkeypatch.setattr(cf, name, lambda: 0)
    monkeypatch.setattr(cf, "side_transient_bytes", lambda: (0, 0))
    card = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: True, mem_get_info=lambda *a: (int(w.free() * MIB), 32607 * MIB)))
    free = cf.measure_event_avail(card)["avail_mib"]
    thread = w.rt.mapper.executor()
    thread.hold = True                                                                                 # the map thread has the job and has not begun
    w.rt.live = 6
    w.rt.want(8)
    assert w.rt.inflight is not None and fs.map_pending_mib() == PAIR
    assert cf.measure_event_avail(card)["avail_mib"] == pytest.approx(free - PAIR)                     # still free at the driver, no longer for a pass
    thread.release()
    w.rt.tick(6, need=8)
    assert w.rt.granted == 8 and fs.map_pending_mib() == 0.0
    assert cf.measure_event_avail(card)["avail_mib"] == pytest.approx(w.free())                        # the pages lie there: the driver says so, nothing is taken off twice
    import inspect

    assert "ceiling_mapup_pending_bytes() + seat_map_pending_bytes()" in inspect.getsource(cf.ChunkFit.decide)       # the pass's own decision takes the same term off


# ------------------------------------------------------------------------------------------------------------------------------------------- who waits asks again
def test_the_waiter_asks_at_the_latest_after_a_second_and_not_before(monkeypatch):
    w = _World(monkeypatch, over=0.0)
    w.busy = "a map-up runs"
    w.want()
    assert w.rt.waiter_due() is False and fs.waiter_due() is False
    w.t += 0.99
    assert fs.waiter_due() is False
    w.t += 0.02
    assert fs.waiter_due() is True
    monkeypatch.setenv("FLLIPER_FORMHP_SEAT_REASK_S", "0")                         # events only, as before
    assert fs.waiter_due() is False
    w.rt.event("request_end")
    assert fs.waiter_due() is True


def test_the_gates_memo_does_not_keep_the_second_ask_away(monkeypatch):
    """The scheduler's own admission gate: ``batch_is_full`` was written with six seats, no seat came since -- but the refused pair may be asked for again."""
    FF = _load("_seat_room_gate", "test_formhp_fullflag_1108.py")
    w = _World(monkeypatch, over=0.0)
    w.busy = "a map-up runs"
    h = FF.G._gate_holder(waiting_queue=[FF.G._Req("q0"), FF.G._Req("q1")], allocatable=0)
    h.min_free_slots_delayer = None
    h._maybe_yield_parked_carrier = types.MethodType(sm.Scheduler._maybe_yield_parked_carrier, h)
    h.get_num_allocatable_reqs = lambda running_bs=0: int(fs.admission_cap(h, int(running_bs))) - int(running_bs)

    def past(*a, **k):
        raise FF._PastTheCountGate()

    h.policy = types.SimpleNamespace(calc_priority=past)
    b = FF._Batch([FF._Req(f"r{i}") for i in range(6)])

    def look():
        try:
            h._get_new_batch_prefill_raw(None, b)
        except FF._PastTheCountGate:
            return "past"
        return h._admission_decline_note

    assert look() == "gate=no_allocatable_reqs(running_bs=6)" and b.batch_is_full is True
    asks = w.boss.counters["seat_book"]
    w.t += 0.5
    assert look().startswith("gate=batch_full_or_empty_queue(batch_is_full=1") and w.boss.counters["seat_book"] == asks
    w.busy = None
    w.t += 0.6
    assert look() == "past" and w.boss.counters["seat_book"] == asks + 1 and w.rt.granted == 8 and b.batch_is_full is False     # asked again, and (this map thread is quick) both go in


def test_the_decode_run_ends_for_the_second_ask_after_a_second(monkeypatch):
    """The C++ decode run (its real step, a stand-in engine): six of six seats taken, two requests wait for the refused pair -- the run goes on for a second, then the pass asks."""
    R = _load("_seat_room_run", "test_formhp_seatbundle_1108.py")
    monkeypatch.setenv("FLLIPER_FORMHP_CXXRUN_FULL_REEVAL_S", "0")                                     # no other end: only the seat decides
    monkeypatch.setattr(rs, "time", R._Clock(0.002))
    w = _World(monkeypatch, over=0.0)
    w.busy = "a map-up runs"
    w.want()
    st, sched, drv, _b = R._world(n_run=6, seats=6, waiting=2)
    t0 = w.t
    while rs.loop_step(sched):
        w.t += 0.02                                                                                   # three iterations a round of 60 ms
        assert drv.done < 60
    assert 1.0 <= w.t - t0 < 1.2 and st.nr_src == {"seat_again": 1}, (w.t - t0, st.nr_src)
    monkeypatch.setenv("FLLIPER_FORMHP_SEAT_REASK_S", "0")                                             # as before: the run goes on to its end
    st2, sched2, drv2, _b = R._world(n_run=6, seats=6, waiting=2)
    while rs.loop_step(sched2):
        w.t += 0.02
    assert drv2.done == drv2.grant and not st2.nr_src
    rs.reset_for_tests()


# ------------------------------------------------------------------------------------------------------- the same bytes given twice (start 11, 23.12.)
def _event_card(w, monkeypatch, cache=0.0):
    """The surplus event's own measurement (``formhp_chunk_fit.measure_event_avail``) on this card; its question "can a prefill start?" is the scheduler's (``prefill_can_start`` -> the seat count ->
    ``admission_cap`` -> ``want``). ``cache`` MiB lie in torch's cache as whole free segments until ``empty_cache``."""
    import torch

    from flliper.srt import formhp_chunk_fit as cf
    from flliper.srt import formhp_scheduler_hooks as hooks

    for name in ("fill_transient_bytes", "user_reserve_bytes", "_alias_free_bytes"):
        monkeypatch.setattr(cf, name, lambda: 0)
    monkeypatch.setattr(cf, "side_transient_bytes", lambda: (0, 0))
    monkeypatch.setattr(cf, "_drvroom_line_bytes", lambda: int(FLOOR * MIB))
    box = types.SimpleNamespace(cache=float(cache))
    w.rt.torch_cache_returnable = lambda: box.cache

    def empty():
        w.rest, box.cache = w.rest + box.cache, 0.0

    monkeypatch.setattr(torch.cuda, "empty_cache", empty)
    card = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: True, mem_get_info=lambda *a: (int(w.free() * MIB), 32607 * MIB)))
    monkeypatch.setattr(w.boss, "surplus_probe", lambda: cf.measure_event_avail(card))
    sched = types.SimpleNamespace(chunked_req=None, waiting_queue=[object(), object()], running_batch=types.SimpleNamespace(reqs=[object()] * 6), last_batch=None)
    sched.get_num_allocatable_reqs = lambda bs, slot_held=0: max(0, int(fs.admission_cap(sched, int(bs))) - int(bs))
    for k in ("fn", "tid", "said", "said_old"):
        monkeypatch.setitem(cf._STARTABLE, k, cf._STARTABLE.get(k))
    cf.set_prefill_startable(lambda: hooks.prefill_can_start(sched))
    return sched


def test_the_surplus_event_counts_the_seat_its_own_question_opened(monkeypatch):
    """A pair's map is done, the experts' event asks for what is left: 759 MiB free, 584 in torch's cache. The measurement's last question booked the next pair (702 MiB, the cache handed back for it)
    and the figure from before it gave the experts 244 of the same bytes: 397 MiB at the next pass's peak."""
    w = _World(monkeypatch, over=359.0, grown=0)
    _event_card(w, monkeypatch, cache=584.0)
    thread, cap = w.rt.mapper.executor(), w.ex.arena.k_cap
    thread.hold = True                                                                                 # the map thread has the job and has not begun
    from flliper.srt import formhp_chunk_fit as cf

    m = w.boss.surplus_probe()
    assert w.rt.inflight is not None and list(w.rt.inflight.pairs) == [2] and fs.map_pending_mib() == PAIR
    assert m["avail_mib"] == pytest.approx(FLOOR + 359.0 + 584.0 - PAIR)                               # read behind the question: the cache is back, the pair is taken off
    w.boss.surplus_event("seat-served")
    w.ex.land()
    assert w.ex.arena.k_cap == cap
    thread.release()
    w.rt.tick(6, need=8)
    assert w.rt.granted == 8 and w.free() == pytest.approx(FLOOR + 241.0) and cf.prefill_startable_now()[1] is True


def test_a_seat_opened_inside_the_measurement_stops_the_growth_whatever_the_figure_says(monkeypatch):
    w = _World(monkeypatch, over=2000.0, grown=0)
    _event_card(w, monkeypatch)
    thread, cap, real = w.rt.mapper.executor(), w.ex.arena.k_cap, w.boss.surplus_probe
    thread.hold = True
    monkeypatch.setattr(w.boss, "surplus_probe", lambda: {**(real() or {}), "avail_mib": FLOOR + 2000.0})   # a figure from before the question
    w.boss.surplus_event("seat-served")
    w.ex.land()
    assert w.rt.inflight is not None and w.ex.arena.k_cap == cap and w.ex._surplus_due == "seat-served"     # remembered: the end of the map brings it again
    thread.release()
    w.rt.tick(6, need=8)
    monkeypatch.setattr(w.boss, "surplus_probe", real)
    w.boss.surplus_event("nachgeholt:seat-served")
    w.ex.land()
    assert w.rt.granted == 8 and w.ex.arena.k_cap > cap and w.free() >= FLOOR                               # now the experts take what is really left


def test_a_seat_refused_inside_the_measurement_keeps_the_bytes_it_waits_for(monkeypatch):
    w = _World(monkeypatch, over=359.0, grown=0, places=0)                                                  # nobody has a place on a partner card: the pair is refused
    _event_card(w, monkeypatch)
    cap = w.ex.arena.k_cap
    w.boss.surplus_event("room_landed")
    w.ex.land()
    assert w.rt._blocked_n == 8 and w.rt.inflight is None and w.ex.arena.k_cap == cap


@pytest.mark.parametrize("lands_after", [0.0, 0.2, 0.7])
def test_eight_at_once_while_380_mib_go_back_to_the_experts(monkeypatch, lands_after):
    """A seat's pages come to the card when the approved give is done; while a move the other way runs the seat waits those moments, it is not refused. No reserve is raised for it."""
    from flliper.srt import formhp_chunk_fit as cf

    BACK = 380.0
    w = _World(monkeypatch, over=1733.0, grown=3, level=126.6)                                              # 2133 MiB free, two seats open, eight wanted ...
    _event_card(w, monkeypatch)
    w.rt.mapped_pairs = w.rt._cap_pairs = 0
    w.rest -= 2 * PAIR
    assert w.free() == pytest.approx(FLOOR + 1733.0) and w.rt.granted == 2
    box = types.SimpleNamespace(coming=BACK)                                                                # ... and three levels on their way to the experts: free at the driver, spoken for
    w.busy, w.ex._mapup = "FORMHP-KVELASTIC: a map-up to 136 rows runs on the map thread (committed at the next round boundary)", {"k_to": 136}
    monkeypatch.setattr(cf, "ceiling_mapup_pending_bytes", lambda: int(box.coming * MIB))
    least, seen, t0 = 1e9, [], w.t
    while w.t - t0 < 4.0 and w.rt.granted < 8:
        if box.coming and w.t - t0 >= lands_after:
            w.rest, box.coming, w.busy, w.ex._mapup = w.rest - box.coming, 0.0, None, None                  # they are there
        w.rt.live = 2
        w.rt.want(8)
        w.rt.tick(2, need=8)
        least = min(least, w.free() - box.coming)
        seen.append((round(w.t - t0, 2), w.rt.granted, round(w.free() - box.coming - FLOOR)))
        w.t += 0.02
    assert w.rt.granted == 8 and w.t - t0 < lands_after + 1.2, seen
    assert least >= FLOOR, (least, seen)
    assert all(g < 8 for t, g, _f in seen if t < lands_after), seen                                         # the last pair not before the move was over


# ---------------------------------------------------------------------------------------------- a pair that lands while somebody counts (the same class, searched for)
def test_a_pair_whose_map_ends_between_the_two_reads_is_taken_off_all_the_same(monkeypatch):
    """The map thread ends a job whenever it is done. Read as free (its pages not laid yet) and then as "nothing on its way" (its end came in between), the pair's 702 MiB were free for a pass."""
    import inspect

    from flliper.srt import formhp_chunk_fit as cf

    w = _World(monkeypatch, over=2000.0, grown=0)
    for name in ("fill_transient_bytes", "user_reserve_bytes", "ceiling_mapup_pending_bytes", "_alias_free_bytes"):
        monkeypatch.setattr(cf, name, lambda: 0)
    monkeypatch.setattr(cf, "side_transient_bytes", lambda: (0, 0))
    thread = w.rt.mapper.executor()
    thread.hold = True
    w.rt.live = 6
    w.rt.want(8)
    assert fs.map_pending_mib() == PAIR

    def read(*a):
        now = w.free()
        thread.release()                                                                               # right behind the driver's answer
        return int(now * MIB), 32607 * MIB

    card = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: True, mem_get_info=read))
    assert cf.measure_event_avail(card, with_startable=False)["avail_mib"] == pytest.approx(FLOOR + 2000.0 - PAIR)
    assert fs.map_pending_mib() == 0.0
    src = inspect.getsource(cf.ChunkFit.decide)                                                        # a prompt pass's own decision reads in the same order
    assert src.index("seat_map_pending_bytes()") < src.index("_driver_free(torch)")


def test_a_page_of_the_seats_voids_the_side_threads_free_figure(monkeypatch):
    """A round-path decision takes a free figure up to 0.1 s old while no page came or went. The seats' state pages and their ring go through ``VmmDriver``, which told nobody."""
    import time

    from flliper.srt import formhp_side_mem as side
    from flliper.srt import formhp_vram_mapper as vm

    class _Fn:
        def __call__(self, *a):
            return 0

    class _Lib:
        def __getattr__(self, n):
            setattr(self, n, _Fn())
            return self.__dict__[n]

    drv = vm.VmmDriver(_Lib())
    monkeypatch.setattr(side, "mem_on", lambda: True)
    monkeypatch.setattr(side, "_kick", lambda *a, **k: None)
    monkeypatch.setattr(side, "_res_alloc", lambda torch, need_alloc=True: (0, 0))
    monkeypatch.setattr(side, "_direct_free", lambda torch: (111, 222))

    def sampled():
        monkeypatch.setattr(side.LAST, "sample", (time.monotonic() + 60.0, 999 * MIB, 32607 * MIB, 0, 0, side.LAST.epoch, None, 0.0))   # (never stale in here)
        return side.driver_free(object())[0]

    assert sampled() == 999 * MIB
    drv.create(2 * MIB, False, 0)
    assert side.driver_free(object())[0] == 999 * MIB                                                  # a page of the host's memory changes nothing on the card
    drv.create(2 * MIB, True, 0)
    assert side.driver_free(object()) == (111, 222)
    assert sampled() == 999 * MIB
    drv.unmap(1 << 30, 2 * MIB)
    assert side.driver_free(object()) == (111, 222)


# ------------------------------------------------------------------------------------------------------------------------------------- first they move, then the rows go
class _Moving:
    """``HostKvElastic.clear_rows_for`` with a script: what it says at each question."""

    def __init__(self, *says):
        self.says, self.asked = list(says), []

    def __call__(self, mib):
        self.asked.append(float(mib))
        return self.says.pop(0) if len(self.says) > 1 else self.says[0]


def test_the_seat_waits_until_nobody_stands_in_its_rows_and_opens_at_the_bell(monkeypatch, caplog):
    w = _World(monkeypatch, over=0.0)
    way = _Moving(("moving", "12 of 12 expert(s) still on the 5090, 12 on their way"), ("ready", "12 expert(s) moved in 400 ms"))
    monkeypatch.setattr(w.ex, "clear_rows_for", way, raising=False)
    before, cap = w.tiers(), w.ex.arena.k_cap
    caplog.set_level("INFO", logger=fs.logger.name)
    assert w.want() == 6 and way.asked == [PAIR + vh.SEAT_LACK_MARGIN_MIB]
    assert (w.tiers() == before).all() and w.ex.arena.k_cap == cap and w.free() == pytest.approx(FLOOR)     # nobody left, no row went, no page came
    assert "erst umziehen, dann abgeben: 12 of 12 expert(s) still on the 5090" in caplog.text and w.rt.seat_wait_pending()
    monkeypatch.setattr(w.rt, "_hold_sig_now", lambda: object())                                             # (experts on the move: the arena's signature moves with each)
    for _ in range(3):
        w.t += 0.1
        assert w.want() == 6 and len(way.asked) == 1                                                         # not asked at every one of them
    fs.note_rows_cleared()
    assert fs.waiter_due() is True
    assert w.want() == 8 and len(way.asked) == 2 and w.free() >= FLOOR


def test_without_the_bell_it_asks_again_after_a_second(monkeypatch):
    w = _World(monkeypatch, over=0.0)
    way = _Moving(("moving", "x"), ("ready", "y"))
    monkeypatch.setattr(w.ex, "clear_rows_for", way, raising=False)
    assert w.want() == 6
    w.t += 1.1
    assert w.want() == 8


def test_pages_that_have_their_bytes_wait_for_no_expert(monkeypatch):
    """759 MiB free and 584 in the cache: the pair fits. The plan line would have experts leave for it -- it is a target of the planning, no gate."""
    w = _World(monkeypatch, over=359.0, grown=3)
    _event_card(w, monkeypatch, cache=584.0)
    way = _Moving(("moving", "x"))
    monkeypatch.setattr(w.ex, "clear_rows_for", way, raising=False)
    before = w.tiers()
    assert w.want() == 8 and (w.tiers() == before).all() and w.free() >= FLOOR


def test_a_move_that_never_ends_holds_the_seat_for_three_seconds_and_is_named(monkeypatch, caplog):
    w = _World(monkeypatch, over=0.0)
    monkeypatch.setattr(w.ex, "clear_rows_for", _Moving(("moving", "the exchange stands")), raising=False)
    monkeypatch.setattr(vh, "time", types.SimpleNamespace(monotonic=lambda: w.t, perf_counter=lambda: w.t, time=lambda: w.t))
    caplog.set_level("INFO", logger=vh.logger.name)
    t0 = w.t
    while w.want() == 6:
        w.t += 0.25
        assert w.t - t0 < 6.0
    assert 3.0 <= w.t - t0 <= 4.3 and "SEAT-MOVE-WAIT EXHAUSTED" in caplog.text and w.free() >= FLOOR


def _under(w, monkeypatch, short, free):
    """At rest: the books stand ``short`` MiB under the hard line, the driver has ``free`` MiB."""
    monkeypatch.setattr(w.boss, "surplus_probe", lambda: {"avail_mib": FLOOR - short, "line_mib": FLOOR, "free_mib": free, "prefill_waits": False, "note": "test"})
    monkeypatch.setattr(w.boss, "books_laid_fn", lambda: 0, raising=False)


def test_under_the_line_the_experts_move_before_the_rows_go(monkeypatch, caplog):
    """A give that no seat asked for waits for them too -- the missing MiB are booked, not taken."""
    w = _World(monkeypatch, over=2000.0, grown=3)
    _under(w, monkeypatch, short=200.0, free=1100.0)
    way = _Moving(("moving", "8 of 8 expert(s) still on the 5090"), ("ready", "8 expert(s) moved in 300 ms"))
    monkeypatch.setattr(w.ex, "clear_rows_for", way, raising=False)
    before, cap = w.tiers(), w.ex.arena.k_cap
    caplog.set_level("INFO", logger=vh.logger.name)
    w.boss.surplus_event("room_landed")
    assert way.asked == [200.0] and w.ex.arena.k_cap == cap and (w.tiers() == before).all() and not w.boss.counters.get("surplus_under_line")
    fs.note_rows_cleared()                                                                                   # the bell: nobody waits for a seat, the give comes again
    if w.ex._surplus_due:
        w.ex.surplus_deliver()
    assert len(way.asked) == 2 and w.ex.arena.k_cap < cap and w.boss.counters["surplus_under_line"] == 1
    fs.note_rows_cleared()
    assert len(way.asked) == 2                                                                               # once: a later bell is somebody else's


@pytest.mark.parametrize("free, says, why", [(390.0, ("moving", "x"), "nur 390 MiB frei"), (1100.0, ("no_place", "3 expert(s) would find no place"), "would find no place"), (None, ("moving", "x"), "")])
def test_under_the_line_the_rows_go_at_once_when_it_is_tight_or_nobody_can_move(monkeypatch, free, says, why):
    w = _World(monkeypatch, over=2000.0, grown=3)
    _under(w, monkeypatch, short=200.0, free=free)
    monkeypatch.setattr(w.ex, "clear_rows_for", _Moving(says), raising=False)
    said, cap = [], w.ex.arena.k_cap
    monkeypatch.setattr(vh._LOG, "emit", said.append)
    w.boss.surplus_event("room_landed")
    assert w.ex.arena.k_cap < cap
    assert not why or any("entscheidung=sofort" in l and why in l and "es fehlen 200 MiB" in l for l in said), said


def test_under_the_line_a_move_without_end_is_given_up_after_three_seconds(monkeypatch):
    w = _World(monkeypatch, over=2000.0, grown=3)
    _under(w, monkeypatch, short=200.0, free=1100.0)
    monkeypatch.setattr(w.ex, "clear_rows_for", _Moving(("moving", "the exchange stands")), raising=False)
    monkeypatch.setattr(vh, "time", types.SimpleNamespace(monotonic=lambda: w.t, perf_counter=lambda: w.t, time=lambda: w.t))
    cap, t0 = w.ex.arena.k_cap, w.t
    while w.ex.arena.k_cap == cap and w.t - t0 < 10.0:
        w.boss.surplus_event("room_landed")
        w.t += 0.5
    assert 3.0 < w.t - t0 <= 4.5, w.t - t0


def test_no_place_is_the_old_answer_and_a_seat_of_the_base_goes_on(monkeypatch):
    w = _World(monkeypatch, over=0.0)
    w.rt.live = 4
    monkeypatch.setattr(w.ex, "clear_rows_for", _Moving(("no_place", "3 expert(s) would find no place")), raising=False)
    assert w.boss.seat_book(w.rt._ask(6, {0: PAIR}, "test")).ok                                              # what always ran runs on
    w2 = _World(monkeypatch, over=0.0)
    monkeypatch.setattr(w2.ex, "clear_rows_for", _Moving(("no_place", "3 expert(s) would find no place")), raising=False)
    assert w2.want() == 6 and w2.rt._blocked_n == 8                                                          # above it no expert is left on the CPU for a seat


# --------------------------------------------------------------------------------------------------------------------------------------------- what stays as it was
def test_a_measured_loss_holds_no_request_back_and_a_seat_of_the_base_is_untouched(monkeypatch):
    w = _World(monkeypatch, over=0.0)
    w.rt.live = 6
    for _ in range(4):
        w.boss.note_seat_window(48, 44.5)
        w.boss.note_seat_window(64, 90.0)                                         # eight are slower than six together: measured
    g = w.boss.seat_book(w.rt._ask(8, {0: PAIR}, "test"))
    assert g.ok and g.rule == "erkundung"                                          # (test_formhp_qwen_seat_price_1223: a price is named, it decides against nobody who waits)
    w2 = _World(monkeypatch, over=0.0)
    w2.places = {0: 0, 1: 0}
    w2.rt.live = 4
    assert w2.boss.seat_book(w2.rt._ask(6, {0: PAIR}, "test")).ok                  # what always ran runs on, whatever the places say


def test_counter_check_with_the_old_figure_the_seat_is_refused_beside_the_bytes(monkeypatch):
    w = _World(monkeypatch, over=0.0)
    real = w.boss.surplus_probe
    calls = []

    def stale():
        calls.append(1)
        m = dict(real())
        if len(calls) == 2:
            m["avail_mib"] = FLOOR                                                # the measurement after the give shows the state before it, as on the device
        return m

    w.boss.surplus_probe = stale
    monkeypatch.setattr(type(w.rt), "_ask", lambda self, n, mib, why, fits=False, rungs=False: vh.SeatAsk(n_live=6, n_want=n, mib=dict(mib), why=why, base=6))      # ... and no asker that makes room
    assert w.want() == 6 and w.free() >= FLOOR + 702.0
