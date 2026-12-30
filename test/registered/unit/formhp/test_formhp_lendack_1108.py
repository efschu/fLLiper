# SPDX-License-Identifier: Apache-2.0
"""formhp-lendack-1108 ROOM-WANT: a refused prefill chunk room is granted at its NEXT decision -- the swap cascade sends no record with a
long ack (PREPARE / LAND / first COMMIT) between two room decisions. CPU only, one file, plain pytest (never -n).

230v7n (2cfdde218, boot ..._1108_104739): 63 chunk rooms "ElasticRefused: the last table record is not acked by both peers yet"; ackbell
waits=0 all boot (the open record was never a PREPARE); table-ack LAND p90 1.5-3.8 s against COMMIT p90 <= 38 ms; the same
record 3 (job 1's LAND) open over 7 decisions refusals right before jobs 25 / 28 / 29 committed. ``hold`` stopped only new
jobs and was released at every tick start: the job in flight sent its next record before the next decision.

Pinned:
  * the replay: LAND open -> decision 1 refused, named (kind, record, age); the LAND's ack lands; the cascade's next LAND is HELD;
    decision 2 lends; after it the LAND goes out (RED with FLLIPER_FORMHP_LENDACK=0 = the old order: decision 2 refused again);
  * the first COMMIT part, a new job and both PREPARE sends are held the same way; a V100 room job never; the flag ends at the next
    decision or lapses after the bound;
  * a PREPARED job: the room's grow waits for the PREPARE's ack (await_prepare_ack) and keeps the job, homes protected; a non-room ready
    refuses at once as before;
  * the instrument (refusal text, grant text, boot totals) and the default ON.
"""

from __future__ import annotations

import importlib.util
import inspect
import os
import sys
import threading
import time
import types
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.srt import formhp_lendack as la  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as sc  # noqa: E402
from flliper.srt.layers.moe.expert_heat_migration import TIER_CPU, TIER_HOST  # noqa: E402
from flliper.srt.layers.moe.formhp_control import KIND_COMMIT, KIND_LAND, KIND_PREPARE  # noqa: E402
from flliper.srt.layers.moe.formhp_tier_map import ExpertTierMap  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _sibling(name):
    spec = importlib.util.spec_from_file_location(f"_la_{name}", Path(__file__).with_name(f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


KV = _sibling("test_formhp_kv_elastic_1026")


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    for k in ("FLLIPER_FORMHP_LENDACK", "FLLIPER_FORMHP_LENDACK_BOUND_S", "FLLIPER_FORMHP_KV_PROTECT_JOB"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(ke, "ahead_on", lambda: False)
    monkeypatch.setattr(ke, "FILL_MAX_MS", 1e9)
    ke.set_boot_tokens(None)
    ke.install(None)
    la.reset_for_tests()
    yield
    ke.set_boot_tokens(None)
    ke.install(None)
    la.reset_for_tests()


class _Ctl:
    """HostControl's one-record-outstanding contract: ``send`` refuses while the last record is not acked; ``ack()`` = the peers' ack."""

    def __init__(self):
        self.n_sent = self.n_acked = 0
        self.last_kind, self.t_sent, self.sent, self.gate = KIND_COMMIT, 0.0, [], None
        self._lk = threading.Lock()

    def acked(self) -> bool:
        with self._lk:
            return self.n_acked >= self.n_sent

    def send(self, cells, fp_after, *, kind=KIND_COMMIT, job=0):
        assert self.acked(), "one record may be outstanding (FormhpPublishBusy)"
        with self._lk:
            self.n_sent += 1
            self.last_kind, self.t_sent = int(kind), time.monotonic()
            self.sent.append((int(kind), int(job)))
        return self.n_sent

    def ack(self):
        with self._lk:
            self.n_acked = self.n_sent


def _tmap():
    L, E = 2, 12
    return ExpertTierMap(torch.zeros((L, E), dtype=torch.uint8), torch.full((L, E), -1, dtype=torch.int16),
                         torch.full((L, E), -1, dtype=torch.int32))


def _flip_job(jid, room=None):
    """A flip job whose up staging finished: one 3080 -> CPU leg to land (DOWN mailbox slot 0 -> CPU row 4)."""
    return types.SimpleNamespace(id=jid, flip=True, land_sent=False, down=[(0, 0, 0, 3, 2, 1)], bdown=[],
                                 flip_dst={(0, 3): (TIER_CPU, 4)}, cdirect=set(), path={}, room=room, programs=[],
                                 moves=[(0, 3, 2, 1, TIER_CPU, 4), (1, 6, TIER_HOST, 0, TIER_CPU, 7)])


def _driver(ctl, state, job):
    d = sc.CascadeSwapDriver.__new__(sc.CascadeSwapDriver)
    d.state, d.disabled, d.skips, d.job = state, None, {"publish_busy": 0}, job
    d._done, d._tick_ev = threading.Event(), threading.Event()
    d._done.set()
    d._commit_fence = lambda: None
    d._cancel = False
    d._bg_error = d._up_error = None
    d.note_kv_grow = lambda why="grow": None
    d.control, d.live_map, d.mailbox = ctl, _tmap(), types.SimpleNamespace(bar=None)
    d.executor = None
    return d


def _room_world(ctl, d):
    w = KV._card_world()
    rt = types.SimpleNamespace(next_layer=0)
    w.ex.ready_room = lambda: ke.cascade_ready(d, ctl, rt, room=True)  # build_for_host's wiring
    w.ex.lendack_drv = d
    return w


def _decide(w, d, nbytes=600):
    """One chunk-room decision: ChunkFit.room's start (next_decision) + its grow (set_transient -> _room_grow -> grow(why='room'))."""
    la.next_decision(d)
    return w.ex.set_transient(nbytes)


# --- the replay ---------------------------------------------------------------------------------------------------------
def test_230v7n_replay_a_refused_room_is_granted_at_the_next_decision():
    ctl = _Ctl()
    a = _flip_job(25)
    d = _driver(ctl, sc.CascadeSwapDriver.STAGING_UP, a)
    w = _room_world(ctl, d)
    assert sc.CascadeSwapDriver._send_land(d) and ctl.sent == [(KIND_LAND, 25)]  # job 25's LAND went out before the prefill
    # decision 1: the LAND is open -> refused, the record named
    with pytest.raises(ke.ElasticRefused, match=r"not acked by both peers yet \(LAND record 1 sent \d+ ms ago, unacked seat\(s\) \?; lendack on"):
        _decide(w, d)
    assert w.ex.transient == 0 and d.room_wanted > 0.0 and la.STATS["refused_LAND"] == 1
    # the peers ack the LAND (the event); before the next decision the cascade advances: job 28's LAND would go out now
    ctl.ack()
    d.job = _flip_job(28)
    assert not sc.CascadeSwapDriver._send_land(d)  # held: ROOM-WANT
    assert ctl.sent == [(KIND_LAND, 25)] and d.skips["room_want_land"] == 1 and la.STATS["defer_land"] == 1
    # decision 2 (the next pass): nothing open -> the lend lands
    _decide(w, d)
    assert w.ex.transient == 600 and w.ex.k == 3 and d.room_wanted == 0.0
    g = la.granted()
    assert g is not None and "granted after 1 refused decision(s)" in g
    # after the decision the held LAND goes out
    assert sc.CascadeSwapDriver._send_land(d) and ctl.sent[-1] == (KIND_LAND, 28)


def test_switch_off_is_the_old_order_and_the_room_is_refused_again(monkeypatch):
    """RED of the old order (2cfdde218): the cascade's next LAND goes out between the decisions, decision 2 meets it open."""
    monkeypatch.setenv("FLLIPER_FORMHP_LENDACK", "0")
    ctl = _Ctl()
    d = _driver(ctl, sc.CascadeSwapDriver.STAGING_UP, _flip_job(25))
    w = _room_world(ctl, d)
    assert sc.CascadeSwapDriver._send_land(d)
    with pytest.raises(ke.ElasticRefused, match="LAND record 1"):
        _decide(w, d)
    ctl.ack()
    d.job = _flip_job(28)
    assert sc.CascadeSwapDriver._send_land(d)  # not held
    with pytest.raises(ke.ElasticRefused, match="LAND record 2"):
        _decide(w, d)
    assert w.ex.transient == 0


# --- the other held steps -----------------------------------------------------------------------------------------------
def test_the_first_commit_part_waits_a_part_in_flight_goes_on():
    ctl = _Ctl()
    job = _flip_job(30)
    job.land_sent = True
    d = _driver(ctl, sc.CascadeSwapDriver.STAGING_UP, job)
    la.want(d)
    d._run_hold_commit = True  # inside a C++ decode RUN
    sc.CascadeSwapDriver._commit_body(d)  # returns before any record (no map_bound / flip touched)
    assert ctl.sent == [] and d.skips["room_want_commit"] == 1
    assert not getattr(d, "_run_commit_wanted", False) and "run_hold" not in d.skips  # no RUN-boundary pause asked for a held commit
    # COMMITTING (a published part): never held -- the gate is not asked
    d.state = sc.CascadeSwapDriver.COMMITTING
    assert not (d.state != d.COMMITTING and la.defer(d, "commit", job))


def _idle_driver(ctl):
    d = _driver(ctl, sc.CascadeSwapDriver.IDLE, None)
    d.settings = types.SimpleNamespace(lfu=False, background=True, cpu_bulk=False)
    d.hold = False
    d.drift_check = lambda: None
    d.ticks, d._last_plan_tick = 0, 0
    d.planned = []
    d._plan = lambda: d.planned.append(1)
    return d


def test_a7_idle_driver_plans_no_new_job_while_a_refused_room_waits(monkeypatch):
    """review A7 / M2: behaviour, not source text -- IDLE + flag: _advance plans nothing; flag gone: it plans. The rule of the OLD planners: since
    formhp-central-1118 the one distributor plans on beside a room's wish, only the hand-back's claim holds it."""
    monkeypatch.setenv("FLLIPER_FORMHP_CENTRAL_PLACE", "0")
    ctl = _Ctl()
    d = _idle_driver(ctl)
    la.want(d)
    sc.CascadeSwapDriver._advance(d)
    assert d.planned == [] and d.skips["lendack_job"] == 1
    la.next_decision(d)
    sc.CascadeSwapDriver._advance(d)
    assert d.planned == [1]


def test_a7_launch_sends_no_prepare_while_a_refused_room_waits(monkeypatch):
    """review A7 / M7: the job's launch (stage-down start) keeps its PREPARE back -- the staging_down branch sends it after the decision."""
    monkeypatch.setattr(sc, "_assign_k", lambda job: None)
    monkeypatch.setattr(sc, "_stage_note_start", lambda drv: None)
    monkeypatch.setattr(sc, "_stage_job_begin", lambda: None)
    monkeypatch.setattr(sc, "_tokened", lambda job, fn: fn)

    def launch(flag):
        ctl = _Ctl()
        d = _idle_driver(ctl)
        d.mailbox = types.SimpleNamespace(xfer={}, bar=None)
        d._build_items = lambda job: None
        d.holder, d.store = None, types.SimpleNamespace(mover=types.SimpleNamespace())  # ``mover`` is the store's (property)
        d._overlap_ok = lambda job: False
        d._run_bg = lambda fn: None
        d.sent = []
        d._send_prepare = lambda: d.sent.append("PREPARE")
        if flag:
            la.want(d)
        job = types.SimpleNamespace(id=5, flip=False, up=[(0, 0, 0, 3, 2, 1, 0, 0)], bup=[], path={}, room=None, moves=[])
        sc.CascadeSwapDriver._launch(d, job)
        return d

    d = launch(True)
    assert d.sent == [] and d.state == sc.CascadeSwapDriver.STAGING_DOWN and d.skips["room_want_prepare"] == 1
    assert launch(False).sent == ["PREPARE"]


def test_a1_the_prefill_chain_end_ends_the_room_hold_through_handback_tick():
    """review A1: the last decision refused, no hand-back follows (no room lent) -- the round tick with no prefill waiting (or after a decode
    round) ends the room's hold; while a prefill waits it stands. The hand-back's own hold is not touched (A6)."""
    from flliper.srt import formhp_scheduler_hooks as hooks

    d = types.SimpleNamespace(room_wanted=0.0, skips={})
    ex = types.SimpleNamespace(lendack_drv=d, transient=0, _handback=None, _owed_tail=None)
    sched = types.SimpleNamespace(_formhp_chunk_fit=types.SimpleNamespace(cap=16384), waiting_queue=[object()], chunked_req=object(),
                                  last_batch=None)

    def tick():
        try:
            hooks.handback_tick(sched, ex)
        except Exception:  # noqa: BLE001 -- the stand-ins carry only what the hold needs; the event runs before the rest
            pass

    la.want(d)
    tick()
    assert d.room_wanted > 0.0  # the chain goes on: a prefill waits, no decode round ran
    sched.chunked_req, sched.waiting_queue = None, []
    tick()
    assert d.room_wanted == 0.0 and la.STATS["cleared_chain_end"] == 1
    la.want(d)
    sched.waiting_queue = [object()]
    sched.last_batch = types.SimpleNamespace(forward_mode=types.SimpleNamespace(is_decode=lambda: True))
    tick()
    assert d.room_wanted == 0.0 and la.STATS["cleared_chain_end"] == 2  # a decode round ran: the hold never reaches into it
    la.want(d, who="handback")
    tick()
    assert d.room_wanted > 0.0 and "handback" in d._lendack_want  # the hand-back's land asks again at every tick by itself


def test_a6_room_and_handback_holds_never_end_each_other():
    d = types.SimpleNamespace(room_wanted=0.0, skips={})
    t = {"now": 100.0}
    clk = lambda: t["now"]  # noqa: E731
    la.want(d, clock=clk)
    t["now"] = 101.0
    la.want(d, clock=clk, who="handback")
    assert d.room_wanted == 101.0
    la.next_decision(d, who="handback")
    assert d.room_wanted == 100.0 and la.defer(d, "job", clock=clk)  # the room's hold stands
    la.want(d, clock=clk, who="handback")
    la.next_decision(d)
    assert d.room_wanted == 101.0 and set(d._lendack_want) == {"handback"}
    la.next_decision(d, who="handback")
    assert d.room_wanted == 0.0 and not la.defer(d, "job", clock=clk)


def test_a4_handback_refusals_count_apart_and_read_the_ack_words_once():
    class Ex:
        reads = 0

        def _try_read_u32(self, off, budget):
            Ex.reads += 1
            return 0

    ctl = _Ctl()
    ctl.send(np.zeros((0, 5), np.int32), b"\0" * 8, kind=KIND_LAND, job=1)
    ctl.ex, ctl.want = Ex(), 1
    ctl.layout = types.SimpleNamespace(n_peers=2, ack_flag=lambda seat: seat)
    d = types.SimpleNamespace(room_wanted=0.0, skips={})
    t1 = la.note_refusal(ctl, who="handback", drv=d)
    la.want(d, who="handback")
    t2 = la.note_refusal(ctl, who="handback", drv=d)
    assert "unacked seat(s) [0, 1]" in t1 and "unacked seat(s) -" in t2 and Ex.reads == 2
    assert la.STATS["refused_handback"] == 2 and la.STATS["refused"] == 0 and la.AGES_MS == []


def test_a_v100_room_job_is_never_held_the_flag_ends_at_the_next_decision_or_lapses(monkeypatch):
    d = types.SimpleNamespace(room_wanted=0.0, skips={})
    assert not la.defer(d, "land")
    t = {"now": 100.0}
    la.want(d, clock=lambda: t["now"])
    assert la.defer(d, "land", types.SimpleNamespace(room=None), clock=lambda: t["now"])
    assert not la.defer(d, "land", types.SimpleNamespace(room=("v100", 1)), clock=lambda: t["now"])  # the lend's own victims
    la.next_decision(d)
    assert d.room_wanted == 0.0 and not la.defer(d, "job") and la.STATS["cleared_next"] == 1
    monkeypatch.setenv("FLLIPER_FORMHP_LENDACK_BOUND_S", "8")
    la.want(d, clock=lambda: t["now"])
    t["now"] += 8.5
    assert not la.defer(d, "job", clock=lambda: t["now"]) and d.room_wanted == 0.0 and la.STATS["expired"] == 1


# --- PREPARED: the bell wait -------------------------------------------------------------------------------------------
def test_prepared_room_waits_for_the_prepare_ack_and_keeps_the_job(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_YIELD_WAIT_S", "2.0")
    ctl = _Ctl()
    ctl.send(np.zeros((0, 5), np.int32), b"\0" * 8, kind=KIND_PREPARE, job=7)
    d = _driver(ctl, sc.CascadeSwapDriver.PREPARED, _flip_job(7))
    rt = types.SimpleNamespace(next_layer=0)
    # a stage grow (not the room): refused at once, as before
    t0 = time.monotonic()
    assert ke.cascade_ready(d, ctl, rt) == "the cascade's PREPARE record is not acked yet"
    assert time.monotonic() - t0 < 0.1
    # the room: waits for the ack (posted 30 ms later by the peers), then keeps the job with its homes protected
    threading.Timer(0.03, ctl.ack).start()
    assert ke.cascade_ready(d, ctl, rt, room=True, quiet=True) is None  # the quiet prefill pause: no decode live
    assert d.job is not None and d.skips["kv_kept"] == 1 and not d._cancel
    assert la.STATS["prep_waits"] == 1 and la.STATS["prep_hits"] == 1
    assert d.kv_protect()[1] == (frozenset({6}), frozenset({0}), frozenset({7}))


def test_230v7q_beside_a_running_decode_the_room_never_waits_for_the_prepare(monkeypatch):
    """zeitbilanz-230v7q: the 0.5-s PREPARE wait ran on the scheduler thread beside a decode RUN (decode idle 213 -> 1297 ms/min). With a
    decode live (quiet=False, the default) the ask only LOOKS: refused at once, the ack lands later, the next decision keeps the job.
    RED with the wait independent of ``quiet``."""
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_YIELD_WAIT_S", "0.5")
    ctl = _Ctl()
    ctl.send(np.zeros((0, 5), np.int32), b"\0" * 8, kind=KIND_PREPARE, job=7)
    d = _driver(ctl, sc.CascadeSwapDriver.PREPARED, _flip_job(7))
    rt = types.SimpleNamespace(next_layer=0)
    timer = threading.Timer(0.05, ctl.ack)
    timer.start()
    t0 = time.monotonic()
    assert ke.cascade_ready(d, ctl, rt, room=True) == "the cascade's PREPARE record is not acked yet"
    assert time.monotonic() - t0 < 0.04  # no wait on the scheduler thread
    assert la.STATS["prep_waits"] == 0 and la.STATS["prep_looks_decode"] == 1
    timer.join()
    assert ke.cascade_ready(d, ctl, rt, room=True) is None  # the next decision: acked now -> kept, no wait
    assert d.skips["kv_kept"] == 1 and la.STATS["prep_looks_decode"] == 1  # acked before the ask: kept by yield_to_kv, no look needed


def test_build_for_host_passes_the_quiet_pause_to_the_room():
    src = inspect.getsource(ke.build_for_host)
    assert 'ex.ready_room = lambda: ready(room=True, quiet=bool(getattr(ex, "room_quiet", False)))' in src


def test_230v7q_a_repeated_refusal_never_refreshes_the_hold_the_bound_ends_it(monkeypatch):
    """zeitbilanz-230v7q: every refused hand-back ask set want anew (22902x) and refreshed the stamp -- holds of 10.2 s and 20.8 s past the
    8-s bound. Now the hold's start stays; repeats are counted; the bound ends it."""
    monkeypatch.setenv("FLLIPER_FORMHP_LENDACK_BOUND_S", "8")
    d = types.SimpleNamespace(room_wanted=0.0, skips={})
    t = {"now": 100.0}
    clk = lambda: t["now"]  # noqa: E731
    la.want(d, clock=clk, who="handback")
    for _ in range(50):
        t["now"] += 0.2
        la.want(d, clock=clk, who="handback")
        assert d.room_wanted == 100.0
    assert la.STATS["want_set"] == 1 and la.STATS["want_repeat"] == 50
    t["now"] = 108.5
    assert not la.defer(d, "job", clock=clk) and d.room_wanted == 0.0 and la.STATS["expired"] == 1


def test_230v7q_instruments_hold_span_at_next_and_cold_per_round_while_held():
    d = types.SimpleNamespace(room_wanted=0.0, skips={})
    la.note_round_cold(d, 900)  # nothing held: not counted
    la.want(d)
    la.note_round_cold(d, 1500)
    la.note_round_cold(d, 2300)
    la.next_decision(d)
    assert la.STATS["held_rounds"] == 2 and la.HELD_COLD == [1500.0, 2300.0] and len(la.HELD_MS) == 1
    assert "held_rounds=2 held_cold p50=2300" in la.summary() and "looks_beside_decode=0" in la.summary()


def test_prepared_without_the_ack_in_time_is_refused_by_name(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_YIELD_WAIT_S", "0.05")
    ctl = _Ctl()
    ctl.send(np.zeros((0, 5), np.int32), b"\0" * 8, kind=KIND_PREPARE, job=7)
    d = _driver(ctl, sc.CascadeSwapDriver.PREPARED, _flip_job(7))
    assert ke.cascade_ready(d, ctl, types.SimpleNamespace(next_layer=0), room=True, quiet=True) == "the cascade's PREPARE record is not acked yet"
    assert la.STATS["prep_waits"] == 1 and la.STATS["prep_hits"] == 0


# --- wiring + defaults --------------------------------------------------------------------------------------------------
def test_chunk_room_decision_ends_the_flag_first():
    src = inspect.getsource(cf.ChunkFit.room)
    assert 0 <= src.index("next_decision(") < src.index("self._fold_handback(ex)")
    assert "_lendack.granted()" in src


def test_build_for_host_wires_the_room_mode():
    src = inspect.getsource(ke.build_for_host)
    assert "ex.ready_room = lambda: ready(room=True, quiet=" in src and "ex.lendack_drv = drv" in src


def test_a_lane_gate_or_a_round_in_flight_does_not_hold_the_cascade():
    for busy in ("lane gate: lane D has a round open", "a round is in flight"):
        d = types.SimpleNamespace(room_wanted=0.0, skips={})
        w = KV._card_world()
        w.ex.ready_room = lambda b=busy: b
        w.ex.lendack_drv = d
        with pytest.raises(ke.ElasticRefused):
            _decide(w, d)
        assert d.room_wanted == 0.0


def test_defaults_on():
    assert la.on() and la.bound_s() == 8.0
