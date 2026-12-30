# SPDX-License-Identifier: Apache-2.0
"""formhp-kvahead-1027 KV-AHEAD: the KV elastic reacts before the need and is never a brake. CPU only.

formb101 (boot_..._ed66dd7540_1027_114844.D.log): three chunk-room grows of 1509 / 5507 / 4401 ms on the
prefill's path (88-90 % copy-down of 576 / 1000 / 935 victims, dst=cpu), a give-back between each.

Pinned:
  * ``ladder_pairs``: a grow's victims go to the CPU only when they are the layer's coldest GPU experts; otherwise the
    hottest victim pairs with the coldest 3080 expert (5090 > 3080 > CPU), noise (min_gap) never pairs;
  * ``PeakWindow``: levels (the KV need) and events (a room taken at a grow's end) over a window;
  * the copy-down: the predicted victims are written into free CPU rows beside the rounds and adopted as standby copies --
    the grow then FLIPS them (converted=0); a batch during which the cascade committed is dropped; a victim that moved is
    stale; the rows are never released while the target stands, and no release runs while the copy-down writes;
  * a grow beyond the sync budget is refused BEFORE ``ready()`` (no cascade job dropped), names KV-AHEAD and sets the target;
  * the chunk room grows NOW as far as copies are ready (partial), never waits; FORMHP-KV-AHEAD / FORMHP-KV-WAIT lines;
  * ROOM HOLD: no give-back within the window after a grow's end, none while a further grow is predicted;
  * the stage: the running requests' own KV is never deferred, the queue's part waits for the copy-down (KV-WAIT admit),
    a stage shrink waits for sustained low use.
"""

from __future__ import annotations

import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest

import test_formhp_kv_elastic_1026 as kt
from flliper.srt import formhp_kv_elastic as ke
from flliper.srt.pdflip import d_seat_vram as V
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

H, C, P1, P2 = ke.TIER_HOST, ke.TIER_CPU, ke.TIER_PEER1, ke.TIER_PEER2


@pytest.fixture(autouse=True)
def _reset_boot(monkeypatch):
    ke.set_boot_tokens(None)
    ke.install(None)
    monkeypatch.setattr(ke, "ahead_on", lambda: True)
    monkeypatch.setattr(ke, "ahead_sync_max", lambda: 0)
    monkeypatch.setattr(ke, "ladder_wait_s", lambda: 3.0)
    monkeypatch.setattr(ke, "room_hold_s", lambda: 10.0)
    yield
    ke.set_boot_tokens(None)
    ke.install(None)


def _world(clear_standby=True):
    """The kv_elastic fake card (2 layers, host experts 0..5, peers 6..8 heat 0, CPU 9..11 in rows 0..2, rows 3..8 free),
    with the store's byte copy / adoption, a clock and a commit counter."""
    w = kt._world()
    if clear_standby:
        for l in range(w.L):
            w.ex.holder[l].clear()
    st = w.store
    st.adopted = []

    def copy_row_bytes(l, r, g):
        st.cpu[l][r].v = float(g) - 1000 * l
        return 1

    def adopt_row(l, r, scales):
        st.adopted.append((l, r))

    st.copy_row_bytes = copy_row_bytes
    st.adopt_row = adopt_row
    t = {"now": 100.0}
    w.ex.clock = lambda: t["now"]
    w.t = t
    w.n_commits = [0]
    w.ex.commits = lambda: w.n_commits[0]
    w.ready_calls = [0]
    base_ready = w.ex.ready

    def ready():
        w.ready_calls[0] += 1
        return base_ready()

    w.ex.ready = ready
    return w


def _copies(ex, l):
    """{host expert: the CPU row holding its copy} -- ``holder`` also names the CPU experts' own rows (row_holders)."""
    tier = np.asarray(ex.mirror.tier_of[l])
    return {e: r for r, e in ex.holder[l].items() if int(tier[e]) == H}


# ------------------------------------------------------------------------------------------------------------------------------
# the pure parts
# ------------------------------------------------------------------------------------------------------------------------------
def test_ladder_pairs_send_only_the_coldest_gpu_experts_to_the_cpu():
    tier = np.array([H] * 4 + [P1, P1, P2, P2] + [C] * 2, np.uint8)
    heat = np.array([1.0, 9.0, 8.0, 7.0, 0.0, 6.0, 0.5, 6.5, 0.0, 0.0])
    # victims 1 (heat 9) and 2 (8): the 3080 holds 4 (0.0) and 6 (0.5), both colder -> both pair, hottest with coldest
    assert ke.ladder_pairs(heat, tier, [2, 1]) == [(1, 4, P1), (2, 6, P2)]
    # victim 0 (heat 1.0) is colder than every 3080 expert but 4 / 6: with C = {4} it pairs only if 1.0 >= 0.0 + gap
    assert ke.ladder_pairs(heat, tier, [0]) == []
    assert ke.ladder_pairs(heat, tier, [0], min_gap=0.5) == [(0, 4, P1)]
    # no 3080 colder: order intact
    assert ke.ladder_pairs(np.array([1, 1, 1, 1, 5, 5, 5, 5, 0, 0.0]), tier, [0, 1]) == []
    # a non-host victim is ignored, no peers -> nothing
    assert ke.ladder_pairs(heat, tier, [4]) == []
    assert ke.ladder_pairs(heat, np.array([H] * 4 + [C] * 6, np.uint8), [1, 2]) == []


def test_peak_window_levels_and_events():
    pw = ke.PeakWindow()
    pw.note(0.0, 5)
    pw.note(10.0, 2)
    assert pw.peak(12.0, 5.0) == 5  # level 5 was current until 10.0, inside [7, 12]
    assert pw.peak(16.0, 5.0) == 2
    ev = ke.PeakWindow()
    ev.note(0.0, 7, dedup=False)
    assert ev.peak_events(9.0, 10.0) == 7 and ev.peak_events(11.0, 10.0) is None
    ev.note(20.0, 7, dedup=False)  # the same level again is a new event
    assert ev.peak_events(25.0, 10.0) == 7


# ------------------------------------------------------------------------------------------------------------------------------
# the copy-down and the grow
# ------------------------------------------------------------------------------------------------------------------------------
def test_copy_down_ahead_makes_the_grow_a_flip(caplog):
    w = _world()
    ex = w.ex
    ex.ahead_target(3, why="test")  # 6 -> 3 slots: victims = the 3 coldest host experts per layer (1, 3, 5)
    assert ex.ahead_victims() == {0: [1, 3, 5], 1: [1, 3, 5]}
    assert ex.ahead_pump() == "started" and ex._ahead_job is not None
    assert ex.ahead_pump() is None  # finished (inline) -> adopted, next scan not due yet
    assert sorted(w.store.adopted) == [(l, r) for l in range(2) for r in (3, 4, 5)]
    for l in range(2):
        assert _copies(ex, l) == {1: 3, 3: 4, 5: 5}
        assert [w.store.cpu[l][r].v for r in (3, 4, 5)] == [1.0, 3.0, 5.0]  # each victim's own bytes
    w.t["now"] += 1.0
    assert ex.ahead_pump() == "ready" and ex._ahead["t_ready"] == 101.0
    w.t["now"] += 0.5
    with caplog.at_level("INFO", logger=ke.logger.name):
        ch = ex.grow(7000, sync_max=0, why="stage", waiting="round")
    assert (ch.demoted, ch.standby, ch.converted) == (6, 6, 0)
    kt._host_bytes_match(w)
    line = [r.getMessage() for r in caplog.records if r.getMessage().startswith(ke.KV_AHEAD_MARK + " stage")]
    assert line and "converted=0" in line[0] and "predicted=yes" in line[0] and "lead_ms=1500" in line[0]
    assert "ready_ms=500" in line[0] and "order_direct=" in line[0]
    wait = [r.getMessage() for r in caplog.records if r.getMessage().startswith(ke.KV_WAIT_MARK)]
    assert wait and "kind=round" in wait[0]
    assert ex._ahead is None  # reached: predicted afresh at the next tick


def test_grow_beyond_the_sync_budget_is_refused_before_ready_and_sets_the_target():
    w = _world()
    with pytest.raises(ke.ElasticRefused, match="KV-AHEAD: 6 of 6 victim"):
        w.ex.grow(7000, sync_max=0)
    assert w.ready_calls[0] == 0 and not w.pub  # no cascade job dropped, nothing moved
    assert w.ex._ahead["k"] == 3 and w.ex._ahead["urgent"] and w.ex.counters["ahead_refused"] == 1
    w.ex.ahead_pump()
    w.ex.ahead_pump(now=200.0)
    ch = w.ex.grow(7000, sync_max=0)
    assert ch.converted == 0 and ch.standby == 6 and w.ready_calls[0] == 1


def test_a_batch_during_a_commit_is_dropped_and_a_moved_victim_is_stale():
    w = _world()
    ex = w.ex
    base = ex.store.read

    def read(tier, l, addr):  # the cascade commits while layer 0 is copied
        if l == 0:
            w.n_commits[0] += 1
        return base(tier, l, addr)

    ex.store.read = read
    ex.ahead_target(3)
    ex.ahead_pump()
    ex.ahead_pump(now=200.0)
    assert ex.counters["ahead_dropped"] == 3 and not _copies(ex, 0)
    assert set(_copies(ex, 1)) == {1, 3, 5}
    # a victim the cascade moved before the adoption: its copy is not taken (its row stays free)
    ex.store.read = base
    w2 = _world()
    w2.ex.background = False
    w2.ex.ahead_target(3)
    job_items = []
    orig_start = w2.ex._ahead_start

    def start(items):
        job_items.extend(items)
        w2.ex.background = True  # run on a thread we control: adopt only after the map moved
        orig_start(items)

    w2.ex._ahead_start = start
    w2.ex.ahead_pump()
    w2.ex._ahead_job["thread"].join(5)
    cells = np.asarray([(0, 1, C, ke.NO_SLOT, 8)], np.int32)  # the cascade moved expert 1 of layer 0 off the 5090
    w2.ex._apply_cells(cells)
    w2.ex.ahead_pump(now=300.0)
    assert w2.ex.counters["ahead_stale"] == 1 and 1 not in _copies(w2.ex, 0)


def test_release_keeps_the_predicted_victims_copies_and_waits_for_the_copy_down():
    w = _world()
    ex = w.ex
    ex.ahead_target(3)
    ex.ahead_pump()
    ex.ahead_pump(now=200.0)
    prot = ex._ahead_protected()
    assert prot == {(l, r) for l in range(2) for r in (3, 4, 5)}
    ex._ahead_job = {"finished": types.SimpleNamespace(is_set=lambda: False)}
    ex.quiet = lambda: True
    assert ex._release_skip() == "a KV-AHEAD copy-down writes CPU rows"
    ex._ahead_job = None
    assert ex._release_skip() == ""


def test_ladder_victims_wait_for_the_cascade_unless_the_grow_is_asked_for():
    w = _world()
    ex = w.ex
    ex.ladder_on = True
    ex.ahead_target(3)
    # victims 1 (heat 1), 3 (2), 5 (3) vs 3080 experts 6..8 at heat 0: 3 and 5 belong on a 3080 (gap 1.5), 1 does not
    assert ex.ahead_pump() == "started"
    ex.ahead_pump(now=100.1)
    assert set(_copies(ex, 0)) == {1}
    w.t["now"] = 104.0
    assert ex.ahead_pump() == "started"  # the ladder did not come within 3 s: copied for a direct demotion
    ex.ahead_pump(now=105.0)
    assert set(_copies(ex, 0)) == {1, 3, 5}
    w2 = _world()
    w2.ex.ladder_on = True
    w2.ex.ahead_target(3, urgent=True)
    w2.ex.ahead_pump()
    w2.ex.ahead_pump(now=200.0)
    assert set(_copies(w2.ex, 0)) == {1, 3, 5}
    ch = w2.ex.grow(7000, sync_max=0)
    assert w2.ex.counters["order_direct"] == 4 and ch.converted == 0  # 2 per layer went to the CPU against the order


# ------------------------------------------------------------------------------------------------------------------------------
# the chunk room: partial now, never a wait; the hold
# ------------------------------------------------------------------------------------------------------------------------------
def test_repro_formb101_room_grows_now_as_far_as_copies_are_ready(caplog):
    w = _world()
    ex = w.ex
    # victims of k=4 (the 2 coldest: 1, 3) have copies, those of k=3 (5) not yet
    ex.ahead_target(4)
    ex.ahead_pump()
    ex.ahead_pump(now=100.1)
    with caplog.at_level("INFO", logger=ke.logger.name):
        ch = ex.set_transient(500)  # 500 B: a row is 100 B x 2 layers -> k = 3 for the whole room, 4 pays 400 B
    assert ch is not None and ch.k_to == 4 and ch.converted == 0 and ex.transient == 400 and "partial=" in ch.note
    assert ex._ahead["k"] == 3 and ex._ahead["urgent"]  # the rest is the target: copied beside the rounds
    msgs = [r.getMessage() for r in caplog.records]
    assert any(m.startswith(ke.KV_AHEAD_MARK + " room-partial") for m in msgs)
    assert any(m.startswith(ke.KV_WAIT_MARK + " kind=chunk") for m in msgs)
    # formhp-kvahead-1110 Nachreview K2 (61e2cd8d22, bisected 22.12.): the partial grow's refusal of the rest STARTED the copy-down itself
    # (the thread start only) -- before, the copy waited for the next KV tick's pump and this ask was refused by name ("nothing ready at
    # all"). In this world the thread has ended: without any pump the next ask finds the copies and grows the rest now.
    assert ex.counters["ahead_started_at_refusal"] == 1
    w.t["now"] += 0.1
    ex._ahead["next_scan"] = 1e9  # no KV tick's pump: the copies are the refusal's own
    ch = ex.set_transient(500)
    assert ch.k_to == 3 and ex.transient == 500 and ch.converted == 0
    # nothing ready and nothing startable (the decode RUN owns the batch): refused by name, the transient unchanged
    ex.run_owns_batch = lambda: True
    with pytest.raises(ke.ElasticRefused, match="KV-AHEAD"):
        ex.set_transient(700)
    del ex.run_owns_batch
    assert ex.transient == 500 and ex.k == 3 and ex.counters.get("ahead_refused_nostart") == 1


def test_room_partial_only_in_steps_of_a_third_of_what_is_missing():
    w = _world()
    ex = w.ex
    ex.ahead_target(5)  # only the coldest victim per layer (1) gets a copy: 200 B of room ready
    ex.ahead_pump()
    ex.ahead_pump(now=100.1)
    # the partial rule itself: no copy-down may start at the refusal (K2, 61e2cd8d22, bisected 22.12., starts one -- in this world it ends at
    # once and the second ask found every copy: k 6 -> 3, the case below no longer reached)
    ex.run_owns_batch = lambda: True
    with pytest.raises(ke.ElasticRefused, match="KV-AHEAD"):
        ex.set_transient(700)  # 200 of 700 B ready: < 1/3, no grow line for a sliver
    assert ex.transient == 0 and ex.k == 6 and not w.pub
    ch = ex.set_transient(500)  # 200 of 500 B: >= 1/3 -> partial now
    del ex.run_owns_batch
    assert ch.k_to == 5 and ex.transient == 200 and ch.converted == 0


def test_room_hold_no_give_back_right_after_a_grow_nor_while_one_is_predicted():
    w = _world(clear_standby=False)  # standby copies everywhere: every grow is a flip
    ex = w.ex
    ex.set_transient(500)
    assert ex.k == 3
    w.t["now"] += 4.0
    with pytest.raises(ke.ElasticRefused, match="DEADBAND: room kept 0 MiB, held within the last 10 s"):
        ex.set_transient(0)
    assert ex.transient == 500 and ex.counters["room_held"] == 1
    w.t["now"] += 7.0  # 11 s after the grow's end
    ex.ahead_target(2, why="room 400")  # a further grow is predicted: the room stays
    with pytest.raises(ke.ElasticRefused, match="a further grow is predicted"):
        ex.set_transient(0)
    ex.ahead_target(None)
    ch = ex.set_transient(0)
    assert ch.direction == "shrink" and ex.transient == 0


def test_room_hold_counts_from_the_last_grow_end():
    w = _world(clear_standby=False)
    ex = w.ex
    ex.set_transient(100)  # k 6 -> 5
    w.t["now"] += 20.0
    ex.set_transient(300)  # k 5 -> 4: the window counts from here
    w.t["now"] += 2.0
    with pytest.raises(ke.ElasticRefused, match="stabilization window"):
        ex.set_transient(0)
    w.t["now"] += 9.0
    ex.set_transient(0)
    assert ex.transient == 0 and ex.k == 6


# ------------------------------------------------------------------------------------------------------------------------------
# the stage on the scheduler tick
# ------------------------------------------------------------------------------------------------------------------------------
def _tick_world(monkeypatch, stages=(1000, 4000, 7000)):
    # 4541d6c3f (29.10. KV-Start 4096): the demand air shrinks an idle machine to the first stage; this file pins the static air of 26.10.
    monkeypatch.setenv("FLLIPER_FORMHP_KV_AIR_DEMAND", "0")
    w = _world()
    ke.install(w.ex)
    caps = []
    monkeypatch.setattr(V, "_engage_kv_cap", lambda alloc, tokens, page: caps.append(tokens) or tokens)
    monkeypatch.setattr(V, "max_live_page", lambda alloc: 0)
    monkeypatch.setattr(ke, "resolved_stage_tokens", lambda env=None: tuple(stages))
    monkeypatch.setattr(ke, "shrink_hold_s", lambda: 30.0)
    return w, caps


def test_stage_grow_while_decoding_never_waits_the_round_for_the_queue(monkeypatch, caplog):
    w, caps = _tick_world(monkeypatch)
    s = kt._sched(running_tokens=(500,), waiting_tokens=(5000,))
    pump = w.ex.ahead_pump
    w.ex.ahead_pump = lambda now=None: None  # the copy-down has not run yet at this tick
    with caplog.at_level("INFO", logger=ke.logger.name):
        ke.scheduler_tick(s)
    # the queue's part (-> 7000) would convert 6 victims on the spot while a round runs: refused, the round goes on;
    # the running request fits the mapped stage (nothing of its own deferred)
    assert w.ex.tokens == 1000 and caps == [] and w.ex.counters["ahead_refused"] >= 1
    assert w.ex._ahead is not None and w.ex._ahead["k"] == 3 and w.ex._ahead["urgent"]
    assert any("deferred 1000->7000: KV-AHEAD" in r.getMessage() for r in caplog.records)
    assert w.ready_calls[0] == 0  # no cascade job was dropped for it
    w.ex.ahead_pump = pump  # the copy-down runs beside the round (inline in the fake): the next tick flips
    w.t["now"] += 0.5
    with caplog.at_level("INFO", logger=ke.logger.name):
        ke.scheduler_tick(s)
    assert w.ex.tokens == 7000 and caps[-1] == 7000
    grow = [r.getMessage() for r in caplog.records if r.getMessage().startswith(ke.KV_AHEAD_MARK + " stage ")]
    assert grow and "converted=0" in grow[-1] and "predicted=yes" in grow[-1]
    admit = [r.getMessage() for r in caplog.records if r.getMessage().startswith(ke.KV_WAIT_MARK + " kind=admit")]
    assert admit and "ms=500.0" in admit[0] and "fits the mapped stage" in admit[0]


def test_stage_arrival_with_an_idle_card_grows_at_once_on_the_copies_it_just_made(monkeypatch, caplog):
    w, caps = _tick_world(monkeypatch)
    s = kt._sched(waiting_tokens=(5000,))
    with caplog.at_level("INFO", logger=ke.logger.name):
        ke.scheduler_tick(s)
    assert w.ex.tokens == 7000 and caps == [7000]
    assert not any(r.getMessage().startswith(ke.KV_WAIT_MARK) for r in caplog.records)


def test_stage_running_requests_own_kv_is_never_deferred(monkeypatch):
    w, caps = _tick_world(monkeypatch)
    w.ex.ahead_pump = lambda now=None: None
    s = kt._sched(running_tokens=(3500,), waiting_tokens=(3000,))
    ke.scheduler_tick(s)
    # the running request needs 4000 (its own KV + air): grown at once, converted on the spot; the queue's 7000 waits
    assert w.ex.tokens == 4000 and caps == [4000] and s._formhp_mem_sched.stage == 1


def test_stage_shrink_waits_for_sustained_low_use(monkeypatch, caplog):
    w, caps = _tick_world(monkeypatch, stages=(1000, 2000, 4000, 7000))
    s = kt._sched(waiting_tokens=(3500,))
    ke.scheduler_tick(s)
    assert w.ex.tokens == 4000
    s.running_batch.reqs, s.waiting_queue = list(s.waiting_queue), []
    ke.scheduler_tick(s)
    w.t["now"] += 40.0  # the deadband after the grow is over -- but the request ran until now
    s.running_batch.reqs = []
    with caplog.at_level("INFO", logger=ke.logger.name):
        ke.scheduler_tick(s)  # its end event: no shrink, the need was 3500 + air a moment ago
    assert w.ex.tokens == 4000 and w.ex.counters["shrink"] == 0
    assert any("not a sustained low use yet" in r.getMessage() for r in caplog.records)
    w.t["now"] += 31.0
    for _ in range(40):
        ke.scheduler_tick(s)
    assert w.ex.tokens == 2000 and w.ex.counters["shrink"] == 1


def test_a_hand_back_for_the_decode_is_never_held_and_keeps_the_copies():
    # Decode experts and the prefill room never run at the same time -- each is released for the other.
    # Holding the room while a request decodes would make the KV elastic the decode's brake; the switch is made cheap instead.
    w = _world(clear_standby=False)
    ex = w.ex
    ex.set_transient(500)
    assert ex.k == 3
    ex.handback_start("prefill-done")
    ch = ex.set_transient(0)  # at once, inside the window: not held
    assert ch.direction == "shrink" and ex.transient == 0 and ex._room_back_t == w.t["now"]
    assert ex.counters["room_held"] == 0
    tier = np.asarray(ex.mirror.tier_of[0])
    assert ex._is_standby(0, 3, tier)  # host expert 0's copy in row 3: kept by the release for the window
