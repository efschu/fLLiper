# SPDX-License-Identifier: Apache-2.0
"""formhp-cascadegrow-1027: the swap cascade recovers after a FORMHP-KVELASTIC grow.

formb75 (boot ..._753fd0c404_1026_225716, bs6): KV grows demoted 720 + 1920 host
experts to the CPU by the cascade's lagging decayed usage; cascade jobs were dropped for the grows (kv_cancel 15); job 51 then
took 52.7 s, 38 s of it pace_wait (203 waits x ~160 ms rounds); 36 unique CPU experts per layer, door_wait 132 ms per window.

  (a) a job dropped for a grow -- and every grow that demotes -- opens the REPAIR window: the next job is planned at once;
  (b) the per-round staging pace waits for the round boundary at most budget x (1 - duty) / duty of wall time;
  (c) the grow's victims (and the refill's hottest) rank by max(share in the FRESH heat, share in the usage); inside the repair
      window the plan ranks by the same blend (scaled to the usage) and stages unpaced, so the experts the current traffic uses
      come back to the 3080s / the 5090 first.

CPU only, one file, plain pytest (never -n).
"""

from __future__ import annotations

import os
os.environ.setdefault("FLLIPER_FORMHP_CENTRAL_PLACE", "0")   # formhp-central-1118: these pin the OLD planners (the bisect path)

import threading
import time
import types

import numpy as np
import pytest

from flliper.srt import formhp_kv_elastic as ke
from flliper.srt.layers.moe import formhp_swap_cascade as sc
from flliper.srt.layers.moe.expert_heat_migration import TIER_CPU, TIER_HOST, TIER_PEER1, TIER_PEER2
from flliper.srt.layers.moe.formhp_swaps import TierTables
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

E = 16
CAP = {TIER_HOST: 4, TIER_PEER1: 4, TIER_PEER2: 4, TIER_CPU: 4}


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def lsettings(**kw) -> sc.CascadeSettings:
    import dataclasses

    base = sc.CascadeSettings(period_rounds=16, min_observations=1, max_swaps_per_layer=4, slots_per_peer=64,
                              background=False, summary_every_s=0.0, policy="decayed_lfu")
    return dataclasses.replace(base, **kw)


def lexec(tabs, s=None, clock=None, top_k=2):
    s = s or lsettings()
    return sc.CascadeExecutor(tabs, s.executor_config(s.class_pairs()), s, clock=clock or Clock(), top_k=top_k)


def tables(L: int) -> TierTables:
    return TierTables.initial(L, E, CAP)


def ids_of(tabs, tier, l=0):
    return [int(e) for e in np.nonzero(np.asarray(tabs.tier_of[l]) == tier)[0]]


# ---------------------------------------------------------------------------------------------------------------------
# (c) the fresh heat and the victim / plan blends
# ---------------------------------------------------------------------------------------------------------------------
def test_fresh_heat_decays_by_wall_time_and_a_prompt_counts_one_memory():
    clk = Clock()
    s = lsettings(seed_prompt_tokens=4.0)
    ex = lexec(tables(1), s, clk, top_k=2)  # seed threshold = 8 lookups
    ex.fresh_half_s = 3.0
    row = np.zeros(E)
    row[3] = 4.0
    ex.observe_row(0, row)
    assert ex.heat_fresh[0, 3] == pytest.approx(4.0)
    clk.t = 3.0  # one half-life
    ex.victim_heat()
    assert ex.heat_fresh[0, 3] == pytest.approx(2.0)
    thr = float(ex.tuner.seed_threshold().value)
    big = np.zeros(E)
    big[5] = 10.0 * thr  # a prompt row: one memory's worth (the seed threshold), as in the usage
    ex.observe_row(0, big)
    assert ex.heat_fresh[0, 5] == pytest.approx(thr)
    # the batched drain path keeps the same fresh state
    ex2 = lexec(tables(1), s, Clock(), top_k=2)
    ex2.fresh_half_s = 3.0
    ex2.observe_rows(np.stack([row]))
    assert ex2.heat_fresh[0, 3] == pytest.approx(4.0)


def test_victim_heat_keeps_what_the_current_traffic_uses():
    """The usage says host expert A is the coldest (it was, before the workload changed); the current traffic hits A.
    The grow's victim must be B (cold in both), not A -- formb75 demoted by the usage alone (cold_meas 0.229 vs 0.031)."""
    tabs = tables(1)
    clk = Clock()
    ex = lexec(tabs, clock=clk)
    host = ids_of(tabs, TIER_HOST)
    a, b = host[0], host[1]
    ex.heat[0, :] = 10.0
    ex.heat[0, a], ex.heat[0, b] = 0.1, 0.5
    row = np.zeros(E)
    row[a] = 6.0
    row[host[2]] = 3.0
    row[host[3]] = 3.0
    ex.observe_row(0, row)
    ex.heat[0, a] = 0.1  # observe_row added the row to the usage too: keep the usage's (stale) picture
    tier, slot, crow = np.asarray(tabs.tier_of[0]), np.asarray(tabs.slot_of[0]), np.asarray(tabs.cpu_row[0])
    n_rows = int(np.asarray(tabs.cpu_row).max()) + 6
    free = [r for r in range(n_rows) if r not in set(int(x) for x in crow if x >= 0)]
    holder = {free[0]: a, free[1]: b, free[2]: host[2], free[3]: host[3]}  # standby copies of the host experts
    usage = ke.plan_layer_shrink(tier, slot, crow, ex.heat[0], 3, dict(holder), n_rows)
    fresh = ke.plan_layer_shrink(tier, slot, crow, ex.victim_heat()[0], 3, dict(holder), n_rows)
    assert [e for e, _s, _r in usage.demote] == [a]
    assert [e for e, _s, _r in fresh.demote] == [b]


def test_plan_heat_is_the_usage_outside_the_repair_window_and_the_scaled_blend_inside():
    tabs = tables(2)
    ex = lexec(tabs)
    ex.heat[:] = np.arange(E, dtype=np.float64)[None, :] + 1.0
    row = np.zeros(E)
    row[0] = 5.0
    ex.observe_row(0, row)
    ex.heat[0] = np.arange(E, dtype=np.float64) + 1.0
    assert ex.plan_heat() is ex.heat
    ex.urgent = True
    ph = ex.plan_heat()
    assert ph.shape == ex.heat.shape
    assert ph[0].sum() >= ex.heat[0].sum() - 1e-9  # scaled to the usage's total (max of shares >= each share)
    assert int(np.argmax(ph[0])) == 0  # the expert the current traffic uses ranks first in the blend
    assert np.allclose(ph[1], ex.heat[1])  # a layer without fresh lookups: the usage alone


def _shift_world():
    """The usage (seeded by the old traffic) holds the host's experts hot; the current traffic is on two CPU experts."""
    tabs = tables(2)
    clk = Clock()
    ex = lexec(tabs, clock=clk)
    hot_new = {l: ids_of(tabs, TIER_CPU, l)[:2] for l in range(2)}
    for l in range(2):
        h = np.full(E, 0.2)
        h[ids_of(tabs, TIER_HOST, l)] = 40.0
        h[ids_of(tabs, TIER_PEER1, l) + ids_of(tabs, TIER_PEER2, l)] = 20.0
        ex.heat[l] = h
    return tabs, ex, clk, hot_new


def _rounds_until_up(urgent: bool, seed: int = 0, max_rounds: int = 60) -> int:
    tabs, ex, clk, hot_new = _shift_world()
    rng = np.random.default_rng(seed)
    pending = None
    for r in range(max_rounds):
        clk.t = r * 0.2
        for l in range(2):
            v = np.full(E, 0.05)
            v[hot_new[l]] = 3.0
            ex.observe_row(l, rng.poisson(v))
        if pending is not None and r >= pending[0]:
            _, chosen, planned, link, deferred = pending
            ex.apply_edits(chosen)
            ex.bookkeep(chosen, planned, link, deferred)
            pending = None
        if all(int(tabs.tier_of[l][e]) != TIER_CPU for l in range(2) for e in hot_new[l]):
            return r
        if pending is None:
            ex.urgent = urgent
            try:
                chosen, planned, link, deferred = ex.plan_programs()
            finally:
                ex.urgent = False
            if chosen:
                pending = (r + 2, chosen, planned, link, deferred)
            elif planned:
                ex.bookkeep(chosen, planned, link, deferred)
    return max_rounds


def test_repair_window_brings_the_current_traffic_off_the_cpu_sooner():
    slow = _rounds_until_up(False)
    fast = _rounds_until_up(True)
    assert fast < slow, (fast, slow)
    assert fast <= 12, fast


# ---------------------------------------------------------------------------------------------------------------------
# (b) the wall-time bound of the per-round pace, unpaced repair jobs
# ---------------------------------------------------------------------------------------------------------------------
def _fake_driver(budget_ms=5.0, idle_s=2.0):
    s = types.SimpleNamespace(lfu=False, stage_budget_ms=budget_ms, background=True, stage_idle_s=idle_s)
    d = types.SimpleNamespace(settings=s, _tick_ev=threading.Event(), pace_waits=0)
    # formhp-decodepaced-1027: no decode round seen -> an urgent job stages unpaced (the decode-live case: decodepaced_1027)
    d._staging_urgent = lambda urgent: sc.CascadeSwapDriver._staging_urgent(d, urgent)
    d._decode_live = lambda: False
    # formhp-linkpace-1028 (fbf6b91f0): _paced asks _link_skip before a pace wait; the fake has no link sampler -- the real
    # method's answer for an unmeasured link is False (the old pace)
    d._link_skip = lambda link: False
    d._link_free_now = lambda link: False   # formhp-p1cascade-1107 (T2 #12): the second look after the clear; unmeasured = not free
    return d


def test_pace_wait_is_bounded_by_wall_time_when_no_round_boundary_comes(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_WALL_DUTY", "0.5")
    fake = _fake_driver()
    done = []

    def work(i):
        time.sleep(0.006)  # each item spends the 5 ms budget
        done.append(i)

    t0 = time.monotonic()
    sc.CascadeSwapDriver._paced(fake, list(range(4)), work)
    dt = time.monotonic() - t0
    assert done == [0, 1, 2, 3] and fake.pace_waits == 3
    assert dt < 0.5, dt  # 4 x 6 ms work + 3 waits of <= 5 ms, not 3 x stage_idle_s (6 s)


def test_repair_job_stages_unpaced():
    fake = _fake_driver()
    done = []
    sc.CascadeSwapDriver._paced(fake, list(range(4)), lambda i: (time.sleep(0.006), done.append(i)), urgent=True)
    assert done == [0, 1, 2, 3] and fake.pace_waits == 0


# ---------------------------------------------------------------------------------------------------------------------
# (a) a drop / a grow opens the repair window; the next job is planned at once and marked urgent
# ---------------------------------------------------------------------------------------------------------------------
def _driver_stub():
    d = sc.CascadeSwapDriver.__new__(sc.CascadeSwapDriver)
    d.state, d.disabled, d.skips = d.IDLE, None, {}
    d._done, d._tick_ev = threading.Event(), threading.Event()
    d._urgent_until = 0.0
    d.urgent_jobs = 0
    return d


def test_a_dropped_job_opens_the_repair_window(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_URGENT_S", "8")
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_ROOM_NO_WINDOW", "0")  # formhp-roomwindow-1027: the old path, switched off
    d = _driver_stub()
    assert not d.urgent_now()
    d.state, d.job = d.STAGING_DOWN, types.SimpleNamespace(id=51, programs=[1, 2])
    d._done.set()
    d._bg_error = None
    assert d.yield_to_kv() is None and d.state == d.IDLE
    assert d.urgent_now() and d.skips["kv_cancel"] == 1 and d.skips["kv_urgent"] == 1


def test_repair_window_skips_the_adapt_gap(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_URGENT_S", "8")
    d = _driver_stub()
    d.settings = types.SimpleNamespace(lfu=True, adapt_every=1000)
    d.ticks, d._last_plan_tick, d.hold = 5, 4, False
    d.control = types.SimpleNamespace(acked=lambda: True)
    planned = []
    d._plan = lambda: planned.append(d.ticks)
    d._cancel = False
    d._advance()
    assert planned == []  # the adapt gap holds outside the window
    d.note_kv_grow("grow demoted=2640")
    d._advance()
    assert planned == [5]


def test_urgent_window_off_by_env(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_URGENT_S", "0")
    d = _driver_stub()
    d.note_kv_grow("grow")
    assert not d.urgent_now()


def test_kv_grow_tells_the_cascade_and_ranks_its_victims_by_the_given_heat():
    """HostKvElastic calls ``on_grow`` after a grow that demoted, with the victims chosen by the heat callable it was
    built with (build_for_host passes the executor's victim_heat)."""
    import test_formhp_kv_elastic_1026 as kt

    w = kt._world()
    told = []
    w.ex.on_grow = told.append
    ch = w.ex.grow(7000)
    assert ch.demoted == 6 and told == ["grow demoted=6"]


def test_build_for_host_wires_victim_heat_and_the_repair_window(monkeypatch):
    src = open(ke.__file__).read()
    assert "exe.victim_heat()" in src and 'on_grow=getattr(drv, "note_kv_grow", None)' in src


def test_env_defaults_on():
    from flliper.srt.environ import envs

    assert envs.FLLIPER_FORMHP_SWAP_FRESH_HALF_S.get() == 3.0
    assert envs.FLLIPER_FORMHP_SWAP_URGENT_S.get() == 8.0
    assert envs.FLLIPER_FORMHP_SWAP_WALL_DUTY.get() == 0.5


# ---------------------------------------------------------------------------------------------------------------------
# (f) the CPU warm-up runs only while it shortens the round (A/B control on the poller)
# ---------------------------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def warm_door():
    import torch  # noqa: F401

    import test_formhp_cputuer_1027 as ct
    from flliper.srt.layers.moe import formhp_cpu_nvfp4_avx2 as k
    from flliper.srt.layers.moe import formhp_cpu_tier as T

    if not k.cpu_has_avx2():
        pytest.skip("needs avx2")
    with T.CpuTier(ccds=ct.two_ccds(), knobs=dict(hugepages=0)) as t:
        ex = t.place([ct.expert(10 * i) for i in range(ct.NCPU)])
        d = ct.door(t, ex)
        st = d.warm_install(ct.routers(), ct.rows_table(), topk=ct.K, max_sel=3, pred_cpus=[])
        assert st["mode"] == "on", st
        assert "ctl=round-time A/B" in st["line"]
        yield ct, k.lib(), d
        ct.drop(d)


def _feed(L, h, rounds, on_ms, off_ms, t0=0):
    t, trace = t0, []
    for _ in range(rounds):
        on = L.formhp_warm_ctl_step(h, t)
        trace.append(on)
        t += int((on_ms if on else off_ms) * 1e6)
    return t, trace


def test_warm_ctl_switches_off_when_the_warm_up_lengthens_the_round(warm_door):
    ct, L, d = warm_door
    assert L.formhp_warm_set_ctl(d._h, 1, 4, 2, 10) == 0
    # probe: 4 blocks x 4 rounds (ON, OFF, ON, OFF), the 17th round decides; ON rounds 27.4 ms, OFF 23.9 ms (formb75 bs1)
    t, tr = _feed(L, d._h, 16 + 1, 27.4, 23.9)
    assert tr[0:4] == [1] * 4 and tr[4:8] == [0] * 4 and tr[8:12] == [1] * 4 and tr[12:16] == [0] * 4, tr
    assert tr[16] == 0, tr  # decided OFF: the hold's first round
    t, tr2 = _feed(L, d._h, 7, 27.4, 23.9, t)  # the rest of the hold (2 blocks x 4 rounds)
    s = d.warm_stats()
    assert tr2 == [0] * 7, tr2
    assert s["ctl"] == 1 and s["ctl_on"] == 0 and s["ctl_decide_off"] == 1 and s["ctl_decide_on"] == 0
    assert s["ctl_gain_us"] == pytest.approx(23900 - 27400, abs=1.0)
    _t, tr3 = _feed(L, d._h, 1, 27.4, 23.9, t)
    assert tr3 == [1]  # then it probes again, ON first


def test_warm_ctl_keeps_it_on_when_it_pays(warm_door):
    ct, L, d = warm_door
    assert L.formhp_warm_set_ctl(d._h, 1, 4, 2, 10) == 0
    t, _tr = _feed(L, d._h, 1 + 16, 20.0, 24.0)
    _t, tr2 = _feed(L, d._h, 8, 20.0, 24.0, t)
    s = d.warm_stats()
    assert tr2 == [1] * 8 and s["ctl_decide_on"] >= 1 and s["ctl_gain_us"] == pytest.approx(4000.0, abs=1.0)


def test_warm_off_launches_no_job_and_ctl_0_is_always_on(warm_door):
    import torch

    ct, L, d = warm_door
    assert L.formhp_warm_set_ctl(d._h, 1, 2, 4, 10) == 0
    _feed(L, d._h, 1 + 8, 30.0, 20.0)  # decides OFF, holds 4 blocks
    j0 = d.warm_stats()["jobs"]
    g = torch.Generator().manual_seed(3)
    x = (torch.randn(3, ct.H, generator=g) * 0.5).to(torch.bfloat16)
    ids = torch.full((3, 2), -1, dtype=torch.int32)
    ids[0, 0] = 1
    for layer in (1, 2):  # requests of layers > 0 do not move the control; with the warm-up off no job is launched
        ct.call(d, layer, x, ids, torch.ones(3, 2))
    assert d.warm_stats()["jobs"] == j0
    assert L.formhp_warm_set_ctl(d._h, 0, 24, 8, 10) == 0  # FLLIPER_FORMHP_CPU_WARM_CTL=0: always on
    ct.call(d, 1, x, ids, torch.ones(3, 2))
    assert d.warm_stats()["jobs"] == j0 + 1


def test_warm_ctl_env_defaults():
    from flliper.srt.layers.moe import formhp_cpu_warm as CW

    assert CW.warm_ctl_from_env() == (1, 24, 8, 10)


# ---------------------------------------------------------------------------------------------------------------------
# formb77b: a traffic shift (not only a grow) opens the repair window -- the drift trigger
# ---------------------------------------------------------------------------------------------------------------------
def test_fresh_cold_share_counts_decode_rows_only():
    tabs = tables(1)
    clk = Clock()
    s = lsettings(seed_prompt_tokens=4.0)
    ex = lexec(tabs, s, clk)
    cpu = ids_of(tabs, TIER_CPU)
    host = ids_of(tabs, TIER_HOST)
    row = np.zeros(E)
    row[host] = 1.0
    row[cpu[0]] = 1.0  # 20 % of the decode lookups on the CPU tier (5 lookups: below the prompt threshold of 8)
    ex.observe_row(0, row)
    assert ex.fresh_cold_share(min_lookups=1.0) == pytest.approx(0.2)
    thr = float(ex.tuner.seed_threshold().value)
    big = np.zeros(E)
    big[cpu] = 50.0 * thr  # a prompt on CPU experts: not decode, the share stays
    ex.observe_row(0, big)
    assert ex.fresh_cold_share(min_lookups=1.0) == pytest.approx(0.2)
    assert np.isnan(lexec(tables(1), s, Clock()).fresh_cold_share())  # no lookups: no verdict


def test_drift_opens_the_repair_window_and_a_placed_traffic_does_not(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_URGENT_S", "8")
    d = _driver_stub()
    d.executor = types.SimpleNamespace(fresh_cold_share=lambda: 0.102, cold_share=lambda: 0.006)  # formb77b job 56
    assert d.drift_check().startswith("drift") and d.urgent_now() and d.skips["drift"] == 1
    d2 = _driver_stub()
    d2.executor = types.SimpleNamespace(fresh_cold_share=lambda: 0.012, cold_share=lambda: 0.006)  # converged bs6 (~4/layer)
    assert d2.drift_check() is None and not d2.urgent_now()
    d3 = _driver_stub()
    d3.executor = types.SimpleNamespace(fresh_cold_share=lambda: float("nan"), cold_share=lambda: 0.0)
    assert d3.drift_check() is None and not d3.urgent_now()
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_DRIFT", "0")
    d4 = _driver_stub()
    d4.executor = d.executor
    assert d4.drift_check() is None and not d4.urgent_now()


def test_drift_check_is_rate_limited(monkeypatch):
    d = _driver_stub()
    calls = []
    d.executor = types.SimpleNamespace(fresh_cold_share=lambda: calls.append(1) or 0.0, cold_share=lambda: 0.0)
    for _ in range(10):
        d.drift_check()
    assert len(calls) == 1


# ---------------------------------------------------------------------------------------------------------------------
# formb79: the prefill chunk's room has priority over cascade jobs (granted in the same tick, no repair job under it)
# ---------------------------------------------------------------------------------------------------------------------
def test_room_request_during_a_running_urgent_job_is_granted_in_the_same_call(monkeypatch):
    """formb79: "give 4117 MiB ... -> ElasticRefused: the cascade's staging_down thread is stopping". A staging thread
    in the middle of a unit (40 ms) when the room asks: yield_to_kv waits for the unit, drops the job and returns None (the
    room / grow proceeds now); the drop opens no repair window while the room is held."""
    # formhp-relocev-1109 S2 (R2): the wait is the FLLIPER_FORMHP_CASCADE_SAFEPOINT=0 path now (the bisect / emergency way); with the switch ON (default) yield_to_kv waits for
    # nothing and the staging thread's end is the event the room retries on -- pinned in test_formhp_relocev_s2_1109 (no_wait / stopped / room-want hold tests)
    monkeypatch.setenv("FLLIPER_FORMHP_CASCADE_SAFEPOINT", "0")
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_YIELD_WAIT_S", "0.5")
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_URGENT_S", "8")
    d = _driver_stub()
    room = {"held": 0}
    d.room_held = lambda: room["held"] > 0
    d.note_kv_grow("grow demoted=480")
    assert d.urgent_now()  # a running urgent (repair) job ...
    d.state, d.job = d.STAGING_DOWN, types.SimpleNamespace(id=42, programs=[1] * 256)
    d._bg_error = None
    d._cancel = False

    def unit():
        time.sleep(0.04)  # the staging thread finishes its unit, then sees _cancel
        d._done.set()

    th = threading.Thread(target=unit)
    th.start()
    room["held"] = 4117 << 20  # set_transient sets the room before its grow asks ready()
    t0 = time.monotonic()
    why = d.yield_to_kv()
    th.join()
    assert why is None, why
    assert d.state == d.IDLE and d.job is None and time.monotonic() - t0 < 0.4
    assert d.skips["kv_cancel"] == 1 and d.skips.get("kv_cancel_wait", 0) == 0
    # formhp-chain-1027: the window stays open under the held room -- PEERS-ONLY (_plan_compute sets executor.peers_only from
    # room_now: CPU <-> 3080, nothing into the 5090); was: closed, the grow's victims sat on the CPU tier for the prefill
    assert d.urgent_now() and d.room_now()
    # formhp-roomwindow-1027: the drop itself opens (renews) no window; the open one is the grow's from above
    assert d.skips["drop_no_window"] == 1 and "urgent_room_held" not in d.skips
    room["held"] = 0
    d.note_kv_grow("grow")
    assert d.urgent_now()  # the room went back: grows / drift open the window again


def test_a_drift_window_while_the_room_is_held_is_peers_only(monkeypatch):
    # formhp-chain-1027: was "no drift window while the room is held" -- the CPU tier computing far more than planned under a
    # prefill room is exactly when the 3080s must take the hot CPU experts; the plans are peers-only while room_now()
    d = _driver_stub()
    d.room_held = lambda: True
    d.executor = types.SimpleNamespace(fresh_cold_share=lambda: 0.3, cold_share=lambda: 0.006)
    assert d.drift_check() is not None and d.urgent_now() and d.room_now()


def test_a_unit_that_does_not_finish_in_time_is_still_named(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_YIELD_WAIT_S", "0.05")
    d = _driver_stub()
    d.state, d.job = d.STAGING_DOWN, types.SimpleNamespace(id=7, programs=[1])
    why = d.yield_to_kv()
    assert why is not None and "stopping" in why and d.state == d.STAGING_DOWN


def test_build_for_host_wires_the_room_priority():
    src = open(ke.__file__).read()
    assert 'drv.room_held = lambda: room_in_use(ex)' in src  # formhp-handback-1027 (6bb0a62ea) wires the room through room_in_use


def test_a_stuck_warm_slot_does_not_stop_the_launches(warm_door):
    """753fd0c40 boots (formb75 and others): "FORMHP-CPU-WARM ... jobs=0 skip_busy=6016" -- with 2 slots and
    "next slot or skip", one participant that cannot leave one slot skipped every launch. Now: 4 slots, the first free one."""
    import torch

    ct, L, d = warm_door
    assert L.formhp_warm_set_ctl(d._h, 0, 24, 8, 10) == 0  # always on: every request launches
    g = torch.Generator().manual_seed(5)
    x = (torch.randn(3, ct.H, generator=g) * 0.5).to(torch.bfloat16)
    ids = torch.full((3, 2), -1, dtype=torch.int32)
    ids[0, 0] = 1
    ct.call(d, 0, x, ids, torch.ones(3, 2))
    cur = L.formhp_warm_test_hold_slot(d._h, 0, 0)
    held = [(cur + 1) % 4, (cur + 2) % 4]
    for sl in held:
        L.formhp_warm_test_hold_slot(d._h, sl, +1)  # two slots never free again
    try:
        s0 = d.warm_stats()
        for i in range(12):
            ct.call(d, i % 2, x, ids, torch.ones(3, 2))
        s1 = d.warm_stats()
        assert s1["jobs"] - s0["jobs"] >= 10, (s0["jobs"], s1["jobs"], s1["skip_busy"] - s0["skip_busy"])
    finally:
        for sl in held:
            L.formhp_warm_test_hold_slot(d._h, sl, -1)
