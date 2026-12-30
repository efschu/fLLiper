# SPDX-License-Identifier: Apache-2.0
"""formhp-schedcore-1104 (H4): the host rank's scheduler-main gets ONE WHOLE physical core.

Danger directions (each has a test here and a mutant in the H4 report):
  (a) a RT scheduler thread starves others / lames its core when it spins: SCHED_RESET_ON_FORK on the raise, a duty guard that
      demotes, a sweep that moves every inherited thread / child off the core;
  (b) the door stage loses compute: the CPU tier gives exactly ONE core and nothing is double-booked;
  (c) peers (rank 1/2) and several processes never claim the same core: flock per core + the host's published reservation;
  (d) no SMT / few cores / a cpuset smaller than expected: a clean fallback with a named line.
Real thread affinities where the test needs them (Linux), a fake sysfs for the topology, an injected RT setter (a test process
may not hold CAP_SYS_NICE). Plain pytest, never -n.
"""

from __future__ import annotations

import logging
import os
import subprocess
import sys
import threading

import pytest

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

from flliper.srt import feature_effect as fe
from flliper.srt import formhp_bg_pin as bg
from flliper.srt import formhp_sched_core as sc

ALLOWED = sorted(os.sched_getaffinity(0))


# ---------------------------------------------------------------------------------------------------------------------
# fake sysfs: ``ccds`` x ``cores`` cores, ``smt`` threads per core, cpu numbering like Linux on Zen (sibling = cpu + ncores)
# ---------------------------------------------------------------------------------------------------------------------
def _fake_sysfs(root, ccds=2, cores=4, smt=2):
    n = ccds * cores
    for core in range(n):
        sib = [core + k * n for k in range(smt)]
        ccd = core // cores
        l3 = [c + k * n for k in range(smt) for c in range(ccd * cores, (ccd + 1) * cores)]
        for cpu in sib:
            d = root / f"cpu{cpu}"
            (d / "topology").mkdir(parents=True)
            (d / "cache" / "index3").mkdir(parents=True)
            (d / "topology" / "core_id").write_text(f"{core}\n")
            (d / "topology" / "physical_package_id").write_text("0\n")
            (d / "topology" / "thread_siblings_list").write_text(",".join(str(x) for x in sib) + "\n")
            (d / "cache" / "index3" / "shared_cpu_list").write_text(",".join(str(x) for x in sorted(l3)) + "\n")
    return str(root)


@pytest.fixture
def clean(tmp_path, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SCHED_OWN_CORE_LOCK_DIR", str(tmp_path / "locks"))
    (tmp_path / "locks").mkdir()
    sc.reset_for_tests()
    bg._MAIN_PIN.clear()
    yield tmp_path
    sc.reset_for_tests()
    os.sched_setaffinity(0, ALLOWED)  # a sweep in a test may have moved this (pytest's main) thread off a fake core
    bg.release_cpus(list(bg.local_reserved_cpus()))
    if bg._MAIN_PIN:
        bg.remove_listener(bg._repin_main)
    bg._MAIN_PIN.clear()
    fe._FEATURES.pop(sc.FEATURE, None)


# ---------------------------------------------------------------------------------------------------------------------
# topology + choice
# ---------------------------------------------------------------------------------------------------------------------
def test_read_cores_groups_siblings_and_l3(tmp_path):
    cores = sc.read_cores(_fake_sysfs(tmp_path))
    assert len(cores) == 8
    c5 = next(c for c in cores if c.core_id == 5)
    assert c5.cpus == (5, 13) and c5.ccd == 1
    assert {c.ccd for c in cores} == {0, 1}


def test_auto_choice_takes_the_highest_core_of_the_last_ccd_without_a_seat(tmp_path):
    cores = sc.read_cores(_fake_sysfs(tmp_path))
    ch = sc.choose(cores, allowed=range(16))
    assert ch.core is not None and ch.core.core_id == 7 and ch.core.cpus == (7, 15)
    seat = sc.choose(cores, allowed=range(16), seat=True)  # a guest seat keeps the LLM on CCD0 (formhp_cpu_tier seat rule)
    assert seat.core.core_id == 3 and seat.core.cpus == (3, 11)


def test_avoid_list_and_taken_cpus_are_respected(tmp_path):
    cores = sc.read_cores(_fake_sysfs(tmp_path))
    ch = sc.choose(cores, allowed=range(16), avoid={4, 5, 6, 7, 12, 13, 14, 15})
    assert ch.core.ccd == 0 and ch.core.core_id == 3
    ch = sc.choose(cores, allowed=range(16), taken={15})  # e.g. an explicitly configured door poller cpu
    assert ch.core.core_id == 6


def test_forced_core_wins_and_an_impossible_force_falls_back_to_auto_by_name(tmp_path):
    cores = sc.read_cores(_fake_sysfs(tmp_path))
    assert sc.choose(cores, allowed=range(16), forced=2).core.core_id == 2
    ch = sc.choose(cores, allowed=[c for c in range(16) if c != 10], forced=2)  # core 2's sibling 10 is not ours
    assert ch.core.core_id == 7 and "forced=2" in ch.note


def test_d_no_smt_still_owns_a_whole_core(tmp_path):
    cores = sc.read_cores(_fake_sysfs(tmp_path, smt=1))
    ch = sc.choose(cores, allowed=range(8))
    assert ch.core.cpus == (7,) and ch.smt == 1


def test_d_few_cores_fall_back(tmp_path):
    cores = sc.read_cores(_fake_sysfs(tmp_path))
    ch = sc.choose(cores, allowed=[0, 1, 8, 9], min_cores=4)
    assert ch.core is None and ch.reason.startswith("few-cores")


def test_d_cpuset_with_one_sibling_per_core_falls_back(tmp_path):
    cores = sc.read_cores(_fake_sysfs(tmp_path))
    ch = sc.choose(cores, allowed=range(8))  # 0-7 only: every core's second thread belongs to someone else
    assert ch.core is None and ch.reason.startswith("no-whole-core")


def test_d_unreadable_topology_falls_back(tmp_path):
    ch = sc.choose(sc.read_cores(str(tmp_path / "nothing")), allowed=range(16))
    assert ch.core is None and ch.reason == "no-topology"


# ---------------------------------------------------------------------------------------------------------------------
# (c) claim: flock per core, the published reservation of the host
# ---------------------------------------------------------------------------------------------------------------------
def test_c_a_core_held_by_another_process_is_skipped(clean, tmp_path):
    sysfs = _fake_sysfs(tmp_path / "sys")
    import fcntl

    fd = os.open(sc.lock_path(str(clean / "locks"), (7, 15)), os.O_CREAT | os.O_RDWR, 0o644)
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)  # a second open file description = what another process would hold
    try:
        got = sc.claim(sysfs=sysfs, allowed=range(16), reserve=False)
        assert got is not None and got["core"] == 6
    finally:
        os.close(fd)


def test_c_two_processes_never_claim_the_same_core(clean, tmp_path):
    sysfs = _fake_sysfs(tmp_path / "sys")
    code = ("import sys,time; from flliper.srt import formhp_sched_core as sc; "
            f"g=sc.claim(sysfs={sysfs!r}, allowed=range(16), reserve=False); print(g['core'] if g else -1, flush=True); "
            "sys.stdin.readline()")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    ps = [subprocess.Popen([sys.executable, "-c", code], stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env, text=True)
          for _ in range(2)]
    try:
        got = [int(p.stdout.readline()) for p in ps]
    finally:
        for p in ps:
            p.stdin.write("\n")
            p.stdin.flush()
            p.wait(30)
    assert sorted(got) == [6, 7]


def test_c_a_peer_never_takes_the_hosts_published_core(clean, tmp_path):
    sysfs = _fake_sysfs(tmp_path / "sys")
    bg.set_published_reserved([7, 15])  # what a peer reads from the detach board
    try:
        got = sc.claim(sysfs=sysfs, allowed=range(16), reserve=False)
        assert got is not None and got["core"] != 7
    finally:
        bg.set_published_reserved([])


def test_env_off_claims_nothing(clean, tmp_path, monkeypatch, caplog):
    monkeypatch.setenv("FLLIPER_FORMHP_SCHED_OWN_CORE", "0")
    with caplog.at_level(logging.INFO):
        assert sc.claim(sysfs=_fake_sysfs(tmp_path / "sys"), allowed=range(16)) is None
    assert any("FORMHP-SCHED-CORE off" in r.getMessage() for r in caplog.records)
    assert bg.sched_core_cpus() == ()


def test_d_fallback_line_is_named(clean, tmp_path, caplog):
    with caplog.at_level(logging.INFO):
        assert sc.claim(sysfs=_fake_sysfs(tmp_path / "sys"), allowed=range(8)) is None
    assert any("FORMHP-SCHED-CORE fallback=no-whole-core" in r.getMessage() for r in caplog.records)


# ---------------------------------------------------------------------------------------------------------------------
# the core in the BG-PIN registry: reserved for everyone else, never the base of a placement
# ---------------------------------------------------------------------------------------------------------------------
def _need(n):
    if len(ALLOWED) < n:
        pytest.skip(f"needs {n} allowed cpus")


def test_core_is_reserved_published_and_never_a_background_cpu(clean):
    _need(4)
    core = tuple(ALLOWED[-2:])
    bg.set_sched_core(core, core=99, allowed=ALLOWED)
    assert set(core) <= set(bg.local_reserved_cpus())  # published to the peers by the detach board's listener
    assert not set(core) & set(bg.background_cpus())
    # a thread / child the scheduler-main started inherited the core: its placement base is the process, not the core
    assert bg.process_cpus(core) == [c for c in ALLOWED if c not in core]
    cpus, _nice = bg.worker_placement(core)  # the PLE pread workers created from the pinned main thread
    assert cpus and not set(cpus) & set(core)


def test_a_thread_inheriting_the_core_leaves_it_when_it_pins_itself(clean):
    _need(4)
    core = tuple(ALLOWED[-2:])
    bg.set_sched_core(core, core=99, allowed=ALLOWED)
    box = {}

    def run():
        os.sched_setaffinity(0, core)  # what a thread started by the pinned scheduler-main inherits
        bg.pin_background_thread("child")
        box["aff"] = sorted(os.sched_getaffinity(0))

    t = threading.Thread(target=run)
    t.start()
    t.join(10)
    assert box["aff"] and not set(box["aff"]) & set(core)


def test_main_thread_pinned_onto_its_core_with_rt_reset_on_fork(clean, monkeypatch):
    _need(4)
    calls = []
    monkeypatch.setattr(sc, "_setsched", lambda tid, pol, prio: calls.append((tid, pol, prio)))
    monkeypatch.setattr(sc, "_start_guard", lambda tid: None)
    core = tuple(ALLOWED[-2:])
    ev, ready, box = threading.Event(), threading.Event(), {}

    def run():
        box["tid"] = threading.get_native_id()
        ready.set()
        ev.wait(30)

    t = threading.Thread(target=run, daemon=True)
    t.start()
    ready.wait(5)
    try:
        bg.set_sched_core(core, core=99, allowed=ALLOWED)
        bg.reserve_cpus(ALLOWED[:1])  # the CPU tier
        line = bg.pin_main_thread(tid=box["tid"])
        assert sorted(os.sched_getaffinity(box["tid"])) == sorted(core)
        assert "own core" in line
        assert calls and calls[0][0] == box["tid"] and calls[0][2] == 1
        assert calls[0][1] & os.SCHED_RESET_ON_FORK, "children of a RT scheduler-main must not inherit SCHED_FIFO"
        assert calls[0][1] & ~os.SCHED_RESET_ON_FORK == os.SCHED_FIFO
        on = sc.last_on_line()
        assert on.startswith("FORMHP-SCHED-CORE on core=99 cpus=[")
        for key in ("rt=fifo/1", "cpu_tier_cpus=[", "ple_cpus=", "overlap=none"):
            assert key in on
        _l, warn = bg.main_thread_lines(box["tid"])
        assert warn is None or "own core" not in warn
    finally:
        ev.set()
        t.join(5)


def test_rt_refused_is_a_named_cfs_fallback(clean, monkeypatch):
    _need(4)

    def refuse(tid, pol, prio):
        raise PermissionError(1, "Operation not permitted")

    monkeypatch.setattr(sc, "_setsched", refuse)
    monkeypatch.setattr(sc, "_start_guard", lambda tid: None)
    core = tuple(ALLOWED[-2:])
    bg.set_sched_core(core, core=99, allowed=ALLOWED)
    rt = sc.apply_rt(threading.get_native_id())
    assert rt.startswith("cfs(refused")


# ---------------------------------------------------------------------------------------------------------------------
# (a) the guard and the sweep
# ---------------------------------------------------------------------------------------------------------------------
def test_a_guard_demotes_a_spinning_rt_thread_and_raises_it_again_after_the_cooldown():
    g = sc.DutyGuard(window_s=0.5, duty=0.9, cooldown_s=2.0)
    t, run = 0.0, 0.0
    acts = []
    for _ in range(12):  # 0.6 s at 100 % on-CPU (a spin on its own core)
        t += 0.05
        run += 0.05e9
        acts.append(g.step(t, run))
    assert "demote" in acts
    acts2 = []
    for _ in range(60):  # 3 s mostly asleep
        t += 0.05
        run += 0.01e9
        acts2.append(g.step(t, run))
    assert "raise" in acts2
    assert g.demotes == 1


def test_a_guard_leaves_a_normal_decode_duty_alone():
    g = sc.DutyGuard(window_s=0.5, duty=0.9, cooldown_s=2.0)
    t, run = 0.0, 0.0
    for _ in range(200):  # the decode round: 8.5-15 ms CPU per 20-60 ms (package table), ~45 %
        t += 0.05
        run += 0.0225e9
        assert g.step(t, run) is None
    assert g.demotes == 0


def test_a_sweep_moves_inherited_threads_off_the_core_and_leaves_the_rest(clean):
    _need(4)
    core = tuple(ALLOWED[-2:])
    other = ALLOWED[0]
    bg.set_sched_core(core, core=99, allowed=ALLOWED)
    ev, ready, tids = threading.Event(), threading.Barrier(3), {}

    def inherit():
        os.sched_setaffinity(0, core)
        tids["inh"] = threading.get_native_id()
        ready.wait(5)
        ev.wait(30)

    def tier():
        os.sched_setaffinity(0, [other])  # a CPU-tier worker: one cpu, not the core
        tids["tier"] = threading.get_native_id()
        ready.wait(5)
        ev.wait(30)

    ts = [threading.Thread(target=inherit, daemon=True), threading.Thread(target=tier, daemon=True)]
    for t in ts:
        t.start()
    ready.wait(5)
    try:
        moved = sc.sweep(main_tid=threading.get_native_id())
        assert moved["threads"] >= 1
        assert not set(os.sched_getaffinity(tids["inh"])) & set(core)
        assert sorted(os.sched_getaffinity(tids["tier"])) == [other]
    finally:
        ev.set()
        for t in ts:
            t.join(5)


# ---------------------------------------------------------------------------------------------------------------------
# (b) the door stage gives exactly one core, nothing double-booked
# ---------------------------------------------------------------------------------------------------------------------
@pytest.mark.skipif(len(ALLOWED) < 3, reason="needs three cpus")
@pytest.mark.parametrize("hook", [True, False, "switched off"])
def test_a_thread_started_by_scheduler_main_is_off_the_core_before_its_first_line(clean, hook, monkeypatch):
    """qwen-1224: the slot audit computed on the core's other hardware thread for up to a second beside a prompt's pass, until the sweep came. ``hook`` False = the mutant (no hook in the bootstrap);
    "switched off" = FLLIPER_FORMHP_SCHED_CORE_LEAVE=0, which any thread's start reads: as before, the sweep's."""
    from flliper.srt import formhp_pf2b_switches as sw
    from flliper.srt import formhp_thread_names as tn

    monkeypatch.delenv(sc.LEAVE_ENV, raising=False)
    if hook == "switched off":
        monkeypatch.setenv(sc.LEAVE_ENV, "0")
    assert sc.LEAVE_ENV in sw.NAMES
    core, seen = ALLOWED[-1:], {}
    bg.set_sched_core(core, 7, ALLOWED)
    tn._uninstall_for_tests()
    if hook:
        tn.install()

    def main():                                                                    # stands for scheduler-main: pinned onto its core
        os.sched_setaffinity(0, core)
        sc._STATE.update(main_tid=threading.get_native_id(), left=0)                 # (this stand-in is a new thread itself: the hook took it off, the line above put it on)
        t = threading.Thread(target=lambda: seen.update(first=sorted(os.sched_getaffinity(0))), name="formhp-live-audit")
        t.start(); t.join()
        seen["main"] = sorted(os.sched_getaffinity(0))

    try:
        m = threading.Thread(target=main); m.start(); m.join()
    finally:
        tn._uninstall_for_tests()
    assert seen["main"] == core                                                    # scheduler-main itself stays
    assert (not set(seen["first"]) & set(core)) if hook is True else seen["first"] == core, seen
    assert sc._STATE.get("left", 0) == int(hook is True)


def test_the_log_says_how_many_threads_left_the_core_by_themselves(clean, monkeypatch, caplog):
    """qwen-1224: what acts has a line in the log. New threads: a line; none: no line, and never more than one in five minutes."""
    monkeypatch.setattr(sc, "sweep", lambda tid, full=True: sc._STATE.update(swept={"threads": 2, "children": 0}))
    monkeypatch.setitem(sc._STATE, "left", 0)
    g = sc._Guard(4245, read_run=lambda tid: 0.0, read_aff=lambda tid: set(), set_aff=lambda tid, c: None)
    said = lambda: [r.getMessage() for r in caplog.records if "before their first line" in r.getMessage()]  # noqa: E731
    with caplog.at_level("INFO"):
        g.tick(1.0)
        assert not said()
        sc._STATE["left"] = 3
        g.tick(3.0)
        assert len(said()) == 1 and "3 thread(s)" in said()[0] and "2 were found" in said()[0] and sc.LEAVE_ENV in said()[0]
        sc._STATE["left"] = 9
        g.tick(5.0)
        assert len(said()) == 1
        g.tick(400.0)
        assert len(said()) == 2 and "9 thread(s)" in said()[1]
        g.tick(900.0)
    assert len(said()) == 2


def test_without_an_own_core_a_new_thread_stays_where_it_is(clean):
    before = sorted(os.sched_getaffinity(0))
    assert sc.leave_core() is False and sorted(os.sched_getaffinity(0)) == before


def test_b_poller_choice_never_lands_on_the_core(clean):
    _need(4)
    from flliper.srt.layers.moe.formhp_door_runtime import choose_poller_cpus

    core = tuple(ALLOWED[1:3])
    bg.set_sched_core(core, core=99, allowed=ALLOWED)
    got = choose_poller_cpus([ALLOWED[0]], ALLOWED)
    assert got and not set(got) & set(core)


def test_b_cpu_tier_gives_exactly_one_core(clean):
    from flliper.srt.layers.moe import formhp_cpu_nvfp4_avx2 as k
    from flliper.srt.layers.moe import formhp_cpu_tier as T

    if not k.cpu_has_avx2():
        pytest.skip("needs avx2")
    phys = [c for c in ALLOWED][:4]
    if len(phys) < 4:
        pytest.skip("needs 4 allowed cpus")
    topo = [T.Ccd(0, tuple(phys), tuple(phys))]
    with T.CpuTier(ccds=topo) as before:
        n_before = sum(len(c) for _, c in before.pool_cpus)
    bg.set_sched_core((phys[-1],), core=99, allowed=ALLOWED)
    with T.CpuTier(ccds=topo) as after:
        cpus = [c for _, cs in after.pool_cpus for c in cs]
    assert len(cpus) == n_before - 1
    assert phys[-1] not in cpus


# ---------------------------------------------------------------------------------------------------------------------
# FEATURE-EFFECT sched-own-core
# ---------------------------------------------------------------------------------------------------------------------
def _flush():
    return [ln for ln in fe.tick(now=fe._clock() + 10 * fe.window_s()) if f"name={sc.FEATURE} " in ln]


def test_feature_effect_ok_when_the_run_queue_wait_is_gone(clean):
    fe.tick(now=fe._clock())
    sc._STATE["claimed"] = {"core": 7, "cpus": (7, 15)}
    sc._STATE["rt"] = "fifo/1"
    for _ in range(5):
        sc.dstep_note(rq_ms=0.01, sleep_ms=12.0, cpu_ms=8.0, pace_x=1.05, rows=8)
    sc.graphclock_note(door_wait_ms=0.4, cpu_rtt_layer_us=80.0)
    lines = _flush()
    assert lines, "one FEATURE-EFFECT line per window"
    ln = lines[0]
    assert "verdict=OK" in ln and "metric=rq_ms_per_round" in ln
    for key in ("own_core=7", "rt=fifo/1", "rq_ref_ms=0.27", "pace_x_p50=1.05", "gil_wait_ms_p50=12.0", "sched_cpu_ms_p50=8.00",
                "door_wait_ms_p50=0.40", "cpu_rtt_layer_us_p50=80.0"):
        assert key in ln, key


def test_feature_effect_harm_when_worse_than_before(clean):
    fe.tick(now=fe._clock())
    sc._STATE["claimed"] = {"core": 7, "cpus": (7, 15)}
    for _ in range(5):
        sc.dstep_note(rq_ms=0.9, sleep_ms=12.0, cpu_ms=8.0, pace_x=2.4, rows=48)  # bs6, reference 0.67
    ln = _flush()[0]
    assert "verdict=HARM" in ln and "rq_ref_ms=0.67" in ln


def test_feature_effect_reference_when_off(clean):
    fe.tick(now=fe._clock())
    for _ in range(3):
        sc.dstep_note(rq_ms=0.4, sleep_ms=12.0, cpu_ms=8.0, pace_x=2.4, rows=16)
    ln = _flush()[0]
    assert "active=0" in ln and "verdict=OK" in ln and "reference" in ln


# ---------------------------------------------------------------------------------------------------------------------
# H4 review (05.11.): F1 PLE workers started from the pinned main, F2 guard / sweep gaps, F3 MAIN_PIN=0, F4 lost core
# ---------------------------------------------------------------------------------------------------------------------
def test_f3_main_pin_off_claims_no_core(clean, tmp_path, monkeypatch, caplog):
    monkeypatch.setenv("FLLIPER_FORMHP_MAIN_PIN", "0")
    with caplog.at_level(logging.INFO):
        assert sc.claim(sysfs=_fake_sysfs(tmp_path / "sys"), allowed=range(16)) is None
    assert any("FORMHP-SCHED-CORE fallback=main-pin-off" in r.getMessage() for r in caplog.records)
    assert bg.sched_core_cpus() == ()


def test_f2_m3_guard_keeps_a_spinning_thread_down_past_the_cooldown():
    g = sc.DutyGuard(window_s=0.5, duty=0.9, cooldown_s=2.0)
    t, run, acts = 0.0, 0.0, []
    for _ in range(120):  # 6 s at 100 % on-CPU: three cooldowns long
        t += 0.05
        run += 0.05e9
        acts.append(g.step(t, run))
    assert acts.count("demote") == 1 and "raise" not in acts


class _Calls(list):
    def __call__(self, tid, pol, prio):
        self.append((tid, pol, prio))


def _guard_env(monkeypatch, every_ms="50"):
    for k, v in (("FLLIPER_FORMHP_SCHED_RT_GUARD_MS", every_ms), ("FLLIPER_FORMHP_SCHED_RT_WINDOW_MS", "500"),
                 ("FLLIPER_FORMHP_SCHED_RT_DUTY_PCT", "90"), ("FLLIPER_FORMHP_SCHED_RT_COOLDOWN_MS", "2000"),
                 ("FLLIPER_FORMHP_SCHED_OWN_CORE_SWEEP", "0")):
        monkeypatch.setenv(k, v)


def test_f2_m5_m15_guard_tick_demotes_and_raises_with_reset_on_fork(clean, monkeypatch):
    _need(4)
    core = tuple(ALLOWED[-2:])
    bg.set_sched_core(core, core=99, allowed=ALLOWED)
    calls = _Calls()
    monkeypatch.setattr(sc, "_setsched", calls)
    _guard_env(monkeypatch)
    sc._STATE["rt_want"] = (os.SCHED_FIFO, 1)
    box = {"run": 0.0}
    g = sc._Guard(4242, read_run=lambda tid: box["run"], read_aff=lambda tid: set(core), set_aff=lambda tid, c: None)
    t = 0.0
    for _ in range(12):  # 0.6 s spinning
        t += 0.05
        box["run"] += 0.05e9
        g.tick(t)
    assert calls, "the guard thread's tick must call _demote on a spin"
    tid, pol, prio = calls[-1]
    assert tid == 4242 and pol & os.SCHED_RESET_ON_FORK and pol & ~os.SCHED_RESET_ON_FORK == os.SCHED_OTHER
    assert sc._STATE["rt_state"] == "duty-demoted"
    n = len(calls)
    for _ in range(60):  # 3 s mostly asleep
        t += 0.05
        box["run"] += 0.01e9
        g.tick(t)
    assert len(calls) == n + 1
    tid, pol, prio = calls[-1]
    assert pol & os.SCHED_RESET_ON_FORK and pol & ~os.SCHED_RESET_ON_FORK == os.SCHED_FIFO and prio == 1
    assert sc._STATE["rt_state"] == "rt"


def test_f2_m5_guard_thread_is_wired(clean, monkeypatch):
    _need(4)
    import time as _t

    core = tuple(ALLOWED[-2:])
    bg.set_sched_core(core, core=99, allowed=ALLOWED)
    calls = _Calls()
    monkeypatch.setattr(sc, "_setsched", calls)
    _guard_env(monkeypatch, every_ms="10")
    sc._STATE["rt_want"] = (os.SCHED_FIFO, 1)
    t0 = _t.monotonic()
    g = sc._Guard(4243, read_run=lambda tid: (_t.monotonic() - t0) * 1e9, read_aff=lambda tid: set(core),
                  set_aff=lambda tid, c: None)
    g.start()
    try:
        deadline = _t.monotonic() + 5.0
        while not calls and _t.monotonic() < deadline:
            _t.sleep(0.02)
    finally:
        g.stop.set()
        g.join(5)
    assert calls and calls[0][1] & ~os.SCHED_RESET_ON_FORK == os.SCHED_OTHER
    assert _t.monotonic() - t0 < 2.0, "demote within window + a few ticks"


def test_f4_lost_core_demotes_and_the_regained_pin_raises(clean, monkeypatch):
    _need(4)
    core = tuple(ALLOWED[-2:])
    bg.set_sched_core(core, core=99, allowed=ALLOWED)
    calls = _Calls()
    monkeypatch.setattr(sc, "_setsched", calls)
    _guard_env(monkeypatch)
    sc._STATE["rt_want"] = (os.SCHED_FIFO, 1)
    box = {"aff": set(ALLOWED)}  # the cpuset shrank / changed: the kernel reset the affinity to the whole set

    def refuse(tid, cpus):
        raise OSError(22, "Invalid argument")

    g = sc._Guard(4244, read_run=lambda tid: 0.0, read_aff=lambda tid: set(box["aff"]), set_aff=refuse)
    g.tick(1.0)
    assert calls and calls[-1][1] & ~os.SCHED_RESET_ON_FORK == os.SCHED_OTHER
    assert sc._STATE["rt_state"] == "lost-core" and sc._STATE["rt_lost"] == 1
    box["aff"] = set(core)
    g.tick(3.0)
    assert calls[-1][1] & ~os.SCHED_RESET_ON_FORK == os.SCHED_FIFO and sc._STATE["rt_state"] == "rt"


def _children_supported():
    return os.path.exists(f"/proc/self/task/{threading.get_native_id()}/children")


def test_f2_m6_sweep_moves_a_child_process_off_the_core(clean):
    _need(4)
    if not _children_supported():
        pytest.skip("no /proc/<pid>/task/<tid>/children (CONFIG_PROC_CHILDREN)")
    core = tuple(ALLOWED[-2:])
    bg.set_sched_core(core, core=99, allowed=ALLOWED)
    box = {}

    def start():
        os.sched_setaffinity(0, core)  # the pinned scheduler-main starts a process: it inherits the core
        box["p"] = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])

    t = threading.Thread(target=start)
    t.start()
    t.join(10)
    p = box["p"]
    try:
        assert set(os.sched_getaffinity(p.pid)) <= set(core)
        moved = sc.sweep(main_tid=threading.get_native_id(), full=True)
        assert moved["children"] >= 1
        assert not set(os.sched_getaffinity(p.pid)) & set(core)
    finally:
        p.kill()
        p.wait(10)


def test_incremental_sweep_checks_only_new_threads(clean):
    _need(4)
    core = tuple(ALLOWED[-2:])
    bg.set_sched_core(core, core=99, allowed=ALLOWED)
    ev, ready = threading.Event(), threading.Event()
    box = {}

    def old():
        box["old"] = threading.get_native_id()
        ready.set()
        ev.wait(30)

    t_old = threading.Thread(target=old, daemon=True)
    t_old.start()
    ready.wait(5)
    me = threading.get_native_id()
    try:
        sc.sweep(main_tid=me, full=True)  # everything seen
        os.sched_setaffinity(box["old"], core)  # an old thread placed onto the core later (not the inherited case)
        new_ready = threading.Event()

        def new():
            os.sched_setaffinity(0, core)
            box["new"] = threading.get_native_id()
            new_ready.set()
            ev.wait(30)

        t_new = threading.Thread(target=new, daemon=True)
        t_new.start()
        new_ready.wait(5)
        sc.sweep(main_tid=me, full=False)
        assert not set(os.sched_getaffinity(box["new"])) & set(core), "a new thread is checked at once"
        assert set(os.sched_getaffinity(box["old"])) <= set(core), "a seen thread waits for the full sweep"
        sc.sweep(main_tid=me, full=True)
        assert not set(os.sched_getaffinity(box["old"])) & set(core)
    finally:
        ev.set()


def test_f1_ple_worker_started_on_the_core_takes_the_given_cpus():
    _need(4)
    from flliper.srt.models import qwen4_exp_ple_pread_worker as w

    core = ALLOWED[-2:]
    given = [c for c in ALLOWED if c not in core]
    box = {}

    def run():
        os.sched_setaffinity(0, core)  # what the worker process inherits from the pinned scheduler-main (the desktop: AFF [14, 15])
        box["parts"] = w._place_self({"cpus": given, "nice": 0})
        box["aff"] = sorted(os.sched_getaffinity(0))

    t = threading.Thread(target=run)
    t.start()
    t.join(10)
    assert box["aff"] == sorted(given), box["parts"]
    assert not any("unchanged" in x for x in box["parts"])


def test_f1_owner_repins_workers_that_inherited_the_core(clean):
    _need(4)
    from flliper.srt.models import qwen4_exp_ple_prefetch as pf

    core = tuple(ALLOWED[-2:])
    bg.set_sched_core(core, core=99, allowed=ALLOWED)
    box = {}

    def start():
        os.sched_setaffinity(0, core)
        box["p"] = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])

    t = threading.Thread(target=start)
    t.start()
    t.join(10)
    p = box["p"]
    try:
        procs = pf.PlePreadProcs.__new__(pf.PlePreadProcs)
        procs._bg_base = core  # sched_getaffinity(0) of the pinned scheduler-main that created it
        procs._bg_applied = ()  # what __init__ sets now (review F1)
        procs._procs = [p]
        procs._repin_workers()
        aff = set(os.sched_getaffinity(p.pid))
        assert aff and not aff & set(core)
    finally:
        p.kill()
        p.wait(10)
