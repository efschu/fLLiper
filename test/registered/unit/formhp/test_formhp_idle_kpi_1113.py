# SPDX-License-Identifier: Apache-2.0
"""formhp-idle-kpi-1113 (I2B5): the idle-load target figure of a detached peer -- idle power of its card + the spin share, one line per idle episode.

What these tests pin: the instrument starts only on the host's IDLE (a real PeerWake over real abstract-unix sockets), blocks without a timeout in between,
abandons a window at the first BUSY, prints the verdict against the card's ceiling (a 124 W spinning card is OVER, a quiet one OK), reports the host spin share from the
process' CPU time and names the busiest thread, never writes anything to the card (the reader only has read()), and ends quietly when the wake is closed.
Every docstring names the MUTANT that turns the test red.
"""
from __future__ import annotations

import importlib.util
import os
import sys
import threading
import time
import uuid

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SRT = os.path.join(HERE, "..", "..", "..", "..", "python", "flliper", "srt")


def _load(name, fn):
    spec = importlib.util.spec_from_file_location(name, os.path.join(SRT, fn))
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    return m


W = _load("formhp_peerwake_kpi1113", "formhp_peerwake.py")
K = _load("formhp_idle_kpi_t1113", "formhp_idle_kpi.py")
from flliper.srt.layers.moe import formhp_power_probe as PP  # noqa: E402  (the module IdleKpi.measure_once imports)


@pytest.fixture(autouse=True)
def _clean():
    W.reset_for_tests()
    K.reset_for_tests()
    yield
    K.reset_for_tests()
    W.reset_for_tests()


def _until(cond, secs=5.0):
    t0 = time.monotonic()
    while time.monotonic() - t0 < secs:
        if cond():
            return True
        time.sleep(0.005)
    return False


class Reader:
    """A scripted NVML reader: read() only (the instrument has no other call on the card)."""

    def __init__(self, watts, util, pstate=8, sm=210):
        self.sample = {"pstate": pstate, "sm_mhz": sm, "mem_mhz": 405, "watts": watts, "util": util}
        self.notes = []
        self.reads = 0

    def read(self):
        self.reads += 1
        return dict(self.sample)


class FakeWake:
    """idle_signalled / mark / wait_change like PeerWake, with a script for the state."""

    def __init__(self, idle=True):
        self.idle = idle
        self._closed = False
        self._cond = threading.Condition()
        self._gen = 0

    def idle_signalled(self):
        return self.idle

    def mark(self):
        with self._cond:
            return self._gen

    def wait_change(self, mark):
        with self._cond:
            while self._gen == mark and not self._closed:
                self._cond.wait()

    def set_idle(self, v):
        with self._cond:
            self.idle = v
            self._gen += 1
            self._cond.notify_all()


def _kpi(wake, reader, card="3080", **kw):
    lines = []
    d = dict(settle_s=0.0, window_s=1.0, hz=10.0, sleeper=lambda s: None, log=lines.append)
    d.update(kw)
    return K.IdleKpi(wake, 1, card, "0000:01:00.0", lambda: reader, **d), lines


class Clock:
    """Wall clock that advances only when the sleeper is called; cpu clock that advances at ``cpu_rate`` x wall."""

    def __init__(self, cpu_rate):
        self.t = 100.0
        self.rate = cpu_rate

    def wall(self):
        return self.t

    def cpu(self):
        return self.t * self.rate

    def sleep(self, s):
        self.t += s


# ---------------------------------------------------------------------------------------------------------------------------------- switch / parameters
def test_1_the_instrument_is_on_by_default_and_the_switch_turns_it_off():
    """FLLIPER_FORMHP_IDLE_KPI: unset = ON (a new feature is on), 0/off/false/no = off. MUTANT: default off -> red; the switch not read -> red."""
    assert K.enabled({}) is True
    for v in ("0", "off", "False", "no"):
        assert K.enabled({K.ENV_SWITCH: v}) is False
    assert K.enabled({K.ENV_SWITCH: "1"}) is True
    assert K.start_for_peer(object(), 1, None, env={K.ENV_SWITCH: "0"}) is None


def test_2_window_numbers_default_and_a_bad_value_keeps_the_default():
    """Defaults DEFAULT_SETTLE_S (20.0 since I4B5) / 4.0 / 4.0; garbage and out-of-range values keep the default. MUTANT: a garbage value raises or becomes 0 -> red."""
    assert K.window_params({}) == (K.DEFAULT_SETTLE_S, 4.0, 4.0)
    assert K.window_params({K.ENV_SETTLE: "1.5", K.ENV_WINDOW: "2", K.ENV_HZ: "10"}) == (1.5, 2.0, 10.0)
    assert K.window_params({K.ENV_SETTLE: "x", K.ENV_WINDOW: "0", K.ENV_HZ: "-3"}) == (K.DEFAULT_SETTLE_S, 4.0, 4.0)


def test_3_card_identity_from_the_device_properties():
    """The kind key and the bus id come from the device properties; missing fields give None, never a guess. MUTANT: bus id formatted without the domain -> red."""
    assert K.card_label("NVIDIA GeForce RTX 3080") == "3080"
    assert K.card_label("Tesla V100-PCIE-32GB") == "v100"
    assert K.card_label("Something Else") == "Something Else"

    class P:
        pci_domain_id, pci_bus_id, pci_device_id = 0, 0x14, 0

    assert K.pci_bus_id(P()) == "0000:14:00.0"
    assert K.pci_bus_id(object()) is None


# ---------------------------------------------------------------------------------------------------------------------------------- the window
def test_4_a_spinning_card_is_over_and_a_quiet_one_is_ok():
    """124 W / P2 / 1710 MHz / util 100 (the 11.11. shape) -> verdict OVER, spin_share_gpu=1.000; 20 W / P8 / 210 MHz / util 0 -> OK, 0.000. MUTANT: the verdict is always OK,
    or the util mean is not divided by 100 -> red."""
    ck = Clock(0.0)
    k, lines = _kpi(FakeWake(), Reader(124.0, 100, pstate=2, sm=1710), wall_clock=ck.wall, cpu_clock=ck.cpu, sleeper=ck.sleep)
    line = k.measure_once()
    assert "verdict=OVER" in line and "spin_share_gpu=1.000" in line and "idle_power_w median=124" in line and k.over == 1
    assert lines and lines[0] == line
    ck = Clock(0.0)
    k, lines = _kpi(FakeWake(), Reader(20.0, 0), wall_clock=ck.wall, cpu_clock=ck.cpu, sleeper=ck.sleep)
    line = k.measure_once()
    assert "verdict=OK" in line and "spin_share_gpu=0.000" in line and k.over == 0


def test_5_the_host_spin_share_is_the_process_cpu_over_the_window_wall():
    """A process that burns one core (cpu clock advances 1:1 with wall) reads spin_share_cpu=1.000, a blocked one 0.000. MUTANT: the share is computed over the settle too, or
    divided by the wrong wall -> red."""
    ck = Clock(1.0)
    k, _ = _kpi(FakeWake(), Reader(30.0, 0), settle_s=2.0, wall_clock=ck.wall, cpu_clock=ck.cpu, sleeper=ck.sleep)
    assert "spin_share_cpu=1.000" in k.measure_once()
    ck = Clock(0.0)
    k, _ = _kpi(FakeWake(), Reader(30.0, 0), settle_s=2.0, wall_clock=ck.wall, cpu_clock=ck.cpu, sleeper=ck.sleep)
    assert "spin_share_cpu=0.000" in k.measure_once()


def test_6_the_settle_comes_before_the_first_read():
    """No NVML read before settle_s has passed on the wall clock (the card needs it to leave the burst's clocks). MUTANT: the loop samples while settling -> reads > window count."""
    ck = Clock(0.0)
    rd = Reader(30.0, 0)
    k, _ = _kpi(FakeWake(), rd, settle_s=3.0, window_s=1.0, hz=10.0, wall_clock=ck.wall, cpu_clock=ck.cpu, sleeper=ck.sleep)
    t0 = ck.t
    k.measure_once()
    assert rd.reads == 10 and ck.t - t0 >= 3.0 + 1.0 - 1e-6


def test_7_a_busy_in_the_window_abandons_it_without_a_line():
    """The host leaves idle after 3 reads: no line, no episode, aborted=1. MUTANT: the window runs to its end regardless of BUSY -> a line is printed -> red."""
    ck = Clock(0.0)
    wk = FakeWake()
    rd = Reader(30.0, 0)
    state = {"n": 0}
    orig = rd.read

    def read():
        state["n"] += 1
        if state["n"] == 3:
            wk.idle = False
        return orig()

    rd.read = read
    k, lines = _kpi(wk, rd, wall_clock=ck.wall, cpu_clock=ck.cpu, sleeper=ck.sleep)
    assert k.measure_once() is None and k.aborted == 1 and k.episode == 0 and lines == []


def test_8_log_cadence_first_all_then_every_16th_and_every_verdict_change():
    """Episodes 1..32 are all logged, then every 16th, and any change of verdict. MUTANT: should_log always True/False -> red."""
    assert all(K.should_log(e, True, True) for e in range(1, 33))
    assert not K.should_log(33, True, True) and not K.should_log(47, True, True) and K.should_log(48, True, True)
    assert K.should_log(40, False, True) and not K.should_log(40, False, False)


def test_9_unanswered_card_fields_are_na_never_zero():
    """A reader without power (watts None) prints watts n/a and the verdict FAIL text, util None prints spin_share_gpu=n/a. MUTANT: None becomes 0 -> 'median=0' appears -> red."""
    ck = Clock(0.0)
    rd = Reader(None, None, pstate=None, sm=None)
    k, _ = _kpi(FakeWake(), rd, wall_clock=ck.wall, cpu_clock=ck.cpu, sleeper=ck.sleep)
    line = k.measure_once()
    assert "median=n/a" in line and "spin_share_gpu=n/a" in line and "verdict=OVER" in line and "no watts sample" in line


def test_10_an_unknown_card_names_the_ceiling_it_used():
    """A card kind the probe has no ceiling for takes the v100 one and says so in notes. MUTANT: the note is dropped -> red."""
    ck = Clock(0.0)
    k, _ = _kpi(FakeWake(), Reader(30.0, 0), card="RTX 9999", wall_clock=ck.wall, cpu_clock=ck.cpu, sleeper=ck.sleep)
    assert "ceiling of 'v100' used for card 'RTX 9999'" in k.measure_once()


# ---------------------------------------------------------------------------------------------------------------------------------- threads (real /proc)
def test_11_the_busiest_thread_is_named_from_proc():
    """A thread that burns CPU is the busiest by /proc/self/task (matched by tid). MUTANT: tids are not matched between the two readings, or utime/stime fields are read
    at the wrong index -> another thread / share 0 -> red."""
    stop = threading.Event()

    def burn():
        while not stop.is_set():
            pass

    t = threading.Thread(target=burn, name="burner-1113", daemon=True)
    t.start()
    a = K.thread_cpu_ticks()
    t0 = time.monotonic()
    time.sleep(0.6)
    b = K.thread_cpu_ticks()
    wall = time.monotonic() - t0
    stop.set()
    t.join(2)
    best = K.busiest_thread(a, b, wall)
    assert best is not None and best[0] == str(t.native_id) and best[2] > 0.3, best


def test_12_busiest_thread_math_on_a_fake_proc_tree(tmp_path):
    """utime + stime (fields 14/15) of a stat line whose comm contains spaces and a ')' are read right; the share is ticks / CLK_TCK / wall. MUTANT: comm split at the first ')'
    or whitespace -> wrong fields -> red."""
    d = tmp_path / "task"
    (d / "7").mkdir(parents=True)
    # pid (comm) state ppid pgrp session tty tpgid flags minflt cminflt majflt cmajflt utime stime ...
    (d / "7" / "stat").write_text("7 (my ) thr) S 1 1 1 0 -1 0 0 0 0 0 40 10 0 0 20 0 1 0 0 0 0\n")
    a = K.thread_cpu_ticks(str(d))
    assert a == {"7": ("my ) thr", 50)}
    (d / "7" / "stat").write_text("7 (my ) thr) S 1 1 1 0 -1 0 0 0 0 0 140 10 0 0 20 0 1 0 0 0 0\n")
    b = K.thread_cpu_ticks(str(d))
    tid, name, share = K.busiest_thread(a, b, 2.0, hz=100)
    assert (tid, name) == ("7", "my ) thr") and abs(share - 0.5) < 1e-9


# ---------------------------------------------------------------------------------------------------------------------------------- the thread, over a REAL PeerWake
def _pair(rank=1):
    key = uuid.uuid4().hex[:16]
    pw = W.PeerWake(key, rank)
    assert pw.start()
    W.register_capability(W.CAPS_ALL)
    rg = W.PeerRinger(key, [rank])
    return pw, rg


def test_13_the_thread_measures_on_idle_blocks_between_and_measures_the_next_episode():
    """Over real sockets: no line while BUSY; IDLE -> exactly one line; still IDLE -> no second line (the wait has no timeout, nothing re-measures); BUSY, IDLE -> a second line
    (episode 2). MUTANT: the loop re-measures while idle (more than one line per episode) or never waits for the change (no 2nd episode) -> red."""
    pw, rg = _pair()
    lines = []
    k = K.IdleKpi(pw, 1, "3080", "0000:01:00.0", lambda: Reader(20.0, 0), settle_s=0.0, window_s=0.2, hz=20.0, log=lines.append)
    rg.ring(W.CODE_BUSY)
    assert _until(lambda: pw.armed)
    k.start()
    time.sleep(0.3)
    assert lines == []                                   # BUSY: nothing measured
    rg.ring(W.CODE_IDLE)
    assert _until(lambda: len(lines) == 1)
    time.sleep(0.6)
    assert len(lines) == 1                               # still IDLE: no second line
    rg.ring(W.CODE_BUSY)
    time.sleep(0.2)
    rg.ring(W.CODE_IDLE)
    assert _until(lambda: len(lines) == 2) and "episode=2" in lines[1]
    pw.close()
    k.stop()


def test_14_a_busy_during_the_window_leaves_no_line_and_the_next_idle_measures():
    """IDLE then BUSY 0.1 s into a 0.6 s window: no line; the next IDLE gives episode 1. MUTANT: the abort is not checked per read -> a line for the abandoned window -> red."""
    pw, rg = _pair()
    lines = []
    k = K.IdleKpi(pw, 1, "3080", "0000:01:00.0", lambda: Reader(20.0, 0), settle_s=0.0, window_s=0.6, hz=20.0, log=lines.append)
    rg.ring(W.CODE_BUSY)
    assert _until(lambda: pw.armed)
    k.start()
    rg.ring(W.CODE_IDLE)
    time.sleep(0.1)
    rg.ring(W.CODE_BUSY)
    time.sleep(0.8)
    assert lines == [] and k.aborted == 1
    rg.ring(W.CODE_IDLE)
    assert _until(lambda: len(lines) == 1) and "episode=1" in lines[0]
    pw.close()
    k.stop()


def test_15_the_blocked_instrument_costs_no_cpu_and_ends_when_the_wake_is_closed():
    """Blocked between episodes the thread's CPU is ~0 (process CPU over 0.5 s < 0.1 core of it) and close() ends it (no spin on the closed wait). MUTANT: the loop spins on
    wait_change after the close, or polls with a sleep -> the thread stays alive / the CPU is not ~0 -> red."""
    pw, rg = _pair()
    k = K.IdleKpi(pw, 1, "3080", "0000:01:00.0", lambda: Reader(20.0, 0), settle_s=0.0, window_s=0.1, hz=20.0, log=lambda s: None)
    rg.ring(W.CODE_BUSY)
    assert _until(lambda: pw.armed)
    k.start()
    time.sleep(0.2)
    th = {t.name: t for t in threading.enumerate()}["formhp-idlekpi"]
    me = str(th.native_id)
    before = K.thread_cpu_ticks()
    t0 = time.monotonic()
    time.sleep(0.5)
    after = K.thread_cpu_ticks()
    assert after[me][1] - before[me][1] <= 1, (before[me], after[me])   # at most one 10 ms tick in half a second
    assert th.is_alive()
    pw.close()
    th.join(3)
    assert not th.is_alive(), "the instrument must end when the wake is closed"
    assert time.monotonic() - t0 < 10


def test_16_the_instrument_has_no_call_that_writes_to_the_card():
    """READ ONLY (no clock is touched): the module source carries no NVML setter / clock-lock call. MUTANT: a SetGpuLockedClocks / nvidia-smi -lgc call is added -> red."""
    src = open(os.path.join(SRT, "formhp_idle_kpi.py")).read().lower()
    for bad in ("setgpulockedclocks", "setmemorylockedclocks", "nvmldeviceset", "-lgc", "-lmc", "subprocess", "resetgpulockedclocks"):
        assert bad not in src, bad


def test_17_the_peer_is_wired_to_start_it_after_the_wake():
    """formhp_worker_forward.serve_forever starts the instrument right after ensure_peer, with the process' PeerWake. MUTANT: the call is removed -> red."""
    src = open(os.path.join(SRT, "formhp_worker_forward.py")).read()
    i_wake = src.index("_peerwake.ensure_peer(int(self.exchange.rank))")
    i_kpi = src.index("_idle_kpi.start_for_peer(_peerwake.peer_wake()")
    assert 0 < i_kpi - i_wake < 1500


def test_18_default_probe_ceilings_are_the_named_ones():
    """The verdict uses the probe's ceilings (3080: 60 W / 450 MHz, v100: 50 W since I3B5 -- the 06.11. spinning V100 read ~66 W, the quiet one ~40 W, 75 W passed the spinning card).
    MUTANT: a ceiling copy with other numbers in the instrument -> red."""
    assert PP.limits_for("3080")[:2] == (60.0, 450) and PP.limits_for("v100")[0] == 50.0
