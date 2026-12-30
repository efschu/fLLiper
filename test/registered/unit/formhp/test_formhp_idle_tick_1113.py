# SPDX-License-Identifier: Apache-2.0
"""formhp-idle-kpi I3B5b: the TICK line -- one line per period with the card's power and the host state, whatever the host does (no episode needed).

Why: the episode instrument needs the host IDLE for settle + window (7 s). Measured on the three latest loaded boots (see the commit): under the real agent load the host is empty for
2-5 s at most between requests, so the episode may never come. The tick reads the card every 5 s regardless and says in the SAME line whether the host was IDLE / BUSY / NOWAKE and for how long.
Each docstring names the MUTANT that turns the test red.
"""
from __future__ import annotations

import importlib.util
import os
import sys
import threading
import time
import types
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


W = _load("formhp_peerwake_tick1113", "formhp_peerwake.py")
K = _load("formhp_idle_kpi_tick1113", "formhp_idle_kpi.py")
from flliper.srt.layers.moe import formhp_power_probe as PP  # noqa: E402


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
    notes: list = []

    def __init__(self, watts=45.0, util=0, pstate=8, sm=210):
        self.sample = {"pstate": pstate, "sm_mhz": sm, "mem_mhz": 405, "watts": watts, "util": util}
        self.reads = 0

    def read(self):
        self.reads += 1
        return dict(self.sample)


def _pair(rank=1):
    key = uuid.uuid4().hex[:16]
    pw = W.PeerWake(key, rank)
    assert pw.start()
    W.register_capability(W.CAPS_ALL)
    return pw, W.PeerRinger(key, [rank])


# ---------------------------------------------------------------------------------------------------------------------------------- the pieces
def test_1_tick_period_default_off_and_bad_values():
    """default 5 s; 0 / off = no tick; a bad value or < 0.5 keeps the default. MUTANT: default 0 (tick silently off) / a bad value accepted -> red."""
    assert K.tick_period({}) == 5.0 and K.tick_period({K.ENV_TICK: "2"}) == 2.0
    assert K.tick_period({K.ENV_TICK: "0"}) == 0.0 and K.tick_period({K.ENV_TICK: "off"}) == 0.0
    assert K.tick_period({K.ENV_TICK: "abc"}) == 5.0 and K.tick_period({K.ENV_TICK: "0.1"}) == 5.0 and K.tick_period({K.ENV_TICK: "-3"}) == 5.0


def test_2_the_line_carries_power_state_age_cpu_and_the_ceiling_in_one_line():
    """ONE line with every field; a missing field is n/a, never 0; vs_ceiling only when judged (OVER above the ceiling, ok below, n/a without watts). MUTANT: two lines / 0 for a
    missing watt / a verdict when not judged -> red."""
    smp = {"pstate": 8, "sm_mhz": 210, "util": 0, "watts": 71.0}
    ln = K.build_tick_line(rank=3, card="v100", bus_id="0000:11:00.0", state="IDLE", age_s=12.34, sample=smp, cpu_share=0.012, ceiling_w=50.0, judge=True)
    assert "\n" not in ln and ln.startswith("FORMHP-IDLEKPI-TICK rank=3 card=v100 bus=0000:11:00.0 host=IDLE age_s=12.3 power_w=71 pstate=8 sm_mhz=210 util=0 cpu_share=0.012 ceiling_w=50 vs_ceiling=OVER")
    assert "vs_ceiling=ok" in K.build_tick_line(rank=1, card="3080", bus_id=None, state="IDLE", age_s=9.0, sample={"watts": 20.0}, cpu_share=None, ceiling_w=60.0, judge=True)
    busy = K.build_tick_line(rank=1, card="3080", bus_id=None, state="BUSY", age_s=1.0, sample={"watts": 200.0}, cpu_share=None, ceiling_w=60.0, judge=False)
    assert "vs_ceiling=-" in busy and "cpu_share=n/a" in busy
    nw = K.build_tick_line(rank=1, card="3080", bus_id=None, state="IDLE", age_s=9.0, sample={}, cpu_share=None, ceiling_w=60.0, judge=True)
    assert "power_w=n/a" in nw and "vs_ceiling=n/a" in nw


def test_3_host_state_idle_busy_nowake_over_a_real_wake_with_its_age():
    """IDLE / BUSY from the real PeerWake with the age of the state; no wake / an incomplete one / a stop source = NOWAKE with no age. MUTANT: BUSY reported while idle (or the reverse), a
    state age that does not restart at the change -> red."""
    assert K.host_state(None) == ("NOWAKE", None)
    pw, rg = _pair()
    assert K.host_state(pw)[0] == "NOWAKE"                       # nobody rang yet: the wake is not complete
    rg.ring(W.CODE_BUSY)
    assert _until(lambda: pw.armed)
    st, age = K.host_state(pw)
    assert st == "BUSY" and age is not None
    time.sleep(0.3)
    rg.ring(W.CODE_IDLE)
    assert _until(pw.idle_signalled)
    st, age = K.host_state(pw)
    assert st == "IDLE" and age < 0.25, "the age restarts at the change"
    time.sleep(0.3)
    assert K.host_state(pw)[1] >= 0.3
    pw.poke(stop=True)
    assert K.host_state(pw)[0] == "NOWAKE"
    pw.close()


# ---------------------------------------------------------------------------------------------------------------------------------- the thread
def test_4_the_thread_prints_a_line_per_period_in_every_host_state_and_judges_only_a_settled_idle():
    """Fast period over a real wake: lines come while BUSY (not judged), after the host went IDLE (judged once the age reaches the settle time: a 66 W card is OVER), and BUSY again. The load
    is never asked to stop (the ringer only changes state). MUTANT: lines only while IDLE / a verdict while BUSY or before the settle -> red."""
    pw, rg = _pair()
    lines = []
    rd = Reader(watts=66.0, util=100, pstate=0, sm=1380)
    t = K.IdleTick(pw, 1, "3080", "0000:18:00.0", lambda: rd, period_s=0.1, settle_s=0.3, log=lines.append)
    rg.ring(W.CODE_BUSY)
    assert _until(lambda: pw.armed)
    t.start()
    assert _until(lambda: len(lines) >= 2)
    assert all("host=BUSY" in x and "vs_ceiling=-" in x for x in lines)
    rg.ring(W.CODE_IDLE)
    assert _until(lambda: any("host=IDLE" in x and "vs_ceiling=OVER" in x for x in lines), 5)
    first_idle = next(x for x in lines if "host=IDLE" in x)
    assert "vs_ceiling=-" in first_idle, "an IDLE younger than the settle time is not judged"
    rg.ring(W.CODE_BUSY)
    n = len(lines)
    assert _until(lambda: len(lines) > n + 1 and "host=BUSY" in lines[-1])
    t.stop()
    pw.close()


def test_5_no_wake_still_ticks_with_nowake_and_stop_ends_the_thread_at_once():
    """No PeerWake (switch off / listener failed): lines with host=NOWAKE and the watts. ``stop`` ends the thread without waiting for the period. MUTANT: no tick without a wake / a sleep() in
    place of the stop event (thread alive after stop) -> red."""
    lines = []
    t = K.IdleTick(None, 3, "v100", "0000:11:00.0", lambda: Reader(40.0), period_s=30.0, settle_s=1.0, log=lines.append)
    t.start()
    assert _until(lambda: len(lines) == 1)
    assert "host=NOWAKE" in lines[0] and "power_w=40" in lines[0] and "vs_ceiling=-" in lines[0]
    th = {x.name: x for x in threading.enumerate()}["formhp-idlekpi-tick"]
    t.stop()
    th.join(3.0)
    assert not th.is_alive()


def test_6_the_blocked_thread_costs_no_cpu_between_ticks_and_a_failing_reader_ends_with_one_warning(caplog):
    """Between two ticks the thread is blocked in Event.wait (CPU ~0 over 0.5 s); a reader that raises ends the thread with ONE named warning and nothing else breaks. MUTANT: a busy loop
    instead of the wait / the exception escaping the thread -> red."""
    t = K.IdleTick(None, 3, "v100", None, lambda: Reader(), period_s=30.0, log=lambda s: None)
    t.start()
    assert _until(lambda: t.ticks == 1)
    th = {x.name: x for x in threading.enumerate()}["formhp-idlekpi-tick"]
    me = str(th.native_id)
    a = K.thread_cpu_ticks()
    time.sleep(0.5)
    b = K.thread_cpu_ticks()
    assert b[me][1] - a[me][1] <= 1
    assert t.ticks == 1, "30 s period: exactly the first tick in 0.5 s (a loop that does not wait ticks hundreds of times)"
    t.stop()

    class Bad:
        def read(self):
            raise RuntimeError("nvml gone")

    caplog.set_level("WARNING")
    t2 = K.IdleTick(None, 4, "v100", None, lambda: Bad(), period_s=0.1, log=lambda s: None)
    t2.start()
    assert _until(lambda: any("the tick ends" in r.message and "nvml gone" in r.message for r in caplog.records))
    assert t2.ticks == 0


def test_7_start_for_peer_starts_the_tick_with_and_without_a_wake_and_the_switches_work(monkeypatch):
    """With a wake: the tick AND the episode instrument; without: only the tick; FLLIPER_FORMHP_IDLE_KPI=0 nothing; TICK_S=0 no tick. The arming line names the tick. MUTANT: the tick behind
    the wake check / the tick switch ignored -> red."""
    import torch

    props = types.SimpleNamespace(name="NVIDIA GeForce RTX 3080", pci_domain_id=0, pci_bus_id=0x18, pci_device_id=0)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda d: props)
    monkeypatch.setattr(PP, "make_reader", lambda **kw: Reader())
    dev = torch.device("cpu")
    lines = []
    pw, _rg = _pair()
    assert K.start_for_peer(pw, 1, dev, env={}, log=lines.append) is not None and K._TICK is not None
    assert any(x.startswith("FORMHP-IDLEKPI-TICK rank 1: tick armed card=3080") and "every 5.0s" in x for x in lines), lines
    assert _until(lambda: any(x.startswith("FORMHP-IDLEKPI-TICK rank=1 card=3080") for x in lines))
    K.reset_for_tests()
    lines.clear()
    assert K.start_for_peer(None, 1, dev, env={}, log=lines.append) is None and K._TICK is not None and K._KPI is None
    K.reset_for_tests()
    assert K.start_for_peer(pw, 1, dev, env={K.ENV_TICK: "0"}, log=lines.append) is not None and K._TICK is None
    K.reset_for_tests()
    assert K.start_for_peer(pw, 1, dev, env={K.ENV_SWITCH: "0"}, log=lines.append) is None and K._TICK is None and K._KPI is None
    pw.close()


def test_8_the_peers_are_wired_and_nothing_writes_to_the_card():
    """3080: serve_forever starts it with the process' peer_wake() (None allowed); V100: ``_wake_start`` starts the figure on EVERY path (``finally``). The module still has no setter /
    subprocess. MUTANT: the V100 start only on the success path / a setter added -> red."""
    wf = open(os.path.join(SRT, "formhp_worker_forward.py")).read()
    assert "_idle_kpi.start_for_peer(_peerwake.peer_wake()" in wf
    v1 = open(os.path.join(SRT, "layers", "moe", "formhp_v100_peer.py")).read()
    body = v1[v1.index("    def _wake_start(self)"):v1.index("    def _start_idle_figure(self)")]
    assert "try:" in body and "finally:" in body and "self._start_idle_figure()" in body.split("finally:")[1]
    src = open(os.path.join(SRT, "formhp_idle_kpi.py")).read().lower()
    for bad in ("setgpulockedclocks", "nvmldeviceset", "-lgc", "subprocess", "resetgpulockedclocks"):
        assert bad not in src, bad


# ---------------------------------------------------------------------------------------------------------------------------------- I4B5: the settle time
def test_9_the_default_settle_covers_the_measured_driver_hysteresis_and_the_tick_judges_with_it():
    """Measured 14.11. (boot 6f1a3e2b93, RTX 3080 18:00.0, VictoriaMetrics 1 s): last kernel -> P2 / 1710 MHz / 117 W with utilisation 0, P8 / 210 MHz / 24 W
     = 16 s. The first I3B5 episode (settle 3 s) read that decay as idle load (OVER). The default settle must be above 16 s; the episode and the tick judge use the same number. MUTANT: the
    default back at 3 s (or anything <= 16 s) -> red; a tick that judges a host IDLE for 10 s -> red."""
    HYSTERESIS_S = 36 - 20
    assert K.DEFAULT_SETTLE_S > HYSTERESIS_S and K.window_params({})[0] == K.DEFAULT_SETTLE_S
    pw, rg = _pair()
    t = K.IdleTick(pw, 1, "3080", None, lambda: Reader(watts=117.0, util=0, pstate=2, sm=1710), period_s=0.1, settle_s=K.DEFAULT_SETTLE_S, log=lambda s: None)
    rg.ring(W.CODE_BUSY)
    assert _until(lambda: pw.armed)
    rg.ring(W.CODE_IDLE)
    assert _until(pw.idle_signalled)
    pw.state_since = time.monotonic() - 10.0          # IDLE for 10 s: inside the hysteresis, the decay is not judged
    assert "vs_ceiling=-" in t.tick_once() and "host=IDLE" in t.lines[-1]
    pw.state_since = time.monotonic() - 25.0          # IDLE for 25 s: settled -> 117 W at P2 is a real OVER
    assert "vs_ceiling=OVER" in t.tick_once()
    pw.close()


def test_10_the_long_settle_is_checked_at_a_slow_rate_and_still_aborts_at_busy():
    """A 20 s settle is polled once a second at most (not at the 4 Hz sampling rate), and a BUSY in it ends the episode without a line. MUTANT: the settle sleeps in dt steps (> 4 sleeps
    per second of settle) / no abort check -> red."""
    class FakeWake:
        def __init__(self):
            self.idle = True

        def idle_signalled(self):
            return self.idle

    clk = {"t": 0.0}
    sleeps = []

    def sleeper(x):
        sleeps.append(x)
        clk["t"] += x
        if clk["t"] >= 5.0:
            wake.idle = False

    wake = FakeWake()
    k = K.IdleKpi(wake, 1, "3080", None, lambda: Reader(20.0, 0), settle_s=20.0, window_s=4.0, hz=4.0, wall_clock=lambda: clk["t"], sleeper=sleeper, log=lambda s: None)
    assert k.measure_once() is None and k.aborted == 1
    assert len(sleeps) <= 6 and all(x <= 1.0 + 1e-9 for x in sleeps), sleeps
