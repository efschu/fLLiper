"""H86b: an arm that switches on late must not become slower due to the H86 reset.

H86 (b191dc8bb0) resets watchdog_last_time back as long as is_active() is false. Arm
(invariant_checker.pp_receive_is_overdue) only switches is_active on once a PP recv has been
is_blocked for longer than the timeout T. The blockage thus began T BEFORE the switch-on, but the watchdog only
counted it from the switch-on: triggering after 2T-2,5T (at T=300: 600-750 s) instead of after T-1,5T.

Fix: WatchdogRaw takes an optional ``stall_age`` callback (seconds the arm has already been hanging, as DURATION) and
in the "active, counter stands" branch sets watchdog_last_time = min(watchdog_last_time, current - age).

The tests run on a SIMULATED clock (sleep advances it), deterministically and without wait time. The two
clocks are deliberately offset against each other (perf_counter = sim + 1e6, monotonic = sim + 7): if a
timestamp instead of a duration leaks across the seam anywhere, the trigger falls way off.

  1. Over the REAL create_scheduler_watchdog: is_active only becomes true after T of blockage, stall_age > T,
     trigger within 1,5T after the blockage begins. Mutant without the min() line: red (trigger at ~2,5T).
  2. H86 idle (sleep > T, then slower first forward) stays without triggering -- even WITH stall_age.
  3. Without stall_age the flow is identical to H86: identical sampling and trigger times against a literal copy
     of the H86 loop, across multiple scenarios.
"""
import types
import unittest
from unittest import mock

from flliper.srt.utils import watchdog as W

T = 300.0
PERF_OFFSET = 1.0e6
MONO_OFFSET = 7.0


class _Stop(Exception):
    pass


class _SimClock:
    """Shared simulation time; sleep advances and calls the scenario clock."""

    def __init__(self, limit, on_tick=None):
        self.now = 0.0
        self.limit = limit
        self.on_tick = on_tick
        self.samples = []

    def perf_counter(self):
        return self.now + PERF_OFFSET

    def monotonic(self):
        return self.now + MONO_OFFSET

    def sleep(self, dt):
        self.samples.append(self.now)
        self.now += dt
        if self.now > self.limit:
            raise _Stop()
        if self.on_tick is not None:
            self.on_tick(self.now)


def _bare_watchdog(get_counter, is_active, stall_age=None, describe_arm=None):
    wd = W.WatchdogRaw.__new__(W.WatchdogRaw)
    wd.debug_name, wd.watchdog_timeout, wd.soft = "Scheduler", T, True
    wd.get_counter, wd.is_active = get_counter, is_active
    wd.dump_info, wd.describe_arm, wd.parent_process = None, describe_arm, mock.Mock()
    if stall_age is not None:
        wd.stall_age = stall_age
    return wd


def _run_once(wd, clock, extra_patches=()):
    """One _watchdog_once round on the simulation clock. Returns (trigger time|None, trigger rows)."""
    fake_time = types.SimpleNamespace(perf_counter=clock.perf_counter, sleep=clock.sleep,
                                      monotonic=clock.monotonic)
    lines = []
    patches = [mock.patch.object(W, "time", fake_time),
               mock.patch.object(W, "pyspy_dump_schedulers", lambda *a, **k: None),
               mock.patch.object(W, "logger")] + list(extra_patches)
    for p in patches:
        p.start()
    try:
        W.logger.error.side_effect = lambda msg, *a, **k: lines.append(str(msg))
        try:
            wd._watchdog_once()
        except _Stop:
            return None, lines
        return clock.now, [m for m in lines if "watchdog timeout" in m]
    finally:
        for p in reversed(patches):
            p.stop()


# --------------------------------------------------------------------------------------------------------------
# 1. Arm the real create_scheduler_watchdog
# --------------------------------------------------------------------------------------------------------------

def _build_real(scheduler):
    from flliper.srt.managers.scheduler_components import invariant_checker as ic

    captured = {}

    class _Fake:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    with mock.patch.object(ic, "WatchdogRaw", _Fake):
        ic.create_scheduler_watchdog(scheduler, watchdog_timeout=T, soft=True)
    return ic, captured


def _pp_wedge_scenario(serve_until=440.0, blocked_from=460.0):
    """Server serves until ``serve_until`` (cur_batch set, counter runs, unseen after the last probe),
    is briefly empty, and from ``blocked_from`` the rank hangs in a PP receive that never returns."""
    sched = types.SimpleNamespace(is_initializing=False, cur_batch_for_debug=object(), forward_ct=1,
                                  _pp_blocked_recv_since=None, _pp_blocked_recv_arm=None)

    def tick(now):
        if now < serve_until:
            sched.cur_batch_for_debug = object()
            sched.forward_ct = 1 + int(now / 10.0)
        else:
            sched.cur_batch_for_debug = None
            sched.forward_ct = 1 + int(serve_until / 10.0)
            if now >= blocked_from and sched._pp_blocked_recv_since is None:
                sched._pp_blocked_recv_since = blocked_from + MONO_OFFSET   # monotonic stamp as in the code
                sched._pp_blocked_recv_arm = "typed-dict/proxy"

    return sched, tick


class LateArmTripsWithinOnePointFiveT(unittest.TestCase):
    def _trip(self, *, with_stall_age=True, blocked_from=460.0):
        sched, tick = _pp_wedge_scenario(blocked_from=blocked_from)
        clock = _SimClock(limit=blocked_from + 4 * T, on_tick=tick)
        ic, kw = _build_real(sched)
        self.assertIn("stall_age", kw, "create_scheduler_watchdog must wire up stall_age")
        wd = _bare_watchdog(kw["get_counter"], kw["is_active"],
                            kw["stall_age"] if with_stall_age else None, kw["describe_arm"])
        fake_time = types.SimpleNamespace(monotonic=clock.monotonic, perf_counter=clock.perf_counter,
                                          sleep=clock.sleep)
        t_trip, lines = _run_once(wd, clock, [mock.patch.object(ic, "time", fake_time)])
        return t_trip, lines, clock

    def test_arm_is_dark_for_the_first_T(self):
        sched, _ = _pp_wedge_scenario()
        ic, kw = _build_real(sched)
        clock = _SimClock(limit=1e9)
        with mock.patch.object(ic, "time", types.SimpleNamespace(monotonic=clock.monotonic)):
            sched.cur_batch_for_debug = None
            sched._pp_blocked_recv_since = 100.0 + MONO_OFFSET
            clock.now = 100.0 + T - 1.0
            self.assertFalse(kw["is_active"](), "#821 may only switch on after T blockade")
            clock.now = 100.0 + T + 1.0
            self.assertTrue(kw["is_active"]())
            self.assertAlmostEqual(kw["stall_age"](), T + 1.0, places=6)
            sched._pp_blocked_recv_since = None
            self.assertEqual(kw["stall_age"](), 0.0)

    def test_overdue_pp_receive_trips_within_1_5_T(self):
        for blocked_from in (460.0, 455.0, 520.0, 599.0):
            with self.subTest(blocked_from=blocked_from):
                t_trip, lines, _ = self._trip(blocked_from=blocked_from)
                self.assertIsNotNone(t_trip, "the hanging PP receive was never detected")
                self.assertGreater(t_trip - blocked_from, T, "vor T ausgeloest")
                self.assertLessEqual(t_trip - blocked_from, 1.5 * T,
                                     f"only recognized after {(t_trip - blocked_from) / T:.2f}T (H86 slowdown)")
                self.assertTrue(lines and "blocked-recv[typed-dict/proxy]" in lines[-1], lines)

    def test_without_stall_age_it_is_the_slow_h86_behaviour(self):
        # Evidence that test 1 really measures the slowdown: without stall_age (= H86) > 1,5T.
        t_trip, _, _ = self._trip(with_stall_age=False)
        self.assertIsNotNone(t_trip)
        self.assertGreater(t_trip - 460.0, 1.5 * T)

    def test_a_raising_stall_age_never_kills_the_watchdog(self):
        clock = _SimClock(limit=10 * T)

        def boom():
            raise RuntimeError("kaputt")

        wd = _bare_watchdog(lambda: 7, lambda: True, boom)
        t_trip, lines = _run_once(wd, clock)
        self.assertIsNotNone(t_trip, "a throwing stall_age has killed the watchdog")
        self.assertLessEqual(t_trip, 1.5 * T + 1e-6)


# --------------------------------------------------------------------------------------------------------------
# 2. H86 idle stays green, even with stall_age wired in
# --------------------------------------------------------------------------------------------------------------

class H86IdleStaysQuietWithStallAge(unittest.TestCase):
    def test_long_sleep_then_slow_first_forward_with_short_recv(self):
        # fnNV4f4 in seconds: active with fixed counter, 293 s dormant... here 4T, then cur_batch set and 4 s
        # Waiting for the proxy tensors (blocked recv with short age), then running counter.
        sleep_from, wake = 50.0, 50.0 + 4 * T

        def is_active(now_fn):
            t = now_fn()
            return t < sleep_from or t >= wake

        clock = _SimClock(limit=wake + 3 * T)

        def counter():
            t = clock.now
            return 7 if t < wake + 4.0 else 8 + int((t - wake) / 0.5)

        def stall_age():
            t = clock.now
            return (t - wake) if wake <= t < wake + 4.0 else 0.0

        wd = _bare_watchdog(counter, lambda: is_active(lambda: clock.now), stall_age)
        t_trip, lines = _run_once(wd, clock)
        self.assertIsNone(t_trip, f"Idle counted as stall: {lines}")


# --------------------------------------------------------------------------------------------------------------
# 3. Without stall_age: same as H86
# --------------------------------------------------------------------------------------------------------------

def _h86_reference(self_, clock):
    """Literal H86 loop (b191dc8bb0), only the clock injected."""
    watchdog_last_counter = 0
    watchdog_last_time = clock.perf_counter()
    while True:
        current = clock.perf_counter()
        if self_.is_active():
            current_counter = self_.get_counter()
            if watchdog_last_counter == current_counter:
                if current > watchdog_last_time + self_.watchdog_timeout:
                    break
            else:
                watchdog_last_counter = current_counter
                watchdog_last_time = current
        else:
            watchdog_last_time = current
        clock.sleep(self_.watchdog_timeout / 2)


def _scenarios():
    out = []
    # a) echter Stillstand ab Start
    out.append(("frozen", lambda c: 7, lambda c: True))
    # b) idle 4T, then fixed piece < T, then running
    out.append(("idle-then-run", lambda c: 7 if c.now < 4.5 * T else 8 + int(c.now),
                lambda c: not (0.1 * T <= c.now < 4.1 * T)))
    # c) idle 4T, then standstill
    out.append(("idle-then-stall", lambda c: 7, lambda c: not (0.1 * T <= c.now < 4.1 * T)))
    # d) alternately active/inactive with fixed counter
    out.append(("flapping", lambda c: 7, lambda c: int(c.now / (0.7 * T)) % 2 == 0))
    # e) running counter that freezes after 3T
    out.append(("run-then-freeze", lambda c: 1 + int(min(c.now, 3 * T) / 7.0), lambda c: True))
    return out


class WithoutStallAgeItIsH86(unittest.TestCase):
    def test_same_samples_and_same_trip_as_h86(self):
        for name, counter, active in _scenarios():
            with self.subTest(scenario=name):
                results = []
                for impl in ("new", "h86"):
                    clock = _SimClock(limit=12 * T)
                    wd = _bare_watchdog(lambda: counter(clock), lambda: active(clock))
                    if impl == "new":
                        self.assertIsNone(wd.stall_age)
                        t_trip, _ = _run_once(wd, clock)
                    else:
                        try:
                            _h86_reference(wd, clock)
                            t_trip = clock.now
                        except _Stop:
                            t_trip = None
                    results.append((t_trip, list(clock.samples)))
                self.assertEqual(results[0], results[1])


if __name__ == "__main__":
    unittest.main()
