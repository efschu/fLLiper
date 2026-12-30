"""H86: Idle is not a stall -- the scheduler watchdog must not count a sleep phase as a hang.

fnNV4f4 (25.09.2026): P slept (PDFLIP-DORMANT), 293 s. On wake, PP1/PP2 set their
cur_batch and waited seconds for the proxy tensors from PP0, before forward_ct (only in _run_batch_forward) moved on.
The next check saw the counter unchanged and the clock of the last movement from BEFORE the sleep: "Scheduler
watchdog timeout (self.watchdog_timeout=300, self.soft=False) tripped_by=forward-counter-frozen(cur_batch set)",
SIGQUIT to the parent process, 60 s coredump wait, teardown of the whole P group 7 s into the needle.

The watchdog only measures as long as is_active() holds; while is_active() is false, watchdog_last_time stood still and
the idle time landed in the first active comparison. The test builds the watchdog without a thread (constructor bypassed),
soft=True (logs instead of SIGQUIT) and runs both cases:
  - Idle 4x timeout, then active with a briefly frozen counter (< timeout), then a running counter: NO trigger.
  - Active with a permanently frozen counter: trigger (the real hang stays detected).
"""
import threading
import time
import unittest
from unittest import mock

from flliper.srt.utils import watchdog as W

TIMEOUT = 0.4   # Check every TIMEOUT/2 = 0,2 s


class _Stop(Exception):
    pass


class _Scenario:
    """Schedule from sections (duration, active, counter 'fixed'|'runs'); after the last one finished _Stop stops the watchdog.

    The first section is active with a fixed counter: this way the watchdog knows the counter value BEFORE sleep, like the
    real scheduler, whose last forward was before PDFLIP-DORMANT."""

    def __init__(self, segments):
        self.t0 = time.perf_counter()
        self.segments = segments

    def _where(self):
        t, start = time.perf_counter() - self.t0, 0.0
        for dur, active, mode in self.segments:
            if t < start + dur:
                return active, mode, t - start
            start += dur
        raise _Stop()

    def is_active(self):
        return self._where()[0]

    def get_counter(self):
        _, mode, dt = self._where()
        return 7 if mode == "fest" else 7 + 1 + int(dt / 0.05)


def _run(scenario):
    wd = W.WatchdogRaw.__new__(W.WatchdogRaw)
    wd.debug_name, wd.watchdog_timeout, wd.soft = "Scheduler", TIMEOUT, True
    wd.get_counter, wd.is_active = scenario.get_counter, scenario.is_active
    wd.dump_info, wd.describe_arm, wd.parent_process = None, None, mock.Mock()
    trips = []
    with mock.patch.object(W, "pyspy_dump_schedulers", lambda *a, **k: None), \
            mock.patch.object(W, "logger") as log:
        log.error.side_effect = lambda msg, *a, **k: trips.append(str(msg))

        def body():
            try:
                while True:
                    wd._watchdog_once()
            except _Stop:
                pass

        th = threading.Thread(target=body, daemon=True)
        th.start()
        th.join(timeout=10)
    return [m for m in trips if "watchdog timeout" in m]


class IdleIsNotAStall(unittest.TestCase):
    def test_a_long_sleep_then_a_slow_first_forward_does_not_trip(self):
        trips = _run(_Scenario([(0.3, True, "fest"), (4 * TIMEOUT, False, "fest"), (0.15, True, "fest"),
                                (1.0, True, "laeuft")]))
        self.assertEqual(trips, [], "Idle time was counted as standstill (fnNV4f4 09:41:04)")

    def test_a_real_stall_still_trips(self):
        trips = _run(_Scenario([(1.5, True, "fest")]))
        self.assertTrue(trips, "an active scheduler without progress must trigger the watchdog")


if __name__ == "__main__":
    unittest.main()
