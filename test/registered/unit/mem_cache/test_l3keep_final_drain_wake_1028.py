"""L3KEEP-1028: the SIGTERM final drain wakes an IDLE write-behind thread instead of calling it busy.

Metal (formb138, D TP0, boot ..._c73a453d20_1028_092033.D.log): ``S104 L3-FINAL-DRAIN ...
stopped=thread_busy passes=0 cycles=0 written=0 ... ms=500``. The write-behind thread sleeps in
``l3_secured.wait_or_stop`` on the shared WAKE event (tick 2 s) and reads ``stop`` only when that wait returns; the
drain set ``stop`` alone and joined for 0.5 s, so an idle thread was declared busy and nothing reached L3.
"""

import threading
import time

from flliper.srt.mem_cache import l3_final_drain as fd
from flliper.srt.mem_cache import l3_secured as l3s


class _Backend:
    def __init__(self):
        self.calls = 0
        self._l3wb_stop = threading.Event()
        self._l3wb_thread = None

    def l3_write_behind_pass(self, budget_bytes=None, quiet=None, cont=False, slice_s=None):
        self.calls += 1
        return {"written": 1 if self.calls == 1 else 0}


def _idle_thread(b, tick_s):
    def _run():
        while not l3s.wait_or_stop(b._l3wb_stop, tick_s):
            pass

    t = threading.Thread(target=_run, daemon=True)
    t.start()
    time.sleep(0.05)   # inside its tick wait
    return t


def test_an_idle_write_behind_thread_is_woken_and_the_tail_is_drained():
    b = _Backend()
    b._l3wb_thread = _idle_thread(b, tick_s=2.0)
    t0 = time.monotonic()
    r = fd.drain_backend(b, time.monotonic() + 1.5)
    assert r["stopped"] == "done", r
    assert r["written"] == 1 and b.calls >= 1, r
    assert time.monotonic() - t0 < 1.0, "woken at once, not after the 2 s tick"
    assert not b._l3wb_thread.is_alive()


def test_a_genuinely_busy_thread_is_still_never_doubled():
    b = _Backend()
    hold = threading.Event()
    th = threading.Thread(target=hold.wait, args=(5,), daemon=True)
    th.start()
    b._l3wb_thread = th
    r = fd.drain_backend(b, time.monotonic() + 0.3)
    hold.set()
    assert r["stopped"] == "thread_busy" and b.calls == 0


def test_a_busy_first_backend_leaves_the_next_its_share():
    """Review f1e921b0a: the join waits up to its deadline now, so drain_all gives each backend its share of the
    remaining budget -- a busy first backend cannot eat the second's."""
    busy, idle = _Backend(), _Backend()
    hold = threading.Event()
    th = threading.Thread(target=hold.wait, args=(5,), daemon=True)
    th.start()
    busy._l3wb_thread = th
    busy.file_path, idle.file_path = "busy", "idle"
    saved = list(fd._BACKENDS)
    fd._BACKENDS.clear()
    try:
        fd._BACKENDS.add(busy)
        fd._BACKENDS.add(idle)
        order = fd.registered()
        t0 = time.monotonic()
        res = {r["store"]: r for r in fd.drain_all(time.monotonic() + 1.0)}
        elapsed = time.monotonic() - t0
    finally:
        hold.set()
        fd._BACKENDS.clear()
        for b in saved:
            fd._BACKENDS.add(b)
    assert res["busy"]["stopped"] == "thread_busy" and busy.calls == 0
    assert res["idle"]["stopped"] == "done" and idle.calls >= 1, res
    if order[0] is busy:
        assert res["busy"]["ms"] < 700, "the first backend took only its share (~500 ms of 1000)"
    assert elapsed < 1.3
