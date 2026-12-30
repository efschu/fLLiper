"""The two memory lines' census walks ``gc.get_objects()`` from a thread of its own, and runs only on request.

The list takes a reference to every tracked object, also to a tuple another thread is still filling. ``tuple(<iterator>)`` finds two references when it cuts that tuple to size, and the thread that builds it
gets ``SystemError: ... tupleobject.c ...: bad argument to internal function``: the scheduler ended on it.
"""

from __future__ import annotations

import gc
import threading
import time

import pytest

from flliper.srt import formhp_hostmem as hm
from flliper.srt.pdflip import mem_rank as mr
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

GIB = 1 << 30
HOST_ENV = "FLLIPER_FORMHP_HOSTMEM_CENSUS_GIB"


@pytest.fixture
def walks(monkeypatch):
    """Who walked the heap: the names of the threads that called ``gc.get_objects``."""
    seen, walk = [], gc.get_objects
    monkeypatch.setattr(gc, "get_objects", lambda *a, **k: seen.append(threading.current_thread().name) or walk(*a, **k))
    monkeypatch.setattr(mr, "HEAP_WALK_SWAP_MIB", 0.0)                   # (never held back by a box that swaps)
    monkeypatch.delenv(mr.CENSUS_ENV, raising=False)
    monkeypatch.delenv(HOST_ENV, raising=False)
    return seen


def _rank_lines(n, monkeypatch):
    """The per-minute thread of a rank until it has written ``n`` lines, on a clock that runs an hour a look."""
    at = [0.0]

    class Clock:
        def __getattr__(self, name):
            return getattr(time, name)

        def monotonic(self):
            at[0] += 3600.0
            return at[0]

    mr._reset_for_tests()
    monkeypatch.setattr(mr, "time", Clock())
    out, done = [], threading.Event()

    def sink(line):
        out.append(line)
        if sum(x.startswith("PDFLIP-MEM-RANK ") for x in out) >= n:
            done.set()

    probe = mr.start("TP0", group="D", rank=0, log=sink, period=0.02)
    try:
        assert probe is not None and done.wait(30.0)
    finally:
        probe.stop.set()
        [t.join(10.0) for t in threading.enumerate() if t.name == "pdflip-mem-rank"]
        mr._reset_for_tests()
    return out


@pytest.mark.parametrize("asked", [False, True])
def test_a_ranks_memory_line_walks_the_heap_only_on_request(walks, monkeypatch, asked):
    if asked:
        monkeypatch.setenv(mr.CENSUS_ENV, "600")
    out = _rank_lines(4, monkeypatch)
    assert walks.count("pdflip-mem-rank") == int(asked)
    assert sum(x.startswith(mr.CENSUS_MARKER) for x in out) == int(asked)


@pytest.mark.parametrize("asked", [False, True])
def test_the_hosts_memory_line_walks_the_heap_only_on_request(walks, monkeypatch, asked):
    if asked:
        monkeypatch.setenv(HOST_ENV, "4")
    use, at = [GIB], [0.0]

    def malloc():
        use[0] += 50 * GIB                                                # far more than any limit, every minute
        at[0] += 3600.0
        return {"heap_use": use[0], "heap_free": 0, "mmap_n": 1, "mmap_bytes": 0, "arena": use[0], "keep": 0}

    s = hm.HostMemSampler(mallinfo=malloc, status=lambda: {"rss": GIB, "anon": GIB, "shmem": 0, "swap": 0, "threads": 1}, pinned=lambda: (0, 0), regions=lambda: {},
                          maps=lambda **k: None, trim=lambda: False, clock=lambda: at[0])
    stop, left = threading.Event(), [4]

    def one():
        s.sample()
        left[0] -= 1
        if not left[0]:
            stop.set()

    t = threading.Thread(target=hm.run_loop, args=(stop, 0.01, one, lambda: None, 0.0), name="hostmem")
    t.start()
    t.join(30.0)
    assert not t.is_alive() and s.samples == 4
    assert (walks.count("hostmem") > 0) == asked and bool(s.last_census_line) == asked


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
