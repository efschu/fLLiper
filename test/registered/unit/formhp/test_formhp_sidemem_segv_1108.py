# SPDX-License-Identifier: Apache-2.0
"""formhp-sidemem-segv-1108 (CPU only): the side memory job reads the allocator's reserved / allocated from ONE raw stats call.

230v7t pid 826 (08.11.) died by SIGSEGV with ``_mem_tick`` -> ``memory_reserved`` -> ``memory_stats`` line 329
(``collections.OrderedDict(result)``) on top: the GC pass CPython 3.12 runs at the eval breaker after that call, triggered by the ~200
GC-tracked objects ``memory_stats()`` builds per call (two calls per tick). Pinned:
  (1) lean (default): ``_mem_tick`` / ``_trim_do`` / ``driver_free`` call ``torch._C._cuda_memoryStats`` -- exactly once per read -- and never
      the public ``memory_reserved`` / ``memory_allocated`` (mutant: the public readers back = red);
  (2) the numbers are the same as the public readers' (sample, driver_free's growth subtraction, the trim's cache figure);
  (3) switch off (``FLLIPER_FORMHP_SIDE_MEM_LEAN=0``) and a torch without the raw reader = the public readers, counted as such;
  (4) a GC pass inside a read is counted (``gc_in_read``) by form;
  (5) FEATURE-EFFECT ``side_mem`` names the reads per form and the GC passes; lean on but public reads = IMPL_GAP.
"""
from __future__ import annotations

import os
import sys
import time
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
from flliper.srt import formhp_side_mem as sm  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

MIB = 1 << 20


class FakeCuda:
    def __init__(self, public_ok: bool = False):
        self.free, self.total = 4000 * MIB, 32000 * MIB
        self.reserved, self.allocated = 20000 * MIB, 18000 * MIB
        self.calls = []
        self.public_ok = public_ok

    def mem_get_info(self):
        self.calls.append("mem_get_info")
        return self.free, self.total

    def memory_reserved(self):
        self.calls.append("memory_reserved")
        if not self.public_ok:
            raise AssertionError("public memory_reserved() (memory_stats flatten) called on the lean path")
        return self.reserved

    def memory_allocated(self):
        self.calls.append("memory_allocated")
        if not self.public_ok:
            raise AssertionError("public memory_allocated() (memory_stats flatten) called on the lean path")
        return self.allocated

    def empty_cache(self):
        self.calls.append("empty_cache")
        self.free += self.reserved - self.allocated
        self.reserved = self.allocated

    def memory_snapshot(self, include_traces=True):
        return []

    def current_device(self):
        return 0


class FakeC:
    def __init__(self, cuda: FakeCuda):
        self.cuda = cuda
        self.raw_calls = 0

    def _cuda_memoryStats(self, idx):
        assert idx == 0
        self.raw_calls += 1
        c = self.cuda
        return {"reserved_bytes": {"all": {"current": c.reserved, "peak": c.reserved}},
                "allocated_bytes": {"all": {"current": c.allocated, "peak": c.allocated}}}


def _torch(raw: bool = True, public_ok: bool = False):
    c = FakeCuda(public_ok=public_ok)
    t = types.SimpleNamespace(cuda=c)
    if raw:
        t._C = FakeC(c)
    return t


@pytest.fixture
def env(monkeypatch):
    sm._reset_for_tests()
    monkeypatch.delenv("FLLIPER_FORMHP_SIDE_MEM_LEAN", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_SIDE_MEM", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_SIDE_TRIM", raising=False)
    yield monkeypatch
    sm._reset_for_tests()


def _use(monkeypatch, t):
    monkeypatch.setattr(sm, "_torch", lambda: t)
    monkeypatch.setattr(cf, "_segments_snapshot_direct", lambda: (t.cuda.memory_snapshot(), "fast"))
    sm.LAST.want_t = time.monotonic()  # a reader asked just now: the mem job works


def test_lean_is_the_default():
    assert sm.lean_on()


def test_mem_tick_reads_once_raw_and_never_the_public_flatten(env):
    t = _torch()
    _use(env, t)
    s = sm._mem_tick(None)
    assert s is not None
    assert t._C.raw_calls == 1                                     # ONE raw call for reserved AND allocated (was two memory_stats())
    assert "memory_reserved" not in t.cuda.calls and "memory_allocated" not in t.cuda.calls
    assert (s[3], s[4]) == (20000 * MIB, 18000 * MIB)               # the same counters the public readers return
    assert sm.LAST.stats["reads_lean"] == 1 and sm.LAST.stats["reads_public"] == 0


def test_round_path_driver_free_subtracts_growth_from_the_raw_read(env):
    t = _torch()
    _use(env, t)
    sm._mem_apply(sm._mem_tick(None))
    t._C.raw_calls = 0
    t.cuda.calls.clear()
    t.cuda.reserved += 300 * MIB                                     # torch took 300 MiB since the sample
    t.cuda.free -= 300 * MIB
    assert sm.driver_free(t)[0] == 3700 * MIB                        # never above the truth (the B1 safety direction)
    assert t._C.raw_calls == 1 and t.cuda.calls == []                # no driver call, no public flatten on the round path


def test_trim_reads_the_cache_from_the_raw_read(env):
    t = _torch()
    _use(env, t)
    env.setattr(cf, "cache_trim_line_bytes", lambda: 10 ** 15)       # driver free under the line: the trim is due
    sm._TRIM_ASK[0] = (time.monotonic(), False, 256 * MIB, "test")
    r = sm._trim_tick(None)
    assert r is not None and r.get("cache0") == 2000 * MIB, r
    assert "empty_cache" in t.cuda.calls and "memory_reserved" not in t.cuda.calls and t._C.raw_calls == 1


def test_no_trim_on_the_side_thread_while_a_kernel_waits_for_a_word_of_ours(env):
    from flliper.srt import formhp_blocking_sync as BS

    t = _torch()
    _use(env, t)
    env.setattr(cf, "cache_trim_line_bytes", lambda: 10 ** 15)
    env.setattr(BS, "OWED_WAIT_S", 0.01)
    sm._TRIM_ASK[0] = (time.monotonic(), False, 256 * MIB, "test")
    BS.owe(lambda: False)
    try:
        assert sm._trim_tick(None) == {"skipped": "test"} and "empty_cache" not in t.cuda.calls and sm._TRIM_ASK[0] is None
    finally:
        BS.owe(None)


def test_switch_off_takes_the_public_readers(env):
    env.setenv("FLLIPER_FORMHP_SIDE_MEM_LEAN", "0")
    t = _torch(public_ok=True)
    _use(env, t)
    s = sm._mem_tick(None)
    assert t._C.raw_calls == 0 and t.cuda.calls.count("memory_reserved") == 1 and t.cuda.calls.count("memory_allocated") == 1
    assert (s[3], s[4]) == (20000 * MIB, 18000 * MIB)
    assert sm.LAST.stats["reads_public"] == 1 and sm.LAST.stats["reads_lean"] == 0


def test_a_torch_without_the_raw_reader_falls_back_counted(env):
    t = _torch(raw=False, public_ok=True)
    _use(env, t)
    s = sm._mem_tick(None)
    assert (s[3], s[4]) == (20000 * MIB, 18000 * MIB)
    assert sm.LAST.stats["reads_public"] == 1
    # driver_free's fallback reads only reserved
    sm._mem_apply(s)
    t.cuda.calls.clear()
    sm.driver_free(t)
    assert t.cuda.calls == ["memory_reserved"]


def test_a_gc_pass_inside_the_read_is_counted(env):
    t = _torch()
    _use(env, t)
    seq = iter([(0, 0), (1, 0)])                                    # gen-1 count moved across the read: a gen-0 pass ran inside
    env.setattr(sm, "_gc_gens", lambda: next(seq))
    sm._mem_tick(None)
    st = sm.LAST.stats
    assert st["gc_in_read"] == 1 and st["gc_in_read_lean"] == 1 and st["gc_in_read_public"] == 0


def test_gc_gens_reads_the_live_counts():
    a = sm._gc_gens()
    assert isinstance(a, tuple) and len(a) == 2 and all(isinstance(x, int) for x in a)


def _fe_line(env, t, n_reads):
    from flliper.srt import feature_effect as fe

    fe.reset_for_tests()
    clk = {"now": 0.0}
    env.setattr(fe, "_clock", lambda: clk["now"])
    sm._mem_apply(sm._mem_tick(None))
    sm.boundary()
    for _ in range(n_reads):
        sm.driver_free(t)
    sm.boundary()
    clk["now"] = 120.0
    lines = [ln for ln in fe.tick() if "name=side_mem" in ln]
    fe.reset_for_tests()
    return lines


def test_feature_effect_names_reads_per_form_and_gc_passes(env):
    t = _torch()
    _use(env, t)
    lines = _fe_line(env, t, 20)
    assert lines, lines
    ln = lines[0]
    assert "stats_reads_lean=21" in ln and "stats_reads_public=0" in ln and "gc_in_read=" in ln and "lean=on" in ln, ln
    assert "IMPL_GAP" not in ln, ln


def test_feature_effect_impl_gap_when_lean_on_but_public_reads(env):
    t = _torch(raw=False, public_ok=True)
    _use(env, t)
    lines = _fe_line(env, t, 5)
    assert lines and "IMPL_GAP" in lines[0] and "FLLIPER_FORMHP_SIDE_MEM_LEAN" in lines[0], lines


def test_no_gc_callback_and_no_timer_are_installed(env):
    """The effect comes from gc.get_count() around the read -- never a gc callback (runs on every pass of every thread) or a timer
    (the in-process faulthandler watchdog killed the host 4x, 06.-07.11.)."""
    import gc

    n0 = len(gc.callbacks)
    t = _torch()
    _use(env, t)
    sm._mem_tick(None)
    assert len(gc.callbacks) == n0
    src = open(sm.__file__).read()
    assert "dump_traceback_later" not in src and "gc.callbacks" not in src and "threading.Timer" not in src
