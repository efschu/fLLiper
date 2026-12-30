# SPDX-License-Identifier: Apache-2.0
"""formhp-roomalias-1111: the host-pass pools of ``formhp_pfpool`` ride the room alias when one is up.

The kept pools are made at exactly two sites -- ``_stream_routed`` (the pass pool, ``_KEPT["pass"]``) and ``_routed``
(the per-thread pool, ``_KEPT[key]``). Both now call the helper ``_new_pool``: with ``formhp_room_alias.enabled()`` and
registered regions (``total_bytes() > 0``, i.e. bytes of lent arena rows are registered), the pool comes from the
alias singleton's ``make_pool()``; every absence (alias off, no registered bytes, no singleton, ``make_pool()`` -> None,
module not importable) falls back to the stock ``torch.cuda.MemPool()``. Each alias-made pool is counted once in
``STATS["alias_pools"]``; the stock route never bumps it.

Pinned against a fake torch and a fake alias module (CPU only, plain pytest, never -n):
  (1) alias off, or alias on with zero registered bytes -> the stock torch.cuda.MemPool() is made, alias_pools stays 0;
  (2) alias on with bytes -> the singleton's make_pool() is called, ITS pool is what lands in _KEPT (checked on both
      routes: the shared pass pool and the per-thread pool), alias_pools == 1;
  (3) make_pool() returns None -> fallback to torch.cuda.MemPool(), its pool is the kept one, alias_pools stays 0;
  (4) the alias module is not importable (None entry in sys.modules) -> the old way, never an exception.
"""
from __future__ import annotations

import contextlib
import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import formhp_pfpool as pp  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=60, suite="stage-a-test-cpu")


class _Pool:
    """Stand-in for torch.cuda.MemPool: an id (what the stream route passes to torch._C) and nothing else."""

    n = 0

    def __init__(self):
        _Pool.n += 1
        self.id = (0, 1000 + _Pool.n)


class _Cuda:
    """torch.cuda for the pool module: MemPool counting, use_mem_pool (the thread route), current_stream/current_device."""

    def __init__(self, log):
        self.log = log
        self.MemPool = _Pool
        self.tls = types.SimpleNamespace(stream=0x77)

    def is_available(self):
        return True

    def is_current_stream_capturing(self):
        return False

    def current_device(self):
        return 0

    def current_stream(self):
        return types.SimpleNamespace(cuda_stream=self.tls.stream)

    def use_mem_pool(self, pool):
        self.log.append(("thread_begin", pool.id))
        return contextlib.nullcontext()

    def memory_stats(self):
        return {"inactive_split_bytes.all.current": 0}

    def empty_cache(self):
        self.log.append(("empty_cache",))


class _C:
    """torch._C's stream route, recording only (the allocator's refusal logic is not what this file pins)."""

    def __init__(self, log):
        self.log = log

    def _cuda_beginAllocateCurrentStreamToPool(self, dev, pid):
        self.log.append(("stream_begin", pid))

    def _cuda_endAllocateToPool(self, dev, pid):
        self.log.append(("stream_end", pid))

    def _cuda_releasePool(self, dev, pid):
        self.log.append(("release", pid))


@pytest.fixture
def env(monkeypatch):
    """Fake torch in sys.modules (formhp_pfpool imports torch lazily inside its functions) plus the boot-wide dicts
    of the module reset to a fresh-import state -- the env pattern of the existing pfpool tests, minimal subset."""
    log = []
    cuda = _Cuda(log)
    fake_torch = types.SimpleNamespace(cuda=cuda, _C=_C(log))
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    for k in list(pp.STATS):
        pp.STATS[k] = 0 if not isinstance(pp.STATS[k], float) else 0.0
    pp._PASS.update(active=False, pools=[], rows=0, stream=0, thread=0)
    pp._SAID.clear()
    pp._KEPT.clear()
    pp._POOL_STREAM["h"] = None
    monkeypatch.delenv("FLLIPER_FORMHP_PF_POOL_SHARED", raising=False)
    return fake_torch, log


def _alias(monkeypatch, *, enabled, total, pool):
    """Fake flliper.srt.formhp_room_alias: enabled()/total_bytes() as given, get() -> a singleton whose make_pool()
    hands back ``pool``; every entry point counts its calls. Bound BOTH in sys.modules and as the package attribute:
    ``from flliper.srt import name`` reads the parent attribute first when an earlier file already imported the real
    module, so the sys.modules entry alone would be bypassed in a combined run."""
    calls = {"enabled": 0, "total": 0, "get": 0, "make_pool": 0}

    def bump(key, ret):
        calls[key] += 1
        return ret

    def get(create=True):
        bump("get", None)
        return types.SimpleNamespace(make_pool=lambda: bump("make_pool", pool))

    mod = types.SimpleNamespace(
        enabled=lambda: bump("enabled", enabled),
        total_bytes=lambda: bump("total", total),
        get=get,
    )
    monkeypatch.setitem(sys.modules, "flliper.srt.formhp_room_alias", mod)
    pkg = sys.modules.get("flliper.srt")
    if pkg is not None:
        monkeypatch.setattr(pkg, "formhp_room_alias", mod, raising=False)
    return calls


# ---------------------------------------------------------------------------------------------------------------------------
# (1) alias off / no registered bytes: the stock route
# ---------------------------------------------------------------------------------------------------------------------------

def test_alias_off_or_without_registered_bytes_makes_the_stock_pool(env, monkeypatch):
    fake, _log = env
    for enabled, total in ((False, 4096), (True, 0)):
        pp._KEPT.clear()
        calls = _alias(monkeypatch, enabled=enabled, total=total, pool=_Pool())
        made_before = _Pool.n
        pool = pp._new_pool(fake)
        assert isinstance(pool, _Pool), (enabled, total)
        assert _Pool.n == made_before + 1, (enabled, total)   # torch.cuda.MemPool() ran
        assert calls["make_pool"] == 0, (enabled, total)      # the alias allocator was not asked
        assert pp.STATS["alias_pools"] == 0, (enabled, total)


# ---------------------------------------------------------------------------------------------------------------------------
# (2) alias up with registered bytes: its pool is the kept pool, on both routes
# ---------------------------------------------------------------------------------------------------------------------------

def test_the_shared_pass_pool_rides_the_alias_allocator(env, monkeypatch):
    fake, log = env
    alias_pool = _Pool()
    calls = _alias(monkeypatch, enabled=True, total=4096, pool=alias_pool)
    made_before = _Pool.n
    with pp._stream_routed() as pool:
        assert pool is alias_pool
        assert pp._KEPT["pass"] is alias_pool
    assert calls["make_pool"] == 1 and calls["get"] == 1 and calls["enabled"] == 1 and calls["total"] == 1
    assert _Pool.n == made_before                              # torch.cuda.MemPool() never ran
    assert pp.STATS["alias_pools"] == 1 and pp.STATS["made"] == 1
    assert [e[0] for e in log] == ["stream_begin", "stream_end", "release"]  # the route works with the alias pool


def test_the_per_thread_pool_rides_the_alias_allocator(env, monkeypatch):
    fake, log = env
    alias_pool = _Pool()
    calls = _alias(monkeypatch, enabled=True, total=4096, pool=alias_pool)
    made_before = _Pool.n
    with pp._routed("host", key="host") as pool:
        assert pool is alias_pool
        assert pp._KEPT["host"] is alias_pool
    assert calls["make_pool"] == 1
    assert _Pool.n == made_before
    assert pp.STATS["alias_pools"] == 1 and pp.STATS["made"] == 1
    assert [e[0] for e in log] == ["thread_begin"]


# ---------------------------------------------------------------------------------------------------------------------------
# (3) make_pool() -> None: fallback to the stock pool
# ---------------------------------------------------------------------------------------------------------------------------

def test_a_none_alias_pool_falls_back_to_the_stock_pool(env, monkeypatch):
    fake, _log = env
    calls = _alias(monkeypatch, enabled=True, total=4096, pool=None)
    made_before = _Pool.n
    pool = pp._new_pool(fake)
    assert isinstance(pool, _Pool) and _Pool.n == made_before + 1  # stock route
    assert calls["make_pool"] == 1
    assert pp.STATS["alias_pools"] == 0                            # counted only when the alias pool is actually used
    # and through the real site: the fallback pool is what gets kept
    pp._KEPT.clear()
    with pp._stream_routed():
        assert isinstance(pp._KEPT["pass"], _Pool)


# ---------------------------------------------------------------------------------------------------------------------------
# (4) alias module not importable: the old way, never an exception
# ---------------------------------------------------------------------------------------------------------------------------

def test_a_missing_alias_module_keeps_the_old_way(env, monkeypatch):
    fake, _log = env
    monkeypatch.setitem(sys.modules, "flliper.srt.formhp_room_alias", None)  # import of the name halts -> ImportError
    pkg = sys.modules.get("flliper.srt")
    if pkg is not None:  # and the parent attribute, else IMPORT_FROM would hand out the cached real module
        monkeypatch.setattr(pkg, "formhp_room_alias", None, raising=False)
    made_before = _Pool.n
    pool = pp._new_pool(fake)
    assert isinstance(pool, _Pool) and _Pool.n == made_before + 1
    assert pp.STATS["alias_pools"] == 0
