"""formhp-kernrest-1031: the exit hook that ends every torch.cuda.MemPool before the interpreter's module teardown.

Root: peers TP1/TP2 of boot ..._1031_132322.D.log died at shutdown with ``MemPool::~MemPool -> release_block: invalid argument``
below ``_PyModule_Clear``. CPU only: a fake torch (``cuda.synchronize`` / ``MemPool``) and fake pools -- what is checked is the ORDER
(synchronise -> orderly give-back -> leak what is left) and that nothing is deleted in the wrong place.
"""

from __future__ import annotations

import atexit
import gc
import sys
import types
import weakref

import pytest

from flliper.srt import formhp_pfpool as pp
from flliper.srt import formhp_pool_exit as pe


class FakePool:
    """Stands in for torch.cuda.MemPool: a segment list with block states."""

    def __init__(self, blocks=(), log=None, name="p"):
        self._blocks = list(blocks)
        self.name = name
        self.log = log
        self.id = (0, id(self))

    def snapshot(self, include_traces=True):
        return [{"total_size": 2 * 2**20, "blocks": [{"size": 2**20, "state": s} for s in self._blocks]}]


def _fake_torch(log, sync_raises=False):
    cuda = types.SimpleNamespace(
        is_available=lambda: True,
        is_initialized=lambda: True,
        MemPool=FakePool,
    )

    def sync():
        log.append("sync")
        if sync_raises:
            raise RuntimeError("CUDA error: context destroyed")

    cuda.synchronize = sync
    return types.SimpleNamespace(cuda=cuda, _C=types.SimpleNamespace())


@pytest.fixture
def env(monkeypatch):
    log = []
    saved_kept = dict(pp._KEPT)
    pp._KEPT.clear()
    pe._reset_for_tests()
    monkeypatch.setitem(sys.modules, "torch", _fake_torch(log))
    pe.register_orderly("formhp_pfpool", lambda: (log.append("orderly:pfpool"), pp.shutdown("test"))[1])
    monkeypatch.setattr(pp, "_ledger_kept", lambda n: log.append(f"ledger:{n}"))
    yield log, monkeypatch
    pp._KEPT.clear()
    pp._KEPT.update(saved_kept)
    pe._reset_for_tests()
    pe.register_orderly("formhp_pfpool", pp.shutdown)
    pe._STATE["installed"] = True  # the import-time registration of the real module stays in force


def test_order_sync_then_orderly_release_then_leak(env):
    log, _ = env
    clean = FakePool(["inactive", "inactive"])
    wr = weakref.ref(clean)
    pp._KEPT["pass"] = clean
    del clean
    stray = FakePool(["inactive"])  # a pool nobody registered (e.g. an instance held by a singleton)
    before = sys.getrefcount(stray)
    out = pe.run("test")
    assert log[0] == "sync" and log.index("orderly:pfpool") > 0
    assert log.index("ledger:0") > log.index("orderly:pfpool")  # release() ran inside the orderly step
    assert out["sync"] == "ok" and out["orderly"]["formhp_pfpool"].startswith("released")
    assert not pp._KEPT
    assert wr() is None, "the orderly step must actually delete the clean pool (before the leak sweep would pin it)"
    assert sys.getrefcount(stray) > before and stray in pe._PINNED, "an unregistered live MemPool is pinned"
    assert out["pinned"] >= 1


def test_pool_with_live_block_is_left_to_the_leak_not_released(env):
    log, _ = env
    busy = FakePool(["inactive", "active_allocated"])
    pp._KEPT["pass"] = busy
    before = sys.getrefcount(busy)
    out = pe.run("test")
    assert out["orderly"]["formhp_pfpool"] == "live blocks: left to the leak"
    assert "ledger:0" not in log, "release() must not run on a pool with a live block"
    assert pp._KEPT.get("pass") is busy
    assert busy in pe._PINNED and sys.getrefcount(busy) > before


def test_failed_sync_skips_every_orderly_step_and_leaks(env):
    log, monkeypatch = env
    monkeypatch.setitem(sys.modules, "torch", _fake_torch(log, sync_raises=True))
    pool = FakePool(["inactive"])
    pp._KEPT["pass"] = pool
    out = pe.run("test")
    assert "orderly:pfpool" not in log
    assert out["sync"].startswith("RuntimeError") and out["orderly"] == {}
    assert pp._KEPT.get("pass") is pool and pool in pe._PINNED


def test_pass_in_flight_is_not_released(env):
    log, _ = env
    pp._KEPT["pass"] = FakePool(["inactive"])
    pp._PASS["active"] = True
    try:
        out = pe.run("test")
    finally:
        pp._PASS["active"] = False
    assert out["orderly"]["formhp_pfpool"] == "pass in flight: left to the leak"
    assert "pass" in pp._KEPT


def test_orderly_step_that_raises_does_not_stop_the_leak(env):
    log, _ = env
    pe.register_orderly("boom", lambda: 1 / 0)
    stray = FakePool([])
    out = pe.run("test")
    assert out["orderly"]["boom"].startswith("failed ZeroDivisionError")
    assert stray in pe._PINNED


def test_runs_once_and_installs_one_atexit(env):
    log, monkeypatch = env
    reg = []
    monkeypatch.setattr(atexit, "register", lambda fn, *a: reg.append((fn, a)))
    pe._STATE["installed"] = False
    assert pe.install() is True and pe.install() is False
    assert reg == [(pe.run, ("atexit",))]
    pe.run("a")
    n = log.count("sync")
    pe.run("b")
    assert log.count("sync") == n, "a second run (explicit call after the atexit hook) does nothing"


def test_no_torch_loaded_is_a_noop(env):
    _, monkeypatch = env
    monkeypatch.delitem(sys.modules, "torch")
    out = pe.run("test")
    assert out["sync"] == "skipped" and out["pinned"] == 0


def test_holders_are_wired():
    """Both module-global pool holders reach the hook: pfpool registers its ordered give-back; the memory saver installs it."""
    import inspect

    assert any(n == "formhp_pfpool" for n, _ in pe._ORDERLY) or pe._STATE["installed"]
    src = inspect.getsource(sys.modules["flliper.srt.formhp_pfpool"])
    assert '_pool_exit.register_orderly("formhp_pfpool", shutdown)' in src
    from pathlib import Path

    saver = Path(pp.__file__).parent / "managers" / "pdflip_memory_saver.py"
    assert "_formhp_pool_exit.install()" in saver.read_text()


def test_a_module_global_pool_the_gc_census_misses_is_pinned_too(env):
    """§53b (230dy, peers after the host died: leaked_on_purpose=0, then MemPool::~MemPool -> cudaFree invalid argument ->
    terminate in _PyModule_Clear): a pool held by a module global (pynccl_allocator._mem_pool) is pinned even when gc does not list it."""
    log, monkeypatch = env
    holder = types.ModuleType("fake_pynccl_allocator")
    holder._mem_pool = FakePool(name="global")
    holder._pools = {"a": FakePool(name="in-dict")}
    monkeypatch.setitem(sys.modules, "fake_pynccl_allocator", holder)
    monkeypatch.setattr(pe, "_live_pools", lambda t: [])             # the gc census does not see pybind-backed objects
    out = pe.run("test")
    assert out["module_globals"] == 2 and out["pinned"] == 2
    assert any(p is holder._mem_pool for p in pe._PINNED) and any(p is holder._pools["a"] for p in pe._PINNED)


@pytest.mark.parametrize("active,rc,asks", [(1, 0, True), (0, 0, False), (0, 100, True)])
def test_a_process_without_a_context_does_not_make_one_to_wait_on_it(env, active, rc, asks):
    """The server's main process: torch says initialized, the process never computed on a card. ``synchronize`` made a context there, which fails where the ranks' memory is not back yet."""
    log, monkeypatch = env
    fake = _fake_torch(log, sync_raises=not active and not rc)
    fake.cuda.current_device = lambda: 3
    monkeypatch.setitem(sys.modules, "torch", fake)

    class Driver:
        def device_get(self, ordinal):
            assert ordinal == 3
            return rc, 7

        def primary_state(self, dev):
            assert dev == 7
            return 0, 0, active

    monkeypatch.setattr(pe, "LibCuda", Driver)
    stray = FakePool(["inactive"])
    out = pe.run("test")
    assert ("sync" in log) is asks and ("orderly:pfpool" in log) is asks
    assert out["sync"] == ("ok" if asks else "not needed (no context on a card)")
    assert stray in pe._PINNED, "what is left is kept from its destructor either way"


def test_without_a_driver_to_ask_it_waits_as_before(env):
    log, monkeypatch = env

    def no_driver():
        raise OSError("libcuda.so.1: cannot open shared object file")

    monkeypatch.setattr(pe, "LibCuda", no_driver)
    assert pe.run("test")["sync"] == "ok" and "sync" in log
