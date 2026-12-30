# SPDX-License-Identifier: Apache-2.0
"""formhp-kernrest-1031: an ordered end for every ``torch.cuda.MemPool`` a worker process holds, BEFORE the interpreter's own
module teardown.

Finding (boot ``boot_weg2_dkrnfggufbbar1sw310311322_a1152642b4_1031_132322.D.log`` after, peers TP1 / TP2): on shutdown the
scheduler processes died with ``terminate called ... c10::AcceleratorError: CUDA error: invalid argument``, raised from
``release_block`` (CUDACachingAllocator.cpp:3524) inside ``at::cuda::MemPool::~MemPool()`` below ``_PyModule_Clear`` <-
``Py_FinalizeEx`` <- ``Py_Exit``. A module global that holds a pool (``formhp_pfpool._KEPT``, ``pdflip_memory_saver._LOAD_*_POOL`` /
``_KEPT_TRANSIENT_POOLS`` ...) is cleared in an order nobody chose, at a point where the pool's segments may already be unmapped
or torch_memory_saver-owned; the destructor is ``noexcept``, so the failing ``cudaFree`` is not an exception Python can catch --
it is ``std::terminate``. The process was ending anyway (rc != 0 on a clean stop, a core/abort line in the log).

What this does, once per process, from an ``atexit`` hook (atexit runs BEFORE ``Py_FinalizeEx`` clears the modules, and LIFO, so
a hook registered at import time of the first holder runs after hooks registered later and before torch's own):

1. ``torch.cuda.synchronize()`` -- no kernel is still using a pool's blocks. If that raises, the context is not usable: step 2 is
   skipped (an orderly free needs a live context) and everything goes to step 3. A process without a context on its card has
   nothing to wait for and is not asked (:func:`_has_context`).
2. the registered ORDERLY steps (:func:`register_orderly`), each only after step 1 succeeded: a holder gives its pools back by
   the same call it uses at run time (``formhp_pfpool.shutdown`` -> ``release``) -- and only when none of its pools has a live
   block (a live block is the torch_memory_saver / v56 case: that pool is left to step 3).
3. LEAK ON PURPOSE: every ``torch.cuda.MemPool`` still alive (found through ``gc``, so a holder nobody registered is covered
   too) gets one extra reference that is never dropped, so no destructor can run during the interpreter teardown; the driver
   reclaims the segments with the process.

Nothing here runs while the process works; the hook only exists to end it quietly.
"""
from __future__ import annotations

import atexit
import ctypes
import gc
import logging
import sys
import threading
from typing import Any, Callable, Dict, List, Tuple

from flliper.srt.formhp_blocking_sync import LibCuda

logger = logging.getLogger(__name__)

MARK = "FORMHP-POOL-EXIT"
_LOCK = threading.Lock()
_STATE: Dict[str, Any] = {"installed": False, "ran": False}
#: (name, fn): ``fn()`` gives the holder's pools back in order; returns a short status text. Run in registration order.
_ORDERLY: List[Tuple[str, Callable[[], Any]]] = []
#: the objects given the never-dropped reference (kept so a second :func:`run` pins nothing twice)
_PINNED: List[Any] = []
#: what the last :func:`run` did (tests / the log line)
LAST: Dict[str, Any] = {}


def install() -> bool:
    """Register the exit hook once per process; returns True on the call that registered it."""
    with _LOCK:
        if _STATE["installed"]:
            return False
        _STATE["installed"] = True
    atexit.register(run, "atexit")
    return True


def register_orderly(name: str, fn: Callable[[], Any]) -> None:
    """A holder's ordered give-back for step 2 (idempotent per name)."""
    with _LOCK:
        if any(n == name for n, _ in _ORDERLY):
            return
        _ORDERLY.append((name, fn))


def pin(obj: Any) -> None:
    """One reference that is never dropped (CPython: ``Py_IncRef``), so the object's destructor cannot run in the teardown."""
    ctypes.pythonapi.Py_IncRef(ctypes.py_object(obj))
    _PINNED.append(obj)


def _mempool_type(torch_mod: Any) -> Any:
    cuda = getattr(torch_mod, "cuda", None)
    return getattr(cuda, "MemPool", None) if cuda is not None else None


def _live_pools(pool_type: Any) -> List[Any]:
    if not isinstance(pool_type, type):
        return []
    try:
        # type(o).__mro__, not isinstance(o, ...): isinstance reads o.__class__, which a lazy module proxy answers with a warning
        return [o for o in gc.get_objects() if pool_type in type(o).__mro__]
    except Exception:  # noqa: BLE001 -- no census: the registered holders were already handled
        return []


def _module_pools(pool_type: Any) -> List[Any]:
    """§53b (230dy, peers TP1/TP2 after the host died: ``leaked_on_purpose=0``, then ``MemPool::~MemPool`` -> cudaFree "invalid
    argument" -> terminate in ``_PyModule_Clear``): a pool held by a MODULE GLOBAL (pynccl_allocator._mem_pool and kin) is not always in
    ``gc.get_objects()`` -- a pybind-backed object need not be GC-tracked. The modules' own globals are the place ``_PyModule_Clear`` clears,
    so they are scanned directly (one level into dict / list / tuple / set values)."""
    if not isinstance(pool_type, type):
        return []
    out: List[Any] = []
    seen = set()

    def _take(v: Any) -> None:
        if id(v) not in seen and pool_type in type(v).__mro__:
            seen.add(id(v))
            out.append(v)

    try:
        for mod in list(sys.modules.values()):
            d = getattr(mod, "__dict__", None)
            if not isinstance(d, dict):
                continue
            for v in list(d.values()):
                try:
                    _take(v)
                    if isinstance(v, dict):
                        for x in list(v.values()):
                            _take(x)
                    elif isinstance(v, (list, tuple, set, frozenset)):
                        for x in list(v):
                            _take(x)
                except Exception:  # noqa: BLE001 -- an odd global: skip it
                    continue
    except Exception:  # noqa: BLE001 -- no scan: the gc census still ran
        return out
    return out


def _has_context(torch_mod: Any) -> bool:
    """Has this process a context on its current card? ``is_initialized`` is true as soon as torch's CUDA part was looked at, as in the server's main process, which computes on no card; ``synchronize``
    would MAKE a context there, hundreds of MiB, while the ranks still end: "CUDA error: out of memory". The driver is asked, which makes none. Nobody to ask = yes, as before."""
    try:
        driver = LibCuda()
        rc, dev = driver.device_get(torch_mod.cuda.current_device())
        rc_state, _flags, active = driver.primary_state(dev)
        return bool(rc or rc_state or active)
    except Exception:  # noqa: BLE001
        return True


def run(why: str = "atexit") -> Dict[str, Any]:
    """The three steps above. Never raises (an exit hook that raises only adds noise to the shutdown)."""
    with _LOCK:
        if _STATE["ran"]:
            return dict(LAST)
        _STATE["ran"] = True
    torch_mod = sys.modules.get("torch")
    out: Dict[str, Any] = {"why": why, "sync": "skipped", "orderly": {}, "pinned": 0}
    if torch_mod is not None:
        synced = False
        try:
            if torch_mod.cuda.is_available() and torch_mod.cuda.is_initialized():
                if _has_context(torch_mod):
                    torch_mod.cuda.synchronize()
                    synced = True
                    out["sync"] = "ok"
                else:
                    out["sync"] = "not needed (no context on a card)"
        except Exception as exc:  # noqa: BLE001 -- a dead context: no orderly free
            out["sync"] = f"{type(exc).__name__}: {exc}"
        if synced:
            with _LOCK:
                steps = list(_ORDERLY)
            for name, fn in steps:
                try:
                    out["orderly"][name] = fn()
                except Exception as exc:  # noqa: BLE001 -- the leak below still covers its pools
                    out["orderly"][name] = f"failed {type(exc).__name__}: {exc}"
        ptype = _mempool_type(torch_mod)
        pools = _live_pools(ptype)
        known = {id(p) for p in pools}
        mod_pools = [p for p in _module_pools(ptype) if id(p) not in known]
        out["module_globals"] = len(mod_pools)
        for p in pools + mod_pools:
            try:
                pin(p)
                out["pinned"] += 1
            except Exception:  # noqa: BLE001 -- not CPython: nothing to pin with
                break
    LAST.clear()
    LAST.update(out)
    try:
        logger.info("%s %s sync=%s orderly=%s leaked_on_purpose=%d (module_globals=%d)", MARK, why, out["sync"], out["orderly"], out["pinned"],
                    int(out.get("module_globals", 0)))
    except Exception:  # noqa: BLE001 -- logging may already be down
        pass
    return out


def _reset_for_tests() -> None:
    with _LOCK:
        _STATE.update(installed=False, ran=False)
        _ORDERLY.clear()
        _PINNED.clear()
    LAST.clear()
