# SPDX-License-Identifier: Apache-2.0
"""formhp-segv3-1109: ``torch._C._cuda_memorySnapshot`` drops one reference of every pool-id element it is given.

Cause of the NF Form B host SIGSEGVs of 08.11./09.11. torch 2.11.0 (image, git 70d99e9),
``torch/csrc/cuda/Module.cpp`` ``THCPModule_memorySnapshot``::

    auto id1 = THPObjectPtr(PyTuple_GetItem(arg, 0));   // PyTuple_GetItem returns a BORROWED reference,
    auto id2 = THPObjectPtr(PyTuple_GetItem(arg, 1));   // THPObjectPtr DECREFs it when it goes out of scope
    auto traces = THPObjectPtr(PyTuple_GetItem(arg, 2)); // (3-tuple form)

so every ``MemPool.snapshot()`` / ``torch.cuda.memory_snapshot(pool_id)`` takes one reference from the pool-id ints. A user pool's id
is ``(0, uid)`` with ``uid`` counted up per ``MemPool()`` / ``graph_pool_handle()``; up to 256 the int is an immortal small int (3.12)
and nothing happens. From the 257th pool on the id is a heap int (32-byte pymalloc block): ``MemPool.id`` builds it fresh, the
argument tuple of ``memory_snapshot`` frees it one DECREF early, and the id tuple's own DECREF then lands on the FREED block -- on a
sole free block of a full pool that is the free-list link NULL -> -1, which the next 32-byte allocation burst (``memory_stats()``:
~270 ints / OrderedDict nodes) dereferences: SIGSEGV in ``pymalloc_alloc``. Evidence: all five crashes at 237-242 fresh pass pools
(``FORMHP-PFPOOL PASS ... pool_start_mib=0``), every boot below 235 survived (up to 4 h); the core's broken link was -1 in the 32-byte
class, the dead object a non-small int.

Upstream: pytorch/pytorch#198372 (issue), fixed by #199044 (commit 9d98808, 29.09.2026) -- C++ only, not in torch 2.11. Here: the
binding is wrapped once per process; a probe with a private int measures how many references the binary takes (1 on the buggy
torch, 0 once fixed) and the wrapper gives each element of a 2-/3-tuple exactly that many references BEFORE the call (``Py_IncRef``)
-- the same tuple shapes the C++ parses, so nothing leaks and nothing is freed early; a fixed torch measures 0 and the wrapper
passes through. Cost: one tuple-size check and two ``Py_IncRef`` calls per snapshot (the snapshot itself takes milliseconds).

Lines: ``FORMHP-SNAPSHOT-REFS ON`` (once per process, with the probe), ``FORMHP-SNAPSHOT-REFS EFFECT`` (once: the first heap-int pool id
kept alive -- the moment that crashed before), ``FORMHP-SNAPSHOT-REFS DEFECT`` (probe or wrapper inconsistent). Switch
``FLLIPER_TORCH_SNAPSHOT_REFS`` (default on; 0 = the raw binding).
"""

from __future__ import annotations

import ctypes
import logging
import os
import sys
import threading
from typing import Any, Callable, Dict, Optional

logger = logging.getLogger(__name__)

MARK = "FORMHP-SNAPSHOT-REFS"
ENV = "FLLIPER_TORCH_SNAPSHOT_REFS"
#: the attribute of ``torch._C`` this module wraps
ATTR = "_cuda_memorySnapshot"

_LOCK = threading.Lock()
#: per-process state (tests reset it with :func:`_reset_for_tests`)
STATE: Dict[str, Any] = {"installed": False, "steals": None, "steals_by_len": None, "calls": 0, "kept": 0, "effect": False, "orig": None}

_incref = ctypes.pythonapi.Py_IncRef
_incref.argtypes = [ctypes.py_object]
_incref.restype = None


def on() -> bool:
    return str(os.environ.get(ENV, "1")).strip().lower() not in ("0", "false", "no", "off")


def _probe(orig: Callable[[Any], Any], size: int = 3) -> int:
    """References the binding takes from the id element of a ``(0, id)`` (``size`` 2) or ``(0, id, False)`` (``size`` 3) argument:
    1 = torch with the borrowed-reference bug, 0 = fixed. A private heap int, held three times (local, tuple, getrefcount argument); whatever the call took is given back
    at once, so the probe itself never frees its int. The call's own result or error does not matter (the parsing happens first)."""
    probe = int("1000003")  # built at run time: never a cached constant, never a small int
    arg = (0, probe, False) if size == 3 else (0, probe)
    before = sys.getrefcount(probe)
    try:
        orig(arg)
    except Exception:  # noqa: BLE001 -- a CPU-only / uninitialised torch may raise after the parse
        pass
    taken = before - sys.getrefcount(probe)
    for _ in range(max(0, taken)):
        _incref(probe)
    return taken


def _wrap(orig: Callable[[Any], Any], steals_by_len: Dict[int, int]) -> Callable[[Any], Any]:
    def _cuda_memorySnapshot(arg):  # noqa: N802 -- the torch name
        # THCPModule_memorySnapshot parses exactly these shapes (2- and 3-tuples); every element loses ``steals`` references
        steals = steals_by_len.get(len(arg), 0) if type(arg) is tuple else 0
        if steals:
            el1 = arg[1]
            first = False
            if type(el1) is int and not (-5 <= el1 <= 256):
                STATE["kept"] += 1
                if not STATE["effect"]:
                    STATE["effect"] = first = True
                    before = sys.getrefcount(el1)  # before the given reference: the call must leave exactly this
            for el in arg:
                for _ in range(steals):
                    _incref(el)
            el = None  # the loop name must not outlive the loop: it would hold the last element (and skew the EFFECT reading)
            STATE["calls"] += 1
            if first:
                res = orig(arg)
                after = sys.getrefcount(el1)
                lvl = logging.INFO if after == before else logging.ERROR
                logger.log(lvl, "%s %s first heap-int pool id %s kept alive across the snapshot: refcount %d -> %d (%s; without the "
                           "wrapper this call frees the id early -- the 08./09.11. SIGSEGV in memory_stats; snapshots wrapped so far %d)",
                           MARK, "EFFECT" if after == before else "DEFECT", repr(arg[:2]), before, after,
                           "held" if after == before else "NOT held", STATE["calls"])
                return res
        return orig(arg)

    _cuda_memorySnapshot.__wrapped__ = orig  # type: ignore[attr-defined]
    _cuda_memorySnapshot._formhp_snapshot_refs = True  # type: ignore[attr-defined]
    return _cuda_memorySnapshot


def install(torch_mod: Optional[Any] = None) -> bool:
    """Wrap ``torch._C._cuda_memorySnapshot`` once per process (idempotent, thread-safe). True when the wrapper is in place (also
    when the probe found a fixed torch: then it passes through). Never raises."""
    if STATE["installed"]:
        return True
    if not on():
        return False
    with _LOCK:
        if STATE["installed"]:
            return True
        try:
            torch = torch_mod
            if torch is None:
                import torch  # noqa: PLC0415
            c = torch._C
            orig = getattr(c, ATTR, None)
            if orig is None:
                return False  # a torch without CUDA: nothing to wrap
            if getattr(orig, "_formhp_snapshot_refs", False):
                STATE["installed"] = True
                return True
            by_len = {2: _probe(orig, 2), 3: _probe(orig, 3)}
            if any(v not in (0, 1) for v in by_len.values()):
                logger.error("%s DEFECT probe measured %s references taken per element (expected 0 or 1): the wrapper is not installed",
                             MARK, by_len)
                return False
            steals = max(by_len.values())
            setattr(c, ATTR, _wrap(orig, by_len))
            STATE.update(installed=True, steals=steals, steals_by_len=by_len, orig=orig)
            ver = getattr(torch, "__version__", "?")
            git = str(getattr(getattr(torch, "version", None), "git_version", "?"))[:9]
            if steals:
                logger.info("%s ON: torch %s (%s) takes %s reference per pool-id element in _cuda_memorySnapshot (probe by tuple size; pytorch#198372, "
                            "fixed upstream by #199044 / 9d98808): each MemPool.snapshot / memory_snapshot(pool_id) now gives it that "
                            "reference first -- pool ids >= 257 are no longer freed early (SIGSEGV in memory_stats, work/"
                            "sigsegv-allocstats-1109.md; %s=0 = raw binding)", MARK, ver, git, by_len, ENV)
            else:
                logger.info("%s ON: torch %s (%s) keeps the pool-id references (probe 0): pass-through", MARK, ver, git)
            return True
        except Exception as exc:  # noqa: BLE001 -- never break a caller
            logger.error("%s DEFECT not installed (%s: %s)", MARK, type(exc).__name__, exc)
            return False


def _reset_for_tests(torch_mod: Optional[Any] = None) -> None:
    """Undo :func:`install` (tests only)."""
    with _LOCK:
        if torch_mod is not None and STATE.get("orig") is not None:
            setattr(torch_mod._C, ATTR, STATE["orig"])
        STATE.update(installed=False, steals=None, steals_by_len=None, calls=0, kept=0, effect=False, orig=None)
