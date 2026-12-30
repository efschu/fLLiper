"""AP-D (plan profile planner 06.10., stage B/C): the service behind the oracle -- child process + cache.

The dashboard process computes nothing itself (no flliper import, MemoryMax=1G).  ``OracleService`` holds ONE long-lived child process
(``kartenplan_build/oracle_worker.py``) with the Python of the flliper env, which asks the launcher dry run (``pdflip/propose_oracle``) and
``propose()`` for the dashboard.  It uses start, restart after death/timeout and the error form of the
``CouplingsService`` (``{"ok": False, "error": ...}``, never a crash of the dashboard), but is a SEPARATE process: a dry run
takes seconds (measured 06.10.: 16-18 s, if the launcher plans to the end; 0,3-3 s on early abort), imports the launcher and
touches process state -- this must not block the editor's bars.

CACHE per (inventory, form, argv hash): the key is the sha256 over the parts of the request (inventory, form, targets, hash of the profile or of the
rendered profile text, model paths) AND over the state of the sources of the oracle (size + mtime of launcher.py, refusals.py, hw_fit.py,
topology.py, propose*.py of the planner tree): if the launcher changes or the live profile drifts (plan 4c), it is a different key.
Only ``ok`` answers are cached; a request that is already running holds back the next identical one (it then hits the cache).

This module knows neither HTTP nor files of the host except the sources of the planner tree for the cache key."""

from __future__ import annotations

import hashlib
import json
import os
import threading
from collections import OrderedDict
from typing import Any, Dict, List, Mapping, Optional, Sequence

from .profile_recompute import CouplingsService

HERE = os.path.dirname(os.path.abspath(__file__))
WORKER = os.path.join(os.path.dirname(HERE), "kartenplan_build", "oracle_worker.py")
#: a dry run to the end took 16-18 s; two runs (without force, then with force) and a slow host need headroom
#: A launcher dry run of 5..7 cards: measured 22.10. alone on the dev box, 27B 33-39 s, dual 48-60 s, NF 53-70 s (before the class-symmetric ownership search and the bounded P cut field
#: of 22.10. NF 6 cards took 253 s and 27B 6/7 cards more than 300 s).  The limit stays 300 s: it is the kill switch of a hung worker; ``RIGDASH_ORACLE_TIMEOUT_S`` overrides it.
TIMEOUT_S = float(os.environ.get("RIGDASH_ORACLE_TIMEOUT_S") or 300.0)
START_TIMEOUT_S = 180.0
CACHE_SIZE = 48
#: Memory frame of the child process.  MEASURED 06.10. (review AP-D): a full NF dry run on the reference rig needs at its peak
#: 1,75 GiB RSS (1789432 kB, 48 s); the unit has MemoryMax=2G and occupies ~0,4 GiB -- in the unit cgroup it would come to an OOM.  Hence a DEDICATED scope
#: (``systemd-run --scope``), 4 GiB headroom over the peak; it does not count against the unit.
ORACLE_SCOPE_MEMORY = "4G"
ORACLE_PREFIX = ("systemd-run", "--scope", "-q", "-p", "MemoryMax=" + ORACLE_SCOPE_MEMORY)


def default_prefix() -> List[str]:
    """The scope prefix, if ``systemd-run`` is present, otherwise empty (development box without systemd: child process without its own frame)."""
    import shutil
    exe = shutil.which("systemd-run")
    return [exe] + list(ORACLE_PREFIX[1:]) if exe else []
#: the sources that a verdict depends on (relative to ``<Baum>/flliper/srt/pdflip/``)
SOURCES = ("launcher.py", "refusals.py", "hw_fit.py", "topology.py", "propose.py", "propose_rules.py", "propose_oracle.py",
           "propose_dual.py", "dual_layout_plan.py", "propose_single.py", "propose_verdict.py", "card_identity.py", "model_profile.py", "profile_json.py",
           "host_link_tree.py")   # review 23.10. (3) P5: the tree prices the Form A spill and the launcher's extend term


def canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "surrogateescape")).hexdigest()


def sha256_file(path: str) -> Optional[str]:
    try:
        with open(path, "rb") as fh:
            return hashlib.sha256(fh.read()).hexdigest()
    except OSError:
        return None


class OracleService(CouplingsService):
    """Oracle-Worker + Cache (siehe Modulkopf).  ``ask(kind, req, parts)``: ``kind`` ``verdict`` | ``propose``."""

    def __init__(self, tree_python: Optional[str], python: Optional[str] = None, worker: str = WORKER, timeout_s: float = TIMEOUT_S,
                 start_timeout_s: float = START_TIMEOUT_S, cache_size: int = CACHE_SIZE, request_extra: Optional[Mapping[str, Any]] = None,
                 prefix: Optional[Sequence[str]] = None):
        super().__init__(tree_python, python=python, worker=worker, timeout_s=timeout_s, start_timeout_s=start_timeout_s, prefix=prefix)
        #: Fields that every request additionally carries (e.g. ``snapshots``: head snapshots for empty model mountpoints of a development box);
        #: they belong to the cache key
        self.request_extra: Dict[str, Any] = dict(request_extra or {})
        self.cache_size = int(cache_size)
        self._cache: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
        self._cache_lock = threading.Lock()
        self._flight = threading.Lock()
        self.hits = 0
        self.misses = 0

    # ------------------------------------------------------------------ Schluessel
    def stamp(self) -> List[List[Any]]:
        """Size and mtime of the sources of the oracle in the planner tree (``None`` = file missing): a different launcher is a different key."""
        out: List[List[Any]] = []
        base = os.path.join(self.tree_python or "", "flliper", "srt", "pdflip")
        for name in SOURCES:
            try:
                st = os.stat(os.path.join(base, name))
                out.append([name, st.st_size, st.st_mtime_ns])
            except OSError:
                out.append([name, None, None])
        return out

    def key(self, kind: str, parts: Mapping[str, Any]) -> str:
        return sha256_text(canonical({"kind": kind, "parts": parts, "extra": self.request_extra, "sources": self.stamp()}))

    # ------------------------------------------------------------------ Cache
    def _get(self, key: str) -> Optional[Dict[str, Any]]:
        with self._cache_lock:
            hit = self._cache.get(key)
            if hit is not None:
                self._cache.move_to_end(key)
                self.hits += 1
                return json.loads(json.dumps(hit))
        return None

    def _put(self, key: str, res: Dict[str, Any]) -> None:
        with self._cache_lock:
            self._cache[key] = json.loads(json.dumps(res, default=str))
            self._cache.move_to_end(key)
            while len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)

    def cache_info(self) -> Dict[str, int]:
        with self._cache_lock:
            return {"entries": len(self._cache), "treffer": self.hits, "fehlgriffe": self.misses, "groesse": self.cache_size}

    # ------------------------------------------------------------------ Anfrage
    def ask(self, kind: str, req: Mapping[str, Any], parts: Mapping[str, Any]) -> Dict[str, Any]:
        """Reply from the worker (from the cache, if key and sources match); ``cached`` and ``cache_key`` (16 chars) are included.
        An error from the worker comes as ``{"ok": False, "error": ...}`` and is not cached."""
        if kind not in ("verdict", "propose"):
            return {"ok": False, "error": "unknown oracle request %r" % (kind,)}
        key = self.key(kind, parts)
        hit = self._get(key)
        if hit is not None:
            return dict(hit, cached=True, cache_key=key[:16])
        with self._flight:
            hit = self._get(key)                    # the request ahead of us may have just computed it
            if hit is not None:
                return dict(hit, cached=True, cache_key=key[:16])
            with self._cache_lock:
                self.misses += 1
            body = dict(self.request_extra)
            body.update(req)
            body["what"] = kind
            res = self.request(body)
            if res.get("ok"):
                self._put(key, res)
            return dict(res, cached=False, cache_key=key[:16])
