"""Profile editor S4b (order 1432): ``POST /api/profil/recompute`` — the service behind the bar.

The dashboard process computes nothing itself (no flliper import, MemoryMax=1G).  ``CouplingsService`` holds ONE long-lived child process
(``kartenplan_build/couplings_worker.py``, JSON lines over stdin/stdout) with the Python of the flliper env, starts it on the first request
(never in the background), restarts it after death or timeout and answers every error with ``{"ok": False, "error": ...}``.

``build_request`` builds the request to ``planner/profile_couplings.run`` from the server profile (``flliper.server/1``), the hardware profile and the model profile.
The caller (server.py) fetches hardware and model profile from the existing services
(``hwprofil.get``, ``modellprofil.estimate``); this module knows neither HTTP nor files of the host."""

from __future__ import annotations

import json
import os
import select
import shlex
import subprocess
import sys
import threading
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence

from . import names as N

HERE = os.path.dirname(os.path.abspath(__file__))
WORKER = os.path.join(os.path.dirname(HERE), "kartenplan_build", "couplings_worker.py")
DEFAULT_PYTHON = os.environ.get("RIGDASH_COUPLINGS_PYTHON") or (os.environ.get("FLLIPER_RIG_ROOT", "/srv/flliper") + "/htsglang-gpu/.venv/bin/python")
#: a request waits at most this long for the worker (the start imports flliper.srt.planner)
TIMEOUT_S = 60.0
START_TIMEOUT_S = 120.0
#: Operations that the editor may request
WHAT = ("bars", "phase_bars", "compute", "move", "chunk", "context")
#: Group rows of the profile: ``--extra-p/-d`` carry flags of the group, ``--env-p/-d`` its env (AP-H2: bars per phase)
GROUP_EXTRA = {"--extra-p": "P", "--extra-d": "D"}
GROUP_ENV = {"--env-p": "P", "--env-d": "D"}


class RecomputeError(ValueError):
    """A request that is already unusable before the worker (400)."""


def args_of(doc: Mapping[str, Any]) -> Dict[str, str]:
    """Flag -> last value from ``doc["args"]`` (like ``profile_json.args_dict``; local here, so the service gets by without the planner tree)."""
    out: Dict[str, str] = {}
    for e in (doc.get("args") or []):
        if isinstance(e, Mapping) and "flag" in e:
            v = e.get("values") or []
            out[str(e["flag"])] = " ".join(str(x) for x in v) if v else ""
    return out


def _entry_text(e: Mapping[str, Any]) -> str:
    """The text of an argument entry as it stood in the profile (``flag=value`` for ``eq``, otherwise ``flag value...``)."""
    vals = [str(v) for v in (e.get("values") or [])]
    if e.get("eq") and vals:
        return str(e["flag"]) + "=" + vals[0]
    return " ".join([str(e["flag"])] + vals)


def group_texts(doc: Mapping[str, Any]) -> Dict[str, str]:
    """``--extra-p`` / ``--extra-d`` / ``--env-p`` / ``--env-d`` -> text.  Two representations occur: the value stands in ``values``
    (profile with launcher specs) or -- imported without specs -- as its own entry afterward (the whole text then stands in ``flag``)."""
    args = [e for e in (doc.get("args") or []) if isinstance(e, Mapping)]
    out: Dict[str, str] = {}
    i = 0
    while i < len(args):
        e = args[i]
        f = e.get("flag")
        if f in GROUP_EXTRA or f in GROUP_ENV:
            text = " ".join(str(v) for v in (e.get("values") or []))
            if not text and i + 1 < len(args) and "flag" in args[i + 1] and (" " in str(args[i + 1]["flag"]) or "=" in str(args[i + 1]["flag"])):
                text = _entry_text(args[i + 1])
                i += 1
            if text:
                out[str(f)] = text
        i += 1
    return out


def scoped_args(text: str) -> Dict[str, str]:
    """Flags of an ``--extra-p/-d`` text: flag -> value (several values with spaces, ``--flag=value`` and ``--flag value`` both)."""
    try:
        toks = shlex.split(text)
    except ValueError:
        toks = text.split()
    out: Dict[str, str] = {}
    cur: Optional[str] = None
    vals: List[str] = []

    def flush() -> None:
        if cur is not None:
            out[cur] = " ".join(vals)

    for t in toks:
        if t.startswith("--"):
            flush()
            if "=" in t:
                cur, v = t.split("=", 1)
                vals = [v]
            else:
                cur, vals = t, []
        elif cur is not None:
            vals.append(t)
    flush()
    return out


def env_map(text: str) -> Dict[str, str]:
    """``A=1;B=2`` -> dict.  Keys come back in the RENAMED spelling (F0-F): a profile written before the rename carries ``<LEGACY>_X`` and the
    planner modules the dashboard feeds (``profile_couplings``) look up ``FLLIPER_X``; when both spellings stand in one text, the renamed one wins."""
    out: Dict[str, str] = {}
    for item in str(text).split(";"):
        if "=" in item:
            k, v = item.split("=", 1)
            k = k.strip()
            c = N.canonical_env_name(k)
            if c != k:
                out.setdefault(c, v.strip())
            else:
                out[k] = v.strip()
    return out


def phase_inputs(doc: Mapping[str, Any]) -> Dict[str, Any]:
    """Group rows of a profile for ``what=phase_bars``: ``phase_args`` and ``phase_env`` per ``P``/``D`` and the bare tokens."""
    gt = group_texts(doc)
    pa = {ph: scoped_args(gt.get(f, "")) for f, ph in GROUP_EXTRA.items()}
    pe = {ph: env_map(gt.get(f, "")) for f, ph in GROUP_ENV.items()}
    tokens = [str(e["token"]) for e in (doc.get("args") or []) if isinstance(e, Mapping) and "token" in e]
    return {"phase_args": pa, "phase_env": pe, "tokens": tokens}


def draft_path_of(doc: Mapping[str, Any], body: Optional[Mapping[str, Any]] = None) -> Optional[str]:
    """The profile's draft directory: body, ``--dflash-draft-path``, ``--speculative-draft-model-path`` (group rows), ``PROFILE_DRAFT``."""
    if body and body.get("draft_path"):
        return str(body["draft_path"])
    a = args_of(doc)
    if a.get("--dflash-draft-path"):
        return a["--dflash-draft-path"]
    pi = phase_inputs(doc)
    for ph in ("D", "P"):
        v = pi["phase_args"][ph].get("--speculative-draft-model-path")
        if v:
            return v
    if a.get("--speculative-draft-model-path"):
        return a["--speculative-draft-model-path"]
    for v in (doc.get("vars") or []):
        if isinstance(v, Mapping) and v.get("name") == "PROFILE_DRAFT" and v.get("value"):
            return str(v["value"])
    return None


def build_request(body: Mapping[str, Any], *, hardware: Mapping[str, Any], model: Mapping[str, Any]) -> Dict[str, Any]:
    """Request to ``profile_couplings.run`` from the body of the route."""
    what = str(body.get("what") or "bars")
    if what not in WHAT:
        raise RecomputeError("what must be one of %s" % ", ".join(WHAT))
    doc = body.get("doc", {})
    if not isinstance(doc, dict):
        raise RecomputeError("doc must be a JSON object")
    settings = body.get("settings", {})
    phases = body.get("phases")
    if not isinstance(settings, dict) or (phases is not None and not isinstance(phases, dict)):
        raise RecomputeError("settings and phases must be JSON objects")
    req: Dict[str, Any] = {"what": what, "hardware": hardware, "model": model, "settings": settings, "server_args": args_of(doc)}
    if phases:
        req["phases"] = phases
    for k in ("src", "dst", "n", "new_chunk_tokens"):
        if k in body:
            req[k] = body[k]
    if what == "phase_bars":
        req.update(phase_inputs(doc))
        if body.get("form"):
            req["form"] = str(body["form"])
    return req


class CouplingsService:
    """A long-lived worker, one request after another (lock)."""

    def __init__(self, tree_python: Optional[str], python: Optional[str] = None, worker: str = WORKER,
                 timeout_s: float = TIMEOUT_S, start_timeout_s: float = START_TIMEOUT_S, prefix: Optional[Sequence[str]] = None):
        self.tree_python = tree_python
        #: command prefix of the child process (e.g. ``systemd-run --scope -q -p MemoryMax=4G``: own cgroup frame outside the unit);
        #: if the child process with prefix does not start immediately (no systemd-run / no D-Bus), it runs once without it (``prefix_fallback``)
        self.prefix: List[str] = list(prefix or [])
        self.prefix_fallback = False
        self.python = python or DEFAULT_PYTHON
        self.worker = worker
        self.timeout_s = timeout_s
        self.start_timeout_s = start_timeout_s
        self._lock = threading.Lock()
        self._proc: Optional[subprocess.Popen] = None
        self._buf = b""
        self._seq = 0
        self.starts = 0

    # ------------------------------------------------------------------ Prozess
    def _env(self) -> Dict[str, str]:
        return {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "PYTHONPATH": self.tree_python or "", "CUDA_VISIBLE_DEVICES": "",
                "HOME": os.environ.get("KARTENPLAN_RIG_HOME", "/root"), "PYTHONDONTWRITEBYTECODE": "1", "PYTHONWARNINGS": "ignore"}

    def _readline(self, timeout: float) -> Optional[str]:
        proc = self._proc
        deadline = time.time() + timeout
        while b"\n" not in self._buf:
            left = deadline - time.time()
            if left <= 0:
                return None
            r, _, _ = select.select([proc.stdout], [], [], min(left, 1.0))
            if r:
                chunk = os.read(proc.stdout.fileno(), 1 << 16)
                if not chunk:
                    return ""             # EOF: Worker tot
                self._buf += chunk
            elif proc.poll() is not None:
                return ""
        line, _, self._buf = self._buf.partition(b"\n")
        return line.decode("utf-8", "replace")

    def _stop(self) -> None:
        proc, self._proc, self._buf = self._proc, None, b""
        if proc is not None:
            try:
                proc.kill()
                proc.wait(timeout=5)
            except Exception:  # noqa: BLE001 -- schon tot
                pass

    def _ensure(self) -> Optional[str]:
        """Error text or ``None``, if the worker is ready."""
        if self._proc is not None and self._proc.poll() is None:
            return None
        self._stop()
        if not self.tree_python or not os.path.isdir(self.tree_python):
            return "no planner tree with planner/profile_couplings.py (KARTENPLAN_TREE or install_510.sh)"
        if not os.path.isfile(self.python):
            return "Python of the flliper environment is missing: %s (RIGDASH_COUPLINGS_PYTHON)" % self.python

        def spawn(cmd: List[str]) -> Optional[str]:
            try:
                self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                              env=self._env(), close_fds=True)
            except OSError:
                return ""                 # like EOF: the command (prefix) was not startable
            self.starts += 1
            return self._readline(self.start_timeout_s)

        line = spawn((([] if self.prefix_fallback else self.prefix)) + [self.python, self.worker])
        if line == "" and self.prefix and not self.prefix_fallback:
            # the prefix itself failed (not startable / EOF before the first word): once without it, with a note
            self._stop()
            self.prefix_fallback = True
            line = spawn([self.python, self.worker])
        if self._proc is None:
            return "Couplings worker does not start (command cannot be started)"
        if not line:
            self._stop()
            return "Couplings worker does not start (timeout or exited at once)"
        try:
            hello = json.loads(line)
        except ValueError:
            self._stop()
            return "Couplings worker answers without JSON"
        if not hello.get("ok"):
            self._stop()
            return str(hello.get("error") or "Couplings worker not ready")
        return None

    # ------------------------------------------------------------------ Anfrage
    def request(self, req: Mapping[str, Any]) -> Dict[str, Any]:
        with self._lock:
            err = self._ensure()
            if err:
                return {"ok": False, "error": err}
            self._seq += 1
            rid = self._seq
            try:
                self._proc.stdin.write((json.dumps(dict(req, id=rid), default=str) + "\n").encode("utf-8"))
                self._proc.stdin.flush()
            except (BrokenPipeError, OSError):
                self._stop()
                return {"ok": False, "error": "Couplings worker has exited (restarted at the next input)"}
            while True:
                line = self._readline(self.timeout_s)
                if line is None:
                    self._stop()
                    return {"ok": False, "error": "Couplings calculation not finished after %.0f s (worker restarted)" % self.timeout_s}
                if line == "":
                    self._stop()
                    return {"ok": False, "error": "Couplings worker died during the calculation"}
                try:
                    res = json.loads(line)
                except ValueError:
                    continue
                if res.get("id") == rid:
                    res.pop("id", None)
                    return res               # a delayed response to an earlier request is skipped

    def topology(self, n: int) -> Dict[str, Any]:
        """Item 1984 (C): ``topology.plan_topology(n)`` in the child process.  ``{"ok": True, "refused": None | "<Text>"}`` or ``{"ok": False, "error": ..}``
        (child not available or import error: that is not a rejection)."""
        res = self.request({"what": "topology", "n": int(n)})
        if res.get("ok"):
            return {"ok": True, "refused": res.get("refused")}
        return {"ok": False, "error": str(res.get("error") or "unknown error")}

    def close(self) -> None:
        with self._lock:
            self._stop()
