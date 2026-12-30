"""pd-v100: the V100 prefill group's supervisor on the host.

It starts both stage processes itself (their command lines from a spec), so the pids it ends are ITS OWN children -- never a pattern, never a
foreign pid. Rank 0 asks with kill.<stage> (json: the stage's exact pid; formhp_pdv100_adopt.kill_path); a stage that dies by itself counts
the same. Then:

  1. the stage named is ended: SIGTERM, after TERM_WAIT_S SIGKILL; its death PROVEN: waitpid of the child returned and /proc/<pid> is gone;
  2. the other stage is ended the same way -- stage 2 maps stage 1's TM store (memfd) and follows its link: one of them alone cannot go on,
     and a restarted stage 1 would load the store a second time beside the old mapping;
  3. a death certificate per ended process: <root>/stage-dead-<stage>-<pid>.json (formhp_pdv100_adopt.stage_dead_path) -- only now rank 0
     frees a given-back job's rows that process might have written;
  4. both stages started again (the group is degraded until their heartbeats are fresh: rank 0 diverts nothing meanwhile).

At most RESTARTS_MAX restarts in RESTART_WINDOW_S: beyond that the group stays down (named, loud) -- D prefills everything. SIGTERM / SIGINT
to the supervisor ends both stages (proven, certified) and the supervisor.

  python -m flliper.srt.formhp_pdv100_waechter --spec <spec.json>
  spec: {"root": "<group mailbox>", "stages": {"s1": {"argv": [...], "env": {...}, "log": "<path>"}, "s2": {...}}}
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import time
from typing import Any, Callable, Dict, List, Optional

MARK = "PDV100-WAECHTER"
STAGES = ("s1", "s2")
TERM_WAIT_S = 15.0
RESTARTS_MAX = 5
RESTART_WINDOW_S = 3600.0
POLL_S = 0.5


def _now() -> float:
    return time.time()


class Waechter:
    def __init__(self, root: str, stages: Dict[str, Dict[str, Any]], log: Callable[[str], None] = print,
                 term_wait_s: float = TERM_WAIT_S, restarts_max: int = RESTARTS_MAX, restart_window_s: float = RESTART_WINDOW_S,
                 popen: Callable[..., Any] = subprocess.Popen):
        self.root, self.spec, self.log = root, stages, log
        self.term_wait_s, self.restarts_max, self.restart_window_s = float(term_wait_s), int(restarts_max), float(restart_window_s)
        self.popen = popen
        self.child: Dict[str, Any] = {}
        self.restarts: List[float] = []
        self.down = False
        os.makedirs(root, exist_ok=True)

    # -- the stages -------------------------------------------------------------------------------------------------------------------
    def start(self, role: str) -> int:
        sp = self.spec[role]
        env = dict(sp.get("env") or {})
        out = open(sp["log"], "ab") if sp.get("log") else subprocess.DEVNULL
        try:
            p = self.popen(list(sp["argv"]), env=env or None, stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                           start_new_session=True)
        finally:
            if out is not subprocess.DEVNULL:
                out.close()
        self.child[role] = p
        self._state()
        self.log(f"{MARK} {role} started: pid {p.pid}")
        return int(p.pid)

    def start_all(self) -> None:
        for r in STAGES:
            if r in self.spec and r not in self.child:
                self.start(r)

    def end(self, role: str, why: str) -> Optional[Dict[str, Any]]:
        """``role``'s process ended and its death PROVEN (the child reaped, /proc/<pid> gone) -> its certificate (written), None if there
        was no process."""
        p = self.child.pop(role, None)
        if p is None:
            return None
        pid = int(p.pid)
        how = "exited"
        if p.poll() is None:
            how = "term"
            try:
                os.kill(pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                p.wait(timeout=self.term_wait_s)
            except subprocess.TimeoutExpired:
                how = "kill"
                try:
                    os.kill(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                p.wait()
        rc = p.returncode
        t0 = _now()
        while os.path.exists(f"/proc/{pid}") and _now() - t0 < 10.0:   # reaped: the entry goes (a zombie only while unreaped)
            time.sleep(0.05)
        if os.path.exists(f"/proc/{pid}"):
            self.log(f"{MARK} {role} pid {pid}: /proc/{pid} still there after the wait -- NO certificate (rank 0 keeps the rows)")
            return None
        cert = {"stage": role, "pid": pid, "how": how, "rc": rc, "why": str(why)[:300], "t": round(_now(), 3)}
        self._certify(role, pid, cert)
        self.log(f"{MARK} {role} pid {pid} ended ({how}, rc {rc}): {why} -- death proven, certificate written")
        return cert

    def clean_generation(self, why: str) -> List[str]:
        """After both stages of a generation are certified dead: every job they had taken (running/) is named FAILED to rank 0 (it gives
        the request back at once; the rows go with the certificates), running/ emptied, and the generation's link, TM-store index, heartbeats
        and status removed -- a restarted stage 2 would otherwise attach the old link / the dead stage 1's store (it waits for these files).
        Jobs nobody took (jobs/) stay for the new generation. -> the rids named failed."""
        from flliper.srt import formhp_pdv100_adopt as AD

        failed: List[str] = []
        run = os.path.join(self.root, "running")
        for f in sorted(os.listdir(run)) if os.path.isdir(run) else []:
            path = os.path.join(run, f)
            if f.endswith(".json") or f.endswith(".json.claim"):
                try:
                    with open(path) as fh:
                        rid = str(json.load(fh).get("rid"))
                except (OSError, ValueError, AttributeError):
                    rid = ""
                if rid and rid not in failed:
                    try:
                        with open(AD.failure_path(self.root, rid, "s1"), "w") as fh:
                            fh.write(f"the group was restarted: {why}"[:300])
                        failed.append(rid)
                    except OSError:
                        pass
            try:
                os.unlink(path)
            except OSError:
                pass
        for name in ("link.blk", "tmstore.json", "alive.s1", "alive.s2", "status.s1.json", "status.s2.json"):
            try:
                os.unlink(os.path.join(self.root, name))
            except OSError:
                pass
        if failed:
            self.log(f"{MARK} the dead generation's jobs named failed to rank 0: {', '.join(failed)}")
        return failed

    def _certify(self, role: str, pid: int, cert: Dict[str, Any]) -> None:
        from flliper.srt import formhp_pdv100_adopt as AD

        p = AD.stage_dead_path(self.root, role, pid)
        with open(p + ".tmp", "w") as f:
            json.dump(cert, f)
        os.replace(p + ".tmp", p)

    def _state(self) -> None:
        body = {"pid": os.getpid(), "children": {r: int(p.pid) for r, p in self.child.items()}, "down": self.down,
                "restarts": len(self.restarts), "t": round(_now(), 3)}
        p = os.path.join(self.root, "waechter.json")
        try:
            with open(p + ".tmp", "w") as f:
                json.dump(body, f)
            os.replace(p + ".tmp", p)
        except OSError:
            pass

    # -- one round ----------------------------------------------------------------------------------------------------------------------
    def round(self) -> List[str]:
        """Kill requests and dead children -> the group ended (proven, certified) and restarted. -> what happened (lines)."""
        from flliper.srt import formhp_pdv100_adopt as AD

        said: List[str] = []
        cause = None
        for r in STAGES:
            kp = AD.kill_path(self.root, r)
            if not os.path.exists(kp):
                continue
            try:
                with open(kp) as f:
                    req = json.load(f)
                pid = int(req.get("pid"))
            except (OSError, ValueError, TypeError):
                req, pid = {}, -1
            p = self.child.get(r)
            if p is not None and int(p.pid) == pid:
                cause = cause or f"rank 0 asked to end {r} pid {pid}: {req.get('why', '')} (rid {req.get('rid', '')})"
            elif os.path.exists(AD.stage_dead_path(self.root, r, pid)):
                pass                                            # that process is certified already
            elif pid > 0 and not os.path.exists(f"/proc/{pid}"):
                # not a child of this supervisor (an older start), and no such process: its death is proven by its absence
                self._certify(r, pid, {"stage": r, "pid": pid, "how": "absent", "rc": None, "why": "no such process at the request",
                                       "t": round(_now(), 3)})
                said.append(f"{r} pid {pid}: no such process -- certified absent")
            else:
                said.append(f"{r} pid {pid}: not a child of this supervisor and alive -- NOT ended (never a foreign pid), request kept")
                self.log(f"{MARK} kill request for {r} pid {pid}: not my child and alive -- NOT ended, rank 0 keeps its rows; named")
                continue
            try:
                os.unlink(kp)
            except OSError:
                pass
        for r, p in list(self.child.items()):
            if p.poll() is not None and cause is None:
                cause = f"{r} pid {p.pid} exited by itself (rc {p.returncode})"
        if cause is None:
            return said
        said.append(cause)
        self.log(f"{MARK} the group goes down: {cause}")
        for r in STAGES:                                        # the named one first, then the other (store + link: one cannot go on alone)
            if r in self.child:
                self.end(r, cause)
        self.clean_generation(cause)
        t = _now()
        self.restarts = [x for x in self.restarts if t - x < self.restart_window_s] + [t]
        if len(self.restarts) > self.restarts_max:
            self.down = True
            self._state()
            msg = (f"{len(self.restarts)} restarts in {self.restart_window_s:.0f} s -- the group stays DOWN (D prefills everything); "
                   f"a human looks")
            self.log(f"{MARK} {msg}")
            said.append(msg)
            return said
        self.start_all()
        said.append("restarted")
        return said

    def stop(self, why: str = "the supervisor stops") -> None:
        for r in STAGES:
            if r in self.child:
                self.end(r, why)
        self._state()

    def serve(self, stop_flag: Callable[[], bool]) -> None:
        self.start_all()
        while not stop_flag():
            if not self.down:
                self.round()
            time.sleep(POLL_S)
        self.stop()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    a = ap.parse_args(argv)
    with open(a.spec) as f:
        spec = json.load(f)
    stopping = {"v": False}

    def on_sig(_s, _f):
        stopping["v"] = True

    signal.signal(signal.SIGTERM, on_sig)
    signal.signal(signal.SIGINT, on_sig)
    w = Waechter(spec["root"], spec["stages"], log=lambda s: print(time.strftime("%H:%M:%SZ", time.gmtime()), s, flush=True))
    w.serve(lambda: stopping["v"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
