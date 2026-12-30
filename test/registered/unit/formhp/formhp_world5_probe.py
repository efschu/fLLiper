"""Five-process stand-in world of Form B (not a test module): CPU, gloo, ``CUDA_VISIBLE_DEVICES=""``.

Ranks 0-2 run under interpreter A (the host and two 3080-like peers), ranks 3-4 under interpreter B (the V100-like ranks), each rank one REAL process of the kit
``formhp_detach_proc_kit.rank_main`` (a real GroupCoordinator as the TP group, the real detach agreement over it, the real single-rank twin, the real board / heartbeat /
``serve_detached_peer``; only the peer's flag loop is a fake). With A = the server image's torch 2.11 and B = the V100 venv's torch 2.10 this is the world a V100 that becomes a
member of the Form B rank world would have to live in (rank_role host,worker,worker,worker,worker): every boot-time agreement of the detach is a gloo collective.

Command line (the rig, two interpreters; the throwaway container mounts the clone venv read-only, nothing is touched on a card):
  python formhp_world5_probe.py <python A> <python B> <tree python dir> <kit dir> [scenario]
"""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import tempfile
import time

WORLD = 5


def run(py_a: str, py_b: str, tree: str, kit_dir: str, scenario: str = "shutdown", timeout_s: float = 240.0) -> dict:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    out = tempfile.mkdtemp(prefix="w5out-")
    shm = tempfile.mkdtemp(prefix="w5shm-")
    code = ("import sys; sys.path.insert(0, %r); sys.path.insert(0, %r); import formhp_detach_proc_kit as k; k.rank_main(%%d, %d, %d, %r, %r, %r)"
            % (kit_dir, tree, WORLD, port, scenario, out, shm))
    procs = []
    for r in range(WORLD):
        env = {"PATH": "/usr/bin:/bin", "HOME": "/root", "CUDA_VISIBLE_DEVICES": "", "FLLIPER_FORMHP": "1", "FLLIPER_FORMHP_PEER_DETACH": "1", "FLLIPER_FORMHP_SHM_DIR": shm}
        procs.append(subprocess.Popen([py_a if r < 3 else py_b, "-I", "-c", code % r], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True))
    t0 = time.time()
    for p in procs:
        try:
            p.wait(max(1.0, timeout_s - (time.time() - t0)))
        except subprocess.TimeoutExpired:
            p.kill()
    res = {}
    for r in range(WORLD):
        f = os.path.join(out, f"rank{r}.json")
        res[r] = json.load(open(f)) if os.path.exists(f) else {"missing": True, "log": (procs[r].stdout.read() or "")[-1500:]}
        res[r]["rc"] = procs[r].returncode
    return res


if __name__ == "__main__":
    py_a, py_b, tree, kit = sys.argv[1:5]
    res = run(py_a, py_b, tree, kit, sys.argv[5] if len(sys.argv) > 5 else "shutdown")
    keys = ("rc", "detach", "refused", "exception", "stop_reason", "peer_error", "collapsed", "tp_world_after", "peer_states_final", "peer_reasons", "missing")
    for r in sorted(res):
        print(r, "py", "A" if r < 3 else "B", {k: res[r][k] for k in keys if k in res[r]})
