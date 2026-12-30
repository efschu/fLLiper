#!/usr/bin/env python3
"""Re-record ``fixtures/planer_release_1022/`` (review 23.10. (3) P1): the unchanged answers of a LOCAL rigdash server of THIS tree (release edition,
editor only, port 18893 -- never :8890) to ``planer-layouts`` and ``planer-plan`` for N = 1..7 x {27B INT8, 27B NVFP4, NF INT4} x every layout the page
offers (``possible``), cards RTX 3090 from the catalog.  Every ``plan_*`` is a real launcher dry run through the oracle child; only the start profile
document (``intern.startprofil.doc``) is cut out, as in the original recording.

One cell at a time (the dry runs are the memory cost).  Before every plan the host's MemAvailable is read (``ssh -n hypervisor``, read only) and the cell
waits while it is below ``--min-host-gib`` (default 15), the rule for this box.

    python3 tools/rig_dashboard/rigdash/tests/record_planer_release_1022.py [--out DIR] [--port 18893]
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
TREE = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
DASH = os.path.abspath(os.path.join(HERE, "..", ".."))
MODELS = ("qwen38-27b-int8", "qwen38-27b-nvfp4", "qwen38-nf-int4")
NS = (1, 2, 3, 4, 5, 6, 7)


def host_gib() -> float:
    try:
        out = subprocess.run(["ssh", "-n", "-o", "ConnectTimeout=5", "hypervisor", "awk '/MemAvailable/{print $2}' /proc/meminfo"],
                             capture_output=True, text=True, timeout=20).stdout.strip()
        return int(out) / 1048576.0
    except Exception:  # noqa: BLE001 - unknown host memory: wait like a low reading
        return 0.0


#: never through an environment proxy: the server is local
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def post(port: int, path: str, body: dict, timeout: float = 900.0) -> dict:
    req = urllib.request.Request("http://127.0.0.1:%d%s" % (port, path), data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with _OPENER.open(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "fixtures", "planer_release_1022"))
    ap.add_argument("--port", type=int, default=18893)
    ap.add_argument("--min-host-gib", type=float, default=15.0)
    a = ap.parse_args()
    state = tempfile.mkdtemp(prefix="rec1022-")
    env = dict(os.environ, RIGDASH_PROFIL_TREE=os.path.join(TREE, "python"), CUDA_VISIBLE_DEVICES="",
               RIGDASH_PROFILES_RELEASE_DIR=os.path.join(TREE, "docker", "flliper", "profiles_release"))
    srv = subprocess.Popen([sys.executable, "-m", "rigdash", "--host", "127.0.0.1", "--port", str(a.port), "--edition", "release", "--editor-only",
                            "--state-dir", state, "--profile-tree", os.path.join(TREE, "python")], cwd=DASH, env=env,
                           stdout=open(os.path.join(state, "server.log"), "w"), stderr=subprocess.STDOUT)
    try:
        for _ in range(120):
            try:
                _OPENER.open("http://127.0.0.1:%d/api/profil/planer-katalog" % a.port, timeout=5).read()   # editor-only: no /api/health
                break
            except Exception:  # noqa: BLE001
                time.sleep(1)
        else:
            print("server did not come up, log %s" % os.path.join(state, "server.log"))
            return 2
        for n in NS:
            for m in MODELS:
                cards = [{"card": "rtx3090-24", "count": n}]
                lay = post(a.port, "/api/profil/planer-layouts", {"model": m, "cards": cards})
                with open(os.path.join(a.out, "layouts_%d_%s.json" % (n, m)), "w") as fh:
                    json.dump(lay, fh, ensure_ascii=False, indent=1, sort_keys=True)
                    fh.write("\n")
                if n < 2:
                    continue
                for l in lay.get("layouts") or []:
                    if not l.get("possible"):
                        continue
                    while host_gib() < a.min_host_gib:
                        print("  host MemAvailable below %.0f GiB, waiting" % a.min_host_gib, flush=True)
                        time.sleep(60)
                    t0 = time.time()
                    plan = post(a.port, "/api/profil/planer-plan", {"model": m, "layout": l["id"], "cards": cards})
                    sp = (plan.get("intern") or {}).get("startprofil")
                    if isinstance(sp, dict) and "doc" in sp:
                        sp["doc"] = None
                    with open(os.path.join(a.out, "plan_%d_%s_%s.json" % (n, m, l["id"])), "w") as fh:
                        json.dump(plan, fh, ensure_ascii=False, indent=1, sort_keys=True)
                        fh.write("\n")
                    v = plan.get("verdikt") or {}
                    print("%d %s %s: %s %s (%.0f s)" % (n, m, l["id"], plan.get("status"), v.get("outcome"), time.time() - t0), flush=True)
    finally:
        srv.terminate()
        try:
            srv.wait(30)
        except Exception:  # noqa: BLE001
            srv.kill()
    return 0


if __name__ == "__main__":
    sys.exit(main())
