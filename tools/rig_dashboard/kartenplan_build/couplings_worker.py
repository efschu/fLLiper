"""Profile editor S4b (task 1432): long-lived worker for the coupling engine.

Runs as a CHILD PROCESS of the dashboard with the Python of the flliper env (``PYTHONPATH=<Baum>/python``, ``CUDA_VISIBLE_DEVICES=``).
One JSON line per request on stdin, one JSON line response on stdout (``{"id": .., "ok": .., "result" | "error": ..}``), until stdin
closes.  Why long-lived: importing ``flliper.srt.planner`` costs seconds, and the editor calls again after every input (debounced ~300 ms);
a child process per call (like ``runner.py``) would make every input pay for the import start.

The worker touches no GPU, no launcher, no network and no file except for the import."""

from __future__ import annotations

import json
import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")


def topology(req: dict) -> dict:
    """Item 1984 (C): ``{"what": "topology", "n": N}`` -> ``plan_topology(N)`` in der flliper-Umgebung dieses Kindprozesses.

    ``topology.plan_topology`` importiert fuer N != 3 ``pdflip.weight_exchange_region`` (flliper): im Dashboard-Prozess (ohne flliper) geht das nicht,
    hier schon.  Antwort: ``{"ok": True, "refused": None}`` (durchgelassen) oder ``{"ok": True, "refused": "<Text der TopologyRefused>"}``;
    ein Import- oder Rechenfehler ist ``{"ok": False, "error": ...}`` (der Aufrufer nennt ihn in der Notiz, es ist keine Ablehnung)."""
    try:
        from flliper.srt.pdflip import topology as TP
        TP.plan_topology(int(req["n"]))
    except Exception as exc:  # noqa: BLE001 -- TopologyRefused is the only refusal, everything else a named error
        if type(exc).__name__ == "TopologyRefused":
            return {"ok": True, "refused": str(exc)}
        return {"ok": False, "error": "%s: %s" % (type(exc).__name__, exc)}
    return {"ok": True, "refused": None}


def main() -> int:
    try:
        from flliper.srt.planner import profile_couplings as PC
        boot_error = None
    except ImportError as exc:
        PC = None
        boot_error = "profile_couplings.py is missing in the planner tree (%s)" % exc
    out = sys.stdout
    # the worker is also ready without profile_couplings: the topology does not need it, and a missing module reports every coupling request itself
    out.write(json.dumps({"id": 0, "ok": True, "ready": True, "error": boot_error}) + "\n")
    out.flush()
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        rid = None
        try:
            req = json.loads(line)
            rid = req.pop("id", None)
            if req.get("what") == "topology":
                res = topology(req)
            else:
                res = PC.run(req) if PC is not None else {"ok": False, "error": boot_error}
        except Exception as exc:  # noqa: BLE001 -- an error does not end the worker
            res = {"ok": False, "error": "%s: %s" % (type(exc).__name__, exc)}
        res = dict(res, id=rid)
        out.write(json.dumps(res, default=str) + "\n")
        out.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
