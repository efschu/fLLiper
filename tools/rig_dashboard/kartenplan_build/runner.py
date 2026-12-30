"""Card planner (item 510): planner functions as pure function calls, WITHOUT GPU, WITHOUT launcher process.

Runs as a CHILD PROCESS of the dashboard with the Python of the flliper env
(``PYTHONPATH=<Baum>/python``, ``CUDA_VISIBLE_DEVICES=``), reads a JSON request from stdin and writes
a JSON response to stdout.  Why a child process and not in the dashboard process: the dashboard service
runs with the system Python without torch (MemoryMax=1G); the flliper import pulls in torch.  The call itself is
the same as in test/registered/unit/pdflip/hw_generic_rig_plan_fingerprint_1002.py: import modules,
call functions with a synthetic card inventory.

This script NEVER starts the launcher (``python -m flliper.srt.pdflip.launcher``) and never calls ``launcher.main``.
It touches no shared-memory folder, no Docker, no port.

Operations
  version    Which tree, which functions are there.
  gate       Card inventory against the planner's gate (card_identity, topology): arch, number, order,
             calibration class, topology.  Response: the ORIGINAL messages of the planner functions.
  rederive   Recompute D-/P-budgets with ``launcher.budgets_from_dc`` from the recorded inputs.
  couplings  Profile editor S4a (task 1431): couplings C1-C4 (``flliper.srt.planner.profile_couplings.run``);
             request {what, hardware, model, settings | server_args, ...}.  If the module is missing in the tree, the response says so.
"""

from __future__ import annotations

import json
import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")


def _cards(L, rows):
    out = []
    for r in rows:
        kw = dict(nvml_index=int(r["nvml_index"]), uuid=r["uuid"], name=r["name"], total_mib=int(r["total_mib"]),
                  reserved_mib=int(r.get("reserved_mib") or 0))
        if r.get("cc"):
            kw["cc"] = tuple(r["cc"])
        try:
            out.append(L.Card(**kw))
        except TypeError:          # Tree without cc field (27B line before item 260)
            kw.pop("cc", None)
            out.append(L.Card(**kw))
    return out


def op_version(req):
    from flliper.srt.pdflip import launcher as L
    info = {"launcher": os.path.relpath(L.__file__, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(L.__file__)))))
            if False else L.__file__, "has_budgets_from_dc": hasattr(L, "budgets_from_dc")}
    try:
        from flliper.srt.pdflip import card_identity  # noqa: F401
        info["card_identity"] = True
    except ImportError:
        info["card_identity"] = False
    try:
        from flliper.srt.pdflip import topology  # noqa: F401
        info["topology"] = True
    except ImportError:
        info["topology"] = False
    return info


def op_gate(req):
    """Gate of the planner (same function as in the dashboard process, here with the real package import)."""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "rigdash"))
    import kartenplan_gate as G
    from flliper.srt.pdflip import card_identity as CI
    from flliper.srt.pdflip import topology as TP

    return G.gate(CI, TP, req["cards"])


def op_rederive(req):
    """``rows``: per budget row {label, ordinal, card, inputs{...}, expected_mib}.  Same function as the launcher."""
    from flliper.srt.pdflip import launcher as L

    out = []
    for row in req["rows"]:
        cards = _cards(L, row["cards"])
        dc = {c.uuid: int(v) for c, v in zip(cards, row["dormant_other"])}
        lines = []
        kw = dict(overshoot_mib=row.get("overshoot"), overshoot_provenance=row.get("overshoot_prov", ""),
                  user_reserve_by_card={c.uuid: int(v) for c, v in zip(cards, row.get("user_reserve") or [0] * len(cards))},
                  dormant_growth_mib=row.get("growth"), dormant_growth_provenance=row.get("growth_prov", ""),
                  charge_driver_carve=bool(row.get("charge_carve")), driver_carve_min_total_mib=int(row.get("carve_min_total") or 0),
                  awake_rest_mib=row.get("awake_rest"), awake_rest_provenance=row.get("awake_rest_prov", ""),
                  booked_rest_mib=row.get("booked_rest"), booked_rest_provenance=row.get("booked_rest_prov", ""),
                  l15_mib=row.get("l15"))
        import inspect
        sig = inspect.signature(L.budgets_from_dc).parameters
        dropped = []
        for k in list(kw):
            if k not in sig:                      # revision older than the parameter: only omit if the value changes nothing
                v = kw.pop(k)
                if v not in (None, "", False, 0) and not (isinstance(v, (list, tuple)) and not any(v)) \
                        and not (isinstance(v, dict) and not any(v.values())):
                    dropped.append(k)
        try:
            if dropped:
                raise TypeError("Revision does not know parameter %s (input would be effective)" % ",".join(dropped))
            got = L.budgets_from_dc(cards, dc, lines.append, row["label"], **kw)
            err = None
        except Exception as exc:  # noqa: BLE001 - planner refusal is passed on named
            got, err = None, "%s: %s" % (type(exc).__name__, exc)
        out.append({"id": row.get("id"), "label": row["label"], "got_mib": got, "expected_mib": row.get("expected_mib"),
                    "error": err, "lines": [ln for ln in lines if ln.startswith("budget ")]})
    return out


def op_couplings(req):
    """Profile editor S4a: pure functions from ``planner/profile_couplings.py`` of the tree (no launcher, no GPU)."""
    try:
        from flliper.srt.planner import profile_couplings as PC
    except ImportError as exc:
        return {"ok": False, "error": "profile_couplings.py is missing in the planner tree (%s)" % exc}
    return PC.run(req)


OPS = {"version": op_version, "gate": op_gate, "rederive": op_rederive, "couplings": op_couplings}


def main() -> int:
    req = json.load(sys.stdin)
    fn = OPS.get(req.get("op"))
    if fn is None:
        json.dump({"ok": False, "error": "unbekannte Operation %r" % req.get("op")}, sys.stdout)
        return 2
    try:
        res = fn(req)
    except Exception as exc:  # noqa: BLE001
        import traceback
        json.dump({"ok": False, "error": "%s: %s" % (type(exc).__name__, exc), "trace": traceback.format_exc()[-1500:]}, sys.stdout)
        return 1
    json.dump({"ok": True, "result": res}, sys.stdout, default=str)
    return 0


if __name__ == "__main__":
    sys.exit(main())
