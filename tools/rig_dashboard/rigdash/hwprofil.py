"""Measure and show hardware profile (task 950, profile editor S2): routes and JSON, no UI.

Two routes in the rig dashboard (rig edition only, LAN only):

  GET  /api/hwprofil          the current hardware profile ``flliper.hardware/1`` (pure view of the existing
                              measurement sources, starts nothing), plus window status, last measurement, gpuq cards
  POST /api/hwprofil/measure  {"cards": [<NVML index>, ...]}  books a gpuq window and measures inside it
  POST /api/hwprofil/cancel   returns a still-waiting window
  POST /api/hwprofil/recapture  "recapture" (AP-A): reads NVML again and replaces the stored profile; no GPU window, even in release
  GET  /api/hwprofil/issue    issue text "hardware profile": a markdown block for copying (secrets and host paths redacted)

Stored (AP-A, profile planner plan 06.10.): on first call on a machine ``hardware_profile.capture`` writes the profile to
``FLLIPER_HARDWARE_PROFILE`` (default ``/var/lib/flliper/hardware.json``; same for rig and release).  The response of GET /api/hwprofil
also carries ``persist`` (state, age, deviation from the alive cards).  Without a path (``persist_path`` empty, tests) nothing is written.

The measurement runs ONLY in a booked gpuq window (rig rule): the route itself books via the gpuq HTTP-API,
owner ``profil-editor``, only the cards to be measured, 15 min (task 1006, see WINDOW), without not_before.

  * If the window is not ``running`` (``pending``), the route returns the window status and does NOT measure.  The
    booking stays in the queue; pressing the button again for the same cards picks it up again (no
    background poller, only the open page asks; KEINE-CRONS).
  * If the window is running, the route first checks the cards (gpuq ``used_mib`` comes from nvidia-smi: the service locks
    nothing) and then starts the measurement run: a child process ``python -m flliper.srt.rigmon.card_probe --run`` with exactly
    the selected cards (same path as ``ProbeJobStore``: the dashboard process never gets a CUDA context).
  * After the measurement (also after error or timeout) the route IMMEDIATELY returns the window.

The window is exclusive (no ``mib``): a rate measurement alongside foreign load measures the foreign load too.  Whoever
deliberately wants to book a share specifies ``mib`` in the body.

This process stays stdlib-only and without CUDA: ``hardware_profile.py`` of the planner tree is loaded by file path
(like ``kartenplan_gate``), NOT via ``import flliper``.  Tokens of the gpuq booking never leave the process (not in
the JSON response); the booking is also stored in ``<state-dir>/hwprofil_window.json``, so that a restart can
return an orphaned window.
"""

from __future__ import annotations

import importlib.util
import inspect
import json
import os
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from . import kartenplan_catalog as CAT
from . import names as N
from . import redact

OWNER = "profil-editor"
#: Item 1006: the measurement run now covers all compute formats per card (int8, NVFP4 W4A8 via JIT, Marlin) AND the
#: BAR1 stretch per pair (three child processes, extension, byte proof, six directed pairs).  Warm (JIT cache there)
#: about 4-5 min, with cold JIT translation of the W4A8 kernel 8-12 min: 10 min were too tight for that, 15 min carry the
#: cold run (child process cap CHILD_CAP_S, BAR1 step within it at most 300 s).
WINDOW = "15m"
PURPOSE = "Measure hardware profile (profile editor S2)"
#: gpuq: from how much occupied memory a card counts as occupied (~500 MiB).
BUSY_MIB = 500
#: Upper bound for the child process (15 min window minus safety margin); shorter if the window ends earlier.
CHILD_CAP_S = 840.0
#: Less remaining time than this: do not start anymore, return the window (one warm run takes ~3 min alone for the cards).
MIN_LEFT_S = 180.0
#: Safety margin between child process end and window end.
END_MARGIN_S = 25.0
#: A running window that stayed unused this long is returned on the next page load.
IDLE_RELEASE_S = 180.0
#: The profile is a view that reads files; here only against sustained fire on the open side.
VIEW_TTL_S = 4.0

#: Release output (order 1984): the hardware profile is only DISPLAYED; measuring books a gpuq window of the rig and stays closed
RELEASE_NO_MEASURE = ("Measuring hardware needs gpuq (the window plan of the rig: it books a card window and starts a measuring run) and is locked in the release edition. The hardware profile is only displayed here.")
RELEASE_NO_GPUQ = "gpuq does not exist in the release edition (measuring hardware is locked there)"

#: Where the profile is stored (env overrides; the module in the tree carries the same names, here they apply even without the module)
PERSIST_ENV = "FLLIPER_HARDWARE_PROFILE"
DEFAULT_PERSIST = "/var/lib/flliper/hardware.json"

#: State of the storage -> plain text for the page
PERSIST_LABELS = {
    "erst_erfasst": "saved at the first start",
    "neu_erfasst": "captured anew and saved",
    "vorhanden": "saved, matches the cards",
    "abweichend": "saved, DEVIATES from the cards (file unchanged; Capture again replaces it)",
    "nur_gespeichert": "NVML reports nothing: the saved profile applies",
    "no_cards": "no card reported, nothing saved",
    "nicht_schreibbar": "Saving failed",
}

MODULE_REL = os.path.join("flliper", "srt", "rigmon", "hardware_profile.py")
#: Planner trees in which ``hardware_profile.py`` is searched for (KARTENPLAN_TREE as with the card planner)
TREE_CANDIDATES = (
    "/opt/rigdash/kartenplan/current/python",
)


def default_persist_path(env: Optional[dict] = None) -> str:
    """The storage location of the hardware profile for the service: ``$FLLIPER_HARDWARE_PROFILE`` or ``/var/lib/flliper/hardware.json``."""
    return (os.environ if env is None else env).get(PERSIST_ENV) or DEFAULT_PERSIST


def datasheet_provider(mod) -> Callable[[dict], dict]:
    """Datasheet search for ``hardware_profile.build``: SM number from ``pdflip/hw_sim.py`` (via the profile module), nominal bandwidth and
    catalog card from ``kartenplan_catalog``.  Both count as "datasheet"; a measured value stands in the profile before it."""
    sm = getattr(mod, "hw_sim_datasheet", None)

    def provider(row: dict) -> dict:
        out: Dict[str, Any] = {}
        if sm is not None:
            out.update(sm(row) or {})
        out.update(CAT.datasheet_of(row))
        return out

    return provider


# ---------------------------------------------------------------------------------------------------------- Issue-Text
_SRC_SHORT = {"gemessen": "meas.", "NVML": "NVML", "Datasheet": "datasheet", "geschätzt": "est.", "nicht gemessen": "not measured"}


def _md(x) -> str:
    """A value in a Markdown table cell: no line break, no dash."""
    return str("" if x is None else x).replace("|", "/").replace("\n", " ").replace("\r", " ").strip()


def _cell(n, digits: int = 1) -> str:
    """Value node ``{v, src, unit}`` -> ``62.7 TFLOPS (gem.)``; without value ``nicht gemessen``."""
    if not isinstance(n, dict) or n.get("v") is None:
        return "not measured"
    v = n["v"]
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        txt = str(v)
    else:
        txt = "%d" % round(v) if digits == 0 else "%.*f" % (digits, v)
    unit = (" " + n["unit"]) if n.get("unit") else ""
    return "%s%s (%s)" % (txt, unit, _SRC_SHORT.get(n.get("src"), n.get("src") or "?"))


def _utc(ts) -> str:
    return time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(ts)) if isinstance(ts, (int, float)) else "unknown"


def _tree_rev(tree: Optional[str]) -> Optional[str]:
    """The revision of a staged tree (``.../releases/<sha>/python``), otherwise ``None`` (never guessed from the path)."""
    tail = (tree or "").split("/releases/", 1)
    seg = tail[1].split("/", 1)[0] if len(tail) == 2 else ""
    return seg if 7 <= len(seg) <= 40 and all(ch in "0123456789abcdef" for ch in seg) else None


def _short_name(name) -> str:
    """Kartenname ohne Herstellerzusatz ("NVIDIA GeForce RTX 5090" -> "RTX 5090")."""
    n = str(name or "")
    for pre in ("NVIDIA GeForce ", "NVIDIA "):
        if n.startswith(pre):
            return n[len(pre):]
    return n


def _is_sha(x) -> bool:
    x = str(x or "").strip().lower()
    return 7 <= len(x) <= 40 and all(ch in "0123456789abcdef" for ch in x)


def _git_head(tree: Optional[str]) -> Optional[str]:
    """``HEAD`` of the git tree that ``tree`` is (``/opt/flliper/src`` or its ``python`` subfolder); otherwise ``None``.  A ``tree``
    in a foreign repository does not count (the root must be ``tree`` itself or ``tree/..`` named ``python``)."""
    if not tree or not os.path.isdir(tree):
        return None
    try:
        r = subprocess.run(["git", "-C", tree, "rev-parse", "--show-toplevel", "HEAD"], capture_output=True, text=True, timeout=5,
                           env=dict(os.environ, GIT_OPTIONAL_LOCKS="0"))
    except (OSError, subprocess.SubprocessError):
        return None
    out = (r.stdout or "").split()
    if r.returncode != 0 or len(out) != 2 or not _is_sha(out[1]):
        return None
    real, top = os.path.realpath(tree), os.path.realpath(out[0])
    return out[1] if real in (top, os.path.join(top, "python")) else None


def version_facts(doc: dict, versions: Optional[dict] = None, environ: Optional[dict] = None) -> dict:
    """The version specs that an issue text names (hardware profile AND run report read the same ones): image (``FLLIPER_IMAGE_TAG``),
    tree revision, driver, CUDA/torch of the measuring process and dashboard version.  The revision comes in order from: a passed-in
    ``tree_rev``; a staged tree path ``.../releases/<sha>/python``; ``git rev-parse HEAD`` of the tree (release image: ``/opt/flliper/src``);
    the image ENV ``FLLIPER_REVISION`` (or ``_27B`` / ``_NF`` per ``STAND``, expected revision of the entrypoint); ``FLLIPER_BUILD_COMMIT``.  The origin
    stands in ``tree_rev_src``.  The build defaults ``FLLIPER_BUILD_COMMIT=unknown`` and ``FLLIPER_IMAGE_TAG=local/flliper:dev`` (Dockerfile) are
    NO evidence: revision ``None`` resp. ``image_default`` = True.  What is not evidenced is ``None`` (the texts then write "unverified"); never guessed."""
    versions = versions or {}
    env = os.environ if environ is None else environ
    rev, src = None, None
    if versions.get("tree_rev"):
        rev, src = versions["tree_rev"], "passed"
    elif _tree_rev(versions.get("tree")):
        rev, src = _tree_rev(versions.get("tree")), "tree path releases/<sha>"
    else:
        g = _git_head(versions.get("tree")) if versions.get("tree") else None
        if g:
            rev, src = g, "git HEAD of the tree"
        else:
            stand = str(env.get("STAND") or "").lower()
            # F0-F: the image ENV of the revision under either product prefix (names.env_variants: FLLIPER_<X> <-> FLLIPER_<X>)
            name, val = None, None
            for k in (("FLLIPER_REVISION_%s" % stand.upper()) if stand in ("27b", "nf") else None, "FLLIPER_REVISION"):
                for cand in (N.env_variants(k) if k else ()):
                    if _is_sha(env.get(cand)):
                        name, val = cand, str(env[cand]).strip().lower()
                        break
                if name:
                    break
            if name:
                rev, src = val, "Image-ENV %s" % name
            elif _is_sha(env.get("FLLIPER_BUILD_COMMIT")):
                rev, src = str(env["FLLIPER_BUILD_COMMIT"]).strip().lower(), "Image-ENV FLLIPER_BUILD_COMMIT"
    image = env.get("FLLIPER_IMAGE_TAG") or versions.get("image") or None
    image_default = image == "local/flliper:dev"
    return {"image": image, "image_default": image_default, "tree_rev": rev or None, "tree_rev_src": src,
            "driver": doc.get("driver") or None, "cuda": doc.get("cuda") or None, "torch": doc.get("torch") or None,
            "rigdash": versions.get("rigdash") or None}


def version_image_text(vf: dict) -> str:
    """The image cell: the tag with origin, the Dockerfile default as "unverified (Default)", without indication as before."""
    if vf.get("image_default"):
        return "unverified (default %s, not set at build)" % vf["image"]
    return vf.get("image") or "unverified (FLLIPER_IMAGE_TAG not set)"


def version_tree_text(vf: dict) -> str:
    """The tree cell: revision with origin, otherwise "unverified"."""
    if vf.get("tree_rev"):
        src = vf.get("tree_rev_src") or ""
        return "%s (%s)" % (vf["tree_rev"], src) if src.startswith(("git", "Image-ENV")) else vf["tree_rev"]     # Path/passed: the value speaks for itself
    return "unverified"


def issue_short(doc: dict, *, persist: Optional[dict] = None, level: int = 3) -> str:
    """Hardware profile in SHORT FORM as a markdown block for the run report: one row per card (name, cc, SM count, VRAM, PCIe, memory bandwidth
    with origin).  Same cell building blocks as ``issue_text``; the long form (clock, measurement rates, catalog provenance) is there.  Redacted."""
    cards = doc.get("cards") or []
    h = "#" * level
    cap = (persist or {}).get("captured_at")
    L: List[str] = ["%s Hardware profile (short form)" % h, ""]
    pid = str(doc.get("id") or "")
    L.append("Profile `%s`, %s; %d card(s). The long form (clock, measured rates, catalog origin) is in the issue text of the Hardware section."
             % (_md(pid[:19] if pid else "unverified"), _utc(cap) + " saved" if cap else "live view, not saved", len(cards)))
    L.append("")
    L.append("| Ord | NVML | Name | cc | SM count | VRAM | PCIe max. | Memory bandwidth |")
    L.append("|---|---|---|---|---|---|---|---|")
    for c in cards:
        pc = c.get("pcie") or {}
        gen, wd = (pc.get("max_gen") or {}).get("v"), (pc.get("max_width") or {}).get("v")
        g = c.get("mem_gbs") or {}
        bw = g.get("read") if (g.get("read") or {}).get("v") is not None else (g.get("nominal") if (g.get("nominal") or {}).get("v") is not None else g.get("nameplate"))
        L.append("| %s | %s | %s | %s | %s | %s | %s | %s |" % tuple(_md(x) for x in (
            c.get("ord"), c.get("nvml_index"), _short_name(c.get("name")), ".".join(str(x) for x in (c.get("cc") or [])) or "?",
            _cell(c.get("sm_count"), 0), _cell(c.get("vram_total_mib"), 0),
            ("Gen%s x%s" % (gen, wd)) if gen is not None and wd is not None else "not measured", _cell(bw, 0))))
    if not cards:
        L.append("| | | no card reported | | | | | |")
    if doc.get("measure_needed"):
        L.append("")
        L.append("The profile is incomplete: measured values are missing.")
    return redact.text_for_issue("\n".join(L)) + "\n"


#: The UUID of a card is NEVER in the issue text: it identifies exactly this card and its machine (rework decision 06.10.: it was so far only used by the
#: Secret heuristic removed from ``redact`` when it looked like one; now always, so text and table say the same thing).  The measurements order NVML index,
#: Ord and the PCI bus address to.
UUID_REDACTED = "<redacted>"


def issue_text(doc: dict, *, persist: Optional[dict] = None, versions: Optional[dict] = None, now: Optional[float] = None) -> str:
    """The issue text "hardware profile" (GitHub markdown): NVML identity, sizes, cc, SM, clock, measurement rates (where available),
    driver/image/tree.  Secrets and host paths are removed (``redact.text_for_issue``).  A value without measurement stands as
    "not measured", a value without known version as "unverified"."""
    versions = versions or {}
    cards = doc.get("cards") or []
    now = time.time() if now is None else now
    vf = version_facts(doc, versions)
    L: List[str] = []
    L.append("## Hardware profile (`%s`)" % _md(doc.get("schema") or "flliper.hardware/1"))
    L.append("")
    L.append("| Item | Value |")
    L.append("|---|---|")
    pid = str(doc.get("id") or "")
    L.append("| Profile ID | `%s` |" % _md(pid[:19] if pid else "unverified"))
    cap = ((persist or {}).get("captured_at"))
    L.append("| Captured | %s |" % (_utc(cap) + " (saved)" if cap else _utc(doc.get("created")) + " (live view, not saved)"))
    L.append("| Driver | %s |" % _md(doc.get("driver") or "unverified"))
    L.append("| CUDA / torch (measuring process) | %s / %s |" % (_md(doc.get("cuda") or "unverified"), _md(doc.get("torch") or "unverified")))
    L.append("| Image | %s |" % _md(version_image_text(vf)))
    L.append("| Tree | %s |" % _md(version_tree_text(vf)))
    L.append("| Dashboard | %s |" % _md(versions.get("rigdash") or "unverified"))
    L.append("| Cards | %d |" % len(cards))
    L.append("")
    L.append("### Cards (NVML identity)")
    L.append("")
    L.append("| Ord | NVML | Name | Class | cc | SM count | VRAM | BAR1 | PCIe max. | SM clock max. | Memory clock max. | Bus width | Power limit | PCI bus | UUID |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for c in cards:
        pc = c.get("pcie") or {}
        gen, wd = (pc.get("max_gen") or {}).get("v"), (pc.get("max_width") or {}).get("v")
        ck = c.get("clocks") or {}
        L.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % tuple(_md(x) for x in (
            c.get("ord"), c.get("nvml_index"), _short_name(c.get("name")), c.get("class_key"),
            ".".join(str(x) for x in (c.get("cc") or [])) or "?", _cell(c.get("sm_count"), 0), _cell(c.get("vram_total_mib"), 0),
            _cell(c.get("bar1_total_mib"), 0), ("Gen%s x%s" % (gen, wd)) if gen is not None and wd is not None else "not measured",
            _cell(ck.get("sm_max_mhz"), 0), _cell(ck.get("mem_max_mhz"), 0), _cell(c.get("mem_bus_bits"), 0),
            _cell((c.get("power") or {}).get("limit_w"), 0), c.get("pci_bus_id") or "unverified", UUID_REDACTED if c.get("uuid") else "unverified")))
    L.append("")
    L.append("### Memory and compute")
    L.append("")
    L.append("| Value | " + " | ".join("Card %s (NVML %s)" % (_md(c.get("ord")), _md(c.get("nvml_index"))) for c in cards) + " |")
    L.append("|---|" + "---|" * len(cards))

    def row(label, f):
        L.append("| %s | %s |" % (_md(label), " | ".join(_md(f(c)) for c in cards)))

    row("Memory read", lambda c: _cell((c.get("mem_gbs") or {}).get("read"), 0))
    row("Memory copy (D2D)", lambda c: _cell((c.get("mem_gbs") or {}).get("copy"), 0))
    row("Memory GEMV (decode)", lambda c: _cell((c.get("mem_gbs") or {}).get("gemv"), 0))
    row("Peak from NVML (bus width x clock)", lambda c: _cell((c.get("mem_gbs") or {}).get("nameplate"), 0))
    row("Nominal bandwidth (catalog)", lambda c: _cell((c.get("mem_gbs") or {}).get("nominal"), 0))
    for f in doc.get("formats") or []:
        row(f.get("label") or f.get("key"), lambda c, k=f.get("key"): _cell((c.get("compute") or {}).get(k), 1))
    row("Host -> card (H2D)", lambda c: _cell((c.get("h2d") or {}).get("gbs"), 1))
    row("Card -> host (D2H)", lambda c: _cell((c.get("d2h") or {}).get("gbs"), 1))
    cat = [c for c in cards if c.get("catalog")]
    if cat:
        L.append("")
        L.append("### Catalog card and origin of the datasheet values")
        L.append("")
        for c in cards:
            k = c.get("catalog")
            if not k:
                L.append("- Card %s: no catalog entry" % _md(c.get("ord")))
                continue
            of = k.get("origin_fields") or {}
            extra = "; nominal bandwidth: %s" % _md(of.get("mem_bw")) if of.get("mem_bw") and of.get("mem_bw") != k.get("origin") else ""
            L.append("- Card %s: %s, origin: %s%s" % (_md(c.get("ord")), _md(k.get("label")), _md(k.get("origin")), extra))
    meas = [lk for lk in (doc.get("links") or []) if (lk.get("gbs") or {}).get("src") == "gemessen" and lk.get("transport") != "bar1"]
    if meas:
        L.append("")
        L.append("### Card to card (measured)")
        L.append("")
        L.append("| From | To | Path | Bandwidth |")
        L.append("|---|---|---|---|")
        for lk in meas:
            L.append("| %s | %s | %s | %s |" % (_md(lk.get("src")), _md(lk.get("dst")), _md(lk.get("transport_label") or lk.get("transport")), _md(_cell(lk.get("gbs"), 2))))
    L.append("")
    L.append("### Origin of the values")
    L.append("")
    L.append("meas. = measuring run on this card, NVML = read from the driver, datasheet = manufacturer value from the catalog (not measured), est. = derived, not measured = no measurement available.")
    if doc.get("measure_needed"):
        L.append("")
        L.append("The profile is incomplete: measured values are missing (Measure hardware profile).")
    notes = ((doc.get("sources") or {}).get("nvml") or {}).get("issues") or []
    if notes:
        L.append("")
        for n in notes:      # one row per hint: a secret in a hint only takes that row along
            L.append("- NVML note: " + _md(n))
    return redact.text_for_issue("\n".join(L)) + "\n"


class GpuqUnavailable(RuntimeError):
    """The gpuq service does not respond: named, never guessed."""


def _find_tree(explicit: Optional[str]) -> Optional[str]:
    """An explicitly named tree counts alone (if the file is missing in it: no tree, no silent fallback path)."""
    if explicit:
        return explicit if os.path.isfile(os.path.join(explicit, MODULE_REL)) else None
    for t in (os.environ.get("HWPROFIL_TREE"), os.environ.get("KARTENPLAN_TREE"), *TREE_CANDIDATES):
        if t and os.path.isfile(os.path.join(t, MODULE_REL)):
            return t
    return None


def _load_module(tree_python: str):
    path = os.path.join(tree_python, MODULE_REL)
    name = "rd_hardware_profile"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def urllib_http(method: str, url: str, body: Optional[dict] = None, headers: Optional[dict] = None,
                timeout: float = 10.0) -> Tuple[int, Any]:
    """(status, parsed JSON).  Network error -> GpuqUnavailable; HTTP errors deliver their status and ``detail``."""
    data = json.dumps(body).encode() if body is not None else None
    h = {"content-type": "application/json"} if data is not None else {}
    h.update(headers or {})
    req = urllib.request.Request(url, data=data, headers=h, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw, status = r.read(), r.status
    except urllib.error.HTTPError as e:
        raw, status = e.read(), e.code
    except (urllib.error.URLError, OSError) as e:
        raise GpuqUnavailable("gpuq not reachable (%s): %s" % (url, e))
    try:
        return status, json.loads(raw.decode() or "null")
    except ValueError:
        return status, {"detail": raw.decode(errors="replace")[:300]}


def _window_view(b: Optional[dict]) -> Optional[dict]:
    """What the page sees from the window.  Without token."""
    if not b:
        return None
    return {
        "id": b.get("id"),
        "state": b.get("state"),
        "cards": b.get("cards"),
        "start": (b.get("start") or {}).get("local"),
        "end": (b.get("end") or {}).get("local"),
        "seconds_left": b.get("seconds_left"),
        "note": b.get("note") or "",
        "plan_revision": b.get("plan_revision"),
        "moved": b.get("moved"),
    }


class HwProfile:
    def __init__(self, *, gpuq: str = os.environ.get("FLLIPER_GPUQ_URL", "http://127.0.0.1:8770"), tree: Optional[str] = None, measure_tree: Optional[str] = None,
                 python: Optional[str] = None, prefix: Sequence[str] = (), cache_dir: Optional[str] = None,
                 state_dir: Optional[str] = None, http: Optional[Callable] = None, runner: Optional[Callable] = None,
                 clock: Callable[[], float] = time.time, synchronous: bool = False, edition: str = "rig",
                 persist_path: Optional[str] = None, versions: Optional[Callable[[], dict]] = None):
        self.gpuq = gpuq.rstrip("/")
        self.tree = _find_tree(tree)
        self.measure_tree = measure_tree or self.tree
        self.python = python
        self.prefix = list(prefix)
        self.cache_dir = cache_dir
        self.http = http or urllib_http
        self.runner = runner
        self.clock = clock
        self.synchronous = synchronous
        self.edition = edition
        #: storage location of the profile; without a spec only the env variable applies, otherwise nothing is written (tests)
        self.persist_path = persist_path if persist_path is not None else os.environ.get(PERSIST_ENV) or None
        self.versions = versions
        self._mod = None
        self._lock = threading.Lock()
        self._booking: Optional[dict] = None     # {id, token, cards, booked_at, running_since}
        self._job: dict = {"state": "idle"}
        self._view_cache: Optional[Tuple[float, dict, Optional[dict]]] = None
        self._state_file = os.path.join(state_dir, "hwprofil_window.json") if state_dir else None
        self._release_orphan()

    # ------------------------------------------------------------------ Modul
    def _module(self):
        if self._mod is None:
            if not self.tree:
                raise RuntimeError(
                    "no planner tree with flliper/srt/rigmon/hardware_profile.py found (--hw-tree, HWPROFIL_TREE or KARTENPLAN_TREE; to stage: deploy/stage_hwprofil.sh)")
            self._mod = _load_module(self.tree)
        return self._mod

    # ------------------------------------------------------------------ gpuq
    def _gq(self, method: str, path: str, body: Optional[dict] = None, token: Optional[str] = None) -> Tuple[int, Any]:
        headers = {"X-Gpuq-Token": token} if token else None
        return self.http(method, self.gpuq + path, body, headers)

    def gpuq_cards(self) -> dict:
        """The cards of the window plan (index = NVML index).  Never an error to the outside: ``reachable`` says it.
        Release output: gpuq is not addressed at all."""
        if self.edition == "release":
            return {"reachable": False, "error": RELEASE_NO_GPUQ, "cards": []}
        try:
            st, js = self._gq("GET", "/api/v1/cards")
        except GpuqUnavailable as e:
            return {"reachable": False, "error": str(e), "cards": []}
        if st != 200 or not isinstance(js, list):
            return {"reachable": False, "error": "gpuq /cards: HTTP %s" % st, "cards": []}
        return {"reachable": True, "cards": [
            {k: c.get(k) for k in ("index", "name", "short_name", "total_mib", "used_mib", "free_mib", "busy")} for c in js]}

    def _fetch_booking(self, b: dict) -> Optional[dict]:
        st, js = self._gq("GET", "/api/v1/bookings/%s" % b["id"])
        return js if st == 200 and isinstance(js, dict) else None

    # ------------------------------------------------------------------ Orphaned booking
    def _persist(self):
        if not self._state_file:
            return
        try:
            if self._booking:
                os.makedirs(os.path.dirname(self._state_file), exist_ok=True)
                with open(self._state_file, "w") as fh:
                    json.dump({k: self._booking[k] for k in ("id", "token", "cards")}, fh)
            elif os.path.exists(self._state_file):
                os.unlink(self._state_file)
        except OSError:
            pass

    def _release_orphan(self):
        """Restart: a booking held by the old process is returned (otherwise it would block for 10 min)."""
        if not self._state_file or not os.path.exists(self._state_file):
            return
        try:
            with open(self._state_file) as fh:
                old = json.load(fh)
            self._gq("DELETE", "/api/v1/bookings/%s?reason=neustart" % old["id"], token=old.get("token"))
        except (OSError, ValueError, KeyError, GpuqUnavailable):
            pass
        try:
            os.unlink(self._state_file)
        except OSError:
            pass

    def _release(self, reason: str) -> None:
        b = self._booking
        if not b:
            return
        try:
            self._gq("DELETE", "/api/v1/bookings/%s?reason=%s" % (b["id"], reason), token=b.get("token"))
        except GpuqUnavailable:
            pass
        self._booking = None
        self._persist()

    # ------------------------------------------------------------------ Lesen
    def get(self) -> dict:
        now = self.clock()
        try:
            mod = self._module()
        except Exception as e:
            return {"ok": False, "error": str(e), "gpuq": self.gpuq_cards(), "job": dict(self._job)}
        with self._lock:
            hit = self._view_cache
            if hit and now - hit[0] < VIEW_TTL_S and self._job.get("state") != "running":
                prof, persist = hit[1], hit[2]
            else:
                prof, persist = self._assemble(mod)
                self._view_cache = (now, prof, persist)
        window = None
        with self._lock:
            b = self._booking
        if b:
            try:
                live = self._fetch_booking(b)
            except GpuqUnavailable:
                live = None
            window = _window_view(live) or {"id": b["id"], "state": "unbekannt", "cards": b["cards"]}
            self._housekeeping(b, live, now)
        return {"ok": True, "profile": prof, "problems": mod.validate(prof), "window": window,
                "job": self._job_view(), "gpuq": self.gpuq_cards(), "owner": OWNER, "window_len": WINDOW,
                "persist": persist or {"enabled": False}}

    # ------------------------------------------------------------------ Speichern (AP-A)
    def _build(self, mod) -> dict:
        """The live profile; the datasheet search only reaches a module whose ``build`` it knows (an older tree does not)."""
        kw: Dict[str, Any] = {"cache_dir": self.cache_dir}
        try:
            if "datasheet" in inspect.signature(mod.build).parameters:
                kw["datasheet"] = datasheet_provider(mod)
        except (TypeError, ValueError):
            pass
        return mod.build(**kw)

    def _can_persist(self, mod) -> bool:
        return bool(self.persist_path) and hasattr(mod, "capture")

    def _persist_view(self, res: dict) -> dict:
        """What the page sees of the memory state (no path: the location is up to the operator, the page only shows the state)."""
        p = res.get("persisted") or {}
        st = res.get("state")
        return {"enabled": True, "state": st, "label": PERSIST_LABELS.get(st, st),
                "captured_at": (p.get("capture") or {}).get("at"), "reason": (p.get("capture") or {}).get("reason"),
                "id": p.get("id"), "drift": res.get("drift"), "error": res.get("error"),
                "from_persisted": st == "nur_gespeichert",
                "file": os.path.basename(self.persist_path or "")}

    def _assemble(self, mod) -> Tuple[dict, Optional[dict]]:
        """Profile + memory state.  Without path or without ``capture`` in the module: the live profile, nothing written."""
        live = self._build(mod)
        if not self._can_persist(mod):
            return live, None
        res = mod.capture(self.persist_path, live=live, now=self.clock())
        return res["show"], self._persist_view(res)

    def recapture(self) -> dict:
        """"Re-capture": re-read NVML and replace the stored profile.  No GPU window, in both outputs."""
        try:
            mod = self._module()
        except Exception as e:  # noqa: BLE001
            return {"ok": False, "error": str(e)}
        if not self._can_persist(mod):
            return {"ok": False, "error": "Saving is not set up (no storage location: env %s) or the profile module of the tree cannot do it" % PERSIST_ENV}
        with self._lock:
            live = self._build(mod)
            res = mod.capture(self.persist_path, live=live, force=True, now=self.clock())
            self._view_cache = None
        ok = res["state"] == "neu_erfasst"
        return {"ok": ok, "persist": self._persist_view(res), "error": None if ok else (res.get("error") or res["state"])}

    # ------------------------------------------------------------------ Issue-Text
    def issue(self) -> dict:
        """The issue text "hardware profile" (markdown, redacted) from the profile that ``get`` shows."""
        got = self.get()
        if not got.get("ok"):
            return {"ok": False, "error": got.get("error") or "no profile"}
        v = dict(self.versions() or {}) if self.versions else {}
        v.setdefault("tree", self.tree)
        return {"ok": True, "format": "markdown", "text": issue_text(got["profile"], persist=got.get("persist"), versions=v, now=self.clock())}

    def issue_parts(self) -> dict:
        """Building blocks for the run report of the profile editor: the hardware profile block in short form and the version specs (``version_facts``)."""
        got = self.get()
        if not got.get("ok"):
            return {"ok": False, "error": got.get("error") or "no profile"}
        v = dict(self.versions() or {}) if self.versions else {}
        v.setdefault("tree", os.path.realpath(self.tree) if self.tree else None)     # ``current`` -> ``releases/<sha>``: this is how the tree names its revision
        return {"ok": True, "short": issue_short(got["profile"], persist=got.get("persist")), "versions": version_facts(got["profile"], v),
                "profile_id": got["profile"].get("id")}

    def _housekeeping(self, b: dict, live: Optional[dict], now: float) -> None:
        """A finished or expired window leaves memory; an unused running one goes back."""
        state = (live or {}).get("state")
        if self._job.get("state") == "running":
            return
        with self._lock:
            if state in ("over", "released", "cancelled", "unplannable"):
                self._booking = None
                self._persist()
                return
            if state == "running":
                b.setdefault("running_since", now)
                if now - b["running_since"] > IDLE_RELEASE_S:
                    self._release("ungenutzt")
                    self._job = dict(self._job, note="Window returned unused (no button press within %d s)" % IDLE_RELEASE_S)

    def _job_view(self) -> dict:
        j = dict(self._job)
        j.pop("result", None)
        return j

    # ------------------------------------------------------------------ Messen
    def measure(self, req: dict) -> dict:
        """Result: ``action`` = messung_gestartet | wartet | abgelehnt | laeuft_bereits."""
        if self.edition == "release":
            raise ValueError(RELEASE_NO_MEASURE)
        cards = req.get("cards")
        if (not isinstance(cards, list) or not cards or not all(isinstance(c, int) and not isinstance(c, bool) for c in cards)
                or len(set(cards)) != len(cards)):
            raise ValueError("cards must be a non-empty list of distinct NVML indices, e.g. [0, 1, 2]")
        mib = req.get("mib")
        if mib is not None and not (isinstance(mib, (int, str)) and not isinstance(mib, bool)):
            raise ValueError("mib: number or text such as \"8g\"")
        mod = self._module()
        known = self.gpuq_cards()
        if not known["reachable"]:
            return {"ok": False, "action": "abgelehnt", "error": known["error"]}
        have = {c["index"] for c in known["cards"]}
        bad = [c for c in cards if c not in have]
        if bad:
            raise ValueError("unknown card(s) %s; gpuq knows %s" % (bad, sorted(have)))
        with self._lock:
            if self._job.get("state") == "running":
                return {"ok": False, "action": "laeuft_bereits", "job": self._job_view(), "window": None}
            b = self._booking
        # an old window for other cards goes back before a new one is booked
        if b and sorted(b["cards"]) != sorted(cards):
            with self._lock:
                self._release("andere_karten")
            b = None
        if b is None:
            body = {"owner": OWNER, "purpose": PURPOSE, "cards": sorted(cards), "duration": WINDOW}
            if mib is not None:
                body["mib"] = mib
            st, js = self._gq("POST", "/api/v1/bookings", body)
            if st != 200 or not isinstance(js, dict) or not js.get("id"):
                detail = (js or {}).get("detail") if isinstance(js, dict) else None
                return {"ok": False, "action": "abgelehnt", "error": "gpuq booking refused (HTTP %s): %s" % (st, detail)}
            b = {"id": js["id"], "token": js.get("token"), "cards": sorted(cards), "booked_at": self.clock()}
            with self._lock:
                self._booking = b
                self._persist()
            live = js
        else:
            live = self._fetch_booking(b)
            if live is None:
                with self._lock:
                    self._booking = None
                    self._persist()
                return {"ok": False, "action": "abgelehnt", "error": "the booking %s is no longer known to the window plan; please press again" % b["id"]}
        state = live.get("state")
        window = _window_view(live)
        if state == "pending":
            return {"ok": True, "action": "wartet", "window": window,
                    "message": "Window is waiting (%s). Nothing measured. Press again as soon as it runs." % (live.get("note") or "in the queue")}
        if state != "running":
            with self._lock:
                self._booking = None
                self._persist()
            return {"ok": False, "action": "abgelehnt", "window": window,
                    "error": "Window %s is %s: %s" % (b["id"], state, live.get("note") or "")}
        left = live.get("seconds_left")
        if left is not None and left < MIN_LEFT_S:
            with self._lock:
                self._release("zu_kurz")
            return {"ok": False, "action": "abgelehnt", "window": window,
                    "error": "Window has only %.0f s left; window returned, please book again" % left}
        # crosscheck (nvidia-smi via gpuq): the service does not lock anything
        used = {c["index"]: c.get("used_mib") for c in self.gpuq_cards()["cards"]}
        busy = {i: used.get(i) for i in cards if (used.get(i) or 0) >= BUSY_MIB}
        if busy:
            with self._lock:
                self._release("karte_belegt")
            return {"ok": False, "action": "abgelehnt", "window": window,
                    "error": "Card(s) occupied despite the window (used_mib %s): window returned, nothing measured" % busy}
        timeout = CHILD_CAP_S if left is None else max(30.0, min(CHILD_CAP_S, left - END_MARGIN_S))
        with self._lock:
            b["running_since"] = b.get("running_since") or self.clock()
            self._job = {"state": "running", "cards": sorted(cards), "started": self.clock(), "timeout_s": timeout}
        if self.synchronous:
            self._run(mod, sorted(cards), timeout)
        else:
            threading.Thread(target=self._run, args=(mod, sorted(cards), timeout), daemon=True).start()
        return {"ok": True, "action": "messung_gestartet", "window": window, "job": self._job_view()}

    def _run(self, mod, cards: List[int], timeout: float) -> None:
        job: Dict[str, Any] = {"cards": cards, "started": self._job.get("started")}
        try:
            res = mod.run_measurement(cards, python=self.python, prefix=self.prefix, timeout_s=timeout,
                                      pythonpath=self.measure_tree, runner=self.runner)
            nvml = mod.read_nvml()[0]
            job.update(state="ok" if res.get("ok") else "error", rc=res.get("rc"), seconds=res.get("seconds"),
                       line=mod.duration_line(res, nvml), warnings=res.get("warnings") or [],
                       error=None if res.get("ok") else (res.get("stderr_tail") or "Measuring run without result"))
        except Exception as e:  # noqa: BLE001 -- every failure must release the window and be reported
            job.update(state="error", error="%s: %s" % (type(e).__name__, e))
        finally:
            with self._lock:
                self._release("fertig")
                self._view_cache = None
                job["finished"] = self.clock()
                self._job = job
            if job.get("state") == "ok" and self.persist_path and hasattr(mod, "capture"):
                try:   # an explicit measurement is a re-capture: the stored profile carries the new rates
                    self.recapture()
                except Exception:  # noqa: BLE001 -- saving must never hide the result of the measurement
                    pass

    # ------------------------------------------------------------------ Return
    def cancel(self) -> dict:
        if self.edition == "release":
            return {"ok": False, "error": RELEASE_NO_MEASURE}
        with self._lock:
            if self._job.get("state") == "running":
                return {"ok": False, "error": "Measurement is running; the window is returned by itself after the run"}
            had = self._booking is not None
            self._release("abgebrochen")
        return {"ok": True, "released": had}
