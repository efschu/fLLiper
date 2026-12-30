"""Start flags + ENV per model.

Source only IPC: state.json of the running or last boot per model (``current`` in the
State root, otherwise the newest ``kind=boot``):

  groups.{P,D}.launch  = {argv, env, env_base}   Launcher (env_base from 814c6657bb)
  launch.front         = {argv, env, env_base}   Launcher, from 814c6657bb
  launch.container     = {image, image_id, rev, profile, run: {argv, env, mounts, ...}}   Host (27B)

Here only shaping happens, nothing is read except these files: flags grouped by prefix,
ENV split into "set" and "base/image", secret values masked, P↔D compared.
``ver`` is a digest of what is shown -- the page only redraws when it changes.
"""

from __future__ import annotations
import os

import hashlib
import json
import shlex
from typing import Dict, List, Optional, Tuple

from . import names as N
from .features import last_boot

MODELS = (("27B", (os.environ.get("FLLIPER_RIG_ROOT", "/srv/flliper") + "/docker-acceptance/27b/state")), ("NF", (os.environ.get("FLLIPER_RIG_ROOT", "/srv/flliper") + "/docker-acceptance/nf/state")))
LAYERS = ("container", "front", "P", "D")
#: Prefix groups of the flags in this order; whatever fits none, is listed under "other"
FLAG_GROUPS = (("--pdflip-*", "--pdflip-"), ("--p-*", "--p-"), ("--d-*", "--d-"),
               ("--hicache*", "--hicache"), ("--speculative*", "--speculative"))
FLAG_REST = "other"
#: brought along by the image, even if the launcher lists them under env
IMAGE_BASE_KEYS = ("CUDA_HOME", "CUDA_VERSION", "CUDA_PATH", "CUDA_ROOT", "PATH", "LD_LIBRARY_PATH",
                   "PYTHONPATH", "HOME", "HOSTNAME", "LANG", "LC_ALL", "TERM", "SHLVL", "PWD", "OLDPWD",
                   "NVIDIA_VISIBLE_DEVICES", "NVIDIA_DRIVER_CAPABILITIES", "NVIDIA_REQUIRE_CUDA",
                   "NV_CUDA_CUDART_VERSION", "VIRTUAL_ENV")
MASK = "***"
#: Word fragments that indicate a secret anywhere; KEY/TOKEN only as the last fragment
#: (HF_TOKEN, ADMIN_API_KEY) -- otherwise --max-total-tokens or FLLIPER_..._KEY_SCHEME would be masked
_SECRET_PARTS = ("SECRET", "SECRETS", "PASS", "PASSWD", "PASSWORD", "PAT", "CREDENTIAL", "CREDENTIALS",
                 "APIKEY", "BEARER")
_SECRET_LAST = ("TOKEN", "KEY")


def is_secret_name(name: str) -> bool:
    """TOKEN|KEY|SECRET|PASS|PAT in the name, as a word piece (PAT not in PATH, TOKEN not in TOKENS)."""
    parts = [p for p in (name or "").upper().lstrip("-").replace("-", "_").split("_") if p]
    return bool(parts) and (any(p in _SECRET_PARTS for p in parts) or parts[-1] in _SECRET_LAST)


def _is_path_like(name: str, value: str) -> bool:
    """A path to a key file may stand, its content never (adminkey path ok)."""
    u = (name or "").upper()
    return (u.endswith(("FILE", "PATH", "DIR")) or u.endswith(("_FILE", "_PATH", "_DIR"))) \
        and str(value).startswith(("/", "./"))


def mask(name: str, value) -> str:
    v = "" if value is None else str(value)
    if v in ("", MASK, "<redacted>") or not is_secret_name(name) or _is_path_like(name, v):
        return v
    return MASK


def parse_argv(argv: List[str]) -> Tuple[List[str], List[dict]]:
    """(command, flags). A flag is a token with ``--``; ``--k=v`` and ``--k v [v ...]``;
    without a value it is a switch (value None). Order stays."""
    argv = [str(a) for a in (argv or [])]
    i, cmd, flags = 0, [], []
    while i < len(argv) and not argv[i].startswith("--"):
        cmd.append(argv[i])
        i += 1
    while i < len(argv):
        tok = argv[i]
        i += 1
        if not tok.startswith("--"):
            # a stray positional after the flags: keep it visible as its own row
            flags.append({"flag": tok, "value": None, "positional": True})
            continue
        name, eq, val = tok.partition("=")
        vals = [val] if eq else []
        while not eq and i < len(argv) and not argv[i].startswith("--"):
            vals.append(argv[i])
            i += 1
        value = None if not vals else (vals[0] if len(vals) == 1 else " ".join(vals))
        flags.append({"flag": name, "value": value})
    for f in flags:
        f["value"] = None if f["value"] is None else mask(f["flag"], f["value"])
        f["json"] = _pretty_json(f["value"])
        f["group"] = flag_group(f["flag"])
    return cmd, flags


def _pretty_json(v: Optional[str]) -> Optional[str]:
    if not v or v[0] not in "{[":
        return None
    try:
        return json.dumps(json.loads(v), indent=2, sort_keys=True, ensure_ascii=False)
    except ValueError:
        return None


def flag_group(flag: str) -> str:
    for name, pre in FLAG_GROUPS:
        if flag.startswith(N.marker_variants(pre)):      # F0-B: ``--<old>-x`` and ``--<new>-x`` are one group
            return name
    return FLAG_REST


def _grouped(flags: List[dict]) -> List[dict]:
    order = [n for n, _ in FLAG_GROUPS] + [FLAG_REST]
    out = []
    for g in order:
        rows = [f for f in flags if f["group"] == g]
        if rows:
            out.append({"group": g, "rows": rows})
    return out


def _env_split(env: Dict[str, str], env_base: Dict[str, str]) -> Tuple[List[list], List[list]]:
    """(set, base/image), both sorted, values masked."""
    setv, base = [], []
    for k, v in sorted((env or {}).items()):
        (base if k in IMAGE_BASE_KEYS else setv).append([k, mask(k, v)])
    for k, v in sorted((env_base or {}).items()):
        base.append([k, mask(k, v)])
    base.sort()
    return setv, base


def _flag_map(flags: List[dict]) -> Dict[str, str]:
    """Flag -> value for the comparison; a flag more than once = values joined with " | "."""
    m: Dict[str, str] = {}
    for f in flags:
        if f.get("positional"):
            continue
        v = "(Schalter)" if f["value"] is None else f["value"]
        m[f["flag"]] = v if f["flag"] not in m else m[f["flag"]] + " | " + v
    return m


def diff(a: Dict[str, str], b: Dict[str, str]) -> dict:
    """P↔D: equal (once), different, only left, only right -- sorted by key."""
    ks = sorted(set(a) | set(b))
    return {
        "same": [[k, a[k]] for k in ks if k in a and k in b and a[k] == b[k]],
        "differ": [[k, a[k], b[k]] for k in ks if k in a and k in b and a[k] != b[k]],
        "only_a": [[k, a[k]] for k in ks if k in a and k not in b],
        "only_b": [[k, b[k]] for k in ks if k in b and k not in a],
    }


def layer_view(launch: Optional[dict]) -> Optional[dict]:
    """One level (Front/P/D) out of {argv, env, env_base}."""
    if not launch:
        return None
    cmd, flags = parse_argv(launch.get("argv") or [])
    setv, base = _env_split(launch.get("env") or {}, launch.get("env_base") or {})
    argv_shown = cmd + [t for f in flags for t in ([f["flag"]] if f["value"] is None
                                                     else [f["flag"], f["value"]])]
    return {
        "cmd": " ".join(shlex.quote(c) for c in cmd),
        "flags": _grouped(flags),
        "n_flags": sum(1 for f in flags if not f.get("positional")),
        "env_set": setv,
        "env_base": base,
        "n_env": len(setv),
        "n_env_base": len(base),
        "argv_raw": " ".join(shlex.quote(t) for t in argv_shown),
        "env_raw": "\n".join("%s=%s" % (k, shlex.quote(v)) for k, v in setv),
        "has_env_base": "env_base" in launch,
        "_flagmap": _flag_map(flags),
        "_envmap": dict(setv),
    }


def container_view(c: Optional[dict]) -> Optional[dict]:
    """launch.container (host): head rows, docker-run env, mounts/devices, raw row."""
    if not c:
        return None
    run = c.get("run") or {}
    meta = [[k, c.get(k)] for k in ("image", "image_id", "rev", "line", "profile", "profile_path") if c.get(k)]
    for k in ("name", "gpus", "shm_size", "ipc", "network", "pid"):
        if run.get(k) not in (None, ""):
            meta.append(["run." + k, run.get(k)])
    for k in ("devices", "env_files", "cap_add", "security_opt", "extra"):
        if run.get(k):
            meta.append(["run." + k, ", ".join(str(x) for x in run[k])])
    for k, v in sorted((run.get("ulimits") or {}).items()):
        meta.append(["run.ulimit." + k, v])
    for k, v in sorted((run.get("cgroup") or {}).items()):
        meta.append(["run.cgroup." + k, v])
    mounts = [[m.get("src"), m.get("dst"), m.get("mode") or "", m.get("type") or ""] for m in (run.get("mounts") or [])
              if isinstance(m, dict)]
    setv = [[k, mask(k, v)] for k, v in sorted((run.get("env") or {}).items())]
    argv = [str(a) for a in (run.get("argv") or [])]
    # docker's own flags are single-dash too (-e K=V): mask the value after -e/--env by its key
    shown, i = [], 0
    while i < len(argv):
        t = argv[i]
        shown.append(t)
        if t in ("-e", "--env") and i + 1 < len(argv):
            k, eq, v = argv[i + 1].partition("=")
            shown.append(k + eq + (mask(k, v) if eq else ""))
            i += 1
        i += 1
    return {
        "meta": [[k, str(v)] for k, v in meta],
        "mounts": mounts,
        "env_set": setv,
        "env_base": [],
        "n_env": len(setv),
        "n_env_base": 0,
        "n_flags": len(meta) + len(mounts),
        "argv_raw": " ".join(shlex.quote(t) for t in shown),
        "env_raw": "\n".join("%s=%s" % (k, shlex.quote(v)) for k, v in setv),
    }


def model_view(model: str, st: Optional[dict]) -> dict:
    if not st:
        return {"model": model, "boot_id": None}
    groups = st.get("groups") or {}
    launch = st.get("launch") or {}
    layers = {
        "container": container_view(launch.get("container")),
        "front": layer_view(launch.get("front")),
        "P": layer_view((groups.get("P") or {}).get("launch")),
        "D": layer_view((groups.get("D") or {}).get("launch")),
    }
    pd = None
    if layers["P"] and layers["D"]:
        pd = {"flags": diff(layers["P"]["_flagmap"], layers["D"]["_flagmap"]),
              "env": diff(layers["P"]["_envmap"], layers["D"]["_envmap"])}
    for v in layers.values():
        if v:
            v.pop("_flagmap", None)
            v.pop("_envmap", None)
    lc = st.get("lifecycle") or {}
    out = {
        "model": model,
        "boot_id": st.get("boot_id"),
        "tag": st.get("tag"),
        "image": st.get("image"),
        "image_id": st.get("image_id"),
        "rev": st.get("rev"),
        "profile": st.get("profile"),
        "container": st.get("container"),
        "lifecycle": lc.get("state"),
        "lifecycle_since": lc.get("since_ts"),
        "layers": layers,
        "missing": [k for k in LAYERS if not layers[k]],
        "counts": {k: {"flags": v["n_flags"], "env": v["n_env"]} for k, v in layers.items() if v},
        "pd": pd,
    }
    out["ver"] = hashlib.sha1(json.dumps(out, sort_keys=True, default=str).encode()).hexdigest()[:12]
    return out


def snapshot(models=MODELS) -> dict:
    views = [model_view(m, last_boot(root)) for m, root in models]
    return {"src": "state.json", "models": views, "ver": "-".join(v.get("ver") or "0" for v in views)}
