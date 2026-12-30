# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1220 (k37): L3P -- the persistent disk tier -- for a Form B server WITHOUT the pdflip groups.

What a restart keeps is decided before any rank starts: the store's IDENTITY (what the pages are for: model, config sha, weight
fingerprint, KV dtype, rope override, generation -- ``pdflip.launcher.l3_persist_identity``), the identity file in the store
(``L3_IDENTITY.json``: only a store that carries it is PERSISTENT to the ranks, ``HiCacheFile._l3p_persistent_dir``), and the attach
(``pdflip.launcher.l3_persist_attach``: the group-wide epoch ``FLLIPER_PDFLIP_L3_EPOCH``, the suffixes the previous boot's groups
scanned, the sweep of abandoned staging files). The pdflip launcher does all three (launcher.py ~28580); the Mistral Large 5 operating
start runs ``flliper.launch_server`` WITHOUT it -- no identity file, every boot a per-boot store, a restart cold (device 20.12.,
operation 4b3112506f: right after READY a user session of ~340k tokens recomputed with cached=0, rid f8db7dcf...; three
restarts that day).

Here the server's parent process does the same before it starts the ranks (the environment it sets is the ranks'), with the
launcher's functions -- reused, not rebuilt. A store of THIS model with another identity (another geometry, another K/V format) is MOVED
ASIDE by name to ``<dir>.replaced-<epoch>`` and the directory starts new: named in the log, moved, never deleted.
``FLLIPER_PDFLIP_L3_PERSIST=0`` keeps the per-boot store as before.

A folder that belongs to ANOTHER MODEL is never renamed and never written: every Form B server has the same default folder, whatever model it serves. This
model takes a folder of its own beside it (:func:`place`).

startbefehle-1227: a server may also be started as group D by hand (``FLLIPER_PDFLIP_GROUP=D`` without the launcher, scripts/serve/qwen3.8-flash-next.sh: its
seats and its K/V ladder read the group). Who has attached the store is therefore told by the launcher's own mark (:data:`LAUNCHER_ENV`), not by the group."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import time
from typing import Any, Callable, Mapping, Optional, Tuple

logger = logging.getLogger(__name__)

STORAGE_DIR_ENV = "FLLIPER_HICACHE_FILE_BACKEND_STORAGE_DIR"
STORE_ROOT_ENV = "FLLIPER_PDFLIP_STORE_ROOT"
#: the launcher writes it for every group it starts, whatever the boot (launcher.build_env): set = the launcher has attached the store
LAUNCHER_ENV = "FLLIPER_PDFLIP_BOOT_TOKEN"
REPLACED_SUFFIX = ".replaced-"
#: how often :func:`claim` looks for a folder before it gives up
LOOKS = 3


def wanted(server_args: Any, env: Optional[Mapping[str, str]] = None) -> bool:
    """A Form B server that plays group D (no group, or started as D by hand) with the hierarchy and the file backend, L3P on. Launcher boots attach in the
    launcher (:data:`LAUNCHER_ENV` is set) -- never twice."""
    env = os.environ if env is None else env
    if not bool(getattr(server_args, "enable_hierarchical_cache", False)):
        return False
    if str(getattr(server_args, "hicache_storage_backend", "") or "").strip().lower() != "file":
        return False
    if str(env.get(LAUNCHER_ENV, "") or "").strip():
        return False
    try:
        from flliper.srt.pdflip.group_role import plays_group_d
    except ImportError:   # line l3 (taken from k37 alone, G5): a tree without k25's group_role has k21's plays_group_d
        from flliper.srt.pdflip.d_turn_end_l2 import plays_group_d

    if not plays_group_d(env):
        return False
    raw = str(env.get("FLLIPER_PDFLIP_L3_PERSIST", "") or "").strip().lower()
    return raw not in ("0", "false", "no", "off")


def _own_words(server_args: Any) -> str:
    """The server's own words that change a page's BYTES without changing its key, as the launcher reads them from a group's EXTRA:
    ``--kv-cache-dtype`` and ``--json-model-override-args``."""
    import shlex

    out = []
    kv = getattr(server_args, "kv_cache_dtype", None)
    if kv:
        out += ["--kv-cache-dtype", str(kv)]
    ov = getattr(server_args, "json_model_override_args", None)
    if ov and str(ov) not in ("{}", ""):
        out += ["--json-model-override-args", str(ov)]
    return " ".join(shlex.quote(x) for x in out)


def identity(server_args: Any, env: Optional[Mapping[str, str]] = None) -> dict:
    """The store's identity, the launcher's function on this server's own arguments (one group: P = D = the server)."""
    from flliper.srt.pdflip import launcher as L

    env = os.environ if env is None else env
    words = _own_words(server_args)
    return L.l3_persist_identity(str(getattr(server_args, "model_path", "") or ""), "", "",
                                 str(getattr(server_args, "kv_cache_dtype", "") or "auto"), words, words, "",
                                 env=env, d_only=True, formhp=True)


def store_dir(server_args: Any, ident: dict, env: Optional[Mapping[str, str]] = None) -> Optional[str]:
    """The store directory: the file backend's own (``FLLIPER_HICACHE_FILE_BACKEND_STORAGE_DIR``), else ``<store root>/<l3-...>``
    named by the identity (the launcher's ``l3_persist_dir_name``); None = neither is named (the backend's default, a per-boot store)."""
    env = os.environ if env is None else env
    d = str(env.get(STORAGE_DIR_ENV, "") or "").strip()
    if d:
        return d.rstrip("/")
    root = str(env.get(STORE_ROOT_ENV, "") or "").strip()
    if not root:
        return None
    from flliper.srt.pdflip import launcher as L

    return os.path.join(root.rstrip("/"), L.l3_persist_dir_name(ident))


def describe(have: Mapping[str, Any]) -> str:
    """An owner in a log line."""
    if not have:
        return "files without a readable identity"
    return f"config {str(have.get('model_config_sha1'))[:10]}, weights {str(have.get('weights_fp'))[:10]}, model_path {have.get('model_path')}"


def owner(directory: str) -> Optional[dict]:
    """Whose files lie in ``directory``: None = nobody's (it is missing or empty), the identity its file names, or {} where nobody can say (files without
    an identity, or one that cannot be read)."""
    from flliper.srt.pdflip import launcher as L

    try:
        with os.scandir(directory) as it:
            names = {e.name for e in it} - {L.L3_IDENTITY_FILE + ".w"}      # (a start that died while it wrote the very first file)
    except FileNotFoundError:
        return None
    if not names:
        return None
    try:
        with open(os.path.join(directory, L.L3_IDENTITY_FILE)) as f:
            have = json.load(f)
    except (OSError, ValueError):
        return {}
    return have if isinstance(have, dict) else {}


def same_model(have: Mapping[str, Any], ident: Mapping[str, Any]) -> bool:
    """The store's identity PROVES that its files are this model's: the same config file and the same weight files (or the same identity altogether).
    ``model_path`` proves nothing: two servers in containers of their own may each see their model at the same place."""
    return dict(have) == dict(ident) or (bool(ident.get("weights_fp"))
                                         and all(have.get(k) == ident.get(k) for k in ("weights_fp", "model_config_sha1")))


def model_name(server_args: Any) -> str:
    """The name the model is served under, else its folder's."""
    path = str(getattr(server_args, "model_path", "") or "").rstrip("/")
    return str(getattr(server_args, "served_model_name", "") or "") or os.path.basename(path)


def place(directory: str, ident: Mapping[str, Any], name: str = "") -> Tuple[str, Optional[dict]]:
    """The folder whose files this server may write and, for another geometry, move aside -> (it, None), when ``directory`` is free or this model's. Where it is
    another model's, or nobody can say whose: (``<directory>-<model name>``, the owner's identity) -- the same folder at every start of this model; a second model
    of the same name gets the digest of its config and weights behind it. Reads only; raises when all of them are other models'."""
    d = directory.rstrip("/")
    first = owner(d)
    if first is None or same_model(first, ident):
        return d, None
    label = re.sub(r"[^A-Za-z0-9._-]+", "_", str(name or "").strip("/")).strip(".")[:80] or "model"
    digest = hashlib.sha1(json.dumps([ident.get("model_config_sha1"), ident.get("weights_fp")]).encode()).hexdigest()[:10]
    for own in (f"{d}-{label}", f"{d}-{label}-{digest}"):
        have = owner(own)
        if have is None or same_model(have, ident):
            return own, first
    raise RuntimeError(f"{d} and {d}-{label}[-{digest}] hold other models' stores: nothing is renamed, nothing is written")


def claim(directory: str, ident: dict, name: str = "", room: Optional[Callable[[str, dict], None]] = None) -> Tuple[str, str, Optional[str], Optional[dict]]:
    """This server's store: :func:`place`, the identity file written or checked, this model's own store of another identity moved aside.
    -> (folder, "new" | "match", the folder moved aside or None, whose ``directory`` is where it is not this model's). ``room(folder, owner)`` is asked before a
    folder of its own is made beside another model's; it raises where there is none."""
    from flliper.srt.pdflip import launcher as L

    for _look in range(LOOKS):
        where, other = place(directory, ident, name)
        if other is not None and room is not None and owner(where) is None:
            room(where, other)
        try:
            return where, L.l3_persist_check_identity(where, ident, False), None, other
        except L.PdFlipStoreDiskRefused as exc:
            if same_model(owner(where) or {}, ident):
                replaced = _move_aside(where, f"another identity of the same model: {exc}")
                return where, L.l3_persist_check_identity(where, ident, False), replaced, other
            # a server of another model took the free folder between the look and the file: look again
    raise RuntimeError(f"{directory}: the folder changed hands {LOOKS} times while it was looked at: nothing is renamed, nothing is written")


def _move_aside(directory: str, why: str) -> str:
    dst = f"{directory}{REPLACED_SUFFIX}{int(time.time())}"
    os.replace(directory, dst)
    logger.warning("L3-PERSIST replaced dir=%s -> %s (%s; moved aside, never deleted)", directory, dst, why)
    return dst


def attach(server_args: Any, env: Optional[dict] = None) -> Optional[dict]:
    """Identity, identity file, attach -- in this (parent) process, before the ranks start. Returns what was done, or None (not wanted /
    no named store). A store of this model with another identity is moved aside by name and starts new; another model's stays (:func:`place`)."""
    env = os.environ if env is None else env
    if not wanted(server_args, env):
        return None
    from flliper.srt.pdflip import launcher as L

    ident = identity(server_args, env)
    directory = store_dir(server_args, ident, env)
    if not directory:
        logger.warning("L3-PERSIST off: no store named (%s / %s unset) -- the file backend's default directory is a per-boot store",
                       STORAGE_DIR_ENV, STORE_ROOT_ENV)
        return None
    directory, state, replaced, other = claim(directory, ident, model_name(server_args))
    if other is not None:
        logger.warning("L3-PERSIST the named folder holds another model's store (%s): not renamed, not written -- this model's is %s", describe(other), directory)
    env[STORAGE_DIR_ENV] = directory              # the ranks' file backend opens exactly this store
    logger.info("L3-PERSIST identity=%s dir=%s %s (solo Form B server, k37)", state, directory, json.dumps(ident, sort_keys=True))
    files, nbytes, removed = L.l3_persist_attach(lambda m: logger.info("%s", m), directory, False)
    if not int(files):
        logger.warning("L3-PERSIST EMPTY dir=%s holds no conversation yet: this is a first start, or one that looks in the wrong folder (%s, %s)", directory, STORAGE_DIR_ENV, STORE_ROOT_ENV)
    return {"state": state, "dir": directory, "files": int(files), "bytes": int(nbytes), "removed": int(removed),
            "replaced": replaced, "epoch": env.get("FLLIPER_PDFLIP_L3_EPOCH")}
