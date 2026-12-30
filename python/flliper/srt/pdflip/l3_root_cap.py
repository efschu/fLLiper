"""L3-ROOT-CAP: ``--store-max-gb`` as a TOTAL over the store root.

THE RULE (2026-09-10; the number since 2026-12-24): the stores of all models
together may hold at most 280 GB (150 + 100 + 30, one cap per model).

ROOT CAUSE this module closes: ``--store-max-gb`` caps only the ONE key directory
of the current model identity (``l3-<profile>-<model>-<digest>``,
``launcher.l3_persist_dir_name``). Every new model or identity fingerprint makes a
new SIBLING key directory under the same root; the old ones were never evicted,
so the root grew without bound (1008 GB on 2026-10-26).

WHAT THIS DOES (``enforce_root_cap``): sum the bytes under the cap
root; if ``other bytes + the active key's budget`` exceeds the cap, remove WHOLE
sibling key directories of OTHER keys, least recently used first, until it fits.
A start asks at the store's plan what would go (``later``) and lets it go when its
server answers (``launcher.stores_give_way``): one that is refused has removed nothing.

GUARDS (each has a test):
  * the active key directory is never touched, nor any ancestor of it;
  * a directory of the SAME MODEL (the name but for its digest: a new identity of
    the model that starts) is never removed as a whole -- the conversations in it
    are this model's; over the cap it is named, and somebody decides;
  * only directories that PROVE to be a store this launcher has made are
    candidates (:func:`unproven`): their identity file has to give the very name
    the directory has. A name that begins with ``l3-`` and an old date prove
    nothing: such a folder may be somebody's own; it is counted, named and stays,
    and so do both of two that have the same name;
  * and only real directories (not symlinks) that
    sit at depth 1 (or, with a cap root above the store root, depth 2) under the
    cap root -- per-boot tag directories, the cap root itself,
    loose files and ``*.revoked`` directories (held aside for the USER to delete,
    ``launcher.L3_REVOKED_SUFFIX``) are counted but never removed;
  * every removal re-checks containment with ``realpath`` against the cap root and
    never follows a symlink (``lstat`` everywhere; ``shutil.rmtree`` refuses a
    symlink top);
  * a directory touched within ``min_age_s`` (default 900 s) is treated as LIVE
    (another container of the same root may be running that key) and skipped, and
    the shortfall is logged -- evicting a store under a running server is worse
    than a late cap.

With ``FLLIPER_L3_POT_GB`` (formhp_l3d_pot) it does nothing: the stores share that limit, and what goes is the
conversation nobody has used for the longest time, not a whole store of another model.

Over-cap that cannot be fixed (nothing evictable left) is a named WARNING, not a
refusal: this is housekeeping, it must never stop a boot.

Default ON (new features default on). A/B switch only:
``FLLIPER_PDFLIP_L3_ROOT_CAP=0``. Other knobs: ``FLLIPER_PDFLIP_L3_ROOT_CAP_GB``
(default 280), ``FLLIPER_PDFLIP_L3_CAP_ROOT`` (the directory whose TOTAL is capped;
default = the store root; set it to a parent that holds several form roots, e.g.
the host's ``/var/lib/flliper/l3`` bound into the container, to cap across forms),
``FLLIPER_PDFLIP_L3_ROOT_CAP_MIN_AGE_S`` (default 900).

Self-contained on purpose (stdlib only). The 27B line (rc42b/rc42c) ships the same
``flliper`` package, so this file and the hook are shared as is.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

KEY_PREFIX = "l3-"
REVOKED_SUFFIX = ".revoked"
CAP_FILE = "L3_CAP.json"
IDENTITY_FILE = "L3_IDENTITY.json"                      # (launcher.L3_IDENTITY_FILE)
DEFAULT_CAP_GB = 280.0
DEFAULT_MIN_AGE_S = 900.0
GB = 1_000_000_000

ENV_SWITCH = "FLLIPER_PDFLIP_L3_ROOT_CAP"
ENV_CAP_GB = "FLLIPER_PDFLIP_L3_ROOT_CAP_GB"
ENV_CAP_ROOT = "FLLIPER_PDFLIP_L3_CAP_ROOT"
ENV_MIN_AGE = "FLLIPER_PDFLIP_L3_ROOT_CAP_MIN_AGE_S"
ENV_POT_GB = "FLLIPER_L3_POT_GB"                      # (formhp_l3d_pot.ENV_GB)


def enabled(env: Optional[Dict[str, str]] = None) -> bool:
    e = os.environ if env is None else env
    return (e.get(ENV_SWITCH, "") or "").strip().lower() not in ("0", "false", "no", "off")


def one_pot(env: Optional[Dict[str, str]] = None) -> bool:
    """The stores of all models share one limit (``FLLIPER_L3_POT_GB``): what goes there is the oldest conversation, by formhp_l3d_pot, and no start removes a directory."""
    return _float_env(os.environ if env is None else env, ENV_POT_GB, 0.0) > 0


def _float_env(e, name: str, default: float) -> float:
    raw = (e.get(name, "") or "").strip()
    try:
        return float(raw) if raw else default
    except ValueError:
        return default


def cap_gb(env=None) -> float:
    return _float_env(os.environ if env is None else env, ENV_CAP_GB, DEFAULT_CAP_GB)


def min_age_s(env=None) -> float:
    return _float_env(os.environ if env is None else env, ENV_MIN_AGE, DEFAULT_MIN_AGE_S)


def tree_stats(path: str) -> Tuple[int, float]:
    """(allocated bytes, newest mtime) of a file or tree. ``lstat`` only, no
    symlink is followed. Bytes of a file are ``max(st_blocks * 512, st_size)``:
    ``st_blocks`` is what ``df`` counts (the measure of ``launcher._tree_bytes``),
    but a ZFS dataset reports it only after the txg sync, and page files are
    written whole and never sparse, so the larger of the two is the safe reading
    for a DISK cap. A directory counts its ``st_blocks`` only. The newest mtime is the maximum
    over directories and the cap record, i.e. the last time anything was written
    or removed anywhere in the tree (a page write changes its parent dir)."""
    try:
        st = os.lstat(path)
    except OSError:
        return 0, 0.0
    alloc = st.st_blocks * 512
    newest = st.st_mtime
    if not os.path.isdir(path) or os.path.islink(path):
        return max(alloc, st.st_size), newest
    stack = [path]
    while stack:
        cur = stack.pop()
        try:
            it = os.scandir(cur)
        except OSError:
            continue
        with it:
            for ent in it:
                try:
                    est = ent.stat(follow_symlinks=False)
                except OSError:
                    continue
                if ent.is_dir(follow_symlinks=False):
                    alloc += est.st_blocks * 512
                    newest = max(newest, est.st_mtime)
                    stack.append(ent.path)
                else:
                    alloc += max(est.st_blocks * 512, est.st_size)
                    if ent.name == CAP_FILE:
                        newest = max(newest, est.st_mtime)
    return alloc, newest


@dataclass
class _Entry:
    path: str
    bytes: int
    newest: float
    evictable: bool
    why_fixed: str = ""


@dataclass
class CapResult:
    enabled: bool = True
    cap_bytes: int = 0
    total_before: int = 0
    total_after: int = 0
    active_budget: int = 0
    evicted: List[Tuple[str, int]] = field(default_factory=list)
    skipped_live: List[str] = field(default_factory=list)
    failed: List[str] = field(default_factory=list)
    satisfied: bool = True
    note: str = ""


def _is_real_dir(p: str) -> bool:
    try:
        st = os.lstat(p)
    except OSError:
        return False
    import stat as _stat
    return _stat.S_ISDIR(st.st_mode)


def _within(child: str, parent: str) -> bool:
    """``child`` is strictly inside ``parent`` (both realpath'ed)."""
    c, p = os.path.realpath(child), os.path.realpath(parent)
    return c != p and os.path.commonpath([c, p]) == p


def model_of(name: str) -> str:
    """What a key directory's name says about its model: ``l3-<profile>-<model>-<digest>`` without the digest."""
    return os.path.basename(str(name).rstrip("/")).rpartition("-")[0]


def unproven(path: str) -> str:
    """Why nothing proves that ``path`` is a store the launcher has made; "" = its identity file does: it names a model, and the name made from it (``launcher.l3_persist_dir_name``: ``l3-..-<digest of the identity>``) is the
    directory's own. One that was renamed, moved aside or copied under another name is somebody's decision and stays."""
    try:
        with open(os.path.join(path, IDENTITY_FILE), encoding="utf-8") as f:
            ident = json.load(f)
    except OSError:
        return "it has no identity file"
    except ValueError:
        return "its identity file cannot be read"
    if not isinstance(ident, dict) or not ident.get("model_path"):
        return "its identity file names no model"
    digest = hashlib.sha1(json.dumps(ident, sort_keys=True).encode()).hexdigest()[:10]
    return "" if os.path.basename(path.rstrip("/")).endswith("-" + digest) else "its identity file is of a directory with another name"


def _scan(cap_root: str, active: str, descend_one: bool) -> Tuple[List[_Entry], int]:
    """Entries under ``cap_root`` -> (list, total bytes). Candidates are ``l3-*``
    real directories at depth 1 (and depth 2 below depth-1 NON-key directories
    when ``descend_one``). Everything else is counted as fixed."""
    entries: List[_Entry] = []
    active_real = os.path.realpath(active)

    def classify(path: str, name: str, allow_key: bool) -> None:
        a, newest = tree_stats(path)
        if (allow_key and name.startswith(KEY_PREFIX) and _is_real_dir(path)
                and not name.endswith(REVOKED_SUFFIX)):
            real = os.path.realpath(path)
            if real == active_real or active_real.startswith(real + os.sep):
                entries.append(_Entry(path, a, newest, False, "active"))
            elif model_of(name) == model_of(active):
                entries.append(_Entry(path, a, newest, False, "same-model"))
            else:
                why = unproven(path)
                entries.append(_Entry(path, a, newest, not why, why and "unproven: " + why))
        else:
            why = ("revoked-held-aside" if name.endswith(REVOKED_SUFFIX) else "not-a-key-dir")
            entries.append(_Entry(path, a, newest, False, why))

    try:
        top = sorted(os.listdir(cap_root))
    except OSError:
        return [], 0
    for n in top:
        p = os.path.join(cap_root, n)
        is_dir = _is_real_dir(p)
        is_key = n.startswith(KEY_PREFIX) and is_dir
        if descend_one and is_dir and not is_key:
            # a form root (27b/, nf/, ...): its children are the key dirs
            try:
                kids = sorted(os.listdir(p))
            except OSError:
                kids = []
            for k in kids:
                classify(os.path.join(p, k), k, True)
            continue
        classify(p, n, True)
    # the same name in two places, its identity file with it: one is a copy somebody keeps, and nothing says which
    names = [os.path.basename(e.path) for e in entries]
    for e, n in zip(entries, names):
        if e.evictable and names.count(n) > 1:
            e.evictable, e.why_fixed = False, "unproven: it is there twice, and one of the two is somebody's copy"
    total = sum(e.bytes for e in entries)
    return entries, total


def map_active_into_cap_root(cap_root: str, store_root: Optional[str], active_dir: str) -> str:
    """The same directory seen through the cap root.

    In the container the store root (``/var/lib/htsglang/hicache-weg2``) and the
    cap root (``/var/lib/htsglang/hicache-l3-all``, the host's whole l3 tree) are
    TWO bind mounts of overlapping host directories, so ``realpath`` of the active
    key dir is NOT under the cap root. Find the cap-root child that IS the store
    root (``os.path.samefile``: same device + inode) and re-root the active dir
    there. Unmappable -> returned unchanged (the caller then warns, never evicts).
    """
    if not store_root:
        return active_dir
    try:
        if os.path.realpath(active_dir) == os.path.realpath(cap_root) or _within(active_dir, cap_root):
            return active_dir
        rel = os.path.relpath(os.path.realpath(active_dir), os.path.realpath(store_root))
        if rel.startswith(".."):
            return active_dir
        if os.path.samefile(store_root, cap_root):
            return os.path.join(cap_root, rel)
        for n in sorted(os.listdir(cap_root)):
            c = os.path.join(cap_root, n)
            if _is_real_dir(c) and os.path.samefile(c, store_root):
                return os.path.join(c, rel)
    except OSError:
        pass
    return active_dir


def enforce_root_cap(
    cap_root: str,
    active_dir: str,
    active_budget_bytes: int,
    log: Callable[[str], None],
    dry: bool = False,
    cap_bytes: Optional[int] = None,
    min_age: Optional[float] = None,
    store_root: Optional[str] = None,
    now: Optional[float] = None,
    env: Optional[Dict[str, str]] = None,
    later: bool = False,
) -> CapResult:
    """Make ``bytes under cap_root`` fit the cap, evicting other keys' dirs.

    ``active_budget_bytes`` is the active key's ``max_size`` (its own cap); the
    active dir's current bytes count instead if they are larger. The goal is
    ``bytes of everything except the active dir + active budget <= cap``.
    """
    res = CapResult(enabled=enabled(env))
    if not res.enabled:
        res.note = f"disabled ({ENV_SWITCH}=0)"
        return res
    if one_pot(env):
        res.enabled, res.note = False, f"the stores share {ENV_POT_GB}: the oldest conversation goes, not a whole store"
        log(f"L3-ROOT-CAP off: {res.note}")
        return res
    cb = int(cap_bytes if cap_bytes is not None else round(cap_gb(env) * GB))
    res.cap_bytes = cb
    if cb <= 0:
        res.enabled = False
        res.note = "cap <= 0, disabled"
        return res
    if not os.path.isdir(cap_root):
        res.note = f"cap root {cap_root} not a directory"
        return res
    active_dir = map_active_into_cap_root(cap_root, store_root, active_dir)
    if not (os.path.realpath(active_dir) == os.path.realpath(cap_root)
            or _within(active_dir, cap_root)):
        # The active key dir is not under the cap root: cannot tell what is "other".
        res.satisfied = False
        res.note = f"active dir {active_dir} is outside cap root {cap_root}; NOT enforced"
        log(f"L3-ROOT-CAP WARN {res.note}")
        return res
    age = float(min_age if min_age is not None else min_age_s(env))
    t_now = time.time() if now is None else now
    descend = bool(store_root) and os.path.realpath(store_root) != os.path.realpath(cap_root)
    entries, total = _scan(cap_root, active_dir, descend)
    res.total_before = total
    active_bytes = sum(e.bytes for e in entries if e.why_fixed == "active")
    res.active_budget = max(int(active_budget_bytes), active_bytes)
    others = total - active_bytes
    allowed_others = cb - res.active_budget
    if others <= allowed_others:
        res.total_after = total
        res.note = "under cap"
        log(f"L3-ROOT-CAP ok: total {total / GB:.1f} GB (others {others / GB:.1f} + active budget "
            f"{res.active_budget / GB:.1f}) <= cap {cb / GB:.1f} GB, nothing evicted [{cap_root}]")
        return res
    cands = sorted((e for e in entries if e.evictable), key=lambda e: (e.newest, e.path))
    cur_total = total
    cur_others = others
    for e in cands:
        if cur_others <= allowed_others:
            break
        if t_now - e.newest < age:
            res.skipped_live.append(e.path)
            log(f"L3-ROOT-CAP skip {e.path} {e.bytes / GB:.1f} GB: live (touched "
                f"{t_now - e.newest:.0f}s ago < {age:.0f}s)")
            continue
        # containment re-check immediately before the act
        if (not _within(e.path, cap_root) or not _is_real_dir(e.path) or unproven(e.path)
                or os.path.realpath(e.path) == os.path.realpath(active_dir)
                or os.path.realpath(active_dir).startswith(os.path.realpath(e.path) + os.sep)):
            res.failed.append(e.path)
            log(f"L3-ROOT-CAP REFUSED {e.path}: failed the containment/active guard (not removed)")
            continue
        new_total = cur_total - e.bytes
        if dry:
            log(f"L3-ROOT-CAP {'when this server answers it evicts' if later else 'DRY-RUN would evict'} {e.path} {e.bytes / GB:.1f} GB "
                f"(total {cur_total / GB:.1f} -> {new_total / GB:.1f} of cap {cb / GB:.1f})")
        else:
            errs: List[str] = []
            shutil.rmtree(e.path, onerror=lambda f, p, ex: errs.append(p))
            if os.path.lexists(e.path):
                res.failed.append(e.path)
                log(f"L3-ROOT-CAP FAILED to remove {e.path} ({len(errs)} error(s)); "
                    f"partial removal possible, counted as still present")
                continue
            log(f"L3-ROOT-CAP evicted {e.path} {e.bytes / GB:.1f} GB "
                f"(total {cur_total / GB:.1f} -> {new_total / GB:.1f} of cap {cb / GB:.1f})")
        res.evicted.append((e.path, e.bytes))
        cur_total = new_total
        cur_others -= e.bytes
    res.total_after = cur_total
    res.satisfied = cur_others <= allowed_others
    if not res.satisfied:
        res.note = "over cap, nothing more evictable"
        log(f"L3-ROOT-CAP WARN still over cap: others {cur_others / GB:.1f} GB + active budget "
            f"{res.active_budget / GB:.1f} GB > cap {cb / GB:.1f} GB after evicting "
            f"{len(res.evicted)} dir(s); remaining are live ({len(res.skipped_live)}), "
            f"fixed (tag dirs / .revoked / loose files) or refused ({len(res.failed)}). "
            f"The active key dir was not touched."
            + "".join(f" {e.path}: {e.bytes / GB:.1f} GB of the same model under another identity -- not removed by a start, decide by hand."
                      for e in entries if e.why_fixed == "same-model")
            + "".join(f" {e.path}: {e.bytes / GB:.1f} GB, {e.why_fixed[len('unproven: '):]} -- not a store a start may remove, decide by hand."
                      for e in entries if e.why_fixed.startswith("unproven: ")))
    return res
