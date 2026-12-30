# SPDX-License-Identifier: Apache-2.0
"""START-STORE: which directory beside its own store a start may remove: one an earlier start has made for itself alone, by the paper that lies in it, and nothing else.

WHY. The store root is a folder of the user's (``FLLIPER_PDFLIP_STORE_ROOT``; the guide has them mount ``/your/state/store``), and with one pot for all models it holds everybody's conversations. The launcher took every
directory in it for the leftover of an earlier start whose name did not begin with ``l3-`` and removed it -- at every start, before it had looked whose its own store is, and before it was plain that the start would come to
anything. ``nc-direct``, ``nc422b-direct-r3``, ``conversations`` and ``deepseek-v4.1`` beside it would have gone with the first start of the 27B, and so would whatever else somebody keeps in that folder.

THE RULE. Only a start without a kept store (``FLLIPER_PDFLIP_L3_PERSIST=0``) makes a directory for itself alone. It puts a paper into it, and only if it has made that directory itself. A later start or a teardown removes a
directory only

* whose paper says that this launcher has made it, under the name it has now, for the model that starts now (a teardown: for the start it takes down);
* that has nothing in it that a kept store has (:data:`KEPT`), is no link, no mount and has none in it;
* that no process has a file open in;
* and a start does so only when its server answers.

What it does not know stays and is named in the log. Standard library only."""

from __future__ import annotations

import json
import os
import shutil
import stat
import time
from typing import Any, Callable, Dict, List, Tuple

FILE, MADE_BY = "START_STORE.json", "flliper.srt.pdflip.launcher"
#: what stands in a store that outlives its start, whoever keeps it: the identity the launcher and the solo servers write, what the file backend writes only beside one, and the conversations' own (formhp_l3d: ``L3_HELD``, the
#: folders ``kv`` and ``st``)
KEPT, KEPT_FILES = ("kv", "st"), ("L3_IDENTITY", "L3_HELD", "L3_CAP", "L3_SUFFIXES", "L3_RANK_IDENTITY", "L3_FORMAT", "L3_REVOKED")
KEPT_NAMES = ("l3-",)
KEPT_WORDS = (".revoked", ".replaced-")


def make(directory: str, tag: str, model: str) -> bool:
    """The directory for one start, with its paper. False: it was there before -- it is used, but it is not this start's to remove, unless its paper says so already."""
    d = str(directory).rstrip("/")
    os.makedirs(os.path.dirname(d) or ".", exist_ok=True)
    try:
        os.mkdir(d)
    except FileExistsError:
        return False
    tmp = os.path.join(d, FILE + ".w")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({"made_by": MADE_BY, "name": os.path.basename(d), "tag": str(tag), "model": str(model), "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, f, sort_keys=True, indent=1)
    os.replace(tmp, os.path.join(d, FILE))
    return True


def _paper(d: str) -> Dict[str, Any]:
    with open(os.path.join(d, FILE), encoding="utf-8") as f:
        got = json.load(f)
    return got if isinstance(got, dict) else {}


def stays(directory: str, *, model: str = "", tag: str = "") -> str:
    """Why nobody may remove ``directory``; "" = a start of this launcher has made it for itself alone (for ``model``, as the start ``tag``, where they are given). What cannot be read stays."""
    d = str(directory).rstrip("/")
    name = os.path.basename(d)
    try:
        here = os.lstat(d)
        if not stat.S_ISDIR(here.st_mode):
            return "no directory"
        if here.st_dev != os.stat(os.path.dirname(d) or ".").st_dev:
            return "another file system is mounted there"
        inside = sorted(os.listdir(d))
        if name.startswith(KEPT_NAMES) or any(w in name for w in KEPT_WORDS):
            return "kept, by its name"
        kept = [n for n in inside if n in KEPT or n.startswith(KEPT_FILES)]
        if kept:
            return f"a store that is kept: it has {', '.join(kept[:3])}"
        if FILE not in inside:
            return "no start has made it for itself: there is no paper in it"
        paper = _paper(d)
        if paper.get("made_by") != MADE_BY or paper.get("name") != name:
            return "its paper is another directory's"
        if model and paper.get("model") != str(model):
            return f"of another model ({paper.get('model')})"
        if tag and paper.get("tag") != str(tag):
            return f"of another start ({paper.get('tag')})"
        for at, dirs, _files in os.walk(d):
            if any(os.lstat(os.path.join(at, n)).st_dev != here.st_dev for n in dirs):
                return "another file system is mounted in it"
    except (OSError, ValueError) as exc:
        return f"it cannot be read ({type(exc).__name__}: {exc})"
    return ""


def readers(directory: str) -> List[int]:
    """The processes of this container that have a file open in ``directory``."""
    top, out = os.path.realpath(directory) + os.sep, []
    for pid in (p for p in os.listdir("/proc") if p.isdigit()):
        try:
            if any(os.readlink(f"/proc/{pid}/fd/{n}").startswith(top) for n in os.listdir(f"/proc/{pid}/fd")):
                out.append(int(pid))
        except OSError:                          # ended meanwhile, or another user's
            continue
    return out


def leftovers(root: str, keep: str, model: str) -> Tuple[List[str], List[str]]:
    """What lies in ``root`` beside ``keep``: (the names of what earlier starts of ``model`` have made for themselves and nobody uses, "name: why it stays" of all others). Raises where ``root`` cannot be read."""
    ours, others = [], []
    for name in sorted(os.listdir(root)):
        p = os.path.join(root, name)
        if os.path.realpath(p) == os.path.realpath(keep):
            continue
        why = stays(p, model=str(model) or "?")
        if not why and (pids := readers(p)):
            why = f"in use by {', '.join(map(str, pids[:4]))}"
        others.append(f"{name}: {why}") if why else ours.append(name)
    return ours, others


def remove(directory: str, *, model: str = "", tag: str = "") -> str:
    """Asks :func:`stays` once more and removes it. -> "" = it is gone, else what stands in the way."""
    why = stays(directory, model=model, tag=tag)
    if why:
        return why
    missed: List[str] = []
    said: Callable[..., None] = lambda _f, p, exc: missed.append(f"{p}: {exc[1]}")  # noqa: E731
    shutil.rmtree(directory, onerror=said)
    return f"{len(missed)} entries could not be removed, the first: {missed[0]}" if missed else ""
