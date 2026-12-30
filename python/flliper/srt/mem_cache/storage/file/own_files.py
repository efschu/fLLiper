# SPDX-License-Identifier: Apache-2.0
"""Which files in the folder of the file backend are its own, told by their names alone, and their removal.

A clear removed every file below the folder, whoever had put it there. It is a folder somebody names, so files of theirs may lie in it, or the store of another
server. What goes is what carries a name this backend gives and nobody else:

- a page, ``<stem>.bin``, whose stem ends with one of the store's suffixes and which lies in the shard its name belongs to, or beside the shards, where pages lay
  before there were any;
- what belongs to such a page: its checksum, a part of it, one moved aside as damaged, what it is called while it is written;
- the store's index and journals, and its pins.

What else is there stays and is counted, folders without a look into them. The records of the store (``L3_IDENTITY.json`` and the others) stay as well: they say
whose store it is, with pages in it or without.

No torch and nothing of the backend in here: a test can ask it by hand."""

from __future__ import annotations

import glob
import json
import os
import re
from typing import Callable, Iterable, List, NamedTuple, Tuple

_PAGE = re.compile(r"(.+)\.bin(?:\.(?:crc|csumbad|nonfinite|part|slots)706)*(?:\.tmp\.[0-9a-f]{4,16}|\.w[0-9]+)?", re.S)
_INDEX = re.compile(r"L3_JOURNAL\..+\.jnl|L3_INDEX\.snap(?:\.w.+\.tmp)?|L3_ANCHORS\.jnl(?:\.tmp\.[0-9]+)?")
_RECORD = re.compile(r"L3_[A-Z_]+(?:\..+)?|START_STORE\.json")
_SHARD = re.compile(r"[0-9a-f]{2}|zz")
_PINS, _PIN = "pins706", re.compile(r".+\.pin\.json(?:\.tmp)?")
SAID = 6                                                # names of what stays in one line of the log


class Left(NamedTuple):
    """What a clear leaves where it is, because nothing shows that this backend has made it."""
    files: int
    folders: int
    bytes: int
    names: Tuple[str, ...]


def recorded_suffixes(store: str) -> List[str]:
    """The ends of the names the groups of this store's servers wrote down in it (``L3_SUFFIXES.<group>.json``; ``were``: what earlier ones had there): a group clears the pages of the other one as well."""
    out: List[str] = []
    for path in sorted(glob.glob(os.path.join(glob.escape(store), "L3_SUFFIXES.*.json"))):
        try:
            with open(path, encoding="utf-8") as f:
                rec = json.load(f)
            out.extend(str(s) for k in ("suffixes", "were") for s in rec.get(k, ()))
        except (OSError, ValueError, AttributeError, TypeError):
            continue                                    # (a torn record names nothing: the pages it stood for stay)
    return out


def remove(store: str, suffixes: Iterable[str], shard_of: Callable[[str], str]) -> Tuple[int, int, Left]:
    """Removes what is the store's own. ``shard_of``: ``hicache_storage.page_shard``. -> (files, bytes, what stays). Every rank of a group clears the same folder:
    a file that is gone already is no error."""
    ends = tuple(dict.fromkeys(s for s in suffixes if s))
    gone = freed = files = folders = kept = 0
    names: List[str] = []

    def ours(name: str, shard: str) -> bool:
        if shard == _PINS:
            return _PIN.fullmatch(name) is not None
        page = _PAGE.fullmatch(name)
        if page is not None:
            return bool(ends) and page[1].endswith(ends) and shard in ("", shard_of(page[1]))
        return not shard and _INDEX.fullmatch(name) is not None

    def look(entry: os.DirEntry, shard: str) -> None:
        nonlocal gone, freed, files, kept
        try:
            size = entry.stat(follow_symlinks=False).st_blocks * 512
            if entry.is_file(follow_symlinks=False) and ours(entry.name, shard):
                os.unlink(entry.path)
                gone, freed = gone + 1, freed + size
                return
        except FileNotFoundError:
            return
        if shard or _RECORD.fullmatch(entry.name) is None:
            files, kept = files + 1, kept + size
            names.append(os.path.join(shard, entry.name))

    with os.scandir(store) as it:
        top = sorted(it, key=lambda e: e.name)
    for entry in top:
        if not entry.is_dir(follow_symlinks=False):
            look(entry, "")
        elif entry.name == _PINS or _SHARD.fullmatch(entry.name):
            with os.scandir(entry.path) as it:
                for sub in list(it):
                    look(sub, entry.name)
        else:
            folders += 1
            names.append(entry.name + "/")
    return gone, freed, Left(files, folders, kept, tuple(names[:SAID]))


def say(left: Left) -> str:
    """The line on what stays."""
    more = left.files + left.folders - len(left.names)
    return (f"{left.files} files ({left.bytes / 1e9:.1f} GB) and {left.folders} folders stay, nothing shows that a server of this store has made them: "
            + ", ".join(left.names) + (f" and {more} more" if more else ""))
