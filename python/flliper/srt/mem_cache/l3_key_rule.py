# SPDX-License-Identifier: Apache-2.0
"""FORMHP-END-ANCHOR: the rule a stored page's CONTENT was computed under, as a marker behind the model's identity in its file's name.

Before the rule of ``mamba_component.state_has_key`` one prompt in 64 filed its last recurrent state 64 tokens too early. Whoever resumed there read 64 tokens twice, and every K/V, index and draft page computed
behind such a state is wrong as well -- under the right key. Nothing in a file tells, and a page that is there is not written again (``HiCacheFile``: a present page is skipped). So the names are new: what lies under
the old ones is never read, and what is computed again lies beside it. One place gives the marker, for every kind of page and every backend: the identity the names carry (``cache_controller``).

The old files stay where they are. They count against the store's cap and are the first to go, one by one, when it needs room (``LRUFileEvictor``); no start takes them away, neither one of this rule nor one of a
server from before it (``launcher.l3_registered_suffixes``; the record ``L3_SUFFIXES.<group>.json`` names both, and a second one the old server never writes over).

``_R3``: the round behind a decode RUN that ended in front of a switch of experts could be summed with two tables (FORMHP-HELD-RECORD), and a layer beside the land of a hand-back could leave experts out
(``HostKvElastic._behind_the_round``). The tokens such a round took in keep cells and a state that are a little wrong, in the tree and in what was stored of it.

``_R5``: a page of the K/V pool could stand on the free list twice and then have two owners at a time. What was stored of either may hold the other's cells, under a key that is right. No page from before is read.

``_R6``: nothing was wrong under ``_R5``. The build that writes under ``_R6`` is another one, and a build that goes back to ``_R5`` must not meet what this one stored. So this rule WRITES its own names and READS
both (:data:`GOOD_RULES`): a page there is under the present rule is taken, else the one of the rule before. Such a file keeps its name and is written nowhere else: inside the server a page has its name of today
alone (``LRUFileEvictor.kept``: name of today -> the file's own), the index, the host arena and the evictor's order are asked by it, and where a path is made (``HiCacheFile._sharded_path``) or a line of the
store's journal is written, the file's own name stands. A conversation that goes on behind such a beginning stores its new pages under ``_R6``; the beginning is there and is not stored again.

This is not the byte layout: that has a generation of its own (``hicache_storage.L3_FORMAT_GENERATION``) and refuses the start. A later rule: a new marker here, the present one joins the old ones. IT MUST NOT READ
``_r<number>``: a server of the rule ``_r2`` puts its own markers in the place of every such one it meets in a record, so names under another would be in none of its lists, and its start would take the files away
as orphans. What does not look like that it keeps as it stands (``of_every_rule`` does so with every name since)."""
from __future__ import annotations

import re
from typing import Iterable, Optional, Tuple

RULE = "_R6"
#: the marker of a file taken out of reading for good: what it holds may be another's (FORMHP-POOL-REBUILD: a list was found damaged before it had been right once in that start, so nobody can say since when).
#: Nothing is written or read under it. It stands among the old rules and stays there whatever rules follow: every start counts such a file, and takes it first when it needs room
LOCKED = "_RX"
OLD_RULES: Tuple[str, ...] = ("_R5", "_R3", "_r2", LOCKED, "")
#: those of them whose pages are still right: read where the present rule has none
GOOD_RULES: Tuple[str, ...] = ("_R5",)
#: the identity in a name's suffix: 16 hexadecimal digits between two "_" (``hicache_storage.compute_model_identity_hash``), and the marker behind it
_IDENTITY = re.compile("(?<=_)([0-9a-f]{16})(" + "|".join(re.escape(r) for r in (RULE, *OLD_RULES) if r) + ")?(?=_|$)")


def named(identity: Optional[str]) -> Optional[str]:
    """The identity as the names of today carry it."""
    return identity + RULE if identity else identity


def identities(name: str) -> Tuple[str, ...]:
    """The identities a file's name (or the end of one) carries, without their markers."""
    return tuple(m[1] for m in _IDENTITY.finditer(name))


def older(identity: str) -> Tuple[str, ...]:
    """The same identity as the names carried it under the rules before; nothing where it carries no marker at all."""
    return tuple(identity[: len(identity) - len(RULE)] + r for r in OLD_RULES) if RULE and identity.endswith(RULE) else ()


def still_good(identity: str) -> Tuple[str, ...]:
    """The same identity as the names carried it under the rules whose pages are still read (:data:`GOOD_RULES`)."""
    return tuple(identity[: len(identity) - len(RULE)] + r for r in GOOD_RULES) if RULE and identity.endswith(RULE) else ()


def read_under(suffix: str) -> Tuple[str, ...]:
    """The suffixes files that are read can end in: ``suffix`` itself, and under each rule whose pages are still right."""
    return tuple(dict.fromkeys((suffix, *(_under(suffix, r) for r in GOOD_RULES))))


def _under(suffix: str, rule: str) -> str:
    return _IDENTITY.sub(lambda m: m[1] + rule, suffix)


def locked(name: str, n: int = 0) -> str:
    """The name of a page's file (without its ending) once nobody may read it any more. ``n`` > 0: another one for the same page, told apart behind the hash -- the marker has to stand where it stands."""
    out = _under(name, LOCKED)
    if out == name:
        out = name + LOCKED                                    # (no identity in it: no start knows the name, so none reads it either)
    return re.sub(r"^[^._]*", lambda m: f"{m[0]}.x{n}", out, count=1) if n else out


def of_every_rule(suffixes: Iterable[str]) -> Tuple[str, ...]:
    """Each of ``suffixes`` under every rule, the present one first, and as it stands. A server writes down its own names alone; whichever of two servers wrote last, the other's files are known by this."""
    given = tuple(x for x in suffixes if x)
    return tuple(dict.fromkeys((*(_under(x, r) for x in given for r in (RULE, *OLD_RULES)), *given)))


def present(suffixes: Iterable[str]) -> Tuple[str, ...]:
    """Those of ``suffixes`` that are read: the ones of the present rule, or all where none carries it (a record from before the rule)."""
    every = tuple(suffixes)
    return tuple(x for x in every if any(m[2] == RULE for m in _IDENTITY.finditer(x))) or every
