# SPDX-License-Identifier: Apache-2.0
"""formhp-yarn-deadpath-1201 (433): at a YaRN stage crossing the session's OLD path is dead weight -- it goes first, and without a backup.

Measured Z1E60 30.11. (transition 2 -> 3 at 524k tokens, PF2b on three cards): after ``retract`` the session's old path (524k tokens whose
keys carry the old stage's rotation) stayed in the tree as the MOST recently used cache, so the LRU peel took it last, and each of its leaves was to be
written back before it left (``_evict_device_leaf``: write_backup first; ``#1421 BACKUP-REFUSED`` 59 times, arena_claim / arena_room / parent_unbacked).
PF2b asks 245 760 free token slots per pass at once (today's path: 16 320): "paged extend allocation of 245760 tokens failed after an eviction the pool
did not receive; peeling further delivered 37440 tokens", the KV stage grew 589 824 -> 851 968 (pinned, the scheduler thread held 1.75 s) and then
1 114 112 / 1 376 256 / 1 638 400 were refused (``cuMemCreate(host NUMA) failed`` six times, "Prefill out of memory" three times, host load 35.8).

``mark`` (called right after the crossing's ``release_req``): the nodes that belong to this path ALONE (no other continuation, no lock) are flagged dead
and moved to the cold end of every LRU list, the deepest coldest. ``drop_now`` (asked by ``_evict_device_leaf`` before the write-back): a dead, un-backed
leaf without children is deleted by the tree's own unbacked drop (``_ud_drop_unbacked_leaf``) -- no backup of keys nobody of this session can read again.
A backed dead node takes the ordinary way (its device rows leave at once). ``FLLIPER_FORMHP_YARN_DEAD_PATH=0`` = as before."""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, Tuple

logger = logging.getLogger(__name__)

ENV = "FLLIPER_FORMHP_YARN_DEAD_PATH"
MARK = "FORMHP-YARN-DEADPATH"
FLAG = "_formhp_rope_dead"
STATS: Dict[str, int] = {"paths": 0, "marked_nodes": 0, "marked_tokens": 0, "dropped_nodes": 0, "dropped_tokens": 0, "shared_stops": 0, "lock_stops": 0}


def on() -> bool:
    return str(os.environ.get(ENV, "1") or "1").strip().lower() not in ("0", "false", "off", "no")


def reset_for_tests() -> None:
    for k in STATS:
        STATS[k] = 0


def _locked(node: Any) -> bool:
    for cd in getattr(node, "component_data", None) or ():
        if int(getattr(cd, "lock_ref", 0) or 0) > 0 or int(getattr(cd, "host_lock_ref", 0) or 0) > 0:
            return True
    return False


def _tokens(node: Any) -> int:
    try:
        return int(len(node.key)) if getattr(node, "key", None) is not None else 0
    except Exception:  # noqa: BLE001
        return 0


def _to_cold_end(lru: Any, node: Any) -> bool:
    """Move ``node`` to the least-recently-used end of one LRU list (the tail side: ``get_lru_no_lock`` walks back from the tail)."""
    try:
        if not lru.in_list(node):
            return False
        lru._remove_node(node)
        lru._add_node_after(lru.tail.lru_prev[lru._pt], node)
        return True
    except Exception:  # noqa: BLE001 -- an order hint only: the node keeps its place
        return False


def mark(tree: Any, node: Any, rid: Any = "?", old_stage: int = 0) -> Tuple[int, int]:
    """After the crossing's release: flag the old path's exclusive nodes dead and make them the coldest. -> (nodes, tokens). Never raises."""
    try:
        if not on() or tree is None or node is None:
            return 0, 0
        root = getattr(tree, "root_node", None)
        chain = []
        cur, child, why = node, None, "root"
        while cur is not None and cur is not root and getattr(cur, "parent", None) is not None:
            kids = getattr(cur, "children", None) or {}
            if len(kids) > (0 if child is None else 1) or (child is not None and next(iter(kids.values())) is not child):
                why = "shared"      # another continuation hangs here: the node is not this path's alone
                STATS["shared_stops"] += 1
                break
            if _locked(cur):
                why = "locked"      # another request reads it
                STATS["lock_stops"] += 1
                break
            chain.append(cur)
            child, cur = cur, cur.parent
        if not chain:
            return 0, 0
        lists = list((getattr(tree, "lru_lists", None) or {}).values())
        toks = 0
        for nd in reversed(chain):      # shallowest first: each deeper node lands nearer the cold end -- the leaf goes first
            setattr(nd, FLAG, True)
            toks += _tokens(nd)
            for lru in lists:
                _to_cold_end(lru, nd)
        STATS["paths"] += 1
        STATS["marked_nodes"] += len(chain)
        STATS["marked_tokens"] += toks
        logger.info("%s rid=%s stage %d left: %d node(s) / %d tokens of the old path are dead (keys with the old rotation) -- first in the eviction "
                    "order, dropped without a backup; stopped at: %s (paths=%d; %s=0 = as before)", MARK, str(rid), int(old_stage), len(chain), toks,
                    why, STATS["paths"], ENV)
        return len(chain), toks
    except Exception as exc:  # noqa: BLE001 -- the crossing goes on as before
        logger.warning("%s mark failed (%s: %s): the old path is evicted the ordinary way", MARK, type(exc).__name__, exc)
        return 0, 0


def drop_now(tree: Any, node: Any, tracker: Dict[Any, int]) -> bool:
    """``_evict_device_leaf``, before the write-back of an un-backed leaf: a dead leaf without children is deleted. True = done (the caller returns)."""
    if not getattr(node, FLAG, False) or not on():
        return False
    if getattr(node, "children", None) or getattr(node, "write_through_pending_id", None) is not None or _locked(node):
        return False
    before = sum(int(v) for v in tracker.values())
    tree._ud_drop_unbacked_leaf(node, tracker)
    got = sum(int(v) for v in tracker.values()) - before
    STATS["dropped_nodes"] += 1
    STATS["dropped_tokens"] += max(0, got)
    n = STATS["dropped_nodes"]
    if n <= 4 or (n & (n - 1)) == 0:
        logger.info("%s DROP n=%d node=%s freed=%d (total %d): a leaf of a path left at a stage crossing went without a backup", MARK, n,
                    getattr(node, "id", "?"), got, STATS["dropped_tokens"])
    return True
