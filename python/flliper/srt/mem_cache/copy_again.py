# SPDX-License-Identifier: Apache-2.0
"""FORMHP-COPY-AGAIN (qwen-1224): nobody copies the same node from the card to the host RAM again and again.

ON THE METAL, three minutes with nothing running and nothing waiting: the idle publish copied recurrent states of 115 MB from the 5090, about 100 a second, 16 109 of them, 1.6 TB, and wrote 300 log lines a second.
45 states of our own measuring requests lay on the card, the host RAM has places for 16, and since FORMHP-L3-OWN such a state may leave the host RAM without a copy on the disk. Whoever had left counted as "not saved"
again, was copied again, and pushed the next one out.

Real conversations can get there as well: ``FLLIPER_FORMHP_L3D_PERSIST=0`` lets every state leave like that, and the store's cap takes the file of a state that is still on the card (in one start at least 512 of 832
copies were made anew for that reason, and each went to the disk once more). A full disk cannot: a page without its copy stays in the host RAM then, and the next claim is refused.

THE RULES. The first two are asked by the sweep behind the idle publish and its relatives (``UnifiedRadixCache.publish_unbacked_sweep``), the only place that comes back by itself:

* LET GO. A state whose copy was complete and is gone from host RAM and disk is not "to be saved" until a request uses it again: what took this copy takes the next one, too. If it may not go to the disk at all
  (``l3_own_requests.unwanted``), it never is. The card's own eviction copies it as ever (K15), and so does everybody who names the nodes he wants (a turn's end, a chunk, KV-DOWN). The flush, the last chance before
  the reset, copies it unless it may not go to the disk.
* THE LIMIT, whatever the reason: :data:`MOST` copies of a node between two uses, its state and its KV each for itself. Then it is left alone until a request uses it.
* ONE COPY MORE THAN THAT, whoever orders it, is an error line with the node's name, the number and who asked.

``FLLIPER_FORMHP_COPY_AGAIN`` (3, live from the switch file) is the limit; 0 = no rule at all, as before. The tree's thread only; nothing here reads a file, asks a card or waits."""
from __future__ import annotations

import collections
import logging
import os
import sys
from typing import Any

from flliper.srt.mem_cache import l3_own_requests as _own
from flliper.srt.mem_cache.home_stream import FRAME

logger = logging.getLogger(__name__)

MARK, ENV, MOST = "FORMHP-COPY-AGAIN", "FLLIPER_FORMHP_COPY_AGAIN", 3
STATE, KV = 1, 2                                         # places in a node's count: [its last use, copies of its state, copies of its KV, told]
STATS: "collections.Counter[str]" = collections.Counter()


def most() -> int:
    try:
        return max(0, int(os.environ.get(ENV) or MOST))
    except ValueError:
        return MOST


def _use(tree: Any, node: Any) -> tuple:
    """The node's last use. A flush counts anew: it is the last chance, and its rounds are bounded by itself."""
    return getattr(node, "last_access_time", None), bool(getattr(tree, "_pdflip_flush_spill", False))


def _name(tree: Any, node: Any) -> str:
    return "node %s (depth %d, %s)" % (getattr(node, "id", "?"), tree.pdflip_node_depth(node), str(node.hash_value[-1])[:12] if node.hash_value else "no name")


def _say(n: int) -> bool:
    return n <= 8 or n % 64 == 0


# -- the copies --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def ordered(tree: Any, node: Any, state: bool, kv: bool) -> None:
    """A copy of this node is on its way (``_track_write_through_node``: every one passes there)."""
    use = _use(tree, node)
    c = getattr(node, "_copies", None)
    if c is None or c[0] != use:
        c = node._copies = [use, 0, 0, False]
    c[STATE] += bool(state)
    c[KV] += bool(kv)
    lim = most()
    if lim and not c[3] and max(c[STATE], c[KV]) > lim:
        c[3] = True
        STATS["over"] += 1
        if _say(STATS["over"]):
            f, via = sys._getframe(1), []
            while f is not None and len(via) < 7:
                if f.f_code is not FRAME:
                    via.append(f.f_code.co_name)
                f = f.f_back
            logger.error("%s OVER n=%d: %s was copied from the card %d time(s) with its state and %d with its KV since a request last used it (limit %d); ordered by %s", MARK, STATS["over"], _name(tree, node),
                         c[STATE], c[KV], lim, "<".join(via))


def arrived(node: Any) -> None:
    """The copy of this node's state is complete in the host RAM."""
    node._state_copied_at = getattr(node, "last_access_time", None)


# -- the sweep -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def let_go(tree: Any, node: Any) -> bool:
    """This node's state is on the card only (the sweep has seen to that): was it copied before, and let go since?"""
    at = getattr(node, "_state_copied_at", None)
    if at is None or not most():
        return False
    kept_off = _own.unwanted(node.hash_value[-1])
    if not kept_off and _use(tree, node) != (at, False):
        return False
    if getattr(node, "_let_go_told", None) != at:
        node._let_go_told = at
        STATS["let_go"] += 1
        if _say(STATS["let_go"]):
            logger.info("%s LET-GO n=%d: the copy of the state of %s has left the host RAM and is not on the disk (%s); it is not copied again %s", MARK, STATS["let_go"], _name(tree, node),
                        "it may not go there" if kept_off else "the store's cap took it, or its write was lost", "before the card gives it up" if kept_off else "before a request uses it")
    return True


def too_often(tree: Any, node: Any, what: int) -> bool:
    """Has the sweep had its :data:`MOST` tries with this node?"""
    c, lim = getattr(node, "_copies", None), most()
    if c is None or not lim or c[what] < lim or c[0] != _use(tree, node):
        return False
    if not c[3]:
        c[3] = True
        STATS["stopped"] += 1
        if _say(STATS["stopped"]):
            logger.error("%s STOP n=%d: the %s of %s was copied from the card %d times since a request last used it and still counts as not saved; it is left alone until a request uses it (limit %d, %s)", MARK,
                         STATS["stopped"], "state" if what == STATE else "KV", _name(tree, node), c[what], lim, ENV)
    return True


def reset_for_tests() -> None:
    STATS.clear()
