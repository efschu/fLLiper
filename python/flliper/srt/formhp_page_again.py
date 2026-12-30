# SPDX-License-Identifier: Apache-2.0
"""FORMHP-PAGE-AGAIN (qwen-1226): a K/V page that goes from the disk past the full host cache to the card, and does not come as it was written, is computed again. Its request gets its answer a little later; the server goes on.

WHERE IT MATTERS. Every other page is read into the host cache first and looked at before anybody names it (mem_cache/storage/file/pageio.c, PAGE-SUM): a wrong one is not there, and the prompt is computed from it on. A page that goes past
the full cache (pdflip/kv_passthrough) is read when the pass that stands on it has been put together: its request is admitted, its node is in the tree, its rows on the card are taken. A page that could not be read ended the server at this
point, by name; a wrong one was not seen.

WHAT HAPPENS, all of it on the scheduler's thread and before the pass is launched:
  1. The loader finds the page and asks :func:`kept`. The file is put aside, so that no lookup finds it again, and the load goes on: its events, locks and lists end as those of any load.
  2. The pass asks for its pages (mem_cache/common.alloc_for_extend -> :func:`check`). The tree's nodes that stand on the page are marked: no match enters them any more, and they are dropped as soon as nothing holds them
     (layers/moe/formhp_nan_purge.queue_nodes). The pass gets no pages, and the way back that a full pool has takes it back (pdflip/prefill_oom_retreat, FORMHP-PREFILL-DEFER): its requests stand in front of the queue again.
  3. Queued again, a request asks tree and disk again. They have what lies in front of the page; the rest is computed, and the page is written anew.

WHO LOADS has to say that he will look afterwards (:func:`asked`): the pass of the Form B host does, and its load ahead of the pass (formhp_preload). For everybody else, and where the way back or the marks are switched off
(FLLIPER_FORMHP_PREFILL_DEFER, FLLIPER_FORMHP_NAN_PURGE), the loader raises as before."""

from __future__ import annotations

import contextlib
import logging
from typing import Any, Dict, Iterator, List, Optional, Tuple

logger = logging.getLogger(__name__)

MARK = "FORMHP-PAGE-AGAIN"
KIND = "page-again"                      # of its records in formhp_nan_purge

#: disk pages (kv_passthrough's numbers) that were loaded and are not what was written: {page: what, status}. Scheduler thread only. Not empty = the next pass that asks for pages is taken back
BAD: Dict[int, Tuple[str, int]] = {}
_ASKED: List[Any] = []                   # the scheduler that will look, while it loads
_N = {"pages": 0, "passes": 0}


@contextlib.contextmanager
def asked(sched: Any) -> Iterator[None]:
    """Around a load: ``sched`` asks for pages afterwards (:func:`check`), and before that nothing reads the rows."""
    _ASKED.append(sched)
    try:
        yield
    finally:
        _ASKED.pop()


def way_back(sched: Any) -> bool:
    """Can a pass of ``sched`` be taken back, and can the nodes be marked? The Form B host alone, with a tree of its own."""
    from flliper.srt.layers.moe import formhp_nan_purge as purge
    from flliper.srt.pdflip import prefill_oom_retreat as back

    tree = getattr(sched, "tree_cache", None)
    return back.formhp_solo_host(sched) and back._formhp_applies(sched)[0] and purge.on() and int(getattr(tree, "tp_world_size", 1) or 1) <= 1


def kept(store: Any, bad: Dict[int, Tuple[int, Optional[str]]], what: str) -> bool:
    """A loader's question: these disk pages, ``{page: (pageio's status, its file)}``, did not come as they were written; ``what`` = "kv" / "index". Their files are put aside in any case: a server that ends over one would otherwise find it at the next start.
    -> True: go on, somebody looks afterwards; False: nobody will, stop by name."""
    from flliper.srt.mem_cache.hicache_storage import PoolName
    from flliper.srt.pdflip import kv_passthrough as kd

    aside = getattr(store, "_l3_page_wrong", None)
    for d, (status, path) in bad.items():
        e = kd.REGISTRY.entry(d)
        if callable(aside) and e is not None:
            stem = e.stem if what == "kv" else store._get_suffixed_key(store._log_key(PoolName.QSA_INDEXER, e.key))
            aside(stem, path, f"past-the-full-cache:{what}", int(status))
    if not _ASKED or not way_back(_ASKED[-1]):
        return False
    _N["pages"] += len(bad)
    BAD.update({int(d): (what, int(status)) for d, (status, _path) in bad.items()})
    return True


def nodes_on(tree: Any, pages: Any) -> List[Any]:
    """The tree's uppermost nodes whose K/V stands on one of these disk pages (their subtrees go with them)."""
    from flliper.srt.mem_cache.unified_cache_components.tree_component import BASE_COMPONENT_TYPE
    from flliper.srt.pdflip import kv_passthrough as kd

    out, stack, size = [], list(tree.root_node.children.values()), int(tree.page_size)
    while stack:
        node = stack.pop()
        rows = node.component_data[BASE_COMPONENT_TYPE].host_value
        if rows is not None and kd.any_disk(rows):
            rows = rows[kd.disk_mask(rows)]
            if not pages.isdisjoint(kd.pages_of_rows(rows, size)[0].unique().tolist()):
                out.append(node)
                continue
        stack.extend(node.children.values())
    return out


def check(tree: Any) -> None:
    """Where a pass gets its pages, while :data:`BAD` is not empty: no pages. Raises what a full pool raises (``PrefillOutOfPages``), with its own ``reason``."""
    from flliper.srt.layers.moe import formhp_nan_purge as purge
    from flliper.srt.mem_cache.common import PrefillOutOfPages

    bad = dict(BAD)
    BAD.clear()
    _N["passes"] += 1
    nodes = nodes_on(tree, set(bad))
    words = ", ".join(f"{what} {d} (status {s})" for d, (what, s) in list(bad.items())[:4])
    n = purge.queue_nodes(tree, nodes, f"{len(bad)} page(s) of the disk store did not come as they were written: {words}", KIND)
    logger.error("%s pass %d is taken back before its launch: %d page(s) that went from the disk past the full host cache did not come as they were written (%s; status 5 = other bytes, 3 = the file ended early, 4 = it could not be read). %d node(s) of the "
                 "tree stand on them and are matched no more; the requests go back to the queue and compute what is missing (%d pages since the start)", MARK, _N["passes"], len(bad), words, n, _N["pages"])
    exc = PrefillOutOfPages(f"{MARK}: {len(bad)} page(s) of the disk store did not come as they were written", need=0, free=0)
    exc.reason = "page_not_as_written"
    raise exc


def _reset_for_tests() -> None:
    BAD.clear()
    _ASKED.clear()
    _N.update(pages=0, passes=0)
