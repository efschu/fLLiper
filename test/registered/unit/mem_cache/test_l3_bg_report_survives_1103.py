"""Boot 230ao3 (..._fa861408ee_1103_011415.D.log ~48060/~56150): 'Exception in thread l3_evictor' with
RuntimeError: OrderedDict mutated during iteration at _anchor_accounting_locked -- the ANCHOR REPORT of one BG
eviction round died on a live iteration of the index (the BG report runs its logging stretch WITHOUT _lock) and
took the whole eviction loop with it, so L3 stopped being brought down to cap x ratio. Port of the fix: the
accounting iterates a snapshot of the index (bounded copy retries), and one round of _bg_evictor_loop ending in a
raised report/batch is named + counted instead of killing the thread.
"""

import os
import threading
import time
from collections import OrderedDict
from unittest import mock

from flliper.srt.mem_cache.storage.file.lru_file_evictor import LRUFileEvictor

SHARED = "_K"
PAGE = 4096


def _ev(d):
    def _iter_existing():
        return iter(())

    with mock.patch.dict(os.environ, {"FLLIPER_PDFLIP_GROUP": "p"}):
        return LRUFileEvictor(d, SHARED, tp_rank=0, pp_rank=0, attn_cp_rank=0, writes_shared_keys=True,
                              scan_suffixes=(SHARED,), extra_config={"max_size": str(10 ** 9),
                                                                     "max_size_scope": "shared"},
                              writer_count=1, iter_existing=_iter_existing)


class _Book:
    """A book whose per-stem answer mutates the index -- exactly what a writer thread does beside an unlocked
    report: mutate while the report iterates."""

    def __init__(self, ev):
        self.ev = ev
        self.hard_calls = 0

    def __contains__(self, k):
        return True

    def hard_protected(self, k):
        self.hard_calls += 1
        self.ev._lru["late" + str(self.hard_calls) + ".mamba"] = 11
        return False

    def protected(self, k):
        return False

    def is_surplus(self, k):
        return False

    def stats(self):
        return {"anchors": self.hard_calls}


def _wait_for(pred, timeout=3.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if pred():
            return True
        time.sleep(0.01)
    return False


def test_anchor_report_survives_a_writer_mutating_the_index(tmp_path):
    ev = _ev(str(tmp_path))
    ev._lru = OrderedDict((f"s{i}.mamba", i + 1) for i in range(6))
    book = _Book(ev)
    ev._anchor_book = book
    ev._anchor_skips, ev._anchor_surplus = 1, 0  # cur != _anchor_logged -> the report line builds now
    ev._anchor_report()  # OLD shape raised RuntimeError here and the BG thread died with it
    assert ev._anchor_logged == (1, 0)
    assert book.hard_calls == 6  # every snapshot row was accounted; the late writes did not re-enter the loop
    assert len(ev._lru) > 6      # the mutations really landed beside the report


def test_bg_evictor_loop_continues_after_a_raising_report(tmp_path):
    ev = _ev(str(tmp_path))

    def _boom(t0, reclaimed, before):
        raise RuntimeError("report boom")

    ev._bg_evict_batch = lambda before: (1, 2, True)
    ev._bg_evict_report = _boom
    t = threading.Thread(target=ev._bg_evictor_loop, daemon=True)
    t.start()
    ev._bg_evict_event.set()
    assert _wait_for(lambda: ev._bg_report_errors >= 1), "first raising round was not counted"
    ev._bg_evict_event.set()  # the SAME thread must take the NEXT kick after a failed round
    assert _wait_for(lambda: ev._bg_report_errors >= 2), "loop died with the first failed round"
    assert t.is_alive()
