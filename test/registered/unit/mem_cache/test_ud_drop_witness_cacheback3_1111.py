"""UD-DROP-WITNESS (formhp-cacheback3-1111): one line per un-backed leaf drop says whether capacity or the write-back queue is the bottleneck.

hf6o 12 / hf6q 15-16 ``MAMBA-EVICT-UNSECURED site=ud_drop`` losses (leaves of a running prefill dropped under room pressure, S83 free=19 of 15887). The line is
written before the drop releases anything and names: why the node is un-backed (backuped, write_through_pending_id, host copy, last refusal + age), the write-throughs
in flight, the controller's write / ack queues, the arena pool's pending claims and the arena's slots. Pure instrument: the drop itself is unchanged.
"""

import logging
import os
import sys
import time
from array import array

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from test_s92_detached_leaf_1020 import _tracker, world  # noqa: E402,F401

LOGGER = "flliper.srt.mem_cache.unified_radix_cache"


def _lines(caplog):
    return [m for m in caplog.messages if m.startswith("UD-DROP-WITNESS")]


def test_every_unbacked_drop_writes_one_witness_line_before_it_releases(world, caplog):
    from flliper.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

    caplog.set_level(logging.WARNING, LOGGER)
    UnifiedRadixCache._ud_witness_n = 0
    cache, alloc, a, b, c, F = world
    b._ud_last_refusal = ("arena_claim", time.monotonic() - 2.0)
    seen = {}
    real = cache._evict_component_and_detach_lru

    def spy(node, comp, **kw):
        seen.setdefault("lines_before_first_release", len(_lines(caplog)))
        return real(node, comp, **kw)

    cache._evict_component_and_detach_lru = spy
    cache._ud_drop_unbacked_leaf(b, _tracker(cache))
    assert seen["lines_before_first_release"] == 1, "the line is written BEFORE anything is released"
    ln = _lines(caplog)[0]
    assert "refusal=arena_claim@" in ln and "backuped=False" in ln and "inflight_wt=0" in ln, ln
    for key in ("write_queue=", "ack_queue=", "arena_pending=", "arena_slots=", "claimed=", "free=", "pool_refused_total=", "tokens="):
        assert key in ln, (key, ln)
    assert b.evicted or not cache._is_device_leaf(b), "the drop itself is unchanged"


def test_the_refusal_stamp_names_the_nodes_last_backup_refusal(world):
    cache, alloc, a, b, c, F = world
    cache._1421_refused("arena_claim", b)
    assert b._ud_last_refusal[0] == "arena_claim"


def test_the_witness_is_throttled_to_powers_of_two_after_64_and_never_raises(world, caplog):
    from flliper.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

    caplog.set_level(logging.WARNING, LOGGER)
    cache, alloc, a, b, c, F = world
    UnifiedRadixCache._ud_witness_n = 63
    for _ in range(40):                                        # n = 64 .. 103: 64 (<= 64) and 128 would be next; 65..127 silent
        UnifiedRadixCache._ud_drop_witness(cache, b)
    assert len(_lines(caplog)) == 1, [m[:60] for m in _lines(caplog)]
    UnifiedRadixCache._ud_witness_n = 127
    UnifiedRadixCache._ud_drop_witness(cache, b)               # 128: a power of two -> logged
    assert len(_lines(caplog)) == 2 and " n=128 " in _lines(caplog)[1]
    UnifiedRadixCache._ud_drop_witness(cache, object())        # a broken node: no exception
    UnifiedRadixCache._ud_witness_n = 0


def test_the_line_names_the_call_site(world, caplog):
    from flliper.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

    caplog.set_level(logging.WARNING, LOGGER)
    UnifiedRadixCache._ud_witness_n = 0
    cache, alloc, a, b, c, F = world

    def fake_nan_purge_caller():
        cache._ud_drop_unbacked_leaf(b, _tracker(cache))
    fake_nan_purge_caller()
    ln = _lines(caplog)[0]
    assert "site=_ud_drop_unbacked_leaf<fake_nan_purge_caller<" in ln or "site=fake_nan_purge_caller<" in ln, ln
