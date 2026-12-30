# SPDX-License-Identifier: Apache-2.0
"""What the graph pools hold free is read again once memory has gone back to the driver (formhp_chunk_fit.graph_private_refresh; formhp_side_mem.segments).

A decision takes that figure off the room of the coming pass, whichever model runs. It is the larger of two readings, a record and a census, each as old as the list of segments behind it:
  * start 43 of the DeepSeek-V4.1 (27.12.): a pass pool with 3 000 MiB free was dropped, the census behind it took a list from before, nobody kept the pool any more: 3 217 MiB of "graph" memory instead of
    217. The prompt's second piece found room for one row, the pool went, and the prompt took three pieces;
  * the same start, 100 962 tokens: 650 MiB of a pool that was gone stood in the last record for 25 pieces, because none came high enough for a new one."""
from __future__ import annotations

import os
import sys
import time
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
from flliper.srt import formhp_pfpool as pp  # noqa: E402
from flliper.srt import formhp_side_mem as sm  # noqa: E402
from flliper.srt.planner import graph_pool_ledger as gpl  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

MIB = 1 << 20
#: (pool, MiB of its segments, MiB live in them): the general pool, the graphs' (201 free), one more of theirs (16 free)
GENERAL, GRAPH, TAG = ((0, 0), 13280, 12797), ((0, 3), 202, 1), ((2, 0), 24, 8)
DROPPED = ((0, 5), 3794, 794)


class Torch:
    """torch's allocator as far as it is asked: the segments, the counters, how often the list was walked."""

    def __init__(self, *segments):
        self.segments, self.back, self.made, self.walks = list(segments), 0, 0, 0
        self._C = types.SimpleNamespace(_cuda_memoryStats=self.stats)
        self.cuda = types.SimpleNamespace(current_device=lambda: 0, current_stream=lambda *a: types.SimpleNamespace(cuda_stream=7), memory_snapshot=self.walk, mem_get_info=lambda *a: (2000 * MIB, 32111 * MIB),
                                          memory_reserved=lambda *a: self.sum(1), memory_allocated=lambda *a: self.sum(2), max_memory_allocated=lambda *a: self.sum(2), is_available=lambda: True)

    def sum(self, i):
        return sum(s[i] for s in self.segments) * MIB

    def stats(self, _dev):
        n = lambda cur, up, down: {"current": cur, "allocated": up, "freed": down, "peak": cur}      # noqa: E731
        res, live = self.sum(1), self.sum(2)
        block, seg = n(self.made, self.made, 0), n(len(self.segments), len(self.segments) + 9, 9)
        return {"allocation": {"large_pool": block}, "active": {"large_pool": block}, "allocated_bytes": {"large_pool": n(live, live, 0), "all": n(live, live, 0)}, "segment": {"all": seg},
                "reserved_bytes": {"all": n(res, res + self.back * MIB, self.back * MIB)}, "inactive_split_bytes": {"all": n(0, 0, 0)}, "num_ooms": 0}

    def walk(self, *a, **k):
        self.walks += 1
        return [{"device": 0, "stream": 7, "segment_pool_id": pid, "total_size": size * MIB, "active_size": live * MIB, "allocated_size": live * MIB, "blocks": []} for pid, size, live in self.segments]

    def goes_back(self, *segments):
        """empty_cache: these segments go to the driver."""
        for s in segments:
            self.segments.remove(s)
            self.back += s[1]


@pytest.fixture
def world(monkeypatch):
    t, kept = Torch(GENERAL, GRAPH, TAG, DROPPED), [DROPPED[0]]
    monkeypatch.setitem(sys.modules, "torch", t)
    monkeypatch.setattr(pp, "kept_pool_ids", lambda: list(kept))
    monkeypatch.setattr(cf, "STREAMS", {"t": -1e18, "n": 0, "us_sum": 0.0, "us_last": 0.0, "last": None, "prev": {}, "same": 0, "idle_due": False, "idle_n": 0, "idle_key": None})
    monkeypatch.setattr(gpl, "_LAST_PRIVATE_FREE", {"bytes": None, "excluded": 0, "returned": None})
    monkeypatch.setattr(sm, "LAST", sm._Last())
    sm.LAST.sample = (time.monotonic(), 0, 0, 0, 0, 0, None, 0.0)                                    # (the side thread has begun: the lists are kept)
    return types.SimpleNamespace(torch=t, kept=kept)


def _census(w):
    return cf.streams_sample(w.torch, 0, 0, now=time.monotonic(), log=False, force=False)


def test_a_pool_just_dropped_and_a_list_from_before(world):
    """The list was read with the pool in it, the pool is dropped and goes back, the census takes what is there."""
    segs, how = sm.segments(world.torch)
    assert how in ("fast", "full") and len(segs) == 4
    world.torch.made += 1
    assert sm.segments(world.torch)[1] == "kept" and world.torch.walks == 1                          # blocks moved, no segment went: the young list serves, as before
    world.kept.clear()
    world.torch.goes_back(DROPPED)
    segs, how = sm.segments(world.torch)
    assert how != "kept" and len(segs) == 3, "the list names a segment the driver has back"
    c = _census(world)
    assert c["graph_free"] == (201 + 16) * MIB and cf.graph_private_free_bytes() == 217 * MIB


def test_a_census_that_outlived_the_pool(world):
    """The same with the census taken between the drop and the empty_cache: right at that moment -- nobody could take those bytes --, and wrong as soon as they are gone."""
    world.kept.clear()
    assert _census(world)["graph_free"] == (217 + 3000) * MIB and not cf.graph_private_refresh(world.torch)
    world.torch.goes_back(DROPPED)
    walks = world.torch.walks
    assert cf.graph_private_free_bytes() == 3217 * MIB
    assert cf.graph_private_refresh(world.torch) and cf.graph_private_free_bytes() == 217 * MIB and world.torch.walks == walks + 1
    assert not cf.graph_private_refresh(world.torch) and world.torch.walks == walks + 1              # it is of now: nothing is read again


def test_a_record_that_outlived_a_pool(world):
    """25 pieces of a long prompt under the record of the first one's end: 918 MiB, of them 650 of a pool that went back right behind it."""
    gone = ((0, 7), 650, 0)
    world.torch.segments.append(gone)
    assert cf._live_graph_private_record(gpl) is None and gpl._LAST_PRIVATE_FREE["returned"] == 0
    assert cf.graph_private_free_bytes() == (217 + 650) * MIB                                        # (the kept pass pool's 3 000 are left out)
    world.torch.goes_back(gone)
    walks = world.torch.walks
    assert cf.graph_private_refresh(world.torch) and cf.graph_private_free_bytes() == 217 * MIB
    assert world.torch.walks == walks + 1 and gpl.last_graph_split_free_bytes() == 217 * MIB


def test_a_census_of_now_stands_in_for_an_old_record_and_the_other_way_round(world):
    gone = ((0, 7), 650, 0)
    world.torch.segments.append(gone)
    cf._live_graph_private_record(gpl)
    world.torch.goes_back(gone)
    _census(world)
    walks = world.torch.walks
    assert cf.graph_private_free_bytes() == 867 * MIB
    assert cf.graph_private_refresh(world.torch) and cf.graph_private_free_bytes() == 217 * MIB and gpl.last_graph_split_free_bytes() == 217 * MIB
    cf.STREAMS["last"].update(graph_free=900 * MIB, returned=-1)                                     # the census is the old one now, the record is of now
    assert cf.graph_private_refresh(world.torch) and cf.graph_private_free_bytes() == 217 * MIB
    assert world.torch.walks == walks                                                                # nothing had to be read for either


def test_what_nobody_can_date_stands_as_before(world, monkeypatch):
    gpl._LAST_PRIVATE_FREE.update(bytes=900 * MIB, excluded=0, returned=None)                        # a record from before this figure existed
    assert not cf.graph_private_refresh(world.torch) and cf.graph_private_free_bytes() == 900 * MIB
    gpl._LAST_PRIVATE_FREE.update(returned=-5)
    monkeypatch.setattr(sm, "raw_counters", lambda torch=None: None)                                 # a torch without the raw counters
    assert sm.returned_bytes(world.torch) is None and not cf.graph_private_refresh(world.torch) and cf.graph_private_free_bytes() == 900 * MIB and world.torch.walks == 0


def test_the_decision_asks_in_front_of_both_places_it_reads_the_figure():
    import inspect

    s = inspect.getsource(cf.ChunkFit.decide)
    first, second = s.index("graph_private_refresh(torch)"), s.rindex("graph_private_refresh(torch)")
    assert first < s.index("_priv_t = min(") < second < s.index("priv = min(max(0, cache), graph_private_free_bytes())\n        # formhp-pleconv")
