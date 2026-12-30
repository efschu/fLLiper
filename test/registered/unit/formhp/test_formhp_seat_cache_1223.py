# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1223: a seat counts only the torch cache the driver can really get back.

Run 7 (cbfa805182), 23.12.2026: the 5090 fell below its 400-MiB line six times; three times it was a seat pair (702 MiB) that opened on cache nobody could return. ``_phys_fits`` counted the whole general
cache, ``empty_cache`` returns whole free segments only: "cache by census: general 523 (whole 83 returnable, split 439 pinned beside live blocks)".:
  856 MiB free, 429 of cache, one pair: let through, 151 MiB left: 813 free, 15 left, and cuMemCreate(10 MiB) failed.:
  two pairs, 363 left: those fitted with the 83 MiB, but nobody returned them -- the pair's pages are mapped without a line check. Now they go back before the map."""
from __future__ import annotations

import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402
import torch  # noqa: E402

import test_formhp_qwen_seat_room_1223 as RM  # noqa: E402
import test_formhp_sitze2k_1111 as K  # noqa: E402
from flliper.srt import formhp_chunk_fit as CF  # noqa: E402
from flliper.srt import formhp_kv_elastic as KE  # noqa: E402
from flliper.srt import formhp_pfpool as PP  # noqa: E402
from flliper.srt import formhp_seats as FS  # noqa: E402
from flliper.srt import formhp_vram_haus as VH  # noqa: E402
from flliper.srt.planner import graph_pool_ledger as GPL  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")
MIB, PAIR = 1 << 20, 702.0


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    from flliper.srt import formhp_chunk_fit as _cf

    monkeypatch.setattr(_cf, "_ACTIVE_FIT", [])      # (another file's width decision would price the smallest pass behind a pair: formhp_seats._next_page_mib)
    was = KE._INSTALLED["ex"]
    FS._WARM.update(pending=False, over=False, peak=0)
    yield
    FS._WARM.update(pending=False, over=False, peak=0)
    FS.reset_for_tests()
    VH.reset_for_tests()
    KE._INSTALLED["ex"] = was


def _card(monkeypatch, free, general, split, graph_split=510):
    """The real runtime beside torch's own counters: ``general`` MiB of cache in the general pool, ``split`` of them beside live blocks; the graph pools have split blocks of their own."""
    rt, _log, _boss = K._world(free, monkeypatch=monkeypatch)
    for k, v in dict(is_available=lambda: True, is_initialized=lambda: True, memory_allocated=lambda *a, **k: 44608 * MIB, memory_reserved=lambda *a, **k: (44608 + 1049 + general) * MIB,
                     memory_stats=lambda *a, **k: {"inactive_split_bytes.all.current": (split + graph_split) * MIB}).items():
        monkeypatch.setattr(torch.cuda, k, v)
    monkeypatch.setattr(CF, "graph_private_free_bytes", lambda: 1049 * MIB)
    monkeypatch.setattr(GPL, "last_graph_split_free_bytes", lambda: graph_split * MIB)
    monkeypatch.setattr(PP, "on", lambda: True)
    monkeypatch.setattr(PP, "kept_split_free_bytes", lambda: 0)
    monkeypatch.setattr(PP, "kept_free_bytes", lambda: 0)
    monkeypatch.setattr(rt, "_phys_floor_mib", lambda: 400.0)
    monkeypatch.setattr(rt, "_phys_beyond_mib", lambda: 0.0)
    monkeypatch.setattr(rt, "_pass_room_mib", lambda: 0.0)
    return rt


@pytest.mark.parametrize("free,left", [(856.0, 151), (813.0, 15)])
def test_the_seats_of_run_7_do_not_open_on_cache_that_stays(monkeypatch, free, left):
    pairs, rt = 1, _card(monkeypatch, free, 429, 346)
    assert rt._torch_cache_returnable_mib() == pytest.approx(83.0)
    ok, why = rt._phys_fits(pairs * PAIR)
    assert not ok and "returnable torch cache 83 MiB" in why, why               # the experts' coldest rows pay (the caller's room), as for any seat that finds no bytes
    monkeypatch.setattr(PP, "general_split_free_bytes", lambda t=None: 0)        # the counting before
    ok, why = rt._phys_fits(pairs * PAIR)
    assert ok and "returnable torch cache 429 MiB" in why and free - pairs * PAIR < 400.0


def _counters(m, general, split):
    """torch's counters as the seat's own reading finds them -- for that reading only: the map path beside it must not take this machine for one with a card."""
    real = FS.SeatRuntime._torch_cache_returnable_mib

    def read(self):
        with pytest.MonkeyPatch.context() as c:
            for k, v in dict(is_available=lambda: True, is_initialized=lambda: True, memory_allocated=lambda *a, **k: 44608 * MIB, memory_reserved=lambda *a, **k: (44608 + general()) * MIB,
                             memory_stats=lambda *a, **k: {"inactive_split_bytes.all.current": split() * MIB}).items():
                c.setattr(torch.cuda, k, v)
            c.setattr(CF, "graph_private_free_bytes", lambda: 0)
            c.setattr(GPL, "last_graph_split_free_bytes", lambda: 0)
            return real(self)

    m.setattr(FS.SeatRuntime, "_torch_cache_returnable_mib", read)


def test_the_coldest_expert_gives_its_place_instead(monkeypatch):
    """On the real distributor, seat runtime and arena: 856 MiB free, 429 of cache of which 346 beside live blocks, a pair of 702."""
    def world(split):
        with monkeypatch.context() as m:
            w = RM._World(m, over=456.0, grown=0)                         # the experts stand at their plan: nothing "above" it to give
            _counters(m, lambda: 429, lambda: split)
            k0 = w.ex.k
            assert w.free() == pytest.approx(856.0)
            got = w.want()
            return got, w.free(), k0 - w.ex.k

    seats, free, gave = world(346)
    assert seats == 8 and free >= 400.0 and gave >= 1                           # the seat opens, the 5090 keeps its line: the experts of whole levels went
    seats, free, gave = world(0)                                                # as it was counted before: every byte of the cache "returnable", 151 MiB were left on the device
    assert seats == 8 and free >= 400.0 and gave >= 1                           # qwen-1227: the cache goes home before the pages are laid, nothing comes, the experts pay (test_formhp_seat_cache_home_1227)


def test_what_was_counted_goes_back_to_the_driver_before_the_pages_are_mapped(monkeypatch):
    """The pairs fitted with the 83 MiB of whole segments, and nobody returned them: 363 MiB at the driver."""
    w, order = RM._World(monkeypatch, over=660.0, grown=0), []
    cache = [83]
    _counters(monkeypatch, lambda: 346 + cache[0], lambda: 346)

    def empty():
        order.append("empty_cache")
        w.rest, cache[0] = w.rest + cache[0], 0

    monkeypatch.setattr(torch.cuda, "empty_cache", empty)
    real = w.rt.mapper.submit
    monkeypatch.setattr(w.rt.mapper, "submit", lambda job: (order.append("map"), real(job))[1])
    assert w.free() == pytest.approx(1060.0)                                    # 1060 - 702 = 358 at the driver alone, 441 with what torch can return
    assert w.want() == 8 and order == ["empty_cache", "map"] and w.free() == pytest.approx(441.0) and w.rt.stats["cache_returned"] == 1


@pytest.mark.parametrize("how", ["stats", "key"])
def test_counters_that_cannot_be_read_count_no_cache_at_all(monkeypatch, how):
    rt = _card(monkeypatch, 1000.0, 429, 129)
    assert rt._torch_cache_returnable_mib() == pytest.approx(300.0)
    monkeypatch.setattr(torch.cuda, "memory_stats", (lambda *a, **k: 1 // 0) if how == "stats" else (lambda *a, **k: {}))
    assert PP.general_split_free_bytes() is None and rt._torch_cache_returnable_mib() == 0.0 and not rt._phys_fits(PAIR)[0]
    assert PP.pinned_general_bytes() == 0                                       # a pass's fit reads its own figure as before


def test_the_pass_pool_switched_off_pins_as_much(monkeypatch):
    rt = _card(monkeypatch, 856.0, 429, 346)
    monkeypatch.setattr(PP, "on", lambda: False)
    assert PP.pinned_general_bytes() == 0 and rt._torch_cache_returnable_mib() == pytest.approx(83.0)


def test_whole_segments_still_count(monkeypatch):
    rt = _card(monkeypatch, 900.0, 429, 129)
    ok, why = rt._phys_fits(PAIR)
    assert ok and "returnable torch cache 300 MiB" in why, why
    assert not _card(monkeypatch, 900.0, 0, 0)._phys_fits(PAIR)[0]
    assert _card(monkeypatch, 900.0, 300, 900)._torch_cache_returnable_mib() == 0.0                     # never below nothing
