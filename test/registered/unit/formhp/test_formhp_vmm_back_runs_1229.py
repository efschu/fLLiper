# SPDX-License-Identifier: Apache-2.0
"""FORMHP-VMM-BACK-RUNS (CPU only): what lent expert rows give back leaves a run of pages at a time -- one cuMemUnmap over the run, the replacement page under each of its pages, one cuMemSetAccess, then the handles.

The driver that stands in keeps the device's rules (v100lend_fakes): a range may hold several whole mappings side by side, never a part of one; access is given to what is mapped, all of it. Whatever it refuses, the arena
ends as it does page by page, no address is ever left without a mapping, and nothing is asked of it in runs again."""
from __future__ import annotations

import logging
import os
import random
import sys
import types
from unittest import mock

import pytest

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(__file__))

from flliper.srt.mem_cache import kv_vmm_backing as B  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402
from v100lend_fakes import FakeDriver, G, _fake_torch  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

PAGES = 48


@pytest.fixture()
def drv(monkeypatch):
    d = FakeDriver()
    monkeypatch.delenv(B.BACK_RUNS_ENV, raising=False)
    with mock.patch.multiple(B, _driver=lambda: d, torch=_fake_torch(), _corridor_preempt=lambda *a, **k: None):
        yield d


def _arena(sink=True):
    a = B.KvVmmArena(0, reserve_bytes=PAGES * G, commit_chunk_bytes=G, retain_handles=False, with_pool=False, sink=sink)
    a.commit_span(0, 0, PAGES * G)
    return a


def _calls(drv, name):
    return len(drv.log_of(name))


def _looks(a, drv):
    """What every page of the arena is on: its own memory, the replacement page, or nothing."""
    at = [drv.mapped(a.base + i * G) for i in range(PAGES)]
    return ["page" if h == a._sink_handle else "-" if h is None else "own" for h in at]


def _whole(a, drv):
    """The books say what the driver has, and no address is without a mapping."""
    looks = _looks(a, drv)
    assert "-" not in looks
    assert {i * G for i, x in enumerate(looks) if x == "page"} == a._sink_by_offset.get(0, set())
    assert [e[0] for e in a._extents_by_offset[0]] == [i * G for i, x in enumerate(looks) if x == "own"] and a._range_backed == G * looks.count("own")
    assert len(drv.handles) == looks.count("own") + 1 and drv.physical() == a._range_backed + G and drv.invalid_unmaps == 0


def test_a_run_of_pages_goes_with_one_unmap_and_one_access_call(drv):
    """MUTANT (each page by itself): 38 and 38 calls in front of a prompt that waits."""
    a = _arena()
    un, acc, rel = _calls(drv, "cuMemUnmap"), _calls(drv, "cuMemSetAccess"), _calls(drv, "cuMemRelease")
    assert a.decommit_span(0, 10 * G, PAGES * G) == 38 * G
    assert (_calls(drv, "cuMemUnmap") - un, _calls(drv, "cuMemSetAccess") - acc, _calls(drv, "cuMemRelease") - rel) == (1, 1, 38)
    _whole(a, drv)
    assert _looks(a, drv) == ["own"] * 10 + ["page"] * 38 and a.back_clock()["pages"] == 38
    a.commit_span(0, 10 * G, 20 * G)                             # .. and they come back over the page, one by one
    _whole(a, drv)
    a.close()
    assert drv.maps == {} and drv.handles == {} and drv.reserved == {}


def test_a_hole_ends_a_run_and_one_page_goes_as_ever(drv):
    a = _arena()
    a.decommit_span(0, 20 * G, 21 * G)
    un = _calls(drv, "cuMemUnmap")
    assert a.decommit_span(0, 18 * G, 25 * G) == 6 * G           # 18, 19 | 21 .. 24
    assert _calls(drv, "cuMemUnmap") - un == 2
    un = _calls(drv, "cuMemUnmap")
    assert a.decommit_span(0, 30 * G, 31 * G) == G and _calls(drv, "cuMemUnmap") - un == 1
    _whole(a, drv)


@pytest.mark.parametrize("call, nth, says", [("cuMemUnmap", 1, "cuMemUnmap"), ("cuMemMap", 1, "cuMemMap(sink)"), ("cuMemMap", 5, "cuMemMap(sink)"), ("cuMemSetAccess", 1, "cuMemSetAccess(sink)")])
def test_what_the_driver_refuses_goes_page_by_page_from_then_on(drv, caplog, call, nth, says):
    """MUTANTS (the run stays half gone: addresses without a mapping, or a page's handle released under rows that stand; it is asked again every time): the end is the one of page by page, said once."""
    a = _arena()
    with caplog.at_level(logging.WARNING, logger=B.logger.name):
        drv.fail_on(call, nth)
        assert a.decommit_span(0, 8 * G, 20 * G) == 12 * G
        _whole(a, drv)
        un = _calls(drv, "cuMemUnmap")
        assert a.decommit_span(0, 20 * G, 26 * G) == 6 * G and _calls(drv, "cuMemUnmap") - un == 6
    _whole(a, drv)
    assert _looks(a, drv) == ["own"] * 8 + ["page"] * 18 + ["own"] * 22
    said = [r.getMessage() for r in caplog.records if "side by side" in r.getMessage()]
    assert len(said) == 1 and says in said[0] and "12 mappings" in said[0]


def test_a_refused_unmap_that_took_some_of_them_all_the_same(drv):
    """RED before: the pages that had gone were unmapped once more by themselves, the driver said no, and they stayed without a mapping."""
    a, unmap = _arena(), drv.cuMemUnmap
    drv.cuMemUnmap = lambda va, size: unmap(va, size) if size == G else (unmap(va, size // (2 * G) * G), ("no",))[1]
    assert a.decommit_span(0, 8 * G, 20 * G) == 12 * G
    _whole(a, drv)
    assert drv.invalid_maps == 6


@pytest.mark.parametrize("own", [True, False])
@pytest.mark.parametrize("call", ["cuMemMap", "cuMemSetAccess"])
def test_one_page_that_cannot_be_covered_stays_and_the_others_go(drv, caplog, call, own):
    """The driver never puts the replacement page there. RED before: the way back ended at the first refusal, and the pages behind it were left without a mapping. ``own`` = it takes the page's own memory back."""
    a = _arena()
    bad = a.base + 11 * G
    drv.refuse = lambda name, va, size, handle: name == call and va <= bad < va + size and (handle == a._sink_handle or not own)
    with caplog.at_level(logging.WARNING, logger=B.logger.name), pytest.raises(RuntimeError, match=call):
        a.decommit_span(0, 8 * G, 20 * G)
    looks = _looks(a, drv)
    assert looks[8:11] == ["page"] * 3 and looks[12:20] == ["page"] * 8, "one page is no reason to leave another without a mapping"
    assert [e[0] // G for e in a._extents_by_offset[0]] == [*range(8), 11, *range(20, PAGES)] and a._range_backed == (PAGES - 11) * G
    assert a._sink_by_offset[0] == {i * G for i in range(8, 20) if i != 11}
    if own:
        _whole(a, drv)
        drv.refuse = None
        assert a.decommit_span(0, 8 * G, 20 * G) == G            # the next one takes it along
        _whole(a, drv)
    else:
        assert [r for r in caplog.records if r.levelno == logging.ERROR and "nothing may read that VA" in r.getMessage()]


def test_behind_an_event_every_page_goes_by_itself(drv):
    """The card may be at work: a page is without memory for as short as it was."""
    a, ev = _arena(), types.SimpleNamespace(synchronize=lambda: None)
    un = _calls(drv, "cuMemUnmap")
    assert a.decommit_span(0, 0, 6 * G, after=ev) == 6 * G and _calls(drv, "cuMemUnmap") - un == 6
    _whole(a, drv)


def test_the_switch_and_an_arena_without_a_replacement_page(drv, monkeypatch):
    from flliper.srt import formhp_pf2b_switches as SW

    assert B.BACK_RUNS_ENV in SW.NAMES and B.back_runs_on()
    a = _arena()
    monkeypatch.setenv(B.BACK_RUNS_ENV, "0")                     # (also in a running server: read at every give-back)
    un = _calls(drv, "cuMemUnmap")
    assert a.decommit_span(0, 0, 6 * G) == 6 * G and _calls(drv, "cuMemUnmap") - un == 6
    monkeypatch.setenv(B.BACK_RUNS_ENV, "1")
    _whole(a, drv)
    b = _arena(sink=False)
    un = _calls(drv, "cuMemUnmap")
    assert b.decommit_span(0, 0, 6 * G) == 6 * G and _calls(drv, "cuMemUnmap") - un == 6


@pytest.mark.parametrize("seed", range(6))
def test_any_order_of_give_backs_and_returns_ends_as_page_by_page_does(seed):
    ends = []
    for runs in ("1", "0"):
        d, rng = FakeDriver(), random.Random(seed)
        with mock.patch.multiple(B, _driver=lambda d=d: d, torch=_fake_torch(), _corridor_preempt=lambda *a, **k: None), mock.patch.dict(os.environ, {B.BACK_RUNS_ENV: runs}):
            a, looks = _arena(), []
            for _ in range(60):
                lo = rng.randrange(PAGES)
                hi = min(PAGES, lo + rng.randrange(1, 20))
                (a.decommit_span if rng.random() < 0.6 else a.commit_span)(0, lo * G, hi * G)
                _whole(a, d)
                looks.append(_looks(a, d))
        ends.append((looks, a._committed_by_offset[0], a.sunk_bytes))
    assert ends[0] == ends[1]
