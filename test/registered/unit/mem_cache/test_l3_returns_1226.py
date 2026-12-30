# SPDX-License-Identifier: Apache-2.0
"""FORMHP-L3-RETURN (qwen-1226): one line a request says what was read from the disk for it, and whether it was checked.

The C helper itself, files on a real filesystem, the store's own readers above it (the fixtures of test_page_sum_1226): every way a page or a recurrent state comes back is counted for the request it is read for, and for that one alone, also
while another request reads."""

from __future__ import annotations

import inspect
import os
import threading
import time
import types

import pytest
import torch

import test_page_sum_1226 as W
from flliper.srt.mem_cache import anchor_async_read as AA
from flliper.srt.mem_cache import hicache_storage as HS
from flliper.srt.mem_cache import l3_returns as R
from flliper.srt.mem_cache.canonical_page_store import CanonicalExtentWindow
from flliper.srt.mem_cache.storage.file import pageio
from flliper.srt.mem_cache.storage.file.hicache_arena import ShmArena
from flliper.srt.pdflip import kv_passthrough as KD
from flliper.test.ci.ci_register import register_cpu_ci
from test_page_sum_1226 import _on, d, pio  # noqa: F401 -- fixtures

register_cpu_ci(est_time=15, suite="base-a-test-cpu")
pytestmark = W.pytestmark
TOTAL, BIG = W.TOTAL, W.BIG


@pytest.fixture(autouse=True)
def _fresh():
    R._book.clear()
    yield
    R._book.clear()


def said(rid, pages=(0, 0, 0, 0, 0), states=(0, 0, 0), way="-", sums="on"):
    return ("FORMHP-L3-RETURN rid=%s pages right=%d without_sum=%d part=%d wrong=%d again=%d | states right=%d without_sum=%d wrong=%d way=%s | sums=%s"
            % (rid, *pages, *states, way, sums))


def three(be, pio, prefix):
    """Three pages of the store: right, written before there were sums, damaged. -> (keys, stems, paths)"""
    ks = [prefix + k for k in W.keys(3)]
    paths = [W.put(be, pio, k, W.page(i)) for i, k in enumerate(ks)]
    os.removexattr(paths[1], W.ATTR)
    W.change(paths[2])
    return ks, [be._get_suffixed_key(k) for k in ks], paths


def targets(n, total=TOTAL):
    return [torch.zeros(total, dtype=torch.uint8) for _ in range(n)]


@pytest.mark.parametrize("how", ["one", "threads", "threads past the cache", "held"])
def test_requests_that_read_at_the_same_time_have_each_their_own_numbers(pio, d, how):  # noqa: F811
    """a's pages have a sum, b's have none, and a third thread reads for nobody."""
    n, rounds, before = 12, 30, W.counts(pio)
    files = {who: [f"{d}/{who}{i}{W.SFX}.bin" for i in range(n)] for who in "abc"}
    for who, paths in files.items():
        for p in paths:
            assert W.write(pio, p, W.page(1)) == 0
            if who == "b":
                os.removexattr(p, W.ATTR)
    go = threading.Barrier(3)

    def reads(who):
        _raw, out = W.aligned(n * TOTAL)
        at = [out[i * TOTAL:].data_ptr() for i in range(n)]
        args = (files[who], [TOTAL] * n, [((0, TOTAL),)] * n, at, False)
        fds = [os.open(p, os.O_RDONLY) for p in files[who]]
        go.wait(20)
        with R.of(who) if who != "c" else R.to(None):
            for _ in range(rounds):
                got = pio.read_pages(*args) if how == "one" else pio.read_fds(fds, [0] * n, [TOTAL] * n, at, files[who])[0] if how == "held" else pio.read_pages_mt(*args, 4, direct=how != "threads")
                assert got == [0] * n
        for fd in fds:
            os.close(fd)

    ts = [threading.Thread(target=reads, args=(who,)) for who in "abc"]
    for t in ts:
        t.start()
    for t in ts:
        t.join(60)
    all_ = n * rounds
    assert R.end("a") == said("a", (all_, 0, 0, 0, 0)) and R.end("b") == said("b", (0, all_, 0, 0, 0)) and R.end("c") is None
    c = W.counts(pio, before)
    assert (c["right"], c["bare"]) == (2 * all_, all_), "the process's own numbers are what they were"


@pytest.mark.parametrize("way", ["the fill", "the fill page by page", "a batch", "one"])
def test_pages_read_for_a_request_are_counted_for_it(pio, d, way, caplog, monkeypatch):  # noqa: F811
    if way == "the fill page by page":
        monkeypatch.setenv(HS.L3_READ_MT_ENV, "0")               # (a pool's threads read them)
        monkeypatch.setattr(HS, "L3_PARALLEL_MIN_PAGES", 2)
    arena = ShmArena(f"{d}/arena.bin", TOTAL, 8)
    be = W.store(f"{d}/l3", arena if way.startswith("the fill") else None)
    ks, stems, _paths = three(be, pio, "")
    with R.of("r"):
        if way.startswith("the fill"):
            be.arena_fill_from_disk(arena, stems, TOTAL)
        elif way == "a batch":
            assert [x is not None for x in be.batch_get(ks, targets(3))] == [True, True, False]
        else:
            assert [be.get(k, t) is not None for k, t in zip(ks, targets(3))] == [True, True, False]
    assert R.now() is None
    with caplog.at_level("INFO"):
        assert R.end("r") == said("r", (1, 1, 0, 1, 0)) and R.end("r") is None, "said once"
    assert [r.getMessage() for r in caplog.records if r.getMessage().startswith("FORMHP-L3-RETURN rid=")] == [said("r", (1, 1, 0, 1, 0))]


def test_a_page_opened_for_a_request_is_read_for_it_whoever_loads_it(pio, d):  # noqa: F811
    """KV-DURCHLAUF: host RAM is full, the files are held open and read when the rows are loaded, two requests' in one load, by a thread that reads for nobody. Their index pages likewise."""
    be = W.store(f"{d}/l3")
    be.canonical_qsa_page = CanonicalExtentWindow(TOTAL, ((0, TOTAL),))
    ds = []
    for rid in ("r", "s"):
        ks, stems, paths = three(be, pio, rid)
        with R.of(rid):
            ds += KD.REGISTRY.alloc(ks, stems, paths, TOTAL)
    try:
        entries = [KD.REGISTRY.entry(x) for x in ds]
        _raw, out = W.aligned(6 * TOTAL)
        mixed = [0, 3, 1, 4, 2, 5]
        assert KD.read_pages([entries[i] for i in mixed], [out[i * TOTAL:].data_ptr() for i in mixed], TOTAL) == [0, 0, 0, 0, 5, 5]
        for i in range(6):
            assert i % 3 == 2 or torch.equal(out[i * TOTAL:(i + 1) * TOTAL], W.page(i % 3))
        assert R.now() is None
        # the index pages of the two right ones of each: one as it was written, one without a sum
        index = [W.put(be, pio, e.key + HS._QSA_TAIL, W.page(9)) for e in entries]
        for i in (1, 4):
            os.removexattr(index[i], W.ATTR)
        ok = [0, 1, 3, 4]
        assert KD.REGISTRY.attach_qsa_many([ds[i] for i in ok], [index[i] for i in ok], [False] * 4) == [True] * 4
        stage = torch.zeros((4, TOTAL), dtype=torch.uint8)
        be.kv_dl_read_qsa_pages([ds[i] for i in ok], stage)
        assert all(torch.equal(row, W.page(9)) for row in stage)
    finally:
        KD.REGISTRY.release(ds)
    assert R.end("r") == said("r", (2, 2, 0, 1, 0)) and R.end("s") == said("s", (2, 2, 0, 1, 0))


@pytest.mark.parametrize("what, states", [("right", (1, 0, 0)), ("no checksum", (0, 1, 0)), ("a bit", (0, 0, 1)), ("no number", (1, 0, 1))])
@pytest.mark.parametrize("way", ["host-ram", "past"])
def test_a_state_is_counted_with_the_way_it_came(pio, d, monkeypatch, way, what, states):  # noqa: F811
    monkeypatch.setattr(HS, "_STATE_LAYOUTS", {BIG: [[(0, BIG, 4, "f4")]]})
    monkeypatch.setattr(HS.HiCacheFile, "_l3_csum_bad_n", 0, raising=False)
    arena = ShmArena(f"{d}/states.bin", BIG, 2)
    be, key = W.store(f"{d}/l3", arena if way == "host-ram" else None), W.keys(1)[0] + HS._MAMBA_TAIL
    be.canonical_mamba_blob = CanonicalExtentWindow(BIG, ((0, BIG),))
    W.state(be, key, 1, what)
    with R.of("r"):
        if way == "host-ram":
            got = be.arena_fill_from_disk(arena, [be._get_suffixed_key(key)], BIG)[0]
        else:
            got = be.get(key, targets(1, BIG)[0])
    assert (got is not None) is (states[2] == 0)
    assert R.end("r") == said("r", states=states, way=way)


def test_both_ways_and_a_page_read_in_part(pio, d, monkeypatch):  # noqa: F811
    with R.of("r"):
        R.state("right", "past")
        R.state("without_sum", "host-ram")
        path = f"{d}/k{W.SFX}.bin"
        assert W.write(pio, path, W.page()) == 0
        into = targets(1)                                        # (held for as long as the helper writes there)
        assert pio.read_pages([path], [TOTAL], [((0, TOTAL // 2),)], [into[0].data_ptr()], False) == [0]
        assert torch.equal(into[0][: TOTAL // 2], W.page()[: TOTAL // 2]) and not into[0][TOTAL // 2:].any()
    monkeypatch.setenv(pageio.SUM_ENV, "0")
    assert R.end("r") == said("r", (0, 0, 1, 0, 0), (1, 1, 0), "host-ram+past", "OFF"), "pages read while the switch is off are not counted, and the line says that it is"


def test_who_got_nothing_from_the_disk_has_no_line_and_the_oldest_are_forgotten(pio, d, monkeypatch, caplog):  # noqa: F811
    path = f"{d}/k{W.SFX}.bin"
    assert W.write(pio, path, W.page()) == 0 and W.read(pio, path, "threads")[0] == 0
    R.state("right", "past")                                     # (nobody's)
    with caplog.at_level("INFO"):
        with R.of("nothing"):
            pass
        assert R.end("nothing") is None and R.end("never seen") is None and R.end(None) is None and not R._book
        with R.of(None):
            assert R.now() is None and W.read(pio, path, "one")[0] == 0
    assert not caplog.records and not R._book
    monkeypatch.setattr(R, "MOST", 3)
    for rid in range(5):
        with R.of(rid):
            assert W.read(pio, path, "one")[0] == 0
    assert list(R._book) == ["2", "3", "4"]
    with R.of(3):                                                # it goes on where it was
        with R.of(4):
            assert W.read(pio, path, "one")[0] == 0
        assert W.read(pio, path, "one")[0] == 0
    assert W.read(pio, path, "one")[0] == 0                      # (nobody's, on the same thread)
    assert R.end(3) == said(3, (2, 0, 0, 0, 0)) and R.end("4") == said(4, (2, 0, 0, 0, 0))


def test_the_state_only_read_names_its_request():
    seen, done = [], threading.Event()

    def batch_get_v2(transfers):
        seen.append(R.now())
        R.state("right", "past")
        done.set()
        return {"mamba": [True]}

    job, worker = AA.Job("alone", 64, object(), types.SimpleNamespace(batch_get_v2=batch_get_v2), "mamba"), AA._Worker()
    worker.submit(job)
    worker._q.put(None)
    assert done.wait(20)
    for _ in range(200):
        if job.done:
            break
        time.sleep(0.01)
    assert job.ok and seen[0] is not None and R.end("alone") == said("alone", states=(1, 0, 0), way="past")


def test_every_place_that_reads_for_a_request_says_so_and_its_end_is_told():
    from flliper.srt.managers.cache_controller import HiCacheController
    from flliper.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

    tree = inspect.getsource(UnifiedRadixCache)
    assert tree.count("backend.batch_get_v2([transfer])") == tree.count('with _l3_returns.of(getattr(req, "rid", None)):\n                    ok = bool((backend.batch_get_v2([transfer])') == 2
    assert '_l3_returns.end(getattr(req, "rid", None))' in inspect.getsource(UnifiedRadixCache.cache_finished_req)
    loop = inspect.getsource(HiCacheController)
    assert loop.count("self._page_transfer(operation)") == loop.count('with _l3_returns.of(getattr(operation, "request_id", None)):\n                    self._page_transfer(operation)') == 1
    assert R.PAGES == len(pageio.SUM_COUNTS)
