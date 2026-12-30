# SPDX-License-Identifier: Apache-2.0
"""formhp-smallgraph-1108: the measured small-pass price no longer locks itself out. Prefill graph replays give a point per bucket and price the
passes that will replay (one request, within the buckets); cache-served eager passes count from the first; the booked split-free general bytes on
the pass's own stream are credited to unpooled small passes. None of it while a give-back map-up runs (formhp-lendmapup-1108). CPU only.

230v7s (log boot_weg2_dkrnfnvfp4bbar1sw311081509_b1958ae8ab_1108_151017.D.log): 108 passes ran at 64 tokens, 111 PFGRAPH replays at bucket 64; the
measured small price BLOCKED all boot ("0 of 8 small points ... cache-served not taken 42, graph/nested not taken 115"); measured eager passes took
302 MiB at 192 rows / 390 MiB at 677 rows against 554 / 999 MiB booked; STREAMS "own_free 1 MiB ... other_free 531 MiB in 29 stream(s)".
"""

from __future__ import annotations

import os
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
from flliper.srt import formhp_pfpool as pp  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

import pytest  # noqa: E402

MIB = 1 << 20
BUCKETS = (64, 96, 128, 192, 256, 384, 512)


class _Cuda:
    """The five host counters a pass-only peak watch reads (no device)."""

    def __init__(self):
        self.alloc, self.res = 20000 * MIB, 30000 * MIB
        self.peak_a, self.peak_r = self.alloc, self.res

    def reset_peak_memory_stats(self, *a, **k):
        self.peak_a, self.peak_r = self.alloc, self.res

    def max_memory_allocated(self, *a, **k):
        return self.peak_a

    def max_memory_reserved(self, *a, **k):
        return self.peak_r

    def memory_allocated(self, *a, **k):
        return self.alloc

    def memory_reserved(self, *a, **k):
        return self.res


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    saved = dict(pp.GRAPH_MEASURED)
    pp.GRAPH_MEASURED.clear()
    if hasattr(cf, "_GRAPH_TABLE"):
        cf._GRAPH_TABLE.update({"key": None, "tab": {}})  # review A2: the per-decision bucket memo starts empty per test
    for k in ("FLLIPER_FORMHP_CHUNK_GRAPH_PRICE", "FLLIPER_FORMHP_CHUNK_SPLIT_CREDIT", "FLLIPER_FORMHP_CHUNK_PLAN_LINE_MIB"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(cf, "_PLAN_DEFAULT", lambda r: 50 << 30)        # the measured/plan price never decides a small pass here
    monkeypatch.setattr(cf, "ring_bytes", lambda r: 168 * MIB)          # the live old price: + the 168-MiB geometry ring
    monkeypatch.setattr(cf, "_pool_need", lambda r: 0)
    monkeypatch.setattr(cf, "_pool_credit", lambda r: 0)
    monkeypatch.setattr(cf, "_kv_staging", lambda r: 0)
    monkeypatch.setattr(cf, "small_measured_bytes", lambda r: None)
    monkeypatch.setitem(cf.STREAMS, "last", None)
    yield
    pp.GRAPH_MEASURED.clear()
    pp.GRAPH_MEASURED.update(saved)


def _replay(cuda, bucket, grow_mib, rows=None):
    def fn():
        cuda.peak_a = cuda.alloc + grow_mib * MIB              # the eager breaks' transient beside the graph pool
        return "out"
    return pp.graph_replay_measured(rows or bucket, bucket, fn, cuda=cuda)


def _fit(first_rem, mapup=False, pool_book=0):
    fit = cf.ChunkFit(16384, 64)
    fit._pf_ctx = {"first_rem": first_rem, "buckets": BUCKETS, "pool_book": pool_book, "mapup": mapup}
    return fit, fit._need_fn(None)


AVAIL = 1400 * MIB   # budget 376 MiB above the 1-GB plan line (230v7s lend-free states: avail 1197 .. 1713)


def test_replays_give_points_and_the_fit_widens_beyond_64():
    cuda = _Cuda()
    fit, need = _fit(2048)
    assert cf.fit_rows(16384, AVAIL, 64, None, need=need) == 64          # old price: 0.5 x 64 + 256 + 168 = 456 MiB > 376
    assert _replay(cuda, 64, 40) == "out" and _replay(cuda, 64, 36) == "out"
    fit, need = _fit(2048)
    w = cf.fit_rows(16384, AVAIL, 64, None, need=need)
    # bucket 64: 40 x 1.25 = 50 MiB; inherited 128 -> 100, 192 -> 150, 256 -> 200, 384 -> 300, 512 -> 400 > 376
    assert w == 384
    assert fit._pf_used[384][1].startswith("measured-graph bucket 384 inherited from 64")


def test_a_wider_pass_than_the_first_request_runs_eager_and_keeps_the_old_price():
    cuda = _Cuda()
    _replay(cuda, 64, 40)
    _replay(cuda, 64, 40)
    fit, need = _fit(128)                                                 # 128 rows of one request: wider = bs >= 2 = eager
    assert cf.fit_rows(16384, AVAIL, 64, None, need=need) == 128
    assert cf.graph_price_bytes(192, 128, BUCKETS) is None and cf.graph_price_bytes(1024, 4096, BUCKETS) is None


def test_mutant_replay_without_a_point_stays_at_64(monkeypatch):
    monkeypatch.setattr(pp, "_graph_note", lambda bucket, grown: None)  # the replay gives no point (the old self-lock)
    cuda = _Cuda()
    for _ in range(5):
        _replay(cuda, 64, 40)
    fit, need = _fit(2048)
    assert cf.fit_rows(16384, AVAIL, 64, None, need=need) == 64


def test_a_raising_replay_records_nothing():
    cuda = _Cuda()

    def boom():
        cuda.peak_a = cuda.alloc + 999 * MIB
        raise RuntimeError("replay raised")

    with pytest.raises(RuntimeError):
        pp.graph_replay_measured(64, 64, boom, cuda=cuda)
    assert pp.graph_measured_bytes(64) is None


def test_no_graph_price_and_no_credit_while_a_map_up_runs():
    cuda = _Cuda()
    _replay(cuda, 64, 40)
    _replay(cuda, 64, 40)
    cf.STREAMS["last"] = {"t": time.monotonic(), "own_split": 300 * MIB}
    fit, need = _fit(2048, mapup=True, pool_book=361 * MIB)
    assert cf.fit_rows(16384, AVAIL, 64, None, need=need) == 64 and not fit._pf_used


def test_split_credit_only_own_stream_only_unpooled_only_fresh(monkeypatch):
    now = time.monotonic()
    monkeypatch.setattr(pp, "_eligible_rows", lambda r: int(r) >= 1024)
    monkeypatch.setattr(pp, "on", lambda: True)
    cf.STREAMS["last"] = {"t": now, "own_split": 1 * MIB, "other_split": 531 * MIB}   # the 230v7s census
    assert cf.split_credit_bytes(64, 361 * MIB, now=now)[0] == 1 * MIB              # only what the pass's own stream can reuse
    cf.STREAMS["last"] = {"t": now, "own_split": 500 * MIB}
    assert cf.split_credit_bytes(64, 361 * MIB, now=now)[0] == 361 * MIB            # never more than booked
    assert cf.split_credit_bytes(2048, 361 * MIB, now=now)[0] == 0                  # a pooled pass: the pool never takes split-free bytes
    assert cf.split_credit_bytes(64, 361 * MIB, now=now + 3 * cf.streams_period_s())[0] == 0   # a stale census: no credit
    monkeypatch.setenv("FLLIPER_FORMHP_CHUNK_SPLIT_CREDIT", "0")
    assert cf.split_credit_bytes(64, 361 * MIB, now=now)[0] == 0


def test_cache_served_eager_passes_count_from_the_first(monkeypatch):
    fit = cf.ChunkFit(16384, 64)
    saved = (cf.SMALL_MEASURED.get("fit"), cf.SMALL_MEASURED.get("ver", 0))
    cf.SMALL_MEASURED["fit"] = None
    reading = {"id": 0}

    def rd():
        return dict(reading)

    monkeypatch.setattr(pp, "small_pass_reading", rd)
    monkeypatch.setattr(pp, "small_watch_armed", lambda: True)
    try:
        for i, r in enumerate((192, 256, 320, 384, 448, 512, 576, 677)):
            fit._small_id0 = i
            reading.update(id=i + 1, rows=r, base_alloc=0, peak_alloc=int((80 + 0.45 * r) * MIB), base_res=0, peak_res=0)  # cache-served
            fit._note_small_pass(None, None, 0, r, 0)
            if i == 0:
                assert len(fit.small_lifted_points) == 1 and fit.small_surcharge["cache_served"] == 0   # the FIRST one counts
        assert cf.SMALL_MEASURED["fit"] is not None                     # 8 points: the measured price is in force
        assert fit.small_lifted_points[0][1] >= int((80 + 0.45 * 192) * cf.SMALL_SURCHARGE_SEED) * MIB - MIB
    finally:
        cf.SMALL_MEASURED["fit"], cf.SMALL_MEASURED["ver"] = saved[0], saved[1]


def test_instrument_names_source_and_credit():
    src = open(cf.__file__).read()
    assert "price-src=measured-graph graph=" in src and "price-src=old" in src and "split-credit " in src
    g = open(pp.__file__).read()
    assert "def graph_replay_measured" in g
    import pathlib

    pg = pathlib.Path(cf.__file__).with_name("formhp_pfgraph.py").read_text()
    assert "graph_replay_measured(n, bucket" in pg                     # the replay site records its point
