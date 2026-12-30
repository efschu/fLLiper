# SPDX-License-Identifier: Apache-2.0
"""formhp-smallgraph-1108 review conditions A1-A6. CPU only.

A2: the live price terms are read ONCE per decision (PassPriceCtx; bucket table memoised across decisions on GRAPH_VER / prefix) -- the review measured
5-7 us per probe before (0.1-0.5 ms per decide on the scheduler thread between RUNs); target < 0.05 ms added per decide (BENCH line below).
"""

from __future__ import annotations

import logging
import os
import statistics
import sys
import time
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
from flliper.srt import formhp_peak_watch as PW  # noqa: E402
from flliper.srt import formhp_pfpool as pp  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

import pytest  # noqa: E402

MIB = 1 << 20
BUCKETS = (64, 96, 128, 192, 256, 384, 512)
AVAIL = 1400 * MIB


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    saved = dict(pp.GRAPH_MEASURED)
    saved_live = pp.GRAPH_LIVE.get("set")
    pp.GRAPH_MEASURED.clear()
    pp.GRAPH_LIVE["set"] = None
    pp.GRAPH_FAILED.clear()
    for k in ("FLLIPER_FORMHP_CHUNK_GRAPH_PRICE", "FLLIPER_FORMHP_CHUNK_SPLIT_CREDIT", "FLLIPER_FORMHP_CHUNK_PLAN_LINE_MIB"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(cf, "_PLAN_DEFAULT", lambda r: 50 << 30)
    monkeypatch.setattr(cf, "ring_bytes", lambda r: 168 * MIB)
    monkeypatch.setattr(cf, "_pool_need", lambda r: 0)
    monkeypatch.setattr(cf, "_pool_credit", lambda r: 0)
    monkeypatch.setattr(cf, "_kv_staging", lambda r: 0)
    monkeypatch.setattr(cf, "small_measured_bytes", lambda r: None)
    monkeypatch.setattr(cf, "graph_buckets", lambda: BUCKETS)
    monkeypatch.setattr(pp, "pass_prefix", lambda: 0)
    monkeypatch.setattr(pp, "qsa_logits_bytes", lambda rows, ctx_end: 0)
    monkeypatch.setitem(cf.STREAMS, "last", None)
    cf.GRAPH_EFFECT.update({"n": 0, "taken": 0, "old": {}, "key": None})
    cf._GRAPH_TABLE.update({"key": None, "tab": {}})
    for _ in range(2):
        pp._graph_note(64, 40 * MIB)
    yield
    pp.GRAPH_MEASURED.clear()
    pp.GRAPH_MEASURED.update(saved)
    pp.GRAPH_LIVE["set"] = saved_live


def _fit(**ctx):
    fit = cf.ChunkFit(16384, 64)
    fit._pf_ctx = cf.PassPriceCtx(ctx.pop("first_rem", 2048), ctx.pop("pool_book", 0), ctx.pop("mapup", False), **ctx)
    return fit


def test_a1_side_thread_and_mm_inputs_get_no_replay_price():
    assert cf.fit_rows(16384, AVAIL, 64, None, need=_fit()._need_fn(None)) == 384          # replay price in force
    for kw in ({"side": True}, {"mm": True}):
        fit = _fit(**kw)
        assert cf.fit_rows(16384, AVAIL, 64, None, need=fit._need_fn(None)) == 64           # eager: the old price
        assert fit._pf_ctx.graph(192)[1] == f"off:{list(kw)[0]}"


def test_a1_hook_reads_mm_inputs_of_the_first_request():
    from flliper.srt import formhp_scheduler_hooks as H

    plain, mm = types.SimpleNamespace(multimodal_inputs=None, input_embeds=None), types.SimpleNamespace(multimodal_inputs=object(), input_embeds=None)
    assert H.first_request_eager_inputs(types.SimpleNamespace(chunked_req=None, waiting_queue=[plain])) is False
    assert H.first_request_eager_inputs(types.SimpleNamespace(chunked_req=mm, waiting_queue=[])) is True
    assert H.first_request_eager_inputs(types.SimpleNamespace(chunked_req=None, waiting_queue=[types.SimpleNamespace(input_embeds=[1.0])])) is True


def test_a2_added_cost_per_decide_below_50_us():
    cf.STREAMS["last"] = {"t": time.monotonic(), "t_snap": time.monotonic(), "own_split": 50 * MIB}
    fit = _fit(pool_book=300 * MIB)
    widths = [64 * k for k in range(1, 41)]                                                 # 40 probes: fit_rows + _scan_rows worst case
    base_fn = fit._need_fn(None, live=False)
    for w in widths:
        base_fn(w)                                                                          # fill the raw memo: what is left is the live terms
    added = []
    for _ in range(300):
        t0 = time.perf_counter()
        fit._pf_ctx = cf.PassPriceCtx(2048, 300 * MIB, False)
        nf = fit._need_fn(None)
        for w in widths:
            nf(w)
        t1 = time.perf_counter()
        bf = fit._need_fn(None, live=False)
        for w in widths:
            bf(w)
        t2 = time.perf_counter()
        added.append(((t1 - t0) - (t2 - t1)) * 1e6)
    med = statistics.median(added)
    print(f"BENCH smallgraph A2: added per decide (ctx + 40 probes, minus the same probes without live terms) median {med:.1f} us, "
          f"p90 {sorted(added)[int(0.9 * len(added))]:.1f} us")
    assert med < 50.0


def test_a3_live_false_prices_without_the_decide_context():
    fit = _fit()
    assert cf.fit_rows(16384, AVAIL, 64, None, need=fit._need_fn(None, live=False)) == 64
    from flliper.srt import formhp_kv_elastic as KE

    seen = {}

    class _Fit:
        page, cap, _avail, sample, demand_mib_per_row = 64, 16384, 4000 * MIB, None, None

        def demand_fit(self):
            return None

        def _need_fn(self, hull, live=True):
            seen["live"] = live
            return lambda r: 100 * MIB

    KE._room_for_rows(_Fit(), types.SimpleNamespace(transient=0, arena=None), 4096)
    assert seen["live"] is False


def test_a4_split_credit_ages_by_the_snapshot_time():
    now = time.monotonic()
    per = cf.streams_period_s()
    cf.STREAMS["last"] = {"t": now, "t_snap": now - 3 * per, "own_split": 200 * MIB}       # a fresh census of an old side snapshot
    assert cf._split_credit_value(361 * MIB, now=now)[0] == 0
    assert cf.split_credit_bytes(64, 361 * MIB, now=now)[0] == 0
    cf.STREAMS["last"]["t_snap"] = now
    assert cf._split_credit_value(361 * MIB, now=now)[0] == 200 * MIB


def test_a6_effect_line_once_per_change(caplog):
    fit = _fit()
    with caplog.at_level(logging.INFO, logger=cf.logger.name):
        for _ in range(3):
            cf.graph_effect_note(384, fit._pf_ctx, True, "measured-graph bucket 384")
        cf.graph_effect_note(1024, fit._pf_ctx, False, "wider")
        cf.graph_effect_note(1024, fit._pf_ctx, False, "wider")
        pp._graph_note(128, 70 * MIB)                                                       # a bucket's points change
        cf.graph_effect_note(384, fit._pf_ctx, True, "measured-graph bucket 384")
    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("FORMHP-CHUNK-GRAPH-PRICE")]
    assert len(lines) == 3
    assert "taken=1 old=0" in lines[0] and "64:40MiB/2" in lines[0]
    assert "[wider:1]" in lines[1] and "128:70MiB/1" in lines[2] and "decided=6 taken=4 old=2 [wider:2]" in lines[2]


def test_a6_reason_names_the_old_price():
    pp.GRAPH_LIVE["set"] = frozenset({64})
    ctx = cf.PassPriceCtx(2048, 0, False)
    assert ctx.graph(256) == (None, "not-live")
    assert ctx.graph(4096)[1] == "wider" and cf.PassPriceCtx(8192, 0, False).graph(4096)[1] == "beyond-buckets"
    pp.graph_replay_failed(64)
    cf._GRAPH_TABLE.update({"key": None, "tab": {}})
    assert cf.PassPriceCtx(2048, 0, False).graph(64) == (None, "failed")


def test_peak_watch_raw_read_falls_back_for_a_stand_in():
    stand_in = types.SimpleNamespace(max_memory_allocated=lambda *a, **k: 7, max_memory_reserved=lambda *a, **k: 9)
    assert PW._raw_peaks(stand_in) is None and PW._counter(stand_in) == (7, 9)
    torch = sys.modules.get("torch")
    if torch is not None and not torch.cuda.is_available():
        assert PW._raw_peaks(torch.cuda) is None                                            # unreadable: the public path decides
