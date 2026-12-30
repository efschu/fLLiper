# SPDX-License-Identifier: Apache-2.0
"""formhp-narrowtrap-fix-1108 (review of 26534605f, F1): a prefill graph replay's point leaves out only the KV staging ITS window allocated.

``formhp_kvstream.peek_staged_peak`` is the largest staging since CHUNK-FIT's last take (``_collect`` at the next decision). A staging that stood before the
replay's window (a pass that ran without a decision of its own, a forward of the same decision before the replay) is in that peak but not in the window's
growth -- deducting it put the point BELOW what the replay grew (OOM side). Danger direction checked here: the point never drops under the window's own
growth less the window's own staging; the price counts the staging exactly once (point x margin + the live term). CPU only.
"""

from __future__ import annotations

import logging
import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
from flliper.srt import formhp_pfpool as pp  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import pytest  # noqa: E402

MIB = 1 << 20
BUCKETS = (64, 96, 128, 192, 256, 384, 512)
KS = {"peak": 0}


class _Cuda:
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
    saved_live = pp.GRAPH_LIVE.get("set")
    pp.GRAPH_MEASURED.clear()
    pp.GRAPH_LIVE["set"] = None
    pp.GRAPH_FAILED.clear()
    pp.GRAPH_STAGED.update({"n": 0, "ambiguous": 0, "mib_sum": 0, "mib_max": 0})
    cf._GRAPH_TABLE.update({"key": None, "tab": {}})
    for k in ("FLLIPER_FORMHP_CHUNK_GRAPH_PRICE", "FLLIPER_FORMHP_CHUNK_SPLIT_CREDIT", "FLLIPER_FORMHP_CHUNK_PLAN_LINE_MIB"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(cf, "_PLAN_DEFAULT", lambda r: 50 << 30)
    monkeypatch.setattr(cf, "ring_bytes", lambda r: 44 * MIB)
    monkeypatch.setattr(cf, "_pool_need", lambda r: 0)
    monkeypatch.setattr(cf, "_pool_credit", lambda r: 0)
    monkeypatch.setattr(cf, "small_measured_bytes", lambda r: None)
    monkeypatch.setattr(cf, "graph_buckets", lambda: BUCKETS)
    monkeypatch.setattr(pp, "pass_prefix", lambda: 0)
    monkeypatch.setattr(pp, "qsa_logits_bytes", lambda rows, ctx_end: 0)
    monkeypatch.setitem(cf.STREAMS, "last", None)
    KS["peak"] = 0
    monkeypatch.setitem(sys.modules, "flliper.srt.formhp_kvstream", types.SimpleNamespace(peek_staged_peak=lambda: KS["peak"]))
    yield
    pp.GRAPH_MEASURED.clear()
    pp.GRAPH_MEASURED.update(saved)
    pp.GRAPH_LIVE["set"] = saved_live


def _replay(cuda, bucket, grow_mib, staged_mib, taken=True):
    """One pass: ``taken`` = the decision before it took the last pass's staging peak (CHUNK-FIT ``_collect``); inside the window the replay grows
    ``grow_mib`` (its own staging included) and stages ``staged_mib`` (``note_staged``: the pass peak is a max)."""
    if taken:
        KS["peak"] = 0

    def fn():
        cuda.peak_a = cuda.alloc + grow_mib * MIB
        KS["peak"] = max(KS["peak"], staged_mib * MIB)
        return "out"

    return pp.graph_replay_measured(bucket, bucket, fn, cuda=cuda)


def test_window_staging_is_deducted_once():
    cuda = _Cuda()
    _replay(cuda, 64, 240, 222)                       # 230v7u: breaks 18 MiB + kv staging 222 MiB
    assert pp.graph_measured_bytes(64) == (18 * MIB, 1)
    assert pp.GRAPH_STAGED["n"] == 1 and pp.GRAPH_STAGED["mib_max"] == 222 and pp.GRAPH_STAGED["ambiguous"] == 0


def test_a_staging_peak_standing_before_the_window_is_no_deduction():
    # pass 1 (deep prefix) staged 222 MiB; pass 2 replays WITHOUT a decision of its own between them (the peak was not taken), grows 60 MiB and stages
    # 30 of it: its point must not fall to 60 - 222 = 0 (that is the OOM side: the next 64-row pass would be priced at the live staging alone)
    cuda = _Cuda()
    _replay(cuda, 64, 240, 222)
    _replay(cuda, 64, 60, 30, taken=False)
    pts = list(pp.GRAPH_MEASURED[64][1])
    assert pts == [18 * MIB, 60 * MIB], pts            # ambiguous -> nothing deducted (the safe side: the whole growth)
    assert pp.GRAPH_STAGED["ambiguous"] == 1


def test_a_larger_staging_inside_the_window_is_deducted_even_over_a_standing_peak():
    cuda = _Cuda()
    _replay(cuda, 64, 60, 30)
    _replay(cuda, 64, 250, 222, taken=False)           # the window's own call allocated 222 (> the standing 30): that call is in the window's growth
    assert list(pp.GRAPH_MEASURED[64][1]) == [30 * MIB, 28 * MIB]


def test_no_staging_no_module_nothing_deducted(monkeypatch):
    cuda = _Cuda()
    _replay(cuda, 64, 40, 0)
    monkeypatch.delitem(sys.modules, "flliper.srt.formhp_kvstream")
    _replay(cuda, 64, 50, 0)
    assert list(pp.GRAPH_MEASURED[64][1]) == [40 * MIB, 50 * MIB]
    assert pp.GRAPH_STAGED == {"n": 0, "ambiguous": 0, "mib_sum": 0, "mib_max": 0}


@pytest.mark.parametrize("live_mib", [222, 10, 0])
def test_the_price_counts_the_staging_exactly_once(monkeypatch, live_mib):
    # deep-prefix replays measured; the decision prices a pass whose own staging (the live term) is ``live_mib``: price = point x margin + live, once
    monkeypatch.setattr(cf, "_kv_staging", lambda r: live_mib * MIB)
    cuda = _Cuda()
    for _ in range(cf.GRAPH_MIN_REPLAYS):
        _replay(cuda, 64, 240, 222)
    fit = cf.ChunkFit(16384, 64)
    fit._pf_ctx = cf.PassPriceCtx(2048, 0, False)
    need = fit._need_fn(None)
    assert need(64) == int(18 * MIB * cf.GRAPH_PRICE_MARGIN) + live_mib * MIB


def test_the_line_names_the_deduction(caplog):
    cuda = _Cuda()
    with caplog.at_level(logging.INFO, logger=pp.logger.name):
        _replay(cuda, 64, 240, 222)
        _replay(cuda, 64, 60, 30, taken=False)
    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("FORMHP-PFGRAPH-STAGED")]
    assert len(lines) == 2, lines
    assert "deducted=1 ambiguous=0" in lines[0] and "last=222 MiB" in lines[0]
    assert "deducted=1 ambiguous=1" in lines[1] and "last=0 MiB" in lines[1]
