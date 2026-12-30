# SPDX-License-Identifier: Apache-2.0
"""formhp-smallgraph-fix-1108 (review of f8d97ee89): the replay price prices ONLY passes that really replay and
nothing beside them. F1 live buckets (self-test / OOM retry / bucket off), F1b a join makes the pass eager, F2 no kept-pool credit on a replay
price, F3 the QSA logits of a deep prefix, F4 a raising replay drops its bucket's price, F6 no per-decide text on the CHUNK-FIT key. CPU only."""

from __future__ import annotations

import os
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
from flliper.srt import formhp_pfpool as pp  # noqa: E402
from flliper.srt import formhp_scheduler_hooks as hooks  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

import pytest  # noqa: E402

MIB = 1 << 20
BUCKETS = (64, 96, 128, 192, 256, 384, 512)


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
    pp.GRAPH_MEASURED.clear()
    pp.GRAPH_FAILED.clear()
    monkeypatch.setitem(pp.GRAPH_LIVE, "set", None)
    monkeypatch.setitem(pp._QSA, "ratio", 0)
    monkeypatch.setitem(pp._QSA, "budget", 0)
    monkeypatch.setitem(pp._CTX, "prefix", 0)
    for k in ("FLLIPER_FORMHP_CHUNK_GRAPH_PRICE", "FLLIPER_FORMHP_CHUNK_SPLIT_CREDIT", "FLLIPER_FORMHP_CHUNK_PLAN_LINE_MIB"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(cf, "_PLAN_DEFAULT", lambda r: 50 << 30)
    monkeypatch.setattr(cf, "ring_bytes", lambda r: 168 * MIB)
    monkeypatch.setattr(cf, "_pool_need", lambda r: 0)
    monkeypatch.setattr(cf, "_pool_credit", lambda r: 0)
    monkeypatch.setattr(cf, "_kv_staging", lambda r: 0)
    monkeypatch.setattr(cf, "small_measured_bytes", lambda r: None)
    monkeypatch.setitem(cf.STREAMS, "last", None)
    yield
    pp.GRAPH_MEASURED.clear()
    pp.GRAPH_MEASURED.update(saved)
    pp.GRAPH_FAILED.clear()


def _replay(cuda, bucket, grow_mib):
    def fn():
        cuda.peak_a = cuda.alloc + grow_mib * MIB
        return "out"
    return pp.graph_replay_measured(bucket, bucket, fn, cuda=cuda)


def _fit(first_rem, avail=1400 * MIB):
    fit = cf.ChunkFit(16384, 64)
    fit._pf_ctx = {"first_rem": first_rem, "buckets": BUCKETS, "pool_book": 0, "mapup": False}
    fit._avail = avail
    return fit, fit._need_fn(None)


def test_f1_only_live_buckets_carry_a_replay_price():
    cuda = _Cuda()
    _replay(cuda, 64, 40)
    _replay(cuda, 64, 40)
    assert cf.graph_price_bytes(384, 2048, BUCKETS) is not None           # unpublished (no runner state): as before
    pp.set_graph_live((64, 128, 256))                                      # the OOM retry captured up to 256; 384 runs eager ("tokens>bucket")
    assert cf.graph_price_bytes(384, 2048, BUCKETS) is None
    assert cf.graph_price_bytes(256, 2048, BUCKETS) is not None
    pp.set_graph_live((64, 256))                                           # 128 off (self-test / two failed replays)
    assert cf.graph_price_bytes(128, 2048, BUCKETS) is None
    fit, need = _fit(2048)
    assert cf.fit_rows(16384, 1400 * MIB, 64, None, need=need) == 256      # 384 / 512 are not live: the old price stands for them


def test_f4_a_raising_replay_drops_the_bucket_price_until_two_fresh_replays():
    cuda = _Cuda()
    for b in (64, 128):
        _replay(cuda, b, 40)
        _replay(cuda, b, 40)
    assert cf.graph_price_bytes(128, 2048, BUCKETS) is not None
    pp.graph_replay_failed(128)
    assert cf.graph_price_bytes(128, 2048, BUCKETS) is None               # not inherited from 64 either
    _replay(cuda, 128, 60)
    assert cf.graph_price_bytes(128, 2048, BUCKETS) is None               # one fresh replay is not enough
    _replay(cuda, 128, 60)
    assert cf.graph_price_bytes(128, 2048, BUCKETS)[0] == int(60 * MIB * cf.GRAPH_PRICE_MARGIN)


def test_f2_no_kept_pool_credit_on_a_replay_price(monkeypatch):
    cuda = _Cuda()
    _replay(cuda, 64, 40)
    _replay(cuda, 64, 40)
    monkeypatch.setattr(cf, "_pool_credit", lambda r: 300 * MIB)          # a lend's kept pass pool: a replay never allocates in it
    fit, need = _fit(2048)
    assert need(64) == int(40 * MIB * cf.GRAPH_PRICE_MARGIN)              # f8d97ee89: max(0, 50 - 300) = 0
    assert need(1024) == max(0, fit._need_fn(None).raw(1024) - 300 * MIB)  # an eager width keeps the credit


def test_f3_a_deep_prefix_adds_the_qsa_logits_beyond_the_measured_ones():
    cuda = _Cuda()
    pp.note_qsa_geometry(4, 128 * MIB)
    pp.set_pass_prefix(1000)
    _replay(cuda, 64, 40)
    _replay(cuda, 64, 40)
    base = cf.graph_price_bytes(64, 2048, BUCKETS)[0]
    assert base == int(40 * MIB * cf.GRAPH_PRICE_MARGIN)                  # same depth: no term
    pp.set_pass_prefix(800_000)
    g = cf.graph_price_bytes(64, 2048, BUCKETS)
    want = pp.qsa_logits_bytes(64, 800_064) - pp.qsa_logits_bytes(64, 1064)
    assert want > 0 and g[0] == base + want and "+ ctx" in g[1]


def test_f1b_a_join_into_a_replay_priced_pass_needs_its_eager_price(monkeypatch):
    cuda = _Cuda()
    _replay(cuda, 64, 40)
    _replay(cuda, 64, 40)
    fit, _ = _fit(2048, avail=900 * MIB)                                  # 256 rows: old price 0.5 x 256 + 256 + 168 = 552 > 500 over the hard line
    assert hooks._join_breaks_graph_price(fit, 256, 2048) is True
    fit._avail = 1400 * MIB                                               # 552 <= 1 000: qwen-1224, the gigabyte of the plan line keeps nobody waiting (376 were left over it)
    assert hooks._join_breaks_graph_price(fit, 256, 2048) is False
    monkeypatch.setenv("FLLIPER_FORMHP_SOFT_LINE", "0")
    assert hooks._join_breaks_graph_price(fit, 256, 2048) is True
    monkeypatch.delenv("FLLIPER_FORMHP_SOFT_LINE")
    fit._avail = 3000 * MIB                                               # the eager price fits: the join may run
    assert hooks._join_breaks_graph_price(fit, 256, 2048) is False
    assert hooks._join_breaks_graph_price(fit, 1024, 2048) is False       # no replay price: the join as before


def test_f6_texts_do_not_change_per_decide(monkeypatch):
    monkeypatch.setattr(pp, "_eligible_rows", lambda r: int(r) >= 1024)
    monkeypatch.setattr(pp, "on", lambda: True)
    now = time.monotonic()
    cf.STREAMS["last"] = {"t": now, "own_split": 5 * MIB}
    a = cf.split_credit_bytes(64, 300 * MIB, now=now)[1]
    b = cf.split_credit_bytes(64, 300 * MIB, now=now + 3.3)[1]
    assert a == b and a
    cuda = _Cuda()
    for _ in range(cf.GRAPH_MIN_REPLAYS + 16):
        _replay(cuda, 64, 40)
    s1 = cf.graph_price_bytes(64, 2048, BUCKETS)[1]
    _replay(cuda, 64, 40)
    assert cf.graph_price_bytes(64, 2048, BUCKETS)[1] == s1               # a full window: the text stays while the price stays
