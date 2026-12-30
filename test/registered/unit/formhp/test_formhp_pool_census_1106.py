# SPDX-License-Identifier: Apache-2.0
"""§85 (crash 230eh, ``boot_weg2_dkrnfnvfp4bbar1sw311061654_290d19f433_1106_165440.D.log``): OOM in the QSA indexer's logits inside the kept pass pool,
"Tried to allocate 128.00 MiB ... 39.06 MiB is free ... 30.50 GiB allocated by PyTorch, 2.97 GiB allocated in private pools, 4.22 GiB reserved but unallocated".

Pinned (CPU, fakes -- no CUDA):
  * FORMHP-POOLS: the segment list split per pool id (general / kept pass pool / graph pools): reserved, allocated, pending-free, whole / split free bytes,
    the largest free block; the parts sum to reserved - allocated - pending; the 230eh shape (graph 2036 + kept ~950 + general ~1330 = ~4.3 GiB) reads back;
  * the sampled line reads the stream census's segment list (no snapshot of its own), at most once per period; ``streams_sample`` emits it;
  * the OOM census: the verdict says whether ANY free block of the kept pool / the general pool could have served the failed request, one snapshot at the
    OOM, the pickle at most twice per process, a line for the first four OOMs, never raises; the ledger's observer calls it AFTER its own OOM-RESERVE step;
  * ``context_buffer`` (the QSA logits) survives one OOM through ``formhp_oom_retry`` (a caught OOM to the ledger, then the retry); out of budget the
    original OOM stands; a non-OOM error re-raises at once; the normal path allocates exactly as before (mutant: no retry -> the same OOM kills it).
"""

from __future__ import annotations

import logging
import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
from flliper.srt import formhp_oom_retry as oomr  # noqa: E402
from flliper.srt import formhp_pfpool as pp  # noqa: E402
from flliper.srt import formhp_pool_census as pc  # noqa: E402
from flliper.srt import formhp_vram_ledger as vl  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

MIB = 1 << 20
OWN, OTHER = 0x6F00, 0x7A00
KEPT, G1, G2, TAG = (0, 38), (0, 1), (0, 3), (0, 4)


def _blk(size, state):
    return {"size": size * MIB, "requested_size": size * MIB, "state": state}


def _seg(stream, blocks, pool=(0, 0), device=0, pending=0):
    total = sum(b["size"] for b in blocks)
    alloc = sum(b["size"] for b in blocks if b["state"] == "active_allocated")
    pend = sum(b["size"] for b in blocks if b["state"] == "active_pending_free")
    return {"device": device, "stream": stream, "total_size": total, "allocated_size": alloc, "active_size": alloc + pend, "segment_pool_id": pool,
            "blocks": blocks}


#: the 230eh shape one second before the OOM (CHUNK-FIT: cache 4307 = graph-private 2036 + kept free ~936 + general ~1330; kept pool 1054 MiB)
SEGS_230EH = [
    # graph pools: 4 pools, nearly fully allocated but 2036 MiB free in total (record)
    _seg(OWN, [_blk(1500, "active_allocated"), _blk(52, "inactive")], pool=G1),
    _seg(OWN, [_blk(1400, "active_allocated"), _blk(600, "inactive")], pool=G2),
    _seg(OWN, [_blk(1300, "active_allocated"), _blk(1000, "inactive")], pool=TAG),
    _seg(OWN, [_blk(384, "inactive")], pool=TAG),
    # the kept pass pool: 973 reserved, 951 free (CHUNK-FIT named ~936 of 1054); its largest free block is 96 MiB (the 128 MiB class does not fit)
    _seg(OWN, [_blk(96, "inactive"), _blk(22, "active_allocated")], pool=KEPT),
    _seg(OWN, [_blk(64, "inactive")], pool=KEPT),
    _seg(OWN, [_blk(80, "inactive")], pool=KEPT),
    _seg(OWN, [_blk(72, "inactive")], pool=KEPT),
    _seg(OWN, [_blk(90, "inactive")], pool=KEPT),
    _seg(OWN, [_blk(94, "inactive")], pool=KEPT),
    _seg(OWN, [_blk(98, "inactive")], pool=KEPT),
    _seg(OWN, [_blk(70, "inactive")], pool=KEPT),
    _seg(OWN, [_blk(75, "inactive")], pool=KEPT),
    _seg(OWN, [_blk(60, "inactive")], pool=KEPT),
    _seg(OWN, [_blk(60, "inactive")], pool=KEPT),
    _seg(OWN, [_blk(60, "inactive")], pool=KEPT),
    _seg(OWN, [_blk(32, "inactive")], pool=KEPT),
    # the general pool: 280 wholly free on another stream, 1050 split-free beside live blocks
    _seg(OTHER, [_blk(280, "inactive")]),
    _seg(OTHER, [_blk(600, "inactive"), _blk(40, "active_allocated")]),
    _seg(OWN, [_blk(450, "inactive"), _blk(8, "active_allocated")]),
    _seg(OWN, [_blk(30, "active_pending_free"), _blk(10, "active_allocated")]),
    _seg(OTHER, [_blk(999, "inactive")], device=1),                      # another device: never counted
]


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    pc.reset_for_tests()
    oomr.reset_for_tests()
    monkeypatch.delenv("FLLIPER_FORMHP_OOM_RETRY_S", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_PFPOOL_SIZE_CLASS", raising=False)
    yield
    pc.reset_for_tests()
    oomr.reset_for_tests()


def _by_label(rows):
    out = {}
    for r in rows:
        out.setdefault(r["label"], []).append(r)
    return out


def test_rows_split_the_unallocated_bytes_per_pool_and_sum_up():
    rows = pc.pool_rows(SEGS_230EH, 0, [KEPT])
    lab = _by_label(rows)
    assert set(lab) == {"general", "kept", "graph"}
    for r in rows:   # reserved = allocated + pending + free, per pool
        assert r["reserved"] == r["allocated"] + r["pending"] + r["whole"] + r["split"]
    tot = pc.totals(rows)
    kept = lab["kept"][0]
    assert kept["id"] == "0.38" and kept["segs"] == 13 and kept["max_free_block"] == 98 * MIB
    assert kept["split"] == 96 * MIB and kept["whole"] == (64 + 80 + 72 + 90 + 94 + 98 + 70 + 75 + 60 + 60 + 60 + 32) * MIB
    assert tot["graph_free"] == (52 + 600 + 1000 + 384) * MIB == 2036 * MIB            # the record's graph-private free
    gen = lab["general"][0]
    assert gen["whole"] == 280 * MIB and gen["split"] == (600 + 450) * MIB and gen["pending"] == 30 * MIB   # pending-free is not free
    assert gen["max_free_block"] == 600 * MIB and tot["general_whole"] == 280 * MIB and tot["general_maxblk"] == 600 * MIB
    assert tot["unalloc"] == tot["general_free"] + tot["kept_free"] + tot["graph_free"]
    assert 4200 * MIB < tot["unalloc"] < 4500 * MIB                                     # ~ the 4.22 GiB of the OOM message


def test_device_filter_and_a_snapshot_without_blocks_or_allocated_size():
    assert all(r["reserved"] != 999 * MIB for r in pc.pool_rows(SEGS_230EH, 0, [KEPT]))
    old_style = [{"device": 0, "stream": OWN, "total_size": 100 * MIB, "active_size": 40 * MIB, "segment_pool_id": (0, 0)},
                 {"device": 0, "stream": OWN, "total_size": 64 * MIB, "active_size": 0, "segment_pool_id": (0, 7)}]
    rows = pc.pool_rows(old_style, 0, [])
    g = {r["label"]: r for r in rows}
    assert g["general"]["allocated"] == 40 * MIB and g["general"]["pending"] == 0 and g["general"]["split"] == 60 * MIB
    assert g["graph"]["whole"] == 64 * MIB and g["graph"]["max_free_block"] == 64 * MIB     # a wholly free segment = one free block
    assert pc.pool_rows(None, 0, []) == [] and pc.pool_rows([{"junk": 1}, "x"], 0, []) == []


def test_text_names_every_part_and_folds_the_small_graph_pools():
    rows = pc.pool_rows(SEGS_230EH, 0, [KEPT])
    txt = pc.rows_text(rows, top_private=2)
    assert "general[0.0]=" in txt and "kept[0.38]=973/22" in txt and "graph[0.4]=" in txt
    assert "maxblk 98" in txt and "whole 280 split 1050" in txt and "graph[+1 more]=" in txt


def test_sample_reads_a_given_segment_list_once_per_period(caplog):
    with caplog.at_level(logging.INFO, logger=pc.logger.name):
        rows = pc.sample(SEGS_230EH, 0, [KEPT], now=100.0)
        assert rows is not None
        assert pc.sample(SEGS_230EH, 0, [KEPT], now=110.0) is None                 # inside the period
        assert pc.sample(SEGS_230EH, 0, [KEPT], now=121.0) is not None
    lines = [m for m in caplog.messages if m.startswith("FORMHP-POOLS ")]
    assert len(lines) == 2 and "kept pass pool 951 (largest block 98)" in lines[0] and "graph/tag pools 2036" in lines[0]
    assert pc.sample([], 0, [], now=500.0) is not None                              # an empty list is a (empty) census, not an error
    pc.reset_for_tests()
    assert pc.sample(object(), 0, [], now=0.0) is None                              # unreadable: nothing, no raise


def test_streams_sample_emits_the_pool_line_from_its_own_segment_list(monkeypatch, caplog):
    monkeypatch.setattr(cf, "_segments_snapshot", lambda: (SEGS_230EH, "fast"))
    monkeypatch.setattr(cf, "STREAMS", dict(t=-1e18, n=0, us_sum=0.0, us_last=0.0, last=None, prev={}))
    monkeypatch.setattr(pp, "kept_pool_ids", lambda: [KEPT])
    tm = types.SimpleNamespace(cuda=types.SimpleNamespace(current_device=lambda: 0, current_stream=lambda: types.SimpleNamespace(cuda_stream=OWN)))
    with caplog.at_level(logging.INFO):
        assert cf.streams_sample(tm, 0, 0, now=100.0) is not None
    assert any(m.startswith("FORMHP-POOLS ") and "kept pass pool 951" in m for m in caplog.messages)
    assert any("FORMHP-CHUNK-FIT STREAMS" in m for m in caplog.messages)            # the existing line is unchanged


def test_oom_verdict_names_who_could_have_served_the_request():
    rows = pc.pool_rows(SEGS_230EH, 0, [KEPT])
    v = pc.oom_verdicts(rows, 128 * MIB)
    assert v["serves"] == {"general": True, "kept": False, "graph": True}           # graph: the 600 MiB block there is not reachable, but is named
    assert v["releasable"] == 280 * MIB and "only the general pool had a block large enough" in v["verdict"]
    v2 = pc.oom_verdicts(rows, 64 * MIB)
    assert v2["serves"]["kept"] and "kept pass pool was large enough" in v2["verdict"]
    nothing = pc.pool_rows([_seg(OWN, [_blk(20, "inactive"), _blk(5, "active_allocated")])], 0, [])
    v3 = pc.oom_verdicts(nothing, 128 * MIB)
    assert v3["releasable"] == 0 and "fragments or sit in graph pools" in v3["verdict"]
    whole = pc.pool_rows([_seg(OWN, [_blk(64, "inactive")]), _seg(OWN, [_blk(64, "inactive")])], 0, [])
    assert pc.oom_verdicts(whole, 128 * MIB)["releasable"] == 128 * MIB and "empty_cache could return" in pc.oom_verdicts(whole, 128 * MIB)["verdict"]


class _FakeCuda:
    def __init__(self, segs, fail=False):
        self.segs, self.fail, self.dumps, self.calls = segs, fail, [], 0

    def memory_snapshot(self):
        self.calls += 1
        if self.fail:
            raise RuntimeError("snapshot broke")
        return self.segs


def _fake_torch(segs, fail=False, dump_fail=False):
    cuda = _FakeCuda(segs, fail)

    def _dump(path):
        if dump_fail:
            raise OSError("disk full")
        cuda.dumps.append(path)
        open(path, "wb").write(b"x")

    cuda.memory = types.SimpleNamespace(_dump_snapshot=_dump)
    return types.SimpleNamespace(cuda=cuda), cuda


def test_on_oom_takes_one_snapshot_logs_the_verdict_and_limits_itself(monkeypatch, caplog, tmp_path):
    monkeypatch.setenv("FLLIPER_PDFLIP_EVIDENCE_DIR", str(tmp_path))
    tm, cuda = _fake_torch(SEGS_230EH)
    with caplog.at_level(logging.ERROR, logger=pc.logger.name):
        v = pc.on_oom(0, 128 * MIB, kept_ids=[KEPT], torch_mod=tm)
    assert v is not None and cuda.calls == 1 and len(cuda.dumps) == 1 and os.path.exists(cuda.dumps[0])
    line = [m for m in caplog.messages if m.startswith("FORMHP-OOM-POOLS ")][0]
    assert "need=128 MiB" in line and "serves general=True kept=False graph=True" in line and "empty_cache could return 280 MiB" in line
    assert "not CACHE_PINS" in line and "formhp-oom-pools-" in line and "kept[0.38]=973/22" in line
    pc.on_oom(0, 128 * MIB, kept_ids=[KEPT], torch_mod=tm)
    pc.on_oom(0, 128 * MIB, kept_ids=[KEPT], torch_mod=tm)
    assert len(cuda.dumps) == pc.OOM_MAX_DUMPS == 2                                    # the pickle: at most twice per process
    pc.on_oom(0, 128 * MIB, kept_ids=[KEPT], torch_mod=tm)
    assert pc.on_oom(0, 128 * MIB, kept_ids=[KEPT], torch_mod=tm) is None             # the fifth OOM: named by the ledger only
    assert cuda.calls == pc.OOM_MAX_LINES == 4


def test_on_oom_never_raises(monkeypatch, tmp_path):
    monkeypatch.setenv("FLLIPER_PDFLIP_EVIDENCE_DIR", str(tmp_path))
    tm, _c = _fake_torch(SEGS_230EH, fail=True)
    assert pc.on_oom(0, 1, kept_ids=[], torch_mod=tm) is None                           # the snapshot itself failed
    pc.reset_for_tests()
    tm2, c2 = _fake_torch(SEGS_230EH, dump_fail=True)
    v = pc.on_oom(0, 128 * MIB, kept_ids=[], torch_mod=tm2)                              # the dump failed: the line stands
    assert v is not None and c2.dumps == []


def test_the_ledgers_observer_runs_the_census_after_its_own_step(monkeypatch, tmp_path):
    from test_formhp_vramledger_1029 import FakeMem, _booking

    seen = {}
    fake = types.SimpleNamespace(_cuda_attach_out_of_memory_observer=lambda cb: seen.setdefault("cb", cb))
    monkeypatch.setattr(torch._C, "_cuda_attach_out_of_memory_observer", fake._cuda_attach_out_of_memory_observer, raising=False)
    order = []
    led = vl.CardLedger(card=0, role="host", rank=0, nvml_total_mib=32607, booking=_booking(), mem=FakeMem(), boot="t")
    monkeypatch.setattr(led, "on_oom", lambda *a: order.append("ledger") or "x")
    monkeypatch.setattr(pc, "on_oom", lambda d, a, **k: order.append(("census", a)))
    assert led.install_oom_observer() and "cb" in seen
    seen["cb"](0, 128 * MIB, 0, 39 * MIB)
    assert order == ["ledger", ("census", 128 * MIB)]
    monkeypatch.setattr(led, "on_oom", lambda *a: (_ for _ in ()).throw(RuntimeError("ledger broke")))
    with pytest.raises(RuntimeError):                                                    # the ledger's failure is not swallowed ...
        seen["cb"](0, 1, 0, 0)
    assert order[-1] == ("census", 1)                                                    # ... but the census still ran


# --- context_buffer: the QSA logits' OOM goes through the §78 retry --------------------------------------------------------------
def _oom():
    return torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 128.00 MiB. GPU 0 has a total capacity of 31.36 GiB of which 39.06 MiB is free.")


def test_context_buffer_survives_one_oom_via_the_retry(monkeypatch, caplog):
    monkeypatch.setenv("FLLIPER_FORMHP_OOM_RETRY_S", "2")
    monkeypatch.setattr(pp, "routes_here", lambda: True)                                 # §87-B: the retry runs inside a routed pass only
    monkeypatch.setattr(pp, "_capturing", lambda: False)
    calls = {"n": 0}
    real = pp._context_alloc

    def flaky(*a):
        calls["n"] += 1
        if calls["n"] <= 1:                      # §87-C: only the caller's own first attempt fails; the retry helper does not repeat it before the wait
            raise _oom()
        return real(*a)

    monkeypatch.setattr(pp, "_context_alloc", flaky)
    monkeypatch.setattr(oomr, "_empty", lambda: None)
    with caplog.at_level(logging.WARNING):
        t = pp.context_buffer((4, 8), torch.float32, "cpu", 0.0)
    assert tuple(t.shape) == (4, 8) and float(t.sum()) == 0.0 and calls["n"] == 2
    assert oomr.STATS["caught"] == 1 and oomr.STATS["recovered"] == 1 and any("what=qsa-context-buffer" in m for m in caplog.messages)


def test_context_buffer_normal_path_is_unchanged_and_other_errors_reraise(monkeypatch):
    t = pp.context_buffer((3, 5), torch.float32, "cpu", float("-inf"))
    assert tuple(t.shape) == (3, 5) and bool(torch.isinf(t).all()) and oomr.STATS["caught"] == 0
    assert tuple(pp.context_buffer((3, 5), torch.float32, "cpu", None).shape) == (3, 5)
    monkeypatch.setattr(pp, "_context_alloc", lambda *a: (_ for _ in ()).throw(ValueError("not an oom")))
    with pytest.raises(ValueError):
        pp.context_buffer((2, 2), torch.float32, "cpu", 0.0)
    assert oomr.STATS["caught"] == 0


def test_context_buffer_original_oom_stands_when_the_room_never_comes(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_OOM_RETRY_S", "0.05")
    monkeypatch.setattr(pp, "routes_here", lambda: True)
    monkeypatch.setattr(pp, "_capturing", lambda: False)
    monkeypatch.setattr(pp, "_context_alloc", lambda *a: (_ for _ in ()).throw(_oom()))
    monkeypatch.setattr(oomr, "_empty", lambda: None)
    monkeypatch.setattr(oomr, "_driver_free", lambda d: 0)
    with pytest.raises(torch.OutOfMemoryError):
        pp.context_buffer((2, 2), torch.float32, "cpu", 0.0)
    assert oomr.STATS["failed"] == 1
    monkeypatch.setenv("FLLIPER_FORMHP_OOM_RETRY_S", "0")                                 # Notaus: no wait, the OOM at once
    oomr.reset_for_tests()
    with pytest.raises(torch.OutOfMemoryError):
        pp.context_buffer((2, 2), torch.float32, "cpu", 0.0)
    assert oomr.STATS["off"] == 1 and oomr.STATS["caught"] == 0


def test_the_class_block_path_retries_with_the_exact_bytes(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_OOM_RETRY_S", "2")
    monkeypatch.setattr(pp, "routes_here", lambda: True)                                 # inside the kept pool: 70 MiB -> the 128 MiB class
    monkeypatch.setattr(pp, "_capturing", lambda: False)
    seen = {}
    real_alloc = oomr.alloc

    def spy(fn, nbytes, what, device=None, **kw):
        seen["nbytes"] = nbytes
        return real_alloc(fn, nbytes, what, device, **kw)

    monkeypatch.setattr(oomr, "alloc", spy)
    monkeypatch.setattr(oomr, "_empty", lambda: None)
    n = {"c": 0}
    real = pp._context_alloc

    def flaky(*a):
        n["c"] += 1
        if n["c"] <= 2:                                   # the class block, then the exact try at once (87-1): both lose; the helper's retry fits
            raise _oom()
        return real(*a)

    monkeypatch.setattr(pp, "_context_alloc", flaky)
    t = pp.context_buffer((70, 262144), torch.float32, "cpu", None)                       # 70 x 262144 x 4 B = 70 MiB
    assert tuple(t.shape) == (70, 262144) and seen["nbytes"] == 70 * MIB                  # §87-A2: the exact bytes, not the 128 MiB class
