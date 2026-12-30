# SPDX-License-Identifier: Apache-2.0
"""formhp-pfpool-fix-1030: the prefill pool (FLLIPER_FORMHP_PF_POOL, default on) priced and counted so that its chunks are not
smaller than the general pool's.

Release boot (c62f1add8 = int209 3fc356a83 for these files), boot_weg2_dkrnfrel1030ibar110302011_c62f1add8d_1030_202226.D.log, TP0,
58k-token prompt in 1600-row chunks (45.5 s) where formb208 (PF_POOL=0) ran 16128-row chunks:

1. RATCHET -- l.20022 "FORMHP-CHUNK-FIT rows=1664 ... need=8670 MiB avail=4000 MiB": the pool price per row was the
   WHOLE kept pool over the rows of a later, narrower pass that grew it (8670 MiB / 1664 rows = 5.2 MiB/row; the 7360-row pass
   that sized the pools had taught ~0.9).
2. DOUBLE COUNT -- l.19828 PDFLIP-GRAPH-POOL private_free_mib=7288 (graph pools 962 before the lend + the kept prefill pools'
   free bytes) was subtracted as graph-private ("free 1413 + cache 10232 - graph-private 7288"), and the kept free bytes were
   never credited to the next pass of the lend that re-uses them.
3. SHARED -- l.19828 pools=0.29:3754/38,0.28:2092/0 after a 7360-row chunk whose allocated transient was 2211 MiB (l.19831
   PDFLIP-VRAM-PEAK): one pool per thread holds the sum of the threads' peaks; the wavefront runs one range at a time on one
   stream, so ONE pool routed by that stream serves all of them.
4. EMPTY -- torch 2.11 CUDACachingAllocator malloc releases the general cache on a failed cudaMalloc only while no pool routing is
   active ("captures_underway.empty() && release_cached_blocks"): a pool pass priced into the general cache empties it first.

CPU only, one file, plain pytest, never -n.
"""

from __future__ import annotations

import contextlib
import os
import sys
import threading
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
from flliper.srt import formhp_pfpool as pp  # noqa: E402
from flliper.srt.planner import graph_pool_ledger as gpl  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

MIB = 1 << 20
# The real torch of collection time (before any fixture's Fake): the teardown reload binds the chain against it.
_REAL_TORCH = sys.modules.get("torch") if "sys" in dir() else None


@pytest.fixture(autouse=True)
def _pricing_chain_full_after():
    """test-leaks-1103 F1c: the env fixture reloads the pricing chain under this file's Fake so the file's own priced
    decisions match the alone import point. Autouse fixtures unwind LAST -- after monkeypatch restored the real torch --
    so the reload HERE hands every FOLLOWING test file the fully-loaded chain it sees when it runs alone.

    nemochonk-1219 (t1): the graph pools' record (``graph_pool_ledger._LAST_PRIVATE_FREE``) the tests below write (962 MiB graph-private) is
    handed back too -- test_formhp_chunk_fit_1026 read it as "graph-private 962" and its formb55 repro went red behind this file."""
    saved_record = dict(gpl._LAST_PRIVATE_FREE)
    yield
    gpl._LAST_PRIVATE_FREE.clear()
    gpl._LAST_PRIVATE_FREE.update(saved_record)
    import importlib
    # The chain was imported under this file's Fake above; bind the REAL torch (captured at collection time, before any Fake
    # went into sys.modules) while reloading, so every following file gets the fully-loaded chain it sees when it runs alone.
    # The monkeypatch of the Fake unwinds around this fixture's teardown; the REAL binding only lives inside the reload loop.
    _real = _REAL_TORCH if _REAL_TORCH is not None else sys.modules.get("torch")
    _prev = sys.modules.get("torch")
    sys.modules["torch"] = _real
    try:
        # entry's registry is rebuilt by the formats' own imports (each formats module calls register_format in its body), so
        # the entry reload is followed by the builtin formats -- downstream files keep the _OPS registry they see alone.
        for _mod in ("flliper.srt.expfmt.loaders.grouped_common", "flliper.srt.expfmt.entry", "flliper.srt.formhp_plan",
                     "flliper.srt.expfmt.formats.nvfp4", "flliper.srt.expfmt.formats.int4",
                     "flliper.srt.expfmt.formats.gguf", "flliper.srt.expfmt.formats.grouped"):
            try:
                importlib.reload(importlib.import_module(_mod))
            except Exception:  # noqa: BLE001 -- keep whatever state the last import left
                pass
    finally:
        sys.modules["torch"] = _prev



class _Pool:
    n = 0

    def __init__(self):
        _Pool.n += 1
        self.id = (0, 1000 + _Pool.n)
        self.segments = []  # [{"total_size", "blocks": [{"state", "size"}]}]

    def snapshot(self):
        return list(self.segments)

    def set(self, total_mib, free_mib):
        self.segments = [{"total_size": int(total_mib * MIB),
                          "blocks": [{"state": "inactive", "size": int(free_mib * MIB)},
                                     {"state": "active_allocated", "size": int((total_mib - free_mib) * MIB)}]}]


class _Stream:
    def __init__(self, h):
        self.cuda_stream = h


class _Cuda:
    """torch.cuda for the pool module: MemPool, use_mem_pool (per-thread route), current_stream (per thread), empty_cache."""

    def __init__(self, log):
        self.log = log
        self.MemPool = _Pool
        self.split = 0
        self.tls = threading.local()

    def is_available(self):
        return True

    def is_current_stream_capturing(self):
        return False

    def current_device(self):
        return 0

    def current_stream(self):
        return _Stream(getattr(self.tls, "stream", 0x77))

    def memory_stats(self):
        return {"inactive_split_bytes.all.current": self.split}

    def empty_cache(self):
        self.log.append(("empty_cache",))

    def use_mem_pool(self, pool):
        log = self.log

        @contextlib.contextmanager
        def cm():
            log.append(("thread_begin", threading.current_thread().name, pool.id))
            try:
                yield
            finally:
                log.append(("thread_end", threading.current_thread().name, pool.id))
        return cm()


class _C:
    """torch._C's stream route (torch 2.11 Module.cpp: _cuda_beginAllocateCurrentStreamToPool / _cuda_endAllocateToPool /
    _cuda_releasePool), with the allocator's "already recording to mempool_id" refusal."""

    def __init__(self, log, cuda):
        self.log, self.cuda, self.active = log, cuda, set()

    def _cuda_beginAllocateCurrentStreamToPool(self, dev, pid):
        if pid in self.active:
            raise RuntimeError("beginAllocateToPool: already recording to mempool_id")
        self.active.add(pid)
        self.log.append(("stream_begin", self.cuda.current_stream().cuda_stream, pid))

    def _cuda_endAllocateToPool(self, dev, pid):
        self.active.discard(pid)
        self.log.append(("stream_end", pid))

    def _cuda_releasePool(self, dev, pid):
        self.log.append(("release", pid))


@pytest.fixture
def env(monkeypatch):
    # test-leaks-1103 F1: seed the boot-wide pricing state before the FIRST lazy import of this file's tests -- in a combined
    # run the helper modules are already in sys.modules (bound to another file's torch, their pool learning filled), alone the
    # fresh import starts at these values. Setting them here makes both runs identical. Done BEFORE the stub goes in so the
    # module imports of this header (and the entry/geometry setters) still bind the real torch.
    log = []
    cuda = _Cuda(log)
    fake_torch = types.SimpleNamespace(cuda=cuda, _C=_C(log, cuda))
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    # test-leaks-1103 F1b: the plan-pricing chain imports LAZILY at the first priced decision -- whichever torch is bound at
    # that first import steers the anchor branch for the whole session, so a combined run priced differently from alone. Reload
    # the chain once per PROCESS HERE, under THIS fixture's Fake -- exactly the point where the chain lands when this file runs
    # alone -- so every run takes the same branch. The entry reload is followed by the builtin formats' own imports (their
    # bodies call register_format), which rebuild the registry for the files that follow. Later fixture calls only re-seed.
    import importlib
    # The builtin formats are NOT reloaded: their bodies bind torch dtype tables that must survive intact for the files that
    # follow. Reloading entry re-runs its registry dict creation and the formats' register_format calls re-fill it lazily.
    for _mod in ("flliper.srt.expfmt.loaders.grouped_common", "flliper.srt.expfmt.entry", "flliper.srt.formhp_plan"):
        try:
            importlib.reload(importlib.import_module(_mod))
        except Exception:  # noqa: BLE001 -- the Fake lacks the dtype attrs of the real torch, same failure as alone
            pass
    for k in list(pp.STATS):
        pp.STATS[k] = 0 if not isinstance(pp.STATS[k], float) else 0.0
    pp._PASS.update(active=False, pools=[], rows=0, stream=0, thread=0)
    pp._SAID.clear()
    pp._KEPT.clear()
    pp._RATIO.clear()
    pp._PTS.clear()
    pp._LEND.clear()
    pp._LEND["rows_max"] = 0
    pp._EMPTY.clear()
    pp._EMPTY["want"] = False
    pp._CREDIT_CACHE.clear()
    pp._CREDIT_CACHE.update(key=None, free=0, whole=0)
    pp._OUTSIDE.clear()
    pp._FRESH.clear()  # formhp-oom229d-1101: the fresh passes / pass prefix are boot-wide module state as well
    pp._FRESH_ROWS.clear()
    pp._CTX.clear()
    pp._CTX["prefix"] = 0
    pp._OUT_FORM.clear()  # formhp-outtrace-1101: the per-form outside is boot-wide module state too
    pp._OUT_FORM_CLEAN.clear()  # formhp-outclean-1102
    pp._LASTPASS.update(id=0, res_start=0, pool_start=0, pool_after=0, rows=0, emptied=0, cache_start=0, creep=0, ctx_end=0, returned=0)
    plan = sys.modules.get("flliper.srt.formhp_plan")
    if plan is not None:  # the tier-excess memo / said flag of the plan are boot-wide too
        plan._TIER_EXCESS_MEMO.clear()
        del plan._TIER_EXCESS_SAID[:]
    pp._WIDEN.clear()  # test-leaks-1103 F1: the widen peak / return / fit / memo, the kept pool's stream and the QSA geometry
    pp._WIDEN_RET.clear()  # are boot-wide too -- a file that ran before this one leaves its readings in them and the price
    pp._POOL_STREAM["h"] = None  # then carries a line this file never taught (alone the fresh import starts empty)
    pp._PASS_PEAK.update(watch=None, id=0)
    pp._QSA.update(ratio=0, budget=0, block_q=1)
    pp._WIDEN_PTS.clear()
    pp._WIDEN_WIDE.clear()
    pp._WIDEN_FIT_SAID.update(key=None)
    pp._WIDEN_LINE_MEMO.clear()
    pp._EMPTY_COUNT_T["t"] = -1e18
    pp._PASS_MS.clear()  # the measured pass walls (formhp-widenfit / formhp-w64 learn from them)
    pp._DROP.update(want=False, assume=False)
    cf.CEILING_PESSIMISTIC.update(n=0, t=-1e18)  # CHUNK-FIT's own once-per-period counters and measured lines: same reason
    cf.RING_DROP.update(drops=0, mib=0.0, side_skips=0)
    cf.DECODE_COLD.update(lent=[0.0, 0], free=[0.0, 0], after=[0.0, 0])
    cf._HOLD_AFTER["left"] = 0
    cf._TREE_CACHE["tc"] = None
    cf.SWALLOWED.clear()
    cf.READ_CREDIT.update(hit=0, zero=0, wait=0, wait_ms=0.0, unprobed=0, untracked=0)
    cf.PREFILL_ROUNDS.clear()
    cf.PREFILL_WALL_SUM[:] = [0.0]
    cf.EMPTY_CACHE_STATS.update({k: 0 for k in cf.EMPTY_CACHE_STATS})
    cf.CACHE_TRIM.update({k: (0 if k != "t" else -1e9) for k in cf.CACHE_TRIM})
    ke = sys.modules.get("flliper.srt.formhp_kv_elastic")
    if ke is not None:  # the executor singleton, the boot tokens and the learned convert/copy-down rates are process-wide too
        ke.install(None)
        ke.set_boot_tokens(None)
        ke.CONVERT_PTS.clear()
        ke.COPYDOWN_MS[:] = [0.0, 0]
    # the boot format / geometry (expfmt.entry._CURRENT, formhp_model_geometry._BOOT_GEO) steer the tier/ring terms of every
    # price -- seed them to the state a fresh import starts from (both modules are already imported by this header's chain,
    # under the real torch). Alone the setters are a no-op; combined they undo the boot format of the file before this one.
    entry_mod = sys.modules.get("flliper.srt.expfmt.entry")
    geo_mod = sys.modules.get("flliper.srt.formhp_model_geometry")
    if entry_mod is not None and getattr(entry_mod, "set_current", None) is not None:
        entry_mod.set_current(None)
    if geo_mod is not None and getattr(geo_mod, "set_boot_geometry", None) is not None:
        geo_mod.set_boot_geometry(None)
    pp._SIDE_STREAMS.clear()
    pp._STREAM_NAMES.clear()
    pp._OT.update({k: (False if isinstance(v, bool) else ([] if isinstance(v, list) else 0)) for k, v in pp._OT.items()})
    ks = sys.modules.get("flliper.srt.formhp_kvstream")
    if ks is not None:
        if hasattr(ks, "_ATT"):  # the attn-stage instrument line is boot-wide process state too
            # test-leaks-1103: reset GENERALLY (list -> [], float -> 0.0, else 0) so a key added on the
            # product side is covered without editing this list; an enumerated update() silently leaves
            # new keys at the previous file's values and re-orders the next file's price decisions.
            for _k, _v in list(ks._ATT.items()):
                ks._ATT[_k] = [] if isinstance(_v, list) else (0.0 if isinstance(_v, float) else 0)
        ks._STAGE.update(row_bytes=0, peak=0, rem=None, priced=0, bytes_total=0, reqs=(), topk_cells=0, priced_cpr=0,
                         last_cap=0, last_credit=0, priced_cap=0, priced_credit=0)
    for n in ("FLLIPER_FORMHP_PF_POOL", "FLLIPER_FORMHP_PF_POOL_MIN_ROWS", "FLLIPER_FORMHP_PF_POOL_SHARED"):
        monkeypatch.delenv(n, raising=False)
    monkeypatch.setattr(pp, "_env_on", lambda name, default=True: os.environ.get(name, "1") not in ("0", "false", "off"))
    monkeypatch.setattr(pp, "min_rows", lambda: int(os.environ.get("FLLIPER_FORMHP_PF_POOL_MIN_ROWS", "1024")))
    return fake_torch, log


def _pass(rows, total_mib, free_mib=None, key="pass"):
    """One pool pass of ``rows`` rows after which the kept pool ``key`` holds ``total_mib`` (``free_mib`` of it free)."""
    with pp.pass_scope(rows, True) as used:
        assert used
        pp._KEPT[key].set(total_mib, total_mib if free_mib is None else free_mib)


# ---------------------------------------------------------------------------------------------------------------------------
# 1. RATCHET
# ---------------------------------------------------------------------------------------------------------------------------

def test_repro_release_boot_a_narrow_pass_that_grew_the_pools_does_not_price_every_row_at_the_whole_pool(env):
    """RED on 3fc356a83: ratio = kept 8670 MiB / 1664 rows = 5.21 MiB/row -> need(1664) = 8670 MiB (l.20022)."""
    _pass(7360, 6364)
    assert abs(pp.mib_per_row() - 6364 / 7360) < 1e-9  # the lend's first pass: its own rows
    _pass(1664, 8670)  # a narrower pass grew the pools the 7360-row pass had sized
    assert pp.mib_per_row() < 1.25
    assert abs(pp.mib_per_row() - 8670 / 7360) < 1e-9  # the pools now hold 8670 MiB for passes up to 7360 rows
    assert pp.need_bytes(1664) < 2100 * MIB  # was 8670 MiB


def test_danger_a_pass_as_wide_as_the_lend_is_priced_at_least_at_what_the_pools_hold(env):
    """Under-booking direction (mutant: the growth alone, (after - before) / rows): the next pass of the lend's widest width needs
    the whole pool -- CHUNK-FIT credits the free part only once (kept_credit), never through the ratio."""
    _pass(7360, 6364)
    _pass(1664, 6600)  # grew by 236 MiB: the growth alone would teach 0.14 MiB/row and leave 6364/7360 the max
    assert pp.need_bytes(7360) >= 6600 * MIB - MIB
    assert pp.need_bytes(9000) >= int(9000 * 6600 / 7360) * MIB - MIB


def test_a_pass_that_did_not_grow_the_pools_teaches_nothing_and_the_lend_resets_at_release(env):
    _pass(7360, 6364)
    _pass(4096, 6364)  # served from the kept pool
    assert pp._RATIO == [pytest.approx(6364 / 7360)]
    assert pp._LEND["rows_max"] == 7360
    pp.release("prefill-done")
    assert pp._LEND["rows_max"] == 0
    _pass(2048, 1500)  # the next lend's first pass: its own rows again
    assert pp._RATIO[-1] == pytest.approx(1500 / 2048)


# ---------------------------------------------------------------------------------------------------------------------------
# 2. DOUBLE COUNT
# ---------------------------------------------------------------------------------------------------------------------------

def test_the_ledger_leaves_the_prefill_pools_out_of_the_graph_private_figure_only():
    segs = [
        {"segment_pool_id": (0, 0), "total_size": 900 * MIB, "allocated_size": 100 * MIB},  # general
        {"segment_pool_id": (7, 0), "total_size": 4000 * MIB, "allocated_size": 3038 * MIB},  # graph pool: 962 free
        {"segment_pool_id": (0, 29), "total_size": 3754 * MIB, "allocated_size": 38 * MIB},  # prefill pass pool
        {"segment_pool_id": (0, 28), "total_size": 2092 * MIB, "allocated_size": 0},  # prefill pass pool
    ]
    s = gpl.sample_from_stats(rank=0, phase="extend", free_bytes=587 * MIB, total_bytes=32111 * MIB,
                              reserved_bytes=41984 * MIB, allocated_bytes=33967 * MIB, peak_bytes=35961 * MIB,
                              segments=segs, exclude_pools=[(0, 29), [0, 28]])
    assert s.private_free_mib == pytest.approx(962 + 3716 + 2092)  # the record (and the swap cascade) keep the whole figure
    assert gpl.last_private_free_bytes() == (962 + 3716 + 2092) * MIB
    assert gpl.last_graph_private_free_bytes() == 962 * MIB
    gpl.sample_from_stats(rank=0, phase="extend", free_bytes=0, total_bytes=1, reserved_bytes=0, allocated_bytes=0, peak_bytes=0,
                          segments=segs)
    assert gpl.last_graph_private_free_bytes() == gpl.last_private_free_bytes()  # nothing left out


def test_the_census_record_hands_the_kept_pool_ids_to_the_ledger():
    import inspect

    from flliper.srt.model_executor import vram_family_census as vfc

    src = inspect.getsource(vfc.log_graph_pool)
    assert "_pp.kept_pool_ids()" in src and "exclude_pools=pf_ids" in src


def test_chunk_fit_subtracts_only_the_graph_pools_as_private():
    segs = [{"segment_pool_id": (7, 0), "total_size": 4000 * MIB, "allocated_size": 3038 * MIB},
            {"segment_pool_id": (0, 29), "total_size": 3754 * MIB, "allocated_size": 38 * MIB}]
    gpl.sample_from_stats(rank=0, phase="extend", free_bytes=0, total_bytes=1, reserved_bytes=0, allocated_bytes=0, peak_bytes=0,
                          segments=segs, exclude_pools=[(0, 29)])
    assert cf.graph_private_free_bytes() == 962 * MIB


def _card(monkeypatch, free_mib, reserved_mib, allocated_mib):
    card = types.SimpleNamespace(
        cuda=types.SimpleNamespace(mem_get_info=lambda *a, **k: (int(free_mib * MIB), 32111 * MIB),
                                   memory_reserved=lambda *a, **k: int(reserved_mib * MIB),
                                   memory_allocated=lambda *a, **k: int(allocated_mib * MIB),
                                   max_memory_allocated=lambda *a, **k: 0, max_memory_reserved=lambda *a, **k: 0,
                                   reset_peak_memory_stats=lambda *a, **k: None, memory_stats=lambda: {},
                                   empty_cache=lambda: None))
    monkeypatch.setitem(sys.modules, "torch", card)
    monkeypatch.setattr(cf.PW, "open_watch", lambda *a, **k: None, raising=False)
    monkeypatch.setattr(cf, "fill_transient_bytes", lambda: 84 * MIB)
    monkeypatch.setattr(cf, "side_transient_bytes", lambda: (15 * MIB, 256 * MIB))
    monkeypatch.setattr(cf, "user_reserve_bytes", lambda: 0, raising=False)
    monkeypatch.setattr(pp, "on", lambda: True)
    monkeypatch.setattr(pp, "min_rows", lambda: 1024)
    monkeypatch.setattr(pp, "pinned_general_bytes", lambda *a, **k: 0)


def _lend(kept_total_mib, kept_free_mib, rows_max, ratio):
    pool = _Pool()
    pool.set(kept_total_mib, kept_free_mib)
    pp._KEPT.clear()
    pp._KEPT["pass"] = pool
    pp._LEND["rows_max"] = rows_max
    pp._RATIO[:] = [ratio]
    pp._CREDIT_CACHE.update(key=None, free=0, whole=0)
    pp.STATS["passes"] = int(pp.STATS.get("passes", 0)) + 1


def test_repro_release_boot_the_kept_free_bytes_are_counted_once(monkeypatch, env):
    """l.20022: free 1413 + cache 10232 - graph-private 7288 (962 graph + 6326 kept free) -> avail 4000 MiB and need(1664)
    8670 MiB. The kept free bytes leave ``avail`` (live, not from the stale record) and come back as the price credit of a pass
    the pool was sized for: the card bytes such a pass needs are its pool price less the free part."""
    _card(monkeypatch, 1413, 33878 + 10232, 33878)
    monkeypatch.setattr(cf, "graph_private_free_bytes", lambda: 962 * MIB)  # the ledger without the prefill pools
    # formhp-paketr-1103: the pool is modelled as ONE segment (6326 free beside one live block) -- the double-count rule credits every free byte here;
    # what an allocation really gets from such a pool is the usable credit's own test (test_formhp_paketr_1103)
    monkeypatch.setattr(pp, "credit_usable_on", lambda: False)
    _lend(6364, 6326, 7360, 6364 / 7360)
    f = cf.ChunkFit(16384, 64)
    f.decide(1)
    general = 10232 - 962 - 6326
    assert f._avail == (1413 + general - 84 - 15 - 256) * MIB  # 4002 MiB as on the boot, but live: no kept byte inside avail
    credit = pp.kept_credit(7360)
    assert credit == 6326 * MIB  # a width the pool was cut for: every free byte
    assert pp.kept_credit(7360 + 64) == 0  # wider: only wholly free segments come back (this pool's one segment holds a live block)
    raw = cf._effective_raw(7360, f.sample, mib_per_row=f.demand_mib_per_row, fit=f.demand_fit())
    assert cf.effective_need_bytes(7360, f.sample, mib_per_row=f.demand_mib_per_row, fit=f.demand_fit()) == max(0, raw - credit)
    # the chunk: a 7360-row pass needs 6364 MiB of pool, 6326 of it already free -> it fits where the old count gave 1600 rows
    rows = cf.fit_rows(16384, f._avail, 64, f.sample, mib_per_row=f.demand_mib_per_row, fit=f.demand_fit(),
                       need=f._need_fn(f.demand_fit()))
    assert rows >= 7360


def test_danger_the_kept_free_bytes_are_never_credited_twice(monkeypatch, env):
    """Mutant direction (the brief's two halves together: priv without the kept bytes AND need less them): avail must not hold
    the bytes the price already credits -- else a pass is booked kept_free short."""
    _card(monkeypatch, 1413, 33878 + 10232, 33878)
    monkeypatch.setattr(cf, "graph_private_free_bytes", lambda: 962 * MIB)
    _lend(6364, 6326, 7360, 6364 / 7360)
    f = cf.ChunkFit(16384, 64)
    f.decide(1)
    assert f._avail <= (1413 + 10232 - 962 - 6326) * MIB
    for r in (2048, 4096, 7360):
        raw = cf._effective_raw(r, f.sample, mib_per_row=f.demand_mib_per_row, fit=f.demand_fit())
        got = cf.effective_need_bytes(r, f.sample, mib_per_row=f.demand_mib_per_row, fit=f.demand_fit())
        assert raw - got <= 6326 * MIB  # one credit at most


def test_per_thread_pools_get_no_credit(env):
    """The release boot's 3968-row pass grew the per-thread pools by 3 GiB with 5.8 GiB free in them: free bytes of one thread's
    pool are no credit for a pass whose ranges land elsewhere."""
    host = _Pool()
    host.set(3754, 3716)
    pp._KEPT["host"] = host
    pp._LEND["rows_max"] = 7360
    assert pp.kept_credit(4096) == 0


def test_the_price_stays_monotone_with_the_credit(monkeypatch, env):
    _card(monkeypatch, 1413, 33878 + 10232, 33878)
    monkeypatch.setattr(cf, "graph_private_free_bytes", lambda: 962 * MIB)
    _lend(6364, 6326, 7360, 6364 / 7360)
    f = cf.ChunkFit(16384, 64)
    f.decide(1)
    need = f._need_fn(f.demand_fit())
    prices = [need(r) for r in range(64, 16384 + 1, 64)]
    assert all(b >= a for a, b in zip(prices, prices[1:]))


def test_the_price_memo_follows_the_lend(monkeypatch, env):
    _card(monkeypatch, 4000, 34000, 33878)
    monkeypatch.setattr(cf, "graph_private_free_bytes", lambda: 0)
    f = cf.ChunkFit(16384, 64)
    f.decide(1)
    assert f._need_fn(None)(512) == cf._effective_raw(512, f.sample, mib_per_row=f.demand_mib_per_row)
    _lend(4000, 4000, 4096, 0.9)  # a lend's pools now kept: a 512-row pass runs in them and carries their price
    assert pp.need_bytes(512) == int(0.9 * 512 * MIB)
    raw = cf._effective_raw(512, f.sample, mib_per_row=f.demand_mib_per_row)
    assert f._need_fn(None)(512) == raw - pp.need_bytes(512) > 0   # the pool pays what the pass takes in it (0.9 MiB a row here), however much more it has free


# ---------------------------------------------------------------------------------------------------------------------------
# 3. SHARED pass pool, routed by the pass's stream
# ---------------------------------------------------------------------------------------------------------------------------

def test_the_pass_and_its_children_on_the_pass_stream_share_one_pool(env):
    fake, log = env

    def child():
        fake.cuda.tls.stream = 0x77  # the wavefront carries the caller's stream
        with pp.child_scope() as used:
            assert used

    with pp.pass_scope(8192, True) as used:
        assert used
        ts = [threading.Thread(target=child, name=f"formhp-pfovl-w{i}") for i in range(3)]
        [t.start() for t in ts]
        [t.join() for t in ts]
    assert set(pp._KEPT) == {"pass"}
    pid = pp._KEPT["pass"].id
    assert log == [("stream_begin", 0x77, pid), ("stream_end", pid), ("release", pid)]  # one entry for all four threads
    assert pp.STATS["children_shared"] == 3 and pp.STATS["made"] == 1
    with pp.pass_scope(8192, True):
        pass
    assert pp.STATS["made"] == 1  # kept across the passes of the lend


def test_a_child_on_another_stream_keeps_its_own_pool(env):
    fake, log = env

    def child():
        fake.cuda.tls.stream = 0x99
        with pp.child_scope() as used:
            assert used

    with pp.pass_scope(8192, True):
        t = threading.Thread(target=child, name="w0")
        t.start()
        t.join()
    assert set(pp._KEPT) == {"pass", "child:w0"}
    assert [e[0] for e in log] == ["stream_begin", "thread_begin", "thread_end", "stream_end", "release"]


def test_without_the_stream_route_the_threads_keep_their_own_pools(env, monkeypatch):
    fake, log = env
    for case in ("switch", "legacy_stream", "no_api"):
        log.clear()
        pp._KEPT.clear()
        if case == "switch":
            monkeypatch.setenv("FLLIPER_FORMHP_PF_POOL_SHARED", "0")
        elif case == "legacy_stream":
            monkeypatch.delenv("FLLIPER_FORMHP_PF_POOL_SHARED")
            fake.cuda.tls.stream = 0  # every thread's stream: never routed by stream
        else:
            fake.cuda.tls.stream = 0x77
            monkeypatch.setattr(fake, "_C", types.SimpleNamespace())
        with pp.pass_scope(4096, True) as used:
            assert used
        assert set(pp._KEPT) == {"host"}, case
        assert [e[0] for e in log] == ["thread_begin", "thread_end"], case


def test_an_exception_in_the_pass_still_ends_the_stream_route(env):
    fake, log = env
    with pytest.raises(ValueError):
        with pp.pass_scope(4096, True):
            raise ValueError("forward failed")
    assert [e[0] for e in log] == ["stream_begin", "stream_end", "release"] and not pp.active()
    assert not fake._C.active


def test_a_failing_stream_route_falls_back_to_the_thread_pool(env, monkeypatch, caplog):
    fake, log = env

    def boom(dev, pid):
        raise RuntimeError("beginAllocateToPool: already recording to mempool_id")
    monkeypatch.setattr(fake._C, "_cuda_beginAllocateCurrentStreamToPool", boom)
    with pp.pass_scope(4096, True) as used:
        assert used
    assert [e[0] for e in log] == ["thread_begin", "thread_end"]
    assert pp.STATS["shared_failed"] == 1 and "shared pass pool not entered" in caplog.text


# ---------------------------------------------------------------------------------------------------------------------------
# 4. small passes inside a lend, EMPTY before a pool pass priced into the general cache
# ---------------------------------------------------------------------------------------------------------------------------

def test_a_small_pass_runs_in_the_kept_pool_only_while_a_lend_holds_it(env):
    with pp.pass_scope(512, True) as used:
        assert not used  # no lend: the general pool
    assert pp.need_bytes(512) == 0
    _pass(4096, 3000)
    with pp.pass_scope(512, True) as used:
        assert used  # the credit counts the kept free bytes as avail: only a pass inside the pool can take them
    pp.release("prefill-done")
    with pp.pass_scope(512, True) as used:
        assert not used


def test_the_requested_empty_runs_before_the_route_and_once(env):
    fake, log = env
    pp.request_empty(True)
    with pp.pass_scope(4096, True):
        pass
    assert [e[0] for e in log] == ["empty_cache", "stream_begin", "stream_end", "release"]
    log.clear()
    with pp.pass_scope(4096, True):
        pass
    assert "empty_cache" not in [e[0] for e in log] and pp.STATS["emptied"] == 1


def test_chunk_fit_requests_the_empty_only_when_the_pool_pass_needs_the_general_cache(monkeypatch, env):
    asked = []
    monkeypatch.setattr(pp, "request_empty", lambda want, why="": asked.append(bool(want)))
    # general cache 3000 MiB, driver free 12000: a fitting pass needs no empty
    _card(monkeypatch, 12000, 33878 + 3000, 33878)
    monkeypatch.setattr(cf, "graph_private_free_bytes", lambda: 0)
    f = cf.ChunkFit(4096, 64)
    f.decide(1)
    assert asked[-1] is False
    # driver free 500, general cache 6000: the chunk lives on the general cache -> empty it before the pool pass
    _card(monkeypatch, 500, 33878 + 6000, 33878)
    monkeypatch.setattr(cf, "graph_private_free_bytes", lambda: 0)
    f = cf.ChunkFit(4096, 64)
    f.decide(1)
    assert asked[-1] is True


# ---------------------------------------------------------------------------------------------------------------------------
# 5. the general split-free book counts the GENERAL pool's split-free bytes only
#    release boot "pool-booked 692 MiB" before any pool pass; "cache 1355 - graph-private 963 ...
#    pool-booked 392 MiB": torch's inactive_split_bytes is device-wide, the graph pools' split-free bytes were booked twice
# ---------------------------------------------------------------------------------------------------------------------------

def test_the_split_free_book_leaves_out_the_graph_and_the_kept_pools_split_bytes(env):
    fake, log = env
    segs = [
        {"segment_pool_id": (7, 0), "total_size": 1000 * MIB, "allocated_size": 400 * MIB},  # graph: 600 split-free
        {"segment_pool_id": (8, 0), "total_size": 362 * MIB, "allocated_size": 0},  # graph: wholly free, NOT split
        {"segment_pool_id": (0, 0), "total_size": 900 * MIB, "allocated_size": 600 * MIB},  # general: 300 split-free
    ]
    gpl.sample_from_stats(rank=0, phase="post-capture", free_bytes=0, total_bytes=1, reserved_bytes=0, allocated_bytes=0,
                          peak_bytes=0, segments=segs)
    assert gpl.last_graph_split_free_bytes() == 600 * MIB
    kept = _Pool()
    kept.set(500, 120)  # one segment with a live block: 120 MiB split-free
    kept.segments.append({"total_size": 380 * MIB, "blocks": [{"state": "inactive", "size": 380 * MIB}]})  # wholly free: not split
    pp._KEPT["pass"] = kept
    fake.cuda.split = (600 + 300 + 120) * MIB  # torch: every pool's split-free bytes
    assert pp.pinned_general_bytes() == 300 * MIB
    gpl._LAST_PRIVATE_FREE["graph_split"] = 0  # no record: the whole device-wide figure less the kept split (over-booking side)
    assert pp.pinned_general_bytes() == 900 * MIB



# ---------------------------------------------------------------------------------------------------------------------------
# 6. WIDEN: a pass wider than the lend's widest drops the kept shared pool first (no segment holds its wider blocks)
# ---------------------------------------------------------------------------------------------------------------------------

def test_a_wider_pass_drops_the_kept_pool_and_empties_before_its_route(env):
    fake, log = env
    _pass(7360, 3500)
    old = pp._KEPT["pass"]
    log.clear()
    with pp.pass_scope(7360, True):
        pass
    assert pp._KEPT["pass"] is old and "empty_cache" not in [e[0] for e in log]  # same width: re-used, nothing emptied
    log.clear()
    with pp.pass_scope(12096, True) as used:
        assert used
        new = pp._KEPT["pass"]
        new.set(5800, 5800)
    assert new is not old and pp.STATS["widened"] == 1
    assert [e[0] for e in log] == ["empty_cache", "stream_begin", "stream_end", "release"]
    assert pp._RATIO[-1] == pytest.approx(5800 / 12096)  # a fresh pool: its own rows
    assert pp._LEND["rows_max"] == 12096


def test_the_wider_pass_is_credited_only_the_wholly_free_segments(env):
    pool = _Pool()
    pool.segments = [
        {"total_size": 2000 * MIB, "blocks": [{"state": "inactive", "size": 2000 * MIB}]},  # wholly free: back to the card
        {"total_size": 1500 * MIB, "blocks": [{"state": "inactive", "size": 1462 * MIB},
                                              {"state": "active_allocated", "size": 38 * MIB}]},  # pinned by a live block
    ]
    pp._KEPT["pass"] = pool
    pp._LEND["rows_max"] = 7360
    pp._CREDIT_CACHE.update(key=None)
    # formhp-paketr-1103 USABLE CREDIT: the pool's allocations are its segments (2000, 1500); the 1500-MiB one does not fit the 1462 MiB left beside
    # the live block, so a pass of the lend's width gets the wholly free 2000 MiB only (before: 2000 + 1462, the fragment counted)
    assert pp.kept_credit(7360) == 2000 * MIB
    assert pp.kept_credit(7424) == 2000 * MIB
    pp._CREDIT_CACHE.update(key=None)
    with pytest.MonkeyPatch.context() as m:
        m.setattr(pp, "credit_usable_on", lambda: False)
        assert pp.kept_credit(7360) == (2000 + 1462) * MIB  # switch off: every free byte, as before



# ---------------------------------------------------------------------------------------------------------------------------
# 7. OUTSIDE (formhp-pfpool-outside-1030): the card bytes a pool pass takes beside its pool are measured and priced
#    formb211a 9dbfef802: rows=10880 need=9108 MiB (pool price; the pool took 8118) at avail 9515 -> PDFLIP-VRAM-PEAK
#    peak_reserved 45246 MiB, FORMHP-VRAMLEDGER NEAR-OOM "free at the peak 191 MiB" (later prompts 5-27 MiB), alloc_retries=1
# ---------------------------------------------------------------------------------------------------------------------------

def test_repro_formb211a_the_bytes_beside_the_pool_are_learned_and_priced(env, monkeypatch):
    """RED on fd5687298: need = ratio x rows only, the 1165 MiB the pass took beside its pool and the side books were unbooked."""
    # formhp-roomalias-1111: this test pins the OUTSIDE term against the learned ratio 0.837; the pool calibration (a measured
    # fresh-pool peak lowering the per-row part) has its own tests in test_formhp_roomalias_poolcal_1111.py
    monkeypatch.setattr(pp, "pool_calibrate_on", lambda: False)
    pp._RATIO[:] = [0.837]
    with pp.pass_scope(10752, True):
        pp._KEPT["pass"].set(8118, 8062)
    # the pass started at 35544 MiB reserved (after the empty; a fake torch reads 0, so the start is set as measured)
    pp._LASTPASS.update(res_start=35544 * MIB, pool_start=0, pool_after=8118 * MIB)
    got = pp.note_outside(45246 * MIB, (84 + 79 + 256) * MIB)
    assert got == (45246 - 35544 - 8118 - 419) * MIB  # 1165 MiB beside the pool, beyond the side books
    assert pp.need_bytes(10880) == int(0.837 * 10880 * MIB) + 1165 * MIB
    assert pp.price_sig()[-1] == 1165 * MIB  # the price memo follows it


def test_danger_the_priced_pool_plus_outside_covers_the_measured_peak(env):
    """Under-booking direction: for the pass it was learned from, pool growth + outside + side books == peak - start."""
    pp._LASTPASS.update(id=3, res_start=36000 * MIB, pool_start=2000 * MIB, pool_after=5000 * MIB, rows=8000)
    out = pp.note_outside(41000 * MIB, 300 * MIB)
    assert (5000 - 2000) * MIB + out + 300 * MIB == (41000 - 36000) * MIB
    assert pp.note_outside(36500 * MIB, 300 * MIB) == 0  # never negative
    assert pp.outside_bytes() == out  # the max of the recent ones


def test_chunk_fit_hands_the_peak_of_a_pool_pass_to_the_outside_term(monkeypatch, env):
    _card(monkeypatch, 9507, 33958 + 2014, 33958)
    monkeypatch.setattr(cf, "graph_private_free_bytes", lambda: 1199 * MIB)
    seen = []
    monkeypatch.setattr(pp, "note_outside", lambda peak, books, swap_book=None, **kw: seen.append((peak, books)))  # formhp-swapbook-1102: + the swap part; formhp-w64f-1103: + staged / res_decision
    f = cf.ChunkFit(16384, 64)
    f.decide(1)
    assert f._side_books0 == (84 + 15 + 256) * MIB
    assert f._side_swap0 == 256 * MIB  # formhp-swapbook-1102: the swap part of the side books (the trace measures it, never subtracts it again)
    monkeypatch.setattr(cf.ChunkFit, "_peaks", staticmethod(lambda torch, watch: (36814 * MIB, 45246 * MIB)))
    f.note_forward(2, 10752)
    f.decide(2)
    assert seen == []  # no pool pass ran under that decision
    f.note_forward(3, 10752)
    pp._LASTPASS["id"] = 7  # a pool pass ran
    f.decide(3)
    assert seen == [(45246 * MIB, (84 + 15 + 256) * MIB)]


# ---------------------------------------------------------------- nemochonk-422b-1224: the drafter behind a pass (device nacht38 id=19: "pass +590 n=11 @3520..3528ms")
def test_the_drafter_behind_a_pass_goes_through_the_pool_the_pass_left(env, monkeypatch):
    fake, log = env
    with pp.tail_scope(4037) as used:                      # nothing kept: nothing is made
        assert not used
    assert log == [] and not pp._KEPT
    with pp.pass_scope(8192, True):
        with pp.tail_scope(4037) as used:                  # inside a pass: the pass's own route stands
            assert not used
    pid = pp._KEPT["pass"].id
    passes, made = pp.STATS["passes"], pp.STATS["made"]
    log.clear()
    with pp.tail_scope(4037) as used:
        assert used and log == [("stream_begin", 0x77, pid)]      # MUTANT (no scope): the general pool cuts 590 MiB behind every chunk
    assert log == [("stream_begin", 0x77, pid), ("stream_end", pid), ("release", pid)]
    assert (pp.STATS["passes"], pp.STATS["made"], pp.STATS["draft_tails"]) == (passes, made, 1) and not pp._PASS["active"]
    with pp.pass_scope(8192, True) as used:                # the next chunk enters it again
        assert used
    log.clear()
    fake.cuda.tls.stream = 0x99                            # another stream than the pool was cut on
    with pp.tail_scope(4037) as used:
        assert not used
    fake.cuda.tls.stream = 0x77
    monkeypatch.setenv("FLLIPER_FORMHP_PFPOOL_DRAFT_TAIL", "0")
    with pp.tail_scope(4037) as used:
        assert not used
    assert log == []


def test_an_error_in_the_drafter_leaves_the_pool_closed(env):
    _fake, log = env
    with pp.pass_scope(8192, True):
        pass
    log.clear()
    with pytest.raises(ValueError):
        with pp.tail_scope(4037):
            raise ValueError("x")
    assert [e[0] for e in log] == ["stream_begin", "stream_end", "release"]
    with pp.pass_scope(8192, True) as used:
        assert used
