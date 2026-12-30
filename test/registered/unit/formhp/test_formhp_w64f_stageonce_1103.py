# SPDX-License-Identifier: Apache-2.0
"""formhp-w64f-1103 (review 94 of bae665070): the outside of a pool pass takes the KV staging off EXACTLY ONCE, and the PASS line names a
transient between the decision and the pass start.

F1: ``ChunkFit._collect`` handed ``note_outside`` the decision peak LESS the pass's staging, while ``note_outside`` subtracts the pool growth
``pool_after - pool_start`` -- which already holds the staging (the staged extend runs inside the routed pass pool: new segments for it are pool
growth, ``formhp_pfpool.pass_scope`` only takes it out of the RATIO's ``after_learn``). A pass without a drop (the decision peak wins the min with
the pass's own) subtracted it twice: outside under-priced by the staging (OOM direction; 230at "staging priced 336 MiB, ran 336 MiB" per pass at a
340k prefix). The raw peak goes in now; the growth takes the staging off.

F2: ``prepass_peak_mib`` (the decision peak over the pass's own) shows a dropped pool; ``prepass_growth_mib`` = the highest reserved before the pass
over the reserved when CHUNK-FIT's watch opened shows a pre-pass transient without a drop as well, and reads ~0 for a drop (the pool was there at
the decision).

CPU only, plain pytest, never -n.
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

from test_formhp_kvstream_1102 import ks, stage  # noqa: E402,F401 -- fixtures
from test_formhp_pfpool_fix_1030 import env  # noqa: E402,F401 -- fixture
from test_formhp_w64_passpeak_1103 import (  # noqa: E402,F401 -- the 230at drop pass and its fake allocator
    RES_BEFORE, RES_START, POOL_AFTER, BESIDE, SIDE, _Alloc, _drop_pass, _kept_lend, _state)
from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
from flliper.srt import formhp_pfpool as pp  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

MIB = 1 << 20
STAGED = 336        # 230at: "FORMHP-KVSTREAM staging priced 336 MiB, ran 336 MiB"
BESIDE_REAL = 300   # what the pass really took beside its pool


def _collect_after_pool_pass(stage, monkeypatch, *, res_start_mib, pool_start_mib, staged_mib, beside_mib, side_mib=0):
    """A pool pass without a drop: the staging cut new pool segments (pool growth = staged), ``beside_mib`` landed beside the pool. CHUNK-FIT's
    ``_collect`` reads its decision peak (= the pass's: nothing was handed back before it) and hands it to ``note_outside``."""
    import torch

    fit = cf.ChunkFit(16384, 64)
    rows, a0 = 4096, 30000 * MIB
    peak_res = (res_start_mib + staged_mib + beside_mib) * MIB
    monkeypatch.setattr(cf.ChunkFit, "_peaks", staticmethod(lambda t, w: (a0 + 900 * MIB, peak_res)))
    pp._LASTPASS.update(id=7, res_start=res_start_mib * MIB, pool_start=pool_start_mib * MIB, pool_after=(pool_start_mib + staged_mib) * MIB,
                        rows=rows, emptied=0, cache_start=0, creep=0, ctx_end=344640, returned=0, dropped=0)
    pp._PASS_PEAK.update(watch=None, id=0)  # a torch without the counter: the decision's peak is the reading (as before the fix, both sides)
    seen = {}
    real = pp.note_outside

    def spy(*a, **k):
        seen["out"] = real(*a, **k)
        return seen["out"]

    monkeypatch.setattr(pp, "note_outside", spy)
    stage.note_staged(staged_mib * MIB)
    fit._last, fit._ran, fit._ran_reqs = (rows, a0, 5), (6, rows), 1
    fit._decided_room, fit._decided_credit = 0, 0
    fit._watch = None
    fit._pool_pass_id0 = 6
    fit._side_books0 = side_mib * MIB
    fit._collect(torch, 6)
    return seen.get("out")


def test_repro_f1_a_pass_without_a_drop_takes_its_staging_off_once(stage, monkeypatch):
    out = _collect_after_pool_pass(stage, monkeypatch, res_start_mib=40000, pool_start_mib=10000, staged_mib=STAGED, beside_mib=BESIDE_REAL)
    # RED before: (peak - 336) - res_start - growth 336 = 300 - 336 -> 0 MiB learned; the pass took 300 MiB beside its pool
    assert out == BESIDE_REAL * MIB, None if out is None else out >> 20
    assert pp.STATS["staged_mib"] == STAGED


def test_f1_staging_served_from_free_pool_blocks_is_not_taken_off_at_all(stage, monkeypatch):
    """The staging fitted into the kept pool's free blocks: no reserved growth, no pool growth -- the peak is the beside bytes alone, nothing to
    subtract (taking ``staged`` off by name would under-price by it)."""
    import torch

    fit = cf.ChunkFit(16384, 64)
    rows, a0 = 4096, 30000 * MIB
    monkeypatch.setattr(cf.ChunkFit, "_peaks", staticmethod(lambda t, w: (a0, (40000 + BESIDE_REAL) * MIB)))
    pp._LASTPASS.update(id=7, res_start=40000 * MIB, pool_start=10000 * MIB, pool_after=10000 * MIB, rows=rows, emptied=0, cache_start=0, creep=0,
                        ctx_end=344640, returned=0, dropped=0)
    pp._PASS_PEAK.update(watch=None, id=0)
    stage.note_staged(STAGED * MIB)
    fit._last, fit._ran, fit._ran_reqs = (rows, a0, 5), (6, rows), 1
    fit._decided_room, fit._decided_credit = 0, 0
    fit._watch, fit._pool_pass_id0, fit._side_books0 = None, 6, 0
    fit._collect(torch, 6)
    assert pp._OUTSIDE[-1] == BESIDE_REAL * MIB


def test_f1_the_drop_pass_is_unchanged(env):
    """The 230at drop pass (PASS id=125): the pass's own peak wins the min; the raw decision peak beside it changes nothing."""
    fake, _log = env
    alloc = _Alloc(fake, RES_BEFORE)
    _kept_lend(fake, alloc)
    _peak, out = _drop_pass(fake, alloc)
    assert out == 0 and pp.widen_mib_per_row() == pytest.approx((POOL_AFTER + BESIDE - SIDE) / 2560.0, rel=1e-6)


def test_f2_prepass_growth_reads_zero_for_a_drop_and_the_transient_without_one(env):
    fake, _log = env
    alloc = _Alloc(fake, RES_BEFORE)
    _kept_lend(fake, alloc)
    # (a) the drop: the decision peak was the kept pool, there at the decision -- prepass_peak 8624, prepass_growth 0
    from flliper.srt import formhp_peak_watch as PW

    pp.request_drop(True)
    watch = PW.open_watch(fake.cuda)
    res_dec = alloc.res
    alloc.back = (RES_BEFORE - RES_START) * MIB
    with pp.pass_scope(2560, True):
        alloc.take(POOL_AFTER + BESIDE)
        pp._KEPT["pass"].set(POOL_AFTER, 0)
    _a, peak = PW.read(watch, fake.cuda)
    PW.close(watch)
    pp.note_outside(int(peak), SIDE * MIB, res_decision=res_dec)
    assert pp.STATS["prepass_peak_mib"] == RES_BEFORE - (RES_START + POOL_AFTER + BESIDE)
    assert pp.STATS["prepass_growth_mib"] == 0
    # (b) no drop: 700 MiB cut between the decision and the pass start (e.g. a side stream's segment) -- prepass_peak 0, prepass_growth 700
    watch = PW.open_watch(fake.cuda)
    res_dec = alloc.res
    alloc.take(700)
    with pp.pass_scope(2048, True):
        alloc.take(100)
    _a, peak = PW.read(watch, fake.cuda)
    PW.close(watch)
    pp.note_outside(int(peak), 0, res_decision=res_dec)
    assert pp.STATS["prepass_peak_mib"] == 0 and pp.STATS["prepass_growth_mib"] == 700
    # (c) no decision reading: -1
    pp.note_outside(int(peak), 0)
    assert pp.STATS["prepass_growth_mib"] == -1


def test_the_caller_hands_the_raw_peak_and_the_watch_base():
    import inspect

    src = inspect.getsource(cf.ChunkFit._collect)
    assert "_pp.note_outside(int(peak_res)," in src and "staged=int(staged)" in src and "res_decision=" in src
    assert "self._watch_res0 = int(torch.cuda.memory_reserved())" in inspect.getsource(cf.ChunkFit._open_measure)
    assert "self._open_measure(torch, rows, forward_ct)" in inspect.getsource(cf.ChunkFit.decide)
