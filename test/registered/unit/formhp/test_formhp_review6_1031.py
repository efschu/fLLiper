# SPDX-License-Identifier: Apache-2.0
"""formhp-review6-1031: feature review of f837fa645 (formhp-chunkfit-1031) in desk/formhp-int210-1030 -- the HOCH findings, red on
the merged state (fc5ac78bd), green with the fixes.

(H1) POOL LINE UNDER-BOOKING (NVFP4, measured): ``boot_weg2_dkrnfnvfp4bbar1sw310311421_a1152642b4_1031_142155.D.log`` TP0 learned
     the pool passes id=1..4 (3520 rows 2474 MiB, 3883 / 2750, 11670 / 6886, 3045 / 2126) before the first PF58 pass id=5 (10752 rows,
     pool_after_mib=8126). The ratio price of that pass was 0.7082 x 10752 = 7615 MiB (+ outside; FORMHP-VRAMLEDGER NEAR-OOM:
     "CUDA free at the peak 55 MiB < 400"); f837fa645's line priced it at 6481 MiB -- 1645 MiB below what it took, and the
     first wide decision (10944 rows, 8215 MiB) would have fit 13184 rows. The pool bytes per row of NVFP4 passes scatter by +-15 %
     and rise with the width (no fixed part): one low wide pass (11670 rows, 0.590) is no evidence. Fix: the line / the wide group
     need LINE_MIN_PASSES learned passes of a comparable width, and never price below their highest ratio.
(H2) IN-FLIGHT LEND UNBOUNDED ON THE SCHEDULER THREAD: with a card mover ``_room_inflight`` returned 0 (proceed) whenever converting
     the queued victims was cheaper than the job's eta -- however long the conversion took (Q1-1029 SOLL 4: room_copy_wait_max_ms,
     the loop never stands several seconds for one grow). Fix: join + conversion bounded by room_copy_wait_max_ms, beyond it the
     old path (priced wait with its cap / capped partial room / refusal).
(H3) PRICE MEMO WITHOUT THE TIER VERDICT (merged ggufpf state): ChunkFit's price memo key did not carry the format's tier-call
     excess, which follows the GGUF fused-chain verdict since formhp-ggufpf-1031 -- a FAILED verdict kept the fused (smaller) price.

CPU only, one file, plain pytest, never -n.
"""

from __future__ import annotations

import os
import sys
import threading

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

import test_formhp_kvahead_1027 as ka  # noqa: E402
from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.srt import formhp_pfpool as pp  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=6, suite="base-a-test-cpu")

_reset_boot = ka._reset_boot  # the KV-AHEAD fixture (autouse): ahead on, sync bound 0

MIB = 1 << 20

# NVFP4 boot ..._142155.D.log, FORMHP-PFPOOL PASS id=1..4 (each the first pass of its lend: pool_start_mib=0)
NVFP4_BEFORE_PF58 = [(3520, 2474), (3883, 2750), (11670, 6886), (3045, 2126)]
NVFP4_PF58_PASS5 = (10752, 8126)


@pytest.fixture
def pool(monkeypatch):
    monkeypatch.setattr(pp, "on", lambda: True)
    monkeypatch.setattr(pp, "_eligible_rows", lambda r: True)
    monkeypatch.setattr(pp, "fmt_fixed_bytes", lambda r: 0)
    monkeypatch.setattr(pp, "outside_bytes", lambda: 0)
    monkeypatch.delenv("FLLIPER_FORMHP_PFPOOL_LINE", raising=False)
    # formhp-oom229d-1101: the ratio / line part alone (outside 0 above) -- the fresh-width floor and the context term have their
    # own tests (test_formhp_oom229d_1101)
    for k in ("FLLIPER_FORMHP_PFPOOL_FRESH_CORROB", "FLLIPER_FORMHP_PFPOOL_CONTEXT_PRICE"):
        monkeypatch.setenv(k, "0")
    saved = (list(pp._RATIO), list(pp._PTS), dict(pp._LEND), list(pp._FRESH), list(pp._FRESH_ROWS))
    pp._RATIO.clear()
    pp._PTS.clear()
    pp._FRESH.clear()
    pp._FRESH_ROWS.clear()
    pp._LEND["rows_max"] = 0
    yield pp
    pp._RATIO[:], pp._PTS[:] = saved[0], saved[1]
    pp._FRESH[:], pp._FRESH_ROWS[:] = saved[3], saved[4]
    pp._LEND.clear()
    pp._LEND.update(saved[2])


def _lend(p, rows, after_mib):
    p._LEND["rows_max"] = 0
    p.note_pass(rows, 0, int(after_mib * MIB))
    p._LEND["rows_max"] = 0


def _ratio_price(p, rows):
    return int(p.mib_per_row() * rows * MIB)


# ---------------------------------------------------------------------------------------------------------------------------
# (H1) pool line
# ---------------------------------------------------------------------------------------------------------------------------
def test_repro_nvfp4_first_pf58_pass_is_not_priced_below_the_ratio(pool):
    """RED on fc5ac78bd: need_bytes(10752) = 6481 MiB (the line through the four passes) for a pass that took 8126 MiB."""
    for r, m in NVFP4_BEFORE_PF58:
        _lend(pool, r, m)
    rows, took = NVFP4_PF58_PASS5
    assert pool.need_bytes(rows) == _ratio_price(pool, rows)  # 0.7082 x 10752 = 7615 MiB, the pre-f837 price
    assert pool.need_bytes(rows) >= 7600 * MIB
    # the first wide decision of the boot (rows=10944, 8215 MiB with the outside term) keeps its price
    assert pool.need_bytes(10944) == _ratio_price(pool, 10944)
    _lend(pool, rows, took)
    assert pool.need_bytes(rows) >= took * MIB  # once learned, never below the pass


def test_a_single_wide_pass_is_no_evidence_beyond_it(pool):
    for r, m in NVFP4_BEFORE_PF58:
        _lend(pool, r, m)
    for rows in (11670, 13184, 16384):
        assert pool.need_bytes(rows) == _ratio_price(pool, rows)  # was 0.590 x rows (the one low wide pass)


def test_two_comparable_passes_free_the_wide_width_from_a_narrow_ratio(pool):
    """The f837 intent holds with corroboration: two wide passes (NVFP4 PF58 10752 / 10716 rows) price a wide width by their
    ratio, a later short lend's high ratio no longer raises it."""
    _lend(pool, 10752, 8118)
    _lend(pool, 10716, 8124)
    _lend(pool, 1408, 1172)  # a short lend's first pass (formb225 AWQ id=1: 0.8324 MiB/row)
    assert pool.mib_per_row() == pytest.approx(1172 / 1408)
    want = max(8118 / 10752, 8124 / 10716) * 10752
    assert pool.need_bytes(10752) == int(want * MIB)
    assert pool.need_bytes(10752) < _ratio_price(pool, 10752)


def test_below_the_widest_never_under_the_comparable_ratio(pool):
    _lend(pool, 4096, 3278)
    _lend(pool, 5376, 4082)
    _lend(pool, 10752, 8118)
    _lend(pool, 7872, 6854)  # NVFP4 id=61: 0.871 MiB/row, the scatter at one width
    for rows in (6272, 7000, 7872, 9000):
        comp = [(r, m) for r, m in pool._PTS if r >= pp.WIDE_KEEP_FRAC * rows]
        assert pool.need_bytes(rows) >= int(max(m / r for r, m in comp) * rows * MIB) - 1


def test_never_above_the_ratio_price_and_never_below_a_learned_pass(pool):
    import random

    rnd = random.Random(61)
    for _ in range(300):
        pool._RATIO.clear()
        pool._PTS.clear()
        for _k in range(rnd.randint(1, 7)):
            r = rnd.randint(1024, 16384)
            _lend(pool, r, r * rnd.uniform(0.55, 0.9) + rnd.uniform(0, 400))
        learned = list(pool._PTS)
        for rows in (1024, 2000, 4096, 6272, 8000, 10752, 13184, 16384):
            got = pool.need_bytes(rows)
            assert got <= _ratio_price(pool, rows) + 1
            for rp, m in learned:
                if rp <= rows:
                    assert got >= int(m * MIB) - 1


# ---------------------------------------------------------------------------------------------------------------------------
# (H2) in-flight lend bounded by room_copy_wait_max_ms
# ---------------------------------------------------------------------------------------------------------------------------
def _k_of(ex, nbytes):
    old = ex.transient
    ex.transient = nbytes
    try:
        return ex.k_for(ex.tokens)
    finally:
        ex.transient = old
        ex._k_cache.clear()


def _gated_copy_down(ex):
    gate = threading.Event()
    orig = ex._ahead_run

    def run(job):
        gate.wait(5)
        orig(job)

    ex._ahead_run = run
    ex.background = True
    return gate


def _running_job(monkeypatch):
    w = ka._world()
    ex = w.ex
    gate = _gated_copy_down(ex)
    ex.ahead_target(_k_of(ex, 500))
    assert ex.ahead_pump() == "started"
    missing = [(int(it[0]), int(it[1])) for it in ex._ahead_job["items"]]
    monkeypatch.setattr(ke, "fill_mover", lambda store: object())  # a card mover
    return ex, gate, missing


def test_card_mover_conversion_over_the_wait_cap_leaves_the_old_path(monkeypatch, caplog):
    """RED on fc5ac78bd: returned 0 (convert every queued victim on the scheduler thread) for a conversion of n x 1000 ms."""
    ex, gate, missing = _running_job(monkeypatch)
    monkeypatch.setattr(ke, "copydown_ms_per_victim", lambda: (1e6, "measured n=3"))  # the job lands them later still
    monkeypatch.setattr(ke, "convert_ms_per_victim", lambda: (1000.0, "measured n=9"))
    monkeypatch.setattr(ke, "room_copy_wait_max_ms", lambda: 100.0)
    try:
        with caplog.at_level("INFO", logger=ke.logger.name):
            left = ex._room_inflight(missing, len(missing), len(missing), 0)
        assert left == len(missing)  # the priced wait / capped partial room decides
        assert ex.counters.get("room_inflight_capped") == 1
        msg = [r.getMessage() for r in caplog.records if r.getMessage().startswith(ke.ROOM_INFLIGHT_MARK)]
        assert msg and "SOLL 4" in msg[0]
    finally:
        gate.set()
        ex._ahead_job["thread"].join(5)


def test_card_mover_join_that_leaves_too_much_to_convert_leaves_the_old_path(monkeypatch):
    ex, gate, missing = _running_job(monkeypatch)
    monkeypatch.setattr(ke, "copydown_ms_per_victim", lambda: (0.001, "measured n=3"))  # eta < convert: join
    monkeypatch.setattr(ke, "convert_ms_per_victim", lambda: (50.0, "measured n=9"))
    monkeypatch.setattr(ke, "room_copy_wait_max_ms", lambda: 40.0)
    monkeypatch.setattr(ke, "INFLIGHT_MIN_WAIT_MS", 5.0)
    try:
        left = ex._room_inflight(missing, len(missing), len(missing), 0)  # the gated job lands nothing
        assert left == len(missing)
    finally:
        gate.set()
        ex._ahead_job["thread"].join(5)


def test_card_mover_conversion_inside_the_cap_still_proceeds(monkeypatch):
    ex, gate, missing = _running_job(monkeypatch)
    monkeypatch.setattr(ke, "copydown_ms_per_victim", lambda: (165.0, "measured n=3"))
    monkeypatch.setattr(ke, "convert_ms_per_victim", lambda: (1.4, "seed"))
    monkeypatch.setattr(ke, "room_copy_wait_max_ms", lambda: 2000.0)
    try:
        assert ex._room_inflight(missing, len(missing), len(missing), 0) == 0
        assert ex.counters.get("room_inflight_capped") is None
    finally:
        gate.set()
        ex._ahead_job["thread"].join(5)


# ---------------------------------------------------------------------------------------------------------------------------
# (H3) the price memo follows the tier verdict
# ---------------------------------------------------------------------------------------------------------------------------
def test_price_memo_follows_the_tier_excess(monkeypatch):
    """RED on fc5ac78bd: the memo served the price filled under the fused chain after the verdict FAILED."""
    from flliper.srt import formhp_plan as P

    state = {"x": 0}
    monkeypatch.setattr(P, "tier_transient_excess_bytes", lambda rows, fmt=None, geo=None: state["x"])
    monkeypatch.setattr(cf, "_PLAN_DEFAULT", lambda r: int(0.3 * int(r) * MIB) + P.tier_transient_excess_bytes(r))
    monkeypatch.setattr(cf, "ring_bytes", lambda r: 0)
    monkeypatch.setattr(cf, "_pool_need", lambda r: 0)
    monkeypatch.setattr(cf, "_pool_sig", lambda: None)
    monkeypatch.setattr(cf, "_pool_credit", lambda r: 0)
    f = cf.ChunkFit(16384, 64)
    p0 = f._need_fn(None)(8192)
    state["x"] = 535 * MIB  # GGUF: the fused chain's self-test FAILED -- the old chain's tier call is priced again
    assert f._need_fn(None)(8192) == p0 + 535 * MIB


# ---------------------------------------------------------------------------------------------------------------------------
# (M->fix) the small-chunk demand line never extrapolates a fitted slope beyond the widest forward
# ---------------------------------------------------------------------------------------------------------------------------
def test_small_demand_line_is_not_extrapolated_beyond_the_widest_forward():
    """RED on fc5ac78bd: two forwards whose spread flattened the slope (1024 rows 900 MiB, 1200 rows 950 MiB: b = 0.284) priced a
    4000-row chunk at (609 + 0.284 x 4000) / 4000 = 0.436 MiB/row -- below the 0.79 MiB/row the widest forward ran at. Inside
    the hull's range the line never decided (min(small, hull) is unchanged); beyond it, it is evaluated at the widest forward."""
    pts = [(1024, 900.0), (1200, 950.0)]
    hull = cf.demand_hull(pts)
    assert hull is not None and hull[2] == 2400
    u_old = max(g / r for r, g in pts)
    widest = 950.0 / 1200.0
    got = cf.small_demand_mib_per_row(4000, u_old, hull)
    assert got >= widest - 1e-9 and got <= u_old + 1e-9
    raw = cf._effective_raw(4000, None, lambda r: 10 ** 13, u_old, lambda r: 0, hull)
    assert raw >= int((cf.SMALL_SLACK * widest * 4000 + cf.SMALL_FIXED_MIB) * MIB) - 1


def test_small_demand_line_inside_the_hull_range_never_decides(monkeypatch):
    """Inside the hull's range the price is the same with and without the line; beyond it never above the old price."""
    import random

    rnd = random.Random(1031)
    for _ in range(3000):
        fit = (rnd.uniform(0, 900), rnd.uniform(0.1, 0.8), rnd.randint(2050, 12000))
        u, r = rnd.uniform(0.0, 1.2), rnd.randint(64, 4096)
        monkeypatch.setattr(cf, "demand_line_on", lambda: True)
        on = cf._effective_raw(r, None, lambda x: 10 ** 13, u, lambda x: 0, fit)
        monkeypatch.setattr(cf, "demand_line_on", lambda: False)
        off = cf._effective_raw(r, None, lambda x: 10 ** 13, u, lambda x: 0, fit)
        if r <= fit[2]:
            assert on == off
        else:
            assert on <= off
