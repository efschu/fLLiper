# SPDX-License-Identifier: Apache-2.0
"""formhp-chunkfit-1031: three generic chunk-width defects of the AWQ prefill (formb225), each fixed for every expert format.

Evidence: AWQ boot ``boot_weg2_dkrnfawqbbar1sw310311339_a1152642b4_1031_133928.D.log`` (TP0) ran PF58 in 1100-2624-row chunks,
NVFP4 (``..._dkrnfnvfp4bbar1sw310311421_a1152642b4_1031_142155.D.log``) in 10752.

(1) RATCHET: the small-chunk price's per-row demand was ``max(growth / rows)`` -- "demand 0.40 MiB/row"
    "demand 0.56 MiB/row": a narrow chunk's growth carries the fixed part a / rows, raised the price of every width and so narrowed
    the next chunk. Same structure in the pass pool's ``max(pool / rows)`` (``formhp_pfpool._RATIO``). Now both evaluate the
    measured line a + b x rows at the priced width (never above the old price: no width narrower, NVFP4 included; never below a
    measured forward / pass).
(2) IN-FLIGHT: "ElasticRefused: KV-AHEAD: 446 of 706 victim(s) have no CPU copy yet ... copy-down eta 981 ms at 2.20
    ms/victim (... copy-down seed)" while the room RAM copy wrote the band at a MEASURED 165 ms/expert. A lend that only waits for
    copies a running job writes is no longer refused; the price's eta no longer takes the copy-down's seed over a measured rate.
(3) FDEV TRANSIENT: the KV-elastic fill / copy-down transient of a format's device converters was booked as NVFP4's 2x / 3x payload;
    the grouped converters' counted peak is larger (marlin_to_rows ~5 copies per 1-byte weight); rows_to_marlin had no memory cap.

CPU only, one file, plain pytest, never -n.
"""

from __future__ import annotations

import os
import sys
import threading
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402
import torch  # noqa: E402

import test_formhp_kvahead_1027 as ka  # noqa: E402
from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.srt import formhp_pfpool as pp  # noqa: E402
from flliper.srt.expfmt.descriptor import FormatDescriptor  # noqa: E402
from flliper.srt.expfmt.kernel_impl import marlin_grouped_batch as mgb  # noqa: E402
from flliper.srt.layers.moe import formhp_cpu_tier  # noqa: E402,F401 -- a server has it since its start; its first import takes seconds, and the copy thread's time is measured here
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

_reset_boot = ka._reset_boot  # the KV-AHEAD fixture (autouse): ahead on, sync bound 0

MIB = 1 << 20
AWQ = FormatDescriptor("int-zp", 4, 32, "bfloat16", "ct-pack-quantized", zp_dtype="int4")  # cyankiwi Qwen3.8-Flash-Next AWQ
H_NF, I_NF = 2560, 640  # Qwen3.8-Flash-Next hidden / moe_intermediate (config.json of the AWQ checkpoint)


def _no_ring(_r):
    return 0


def _plan_huge(_r):
    return 10 ** 13  # the plan / sample price never decides in these tests


# ---------------------------------------------------------------------------------------------------------------------------
# (1) RATCHET -- the small-chunk demand
# ---------------------------------------------------------------------------------------------------------------------------
def test_repro_formb225_narrow_chunks_no_longer_raise_every_width():
    # the AWQ fit of the boot's forwards: growth = 197 MiB + 0.318 MiB/row; the ratchet stood at 0.56 MiB/row
    line = (197.0, 0.318)
    assert cf.small_demand_mib_per_row(1100, 0.56, line) == pytest.approx(197 / 1100 + 0.318)  # 0.497: this width's own demand
    assert cf.small_demand_mib_per_row(4096, 0.56, line) == cf.SMALL_FLOOR_MIB_PER_ROW  # 0.366 -> the floor 0.40, not 0.56
    assert cf.small_demand_mib_per_row(600, 0.56, line) == 0.56  # a narrower width than measured: never above the old price
    assert cf.small_need_bytes(4096, 0.56, _no_ring, line) < cf.small_need_bytes(4096, 0.56, _no_ring)


def test_without_a_line_or_switched_off_the_old_demand(monkeypatch):
    assert cf.small_demand_mib_per_row(2000, 0.56, None) == 0.56
    assert cf.small_demand_mib_per_row(2000, None, None) == cf.SMALL_FLOOR_MIB_PER_ROW
    monkeypatch.setattr(cf, "demand_line_on", lambda: False)
    assert cf.small_demand_mib_per_row(2000, 0.56, (197.0, 0.318)) == 0.56


def test_env_switch_default_on(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_CHUNK_DEMAND_LINE", raising=False)
    assert cf.demand_line_on()
    monkeypatch.setenv("FLLIPER_FORMHP_CHUNK_DEMAND_LINE", "0")
    assert not cf.demand_line_on()


def test_never_above_the_old_price_property():
    g = torch.Generator().manual_seed(1031)
    for _ in range(2000):
        u = float(torch.rand(1, generator=g)) * 0.8
        a = float(torch.rand(1, generator=g)) * 900
        b = 0.1 + float(torch.rand(1, generator=g)) * 0.5
        r = int(torch.randint(1, 4097, (1,), generator=g))
        assert cf.small_need_bytes(r, u, _no_ring, (a, b)) <= cf.small_need_bytes(r, u, _no_ring)


def test_no_under_booking_at_any_measured_width():
    # the AWQ forwards (rows, growth MiB) on the line 197 + 0.318 rows with noise: the price of each measured width covers it
    pts = [(1152, 570.0), (1344, 640.0), (1408, 655.0), (1664, 735.0), (2176, 890.0), (2624, 1030.0)]
    hull = cf.demand_hull(pts)
    u_old = max(gr / r for r, gr in pts)
    for r, gr in pts:
        price = cf.small_need_bytes(r, u_old, _no_ring, (hull[0], hull[1])) / MIB
        assert price >= cf.SMALL_SLACK * gr + cf.SMALL_FIXED_MIB - 1e-6, (r, gr, price)


def test_fit_rows_never_narrower_property(monkeypatch):
    """NVFP4 rule: with the line the chunk width is never narrower than without it, for any sample / demand / room."""
    g = torch.Generator().manual_seed(7)
    for _ in range(300):
        n = int(torch.randint(2, 6, (1,), generator=g))
        a0 = float(torch.rand(1, generator=g)) * 600
        b0 = 0.2 + float(torch.rand(1, generator=g)) * 0.3
        rows = sorted({int(x) for x in torch.randint(1024, 12000, (n,), generator=g).tolist()})
        if len(rows) < 2:
            continue
        pts = [(r, a0 + b0 * r + float(torch.rand(1, generator=g)) * 80) for r in rows]
        hull = cf.demand_hull(pts)
        u = max(gr / r for r, gr in pts)
        avail = int((500 + float(torch.rand(1, generator=g)) * 9000) * MIB)
        monkeypatch.setattr(cf, "demand_line_on", lambda: False)
        old = cf.fit_rows(16384, avail, 64, None, _plan_huge, u, _no_ring, hull)
        monkeypatch.setattr(cf, "demand_line_on", lambda: True)
        new = cf.fit_rows(16384, avail, 64, None, _plan_huge, u, _no_ring, hull)
        assert new >= old, (pts, avail, old, new)


def test_after_narrow_chunks_the_next_width_is_what_the_room_pays(monkeypatch):
    """The formb225 loop: a chunk's width is priced, the chunk runs and teaches its growth (a + b x rows, a = 197 MiB, b = 0.318),
    the next width is priced with what it taught. Old: max(growth/rows) of the narrow chunks prices every width beyond the hull's
    2x range -- the first decision after two ~1100-row chunks is 2304 rows (the hull's edge). New: 3072, the width the room pays
    by the line; both settle at the same width (3136 rows), the new one never narrower on the way."""
    a_true, b_true = 197.0, 0.318
    avail = 1800 * MIB + cf.NEAR_OOM_MIB * MIB

    def run(line_on):
        monkeypatch.setattr(cf, "demand_line_on", lambda: line_on)
        pts = [(1088, a_true + b_true * 1088 + 40), (1152, a_true + b_true * 1152 + 40)]  # two narrow first chunks
        widths = []
        for _ in range(6):
            u = max(gr / r for r, gr in pts)
            hull = cf.demand_hull(pts)
            w = cf.fit_rows(4096, avail, 64, None, _plan_huge, u, _no_ring, hull)
            widths.append(w)
            pts.append((w, a_true + b_true * w + 40))
        return widths

    old, new = run(False), run(True)
    assert all(n >= o for n, o in zip(new, old)), (old, new)
    # formhp-review6-1031: the line is no longer extrapolated beyond the widest forward (a slope fitted over 1088 / 1152 rows, 64
    # rows apart, is noise there) -- the first step is the hull's edge (2304, the demandfit-1027 stepwise growth), as before
    assert (old[0], new[0]) == (2304, 2304), (old, new)
    assert old[-1] == new[-1] == 3136
    for w in new:  # every width taken pays the true growth within the room
        assert cf.SMALL_SLACK * (a_true + b_true * w + 40) + cf.SMALL_FIXED_MIB <= 1800


# ---------------------------------------------------------------------------------------------------------------------------
# (1) RATCHET -- the pass pool's price
# ---------------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def pool(monkeypatch):
    monkeypatch.setattr(pp, "on", lambda: True)
    monkeypatch.setattr(pp, "_eligible_rows", lambda r: True)
    monkeypatch.setattr(pp, "fmt_fixed_bytes", lambda r: 0)
    monkeypatch.delenv("FLLIPER_FORMHP_PFPOOL_LINE", raising=False)
    # formhp-oom229d-1101: these tests price the ratio / line part alone -- the fresh-width floor and the context term have their
    # own tests (test_formhp_oom229d_1101)
    for k in ("FLLIPER_FORMHP_PFPOOL_FRESH_CORROB", "FLLIPER_FORMHP_PFPOOL_CONTEXT_PRICE"):
        monkeypatch.setenv(k, "0")
    saved = (list(pp._RATIO), list(pp._PTS), list(pp._OUTSIDE), dict(pp._LEND), list(pp._FRESH), list(pp._FRESH_ROWS))
    pp._RATIO.clear()
    pp._PTS.clear()
    pp._OUTSIDE.clear()
    pp._FRESH.clear()
    pp._FRESH_ROWS.clear()
    pp._LEND["rows_max"] = 0
    yield pp
    pp._RATIO[:], pp._PTS[:], pp._OUTSIDE[:] = saved[0], saved[1], saved[2]
    pp._FRESH[:], pp._FRESH_ROWS[:] = saved[4], saved[5]
    pp._LEND.clear()
    pp._LEND.update(saved[3])


def _lend(p, rows, after_mib):
    """A lend's first pass (the pools empty before it) that grew them to ``after_mib``; the lend ends after it."""
    p._LEND["rows_max"] = 0
    p.note_pass(rows, 0, int(after_mib * MIB))
    p._LEND["rows_max"] = 0


def test_repro_a_short_lend_no_longer_raises_the_next_long_prompt(pool):
    # NVFP4 PF58: lends of 10752-row passes at 0.755 MiB/row (FORMHP-PFPOOL PASS ... pool_after_mib=8118); then a short request's
    # lend: a 960-row first pass that took 1000 MiB (1.04 MiB/row) -- the ratio price of the next 10752-row chunk was 1.04 x rows
    # formhp-review6-1031 CORROBORATION: two wide passes (LINE_MIN_PASSES) speak for the wide width -- one is no evidence (NVFP4
    # id=3, 11670 rows at 0.590 MiB/row, under-priced the next 10752-row pass by 1645 MiB; test_formhp_review6_1031)
    _lend(pool, 10752, 8118)
    _lend(pool, 10752, 8118)
    _lend(pool, 960, 1000)
    assert pool.mib_per_row() == pytest.approx(1000 / 960)
    assert pool.need_bytes(10752) == int(8118 * MIB)  # the wide passes' own ratio, not the short one's
    assert pool.need_bytes(10752) < int(pool.mib_per_row() * 10752 * MIB)
    assert pool.need_bytes(960) >= int(1000 * MIB)  # never below a learned pass of that width


def test_pool_price_never_above_the_ratio_price_and_never_below_a_learned_pass(pool):
    g = torch.Generator().manual_seed(11)
    for _ in range(200):
        pool._RATIO.clear()
        pool._PTS.clear()
        for _k in range(int(torch.randint(1, 6, (1,), generator=g))):
            r = int(torch.randint(512, 16384, (1,), generator=g))
            _lend(pool, r, 150 + 0.7 * r + float(torch.rand(1, generator=g)) * 300)
        learned = list(pool._PTS)
        for r in (512, 1024, 2000, 4096, 8000, 10752, 16384, 30000):
            got = pool.need_bytes(r)
            assert got <= int(pool.mib_per_row() * r * MIB) + 1
            for rp, m in learned:
                if rp <= r:
                    assert got >= int(m * MIB) - 1, (r, rp, m, got)


def test_pool_price_beyond_the_widest_pass_never_extrapolates_a_flat_slope(pool):
    """Danger direction UNDER-BOOKING: two passes whose noise flattened the fitted slope (1024 rows 1000 MiB, 2048 rows 1100 MiB:
    0.098 MiB/row) must not price a 16384-row pass at a + b x rows (~2.5 GiB); with a >= 0 the widest pass bounds it at its own
    ratio x rows (1100 / 2048 x 16384 = 8800 MiB) -- the price holds that bound."""
    _lend(pool, 1024, 1000)
    _lend(pool, 2048, 1100)
    assert pool.need_bytes(16384) >= int(1100 / 2048 * 16384 * MIB) - 1
    assert pool.need_bytes(4096) >= int(1100 / 2048 * 4096 * MIB) - 1


def test_pool_price_below_the_widest_never_undercuts_a_narrow_learned_pass(pool):
    """Danger direction UNDER-BOOKING: the upper line is fitted over passes >= MIN_SAMPLE_ROWS only; a short request's 960-row pass
    that took 1000 MiB is below the line of the wide passes there (0.732 x 1000) -- the price of a 1000-row pass keeps the 1000 MiB."""
    _lend(pool, 4096, 3000)
    _lend(pool, 8192, 6000)
    _lend(pool, 960, 1000)
    assert pool.line_mib(1000) >= 1000.0
    assert pool.need_bytes(1000) >= int(1000 * MIB)


def test_pool_line_off_or_ratio_set_from_outside_is_the_old_price(pool, monkeypatch):
    _lend(pool, 10752, 8118)
    _lend(pool, 960, 1000)
    monkeypatch.setenv("FLLIPER_FORMHP_PFPOOL_LINE", "0")
    assert pool.need_bytes(10752) == int(pool.mib_per_row() * 10752 * MIB)
    monkeypatch.delenv("FLLIPER_FORMHP_PFPOOL_LINE")
    pool._RATIO[:] = [0.837]  # a test / reset sets the ratio: no stale line from the points
    assert pool.line_mib(10752) is None
    assert pool.need_bytes(10880) == int(0.837 * 10880 * MIB)


def test_pool_price_memo_key_follows_the_points(pool):
    s0 = pool.price_sig()
    _lend(pool, 4096, 3000)
    assert pool.price_sig() != s0


# ---------------------------------------------------------------------------------------------------------------------------
# (2) IN-FLIGHT -- a lend waiting only for a running copy is not refused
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
    """Start a KV-AHEAD copy-down for the room's victims that runs only when the returned event is set (a running job)."""
    gate = threading.Event()
    orig = ex._ahead_run

    def run(job):
        gate.wait(60)
        orig(job)

    ex._ahead_run = run
    ex.background = True
    return gate


def test_repro_formb225_a_lend_waiting_for_a_running_copy_is_not_refused(caplog, monkeypatch):
    monkeypatch.setattr(ke, "INFLIGHT_MIN_WAIT_MS", 20000.0)      # (it goes on as soon as the copy has landed)
    w = ka._world()
    ex = w.ex
    ex.room_quiet = False
    ex.room_wait = lambda conv, n_vic, **k: (False, "narrow chunks cheaper (test)")  # the old path: a refusal
    gate = _gated_copy_down(ex)
    ex.ahead_target(_k_of(ex, 500))
    assert ex.ahead_pump() == "started" and ex._ahead_job is not None
    join = ex._inflight_join

    def waits(need, max_ms):
        """The copy runs from when the lend waits for it, however long the lend has taken to get there."""
        gate.set()
        return join(need, max_ms)

    ex._inflight_join = waits
    with caplog.at_level("INFO", logger=ke.logger.name):
        ch = ex.set_transient(500)
    assert ch is not None and ex.transient == 500
    assert ex.counters.get("room_inflight") == 1
    msg = [r.getMessage() for r in caplog.records if r.getMessage().startswith(ke.ROOM_INFLIGHT_MARK)]
    assert msg and "joined the running job" in msg[0] and "queued in a running copy job" in msg[0]
    assert ch.converted == 0  # every victim landed as a copy: the grow flipped them


def test_switch_off_refuses_as_before(monkeypatch):
    monkeypatch.setattr(ke, "room_inflight_wait_on", lambda: False)
    w = ka._world()
    ex = w.ex
    ex.room_quiet = False
    ex.room_wait = lambda conv, n_vic, **k: (False, "narrow chunks cheaper (test)")
    gate = _gated_copy_down(ex)
    ex.ahead_target(_k_of(ex, 500))
    assert ex.ahead_pump() == "started"
    try:
        with pytest.raises(ke.ElasticRefused, match="KV-AHEAD"):
            ex.set_transient(500)
    finally:
        gate.set()
        ex._ahead_job["thread"].join(5)
    assert ex.transient == 0


def test_without_a_running_job_the_old_path_decides():
    w = ka._world()
    ex = w.ex
    ex.room_quiet = False
    ex.room_wait = lambda conv, n_vic, **k: (False, "narrow chunks cheaper (test)")
    with pytest.raises(ke.ElasticRefused, match="KV-AHEAD"):
        ex.set_transient(500)
    assert ex.counters.get("room_inflight") is None


def test_with_a_card_mover_converting_beats_a_slow_job(monkeypatch, caplog):
    """A card mover converts a victim in ~1.4 ms; the room RAM copy of formb225 took 165 ms: the grow does not wait for the job,
    it converts (returns 0 = proceed), and the job is left to the grow's ahead_stop."""
    w = ka._world()
    ex = w.ex
    gate = _gated_copy_down(ex)
    ex.ahead_target(_k_of(ex, 500))
    assert ex.ahead_pump() == "started"
    missing = [(int(it[0]), int(it[1])) for it in ex._ahead_job["items"]]
    monkeypatch.setattr(ke, "copydown_ms_per_victim", lambda: (165.0, "measured n=3"))
    monkeypatch.setattr(ke, "fill_mover", lambda store: object())
    try:
        with caplog.at_level("INFO", logger=ke.logger.name):
            left = ex._room_inflight(missing, len(missing), len(missing), 0)
        assert left == 0
        assert not ex._ahead_job["finished"].is_set()  # never joined
        msg = [r.getMessage() for r in caplog.records if r.getMessage().startswith(ke.ROOM_INFLIGHT_MARK)]
        assert msg and "converted on the card by this grow" in msg[0] and "joined" not in msg[0]
    finally:
        gate.set()
        ex._ahead_job["thread"].join(5)


def test_without_a_card_mover_a_job_that_does_not_land_leaves_the_old_path(monkeypatch, caplog):
    """Danger direction REFUSAL HIDDEN AS A GROW: with the host converters (no card mover, ``max_convert`` per change) a join that
    timed out returns what is still missing -- the old price / partial room / refusal decides on it, never a grow that would run
    short of CPU rows."""
    monkeypatch.setattr(ke, "INFLIGHT_MIN_WAIT_MS", 5.0)
    monkeypatch.setattr(ke, "copydown_ms_per_victim", lambda: (0.1, "measured n=3"))
    w = ka._world()
    ex = w.ex
    gate = _gated_copy_down(ex)
    ex.ahead_target(_k_of(ex, 500))
    assert ex.ahead_pump() == "started"
    missing = [(int(it[0]), int(it[1])) for it in ex._ahead_job["items"]]
    try:
        with caplog.at_level("INFO", logger=ke.logger.name):
            left = ex._room_inflight(missing, len(missing), len(missing), 0)
        assert left == len(missing)
        msg = [r.getMessage() for r in caplog.records if r.getMessage().startswith(ke.ROOM_INFLIGHT_MARK)]
        assert msg and f"{len(missing)} still missing" in msg[0]
    finally:
        gate.set()
        ex._ahead_job["thread"].join(5)


def test_victims_no_job_queued_keep_the_old_path():
    w = ka._world()
    ex = w.ex
    assert ex._room_inflight([(0, 1), (1, 3)], 2, 6, 0) == 2  # no running job: unchanged


def test_repro_formb225_the_eta_takes_a_measured_room_copy_over_the_copy_down_seed(monkeypatch):
    # PF58: fits 1920, remaining 50590, target 16384; ~700 victims without a copy (the band's coverage: "covered=697");
    # line seed (290 ms, 0.15 ms/row), convert seed 1.40 ms. The seed eta (700 x 2.2 ms) says the copies come within 3 narrow
    # chunks -> narrow; the room RAM copy that really writes them ran at a measured 165.58 ms/expert -> 27 narrow chunks -> wait.
    from flliper.srt import formhp_room_copy as frc

    monkeypatch.setattr(ke, "COPYDOWN_MS", [0.0, 0])  # the copy-down: never a rate (its jobs < COPYDOWN_MIN_ROWS rows)
    monkeypatch.setattr(cf, "room_copy_of", lambda ex: object())
    monkeypatch.setattr(frc, "_RATE", {"ewma": 165.58, "n": 289})  # "copy rows=289 ... ms_per_expert=165.58(measured)"
    ok, why = cf.copy_wait_price(700, 1920, 50590, 16384, 64, line=(290.0, 0.15), conv_ms=1.40)
    assert ok, why
    assert "room RAM copy eta" in why and "copy-down seed" not in why
    monkeypatch.setattr(frc, "_RATE", {"ewma": None, "n": 0})  # nothing measured: the seeds (the old price) as before
    ok2, why2 = cf.copy_wait_price(700, 1920, 50590, 16384, 64, line=(290.0, 0.15), conv_ms=1.40)
    assert not ok2 and "seed" in why2  # both seeds: the smaller one, as before
    # a rest the narrow chunks finish anyway (remaining 2593 at 896 rows) stays narrow whatever the eta
    monkeypatch.setattr(frc, "_RATE", {"ewma": 165.58, "n": 289})
    assert not cf.copy_wait_price(446, 896, 2593, 2624, 64, line=(290.0, 0.15), conv_ms=1.40)[0]


# ---------------------------------------------------------------------------------------------------------------------------
# (3) FDEV TRANSIENT -- the format's counted peak, the rows -> arena cap
# ---------------------------------------------------------------------------------------------------------------------------
def _awq_payload():
    # Marlin arena of one AWQ int4 g32 expert: 0.5 B/weight + bf16 scale per 32 + int4 zero per 32
    return int(0.5 * 3 * H_NF * I_NF + 3 * H_NF * I_NF / 32 * 2 + 3 * H_NF * I_NF / 32 * 0.5)


def test_awq_counted_peaks_exceed_the_nvfp4_factors():
    p = _awq_payload()
    for n in (1, 8, 16):
        up = mgb.convert_peak_bytes(AWQ, "up", n, H_NF, I_NF, p)
        dn = mgb.convert_peak_bytes(AWQ, "down", n, H_NF, I_NF, p)
        assert up > ke.FILL_TRANSIENT_FACTOR * n * p, (n, up)
        assert dn > ke.AHEAD_TRANSIENT_FACTOR * n * p, (n, dn)
    # the down count is M2's: payload stack + per-chunk _PEAK_COPIES x H x 2I (+ the whole rows beyond one chunk)
    w13 = H_NF * 2 * I_NF
    per = max(1, mgb._chunk_bytes() // (mgb._PEAK_COPIES * w13))
    rows = mgb.rows_bytes_per_expert(AWQ, H_NF, I_NF)
    assert mgb.convert_peak_bytes(AWQ, "down", 8, H_NF, I_NF, p) == 8 * p + min(8, per) * mgb._PEAK_COPIES * w13 + (
        8 * rows if 8 > per else 0)
    with pytest.raises(ValueError):
        mgb.convert_peak_bytes(AWQ, "sideways", 1, H_NF, I_NF, p)


class _FakeFmt:
    def __init__(self, hook):
        self.ops = types.SimpleNamespace(device_convert_peak_bytes=hook) if hook else types.SimpleNamespace()


def test_mover_peak_bytes_only_for_a_format_device_mover(monkeypatch):
    from flliper.srt import formhp_expert_format as ef

    monkeypatch.setattr(ke, "_expert_layer_bytes", lambda: 1000)
    monkeypatch.setattr(ef, "current", lambda: _FakeFmt(lambda d, n, pl: 7 * n * pl))
    fdev = types.SimpleNamespace(mode="cpu", fdev="cuda:0")
    nvfp4 = types.SimpleNamespace(mode="gpu", fdev=None)
    host = types.SimpleNamespace(mode="cpu", fdev=None)
    assert ke.mover_peak_bytes(fdev, "down", 8) == 7 * 8 * 1000
    assert ke.mover_peak_bytes(nvfp4, "down", 8) is None and ke.mover_peak_bytes(host, "down", 8) is None
    assert ke.mover_peak_bytes(None, "up", 8) is None
    # the estimates: the larger of the old factor and the count with a format mover; NVFP4 byte-equal to before
    assert ke.fill_transient_estimate(4, fdev) == 7 * 4 * 1000
    assert ke.fill_transient_estimate(4, nvfp4) == ke.FILL_TRANSIENT_FACTOR * 4 * 1000 == ke.fill_transient_estimate(4)
    assert ke.ahead_transient_estimate(8, fdev) == 7 * 8 * 1000
    assert ke.ahead_transient_estimate(8, nvfp4) == ke.AHEAD_TRANSIENT_FACTOR * 8 * 1000 == ke.ahead_transient_estimate(8)
    monkeypatch.setattr(ef, "current", lambda: _FakeFmt(lambda d, n, pl: 1))  # a count below the factor: the factor
    assert ke.fill_transient_estimate(4, fdev) == ke.FILL_TRANSIENT_FACTOR * 4 * 1000
    monkeypatch.setattr(ef, "current", lambda: _FakeFmt(None))  # GGUF / int4: no hook
    assert ke.mover_peak_bytes(fdev, "up", 4) is None


def test_mover_peak_bytes_switch_off(monkeypatch):
    from flliper.srt import formhp_expert_format as ef

    monkeypatch.setattr(ke, "_expert_layer_bytes", lambda: 1000)
    monkeypatch.setattr(ef, "current", lambda: _FakeFmt(lambda d, n, pl: 7 * n * pl))
    monkeypatch.setattr(ke, "fmt_transient_on", lambda: False)
    assert ke.mover_peak_bytes(types.SimpleNamespace(mode="cpu", fdev="cuda:0"), "up", 4) is None


def test_grouped_hook_counts_at_the_boot_geometry(monkeypatch):
    from flliper.srt import formhp_model_geometry as fmg
    from flliper.srt.expfmt.formats import grouped as gr

    monkeypatch.setattr(gr, "_desc_of", lambda fmt=None: AWQ)
    monkeypatch.setattr(fmg, "boot_geometry", lambda: types.SimpleNamespace(hidden=H_NF, moe_intermediate=I_NF))
    p = _awq_payload()
    assert gr._GroupedOps.device_convert_peak_bytes("down", 8, p) == mgb.convert_peak_bytes(AWQ, "down", 8, H_NF, I_NF, p)
    monkeypatch.setenv("FLLIPER_FORMHP_GRPCONV_BATCH", "0")  # the per-expert reference path: the old factors hold
    assert gr._GroupedOps.device_convert_peak_bytes("down", 8, p) is None


def _grp_rows(d, n, h=512, i=256, seed=41):
    from flliper.srt.expfmt.kernel_impl import grouped_cpu as gc
    from flliper.srt.expfmt.loaders import grouped_common as gcm

    g = torch.Generator().manual_seed(seed)
    ex = [(gc.synthetic_record(d, i, h, g), gc.synthetic_record(d, i, h, g), gc.synthetic_record(d, h, i, g)) for _ in range(n)]
    if d.act_order:
        ex = [(a, gcm.make_projection(d, b.codes, b.scales, zeros=b.zeros, g_idx=a.g_idx), c) for a, b, c in ex]
    rows = [gc.cpu_rows(d, *e) for e in ex]
    return ex, torch.stack([r.gu for r in rows]), torch.stack([r.down for r in rows])


def _same(a, b):
    assert a.fields() == b.fields()
    for f in b.fields():
        x, y = getattr(a, f), getattr(b, f)
        assert x.dtype == y.dtype and tuple(x.shape) == tuple(y.shape), f
        assert torch.equal(x.contiguous().reshape(-1).view(torch.uint8), y.contiguous().reshape(-1).view(torch.uint8)), f


@pytest.mark.parametrize("d", [AWQ, FormatDescriptor("int-sym", 4, 32, "float16", "gptq", act_order=True),
                               FormatDescriptor("int-sym", 8, -1, "bfloat16", "ct-int-quantized")],
                         ids=lambda d: d.key)
def test_rows_to_marlin_capped_chunks_give_the_same_bytes(d, monkeypatch, caplog):
    from flliper.srt.expfmt.kernel_impl import marlin_grouped as mg

    ex, gu, dn = _grp_rows(d, 5)
    ref = mg.native_to_marlin(d, ex, torch.bfloat16)
    monkeypatch.setenv("FLLIPER_FORMHP_GRPCONV_UP_CAP", "0")
    whole = mgb.rows_to_marlin(d, gu, dn, torch.bfloat16, validate=True)
    monkeypatch.setenv("FLLIPER_FORMHP_GRPCONV_UP_CAP", "1")
    one = mgb.up_temp_bytes(d, 512, 256, True)
    monkeypatch.setenv("FLLIPER_FORMHP_GRPCONV_UP_CHUNK_MB", str(2.5 * one / MIB))  # 2 experts per chunk
    assert mgb.up_experts_per_chunk(d, 512, 256, None) == 2
    with caplog.at_level("INFO", logger=mgb.logger.name):
        capped = mgb.rows_to_marlin(d, gu, dn, torch.bfloat16, validate=True)
    assert any("GRPCONV-UP-CHUNK: 5 experts in chunks of 2" in r.getMessage() for r in caplog.records)
    _same(capped, whole)
    _same(capped, ref)


def test_rows_to_marlin_over_budget_falls_back_by_name(monkeypatch, caplog):
    from flliper.srt.expfmt.formats import grouped as gr
    from flliper.srt.expfmt.kernel_impl import marlin_grouped as mg

    with pytest.raises(mgb.BatchOverBudget):
        mgb.up_experts_per_chunk(AWQ, H_NF, I_NF, 1 * MIB)
    ex, gu, dn = _grp_rows(AWQ, 3)
    ref = mg.native_to_marlin(AWQ, ex, torch.bfloat16)
    monkeypatch.setattr(gr, "_desc_of", lambda fmt=None: AWQ)
    monkeypatch.setattr(mgb, "_avail_bytes", lambda dev: 64 * 1024)  # one expert does not fit: the per-expert reference
    with caplog.at_level("WARNING", logger=gr._log.name):
        got = gr._GroupedOps.device_rows_to_marlin(gu, dn, torch.bfloat16)
    assert any("GRPCONV-UP-OVER-BUDGET" in r.getMessage() for r in caplog.records)
    _same(got, ref)
