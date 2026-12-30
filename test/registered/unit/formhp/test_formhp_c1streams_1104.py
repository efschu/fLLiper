# SPDX-License-Identifier: Apache-2.0
"""formhp-c1streams-1104 (D1 lever C1): FORMHP-CHUNK-FIT STREAMS -- the general allocator cache per stream.

CHUNK-FIT counts ``general = cache - graph-private - kept_free`` as avail; the caching allocator hands a free block only to an allocation on the block's
own stream. 230bp (boot_..._520ef12b4d_1104_151939.D.log TP0): "rows=448 need=1015 avail=2042 (free 887 + cache 4411 - graph-private 2365)",
then NEAR-OOM free 327 with cache 4970 -- the pass took 560 MiB from the driver, the cache grew by 559. Pinned (CPU, fakes):
  * the census splits the default pool's free bytes per stream (own pass stream / others, whole / split), leaves private pools and other devices out;
  * the line names own / other / top streams / the streams that grew / the general the fit counted and its other-stream whole part / private live vs record;
  * sampling: one census per period, a forced one at most once a second, off by switch or period <= 0, an unreadable snapshot costs nothing;
  * decide() runs the sampled census exactly once per decision, after ``general`` is known, and the CHUNK-FIT line itself is unchanged.
"""

from __future__ import annotations

import logging
import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

MIB = 1 << 20
OWN, LANE, STAGE = 0x6F00, 0x7A00, 0x7B00


def _seg(stream, total, active, pool=(0, 0), device=0):
    return {"device": device, "stream": stream, "total_size": total * MIB, "active_size": active * MIB, "segment_pool_id": pool}


#: the 230bp shape: the pass's own stream holds little free, two side streams hold the whole-free cache, the tag pool holds the embed hole
SEGS_1548 = [
    _seg(OWN, 2000, 1960), _seg(OWN, 20, 0),                    # own: split 40, whole 20
    _seg(LANE, 1100, 0), _seg(LANE, 400, 380),                  # lane: whole 1100, split 20
    _seg(STAGE, 401, 0), _seg(STAGE, 600, 135),                 # stage: whole 401, split 465
    _seg(0, 22, 8),                                             # default stream: split 14
    _seg(OWN, 1214, 12, pool=(0, 2)),                           # tag pool 'weights': the embed hole (private)
    _seg(LANE, 999, 0, device=1),                               # another device: never counted
]


@pytest.fixture(autouse=True)
def _state(monkeypatch):
    for k in ("FLLIPER_FORMHP_CHUNK_STREAMS", "FLLIPER_FORMHP_CHUNK_STREAMS_PERIOD_S"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(cf, "STREAMS", dict(t=-1e18, n=0, us_sum=0.0, us_last=0.0, last=None, prev={}))  # v2 F3: swapped per test, restored after
    yield


def _torch(own=OWN, dev=0):
    return types.SimpleNamespace(cuda=types.SimpleNamespace(current_device=lambda: dev,
                                                            current_stream=lambda: types.SimpleNamespace(cuda_stream=own)))


def test_the_census_splits_the_default_pool_per_stream():
    c = cf.stream_census(SEGS_1548, 0, OWN)
    assert (c["own_whole"], c["own_split"]) == (20 * MIB, 40 * MIB)
    assert c["other_whole"] == (1100 + 401) * MIB and c["other_split"] == (20 + 465 + 14) * MIB
    assert c["other_streams"] == 3 and c["private_free"] == 1202 * MIB
    assert [t[0] for t in c["top"]] == [LANE, STAGE, 0]            # largest free first
    assert c["reserved"][LANE] == 1500 * MIB and 1 not in [s for s in c["reserved"] if s == 999]


def test_the_line_names_the_parts_the_fit_counted():
    c = cf.stream_census(SEGS_1548, 0, OWN)
    txt = cf.streams_text(c, {LANE: 400 * MIB}, general=2046 * MIB, priv_record=2365 * MIB)
    assert f"own={hex(OWN)} own_free 60 MiB (whole 20 split 40)" in txt
    assert "other_free 2000 MiB (whole 1501 split 499) in 3 stream(s)" in txt
    assert f"top[free/whole] {hex(LANE)}:1120/1100 {hex(STAGE)}:866/401 default:14/0" in txt
    # the reserve that grew since the last census, largest first: OWN new (+2020), LANE 400 -> 1500, STAGE new (+1001)
    assert f"grew {hex(OWN)}:+2020 {hex(LANE)}:+1100 {hex(STAGE)}:+1001 |" in txt
    assert "general counted 2046 MiB, of it on other streams whole 1501" in txt
    assert "private pools free live 1202 MiB vs record 2365" in txt


def test_sampling_period_force_and_switches(monkeypatch, caplog):
    monkeypatch.setattr(cf, "_segments_snapshot", lambda: (SEGS_1548, "fast"))
    with caplog.at_level(logging.INFO, logger=cf.logger.name):
        c = cf.streams_sample(_torch(), 2046 * MIB, 2365 * MIB, now=100.0)
    assert c is not None and cf.STREAMS["n"] == 1
    line = [r.getMessage() for r in caplog.records if "FORMHP-CHUNK-FIT STREAMS" in r.getMessage()]
    assert line and "stats_us=" in line[0] and "every 5.0 s" in line[0] and "formhp-c1streams-1104" in line[0]
    assert cf.streams_sample(_torch(), 0, 0, now=103.0) is None                 # inside the period
    assert cf.streams_sample(_torch(), 0, 0, now=100.5, force=True) is None     # a forced one: at most once a second
    assert cf.streams_sample(_torch(), 0, 0, now=101.2, force=True) is not None
    assert cf.streams_sample(_torch(), 0, 0, now=106.3) is not None and cf.STREAMS["n"] == 3
    monkeypatch.setenv("FLLIPER_FORMHP_CHUNK_STREAMS_PERIOD_S", "0")
    assert cf.streams_sample(_torch(), 0, 0, now=500.0) is None
    monkeypatch.setenv("FLLIPER_FORMHP_CHUNK_STREAMS_PERIOD_S", "5")
    monkeypatch.setenv("FLLIPER_FORMHP_CHUNK_STREAMS", "0")
    assert cf.streams_sample(_torch(), 0, 0, now=600.0) is None


def test_an_unreadable_snapshot_costs_nothing(monkeypatch):
    def boom():
        raise RuntimeError("no snapshot")

    monkeypatch.setattr(cf, "_segments_snapshot", boom)
    assert cf.streams_sample(_torch(), 0, 0, now=10.0) is None and cf.STREAMS["n"] == 0


def test_decide_runs_the_census_once_after_general_and_keeps_its_line(monkeypatch, caplog, tmp_path):
    import test_formhp_k4_overbook_1102 as K
    from flliper.srt import formhp_vram_ledger as vl
    from flliper.srt.planner import graph_pool_ledger as gpl

    monkeypatch.setenv("FLLIPER_FORMHP_VRAMLEDGER_FILE", str(tmp_path / "ledger.json"))
    for k in ("FLLIPER_FORMHP_CHUNK_FIT_LEDGER_CEILING", "FLLIPER_FORMHP_CHUNK_FIT_UNMEASURED_ANCHOR", "FLLIPER_FORMHP_CHUNK_FIT_LIVE_GRAPH_PRIVATE"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(vl, "_CARD", dict(vl._CARD, ledger=None))
    monkeypatch.setattr(gpl, "_LAST_PRIVATE_FREE", dict(bytes=None, excluded=0))
    K._ledger()
    K._card(monkeypatch, free=887, cache=4411)
    monkeypatch.setenv("FLLIPER_FORMHP_CHUNK_STREAMS_FIX", "0")  # the instrument alone (the fix forces one more census for a relying pass)
    seen = []
    monkeypatch.setattr(cf, "streams_sample", lambda torch_mod, general, priv, **k: seen.append((general, priv)))
    f = cf.ChunkFit(16384, 64)
    with caplog.at_level(logging.INFO, logger=cf.logger.name):
        f.decide(1, first_rem=448)
    assert len(seen) == 1 and seen[0][0] == 4411 * MIB  # graph-private 0 and no kept pool in the stand-in: general = cache
    fit = [r.getMessage() for r in caplog.records if r.getMessage().startswith("FORMHP-CHUNK-FIT rows=")]
    assert fit and "STREAMS" not in fit[-1]


# ---------------------------------------------------------------------------------------------------------------------------------------------
# formhp-c1fix-1104: the fix -- a general-pool pass counts only the cache its stream can take (trim first: width kept; else avail - unreachable)
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_the_unreachable_part_is_the_other_streams_whole_free_cache_and_what_of_their_split_nobody_booked():
    """ds41-1227: it said "and nothing else", because ``pool_book`` holds the split-free bytes. Where it does not -- start 44, 27.12.: it was 0 --, a block beside live ones on another stream is as far away as a free segment."""
    c = cf.stream_census(SEGS_1548, 0, OWN)
    assert cf.c1_unreachable_bytes(2046 * MIB, 525 * MIB, None) == 0                     # no census: nothing taken
    assert cf.c1_unreachable_bytes(2046 * MIB, 525 * MIB, c) == 1501 * MIB               # other streams' whole-free (split is in pool_book)
    assert cf.c1_unreachable_bytes(1600 * MIB, 525 * MIB, c) == (1600 - 525) * MIB       # never more than the whole-free the fit counted
    assert cf.c1_unreachable_bytes(400 * MIB, 525 * MIB, c) == 0
    assert cf.c1_unreachable_bytes(2060 * MIB, 0, c) == (1501 + 499) * MIB               # nothing booked: all that lies on other streams; the own stream's 60 stay
    assert cf.c1_unreachable_bytes(2060 * MIB, 300 * MIB, c) == (1501 + 199) * MIB       # a part booked: only the rest, whichever bytes the booked part is
    assert cf.c1_unreachable_bytes(2060 * MIB, 499 * MIB, c) == cf.c1_unreachable_bytes(2060 * MIB, 540 * MIB, c) == 1501 * MIB


#: start 44 of the DeepSeek-V4.1, 27.12., in front of the pass that ended the server (MiB): the driver's free bytes, the allocator's cache, of it free inside the kept pass pool and in the graphs' pools, and
#: what lies beside live blocks on this pass's stream and on six others
FREE_1701, CACHE_1701, KEPT_1701, GRAPH_1701, SPLIT_1701, SPLIT_OWN_1701, WIDE_1701 = 560, 5024, 4333, 271, 448, 5, 7767


def _fit_1701(monkeypatch, tmp_path):
    """The decision of that moment: the pass pool is one growing segment with 889 MiB live in it, torch's own figure of the bytes beside live blocks holds none of it."""
    from flliper.srt import formhp_pfpool as pp
    from flliper.srt import formhp_plan as plan

    monkeypatch.setenv("FLLIPER_FORMHP_VRAMLEDGER_FILE", str(tmp_path / "ledger.json"))
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMLEDGER", "0")
    monkeypatch.setenv("FLLIPER_FORMHP_CHUNK_FIT_LEDGER_CEILING", "0")
    card = _Card(FREE_1701, CACHE_1701, allocated=14152, returnable=0)
    card.cuda.memory_stats = lambda *a, **k: {"inactive_split_bytes.all.current": (SPLIT_1701 + SPLIT_OWN_1701) * MIB}
    monkeypatch.setitem(sys.modules, "torch", card)
    pool = types.SimpleNamespace(id=(0, 7), snapshot=lambda: [{"total_size": (KEPT_1701 + 889) * MIB, "is_expandable": True, "is_large": True, "blocks": [
        {"state": "active_allocated", "size": 889 * MIB}, {"state": "inactive", "size": KEPT_1701 * MIB}]}])
    for name, val in dict(_KEPT={"pass": pool}, _LEND=dict(pp._LEND, rows_max=WIDE_1701), _CREDIT_CACHE=dict(pp._CREDIT_CACHE, key=None)).items():
        monkeypatch.setattr(pp, name, val)
    for name, fn in dict(on=lambda: True, pool_pass_rows=lambda rows: int(rows) >= 1024, min_rows=lambda: 1024, _expandable_usable=lambda: True).items():
        monkeypatch.setattr(pp, name, fn)
    monkeypatch.setattr(plan, "model_profile", lambda: {"pass_saturates": True})
    for name, fn in dict(graph_private_free_bytes=lambda: GRAPH_1701 * MIB, fill_transient_bytes=lambda: 0, side_transient_bytes=lambda: (0, 0), user_reserve_bytes=lambda: 0, _kv_staging=lambda rows: 0,
                         cache_trim_line_bytes=lambda: 0, _segments_snapshot=lambda: ([_seg(OWN, 14152, 14152 - SPLIT_OWN_1701), _seg(0, 600, 192), _seg(LANE, 40, 20), _seg(STAGE, 40, 20)], "fast"),
                         _effective_raw=lambda rows, *a, **k: int((1978 + 0.3226 * rows) * MIB) if rows >= 1024 else 885 * MIB).items():      # 4 484 MiB at 7 767 rows
        monkeypatch.setattr(cf, name, fn)
    monkeypatch.setattr(cf, "C1", dict(relied=0, trimmed=0, cut=0, cut_mib=0, no_census=0))
    return cf.ChunkFit(WIDE_1701, 1), card


@pytest.mark.parametrize("ran_before", [False, True])
def test_what_lies_beside_live_blocks_on_other_streams_is_no_room_for_a_pass_in_its_own_pool(monkeypatch, caplog, tmp_path, ran_before):
    """ds41-1227: "need=770 MiB avail=981 MiB (free 560 + cache 5024 - graph-private 271)" -- 420 of the 981 lay beside live blocks of the general pool, 448 of them on other streams. The pass took 526 MiB beside its
    pool and met the OOM. No more than the card has free may stand there, and the width follows from it, also when it ran before."""
    f, _card = _fit_1701(monkeypatch, tmp_path)
    if ran_before:
        f._good, f._good_credit = (WIDE_1701, 5315 * MIB), 2826 * MIB
    with caplog.at_level(logging.INFO, logger=cf.logger.name):
        rows = f.decide(1, first_rem=20000)
    line = [r.getMessage() for r in caplog.records if r.getMessage().startswith("FORMHP-CHUNK-FIT rows=")][-1]
    avail = int(line.split("avail=")[1].split(" ")[0])
    from flliper.srt import formhp_pfpool as pp

    if pp._DROP["want"]:                                                                 # the pool goes back in front of the pass: then its bytes are the driver's
        assert avail <= FREE_1701 + KEPT_1701 + 889 and int(1978 + 0.3226 * rows) <= avail - 400
    else:
        assert avail <= FREE_1701 and max(0, int(1978 + 0.3226 * rows) - KEPT_1701) <= avail - 400
    assert "avail=981" not in line and pp.pinned_general_bytes(sys.modules["torch"]) == (SPLIT_1701 + SPLIT_OWN_1701) * MIB


class _Card:
    """A host card whose empty_cache hands the whole-free general cache back (driver free up, cache down by the same bytes)."""

    def __init__(self, free, cache, allocated=28687, returnable=1521):
        self.st = {"free": free, "cache": cache, "alloc": allocated, "ret": returnable, "empties": 0}
        st = self.st

        def empty():
            st["free"] += st["ret"]
            st["cache"] -= st["ret"]
            st["ret"] = 0
            st["empties"] += 1

        self.cuda = types.SimpleNamespace(
            mem_get_info=lambda *a, **k: (int(st["free"] * MIB), 32607 * MIB),
            memory_reserved=lambda *a, **k: int((st["alloc"] + st["cache"]) * MIB),
            memory_allocated=lambda *a, **k: int(st["alloc"] * MIB),
            max_memory_allocated=lambda *a, **k: int(st["alloc"] * MIB), max_memory_reserved=lambda *a, **k: 0,
            reset_peak_memory_stats=lambda *a, **k: None, memory_stats=lambda: {}, empty_cache=empty,
            memory_snapshot=lambda *a, **k: [], current_device=lambda: 0,
            current_stream=lambda: types.SimpleNamespace(cuda_stream=OWN))


def _fit_1548(monkeypatch, tmp_path, *, fix=True, side_read=False, recent_trim=False, free=887, pool=False):
    """230bp: free 887 + cache 4411 - graph-private 2365, pool-booked 525, a 448-row-class general-pool pass."""
    import test_formhp_k4_overbook_1102 as K
    from flliper.srt import formhp_pdconc as pdc
    from flliper.srt import formhp_pfpool as pp
    from flliper.srt import formhp_vram_ledger as vl
    from flliper.srt.planner import graph_pool_ledger as gpl

    monkeypatch.setenv("FLLIPER_FORMHP_VRAMLEDGER_FILE", str(tmp_path / "ledger.json"))
    for k in ("FLLIPER_FORMHP_CHUNK_FIT_LEDGER_CEILING", "FLLIPER_FORMHP_CHUNK_FIT_UNMEASURED_ANCHOR", "FLLIPER_FORMHP_CHUNK_FIT_LIVE_GRAPH_PRIVATE"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("FLLIPER_FORMHP_CHUNK_STREAMS_FIX", "1" if fix else "0")
    monkeypatch.setattr(vl, "_CARD", dict(vl._CARD, ledger=None))
    monkeypatch.setattr(gpl, "_LAST_PRIVATE_FREE", dict(bytes=None, excluded=0))
    monkeypatch.setenv("FLLIPER_FORMHP_CHUNK_FIT_LEDGER_CEILING", "0")  # the allocator's figures alone (the ledger ceiling is another lever)
    K._card(monkeypatch, free=free, cache=4411)  # the shared stand-ins (fill 84, swap staging 256, plan price, no kv staging)
    card = _Card(free, 4411)
    monkeypatch.setitem(sys.modules, "torch", card)
    monkeypatch.setattr(cf, "graph_private_free_bytes", lambda: 2365 * MIB)
    monkeypatch.setattr(pp, "pinned_general_bytes", lambda *a, **k: 525 * MIB)
    monkeypatch.setattr(pp, "on", lambda: bool(pool))
    if pool:
        monkeypatch.setattr(pp, "pool_pass_rows", lambda rows: True)
        monkeypatch.setattr(pp, "kept_free_bytes", lambda: 0)
    monkeypatch.setattr(cf, "_segments_snapshot", lambda: (SEGS_1548, "fast"))
    monkeypatch.setattr(cf, "cache_trim_line_bytes", lambda: 0)  # the old trim never fires here (as in the boot: no trim in the 5-s period)
    monkeypatch.setattr(pdc, "side_read_active", lambda: bool(side_read))
    # v2 F3 (review c1-d2b1-review-1104): the module counters are swapped per test (monkeypatch restores them) -- set globally they turned
    # test_formhp_nearoom_1102::test_no_trim_while_a_side_read_runs red in any session that ran this file first
    monkeypatch.setattr(cf, "CACHE_TRIM", dict(cf.CACHE_TRIM, n=0, mib=0, skipped_side=0, forced=0,
                                               t=(__import__("time").monotonic() + 3600.0 if recent_trim else -1e9)))       # (recent however long the test itself takes: the limit is a second)
    monkeypatch.setattr(cf, "C1", dict(relied=0, trimmed=0, cut=0, cut_mib=0, no_census=0))
    f = cf.ChunkFit(16384, 64)
    return f, card


def _decide(f, caplog):
    with caplog.at_level(logging.INFO, logger=cf.logger.name):
        rows = f.decide(1, first_rem=20000)
    line = [r.getMessage() for r in caplog.records if r.getMessage().startswith("FORMHP-CHUNK-FIT rows=")][-1]
    return rows, line


def test_the_fix_hands_the_other_streams_cache_to_the_driver_and_keeps_the_width(monkeypatch, caplog, tmp_path):
    f0, _ = _fit_1548(monkeypatch, tmp_path, fix=False)
    rows_off, line_off = _decide(f0, caplog)
    caplog.clear()
    f1, card = _fit_1548(monkeypatch, tmp_path, fix=True)
    rows_on, line_on = _decide(f1, caplog)
    assert rows_on == rows_off and " c1:" not in line_off                              # prefill first: the width is the same
    assert "c1: forced trim returned 1521 of 1501 MiB other-stream whole-free (driver free 887 -> 2408 MiB); width kept" in line_on
    assert card.st["empties"] == 1 and cf.CACHE_TRIM["forced"] == 1 and cf.C1["trimmed"] == 1 and cf.C1["relied"] == 1
    assert any("FORCED by CHUNK-FIT C1" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize("why", ["side_read", "recent_trim"])
def test_without_a_trim_the_unreachable_bytes_leave_avail_and_nothing_more(monkeypatch, caplog, tmp_path, why):
    monkeypatch.setenv("FLLIPER_FORMHP_CHUNK_SPLIT_CREDIT", "0")  # formhp-smallgraph-1108: the own-stream split credit (own test) would move rows
    f0, _ = _fit_1548(monkeypatch, tmp_path, fix=False)
    rows_off, line_off = _decide(f0, caplog)
    caplog.clear()
    f1, card = _fit_1548(monkeypatch, tmp_path, fix=True, **{why: True})
    rows_on, line_on = _decide(f1, caplog)
    avail_off = int(line_off.split("avail=")[1].split(" ")[0])
    avail_on = int(line_on.split("avail=")[1].split(" ")[0])
    assert card.st["empties"] == 0 and cf.C1["cut"] == 1 and cf.C1["cut_mib"] == 1501
    assert avail_off - avail_on == 1501                                                  # exactly the unreachable cache, no flat margin
    assert (f"c1: avail {avail_off} -> {avail_on} MiB (other-stream whole-free cache 1501 MiB unreachable, no trim now; from the allocator sum "
            f"{avail_off} MiB, ceiling kept) -> rows {rows_off} -> {rows_on}") in line_on
    assert rows_on < rows_off


def test_a_pass_inside_the_driver_free_bytes_and_a_pool_pass_are_untouched(monkeypatch, caplog, tmp_path):
    f, card = _fit_1548(monkeypatch, tmp_path, fix=True, free=12000)                     # the price fits the driver-free bytes: no reliance
    _rows, line = _decide(f, caplog)
    assert " c1:" not in line and cf.C1["relied"] == 0 and card.st["empties"] == 0
    caplog.clear()
    f, card = _fit_1548(monkeypatch, tmp_path, fix=True, pool=True)                      # a pool pass: request_empty's path, not C1's
    _rows, line = _decide(f, caplog)
    assert " c1:" not in line and cf.C1["relied"] == 0


def test_the_counters_are_isolated_per_test(monkeypatch, caplog, tmp_path):
    """v2 F3: a test of this file leaves CACHE_TRIM / C1 as it found them (the nearoom side-read count stays the caller's)."""
    before = (dict(cf.CACHE_TRIM), dict(cf.C1))
    with pytest.MonkeyPatch.context() as mp:
        f, _card = _fit_1548(mp, tmp_path, fix=True, side_read=True)
        _decide(f, caplog)
        assert cf.CACHE_TRIM["skipped_side"] >= 1 and cf.C1["cut"] == 1
    assert (dict(cf.CACHE_TRIM), dict(cf.C1)) == before


def test_a_partial_trim_takes_exactly_the_rest_off_avail(monkeypatch, caplog, tmp_path):
    """v2 F1: the trim gives back 200 MiB, of it at most the own stream's 20 whole-free MiB could be the own stream's -> 1501 - (200 - 20) = 1321 MiB
    leave avail, the width is refit; the kept census carries the rest (F5)."""
    f0, _ = _fit_1548(monkeypatch, tmp_path, fix=False)
    rows_off, line_off = _decide(f0, caplog)
    caplog.clear()
    f1, card = _fit_1548(monkeypatch, tmp_path, fix=True)
    card.st["ret"] = 200
    rows_on, line_on = _decide(f1, caplog)
    a_off = int(line_off.split("avail=")[1].split(" ")[0])
    a_on = int(line_on.split("avail=")[1].split(" ")[0])
    assert card.st["empties"] == 1 and cf.C1["trimmed"] == 1 and cf.C1["cut"] == 1 and cf.C1["cut_mib"] == 1321
    assert a_off - a_on == 1321 and rows_on <= rows_off
    assert "c1: forced trim returned 200 of 1501 MiB" in line_on and "cache 1321 MiB unreachable;" in line_on
    assert cf.STREAMS["last"]["other_whole"] == 1321 * MIB


def test_the_cut_never_takes_the_cache_off_a_binding_ledger_ceiling(monkeypatch, caplog, tmp_path):
    """v2 F2: the ceiling (NVML total - booked posts) never held the other streams' cache -- the rest comes off the ALLOCATOR sum and the result is
    min(allocator sum - rest, ceiling). v1 took it off the ceiling again: avail 700 -> 0, rows 704 -> 64 (review probe P2). Here: the allocator sum
    2068 MiB - 1501 = 567 MiB, the ceiling 700 MiB -> avail 567 (the physically reachable bound; 700 would leave 133 MiB to a failed cudaMalloc)."""
    from flliper.srt import formhp_vram_ledger as vl

    f, _card = _fit_1548(monkeypatch, tmp_path, fix=False, side_read=True)
    caplog.clear()
    _r, l_alloc = _decide(f, caplog)                      # no ceiling: the allocator sum
    a_alloc = int(l_alloc.split("avail=")[1].split(" ")[0])
    res = []
    for fix in (False, True):
        f, _card = _fit_1548(monkeypatch, tmp_path, fix=fix, side_read=True)
        monkeypatch.setenv("FLLIPER_FORMHP_CHUNK_FIT_LEDGER_CEILING", "1")
        monkeypatch.setattr(vl, "hard_room_mib", lambda *a, **k: 300.0)
        caplog.clear()
        res.append(_decide(f, caplog))
    (r0, l0), (r1, l1) = res
    a0, a1 = (int(x.split("avail=")[1].split(" ")[0]) for x in (l0, l1))
    assert "ledger-ceiling" in l0
    assert a1 == min(a0, a_alloc - 1501) and a1 > 0 and r1 > 64, (a_alloc, l0, l1)
    assert f"from the allocator sum {a_alloc} MiB, ceiling kept" in l1


def test_the_fill_lanes_booked_cache_is_not_taken_twice(monkeypatch):
    """v2 F4: whole-free cache on the fill lane's stream that books already holds (fill_pool_bytes) leaves unreach."""
    from flliper.srt import formhp_kv_elastic as KE

    c = cf.stream_census(SEGS_1548, 0, OWN)
    ex = types.SimpleNamespace(fill_pool_bytes=300 * MIB, _fill_lane=types.SimpleNamespace(stream=types.SimpleNamespace(cuda_stream=STAGE)))
    monkeypatch.setattr(KE, "installed", lambda: ex)
    assert cf.c1_booked_stream_whole(c, OWN) == 300 * MIB            # min(STAGE whole 401, held 300)
    ex.fill_pool_bytes = 0
    assert cf.c1_booked_stream_whole(c, OWN) == 0                    # nothing held: nothing booked
    ex.fill_pool_bytes, ex._fill_lane.stream.cuda_stream = 300 * MIB, OWN
    assert cf.c1_booked_stream_whole(c, OWN) == 0                    # the own stream's cache is reachable anyway
