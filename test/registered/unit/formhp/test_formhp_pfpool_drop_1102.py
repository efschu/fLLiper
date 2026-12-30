# SPDX-License-Identifier: Apache-2.0
"""formhp-pfpool-drop-1102: a pass narrower than the kept pass pool's widest may run with the pool DROPPED (SHRINK-DROP).

230ad (boot_weg2_dkrnfnvfp4bbar1sw311021444_26a8d41081_1102_144442.D.log, TP0): every decision "rows=64 need=592 MiB
avail=500 MiB (free 385 + cache 13647 - graph-private 2052) ... pool-booked 412 MiB ... pool-kept-free 10782 MiB", no decoding seat,
7 waiting, prefill 2130 -> 51 tok/s. The kept shared pool (sized by 15040-row passes, PFPOOL PASS id=12..14) pays only a pass's pool
allocations (kept_credit cap = pool price, 0.7035 MiB/row); the pass's general part (8512-row pass id=17: booked 403, used +1541,
NEAR-OOM 197 MiB free) must come from avail, and avail - the 1024-MiB plan line was below zero. PF_POOL=0 in the same card state:
avail = 385 + 13647 - 2052 - 282 = 11698 MiB.

CPU only, plain pytest, never -n.
"""

from __future__ import annotations

import contextlib
import os
import sys
import threading
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
from flliper.srt import formhp_pdconc as pdc  # noqa: E402
from flliper.srt import formhp_pfpool as pp  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

MIB = 1 << 20
SAMPLE = (15040, 13841 * MIB)  # "source=measured 13841 MiB at 15040 rows"


class _Pool:
    n = 0

    def __init__(self, segments=None):
        _Pool.n += 1
        self.id = (0, 2000 + _Pool.n)
        self.segments = list(segments or [])

    def snapshot(self):
        return list(self.segments)


def _seg_free(mib):
    return {"total_size": int(mib * MIB), "blocks": [{"state": "inactive", "size": int(mib * MIB)}]}


def _seg_live(total_mib, free_mib):
    return {"total_size": int(total_mib * MIB), "blocks": [{"state": "inactive", "size": int(free_mib * MIB)},
                                                          {"state": "active_allocated", "size": int((total_mib - free_mib) * MIB)}]}


@pytest.fixture(autouse=True)
def _state(monkeypatch):
    for k in list(pp.STATS):
        pp.STATS[k] = 0 if not isinstance(pp.STATS[k], float) else 0.0
    pp._PASS.update(active=False, pools=[], rows=0, stream=0)
    pp._KEPT.clear()
    pp._RATIO.clear()
    pp._PTS.clear()
    pp._LEND["rows_max"] = 0
    pp._EMPTY["want"] = False
    if hasattr(pp, "_DROP"):
        pp._DROP.update(want=False, assume=False)
    pp._CREDIT_CACHE.update(key=None, free=0, whole=0)
    pp._OUTSIDE.clear()
    pp._FRESH.clear()
    pp._FRESH_ROWS.clear()
    pp._WIDEN.clear()
    pp._WIDEN_RET.clear()
    pp._CTX["prefix"] = 0
    pp._OUT_FORM.clear()
    pp._OUT_FORM_CLEAN.clear()
    if hasattr(pp, "_PASS_MS"):
        pp._PASS_MS.clear()
    pdc.reset_serial_rounds_for_tests()
    cf.PREFILL_ROUNDS.clear()
    monkeypatch.setattr(pp, "_env_on", lambda name, default=True: os.environ.get(name, "1") not in ("0", "false", "off"))
    monkeypatch.setattr(pp, "min_rows", lambda: 1024)
    monkeypatch.setattr(pp, "planned_form", lambda rows: (1, int(rows)))
    yield
    pp._KEPT.clear()
    if hasattr(pp, "_DROP"):
        pp._DROP.update(want=False, assume=False)


def _card(monkeypatch, pool_on=True, free=385, cache=13647, priv=2052, pinned=412):
    allocated = 28687
    card = types.SimpleNamespace(
        cuda=types.SimpleNamespace(mem_get_info=lambda *a, **k: (int(free * MIB), 32607 * MIB),
                                   memory_reserved=lambda *a, **k: int((allocated + cache) * MIB),
                                   memory_allocated=lambda *a, **k: int(allocated * MIB),
                                   max_memory_allocated=lambda *a, **k: 0, max_memory_reserved=lambda *a, **k: 0,
                                   reset_peak_memory_stats=lambda *a, **k: None, memory_stats=lambda: {},
                                   empty_cache=lambda: None))
    monkeypatch.setitem(sys.modules, "torch", card)
    monkeypatch.setattr(cf.PW, "open_watch", lambda *a, **k: None, raising=False)
    monkeypatch.setattr(cf, "fill_transient_bytes", lambda: 26 * MIB)
    monkeypatch.setattr(cf, "side_transient_bytes", lambda: (0, 256 * MIB))
    monkeypatch.setattr(cf, "user_reserve_bytes", lambda: 0, raising=False)
    monkeypatch.setattr(cf, "graph_private_free_bytes", lambda: priv * MIB)
    monkeypatch.setattr(cf, "_PLAN_DEFAULT", lambda rows: 0)  # the measured sample decides (linear: 0.9203 MiB/row)
    monkeypatch.setattr(cf, "_kv_staging", lambda rows: 180 * MIB)  # "+ kv staging 180 MiB"
    monkeypatch.setattr(cf, "cache_trim_line_bytes", lambda: 0)
    monkeypatch.setattr(pp, "on", lambda: bool(pool_on))
    monkeypatch.setattr(pp, "pinned_general_bytes", lambda *a, **k: (pinned * MIB) if pool_on else 0)


def _lend_230ad(whole_ret=1.0):
    """The kept shared pool after PFPOOL PASS id=17: 10784 MiB reserved, 10782 free (one wholly free segment + one with a live block);
    the lend's widest pass 15040 rows; measured fresh passes 11797 / 15040 rows (0.603 / 0.7116 MiB/row), WIDEN return 1.000."""
    pp._KEPT["pass"] = _Pool([_seg_free(10780), _seg_live(4, 2)])
    pp._LEND["rows_max"] = 15040
    pp._RATIO[:] = [0.5877, 0.7035]
    pp._OUTSIDE[:] = [625 * MIB]
    pp._FRESH_ROWS[:] = [11797, 15040]
    pp._FRESH[:] = [(11797, 196117, 7739.0), (15040, 154944, 10703.0)]
    pp._WIDEN[:] = [0.656, 0.7116]
    pp._WIDEN_RET[:] = [whole_ret]
    pp.STATS["passes"] = 17


def _decide(monkeypatch, pool_on=True, first_rem=None, **kw):
    _card(monkeypatch, pool_on=pool_on, **kw)
    f = cf.ChunkFit(16384, 64)
    f.sample = SAMPLE
    rows = f.decide(1, first_rem=first_rem)
    return f, rows


def _measure_break_even():
    """Measured on the boot: the robust serial prefill line (a = 1200 ms, b = 0.19 ms/row -- FORMHP-PDCONC-DEADLINE measured a ~1-1.5 s on the
    1102 boots), one empty_cache 150 ms, a fresh pool cut costing 2000 ms over the in-pool passes of its width -> drop cost 2150 ms."""
    for rows in (64, 64, 2048, 4096, 9024, 9024, 6592, 64, 4096):
        pdc.note_prefill_round(rows, 1200.0 + 0.19 * rows)
    pp._PASS_MS[:] = [(11000, 5000.0, True), (11000, 3000.0, False), (10500, 2800.0, False)]
    pp.STATS["emptied"], pp.STATS["empty_ms"] = 2, 300.0


def test_repro_230ad_the_kept_pool_no_longer_starves_the_chunk(monkeypatch):
    _lend_230ad()
    f_on, rows_on = _decide(monkeypatch, pool_on=True)
    assert f_on._avail // MIB in range(500, 510)  # "avail=500 MiB (free 385 + cache 13647 - graph-private 2052)"
    assert pp._DROP["want"] is True  # the pass drops the kept pool before it
    pp._KEPT.clear()
    pp._LEND["rows_max"] = 0
    f_off, rows_off = _decide(monkeypatch, pool_on=False)
    assert f_off._avail // MIB == 385 + 13647 - 2052 - 26 - 256  # 11698 MiB: PF_POOL=0 in the same card state
    assert rows_off >= 8192
    # Review 47: the drop budget leaves out the general pool's split-free fragments (pool-booked 412 MiB, 0.9203 MiB/row -> 448 rows);
    # PF_POOL=0 counts them. Every other byte is the same: the width differs by exactly those fragments, rounded to pages.
    assert rows_off - 512 <= rows_on <= rows_off, (rows_on, rows_off)
    assert rows_on >= 10816


def test_the_drop_room_is_measured_whole_free_times_the_return_share(monkeypatch):
    """Only the WHOLLY free segments come back (a segment with a live block stays), times the share a WIDEN measurably returned."""
    _lend_230ad(whole_ret=1.0)
    _card(monkeypatch)
    assert pp.drop_credit_bytes() == 10780 * MIB
    _f1, rows_full = _decide(monkeypatch)
    _lend_230ad(whole_ret=0.5)
    assert pp.drop_credit_bytes() == 5390 * MIB
    _f2, rows_half = _decide(monkeypatch)
    assert rows_half < rows_full


def test_no_drop_when_the_pool_holds_no_wholly_free_segment(monkeypatch):
    _lend_230ad()
    pp._KEPT["pass"] = _Pool([_seg_live(10784, 10782)])  # every free byte sits beside a live block: nothing returns at the empty
    _card(monkeypatch)
    assert pp.drop_credit_bytes() == 0
    _f, rows = _decide(monkeypatch)
    assert pp._DROP["want"] is False and rows <= 1024


def test_unmeasured_break_even_keeps_a_kept_pool_width_that_fits(monkeypatch):
    """Before the break-even is measured a drop is taken only when the kept pool leaves no width that fits (no gain factor assumed): with room
    beside the kept pool the pass stays inside it."""
    _lend_230ad()
    _f, rows = _decide(monkeypatch, cache=13647 + 6000, free=385)  # 6 GiB general cache beside the kept pool
    assert pp._DROP["want"] is False and rows >= 4096


def test_the_drop_is_priced_as_a_fresh_pool(monkeypatch):
    """No new OOM direction: under the drop the pass pays the fresh-pass rules (fresh-pool peak per row, the all-pass outside incl. the
    emptied first pass's 625 MiB) and no kept-pool credit; the general part is priced against the budget without the split-free bytes'
    help for the pool part."""
    _lend_230ad()
    _card(monkeypatch)
    with pp.assume_drop():
        p = pp.price_parts(12000)
        assert p["fresh"] == 1 and p["widen"] == int(0.7116 * 12000 * MIB) and p["outside"] == 625 * MIB
        assert pp.kept_credit(12000) == 0
    assert pp.kept_credit(12000) > 0 and pp.price_parts(12000)["fresh"] == 0  # outside the context: the kept-pool price as before


def test_the_pass_drops_the_pool_and_the_lend_starts_over(monkeypatch):
    """The decided drop is executed by the pass: the kept pool goes (empty before the pass, the return share measured), the lend's widest
    is reset, a later narrower pass is not a WIDEN of the old pool."""
    log = []
    _lend_230ad()
    fake = types.SimpleNamespace(cuda=types.SimpleNamespace(memory_reserved=lambda: 0, memory_allocated=lambda: 0,
                                                            empty_cache=lambda: log.append("empty"),
                                                            current_stream=lambda: types.SimpleNamespace(cuda_stream=0x77)))
    monkeypatch.setitem(sys.modules, "torch", fake)
    monkeypatch.setattr(pp, "on", lambda: True)
    pp._POOL_STREAM["h"] = 0x77
    pp.request_drop(True)
    assert pp._widen(9984, 0x77) is True
    assert "pass" not in pp._KEPT and pp._LEND["rows_max"] == 0 and pp.STATS["drops"] == 1 and pp._EMPTY["want"] is True
    assert pp._DROP["want"] is False  # consumed
    pp._KEPT["pass"] = _Pool([_seg_free(7000)])
    pp._LEND["rows_max"] = 9984
    assert pp._widen(8000, 0x77) is False  # no stale request: the next narrower pass stays in the new pool


def test_switch_off_keeps_the_old_decision(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PFPOOL_DROP_OPTION", "0")
    _lend_230ad()
    _f, rows = _decide(monkeypatch)
    assert rows <= 1024 and pp._DROP["want"] is False


# ---------------------------------------------------------------------------------------------------------------------------
# review 47: measured break-even, no churn
# ---------------------------------------------------------------------------------------------------------------------------
NARROW_CACHE = 13647 + 1400  # 1.4 GiB general cache beside the kept pool: the kept-pool width fits (4096 rows), the drop width 12416


def test_review47_break_even_drops_for_a_long_rest_and_not_for_a_short_one(monkeypatch):
    _lend_230ad()
    _measure_break_even()
    f, rows = _decide(monkeypatch, cache=NARROW_CACHE, first_rem=180000)
    assert pp._DROP["want"] is True and rows >= 12000  # 35 chunks saved x 1200 ms >> 2150 ms
    _lend_230ad()
    _measure_break_even()
    f, rows = _decide(monkeypatch, cache=NARROW_CACHE, first_rem=6000)
    assert pp._DROP["want"] is False and 4096 <= rows < 12000  # the kept-pool width (it covers the short rest): a drop saves < 2150 ms


def test_review47_alternating_narrow_and_long_passes_do_not_churn(monkeypatch):
    """Alternating short and long requests on one lend: a short one never drops (its saving is below the measured drop cost); the long one drops
    while the drop pays, and the pool it cuts serves what follows -- the drops converge instead of one per pass."""
    _lend_230ad()
    _measure_break_even()
    other = NARROW_CACHE - 10784  # the allocator cache that is not the kept pool
    kept, free = 10784, 385
    drops_narrow = drops_long = 0
    for i in range(8):
        long_ = i % 2 == 1
        f, rows = _decide(monkeypatch, cache=other + kept, free=free, first_rem=180000 - 12000 * i if long_ else 6000)
        if pp._DROP["want"]:
            if long_:
                drops_long += 1
            else:
                drops_narrow += 1
            new = int(0.7116 * rows) + 4  # the fresh pool this pass cuts (measured 0.7116 MiB/row at 15040 rows) + a live block
            free += kept - new
            kept = new
            pp._KEPT["pass"] = _Pool([_seg_free(new - 4), _seg_live(4, 2)])
            pp._LEND["rows_max"] = rows
            pp._DROP["want"] = False
            pp._CREDIT_CACHE.update(key=None, free=0, whole=0)
            pp.STATS["passes"] = int(pp.STATS["passes"]) + 1
    assert drops_narrow == 0
    assert drops_long <= 2, drops_long



def test_review47_split_free_fragments_never_fund_the_drop(monkeypatch):
    """OOM direction (review 47): the general pool's split-free fragments (pool-booked) serve only an allocation that fits inside one of
    them; a pass's large tensors need a fresh cudaMalloc. The drop budget does not count them -- 412 MiB of them narrow the drop width by
    their bytes (0.9203 MiB/row: ~448 rows), they never widen it."""
    _lend_230ad()
    _f0, rows0 = _decide(monkeypatch, pinned=0)
    assert pp._DROP["want"] is True
    _lend_230ad()
    _f1, rows1 = _decide(monkeypatch, pinned=412)
    assert pp._DROP["want"] is True
    assert rows1 <= rows0 - 384, (rows0, rows1)


#: a real line a = 525 ms, b = 0.19 ms/row (528 / 0.1875) plus stalled rounds (64 rows 4140.9 / 3269.9 ms, 7552 rows 12850 ms)
STALLED_SERIES = ((64, 537.0), (64, 530.0), (2048, 914.0), (4096, 1303.0), (6592, 1777.0), (9024, 2240.0), (9024, 2238.0), (4096, 1300.0),
                  (64, 4140.9), (64, 3269.9), (7552, 12850.0))


def test_review47b_the_fallback_fixed_cost_is_robust_against_stalled_rounds(monkeypatch):
    """Review 47b: with no measured pdconc serial line (here every round ran on the side lane), the break-even's a comes from the robust
    fit over the plain PREFILLCLOCK rounds -- not ChunkFit's least squares, which the stalled rounds lift ~3x (1637 vs 525 ms) and which then
    takes a drop that does not pay (2+ chunks saved: 2 x 1637 = 3274 > 2150 ms drop cost; really 2-3 x 525 <= 1575)."""
    monkeypatch.setattr(pdc, "side_chunk_in_flight", lambda: True)
    for rows, wall in STALLED_SERIES:
        pdc.note_prefill_round(rows, wall)
        cf.note_prefill_round(rows, wall)
    monkeypatch.setattr(pdc, "side_chunk_in_flight", lambda: False)
    assert not pdc.serial_line()[2].startswith("measured")
    ols = cf.chunk_line()
    assert ols is not None and ols[0] > 3.0 * 525.0  # what least squares makes of the same rounds
    import re

    # the kept-pool width depends on the rest (pool context, staging): search the rest for one where the drop saves 2..4 chunks -- there
    # 2..4 x 525 <= 2100 ms < 2150 ms drop cost (robust a: kept) while 2 x 1637 = 3274 ms > 2150 (least-squares a: dropped)
    found = None
    for rest in range(8192, 16385, 256):
        _lend_230ad()
        pp._PASS_MS[:] = [(11000, 5000.0, True), (11000, 3000.0, False), (10500, 2800.0, False)]
        pp.STATS["emptied"], pp.STATS["empty_ms"] = 2, 300.0  # drop cost 150 + 2000 = 2150 ms, measured
        f, rows = _decide(monkeypatch, cache=NARROW_CACHE, first_rem=rest)
        m = re.search(r"saves (\d+) chunk", f._said[1])
        if m and 2 <= int(m.group(1)) <= 4:
            found = (rest, int(m.group(1)), rows, pp._DROP["want"], f._said[1])
            break
    assert found is not None, "no rest with a 2..4-chunk saving in the search range"
    rest, saves, rows, want, note = found
    assert want is False and rows < 12000, (rest, saves, rows, note[-400:])
    a, src = cf.measured_fixed_ms()
    assert src == "prefillclock-robust" and abs(a - 525.0) <= 30.0, (a, src)
    assert "prefillclock-robust" in note  # the note names the line the break-even used


def test_review52_the_break_even_prices_the_chunk_on_the_plain_line_not_the_swap_laden_serial_line(monkeypatch):
    """Review 52 (formhp-k5-line-1102): the deadline's serial line now carries swap / fill rounds (expert streaming; boot 145213 a ~0.85 s,
    not one plain pass), so its a is the fixed cost OF A PASS UNDER A SWAP. The drop break-even prices the chunk's own fixed cost: it takes
    the robust line over the plain rounds first and the serial line only when there is none."""
    pdc.reset_serial_rounds_for_tests()
    for rows, wall in ((64, 537.0), (64, 530.0), (2048, 914.0), (4096, 1303.0), (6592, 1777.0), (9024, 2240.0), (9024, 2238.0),
                       (4096, 1300.0)):
        pdc.note_prefill_round(rows, wall)  # plain serial rounds (no swap / fill signature): the a ~525 ms line
    monkeypatch.setattr(pdc, "_swap_sig", lambda: (True, 9))  # a swap job in flight (end state, no begin latch)
    for k in range(24):
        rows = (618, 1408, 1920, 960, 1792, 704)[k % 6]
        pdc.note_prefill_round(rows, 850.0 + 0.21 * rows)  # the swap rounds of 145213: a ~850 ms
    monkeypatch.setattr(pdc, "_swap_sig", lambda: (False, 9))
    a_ser, _b, src = pdc.serial_line()
    assert src.startswith("measured") and a_ser > 525.0 + 150.0, (a_ser, src)  # the serial line priced the swap
    a, src = cf.measured_fixed_ms()
    assert src == "prefillclock-robust" and abs(a - 525.0) <= 40.0, (a, src)
    pdc.reset_serial_rounds_for_tests()
