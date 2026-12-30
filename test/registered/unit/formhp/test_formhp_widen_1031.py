# SPDX-License-Identifier: Apache-2.0
"""formhp-widen-1031: a WIDEN / fresh-pool pass priced against what such passes measurably take, the floor never lifts a width whose
own price does not fit, the WIDEN credit is what the drop measurably returned, the ledger's booked line counts the grown pool once.

formb227 NVFP4 (e6319a3cc), boot_weg2_dkrnfnvfp4bbar1sw310312130_e6319a3cca_1031_213049.D.log TP0, the PF58 prompt on the 5090:
  l.21253 PFPOOL PASS id=6  rows=11200 pool 0 -> 8216 res_start 35234 peak_reserved 45934 (NEAR-OOM 43 MiB free, alloc_retries=1)
  l.21748 PFPOOL PASS id=10 rows=10752 pool 0 -> 8118 res_start 34988 peak_reserved 45424 (NEAR-OOM 321 MiB free)
  l.21867 CHUNK-FIT rows=11136 need=2671 MiB avail=2645 MiB ... pool=10521 MiB less kept pass pool credit 7850 MiB
          (11136 > the lend's widest 10752: a WIDEN; the floor lifted it -- 11136 had run inside the kept 11200-row pool)
  l.21868 CHUNK-EVEN -> width=10816 -> l.22055 CUDA OOM "Tried to allocate 144.00 MiB ... 23.06 MiB is free" (GDN prefill)
  l.21736 NEAR-OOM booked=40485 used=32286 with {prefill chunk need 10288, chunk room lent 9231, kept pass pool 8118}: the pool the
          pass grew counted in the need AND as the kept pool.

CPU only, one file, plain pytest, never -n.
"""

from __future__ import annotations

import ast
import logging
import os
import pathlib
import inspect
import threading
import types
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
from flliper.srt import formhp_pfpool as pp  # noqa: E402
from flliper.srt import formhp_vram_ledger as vl  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402
from flliper.test.request_fields import req_with

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

MIB = 1 << 20
SIDE = 372  # CHUNK-FIT side books of those passes (fill 84 + kv-ahead 31 + swap staging 256 + 1), PASS side_booked_mib=372


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for k in ("FLLIPER_FORMHP_PFPOOL_WIDEN_PRICE", "FLLIPER_FORMHP_CHUNK_PRICE_GUARD", "FLLIPER_FORMHP_PFPOOL_LINE"):
        monkeypatch.delenv(k, raising=False)
    saved = (dict(pp._KEPT), dict(pp._LEND), list(pp._RATIO), list(pp._PTS), list(pp._OUTSIDE), list(pp._WIDEN),
             list(pp._WIDEN_RET), dict(pp._CREDIT_CACHE), dict(pp.STATS), list(pp._FRESH), list(pp._FRESH_ROWS))
    pp._KEPT.clear()
    pp._LEND["rows_max"] = 0
    for lst in (pp._RATIO, pp._PTS, pp._OUTSIDE, pp._WIDEN, pp._WIDEN_RET, pp._FRESH, pp._FRESH_ROWS):
        lst.clear()
    yield
    for d, v in ((pp._KEPT, saved[0]), (pp._LEND, saved[1]), (pp._CREDIT_CACHE, saved[7]), (pp.STATS, saved[8])):
        d.clear()
        d.update(v)
    for lst, v in ((pp._RATIO, saved[2]), (pp._PTS, saved[3]), (pp._OUTSIDE, saved[4]), (pp._WIDEN, saved[5]),
                   (pp._WIDEN_RET, saved[6]), (pp._FRESH, saved[9]), (pp._FRESH_ROWS, saved[10])):
        lst[:] = v


def _boot_state(monkeypatch, whole_mib=7850, free_mib=8063):
    """The pool state of l.21867: a kept shared pool of the 10752-row lend (rows_max 10752), ratio 8120/10752, outside 2111 MiB,
    pool-kept-free 8063 MiB, wholly free 7850 MiB (the WIDEN credit printed there)."""
    monkeypatch.setattr(pp, "on", lambda: True)
    monkeypatch.setattr(pp, "_eligible_rows", lambda r: int(r) > 0)
    monkeypatch.setattr(pp, "fmt_fixed_bytes", lambda r: 0)
    monkeypatch.setattr(pp, "_shared_free_bytes", lambda: free_mib * MIB)
    monkeypatch.setattr(pp, "_shared_whole_free_bytes", lambda: whole_mib * MIB)
    # formhp-paketr-1103: this boot state models the kept pool by its free / wholly free bytes only (no segments to place the pass's allocations
    # in) -- the WIDEN mechanics here credit every free byte as before; the usable credit has its own tests (test_formhp_paketr_1103)
    monkeypatch.setattr(pp, "credit_usable_on", lambda: False)
    monkeypatch.setenv("FLLIPER_FORMHP_PFPOOL_LINE", "0")
    pp._KEPT["pass"] = object()
    pp._LEND["rows_max"] = 10752
    pp._RATIO.append(8120 / 10752)  # PASS id=11 pool_after 8120 MiB at 10752 rows (printed booked_mib_per_row=0.7552)
    pp._OUTSIDE.append(2111 * MIB)
    pp._FRESH_ROWS[:] = [11200, 10752]  # formhp-oom229d-1101: PASS id=6 / id=10 started fresh pools (they corroborate the width)
    pp._CREDIT_CACHE.update(key=None, free=0, whole=0)


def test_widen_peaks_of_id6_and_id10_are_learned():
    r6 = pp.note_widen_peak(11200, (45934 - 35234) * MIB, SIDE * MIB)
    r10 = pp.note_widen_peak(10752, (45424 - 34988) * MIB, SIDE * MIB)
    assert abs(r6 - (10700 - SIDE) / 11200) < 1e-9 and abs(r10 - (10436 - SIDE) / 10752) < 1e-9
    assert pp.widen_mib_per_row() == max(r6, r10)


def test_fresh_pool_pass_is_priced_at_least_at_the_learned_peak(monkeypatch):
    _boot_state(monkeypatch)
    pp._OUTSIDE[:] = [0]  # make the learned peak the binding term
    pp.note_widen_peak(10752, (45424 - 34988) * MIB, SIDE * MIB)
    assert pp.fresh_pool_pass(10816) and not pp.fresh_pool_pass(10752)
    w = pp.widen_mib_per_row()
    assert pp.need_bytes(10816) == int(w * 10816 * MIB)              # WIDEN: the measured fresh-pool peak per row
    assert pp.need_bytes(10752) == int(8120 / 10752 * 10752 * MIB)   # inside the kept pool: unchanged
    monkeypatch.setenv("FLLIPER_FORMHP_PFPOOL_WIDEN_PRICE", "0")
    assert pp.need_bytes(10816) == int(8120 / 10752 * 10816 * MIB)


def test_widen_credit_is_the_measured_returned_share(monkeypatch):
    _boot_state(monkeypatch)
    assert pp.kept_credit(10816) == 7850 * MIB                        # nothing measured yet: the wholly free bytes
    frac = pp.note_widen_return(7850 * MIB, 6280 * MIB)
    assert abs(frac - 0.8) < 1e-9
    pp._CREDIT_CACHE.update(key=None)
    assert pp.kept_credit(10816) == int(7850 * MIB * 0.8)
    assert pp.kept_credit(10752) == 8063 * MIB                        # a pass inside the kept pool: its free bytes
    pp.note_widen_return(7850 * MIB, 9000 * MIB)                      # the general cache came back with it: capped at 1
    assert pp.widen_return_frac() == pytest.approx(0.8)


def _need_l21867(monkeypatch):
    """The production price at l.21867 (pool price - kept pool credit), from the boot's numbers through formhp_pfpool."""
    _boot_state(monkeypatch)

    def need(r):
        return max(0, pp.need_bytes(r) - pp.kept_credit(r))
    return need


def test_repro_l21867_old_decision_was_below_the_hard_line(monkeypatch):
    need = _need_l21867(monkeypatch)
    avail = 2645 * MIB
    assert need(11136) // MIB == 2671                                 # the boot's printed need, reproduced
    assert need(10816) > avail - cf.NEAR_OOM_MIB * MIB                # CHUNK-EVEN's 10816 rows: < 400 MiB left at the peak


def test_price_guard_caps_the_floor_to_the_priced_fit(monkeypatch, caplog):
    need = _need_l21867(monkeypatch)
    avail = 2645 * MIB
    priced = cf.fit_rows(16384, avail, 64, None, need=need)
    assert need(priced) + cf.NEAR_OOM_MIB * MIB <= avail              # the priced fit keeps the hard line
    f = cf.ChunkFit(16384, 64)
    monkeypatch.setattr(f, "_need_fn", lambda hull: need)
    with caplog.at_level(logging.INFO, logger=cf.logger.name):
        rows, note = f._price_guard(11136, priced, avail, None)
    assert rows == priced < 11136 and "CAPPED" in note
    assert any("PRICE-GUARD" in r.getMessage() for r in caplog.records)
    # the even plan of the rest never runs wider than that
    w, _n, _last, _rule = cf.even_width(21535, rows, 64, cf.even_tiny_rows())
    assert w <= rows and need(w) + cf.NEAR_OOM_MIB * MIB <= avail
    # a lifted width whose price fits stays lifted; a lifted width inside the kept pool (the floor's proof holds) whose price is
    # within avail stays lifted too (formb55's floor); the switch off = the old floor
    assert f._price_guard(priced, priced - 64, avail, None) == (priced, "")
    assert pp.fresh_pool_pass(10752) is False and need(10752) <= avail
    assert f._price_guard(10752, 10240, avail - 300 * MIB, None)[0] == 10752
    monkeypatch.setenv("FLLIPER_FORMHP_CHUNK_PRICE_GUARD", "0")
    assert f._price_guard(11136, priced, avail, None) == (11136, "")


def test_no_decided_width_leaves_less_than_the_hard_line_on_the_boot_passes(monkeypatch):
    """The two fresh-pool passes recomputed with the learned peak: whatever width the price allows leaves >= 400 MiB at its peak
    (their real peaks: 10700 and 10436 MiB over the start, side books included)."""
    need = _need_l21867(monkeypatch)
    pp.note_widen_peak(11200, (45934 - 35234) * MIB, SIDE * MIB)
    pp.note_widen_peak(10752, (45424 - 34988) * MIB, SIDE * MIB)
    pp._CREDIT_CACHE.update(key=None)
    for avail_mib in (2645, 2549, 3803, 10315):
        avail = avail_mib * MIB
        rows = cf.fit_rows(16384, avail, 64, None, need=need)
        if need(rows) > 0 or rows > 64:
            assert avail - need(rows) >= cf.NEAR_OOM_MIB * MIB, (avail_mib, rows, need(rows) // MIB)


class _FakeLedger:
    def __init__(self):
        self._lock = threading.Lock()
        self.scopes = {}

    def hold(self, name, mib, lent=False, opportunistic=False):
        if float(mib) > 0:
            self.scopes[name] = float(mib)
        else:
            self.scopes.pop(name, None)


def test_booked_counts_the_grown_pool_once(monkeypatch):
    led = _FakeLedger()
    monkeypatch.setitem(vl._CARD, "ledger", led)
    led.hold(pp.LEDGER_CHUNK, 10288)
    assert vl.held_mib(pp.LEDGER_CHUNK) == 10288
    pp._ledger_shift_need(8118 * MIB)                                  # id=10 grew a fresh pool of 8118 MiB
    pp._ledger_kept(8118 * MIB)
    assert led.scopes[pp.LEDGER_CHUNK] == pytest.approx(10288 - 8118)
    assert led.scopes[pp.LEDGER_KEPT] == pytest.approx(8118)
    # need + kept = the priced need once (was 10288 + 8118: the ~8 GiB "delta=-8199" of l.21736)
    assert led.scopes[pp.LEDGER_CHUNK] + led.scopes[pp.LEDGER_KEPT] == pytest.approx(10288)
    pp._ledger_shift_need(0)
    assert led.scopes[pp.LEDGER_CHUNK] == pytest.approx(10288 - 8118)
    monkeypatch.setitem(vl._CARD, "ledger", None)
    assert vl.held_mib(pp.LEDGER_CHUNK) is None


def test_widen_lines_name_their_numbers(monkeypatch, caplog):
    with caplog.at_level(logging.INFO, logger=pp.logger.name):
        pp.note_widen_return(7850 * MIB, 7850 * MIB)
    assert any("WIDEN dropped the kept pass pool" in r.getMessage() for r in caplog.records)
    pp._LASTPASS.update(id=10, res_start=34988 * MIB, pool_start=0, pool_after=8118 * MIB, rows=10752, emptied=1,
                        cache_start=1236 * MIB)
    with caplog.at_level(logging.INFO, logger=pp.logger.name):
        pp.note_outside(45424 * MIB, SIDE * MIB)
    msgs = [r.getMessage() for r in caplog.records]
    assert any("WIDEN-PEAK id=10 rows=10752" in m for m in msgs)
    assert pp.widen_mib_per_row() == pytest.approx((10436 - SIDE) / 10752)


# ------------------------------------------------------------------------------------- nemochonk-422b-1224: what a pass takes beside the kept pool (device nacht37)
def _fit37(monkeypatch, kept=4824, outside=902, raw=3984):
    monkeypatch.setattr(pp, "on", lambda: True)
    monkeypatch.setattr(pp, "_eligible_rows", lambda r: int(r) > 512)
    monkeypatch.setattr(pp, "fresh_pool_pass", lambda r: int(r) > 4096)                 # the pool of this prompt was cut for 4096 rows
    monkeypatch.setattr(pp, "outside_price_bytes", lambda r, fresh=None: outside * MIB)
    monkeypatch.setattr(cf, "_effective_raw", lambda r, *a, **k: raw * MIB)
    monkeypatch.setattr(cf, "_pool_credit", lambda r: kept * MIB)
    monkeypatch.setattr(cf, "_kv_staging", lambda r: 112 * MIB)
    monkeypatch.setattr(cf, "plan_line_mib", lambda *a, **k: 1024)
    f = cf.ChunkFit(4096, 1)
    f._need_key = None
    return f


def test_a_large_kept_pool_does_not_pay_what_the_pass_takes_beside_it(monkeypatch):
    f = _fit37(monkeypatch)
    need = f._need_fn(None, live=False)
    assert need(4038) == (902 + 112) * MIB                                             # MUTANT: 112 MiB, and the card stood at 11 MiB behind the pass
    assert _fit37(monkeypatch, kept=2000)._need_fn(None, live=False)(4038) == (3984 - 2000 + 112) * MIB      # a pool smaller than the price: as before
    assert _fit37(monkeypatch, kept=0)._need_fn(None, live=False)(4038) == (3984 + 112) * MIB
    assert _fit37(monkeypatch)._need_fn(None, live=False)(100) == 112 * MIB            # a pass that runs outside the pool: its own rules


def test_what_is_booked_and_asked_for_is_what_the_search_priced(monkeypatch):
    """The width search, the decision's own booking (``need=`` in the line, the hold in the ledger), the room asked of the expert rows and a join's eager price take the pool off by ONE rule."""
    f = _fit37(monkeypatch)
    assert cf.effective_need_bytes(4038, None) == f._need_fn(None, live=False)(4038) == (902 + 112) * MIB     # MUTANT: searched at 1 014 MiB, booked and printed at 112
    asked = {}
    house = types.SimpleNamespace(measure=lambda **k: asked.update(k), pass_start=lambda ask: types.SimpleNamespace(room_target_mib=0.0, reason=""))
    monkeypatch.setattr(cf, "room_ceiling_bytes", lambda ex: 0)
    f._haus_ask(house, types.SimpleNamespace(arena=None, k=8), 0, (3984 + 112) * MIB, 4038)
    assert asked["pool_free_mib"] == 3984 - 902                                         # MUTANT: 4 824 -- the room asked for lacks what the pass takes beside the pool
    monkeypatch.setattr(cf, "_pf2b_extra_running", lambda: True)
    f._haus_ask(house, types.SimpleNamespace(arena=None, k=8), 0, (3984 + 112) * MIB, 4038)
    assert asked["pool_free_mib"] == 4824                                               # a stage pass's block has its own arithmetic


def test_the_line_the_card_is_emptied_to_before_a_chunk_holds_what_it_takes_beside_the_pool(monkeypatch):
    _fit37(monkeypatch)
    monkeypatch.setattr(cf, "_saturated_need", lambda rows: 3984 * MIB)
    monkeypatch.setattr(pp, "kept_free_bytes", lambda: 4824 * MIB)
    assert cf._long_chunk_line(100000) == (902 + cf.NEAR_OOM_MIB + 1024) * MIB          # MUTANT: 1 424 MiB, the pool paid all of the chunk
    monkeypatch.setattr(pp, "kept_free_bytes", lambda: 0)
    assert cf._long_chunk_line(100000) == (3984 + cf.NEAR_OOM_MIB + 1024) * MIB         # nothing kept: the whole price, as before


#: what a wide pass of each model took in the logs of 24.12.: (cap, the kept pool's rows, its free MiB, MiB a row in all, beside the pool, K/V staging)
KEPT_POOLS = {"422B": (4096, 4038, 4824, 0.985, 902, 112), "95B": (8192, 8174, 2616, 0.282, 0, 6), "95B, a form's first pass": (8192, 8174, 2616, 0.282, 580, 6), "Qwen": (16384, 15168, 3780, 0.281, 292, 148)}


def _kept(monkeypatch, model, credit_share=1.0):
    """A kept pool cut for ``rows`` rows, priced by one measured figure a row; inside it the credit is capped at the pool's part, a wider pass gets the whole pool back (formhp_pfpool.kept_credit)."""
    cap, rows, free, per_row, outside, staging = KEPT_POOLS[model]
    raw = lambda r, *a, **k: int(per_row * int(r) * MIB)                                # noqa: E731
    monkeypatch.setattr(pp, "on", lambda: True)
    monkeypatch.setattr(pp, "_eligible_rows", lambda r: int(r) > 512)
    monkeypatch.setitem(pp._LEND, "rows_max", rows)
    monkeypatch.setattr(pp, "fresh_pool_pass", lambda r: bool(pp._DROP["assume"]) or int(r) > rows)
    monkeypatch.setattr(pp, "outside_price_bytes", lambda r, fresh=None: outside * MIB)
    monkeypatch.setattr(cf, "_effective_raw", raw)
    monkeypatch.setattr(cf, "_pool_credit", lambda r: 0 if pp._DROP["assume"] else free * MIB if int(r) > rows else min(free * MIB, int(raw(r) * credit_share)))
    monkeypatch.setattr(cf, "_kv_staging", lambda r: staging * MIB)
    monkeypatch.setattr(cf, "plan_line_mib", lambda *a, **k: 1024)
    f = cf.ChunkFit(cap, 1)
    f._need_key = None
    return f, f._need_fn(None, live=False), raw, SimpleNamespace(cap=cap, rows=rows, free=free * MIB, outside=outside * MIB, staging=staging * MIB)


@pytest.mark.parametrize("model", list(KEPT_POOLS))
def test_a_round_number_above_the_pool_is_booked_like_the_pass_that_runs_inside_it(monkeypatch, model):
    """nacht38: the pool was cut for 4 038 rows, the decision asks for 4 096, the prompt's even pieces run 4 037 rows inside that pool. MUTANT: the asked width taken for a pass that starts a fresh pool --
    112 MiB booked, 1 322 taken beside the pool, 327 MiB left on the card. Four places, one figure: the search, the booking with the line's ``need=``, the room asked of the experts, a join."""
    f, need, raw, k = _kept(monkeypatch, model)
    asked, ran = k.cap, k.rows - 1
    assert pp.fresh_pool_pass(asked) and not pp.fresh_pool_pass(ran)
    assert need(asked) >= need(ran) >= k.outside + k.staging                            # what is booked is at least what the pass takes beside the pool and its staging
    assert need(asked) == cf.effective_need_bytes(asked, None)
    seen = {}
    house = SimpleNamespace(measure=lambda **kw: seen.update(kw), pass_start=lambda ask: SimpleNamespace(room_target_mib=0.0, reason=""))
    monkeypatch.setattr(cf, "room_ceiling_bytes", lambda ex: 0)
    f._haus_ask(house, SimpleNamespace(arena=None, k=8), 0, raw(asked) + k.staging, asked)
    assert raw(asked) + k.staging - seen["pool_free_mib"] * MIB == pytest.approx(need(asked), abs=1)      # need - what the pool pays = the room the card has to give


@pytest.mark.parametrize("model", list(KEPT_POOLS))
@pytest.mark.parametrize("share", [1.0, 0.8])
def test_the_pool_wider_than_the_pass_as_wide_and_narrower(monkeypatch, model, share):
    f, need, raw, k = _kept(monkeypatch, model, share)
    inside = lambda r: max(k.outside, raw(r) - min(k.free, int(raw(r) * share))) + k.staging               # noqa: E731
    for rows in (k.rows // 2, k.rows - 1, k.rows):                                      # inside the pool: its part is paid, what is taken beside it is not
        assert need(rows) == inside(rows)
    wide = k.rows + 1                                                                    # the pool goes back first and pays for anything -- or the pass runs narrower after all: the dearer of the two
    assert need(wide) == max(raw(wide) - k.free + k.staging, inside(k.rows))
    far = 4 * k.cap
    assert need(far) == raw(far) - k.free + k.staging > inside(k.rows)                  # a pass that is really wider is not booked twice
    with pp.assume_drop():
        assert need(k.rows) == raw(k.rows) + k.staging                                  # priced behind the pool's drop: all of it from the card
    widths = [need(r) for r in range(520, k.cap + 1, 97)]
    assert widths == sorted(widths)                                                     # the search bisects on it: never cheaper for more rows


def _two_forms(monkeypatch, dearer_run=True):
    """nacht39: 4 096 rows run as two ranges, 4 052 as one; the boot measured one cheap pass of two ranges and dear ones of one. No pool is kept (or it is dropped): a new one is cut."""
    monkeypatch.setattr(pp, "on", lambda: True)
    monkeypatch.setattr(pp, "_eligible_rows", lambda r: int(r) > 512)
    monkeypatch.setitem(pp._LEND, "rows_max", 0)
    monkeypatch.setattr(pp, "fresh_pool_pass", lambda r: True)
    monkeypatch.setattr(cf, "_pool_credit", lambda r: 0)
    monkeypatch.setattr(cf, "_kv_staging", lambda r: 213 * MIB)
    monkeypatch.setattr(cf, "_effective_raw", lambda r, *a, **k: (3328 if int(r) >= 4096 or not dearer_run else 4658) * MIB)
    f = cf.ChunkFit(4096, 1)
    f.even_on = True
    return f


@pytest.mark.parametrize("dropped", [False, True])
def test_a_pass_is_booked_at_the_rows_that_run_where_they_are_dearer_than_the_rows_asked_for(monkeypatch, dropped):
    """MUTANT: the asked width's price -- 3 541 MiB booked, 4 958 taken with the staging and the side books in it."""
    f, rest = _two_forms(monkeypatch), 193375
    asked = cf.effective_need_bytes(4096, None)
    ran = f._haus_even_rows(4096, rest)
    assert asked == 3541 * MIB and ran < 4096
    need, words = f.run_need(4096, asked, rest, None, dropped)
    assert need == 4871 * MIB and f"run {ran} rows: 4871 MiB" in words and "4096 asked for (3541)" in words
    assert f.run_need(4096, 5000 * MIB, rest, None, dropped) == (5000 * MIB, "")         # in doubt the higher figure, never the lower one
    assert f.run_need(4096, asked, 4000, None, dropped) == (asked, "")                   # a rest that fits runs whole
    assert f.run_need(4096, asked, None, None, dropped) == (asked, "")                   # nothing known of the rest
    f2 = _two_forms(monkeypatch, dearer_run=False)
    assert f2.run_need(4096, asked, rest, None, dropped) == (asked, "")


def test_the_kept_pool_is_too_large_only_for_the_rows_that_run(monkeypatch):
    """nacht39: 4 394 MiB kept for 4 052 rows, 194 452 rows still to read. MUTANT: priced against the 4 096 asked for, 866 MiB are "beyond what the rest can use" -- the pool went in mid-prompt and was cut anew."""
    f, rest, asked = _two_forms(monkeypatch), 194452, []
    price = lambda rows: {"pool": (3328 if int(rows) >= 4096 else 4658) * MIB, "widen": 0}           # noqa: E731
    monkeypatch.setattr(pp, "price_parts", lambda rows: asked.append(int(rows)) or price(rows))
    monkeypatch.setattr(pp, "kept_whole_free_bytes", lambda: 4394 * MIB)
    monkeypatch.setitem(pp._KEPT, "pass", object())
    monkeypatch.setitem(pp._PASS, "active", False)
    monkeypatch.setattr(pp, "drop_cost_ms", lambda: 60.0)
    dropped = []
    monkeypatch.setattr(pp, "release", lambda why="": dropped.append(why) or 4394 * MIB)
    assert pp.kept_surplus_bytes(4096) == (4394 - 3328 - pp.SURPLUS_SLACK_MIB) * MIB                 # what it was asked
    asked.clear()
    f._pre_chunk_returns(SimpleNamespace(cuda=SimpleNamespace(empty_cache=lambda: None)), rest, False)
    assert asked == [f._haus_even_rows(4096, rest)] and asked[0] < 4096 and dropped == []
    asked.clear()
    f._pre_chunk_returns(SimpleNamespace(cuda=SimpleNamespace(empty_cache=lambda: None)), 700, False)
    assert asked == [700]                                                                            # a rest that fits runs whole


def test_the_lent_rows_and_the_decision_price_the_same_rows(monkeypatch):
    """The lent expert rows ask before the pass what may stay beside it: the same dearer figure, from the first waiting request's rest."""
    from flliper.srt import formhp_scheduler_hooks as SH

    f = _two_forms(monkeypatch)
    monkeypatch.setattr(cf, "uncached_rows", lambda r: int(r))
    half_read = req_with(origin_input_ids=range(200000), prefix_indices=range(6625))               # (one under way is asked for what it holds)
    sched = SimpleNamespace(_formhp_chunk_fit=f, chunked_req=half_read, waiting_queue=[], running_batch=None, max_running_requests=1)
    assert SH._lend_pass_need_mib(sched) == pytest.approx(4871.0)
    sched = SimpleNamespace(_formhp_chunk_fit=f, chunked_req=None, waiting_queue=[193375], running_batch=None, max_running_requests=1)
    assert SH._lend_pass_need_mib(sched) == pytest.approx(4871.0)
    src = inspect.getsource(cf.ChunkFit.decide)
    assert src.index("self.run_need(int(rows)") < src.index("self._carried_hold(int(rows)")      # the hold and the line's need= read what it says


def test_nobody_takes_the_pool_off_a_price_by_hand():
    """A place that subtracts the pool's credit from a price itself would bring the double count back."""
    root = pathlib.Path(cf.__file__).parent
    by_hand = []
    for path in sorted(root.rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        if "_pool_credit" not in text and "kept_credit" not in text:
            continue
        tree = ast.parse(text)
        spans = [(n.lineno, n.end_lineno, n.name) for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]
        for node in ast.walk(tree):
            if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Sub):
                names = {getattr(c.func, "attr", getattr(c.func, "id", "")) for c in ast.walk(node.right) if isinstance(c, ast.Call)}
                if names & {"_pool_credit", "kept_credit", "kept_credit_old"}:
                    by_hand.append((path.name, max(s for s in spans if s[0] <= node.lineno <= s[1])[2]))
    assert by_hand == []


def test_a_splinter_of_a_long_prompt_is_worth_a_fresh_pool(monkeypatch):
    f = _fit37(monkeypatch)
    asked = []
    monkeypatch.setattr(pp, "request_drop", lambda want: asked.append(bool(want)))
    monkeypatch.setattr(pp, "drop_credit_bytes", lambda: 4800 * MIB)
    monkeypatch.setattr(pp, "drop_cost_ms", lambda: None)
    monkeypatch.setattr(cf, "measured_fixed_ms", lambda: (None, "none"))
    monkeypatch.setattr(f, "_need_fn", lambda hull, live=True: (lambda r: (300 if r <= 512 else 1014) * MIB if not pp._DROP["assume"] else int((902 + 112 + r) * MIB)))
    assert f._drop_option(188, 1322 * MIB, 0, None, 92885)[:2] == (188, 0) and asked == [False]     # a model nobody has seen it on keeps its pool until its own break-even is measured
    asked.clear()
    monkeypatch.setattr(cf, "saturating_model", lambda: True)                           # the 422B
    rows, room, note = f._drop_option(188, 1322 * MIB, 0, None, 92885)
    assert rows > 3500 and room == 4800 * MIB and "SHRINK-DROP" in note and asked[-1] is True
    asked.clear()
    rows, room, _n = f._drop_option(3000, 3000 * MIB, 0, None, 3900)                    # it fits and one chunk is saved at most: the pool stays
    assert (rows, room) == (3000, 0) and asked == [False]
    asked.clear()
    with monkeypatch.context() as m:
        m.setattr(f, "_soft_line", lambda r: False)                                      # the plan line is the wall ..
        f._series_rows = 3700                                                           # .. but for a width of the series: 1 014 of 1 500 MiB fit by the near-OOM line, no cut at every chunk
        assert f._drop_option(3700, 1500 * MIB, 0, None, 4000)[:2] == (3700, 0) and asked == [False]
    f._series_rows = 0
    asked.clear()
    monkeypatch.setattr(f, "_over_hard", lambda avail=None: int(avail) - cf.NEAR_OOM_MIB * MIB)
    monkeypatch.setattr(f, "_soft_line", lambda r: True)                                # let up to the hard line (FORMHP-SOFT-LINE): 1 014 of 1 500 MiB fit by it, no cut at every chunk
    assert f._drop_option(3700, 1500 * MIB, 0, None, 4000)[:2] == (3700, 0) and asked == [False]
    monkeypatch.setattr(f, "_soft_line", lambda r: False)
    assert f._drop_option(3700, 1500 * MIB, 0, None, 4000)[1] == 4800 * MIB             # the same width by the plan line: the kept pool leaves no room for it, as before


# ------------------------------------------------------------------------------------- nemochonk-422b-1224: the next chunk of a long prompt (device nacht34)
def _need_nacht34(rows):
    """The prices of the decision: 'small' passes beside the pool; a pool width = outside 810 + K/V staging 158 + what 4130 MiB at 3816 rows go over the kept pool's 3442."""
    if rows <= 512:
        return int((797 + 1.0 * max(0, rows - 106) * 0.39 + 158) * MIB)
    return int((810 + 158 + max(0.0, rows * 4130 / 3816 - 3442)) * MIB)


def _series(monkeypatch, need=_need_nacht34, kept=3442, rows_max=3816):
    monkeypatch.setattr(pp, "on", lambda: True)
    monkeypatch.setattr(pp, "_eligible_rows", lambda r: int(r) > 512)
    monkeypatch.setattr(cf, "plan_line_mib", lambda *a, **k: 1024)                      # (the operation's plan line)
    monkeypatch.setattr(pp, "kept_free_bytes", lambda: kept * MIB)
    pp._KEPT["pass"] = object()
    pp._LEND["rows_max"] = rows_max
    f = cf.ChunkFit(4096, 1)
    monkeypatch.setattr(f, "_need_fn", lambda hull, live=True: need)
    return f


def test_the_next_chunk_of_a_long_prompt_does_not_fall_off_the_plan_line(monkeypatch):
    f = _series(monkeypatch)
    avail = 1980 * MIB
    edge = cf.fit_rows(4096, avail, 1, None, need=_need_nacht34)
    assert edge <= 512                                                                 # MUTANT = without the series width: 106 rows on the device
    rows, note = f._series_width(edge, avail, None, 289996)
    assert 3700 <= rows < 3816 and "series" in note
    assert avail - _need_nacht34(rows) >= cf.NEAR_OOM_MIB * MIB > avail - _need_nacht34(rows + 32)      # the widest one that leaves the hard line
    assert f._price_guard(rows, edge, avail, None) == (rows, "")
    w, n, _last, _rule = cf.even_width(289996, rows, 1, cf.even_tiny_rows())
    assert w > 3600 and n <= 80


def test_the_series_width_keeps_the_hard_line_the_reserve_and_other_passes(monkeypatch):
    f = _series(monkeypatch)
    assert f._series_width(106, 1300 * MIB, None, 289996)[0] == 106                    # nothing wide leaves 400 MiB: the plan line's width
    assert f._series_width(106, 4000 * MIB, None, 289996)[0] == 3816                   # never wider than the pool was cut for: that would be a WIDEN
    assert f._series_width(106, 1980 * MIB, None, 90)[0] == 106                        # a short rest
    assert f._series_width(106, 1980 * MIB, None, None)[0] == 106                      # several requests / no forecast
    assert f._series_width(3816, 1980 * MIB, None, 289996)[0] == 3816                  # never narrower
    monkeypatch.setenv("FLLIPER_FORMHP_CHUNK_SERIES_WIDTH", "0")
    assert f._series_width(106, 1980 * MIB, None, 289996)[0] == 106
    monkeypatch.delenv("FLLIPER_FORMHP_CHUNK_SERIES_WIDTH")
    g = _series(monkeypatch, kept=0)
    assert g._series_width(106, 1980 * MIB, None, 289996)[0] == 106                    # no kept pool: no pass of this series ran


def test_decide_asks_for_the_series_width_before_the_guard():
    import inspect

    src = inspect.getsource(cf.ChunkFit.decide)
    assert src.index("self._series_width(") < src.index("self._price_guard(")
